//! HDF5 file reader.
//!
//! Opens an HDF5 file, parses the superblock and root group, and provides
//! access to dataset metadata and raw data.
//!
//! Supports both legacy (v0/v1 superblock, v1 object headers, symbol tables)
//! and modern (v2/v3 superblock, v2 object headers, link messages) formats.

use std::mem::MaybeUninit;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use crate::dataset::{DatasetAccess, VirtualView};
use crate::format::alloc::{
    collected, copied, lossy_string, map_of, push, try_collected, with_room, zeroed,
};
use crate::format::btree_v1::BTreeV1Config;
use crate::format::bytes::read_le_uint as read_uint;
use crate::format::creation_order::CreationOrder;
use crate::format::defined::Byte;
use crate::format::global_heap::{
    decode_vlen_reference, vlen_reference_size, GlobalHeapCollection, GCOL_MIN_SIZE,
};
use crate::format::local_heap::local_heap_get_bytes;
use crate::format::messages::attr_info::AttributeInfoMessage;
use crate::format::messages::attribute::{AttributeEntry, AttributeMessage};
use crate::format::messages::data_layout::DataLayoutMessage;
use crate::format::messages::dataspace::DataspaceMessage;
use crate::format::messages::datatype::{DatatypeMessage, OldReferenceKind, ReferenceEncoding};
use crate::format::messages::external_file_list::ExternalFileListMessage;
use crate::format::messages::fill_value::{
    tiled_fill, DecodedFill, FillState, FILL_TIME_IFSET, FILL_TIME_NEVER,
};
use crate::format::messages::filter::{self, FilterPipeline};
use crate::format::messages::link::LinkTarget;
use crate::format::messages::link::{decode_link, soft_target, LinkMessage, NotUtf8, StoredLink};
use crate::format::messages::link_info::LinkInfoMessage;
use crate::format::messages::shared::MessageStorage;
use crate::format::messages::superblock_ext::{
    BtreeKMessage, DriverInfoMessage, FileSpaceInfoMessage, SharedMessageTableMessage,
};
use crate::format::messages::virtual_mapping::{
    parse_source_name, MinDims, VirtualMapping, VirtualMappingList, VIRTUAL_MIN_DIMS,
};
use crate::format::messages::*;
use crate::format::nbit_scaleoffset::Conversion;
use crate::format::object_header::ObjectHeader;
use crate::format::reference::{
    decode_object_element, decode_region_element, decode_region_heap_object, decode_revised_body,
    decode_revised_element, DecodedReference, Reference, ReferenceTarget, RevisedElement,
};
use crate::format::selection::{
    Hyperslab, PointSelection, RegularHyperslab, ResolvedSelection, Selection,
};
use crate::format::sohm::SohmMasterTable;
use crate::format::storage_kind::{AttributeStorage, LinkStorage};
use crate::format::superblock::{detect_superblock_version, SuperblockV0V1, SuperblockV2V3};
use crate::format::{BlockReader, FormatContext, ObjectFormat, UNDEF_ADDR};
use crate::io::frozen::FrozenMap;

use crate::format::selection::{check_box, check_hyperslab, HyperslabError};
use crate::io::box_tree::{BoxEntry, BoxTree};
use crate::io::chunk_grid;
use crate::io::chunk_lookup::{self, BlockCache, ChunkIndexView, IndexKind};
use crate::io::file_handle::{FileHandle, ReadDst};
use crate::io::hyperslab::{
    copy_row, fill_strides, for_each_contiguous_row, for_each_contiguous_run, for_each_dual_row,
    for_each_dual_run, for_each_stretch_box, stretch_bounds, RunRow,
};
use crate::io::symbol_table_io::{entry_link, find_entry, load_local_heap, StabTree};
use crate::io::writer::MemberKind;
use crate::io::{FileMeta, IoResult};

/// What a chunked read should produce: the whole dataset, or one hyperslab.
///
/// Threaded through the chunked read so the index lookup, raw read, and
/// filter pipeline are shared between full reads and slice reads. For a
/// `Slice`, the reader allocates a `counts`-shaped buffer, never looks up or
/// reads a chunk that does not overlap the selection (the I/O win), and
/// scatters only the chunk∩selection intersection. `Full` reads and places
/// every chunk.
#[derive(Clone, Copy)]
enum ChunkTarget<'a> {
    Full,
    Slice {
        starts: &'a [u64],
        counts: &'a [u64],
    },
}

impl<'a> ChunkTarget<'a> {
    /// Per dimension, the chunk-grid positions whose chunks intersect the
    /// target: every chunk of the extent `dims` for `Full`; for a `Slice`
    /// those whose span `[origin, origin + chunk)` meets the selection span
    /// `[start, start + count)`, which a virtual source's read runs past the
    /// extent. `chunk_dims` holds no zero (the index grid refuses one).
    fn chunk_ranges(&self, dims: &[u64], chunk_dims: &[u64]) -> Vec<std::ops::Range<u64>> {
        dims.iter()
            .zip(chunk_dims)
            .enumerate()
            .map(|(d, (&n, &cd))| match self {
                ChunkTarget::Full => 0..n.div_ceil(cd),
                ChunkTarget::Slice { counts, .. } if counts[d] == 0 => 0..0,
                ChunkTarget::Slice { starts, counts } => {
                    starts[d] / cd..starts[d].saturating_add(counts[d]).div_ceil(cd)
                }
            })
            .collect()
    }
}

/// What one chunked read wants of every chunk, apart from which dataset it is
/// reading: the filter pipeline the chunks were stored through, the box of the
/// dataset it fills, and the fill value every byte no chunk covers takes.
///
/// Carried as one value because all four are constant across a read and are
/// threaded unchanged from the entry point through each index type down to
/// [`place_chunk_jobs`] — so a new index reader cannot pick up the target and
/// forget the fill or the destination fact.
#[derive(Clone, Copy)]
struct ChunkReadRequest<'a> {
    pipeline: Option<&'a FilterPipeline>,
    target: ChunkTarget<'a>,
    fill: &'a FillState,
    /// When the fill value is written (`H5D_FILL_TIME_*`), which decides
    /// what a chunk not in the index reads as ([`Unwritten::missing_chunk`]).
    fill_time: u8,
    /// The caller's destination fact ([`ReadDst`]) for the output buffer,
    /// which prices the per-run direct reads that land straight in it.
    /// Whole-chunk reads into a fresh image are unaffected.
    dst: ReadDst,
}

/// A write session's raw-data chunk cache, as the session's own reads go
/// through it: `H5D__chunk_read` locks every chunk the cache can hold
/// (H5Dchunk.c:3129-3141 and :2863-2868 at eeba6ab8). A read calls these
/// for its chunks in row-major order, the order libhdf5 meets them in.
pub(crate) trait SessionChunks: Send + Sync {
    /// Whether the cache holds any chunk.
    fn holds_any(&self) -> bool;
    /// Whether the cache holds chunk `scaled`, written or not.
    fn holds(&self, scaled: &[u64]) -> bool;
    /// A read of `naccessed` bytes of chunk `scaled`, the extent being
    /// `dims`, served by the cache: `read` gets the chunk's image. `None`
    /// when the cache does not hold the chunk.
    fn read_cached(
        &self,
        scaled: &[u64],
        naccessed: u64,
        dims: &[u64],
        read: &mut dyn FnMut(&[u8]) -> IoResult<()>,
    ) -> Option<IoResult<()>>;
    /// A read of `naccessed` bytes of chunk `scaled`, stored and not held:
    /// the cache makes room for it, and [`Self::loaded`] hands it the image.
    fn admit(&self, scaled: &[u64], naccessed: u64, dims: &[u64]);
    /// The image of a chunk [`Self::admit`] made room for, or `None` when it
    /// could not be read whole.
    fn loaded(&self, scaled: &[u64], image: Option<Vec<u8>>);
}

/// The dataset extent, chunk shape and element size a chunk-placement call
/// reads through — constant across every chunk of one read, so
/// [`for_each_chunk_row`] and the two sinks built on it take this once instead
/// of the three fields separately, leaving only what actually varies per chunk
/// (its data and grid coordinates) as their own parameters.
#[derive(Clone, Copy)]
struct ChunkOutputGeometry<'a> {
    dims: &'a [u64],
    chunk_dims: &'a [u64],
    element_size: u64,
}

/// One chunked read's placement constants: the geometry above plus the box in
/// dataset coordinates the read fills.
///
/// A full read fills the whole extent, which is the box `starts = 0`,
/// `counts = dims` describes, so resolving the target once
/// ([`ChunkPlacement::resolve`]) leaves the placement code below with one
/// shape instead of a full-read case and a slice case.
#[derive(Clone, Copy)]
struct ChunkPlacement<'a> {
    geo: ChunkOutputGeometry<'a>,
    starts: &'a [u64],
    counts: &'a [u64],
}

impl ChunkOutputGeometry<'_> {
    /// Bytes one whole chunk's image holds — the product of the chunk shape,
    /// element-wide. `None` only for geometry a corrupt file can carry: a
    /// shape whose product overflows, or an empty image.
    ///
    /// The size the layout says a decoded chunk is. Both the destination a
    /// chunk decodes into and the buffer a staged chunk decodes into come from
    /// here, so neither has to discover it by growing.
    fn image_bytes(&self) -> Option<u64> {
        self.chunk_dims
            .iter()
            .copied()
            .try_fold(1u64, |a, d| a.checked_mul(d))
            .and_then(|elems| elems.checked_mul(self.element_size))
            .filter(|b| *b > 0)
    }

    /// Bytes the chunk at `coords` holds that the dataset extent reaches:
    /// [`image_bytes`](Self::image_bytes), except at an edge where the extent
    /// cuts the chunk short. A read covering all of them has taken everything
    /// a read inside the extent can want of that chunk.
    fn resident_bytes(&self, coords: &[u64]) -> u64 {
        let mut elems = 1u64;
        for (d, &c) in coords.iter().enumerate().take(self.dims.len()) {
            let origin = c.saturating_mul(self.chunk_dims[d]);
            let end = origin.saturating_add(self.chunk_dims[d]).min(self.dims[d]);
            elems = elems.saturating_mul(end.saturating_sub(origin));
        }
        elems.saturating_mul(self.element_size)
    }
}

impl<'a> ChunkPlacement<'a> {
    /// Resolve a read target against the geometry it reads through. `zeros`
    /// lends a full read the origin it fills from and does not carry itself.
    fn resolve(geo: &ChunkOutputGeometry<'a>, target: ChunkTarget<'a>, zeros: &'a [u64]) -> Self {
        let (starts, counts) = match target {
            ChunkTarget::Full => (zeros, geo.dims),
            ChunkTarget::Slice { starts, counts } => (starts, counts),
        };
        ChunkPlacement {
            geo: *geo,
            starts,
            counts,
        }
    }

    /// Whether this read leaves part of the chunk at `coords` untouched, so a
    /// later read can still want the rest — which is what makes that chunk's
    /// decoded image worth keeping.
    ///
    /// What the chunk has to give is the chunk clipped to the dataset extent,
    /// not the chunk image: an edge chunk the extent cuts short is fully
    /// consumed by a read that takes what is inside the extent. So a
    /// whole-dataset read leaves nothing, whatever the extent does at the
    /// edges.
    fn leaves_chunk_unconsumed(&self, coords: &[u64]) -> bool {
        match ChunkOverlap::of(self, coords) {
            Some(overlap) => overlap.bytes(self.geo.element_size) < self.geo.resident_bytes(coords),
            None => false,
        }
    }
}

/// One resolved external-file slot (H5O_EFL_ID): the on-disk message
/// stores each slot's name as an offset into a local heap, so this is that
/// slot after the heap lookup, in the order the dataset's logical byte
/// range concatenates them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalFileSegment {
    /// The external file's name, exactly as stored — relative names are
    /// resolved against `HDF5_EXTFILE_PREFIX` at read time, not here.
    pub name: String,
    /// Byte offset within the named file where this slot's reserved
    /// region begins.
    pub offset: u64,
    /// Bytes reserved for this slot. `u64::MAX` (`H5O_EFL_UNLIMITED`)
    /// marks the last slot as unlimited/growable.
    pub size: u64,
}

/// One external-file slot as the reader keeps it. The name is the heap's
/// bytes, UTF-8 or not, as `H5O__efl_decode` keeps them (H5Oefl.c:155-159);
/// only [`ExternalFileSegment`] needs them to be a `String`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExternalSlot {
    pub(crate) name: Vec<u8>,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

impl TryFrom<&ExternalSlot> for ExternalFileSegment {
    type Error = crate::io::IoError;

    fn try_from(slot: &ExternalSlot) -> IoResult<Self> {
        let name = String::from_utf8(slot.name.clone()).map_err(|_| {
            crate::io::IoError::Unsupported(format!(
                "external file name \"{}\" is not UTF-8, which \
                 ExternalFileSegment::name cannot hold",
                slot.name.escape_ascii()
            ))
        })?;
        Ok(Self {
            name,
            offset: slot.offset,
            size: slot.size,
        })
    }
}

/// Where a dataset's stored image lies, as far as a zero-copy view of it is
/// concerned.
///
/// [`Hdf5Reader::dataset_view_source`] is the only producer; it reports what
/// the layout message says and judges nothing.
#[cfg(feature = "mmap")]
pub(crate) enum ViewStorage {
    /// One stretch of this file: `len` bytes at absolute file offset
    /// `offset`, with the userblock already added, so it indexes the map
    /// directly.
    Contiguous { offset: u64, len: u64 },
    /// No storage is allocated. Every element reads as the fill value, which
    /// is a property of the header, not bytes anywhere in the file.
    Unallocated,
    /// The image is not one stretch of this file. The phrase says what it is
    /// instead, and lands verbatim in the refusal.
    Elsewhere(&'static str),
}

/// Everything a zero-copy view of one dataset rests on, gathered from the
/// file that owns it.
#[cfg(feature = "mmap")]
pub(crate) struct DatasetViewSource {
    /// The owning file's whole-file map, or `None` when that file is read
    /// through `pread`.
    pub map: Option<std::sync::Arc<crate::io::file_handle::LockedMap>>,
    /// Where the dataset's image lies in that file.
    pub storage: ViewStorage,
    /// How one element is stored, which decides whether the stored bytes are
    /// already the host image of a `T`.
    pub datatype: DatatypeMessage,
    /// The dataset's extent, for turning a requested range into a byte run.
    pub dims: Vec<u64>,
}

pub(crate) struct DatasetMessages {
    /// Path, no leading `/`.
    pub(crate) name: String,
    /// [`UNDEF_ADDR`] while not yet written.
    pub(crate) object_header_address: u64,
    pub(crate) datatype: DatatypeMessage,
    pub(crate) dataspace: DataspaceMessage,
    pub(crate) layout: DataLayoutMessage,
    pub(crate) filter_pipeline: Option<FilterPipeline>,
    pub(crate) fill: DecodedFill,
    pub(crate) external_file_list: Option<ExternalFileListMessage>,
    pub(crate) attributes: ObjectAttributes,
}

/// Read-side metadata for a single dataset.
pub struct DatasetReadInfo {
    /// Dataset name (the link name in the root group).
    pub name: String,
    /// Address of the dataset's object header — what an object reference to
    /// this dataset stores.
    pub object_header_address: u64,
    /// Element datatype.
    pub datatype: DatatypeMessage,
    /// Dataspace as its message stores it. A virtual dataset with an
    /// unlimited mapping takes its current extent from its sources instead:
    /// see [`Hdf5Reader::dataset_shape`].
    pub dataspace: DataspaceMessage,
    /// Data layout (contiguous, compact, or chunked).
    pub layout: DataLayoutMessage,
    /// Filter pipeline for compressed chunks (None = uncompressed).
    pub filter_pipeline: Option<FilterPipeline>,
    /// Attributes attached to this dataset.
    pub attributes: ObjectAttributes,
    /// What unallocated chunks and unwritten regions read back as. Without
    /// a fill-value message it is the old message's value, or
    /// [`FillState::Undefined`].
    pub fill: FillState,
    /// The fill-value message's write-time byte (`H5D_fill_time_t`): 0 =
    /// `H5D_FILL_TIME_ALLOC`, 1 = `H5D_FILL_TIME_NEVER`, 2 =
    /// `H5D_FILL_TIME_IFSET`. A dataset with no fill-value message at all
    /// reads as 2, `H5D_CRT_FILL_TIME_DEF`.
    pub fill_write_time: u8,
    /// The fill-value message's space-allocation-time byte
    /// (`H5D_alloc_time_t`): 1 = `H5D_ALLOC_TIME_EARLY`, 2 =
    /// `H5D_ALLOC_TIME_LATE`, 3 = `H5D_ALLOC_TIME_INCR`. Without a fill-value
    /// message it is LATE when the old message is there and the layout's
    /// default when it is not.
    pub alloc_time: u8,
    /// External raw-data segments (H5O_EFL_ID). Non-empty, they hold the
    /// dataset's raw data whatever class `layout` names: `H5D__layout_oh_read`
    /// sends the dataset's I/O through the list whenever the message is
    /// present (H5Dlayout.c:455-468), so every read checks them before the
    /// layout.
    pub external_files: Vec<ExternalSlot>,
    /// Virtual dataset source/virtual mappings (H5D_VIRTUAL), resolved from
    /// the global heap object `layout`'s `Virtual` variant points at.
    /// `Some` only when `layout` is `DataLayoutMessage::Virtual` and it
    /// names a mapping list (`heap_index != 0`); `None` for every other
    /// layout, and for a virtual dataset that has no mappings yet.
    pub virtual_mappings: Option<VirtualMappingList>,
    /// The extent `virtual_mappings` needs, gathered once from them.
    pub(crate) virtual_min_dims: MinDims,
}

/// What one virtual-dataset mapping is clipped to under one extent of its
/// dataset — the clipped selections `H5D__virtual_set_extent_unlim` and
/// `H5D__virtual_init_all` (H5Dvirtual.c) leave for a read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MappingResolution {
    /// Neither selection grows: the mapping is already concrete, and the
    /// dataset's stored extent is its extent.
    Bounded,
    /// Both selections are unlimited (`unlim_dim_virtual >= 0` and
    /// `unlim_dim_source >= 0`). `virtual_clip` is how far this mapping
    /// reaches in its unlimited virtual dimension and `source_clip` how far
    /// it reads in its unlimited source dimension — the two values
    /// `H5S_hyper_clip_unlim` clips the mapping's selections to.
    Unlimited { virtual_clip: u64, source_clip: u64 },
    /// A printf mapping (unlimited virtual selection, limited source
    /// selection, `%b` in a source name): the blocks a read takes from a
    /// source. A block inside the extent that is not listed reads as the
    /// fill value.
    Printf { present: Vec<u64> },
}

/// The class of one link record in a group: what `H5Lget_info` reports,
/// carrying the value `H5Lget_val` returns for the classes that have one.
///
/// Every link a group holds gets one of these, whether or not the object it
/// names can be opened — a listing is a listing of links, not of objects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkClass {
    /// Another name for an object in this file.
    Hard,
    /// A path inside this file, resolved when the link is traversed.
    Soft { path: String },
    /// A path inside another file. Listed and reported, but not followed.
    External { file: String, path: String },
    /// A user-defined link this reader cannot follow: a class it has no
    /// interpreter for (libhdf5 needs a registered link class for these too),
    /// or an external link (64) whose value does not unpack.
    UserDefined { link_type: u8 },
}

impl LinkClass {
    pub(crate) fn from_target(target: &LinkTarget) -> Self {
        match target {
            LinkTarget::Hard { .. } => Self::Hard,
            LinkTarget::Soft { target } => Self::Soft {
                path: target.clone(),
            },
            LinkTarget::External { file, path } => Self::External {
                file: file.clone(),
                path: path.clone(),
            },
            LinkTarget::UserDefined { link_type, .. } => Self::UserDefined {
                link_type: *link_type,
            },
        }
    }
}

/// The soft link a traversal crossed, kept so a lookup that finds nothing can
/// say the link dangles instead of reporting a bare absence.
struct SoftLinkRef {
    link: String,
    target: String,
}

/// Where a path leaves this file: the external link it crosses, the file that
/// link names, and the remainder of the path inside that file.
pub(crate) struct ExternalEdge {
    pub link: String,
    pub file: String,
    pub path: String,
}

impl ExternalEdge {
    /// The error for "the link resolved to a file, but the object it names is
    /// not in it" — the external counterpart of a dangling soft link.
    pub(crate) fn dangling(&self) -> crate::io::IoError {
        crate::io::IoError::DanglingLink {
            link: self.link.clone(),
            target: format!("{}::{}", self.file, self.path),
        }
    }
}

/// How a reader was opened, carried from the entry point to the per-superblock
/// constructors: the facts an external link needs later (where to resolve a
/// relative target from, and under which locking policy and intent to open
/// it) are fixed at open time and belong together.
struct Origin {
    path: PathBuf,
    locking: crate::io::locking::FileLocking,
    intent: ReadIntent,
}

/// Whether a file is read as it was last closed or as a SWMR writer may
/// still be extending it (`H5F_ACC_SWMR_READ`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadIntent {
    Read,
    SwmrRead,
}

impl ReadIntent {
    /// Hold `handle` to `eoa`, the end of allocation a version-`version`
    /// superblock records, as libhdf5 holds a file opened with this intent:
    /// a file shorter than it is refused (`H5F__super_read`,
    /// H5Fsuper.c:560-577), and so is every later read past it (`H5FD_read`,
    /// H5FDint.c:245). A SWMR reader, whose writer may not have flushed that
    /// far yet, holds only its speculative loads to it, and skips the first
    /// for a version 3 superblock.
    fn bind(self, handle: &mut FileHandle, version: u8, eoa: u64) -> IoResult<()> {
        match self {
            ReadIntent::Read => {
                handle.check_not_truncated(eoa)?;
                handle.hold_reads(eoa);
            }
            ReadIntent::SwmrRead => {
                if version < 3 {
                    handle.check_not_truncated(eoa)?;
                }
                handle.hold_loads(eoa);
            }
        }
        Ok(())
    }
}

/// Bound on how many external links one path resolution may cross, matching
/// libhdf5's `H5L_NUM_LINKS` (the `H5Pset_nlinks` default). Two files that
/// link to each other form a cycle whose every hop opens a fresh target, so it
/// is this count, not target identity, that terminates the walk.
pub(crate) const MAX_EXTERNAL_HOPS: usize = 16;

/// The metadata read attempts a SWMR reader starts with: libhdf5's
/// `H5F_SWMR_METADATA_READ_ATTEMPTS`, used when `H5Pset_metadata_read_attempts`
/// was not called.
pub(crate) const SWMR_METADATA_READ_ATTEMPTS: NonZeroU32 = NonZeroU32::new(100).unwrap();

/// The v2/v3 superblock at the start of the address space, read and decoded
/// as one load so a torn read is retried whole.
pub(crate) fn load_superblock_v2v3(handle: &FileHandle) -> IoResult<SuperblockV2V3> {
    handle.load_metadata(|| Ok(SuperblockV2V3::decode(&handle.read_at_most(0, 256)?)?))
}

/// The superblock `load` reads, with `handle` held to the end of allocation
/// it states: its version, `end_of_file_address` and `base_address` are what
/// `end` gives.
///
/// A writer that closes the file states a lower end and cuts the file there
/// next, so a file shorter than the end read is truncated only if its
/// superblock still states that end.
fn load_bound<S>(
    handle: &mut FileHandle,
    intent: ReadIntent,
    load: impl Fn(&FileHandle) -> IoResult<S>,
    end: impl Fn(&S) -> (u8, u64, u64),
) -> IoResult<S> {
    let mut refused = None;
    loop {
        let sb = load(handle)?;
        let (version, end_of_file, base) = end(&sb);
        let eoa = handle.stored_eoa(end_of_file, base);
        match intent.bind(handle, version, eoa) {
            Ok(()) => return Ok(sb),
            Err(e) if refused == Some(eoa) => return Err(e),
            Err(_) => refused = Some(eoa),
        }
        handle.refresh_read_source();
    }
}

fn load_bound_v2v3(handle: &mut FileHandle, intent: ReadIntent) -> IoResult<SuperblockV2V3> {
    load_bound(handle, intent, load_superblock_v2v3, |sb| {
        (sb.version, sb.end_of_file_address, sb.base_address)
    })
}

fn load_bound_v0v1(handle: &mut FileHandle, intent: ReadIntent) -> IoResult<SuperblockV0V1> {
    let load = |handle: &FileHandle| Ok(SuperblockV0V1::decode(&handle.read_at_most(0, 1024)?)?);
    load_bound(handle, intent, load, |sb| {
        (sb.version, sb.end_of_file_address, sb.base_address)
    })
}

/// A virtual dataset's source opened for a read
/// ([`Hdf5Reader::open_source`]): the reader holding it, its place in that
/// reader's catalog, and the view it is read through.
struct OpenSource<'a> {
    reader: &'a Hdf5Reader,
    pos: usize,
    view: ReadView,
}

impl OpenSource<'_> {
    fn info(&self) -> &DatasetReadInfo {
        &self.reader.datasets[self.pos]
    }
}

/// What path traversal produced.
enum Traversal {
    /// A path in this file, after every group hard-link alias and soft link
    /// on it was followed. `via` names the last soft link crossed, if any.
    Path {
        path: String,
        via: Option<SoftLinkRef>,
    },
    /// A component of the path is an external link, so the path leaves this
    /// file. `path` is the remainder inside `file`.
    External {
        link: String,
        file: String,
        path: String,
    },
    /// A component of the path cannot be looked up or followed, and the
    /// lookup fails with this error, as libhdf5's does: it is no link the
    /// walk read, in a group whose lookup of it reaches storage that did not
    /// read, or it is a user-defined link no handler is registered for.
    Refused(crate::io::IoError),
}

/// One rewrite a traversal step can apply to the path prefix it matched.
#[derive(Clone, Copy)]
enum Rewrite<'a> {
    /// A group hard link: continue from the group's first-walked path.
    Alias(&'a str),
    /// A soft link: continue from its value.
    Soft(&'a str),
    /// An external link: stop, the rest of the path is in another file.
    External { file: &'a str, path: &'a str },
    /// A user-defined link of this class: stop, nothing can follow it.
    UserDefined(u8),
}

/// Resolve a soft link's value against the group the link lives in, the way
/// `H5G_traverse` does: a value starting with `/` is absolute, anything else
/// is relative to that group, and each component is a step of
/// [`crate::path::components`]. The result has no leading `/`.
pub(crate) fn resolve_link_value(link_path: &str, value: &str) -> String {
    let mut components: Vec<&str> = Vec::new();
    if !value.starts_with('/') {
        // The link's own parent group is everything before its last component.
        if let Some(parent) = link_path.rsplit_once('/').map(|(p, _)| p) {
            components.extend(crate::path::components(parent));
        }
    }
    components.extend(crate::path::components(value));
    components.join("/")
}

/// Everything one discovery walk found: the objects, the link records that
/// name them, and the group metadata the lookup paths need. Carried as one
/// value so the walk has a single owner rather than a widening tuple, and so
/// every walk (link-message and symbol-table alike) fills the same fields.
/// A group [`CatalogWalk::object`] read: its header, and what the header
/// says of the group itself.
struct FoundGroup {
    header: ObjectHeader,
    format: ObjectFormat,
    facts: GroupFacts,
}

/// What a non-root group's own header says of it.
struct GroupFacts {
    attributes: ObjectAttributes,
    /// Its link storage kind and link creation-order policy.
    link_storage: (LinkStorage, CreationOrder),
}

#[derive(Default)]
struct Catalog {
    datasets: Vec<DatasetReadInfo>,
    /// Dataset-shaped objects this crate cannot read, keyed by path; the
    /// value names what stopped it. They are listed exactly like readable
    /// datasets — the name is in the file either way — and refuse typed
    /// access with that reason.
    unreadable: std::collections::BTreeMap<String, String>,
    /// Objects whose header does not load, keyed by path, the value naming
    /// why. What they are cannot be told, so a listing that tells each
    /// link's kind fails at them while a listing of names lists them.
    unloaded: std::collections::BTreeMap<String, String>,
    /// Attributes on non-root groups, keyed by group path.
    group_attributes: std::collections::HashMap<String, ObjectAttributes>,
    /// Link storage kind and link creation-order policy of non-root groups,
    /// keyed by group path.
    group_link_storage: std::collections::HashMap<String, (LinkStorage, CreationOrder)>,
    /// Every non-root group path the walk traversed into.
    group_paths: std::collections::BTreeSet<String>,
    /// Each object header the search reached, whether or not it reads.
    reached: std::collections::HashMap<u64, Reached>,
    /// Where `H5G_visit` fails, as how many objects it reached before, and
    /// why; see [`CatalogWalk::stop_at`].
    stop: Option<(usize, String)>,
    /// Group hard-link aliases: alias path → first-walked path.
    group_aliases: std::collections::HashMap<String, String>,
    /// Every link record seen, keyed by its full path (no leading `/`).
    links: std::collections::BTreeMap<String, LinkClass>,
    /// Committed (named) datatype objects, keyed by path.
    datatypes: std::collections::BTreeMap<String, CommittedDatatypeInfo>,
    /// Groups whose links the walk could not read whole, keyed by group path
    /// (no leading `/`, the root `""`). The links it did read are in `links`.
    unread: std::collections::HashMap<String, Unread>,
    /// Groups holding links this crate cannot name, keyed by group path.
    unnamed: std::collections::HashMap<String, Unnamed>,
    /// The links in `links` whose info does not build
    /// ([`LinkTarget::info_error`]), keyed the same way.
    link_info_errors: std::collections::BTreeMap<String, &'static str>,
    /// Each group's links by full path, keyed like `unread`, in the order
    /// the group lists them ([`listing_order`]).
    members: std::collections::HashMap<String, Vec<Listed>>,
    /// Of a [`WalkMode::Links`] walk, each catalogued hard link by full path
    /// and the header it names.
    hard: Vec<(String, u64)>,
}

/// How the search reached an object: in which order, as `H5G__visit_cb`
/// compares addresses before it loads the header (H5Gint.c:1067 at
/// eeba6ab8), and by which paths (no leading `/`).
struct Reached {
    order: usize,
    by: ReachedBy,
}

enum ReachedBy {
    /// First by a path of UTF-8 names, which the catalog holds it by.
    Utf8(String),
    /// First by a path holding a name that is not UTF-8, which the catalog
    /// cannot hold, then by the first of UTF-8 names to reach it, if any.
    NotUtf8(Vec<u8>, Option<String>),
}

impl Reached {
    /// The path the catalog holds the object by.
    fn path(&self) -> Option<&str> {
        match &self.by {
            ReachedBy::Utf8(path) | ReachedBy::NotUtf8(_, Some(path)) => Some(path),
            ReachedBy::NotUtf8(_, None) => None,
        }
    }

    /// The path the search reached the object by first.
    fn first(&self) -> &[u8] {
        match &self.by {
            ReachedBy::Utf8(path) => path.as_bytes(),
            ReachedBy::NotUtf8(path, _) => path,
        }
    }
}

/// Which of a group's links the walk did not read a lookup still needs, and
/// why they did not read. A name the walk did read is found before this is
/// asked; libhdf5 opens the group either way and fails only the listing and
/// the lookups that reach the part that did not read.
enum Unread {
    /// Every name: the store could not be entered (`H5G__obj_lookup`,
    /// H5Gobj.c:1056-1090), or it is compact, whose lookup scans the link
    /// messages in order and meets the bad one before it can call a later
    /// name absent (`H5G__compact_lookup`, H5Gcompact.c:443-470).
    All(String),
    /// Only the names whose search of the symbol table's B-tree reaches a
    /// part that did not read; any other name is found or absent as in a
    /// whole group. `why` is the first failure a listing meets.
    Stab { tree: StabTree, why: String },
    /// Only the names whose search of the dense name index meets a node or
    /// a record's heap object that did not read (`H5G__dense_lookup`,
    /// H5Gdense.c:510 at eeba6ab8), and why the listing fails.
    Index {
        index: NameIndex<Vec<u8>>,
        why: String,
    },
}

impl Unread {
    /// Why the group cannot be listed: the first failure the walk met.
    fn why(&self) -> &str {
        match self {
            Self::All(why) => why,
            Self::Stab { why, .. } => why,
            Self::Index { why, .. } => why,
        }
    }

    /// Why a lookup of `name`, a name the walk did not read, fails; `None`
    /// when it would not reach the part that did not read.
    fn hides(&self, name: &str) -> Option<String> {
        match self {
            Self::All(why) => Some(why.clone()),
            Self::Stab { tree, .. } => tree.lookup(name.as_bytes()).err(),
            Self::Index { index, .. } => index
                .search(
                    name.as_bytes(),
                    crate::format::dense_link::name_hash(name),
                    Vec::as_slice,
                    |_| {},
                )
                .err()
                .map(str::to_string),
        }
    }
}

/// The links of one group this crate cannot name ([`NotUtf8`]), which
/// libhdf5 lists, looks up and follows by their bytes.
#[derive(Debug, Default)]
struct Unnamed {
    /// Why the group's listing fails: the first such link the walk met.
    why: String,
    /// Those whose name is UTF-8, a soft link whose value is not, with why a
    /// lookup of the link fails.
    names: std::collections::BTreeMap<String, String>,
}

impl Unnamed {
    /// Record that the group at `prefix` holds `link`, met after those
    /// recorded before it.
    fn record(groups: &mut std::collections::HashMap<String, Self>, prefix: &str, link: &NotUtf8) {
        let why = link.why();
        let group = groups.entry(prefix.to_string()).or_default();
        if group.why.is_empty() {
            group.why.clone_from(&why);
        }
        if let Some(name) = link.soft_named() {
            group.names.insert(name.to_string(), why);
        }
    }
}

/// The error a traversal of the user-defined link `link` (no leading `/`) of
/// class `link_type` fails with. No handler is registered for any class this
/// crate holds as [`LinkClass::UserDefined`], so following one fails as
/// `H5G__traverse_ud` fails when `H5L_find_class` finds none
/// (H5Gtraverse.c:165-167), for an existence check too; the external class
/// is registered, but a value it does not unpack fails its traversal
/// (`H5L__extern_traverse`, H5Lexternal.c:124-128).
pub(crate) fn unregistered_link_error(link: &str, link_type: u8) -> crate::io::IoError {
    let link = absolute_path(link);
    crate::io::IoError::Unsupported(
        if link_type == crate::format::messages::link::LINK_TYPE_EXTERNAL {
            format!("the external link '{link}' has a value that does not unpack, so it cannot be followed")
        } else {
            format!("the link '{link}' is of user-defined class {link_type}, which has no registered handler, so it cannot be followed")
        },
    )
}

/// The error a listing of, or a lookup in, the group at `group` (no leading
/// `/`) fails with when its links could not be read whole.
fn unread_error(group: &str, why: &str) -> crate::io::IoError {
    crate::io::IoError::Unsupported(format!(
        "links of '{}' cannot be read whole: {why}",
        absolute_path(group)
    ))
}

/// The error `H5Lget_info` on the link at `path` (no leading `/`), and every
/// listing of its group, fails with when the link's info does not build.
pub(crate) fn link_info_error(path: &str, why: &str) -> crate::io::IoError {
    crate::io::IoError::Unsupported(format!(
        "the info of link '{}' cannot be built: {why}",
        absolute_path(path)
    ))
}

impl Catalog {
    /// The address→absolute-path catalog this walk implies, with `root_addr`
    /// named `/` whether or not the walk itself reached it, and every other
    /// object by the first path the walk reached it by: the walk visits as
    /// `H5G_visit` does, so that is the name `H5G_get_name_by_addr` gives it
    /// (H5Gname.c:1115, stopping at its first match :1064, at eeba6ab8).
    ///
    /// The single owner of the catalog: file open and the SWMR
    /// [`Hdf5Reader::refresh`] rescan both build it here, so a dataset that
    /// appears after open is resolvable exactly as one present at open is.
    fn object_paths(&self, root_addr: u64) -> std::collections::HashMap<u64, String> {
        let mut paths: std::collections::HashMap<u64, String> = self
            .reached
            .iter()
            .filter_map(|(&addr, reached)| Some((addr, absolute_path(reached.path()?))))
            .collect();
        paths.insert(root_addr, "/".to_string());
        paths
    }

    /// What `H5G_get_name_by_addr`'s search of the file answers beyond the
    /// catalog's paths.
    fn search(&self) -> CatalogSearch {
        CatalogSearch {
            not_utf8: self
                .reached
                .iter()
                .filter_map(|(&addr, reached)| match &reached.by {
                    ReachedBy::NotUtf8(first, _) => Some((addr, [b"/", &first[..]].concat())),
                    ReachedBy::Utf8(_) => None,
                })
                .collect(),
            stop: self.stop.as_ref().map(|(at, why)| SearchStop {
                reached: self
                    .reached
                    .iter()
                    .filter(|(_, reached)| reached.order < *at)
                    .map(|(&addr, _)| addr)
                    .collect(),
                why: why.clone(),
            }),
        }
    }
}

/// Where the search for an object's name by its address fails: what it
/// reached first, and why it went no further.
struct SearchStop {
    reached: std::collections::HashSet<u64>,
    why: String,
}

/// What the search the open walked answers where the catalog's path is not
/// its answer.
struct CatalogSearch {
    /// The objects it reaches first by a path holding a name that is not
    /// UTF-8, with that path, absolute.
    not_utf8: std::collections::HashMap<u64, Vec<u8>>,
    stop: Option<SearchStop>,
}

/// Where the catalog's entries come from.
enum Source {
    /// The file, read as lookups reach each group and object, the way
    /// `H5G_traverse` reads it.
    Disk(Box<Disk>),
    /// A write session, which places each object a read needs.
    Session(Box<Session>),
}

/// What a reader of the file itself keeps beside the catalog it fills.
///
/// Every entry of the catalog is read when a lookup first needs it and is
/// then fixed until [`Hdf5Reader::refresh`]: a link when a path names it,
/// every link of a group when a listing asks or a lookup of a name does
/// not find it whole, an object when a path names it. A group reached by
/// several hard links is held by the path the search for names reaches it
/// by first ([`Hdf5Reader::first_group_path`]), so each group has one path
/// whichever lookup reads it first.
struct Disk {
    root: u64,
    /// Held across each read into the catalog, so a group or object is read
    /// once and what one read adds is whole before a lookup looks at it.
    load: std::sync::Mutex<()>,
    /// The root group.
    root_group: HeldGroup,
    /// Each hard link the catalog holds, by full path.
    hard: FrozenMap<HardLink>,
    /// The canonical path of each group header in the catalog.
    groups: std::sync::RwLock<std::collections::HashMap<u64, String>>,
    /// Whether every group the file reaches is in the catalog.
    whole: std::sync::OnceLock<()>,
    /// `H5G_get_name_by_addr`'s search of the file, run once when asked.
    names: std::sync::OnceLock<NameSearch>,
}

impl Disk {
    /// The source of a file whose root group's header, at `root`, is
    /// `header`.
    fn new(root: u64, header: &ObjectHeader, ctx: &FormatContext) -> Self {
        Self {
            root,
            load: Default::default(),
            root_group: HeldGroup::new(header, ctx),
            hard: Default::default(),
            groups: std::sync::RwLock::new([(root, String::new())].into()),
            whole: Default::default(),
            names: Default::default(),
        }
    }

    /// The group the catalog holds by the canonical `path`.
    fn held(&self, path: &str) -> Option<&HeldGroup> {
        match path {
            "" => Some(&self.root_group),
            _ => self.hard.get(path)?.group(),
        }
    }

    fn group_path(&self, addr: u64) -> Option<String> {
        self.groups
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&addr)
            .cloned()
    }
}

/// A hard link the catalog holds.
struct HardLink {
    /// The header it names.
    addr: u64,
    /// Set once the object there is in the catalog.
    object: std::sync::OnceLock<Classified>,
}

/// What the catalog holds of the object a hard link names.
enum Classified {
    Group(Box<ClassifiedGroup>),
    Other,
}

struct ClassifiedGroup {
    facts: GroupFacts,
    /// Its links, when the catalog holds the group by the link's path.
    held: Option<HeldGroup>,
}

impl HardLink {
    fn new(addr: u64) -> Self {
        Self {
            addr,
            object: Default::default(),
        }
    }

    fn classified(&self) -> bool {
        self.object.get().is_some()
    }

    /// The group the catalog holds by this link's path.
    fn group(&self) -> Option<&HeldGroup> {
        self.found_group()?.held.as_ref()
    }

    fn found_group(&self) -> Option<&ClassifiedGroup> {
        match self.object.get()? {
            Classified::Group(group) => Some(group),
            Classified::Other => None,
        }
    }
}

/// A group the catalog holds by its canonical path: the root, or one of
/// whose hard links that path is.
struct HeldGroup {
    /// Where its links are, as the header read where the group was reached
    /// says.
    place: LinkPlace<Vec<u8>>,
    /// The local heap of its symbol table, read at the first lookup of a
    /// name (`H5G__stab_lookup`).
    heap: std::sync::OnceLock<Option<Vec<u8>>>,
    /// The name index of its dense store, opened at the first lookup of a
    /// name (`H5G__dense_lookup`).
    index: std::sync::OnceLock<Option<Box<crate::format::dense_link::DenseNameIndex>>>,
    /// Set once every link of it is in the catalog.
    loaded: std::sync::OnceLock<()>,
}

impl HeldGroup {
    fn new(header: &ObjectHeader, ctx: &FormatContext) -> Self {
        Self {
            place: LinkPlace::of(header, ctx).owned(),
            heap: Default::default(),
            index: Default::default(),
            loaded: Default::default(),
        }
    }

    fn loaded(&self) -> bool {
        self.loaded.get().is_some()
    }
}

/// What `H5G_get_name_by_addr`'s search of a file answers: the path the
/// catalog holds each object it reaches by (see [`Catalog::object_paths`]),
/// and where its answer is not that path.
struct NameSearch {
    paths: std::collections::HashMap<u64, String>,
    search: CatalogSearch,
}

/// What a write session's view keeps beside the catalog the session places.
struct Session {
    /// Object header address → absolute path, of each object the session
    /// names.
    object_paths: std::collections::HashMap<u64, String>,
    /// The names the session's search gives once a read meets a reference,
    /// `None` until then.
    names: Option<SessionNames>,
    /// Attributes on non-root groups, keyed by group path (no leading `/`).
    group_attributes: std::collections::HashMap<String, ObjectAttributes>,
    /// Link storage kind and link creation-order policy of non-root groups,
    /// keyed by group path (no leading `/`).
    group_link_storage: std::collections::HashMap<String, (LinkStorage, CreationOrder)>,
    /// Every non-root group path the walk of what the session keeps
    /// traversed into (no leading `/`).
    group_paths: std::collections::HashSet<String>,
}

/// What the search answers in the file a write session will close: the
/// path it reaches each object by first, with how many of `loads` precede
/// it, and why it stops, if it does.
pub(crate) struct SessionNames {
    /// Absolute, as bytes.
    pub(crate) names: std::collections::HashMap<u64, (Vec<u8>, usize)>,
    /// The headers the search loads, in order: each object it reaches past
    /// the root, once it has compared its address (H5Gint.c:1072 at
    /// eeba6ab8), with whether it is inside what the reopen kept by its
    /// bytes.
    pub(crate) loads: Vec<(u64, bool)>,
    pub(crate) stop: Option<String>,
}

/// The hard links of a group, by name and the address each names, in the
/// order `H5G_get_name_by_addr`'s visit takes them, and where among them it
/// fails: before the link at that position.
pub(crate) struct GroupVisit {
    pub(crate) links: Vec<(Vec<u8>, u64)>,
    pub(crate) stop: Option<(usize, String)>,
}

/// The state one catalog walk threads through every group it visits.
///
/// A group stores its children either as `Link` messages in its object header
/// (with dense overflow in a fractal heap) or in the legacy symbol-table
/// B-tree plus local heap — and *which* it uses is a property of that group
/// alone. One file mixes the two freely: writing a single link that the old
/// format cannot express (an external link, a creation-order-tracked group)
/// migrates just that group, leaving its parent and its children where they
/// were. Walking a group in the format its *parent* used therefore finds no
/// children at all and reports an empty group, which is why the two storages
/// share one walker here: [`CatalogWalk::group`] asks each object header what
/// it declares, and [`CatalogWalk::child`] is the single place a child is
/// classified, recorded and descended into.
struct CatalogWalk<'a> {
    handle: &'a FileHandle,
    meta: &'a FileMeta,
    catalog: Catalog,
    /// Object headers already descended into, keyed to the first path that
    /// reached them: a later path to the same header is a group hard link,
    /// recorded in `group_aliases` so lookups resolve through it instead of
    /// walking (and cycling) a second time.
    visited: std::collections::HashMap<u64, String>,
    mode: WalkMode,
}

/// How far a [`CatalogWalk`] goes from the group it starts at.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WalkMode {
    /// Into every group it reaches, cataloguing each object.
    Whole,
    /// That group's links, reaching each object without reading it.
    Shallow,
    /// That group's links, cataloguing each and noting the header each hard
    /// link names, reading none: what a lookup reads of one group.
    Links,
}

impl<'a> CatalogWalk<'a> {
    /// Bound group nesting on a hostile or corrupt file.
    const MAX_DEPTH: usize = 256;

    /// Start a walk at the root group's object header address, seeded so a
    /// hard link cycling back to the root is not descended into again.
    fn new(handle: &'a FileHandle, meta: &'a FileMeta, root_addr: u64) -> Self {
        let mut visited = std::collections::HashMap::new();
        visited.insert(root_addr, String::new());
        let mut catalog = Catalog::default();
        // The search names the root before it visits anything (H5Gname.c:1103).
        catalog.reached.insert(
            root_addr,
            Reached {
                order: 0,
                by: ReachedBy::Utf8(String::new()),
            },
        );
        Self {
            handle,
            meta,
            catalog,
            visited,
            mode: WalkMode::Whole,
        }
    }

    /// Records that the walk reached `addr` by `path`; whether it had not
    /// before.
    fn reach(&mut self, addr: u64, path: &[u8]) -> bool {
        let order = self.catalog.reached.len();
        let utf8 = std::str::from_utf8(path).ok().map(str::to_string);
        match self.catalog.reached.entry(addr) {
            std::collections::hash_map::Entry::Vacant(e) => {
                let by = match utf8 {
                    Some(path) => ReachedBy::Utf8(path),
                    None => ReachedBy::NotUtf8(path.to_vec(), None),
                };
                e.insert(Reached { order, by });
                true
            }
            std::collections::hash_map::Entry::Occupied(mut e) => {
                if let ReachedBy::NotUtf8(_, catalogued @ None) = &mut e.get_mut().by {
                    *catalogued = utf8;
                }
                false
            }
        }
    }

    /// `H5G_visit` fails once it has reached `at` objects, with `why`, unless
    /// it failed earlier. A group's links that do not read stop it where
    /// `H5G__obj_iterate` meets them in native order: before the first link
    /// of a compact group, whose messages it decodes into a table first
    /// (H5Gcompact.c:376 at eeba6ab8); at the record of a dense group, or
    /// the node or entry of a symbol table, that does not read
    /// (H5Gdense.c:957, H5Gnode.c:932).
    fn stop_at(&mut self, at: usize, why: impl std::fmt::Display) {
        if self.catalog.stop.as_ref().is_none_or(|(s, _)| at < *s) {
            self.catalog.stop = Some((at, why.to_string()));
        }
    }

    /// The address/length widths, which most of the walk needs and `meta`
    /// carries alongside the file's B-tree ranks and shared-message table.
    fn ctx(&self) -> &FormatContext {
        &self.meta.ctx
    }

    fn finish(self) -> Catalog {
        self.catalog
    }

    /// Record that the group at `prefix` holds `link`, which this crate
    /// cannot name; the walk goes on past it, as libhdf5's does.
    fn unnamed(&mut self, prefix: &str, link: &NotUtf8) {
        Unnamed::record(&mut self.catalog.unnamed, prefix, link);
    }

    /// Enumerate one group's children, choosing the storage from what this
    /// group's own header declares.
    ///
    /// Storage that does not read fails this group's listing and the lookups
    /// that reach it, recorded in `unread`; it does not fail the walk, as
    /// libhdf5 opens the file and the group without reading it.
    ///
    /// The catalog holds a group only by a path of UTF-8 names; the search
    /// goes through every group, whatever its path.
    fn group(&mut self, header: &ObjectHeader, prefix: &[u8], depth: usize) {
        self.links_at(&LinkPlace::of(header, self.ctx()), prefix, depth);
    }

    /// [`group`](Self::group), for the group whose header says its links
    /// are at `place`.
    fn links_at<M: AsRef<[u8]>>(&mut self, place: &LinkPlace<M>, prefix: &[u8], depth: usize) {
        if depth > Self::MAX_DEPTH {
            return;
        }
        let named = std::str::from_utf8(prefix).ok();
        let start = self.catalog.reached.len();
        let unread = match place {
            LinkPlace::Unread(why) => Some(Unread::All(why.clone())),
            LinkPlace::Dense(info) => {
                let ctx = self.meta.ctx;
                match Hdf5Reader::read_dense_links(self.handle, &ctx, info) {
                    Ok(dense) => {
                        let node = dense.index.first_unread().map(|e| e.to_string());
                        let mut node_stop = dense
                            .index
                            .walk_stop()
                            .map(|(at, why)| (at, why.to_string()));
                        let mut links = Vec::new();
                        let records: Vec<_> = dense
                            .records
                            .into_iter()
                            .map(|(hash, link)| match link {
                                Ok(link) => {
                                    let name = link.name.clone();
                                    links.push(link.utf8());
                                    (hash, Ok(name))
                                }
                                Err(e) => (hash, Err(e.to_string())),
                            })
                            .collect();
                        if let Some(prefix) = named {
                            for link in links.iter().filter_map(|l| l.as_ref().err()) {
                                self.unnamed(prefix, link);
                            }
                            self.list(prefix, info, links.iter().flatten());
                        }
                        let why = records.iter().find_map(|(_, r)| r.as_ref().err().cloned());
                        let why = why.or(node);
                        let index = NameIndex {
                            root: dense.index.root,
                            records,
                        };
                        // Only a link its own lookup finds is a link of the
                        // catalog: the bisection can compare a record that
                        // did not read before it reaches the link's own
                        // (`H5B2__locate_record`). A visit walks the records
                        // in order and looks each link up, and the search
                        // stops at the first that fails either
                        // (H5Gdense.c:957, H5Gint.c:1053 at eeba6ab8).
                        let mut links = links.into_iter();
                        for (i, (_, record)) in index.records.iter().enumerate() {
                            if let Some((_, why)) = node_stop.take_if(|(at, _)| *at == i) {
                                self.stop_at(self.catalog.reached.len(), why);
                            }
                            let link = match record {
                                Ok(_) => links.next(),
                                Err(e) => {
                                    self.stop_at(self.catalog.reached.len(), e);
                                    None
                                }
                            };
                            let Some(link) = link else {
                                continue;
                            };
                            let name = match &link {
                                Ok(link) => link.name.as_bytes(),
                                Err(link) if link.hard().is_some() => link.name(),
                                Err(_) => continue,
                            };
                            let hash = crate::format::dense_link::name_hash(name);
                            if why.is_some() {
                                let missed = match index.search(name, hash, Vec::as_slice, |_| {}) {
                                    Ok(Some(_)) => None,
                                    Ok(None) => Some("its own lookup does not find it"),
                                    Err(e) => Some(e),
                                };
                                if let Some(e) = missed {
                                    self.stop_at(self.catalog.reached.len(), e);
                                    continue;
                                }
                            }
                            self.step(prefix, link, depth);
                        }
                        if let Some((_, why)) = node_stop {
                            self.stop_at(self.catalog.reached.len(), why);
                        }
                        why.map(|why| Unread::Index { index, why })
                    }
                    Err(e) => Some(Unread::All(e.to_string())),
                }
            }
            LinkPlace::Compact(info, messages) => {
                let mut links = Vec::new();
                let mut unread = None;
                for m in messages {
                    match decode_link(m.as_ref(), self.ctx()) {
                        Ok((link, _)) => links.push(link.utf8()),
                        Err(e) => {
                            unread = Some(Unread::All(e.to_string()));
                            break;
                        }
                    }
                }
                if let Some(prefix) = named {
                    for link in links.iter().filter_map(|l| l.as_ref().err()) {
                        self.unnamed(prefix, link);
                    }
                    self.list(prefix, info, links.iter().flatten());
                }
                for link in links {
                    self.step(prefix, link, depth);
                }
                unread
            }
            &LinkPlace::SymbolTable(btree_addr, heap_addr) => {
                if btree_addr != UNDEF_ADDR && heap_addr != UNDEF_ADDR {
                    self.btree(btree_addr, heap_addr, prefix, depth)
                } else {
                    None
                }
            }
        };
        if let Some(unread) = unread {
            if let Unread::All(why) = &unread {
                self.stop_at(start, why);
            }
            if let Some(prefix) = named {
                self.catalog.unread.insert(prefix.to_string(), unread);
            }
        }
    }

    /// One link of a group whose children are link messages or dense links:
    /// catalogued when its path is UTF-8, and a step of the search when it
    /// is a hard link.
    fn step(&mut self, prefix: &[u8], link: Result<LinkMessage, NotUtf8>, depth: usize) {
        let (name, addr) = match (std::str::from_utf8(prefix), link) {
            (Ok(prefix), Ok(link)) => return self.link(link, prefix, depth),
            (_, Ok(link)) => match link.target {
                LinkTarget::Hard { address } => (link.name.into_bytes(), address),
                _ => return,
            },
            (_, Err(link)) => match link.hard() {
                Some(address) => (link.name().to_vec(), address),
                None => return,
            },
        };
        self.search_child(join_bytes(prefix, &name), addr, depth);
    }

    /// Record one link of a group whose children are link messages or dense
    /// links.
    fn link(&mut self, link: LinkMessage, prefix: &str, depth: usize) {
        let full_name = join_path(prefix, &link.name);
        // Every link is a listing entry whatever it points at; only a hard
        // link names an object in this file to descend into.
        self.catalog
            .links
            .insert(full_name.clone(), LinkClass::from_target(&link.target));
        if let Some(why) = link.target.info_error() {
            self.catalog.link_info_errors.insert(full_name.clone(), why);
        }
        if let LinkTarget::Hard { address } = link.target {
            self.child(full_name, address, depth);
        }
    }

    /// Record the order a group with a link info message lists `links` in.
    fn list<'l>(
        &mut self,
        prefix: &str,
        info: &LinkInfoMessage,
        links: impl Iterator<Item = &'l LinkMessage>,
    ) {
        let mut listed: Vec<&LinkMessage> = links.collect();
        listing_order(&mut listed, info);
        let listed = listed
            .iter()
            .map(|l| Listed {
                path: join_path(prefix, &l.name),
                object: match l.target {
                    LinkTarget::Hard { address } => Some(address),
                    _ => None,
                },
            })
            .collect();
        self.catalog.members.insert(prefix.to_string(), listed);
    }

    /// Enumerate a group that stores its children in a symbol-table B-tree
    /// plus local heap, returning what of it did not read. A local heap or
    /// root node that does not read fails every lookup, as
    /// `H5G__stab_lookup` reads both before anything else
    /// (H5Gstab.c:790-826). The group lists every entry, while only an entry
    /// its own lookup finds is a link of the catalog: the search can be led
    /// past it by a key (`H5B_find`), or meet an entry that does not read
    /// before it (`H5G__node_found`).
    fn btree(
        &mut self,
        btree_addr: u64,
        heap_addr: u64,
        prefix: &[u8],
        depth: usize,
    ) -> Option<Unread> {
        let tree =
            match crate::io::symbol_table_io::load_local_heap(self.handle, self.ctx(), heap_addr)
                .and_then(|(_, heap)| StabTree::read(self.handle, self.meta, btree_addr, heap))
            {
                Ok(tree) => tree,
                Err(e) => return Some(Unread::All(e.to_string())),
            };
        // The search for a name by address visits the tree in order and
        // fails at the first node or entry that does not read
        // (H5Gnode.c:919-934 at eeba6ab8).
        for leaf in tree.leaves() {
            let leaf = match leaf {
                Ok(leaf) => leaf,
                Err(why) => {
                    self.stop_at(self.catalog.reached.len(), why);
                    continue;
                }
            };
            for (i, entry) in leaf.entries.iter().enumerate() {
                let (name, value) = match entry_link(tree.heap(), entry) {
                    Ok(link) => link,
                    Err(why) => {
                        self.stop_at(self.catalog.reached.len(), why);
                        continue;
                    }
                };
                let hard = value.is_none().then_some(entry.obj_header_addr);
                let catalogued = match std::str::from_utf8(prefix) {
                    Ok(prefix) => match stab_link(name, value, entry.obj_header_addr) {
                        Ok(LinkMessage { name, target, .. }) => {
                            let full_name = join_path(prefix, &name);
                            self.catalog
                                .members
                                .entry(prefix.to_string())
                                .or_default()
                                .push(Listed {
                                    path: full_name.clone(),
                                    object: hard,
                                });
                            Some((full_name, target))
                        }
                        Err(link) => {
                            self.unnamed(prefix, &link);
                            None
                        }
                    },
                    Err(_) => None,
                };
                if !tree.finds(leaf, i, name) {
                    // A visit looks each hard link up by its name before it
                    // goes on (H5Gint.c:1053 at eeba6ab8).
                    if hard.is_some() {
                        let why = tree.lookup(name).err();
                        self.stop_at(
                            self.catalog.reached.len(),
                            why.as_deref().unwrap_or("its own lookup does not find it"),
                        );
                    }
                    continue;
                }
                match (catalogued, hard) {
                    (Some((full_name, target)), hard) => {
                        self.stab_found(full_name, target, hard, depth);
                    }
                    (None, Some(addr)) => self.search_child(join_bytes(prefix, name), addr, depth),
                    (None, None) => {}
                }
            }
        }
        let why = tree.why()?;
        Some(Unread::Stab { tree, why })
    }

    /// Record the link at `full_name` of a symbol-table entry its own lookup
    /// finds: its `target`, and `hard`, the header it names when it is a hard
    /// link.
    fn stab_found(
        &mut self,
        full_name: String,
        target: LinkTarget,
        hard: Option<u64>,
        depth: usize,
    ) {
        match (target, hard) {
            (LinkTarget::Soft { target }, _) => {
                self.catalog
                    .links
                    .insert(full_name, LinkClass::Soft { path: target });
            }
            (_, Some(addr)) => {
                self.catalog
                    .links
                    .insert(full_name.clone(), LinkClass::Hard);
                self.child(full_name, addr, depth);
            }
            _ => {}
        }
    }

    /// Record one child of a group and, when it is itself a group, descend.
    ///
    /// Both storages end here, so a child is classified, catalogued and
    /// cycle-guarded the same way whichever way its name was found.
    fn child(&mut self, full_name: String, addr: u64, depth: usize) {
        if self.mode == WalkMode::Links {
            self.catalog.hard.push((full_name, addr));
            return;
        }
        // The entry names an object, so the object is in the listing whatever
        // comes of reading it: a header that does not decode (a stale link
        // left by a deletion, say) is reported against this name, never
        // dropped from it.
        let first = self.reach(addr, full_name.as_bytes());
        if self.mode == WalkMode::Shallow {
            return;
        }
        let Some(found) = self.object(&full_name, addr, first) else {
            return;
        };
        self.record_group(&full_name, found.facts);
        // Descend at most once per object header (cycle guard); a second path
        // to it is a group hard link — record the alias for lookups instead.
        if let Some(first) = self.visited.get(&addr) {
            let first = first.clone();
            self.catalog.group_aliases.insert(full_name, first);
            return;
        }
        self.visited.insert(addr, full_name.clone());
        self.group(&found.header, full_name.as_bytes(), depth + 1);
    }

    /// Read and catalog the object at `addr` that `full_name` names; its
    /// header when it is a group. `first` is whether the search reached it
    /// first here.
    fn object(&mut self, full_name: &str, addr: u64, first: bool) -> Option<FoundGroup> {
        let full_name = full_name.to_string();
        let (header, format) =
            match Hdf5Reader::read_object_header_full(self.handle, self.meta, addr) {
                Ok(h) => h,
                Err(e) => {
                    // Named before its header loads (H5Gint.c:1072).
                    if first {
                        self.stop_at(self.catalog.reached.len(), &e);
                    }
                    self.catalog
                        .unloaded
                        .insert(full_name, format!("its object header does not decode: {e}"));
                    return None;
                }
            };
        match Hdf5Reader::classify_object(self.handle, &header, format, self.meta, &full_name, addr)
        {
            ObjectKind::Dataset(info) => {
                self.alias_if_named(&full_name, addr);
                self.catalog.datasets.push(*info);
                return None;
            }
            ObjectKind::UnreadableDataset(why) => {
                self.catalog.unreadable.insert(full_name, why);
                return None;
            }
            // A committed (named) datatype is neither a group nor a dataset,
            // so it must not be recorded as either; the link record above
            // already carries its name.
            ObjectKind::CommittedDatatype(info) => {
                self.catalog.datatypes.insert(full_name, *info);
                return None;
            }
            ObjectKind::Unknown => return None,
            ObjectKind::Group => {}
        }

        // Group attributes come through the shared collector, which carries
        // a per-attribute failure as an entry naming it: a group whose
        // attribute did not decode must not come back as a group with one
        // fewer attribute. Taken even for a group with none: they also carry
        // the header's own creation-order and storage facts.
        let facts = GroupFacts {
            attributes: collect_object_attributes(self.handle, self.meta, &header, format, addr),
            link_storage: describe_link_storage(&header, &self.meta.ctx),
        };
        Some(FoundGroup {
            header,
            format,
            facts,
        })
    }

    /// Records the group at `full_name`, from the link that names it: before
    /// the cycle check, so a hard-link alias of an already-visited group
    /// still appears, whether or not it holds datasets or attributes.
    fn record_group(&mut self, full_name: &str, facts: GroupFacts) {
        self.catalog.group_paths.insert(full_name.to_string());
        self.catalog
            .group_attributes
            .insert(full_name.to_string(), facts.attributes);
        self.catalog
            .group_link_storage
            .insert(full_name.to_string(), facts.link_storage);
    }

    /// A step of the search by `path`, which holds a name that is not UTF-8
    /// and so names nothing in the catalog: the object is reached and, the
    /// first time, loaded, and a group's links visited, as `H5G__visit_cb`
    /// does (H5Gint.c:1048-1124 at eeba6ab8).
    fn search_child(&mut self, path: Vec<u8>, addr: u64, depth: usize) {
        if self.mode == WalkMode::Links
            || !self.reach(addr, &path)
            || self.mode == WalkMode::Shallow
        {
            return;
        }
        match Hdf5Reader::read_object_header_full(self.handle, self.meta, addr) {
            Err(e) => self.stop_at(self.catalog.reached.len(), &e),
            Ok((header, _)) => {
                if ObjectClass::of(&header) == Some(ObjectClass::Group) {
                    self.group(&header, &path, depth + 1);
                }
            }
        }
    }

    /// A walk seeded with the datasets a write session names reads those
    /// through the session's path: only a group is ever named otherwise.
    fn alias_if_named(&mut self, full_name: &str, addr: u64) {
        if let Some(first) = self.visited.get(&addr) {
            self.catalog
                .group_aliases
                .insert(full_name.to_string(), first.clone());
        }
    }
}

/// [`Hdf5Reader::group_listings`].
pub(crate) type GroupListings =
    std::collections::HashMap<u64, Vec<(String, MemberKind, Option<u64>)>>;

/// One link of a group's listing: its full path (no leading `/`) and, for a
/// hard link, the object header address it names.
struct Listed {
    path: String,
    object: Option<u64>,
}

/// Put a group's links in the order `H5Literate` lists them by the index
/// h5py picks: creation order where the group tracks it, by name otherwise
/// (`H5G__link_sort_table`, H5Glink.c:449 at eeba6ab8). A symbol table
/// lists in B-tree order, which is name order, as walked.
fn listing_order(links: &mut [&LinkMessage], info: &LinkInfoMessage) {
    if info.max_creation_order.is_some() {
        links.sort_by_key(|l| l.creation_order.unwrap_or(0));
    } else {
        links.sort_by(|a, b| a.name.cmp(&b.name));
    }
}

/// Join a group path prefix and a child name, with no leading `/` on a
/// root-level name.
fn join_path(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{}/{}", prefix, name)
    }
}

/// What `H5G_get_name_by_addr` answers for an object its search names by
/// the absolute `path`: libhdf5 gives the bytes, which this crate gives only
/// when they are UTF-8.
fn searched_name(path: &[u8]) -> crate::format::reference::TargetPath {
    use crate::format::reference::TargetPath;
    match std::str::from_utf8(path) {
        Ok(path) => TargetPath::Named(path.to_string()),
        Err(_) => TargetPath::SearchFailed(format!(
            "the search names it by '{}', which is not UTF-8",
            path.escape_ascii()
        )),
    }
}

/// [`join_path`] for names that need not be UTF-8.
fn join_bytes(prefix: &[u8], name: &[u8]) -> Vec<u8> {
    if prefix.is_empty() {
        name.to_vec()
    } else {
        [prefix, b"/", name].concat()
    }
}

/// Where an object's attributes are, decided as `H5O__attr_iterate_real`
/// decides it: in a version-2 header whose attribute info names a heap, that
/// heap alone; otherwise the attribute messages. A version-1 header's
/// attribute info is never read.
pub(crate) enum AttrForm {
    Dense(AttributeInfoMessage),
    Compact,
}

impl AttrForm {
    pub(crate) fn of(
        header: &ObjectHeader,
        format: ObjectFormat,
        ctx: &FormatContext,
    ) -> crate::format::FormatResult<Self> {
        let info = match format {
            ObjectFormat::Legacy => None,
            ObjectFormat::Modern => header.messages.iter().find(|m| m.msg_type == MSG_ATTR_INFO),
        };
        let Some(m) = info else {
            return Ok(Self::Compact);
        };
        let (info, _) = AttributeInfoMessage::decode(&m.data, ctx)?;
        Ok(if info.is_dense() {
            Self::Dense(info)
        } else {
            Self::Compact
        })
    }
}

/// Where a group's links are, decided as `H5G__obj_iterate` decides it: from
/// its link info message alone. A message of another store is never read.
pub(crate) enum LinkForm {
    /// The fractal heap the link info names; any link message is not a link.
    Dense(LinkInfoMessage),
    /// The link messages beside the link info.
    Compact(LinkInfoMessage),
    /// No link info message: the symbol table; any link message is not a link.
    SymbolTable,
}

impl LinkForm {
    pub(crate) fn of(
        header: &ObjectHeader,
        ctx: &FormatContext,
    ) -> crate::format::FormatResult<Self> {
        let Some(m) = header.messages.iter().find(|m| m.msg_type == MSG_LINK_INFO) else {
            return Ok(Self::SymbolTable);
        };
        let (info, _) = LinkInfoMessage::decode(&m.data, ctx)?;
        Ok(if info.is_dense() {
            Self::Dense(info)
        } else {
            Self::Compact(info)
        })
    }
}

/// Where a group's links are, as its header says: all a read of them needs
/// of the header. `M` holds a link message's bytes.
enum LinkPlace<M> {
    /// Nowhere a read reaches: the link info message does not decode.
    Unread(String),
    /// In the fractal heap this link info names.
    Dense(LinkInfoMessage),
    /// In these link messages, beside this link info.
    Compact(LinkInfoMessage, Vec<M>),
    /// In the symbol table whose B-tree and local heap are at these
    /// addresses; the pair a parent's entry caches for the group is never
    /// read, as `H5G__stab_lookup_cb` never reads it.
    SymbolTable(u64, u64),
}

impl<'h> LinkPlace<&'h [u8]> {
    fn of(header: &'h ObjectHeader, ctx: &FormatContext) -> Self {
        match LinkForm::of(header, ctx) {
            Err(e) => Self::Unread(e.to_string()),
            Ok(LinkForm::Dense(info)) => Self::Dense(info),
            Ok(LinkForm::Compact(info)) => Self::Compact(
                info,
                header
                    .read_messages()
                    .filter(|m| m.msg_type == MSG_LINK)
                    .map(|m| m.data.as_slice())
                    .collect(),
            ),
            Ok(LinkForm::SymbolTable) => {
                let (btree, heap) = Hdf5Reader::stab_from_header(header, ctx);
                Self::SymbolTable(btree, heap)
            }
        }
    }

    fn owned(self) -> LinkPlace<Vec<u8>> {
        match self {
            Self::Unread(why) => LinkPlace::Unread(why),
            Self::Dense(info) => LinkPlace::Dense(info),
            Self::Compact(info, messages) => {
                LinkPlace::Compact(info, messages.into_iter().map(<[u8]>::to_vec).collect())
            }
            Self::SymbolTable(btree, heap) => LinkPlace::SymbolTable(btree, heap),
        }
    }
}

/// The link a symbol-table entry named `name` stands for, its soft link
/// value `value` or its object header address `addr`.
fn stab_link(name: &[u8], value: Option<&[u8]>, addr: u64) -> Result<LinkMessage, NotUtf8> {
    let target = match value {
        None => Ok(LinkTarget::Hard { address: addr }),
        Some(value) => soft_target(value.to_vec()),
    };
    StoredLink::entry(name.to_vec(), target).utf8()
}

/// A group's own link storage kind and link creation-order policy — h5py's
/// `link_storage_str` and `get_link_creation_order()`, computed together
/// because both read the same `Link Info` message.
fn describe_link_storage(
    header: &ObjectHeader,
    ctx: &FormatContext,
) -> (LinkStorage, CreationOrder) {
    match LinkForm::of(header, ctx) {
        Ok(LinkForm::Dense(info)) => return (LinkStorage::Dense, info.creation_order()),
        Ok(LinkForm::Compact(info)) => return (LinkStorage::Compact, info.creation_order()),
        Err(_) => return (LinkStorage::Compact, CreationOrder::Untracked),
        Ok(LinkForm::SymbolTable) => {}
    }
    // Creation order is always untracked here — the pre-1.8 format predates
    // the feature, and 1.8+ never tracks creation order without also
    // converting to link storage.
    let (btree_addr, heap_addr) = Hdf5Reader::stab_from_header(header, ctx);
    let storage = if btree_addr != UNDEF_ADDR && heap_addr != UNDEF_ADDR {
        LinkStorage::SymbolTable
    } else {
        // A root header with neither message; a child with neither is not
        // classified a group.
        LinkStorage::Compact
    };
    (storage, CreationOrder::Untracked)
}

/// What an object header describes.
///
/// libhdf5 decides an object's class from *which* messages the header holds
/// (`H5O_obj_class`) and only then reads their contents; the two questions are
/// separate, and answering them with one `Option<DatasetReadInfo>` is what let
/// a dataset whose datatype this crate cannot decode leave the catalog as if
/// the file did not contain it. Each outcome now has its own name, so no
/// caller can turn "unreadable" back into "absent".
enum ObjectKind {
    /// A dataset whose every message the payload depends on decoded.
    Dataset(Box<DatasetReadInfo>),
    /// A dataset whose payload depends on a message this crate cannot decode,
    /// or that has no layout. The string names what stopped it and reaches
    /// the caller of any typed access to the name.
    UnreadableDataset(String),
    Group,
    CommittedDatatype(Box<CommittedDatatypeInfo>),
    /// An object libhdf5 cannot determine the type of, and so opens as
    /// nothing; only its link is listed.
    Unknown,
}

/// What an object is, decided as `H5O__obj_class_real` decides it: by which
/// messages its header holds, tried group first, then dataset, then named
/// datatype. The one authority, for a file being read and one being appended
/// to alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectClass {
    /// A symbol table or link info message (`H5O__group_isa`), whatever else
    /// the header holds.
    Group,
    /// A datatype and a dataspace message (`H5O__dset_isa`).
    Dataset,
    /// A datatype message (`H5O__dtype_isa`).
    Datatype,
}

impl ObjectClass {
    /// `None` is libhdf5's "unable to determine object type".
    pub(crate) fn of(header: &ObjectHeader) -> Option<Self> {
        let present = |t: u16| header.messages.iter().any(|m| m.msg_type == t);
        if present(MSG_SYMBOL_TABLE) || present(MSG_LINK_INFO) {
            Some(Self::Group)
        } else if present(MSG_DATATYPE) && present(MSG_DATASPACE) {
            Some(Self::Dataset)
        } else if present(MSG_DATATYPE) {
            Some(Self::Datatype)
        } else {
            None
        }
    }
}

/// A committed (named) datatype as read from its own object header.
///
/// `H5Tcommit` gives a type a name and a place in the file; every dataset and
/// attribute built on it then stores a reference to this object rather than a
/// copy of the type. It is a third kind of object beside groups and datasets,
/// and classifying it as neither is what left its name in the file with
/// nothing behind it.
#[derive(Debug, Clone)]
pub struct CommittedDatatypeInfo {
    /// The type this object commits, or what stopped it from decoding. The
    /// object is in the listing either way, exactly as an unreadable dataset
    /// is: the name is in the file whether or not this crate can read what it
    /// names.
    datatype: Result<DatatypeMessage, String>,
    /// Attributes attached to the committed datatype itself.
    attributes: ObjectAttributes,
    /// Its object header's address, whichever of its paths this entry is.
    addr: u64,
}

impl CommittedDatatypeInfo {
    /// The committed type, or the reason it cannot be read.
    pub fn datatype(&self) -> Result<&DatatypeMessage, &str> {
        self.datatype.as_ref().map_err(String::as_str)
    }

    /// The attributes attached to the committed datatype.
    pub fn attributes(&self) -> &ObjectAttributes {
        &self.attributes
    }

    /// This type with `attributes` in place of what its header holds.
    pub(crate) fn with_attributes(self, attributes: ObjectAttributes) -> Self {
        Self { attributes, ..self }
    }
}

/// An attribute and the reader of the file it was read from, which a
/// variable-length or reference value's addresses point into.
#[derive(Clone, Copy)]
pub struct FileAttr<'r> {
    root: &'r Hdf5Reader,
    owner: &'r Hdf5Reader,
    message: &'r AttributeMessage,
}

impl<'r> FileAttr<'r> {
    pub fn message(self) -> &'r AttributeMessage {
        self.message
    }

    /// The value as a string, a variable-length one (h5py's default)
    /// resolved through the global heap.
    pub fn string_value(self) -> IoResult<String> {
        self.owner.attr_string_value(self.message)
    }

    /// The value's variable-length elements, each resolved through the
    /// global heap to its object's bytes.
    pub(crate) fn vlen_objects(self) -> IoResult<Vec<Vec<u8>>> {
        let count = self.message.dataspace.element_count().unwrap_or(u64::MAX);
        let count = usize::try_from(count).unwrap_or(usize::MAX);
        self.owner
            .vlen_objects_in(&self.message.data, count, &self.message.name)
    }

    /// The value as reference elements.
    pub fn references(self) -> IoResult<Vec<Reference>> {
        self.owner
            .decode_references(self.root, &self.message.datatype, &self.message.data)
    }
}

/// A dataset [`Hdf5Reader::locate`] found: its place in the file that holds
/// it, and the reader the lookup began at. Every file a read of it crosses
/// into is opened through that reader's store, so a file the session reaches
/// by any route is the one reader `H5F__sfile_search` would share.
#[derive(Clone, Copy)]
pub(crate) struct Located<'a> {
    root: &'a Hdf5Reader,
    owner: &'a Hdf5Reader,
    pos: usize,
}

impl<'a> Located<'a> {
    pub(crate) fn info(&self) -> &'a DatasetReadInfo {
        &self.owner.datasets[self.pos]
    }

    /// [`info`](Self::info), for a use by name that `H5Dopen` stands
    /// behind: refused where the open is.
    pub(crate) fn opened_info(&self) -> IoResult<&'a DatasetReadInfo> {
        self.owner.open_in_force(self.pos)?;
        Ok(self.info())
    }

    pub(crate) fn read_view(&self) -> IoResult<ReadView> {
        self.owner.read_view(self.root, self.pos)
    }

    pub(crate) fn read_raw(&self, view: &ReadView) -> IoResult<Vec<u8>> {
        self.owner.read_dataset_raw_at(self.root, self.pos, view)
    }

    pub(crate) fn read_raw_into(
        &self,
        view: &ReadView,
        out: &mut [MaybeUninit<u8>],
        dst: ReadDst,
    ) -> IoResult<()> {
        self.owner
            .read_dataset_raw_into_at(self.root, self.pos, view, out, dst)
    }

    pub(crate) fn read_slice(
        &self,
        view: &ReadView,
        starts: &[u64],
        counts: &[u64],
    ) -> IoResult<Vec<u8>> {
        self.owner
            .read_slice_at(self.root, self.pos, view, starts, counts)
    }

    pub(crate) fn read_slice_into(
        &self,
        view: &ReadView,
        starts: &[u64],
        counts: &[u64],
        out: &mut [MaybeUninit<u8>],
        dst: ReadDst,
    ) -> IoResult<()> {
        let sel = SliceRead {
            origin: self.root,
            view,
            starts,
            counts,
            depth: 0,
            dst,
        };
        self.owner.read_slice_into_at(self.pos, &sel, out)
    }

    /// [`read_raw_into`](Self::read_raw_into) with `out` holding the elements
    /// as `mem`, as `H5Dread` with that memory type fills it.
    pub(crate) fn read_raw_into_as(
        &self,
        view: &ReadView,
        mem: &DatatypeMessage,
        out: &mut [MaybeUninit<u8>],
    ) -> IoResult<()> {
        self.owner
            .read_dataset_raw_into_as_at(self.root, self.pos, view, mem, out)
    }

    /// [`read_slice_into`](Self::read_slice_into) with `out` holding the
    /// elements as `mem`, as `H5Dread` with that memory type fills it.
    pub(crate) fn read_slice_into_as(
        &self,
        view: &ReadView,
        starts: &[u64],
        counts: &[u64],
        mem: &DatatypeMessage,
        out: &mut [MaybeUninit<u8>],
    ) -> IoResult<()> {
        let sel = SliceRead {
            origin: self.root,
            view,
            starts,
            counts,
            depth: 0,
            dst: ReadDst::Fresh,
        };
        self.owner.read_slice_into_as_at(self.pos, &sel, mem, out)
    }

    pub(crate) fn read_hyperslab_into(
        &self,
        view: &ReadView,
        hyperslab: &RegularHyperslab,
        out: &mut [MaybeUninit<u8>],
    ) -> IoResult<()> {
        self.owner
            .read_hyperslab_into_at(self.root, self.pos, view, hyperslab, out)
    }

    pub(crate) fn read_points_into(
        &self,
        view: &ReadView,
        points: &[Vec<u64>],
        out: &mut [MaybeUninit<u8>],
        dst: ReadDst,
    ) -> IoResult<()> {
        self.owner
            .read_points_into_at(self.root, self.pos, view, points, out, dst)
    }

    pub(crate) fn read_vlen_objects(&self, view: &ReadView) -> IoResult<Vec<Vec<u8>>> {
        self.owner.read_vlen_objects_at(self.root, self.pos, view)
    }

    /// [`read_vlen_objects`](Self::read_vlen_objects) of the elements a
    /// hyperslab selects, in row-major order.
    pub(crate) fn read_vlen_objects_slice(
        &self,
        view: &ReadView,
        starts: &[u64],
        counts: &[u64],
    ) -> IoResult<Vec<Vec<u8>>> {
        let raw = self.read_slice(view, starts, counts)?;
        let count = raw.len() / vlen_reference_size(&self.owner.meta.ctx).max(1);
        self.owner.vlen_objects_in(&raw, count, &self.info().name)
    }

    fn read_references(&self, view: &ReadView) -> IoResult<Vec<Reference>> {
        let raw = self.read_raw(view)?;
        self.owner
            .decode_references(self.root, &self.info().datatype, &raw)
    }
}

/// Everything the superblock extension object header contributes to the
/// file-level view.
///
/// `H5Fsuper.c::H5F__super_read` opens this header immediately after decoding
/// the superblock, before any user object is reachable, so every message here
/// is in force for the first metadata decode that follows.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SuperblockExtension {
    /// Shared Message Table message (0x000F): where the SOHM master table is.
    pub shared_message_table: Option<SharedMessageTableMessage>,
    /// v1 B-tree "K" values message (0x0013): non-default split ranks.
    pub btree_k: Option<BtreeKMessage>,
    /// Driver info message (0x0014).
    pub driver_info: Option<DriverInfoMessage>,
    /// File space info message (0x0017): allocation strategy, page size, and
    /// the persisted free-space manager addresses.
    pub file_space_info: Option<FileSpaceInfoMessage>,
}

/// One dataset's caches against its chunk index: the index blocks lookups
/// decoded, and the chunk images reads decoded from what those blocks named.
///
/// Both answer only for the index they were read through, so they hang under
/// the catalog entry beside that index's address ([`DatasetTable`]) and go
/// with it.
///
/// Shared by concurrent reads of one dataset: the index blocks are locked for
/// the length of one read's lookups, the images per get or keep. A poisoned
/// lock degrades to "no cache", never a failed read.
#[derive(Default)]
pub(crate) struct ChunkIndexCache {
    blocks: std::sync::Mutex<BlockCache>,
    images: ChunkImageCache,
}

impl ChunkIndexCache {
    /// Run `f` against the held index blocks, or against an empty set that
    /// is thrown away after when the lock is poisoned.
    fn with_blocks<R>(&self, f: impl FnOnce(&mut BlockCache) -> R) -> R {
        match self.blocks.lock() {
            Ok(mut blocks) => f(&mut blocks),
            Err(_) => f(&mut BlockCache::default()),
        }
    }
}

/// The stored bytes one cached chunk image was decoded from: the chunk's file
/// address, the byte count the read asked for at it, and the per-chunk filter
/// mask the pipeline ran under.
///
/// An image is the decode of exactly these three, so an entry cannot answer
/// for a chunk stored somewhere else, read at another length, or filtered
/// through another mask — the key carries the whole of what the image depends
/// on apart from the pipeline, which belongs to the catalog entry this cache
/// hangs under.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ChunkImageKey {
    addr: u64,
    len: usize,
    mask: u32,
}

/// Bytes of decompressed chunk images one dataset keeps — libhdf5's
/// `H5D_CHUNK_CACHE_NBYTES_DEF`, the default `rdcc` size every dataset gets
/// there, so a comparison against it is a comparison of like for like.
const CHUNK_CACHE_BYTES: usize = 1024 * 1024;

/// Images one dataset keeps at once — libhdf5's `H5D_CHUNK_CACHE_NSLOTS_DEF`.
/// The byte budget is the real bound; this one keeps a dataset of very small
/// chunks from filling the budget with thousands of entries, which is also
/// what bounds the least-recently-used scan below.
const CHUNK_CACHE_SLOTS: usize = 521;

/// Decompressed chunk images, kept for the next read that wants the same
/// chunk.
///
/// Four consecutive 64 KiB slices of a 256 KiB deflated chunk are four reads
/// of one chunk; without a cache each inflates it whole and throws away three
/// quarters. libhdf5 gives every dataset a raw-data chunk cache for exactly
/// this (`H5D__chunk_lock`, `rdcc`), which is why a row-at-a-time walk of a
/// compressed dataset costs it one inflate per chunk rather than one per row.
///
/// MUST NOT outlive the index the images were named by, and is therefore a
/// field of [`ChunkIndexCache`], beside that index's decoded blocks:
/// everything that drops them — a change of index address, and the table
/// rebuild a SWMR refresh does — drops the images with them. There is no
/// second lifetime to keep in step.
///
/// A read hands over an image only for a chunk it did not consume
/// ([`ChunkPlacement::leaves_chunk_unconsumed`]), so a whole-dataset read,
/// which takes every chunk entire and can never want one twice, never touches
/// the cache at all. [`ChunkImageCacheState::insert`] is the sole owner of
/// what the cache holds: what fits the budget, and what is evicted to keep it
/// fitting. Everything above it may offer an image; only it decides.
#[derive(Default)]
struct ChunkImageCache {
    /// Interior mutability because placement offers images through a shared
    /// borrow of it.
    /// A poisoned lock degrades to "no cache", never a failed read.
    state: std::sync::Mutex<ChunkImageCacheState>,
}

#[derive(Default)]
struct ChunkImageCacheState {
    /// Key → (last-use stamp, image).
    images: std::collections::HashMap<ChunkImageKey, (u64, std::sync::Arc<Vec<u8>>)>,
    /// Summed `images` lengths, against [`CHUNK_CACHE_BYTES`].
    bytes: usize,
    /// Monotonic use counter; the smallest stamp is the eviction victim.
    clock: u64,
}

impl ChunkImageCache {
    /// The image cached for `key`, if one is held.
    fn get(&self, key: &ChunkImageKey) -> Option<std::sync::Arc<Vec<u8>>> {
        let mut state = self.state.lock().ok()?;
        state.clock += 1;
        let clock = state.clock;
        let (stamp, image) = state.images.get_mut(key)?;
        *stamp = clock;
        Some(std::sync::Arc::clone(image))
    }

    /// How many images are held. A poisoned lock holds none it could serve.
    #[cfg(test)]
    fn held(&self) -> usize {
        self.state.lock().map(|s| s.images.len()).unwrap_or(0)
    }

    /// Keep `image` as the decode of `key`, and hand it back shared.
    fn keep(&self, key: ChunkImageKey, image: Vec<u8>) -> std::sync::Arc<Vec<u8>> {
        let image = std::sync::Arc::new(image);
        if let Ok(mut state) = self.state.lock() {
            state.insert(key, std::sync::Arc::clone(&image));
        }
        image
    }
}

impl ChunkImageCacheState {
    /// Add one image, then evict least-recently-used entries until the cache
    /// is inside both bounds again.
    ///
    /// An image over the byte budget is refused outright rather than evicting
    /// everything to hold it, so the entry just inserted — which carries the
    /// newest stamp and is therefore the last one eviction would reach — is
    /// never the entry evicted.
    fn insert(&mut self, key: ChunkImageKey, image: std::sync::Arc<Vec<u8>>) {
        let len = image.len();
        if len > CHUNK_CACHE_BYTES {
            return;
        }
        self.clock += 1;
        if let Some((_, old)) = self.images.insert(key, (self.clock, image)) {
            self.bytes -= old.len();
        }
        self.bytes += len;
        while self.bytes > CHUNK_CACHE_BYTES || self.images.len() > CHUNK_CACHE_SLOTS {
            let Some(victim) = self
                .images
                .iter()
                .min_by_key(|(_, (stamp, _))| *stamp)
                .map(|(k, _)| *k)
            else {
                break;
            };
            if let Some((_, old)) = self.images.remove(&victim) {
                self.bytes -= old.len();
            }
        }
    }
}

/// The reader's dataset catalog, and the one place what reads derive from a
/// catalog entry lives: its chunk-index cache and its virtual mapping plan.
///
/// A [`ChunkIndexCache`] or [`VirtualPlan`] MUST describe the file exactly as
/// the catalog entry beside it does, and a chunk-index cache MUST NOT be
/// handed out for an index address other than the one it was read through.
/// The fields are private to the module, so an entry is reachable only
/// read-only (`get`, `iter`, `Index`): what an entry says about the file
/// never changes once it is in the table. Rebuilding the table — what a SWMR
/// refresh does — drops every plan with it, and every chunk-index cache the
/// refresh does not carry over by address.
/// A chunk-index cache and the index address it was read through.
pub(crate) type HeldChunkCache = (u64, std::sync::Arc<ChunkIndexCache>);

mod dataset_table {
    use super::{
        ChunkIndexCache, DatasetKey, DatasetReadInfo, HeldChunkCache, ObjectAttributes,
        SessionChunks, VirtualPlan,
    };
    use crate::io::frozen::Slots;
    use crate::io::IoResult;
    use std::sync::{Arc, Mutex, RwLock};

    /// The datasets the catalog holds, in the order it took them in, with an
    /// index from canonical path to position.
    ///
    /// Every open and every read resolves a dataset by name, so a plain `Vec` a
    /// lookup scans made each of them cost a pass over the whole catalog — a file
    /// holding thousands of datasets paid that per access. The index is kept
    /// in [`DatasetTable::push`], which is the only way to add an entry, so it
    /// cannot fall out of step with the list it indexes. An entry never moves
    /// once added, so a lookup may add one while others hold borrows.
    #[derive(Default)]
    pub(super) struct DatasetTable {
        list: Slots<Entry>,
        /// Canonical path (no leading `/`), and in a write session's view each
        /// other hard link's path, → position in `list`. A name recorded twice
        /// keeps its first position, which is the entry a scan from the front
        /// would have found.
        by_name: RwLock<std::collections::HashMap<String, usize>>,
    }

    struct Entry {
        info: DatasetReadInfo,
        /// The dataset it names.
        key: DatasetKey,
        /// What reads derive from it.
        derived: Derived,
    }

    /// The index address one entry's chunk-index cache was read through and
    /// the cache, and the entry's virtual mapping plan. Each is locked only
    /// to fetch or replace it, so reads of different datasets never wait on
    /// each other.
    #[derive(Default)]
    struct Derived {
        chunk_cache: Mutex<Option<HeldChunkCache>>,
        virtual_plan: Mutex<Option<Arc<VirtualPlan>>>,
        virtual_grows: std::sync::OnceLock<bool>,
        /// The write session's cache of the entry's chunks, which its reads
        /// go through.
        session: Option<Arc<dyn SessionChunks>>,
    }

    impl DatasetTable {
        pub(super) fn new(list: Vec<DatasetReadInfo>) -> Self {
            let table = Self::default();
            for ds in list {
                let key = DatasetKey::Header(ds.object_header_address);
                table.push(key, ds, None, Vec::new(), None);
            }
            table
        }

        fn entry(&self, i: usize) -> &Entry {
            self.list.get(i).expect("a position the table gave out")
        }

        pub(super) fn push(
            &self,
            key: DatasetKey,
            info: DatasetReadInfo,
            cache: Option<HeldChunkCache>,
            aliases: Vec<String>,
            session: Option<Arc<dyn SessionChunks>>,
        ) -> usize {
            let name = info.name.clone();
            let i = self.list.push(Entry {
                info,
                key,
                derived: Derived {
                    chunk_cache: Mutex::new(cache),
                    session,
                    ..Derived::default()
                },
            });
            let mut by_name = self.by_name.write().unwrap_or_else(|e| e.into_inner());
            by_name.entry(name).or_insert(i);
            for alias in aliases {
                by_name.entry(alias).or_insert(i);
            }
            i
        }

        pub(super) fn session_chunks(&self, i: usize) -> Option<&dyn SessionChunks> {
            self.entry(i).derived.session.as_deref()
        }

        pub(super) fn into_chunk_caches(self) -> Vec<Option<HeldChunkCache>> {
            self.list
                .into_values()
                .map(|e| e.derived.chunk_cache.into_inner().ok().flatten())
                .collect()
        }

        /// Where the dataset named `name` sits in the list, or `None` when the
        /// catalog holds no such name.
        pub(super) fn position(&self, name: &str) -> Option<usize> {
            self.by_name
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(name)
                .copied()
        }

        pub(super) fn get(&self, name: &str) -> Option<&DatasetReadInfo> {
            Some(&self.entry(self.position(name)?).info)
        }

        pub(super) fn key(&self, i: usize) -> DatasetKey {
            self.entry(i).key
        }

        pub(super) fn attributes_mut(&mut self, key: DatasetKey) -> Option<&mut ObjectAttributes> {
            let entry = self.list.iter_mut().find(|entry| entry.key == key)?;
            Some(&mut entry.info.attributes)
        }

        /// Whether entry `i` is a virtual dataset with a mapping whose virtual
        /// selection is unlimited, so that its extent comes from its sources.
        pub(super) fn virtual_grows(&self, i: usize) -> bool {
            let entry = self.entry(i);
            *entry.derived.virtual_grows.get_or_init(|| {
                entry.info.virtual_mappings.as_ref().is_some_and(|list| {
                    list.mappings
                        .iter()
                        .any(|m| m.virtual_selection.unlim_dim().is_some())
                })
            })
        }

        /// Entry `i`'s virtual mapping plan, built by `build` when none is
        /// held. A poisoned slot hands out a plan it does not keep.
        pub(super) fn virtual_plan(
            &self,
            i: usize,
            build: impl FnOnce() -> IoResult<VirtualPlan>,
        ) -> IoResult<Arc<VirtualPlan>> {
            let Ok(mut slot) = self.entry(i).derived.virtual_plan.lock() else {
                return build().map(Arc::new);
            };
            if let Some(plan) = &*slot {
                return Ok(Arc::clone(plan));
            }
            let plan = Arc::new(build()?);
            *slot = Some(Arc::clone(&plan));
            Ok(plan)
        }

        /// Entry `i`'s chunk-index cache for the index at `index_address`,
        /// started empty when none is held for that address. A different
        /// address means the entry now points at another structure, so what
        /// was held for the old one goes. A poisoned slot hands out an empty
        /// cache it does not keep.
        pub(super) fn chunk_cache(&self, i: usize, index_address: u64) -> Arc<ChunkIndexCache> {
            let Ok(mut slot) = self.entry(i).derived.chunk_cache.lock() else {
                return Arc::default();
            };
            match &*slot {
                Some((addr, cache)) if *addr == index_address => Arc::clone(cache),
                _ => {
                    let cache = Arc::<ChunkIndexCache>::default();
                    *slot = Some((index_address, Arc::clone(&cache)));
                    cache
                }
            }
        }

        #[cfg(test)]
        pub(super) fn held_at(&self, i: usize) -> Option<HeldChunkCache> {
            self.list.get(i)?.derived.chunk_cache.lock().ok()?.clone()
        }

        /// Entry `i`'s chunk-index cache, if one is held for `index_address`.
        #[cfg(test)]
        pub(super) fn held_chunk_cache(
            &self,
            i: usize,
            index_address: u64,
        ) -> Option<Arc<ChunkIndexCache>> {
            match &*self.list.get(i)?.derived.chunk_cache.lock().ok()? {
                Some((addr, cache)) if *addr == index_address => Some(Arc::clone(cache)),
                _ => None,
            }
        }
    }

    impl std::ops::Index<usize> for DatasetTable {
        type Output = DatasetReadInfo;

        fn index(&self, i: usize) -> &DatasetReadInfo {
            &self.entry(i).info
        }
    }
}

use dataset_table::DatasetTable;

/// The files one reader opened on another file's behalf, keyed by the
/// resolved path that opened them, so N names for one file share one open
/// handle, as `H5F_open` hands back the `H5F_shared_t` a path already open
/// has (H5Fint.c:1906-1918).
///
/// What keeps a file open is what named it. libhdf5 caches none of these
/// files past the open that needed them: the default external file cache is
/// *disabled* — `H5F_ACS_EFC_SIZE_DEF` is 0 (H5Pfapl.c:191) and `H5F_open`
/// builds no cache below that (H5Fint.c:1217-1218) — so the `H5F_efc_close`
/// both kinds of crossing end with (H5Lexternal.c:241, H5Dvirtual.c:927)
/// falls straight through to `H5F_try_close` (H5Fefc.c:420-426), and what is
/// left holding the file is whatever object the crossing opened inside it.
mod cross_files {
    use super::Hdf5Reader;
    use crate::io::file_handle::FileId;
    use crate::io::IoResult;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

    /// Cells in chunk `k` are `FIRST << k`; [`CHUNKS`] chunks hold more
    /// files than a process can have open.
    const FIRST: usize = 8;
    const CHUNKS: usize = 32;

    type Cell = OnceLock<Arc<Hdf5Reader>>;

    #[derive(Default)]
    pub(in crate::io::reader) struct CrossFiles {
        /// The files [`held`](Self::held) for this reader's life. A read holds
        /// the reader shared, yet may be the first to cross into a file and
        /// must hand back borrows from it, so each is put in a cell that is
        /// never emptied or moved: chunks are allocated once and never
        /// reallocated.
        chunks: [OnceLock<Box<[Cell]>>; CHUNKS],
        /// Held across an open, so two reads crossing into one file open it
        /// once.
        index: Mutex<Index>,
    }

    /// A file reached under several names is one file: `H5F_open` compares
    /// each file it opens with every file already open
    /// (`H5F__sfile_search`) and reads through the one it finds.
    #[derive(Default)]
    struct Index {
        files: BTreeMap<FileId, Entry>,
        /// The file each path [`held`](CrossFiles::held) was asked for named
        /// then, so a crossing by a path seen before identifies nothing.
        named: BTreeMap<PathBuf, Named>,
        next: usize,
        /// The file count at which closed [`Entry::Shared`] files are next
        /// dropped from the index.
        prune_at: usize,
    }

    enum Entry {
        Held(usize),
        Shared(Weak<Hdf5Reader>),
    }

    #[derive(Clone, Copy)]
    enum Named {
        This,
        Held(usize),
    }

    enum Found {
        Held(usize),
        Open(Arc<Hdf5Reader>),
    }

    /// The chunk cell `slot` sits in, and its place there.
    fn locate(slot: usize) -> (usize, usize) {
        let k = (slot / FIRST + 1).ilog2() as usize;
        (k, slot - FIRST * ((1 << k) - 1))
    }

    impl CrossFiles {
        /// Every write to the index leaves it whole (an open that fails or
        /// panics has not touched it yet), so a poisoned lock is still a
        /// true index.
        fn index(&self) -> MutexGuard<'_, Index> {
            self.index.lock().unwrap_or_else(|e| e.into_inner())
        }

        fn cell(&self, slot: usize) -> &Cell {
            let (k, i) = locate(slot);
            &self.chunks[k].get_or_init(|| (0..FIRST << k).map(|_| Cell::new()).collect())[i]
        }

        fn filled(&self, slot: usize) -> IoResult<&Arc<Hdf5Reader>> {
            self.cell(slot).get().ok_or_else(|| {
                crate::io::IoError::InvalidState(format!(
                    "cross-file cell {slot} does not hold the reader its index names"
                ))
            })
        }

        fn find(&self, index: &Index, id: &FileId) -> Option<Found> {
            match index.files.get(id)? {
                Entry::Held(slot) => Some(Found::Held(*slot)),
                Entry::Shared(file) => file.upgrade().map(Found::Open),
            }
        }

        /// The file `path` names, as one open here already under any name or
        /// as `open` opens it; `before_open` is what `path` names now.
        /// `H5F_open` opens first and then compares; this compares first as
        /// well, so a second name costs no second open.
        fn identify(
            &self,
            index: &Index,
            before_open: Option<FileId>,
            path: &Path,
            open: impl FnOnce(&Path) -> IoResult<Hdf5Reader>,
        ) -> IoResult<(FileId, Found)> {
            if let Some(id) = before_open {
                if let Some(found) = self.find(index, &id) {
                    return Ok((id, found));
                }
            }
            let file = open(path)?;
            let id = file.handle.id(&file.path)?;
            let found = self
                .find(index, &id)
                .unwrap_or_else(|| Found::Open(file.into_shared()));
            Ok((id, found))
        }

        /// The file at `path`, held until this reader drops; `open` makes it
        /// when no one has it open, and a name for `this` reader's own file
        /// is `this`.
        ///
        /// An external link's target is held by the object the traversal
        /// opened in it (`H5O_open_name`, H5Lexternal.c:225), and an external
        /// reference's by `H5R__reopen_file`'s file handle; this crate's
        /// equivalent of those objects is the reader itself, which holds the
        /// target's whole catalog and answers every later name from it.
        ///
        /// This is a **deliberate difference from libhdf5**, not a match.
        /// Measured against 1.14.6 by watching `/proc/self/fd`: a link
        /// target's descriptor appears at the traversal, survives while any
        /// object opened through the link is open, and goes at that object's
        /// close — and a traversal that keeps no object (`f["ext/data"][...]`,
        /// a listing, an `H5Lget_info`) leaves nothing open at all.
        ///
        /// Matching it would mean this crate re-walked a target file's whole
        /// catalog on every name that crosses the link, because a reader —
        /// not a per-object handle — is what it opens a target *as*. The
        /// delta is a descriptor-and-lock window with no effect on any byte
        /// read or written, so the reader's lifetime stands.
        pub(super) fn held<'a>(
            &'a self,
            this: &'a Hdf5Reader,
            path: &Path,
            open: impl FnOnce(&Path) -> IoResult<Hdf5Reader>,
        ) -> IoResult<&'a Hdf5Reader> {
            match self.hold(this, path, open)? {
                Named::This => Ok(this),
                Named::Held(slot) => self.filled(slot).map(|r| &**r),
            }
        }

        /// [`held`](Self::held), as a handle that outlives the borrow; `None`
        /// when `path` names `this`.
        pub(super) fn held_shared(
            &self,
            this: &Hdf5Reader,
            path: &Path,
            open: impl FnOnce(&Path) -> IoResult<Hdf5Reader>,
        ) -> IoResult<Option<Arc<Hdf5Reader>>> {
            match self.hold(this, path, open)? {
                Named::This => Ok(None),
                Named::Held(slot) => self.filled(slot).cloned().map(Some),
            }
        }

        fn hold(
            &self,
            this: &Hdf5Reader,
            path: &Path,
            open: impl FnOnce(&Path) -> IoResult<Hdf5Reader>,
        ) -> IoResult<Named> {
            let mut index = self.index();
            let named = match index.named.get(path) {
                Some(named) => *named,
                None => {
                    let this_id = this.handle.id(&this.path).ok();
                    let path_id = FileId::of_path(path).ok();
                    let named = if path_id.is_some() && path_id == this_id {
                        Named::This
                    } else {
                        match self.identify(&index, path_id, path, open)? {
                            (id, _) if Some(&id) == this_id.as_ref() => Named::This,
                            (_, Found::Held(slot)) => Named::Held(slot),
                            (id, Found::Open(file)) => {
                                let slot = index.next;
                                if self.cell(slot).set(file).is_err() {
                                    return Err(crate::io::IoError::InvalidState(format!(
                                        "cross-file cell {slot} is filled before its first use"
                                    )));
                                }
                                index.next += 1;
                                index.files.insert(id, Entry::Held(slot));
                                Named::Held(slot)
                            }
                        }
                    };
                    index.named.insert(path.to_path_buf(), named);
                    named
                }
            };
            Ok(named)
        }

        /// The file at `path` for the open of a virtual dataset naming it as
        /// a source, which holds it: the file closes when the last open
        /// holding it does, unless this reader [`held`](Self::held) it.
        ///
        /// `H5D__virtual_open_source_dset` leaves the source *dataset* open
        /// in the virtual dataset's shared layout (H5Dvirtual.c:901-902), and
        /// that is what keeps the source file open; `H5D__virtual_reset_layout`
        /// closes it at the last `H5Dclose` of the virtual dataset
        /// (H5Dvirtual.c:709-710 via `H5D__virtual_reset_source_dset`, :955).
        /// Measured against libhdf5 1.14.6 by watching `/proc/self/fd`: the
        /// source appears at the read that needs it, survives a second
        /// virtual dataset naming the same file until *both* are closed, and
        /// goes at the last `H5Dclose` — not at `H5Fclose`.
        pub(super) fn shared(
            &self,
            path: &Path,
            open: impl FnOnce(&Path) -> IoResult<Hdf5Reader>,
        ) -> IoResult<Arc<Hdf5Reader>> {
            let mut index = self.index();
            if let Some(Named::Held(slot)) = index.named.get(path) {
                return self.filled(*slot).cloned();
            }
            let (id, file) = match self.identify(&index, FileId::of_path(path).ok(), path, open)? {
                (_, Found::Held(slot)) => return self.filled(slot).cloned(),
                (id, Found::Open(file)) => (id, file),
            };
            if index.files.len() >= index.prune_at {
                index
                    .files
                    .retain(|_, e| !matches!(e, Entry::Shared(f) if f.strong_count() == 0));
                index.prune_at = (2 * index.files.len()).max(FIRST);
            }
            index.files.insert(id, Entry::Shared(Arc::downgrade(&file)));
            Ok(file)
        }

        /// Every file open through this store.
        pub(super) fn readers(&self) -> Vec<Arc<Hdf5Reader>> {
            let index = self.index();
            index
                .files
                .values()
                .filter_map(|e| match e {
                    Entry::Held(slot) => self.cell(*slot).get().cloned(),
                    Entry::Shared(file) => file.upgrade(),
                })
                .collect()
        }
    }

    #[cfg(test)]
    mod tests {
        use super::{locate, FIRST};

        #[test]
        fn cells_tile_the_chunks_in_order() {
            let mut expect = (0, 0);
            for slot in 0..FIRST * 31 {
                assert_eq!(locate(slot), expect, "slot {slot}");
                expect.1 += 1;
                if expect.1 == FIRST << expect.0 {
                    expect = (expect.0 + 1, 0);
                }
            }
        }
    }
}

use cross_files::CrossFiles;

/// The readers one open reached, by file identity: the file it opened and
/// every file a crossing from it opened. A source a virtual dataset names in
/// any of them is read through the one already open, as libhdf5's
/// `H5F__sfile_search` finds it. Held weakly, so a file closes when the last
/// handle into it goes.
#[derive(Default)]
struct Peers(
    std::sync::Mutex<
        std::collections::BTreeMap<crate::io::file_handle::FileId, std::sync::Weak<Hdf5Reader>>,
    >,
);

/// HDF5 file reader.
pub struct Hdf5Reader {
    handle: FileHandle,
    meta: FileMeta,
    /// Messages read from the superblock extension object header, empty when
    /// the file has no extension.
    ext: SuperblockExtension,
    intent: ReadIntent,
    /// Superblock format version (0-3), decoded once at open time by
    /// `detect_superblock_version` and never re-derived: 0/1 is the legacy
    /// symbol-table root, 2/3 the link-message root.
    superblock_version: u8,
    datasets: DatasetTable,
    /// Dataset-shaped objects this crate cannot read, keyed by path (no
    /// leading `/`), the value naming what stopped it. They are listed with
    /// the readable datasets and refuse typed access with that reason: an
    /// object the file contains is never reported as one it does not.
    unreadable: FrozenMap<String>,
    /// Objects whose header does not load, keyed by path (no leading `/`);
    /// see `Catalog::unloaded`.
    unloaded: FrozenMap<String>,
    /// Attributes on the root group (file-level attributes).
    root_attributes: ObjectAttributes,
    /// Link storage kind and link creation-order policy of the root group.
    root_link_storage: (LinkStorage, CreationOrder),
    /// Group hard links: alias path → the first-walked path of the same
    /// group object header (both without a leading `/`). The walk
    /// descends each header once, so objects under the alias are stored
    /// under the first path; lookups resolve alias prefixes through this
    /// map, as HDF5 path traversal does.
    group_aliases: FrozenMap<String>,
    /// Every link record in the file, keyed by full path (no leading `/`).
    /// A listing is a listing of links, so this holds soft and external
    /// links as well as the hard links that name the objects above.
    links: FrozenMap<LinkClass>,
    /// Groups whose links the walk could not read whole, keyed by group path
    /// (no leading `/`, the root `""`): their listing fails, and so does a
    /// lookup that reaches what did not read ([`Self::traverse`]).
    unread: FrozenMap<Unread>,
    /// Groups holding links this crate cannot name, keyed by group path:
    /// their listing fails, and so does a lookup of such a link.
    unnamed: FrozenMap<Unnamed>,
    /// The links in `links` whose info does not build, with why: they exist
    /// and traversal meets them, but their class and their group's listing
    /// fail, as `H5Lget_info` and `H5Literate` do.
    link_info_errors: FrozenMap<&'static str>,
    /// Each group's links by full path, keyed like `unread`, in the order
    /// the group lists them: what every listing is read from.
    members: FrozenMap<Vec<Listed>>,
    /// The path this file was opened with. An external link resolves its
    /// target relative to the directory holding it (libhdf5 keeps the same
    /// thing as `H5F_EXTPATH`), so the reader has to remember where it came
    /// from.
    path: PathBuf,
    /// The directory holding this HDF5 file, resolved once at open time.
    /// External raw-data files (H5O_EFL_ID) are named relative to it when
    /// `HDF5_EXTFILE_PREFIX` contains `${ORIGIN}` (`H5D__build_file_prefix`,
    /// H5Dint.c) — captured at open time rather than re-derived from the
    /// process's current directory at read time, matching libhdf5's own
    /// one-time capture in `H5F_t::extpath`.
    source_dir: PathBuf,
    /// The locking policy this file was opened under, reused verbatim for
    /// every external target: libhdf5 hands `H5F_prefix_open_file` the
    /// parent's file-access property list, so one `HDF5_USE_FILE_LOCKING`
    /// setting (or one `H5FileOptions::locking` call) governs every file a
    /// path touches, not just the first.
    locking: crate::io::locking::FileLocking,
    /// `H5Pset_elink_prefix` for every external link this reader crosses —
    /// [`H5FileOptions::elink_prefix`](crate::H5FileOptions::elink_prefix).
    /// Propagated verbatim to every target this reader opens, the way a lapl
    /// reaches the next hop of a link chain upstream (measured against
    /// libhdf5 1.14.6: a two-hop chain resolves its second hop under the
    /// prefix given at the first).
    elink_prefix: Option<String>,
    /// Files opened on another file's behalf — external-link targets,
    /// external-reference targets and virtual-dataset sources — keyed by the
    /// resolved path that opened them, so N names for one file share one
    /// open handle. libhdf5 shares one open file the same way: `H5F_open`
    /// hands back the `H5F_shared_t` a path already open has rather than a
    /// second one (H5Fint.c:1906-1918).
    ///
    /// How long an entry lives differs by what named it ([`CrossFiles`]). A
    /// target's own external links are cached in that target's map, so the
    /// first reader in a chain transitively holds the whole chain open.
    external: CrossFiles,
    /// What each external link's stored file name resolved to, keyed by that
    /// name exactly as the link holds it.
    ///
    /// The search runs once per distinct name per reader and its answer is
    /// then fixed: re-probing the filesystem on a later crossing would let one
    /// link answer differently mid-session, and would fail to find the handle
    /// it already holds once the target has been renamed or unlinked.
    external_resolved: std::sync::Mutex<std::collections::BTreeMap<String, PathBuf>>,
    /// Committed (named) datatype objects, keyed by path (no leading `/`).
    datatypes: FrozenMap<CommittedDatatypeInfo>,
    /// Where the catalog's entries come from, and how
    /// `H5G_get_name_by_addr` answers in this file.
    source: Source,
    opens: std::sync::Arc<OpenRegistry>,
    peers: std::sync::Arc<Peers>,
    stamps: ReferenceStamps,
    /// A write session's view only: what the read under way found out.
    run: Option<std::sync::Mutex<LiveRun>>,
}

/// What one read in a write session's view found out, which the session
/// takes back after the read and keeps only when every dataset the read
/// reached had been placed: otherwise it reads again with those placed.
#[derive(Default)]
pub(crate) struct LiveRun {
    /// The names of this file's datasets the read opened as virtual dataset
    /// sources, directly or through another file.
    pub(crate) reached_sources: Vec<String>,
    /// Each dataset of this file whose extent a space query changed, with
    /// that extent, which the session then writes back as `H5D__mark(SPACE)`
    /// does under write access (H5Dvirtual.c:1689-1693).
    pub(crate) refreshed: Vec<RefreshedExtent>,
    /// The committed datatypes of this file an attribute the read decoded
    /// has its type in: libhdf5 decodes such a type out of that header
    /// (`H5O__shared_read`, H5Oshared.c:170 at eeba6ab8), so it loads it.
    pub(crate) loaded_headers: Vec<u64>,
    /// Whether the read resolved a reference's name before the session gave
    /// the view its names.
    pub(crate) named: bool,
    /// The headers the name search loaded before the furthest answer the
    /// read resolved: a prefix of [`SessionNames::loads`].
    pub(crate) searched: Vec<(u64, bool)>,
    /// The extents the read resolved for the opens it used, which those
    /// opens come to hold only with the read kept: one resolved while a
    /// source was not placed would outlive the read the session discards.
    holds: Vec<(DatasetOpenToken, std::sync::Arc<OpenExtent>, ExtentHold)>,
}

impl LiveRun {
    pub(crate) fn hold_extents(self) {
        for (open, extent, how) in self.holds {
            open.hold_extent(extent, how);
        }
    }
}

#[derive(Clone, Copy)]
enum ExtentHold {
    /// A space query's: it replaces what the open held.
    Refreshed,
    /// The first read's: the open keeps the first one made.
    Initial,
}

/// The bytes a write session stamps into its reference values at close, each
/// as an offset into the value and what goes there; `Err` says why a value
/// cannot be read yet. Until close the file holds zeros there, which would
/// read as a null reference.
pub(crate) type Stamps = Result<Vec<(u64, Vec<u8>)>, String>;

#[derive(Default)]
pub(crate) struct ReferenceStamps {
    /// Keyed by path, no leading `/`.
    pub(crate) datasets: std::collections::BTreeMap<String, Stamps>,
    pub(crate) heap: std::collections::HashMap<(u64, u16), Stamps>,
}

pub(crate) struct LiveFile {
    pub(crate) path: PathBuf,
    /// Canonical.
    pub(crate) source_dir: PathBuf,
    pub(crate) locking: crate::io::locking::FileLocking,
    pub(crate) meta: FileMeta,
    pub(crate) superblock_version: u8,
    pub(crate) object_paths: std::collections::HashMap<u64, String>,
    pub(crate) stamps: ReferenceStamps,
    pub(crate) opens: std::sync::Arc<OpenRegistry>,
    pub(crate) group_aliases: std::sync::Arc<std::collections::BTreeMap<String, String>>,
    pub(crate) links: std::sync::Arc<std::collections::BTreeMap<String, LinkClass>>,
    pub(crate) link_info_errors: std::collections::BTreeMap<String, &'static str>,
    /// The links of the session's groups this crate cannot name, by group
    /// path without a leading `/`, each group's in native order.
    pub(crate) unnamed: Vec<(String, NotUtf8)>,
}

/// A live open on a dataset.
///
/// The reader holds only a [`Weak`](std::sync::Weak) to it, and every handle
/// the open handed out, and every virtual dataset open reading it as a
/// source, holds the strong one: "is this dataset still open" is answered by
/// the holders themselves, and a handle's drop takes no lock on the file.
pub(crate) type DatasetOpenToken = std::sync::Arc<DatasetOpen>;

/// Which dataset an open belongs to, whatever name reached it: libhdf5 finds
/// an open by object address (`H5FO_opened`, H5Dint.c:1496), so a hard link
/// joins the open of the dataset it names.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub(crate) enum DatasetKey {
    Header(u64),
    /// The writer's dataset index: in a write session a header may not be
    /// written yet, and a flush may move it.
    Session(usize),
}

/// The live open of each dataset of one file — libhdf5's `H5FO_opened`,
/// which every open of the dataset joins while one is alive
/// (H5Dint.c:1496-1500, :1523-1528), so the first open's properties and
/// resolution hold for all of them. A dataset with no live open is read
/// under [`DatasetAccess::default`]. A write session and every view it
/// reads through share one.
#[derive(Default)]
pub(crate) struct OpenRegistry {
    opens: std::sync::RwLock<Opens>,
    /// A write session's datasets whose opens ended, by index: their chunk
    /// caches are the writer's to close.
    ended: Option<std::sync::Arc<std::sync::Mutex<Vec<usize>>>>,
}

/// A closed open's entry is swept on a later insert, so the map holds at
/// most twice the live opens (or [`Opens::FLOOR`]) instead of one entry per
/// dataset ever opened.
#[derive(Default)]
struct Opens {
    by_key: std::collections::HashMap<DatasetKey, std::sync::Weak<DatasetOpen>>,
    sweep_at: usize,
}

impl Opens {
    const FLOOR: usize = 64;

    fn get(&self, key: DatasetKey) -> Option<DatasetOpenToken> {
        self.by_key.get(&key)?.upgrade()
    }

    fn insert(&mut self, key: DatasetKey, open: &DatasetOpenToken) {
        if self.by_key.len() >= self.sweep_at {
            self.by_key.retain(|_, w| w.strong_count() > 0);
            self.sweep_at = (2 * self.by_key.len()).max(Self::FLOOR);
        }
        self.by_key.insert(key, std::sync::Arc::downgrade(open));
    }
}

impl OpenRegistry {
    /// A write session's registry, which keeps the datasets whose opens end.
    pub(crate) fn of_writer() -> Self {
        Self {
            opens: Default::default(),
            ended: Some(Default::default()),
        }
    }

    /// The datasets whose opens ended since the last call, each once.
    pub(crate) fn take_ended(&self) -> Vec<usize> {
        let Some(ended) = &self.ended else {
            return Vec::new();
        };
        let mut ended = std::mem::take(&mut *ended.lock().unwrap_or_else(|e| e.into_inner()));
        ended.sort_unstable();
        ended.dedup();
        ended
    }

    /// Datasets `ended` again, for a later [`take_ended`](Self::take_ended).
    pub(crate) fn end_later(&self, ended: Vec<usize>) {
        if let Some(list) = &self.ended {
            list.lock().unwrap_or_else(|e| e.into_inner()).extend(ended);
        }
    }

    /// A new open of `key` under `access`, which, a write session's,
    /// records its end.
    fn new_open(&self, key: DatasetKey, access: &DatasetAccess) -> DatasetOpenToken {
        let ended = match (key, &self.ended) {
            (DatasetKey::Session(index), Some(list)) => {
                Some((std::sync::Arc::downgrade(list), index))
            }
            _ => None,
        };
        DatasetOpen::ending(access.clone(), ended)
    }

    pub(crate) fn live(&self, key: DatasetKey) -> Option<DatasetOpenToken> {
        let opens = self.opens.read().unwrap_or_else(|e| e.into_inner());
        opens.get(key)
    }

    /// The live open of `key`, or a new one under `access` put in force.
    fn join_or_register(&self, key: DatasetKey, access: &DatasetAccess) -> DatasetOpenToken {
        if let Some(open) = self.live(key) {
            return open;
        }
        let mut opens = self.opens.write().unwrap_or_else(|e| e.into_inner());
        if let Some(open) = opens.get(key) {
            return open;
        }
        let open = self.new_open(key, access);
        opens.insert(key, &open);
        open
    }

    /// Open the dataset `key` under `access`, or join its live open — which
    /// first open wins, except that a joining open may not disagree about
    /// the expanded external file prefix ([`prefix_conflict`]).
    pub(crate) fn open(
        &self,
        key: DatasetKey,
        access: &DatasetAccess,
        source_dir: &Path,
        name: impl FnOnce() -> String,
    ) -> IoResult<DatasetOpenToken> {
        let prefix = |a: &DatasetAccess| resolve_extfile_prefix(a.efile_prefix_value(), source_dir);
        let mut opens = self.opens.write().unwrap_or_else(|e| e.into_inner());
        if let Some(open) = opens.get(key) {
            if prefix(&open.access) == prefix(access) {
                return Ok(open);
            }
            drop(opens);
            return Err(prefix_conflict(&name()));
        }
        let open = self.new_open(key, access);
        opens.insert(key, &open);
        Ok(open)
    }

    fn reset_resolved(&self) {
        let opens = self.opens.read().unwrap_or_else(|e| e.into_inner());
        for open in opens.by_key.values().filter_map(std::sync::Weak::upgrade) {
            *lock_cache(&open.resolved) = Resolved::default();
        }
    }
}

/// `H5D__open_name` failing an open whose expanded external file prefix
/// differs from the open it would join (H5Dint.c:1533-1545).
fn prefix_conflict(name: &str) -> crate::io::IoError {
    crate::io::IoError::InvalidState(format!(
        "dataset {name:?} is already open under a different external file prefix, and \
         libhdf5 refuses to join an open that disagrees about one"
    ))
}

/// `H5D__virtual_init` failing the open of a virtual dataset whose extent
/// `dims` does not hold its mappings' bounded dimensions
/// (H5Dvirtual.c:2722-2726 at eeba6ab8). Only an open fails: the dataset
/// is listed, linked and deleted as any other.
pub(crate) fn check_virtual_open(name: &str, min_dims: &MinDims, dims: &[u64]) -> IoResult<()> {
    if min_dims.fit(dims) {
        return Ok(());
    }
    Err(crate::io::IoError::InvalidState(format!(
        "unable to open dataset {name:?}: {VIRTUAL_MIN_DIMS}"
    )))
}

/// [`check_virtual_open`] of a dataset this reader catalogued.
fn check_open(info: &DatasetReadInfo) -> IoResult<()> {
    check_virtual_open(&info.name, &info.virtual_min_dims, &info.dataspace.dims)
}

/// What one open of a dataset settles and resolves — libhdf5's shared
/// dataset info, which the last close drops (`H5D__virtual_reset_layout`,
/// H5Dvirtual.c:709-710), so the next open starts afresh.
pub(crate) struct DatasetOpen {
    access: DatasetAccess,
    resolved: std::sync::Mutex<Resolved>,
    /// The sources the open's reads opened, for the plan they read through:
    /// a refresh or a new extent makes a new plan, so they need no reset.
    kept: std::sync::Mutex<Option<std::sync::Arc<KeptSources>>>,
    /// The file each source file name of the dataset's mappings resolved
    /// to. A name that did not resolve is not kept, and is searched again on
    /// the next read, as `H5D__virtual_open_source_dset` runs again for a
    /// source still unopened (H5Dvirtual.c:1421-1423, :2558-2561). A file
    /// opened here stays open until this open closes.
    sources: std::sync::Mutex<std::collections::BTreeMap<String, VdsSource>>,
    /// The opens of the source datasets this open has read, by address:
    /// `source_dset->dset` holds each until this one closes
    /// (H5Dvirtual.c:901-902, :955). Each is its file's live open of that
    /// dataset, so its registry, not this set, is where it is found.
    held: std::sync::RwLock<std::collections::BTreeMap<usize, DatasetOpenToken>>,
    /// Where a write session's open records its dataset's index when it
    /// ends, for the writer to close the dataset's chunk cache.
    ended: Option<(std::sync::Weak<std::sync::Mutex<Vec<usize>>>, usize)>,
}

impl Drop for DatasetOpen {
    fn drop(&mut self) {
        if let Some((list, index)) = &self.ended {
            if let Some(list) = list.upgrade() {
                list.lock().unwrap_or_else(|e| e.into_inner()).push(*index);
            }
        }
    }
}

impl DatasetOpen {
    pub(crate) fn new(access: DatasetAccess) -> DatasetOpenToken {
        Self::ending(access, None)
    }

    fn ending(
        access: DatasetAccess,
        ended: Option<(std::sync::Weak<std::sync::Mutex<Vec<usize>>>, usize)>,
    ) -> DatasetOpenToken {
        std::sync::Arc::new(Self {
            access,
            resolved: Default::default(),
            kept: Default::default(),
            sources: Default::default(),
            held: Default::default(),
            ended,
        })
    }

    pub(crate) fn access(&self) -> &DatasetAccess {
        &self.access
    }

    fn extent(&self) -> Option<std::sync::Arc<OpenExtent>> {
        lock_cache(&self.resolved).extent.clone()
    }

    fn hold_extent(&self, extent: std::sync::Arc<OpenExtent>, how: ExtentHold) {
        let mut resolved = lock_cache(&self.resolved);
        match how {
            ExtentHold::Refreshed => resolved.extent = Some(extent),
            ExtentHold::Initial => {
                resolved.extent.get_or_insert(extent);
            }
        }
    }

    /// What this open keeps of the sources `plan`'s mappings opened, started
    /// empty when what it keeps was opened for another plan.
    fn kept_sources(&self, plan: &std::sync::Arc<VirtualPlan>) -> std::sync::Arc<KeptSources> {
        let mut slot = lock_cache(&self.kept);
        if let Some(kept) = &*slot {
            if std::sync::Arc::ptr_eq(&kept.plan, plan) {
                return kept.clone();
            }
        }
        let kept = std::sync::Arc::new(KeptSources {
            plan: plan.clone(),
            by_mapping: plan
                .mappings
                .iter()
                .map(|_| std::sync::OnceLock::new())
                .collect(),
        });
        *slot = Some(kept.clone());
        kept
    }

    fn holds(&self, open: &DatasetOpenToken) -> bool {
        let held = self.held.read().unwrap_or_else(|e| e.into_inner());
        held.contains_key(&(std::sync::Arc::as_ptr(open) as usize))
    }

    /// Holds `open` until this open closes, unless `open` holds this one,
    /// directly or through others: libhdf5 leaks such a cycle (`fo_count`
    /// never reaches zero), and here it would never drop.
    fn hold(&self, open: DatasetOpenToken) {
        if open.reaches(self) {
            return;
        }
        let mut held = self.held.write().unwrap_or_else(|e| e.into_inner());
        held.entry(std::sync::Arc::as_ptr(&open) as usize)
            .or_insert(open);
    }

    fn reaches(&self, target: &Self) -> bool {
        if std::ptr::eq(self, target) {
            return true;
        }
        let read = |open: &Self| -> Vec<DatasetOpenToken> {
            let held = open.held.read().unwrap_or_else(|e| e.into_inner());
            held.values().cloned().collect()
        };
        let mut stack = read(self);
        let mut seen = std::collections::HashSet::new();
        while let Some(open) = stack.pop() {
            if std::ptr::eq(&*open, target) {
                return true;
            }
            if seen.insert(std::sync::Arc::as_ptr(&open)) {
                stack.extend(read(&open));
            }
        }
        false
    }
}

/// What an open of a virtual dataset has resolved, all of which a refresh
/// drops together.
#[derive(Default)]
struct Resolved {
    /// `None` until a read or a space query settles it, and changed after
    /// that only by [`Hdf5Reader::refresh_extent`].
    extent: Option<std::sync::Arc<OpenExtent>>,
    /// By mapping index, the blocks of a printf mapping whose source was
    /// found: upstream's `dset_exists`, which no later search probes again
    /// (H5Dvirtual.c:1559-1560).
    printf_found: std::collections::BTreeMap<usize, Vec<bool>>,
}

/// The source each mapping of `plan` opened, kept by the open as
/// `source_dset.dset` keeps it from its open (H5Dvirtual.c:1441) until the
/// dataset closes (:1491). A plan belongs to one catalog, or to one extent
/// of the open, so a refresh or a new extent starts afresh.
struct KeptSources {
    plan: std::sync::Arc<VirtualPlan>,
    by_mapping: Vec<std::sync::OnceLock<KeptSource>>,
}

/// One mapping's source: the file it is in (`None`: the virtual dataset's
/// own), its place in that file's catalog, and its open.
struct KeptSource {
    file: Option<std::sync::Arc<Hdf5Reader>>,
    pos: usize,
    open: DatasetOpenToken,
}

impl KeptSources {
    /// Keeps the source mapping `i` opened as `src` in `file`, in a read of
    /// `outer` that began at `here`, if the open holds all of it: a source
    /// in `here` or in a file the open holds, under an open `outer` holds.
    /// One reached through an external link, or one `outer` cannot hold
    /// without a cycle ([`DatasetOpen::hold`]), is opened again by each read.
    fn keep(
        &self,
        i: usize,
        here: &Hdf5Reader,
        file: &SourceFile,
        src: &OpenSource,
        outer: &DatasetOpen,
    ) {
        let file = match file {
            _ if std::ptr::eq(src.reader, here) => None,
            SourceFile::Held(held) if std::ptr::eq(src.reader, &**held) => Some(held.clone()),
            _ => return,
        };
        if outer.holds(&src.view.open) {
            let open = src.view.open.clone();
            let _ = self.by_mapping[i].set(KeptSource {
                file,
                pos: src.pos,
                open,
            });
        }
    }
}

/// A virtual dataset's extent, the per-mapping resolutions that give it, and
/// the read plan made for them.
struct OpenExtent {
    dims: Vec<u64>,
    resolution: Vec<MappingResolution>,
    plan: std::sync::OnceLock<std::sync::Arc<VirtualPlan>>,
}

impl OpenExtent {
    fn new((resolution, dims): (Vec<MappingResolution>, Vec<u64>)) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            dims,
            resolution,
            plan: std::sync::OnceLock::new(),
        })
    }

    fn plan(&self, list: &VirtualMappingList) -> IoResult<std::sync::Arc<VirtualPlan>> {
        if let Some(plan) = self.plan.get() {
            return Ok(plan.clone());
        }
        let plan = std::sync::Arc::new(VirtualPlan::new(list, &self.resolution, &self.dims)?);
        Ok(self.plan.get_or_init(|| plan).clone())
    }
}

#[derive(Clone)]
enum VdsSource {
    ThisFile,
    /// The file once opened, which the open holds until it closes.
    Other(std::sync::Arc<Path>, Option<std::sync::Arc<Hdf5Reader>>),
}

/// A virtual dataset's source file: a reader of the read itself, or one the
/// virtual dataset's open holds.
enum SourceFile<'a> {
    Here(&'a Hdf5Reader),
    Held(std::sync::Arc<Hdf5Reader>),
}

impl std::ops::Deref for SourceFile<'_> {
    type Target = Hdf5Reader;

    fn deref(&self) -> &Hdf5Reader {
        match self {
            SourceFile::Here(file) => file,
            SourceFile::Held(file) => file,
        }
    }
}

/// A resolution cache behind its lock. An insert cannot leave one half
/// written, so a poisoned lock still holds true answers.
fn lock_cache<T>(cache: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    cache.lock().unwrap_or_else(|e| e.into_inner())
}

/// Refuse a crossing past the external-link hop budget.
pub(crate) fn check_external_hops(name: &str, hops: usize) -> IoResult<()> {
    if hops == 0 {
        return Err(crate::io::IoError::InvalidState(format!(
            "resolving '{name}' crossed more than {MAX_EXTERNAL_HOPS} external links \
             (libhdf5 stops at the same H5L_NUM_LINKS); the links may form a cycle"
        )));
    }
    Ok(())
}

/// The absolute form of a discovery-walk path (which carries no leading `/`):
/// the root group's empty path becomes `/`, `entry/data` becomes
/// `/entry/data`.
fn absolute_path(path: &str) -> String {
    format!("/{}", path.trim_start_matches('/'))
}

/// Total byte length of `dims.product() * element_size`, computed with
/// saturating arithmetic. `dims` and `element_size` are file-derived; a
/// crafted file with huge dimensions thus yields a saturated (too-large)
/// value — rejected downstream by the file-size/buffer checks — rather
/// than panicking in a debug build or wrapping in release.
fn saturating_byte_len(dims: &[u64], element_size: u64) -> u64 {
    dims.iter()
        .fold(1u64, |acc, &d| acc.saturating_mul(d))
        .saturating_mul(element_size)
}

/// A fixed-length string attribute's value, under the padding rule its
/// datatype declares.
///
/// The single owner for the attribute side of that rule: both
/// [`Hdf5Reader::attr_string_value`] and the writer-mode fallback in
/// `H5Attribute::read_string` end here, so a space-padded attribute does not
/// read back with its padding attached on one path and not the other. Bytes
/// that are not valid UTF-8 become U+FFFD, as they always have on this path.
///
/// A datatype that is not a string at all is read as null-terminated, which is
/// what asking for the string value of, say, an integer attribute has always
/// meant here.
pub(crate) fn fixed_string_attr_value(attr: &AttributeMessage) -> IoResult<String> {
    use crate::format::messages::datatype::{fixed_string_content, DatatypeMessage};
    let padding = match attr.datatype {
        DatatypeMessage::FixedString { padding, .. } => padding,
        _ => 0,
    };
    let content = fixed_string_content(&attr.data, padding).ok_or_else(|| {
        crate::io::IoError::InvalidState(format!(
            "attribute {:?} uses string padding rule {padding}, which the format reserves",
            attr.name
        ))
    })?;
    Ok(String::from_utf8_lossy(content).to_string())
}

/// Materialize a `total`-byte fill buffer, mapping allocation failure to a
/// clean error. `total` on a read path comes from untrusted file fields, so
/// a crafted file declaring an absurd dataset size would otherwise abort the
/// process when `vec![0u8; total]` fails to allocate.
fn alloc_tiled_fill(total: usize, fill_value: Option<&[u8]>) -> IoResult<Vec<u8>> {
    tiled_fill(total, fill_value).map_err(|_| {
        crate::io::IoError::InvalidState(format!(
            "cannot allocate {total} bytes for dataset buffer (file may be corrupt)"
        ))
    })
}

/// Refuse a caller's strided hyperslab that `dims` does not admit, ahead of
/// anything sized from it: `H5Sselect_hyperslab`'s argument checks, then the
/// read's `H5S_select_valid` over the last element selected
/// (`H5S__hyper_is_valid`, H5Shyper.c:3300-3328 at eeba6ab8). A zero count or
/// block selects nothing (H5Shyper.c:10041).
pub(crate) fn check_hyperslab_read(dims: &[u64], hyperslab: &RegularHyperslab) -> IoResult<()> {
    let RegularHyperslab {
        start,
        stride,
        count,
        block,
    } = hyperslab;
    let rank = dims.len();
    if start.len() != rank || stride.len() != rank || count.len() != rank || block.len() != rank {
        return Err(crate::io::IoError::InvalidState(
            "start/stride/count/block length must match dataset rank".into(),
        ));
    }
    hyperslab.check_args()?;
    if hyperslab.selects_none() {
        return Ok(());
    }
    let span: Vec<u64> = (0..rank)
        .map(|d| {
            (count[d] - 1)
                .checked_mul(stride[d])
                .and_then(|s| s.checked_add(block[d]))
                .unwrap_or(u64::MAX)
        })
        .collect();
    Ok(check_hyperslab(dims, start, &span)?)
}

/// Build a `Vec<T>` of `count` elements out of the bytes `define` writes.
///
/// `define` receives the vector's whole byte image — `count *
/// size_of::<T>()` bytes nothing has stored to — and **must store to every
/// one of them** before it returns `Ok`; only then are the elements claimed.
/// That contract is what lets a full-image read land in its destination
/// directly: the buffer a read fills is already the buffer the caller keeps,
/// so a 128 MiB image is touched once by the read instead of once to zero
/// it, once to read it and once to copy it into a typed vector.
///
/// [`Hdf5Reader::read_dataset_raw_into_unconverted`] is the read side of that
/// contract — it is the single owner of read-destination semantics precisely
/// because it defines every byte of the buffer it is handed — and
/// [`read_dataset_raw_into_at`](Hdf5Reader::read_dataset_raw_into_at) inherits it.
///
/// `count` on a read path comes from untrusted file fields, so the
/// reservation is fallible: a crafted file declaring an absurd dataset size
/// gets a clean error rather than an allocator abort.
pub(crate) fn read_image_into_new<T, E, F>(count: usize, define: F) -> Result<Vec<T>, E>
where
    T: crate::types::H5Type,
    F: FnOnce(&mut [MaybeUninit<u8>]) -> Result<(), E>,
    E: From<crate::io::IoError>,
{
    // Safety: every byte pattern is a valid `T`, the same property of
    // `H5Type` implementors that a typed read reinterpreting the stored
    // image already rests on.
    unsafe { read_image_into_new_unchecked(count, define) }
}

/// [`read_image_into_new`] for a `T` that is not an `H5Type`.
///
/// # Safety
///
/// Every pattern of `size_of::<T>()` bytes must be a value of `T`.
pub(crate) unsafe fn read_image_into_new_unchecked<T, E, F>(
    count: usize,
    define: F,
) -> Result<Vec<T>, E>
where
    T: Copy,
    F: FnOnce(&mut [MaybeUninit<u8>]) -> Result<(), E>,
    E: From<crate::io::IoError>,
{
    let too_big = || {
        E::from(crate::io::IoError::InvalidState(format!(
            "cannot allocate {count} elements of {} bytes for a dataset buffer \
             (file may be corrupt)",
            std::mem::size_of::<T>()
        )))
    };
    let bytes = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(too_big)?;
    let mut out: Vec<T> = Vec::new();
    out.try_reserve_exact(count).map_err(|_| too_big())?;
    let room = out.spare_capacity_mut();
    // SAFETY: the `count` elements of room `try_reserve_exact` made are
    // `bytes` bytes, and a `MaybeUninit<u8>` asks nothing of its byte.
    let image = unsafe { std::slice::from_raw_parts_mut(room.as_mut_ptr().cast(), bytes) };
    define(image)?;
    // SAFETY: `define` stored to every byte before returning `Ok`, its
    // contract, and every byte pattern is a `T`, the caller's. A `define`
    // that fails returns above, and the vector drops empty.
    unsafe { out.set_len(count) };
    Ok(out)
}

/// What a read leaves where no storage was written: the fill value, or, when
/// libhdf5 writes none there, the bytes the destination holds.
#[derive(Clone, Copy)]
enum Unwritten<'a> {
    /// The fill value; `None` is zeros.
    Fill(Option<&'a [u8]>),
    /// No fill: what [`ReadDst::background`] leaves, the caller's bytes or
    /// zeros, as a zeroed buffer reads from libhdf5.
    Kept,
}

impl<'a> Unwritten<'a> {
    /// A chunk not in the index, which `H5D__chunk_read` skips when the fill
    /// time is never, or if-set with no fill value defined, once it has
    /// refused a fill value of no valid state (H5Dchunk.c:2921-2930 at
    /// eeba6ab8).
    fn missing_chunk(fill: &'a FillState, fill_time: u8) -> IoResult<Self> {
        let value = fill.element()?;
        let undefined = *fill == FillState::Undefined;
        if fill_time == FILL_TIME_NEVER || (fill_time == FILL_TIME_IFSET && undefined) {
            return Ok(Self::Kept);
        }
        Ok(Self::Fill(value))
    }

    /// A dataset with no storage allocated, which `H5D__read` fills unless
    /// the fill time is never, once it has refused a fill value of no valid
    /// state (H5Dio.c:253-254, 263-268 at eeba6ab8).
    fn unallocated(info: &'a DatasetReadInfo) -> IoResult<Self> {
        let value = info.fill.element()?;
        if info.fill_write_time == FILL_TIME_NEVER {
            return Ok(Self::Kept);
        }
        Ok(Self::Fill(value))
    }

    /// Lay it over `out`, a destination of kind `dst`.
    fn lay(self, out: &mut [MaybeUninit<u8>], dst: ReadDst) {
        match self {
            Self::Fill(fill) => fill_tiled_into(out, fill),
            Self::Kept => {
                dst.background(out);
            }
        }
    }
}

/// Whether the dataset has storage allocated: a contiguous block, a chunk
/// index, an external file list, compact data, or a virtual mapping list.
fn storage_allocated(info: &DatasetReadInfo) -> bool {
    match &info.layout {
        _ if !info.external_files.is_empty() => true,
        DataLayoutMessage::Contiguous { address, .. } => *address != UNDEF_ADDR,
        DataLayoutMessage::ChunkedV3 { b_tree_address, .. } => *b_tree_address != UNDEF_ADDR,
        DataLayoutMessage::ChunkedV4 { index_address, .. } => *index_address != UNDEF_ADDR,
        DataLayoutMessage::Compact { .. } | DataLayoutMessage::Virtual { .. } => true,
    }
}

/// Refuse the box `starts`/`counts` a virtual dataset reads of its source
/// `info`, at extent `dims`, where the source's storage holds no element of
/// it. `H5D__virtual_read_one_src` reads the source selection where the
/// mapping puts it, under the source's current extent, through the source's
/// own storage (H5Dvirtual.c:1453-1457, 3286-3302 at eeba6ab8). A chunked
/// source answers past its extent from its index
/// ([`chunk_lookup::find_stored`]); one with no storage and a virtual one
/// read as unwritten there. External files place an element at its
/// row-major offset in the extent and read up to the end of their slots
/// (H5Defl.c:314-315), so a box runs past the slowest dimension as far as
/// they reach, and past any other would read another element's bytes. A
/// contiguous or compact block ends at the extent; libhdf5 reads the bytes
/// after it, which no element holds, and the box is refused.
fn check_source_box(
    info: &DatasetReadInfo,
    dims: &[u64],
    starts: &[u64],
    counts: &[u64],
) -> IoResult<()> {
    let unbounded = || vec![u64::MAX; dims.len()];
    if !storage_allocated(info) {
        return Ok(check_box(&unbounded(), starts, counts)?);
    }
    if !info.external_files.is_empty() {
        let mut reach = dims.to_vec();
        if let Some(rows) = reach.first_mut() {
            *rows = u64::MAX;
        }
        check_box(&reach, starts, counts)?;
        if counts.contains(&0) {
            return Ok(());
        }
        // The box's last element lies furthest into the files.
        let last = (0..dims.len()).try_fold(0u64, |at, d| {
            at.checked_mul(dims[d])?
                .checked_add(starts[d] + counts[d] - 1)
        });
        let held = (info.external_files.iter()).fold(0u64, |a, s| a.saturating_add(s.size));
        let end = last.and_then(|l| {
            l.checked_add(1)?
                .checked_mul(info.datatype.element_size() as u64)
        });
        if end.is_none_or(|end| end > held) {
            return Err(external_past_end());
        }
        return Ok(());
    }
    match info.layout {
        DataLayoutMessage::ChunkedV3 { .. }
        | DataLayoutMessage::ChunkedV4 { .. }
        | DataLayoutMessage::Virtual { .. } => Ok(check_box(&unbounded(), starts, counts)?),
        DataLayoutMessage::Contiguous { .. } | DataLayoutMessage::Compact { .. } => {
            Ok(check_box(dims, starts, counts)?)
        }
    }
}

/// `H5D__efl_read` reading past the slots of an external file list
/// (H5Defl.c:314-315 at eeba6ab8).
fn external_past_end() -> crate::io::IoError {
    crate::io::IoError::InvalidState("read past the logical end of the external file list".into())
}

/// `H5D__read`'s early exit for a dataset with no storage allocated (no
/// contiguous block, chunk index or external file list): `out` reads as
/// [`Unwritten::unallocated`], and `true` says nothing is left to read. A
/// dataset with no fill value defined and a fill time other than never has
/// no data at all, and libhdf5 refuses the read.
fn read_unallocated(
    info: &DatasetReadInfo,
    out: &mut [MaybeUninit<u8>],
    dst: ReadDst,
) -> IoResult<bool> {
    if storage_allocated(info) {
        return Ok(false);
    }
    if out.is_empty() {
        return Ok(true);
    }
    if info.fill == FillState::Undefined && info.fill_write_time != FILL_TIME_NEVER {
        return Err(crate::io::IoError::InvalidState(format!(
            "dataset '{}' has no storage allocated and no fill value defined, so no data \
             can be read",
            info.name
        )));
    }
    Unwritten::unallocated(info)?.lay(out, dst);
    Ok(true)
}

/// Fill an existing buffer in place with the dataset's tiled fill value (or
/// zero when no fill value is set), matching [`tiled_fill`]'s tiling.
///
/// Used to initialize a read destination — both an internally-allocated `Vec`
/// and a caller-provided read-into buffer (whose prior contents are arbitrary)
/// — so any region a chunked read leaves untouched reads back as the fill
/// value rather than stale bytes.
fn fill_tiled_into<B: Byte>(out: &mut [B], fill_value: Option<&[u8]>) {
    const TILE: usize = 1 << 16;
    let fv = match fill_value {
        Some(fv) if fv.iter().any(|&b| b != 0) => fv,
        _ => return out.fill(B::of(0)),
    };
    let len = out.len();
    let mut done = len.min(fv.len());
    B::copy_in(&mut out[..done], &fv[..done]);
    while done < len && done < TILE {
        let n = done.min(len - done);
        out.copy_within(..n, done);
        done += n;
    }
    let tile = done;
    while done < len {
        let n = tile.min(len - done);
        out.copy_within(..n, done);
        done += n;
    }
}

/// `HDF5_EXTFILE_PREFIX` and `HDF5_VDS_PREFIX` as they were the first time a
/// prefix was resolved. `H5D__init_package` reads both once, when the library
/// starts, and every `H5D__build_file_prefix` after that uses the copy, so a
/// variable changed while the process runs is never seen.
struct PrefixEnv {
    extfile: Option<String>,
    vds: Option<String>,
}

fn prefix_env() -> &'static PrefixEnv {
    static ENV: std::sync::OnceLock<PrefixEnv> = std::sync::OnceLock::new();
    ENV.get_or_init(|| PrefixEnv {
        extfile: std::env::var("HDF5_EXTFILE_PREFIX").ok(),
        vds: std::env::var("HDF5_VDS_PREFIX").ok(),
    })
}

/// Resolve the directory a raw-data file name is joined against, matching
/// libhdf5's `H5D__build_file_prefix` (H5Dint.c) for the given environment
/// value — `HDF5_EXTFILE_PREFIX` for External Data Files
/// ([`resolve_extfile_prefix`]), `HDF5_VDS_PREFIX` for Virtual Dataset
/// sources ([`resolve_vdsfile_prefix`]); both features route through the
/// same C function, just keyed on a different variable. `prop` is the dapl
/// property the variable falls back to, `None` when the caller has none —
/// which behaves exactly as an unset or empty one would.
///
/// `${ORIGIN}` expands to `source_dir` (the directory holding the open
/// HDF5 file); any other value is used as a literal prefix; unset, empty,
/// or `"."` means "no prefix" (`H5_combine_path`'s own default), so a
/// relative name resolves against the process's current directory instead.
fn resolve_file_prefix(
    env: Option<&str>,
    prop: Option<&str>,
    source_dir: &Path,
) -> Option<PathBuf> {
    // `H5D__build_file_prefix` reads the environment variable first and only
    // falls back to the property list when it is unset or empty
    // (H5Dint.c:1077-1082, :1085-1090) — so an environment prefix *shadows*
    // the property rather than being tried before it. What
    // `H5F_prefix_open_file` then tries before this is the raw environment
    // string, split on `:` and unexpanded, which is a different candidate
    // from the expansion built here.
    let prefix = match env.filter(|v| !v.is_empty()) {
        Some(v) => v,
        None => prop.filter(|v| !v.is_empty())?,
    };
    if prefix.is_empty() || prefix == "." {
        return None;
    }
    Some(match prefix.strip_prefix("${ORIGIN}") {
        Some(rest) => {
            let rest = rest.trim_start_matches(['/', '\\']);
            if rest.is_empty() {
                source_dir.to_path_buf()
            } else {
                source_dir.join(rest)
            }
        }
        None => PathBuf::from(prefix),
    })
}

/// Resolve the directory an external file list's stored names are joined
/// against — `HDF5_EXTFILE_PREFIX`, or `H5Pset_efile_prefix` when the
/// environment names none (see [`resolve_file_prefix`]).
///
/// The single owner of that rule for both directions of I/O: `H5D__efl_read`
/// and `H5D__efl_write` join against the same `shared->extfile_prefix`
/// (H5Defl.c:315-317, :429-431), which `H5D__build_file_prefix` built once
/// for the open that created the dataset's shared info.
pub(crate) fn resolve_extfile_prefix(prop: Option<&str>, source_dir: &Path) -> Option<PathBuf> {
    resolve_file_prefix(prefix_env().extfile.as_deref(), prop, source_dir)
}

/// Resolve the directory Virtual Dataset source file names are joined
/// against — `HDF5_VDS_PREFIX`, or `H5Pset_virtual_prefix` when the
/// environment names none (see [`resolve_file_prefix`]).
fn resolve_vdsfile_prefix(prop: Option<&str>, source_dir: &Path) -> Option<PathBuf> {
    resolve_file_prefix(prefix_env().vds.as_deref(), prop, source_dir)
}

/// Join a raw-data file `name` against a resolved prefix, matching
/// libhdf5's `H5_combine_path` (H5system.c): an absolute `name` is used
/// as-is regardless of the prefix, and no prefix means "relative to the
/// process's current directory" — both of which `Path::join` already
/// implements for an absolute joinee. Shared by External Data Files and
/// Virtual Dataset source resolution — both call the same C function.
///
/// `name` is the bytes the file stores, which libhdf5 opens as they are.
/// Unix does the same; elsewhere a path is text, so a name that is not UTF-8
/// is refused.
pub(crate) fn combine_prefixed_path(prefix: Option<&Path>, name: &[u8]) -> IoResult<PathBuf> {
    #[cfg(unix)]
    let name = Path::new(<std::ffi::OsStr as std::os::unix::ffi::OsStrExt>::from_bytes(name));
    #[cfg(not(unix))]
    let name = Path::new(std::str::from_utf8(name).map_err(|_| {
        crate::io::IoError::Unsupported(format!(
            "raw data file name \"{}\" is not UTF-8, which this platform cannot open",
            name.escape_ascii()
        ))
    })?);
    Ok(match prefix {
        Some(p) => p.join(name),
        None => name.to_path_buf(),
    })
}

/// Where `skip` bytes into an external slot at `offset` falls in its file,
/// refused once no `off_t` holds it, as `H5D__efl_read` and `H5D__efl_write`
/// refuse it (H5Defl.c:316, 430).
pub(crate) fn external_file_address(name: &[u8], offset: u64, skip: u64) -> IoResult<u64> {
    offset
        .checked_add(skip)
        .filter(|&at| at <= i64::MAX as u64)
        .ok_or_else(|| {
            crate::io::IoError::InvalidState(format!(
                "external file '{}' slot at offset {offset}, {skip} bytes in: \
                 external file address overflowed",
                name.escape_ascii()
            ))
        })
}

/// One slot's bytes as `H5D__efl_read` reads them (H5Defl.c:322-359): seek
/// to `at`, which fails where the file system cannot place it, then read,
/// zeroing whatever lies past the end of the file.
pub(crate) fn read_external_span<B: Byte>(
    mut file: std::fs::File,
    at: u64,
    dst: &mut [B],
) -> IoResult<()> {
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(at)).map_err(|e| {
        crate::io::IoError::InvalidState(format!(
            "unable to seek to {at} in external raw data file: {e}"
        ))
    })?;
    // SAFETY: a read stores only bytes.
    let dst = unsafe { B::as_uninit(dst) };
    let got = crate::io::file_handle::pread_upto(&file, at, dst).map_err(|e| {
        crate::io::IoError::InvalidState(format!("read error in external raw data file: {e}"))
    })?;
    dst[got..].fill(MaybeUninit::new(0));
    Ok(())
}

/// Read `len` bytes starting at *dataset-relative* offset `skip` from an
/// external file list into `out`, walking slots by cumulative declared
/// size exactly like libhdf5's `H5D__efl_read` (H5Defl.c). A read past an
/// individual slot's actual on-disk length reads back as zero — the file
/// backing a slot may be shorter than the space the layout reserved in
/// it — but a read past the *total* declared size of the file list is
/// still an error, matching `H5D__efl_read`'s own "read past logical end
/// of file" check.
///
/// An `H5O_EFL_UNLIMITED` last slot needs no special case: the walk below
/// never steps past it (`skip >= u64::MAX` is never true), which is upstream's
/// `H5O_EFL_UNLIMITED == size || addr < cur + size`, and the read it then
/// takes is the whole remainder, bounded by whatever the file physically
/// holds.
fn read_external_file_bytes(
    external_files: &[ExternalSlot],
    extfile_prefix: Option<&Path>,
    mut skip: u64,
    out: &mut [MaybeUninit<u8>],
) -> IoResult<()> {
    let mut slot_idx = 0usize;
    while slot_idx < external_files.len() && skip >= external_files[slot_idx].size {
        skip -= external_files[slot_idx].size;
        slot_idx += 1;
    }

    let mut written = 0usize;
    while written < out.len() {
        let Some(slot) = external_files.get(slot_idx) else {
            return Err(external_past_end());
        };
        let at = external_file_address(&slot.name, slot.offset, skip)?;
        let full_path = combine_prefixed_path(extfile_prefix, &slot.name)?;
        let ext_file = std::fs::File::open(&full_path).map_err(|e| {
            crate::io::IoError::InvalidState(format!(
                "unable to open external raw data file {}: {e}",
                full_path.display()
            ))
        })?;
        let avail_in_slot = slot.size.saturating_sub(skip);
        let want = (out.len() - written) as u64;
        let this_read = avail_in_slot.min(want) as usize;
        read_external_span(ext_file, at, &mut out[written..written + this_read])?;

        written += this_read;
        skip = 0;
        slot_idx += 1;
    }
    Ok(())
}

/// Recursion ceiling for virtual dataset nesting (a VDS whose source is
/// itself a VDS — possibly in another file). Bounded so a crafted cyclic
/// mapping chain fails cleanly instead of recursing until the stack
/// overflows; real VDS chains do not nest anywhere near this deep.
const MAX_VIRTUAL_DEPTH: usize = 16;

/// Replace every unlimited mapping with the concrete mapping its open-time
/// resolution makes it — the clipped selections `H5D__virtual_set_extent_unlim`
/// leaves in `clipped_virtual_select` / `clipped_source_select` for a read to
/// use (`H5D__virtual_read` never sees the unclipped ones).
///
/// A mapping with no resolution recorded is passed through unchanged, which is
/// what a bounded mapping needs and what a mapping list written before this
/// pass existed reduces to.
fn concrete_virtual_mappings(
    list: &VirtualMappingList,
    resolution: &[MappingResolution],
) -> IoResult<Vec<VirtualMapping>> {
    let mut out = Vec::with_capacity(list.mappings.len());
    for (i, m) in list.mappings.iter().enumerate() {
        match resolution.get(i) {
            Some(MappingResolution::Unlimited {
                virtual_clip,
                source_clip,
            }) => out.push(VirtualMapping {
                virtual_selection: m.virtual_selection.clip_unlimited(*virtual_clip)?,
                source_selection: m.source_selection.clip_unlimited(*source_clip)?,
                ..built_names(m, 0)?
            }),
            // One printf mapping is a whole family: block `j` of the virtual
            // selection (`H5S_hyper_get_unlim_block`) is filled by the source
            // dataset whose name substitutes `j`, taking the mapping's whole
            // (limited) source selection. Only the blocks that have a source
            // become mappings — a non-zero printf gap leaves the others
            // inside the extent, reading as the fill value.
            Some(MappingResolution::Printf { present, .. }) => {
                let Some(r) = regular_hyperslab(&m.virtual_selection) else {
                    continue;
                };
                let rank = r.start.len();
                for &j in present {
                    out.push(VirtualMapping {
                        virtual_selection: Selection::Hyperslab {
                            rank,
                            form: Hyperslab::Regular(r.unlim_block(j)),
                        },
                        ..built_names(m, j)?
                    });
                }
            }
            _ => out.push(built_names(m, 0)?),
        }
    }
    Ok(out)
}

/// One mapping with both source names built for block `blockno` —
/// `H5D__virtual_build_source_name`. A mapping with no substitutions still
/// goes through this, because that is where `%%` is unescaped: upstream uses
/// the parsed name rather than the stored one for an ordinary mapping too
/// (`H5D__virtual_load_layout`).
fn built_names(m: &VirtualMapping, blockno: u64) -> IoResult<VirtualMapping> {
    Ok(VirtualMapping {
        source_file_name: parse_source_name(&m.source_file_name)?.build(blockno),
        source_dset_name: parse_source_name(&m.source_dset_name)?.build(blockno),
        ..m.clone()
    })
}

/// A virtual dataset's mappings as its reads find them: the concrete
/// mappings one resolution makes of the stored list, with each virtual
/// selection's bounding box packed in a [`BoxTree`]
/// (`H5D__virtual_build_tree`, H5Dvirtual.c). A selection with no box of the
/// dataset's rank (`H5S_SEL_ALL`, `H5S_SEL_NONE`) is met by every read.
///
/// A plan is made for one extent, `dims`, and each mapping's virtual
/// selection is resolved against it the first time a read meets it.
struct VirtualPlan {
    dims: Vec<u64>,
    mappings: Vec<VirtualMapping>,
    /// The extent a mapping's virtual selection is resolved against when it
    /// reaches past `dims`, as a printf block the extent cuts through does:
    /// `H5D__virtual_pre_io` projects the whole block onto its source and
    /// reads only what lies inside the extent.
    covering: Vec<Option<Box<[u64]>>>,
    resolved: Vec<std::sync::OnceLock<Result<ResolvedSelection, String>>>,
    source_resolved: Vec<std::sync::OnceLock<SourceResolution>>,
    tree: BoxTree,
    unboxed: Vec<usize>,
}

impl VirtualPlan {
    fn new(
        list: &VirtualMappingList,
        resolution: &[MappingResolution],
        dims: &[u64],
    ) -> IoResult<Self> {
        let rank = dims.len();
        let mappings = concrete_virtual_mappings(list, resolution)?;
        let (mut boxed, mut unboxed) = (Vec::new(), Vec::new());
        let mut covering = Vec::with_capacity(mappings.len());
        for (i, m) in mappings.iter().enumerate() {
            match m.virtual_selection.bounds() {
                Some((lo, hi)) if lo.len() == rank => {
                    covering.push(hi.iter().zip(dims).any(|(&h, &d)| h >= d).then(|| {
                        hi.iter()
                            .zip(dims)
                            .map(|(&h, &d)| d.max(h.saturating_add(1)))
                            .collect()
                    }));
                    boxed.push(BoxEntry::new(i, lo, hi));
                }
                _ => {
                    covering.push(None);
                    unboxed.push(i);
                }
            }
        }
        Ok(Self {
            dims: dims.to_vec(),
            covering,
            resolved: mappings.iter().map(|_| Default::default()).collect(),
            source_resolved: mappings.iter().map(|_| Default::default()).collect(),
            tree: BoxTree::new(rank, boxed),
            mappings,
            unboxed,
        })
    }

    /// The mappings whose virtual selection's bounding box meets the
    /// non-empty region `[starts, starts + counts)`, in mapping order, which
    /// is the order a later mapping overwrites an earlier one in.
    fn meeting(&self, starts: &[u64], counts: &[u64]) -> impl Iterator<Item = usize> {
        let mut hits = self.unboxed.clone();
        self.tree.search(starts, counts, &mut hits);
        hits.sort_unstable();
        hits.into_iter()
    }

    fn virtual_extent(&self, i: usize) -> &[u64] {
        self.covering[i].as_deref().unwrap_or(&self.dims)
    }

    fn virtual_selection(&self, i: usize) -> Result<&ResolvedSelection, &str> {
        self.resolved[i]
            .get_or_init(|| {
                self.mappings[i]
                    .virtual_selection
                    .resolve(self.virtual_extent(i))
                    .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(String::as_str)
    }

    /// Mapping `i`'s source selection resolved against the source extent
    /// `dims`; the resolution against the first extent a read saw is kept.
    /// The selection stays where the mapping puts it when the source is
    /// smaller (`H5S_extent_copy`, H5Dvirtual.c:1453-1457 at eeba6ab8), so
    /// it is resolved in the extent that holds both.
    fn source_selection(
        &self,
        i: usize,
        dims: &[u64],
    ) -> Result<std::borrow::Cow<'_, ResolvedSelection>, String> {
        let resolve = || {
            let sel = &self.mappings[i].source_selection;
            let holding: Vec<u64> = match sel.bounds() {
                Some((_, hi)) if hi.len() == dims.len() => dims
                    .iter()
                    .zip(&hi)
                    .map(|(&d, &h)| d.max(h.saturating_add(1)))
                    .collect(),
                _ => dims.to_vec(),
            };
            sel.resolve(&holding).map_err(|e| e.to_string())
        };
        let (held_dims, held) = self.source_resolved[i].get_or_init(|| (dims.to_vec(), resolve()));
        if held_dims == dims {
            held.as_ref()
                .map(std::borrow::Cow::Borrowed)
                .map_err(Clone::clone)
        } else {
            resolve().map(std::borrow::Cow::Owned)
        }
    }
}

type SourceResolution = (Vec<u64>, Result<ResolvedSelection, String>);

/// A dataset's name and the extent a space query resolved for it.
pub(crate) type RefreshedExtent = (String, Vec<u64>);

/// What one read of a dataset is resolved under: the open it is read
/// through, and the extent that open gave a virtual dataset.
pub(crate) struct ReadView {
    open: DatasetOpenToken,
    /// `None`: the extent the catalog entry stores.
    extent: Option<std::sync::Arc<OpenExtent>>,
}

impl ReadView {
    /// A read through `open`, at the extent it holds.
    fn of(open: DatasetOpenToken) -> Self {
        let extent = open.extent();
        Self { open, extent }
    }

    fn access(&self) -> &DatasetAccess {
        &self.open.access
    }

    /// The extent the read sees, given the dataset's catalog entry.
    pub(crate) fn dims<'a>(&'a self, info: &'a DatasetReadInfo) -> &'a [u64] {
        self.extent
            .as_ref()
            .map_or(&info.dataspace.dims, |e| &e.dims)
    }
}

/// One hyperslab read of a dataset: the box, what the dataset is resolved
/// under for it, how deep in virtual-dataset nesting it sits (`0` for a read
/// no virtual dataset reached), and the caller's destination fact.
#[derive(Clone, Copy)]
struct SliceRead<'a> {
    /// The reader the read began at; see [`Hdf5Reader::vds_source_file`].
    origin: &'a Hdf5Reader,
    view: &'a ReadView,
    starts: &'a [u64],
    counts: &'a [u64],
    depth: usize,
    dst: ReadDst,
}

/// How a dataset's elements reach a read's memory type: a virtual dataset
/// converts each of its sources straight to it (`H5D__virtual_read_one_src`,
/// H5Dvirtual.c:3298 at eeba6ab8); any other is read as its stored image,
/// converted when its datatype is another.
enum ToMemory<'a> {
    Virtual(&'a DatatypeMessage),
    Stored(Option<Conversion>),
}

impl<'a> ToMemory<'a> {
    /// Whether the read writes every byte of its destination, rather than
    /// converting over some that it keeps. A virtual dataset's may keep an
    /// element no mapping places, at any depth of nesting
    /// ([`Hdf5Reader::read_virtual_into`]).
    fn writes_whole(&self) -> bool {
        match self {
            Self::Virtual(_) => false,
            Self::Stored(cast) => cast.as_ref().is_none_or(Conversion::writes_whole),
        }
    }

    fn of(info: &DatasetReadInfo, mem: &'a DatatypeMessage) -> IoResult<Self> {
        Ok(match info.layout {
            DataLayoutMessage::Virtual { .. } => Self::Virtual(mem),
            _ => Self::Stored(Conversion::between(&info.datatype, mem)?),
        })
    }
}

/// The regular (start, stride, count, block) form behind a selection, or
/// `None` — the only form `H5S_UNLIMITED` can appear in, so every unlimited
/// computation goes through it.
fn regular_hyperslab(sel: &Selection) -> Option<&RegularHyperslab> {
    match sel {
        Selection::Hyperslab {
            form: Hyperslab::Regular(r),
            ..
        } => Some(r),
        _ => None,
    }
}

/// `len` consecutive elements of a selection, starting `pos` elements into
/// the order H5S iterates it in, that land at element `to` of a read's
/// output.
#[derive(Clone, Copy)]
struct Placement {
    pos: u64,
    to: u64,
    len: u64,
}

/// `len` elements read from element `at` of one source box, landing at
/// element `to` of a read's output.
#[derive(Clone, Copy)]
struct Take {
    at: u64,
    to: u64,
    len: u64,
}

/// Where the elements `target` selects out of an extent `dims` fall in the
/// non-empty region `[starts, counts)` of it, as element offsets into a
/// row-major buffer shaped like `counts`: each selected element inside the
/// region once, in increasing `pos`, and none outside it —
/// `H5S_select_project_intersection` of the region onto the read's memory
/// space (H5Dvirtual.c `H5D__virtual_pre_io`), into `placed`. `words` is
/// scratch.
fn place_in_region(
    target: &ResolvedSelection,
    dims: &[u64],
    starts: &[u64],
    counts: &[u64],
    placed: &mut Vec<Placement>,
    words: &mut Vec<u64>,
) -> IoResult<()> {
    placed.clear();
    let mut pos = 0u64;
    if starts.iter().all(|&s| s == 0) && counts == dims {
        for r in &target.runs {
            push(
                placed,
                Placement {
                    pos,
                    to: r.offset_in_extent,
                    len: r.len,
                },
            )?;
            pos += r.len;
        }
        return Ok(());
    }
    let rank = dims.len();
    let [strides, at, n, rel] = rank_arrays(words, rank);
    fill_strides(strides, dims, 1);
    let first: u64 = starts.iter().zip(&*strides).map(|(s, t)| s * t).sum();
    let last: u64 = (0..dims.len())
        .map(|d| (starts[d] + counts[d] - 1) * strides[d])
        .sum();
    for r in &target.runs {
        let run_pos = pos;
        pos += r.len;
        if r.offset_in_extent > last || r.offset_in_extent + r.len <= first {
            continue;
        }
        for_each_stretch_box(dims, r.offset_in_extent, r.len, |b_start, b_count| {
            for d in 0..rank {
                let lo = b_start[d].max(starts[d]);
                let hi = (b_start[d] + b_count[d]).min(starts[d] + counts[d]);
                if hi <= lo {
                    return Ok(());
                }
                (at[d], n[d], rel[d]) = (lo, hi - lo, lo - starts[d]);
            }
            for_each_dual_run(counts, rel, dims, at, n, 1, |to, in_extent, len| {
                let pos = run_pos + (in_extent - r.offset_in_extent);
                let len = len as u64;
                Ok(push(placed, Placement { pos, to, len })?)
            })
        })?;
    }
    Ok(())
}

/// `words`, zeroed, carved into `N` arrays of `rank` words each.
fn rank_arrays<const N: usize>(words: &mut Vec<u64>, rank: usize) -> [&mut [u64]; N] {
    words.clear();
    words.resize(N * rank, 0);
    let mut rest = words.as_mut_slice();
    std::array::from_fn(|_| {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(rank);
        rest = tail;
        head
    })
}

/// How [`read_placements`] reads one box of its source: `read(starts,
/// counts, buf, dst)` fills `buf` with it, writing every byte of `buf` when
/// `whole`, and otherwise converting over the bytes `buf` holds.
struct SourceRead<F> {
    read: F,
    whole: bool,
}

/// Read the elements `placements` take from `source` into `out`, one box of
/// it at a time through `source_read`.
///
/// The two sides are paired element by element in their own iteration
/// order — `H5S_select_project_intersection` (H5Sselect.c:2402) walks a VDS
/// mapping's virtual and source selections with one iterator each and
/// matches the two streams off one against one, so ranks may differ, and so
/// may the boxes each side decomposes into: a source `H5S_SEL_ALL` over a
/// 2x4 dataset legitimately fills two 1x4 blocks of a virtual dataset.
///
/// A source box is read once, over the bounding box of what is taken from
/// it, when that is at most twice what is taken and the read is whole;
/// otherwise each taken stretch is read on its own, straight into `out`,
/// which must already hold its pages and keeps the bytes such a read leaves.
/// `takes` and `words` are scratch.
fn read_placements<B: Byte>(
    source_read: SourceRead<
        impl FnMut(&[u64], &[u64], &mut [MaybeUninit<u8>], ReadDst) -> IoResult<()>,
    >,
    source: &ResolvedSelection,
    placements: &[Placement],
    element_size: u64,
    out: &mut [B],
    takes: &mut Vec<(usize, Take)>,
    words: &mut Vec<u64>,
) -> IoResult<()> {
    let SourceRead {
        read: mut read_source_box,
        whole,
    } = source_read;
    takes.clear();
    let (mut si, mut run_pos) = (0usize, 0u64);
    for p in placements {
        let (mut pos, mut to, mut len) = (p.pos, p.to, p.len);
        while len > 0 {
            let r = source.runs.get(si).ok_or_else(|| {
                crate::io::IoError::InvalidState(
                    "a selection read places more elements than its source selection holds".into(),
                )
            })?;
            if pos >= run_pos + r.len {
                run_pos += r.len;
                si += 1;
                continue;
            }
            let k = pos - run_pos;
            let n = (r.len - k).min(len);
            let at = r.offset_in_box + k;
            push(takes, (r.box_index, Take { at, to, len: n }))?;
            (pos, to, len) = (pos + n, to + n, len - n);
        }
    }
    takes.sort_unstable_by_key(|&(b, t)| (b, t.at));

    let bytes = |n: u64| crate::format::bytes::to_usize(n * element_size);
    for group in takes.chunk_by(|a, b| a.0 == b.0) {
        let (box_start, box_count) = &source.boxes[group[0].0];
        let [lo, hi, l, h, sub, sub_start, zeros, rel, abs] = rank_arrays(words, box_count.len());
        let t0 = group[0].1;
        stretch_bounds(box_count, t0.at, t0.len, lo, hi);
        for (_, t) in &group[1..] {
            stretch_bounds(box_count, t.at, t.len, l, h);
            for d in 0..lo.len() {
                lo[d] = lo[d].min(l[d]);
                hi[d] = hi[d].max(h[d]);
            }
        }
        for (s, (l, h)) in sub.iter_mut().zip(lo.iter().zip(&*hi)) {
            *s = h - l + 1;
        }
        let span = crate::format::messages::dataspace::element_count(sub);
        let wanted: u64 = group.iter().map(|(_, t)| t.len).sum();
        if let Some(span) = span.filter(|&s| whole && group.len() > 1 && s <= 2 * wanted) {
            for (s, (b, l)) in sub_start.iter_mut().zip(box_start.iter().zip(&*lo)) {
                *s = b + l;
            }
            let mut buf = alloc_tiled_fill(bytes(span)?, None)?;
            // SAFETY: a read stores only bytes.
            let room = unsafe { Byte::as_uninit(&mut buf) };
            read_source_box(sub_start, sub, room, ReadDst::Fresh)?;
            for (_, t) in group {
                let mut to = bytes(t.to)?;
                for_each_stretch_box(box_count, t.at, t.len, |s, c| {
                    for (r, (s, l)) in rel.iter_mut().zip(s.iter().zip(&*lo)) {
                        *r = s - l;
                    }
                    for_each_dual_row(c, zeros, sub, rel, c, element_size, |row| {
                        copy_row(&mut out[to..], &buf, &row)
                    })?;
                    to += bytes(c.iter().product())?;
                    Ok(())
                })?;
            }
        } else {
            for (_, t) in group {
                let mut to = bytes(t.to)?;
                for_each_stretch_box(box_count, t.at, t.len, |s, c| {
                    for (a, (s, b)) in abs.iter_mut().zip(s.iter().zip(box_start)) {
                        *a = s + b;
                    }
                    let n = bytes(c.iter().product())?;
                    // SAFETY: a read stores only bytes.
                    let piece = unsafe { B::as_uninit(&mut out[to..to + n]) };
                    read_source_box(abs, c, piece, ReadDst::Reused)?;
                    to += n;
                    Ok(())
                })?;
            }
        }
    }
    Ok(())
}

/// Read and decode the global-heap collection at `addr`, applying the
/// validation of libhdf5's `H5HG__cache_heap_deserialize`: the `GCOL`
/// signature must be present and the declared size at least `H5HG_MINSIZE`
/// (4096 bytes). There is no upper size cap — libhdf5 has none, and this
/// crate's writers put a whole write call's strings into one collection,
/// which a cap would turn into silent data loss.
///
/// Returns the collection and its declared size. Loaded as libhdf5 loads
/// one (`H5HG__cache_heap_get_final_load_size`): `H5HG_MINSIZE` bytes, then
/// the rest of its declared size.
pub(crate) fn read_heap_collection_from(
    handle: &FileHandle,
    ctx: &FormatContext,
    addr: u64,
) -> IoResult<(GlobalHeapCollection, usize)> {
    let ss = ctx.sizeof_size as usize;
    let header_len = 4 + 1 + 3 + ss;
    let image = handle.load_speculative(addr, GCOL_MIN_SIZE, |b| {
        GlobalHeapCollection::decode_size(b, ctx).unwrap_or(b.len())
    })?;
    if image.len() < header_len || image[0..4] != *b"GCOL" {
        return Err(crate::io::IoError::InvalidState(format!(
            "bad global heap collection signature at address {addr:#x}"
        )));
    }
    let declared = crate::format::bytes::to_usize(read_uint(&image[8..], ss))?;
    if declared < GCOL_MIN_SIZE {
        return Err(crate::io::IoError::InvalidState(format!(
            "global heap collection at address {addr:#x} declares size {declared}, \
             below the 4096-byte minimum"
        )));
    }
    let (coll, _) = GlobalHeapCollection::try_decode(&image[..declared], ctx)?;
    Ok((coll, declared))
}

/// The chunks a read made room for in a session's cache and has yet to
/// hand an image: dropped with some left, by a read that failed, the cache
/// is told each could not be read.
struct Admitted<'a> {
    session: &'a dyn SessionChunks,
    coords: std::collections::VecDeque<Vec<u64>>,
}

impl Drop for Admitted<'_> {
    fn drop(&mut self) {
        for at in self.coords.drain(..) {
            self.session.loaded(&at, None);
        }
    }
}

/// One chunk's on-disk read request, built by a read path before any I/O.
struct ChunkReadJob {
    /// Byte offset of the chunk's stored bytes.
    addr: u64,
    /// Number of bytes to read.
    len: usize,
    /// The filters this chunk skipped when it was stored through the read's
    /// pipeline, or `None` when it is stored as its raw image.
    filter_mask: Option<u32>,
}

/// Read one chunk's raw bytes according to its job.
fn read_job_bytes(handle: &FileHandle, j: &ChunkReadJob) -> IoResult<Vec<u8>> {
    Ok(handle.read_at(j.addr, j.len as u64)?)
}

/// What one positioned read costs, in bytes a [`Sieve`] read takes in for
/// nothing. A run joins the read that spans its neighbours when its gap plus
/// half its length is under this: the gap is read for nothing, and the run's
/// own bytes are only copied out once more. Measured on Linux 6.14 with the
/// file in the page cache, as the time of 2048 runs of `L` bytes `G` apart
/// read through 64 KiB sieve reads over the time of reading each on its own:
///
/// ```text
/// L \ G   1024  2048  3072  4096  6144  8192  16384
/// 8       0.24  0.57  0.77  0.95  1.33  1.69   2.91
/// 1024    0.62  0.78  0.91  1.09  1.39  1.68   2.60
/// 2048    0.74  0.87  0.97  1.16  1.37  1.62   2.52
/// 4096    0.89  0.99  1.05  1.23  1.35  1.60   2.42
/// 8192    1.05  1.11  1.15  1.27  1.36  1.54   2.10
/// ```
const PREAD_COST_BYTES: u64 = 4 * 1024;

/// Whether a run of `len` bytes `gap` bytes past what a sieve read holds
/// costs less read with it than on its own ([`PREAD_COST_BYTES`]).
fn worth_joining(gap: u64, len: u64) -> bool {
    gap + len / 2 < PREAD_COST_BYTES
}

/// One chunk's intersection with the read box, in global dataset indices.
/// The box alone bounds it: a box inside the extent keeps it there, and a
/// virtual source's box past the extent takes the chunk as stored, as
/// `H5D__chunk_read` reads a chunk whole (H5Dchunk.c:2891 at eeba6ab8).
///
/// The single derivation of chunk ∩ selection:
/// [`for_each_chunk_row`] decomposes this box into contiguous runs and
/// [`ChunkOverlap::bytes`] measures it, so what a plan is measured to cover
/// and what the same plan places can never disagree.
struct ChunkOverlap {
    lo: Vec<u64>,
    hi: Vec<u64>,
}

impl ChunkOverlap {
    /// `None` when the chunk and the read box do not meet. A corrupt index can
    /// place a chunk past the extent, so the arithmetic saturates and an empty
    /// span simply yields `None`.
    fn of(place: &ChunkPlacement, chunk_coords: &[u64]) -> Option<Self> {
        let ChunkPlacement {
            geo: ChunkOutputGeometry {
                dims, chunk_dims, ..
            },
            starts,
            counts,
        } = *place;
        let ndims = dims.len();
        if ndims == 0 {
            return None;
        }
        let mut lo = vec![0u64; ndims];
        let mut hi = vec![0u64; ndims];
        for d in 0..ndims {
            let origin = chunk_coords[d].saturating_mul(chunk_dims[d]);
            let chunk_end = origin.saturating_add(chunk_dims[d]);
            let sel_end = starts[d].saturating_add(counts[d]);
            lo[d] = origin.max(starts[d]);
            hi[d] = chunk_end.min(sel_end);
            if lo[d] >= hi[d] {
                return None;
            }
        }
        Some(Self { lo, hi })
    }

    /// Output bytes this overlap covers — exactly the summed length of the
    /// runs [`for_each_chunk_row`] yields for the same chunk.
    fn bytes(&self, element_size: u64) -> u64 {
        self.lo
            .iter()
            .zip(&self.hi)
            .map(|(&l, &h)| h - l)
            .product::<u64>()
            .saturating_mul(element_size)
    }
}

/// Output bytes a chunk plan covers, counting each chunk-grid slot once.
///
/// Distinct slots own disjoint boxes of the index space and one chunk's runs
/// are disjoint from each other, so this sum is the exact volume of their
/// union — provided a slot a corrupt index names twice is counted once, which
/// is what `seen` is for. The caller compares it against the output length:
/// anything short means some output byte belongs to a chunk this plan will not
/// place, and only then does the fill value have to go down first.
fn planned_coverage(place: &ChunkPlacement, jobs: &[Option<ChunkReadJob>], coords: &[u64]) -> u64 {
    let rank = place.geo.dims.len();
    if rank == 0 {
        return 0;
    }
    let mut seen: std::collections::HashSet<&[u64]> = std::collections::HashSet::new();
    let mut covered = 0u64;
    for (i, job) in jobs.iter().enumerate() {
        if job.is_none() {
            continue;
        }
        let c = &coords[i * rank..(i + 1) * rank];
        if !seen.insert(c) {
            continue;
        }
        if let Some(overlap) = ChunkOverlap::of(place, c) {
            covered = covered.saturating_add(overlap.bytes(place.geo.element_size));
        }
    }
    covered
}

/// Walk the contiguous byte runs of one chunk's intersection with the read box
/// `[starts, starts + counts)`, a [`RunRow`] at a time, `dst` the offset in the
/// output and `src` the offset in the chunk image.
///
/// The rows are [`for_each_dual_row`]'s over the chunk and the output, so a
/// trailing dimension the box spans in both joins the run, as
/// `H5S__hyper_iter_init` flattens it (H5Shyper.c:609-618 at eeba6ab8). The
/// single owner of chunk placement geometry: [`copy_chunk_runs`] copies these
/// runs out of a decoded chunk image and [`read_chunk_runs_into`] reads the
/// same runs straight out of the file, so the two cannot place a byte
/// differently. A full read passes the whole extent as the box, which is why
/// it needs no placement path of its own.
///
/// A row reaching past the first `image` bytes of the chunk comes a run at a
/// time, and a run reaching past them is cut after the last whole last-axis
/// row of the box those bytes hold, so a chunk read short places those rows;
/// the callers skip the rest of the run.
fn for_each_chunk_row(
    place: &ChunkPlacement,
    chunk_coords: &[u64],
    image: u64,
    mut f: impl FnMut(RunRow) -> IoResult<()>,
) -> IoResult<()> {
    let ChunkPlacement {
        geo:
            ChunkOutputGeometry {
                chunk_dims,
                element_size,
                ..
            },
        starts,
        counts,
    } = *place;
    // Global intersection box [lo, hi) of chunk ∩ selection; `None`
    // covers the rank-0 case.
    let Some(ChunkOverlap { lo, hi }) = ChunkOverlap::of(place, chunk_coords) else {
        return Ok(());
    };
    let in_output: Vec<u64> = lo.iter().zip(starts).map(|(l, s)| l - s).collect();
    let in_chunk: Vec<u64> = lo
        .iter()
        .zip(chunk_coords.iter().zip(chunk_dims))
        .map(|(l, (c, k))| l - c.saturating_mul(*k))
        .collect();
    let extent: Vec<u64> = lo.iter().zip(&hi).map(|(l, h)| h - l).collect();
    let row_bytes = extent[extent.len() - 1] * element_size;
    for_each_dual_row(
        counts,
        &in_output,
        chunk_dims,
        &in_chunk,
        &extent,
        element_size,
        |row| {
            if row.src_end() <= image {
                return f(row);
            }
            for k in 0..row.n {
                let (dst, src) = row.run(k);
                let len = row.len;
                let held = image
                    .saturating_sub(src)
                    .checked_div(row_bytes)
                    .map_or(0, |rows| rows * row_bytes);
                match usize::try_from(held) {
                    Ok(held) if held > 0 && held < len => {
                        f(RunRow::single(dst, src, held))?;
                        f(RunRow::single(
                            dst + held as u64,
                            src + held as u64,
                            len - held,
                        ))?;
                    }
                    _ => f(RunRow::single(dst, src, len))?,
                }
            }
            Ok(())
        },
    )
}

/// Copy one decoded chunk image's intersection with the read box into
/// `output`.
///
/// A run reaching past the image — a chunk read short at the end of the file —
/// or past the output cannot be copied; it is appended to `skipped` as the
/// output range `(offset, length)` nothing wrote, which is what
/// [`place_chunk_jobs`] fills with the fill value.
fn copy_chunk_runs(
    chunk_data: &[u8],
    output: &mut [MaybeUninit<u8>],
    place: &ChunkPlacement,
    chunk_coords: &[u64],
    skipped: &mut Vec<(usize, usize)>,
) -> IoResult<()> {
    for_each_chunk_row(place, chunk_coords, chunk_data.len() as u64, |row| {
        if copy_row(output, chunk_data, &row).is_ok() {
            return Ok(());
        }
        for k in 0..row.n {
            let one = row.sub(k, 1);
            if copy_row(output, chunk_data, &one).is_err() {
                let d = crate::format::bytes::to_usize(one.dst).unwrap_or(usize::MAX);
                push_skipped(skipped, output.len(), d, one.len);
            }
        }
        Ok(())
    })
}

/// Record the output range `[dst, dst + len)` as one nothing wrote, clamped to
/// the output so a range a corrupt geometry pushed past the end never widens
/// into a slice the fill would panic on.
fn push_skipped(skipped: &mut Vec<(usize, usize)>, out_len: usize, dst: usize, len: usize) {
    let start = dst.min(out_len);
    let end = dst.saturating_add(len).min(out_len);
    if start < end {
        skipped.push((start, end - start));
    }
}

/// Read one unfiltered chunk's intersection with the read box straight from
/// the file into the sieve's output, never materializing the chunk.
///
/// An unfiltered chunk's stored bytes are the dataset's bytes in the dataset's
/// own order, so its runs read through the [`Sieve`] as a contiguous
/// dataset's do: the byte ranges libhdf5 reads for the same selection, never
/// more than the whole chunk (`H5D__chunk_read`, H5Dchunk.c:2891 at
/// eeba6ab8). The sieve's offsets are file addresses. `job.len` is how many
/// bytes of the chunk the whole-chunk read would have held, so the runs placed
/// here are exactly the runs [`copy_chunk_runs`] would have placed out of that
/// image.
///
/// Returns whether the chunk's bytes landed in the output; `false` means the
/// caller must still read the chunk whole, and the `skipped` ranges this call
/// appended are the caller's to discard (the whole-chunk path records its
/// own). That happens when no run of the chunk can be read, and when a read
/// fails — the whole-chunk path owns both the error and the short read a
/// truncated file gives, and re-places any run already placed here from the
/// same file offsets, so a fallback never leaves a half-written output.
fn read_chunk_runs_into<R: FnMut(u64, &mut [MaybeUninit<u8>], ReadDst) -> IoResult<()>>(
    job: &ChunkReadJob,
    place: &ChunkPlacement,
    chunk_coords: &[u64],
    sieve: &mut Sieve<'_, '_, R>,
    skipped: &mut Vec<(usize, usize)>,
) -> bool {
    let (addr, image_len) = (job.addr, job.len as u64);
    // A chunk the index places past the end of the address space is left to
    // the whole-chunk read, which fails on it.
    if addr.checked_add(image_len).is_none() {
        return false;
    }
    let out_len = sieve.io.out.len() as u64;
    let mut placed = false;
    let planned = for_each_chunk_row(place, chunk_coords, image_len, |row| {
        let stored = |row: RunRow| RunRow {
            src: addr + row.src,
            ..row
        };
        if row.src_end() <= image_len && row.dst_end() <= out_len {
            placed = true;
            return sieve.push(stored(row));
        }
        for k in 0..row.n {
            let one = row.sub(k, 1);
            if one.src_end() <= image_len && one.dst_end() <= out_len {
                placed = true;
                sieve.push(stored(one))?;
            } else {
                let d = crate::format::bytes::to_usize(one.dst).unwrap_or(usize::MAX);
                push_skipped(skipped, out_len as usize, d, one.len);
            }
        }
        Ok(())
    });
    // Nothing to place, which only a chunk outside the extent or a short
    // image produces, is left to the whole-chunk path so a chunk that cannot
    // be read at all still fails there.
    let done = placed && planned.is_ok() && sieve.flush().is_ok();
    if !done {
        sieve.spans.rows.clear();
    }
    done
}

/// Runs of a selection in increasing order of their stored offset `src`,
/// gathered into spans of stored bytes as libhdf5's sieve buffer gathers them
/// (`H5D__contig_readvv_sieve_cb` and `H5D__contig_writevv_sieve_cb`,
/// H5Dcontig.c:1034 and :1293 at eeba6ab8): runs that lie close together
/// share one span, of at most [`SIEVE_BYTES`], moved by one I/O; a run long
/// enough to repay an I/O of its own, or too far from its neighbours to share
/// one, moves on its own ([`worth_joining`]).
#[derive(Default)]
pub(crate) struct Spans {
    /// The stored bytes the rows waiting in `rows` span.
    start: u64,
    end: u64,
    rows: Vec<RunRow>,
}

/// What moves the runs of a [`Spans`] between the file and memory.
pub(crate) trait SpanIo {
    /// Move the one run of `run` on its own.
    fn run(&mut self, run: &RunRow) -> IoResult<()>;
    /// Move the runs of `rows` through one I/O of the stored bytes
    /// `start..end` they span.
    fn span(&mut self, start: u64, end: u64, rows: &[RunRow]) -> IoResult<()>;
}

impl Spans {
    /// Move the runs of `row`, or hold them for the span the next rows share.
    pub(crate) fn push(&mut self, mut row: RunRow, io: &mut impl SpanIo) -> IoResult<()> {
        let len = row.len as u64;
        let long = !worth_joining(0, len);
        let sparse = long || !worth_joining(row.src_step.saturating_sub(len), len);
        loop {
            let joins = !self.rows.is_empty()
                && !long
                && row.src >= self.end
                && worth_joining(row.src - self.end, len)
                && row.src + len - self.start <= SIEVE_BYTES;
            if !joins {
                self.flush(io)?;
            }
            // A run no span shares, nor its row's next run, moves on its own;
            // only a row's last short run waits for the next row.
            if !joins && sparse && (row.n > 1 || long) {
                io.run(&row.sub(0, 1))?;
                if row.n == 1 {
                    return Ok(());
                }
                row = row.sub(1, row.n - 1);
                continue;
            }
            if self.rows.is_empty() {
                self.start = row.src;
            }
            let room = SIEVE_BYTES - (row.src + len - self.start);
            let take = match row.n > 1 && !sparse && row.src_step > 0 {
                true => (room / row.src_step + 1).min(row.n),
                false => 1,
            };
            let head = row.sub(0, take);
            self.end = head.src_end();
            self.rows.push(head);
            if take == row.n {
                return Ok(());
            }
            row = row.sub(take, row.n - take);
            self.flush(io)?;
        }
    }

    /// Move what the held rows span. The rows are let go whether or not
    /// that succeeds.
    pub(crate) fn flush(&mut self, io: &mut impl SpanIo) -> IoResult<()> {
        let moved = match self.rows[..] {
            [] => Ok(()),
            [one] if one.n == 1 => io.run(&one),
            _ => io.span(self.start, self.end, &self.rows),
        };
        self.rows.clear();
        moved
    }
}

/// Reads the runs of a selection out of one stored stretch of bytes into
/// `out` through [`Spans`]: a span is read into `buf` and its runs copied out
/// of it, and a run on its own is read straight into `out`. Runs whose bytes
/// the file's map holds are copied straight out of it ([`Lender`]), with no
/// read to share. Rows come in increasing order of `src`, the offset `read`
/// takes, and land at `dst` in `out`.
pub(crate) struct Sieve<'a, 'h, R> {
    lender: Option<Lender<'h>>,
    io: SieveRead<'a, R>,
    spans: Spans,
}

/// The reads a [`Sieve`] moves its runs by.
struct SieveRead<'a, R> {
    read: R,
    out: &'a mut [MaybeUninit<u8>],
    buf: Vec<u8>,
    dst: ReadDst,
}

/// The most bytes one read of a [`Sieve`] takes in, the size of libhdf5's
/// default sieve buffer (`H5F_ACS_SIEVE_BUF_SIZE_DEF`, H5Pfapl.c:121 at
/// eeba6ab8).
const SIEVE_BYTES: u64 = 64 * 1024;

/// The stored bytes a [`Sieve`] reads, from `base` in `handle`'s file, as
/// far as the handle can hand them over in place ([`FileHandle::lend_at`]).
#[derive(Clone, Copy)]
pub(crate) struct Lender<'h> {
    handle: &'h FileHandle,
    base: u64,
}

impl<'a, 'h, R: FnMut(u64, &mut [MaybeUninit<u8>], ReadDst) -> IoResult<()>> Sieve<'a, 'h, R> {
    pub(crate) fn new(
        read: R,
        lender: Option<Lender<'h>>,
        out: &'a mut [MaybeUninit<u8>],
        dst: ReadDst,
    ) -> Self {
        Self {
            lender,
            io: SieveRead {
                read,
                out,
                buf: Vec::new(),
                dst,
            },
            spans: Spans::default(),
        }
    }

    /// Read the runs of `row`, or hold them for the read the next rows share.
    /// A run reaching past `out` fails.
    pub(crate) fn push(&mut self, row: RunRow) -> IoResult<()> {
        if row.dst_end() > self.io.out.len() as u64 {
            return Err(crate::io::IoError::InvalidState(format!(
                "a run at {} of {} bytes reaches past the {}-byte read",
                row.dst,
                row.len,
                self.io.out.len()
            )));
        }
        if let Some(bytes) = self.lent(&row) {
            return copy_row(self.io.out, bytes, &RunRow { src: 0, ..row });
        }
        self.spans.push(row, &mut self.io)
    }

    /// The bytes `row` spans, where the file's map holds them.
    fn lent(&self, row: &RunRow) -> Option<&'h [u8]> {
        let lender = self.lender?;
        let at = lender.base.checked_add(row.src)?;
        lender
            .handle
            .lend_at(at, row.src_end() - row.src, row.len, self.io.dst)
    }

    /// Read what the held rows span and place their runs. The rows are let
    /// go whether or not the read succeeds.
    pub(crate) fn flush(&mut self) -> IoResult<()> {
        self.spans.flush(&mut self.io)
    }
}

impl<R: FnMut(u64, &mut [MaybeUninit<u8>], ReadDst) -> IoResult<()>> SpanIo for SieveRead<'_, R> {
    fn run(&mut self, run: &RunRow) -> IoResult<()> {
        let d = run.dst as usize;
        (self.read)(run.src, &mut self.out[d..d + run.len], self.dst)
    }

    fn span(&mut self, start: u64, end: u64, rows: &[RunRow]) -> IoResult<()> {
        let span = (end - start) as usize;
        if self.buf.len() < span {
            self.buf = zeroed(span)?;
        }
        let buf = &mut self.buf[..span];
        // SAFETY: a read stores only bytes.
        (self.read)(start, unsafe { Byte::as_uninit(buf) }, ReadDst::Reused)?;
        for row in rows {
            let row = RunRow {
                src: row.src - start,
                ..*row
            };
            copy_row(self.out, buf, &row)?;
        }
        Ok(())
    }
}

/// Place every chunk a chunked read planned into `output`.
///
/// The single owner of "planned chunk → output bytes" for every chunk index
/// type: [`Hdf5Reader::read_chunked`] looks the chunks up and builds the jobs,
/// and this decides, per chunk, whether the read box's byte runs come straight out of
/// the file ([`read_chunk_runs_into`]) or whether the chunk has to be read and
/// decoded whole first ([`copy_chunk_runs`]). A filtered chunk's stored bytes
/// have no byte-range correspondence to the dataset's, so it always reads
/// whole. `coords` packs the jobs' chunk-grid positions: job `i` sits at
/// rank-many values from `i * rank`.
///
/// It is also the single owner of the fill: every byte of `output` this
/// returns `Ok` on is a byte some chunk placed, or what a chunk not in the
/// index reads as ([`Unwritten::missing_chunk`]), so callers hand it an
/// uninitialized buffer as [`ReadDst::Fresh`], and a chunked read that
/// reaches no chunk at all still routes through here with an empty job
/// list. The fill is derived from the plan rather than laid down
/// blanket-first: when [`planned_coverage`] proves the plan covers
/// the whole output, a 128 MiB read never pays a 128 MiB memset it is about to
/// overwrite, and only the runs a short chunk image left unwritten are filled
/// afterwards.
///
/// `cache` is the dataset's [`ChunkImageCache`] — present for every read that
/// looked its chunks up through an index. It is consulted only for a
/// filtered chunk this read leaves partly unconsumed: an unfiltered chunk's
/// selected runs come straight out of the file below and never materialize an
/// image there is anything to keep, and a chunk this read takes entire is one
/// no later read can want more of.
fn place_chunk_jobs(
    handle: &FileHandle,
    mut jobs: Vec<Option<ChunkReadJob>>,
    coords: &[u64],
    req: ChunkReadRequest,
    geo: &ChunkOutputGeometry,
    cache: Option<&ChunkImageCache>,
    output: &mut [MaybeUninit<u8>],
) -> IoResult<()> {
    let ChunkReadRequest {
        pipeline,
        target,
        fill,
        fill_time,
        dst,
    } = req;
    let rank = geo.dims.len();
    let zeros = vec![0u64; rank];
    let place = ChunkPlacement::resolve(geo, target, &zeros);
    let at = |i: usize| &coords[i * rank..(i + 1) * rank];

    // Fill first unless the plan already accounts for every output byte; then
    // only the runs placement could not honour need filling afterwards.
    let prefilled = planned_coverage(&place, &jobs, coords) != output.len() as u64;
    if prefilled {
        Unwritten::missing_chunk(fill, fill_time)?.lay(output, dst);
    }
    let mut skipped: Vec<(usize, usize)> = Vec::new();

    let read = |at: u64, into: &mut [MaybeUninit<u8>], dst: ReadDst| -> IoResult<()> {
        Ok(handle.read_exact_at_into(at, into, dst)?)
    };
    let lender = Lender { handle, base: 0 };
    let mut sieve = Sieve::new(read, Some(lender), output, dst);
    for (i, job) in jobs.iter_mut().enumerate() {
        let Some(j) = job.as_ref().filter(|j| j.filter_mask.is_none()) else {
            continue;
        };
        let mark = skipped.len();
        if read_chunk_runs_into(j, &place, at(i), &mut sieve, &mut skipped) {
            *job = None;
        } else {
            // The whole-chunk path re-places this chunk and records what
            // it could not place; a half-planned attempt must not leave a
            // range behind that the fill would then write over good bytes.
            skipped.truncate(mark);
        }
    }
    drop(sieve);

    // A filtered chunk this read only partly consumes is worth an image: the
    // next slice of it pays a copy instead of a second inflate. `hits[i]` is
    // an image the cache already held — its job is dropped, so nothing reads
    // or decodes it — and `keys[i]` marks a chunk whose image this read is to
    // hand over once it has one.
    let mut hits: Vec<Option<std::sync::Arc<Vec<u8>>>> = Vec::new();
    let mut keys: Vec<Option<ChunkImageKey>> = Vec::new();
    let cache = cache.filter(|_| pipeline.is_some());
    if let Some(cache) = cache {
        hits.resize_with(jobs.len(), || None);
        keys.resize(jobs.len(), None);
        for (i, job) in jobs.iter_mut().enumerate() {
            let Some(j) = job.as_ref() else { continue };
            let Some(mask) = j.filter_mask else { continue };
            if !place.leaves_chunk_unconsumed(at(i)) {
                continue;
            }
            let key = ChunkImageKey {
                addr: j.addr,
                len: j.len,
                mask,
            };
            match cache.get(&key) {
                Some(image) => {
                    hits[i] = Some(image);
                    *job = None;
                }
                None => keys[i] = Some(key),
            }
        }
        for (i, image) in hits.iter().enumerate() {
            if let Some(image) = image {
                copy_chunk_runs(image, output, &place, at(i), &mut skipped)?;
            }
        }
    }

    if jobs.iter().any(Option::is_some) {
        // Every chunk whose image is a contiguous stretch of `output` decodes
        // into that stretch; the rest come back as images to scatter. The
        // borrow of `output` the sinks hold ends with the call, which returns
        // nothing that points into it.
        let decoded = {
            let sinks = carve_sinks(output, &jobs, coords, &place);
            read_and_decompress_chunks(handle, pipeline, jobs, sinks, geo.image_bytes())?
        };
        for (i, chunk) in decoded.into_iter().enumerate() {
            match chunk {
                ChunkDecoded::Absent => {}
                // A chunk marked for the cache is by construction a staged
                // one: a chunk whose image is a contiguous stretch of the
                // output is a chunk this read consumes entire, which
                // `ChunkPlacement::leaves_chunk_unconsumed` refuses.
                ChunkDecoded::Image(data) => {
                    match keys.get_mut(i).and_then(Option::take).zip(cache) {
                        Some((key, cache)) => {
                            let image = cache.keep(key, data);
                            copy_chunk_runs(&image, output, &place, at(i), &mut skipped)?
                        }
                        None => copy_chunk_runs(&data, output, &place, at(i), &mut skipped)?,
                    }
                }
                // An unfiltered chunk the file ends inside keeps the whole
                // last-axis rows its image holds, as `copy_chunk_runs` would
                // have placed them, and the rest reverts to fill.
                ChunkDecoded::InPlace { dst, len, bytes } if bytes < len => {
                    let row = geo.chunk_dims[rank - 1] * geo.element_size;
                    let held = (bytes as u64).checked_div(row).map_or(0, |rows| rows * row);
                    fill_tiled_into(&mut output[dst + held as usize..dst + len], fill.element()?)
                }
                ChunkDecoded::InPlace { .. } => {}
            }
        }
    }
    // A run a short image could not place reverts to the fill value, which
    // a prefill without one has not laid down.
    for (dst, len) in skipped {
        fill_tiled_into(&mut output[dst..dst + len], fill.element()?);
    }
    Ok(())
}

/// Where one planned chunk's decoded image lands.
enum ChunkSink<'a> {
    /// The chunk's whole image is this stretch of the read's output, starting
    /// at output offset `dst`: the decoder writes it in place and nothing is
    /// copied afterwards.
    Direct {
        dst: usize,
        out: &'a mut [MaybeUninit<u8>],
    },
    /// The image has no contiguous home in the output; it is materialized and
    /// then placed run by run.
    Staged,
}

/// What one planned chunk left for the placement step.
enum ChunkDecoded {
    /// The slot planned no chunk (`jobs[i]` was `None`).
    Absent,
    /// The image is here and still has to be placed run by run.
    Image(Vec<u8>),
    /// The image went straight into `output[dst..dst + len]`. `bytes` is the
    /// length that landed there: short of `len` only for an unfiltered chunk
    /// the file ends inside, since a filtered one decodes to its whole image
    /// or fails.
    InPlace {
        dst: usize,
        len: usize,
        bytes: usize,
    },
}

/// Hand every chunk whose image is one contiguous stretch of `output` that
/// stretch to decode into, and stage every other chunk.
///
/// A chunk's image *is* the output's own bytes exactly when its intersection
/// with the read box is a single run that starts at the image's first byte and
/// carries the image's whole length — the whole chunk, laid down contiguously.
/// The runs come from [`for_each_chunk_row`], the same walk that would have
/// copied the image out, so a stretch handed out here is byte-for-byte the
/// stretch the copy would have written.
///
/// Distinct chunk-grid slots own disjoint boxes of the output, so their
/// stretches never overlap; a corrupt index naming one slot twice would break
/// that, so a stretch overlapping one already handed out is staged instead.
fn carve_sinks<'a>(
    output: &'a mut [MaybeUninit<u8>],
    jobs: &[Option<ChunkReadJob>],
    coords: &[u64],
    place: &ChunkPlacement,
) -> Vec<ChunkSink<'a>> {
    let mut sinks = Vec::with_capacity(jobs.len());
    sinks.resize_with(jobs.len(), || ChunkSink::Staged);
    let rank = place.geo.dims.len();
    let out_len = output.len();
    if rank == 0 {
        return sinks;
    }
    let Some(image_bytes) = place.geo.image_bytes() else {
        return sinks;
    };
    // A chunk is whole inside the read box only if the box is at least a chunk
    // wide in every dimension: a narrower selection has no direct chunk at all,
    // and testing it once here spares it the per-chunk walk.
    if place
        .counts
        .iter()
        .zip(place.geo.chunk_dims)
        .any(|(c, k)| c < k)
    {
        return sinks;
    }

    let mut wanted: Vec<(usize, usize)> = Vec::new();
    for (i, job) in jobs.iter().enumerate() {
        if job.is_none() {
            continue;
        }
        let mut rows = 0usize;
        let mut first = RunRow::single(0, 0, 0);
        let planned = for_each_chunk_row(
            place,
            &coords[i * rank..(i + 1) * rank],
            image_bytes,
            |row| {
                if rows == 0 {
                    first = row;
                }
                rows += 1;
                Ok(())
            },
        );
        if planned.is_ok()
            && rows == 1
            && first.n == 1
            && first.src == 0
            && first.len as u64 == image_bytes
            && first.dst_end() <= out_len as u64
        {
            wanted.push((first.dst as usize, i));
        }
    }
    wanted.sort_unstable();

    let len = image_bytes as usize;
    let mut rest: &'a mut [MaybeUninit<u8>] = output;
    let mut base = 0usize;
    for (dst, i) in wanted {
        if dst < base {
            continue;
        }
        let (_, tail) = std::mem::take(&mut rest).split_at_mut(dst - base);
        let (mine, tail) = tail.split_at_mut(len);
        sinks[i] = ChunkSink::Direct { dst, out: mine };
        rest = tail;
        base = dst + len;
    }
    sinks
}

/// Run the reverse filter pipeline (if any) over one chunk's raw bytes,
/// straight into `out`, returning the length of the image it produced.
///
/// The counterpart of [`decompress_chunk`] for a chunk whose image is already
/// the output's own bytes. A filtered chunk that decodes to any other length
/// than `out.len()` fails; a length below it comes only from an unfiltered
/// chunk read short at the end of the file.
fn decompress_chunk_into(
    filters: Option<(&FilterPipeline, u32)>,
    raw: &[u8],
    out: &mut [MaybeUninit<u8>],
) -> IoResult<usize> {
    match filters {
        Some((pl, mask)) => Ok(filter::reverse_filters_masked_into_room(
            pl, raw, mask, out,
        )?),
        None => {
            let n = raw.len().min(out.len());
            Byte::copy_in(&mut out[..n], &raw[..n]);
            Ok(raw.len())
        }
    }
}

/// Run the reverse filter pipeline (if any) over one chunk's raw bytes into a
/// fresh image, for a chunk whose bytes have no contiguous home in the output.
///
/// `image_bytes` is what the layout says the chunk decodes to
/// ([`ChunkOutputGeometry::image_bytes`]), so the image is allocated once at
/// its real size instead of being grown to it — a filter that has to discover
/// the size re-enters its decoder once per doubling. A chunk that decodes to
/// any other length fails.
fn decompress_chunk(
    filters: Option<(&FilterPipeline, u32)>,
    raw: Vec<u8>,
    image_bytes: Option<u64>,
) -> IoResult<Vec<u8>> {
    let Some((pl, mask)) = filters else {
        return Ok(raw);
    };
    let Some(image_bytes) = image_bytes.and_then(|b| usize::try_from(b).ok()) else {
        // Geometry a corrupt file can carry says nothing about the size, and
        // nothing else bounds what the filters may decode to.
        return Err(crate::format::FormatError::InvalidData(
            "chunk image size is not addressable".into(),
        )
        .into());
    };
    let mut image = zeroed(image_bytes)?;
    filter::reverse_filters_masked_into(pl, &raw, mask, &mut image)?;
    Ok(image)
}

/// Planned chunk bytes a batch must carry before the rayon pool earns its
/// entry cost.
///
/// `ThreadPool::install` injects a job and blocks on a latch; with the workers
/// parked that costs tens of microseconds, which is more than a small
/// selection's entire read. One 64 KiB slice of a chunked dataset plans one or
/// two chunks, so it decodes on the thread that planned it and never pays the
/// dispatch.
#[cfg(feature = "parallel")]
const PARALLEL_MIN_JOB_BYTES: u64 = 256 * 1024;

/// Whether a batch is worth handing to the pool: more than one chunk to read,
/// and enough bytes behind them to repay [`PARALLEL_MIN_JOB_BYTES`]. Skipped
/// chunks (`None`) count for nothing — a slice whose chunks were all placed by
/// [`read_chunk_runs_into`] leaves no work at all.
#[cfg(feature = "parallel")]
fn worth_parallel(jobs: &[Option<ChunkReadJob>]) -> bool {
    let mut n = 0usize;
    let mut bytes = 0u64;
    for j in jobs.iter().flatten() {
        n += 1;
        bytes = bytes.saturating_add(j.len as u64);
        if n > 1 && bytes >= PARALLEL_MIN_JOB_BYTES {
            return true;
        }
    }
    false
}

/// Read and decompress a batch of chunk jobs, preserving job order.
///
/// `jobs[i] == None` yields `Ok(None)` — a chunk skipped as out-of-selection
/// or unallocated. Otherwise the chunk's raw bytes are read and, when
/// `pipeline` is `Some`, run through the reverse filter pipeline with the
/// job's mask. This is the single owner of the read-then-decompress step for
/// every chunk index type; each read path only builds the jobs and scatters
/// the results.
///
/// On Unix and Windows, positioned reads at distinct offsets on a shared
/// `&File` each carry their own explicit offset and never consult a shared file
/// cursor (on Windows the cursor may move as a side effect, but nothing reads
/// it), so read + decompress run fused in one parallel pass — overlapping chunk
/// I/O across cores, which the
/// C library's default (non-MPI) path does not do. On targets with neither
/// positioned API the seek-based fallback shares the file cursor, so reads
/// stay serial there while decompression still parallelizes.
fn read_and_decompress_chunks(
    handle: &FileHandle,
    pipeline: Option<&FilterPipeline>,
    jobs: Vec<Option<ChunkReadJob>>,
    sinks: Vec<ChunkSink<'_>>,
    image_bytes: Option<u64>,
) -> IoResult<Vec<ChunkDecoded>> {
    // Decompress one chunk's raw bytes into whatever its sink says.
    let deliver =
        |raw: Vec<u8>, filter_mask: Option<u32>, sink: ChunkSink<'_>| -> IoResult<ChunkDecoded> {
            let filters = pipeline.zip(filter_mask);
            match sink {
                ChunkSink::Direct { dst, out } => {
                    let len = out.len();
                    let bytes = decompress_chunk_into(filters, &raw, out)?;
                    Ok(ChunkDecoded::InPlace { dst, len, bytes })
                }
                ChunkSink::Staged => Ok(ChunkDecoded::Image(decompress_chunk(
                    filters,
                    raw,
                    image_bytes,
                )?)),
            }
        };
    #[cfg(all(feature = "parallel", any(unix, windows)))]
    {
        use rayon::prelude::*;
        // Fused read + decompress for one job.
        let decode =
            |(job, sink): (Option<ChunkReadJob>, ChunkSink<'_>)| -> IoResult<ChunkDecoded> {
                match job {
                    Some(j) => deliver(read_job_bytes(handle, &j)?, j.filter_mask, sink),
                    None => Ok(ChunkDecoded::Absent),
                }
            };
        // Run on rust-hdf5's private half-cores pool, not rayon's global pool;
        // fall back to serial if the pool could not be built, and for a batch
        // too small to repay entering it.
        let parallel = worth_parallel(&jobs);
        let mut work: Vec<_> = jobs.into_iter().zip(sinks).collect();
        let pooled = parallel.then(|| {
            crate::parallel::install(|| {
                work.par_drain(..)
                    .map(&decode)
                    .collect::<IoResult<Vec<_>>>()
            })
        });
        match pooled.flatten() {
            Some(decoded) => decoded,
            None => work.into_iter().map(decode).collect::<IoResult<Vec<_>>>(),
        }
    }
    #[cfg(all(feature = "parallel", not(any(unix, windows))))]
    {
        use rayon::prelude::*;
        // No positioned read API here: concurrent reads would race the shared
        // file cursor, so read serially, then parallelize decompression on
        // rust-hdf5's private half-cores pool (not rayon's global pool).
        let parallel = worth_parallel(&jobs);
        let raws: Vec<Option<(Vec<u8>, Option<u32>)>> = jobs
            .into_iter()
            .map(|job| match job {
                Some(j) => Ok(Some((read_job_bytes(handle, &j)?, j.filter_mask))),
                None => Ok(None),
            })
            .collect::<IoResult<Vec<_>>>()?;
        let decode =
            |(r, sink): (Option<(Vec<u8>, Option<u32>)>, ChunkSink<'_>)| -> IoResult<ChunkDecoded> {
                match r {
                    Some((raw, mask)) => deliver(raw, mask, sink),
                    None => Ok(ChunkDecoded::Absent),
                }
            };
        let mut work: Vec<_> = raws.into_iter().zip(sinks).collect();
        // Fall back to serial if the private pool could not be built, and for
        // a batch too small to repay entering it.
        let pooled = parallel.then(|| {
            crate::parallel::install(|| {
                work.par_drain(..)
                    .map(&decode)
                    .collect::<IoResult<Vec<_>>>()
            })
        });
        match pooled.flatten() {
            Some(decoded) => decoded,
            None => work.into_iter().map(decode).collect::<IoResult<Vec<_>>>(),
        }
    }
    #[cfg(not(feature = "parallel"))]
    {
        jobs.into_iter()
            .zip(sinks)
            .map(|(job, sink)| match job {
                Some(j) => deliver(read_job_bytes(handle, &j)?, j.filter_mask, sink),
                None => Ok(ChunkDecoded::Absent),
            })
            .collect()
    }
}

impl Hdf5Reader {
    /// Open an existing HDF5 file in SWMR read mode using the env-var-derived
    /// locking policy.
    ///
    /// Unlike `open()`, a metadata load whose checksum fails is attempted
    /// [`SWMR_METADATA_READ_ATTEMPTS`] times before the open or a later
    /// `refresh()` fails, since a concurrent SWMR writer may be rewriting it.
    pub fn open_swmr(path: &Path) -> IoResult<Self> {
        Self::open_swmr_with_locking(
            path,
            crate::io::locking::FileLocking::from_env_or(Default::default()),
        )
    }

    /// Open an existing HDF5 file in SWMR read mode with an explicit locking
    /// policy.
    pub fn open_swmr_with_locking(
        path: &Path,
        locking: crate::io::locking::FileLocking,
    ) -> IoResult<Self> {
        Self::open_with_intent(
            path,
            locking,
            ReadIntent::SwmrRead,
            SWMR_METADATA_READ_ATTEMPTS,
        )
    }

    /// Open an existing HDF5 file for reading using the env-var-derived
    /// locking policy.
    ///
    /// Auto-detects the superblock version and uses the appropriate code path:
    /// - v0/v1: legacy format with symbol tables and B-tree v1
    /// - v2/v3: modern format with link messages
    pub fn open(path: &Path) -> IoResult<Self> {
        Self::open_with_locking(
            path,
            crate::io::locking::FileLocking::from_env_or(Default::default()),
        )
    }

    /// Open an existing HDF5 file for reading with an explicit locking policy.
    pub fn open_with_locking(
        path: &Path,
        locking: crate::io::locking::FileLocking,
    ) -> IoResult<Self> {
        Self::open_with_intent(path, locking, ReadIntent::Read, NonZeroU32::MIN)
    }

    /// Open with `attempts` as the metadata read attempts, in force before
    /// the superblock is read.
    fn open_with_intent(
        path: &Path,
        locking: crate::io::locking::FileLocking,
        intent: ReadIntent,
        attempts: NonZeroU32,
    ) -> IoResult<Self> {
        let mut handle = FileHandle::open_read_with_locking(path, locking)?;
        handle.set_metadata_read_attempts(attempts);

        // The superblock is not necessarily at the start of the file: a
        // userblock precedes it, and `H5FD_locate_signature` finds it by
        // probing offset 0 and then every power of two from 512 up. The offset
        // it is found at is where HDF5 addresses are measured from, so it
        // becomes the handle's base address and every later offset — including
        // the superblock read just below — is relative to it.
        let super_addr = handle
            .locate_signature()?
            .ok_or(crate::format::FormatError::InvalidSignature)?;
        handle.set_base(super_addr);

        // Read enough bytes to detect the superblock version and parse it.
        let sb_buf = handle.read_at_most(0, 1024)?;
        let version = detect_superblock_version(&sb_buf)?;

        let origin = Origin {
            path: path.to_path_buf(),
            locking,
            intent,
        };
        let mut reader = match version {
            0 | 1 => Self::open_v0v1(handle, origin)?,
            2 | 3 => Self::open_v2v3(handle, origin)?,
            v => {
                return Err(crate::io::IoError::Format(
                    crate::format::FormatError::InvalidVersion(v),
                ))
            }
        };
        // Resolved from the path this file was opened with (not the
        // process's current directory at read time) — see `source_dir`.
        let canonical = std::fs::canonicalize(path)?;
        reader.source_dir = canonical
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        Ok(reader)
    }

    /// A reader of a write session that holds no object yet; the session
    /// places each one as a read first needs it.
    pub(crate) fn live_view(handle: FileHandle, file: LiveFile) -> Self {
        let mut unnamed = std::collections::HashMap::new();
        for (group, link) in &file.unnamed {
            Unnamed::record(&mut unnamed, group, link);
        }
        Self {
            handle,
            meta: file.meta,
            ext: SuperblockExtension::default(),
            intent: ReadIntent::Read,
            superblock_version: file.superblock_version,
            source: Source::Session(Box::new(Session {
                object_paths: file.object_paths,
                names: None,
                group_attributes: Default::default(),
                group_link_storage: Default::default(),
                group_paths: Default::default(),
            })),
            datasets: DatasetTable::new(Vec::new()),
            unreadable: Default::default(),
            unloaded: Default::default(),
            root_attributes: Default::default(),
            root_link_storage: Default::default(),
            group_aliases: FrozenMap::shared(file.group_aliases),
            links: FrozenMap::shared(file.links),
            unread: Default::default(),
            unnamed: unnamed.into_iter().collect(),
            link_info_errors: file.link_info_errors.into_iter().collect(),
            members: Default::default(),
            datatypes: Default::default(),
            path: file.path,
            locking: file.locking,
            elink_prefix: None,
            external: Default::default(),
            external_resolved: Default::default(),
            opens: file.opens,
            peers: Default::default(),
            source_dir: file.source_dir,
            stamps: file.stamps,
            run: Some(Default::default()),
        }
    }

    /// Takes over the files `old` opened and the names it resolved on this
    /// file's behalf, and returns its chunk-index caches by catalog position.
    pub(crate) fn carry_from(&mut self, old: Self) -> Vec<Option<HeldChunkCache>> {
        let Self {
            handle: _,
            meta: _,
            ext: _,
            intent: _,
            superblock_version: _,
            datasets,
            unreadable: _,
            unloaded: _,
            root_attributes: _,
            root_link_storage: _,
            group_aliases: _,
            links: _,
            unread: _,
            unnamed: _,
            link_info_errors: _,
            members: _,
            path: _,
            source_dir: _,
            locking: _,
            elink_prefix: _,
            external,
            external_resolved,
            datatypes: _,
            source: _,
            opens: _,
            peers,
            stamps: _,
            run: _,
        } = old;
        self.external = external;
        self.external_resolved = external_resolved;
        self.peers = peers;
        datasets.into_chunk_caches()
    }

    #[cfg(test)]
    pub(crate) fn held_chunk_cache_at(&self, position: usize) -> Option<HeldChunkCache> {
        self.datasets.held_at(position)
    }

    /// Have a live view read up to `eof` from here on.
    pub(crate) fn hold_live_end(&mut self, eof: u64) {
        self.handle.hold_reads(self.handle.base() + eof);
    }

    pub(crate) fn live_parts(&self) -> (&FileHandle, &FileMeta) {
        (&self.handle, &self.meta)
    }

    /// Returns the dataset's catalog position, `None` when it is unreadable.
    /// `aliases` are the paths of the other hard links to it.
    pub(crate) fn place_dataset(
        &mut self,
        key: DatasetKey,
        messages: DatasetMessages,
        cache: Option<HeldChunkCache>,
        aliases: Vec<String>,
        session: Option<std::sync::Arc<dyn SessionChunks>>,
    ) -> Option<usize> {
        let path = messages.name.clone();
        match Self::dataset_read_info(&self.handle, &self.meta.ctx, messages) {
            Ok(info) => Some(self.datasets.push(key, info, cache, aliases, session)),
            Err(why) => {
                self.unreadable.set(path, why);
                None
            }
        }
    }

    pub(crate) fn place_root(
        &mut self,
        attributes: ObjectAttributes,
        link_storage: (LinkStorage, CreationOrder),
    ) {
        self.root_attributes = attributes;
        self.root_link_storage = link_storage;
    }

    /// `path` as the reader's catalogs key it: no leading `/`.
    pub(crate) fn place_group(
        &mut self,
        path: String,
        attributes: ObjectAttributes,
        link_storage: (LinkStorage, CreationOrder),
    ) {
        if let Source::Session(session) = &mut self.source {
            session.group_attributes.insert(path.clone(), attributes);
            session.group_link_storage.insert(path, link_storage);
        }
    }

    /// `path` as the reader's catalogs key it: no leading `/`.
    pub(crate) fn place_datatype(&mut self, path: String, info: CommittedDatatypeInfo) {
        self.datatypes.set(path, info);
    }

    /// Catalogs the objects a write session keeps by their bytes, and what is
    /// below each, by the walk a read-only open catalogs the file with.
    /// `roots` is each kept link's path (no leading `/`) and the header it
    /// names. A path the walk lists to an object the session models is an
    /// alias of the session's path for it, which stays what names its header.
    pub(crate) fn place_kept(&mut self, roots: &[(String, u64)]) {
        let mut walk = CatalogWalk {
            handle: &self.handle,
            meta: &self.meta,
            catalog: Catalog::default(),
            visited: self.object_paths().into_iter().collect(),
            mode: WalkMode::Whole,
        };
        for (path, addr) in roots {
            walk.child(path.clone(), *addr, path.matches('/').count());
        }
        let catalog = walk.finish();
        let root = self.root_addr().unwrap_or(UNDEF_ADDR);
        if let Source::Session(session) = &mut self.source {
            for (addr, path) in catalog.object_paths(root) {
                if addr != root {
                    session.object_paths.entry(addr).or_insert(path);
                }
            }
            session.group_attributes.extend(catalog.group_attributes);
            session
                .group_link_storage
                .extend(catalog.group_link_storage);
            session.group_paths.extend(catalog.group_paths);
        }
        self.group_aliases.extend(catalog.group_aliases);
        for ds in catalog.datasets {
            let key = DatasetKey::Header(ds.object_header_address);
            self.datasets.push(key, ds, None, Vec::new(), None);
        }
        self.unreadable.extend(catalog.unreadable);
        self.unloaded.extend(catalog.unloaded);
        self.unread.absorb(catalog.unread);
        self.unnamed.absorb(catalog.unnamed);
        self.link_info_errors.extend(catalog.link_info_errors);
        self.datatypes.extend(catalog.datatypes);
        self.members.absorb(catalog.members);
        self.links.extend(catalog.links);
    }

    /// Gives the object at `addr`, which [`place_kept`](Self::place_kept)
    /// catalogued, the attribute set a write session holds for it.
    pub(crate) fn place_kept_attributes(&mut self, addr: u64, attributes: ObjectAttributes) {
        if let Some(attrs) = self.datasets.attributes_mut(DatasetKey::Header(addr)) {
            *attrs = attributes;
        } else if let Some(path) = self.group_path_of(addr) {
            if let Source::Session(session) = &mut self.source {
                if let Some(attrs) = session.group_attributes.get_mut(&path) {
                    *attrs = attributes;
                }
            }
        }
    }

    /// Open a file with v2/v3 superblock (existing code path).
    fn open_v2v3(mut handle: FileHandle, origin: Origin) -> IoResult<Self> {
        let sb = load_bound_v2v3(&mut handle, origin.intent)?;

        let ctx = FormatContext {
            sizeof_addr: sb.sizeof_offsets,
            sizeof_size: sb.sizeof_lengths,
        };

        // A v2/v3 superblock has no room for the B-tree K values, so they are
        // the library defaults unless the extension carries the K message.
        let (meta, ext) = Self::read_extension_and_meta(
            &handle,
            ctx,
            BTreeV1Config::default(),
            sb.superblock_extension_address,
            false,
        )?;

        // Read root group object header, following continuation blocks.
        let (root_header, root_format) =
            Self::read_object_header_full(&handle, &meta, sb.root_group_object_header_address)?;

        // Collect root group attributes
        Ok(Self::on_disk(
            handle,
            meta,
            ext,
            origin,
            sb.version,
            sb.root_group_object_header_address,
            (&root_header, root_format),
        ))
    }

    /// A reader of the file `handle` reads, whose catalog holds nothing yet:
    /// each lookup reads what it reaches, starting at the root group whose
    /// header is at `root_addr`.
    fn on_disk(
        handle: FileHandle,
        meta: FileMeta,
        ext: SuperblockExtension,
        origin: Origin,
        superblock_version: u8,
        root_addr: u64,
        (root_header, root_format): (&ObjectHeader, ObjectFormat),
    ) -> Self {
        let root_attributes =
            collect_object_attributes(&handle, &meta, root_header, root_format, root_addr);
        let root_link_storage = describe_link_storage(root_header, &meta.ctx);
        let disk = Disk::new(root_addr, root_header, &meta.ctx);
        Self {
            handle,
            meta,
            ext,
            intent: origin.intent,
            superblock_version,
            source: Source::Disk(Box::new(disk)),
            datasets: DatasetTable::default(),
            unreadable: Default::default(),
            unloaded: Default::default(),
            root_attributes,
            root_link_storage,
            group_aliases: Default::default(),
            links: Default::default(),
            unread: Default::default(),
            unnamed: Default::default(),
            link_info_errors: Default::default(),
            members: Default::default(),
            datatypes: Default::default(),
            path: origin.path,
            locking: origin.locking,
            elink_prefix: None,
            external: Default::default(),
            external_resolved: Default::default(),
            opens: Default::default(),
            peers: Default::default(),
            // Overwritten by `open_with_locking` once this returns.
            source_dir: PathBuf::new(),
            stamps: ReferenceStamps::default(),
            run: None,
        }
    }

    /// Open a file with v0/v1 superblock (legacy format).
    fn open_v0v1(mut handle: FileHandle, origin: Origin) -> IoResult<Self> {
        let sb = load_bound_v0v1(&mut handle, origin.intent)?;

        let ctx = FormatContext {
            sizeof_addr: sb.sizeof_offsets,
            sizeof_size: sb.sizeof_lengths,
        };

        // A v0/v1 superblock carries the K values itself; a v0 superblock has
        // no chunk-tree field, so that one keeps the library default. The
        // extension's K message, when present, overrides all three.
        let sb_btree = BTreeV1Config {
            sym_leaf_k: sb.sym_leaf_k,
            snode_internal_k: sb.btree_internal_k,
            chunk_internal_k: sb
                .indexed_storage_k
                .unwrap_or(BTreeV1Config::default().chunk_internal_k),
        };
        let (meta, ext) = Self::read_extension_and_meta(
            &handle,
            ctx,
            sb_btree,
            sb.superblock_extension_address,
            false,
        )?;

        // The root entry's cached symbol table is never read: `H5G_mkroot`
        // drops it when the header has no `Symbol Table` message, and the
        // links are read from that message alone.
        let root_obj_addr = sb.root_symbol_table_entry.obj_header_addr;
        let (root_header, root_format) =
            Self::read_object_header_full(&handle, &meta, root_obj_addr)?;
        Ok(Self::on_disk(
            handle,
            meta,
            ext,
            origin,
            sb.version,
            root_obj_addr,
            (&root_header, root_format),
        ))
    }

    /// Read the superblock extension object header at `ext_addr` (if any) and
    /// fold what it says into the file-level decode parameters.
    ///
    /// `sb_btree` is what the superblock alone implies; the extension's
    /// v1-B-tree-"K" message replaces all three ranks when present, exactly as
    /// `H5F__super_read` does after `H5O_msg_read(&ext_loc, H5O_BTREEK_ID)`.
    pub(crate) fn read_extension_and_meta(
        handle: &FileHandle,
        ctx: FormatContext,
        sb_btree: BTreeV1Config,
        ext_addr: u64,
        write_intent: bool,
    ) -> IoResult<(FileMeta, SuperblockExtension)> {
        let mut meta = FileMeta {
            ctx,
            btree: sb_btree,
            sohm: None,
            write_intent,
        };
        let ext = Self::superblock_extension_at(handle, ctx, sb_btree, ext_addr, write_intent)?;
        if let Some(k) = ext.btree_k {
            meta.btree = BTreeV1Config {
                sym_leaf_k: k.sym_leaf_k,
                snode_internal_k: k.snode_internal_k,
                chunk_internal_k: k.chunk_internal_k,
            };
        }
        // A zero rank would make every v1 B-tree node zero-sized and every
        // symbol-table node hold no entries; libhdf5 rejects it at creation
        // (`H5Pset_sym_k`, `H5Pset_istore_k`), so a file carrying one is
        // corrupt rather than merely unusual.
        let b = &meta.btree;
        if b.sym_leaf_k == 0 || b.snode_internal_k == 0 || b.chunk_internal_k == 0 {
            return Err(crate::io::IoError::Format(
                crate::format::FormatError::InvalidData(format!(
                    "v1 B-tree K values must be non-zero (sym_leaf={}, snode={}, chunk={})",
                    b.sym_leaf_k, b.snode_internal_k, b.chunk_internal_k
                )),
            ));
        }
        // `H5F__super_read` calls `H5SM_get_info` here, so the shared-message
        // table is in place before the root group — the first object header
        // that can hold a shared message — is opened.
        if let Some(smt) = &ext.shared_message_table {
            meta.sohm = Some(Self::read_sohm_table(handle, &meta.ctx, smt)?);
        }
        Ok((meta, ext))
    }

    /// The superblock extension's messages, for the address the superblock
    /// names. Yields the default (every field `None`) when there is no
    /// extension.
    ///
    /// The extension header is read with the pre-extension parameters: its own
    /// messages are never shared and never in a v1 B-tree, so nothing it
    /// contains is needed to decode it. This is also how the writer's append
    /// path learns what the file declares before it rewrites anything.
    pub(crate) fn superblock_extension_at(
        handle: &FileHandle,
        ctx: FormatContext,
        btree: BTreeV1Config,
        ext_addr: u64,
        write_intent: bool,
    ) -> IoResult<SuperblockExtension> {
        if ext_addr == UNDEF_ADDR || ext_addr == 0 {
            return Ok(SuperblockExtension::default());
        }
        let meta = FileMeta {
            ctx,
            btree,
            sohm: None,
            write_intent,
        };
        Self::read_superblock_extension(handle, &meta, ext_addr)
    }

    /// Decode the messages of the superblock extension object header.
    ///
    /// Upstream reads each of these with `H5O_msg_exists` + `H5O_msg_read` and
    /// fails the open when one is present but undecodable; a message this
    /// crate does not model is skipped, as an unknown non-critical message is
    /// elsewhere.
    fn read_superblock_extension(
        handle: &FileHandle,
        meta: &FileMeta,
        addr: u64,
    ) -> IoResult<SuperblockExtension> {
        let (header, _) = Self::read_object_header_full(handle, meta, addr)?;
        let ctx = &meta.ctx;
        let mut ext = SuperblockExtension::default();
        for msg in header.read_messages() {
            match msg.msg_type {
                MSG_SHARED_MESSAGE_TABLE => {
                    ext.shared_message_table =
                        Some(SharedMessageTableMessage::decode(&msg.data, ctx)?);
                }
                MSG_BTREE_K => ext.btree_k = Some(BtreeKMessage::decode(&msg.data)?),
                MSG_DRIVER_INFO => ext.driver_info = Some(DriverInfoMessage::decode(&msg.data)?),
                MSG_FILE_SPACE_INFO => {
                    ext.file_space_info = Some(FileSpaceInfoMessage::decode(&msg.data, ctx)?);
                }
                _ => {}
            }
        }
        Ok(ext)
    }

    /// Read the SOHM master table named by the extension's shared-message
    /// table message.
    ///
    /// The table's length is not stored with it: the index count comes from
    /// the message, exactly as `H5SM__cache_table_get_final_load_size` takes it
    /// from `H5F_SOHM_NINDEXES`.
    fn read_sohm_table(
        handle: &FileHandle,
        ctx: &FormatContext,
        smt: &SharedMessageTableMessage,
    ) -> IoResult<SohmMasterTable> {
        if smt.table_address == UNDEF_ADDR || smt.nindexes == 0 {
            return Ok(SohmMasterTable::default());
        }
        let size = SohmMasterTable::encoded_size(ctx, smt.nindexes);
        handle.load_metadata(|| {
            let buf = handle.read_at(smt.table_address, size as u64)?;
            Ok(SohmMasterTable::decode(&buf, ctx, smt.nindexes)?)
        })
    }

    /// Extract the symbol-table message (btree_addr, heap_addr) from an
    /// already-decoded object header.
    fn stab_from_header(header: &ObjectHeader, ctx: &FormatContext) -> (u64, u64) {
        for msg in header.read_messages() {
            if msg.msg_type == MSG_SYMBOL_TABLE {
                let sa = ctx.sizeof_addr as usize;
                if msg.data.len() >= 2 * sa {
                    return (read_uint(&msg.data, sa), read_uint(&msg.data[sa..], sa));
                }
            }
        }
        (UNDEF_ADDR, UNDEF_ADDR)
    }

    /// `H5G_get_name_by_addr`'s search of the whole file, from the root
    /// group whose header is at `root_addr`: the walk the catalog of a whole
    /// file is read by, of which only what it reached is kept.
    fn search_names(handle: &FileHandle, meta: &FileMeta, root_addr: u64) -> NameSearch {
        let catalog = match Self::read_object_header_full(handle, meta, root_addr) {
            Ok((root_header, _)) => {
                let mut walk = CatalogWalk::new(handle, meta, root_addr);
                walk.group(&root_header, b"", 0);
                walk.finish()
            }
            Err(e) => {
                let mut walk = CatalogWalk::new(handle, meta, root_addr);
                walk.stop_at(1, &e);
                walk.finish()
            }
        };
        NameSearch {
            paths: catalog.object_paths(root_addr),
            search: catalog.search(),
        }
    }

    /// Read every link a group keeps in dense storage, by its name index: the
    /// heap's blocks still hold the bytes of links deleted since, so only
    /// the index says which are live.
    pub(crate) fn read_dense_links(
        handle: &FileHandle,
        ctx: &FormatContext,
        linfo: &LinkInfoMessage,
    ) -> IoResult<crate::format::dense_link::DenseLinkRecords> {
        Ok(load_dense(
            handle,
            |br| crate::format::dense_link::read_dense_link_records(linfo, ctx, br),
            crate::format::dense_link::DenseLinkRecords::checksum_mismatch,
        )?)
    }

    /// Read the object header at `addr` with every continuation block
    /// flattened in and every stored-shared message resolved to its literal
    /// body. One owner for both halves of the crate — see
    /// [`crate::io::object_header_io`].
    fn read_object_header_full(
        handle: &FileHandle,
        meta: &FileMeta,
        addr: u64,
    ) -> IoResult<(ObjectHeader, ObjectFormat)> {
        crate::io::object_header_io::read_object_header_full(handle, meta, addr)
    }

    /// Read a committed datatype object's type and attributes from its header.
    ///
    /// A committed datatype's own message holds the type itself, but the
    /// format does not forbid it being a reference in turn, so it goes
    /// through the same resolver every other datatype message does.
    pub(crate) fn committed_datatype(
        handle: &FileHandle,
        header: &ObjectHeader,
        format: ObjectFormat,
        meta: &FileMeta,
        addr: u64,
    ) -> CommittedDatatypeInfo {
        let datatype = header
            .messages
            .iter()
            .find(|m| m.msg_type == MSG_DATATYPE)
            .cloned()
            .ok_or_else(|| "it holds no datatype message".to_string())
            .and_then(|m| {
                crate::io::object_header_io::read_datatype_message(handle, meta, &m, addr, format)
                    .map_err(|e| match e {
                        crate::io::IoError::Unsupported(why) => why,
                        other => format!("its datatype message does not decode: {other}"),
                    })
            });
        let attributes = collect_object_attributes(handle, meta, header, format, addr);
        CommittedDatatypeInfo {
            datatype,
            attributes,
            addr,
        }
    }

    /// Classify one object from its (already read) header, and decode the
    /// dataset metadata while doing so.
    ///
    /// The class comes from which messages are present ([`ObjectClass`]),
    /// never from whether they decode: a dataset this crate cannot decode
    /// says so as [`ObjectKind::UnreadableDataset`] rather than vanishing.
    ///
    /// Only the messages the payload depends on can make a dataset
    /// unreadable. A failed *attribute* decode leaves the dataset itself
    /// readable, so it does not.
    fn classify_object(
        handle: &FileHandle,
        header: &ObjectHeader,
        format: ObjectFormat,
        meta: &FileMeta,
        name: &str,
        addr: u64,
    ) -> ObjectKind {
        let ctx = &meta.ctx;
        match ObjectClass::of(header) {
            Some(ObjectClass::Dataset) => {}
            Some(ObjectClass::Group) => return ObjectKind::Group,
            Some(ObjectClass::Datatype) => {
                return ObjectKind::CommittedDatatype(Box::new(Self::committed_datatype(
                    handle, header, format, meta, addr,
                )))
            }
            None => return ObjectKind::Unknown,
        }

        let mut datatype = None;
        let mut dataspace = None;
        let mut layout_bytes = None;
        let mut filter_pipeline = None;
        let mut fill = None;
        let mut old_fill = None;
        // The first message that did not decode, kept verbatim: it is the
        // answer a caller gets when it asks for this dataset.
        let mut blocked: Option<String> = None;
        let mut block = |why: String| {
            if blocked.is_none() {
                blocked = Some(why);
            }
        };
        let mut external_file_list = None;

        for msg in header.read_messages() {
            // A shared message holds a reference to where its body lives, not
            // the body. Decoding one as a body does not fail loudly — it
            // reads the reference's version byte as the body's — so anything
            // this crate does not follow is named here instead. A datatype
            // reference is followed; an attribute reference is skipped, since
            // an attribute never blocks the dataset it hangs on.
            let shared = msg.stored_shared();
            if shared && !matches!(msg.msg_type, MSG_DATATYPE | MSG_ATTRIBUTE) {
                block(format!(
                    "its message of type {:#04x} is a shared-message reference, which this \
                     crate follows only for datatypes",
                    msg.msg_type
                ));
                continue;
            }
            match msg.msg_type {
                // The resolver already says whether the type failed to decode
                // or sits somewhere this crate does not follow, so its wording
                // is the reason rather than something to wrap.
                MSG_DATATYPE => {
                    match crate::io::object_header_io::read_datatype_message(
                        handle, meta, msg, addr, format,
                    ) {
                        Ok(dt) => datatype = Some(dt),
                        Err(crate::io::IoError::Unsupported(why)) => block(why),
                        Err(e) => block(format!("its datatype message does not decode: {e}")),
                    }
                }
                MSG_DATASPACE => match DataspaceMessage::decode(&msg.data, ctx) {
                    Ok((ds, _)) => match ds.check_known_class() {
                        Ok(()) => dataspace = Some(ds),
                        Err(e) => block(format!("its dataspace has no dimensions to give: {e}")),
                    },
                    Err(e) => block(format!("its dataspace message does not decode: {e}")),
                },
                MSG_DATA_LAYOUT => layout_bytes = Some(&msg.data[..]),
                // A filter pipeline that does not decode would leave the raw
                // chunk bytes to be handed back as if they were never
                // filtered, and an undecodable fill value would leave
                // unwritten regions reading as zeros. Both change the data a
                // read returns, so both block the dataset.
                MSG_FILTER_PIPELINE => match FilterPipeline::decode(&msg.data) {
                    Ok((fp, _)) => {
                        if !fp.filters.is_empty() {
                            filter_pipeline = Some(fp);
                        }
                    }
                    Err(e) => block(format!("its filter pipeline message does not decode: {e}")),
                },
                MSG_FILL_VALUE => match DecodedFill::decode(&msg.data) {
                    Ok((fv, _)) => fill = Some(fv),
                    Err(e) => block(format!("its fill value message does not decode: {e}")),
                },
                MSG_FILL_VALUE_OLD => old_fill = Some(&msg.data[..]),
                MSG_EXTERNAL_FILE_LIST => {
                    // Unlike a layout message, this one *is* the storage: a
                    // dataset with an external file list has no data address
                    // of its own (H5Dlayout.c routes storage through this
                    // message instead), so a list that does not decode must
                    // block the dataset rather than read back as zero bytes.
                    match ExternalFileListMessage::decode(&msg.data, ctx) {
                        Ok((efl, _)) => external_file_list = Some(efl),
                        Err(e) => block(format!(
                            "its external file list message does not decode: {e}"
                        )),
                    }
                }
                _ => {}
            }
        }
        if layout_bytes.is_none() {
            block("it has no data layout message".into());
        }

        let layout = match (layout_bytes, &dataspace, &datatype) {
            (Some(bytes), Some(ds), Some(dt)) => {
                match DataLayoutMessage::decode_in_dataset(bytes, ctx, ds, dt) {
                    Ok((dl, _)) => Some(dl),
                    Err(e) => {
                        block(format!("its data layout message does not decode: {e}"));
                        None
                    }
                }
            }
            _ => None,
        };

        // libhdf5 checks a layout against its sibling dataspace and datatype
        // as the dataset opens; the messages decode side by side here, so
        // this is where those checks land.
        if let (Some(ds), Some(dt), Some(dl)) = (&dataspace, &datatype, &layout) {
            let fits = match handle.end_of_allocation() {
                Ok(eoa) => dl
                    .check_at_open(ds, dt, ctx, external_file_list.as_ref(), eoa)
                    .map_err(|e| e.to_string()),
                Err(e) => Err(e.to_string()),
            };
            if let Err(e) = fits {
                block(format!(
                    "its layout doesn't fit its dataspace and datatype: {e}"
                ));
            }
        }

        if let Some(why) = blocked {
            return ObjectKind::UnreadableDataset(why);
        }
        // The attribute set is collected whole, or the object says it could
        // not be: a short list here would be a dataset reporting attributes
        // the file does not agree it has.
        let attributes = collect_object_attributes(handle, meta, header, format, addr);
        match (datatype, dataspace, layout) {
            (Some(dt), Some(ds), Some(dl)) => {
                let fill = match fill {
                    Some(fill) => fill,
                    None => {
                        match DecodedFill::without_message(old_fill, &dl, dt.element_size_ctx(ctx))
                        {
                            Ok(fill) => fill,
                            Err(e) => {
                                return ObjectKind::UnreadableDataset(format!(
                                    "its old fill value message does not decode: {e}"
                                ))
                            }
                        }
                    }
                };
                let messages = DatasetMessages {
                    name: name.to_string(),
                    object_header_address: addr,
                    datatype: dt,
                    dataspace: ds,
                    layout: dl,
                    filter_pipeline,
                    fill,
                    external_file_list,
                    attributes,
                };
                match Self::dataset_read_info(handle, ctx, messages) {
                    Ok(info) => ObjectKind::Dataset(Box::new(info)),
                    Err(why) => ObjectKind::UnreadableDataset(why),
                }
            }
            // The three messages are present and none of them reported an
            // error, so this is unreachable; report it as unreadable rather
            // than dropping the name on an invariant this function owns.
            _ => ObjectKind::UnreadableDataset(
                "its datatype, dataspace and data layout messages decoded but did not all \
                 produce a value"
                    .into(),
            ),
        }
    }

    /// The error is why the dataset cannot be read.
    fn dataset_read_info(
        handle: &FileHandle,
        ctx: &FormatContext,
        messages: DatasetMessages,
    ) -> Result<DatasetReadInfo, String> {
        let DatasetMessages {
            name,
            object_header_address,
            datatype,
            dataspace,
            layout,
            filter_pipeline,
            fill,
            external_file_list,
            attributes,
        } = messages;
        // The storage a dataset names outside its layout message. Both are
        // resolved before the dataset is registered and both block it when
        // they do not resolve, for the same reason the decode above does: a
        // `Virtual` or external-file layout carries no address of its own, so
        // a dropped mapping reads back as fill with no error at all.
        let external_files = match external_file_list {
            Some(efl) => Self::resolve_external_file_slots(handle, ctx, &efl)
                .map_err(|e| format!("its external file list does not resolve: {e}"))?,
            None => Vec::new(),
        };
        let virtual_mappings = match layout {
            DataLayoutMessage::Virtual {
                heap_address,
                heap_index,
                ..
            } if heap_index != 0 => Some(
                Self::resolve_virtual_mappings(handle, ctx, heap_address, heap_index, &name)
                    .map_err(|e| {
                        format!("its virtual dataset mapping list does not resolve: {e}")
                    })?,
            ),
            _ => None,
        };
        let virtual_min_dims = (virtual_mappings.as_ref())
            .map_or_else(MinDims::default, |list| MinDims::of(&list.mappings));
        Ok(DatasetReadInfo {
            name,
            object_header_address,
            datatype,
            dataspace,
            layout,
            filter_pipeline: filter_pipeline.filter(|p| !p.filters.is_empty()),
            attributes,
            fill: fill.state,
            fill_write_time: fill.fill_write_time,
            alloc_time: fill.alloc_time,
            external_files,
            virtual_mappings,
            virtual_min_dims,
        })
    }

    /// Every dataset in the file, by path (no leading `/`).
    ///
    /// A dataset this crate cannot read is still a dataset the file
    /// contains, so it is listed here alongside the readable ones and
    /// answers [`Self::unreadable_reason`]; opening it reports that reason.
    /// Resolve a virtual dataset's mapping list from the global heap object
    /// its layout message points at (`H5D__virtual_load_layout`,
    /// H5Dvirtual.c). Like the external-file-list decode above, a failure
    /// here must not fall back to silently treating the dataset as having
    /// no data: a `Virtual` layout carries no data address of its own, so a
    /// dropped mapping list would read back as all-fill with no error.
    pub(crate) fn resolve_virtual_mappings(
        handle: &FileHandle,
        ctx: &FormatContext,
        heap_address: u64,
        heap_index: u32,
        name: &str,
    ) -> IoResult<VirtualMappingList> {
        let malformed = |e: crate::format::FormatError| {
            crate::io::IoError::InvalidState(format!(
                "dataset {name:?} has a malformed virtual dataset mapping list: {e}"
            ))
        };
        let idx = u16::try_from(heap_index).map_err(|_| {
            crate::io::IoError::InvalidState(format!(
                "dataset {name:?} virtual mapping heap index {heap_index} does not fit \
                 the 16-bit on-disk field"
            ))
        })?;
        // A checksum failure leaves the gate as `Format` so it can be
        // retried, and takes the dataset's context only once it is final.
        handle
            .load_metadata(|| {
                let (coll, _) = read_heap_collection_from(handle, ctx, heap_address)?;
                let obj = coll.get_object(idx).ok_or_else(|| {
                    crate::io::IoError::InvalidState(format!(
                        "dataset {name:?} virtual mapping list object {idx} not found in the \
                         global heap collection at address {heap_address:#x}"
                    ))
                })?;
                VirtualMappingList::decode(obj, ctx).map_err(|e| match e {
                    e @ crate::format::FormatError::ChecksumMismatch { .. } => e.into(),
                    e => malformed(e),
                })
            })
            .map_err(|e| match e {
                crate::io::IoError::Format(
                    e @ crate::format::FormatError::ChecksumMismatch { .. },
                ) => malformed(e),
                e => e,
            })
    }

    /// Resolve every external-file slot's name through the local heap the
    /// EFL message points at (H5Oefl.c decodes only the byte offset; the
    /// string itself lives in a separate on-disk local heap, exactly like a
    /// v0/v1 group's link names — see [`local_heap_get_bytes`]). An empty
    /// name is refused, as `H5O__efl_decode` refuses it (H5Oefl.c:157-158).
    pub(crate) fn resolve_external_file_slots(
        handle: &FileHandle,
        ctx: &FormatContext,
        efl: &ExternalFileListMessage,
    ) -> IoResult<Vec<ExternalSlot>> {
        let (_, heap_data) =
            crate::io::symbol_table_io::load_local_heap(handle, ctx, efl.heap_addr)?;

        efl.slots
            .iter()
            .map(|slot| {
                let name = local_heap_get_bytes(&heap_data, slot.name_offset)?;
                if name.is_empty() {
                    return Err(crate::io::IoError::InvalidState(
                        "invalid external file name".into(),
                    ));
                }
                Ok(ExternalSlot {
                    name: name.to_vec(),
                    offset: slot.offset,
                    size: slot.size,
                })
            })
            .collect()
    }

    /// The path and header of each object on `path` (no leading `/`) as its
    /// canonical form names them, outermost first: the headers a lookup of
    /// it loads.
    pub(crate) fn headers_on(&self, path: &str) -> Vec<(String, u64)> {
        let canon = self.canonical_path(path);
        canon
            .match_indices('/')
            .map(|(end, _)| &canon[..end])
            .chain([canon.as_str()])
            .filter_map(|at| {
                let addr = self
                    .dataset_info(at)
                    .ok()
                    .map(|d| d.object_header_address)
                    .or_else(|| self.datatypes.get(at).map(|t| t.addr))
                    .or_else(|| self.named_header(at))?;
                Some((at.to_string(), addr))
            })
            .collect()
    }

    /// Every dataset, readable or not, in [`Self::visit`] order.
    pub fn dataset_names(&self) -> Vec<String> {
        self.visit_kind(MemberKind::Dataset)
    }

    /// Every object below the root once, at the first path that reaches it
    /// depth first in each group's listing order, as `H5Ovisit` with
    /// `H5_INDEX_CRT_ORDER` visits them (H5Gint.c:1057 at eeba6ab8): a
    /// group that does not track creation order is visited by name
    /// (H5Gint.c:1104-1117 at eeba6ab8), and a group linked twice is
    /// entered once. Each path comes with the one the catalog stores the
    /// object under.
    fn visit(&self) -> Vec<(String, &str)> {
        let root = self.root_addr();
        let mut seen: std::collections::HashSet<u64> = root.into_iter().collect();
        let mut out = Vec::new();
        let mut stack = vec![(String::new(), 0, self.members("").iter())];
        while let Some((shown, stored, mut links)) = stack.pop() {
            let Some(link) = links.next() else {
                continue;
            };
            let path = join_path(&shown, link.path[stored..].trim_start_matches('/'));
            stack.push((shown, stored, links));
            let Some(addr) = link.object else {
                continue;
            };
            if !seen.insert(addr) {
                continue;
            }
            if self.member_kind(&link.path) == MemberKind::Group {
                if let Some(first) = self.group_path_of(addr) {
                    stack.push((path.clone(), first.len(), self.members(&first).iter()));
                }
            }
            out.push((path, link.path.as_str()));
        }
        out
    }

    fn visit_kind(&self, kind: MemberKind) -> Vec<String> {
        self.visit()
            .into_iter()
            .filter_map(|(path, stored)| (self.member_kind(stored) == kind).then_some(path))
            .collect()
    }

    /// Each group's listing by its header's address: every link's leaf
    /// name, kind and, for a hard link, the header it names.
    pub(crate) fn group_listings(&self) -> GroupListings {
        self.object_paths()
            .into_iter()
            .filter_map(|(addr, group)| {
                let links = self.members.get(&group)?;
                let listing = links
                    .iter()
                    .map(|l| {
                        let leaf = l.path[group.len()..].trim_start_matches('/');
                        (leaf.to_string(), self.member_kind(&l.path), l.object)
                    })
                    .collect();
                Some((addr, listing))
            })
            .collect()
    }

    /// The header address of the root group.
    fn root_addr(&self) -> Option<u64> {
        match &self.source {
            Source::Disk(disk) => Some(disk.root),
            Source::Session(session) => session
                .object_paths
                .iter()
                .find_map(|(addr, path)| (path == "/").then_some(*addr)),
        }
    }

    /// The path (no leading `/`) the catalog holds the group whose header is
    /// at `addr` by, once it holds that group.
    fn group_path_of(&self, addr: u64) -> Option<String> {
        match &self.source {
            Source::Disk(disk) => disk.group_path(addr),
            Source::Session(session) => session
                .object_paths
                .get(&addr)
                .map(|p| p.trim_start_matches('/').to_string()),
        }
    }

    /// Each object's header address and the path (no leading `/`) the
    /// catalog holds it by: of a file, every group it reaches; of a write
    /// session, every object the session names.
    fn object_paths(&self) -> Vec<(u64, String)> {
        match &self.source {
            Source::Disk(disk) => {
                self.read_whole();
                let groups = disk.groups.read().unwrap_or_else(|e| e.into_inner());
                groups.iter().map(|(&a, p)| (a, p.clone())).collect()
            }
            Source::Session(session) => session
                .object_paths
                .iter()
                .map(|(&a, p)| (a, p.trim_start_matches('/').to_string()))
                .collect(),
        }
    }

    /// The header address of the object the canonical `path` is the first
    /// path of, as `H5G_get_name_by_addr`'s search reaches objects: a group
    /// by the path the catalog holds it by, anything else when it has no
    /// other hard link or the search reaches it by `path` first.
    fn named_header(&self, path: &str) -> Option<u64> {
        let disk = match &self.source {
            Source::Disk(disk) => disk,
            Source::Session(session) => {
                let want = absolute_path(path);
                return session
                    .object_paths
                    .iter()
                    .find_map(|(&addr, p)| (*p == want).then_some(addr));
            }
        };
        if path.is_empty() {
            return Some(disk.root);
        }
        let hard = disk.hard.get(path)?;
        let addr = hard.addr;
        if hard.group().is_some() {
            return Some(addr);
        }
        let only = Self::read_object_header_full(&self.handle, &self.meta, addr)
            .ok()
            .and_then(|(header, format)| {
                crate::io::object_header_io::link_count(&self.handle, &header, format, addr).ok()
            })
            == Some(1);
        let first = || {
            self.names(disk)
                .paths
                .get(&addr)
                .is_some_and(|p| p.trim_start_matches('/') == path)
        };
        (only || first()).then_some(addr)
    }

    /// Every group below the root, in [`Self::visit`] order.
    pub(crate) fn visit_groups(&self) -> Vec<String> {
        self.visit_kind(MemberKind::Group)
    }

    /// The links of the group at `group_path` (no leading `/`, after
    /// traversal), in the order it lists them.
    fn members(&self, group_path: &str) -> &[Listed] {
        self.read_group(group_path);
        self.members.get(group_path).map_or(&[], Vec::as_slice)
    }

    /// What the link at `path` names, as far as a listing tells the kinds
    /// apart.
    fn member_kind(&self, path: &str) -> MemberKind {
        self.read_member(path);
        if self.unloaded.contains_key(path) {
            MemberKind::Unloaded
        } else if self.datasets.position(path).is_some() || self.unreadable.contains_key(path) {
            MemberKind::Dataset
        } else if self.holds_group(path) {
            MemberKind::Group
        } else if self.datatypes.contains_key(path) {
            MemberKind::Datatype
        } else {
            MemberKind::Other
        }
    }

    /// The links of the group at `group_path`, by leaf name, with what each
    /// names, in the order the group lists them.
    pub(crate) fn group_listing(&self, group_path: &str) -> Vec<(String, MemberKind)> {
        let group_path = group_path.trim_matches('/');
        self.members(group_path)
            .iter()
            .map(|link| {
                let leaf = link.path[group_path.len()..].trim_start_matches('/');
                (leaf.to_string(), self.member_kind(&link.path))
            })
            .collect()
    }

    /// Why the dataset at `path` (no leading `/`) cannot be read, or `None`
    /// when it can be — or does not exist.
    pub fn unreadable_reason(&self, path: &str) -> IoResult<Option<&str>> {
        if self.external_edge(path)?.is_some() {
            let Ok((owner, local, _)) = self.external_owner(path, MAX_EXTERNAL_HOPS) else {
                return Ok(None);
            };
            let local = owner.canonical_path(&local);
            return Ok(owner.unreadable_at(&local));
        }
        Ok(self.unreadable_at(&self.canonical_path(path)))
    }

    /// Why a read of the object at canonical `path` as a dataset fails.
    fn unreadable_at(&self, path: &str) -> Option<&str> {
        self.unreadable
            .get(path)
            .or_else(|| self.unloaded.get(path))
            .map(String::as_str)
    }

    /// Every link record in the file, keyed by full path (no leading `/`).
    pub fn links(&self) -> Vec<(&str, &LinkClass)> {
        self.read_whole();
        self.links.iter()
    }

    /// The paths of every committed (named) datatype object in this file.
    ///
    /// A committed datatype is in neither [`dataset_names`](Self::dataset_names)
    /// nor the group listing — it is a third kind of object, and this is its
    /// listing.
    pub fn named_datatype_names(&self) -> Vec<String> {
        self.visit_kind(MemberKind::Datatype)
    }

    /// The committed datatype at `path` (no leading `/`), following group hard
    /// links, soft links and external links the way `H5Topen` does.
    ///
    /// `NotFound` means no committed datatype of that name; a name that *is*
    /// one but whose type this crate cannot decode answers `Unsupported` with
    /// the reason, never an absence.
    pub fn named_datatype(&self, path: &str) -> IoResult<&DatatypeMessage> {
        self.named_datatype_info(path)?
            .datatype()
            .map_err(|why| crate::io::IoError::Unsupported(why.to_string()))
    }

    /// The attribute names of the committed datatype at `path` — see
    /// [`Self::dataset_attr_names`].
    pub fn named_datatype_attr_names(&self, path: &str) -> IoResult<Vec<String>> {
        let (owner, info) = self.named_datatype_at(path)?;
        owner.attr_names_in(info.attributes(), path)
    }

    /// The committed datatype at `path`'s own object-header attribute count.
    pub fn named_datatype_header_attr_count(&self, path: &str) -> IoResult<u64> {
        self.named_datatype_info(path)?
            .attributes()
            .header_count(path)
    }

    /// One attribute of the committed datatype at `path`, by name.
    pub fn named_datatype_attr(&self, path: &str, attr_name: &str) -> IoResult<FileAttr<'_>> {
        let (owner, info) = self.named_datatype_at(path)?;
        Ok(self.attr_in_file(
            owner,
            owner.resolve_attr(info.attributes(), path, attr_name)?,
        ))
    }

    /// The committed datatype object at `path`, after link traversal.
    ///
    /// The object answers here whether or not its type decodes; the reason it
    /// does not is on [`CommittedDatatypeInfo::datatype`].
    pub fn named_datatype_info(&self, path: &str) -> IoResult<&CommittedDatatypeInfo> {
        Ok(self.named_datatype_at(path)?.1)
    }

    fn named_datatype_at(&self, path: &str) -> IoResult<(&Self, &CommittedDatatypeInfo)> {
        if self.external_edge(path)?.is_some() {
            let (owner, local, _) = self.external_owner(path, MAX_EXTERNAL_HOPS)?;
            let local = owner.canonical_path(&local);
            return match owner.datatypes.get(&local) {
                Some(info) => Ok((owner, info)),
                None => Err(crate::io::IoError::NotFound(local)),
            };
        }
        let local = self.canonical_path(path);
        match self.datatypes.get(&local) {
            Some(info) => Ok((self, info)),
            None => Err(crate::io::IoError::NotFound(local)),
        }
    }

    /// The class of the link `path` names ([`crate::path::link`]), or `None`
    /// when there is no such link, as `H5Lget_info2` answers: the path to its
    /// group is traversed, through group hard links, soft links and external
    /// links, and the link itself is not followed.
    pub fn link_class(&self, path: &str) -> IoResult<Option<&LinkClass>> {
        let Some((dir, leaf)) = crate::path::link(path) else {
            return Ok(None);
        };
        let (owner, dir) = if self.external_edge(&dir)?.is_some() {
            let Ok((owner, local, _)) = self.external_owner(&dir, MAX_EXTERNAL_HOPS) else {
                return Ok(None);
            };
            (owner, owner.canonical_path(&local))
        } else {
            (self, self.canonical_path(&dir))
        };
        let path = join_path(&dir, leaf);
        owner.read_link(&dir, &path);
        if let Some(class) = owner.link_info(&path)? {
            return Ok(Some(class));
        }
        match owner.unread_on(&path) {
            Some(e) => Err(e),
            None => Ok(None),
        }
    }

    /// The class of the link this file holds at the walked `path`, or the
    /// error `H5Lget_info` fails with when its info does not build.
    fn link_info(&self, path: &str) -> IoResult<Option<&LinkClass>> {
        match self.link_info_errors.get(path) {
            Some(why) => Err(link_info_error(path, why)),
            None => Ok(self.links.get(path)),
        }
    }

    /// The attributes of the non-root group the catalog holds at `path`.
    fn group_attrs(&self, path: &str) -> Option<&ObjectAttributes> {
        match &self.source {
            Source::Disk(disk) => Some(&disk.hard.get(path)?.found_group()?.facts.attributes),
            Source::Session(session) => session.group_attributes.get(path),
        }
    }

    /// The link storage of the non-root group the catalog holds at `path`.
    fn link_storage_at(&self, path: &str) -> Option<&(LinkStorage, CreationOrder)> {
        match &self.source {
            Source::Disk(disk) => Some(&disk.hard.get(path)?.found_group()?.facts.link_storage),
            Source::Session(session) => session.group_link_storage.get(path),
        }
    }

    /// Whether the catalog holds a non-root group at `path`.
    fn holds_group(&self, path: &str) -> bool {
        match &self.source {
            Source::Disk(disk) => disk
                .hard
                .get(path)
                .is_some_and(|hard| hard.found_group().is_some()),
            Source::Session(session) => session.group_paths.contains(path),
        }
    }

    fn disk(&self) -> Option<&Disk> {
        match &self.source {
            Source::Disk(disk) => Some(disk),
            Source::Session(_) => None,
        }
    }

    /// Puts in the catalog what [`longest_rewrite`](Self::longest_rewrite)
    /// and [`unread_on`](Self::unread_on) ask of the canonical `name`: each
    /// link on it of a group the catalog holds by that path, found as
    /// [`find_link`](Self::find_link) finds it, and the object each of those
    /// links names. A key of the catalog is a link of such a group, so
    /// nothing past the first link that is not one can be, and once the
    /// object `name` names is in it, so is every link on the way there.
    fn prepare(&self, name: &str) {
        let Some(disk) = self.disk() else {
            return;
        };
        if name.is_empty() || disk.hard.get(name).is_some_and(HardLink::classified) {
            return;
        }
        let ends: Vec<usize> = name
            .match_indices('/')
            .map(|(i, _)| i)
            .chain([name.len()])
            .collect();
        let (mut group, mut next) = (0, 0);
        while next < ends.len() {
            self.find_link(disk, &name[..group], &name[..ends[next]]);
            let Some(j) = (next..ends.len())
                .rev()
                .find(|&j| self.links.contains_key(&name[..ends[j]]))
            else {
                return;
            };
            let link = &name[..ends[j]];
            if self
                .read_object(disk, link)
                .is_none_or(|hard| hard.group().is_none())
            {
                return;
            }
            (group, next) = (ends[j], j + 1);
        }
    }

    /// Puts the links of the group the catalog holds by the canonical
    /// `group` in the catalog.
    fn read_group(&self, group: &str) {
        let Some(disk) = self.disk() else {
            return;
        };
        if disk.held(group).is_some_and(HeldGroup::loaded) {
            return;
        }
        self.prepare(group);
        self.read_links(disk, group);
    }

    /// Puts the link at `path` of the group the catalog holds by the
    /// canonical `group` in the catalog, as [`find_link`](Self::find_link)
    /// finds it.
    fn read_link(&self, group: &str, path: &str) {
        let Some(disk) = self.disk() else {
            return;
        };
        self.prepare(group);
        self.find_link(disk, group, path);
    }

    /// Whether the catalog holds `link`, a link of the group it holds by
    /// the canonical `group`: looked up by its name in the group's index, as
    /// `H5G__obj_lookup` finds a name, and where that lookup does not find
    /// it whole, with every link of the group read, which also leaves what
    /// [`unread_on`](Self::unread_on) asks of the group.
    fn find_link(&self, disk: &Disk, group: &str, link: &str) -> bool {
        if self.links.contains_key(link) {
            return true;
        }
        let Some(held) = disk.held(group) else {
            return false;
        };
        if held.loaded() {
            return false;
        }
        {
            let _load = lock_cache(&disk.load);
            if self.links.contains_key(link) {
                return true;
            }
            if !held.loaded() && self.search_link(disk, group, held, link) {
                return true;
            }
        }
        self.read_links(disk, group) && self.links.contains_key(link)
    }

    /// Whether a lookup of `link`'s name in the index of the group at
    /// `group` finds a link whole, putting it in the catalog as a read of
    /// every link of the group puts it there ([`CatalogWalk::stab_found`],
    /// [`CatalogWalk::link`]). Held under [`Disk::load`].
    fn search_link(&self, disk: &Disk, group: &str, held: &HeldGroup, link: &str) -> bool {
        let Some(name) = link.strip_prefix(group) else {
            return false;
        };
        let name = name.trim_start_matches('/').as_bytes();
        let ctx = &self.meta.ctx;
        let mut walk = CatalogWalk {
            handle: &self.handle,
            meta: &self.meta,
            catalog: Catalog::default(),
            visited: Default::default(),
            mode: WalkMode::Links,
        };
        let depth = crate::path::components(group).count();
        match &held.place {
            LinkPlace::Unread(_) | LinkPlace::Compact(..) => return false,
            &LinkPlace::SymbolTable(btree, heap_addr) => {
                if btree == UNDEF_ADDR || heap_addr == UNDEF_ADDR {
                    return false;
                }
                let heap = held.heap.get_or_init(|| {
                    load_local_heap(&self.handle, ctx, heap_addr)
                        .ok()
                        .map(|(_, heap)| heap)
                });
                let Some(heap) = heap else {
                    return false;
                };
                let Ok(Some(entry)) = find_entry(&self.handle, &self.meta, btree, heap, name)
                else {
                    return false;
                };
                let Ok((name, value)) = entry_link(heap, &entry) else {
                    return false;
                };
                let hard = value.is_none().then_some(entry.obj_header_addr);
                let Ok(found) = stab_link(name, value, entry.obj_header_addr) else {
                    return false;
                };
                walk.stab_found(join_path(group, &found.name), found.target, hard, depth);
            }
            LinkPlace::Dense(linfo) => {
                let mut br = HandleBlockReader {
                    handle: &self.handle,
                };
                let index = held.index.get_or_init(|| {
                    crate::format::dense_link::DenseNameIndex::open(linfo, ctx, &mut br)
                        .ok()
                        .flatten()
                        .map(Box::new)
                });
                let Some(index) = index else {
                    return false;
                };
                let Ok(Some(found)) = index.find(name, ctx, &mut br) else {
                    return false;
                };
                let Ok(found) = found.utf8() else {
                    return false;
                };
                walk.link(found, group, depth);
            }
        }
        let catalog = walk.finish();
        if !catalog.links.contains_key(link) {
            return false;
        }
        self.publish_links(disk, catalog);
        true
    }

    /// Puts what a read of links found in the catalog, its links last: a
    /// lookup outside [`Disk::load`] takes a key of `links` as the sign that
    /// all the read found with it is in.
    fn publish_links(&self, disk: &Disk, catalog: Catalog) {
        self.link_info_errors.absorb(catalog.link_info_errors);
        self.members.absorb(catalog.members);
        self.unread.absorb(catalog.unread);
        self.unnamed.absorb(catalog.unnamed);
        disk.hard.absorb(Self::hard_links(catalog.hard));
        self.links.absorb(catalog.links);
    }

    fn hard_links(hard: Vec<(String, u64)>) -> impl Iterator<Item = (String, HardLink)> {
        hard.into_iter()
            .map(|(path, addr)| (path, HardLink::new(addr)))
    }

    /// Puts the object the link at `path` names in the catalog, the link
    /// being one of a group whose links are in it.
    fn read_member(&self, path: &str) {
        if let Some(disk) = self.disk() {
            self.read_object(disk, path);
        }
    }

    /// Whether the links of the group the catalog holds by `group` are in
    /// it, reading them if they are not and it holds such a group.
    fn read_links(&self, disk: &Disk, group: &str) -> bool {
        let Some(held) = disk.held(group) else {
            return false;
        };
        if held.loaded() {
            return true;
        }
        let _load = lock_cache(&disk.load);
        if held.loaded() {
            return true;
        }
        let mut walk = CatalogWalk {
            handle: &self.handle,
            meta: &self.meta,
            catalog: Catalog::default(),
            visited: Default::default(),
            mode: WalkMode::Links,
        };
        let depth = crate::path::components(group).count();
        walk.links_at(&held.place, group.as_bytes(), depth);
        self.publish_links(disk, walk.finish());
        let _ = held.loaded.set(());
        true
    }

    /// `link`, if it is a hard link of a group whose links are in the
    /// catalog, with the object it names put in the catalog if it is not.
    fn read_object<'d>(&self, disk: &'d Disk, link: &str) -> Option<&'d HardLink> {
        let hard = disk.hard.get(link)?;
        if hard.classified() {
            return Some(hard);
        }
        let _load = lock_cache(&disk.load);
        if hard.classified() {
            return Some(hard);
        }
        let addr = hard.addr;
        let mut walk = CatalogWalk {
            handle: &self.handle,
            meta: &self.meta,
            catalog: Catalog::default(),
            visited: Default::default(),
            mode: WalkMode::Links,
        };
        let group = walk.object(link, addr, false);
        let catalog = walk.finish();
        for ds in catalog.datasets {
            let key = DatasetKey::Header(ds.object_header_address);
            self.datasets.push(key, ds, None, Vec::new(), None);
        }
        self.unreadable.absorb(catalog.unreadable);
        self.unloaded.absorb(catalog.unloaded);
        self.datatypes.absorb(catalog.datatypes);
        let mut object = Classified::Other;
        if let Some(found) = group {
            let path = self.first_group_path(disk, link, addr, &found.header, found.format);
            let held = if path != link {
                self.group_aliases.insert(link.to_string(), path);
                None
            } else {
                Some(HeldGroup::new(&found.header, &self.meta.ctx))
            };
            object = Classified::Group(Box::new(ClassifiedGroup {
                facts: found.facts,
                held,
            }));
        }
        let _ = hard.object.set(object);
        Some(hard)
    }

    /// The path the catalog holds the group whose header is at `addr` by:
    /// the first path the search for names reaches it by, as a walk of the
    /// whole file holds it ([`CatalogWalk::child`]). A group with one hard
    /// link has no other path than `link`, which reached it.
    fn first_group_path(
        &self,
        disk: &Disk,
        link: &str,
        addr: u64,
        header: &ObjectHeader,
        format: ObjectFormat,
    ) -> String {
        if let Some(path) = disk.group_path(addr) {
            return path;
        }
        let nlink = crate::io::object_header_io::link_count(&self.handle, header, format, addr);
        let path = if nlink.ok() == Some(1) {
            link.to_string()
        } else {
            self.names(disk)
                .paths
                .get(&addr)
                .map_or(link, |p| p.trim_start_matches('/'))
                .to_string()
        };
        disk.groups
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(addr, path.clone());
        path
    }

    /// Puts every group the file reaches, and every object their links
    /// name, in the catalog.
    fn read_whole(&self) {
        let Some(disk) = self.disk() else {
            return;
        };
        if disk.whole.get().is_some() {
            return;
        }
        let mut groups = vec![String::new()];
        while let Some(group) = groups.pop() {
            if !self.read_links(disk, &group) {
                continue;
            }
            for link in self.members.get(&group).map_or(&[][..], Vec::as_slice) {
                if self
                    .read_object(disk, &link.path)
                    .is_some_and(|hard| hard.group().is_some())
                {
                    groups.push(link.path.clone());
                }
            }
        }
        let _ = disk.whole.set(());
    }

    fn names<'d>(&self, disk: &'d Disk) -> &'d NameSearch {
        disk.names
            .get_or_init(|| Self::search_names(&self.handle, &self.meta, disk.root))
    }

    /// Follow a path (no leading `/`) the way `H5Dopen` / `H5Gopen` do:
    /// rewrite each component that is a group hard-link alias or a soft link
    /// until nothing changes, bounded so a link cycle cannot loop forever.
    ///
    /// This is the single owner of link traversal — every lookup that takes a
    /// caller-supplied path goes through it rather than comparing the path to
    /// a catalog key directly.
    fn traverse(&self, name: &str) -> Traversal {
        // libhdf5 bounds soft-link traversal at `H5L_NLINKS_DEF`; this covers
        // that and the hard-link alias rewrites interleaved with it.
        const MAX_TRAVERSALS: usize = 64;
        let mut name = crate::path::canonical(name);
        let mut via = None;
        for step in 0..=MAX_TRAVERSALS {
            self.prepare(&name);
            if step == MAX_TRAVERSALS {
                break;
            }
            let Some((prefix, rewrite)) = self.longest_rewrite(&name) else {
                break;
            };
            let rest = name[prefix.len()..].to_string();
            match rewrite {
                Rewrite::Alias(first) => {
                    // `first` is empty for an alias of the root group;
                    // trimming keeps the no-leading-'/' form either way.
                    name = format!("{first}{rest}").trim_start_matches('/').to_string();
                }
                Rewrite::Soft(target) => {
                    let resolved = resolve_link_value(prefix, target);
                    via = Some(SoftLinkRef {
                        link: prefix.to_string(),
                        target: target.to_string(),
                    });
                    name = format!("{resolved}{rest}")
                        .trim_start_matches('/')
                        .to_string();
                }
                Rewrite::External { file, path } => {
                    return Traversal::External {
                        link: prefix.to_string(),
                        file: file.to_string(),
                        path: format!("{path}{rest}"),
                    };
                }
                Rewrite::UserDefined(link_type) => {
                    return Traversal::Refused(unregistered_link_error(prefix, link_type));
                }
            }
        }
        if let Some(e) = self.unread_on(&name) {
            return Traversal::Refused(e);
        }
        Traversal::Path { path: name, via }
    }

    /// Why a lookup of `path` (no leading `/`) fails at a component that is
    /// no link this view catalogued: the group holding it is one whose
    /// lookup of that name reaches storage that did not read, or it is a link
    /// this crate cannot name. A write session's view catalogues no hard
    /// link of the groups the session models, so an uncatalogued component
    /// is passed, not taken as the end of the path.
    fn unread_on(&self, path: &str) -> Option<crate::io::IoError> {
        if self.unread.is_empty() && self.unnamed.is_empty() || path.is_empty() {
            return None;
        }
        let mut parent = "";
        for end in path.match_indices('/').map(|(i, _)| i).chain([path.len()]) {
            let prefix = &path[..end];
            if !self.links.contains_key(prefix) {
                let name = prefix[parent.len()..].trim_start_matches('/');
                if let Some((group, unread)) = self.unread.get_key_value(parent) {
                    if let Some(why) = unread.hides(name) {
                        return Some(unread_error(group, &why));
                    }
                }
                if let Some(why) = self.unnamed.get(parent).and_then(|u| u.names.get(name)) {
                    return Some(crate::io::IoError::Unsupported(format!(
                        "'{}' cannot be followed: {why}",
                        absolute_path(prefix)
                    )));
                }
            }
            parent = prefix;
        }
        None
    }

    /// Fails as `H5Ovisit` over this file fails: at the first group, by
    /// path, whose listing that tells each link's kind fails
    /// ([`Self::require_kinds`]).
    pub(crate) fn require_visit(&self) -> IoResult<()> {
        self.read_whole();
        fn parent(path: &str) -> &str {
            path.rsplit_once('/').map_or("", |(dir, _)| dir)
        }
        let groups = self.unread.keys().into_iter().chain(self.unnamed.keys());
        let untold = self
            .members
            .iter()
            .into_iter()
            .filter(|(_, links)| links.iter().any(|l| self.untold(l).is_some()))
            .map(|(group, _)| group);
        match groups
            .chain(self.link_info_errors.keys().into_iter().map(parent))
            .chain(untold)
            .min()
        {
            Some(group) => self.require_kinds(group),
            None => Ok(()),
        }
    }

    /// Fails as a listing of the group at `group_path` that tells each
    /// link's kind fails: where its listing fails ([`Self::require_listing`]),
    /// or at a hard link it lists whose kind cannot be told ([`Self::untold`]).
    pub(crate) fn require_kinds(&self, group_path: &str) -> IoResult<()> {
        let group_path = group_path.trim_start_matches('/');
        self.require_listing(group_path)?;
        match self
            .members(group_path)
            .iter()
            .find_map(|l| Some((l, self.untold(l)?)))
        {
            Some((link, why)) => Err(unread_error(
                group_path,
                &format!(
                    "the link '{}' it lists {why}",
                    link.path[group_path.len()..].trim_start_matches('/')
                ),
            )),
            None => Ok(()),
        }
    }

    /// Why the kind of `link`, a hard link its group lists, cannot be told:
    /// telling it looks the link up by name (`H5G__visit_cb`, H5Gint.c:1049
    /// at eeba6ab8) and loads the header it names (`H5O_obj_type`,
    /// H5Oint.c:1608 at eeba6ab8).
    fn untold(&self, link: &Listed) -> Option<String> {
        link.object?;
        if !self.links.contains_key(&link.path) {
            return Some("is not found by name".to_string());
        }
        self.read_member(&link.path);
        let why = self.unloaded.get(&link.path)?;
        Some(format!("names an object whose header does not load: {why}"))
    }

    /// Why the group at `group_path` (no leading `/`, after traversal)
    /// cannot be listed, as an error; `Ok` when its links read whole.
    pub(crate) fn require_listing(&self, group_path: &str) -> IoResult<()> {
        let group_path = group_path.trim_start_matches('/');
        self.read_group(group_path);
        if let Some(unread) = self.unread.get(group_path) {
            return Err(unread_error(group_path, unread.why()));
        }
        if let Some(unnamed) = self.unnamed.get(group_path) {
            return Err(crate::io::IoError::Unsupported(format!(
                "links of '{}' cannot be listed: {}",
                absolute_path(group_path),
                unnamed.why
            )));
        }
        // A listing builds the info of every link it passes
        // (`H5G__iterate_cb`, H5Gint.c:876).
        let in_group = |path: &str| path.rsplit_once('/').map_or("", |(dir, _)| dir) == group_path;
        match self
            .link_info_errors
            .iter()
            .into_iter()
            .find(|(path, _)| in_group(path))
        {
            Some((path, why)) => Err(link_info_error(path, why)),
            None => Ok(()),
        }
    }

    /// The rewrite one traversal step applies to `path`, and the prefix it
    /// matched: the longest prefix of `path` that is a group hard-link alias
    /// or a soft/external link, so a nested alias wins over a shorter one
    /// that also covers the path, and an alias wins over a link naming the
    /// same prefix.
    ///
    /// A prefix covers `path` only when it *is* `path` or ends at one of its
    /// `/` boundaries, so the candidates are `path` and its own ancestors —
    /// walking those from the longest down asks the catalogs by key instead
    /// of comparing every alias and every link against the path, which is
    /// what made each traversal cost a pass over the file's whole link table.
    fn longest_rewrite<'a>(&'a self, path: &str) -> Option<(&'a str, Rewrite<'a>)> {
        let mut end = path.len();
        loop {
            let candidate = &path[..end];
            if let Some((alias, first)) = self.group_aliases.get_key_value(candidate) {
                return Some((alias, Rewrite::Alias(first)));
            }
            match self.links.get_key_value(candidate) {
                Some((link, LinkClass::Soft { path })) => return Some((link, Rewrite::Soft(path))),
                Some((link, LinkClass::External { file, path })) => {
                    return Some((link, Rewrite::External { file, path }))
                }
                Some((link, LinkClass::UserDefined { link_type })) => {
                    return Some((link, Rewrite::UserDefined(*link_type)))
                }
                // A hard link rewrites nothing, and a shorter prefix of the
                // path may still rewrite it.
                _ => {}
            }
            end = candidate.rfind('/')?;
        }
    }

    /// The messages read from the superblock extension object header. All
    /// fields are `None` for a file without an extension.
    pub fn superblock_extension(&self) -> &SuperblockExtension {
        &self.ext
    }

    /// Bytes the file's on-disk free-space managers record as free —
    /// `H5Fget_freespace`, the number `h5stat -S` prints as "Amount of tracked
    /// free space".
    ///
    /// Zero for a file whose file-space info message names no manager, which
    /// includes every file written without `persist`. The strategy is not
    /// consulted: a manager's header and section-info blocks have one layout
    /// whichever strategy allocated the space they describe.
    pub fn tracked_free_space(&self) -> IoResult<u64> {
        let Some(info) = self.ext.file_space_info.clone() else {
            return Ok(0);
        };
        crate::io::free_space_io::tracked_free_space(&self.handle, &self.meta.ctx, &info)
    }

    /// Size in bytes of the userblock preceding the superblock: the offset the
    /// signature was found at, which is also the file's base address. Zero for
    /// a file without a userblock.
    pub fn userblock_size(&self) -> u64 {
        self.handle.base()
    }

    /// The superblock format version (0-3), decoded once at open time and
    /// immutable for the life of an open file — a live SWMR refresh rescans
    /// the file's contents but never its own format version.
    pub fn superblock_version(&self) -> u8 {
        self.superblock_version
    }

    /// Rewrite a path (no leading `/`) into the path of the object it reaches
    /// after link traversal. A path that leaves the file through an external
    /// link comes back unchanged — the callers that must report that case use
    /// [`Self::traverse`] directly.
    pub fn canonical_path(&self, name: &str) -> String {
        match self.traverse(name) {
            Traversal::Path { path, .. } => path,
            Traversal::External { .. } | Traversal::Refused(_) => crate::path::canonical(name),
        }
    }

    /// Where `name` leaves this file, or `None` when it resolves inside it.
    ///
    /// This is the one question every path-taking entry point asks before it
    /// looks anything up: a name that crosses an external link is not this
    /// file's to answer, and answering it from this file's catalog anyway is
    /// how such a name came back as a plain absence. A name whose lookup
    /// reaches a group's links that did not read is no file's to answer,
    /// and fails.
    pub(crate) fn external_edge(&self, name: &str) -> IoResult<Option<ExternalEdge>> {
        match self.traverse(name) {
            Traversal::Path { .. } => Ok(None),
            Traversal::External { link, file, path } => Ok(Some(ExternalEdge { link, file, path })),
            Traversal::Refused(e) => Err(e),
        }
    }

    /// Candidate filesystem paths for a file named from inside this one, in
    /// the order `H5F_prefix_open_file` tries them (H5Fint.c:826-1025):
    ///
    /// 1. an absolute name exactly as given (:854-887) — and if that misses,
    ///    every later step uses its last component instead, as the C does;
    /// 2. each `:`-separated component of `env_var`, joined with that name
    ///    (:889-937);
    /// 3. `prop_prefix`, the property-list prefix (:938-950);
    /// 4. the directory of the path this file was opened by — libhdf5's
    ///    `H5F_EXTPATH` (:952-969);
    /// 5. the bare relative name, against the process's working directory
    ///    (:971-977);
    /// 6. the directory of that path *resolved* — libhdf5's
    ///    `H5F_ACTUAL_NAME`, which differs from step 4 through a symlink
    ///    (:979-1004).
    ///
    /// Both kinds of cross-file name run this one order and differ only in
    /// the two parameters: an external link is `H5F_PREFIX_ELINK` with
    /// `HDF5_EXT_PREFIX` and `H5Pset_elink_prefix` (H5Lexternal.c:210-215),
    /// a virtual dataset's source is `H5F_PREFIX_VDS` with
    /// `HDF5_VDS_PREFIX` and `H5Pset_virtual_prefix` (H5Dvirtual.c:877-882).
    pub(crate) fn prefix_open_candidates(
        path: &Path,
        source_dir: &Path,
        env_var: &str,
        prop_prefix: Option<&Path>,
        file: &str,
    ) -> Vec<PathBuf> {
        let raw = Path::new(file);
        let mut candidates = Vec::new();
        if raw.is_absolute() {
            candidates.push(raw.to_path_buf());
        }
        // Every attempt after an absolute miss uses the bare file name.
        let base: &Path = if raw.is_absolute() {
            Path::new(raw.file_name().unwrap_or(raw.as_os_str()))
        } else {
            raw
        };
        // Read afresh on every search, as `H5F_prefix_open_file` calls
        // `getenv` each time (H5Fint.c:894-897), unlike `prefix_env`.
        if let Ok(prefixes) = std::env::var(env_var) {
            candidates.extend(
                prefixes
                    .split(':')
                    .filter(|p| !p.is_empty())
                    .map(|p| Path::new(p).join(base)),
            );
        }
        if let Some(prefix) = prop_prefix {
            candidates.push(prefix.join(base));
        }
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            candidates.push(dir.join(base));
        }
        candidates.push(base.to_path_buf());
        if !source_dir.as_os_str().is_empty() {
            candidates.push(source_dir.join(base));
        }
        candidates
    }

    /// Put an external-link prefix in force for this reader and every file
    /// it opens on another's behalf. Set once at open, before any name has
    /// been resolved, because an external link's answer is fixed the first
    /// time it is asked ([`external_resolved`](Self::external_resolved)).
    pub(crate) fn set_elink_prefix(&mut self, prefix: Option<String>) {
        self.elink_prefix = prefix;
    }

    /// [`prefix_open_candidates`](Self::prefix_open_candidates) for an
    /// external link. The property-list step is
    /// [`H5FileOptions::elink_prefix`](crate::H5FileOptions::elink_prefix)
    /// exactly as given: `H5L__extern_traverse` peeks
    /// `H5L_ACS_ELINK_PREFIX_NAME` and hands it straight to the search
    /// (H5Lexternal.c:210-215), so unlike a virtual dataset's prefix it goes
    /// through no `H5D__build_file_prefix` — no `${ORIGIN}` expansion, and
    /// `HDF5_EXT_PREFIX` does not shadow it.
    fn external_candidates(&self, file: &str) -> Vec<PathBuf> {
        let prop = self.elink_prefix.as_deref().map(Path::new);
        Self::prefix_open_candidates(&self.path, &self.source_dir, "HDF5_EXT_PREFIX", prop, file)
    }

    /// [`prefix_open_candidates`](Self::prefix_open_candidates) for a
    /// virtual dataset's source. The property-list step is whatever
    /// `H5D__build_file_prefix` puts in `dset->shared->vds_prefix`
    /// (H5Dint.c:1076-1119): `HDF5_VDS_PREFIX` if the environment names one,
    /// otherwise [`DatasetAccess::virtual_prefix`], either way with
    /// `${ORIGIN}` expanded.
    pub(crate) fn vds_candidates(
        path: &Path,
        source_dir: &Path,
        access: &DatasetAccess,
        file: &str,
    ) -> Vec<PathBuf> {
        let prop = resolve_vdsfile_prefix(access.virtual_prefix_value(), source_dir);
        Self::prefix_open_candidates(path, source_dir, "HDF5_VDS_PREFIX", prop.as_deref(), file)
    }

    /// The path one external link's stored file name resolves to.
    pub(crate) fn external_target_path(&self, link: &str, file: &str) -> IoResult<PathBuf> {
        // The search runs once per link value; after that the answer is what
        // this reader resolved it to, whatever the filesystem does next. Two
        // reads racing to the first search both run it and file one answer.
        if let Some(resolved) = lock_cache(&self.external_resolved).get(file) {
            return Ok(resolved.clone());
        }
        let candidates = self.external_candidates(file);
        let resolved = candidates
            .iter()
            .find(|p| p.is_file())
            .cloned()
            .ok_or_else(|| crate::io::IoError::ExternalFileNotFound {
                link: link.to_string(),
                file: file.to_string(),
                searched: candidates.iter().map(|p| p.display().to_string()).collect(),
            })?;
        Ok(lock_cache(&self.external_resolved)
            .entry(file.to_string())
            .or_insert(resolved)
            .clone())
    }

    /// Open `resolved`, or hand back the handle a previous crossing to the
    /// same file already opened.
    ///
    /// The single owner of every file this reader opens on another file's
    /// behalf, so a file named by any number of external links, external
    /// references and virtual-dataset sources, under any names, is opened
    /// once and read through one handle. What resolved the name to this path is the
    /// caller's business, and differs by kind: an external link and a
    /// virtual source each run `H5F_prefix_open_file`'s search order under
    /// their own prefix, a reference has no search order at all.
    ///
    /// This is the crossing that holds the file for this reader's life
    /// ([`CrossFiles::held`]); a virtual source is held by its open instead
    /// ([`vds_source_file`](Self::vds_source_file)).
    fn cross_file(&self, resolved: &Path) -> IoResult<&Hdf5Reader> {
        self.external.held(self, resolved, self.cross_file_opener())
    }

    /// [`cross_file`](Self::cross_file) as a handle of its own, `None` when
    /// `resolved` is this file.
    pub(crate) fn cross_file_shared(
        &self,
        resolved: &Path,
    ) -> IoResult<Option<std::sync::Arc<Hdf5Reader>>> {
        self.external
            .held_shared(self, resolved, self.cross_file_opener())
    }

    pub(crate) fn file_id(&self) -> std::io::Result<crate::io::file_handle::FileId> {
        self.handle.id(&self.path)
    }

    /// How a file this reader crosses into is opened: under the opener's
    /// access properties, as libhdf5 opens a link target with the parent
    /// file's fapl.
    fn cross_file_opener(&self) -> impl FnOnce(&Path) -> IoResult<Hdf5Reader> {
        let locking = self.locking;
        let intent = self.intent;
        let attempts = self.handle.metadata_read_attempts();
        let elink_prefix = self.elink_prefix.clone();
        let peers = std::sync::Arc::clone(&self.peers);
        move |path| {
            let mut reader = Hdf5Reader::open_with_intent(path, locking, intent, attempts)?;
            reader.elink_prefix = elink_prefix;
            reader.peers = peers;
            Ok(reader)
        }
    }

    /// This reader as a handle its peers can find it by.
    pub(crate) fn into_shared(self) -> std::sync::Arc<Self> {
        let file = std::sync::Arc::new(self);
        if let Ok(id) = file.handle.id(&file.path) {
            let mut peers = lock_cache(&file.peers.0);
            peers.retain(|_, peer| peer.strong_count() > 0);
            peers.insert(id, std::sync::Arc::downgrade(&file));
        }
        file
    }

    /// The reader of this open's that has `path` open, if one does.
    fn peer(&self, path: &Path) -> Option<std::sync::Arc<Self>> {
        let id = crate::io::file_handle::FileId::of_path(path).ok()?;
        lock_cache(&self.peers.0).get(&id)?.upgrade()
    }

    /// Open the file a virtual mapping's source name points at, or hand back
    /// the handle a previous mapping to the same file already opened.
    ///
    /// A virtual dataset's source is not opened by any path of its own:
    /// `H5D__virtual_open_source_dset` hands the name to
    /// `H5F_prefix_open_file` (H5Dvirtual.c:877-882) against the *primary*
    /// file's external file cache and with `source_fapl`, a copy of the
    /// primary file's own file-access property list
    /// (H5Dvirtual.c:2193-2194), which carries its `use_file_locking`
    /// verbatim (H5Fint.c:389). That is the same cache and the same call
    /// external links reach, keyed by the name the open used
    /// (H5Fefc.c:245), and it is released back to it with `H5F_efc_close`
    /// (H5Dvirtual.c:925-927). So a source file is one of this reader's
    /// [`CrossFiles`] like any other target: one handle per file, under this
    /// file's locking policy — measured against
    /// libhdf5 1.14.6, reading a cross-file VDS leaves the source flock'd
    /// under the default `HDF5_USE_FILE_LOCKING` and unlocked under
    /// `HDF5_USE_FILE_LOCKING=FALSE`.
    ///
    /// What it is *not* is a target this reader holds for its own life:
    /// `open` holds it, and it closes when the last open holding it does
    /// ([`CrossFiles::shared`]).
    ///
    /// `None` where the file cannot be opened at all: `H5F_prefix_open_file`
    /// is asked to *try*, and a null source file is "no data there yet",
    /// not a failure.
    ///
    /// A name that reaches this file under any name is this reader, as `.`
    /// is: `H5F_open` hands back the `H5F_shared_t` already open for it
    /// (`H5F__sfile_search`), so the source sees what this file sees. For the
    /// same reason one that reaches `origin`'s file is `origin`.
    fn vds_source_file<'a>(
        &'a self,
        origin: &'a Self,
        open: &DatasetOpen,
        file_name: &str,
    ) -> Option<SourceFile<'a>> {
        if file_name == "." {
            return Some(SourceFile::Here(self));
        }
        let held = lock_cache(&open.sources).get(file_name).cloned();
        let resolved = match held {
            Some(resolved) => resolved,
            None => {
                let path =
                    Self::vds_candidates(&self.path, &self.source_dir, &open.access, file_name)
                        .into_iter()
                        .find(|p| p.is_file())?;
                let resolved = if self.handle.is_open_at(&self.path, &path) {
                    VdsSource::ThisFile
                } else {
                    VdsSource::Other(path.into(), None)
                };
                lock_cache(&open.sources)
                    .entry(file_name.to_string())
                    .or_insert(resolved)
                    .clone()
            }
        };
        match resolved {
            VdsSource::ThisFile => Some(SourceFile::Here(self)),
            VdsSource::Other(path, _)
                if !std::ptr::eq(self, origin) && origin.handle.is_open_at(&origin.path, &path) =>
            {
                Some(SourceFile::Here(origin))
            }
            VdsSource::Other(_, Some(file)) => Some(SourceFile::Held(file)),
            VdsSource::Other(path, None) => {
                let file = match origin.peer(&path) {
                    Some(file) => file,
                    None => origin
                        .external
                        .shared(&path, origin.cross_file_opener())
                        .ok()?,
                };
                if let Some(VdsSource::Other(_, held @ None)) =
                    lock_cache(&open.sources).get_mut(file_name)
                {
                    *held = Some(file.clone());
                }
                Some(SourceFile::Held(file))
            }
        }
    }

    /// Record, for a read in a write session's view, the committed datatypes
    /// `decoded` have their types in.
    fn note_decoded<'a>(&self, decoded: impl IntoIterator<Item = &'a AttributeEntry>) {
        if let Some(run) = &self.run {
            lock_cache(run)
                .loaded_headers
                .extend(decoded.into_iter().filter_map(AttributeEntry::named_type));
        }
    }

    /// `attrs`' names, in the order [`ObjectAttributes::ordered_names`]
    /// gives; listing decodes every one of them.
    fn attr_names_in(&self, attrs: &ObjectAttributes, owner: &str) -> IoResult<Vec<String>> {
        let names = attrs.ordered_names(owner)?;
        self.note_decoded(&attrs.entries);
        Ok(names)
    }

    /// Takes what the read under way found out.
    pub(crate) fn take_run(&self) -> LiveRun {
        self.run
            .as_ref()
            .map(|r| std::mem::take(&mut *lock_cache(r)))
            .unwrap_or_default()
    }

    /// Has `open` hold `extent`, which a read in a write session's view
    /// leaves to the session.
    fn hold_extent(
        &self,
        open: &DatasetOpenToken,
        extent: &std::sync::Arc<OpenExtent>,
        how: ExtentHold,
    ) {
        match &self.run {
            Some(run) => lock_cache(run)
                .holds
                .push((open.clone(), extent.clone(), how)),
            None => open.hold_extent(extent.clone(), how),
        }
    }

    /// The reader that owns `name`, the path of `name` inside it, and the last
    /// external link crossed to get there.
    ///
    /// This is the single owner of cross-file resolution: it follows external
    /// links until the remaining path resolves inside the reader it returns,
    /// so callers do exactly one delegation and never have to re-check.
    fn external_owner(
        &self,
        name: &str,
        hops: usize,
    ) -> IoResult<(&Self, String, Option<ExternalEdge>)> {
        self.external_owner_from(self, name, hops)
    }

    /// [`external_owner`](Self::external_owner) of `name` as `from` resolves
    /// it, with every file crossed into opened through this reader's store.
    fn external_owner_from<'a>(
        &'a self,
        from: &'a Self,
        name: &str,
        mut hops: usize,
    ) -> IoResult<(&'a Self, String, Option<ExternalEdge>)> {
        let mut at = from;
        let mut name = name.to_string();
        let mut last = None;
        while let Some(edge) = at.external_edge(&name)? {
            check_external_hops(&name, hops)?;
            hops -= 1;
            at = self.cross_file(&at.external_target_path(&edge.link, &edge.file)?)?;
            name = edge.path.clone();
            last = Some(edge);
        }
        Ok((at, crate::path::canonical(&name), last))
    }

    /// The reader whose catalog holds the dataset `name` reaches through
    /// group hard links, soft links and external links, and its place there.
    pub(crate) fn locate(&self, name: &str) -> IoResult<Located<'_>> {
        let (owner, path) = match self.traverse(name) {
            Traversal::Path { path, .. } => (self, path),
            Traversal::External { .. } => {
                let (owner, local, _) = self.external_owner(name, MAX_EXTERNAL_HOPS)?;
                (owner, owner.canonical_path(&local))
            }
            Traversal::Refused(e) => return Err(e),
        };
        owner
            .datasets
            .position(&path)
            .map(|pos| Located {
                root: self,
                owner,
                pos,
            })
            .ok_or_else(|| crate::io::IoError::NotFound(name.to_string()))
    }

    /// Return metadata for a dataset by name. Like `H5Dopen`, the name may
    /// pass through group hard links, soft links and external links.
    pub fn dataset_info(&self, name: &str) -> IoResult<&DatasetReadInfo> {
        Ok(self.locate(name)?.info())
    }

    /// Open `name` as a dataset the way `H5Dopen2` does, reporting *why* it
    /// cannot be opened instead of collapsing every cause into absence: a
    /// soft link whose target does not exist is a dangling link, and a path
    /// through an external link is resolved in the file that link names.
    ///
    /// This is the gate every typed dataset access goes through. `access` is
    /// the dapl the open names; its properties are put in force for the
    /// dataset first, so the extent this returns is the one they resolve it
    /// to.
    ///
    /// Returns the token that holds the open alive alongside the extent: the
    /// caller must keep it for as long as its handle lives, because the
    /// properties this open put in force stay in force exactly that long
    /// ([`apply_dataset_access`](Self::apply_dataset_access)).
    pub fn open_dataset_with(
        &self,
        name: &str,
        access: &DatasetAccess,
    ) -> IoResult<(Option<DatasetOpenToken>, &DatasetReadInfo)> {
        if self.external_edge(name)?.is_some() {
            let (owner, path, edge) = self.external_owner(name, MAX_EXTERNAL_HOPS)?;
            let open = owner.apply_dataset_access(&path, access)?;
            return match owner.open_dataset_local(&path) {
                // The name is absent in the target file, which makes the link
                // that pointed there dangling — not the caller's path absent.
                Err(crate::io::IoError::NotFound(_)) => {
                    Err(edge.map_or(crate::io::IoError::NotFound(path), |e| e.dangling()))
                }
                other => other.map(|info| (open, info)),
            };
        }
        let open = self.apply_dataset_access(name, access)?;
        self.open_dataset_local(name).map(|info| (open, info))
    }

    /// [`open_dataset_with`](Self::open_dataset_with) restricted to this file.
    fn open_dataset_local(&self, name: &str) -> IoResult<&DatasetReadInfo> {
        let Traversal::Path { path, via } = self.traverse(name) else {
            // Every caller asked `external_edge` of this reader and this
            // name first, which answers both other outcomes.
            return Err(crate::io::IoError::NotFound(name.to_string()));
        };
        if let Some(info) = self.datasets.get(&path) {
            check_open(info)?;
            return Ok(info);
        }
        if let Some(why) = self.unreadable.get(&path) {
            return Err(crate::io::IoError::Unsupported(format!(
                "'{name}' is a dataset this crate cannot read: {why}"
            )));
        }
        if let Some(why) = self.unloaded.get(&path) {
            return Err(crate::io::IoError::Unsupported(format!(
                "'{name}' cannot be opened: {why}"
            )));
        }
        if let Some(SoftLinkRef { link, target }) = via {
            return Err(crate::io::IoError::DanglingLink { link, target });
        }
        Err(crate::io::IoError::NotFound(name.to_string()))
    }

    /// Resolve one entry of an attribute list.
    ///
    /// The cases an attribute list can answer are kept apart here rather than
    /// at each call site: decoded, present but undecodable, absent, and a
    /// lookup stopped by a member that did not decode before it got there. A
    /// caller that collapsed the last case into the one before would report
    /// an attribute the file may contain as one it does not.
    fn resolve_attr<'a>(
        &self,
        attrs: &'a ObjectAttributes,
        owner: &str,
        name: &str,
    ) -> IoResult<&'a AttributeMessage> {
        crate::path::require_name(name)?;
        let (found, decoded) = attrs.lookup(name);
        self.note_decoded(decoded);
        match found {
            Ok(Some(entry)) => entry.decoded().map_err(|reason| {
                crate::io::IoError::Unsupported(format!(
                    "attribute '{name}' on '{owner}' cannot be decoded: {reason}"
                ))
            }),
            Ok(None) => Err(crate::io::IoError::NotFound(format!("{owner}:{name}"))),
            Err(reason) => Err(incomplete_error(owner, reason)),
        }
    }

    /// Why the attribute `name` in `attrs` cannot be read, or `None` when it
    /// can be — or is not there at all, which the accessors above report as
    /// `NotFound`.
    fn attr_reason<'a>(&self, attrs: &'a ObjectAttributes, name: &str) -> Option<&'a str> {
        let (found, decoded) = attrs.lookup(name);
        self.note_decoded(decoded);
        match found {
            Ok(entry) => entry?.unreadable_reason(),
            Err(reason) => Some(reason),
        }
    }

    /// Why a dataset's attribute cannot be read, or `None` when it can be.
    pub fn dataset_attr_unreadable_reason(&self, ds_name: &str, attr_name: &str) -> Option<&str> {
        let found = self.locate(ds_name).ok()?;
        found.owner.attr_reason(&found.info().attributes, attr_name)
    }

    /// Why a root-level attribute cannot be read, or `None` when it can be.
    pub fn root_attr_unreadable_reason(&self, name: &str) -> Option<&str> {
        self.attr_reason(&self.root_attributes, name)
    }

    /// Why a non-root group's attribute cannot be read, or `None` when it can
    /// be.
    pub fn group_attr_unreadable_reason(&self, group_path: &str, name: &str) -> Option<&str> {
        self.attr_reason(self.group_attrs(&self.canonical_path(group_path))?, name)
    }

    /// Why a dataset's attributes cannot be listed at all, or `None` when the
    /// set is whole. Object scope, unlike
    /// [`Self::dataset_attr_unreadable_reason`]: the failure belongs to no
    /// single name.
    pub fn dataset_attrs_unreadable_reason(&self, ds_name: &str) -> Option<&str> {
        self.dataset_info(ds_name)
            .ok()?
            .attributes
            .unreadable_reason()
    }

    /// A dataset's own compact-vs-dense attribute storage.
    pub fn dataset_attr_storage(&self, ds_name: &str) -> IoResult<AttributeStorage> {
        Ok(self.dataset_info(ds_name)?.attributes.storage())
    }

    /// A dataset's own object-header attribute count.
    pub fn dataset_header_attr_count(&self, ds_name: &str) -> IoResult<u64> {
        self.dataset_info(ds_name)?.attributes.header_count(ds_name)
    }

    /// Why the root group's attributes cannot be listed at all, or `None` when
    /// the set is whole.
    pub fn root_attrs_unreadable_reason(&self) -> Option<&str> {
        self.root_attributes.unreadable_reason()
    }

    /// Why a non-root group's attributes cannot be listed at all, or `None`
    /// when the set is whole.
    pub fn group_attrs_unreadable_reason(&self, group_path: &str) -> Option<&str> {
        self.group_attrs(&self.canonical_path(group_path))?
            .unreadable_reason()
    }

    /// Return the attribute names of a dataset.
    ///
    /// Includes attributes this crate cannot decode: the object header carries
    /// them, so the listing does too. [`Self::dataset_attr`] says why one of
    /// those cannot be read. An object whose attribute set could not be read
    /// whole has no listing to give and returns the reason instead — see
    /// [`Self::dataset_attrs_unreadable_reason`].
    pub fn dataset_attr_names(&self, name: &str) -> IoResult<Vec<String>> {
        let found = self.locate(name)?;
        found.owner.attr_names_in(&found.info().attributes, name)
    }

    /// Return a specific attribute by dataset name and attribute name.
    pub fn dataset_attr(&self, ds_name: &str, attr_name: &str) -> IoResult<FileAttr<'_>> {
        let found = self.locate(ds_name)?;
        let attrs = &found.info().attributes;
        Ok(self.attr_in_file(
            found.owner,
            found.owner.resolve_attr(attrs, ds_name, attr_name)?,
        ))
    }

    /// Return the names of root-level (file) attributes, undecodable ones
    /// included — see [`Self::dataset_attr_names`].
    pub fn root_attr_names(&self) -> IoResult<Vec<String>> {
        self.attr_names_in(&self.root_attributes, "/")
    }

    /// Return a root-level attribute by name.
    pub fn root_attr(&self, name: &str) -> IoResult<FileAttr<'_>> {
        Ok(self.attr_in_file(self, self.resolve_attr(&self.root_attributes, "/", name)?))
    }

    /// The root group's own attribute creation-order policy.
    pub fn root_attr_creation_order(&self) -> CreationOrder {
        self.root_attributes.creation_order()
    }

    /// The root group's own compact-vs-dense attribute storage.
    pub fn root_attr_storage(&self) -> AttributeStorage {
        self.root_attributes.storage()
    }

    /// The root group's own object-header attribute count.
    pub fn root_header_attr_count(&self) -> IoResult<u64> {
        self.root_attributes.header_count("/")
    }

    /// The root group's own link creation-order policy.
    pub fn root_link_creation_order(&self) -> CreationOrder {
        self.root_link_storage.1
    }

    /// The root group's own link storage kind: symbol-table (legacy),
    /// compact link messages, or dense (fractal heap plus name index).
    pub fn root_link_storage(&self) -> LinkStorage {
        self.root_link_storage.0
    }

    /// Return the attribute names of a non-root group (path without a
    /// leading `/`, e.g. `"detector"` or `"entry/instrument"`; may pass
    /// through group hard links). Undecodable attributes included — see
    /// [`Self::dataset_attr_names`].
    pub fn group_attr_names(&self, group_path: &str) -> IoResult<Vec<String>> {
        if self.external_edge(group_path)?.is_some() {
            let (owner, local, _) = self.external_owner(group_path, MAX_EXTERNAL_HOPS)?;
            return owner.group_attr_names_local(&local);
        }
        self.group_attr_names_local(group_path)
    }

    /// The root group's attributes are not in the per-group map, and a path
    /// reaches them however it walks there, through a hard link to the root
    /// included.
    fn group_attr_names_local(&self, group_path: &str) -> IoResult<Vec<String>> {
        let path = self.canonical_path(group_path);
        if path.is_empty() {
            return self.root_attr_names();
        }
        let Some(attrs) = self.group_attrs(&path) else {
            return Ok(Vec::new());
        };
        self.attr_names_in(attrs, group_path)
    }

    /// A non-root group's own attribute creation-order policy. `Untracked`
    /// for a path the walk never reached, the same silent default
    /// [`group_attr_names_local`](Self::group_attr_names_local) gives an
    /// unknown group's attribute listing.
    pub fn group_attr_creation_order(&self, group_path: &str) -> CreationOrder {
        self.group_attrs(&self.canonical_path(group_path))
            .map(ObjectAttributes::creation_order)
            .unwrap_or_default()
    }

    /// A non-root group's own compact-vs-dense attribute storage. `Compact`
    /// — the same silent default as an empty attribute set — for a path the
    /// walk never reached.
    pub fn group_attr_storage(&self, group_path: &str) -> AttributeStorage {
        self.group_attrs(&self.canonical_path(group_path))
            .map(ObjectAttributes::storage)
            .unwrap_or_default()
    }

    /// A non-root group's own object-header attribute count. `0` for a path
    /// the walk never reached, the same silent default
    /// [`group_attr_names_local`](Self::group_attr_names_local) gives an
    /// unknown group's attribute listing.
    pub fn group_header_attr_count(&self, group_path: &str) -> IoResult<u64> {
        let Some(attrs) = self.group_attrs(&self.canonical_path(group_path)) else {
            return Ok(0);
        };
        attrs.header_count(group_path)
    }

    /// A non-root group's own link creation-order policy. `Untracked` for a
    /// path the walk never reached, the same silent default
    /// [`group_attr_creation_order`](Self::group_attr_creation_order) gives.
    pub fn group_link_creation_order(&self, group_path: &str) -> CreationOrder {
        self.link_storage_at(&self.canonical_path(group_path))
            .map_or(CreationOrder::Untracked, |(_, order)| *order)
    }

    /// A non-root group's own link storage kind. `Compact` — the same
    /// silent default as an empty link set — for a path the walk never
    /// reached.
    pub fn group_link_storage(&self, group_path: &str) -> LinkStorage {
        self.link_storage_at(&self.canonical_path(group_path))
            .map_or(LinkStorage::Compact, |(storage, _)| *storage)
    }

    /// Return a group's attribute by name; a path that reaches the root
    /// group gives the root's.
    pub fn group_attr(&self, group_path: &str, name: &str) -> IoResult<FileAttr<'_>> {
        if self.external_edge(group_path)?.is_some() {
            let (owner, local, _) = self.external_owner(group_path, MAX_EXTERNAL_HOPS)?;
            return Ok(self.attr_in_file(owner, owner.group_attr_local(&local, name)?));
        }
        Ok(self.attr_in_file(self, self.group_attr_local(group_path, name)?))
    }

    fn group_attr_local(&self, group_path: &str, name: &str) -> IoResult<&AttributeMessage> {
        let path = self.canonical_path(group_path);
        if path.is_empty() {
            return self.resolve_attr(&self.root_attributes, "/", name);
        }
        match self.group_attrs(&path) {
            Some(attrs) => self.resolve_attr(attrs, group_path, name),
            // No entry at all: the walk found nothing to record on this group.
            None => Err(crate::io::IoError::NotFound(format!("{group_path}:{name}"))),
        }
    }

    /// Report whether a group exists at `group_path` (no leading `/`;
    /// may pass through group hard links). The empty string denotes the
    /// root group, which always exists.
    pub fn has_group(&self, group_path: &str) -> IoResult<bool> {
        self.prepare(&crate::path::canonical(group_path));
        if group_path.is_empty() || self.holds_group(group_path) {
            return Ok(true);
        }
        // A lookup that reaches links that did not read, or a link it cannot
        // follow, fails rather than answering absent.
        self.external_edge(group_path)?;
        let canon = self.canonical_path(group_path);
        Ok(canon.is_empty() || self.holds_group(&canon))
    }

    /// Read and decode the global-heap collection at `addr`, applying the
    /// validation of libhdf5's `H5HG__cache_heap_deserialize`: the `GCOL`
    /// signature must be present and the declared size at least
    /// `H5HG_MINSIZE` (4096 bytes). There is no upper size cap — libhdf5
    /// has none, and this crate's writers put a whole write call's strings
    /// into one collection, which a cap would turn into silent data loss.
    fn read_heap_collection(&self, addr: u64) -> IoResult<GlobalHeapCollection> {
        Ok(read_heap_collection_from(&self.handle, &self.meta.ctx, addr)?.0)
    }

    /// `message`, read from an object of `owner`'s file, which this reader
    /// reached.
    pub(crate) fn attr_in_file<'r>(
        &'r self,
        owner: &'r Self,
        message: &'r AttributeMessage,
    ) -> FileAttr<'r> {
        FileAttr {
            root: self,
            owner,
            message,
        }
    }

    /// `message`, read from the object `object` names, paired with the
    /// reader of the file an external link along that path lands in.
    pub(crate) fn attr_on<'r>(
        &'r self,
        object: &str,
        message: &'r AttributeMessage,
    ) -> IoResult<FileAttr<'r>> {
        let (owner, _, _) = self.external_owner(object, MAX_EXTERNAL_HOPS)?;
        Ok(self.attr_in_file(owner, message))
    }

    fn attr_string_value(&self, attr: &AttributeMessage) -> IoResult<String> {
        use crate::format::messages::datatype::DatatypeMessage;
        if !matches!(attr.datatype, DatatypeMessage::VarLenString { .. }) {
            return fixed_string_attr_value(attr);
        }
        // Variable-length string: the attribute value is a global-heap
        // reference (sequence length + collection address + object index).
        if attr.data.len() < vlen_reference_size(&self.meta.ctx) {
            return Ok(String::new());
        }
        let (_seq, coll_addr, obj_index) = decode_vlen_reference(&attr.data, &self.meta.ctx)?;
        if coll_addr == UNDEF_ADDR || coll_addr == 0 {
            return Ok(String::new());
        }
        let coll = self.read_heap_collection(coll_addr)?;
        let idx = u16::try_from(obj_index).map_err(|_| {
            crate::io::IoError::InvalidState(format!(
                "global heap object index {obj_index} does not fit the 16-bit on-disk field"
            ))
        })?;
        let obj = coll.get_object(idx).ok_or_else(|| {
            crate::io::IoError::InvalidState(format!(
                "global heap object {idx} not found in the collection at address {coll_addr:#x}"
            ))
        })?;
        Ok(String::from_utf8_lossy(obj).to_string())
    }

    /// What `H5G_get_name_by_addr` answers for the object whose header is at
    /// `addr`: the root by name, anything else by the search, which fails
    /// for what it would reach only past where it stops.
    fn target_path(&self, addr: u64) -> crate::format::reference::TargetPath {
        use crate::format::reference::TargetPath;
        let disk = match &self.source {
            Source::Disk(disk) => disk,
            Source::Session(session) => {
                let Some(session) = &session.names else {
                    if let Some(run) = &self.run {
                        lock_cache(run).named = true;
                    }
                    return TargetPath::Unnamed;
                };
                let (answer, loaded) = match (session.names.get(&addr), &session.stop) {
                    (Some((path, before)), _) => (searched_name(path), *before),
                    (None, Some(why)) => {
                        (TargetPath::SearchFailed(why.clone()), session.loads.len())
                    }
                    (None, None) => (TargetPath::Unnamed, session.loads.len()),
                };
                if let Some(run) = &self.run {
                    let mut run = lock_cache(run);
                    if let Some(more) = session.loads.get(run.searched.len()..loaded) {
                        run.searched.extend_from_slice(more);
                    }
                }
                return answer;
            }
        };
        // The path the walk of the whole file holds each object by, or
        // `None` when no path of UTF-8 names reaches it (a reference into a
        // file region the walk never traversed, or a stale one).
        let NameSearch { paths, search } = self.names(disk);
        match (paths.get(&addr).map(String::as_str), &search.stop) {
            (Some("/"), _) => TargetPath::Named("/".to_string()),
            (_, Some(stop)) if !stop.reached.contains(&addr) => {
                TargetPath::SearchFailed(stop.why.clone())
            }
            (path, _) => match (search.not_utf8.get(&addr), path) {
                (Some(first), _) => searched_name(first),
                (None, Some(path)) => TargetPath::Named(path.to_string()),
                (None, None) => TargetPath::Unnamed,
            },
        }
    }

    /// Gives a write session's view the names the session's search gives.
    pub(crate) fn set_session_names(&mut self, names: SessionNames) {
        if let Source::Session(session) = &mut self.source {
            session.names = Some(names);
        }
    }

    /// What `H5G_get_name_by_addr`'s search meets at the object whose header
    /// is at `addr` once it has compared that address and loads the header
    /// (H5Gint.c:1067-1072 at eeba6ab8): why the header does not load, or,
    /// for a group, its hard links as the search visits them.
    pub(crate) fn search_visit(&self, addr: u64) -> Result<Option<GroupVisit>, String> {
        let (header, format) = Self::read_object_header_full(&self.handle, &self.meta, addr)
            .map_err(|e| e.to_string())?;
        if !matches!(
            Self::classify_object(&self.handle, &header, format, &self.meta, "", addr),
            ObjectKind::Group
        ) {
            return Ok(None);
        }
        let mut walk = CatalogWalk {
            handle: &self.handle,
            meta: &self.meta,
            catalog: Catalog::default(),
            visited: Default::default(),
            mode: WalkMode::Shallow,
        };
        walk.group(&header, b"", 0);
        let catalog = walk.finish();
        let mut links: Vec<(usize, Vec<u8>, u64)> = catalog
            .reached
            .into_iter()
            .map(|(addr, reached)| (reached.order, reached.first().to_vec(), addr))
            .collect();
        links.sort_unstable_by_key(|&(order, ..)| order);
        Ok(Some(GroupVisit {
            links: links
                .into_iter()
                .map(|(_, name, addr)| (name, addr))
                .collect(),
            stop: catalog.stop,
        }))
    }

    /// How the object header of `path` stores each message it does not hold
    /// privately, as `(message type, storage)` in header order.
    ///
    /// The observable is the message's flags byte, so this reads the raw
    /// header chain: every other read path resolves shared pointers into
    /// bodies and clears the flag on the way through, which is exactly the
    /// evidence wanted here.
    pub fn object_message_storage(&self, path: &str) -> IoResult<Vec<(u16, MessageStorage)>> {
        let addr = self.object_header_address(path)?;
        crate::io::object_header_io::read_header_message_storage(&self.handle, &self.meta, addr)
    }

    /// The flags byte of every message the object header of `path` holds, as
    /// `(message type, flags)` in header order, null and continuation
    /// messages left out.
    ///
    /// The byte `h5debug` renders as `<C>`, `<DS>`, `<S>` and the rest
    /// (`H5O__debug_real`, H5Odbg.c:409-455). It says which messages the
    /// library may cache as never-changing and which it refuses to share, and
    /// nothing else in the file records either.
    pub fn object_message_flags(&self, path: &str) -> IoResult<Vec<(u16, u8)>> {
        let addr = self.object_header_address(path)?;
        crate::io::object_header_io::read_header_message_flags(&self.handle, &self.meta, addr)
    }

    /// The class and version of every datatype message the object at `path`
    /// carries, outermost first; see
    /// [`DatatypeMessage::decode_versions`](crate::format::messages::datatype::DatatypeMessage::decode_versions).
    pub fn object_datatype_versions(
        &self,
        path: &str,
    ) -> IoResult<Vec<crate::format::messages::datatype::DatatypeNodeVersion>> {
        let addr = self.object_header_address(path)?;
        crate::io::object_header_io::read_header_datatype_versions(&self.handle, &self.meta, addr)
    }

    /// Whether the object at `path` records its times —
    /// `H5Pget_obj_track_times` on the property list it was created with, read
    /// back from the header that answers it.
    pub fn object_records_times(&self, path: &str) -> IoResult<bool> {
        let addr = self.object_header_address(path)?;
        crate::io::object_header_io::read_header_tracks_times(&self.handle, &self.meta, addr)
    }

    /// The object header address `path` names.
    ///
    /// A dataset or committed type by any of its paths; a group by its
    /// canonical path, the one `object_paths` keeps for it.
    fn object_header_address(&self, path: &str) -> IoResult<u64> {
        crate::path::require_name(path)?;
        if self.external_edge(path)?.is_some() {
            return Err(crate::io::IoError::NotFound(format!(
                "{path} is in another file; its header is not this file's to read"
            )));
        }
        if let Ok(info) = self.dataset_info(path) {
            return Ok(info.object_header_address);
        }
        let canonical = self.canonical_path(path);
        if let Some(info) = self.datatypes.get(&canonical) {
            return Ok(info.addr);
        }
        self.named_header(&canonical)
            .ok_or_else(|| crate::io::IoError::NotFound(path.to_string()))
    }

    /// Read a reference dataset's elements, resolved to the objects they name.
    pub fn read_references(&self, name: &str) -> IoResult<Vec<Reference>> {
        let found = self.locate(name)?;
        found.read_references(&found.read_view()?)
    }

    /// The single owner of reference decoding for both carriers of reference
    /// elements — dataset payloads and attribute values.
    fn decode_references(
        &self,
        root: &Self,
        datatype: &DatatypeMessage,
        bytes: &[u8],
    ) -> IoResult<Vec<Reference>> {
        let DatatypeMessage::Reference { size, kind } = datatype else {
            return Err(crate::io::IoError::InvalidState(format!(
                "datatype {datatype} is not a reference"
            )));
        };
        let (size, kind) = (*size as usize, *kind);
        if size == 0 {
            // A corrupt file can declare it; `chunks_exact(0)` panics.
            return Err(crate::io::IoError::InvalidState(
                "reference datatype has zero width".into(),
            ));
        }
        let encoding = kind.encoding();

        // References written by one call share one heap collection, so read
        // each collection once rather than per element.
        let mut heaps = std::collections::HashMap::new();
        try_collected(
            bytes.len() / size,
            bytes
                .chunks_exact(size)
                .map(|elem| self.decode_reference_element(root, elem, encoding, &mut heaps)),
        )
    }

    /// One reference element, resolved against the file.
    ///
    /// `heaps` caches the global-heap collections region references point
    /// into, keyed by collection address.
    fn decode_reference_element(
        &self,
        root: &Self,
        elem: &[u8],
        encoding: ReferenceEncoding,
        heaps: &mut std::collections::HashMap<u64, GlobalHeapCollection>,
    ) -> IoResult<Reference> {
        match encoding {
            ReferenceEncoding::Old(OldReferenceKind::Object) => {
                match decode_object_element(elem, &self.meta.ctx)? {
                    None => Ok(Reference::Null),
                    Some(address) => Ok(self.resolve_reference(
                        root,
                        DecodedReference {
                            address,
                            file: None,
                            target: ReferenceTarget::Object,
                        },
                    )),
                }
            }
            ReferenceEncoding::Old(OldReferenceKind::DatasetRegion) => {
                let Some((coll_addr, obj_index)) = decode_region_element(elem, &self.meta.ctx)?
                else {
                    return Ok(Reference::Null);
                };
                let obj = self.heap_object(coll_addr, obj_index, heaps)?;
                let (address, selection) = decode_region_heap_object(obj, &self.meta.ctx)?;
                Ok(self.resolve_reference(
                    root,
                    DecodedReference {
                        address,
                        file: None,
                        target: ReferenceTarget::Region(selection),
                    },
                ))
            }
            ReferenceEncoding::Revised => {
                let (kind, external, body) = match decode_revised_element(elem, &self.meta.ctx)? {
                    RevisedElement::Null => return Ok(Reference::Null),
                    RevisedElement::Inline { kind, body } => (kind, false, copied(body)?),
                    RevisedElement::Heap {
                        kind,
                        external,
                        collection,
                        index,
                    } => (
                        kind,
                        external,
                        copied(self.heap_object(collection, index, heaps)?)?,
                    ),
                };
                match decode_revised_body(kind, external, &body, &self.meta.ctx)? {
                    None => Ok(Reference::Null),
                    Some(decoded) => Ok(self.resolve_reference(root, decoded)),
                }
            }
        }
    }

    /// Attach the target's path to a decoded reference — the one place an
    /// address becomes a [`Reference`], so every kind resolves the same way.
    ///
    /// A reference naming another file is looked up in that file, which this
    /// opens by the name the reference carries and nothing else:
    /// `H5R__reopen_file` hands the name straight to `H5VL_file_open` with no
    /// prefix search, so it is read against the process working directory the
    /// way `H5Ropen_object` would read it (H5Rint.c:466, :487). A file that is
    /// not there leaves the path unresolved while the reference still names
    /// it, which is `H5Rget_file_name` answering from the reference alone
    /// while `H5Ropen_object` fails (H5R.c:1036-1039).
    fn resolve_reference(&self, root: &Self, decoded: DecodedReference) -> Reference {
        use crate::format::reference::TargetPath;
        let DecodedReference {
            address,
            file,
            target,
        } = decoded;
        let path = match &file {
            None => self.target_path(address),
            // `H5Rget_obj_name` fails when the file does not reopen
            // (H5R.c:1143 at eeba6ab8).
            Some(name) => match root.cross_file(Path::new(name)) {
                Ok(target) => target.target_path(address),
                Err(e) => TargetPath::SearchFailed(e.to_string()),
            },
        };
        match target {
            ReferenceTarget::Object => Reference::Object {
                address,
                file,
                path,
            },
            ReferenceTarget::Region(selection) => Reference::Region {
                address,
                file,
                path,
                selection,
            },
            ReferenceTarget::Attribute(name) => Reference::Attr {
                address,
                file,
                path,
                name,
            },
        }
    }

    /// One global-heap object, reading its collection at most once.
    fn heap_object<'h>(
        &self,
        collection: u64,
        index: u32,
        heaps: &'h mut std::collections::HashMap<u64, GlobalHeapCollection>,
    ) -> IoResult<&'h [u8]> {
        let idx = u16::try_from(index).map_err(|_| {
            crate::io::IoError::InvalidState(format!(
                "global heap object index {index} does not fit the 16-bit on-disk field"
            ))
        })?;
        if let std::collections::hash_map::Entry::Vacant(slot) = heaps.entry(collection) {
            let mut gcol = self.read_heap_collection(collection)?;
            for obj in &mut gcol.objects {
                if let Some(stamps @ Ok(_)) = self.stamps.heap.get(&(collection, obj.index)) {
                    stamp(&mut obj.data, stamps)?;
                }
            }
            slot.insert(gcol);
        }
        if let Some(Err(reason)) = self.stamps.heap.get(&(collection, idx)) {
            return Err(crate::io::IoError::InvalidState(reason.clone()));
        }
        heaps[&collection].get_object(idx).ok_or_else(|| {
            crate::io::IoError::InvalidState(format!(
                "global heap object {idx} not found in the collection at address {collection:#x}"
            ))
        })
    }

    /// Return the dimensions of a dataset — for a virtual dataset with an
    /// unlimited mapping, the extent its sources give it now, as
    /// `H5Dget_space` resolves it.
    pub fn dataset_shape(&self, name: &str) -> IoResult<Vec<u64>> {
        let found = self.locate(name)?;
        let (owner, pos) = (found.owner, found.pos);
        if !owner.datasets.virtual_grows(pos) {
            return Ok(found.read_view()?.dims(found.info()).to_vec());
        }
        let open = owner.open_in_force(pos)?;
        Ok(owner.refresh_extent(self, pos, &open)?.dims.clone())
    }

    /// Logical byte size of a dataset's full image (`product(dims) *
    /// element_size`), with the datatype needed for the post-filter conversion.
    fn raw_size_and_datatype(&self, pos: usize, view: &ReadView) -> (&DatatypeMessage, u64) {
        let info = &self.datasets[pos];
        (&info.datatype, Self::raw_size_of(info, view.dims(info)))
    }

    /// Logical byte size of `info`'s full image at the extent `dims`.
    ///
    /// The NULL dataspace (`dataspace.is_null()`) holds zero elements — not
    /// one, the way an empty `dims` would suggest by the same product-of-dims
    /// arithmetic a scalar dataspace uses (`dims` is empty for both).
    pub(crate) fn raw_size_of(info: &DatasetReadInfo, dims: &[u64]) -> u64 {
        Self::raw_size_as(info, dims, &info.datatype)
    }

    /// [`raw_size_of`](Self::raw_size_of) with the elements as `mem`.
    pub(crate) fn raw_size_as(info: &DatasetReadInfo, dims: &[u64], mem: &DatatypeMessage) -> u64 {
        if info.dataspace.is_null() {
            0
        } else {
            saturating_byte_len(dims, mem.element_size() as u64)
        }
    }

    /// Everything a zero-copy view of `name` needs to know: the map of the
    /// file that owns the dataset, where in that file the dataset's image
    /// lies, and how its elements are stored.
    ///
    /// Facts only — whether they add up to a view `T` may be handed is
    /// [`crate::mapped::view`]'s decision, which is the single place that
    /// weighs them. Resolved in the file that owns the dataset, so a name
    /// crossing an external link answers with the target's map and the
    /// target's addresses rather than this file's.
    #[cfg(feature = "mmap")]
    pub(crate) fn dataset_view_source(&self, name: &str) -> IoResult<DatasetViewSource> {
        let found = self.locate(name)?;
        let (owner, pos, info) = (found.owner, found.pos, found.info());
        let base = owner.handle.base();
        let map = owner.handle.map_snapshot();
        let len = Self::raw_size_of(info, &info.dataspace.dims);
        let storage = match &info.layout {
            _ if !info.external_files.is_empty() => {
                ViewStorage::Elsewhere("its raw data is in external data files")
            }
            DataLayoutMessage::Contiguous { address, .. } if *address == UNDEF_ADDR => {
                ViewStorage::Unallocated
            }
            DataLayoutMessage::Contiguous { .. } if owner.dataset_stamps(pos).is_some() => {
                ViewStorage::Elsewhere(
                    "its reference values reach the file only when the write session closes",
                )
            }
            DataLayoutMessage::Contiguous { address, .. } => {
                owner.handle.check_within_eoa(*address, len)?;
                let offset = address.checked_add(base).ok_or_else(|| {
                    crate::io::IoError::InvalidState(format!(
                        "dataset '{name}' claims raw data at {address}, which overflows \
                         past the userblock at {base}"
                    ))
                })?;
                ViewStorage::Contiguous { offset, len }
            }
            DataLayoutMessage::Compact { .. } => {
                ViewStorage::Elsewhere("its raw data is compact, stored inside the object header")
            }
            DataLayoutMessage::ChunkedV3 { .. } | DataLayoutMessage::ChunkedV4 { .. } => {
                ViewStorage::Elsewhere("it is chunked")
            }
            DataLayoutMessage::Virtual { .. } => {
                ViewStorage::Elsewhere("it is virtual, mapped from other datasets")
            }
        };
        Ok(DatasetViewSource {
            map,
            storage,
            datatype: info.datatype.clone(),
            dims: info.dataspace.dims.clone(),
        })
    }

    /// Read the raw bytes of a dataset.
    pub fn read_dataset_raw(&self, name: &str) -> IoResult<Vec<u8>> {
        let found = self.locate(name)?;
        found.read_raw(&found.read_view()?)
    }

    /// [`read_dataset_raw`](Self::read_dataset_raw) of the dataset at `pos`,
    /// under `view`, in a read that began at `origin`.
    fn read_dataset_raw_at(&self, origin: &Self, pos: usize, view: &ReadView) -> IoResult<Vec<u8>> {
        let (datatype, total) = self.raw_size_and_datatype(pos, view);
        let mut data = read_image_into_new(crate::format::bytes::to_usize(total)?, |data| {
            self.read_dataset_raw_into_unconverted(origin, pos, view, data, ReadDst::Fresh)
        })?;
        Self::apply_post_filter_conversion(&mut data, datatype)?;
        Ok(data)
    }

    /// Read the full raw image of the dataset at `pos` into a caller-provided
    /// buffer.
    ///
    /// `out.len()` must equal the dataset's logical byte size
    /// (`product(dims) * element_size`); otherwise an error is returned. This
    /// is the no-allocation counterpart of [`read_dataset_raw`](Self::read_dataset_raw):
    /// the bytes are read straight into `out`, making it the zero-copy entry
    /// point for reading directly into a pinned/registered host buffer for an
    /// H2D transfer. `dst` is the caller's destination fact ([`ReadDst`]).
    fn read_dataset_raw_into_at(
        &self,
        origin: &Self,
        pos: usize,
        view: &ReadView,
        out: &mut [MaybeUninit<u8>],
        dst: ReadDst,
    ) -> IoResult<()> {
        let (datatype, total) = self.raw_size_and_datatype(pos, view);
        if out.len() as u64 != total {
            return Err(crate::io::IoError::InvalidState(format!(
                "read_dataset_raw_into: buffer is {} bytes but dataset needs {}",
                out.len(),
                total
            )));
        }
        Self::read_unpacked(out, datatype, dst, |out, dst| {
            self.read_dataset_raw_into_unconverted(origin, pos, view, out, dst)
        })
    }

    /// [`read_dataset_raw_into_at`](Self::read_dataset_raw_into_at) with `out`
    /// holding the elements as `mem`.
    fn read_dataset_raw_into_as_at(
        &self,
        origin: &Self,
        pos: usize,
        view: &ReadView,
        mem: &DatatypeMessage,
        out: &mut [MaybeUninit<u8>],
    ) -> IoResult<()> {
        let info = &self.datasets[pos];
        let dims = view.dims(info);
        let total = Self::raw_size_as(info, dims, mem);
        if out.len() as u64 != total {
            return Err(crate::io::IoError::InvalidState(format!(
                "read_dataset_raw_into: buffer is {} bytes but dataset needs {total}",
                out.len()
            )));
        }
        let sel = SliceRead {
            origin,
            view,
            starts: &vec![0; dims.len()],
            counts: dims,
            depth: 0,
            dst: ReadDst::Fresh,
        };
        self.read_source_box_into(pos, &sel, &ToMemory::of(info, mem)?, out)?;
        // SAFETY: the read stored to every byte of `out`.
        Self::apply_post_filter_conversion(unsafe { Byte::written_mut(out) }, mem)
    }

    /// What a write session stamps into the elements of the dataset at
    /// `pos` at close, if anything.
    fn dataset_stamps(&self, pos: usize) -> Option<&Stamps> {
        if self.stamps.datasets.is_empty() {
            return None;
        }
        self.stamps.datasets.get(&self.datasets[pos].name)
    }

    /// Read `out.len()` bytes from `src_off` into the dataset's own
    /// contiguous block at `base`, with `stamps` laid over them.
    fn read_contiguous_run(
        &self,
        name: &str,
        base: u64,
        src_off: u64,
        out: &mut [MaybeUninit<u8>],
        dst: ReadDst,
        stamps: Option<&Stamps>,
    ) -> IoResult<()> {
        let at = base.checked_add(src_off).ok_or_else(|| {
            crate::io::IoError::InvalidState(format!(
                "dataset '{name}' claims raw data at {base}, which overflows {src_off} bytes \
                 into the selection"
            ))
        })?;
        self.handle.read_exact_at_into(at, out, dst)?;
        match stamps {
            Some(stamps) => stamp_run(out, src_off, stamps),
            None => Ok(()),
        }
    }

    /// Fill `out` with the full raw dataset image, before the post-filter
    /// datatype conversion. The single owner of read-destination semantics for
    /// full reads: it defines every byte of `out` (reading allocated data
    /// straight in, and laying what unwritten storage reads as,
    /// [`Unwritten`], over the rest), so callers supply only a correctly-sized
    /// buffer, an uninitialized one as [`ReadDst::Fresh`]. Both the
    /// allocating `read_dataset_raw` and the zero-copy `read_dataset_raw_into`
    /// wrap it and apply the conversion exactly once.
    ///
    /// `out.len()` must equal `product(dims) * element_size`. `dst` is the
    /// caller's destination fact ([`ReadDst`]): whether `out` is a fresh
    /// allocation or a buffer the caller keeps across reads, which decides
    /// whether a mapped contiguous read is priced at the cold or the warm row.
    fn read_dataset_raw_into_unconverted(
        &self,
        origin: &Self,
        pos: usize,
        view: &ReadView,
        out: &mut [MaybeUninit<u8>],
        dst: ReadDst,
    ) -> IoResult<()> {
        let info = &self.datasets[pos];
        if !self.data_cached(pos) && read_unallocated(info, out, dst)? {
            return Ok(());
        }

        let layout = &info.layout;
        let pipeline = &info.filter_pipeline;
        let fill = &info.fill;
        let external_files = &info.external_files;

        match layout {
            _ if !external_files.is_empty() => {
                let prefix = self.extfile_prefix_of(view.access());
                read_external_file_bytes(external_files, prefix.as_deref(), 0, out)?;
            }
            DataLayoutMessage::Contiguous { address, .. } => {
                self.read_contiguous_run(
                    &info.name,
                    *address,
                    0,
                    out,
                    dst,
                    self.dataset_stamps(pos),
                )?;
            }
            DataLayoutMessage::Compact { data, .. } => {
                let n = out.len().min(data.len());
                Byte::copy_in(&mut out[..n], &data[..n]);
                if n < out.len() {
                    fill_tiled_into(&mut out[n..], fill.element()?);
                }
            }
            DataLayoutMessage::ChunkedV3 { .. } | DataLayoutMessage::ChunkedV4 { .. } => {
                // The chunk read defines every byte of `out` it is to write,
                // filling whatever no chunk covers when a fill is written.
                self.read_chunked(
                    pos,
                    ChunkReadRequest {
                        pipeline: pipeline.as_ref(),
                        target: ChunkTarget::Full,
                        fill,
                        fill_time: info.fill_write_time,
                        dst,
                    },
                    out,
                )?;
            }
            DataLayoutMessage::Virtual { .. } => {
                let dims = view.dims(info);
                let sel = SliceRead {
                    origin,
                    view,
                    starts: &vec![0; dims.len()],
                    counts: dims,
                    depth: 0,
                    dst,
                };
                self.read_virtual_into(pos, &sel, &info.datatype, out)?;
            }
        }
        Ok(())
    }

    /// The live open of the dataset at `pos`, or — when it has none — one
    /// for this use alone under libhdf5's defaults, which nothing keeps.
    fn open_in_force(&self, pos: usize) -> IoResult<DatasetOpenToken> {
        if let Some(open) = self.opens.live(self.datasets.key(pos)) {
            return Ok(open);
        }
        check_open(&self.datasets[pos])?;
        Ok(DatasetOpen::new(DatasetAccess::default()))
    }

    /// Open `name` under `access`: put a new open in force, or — when the
    /// dataset already has a live open — join that open and drop `access` on
    /// the floor.
    ///
    /// First open wins, which is `H5D_open`'s own rule. Only the open that
    /// finds no shared info for the dataset runs `H5D__open_oid(dataset,
    /// dapl_id)` and so reaches `H5D__virtual_init`, where the view and the
    /// printf gap are read out of the dapl into the *shared* layout storage
    /// (H5Dvirtual.c:2178-2188); an open that finds the dataset in
    /// `H5FO_opened` just points at that shared info and increments its
    /// count, never looking at its own dapl at all (H5Dint.c:1496-1500,
    /// :1523-1528). The shared info goes away with the last handle, so the
    /// next open after that resolves afresh, sources and extent alike. A
    /// virtual dataset reading this one as its source holds an open of it
    /// too, which a later open joins. Measured against libhdf5 1.14.6
    /// and 2.0.0: a second open of a printf-gap VDS with a different gap
    /// reports the first open's extent and reads the first open's data —
    /// even through a second `H5Fopen` of the same file — and only once
    /// every handle is closed does a new open see its own gap.
    ///
    /// The one exception to "first open wins" is the external file prefix,
    /// which the joining open is not allowed to disagree about:
    /// `H5D__open_name` compares its own expanded prefix against the open
    /// dataset's and fails the open when they differ (H5Dint.c:1533-1545).
    /// Expanded, so two opens differing only in a property
    /// `HDF5_EXTFILE_PREFIX` shadows still agree — measured under libhdf5
    /// 1.14.6 and 2.0.0: with that variable set, an open naming no prefix
    /// joins one that named a directory, and without it the same pair is
    /// refused.
    ///
    /// Returns the token that keeps the open alive; the caller hands it to
    /// the dataset handle it builds. A name no dataset in this file answers
    /// to takes nothing and returns `None`.
    pub(crate) fn apply_dataset_access(
        &self,
        name: &str,
        access: &DatasetAccess,
    ) -> IoResult<Option<DatasetOpenToken>> {
        let canonical = self.canonical_path(name);
        let Some(pos) = self.datasets.position(&canonical) else {
            return Ok(None);
        };
        let key = self.datasets.key(pos);
        self.opens
            .open(key, access, &self.source_dir, || canonical)
            .map(Some)
    }

    /// The directory an external file list's stored names are joined against
    /// under `access` — `H5D__build_file_prefix(dset, H5F_PREFIX_EFILE)`
    /// (H5Dint.c:1084-1090), whose answer libhdf5 keeps in
    /// `dset->shared->extfile_prefix`.
    fn extfile_prefix_of(&self, access: &DatasetAccess) -> Option<PathBuf> {
        resolve_extfile_prefix(access.efile_prefix_value(), &self.source_dir)
    }

    /// How a read of the dataset at `pos` that no virtual dataset reached is
    /// resolved: through its live open, or under libhdf5's defaults when
    /// nothing holds it open, at the extent that open holds. `H5Dread` does
    /// not resolve a virtual dataset's extent again; an open that holds none
    /// makes the space query h5py makes before its first read.
    fn read_view(&self, origin: &Self, pos: usize) -> IoResult<ReadView> {
        let open = self.open_in_force(pos)?;
        let extent = match open.extent() {
            None if self.datasets.virtual_grows(pos) => {
                Some(self.refresh_extent(origin, pos, &open)?)
            }
            held => held,
        };
        Ok(ReadView { open, extent })
    }

    /// How the virtual dataset open `outer` reads its source, the dataset at
    /// `pos` in this file.
    ///
    /// Through its live open, or a new one under
    /// [`DatasetAccess::for_source`], the properties
    /// `H5D__virtual_open_source_dset` opens it with (H5Dvirtual.c:901-902),
    /// which `outer` then holds. An open `outer` does not hold yet must agree
    /// with it about the external file prefix, the join
    /// [`apply_dataset_access`](Self::apply_dataset_access) refuses otherwise
    /// (H5Dint.c:1533-1545). Opening a source settles nothing about its
    /// extent: a virtual source has the extent its open last gave it, or the
    /// one its header stores.
    fn source_view(&self, pos: usize, outer: &DatasetOpen) -> IoResult<ReadView> {
        let access = outer.access.for_source();
        let open = self.opens.join_or_register(self.datasets.key(pos), &access);
        if !outer.holds(&open) {
            if self.extfile_prefix_of(&open.access) != self.extfile_prefix_of(&access) {
                return Err(prefix_conflict(&self.datasets[pos].name));
            }
            outer.hold(open.clone());
        }
        Ok(ReadView::of(open))
    }

    /// The extent the virtual dataset at `pos` takes from its sources under
    /// `open`, which then holds it — `H5D__virtual_set_extent_unlim`
    /// (H5Dvirtual.c:1386-1854), run on every `H5Dget_space`.
    ///
    /// Each source is seen at the extent its own open holds, or the one its
    /// header stores: this resolves one level, as upstream reads
    /// `source_dset.dset->shared->space` without asking a virtual source to
    /// resolve itself. A source that cannot be opened contributes nothing,
    /// never an error: a virtual dataset whose sources are not written yet
    /// is legal and reads back as the fill value.
    fn refresh_extent(
        &self,
        origin: &Self,
        pos: usize,
        open: &DatasetOpenToken,
    ) -> IoResult<std::sync::Arc<OpenExtent>> {
        let info = &self.datasets[pos];
        let held = open.extent();
        let curr = held.as_ref().map_or(&info.dataspace.dims, |e| &e.dims);
        let Some(list) = &info.virtual_mappings else {
            return Ok(OpenExtent::new((Vec::new(), curr.clone())));
        };
        let (resolution, dims) = self.extent_from_sources(origin, open, list, curr)?;
        let changed = &dims != curr;
        if let Some(held) = held.filter(|h| !changed && h.resolution == resolution) {
            return Ok(held);
        }
        if changed {
            if let Some(run) = &self.run {
                lock_cache(run)
                    .refreshed
                    .push((info.name.clone(), dims.clone()));
            }
        }
        let extent = OpenExtent::new((resolution, dims));
        self.hold_extent(open, &extent, ExtentHold::Refreshed);
        Ok(extent)
    }

    /// The per-mapping resolutions and the extent they imply, from the
    /// current extent `curr_dims`: both passes of
    /// `H5D__virtual_set_extent_unlim`.
    fn extent_from_sources(
        &self,
        origin: &Self,
        open: &DatasetOpen,
        mappings: &VirtualMappingList,
        curr_dims: &[u64],
    ) -> IoResult<(Vec<MappingResolution>, Vec<u64>)> {
        let access = &open.access;
        let rank = curr_dims.len();
        let mut resolution = Vec::with_capacity(mappings.mappings.len());
        let mut new_dims: Vec<Option<u64>> = vec![None; rank];
        // `H5D_virtual_update_min_dims`: whatever the unlimited dimension
        // resolves to, the extent must still hold every mapping's bounded
        // dimensions.
        let mut min_dims = vec![0u64; rank];
        // `H5S_hyper_get_clip_extent_match`'s `incl_trail`: a
        // `H5D_VDS_FIRST_MISSING` view stops where the trailing partial
        // block would begin (H5Dvirtual.c:1447-1451).
        let incl_trail = access.view() == VirtualView::FirstMissing;
        // Where two mappings disagree about the unlimited dimension,
        // `H5D_VDS_FIRST_MISSING` takes the smallest clip and
        // `H5D_VDS_LAST_AVAILABLE` the largest (H5Dvirtual.c:1662-1667).
        let take_clip = |slot: &mut Option<u64>, clip: u64| {
            if slot.is_none_or(|d| if incl_trail { clip < d } else { clip > d }) {
                *slot = Some(clip);
            }
        };

        for (i, m) in mappings.mappings.iter().enumerate() {
            let unlim_virtual = m.virtual_selection.unlim_dim();
            let res = match (unlim_virtual, m.source_selection.unlim_dim()) {
                (Some(vd), Some(sd)) => {
                    let source_clip = self
                        .virtual_source_dims(origin, m, open)
                        .ok()
                        .flatten()
                        .and_then(|d| d.get(sd).copied())
                        .unwrap_or(0);
                    let virtual_clip = match (
                        regular_hyperslab(&m.virtual_selection),
                        regular_hyperslab(&m.source_selection),
                    ) {
                        (Some(v), Some(sr)) => {
                            v.clip_extent(sr.num_slices(source_clip), incl_trail)
                        }
                        _ => 0,
                    };
                    take_clip(&mut new_dims[vd], virtual_clip);
                    MappingResolution::Unlimited {
                        virtual_clip,
                        source_clip,
                    }
                }
                // Unlimited virtual selection, limited source selection:
                // the printf shape, where the successive blocks of the
                // virtual selection come from successively-named source
                // datasets.
                (Some(vd), None) => {
                    let (blocks, present) = self.printf_blocks_present(origin, i, m, open);
                    let virtual_clip = match (blocks, regular_hyperslab(&m.virtual_selection)) {
                        // `H5D__virtual_set_extent_unlim`'s "check for no
                        // datasets" arm, which is 0 under either view.
                        (0, _) | (_, None) => 0,
                        // The extent ends just past the last block that has
                        // a source under `H5D_VDS_LAST_AVAILABLE`, and where
                        // the first missing block starts under
                        // `H5D_VDS_FIRST_MISSING`.
                        (n, Some(r)) => match access.view() {
                            VirtualView::LastAvailable => {
                                let last = r.unlim_block(n - 1);
                                last.start[vd] + last.block[vd]
                            }
                            VirtualView::FirstMissing => r.unlim_block(n).start[vd],
                        },
                    };
                    take_clip(&mut new_dims[vd], virtual_clip);
                    MappingResolution::Printf { present }
                }
                _ => MappingResolution::Bounded,
            };
            for (min, need) in min_dims.iter_mut().zip(m.min_dims().unwrap_or_default()) {
                *min = (*min).max(need);
            }
            resolution.push(res);
        }

        let dims: Vec<u64> = (0..rank)
            .map(|d| match new_dims[d] {
                Some(v) => v.max(min_dims[d]),
                None => curr_dims[d],
            })
            .collect();

        // Under `H5D_VDS_FIRST_MISSING` a mapping reads only up to the
        // extent the smallest one gave (H5Dvirtual.c:1699-1801). The source
        // side is clipped to the virtual dimension numbered like the
        // source's unlimited one, as upstream indexes `new_dims` with
        // `unlim_dim_source`.
        if incl_trail {
            for (m, res) in mappings.mappings.iter().zip(&mut resolution) {
                let Some(v) = regular_hyperslab(&m.virtual_selection) else {
                    continue;
                };
                let Some(vd) = v.unlim_dim() else {
                    continue;
                };
                match res {
                    MappingResolution::Unlimited {
                        virtual_clip,
                        source_clip,
                    } => {
                        let (Some(sr), Some(sd)) = (
                            regular_hyperslab(&m.source_selection),
                            m.source_selection.unlim_dim(),
                        ) else {
                            continue;
                        };
                        let x = dims.get(sd).copied().unwrap_or(dims[vd]);
                        *virtual_clip = x;
                        *source_clip = sr.clip_extent(v.num_slices(x), false);
                    }
                    MappingResolution::Printf { present } => {
                        let (n, partial) = v.first_inc_block(dims[vd]);
                        let end = n + u64::from(partial);
                        present.retain(|&j| j < end);
                    }
                    MappingResolution::Bounded => {}
                }
            }
        }
        Ok((resolution, dims))
    }

    /// The extent and mappings a read of the virtual dataset at `pos` under
    /// `open` resolves when no space query has given it one —
    /// `H5D__virtual_init_all` (H5Dvirtual.c:1869-2114), against the extent
    /// `dims` the dataset holds. `open` keeps the first one made.
    ///
    /// An unlimited mapping is clipped to `dims` where its source reaches
    /// that far, and to its source's extent where it does not; one whose
    /// source cannot be opened reads nothing. A printf mapping reads every
    /// block `dims` reaches, a block it cuts through only up to `dims`.
    fn initial_extent(
        &self,
        origin: &Self,
        pos: usize,
        open: &DatasetOpenToken,
        dims: &[u64],
    ) -> IoResult<std::sync::Arc<OpenExtent>> {
        let info = &self.datasets[pos];
        let Some(list) = &info.virtual_mappings else {
            return Ok(OpenExtent::new((Vec::new(), dims.to_vec())));
        };
        let mut resolution = Vec::with_capacity(list.mappings.len());
        for m in &list.mappings {
            let v = regular_hyperslab(&m.virtual_selection);
            let res = match (v, v.and_then(RegularHyperslab::unlim_dim)) {
                (Some(v), Some(vd)) => match (
                    regular_hyperslab(&m.source_selection),
                    m.source_selection.unlim_dim(),
                ) {
                    (Some(sr), Some(sd)) => {
                        let source = self
                            .virtual_source_dims(origin, m, open)
                            .ok()
                            .flatten()
                            .and_then(|d| d.get(sd).copied());
                        match source {
                            None => MappingResolution::Unlimited {
                                virtual_clip: 0,
                                source_clip: 0,
                            },
                            Some(have) => {
                                let want = sr.clip_extent(v.num_slices(dims[vd]), false);
                                if want <= have {
                                    MappingResolution::Unlimited {
                                        virtual_clip: dims[vd],
                                        source_clip: want,
                                    }
                                } else {
                                    MappingResolution::Unlimited {
                                        virtual_clip: v.clip_extent(sr.num_slices(have), false),
                                        source_clip: have,
                                    }
                                }
                            }
                        }
                    }
                    _ => {
                        let (n, partial) = v.first_inc_block(dims[vd]);
                        MappingResolution::Printf {
                            present: (0..n + u64::from(partial)).collect(),
                        }
                    }
                },
                _ => MappingResolution::Bounded,
            };
            resolution.push(res);
        }
        let extent = OpenExtent::new((resolution, dims.to_vec()));
        origin.hold_extent(open, &extent, ExtentHold::Initial);
        Ok(extent)
    }

    /// The extent of the source dataset one mapping names, or `None` when it
    /// cannot be reached — `H5D__virtual_open_source_dset` leaving the source
    /// closed, which upstream reads as "no data there yet" rather than an
    /// error.
    fn virtual_source_dims(
        &self,
        origin: &Self,
        m: &VirtualMapping,
        open: &DatasetOpen,
    ) -> IoResult<Option<Vec<u64>>> {
        let m = built_names(m, 0)?;
        Ok(self.source_dims(origin, open, &m.source_file_name, &m.source_dset_name))
    }

    /// A printf mapping's `first_missing` and the blocks below it that
    /// actually have a source — upstream's search loop in
    /// `H5D__virtual_set_extent_unlim` (H5Dvirtual.c:1519-1614), which stops
    /// at the first block whose source cannot be opened and looks
    /// [`DatasetAccess::virtual_printf_gap`] blocks past it before giving up.
    ///
    /// The loop bound is upstream's `j <= printf_gap + first_missing`
    /// rearranged so a large gap cannot overflow the sum: `first_missing` is
    /// never above `j` when the test runs, because it only ever becomes the
    /// *previous* `j` plus one.
    fn printf_blocks_present(
        &self,
        origin: &Self,
        mapping: usize,
        m: &VirtualMapping,
        open: &DatasetOpen,
    ) -> (u64, Vec<u64>) {
        let gap = open.access.effective_printf_gap();
        let mut found = lock_cache(&open.resolved)
            .printf_found
            .get(&mapping)
            .cloned()
            .unwrap_or_default();
        let mut newly_found = false;
        let mut first_missing = 0u64;
        let mut present = Vec::new();
        let mut j = 0u64;
        while j - first_missing <= gap {
            let exists = found.get(j as usize).copied().unwrap_or(false) || {
                let Ok(built) = built_names(m, j) else {
                    break;
                };
                let exists = self
                    .source_dims(
                        origin,
                        open,
                        &built.source_file_name,
                        &built.source_dset_name,
                    )
                    .is_some();
                if exists {
                    if found.len() <= j as usize {
                        found.resize(j as usize + 1, false);
                    }
                    found[j as usize] = true;
                    newly_found = true;
                }
                exists
            };
            if exists {
                first_missing = j + 1;
                present.push(j);
            }
            j += 1;
        }
        if newly_found {
            let mut resolved = lock_cache(&open.resolved);
            let kept = resolved.printf_found.entry(mapping).or_default();
            if kept.len() < found.len() {
                kept.resize(found.len(), false);
            }
            for (k, f) in kept.iter_mut().zip(&found) {
                *k |= *f;
            }
        }
        (first_missing, present)
    }

    /// The extent of one named source dataset of the virtual dataset open
    /// `open`, or `None` when the file or the dataset in it cannot be opened.
    fn source_dims(
        &self,
        origin: &Self,
        open: &DatasetOpen,
        file_name: &str,
        dset_name: &str,
    ) -> Option<Vec<u64>> {
        let file = self.vds_source_file(origin, open, file_name)?;
        let src = self.open_source(origin, &file, dset_name, open).ok()??;
        Some(src.view.dims(src.info()).to_vec())
    }

    /// Open the source dataset `dset_name` in `file`, the source file
    /// [`vds_source_file`](Self::vds_source_file) found, the way
    /// `H5D__virtual_open_source_dset` does: the name is followed through
    /// soft and external links like any `H5Dopen` (`H5D__open_name`,
    /// H5Dvirtual.c:1441). `None` when the dataset cannot be opened, which
    /// leaves the mapping unread.
    fn open_source<'a>(
        &'a self,
        origin: &'a Self,
        file: &'a Hdf5Reader,
        dset_name: &str,
        outer: &DatasetOpen,
    ) -> IoResult<Option<OpenSource<'a>>> {
        let dset_name = dset_name.trim_start_matches('/');
        let (reader, path) = match file.traverse(dset_name) {
            Traversal::Path { path, .. } => (file, path),
            Traversal::External { .. } => {
                match origin.external_owner_from(file, dset_name, MAX_EXTERNAL_HOPS) {
                    Ok((owner, path, _)) => (owner, owner.canonical_path(&path)),
                    Err(_) => return Ok(None),
                }
            }
            Traversal::Refused(_) => return Ok(None),
        };
        if std::ptr::eq(reader, origin) {
            if let Some(run) = &origin.run {
                lock_cache(run).reached_sources.push(path.clone());
            }
        }
        let Some(pos) = reader.datasets.position(&path) else {
            return Ok(None);
        };
        // A source whose open fails reads as missing in libhdf5 1.14.6
        // (H5Dvirtual.c:900-910 at hdf5_1.14.6); 2.0 fails the read.
        if check_open(&reader.datasets[pos]).is_err() {
            return Ok(None);
        }
        let view = reader.source_view(pos, outer)?;
        Ok(Some(OpenSource { reader, pos, view }))
    }

    /// Fill `out`, shaped like the region `sel.starts`/`sel.counts` of the
    /// virtual dataset, with what each mapping places there, in order
    /// (`H5D__virtual_read`, H5Dvirtual.c), each in the stored image of the
    /// virtual dataset's datatype ([`read_source_box_into`](Self::read_source_box_into)), the
    /// image every other layout's read leaves before the wrappers convert
    /// it once. The elements no read mapping places, and only those, are set
    /// to the fill value afterwards, unless it is undefined
    /// (H5Dvirtual.c:3430-3462 at eeba6ab8). Mappings apply
    /// in list order, so a later mapping's
    /// bytes win over an earlier one's on overlap, exactly like the C
    /// reader; an unlimited or printf mapping has already been replaced by
    /// the concrete mappings its open's extent made it
    /// ([`Hdf5Reader::refresh_extent`], [`Hdf5Reader::initial_extent`]).
    ///
    /// A mapping whose source cannot be opened — the file is absent, or the
    /// dataset is not in it — contributes nothing and leaves its virtual
    /// region unmapped, rather than failing the read.
    /// `H5D__virtual_open_source_dset` treats both as "no data there yet":
    /// it asks `H5F_prefix_open_file` to *try* the file and accepts a null
    /// one, and clears the error stack when the dataset is missing
    /// (H5Dvirtual.c:877-909); `H5D__virtual_read_one` then performs I/O
    /// "only ... if there is a projected memory space, otherwise there were
    /// no elements in the projection or the source dataset could not be
    /// opened" (H5Dvirtual.c:2661-2665).
    ///
    /// A mapping whose virtual selection misses the region is passed over
    /// without its source being opened, as `H5D__virtual_pre_io` opens a
    /// source only for a non-empty projection (H5Dvirtual.c:2536-2560); one
    /// that meets it reads only the part of its source that lands there
    /// (`H5D__virtual_read_one_src`).
    ///
    /// `out` holds the elements as `mem`: each source converts straight to it,
    /// over the bytes `out` holds, and what no mapping places is the fill
    /// value converted to it, zeros for the default one (`H5D__fill`,
    /// H5Dvirtual.c:3461-3462, H5Dfill.c:137-151 at eeba6ab8). An undefined
    /// one leaves those bytes as `out` holds them, the caller's in a buffer
    /// the caller gave and zeros in one allocated for this read.
    ///
    /// `sel.depth` counts virtual-dataset nesting — a mapping whose source is
    /// itself a virtual dataset, possibly in another file — so a crafted
    /// cyclic mapping chain fails cleanly instead of recursing until the
    /// stack overflows.
    fn read_virtual_into(
        &self,
        pos: usize,
        sel: &SliceRead,
        mem: &DatatypeMessage,
        out: &mut [MaybeUninit<u8>],
    ) -> IoResult<()> {
        let &SliceRead {
            origin,
            view,
            starts,
            counts,
            depth,
            dst,
        } = sel;
        let info = &self.datasets[pos];
        let name = &info.name;
        if depth >= MAX_VIRTUAL_DEPTH {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset {name:?}: virtual dataset mapping nests {MAX_VIRTUAL_DEPTH} levels \
                 deep, aborting (possible cyclic mapping)"
            )));
        }
        // No element to read: a zero count, or the NULL dataspace, whose empty
        // `counts` would otherwise read as a scalar's one element.
        if counts.contains(&0) || info.dataspace.is_null() {
            return Ok(());
        }
        // What a source or the fill leaves unwritten keeps the bytes `out`
        // holds, as H5Dread keeps the caller's (H5Dscatgath.c:551-553,
        // H5Dvirtual.c:3438-3439 at eeba6ab8); a buffer allocated for this
        // read holds none to keep.
        let out = dst.background(out);
        let fills_unmapped = info.fill != FillState::Undefined;
        let dims = view.dims(info);
        let element_size = mem.element_size() as u64;
        // Only a read that leaves an element unmapped needs the fill value.
        let fill_as_mem = || -> IoResult<Option<Vec<u8>>> {
            let Some(value) = info.fill.element()? else {
                return Ok(None);
            };
            Ok(Some(match Conversion::between(&info.datatype, mem)? {
                Some(cast) => {
                    let mut element = zeroed(mem.element_size() as usize)?;
                    cast.apply(value, &mut element)?;
                    element
                }
                None => copied(value)?,
            }))
        };
        let Some(list) = &info.virtual_mappings else {
            if fills_unmapped {
                fill_tiled_into(out, fill_as_mem()?.as_deref());
            }
            return Ok(());
        };
        let open = &*view.open;
        // Every unlimited mapping is replaced by the concrete one its
        // resolution makes it, so the walk below only ever sees bounded
        // selections.
        let plan = match &view.extent {
            Some(extent) => extent.plan(list)?,
            None if self.datasets.virtual_grows(pos) => self
                .initial_extent(origin, pos, &view.open, dims)?
                .plan(list)?,
            None => self
                .datasets
                .virtual_plan(pos, || VirtualPlan::new(list, &[], dims))?,
        };

        // A session places objects in its view as reads reach them, and a
        // nested read's source can be the file that read began at, so only a
        // read that began here, outside a session, keeps what it opens.
        let kept =
            (std::ptr::eq(self, origin) && self.run.is_none()).then(|| open.kept_sources(&plan));
        // Consecutive mappings mostly name one file, and finding it is a
        // lock, a cache probe and a handle lookup per mapping.
        let mut last_file: Option<(&str, Option<SourceFile>)> = None;
        let mut covered = Vec::new();
        let (mut placements, mut takes, mut words) = (Vec::new(), Vec::new(), Vec::new());
        for i in plan.meeting(starts, counts) {
            let mapping = &plan.mappings[i];
            let virtual_sel = plan.virtual_selection(i).map_err(|e| {
                crate::io::IoError::InvalidState(format!(
                    "dataset {name:?}: virtual mapping's virtual selection is not \
                     supported: {e}"
                ))
            })?;
            place_in_region(
                virtual_sel,
                plan.virtual_extent(i),
                starts,
                counts,
                &mut placements,
                &mut words,
            )?;
            if placements.is_empty() {
                continue;
            }

            let src = match kept.as_ref().and_then(|kept| kept.by_mapping[i].get()) {
                Some(source) => OpenSource {
                    reader: source.file.as_deref().unwrap_or(self),
                    pos: source.pos,
                    view: ReadView::of(source.open.clone()),
                },
                None => {
                    let file_name = mapping.source_file_name.as_str();
                    if last_file
                        .as_ref()
                        .is_none_or(|(last, _)| *last != file_name)
                    {
                        last_file =
                            Some((file_name, self.vds_source_file(origin, open, file_name)));
                    }
                    let Some(file) = last_file.as_ref().and_then(|(_, file)| file.as_ref()) else {
                        continue;
                    };
                    let Some(src) =
                        self.open_source(origin, file, &mapping.source_dset_name, open)?
                    else {
                        continue;
                    };
                    if let Some(kept) = &kept {
                        kept.keep(i, self, file, &src, open);
                    }
                    src
                }
            };
            let src_info = src.info();
            let to_memory = ToMemory::of(src_info, mem)?;
            let source_sel = plan
                .source_selection(i, src.view.dims(src_info))
                .map_err(|e| {
                    crate::io::IoError::InvalidState(format!(
                        "dataset {name:?}: virtual mapping's source selection is not \
                         supported: {e}"
                    ))
                })?;
            let (n_source, n_target) = (source_sel.n_elements(), virtual_sel.n_elements());
            if n_source != n_target {
                return Err(crate::io::IoError::InvalidState(format!(
                    "virtual dataset mapping's source selection holds {n_source} elements and \
                     its virtual selection {n_target}, which H5D_virtual_check_mapping_pre \
                     refuses"
                )));
            }
            read_placements(
                SourceRead {
                    read: |starts: &[u64],
                           counts: &[u64],
                           buf: &mut [MaybeUninit<u8>],
                           dst: ReadDst| {
                        let sel = SliceRead {
                            origin,
                            view: &src.view,
                            starts,
                            counts,
                            depth: depth + 1,
                            dst,
                        };
                        src.reader
                            .read_source_box_into(src.pos, &sel, &to_memory, buf)
                    },
                    whole: to_memory.writes_whole(),
                },
                &source_sel,
                &placements,
                element_size,
                out,
                &mut takes,
                &mut words,
            )?;
            covered.extend(placements.iter().map(|p| (p.to, p.len)));
        }
        if !fills_unmapped {
            return Ok(());
        }
        covered.sort_unstable();
        let total = counts.iter().product::<u64>();
        let mut at = 0;
        let mut fill = None;
        for (to, len) in covered.into_iter().chain([(total, 0)]) {
            if to > at {
                let bytes = crate::format::bytes::to_usize(at * element_size)?
                    ..crate::format::bytes::to_usize(to * element_size)?;
                let fill = match &mut fill {
                    Some(fill) => fill,
                    unset => unset.insert(fill_as_mem()?),
                };
                fill_tiled_into(&mut out[bytes], fill.as_deref());
            }
            at = at.max(to + len);
        }
        Ok(())
    }

    /// Fill `out` with the box `starts`/`counts` of the dataset at `pos`, as
    /// the stored image of the read's memory type, reached as `to_memory`
    /// says.
    fn read_source_box_into(
        &self,
        pos: usize,
        sel: &SliceRead,
        to_memory: &ToMemory,
        out: &mut [MaybeUninit<u8>],
    ) -> IoResult<()> {
        let info = &self.datasets[pos];
        check_source_box(info, sel.view.dims(info), sel.starts, sel.counts)?;
        let cast = match to_memory {
            ToMemory::Virtual(mem) => return self.read_virtual_into(pos, sel, mem, out),
            ToMemory::Stored(None) => return self.read_box_into_unconverted(pos, sel, out),
            ToMemory::Stored(Some(cast)) => cast,
        };
        let stored_len = saturating_byte_len(sel.counts, info.datatype.element_size() as u64);
        let out = sel.dst.background(out);
        let sel = SliceRead {
            dst: ReadDst::Fresh,
            ..*sel
        };
        let stored = read_image_into_new::<u8, _, _>(
            crate::format::bytes::to_usize(stored_len)?,
            |stored| self.read_box_into_unconverted(pos, &sel, stored),
        )?;
        Ok(cast.apply(&stored, out)?)
    }

    /// Apply the post-filter datatype conversion (libhdf5's `H5T_convert`
    /// step) to a fully-decoded output buffer.
    ///
    /// For N-bit / reduced-precision `FixedPoint` datatypes the filter
    /// pipeline leaves the significant value occupying `bit_precision` bits
    /// at `bit_offset` within each element, zero-filled and not
    /// sign-extended. This rewrites every element so the value occupies the
    /// whole element at bit offset 0, sign-extended when signed. It is a
    /// no-op for ordinary full-width datatypes.
    fn apply_post_filter_conversion(buffer: &mut [u8], datatype: &DatatypeMessage) -> IoResult<()> {
        use crate::format::nbit_scaleoffset::{
            apply_datatype_conversion, datatype_needs_bit_conversion,
        };
        if datatype_needs_bit_conversion(datatype) {
            apply_datatype_conversion(buffer, datatype)?;
        }
        Ok(())
    }

    /// `read` into `out`, a destination of kind `dst`, then the post-filter
    /// conversion of `datatype` over it, which reads every byte it converts:
    /// a read it follows defines them all ([`ReadDst::defined`]).
    fn read_unpacked(
        out: &mut [MaybeUninit<u8>],
        datatype: &DatatypeMessage,
        dst: ReadDst,
        read: impl FnOnce(&mut [MaybeUninit<u8>], ReadDst) -> IoResult<()>,
    ) -> IoResult<()> {
        if !crate::format::nbit_scaleoffset::datatype_needs_bit_conversion(datatype) {
            return read(out, dst);
        }
        read(out, dst.defined())?;
        // SAFETY: the read defined every byte of `out`.
        Self::apply_post_filter_conversion(unsafe { Byte::written_mut(out) }, datatype)
    }

    /// How many times a metadata load whose checksum fails is attempted
    /// before the read fails: 1, or [`SWMR_METADATA_READ_ATTEMPTS`] for a
    /// reader opened with `open_swmr`.
    pub fn metadata_read_attempts(&self) -> NonZeroU32 {
        self.handle.metadata_read_attempts()
    }

    /// Set how many times a metadata load whose checksum fails is attempted
    /// (`H5Pset_metadata_read_attempts`), here and in every file this reader
    /// has opened or will open through an external link or virtual source.
    ///
    /// A SWMR writer rewrites metadata in place, so a reader can read an
    /// image the writer is part way through; reading it again is what tells
    /// a torn image from a corrupt one.
    pub fn set_metadata_read_attempts(&self, attempts: NonZeroU32) {
        self.handle.set_metadata_read_attempts(attempts);
        for reader in self.external.readers() {
            reader.set_metadata_read_attempts(attempts);
        }
    }

    /// Re-read the superblock and dataset metadata for SWMR.
    ///
    /// Call this periodically to pick up new data written by a concurrent
    /// SWMR writer. The superblock is re-read to get the latest EOF, then
    /// the root group is re-scanned for updated dataset headers (which may
    /// contain updated dataspace dimensions and chunk index addresses).
    pub fn refresh(&mut self) -> IoResult<()> {
        // Whatever the handle reads from must cover the file as the SWMR
        // writer has left it: a memory map taken at open ends where the file
        // ended then, so it is retaken before a byte of the new metadata is
        // decoded. Nothing happens for a handle reading through `pread`.
        self.handle.refresh_read_source();

        // Re-read superblock to get latest EOF and root group address.
        // Only v2/v3 superblocks support SWMR refresh.
        let sb = load_bound_v2v3(&mut self.handle, self.intent)?;

        let ctx = FormatContext {
            sizeof_addr: sb.sizeof_offsets,
            sizeof_size: sb.sizeof_lengths,
        };

        // The superblock extension can also have changed under SWMR (a new
        // free-space or shared-message table), so re-read it before the walk.
        let (meta, ext) = Self::read_extension_and_meta(
            &self.handle,
            ctx,
            self.meta.btree,
            sb.superblock_extension_address,
            false,
        )?;

        // Re-read root group object header, following continuation blocks.
        let (root_header, _) = Self::read_object_header_full(
            &self.handle,
            &meta,
            sb.root_group_object_header_address,
        )?;

        let root_link_storage = describe_link_storage(&root_header, &meta.ctx);

        // Every entry read before goes: a lookup from here on reads the file
        // as the writer has left it.
        self.meta = meta;
        self.ext = ext;
        self.source = Source::Disk(Box::new(Disk::new(
            sb.root_group_object_header_address,
            &root_header,
            &self.meta.ctx,
        )));
        self.datasets = DatasetTable::default();
        self.unreadable = Default::default();
        self.unloaded = Default::default();
        self.root_link_storage = root_link_storage;
        self.group_aliases = Default::default();
        self.links = Default::default();
        self.unread = Default::default();
        self.unnamed = Default::default();
        self.link_info_errors = Default::default();
        self.members = Default::default();
        self.datatypes = Default::default();
        // Every open resolves its virtual dataset's extent afresh against
        // the new catalog: `H5D__refresh` reloads the dataset's metadata,
        // and with it the layout that held the extent (H5Dint.c:3981).
        self.opens.reset_resolved();

        Ok(())
    }

    /// Read the chunks of dataset `name` that `req.target` overlaps into
    /// `output`, looking each one up in the dataset's chunk index
    /// ([`chunk_lookup::find`]).
    ///
    /// Only the overlapping chunks are looked up, so a read of one frame of a
    /// growing dataset decodes the index blocks on the way to that frame's
    /// chunks and nothing else. Scatters only; `output` must already be sized
    /// to the target extent. Every byte of it is defined before this returns
    /// `Ok`: what no chunk covers is what a chunk not in the index reads as,
    /// laid by [`place_chunk_jobs`].
    fn read_chunked(
        &self,
        pos: usize,
        req: ChunkReadRequest,
        output: &mut [MaybeUninit<u8>],
    ) -> IoResult<()> {
        let view = self.chunk_index_view(pos)?.ok_or_else(|| {
            let name = &self.datasets[pos].name;
            crate::io::IoError::InvalidState(format!("dataset '{name}' is not chunked"))
        })?;
        // The implicit index is only ever chosen for an unfiltered dataset
        // (`H5D__none_idx_create`): its chunks are raw whatever else the
        // header claims.
        let req = match view.kind() {
            IndexKind::Implicit => ChunkReadRequest {
                pipeline: None,
                ..req
            },
            _ => req,
        };
        let element_size = self.datasets[pos].datatype.element_size() as u64;
        let dims = &self.datasets[pos].dataspace.dims;
        let skip_edges = self.datasets[pos].layout.dont_filter_partial_bound_chunks();
        let geo = ChunkOutputGeometry {
            dims,
            chunk_dims: view.chunk_dims(),
            element_size,
        };
        if let Some(session) = self.datasets.session_chunks(pos) {
            return self.read_session_chunks(pos, session, &view, req, &geo, output);
        }
        if view.index_address() == UNDEF_ADDR || output.is_empty() {
            // Nothing stored or nothing wanted: the empty plan makes the
            // whole output fill.
            return place_chunk_jobs(&self.handle, Vec::new(), &[], req, &geo, None, output);
        }

        let cache = self.datasets.chunk_cache(pos, view.index_address());
        let ranges = req.target.chunk_ranges(dims, view.chunk_dims());
        let mut jobs = Vec::new();
        let mut coords = Vec::new();
        if ranges.iter().all(|r| !r.is_empty()) {
            cache.with_blocks(|blocks| -> IoResult<()> {
                // Row-major over the overlapping chunks, the order a full
                // read would meet them in the file.
                let mut at: Vec<u64> = ranges.iter().map(|r| r.start).collect();
                'chunks: loop {
                    if let Some(rec) = chunk_lookup::find_stored(&self.handle, &view, blocks, &at)?
                    {
                        let filtered = chunk_grid::chunk_pipeline(
                            req.pipeline,
                            skip_edges,
                            dims,
                            view.chunk_dims(),
                            &at,
                        )
                        .is_some();
                        jobs.push(Some(ChunkReadJob {
                            addr: rec.addr,
                            len: rec.read_len(filtered, view.chunk_bytes())?,
                            filter_mask: filtered.then_some(rec.mask),
                        }));
                        coords.extend_from_slice(&at);
                    }
                    for d in (0..at.len()).rev() {
                        at[d] += 1;
                        if at[d] < ranges[d].end {
                            continue 'chunks;
                        }
                        at[d] = ranges[d].start;
                    }
                    return Ok(());
                }
            })?;
        }
        place_chunk_jobs(
            &self.handle,
            jobs,
            &coords,
            req,
            &geo,
            Some(&cache.images),
            output,
        )
    }

    /// Whether the write session's cache holds chunks of the dataset at
    /// `pos`, which `H5D__read` reads through though no storage is allocated
    /// (`H5D__chunk_is_data_cached`, H5Dio.c:245-249 at eeba6ab8).
    fn data_cached(&self, pos: usize) -> bool {
        self.datasets
            .session_chunks(pos)
            .is_some_and(SessionChunks::holds_any)
    }

    /// [`Self::read_chunked`] of a write session's dataset through the
    /// session's chunk cache, `session`: each chunk the read touches is served
    /// by the cache, or, when it is stored, read whole and handed to the cache,
    /// in row-major order, as `H5D__chunk_read` locks each chunk
    /// (H5Dchunk.c:3129-3166 at eeba6ab8). A chunk neither held nor stored
    /// reads as one not in the index, and is not cached.
    fn read_session_chunks(
        &self,
        pos: usize,
        session: &dyn SessionChunks,
        view: &ChunkIndexView,
        req: ChunkReadRequest,
        geo: &ChunkOutputGeometry,
        output: &mut [MaybeUninit<u8>],
    ) -> IoResult<()> {
        let ChunkReadRequest {
            pipeline,
            target,
            fill,
            fill_time,
            dst,
        } = req;
        let dims = geo.dims;
        let rank = dims.len();
        let ranges = target.chunk_ranges(dims, geo.chunk_dims);
        if output.is_empty() || ranges.iter().any(|r| r.is_empty()) {
            return Ok(());
        }
        let skip_edges = self.datasets[pos].layout.dont_filter_partial_bound_chunks();
        let zeros = vec![0u64; rank];
        let place = ChunkPlacement::resolve(geo, target, &zeros);

        let mut touched: Vec<(Vec<u64>, Option<ChunkReadJob>)> = Vec::new();
        let mut gaps = false;
        let index = (view.index_address() != UNDEF_ADDR)
            .then(|| self.datasets.chunk_cache(pos, view.index_address()));
        let mut at: Vec<u64> = ranges.iter().map(|r| r.start).collect();
        'chunks: loop {
            let rec = match &index {
                Some(index) => index.with_blocks(|blocks| {
                    chunk_lookup::find_stored(&self.handle, view, blocks, &at)
                })?,
                None => None,
            };
            let job = match rec {
                Some(rec) => {
                    let filtered = chunk_grid::chunk_pipeline(
                        pipeline,
                        skip_edges,
                        dims,
                        view.chunk_dims(),
                        &at,
                    )
                    .is_some();
                    Some(ChunkReadJob {
                        addr: rec.addr,
                        len: rec.read_len(filtered, view.chunk_bytes())?,
                        filter_mask: filtered.then_some(rec.mask),
                    })
                }
                None => {
                    gaps |= !session.holds(&at);
                    None
                }
            };
            touched.push((at.clone(), job));
            for d in (0..rank).rev() {
                at[d] += 1;
                if at[d] < ranges[d].end {
                    continue 'chunks;
                }
                at[d] = ranges[d].start;
            }
            break;
        }
        // A chunk the cache lets go during the read is written, or was
        // stored already, so only a chunk neither held nor stored leaves the
        // fill showing.
        if gaps {
            Unwritten::missing_chunk(fill, fill_time)?.lay(output, dst);
        }

        let mut skipped: Vec<(usize, usize)> = Vec::new();
        let mut jobs = Vec::new();
        let mut admitted = Admitted {
            session,
            coords: std::collections::VecDeque::new(),
        };
        for (at, job) in touched {
            let naccessed = ChunkOverlap::of(&place, &at).map_or(0, |o| o.bytes(geo.element_size));
            let mut copy = |image: &[u8]| copy_chunk_runs(image, output, &place, &at, &mut skipped);
            match session.read_cached(&at, naccessed, dims, &mut copy) {
                Some(copied) => copied?,
                None => {
                    if let Some(job) = job {
                        session.admit(&at, naccessed, dims);
                        admitted.coords.push_back(at);
                        jobs.push(Some(job));
                    }
                }
            }
        }
        if !jobs.is_empty() {
            let sinks = std::iter::repeat_with(|| ChunkSink::Staged)
                .take(jobs.len())
                .collect();
            let decoded =
                read_and_decompress_chunks(&self.handle, pipeline, jobs, sinks, geo.image_bytes())?;
            let image_bytes = geo.image_bytes().unwrap_or(0);
            for chunk in decoded {
                let (ChunkDecoded::Image(image), Some(at)) = (chunk, admitted.coords.pop_front())
                else {
                    unreachable!("every admitted chunk is staged");
                };
                let copied = copy_chunk_runs(&image, output, &place, &at, &mut skipped);
                session.loaded(&at, (image.len() as u64 == image_bytes).then_some(image));
                copied?;
            }
        }
        for (dst, len) in skipped {
            fill_tiled_into(&mut output[dst..dst + len], fill.element()?);
        }
        Ok(())
    }

    /// The chunk index of the dataset at `pos`, as its catalog entry describes
    /// it; `None` when the dataset is not chunked.
    fn chunk_index_view(&self, pos: usize) -> IoResult<Option<ChunkIndexView>> {
        let info = &self.datasets[pos];
        ChunkIndexView::new(
            &info.layout,
            &info.dataspace.dims,
            info.dataspace.max_dims.as_deref(),
            info.datatype.element_size() as u64,
            &self.meta,
            self.handle.file_size()?,
        )
    }

    /// Read variable-length string data from a dataset.
    ///
    /// h5py stores vlen strings as global heap references. Each element
    /// in the raw data is a (collection_address, object_index) pair that
    /// points to a string blob in a global heap collection.
    ///
    /// Returns a `Vec<String>` with one entry per element.
    pub fn read_vlen_strings(&self, name: &str) -> IoResult<Vec<String>> {
        // A vlen string is a vlen sequence of `u8` reinterpreted as UTF-8.
        // The global-heap walk is identical; decode the raw object bytes.
        let objects = self.read_vlen_objects(name)?;
        try_collected(
            objects.len(),
            objects.into_iter().map(|bytes| Ok(lossy_string(&bytes)?)),
        )
    }

    /// Read a 1-D variable-length byte-array dataset (vlen sequence of `u8`).
    ///
    /// Returns a `Vec<Vec<u8>>` with one byte array per element. Missing or
    /// undefined references yield an empty `Vec`.
    pub fn read_vlen_bytes(&self, name: &str) -> IoResult<Vec<Vec<u8>>> {
        self.read_vlen_objects(name)
    }

    /// Shared owner of the global-heap walk for variable-length datasets.
    ///
    /// Each element of the raw data is a vlen reference (collection address +
    /// object index) into a global heap collection. Returns the raw object
    /// bytes for each element, with an empty `Vec` for undefined/missing
    /// references. Both `read_vlen_strings` (UTF-8 view) and `read_vlen_bytes`
    /// (raw view) layer on top of this.
    fn read_vlen_objects(&self, name: &str) -> IoResult<Vec<Vec<u8>>> {
        let found = self.locate(name)?;
        found.read_vlen_objects(&found.read_view()?)
    }

    /// [`read_vlen_bytes`](Self::read_vlen_bytes) of the dataset at `pos`.
    fn read_vlen_objects_at(
        &self,
        origin: &Self,
        pos: usize,
        view: &ReadView,
    ) -> IoResult<Vec<Vec<u8>>> {
        let info = &self.datasets[pos];
        let name = &info.name;
        let external_files = &info.external_files;
        let total_elements = crate::format::bytes::to_usize(
            (view.dims(info).iter()).fold(1u64, |acc, &d| acc.saturating_mul(d)),
        )?;

        let raw = match &info.layout {
            _ if !external_files.is_empty() => self.read_dataset_raw_at(origin, pos, view)?,
            DataLayoutMessage::Contiguous { address, size, .. } if *address != UNDEF_ADDR => {
                self.handle.read_at(*address, *size)?
            }
            DataLayoutMessage::Compact { data, .. } => data.clone(),
            // Chunked storage, or a block never written, which reads as the
            // fill value.
            _ => self.read_dataset_raw_at(origin, pos, view)?,
        };

        self.vlen_objects_in(&raw, total_elements, name)
    }

    /// The first `count` variable-length references in `raw`, each resolved
    /// through the global heap to its object's bytes, an empty `Vec` for an
    /// undefined one; `owner` names what holds them in an error.
    fn vlen_objects_in(&self, raw: &[u8], count: usize, owner: &str) -> IoResult<Vec<Vec<u8>>> {
        let ref_size = vlen_reference_size(&self.meta.ctx);
        // The extent is the file's claim; the loop below stops at the image
        // it actually read, so the reservation is bounded by that image.
        let mut items: Vec<Vec<u8>> = with_room(count.min(raw.len() / ref_size))?;

        // Cache global heap collections to avoid re-reading.
        // Store as (collection, index→offset lookup) for O(1) object access.
        let mut heap_cache: std::collections::HashMap<
            u64,
            (GlobalHeapCollection, std::collections::HashMap<u16, usize>),
        > = std::collections::HashMap::new();

        for i in 0..count {
            let offset = i * ref_size;
            if offset + ref_size > raw.len() {
                break;
            }

            let (_seq_len, collection_addr, obj_index) =
                decode_vlen_reference(&raw[offset..], &self.meta.ctx)?;

            if collection_addr == UNDEF_ADDR || collection_addr == 0 {
                items.push(Vec::new());
                continue;
            }

            // Read or get cached global heap collection
            if let std::collections::hash_map::Entry::Vacant(e) = heap_cache.entry(collection_addr)
            {
                let coll = self.read_heap_collection(collection_addr)?;
                let lookup = map_of(coll.objects.iter().enumerate().map(|(i, o)| (o.index, i)))?;
                e.insert((coll, lookup));
            }

            let idx = u16::try_from(obj_index).map_err(|_| {
                crate::io::IoError::InvalidState(format!(
                    "global heap object index {obj_index} does not fit the 16-bit on-disk field \
                     (element {i} of \"{owner}\")"
                ))
            })?;
            let (coll, lookup) = &heap_cache[&collection_addr];
            let &oi = lookup.get(&idx).ok_or_else(|| {
                crate::io::IoError::InvalidState(format!(
                    "global heap object {idx} not found in the collection at address \
                     {collection_addr:#x} (element {i} of \"{owner}\")"
                ))
            })?;
            items.push(copied(&coll.objects[oi].data)?);
        }

        Ok(items)
    }

    /// Read a slice (hyperslab) of a dataset, whatever its layout.
    ///
    /// Contiguous and compact datasets are read run by run; a chunked one
    /// reads only the chunks the selection overlaps, and any gap the writer
    /// never filled comes back as the fill value.
    ///
    /// `starts` and `counts` define the N-dimensional selection:
    /// `starts[d]` is the first index along dim d, `counts[d]` is how many.
    /// Returns the selected data in row-major order.
    pub fn read_slice(&self, name: &str, starts: &[u64], counts: &[u64]) -> IoResult<Vec<u8>> {
        let found = self.locate(name)?;
        found.read_slice(&found.read_view()?, starts, counts)
    }

    /// [`read_slice`](Self::read_slice) of the dataset at `pos`.
    fn read_slice_at(
        &self,
        origin: &Self,
        pos: usize,
        view: &ReadView,
        starts: &[u64],
        counts: &[u64],
    ) -> IoResult<Vec<u8>> {
        let sel = SliceRead {
            origin,
            view,
            starts,
            counts,
            depth: 0,
            dst: ReadDst::Fresh,
        };
        let (datatype, out_bytes) = self.slice_size_and_datatype(pos, &sel)?;
        // The selection lands in the vector this returns:
        // `read_slice_into_unconverted` defines every byte of the buffer it is
        // handed, so there is nothing to zero first and nothing to copy after.
        let mut image =
            read_image_into_new::<u8, _, _>(crate::format::bytes::to_usize(out_bytes)?, |image| {
                self.read_slice_into_unconverted(pos, &sel, image)
            })?;
        Self::apply_post_filter_conversion(&mut image, datatype)?;
        Ok(image)
    }

    /// Read a hyperslab of the dataset at `pos` straight into a
    /// caller-provided buffer (no allocation).
    ///
    /// `out.len()` must equal `product(counts) * element_size`; otherwise an
    /// error is returned. The no-allocation counterpart of
    /// [`read_slice`](Self::read_slice) and the zero-copy entry point for
    /// reading a selection directly into a pinned/registered host buffer for an
    /// H2D transfer. `sel.dst` is the caller's destination fact ([`ReadDst`]).
    fn read_slice_into_at(
        &self,
        pos: usize,
        sel: &SliceRead,
        out: &mut [MaybeUninit<u8>],
    ) -> IoResult<()> {
        let (datatype, out_bytes) = self.slice_size_and_datatype(pos, sel)?;
        if out.len() as u64 != out_bytes {
            return Err(crate::io::IoError::InvalidState(format!(
                "read_slice_into: buffer is {} bytes but selection needs {}",
                out.len(),
                out_bytes
            )));
        }
        Self::read_unpacked(out, datatype, sel.dst, |out, dst| {
            self.read_slice_into_unconverted(pos, &SliceRead { dst, ..*sel }, out)
        })
    }

    /// [`read_slice_into_at`](Self::read_slice_into_at) with `out` holding
    /// the elements as `mem`.
    fn read_slice_into_as_at(
        &self,
        pos: usize,
        sel: &SliceRead,
        mem: &DatatypeMessage,
        out: &mut [MaybeUninit<u8>],
    ) -> IoResult<()> {
        let info = &self.datasets[pos];
        check_hyperslab(sel.view.dims(info), sel.starts, sel.counts)?;
        let out_bytes = saturating_byte_len(sel.counts, mem.element_size() as u64);
        if out.len() as u64 != out_bytes {
            return Err(crate::io::IoError::InvalidState(format!(
                "read_slice_into: buffer is {} bytes but selection needs {}",
                out.len(),
                out_bytes
            )));
        }
        let to_memory = ToMemory::of(info, mem)?;
        Self::read_unpacked(out, mem, sel.dst, |out, dst| {
            self.read_source_box_into(pos, &SliceRead { dst, ..*sel }, &to_memory, out)
        })
    }

    /// Logical byte size of a hyperslab (`product(counts) * element_size`) with
    /// the datatype needed for the post-filter conversion.
    fn slice_size_and_datatype(
        &self,
        pos: usize,
        sel: &SliceRead,
    ) -> IoResult<(&DatatypeMessage, u64)> {
        let info = &self.datasets[pos];
        // Bounds first: a selection the extent does not admit is refused
        // before its byte size is computed, so an oversized count is reported
        // as such rather than as a failed allocation.
        check_hyperslab(sel.view.dims(info), sel.starts, sel.counts)?;
        let out_bytes = saturating_byte_len(sel.counts, info.datatype.element_size() as u64);
        Ok((&info.datatype, out_bytes))
    }

    /// Fill `out` with a hyperslab selection, before the post-filter datatype
    /// conversion. The single owner of read-destination semantics for slice
    /// reads (mirrors [`read_dataset_raw_into_unconverted`](Self::read_dataset_raw_into_unconverted)):
    /// it validates the selection, then fully defines every byte of `out`
    /// (contiguous/compact runs cover the whole selection; chunked layouts
    /// pre-fill with the tiled fill value and scatter only overlapping chunks).
    /// Both [`read_slice`](Self::read_slice) and [`read_slice_into_at`](Self::read_slice_into_at)
    /// wrap it and apply the conversion exactly once.
    ///
    /// `out.len()` must equal `product(counts) * element_size`. `depth`
    /// counts virtual-dataset nesting for a caller reached through
    /// [`read_virtual_into`](Self::read_virtual_into); pass `0` for a
    /// top-level call. `dst` is the caller's destination fact ([`ReadDst`]):
    /// whether `out` is a fresh allocation or a buffer the caller keeps
    /// across reads, which decides whether a mapped contiguous read is priced
    /// at the cold or the warm row.
    fn read_slice_into_unconverted(
        &self,
        pos: usize,
        sel: &SliceRead,
        out: &mut [MaybeUninit<u8>],
    ) -> IoResult<()> {
        let info = &self.datasets[pos];
        check_box(sel.view.dims(info), sel.starts, sel.counts)?;
        self.read_box_into_unconverted(pos, sel, out)
    }

    /// [`read_slice_into_unconverted`](Self::read_slice_into_unconverted)
    /// of a box the caller has checked.
    fn read_box_into_unconverted(
        &self,
        pos: usize,
        sel: &SliceRead,
        out: &mut [MaybeUninit<u8>],
    ) -> IoResult<()> {
        let &SliceRead {
            view,
            starts,
            counts,
            dst,
            ..
        } = sel;
        let info = &self.datasets[pos];
        let dims = view.dims(info);
        let element_size = info.datatype.element_size() as u64;
        let fill = &info.fill;
        let external_files = &info.external_files;

        if !self.data_cached(pos) && read_unallocated(info, out, dst)? {
            return Ok(());
        }

        match &info.layout {
            _ if !external_files.is_empty() => {
                // Same coalesced run geometry as the normal contiguous case
                // below, but each run is read through the external file
                // list instead of straight from this file (H5D__efl_read,
                // H5Defl.c) — `src_off` is already dataset-relative, which
                // is exactly what `read_external_file_bytes` walks slots by.
                let prefix = self.extfile_prefix_of(view.access());
                for_each_contiguous_run(
                    dims,
                    starts,
                    counts,
                    element_size,
                    |src_off, out_off, len| {
                        read_external_file_bytes(
                            external_files,
                            prefix.as_deref(),
                            src_off,
                            &mut out[out_off..out_off + len],
                        )
                    },
                )?;
            }
            DataLayoutMessage::Contiguous { address, .. } => {
                // Read the selection's maximal contiguous runs through a
                // sieve. Trailing full-selected dimensions coalesce, so a
                // slice like `[:, r0:r1, :]` of `[nproj, nz, nx]` becomes
                // `nproj` runs of `(r1-r0)*nx` elements instead of
                // `nproj*(r1-r0)` per-`nx`-row runs. The 1-D case folds to a
                // single run. The runs cover the whole selection, so every
                // byte of `out` is written.
                let stamps = self.dataset_stamps(pos);
                let read = |at: u64, into: &mut [MaybeUninit<u8>], dst: ReadDst| {
                    self.read_contiguous_run(&info.name, *address, at, into, dst, stamps)
                };
                let lender = stamps.is_none().then_some(Lender {
                    handle: &self.handle,
                    base: *address,
                });
                let mut sieve = Sieve::new(read, lender, out, dst);
                for_each_contiguous_row(dims, starts, counts, element_size, |row| sieve.push(row))?;
                sieve.flush()?;
            }
            DataLayoutMessage::Compact { data, .. } => {
                // Same coalesced geometry, copying from the in-memory full
                // dataset instead of reading from the file.
                for_each_contiguous_row(dims, starts, counts, element_size, |row| {
                    copy_row(out, data, &row)
                })?;
            }
            DataLayoutMessage::ChunkedV3 { .. } | DataLayoutMessage::ChunkedV4 { .. } => {
                // Only the chunks overlapping the selection are looked up and
                // read, and only their intersection with it is scattered into
                // the slice buffer; whatever no chunk covers reads as a chunk
                // not in the index does.
                // The unconverted read keeps the post-filter conversion to
                // exactly once, in the wrappers.
                self.read_chunked(
                    pos,
                    ChunkReadRequest {
                        pipeline: info.filter_pipeline.as_ref(),
                        target: ChunkTarget::Slice { starts, counts },
                        fill,
                        fill_time: info.fill_write_time,
                        dst,
                    },
                    out,
                )?;
            }
            DataLayoutMessage::Virtual { .. } => {
                self.read_virtual_into(pos, sel, &info.datatype, out)?;
            }
        }
        Ok(())
    }

    /// Read a strided hyperslab — h5py's stepped slicing (`ds[a:b:s]`) or
    /// the general `start`/`stride`/`count`/`block` form of
    /// `H5Sselect_hyperslab` — into a caller-provided buffer.
    ///
    /// One tuple per dimension: `start[d]` is the first index, `stride[d]`
    /// the spacing between selected blocks (`1` = the classic contiguous
    /// selection [`read_slice`](Self::read_slice) reads), `count[d]` how
    /// many blocks, and `block[d]` how many contiguous elements each block
    /// covers. `out` is row-major over `count[d] * block[d]` per dimension —
    /// exactly the shape h5py's stepped slicing produces — and `out.len()`
    /// must equal that times the element size.
    ///
    /// Built on the same selection-decomposition primitives the virtual
    /// dataset reader uses for its per-mapping scatter
    /// ([`Selection::resolve`], [`read_placements`]) rather than a
    /// second box walker: the requested selection and a densely-packed
    /// "output" selection sharing the same `count` hold the same elements in
    /// the same order, so pairing the two element streams places each one
    /// where h5py's stepped slicing puts it, and each source box is read with
    /// the ordinary per-layout selective read
    /// ([`read_slice_into_unconverted`](Self::read_slice_into_unconverted)).
    ///
    /// The single owner of read-destination semantics for stepped selections:
    /// it defines every byte of `out` before returning `Ok`, so a typed caller
    /// reads straight into the vector it keeps rather than into a byte buffer
    /// it then copies.
    fn read_hyperslab_into_at(
        &self,
        origin: &Self,
        pos: usize,
        view: &ReadView,
        hyperslab: &RegularHyperslab,
        out: &mut [MaybeUninit<u8>],
    ) -> IoResult<()> {
        let RegularHyperslab { count, block, .. } = hyperslab;
        let info = &self.datasets[pos];
        let dims = view.dims(info);
        let datatype = &info.datatype;
        let element_size = datatype.element_size() as u64;
        let rank = dims.len();

        check_hyperslab_read(dims, hyperslab)?;
        let out_bytes = saturating_byte_len(
            &(0..rank)
                .map(|d| count[d].saturating_mul(block[d]))
                .collect::<Vec<u64>>(),
            element_size,
        );
        if out.len() as u64 != out_bytes {
            return Err(crate::io::IoError::InvalidState(format!(
                "read_hyperslab_into: buffer is {} bytes but selection needs {out_bytes}",
                out.len(),
            )));
        }
        if count.contains(&0) || block.contains(&0) {
            return Ok(());
        }

        let src_sel = Selection::Hyperslab {
            rank,
            form: Hyperslab::Regular(hyperslab.clone()),
        };
        let out_dims: Vec<u64> = (0..rank)
            .map(|d| count[d].saturating_mul(block[d]))
            .collect();
        // A densely-packed selection sharing the same `count`: it holds the
        // same elements as `src_sel` in the same order, and its extent is the
        // output buffer, so pairing the two element streams lands every
        // source element at its h5py stepped-slicing position.
        let dst_sel = Selection::Hyperslab {
            rank,
            form: Hyperslab::Regular(RegularHyperslab {
                start: vec![0u64; rank],
                stride: block.to_vec(),
                count: count.to_vec(),
                block: block.to_vec(),
            }),
        };

        // `read_placements` is shared with the virtual-dataset read, where a
        // target selection may legitimately leave elements untouched, so it
        // carries no whole-output guarantee of its own: zero first, exactly
        // as the allocating form always did.
        let out = Byte::init(out);
        let (mut placements, mut words) = (Vec::new(), Vec::new());
        place_in_region(
            &dst_sel.resolve(&out_dims)?,
            &out_dims,
            &vec![0; out_dims.len()],
            &out_dims,
            &mut placements,
            &mut words,
        )?;
        read_placements(
            SourceRead {
                read: |starts: &[u64],
                       counts: &[u64],
                       buf: &mut [MaybeUninit<u8>],
                       dst: ReadDst| {
                    let sel = SliceRead {
                        origin,
                        view,
                        starts,
                        counts,
                        depth: 0,
                        dst,
                    };
                    self.read_slice_into_unconverted(pos, &sel, buf)
                },
                whole: ToMemory::of(info, datatype)?.writes_whole(),
            },
            &src_sel.resolve(dims)?,
            &placements,
            element_size,
            out,
            &mut Vec::new(),
            &mut words,
        )?;
        Self::apply_post_filter_conversion(out, datatype)
    }

    /// Read a list of coordinates in one call — h5py fancy indexing with a
    /// coordinate list (`H5S_SEL_POINTS`) — into a caller-provided buffer.
    ///
    /// `points[i]` is a `rank`-length coordinate; `out` holds one element per
    /// point, `element_size` bytes each, in the same order as `points` (point
    /// selection order is significant, see [`PointSelection`]), so `out.len()`
    /// must equal `points.len() * element_size`. Backed by
    /// [`Selection::Points`] and [`Selection::to_boxes`] — the same
    /// decomposition [`read_hyperslab_into_at`](Self::read_hyperslab_into_at) and
    /// the virtual dataset reader use — each point's 1-element box is read
    /// with the ordinary per-layout selective read
    /// ([`read_slice_into_unconverted`](Self::read_slice_into_unconverted)).
    /// A 1-element box is already a flat `element_size`-byte run, so
    /// placing it needs no further run-decomposition
    /// ([`for_each_dual_run`] would degenerate to exactly this copy).
    ///
    /// One element-sized box per point covers the buffer exactly, so every
    /// byte of `out` is defined before it returns `Ok` and a typed caller
    /// reads straight into the vector it keeps.
    /// `dst` is the caller's destination fact ([`ReadDst`]) for `out` — a
    /// required argument rather than a defaulted wrapper, since unlike the
    /// raw/slice pair this read has no kept-buffer caller to assert it for.
    fn read_points_into_at(
        &self,
        origin: &Self,
        pos: usize,
        view: &ReadView,
        points: &[Vec<u64>],
        out: &mut [MaybeUninit<u8>],
        dst: ReadDst,
    ) -> IoResult<()> {
        let info = &self.datasets[pos];
        let dims = view.dims(info);
        let datatype = &info.datatype;
        let element_size = datatype.element_size() as u64;
        let rank = dims.len();

        // `H5Sselect_elements` refuses a scalar before it looks at a point
        // (H5Spoint.c:2468-2469 at eeba6ab8); each point is a one-element box.
        if dims.is_empty() {
            return Err(HyperslabError::Scalar.into());
        }
        let sel = PointSelection {
            rank,
            points: collected(points.len(), points.iter().cloned())?,
        };
        sel.check()?;
        let one = vec![1; rank];
        for p in points {
            check_hyperslab(dims, p, &one)?;
        }
        let boxes = Selection::Points(sel).to_boxes(dims)?;

        let es = element_size as usize;
        if out.len() != points.len() * es {
            return Err(crate::io::IoError::InvalidState(format!(
                "read_points_into: buffer is {} bytes but {} points need {}",
                out.len(),
                points.len(),
                points.len() * es
            )));
        }
        Self::read_unpacked(out, datatype, dst, |out, dst| {
            for (i, (starts, counts)) in boxes.iter().enumerate() {
                let sel = SliceRead {
                    origin,
                    view,
                    starts,
                    counts,
                    depth: 0,
                    dst,
                };
                self.read_slice_into_unconverted(pos, &sel, &mut out[i * es..(i + 1) * es])?;
            }
            Ok(())
        })
    }

    /// Read one chunk's raw (still-filtered) bytes and its filter mask —
    /// the read half of `H5Dread_chunk` (h5py:
    /// `Dataset.id.read_direct_chunk`).
    ///
    /// `chunk_coords` is the chunk's position in the chunk grid, one
    /// coordinate per dimension counted in chunks (not elements) — the same
    /// addressing [`write_chunk_raw_at`](crate::dataset::H5Dataset::write_chunk_raw_at)
    /// uses on the write side. The bytes returned are exactly what is
    /// stored on disk: filtered/compressed if the dataset has a filter
    /// pipeline, with no decompression applied — the caller runs the
    /// pipeline itself (honoring the returned mask, which marks any filter
    /// this particular chunk skipped) if it wants decoded data.
    ///
    /// Resolved through the same per-chunk index lookup the decoded reads use
    /// ([`chunk_lookup::find`]), so it decodes only the index blocks on the
    /// way to this one chunk.
    ///
    /// `Ok(None)` when no chunk is there yet: the index holds none at those
    /// coordinates, or they lie beyond the extent last read (a SWMR reader's
    /// extent at its last refresh) though inside the maximum shape. `Err`
    /// when the dataset is not chunked or `chunk_coords` has the wrong rank or
    /// lies outside the maximum shape's chunk grid.
    pub fn read_chunk_raw(
        &self,
        name: &str,
        chunk_coords: &[u64],
    ) -> IoResult<Option<(Vec<u8>, u32)>> {
        let found = self.locate(name)?;
        found.opened_info()?;
        let Located { owner, pos, .. } = found;
        let view = owner.chunk_index_view(pos)?.ok_or_else(|| {
            crate::io::IoError::InvalidState(format!("dataset '{name}' is not chunked"))
        })?;
        let cache = owner.datasets.chunk_cache(pos, view.index_address());
        let Some(rec) = cache
            .with_blocks(|blocks| chunk_lookup::find(&owner.handle, &view, blocks, chunk_coords))?
        else {
            return Ok(None);
        };
        Ok(Some((
            owner.handle.read_at(rec.addr, rec.nbytes)?,
            rec.mask,
        )))
    }

    /// [`read_chunk_raw`](Self::read_chunk_raw), with a chunk that is not
    /// there an `Err` rather than `None`.
    pub fn read_chunk_raw_at(&self, name: &str, chunk_coords: &[u64]) -> IoResult<(Vec<u8>, u32)> {
        self.read_chunk_raw(name, chunk_coords)?.ok_or_else(|| {
            crate::io::IoError::InvalidState(format!(
                "chunk at coordinates {chunk_coords:?} has not been written"
            ))
        })
    }
}

/// Adapts a `FileHandle` to the `BlockReader` trait used by the fractal-heap
/// walker, so heap blocks can be fetched from the open file.
///
/// The handle is shared, not exclusive: every read takes `&self`, so the
/// writer can walk a structure it is about to free while holding only
/// `&self` itself.
pub(crate) struct HandleBlockReader<'a> {
    pub(crate) handle: &'a FileHandle,
}

/// One object's attribute set, or the reason it could not be read whole.
///
/// [`AttributeEntry`] carries a per-attribute failure, which needs a name to
/// hang on. Two failures have none. A dense set is indexed by name *hash*, so
/// a heap or index that will not read yields no names at all; and an attribute
/// message too damaged to yield its own name cannot be listed under one
/// either. The only listing that can report those honestly is the object's, so
/// this type carries the object-scope reason beside the entries, and every
/// accessor that would present the set as whole returns the reason instead.
///
/// The entries are deliberately unreachable while the set is incomplete: the
/// only way out is [`Self::into_complete`], which refuses. That is what keeps
/// the writer from rebuilding an object header out of a partial set and
/// deleting the attributes it never saw.
///
/// An incomplete set still answers what libhdf5 answers without decoding the
/// members that failed: a lookup by name that reaches its answer first, and
/// the count.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ObjectAttributes {
    entries: Vec<AttributeEntry>,
    incomplete: Option<Incomplete>,
    /// The count `H5O__attr_count_real` gives when it is not the number of
    /// attributes read: none for a version-2 header with no attribute info
    /// message, whose attributes still list and open (H5Oattribute.c:1640 at
    /// eeba6ab8), and libhdf5's running `nattrs` in a writer's session.
    count: Option<u64>,
    /// This object's own attribute creation-order policy, from the header
    /// flag bits `H5Pget_attr_creation_order` reads back
    /// (`attribute_creation_order`) — a structural fact about the header,
    /// known even when the entries above are `incomplete`.
    creation_order: CreationOrder,
    /// This object's own compact-vs-dense attribute storage, from the
    /// attribute info message's heap address (or its absence) — likewise a
    /// structural fact known even when the entries are `incomplete`.
    storage: AttributeStorage,
    /// The records of a dense set that do not decode, when they are its only
    /// gap and each has a name hash no other record has: see
    /// [`undecoded`](Self::undecoded).
    undecoded: Option<Vec<UndecodedAttribute>>,
}

/// A dense set's record whose attribute message does not decode, as stored.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct UndecodedAttribute {
    pub(crate) hash: u32,
    pub(crate) creation_index: Option<u16>,
    pub(crate) raw: Vec<u8>,
    pub(crate) reason: String,
}

impl ObjectAttributes {
    pub(crate) fn from_entries(
        entries: Vec<AttributeEntry>,
        creation_order: CreationOrder,
        storage: AttributeStorage,
        count: u64,
    ) -> Self {
        Self {
            entries,
            incomplete: None,
            count: Some(count),
            creation_order,
            storage,
            undecoded: None,
        }
    }

    /// This set with `records` in it besides its entries, each failing the
    /// lookups of its name hash.
    pub(crate) fn with_undecoded(mut self, records: &[UndecodedAttribute]) -> Self {
        if let Some(first) = records.first() {
            self.incomplete = Some(Incomplete {
                reason: first.reason.clone(),
                unread: Some(records.len() as u64),
                reach: Reach::Hashes(records.iter().map(|r| (r.hash, r.reason.clone())).collect()),
            });
        }
        self
    }

    /// A dense set whose only gap is records whose message does not decode,
    /// none shared and each under a name hash no other record has: its
    /// entries and those records. A lookup compares a record by name only
    /// on a hash match (H5Abtree2.c:232-238 at eeba6ab8), so these fail
    /// the lookups of their own hash and no other, in any tree that files
    /// them.
    pub(crate) fn undecoded(&self) -> Option<(&[AttributeEntry], &[UndecodedAttribute])> {
        self.undecoded
            .as_deref()
            .map(|records| (self.entries.as_slice(), records))
    }

    /// Record an attribute this collector could name.
    fn push(&mut self, entry: AttributeEntry) {
        self.entries.push(entry);
    }

    /// Record that the store itself could not be walked: the attribute info
    /// message, or the header of a dense set's name index. The first reason stands,
    /// here and in those below: it explains the earliest missing attributes.
    fn mark_unwalkable(&mut self, reason: String) {
        self.incomplete.get_or_insert(Incomplete {
            reason,
            unread: None,
            reach: Reach::Leading(0),
        });
    }

    /// Record a dense set whose name index counts `count` attributes that no
    /// lookup reaches.
    fn mark_unreachable(&mut self, reason: String, count: u64) {
        self.incomplete.get_or_insert(Incomplete {
            reason,
            unread: Some(count),
            reach: Reach::Leading(0),
        });
    }

    /// Record a compact attribute message that did not decode, after the
    /// entries pushed so far.
    fn mark_unread_message(&mut self, reason: String) {
        let leading = self.entries.len();
        let gap = self.incomplete.get_or_insert(Incomplete {
            reason,
            unread: Some(0),
            reach: Reach::Leading(leading),
        });
        if let Some(n) = &mut gap.unread {
            *n += 1;
        }
    }

    /// Record a dense set's name index, which counts `count` attributes, when
    /// a node or record of it did not read: `node` says why the first node
    /// did not.
    fn mark_unread_index(&mut self, count: u64, index: NameIndex<usize>, node: Option<String>) {
        let record = index.records.iter().find_map(|(_, r)| r.as_ref().err());
        let Some(reason) = record.cloned().or(node) else {
            return;
        };
        let unread = Some(count.saturating_sub(self.entries.len() as u64));
        self.incomplete.get_or_insert(Incomplete {
            reason,
            unread,
            reach: Reach::Index(index),
        });
    }

    /// Why this object's attributes cannot be listed, or `None` when the set
    /// is whole. Individual entries in a whole set may still be undecodable —
    /// [`AttributeEntry::unreadable_reason`] answers for those.
    pub fn unreadable_reason(&self) -> Option<&str> {
        self.incomplete.as_ref().map(|gap| gap.reason.as_str())
    }

    /// The committed datatypes whose headers a lookup of `name` reads: those
    /// of the attributes [`Self::lookup`] decodes.
    pub(crate) fn lookup_named_types(&self, name: &str) -> Vec<u64> {
        let (_, decoded) = self.lookup(name);
        decoded
            .into_iter()
            .filter_map(AttributeEntry::named_type)
            .collect()
    }

    /// The attribute `name`, `None` when the set does not hold it, or the
    /// reason the lookup fails: a member it must decode on the way did not
    /// decode, as `H5Aopen_by_name` and `H5Aexists` fail there. With it, the
    /// entries the lookup decodes: in a compact set every one up to the one
    /// it stops at, in a dense set those its search compares by name.
    fn lookup(&self, name: &str) -> (Found<'_>, Vec<&AttributeEntry>) {
        match self.incomplete.as_ref().map(|gap| &gap.reach) {
            Some(Reach::Index(index)) => return index.find(name, &self.entries),
            Some(Reach::Hashes(records)) => {
                let hash = crate::format::dense_attr::name_hash(name);
                if let Some((_, why)) = records.iter().find(|(h, _)| *h == hash) {
                    return (Err(why), Vec::new());
                }
            }
            _ => {}
        }
        let reached = match self.incomplete.as_ref().map(|gap| &gap.reach) {
            Some(Reach::Leading(n)) => &self.entries[..*n],
            _ => &self.entries[..],
        };
        let at = reached.iter().position(|a| a.name() == name);
        let decoded = if self.storage == AttributeStorage::Dense {
            let hash = crate::format::dense_attr::name_hash(name);
            reached
                .iter()
                .filter(|a| crate::format::dense_attr::name_hash(a.name()) == hash)
                .collect()
        } else {
            reached[..at.map_or(reached.len(), |i| i + 1)]
                .iter()
                .collect()
        };
        let found = match (at, &self.incomplete) {
            (Some(i), _) => Ok(Some(&reached[i])),
            (
                None,
                None
                | Some(Incomplete {
                    reach: Reach::Hashes(_),
                    ..
                }),
            ) => Ok(None),
            (None, Some(gap)) => Err(gap.reason.as_str()),
        };
        (found, decoded)
    }

    /// This object's own attribute creation-order policy —
    /// `H5Pget_attr_creation_order`'s answer, read off the object header's
    /// own flag bits rather than derived from the entries. Available even
    /// when the set is [`incomplete`](Self::unreadable_reason): it names
    /// nothing that failed to decode.
    pub fn creation_order(&self) -> CreationOrder {
        self.creation_order
    }

    /// This object's own compact-vs-dense attribute storage — h5py's
    /// `h5o.get_info(...).meta_size.attr.index_size` check, read off the
    /// attribute info message's heap address rather than derived from the
    /// entries. Available even when the set is
    /// [`incomplete`](Self::unreadable_reason).
    pub fn storage(&self) -> AttributeStorage {
        self.storage
    }

    /// This object's own attribute count as `H5Oget_info().num_attrs`
    /// reports it — the object header's count, not necessarily the same
    /// enumeration path as [`ordered_names`](Self::ordered_names).
    ///
    /// `H5O__attr_count_real` counts the store [`AttrForm`] picks, the one
    /// this set was read from, without decoding a member, so one that did not
    /// decode still counts; only a store that could not be walked has none.
    pub fn header_count(&self, owner: &str) -> IoResult<u64> {
        if let Some(count) = self.count {
            return Ok(count);
        }
        let read = self.entries.len() as u64;
        match &self.incomplete {
            None => Ok(read),
            Some(Incomplete {
                unread: Some(n), ..
            }) => Ok(read + n),
            Some(gap) => Err(incomplete_error(owner, &gap.reason)),
        }
    }

    /// The entries, once the set is known to be whole.
    ///
    /// The sole route from an `ObjectAttributes` to an owned entry list. A
    /// caller that rewrites the object header — the append path — must take
    /// this route, so an unread set stops the rewrite instead of erasing the
    /// attributes behind it.
    pub(crate) fn into_complete(self, owner: &str) -> IoResult<Vec<AttributeEntry>> {
        match self.incomplete {
            Some(gap) => Err(incomplete_error(owner, &gap.reason)),
            None => Ok(self.entries),
        }
    }

    /// The entries a lookup by name reaches in a compact set that is not
    /// whole: those ahead of the first message that does not decode.
    pub(crate) fn leading(&self) -> &[AttributeEntry] {
        match self.incomplete.as_ref().map(|gap| &gap.reach) {
            Some(Reach::Leading(n)) if self.storage == AttributeStorage::Compact => {
                &self.entries[..*n]
            }
            _ => &[],
        }
    }

    /// Put `entries` in place of [`leading`](Self::leading) ones.
    pub(crate) fn replace_leading(&mut self, entries: Vec<AttributeEntry>) {
        if self.storage != AttributeStorage::Compact {
            return;
        }
        if let Some(Incomplete {
            reach: Reach::Leading(n),
            ..
        }) = &mut self.incomplete
        {
            let len = entries.len();
            self.entries.splice(..*n, entries);
            *n = len;
        }
    }

    /// The entries, once the set is known to be whole, borrowed.
    fn complete(&self, owner: &str) -> IoResult<&[AttributeEntry]> {
        match &self.incomplete {
            Some(gap) => Err(incomplete_error(owner, &gap.reason)),
            None => Ok(&self.entries),
        }
    }

    /// This object's attribute names, once the set is known to be whole, in
    /// the order h5py's default iteration produces them: creation order when
    /// the object tracks it, name order otherwise
    /// (`H5A__compact_cmp_corder`/`H5A__compact_cmp_name` for compact
    /// storage, the matching v2 B-tree index for dense) — never the physical
    /// order the entries happen to sit in, which `entries` otherwise
    /// preserves for the writer's rewrite path.
    pub(crate) fn ordered_names(&self, owner: &str) -> IoResult<Vec<String>> {
        let mut ordered: Vec<&AttributeEntry> = self.complete(owner)?.iter().collect();
        if !ordered.is_empty() && ordered.iter().all(|e| e.creation_index().is_some()) {
            ordered.sort_by_key(|e| e.creation_index());
        } else {
            ordered.sort_by(|a, b| a.name().cmp(b.name()));
        }
        Ok(ordered.into_iter().map(|e| e.name().to_string()).collect())
    }
}

/// What a lookup by name finds in an attribute set: see
/// [`ObjectAttributes::lookup`].
type Found<'a> = Result<Option<&'a AttributeEntry>, &'a str>;

/// Why an attribute set is not whole, and what it can still answer.
#[derive(Debug, Clone, PartialEq)]
struct Incomplete {
    reason: String,
    /// How many stored attributes did not decode, or `None` when the store
    /// could not be walked and their number is unknown too.
    unread: Option<u64>,
    reach: Reach,
}

/// The entries a lookup by name gets to before it decodes a member that fails.
#[derive(Debug, Clone, PartialEq)]
enum Reach {
    /// The first `n`: `H5O__msg_iterate_real` decodes compact messages in
    /// header order, each ahead of the lookup's callback.
    Leading(usize),
    /// Those a search of a dense set's name index compares by name.
    Index(NameIndex<usize>),
    /// All but those whose name hash is one of these records', which do not
    /// decode: see [`ObjectAttributes::undecoded`].
    Hashes(Vec<(u32, String)>),
}

/// A dense store's name index as a lookup searches it: its nodes, and for
/// each record they hold by position, its name hash and what it holds or why
/// that did not read.
#[derive(Debug, Clone, PartialEq)]
struct NameIndex<T> {
    root: Option<Result<crate::format::chunk_index::btree_v2::Bt2Node, String>>,
    records: Vec<(u32, Result<T, String>)>,
}

impl<T> NameIndex<T> {
    /// Search for `name`, whose hash is `hash`, as `H5B2_find` searches a
    /// dense name index: a record is compared by hash, and by `name_of` only
    /// on a hash match, which reads its heap object (H5Abtree2.c:263,
    /// H5Gbtree2.c:219-240 at eeba6ab8); `compared` meets each one so read.
    fn search<'a>(
        &'a self,
        name: &[u8],
        hash: u32,
        name_of: impl Fn(&'a T) -> &'a [u8],
        mut compared: impl FnMut(&'a T),
    ) -> Result<Option<&'a T>, &'a str> {
        match &self.root {
            None => Ok(None),
            Some(Err(why)) => Err(why.as_str()),
            Some(Ok(root)) => root
                .find(
                    |at| {
                        let (record_hash, record) = &self.records[at];
                        match hash.cmp(record_hash) {
                            std::cmp::Ordering::Equal => {
                                let record = record.as_ref().map_err(String::as_str)?;
                                compared(record);
                                Ok(name.cmp(name_of(record)))
                            }
                            other => Ok(other),
                        }
                    },
                    |why| why,
                )
                .map(|at| at.and_then(|at| self.records[at].1.as_ref().ok())),
        }
    }
}

impl NameIndex<usize> {
    /// Search for `name` as `H5A__dense_open` does. With the result, the
    /// entries the search read.
    fn find<'a>(
        &'a self,
        name: &str,
        entries: &'a [AttributeEntry],
    ) -> (Found<'a>, Vec<&'a AttributeEntry>) {
        let mut decoded = Vec::new();
        let found = self
            .search(
                name.as_bytes(),
                crate::format::dense_attr::name_hash(name),
                |&e| entries[e].name().as_bytes(),
                |&e| decoded.push(&entries[e]),
            )
            .map(|e| e.map(|&e| &entries[e]));
        (found, decoded)
    }
}

fn stamp(bytes: &mut [u8], stamps: &Stamps) -> IoResult<()> {
    let patches = stamps
        .as_ref()
        .map_err(|reason| crate::io::IoError::InvalidState(reason.clone()))?;
    let held = bytes.len();
    for (at, image) in patches {
        usize::try_from(*at)
            .ok()
            .and_then(|at| bytes.get_mut(at..at.checked_add(image.len())?))
            .ok_or_else(|| {
                crate::io::IoError::InvalidState(format!(
                    "a reference stamp at byte {at} is past the {held} bytes it belongs to"
                ))
            })?
            .copy_from_slice(image);
    }
    Ok(())
}

/// Lay the part of each stamp that falls in `run`, which holds the image's
/// bytes from `src_off`, over it.
fn stamp_run(run: &mut [MaybeUninit<u8>], src_off: u64, stamps: &Stamps) -> IoResult<()> {
    let patches = stamps
        .as_ref()
        .map_err(|reason| crate::io::IoError::InvalidState(reason.clone()))?;
    let end = src_off + run.len() as u64;
    for (at, image) in patches {
        let from = (*at).max(src_off);
        let to = (*at + image.len() as u64).min(end);
        if from < to {
            use crate::format::bytes::to_usize;
            Byte::copy_in(
                &mut run[to_usize(from - src_off)?..to_usize(to - src_off)?],
                &image[to_usize(from - at)?..to_usize(to - at)?],
            );
        }
    }
    Ok(())
}

/// The one wording for "this object's attributes are not all here".
///
/// `Unsupported`, the same variant an undecodable dataset message raises: the
/// name is in the listing and the content is out of reach, which is what the
/// variant is for. Wrapping a `FormatError` here instead would put the same
/// condition behind two different public variants.
fn incomplete_error(owner: &str, reason: &str) -> crate::io::IoError {
    crate::io::IoError::Unsupported(format!(
        "attributes of '{owner}' cannot be read whole: {reason}"
    ))
}

/// Every attribute attached to an object, whichever storage it uses.
///
/// This is the only place attributes are pulled off an object header — reader
/// and writer alike. Compact storage keeps them as `Attribute` messages in the
/// header itself; once an object crosses the phase-change threshold libhdf5
/// moves *all* of them into a fractal heap named by the `Attribute Info`
/// message and leaves no attribute message behind
/// (`H5Oattribute.c::H5O__attr_create`). Scanning only the messages therefore
/// reports zero attributes for a dense object: a silent loss on read, and a
/// silent deletion when the writer rebuilds that object's header from what it
/// collected.
///
/// An attribute this crate cannot decode is kept, named, with the reason
/// attached: a listing that omitted it would report a file that does not
/// contain it. What cannot be named at all — a damaged attribute message, a
/// shared datatype or dataspace that does not resolve, an attribute info
/// message that will not decode, a dense set whose heap or name index will not
/// read — marks the whole set incomplete, so the object reports the failure
/// rather than a short list.
///
/// `addr` is the address of `header`.
pub(crate) fn collect_object_attributes(
    handle: &FileHandle,
    meta: &FileMeta,
    header: &ObjectHeader,
    format: ObjectFormat,
    addr: u64,
) -> ObjectAttributes {
    let ctx = &meta.ctx;
    let decode = |stored: &[u8], shared: bool| {
        crate::io::object_header_io::decode_attribute(
            handle,
            meta,
            stored,
            shared,
            &header.messages,
            addr,
            format,
        )
    };
    let mut attrs = ObjectAttributes {
        creation_order: header.attribute_creation_order(),
        count: (format == ObjectFormat::Modern
            && !header.messages.iter().any(|m| m.msg_type == MSG_ATTR_INFO))
        .then_some(0),
        ..ObjectAttributes::default()
    };
    // The message envelope carries a creation index only when the header says
    // the object tracks one; the field is not even encoded otherwise
    // (`H5O_SIZEOF_MSGHDR_OH`), so reading it as an index would report zero
    // for every attribute of an untracked object.
    let tracked = header.has_creation_order();
    match AttrForm::of(header, format, ctx) {
        Ok(AttrForm::Dense(info)) => {
            attrs.storage = AttributeStorage::Dense;
            use crate::format::dense_attr::DenseAttributeRecords;
            let dense = load_dense(
                handle,
                |br| crate::format::dense_attr::read_dense_attribute_records(&info, ctx, br),
                DenseAttributeRecords::checksum_mismatch,
            );
            match dense {
                Ok(DenseAttributeRecords::Records {
                    records,
                    index,
                    count,
                    ..
                }) => {
                    let node = index
                        .first_unread()
                        .map(|e| format!("an attribute name index node is unreadable: {e}"));
                    let mut undecoded = Some(Vec::new());
                    let hashes: Vec<u32> = records
                        .iter()
                        .map(|r| r.as_ref().map_or_else(|u| u.hash, |r| r.hash))
                        .collect();
                    let records = records
                        .into_iter()
                        .map(|r| match r {
                            Ok(r) => match decode(&r.stored, r.shared) {
                                Ok(entry) => {
                                    attrs.push(entry.with_creation_index(r.corder));
                                    (r.hash, Ok(attrs.entries.len() - 1))
                                }
                                Err(e) => {
                                    let reason = format!("an attribute message is unreadable: {e}");
                                    let own_hash =
                                        hashes.iter().filter(|&&h| h == r.hash).count() == 1;
                                    match &mut undecoded {
                                        Some(carried) if !r.shared && own_hash => {
                                            carried.push(UndecodedAttribute {
                                                hash: r.hash,
                                                creation_index: r.corder,
                                                raw: r.stored,
                                                reason: reason.clone(),
                                            })
                                        }
                                        _ => undecoded = None,
                                    }
                                    (r.hash, Err(reason))
                                }
                            },
                            Err(u) => {
                                undecoded = None;
                                (
                                    u.hash,
                                    Err(format!(
                                        "an attribute's heap object is unreadable: {}",
                                        u.error
                                    )),
                                )
                            }
                        })
                        .collect();
                    let whole = node.is_none() && count == hashes.len() as u64;
                    attrs.undecoded = undecoded.filter(|r| whole && !r.is_empty());
                    let root = index.root;
                    attrs.mark_unread_index(count, NameIndex { root, records }, node);
                }
                Ok(DenseAttributeRecords::Unreachable { count, error }) => attrs.mark_unreachable(
                    format!("dense attribute storage is unreadable: {error}"),
                    count,
                ),
                Err(e) => {
                    attrs.mark_unwalkable(format!("dense attribute storage is unreadable: {e}"))
                }
            }
        }
        Ok(AttrForm::Compact) => {
            for msg in header.read_messages() {
                if msg.msg_type != MSG_ATTRIBUTE {
                    continue;
                }
                match decode(&msg.data, msg.stored_shared()) {
                    Ok(entry) => {
                        attrs.push(entry.with_creation_index(tracked.then_some(msg.creation_index)))
                    }
                    Err(e) => attrs
                        .mark_unread_message(format!("an attribute message is unreadable: {e}")),
                }
            }
        }
        Err(e) => attrs.mark_unwalkable(format!("the attribute info message is unreadable: {e}")),
    }
    attrs
}

/// A dense store read that is not whole: the header of its name index did
/// not read, or other parts did, one of which failed its checksum, which
/// [`FileHandle::load_metadata`] reads again.
enum DenseLoad<T> {
    Unwalkable(crate::format::FormatError),
    Torn(Box<T>),
}

impl<T> crate::io::file_handle::LoadError for DenseLoad<T> {
    fn is_checksum_mismatch(&self) -> bool {
        match self {
            Self::Unwalkable(e) => e.is_checksum_mismatch(),
            Self::Torn(_) => true,
        }
    }
}

/// Read a dense store with `read`, again while a part that did not read
/// failed its checksum (`torn`); what the last attempt read is kept as it is.
fn load_dense<T>(
    handle: &FileHandle,
    mut read: impl FnMut(&mut HandleBlockReader<'_>) -> crate::format::FormatResult<T>,
    torn: impl Fn(&T) -> bool,
) -> crate::format::FormatResult<T> {
    let loaded = handle.load_metadata(|| {
        let mut br = HandleBlockReader { handle };
        match read(&mut br) {
            Err(e) => Err(DenseLoad::Unwalkable(e)),
            Ok(read) if torn(&read) => Err(DenseLoad::Torn(Box::new(read))),
            Ok(read) => Ok(read),
        }
    });
    match loaded {
        Ok(read) => Ok(read),
        Err(DenseLoad::Torn(read)) => Ok(*read),
        Err(DenseLoad::Unwalkable(e)) => Err(e),
    }
}

impl BlockReader for HandleBlockReader<'_> {
    fn read_block(&mut self, offset: u64, len: u64) -> crate::format::FormatResult<Vec<u8>> {
        self.handle
            .read_at(offset, len)
            .map_err(|e| metadata_block_read_failed(offset, e))
    }

    fn load_block(
        &mut self,
        offset: u64,
        initial: usize,
        final_len: &dyn Fn(&[u8]) -> usize,
    ) -> crate::format::FormatResult<Vec<u8>> {
        self.handle
            .load_speculative(offset, initial, final_len)
            .map_err(|e| metadata_block_read_failed(offset, e))
    }
}

fn metadata_block_read_failed(offset: u64, e: std::io::Error) -> crate::format::FormatError {
    crate::format::FormatError::InvalidData(format!(
        "metadata block read failed at {offset:#x}: {e}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A close states a lower end, then cuts the file there: a superblock read
    /// before that is read again, and only one that still states an end past
    /// the file is of a truncated one.
    #[test]
    fn a_superblock_read_before_the_file_is_cut_is_read_again() {
        let path = std::env::temp_dir().join(format!("hdf5_bound_{}.h5", std::process::id()));
        std::fs::write(&path, [0; 1000]).unwrap();
        let open = |ends: &[u64]| {
            let mut handle = FileHandle::open_read(&path).unwrap();
            let left = std::cell::RefCell::new(ends.iter());
            let load = |_: &FileHandle| Ok(*left.borrow_mut().next().expect("no read more"));
            load_bound(&mut handle, ReadIntent::Read, load, |&end| (2, end, 0))
        };
        assert_eq!(open(&[1000]).unwrap(), 1000);
        assert_eq!(open(&[3000, 1000]).unwrap(), 1000);
        assert_eq!(open(&[3000, 2000, 1000]).unwrap(), 1000);
        assert!(open(&[3000, 3000]).is_err());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_tiled_fill_repeats_the_fill_value_and_truncates_the_last_copy() {
        for fv_len in [1, 3, 4, 12, 70_000] {
            let fv: Vec<u8> = (0..fv_len).map(|i| (i % 251 + 1) as u8).collect();
            for len in [
                0,
                1,
                2,
                fv_len - 1,
                fv_len,
                fv_len + 1,
                65_535,
                65_536,
                300_007,
            ] {
                let mut out = vec![0xAA; len];
                fill_tiled_into(&mut out, Some(&fv));
                assert!(
                    out.iter().enumerate().all(|(i, &b)| b == fv[i % fv_len]),
                    "fill value of {fv_len} bytes into {len}"
                );
            }
        }
        for fv in [None, Some(&[][..]), Some(&[0u8, 0, 0, 0][..])] {
            let mut out = vec![0xAA; 1000];
            fill_tiled_into(&mut out, fv);
            assert!(out.iter().all(|&b| b == 0), "{fv:?}");
        }
    }

    /// Per-call unique temp path. PID + atomic counter avoids
    /// path collisions across concurrent cargo invocations and
    /// kernel-side flock release races.
    fn temp_path(name: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "rust_hdf5_reader_test_{}_{}_{}.h5",
            name,
            std::process::id(),
            n
        ))
    }

    /// Write `bytes` to a fresh temp file and open a read handle on it.
    fn handle_over(name: &str, bytes: &[u8]) -> (std::path::PathBuf, FileHandle) {
        let path = temp_path(name);
        std::fs::File::create(&path)
            .unwrap()
            .write_all(bytes)
            .unwrap();
        let handle =
            FileHandle::open_read_with_locking(&path, crate::io::locking::FileLocking::Disabled)
                .unwrap();
        (path, handle)
    }

    /// The chunk-index cache. Blocks decoded from an index MUST describe the
    /// file exactly as the catalog entry beside them does, and MUST NOT be
    /// served for an index address other than the one they were read from.
    /// `DatasetTable::chunk_cache` is the only way to the cache, and an
    /// entry never changes once it is in the table.
    mod chunk_index_cache {
        use super::*;

        /// `d` = `[0, 1, .., 7]` in two chunks of four, fixed extent, so the
        /// layout points at a fixed array a read has to walk.
        fn chunked_file(name: &str) -> (std::path::PathBuf, Hdf5Reader) {
            let path = temp_path(name);
            {
                let file = crate::H5File::create(&path).unwrap();
                let ds = file
                    .new_dataset::<u8>()
                    .shape([8u64])
                    .chunk(&[4])
                    .create("d")
                    .unwrap();
                ds.write_raw(&(0u8..8).collect::<Vec<u8>>()).unwrap();
                file.close().unwrap();
            }
            let reader = Hdf5Reader::open(&path).unwrap();
            (path, reader)
        }

        /// The address of the chunk index `d`'s layout points at.
        fn index_address(reader: &Hdf5Reader, pos: usize) -> u64 {
            match &reader.datasets[pos].layout {
                DataLayoutMessage::ChunkedV4 { index_address, .. } => *index_address,
                _ => panic!("expected a version-4 chunked layout"),
            }
        }

        #[test]
        fn a_read_leaves_the_blocks_it_decoded_for_the_next_read() {
            let (path, r) = chunked_file("index_cache_hit");
            let pos = r.locate("d").unwrap().pos;
            let addr = index_address(&r, pos);
            assert!(
                r.datasets.held_chunk_cache(pos, addr).is_none(),
                "a reader that has read nothing holds a chunk-index cache"
            );

            assert_eq!(r.read_slice("d", &[0], &[4]).unwrap(), vec![0u8, 1, 2, 3]);
            let held = |r: &Hdf5Reader| {
                r.datasets
                    .held_chunk_cache(pos, addr)
                    .expect("the read did not keep the blocks it decoded")
                    .blocks
                    .lock()
                    .unwrap()
                    .held()
            };
            assert_eq!(held(&r), 2, "the fixed-array header and its data block");

            // The second read answers from them, decoding nothing new, and
            // reaches the same bytes.
            assert_eq!(r.read_slice("d", &[4], &[4]).unwrap(), vec![4u8, 5, 6, 7]);
            assert_eq!(held(&r), 2);
            let _ = std::fs::remove_file(&path);
        }

        #[test]
        fn an_index_is_never_served_for_another_address() {
            let (path, r) = chunked_file("index_cache_addr");
            let pos = r.locate("d").unwrap().pos;
            let addr = index_address(&r, pos);
            r.read_slice("d", &[0], &[4]).unwrap();

            assert!(
                r.datasets
                    .held_chunk_cache(pos, addr.wrapping_add(1))
                    .is_none(),
                "blocks decoded from {addr:#x} answered for another address"
            );
            let _ = std::fs::remove_file(&path);
        }
    }

    /// The decompressed-chunk cache. An image MUST be served only for the
    /// stored bytes it was decoded from, MUST be kept only for a chunk the
    /// read left partly unconsumed, and MUST NOT outlive the index that
    /// named its chunk — which it cannot, being a field of that index's
    /// cache, so the invalidation is the cache's own (the table rebuild a
    /// SWMR refresh does).
    mod chunk_image_cache {
        use super::*;

        /// `d` = a ramp of `n` f64 in chunks of `chunk`, deflated or not.
        #[cfg(feature = "deflate")]
        fn dataset(name: &str, n: usize, chunk: usize, deflate: bool) -> std::path::PathBuf {
            let path = temp_path(name);
            let data: Vec<f64> = (0..n).map(|i| (i % 251) as f64).collect();
            let file = crate::H5File::create(&path).unwrap();
            let mut b = file
                .new_dataset::<f64>()
                .shape([n as u64])
                .chunk(&[chunk as u64]);
            if deflate {
                b = b.deflate(6);
            }
            b.create("d").unwrap().write_raw(&data).unwrap();
            file.close().unwrap();
            path
        }

        /// `d` = a ramp of `rows * cols` f64 in `chunk`-shaped chunks. A
        /// two-dimensional chunk is never one contiguous stretch of a read's
        /// output, so every chunk of it is staged and materialized — which is
        /// what leaves the cache free to keep it, where a one-dimensional
        /// whole-chunk read would have decoded straight into the output.
        fn dataset_2d(
            name: &str,
            rows: usize,
            cols: usize,
            chunk: [u64; 2],
            deflate: bool,
        ) -> std::path::PathBuf {
            let path = temp_path(name);
            let data: Vec<f64> = (0..rows * cols).map(|i| (i % 251) as f64).collect();
            let file = crate::H5File::create(&path).unwrap();
            let mut b = file
                .new_dataset::<f64>()
                .shape([rows as u64, cols as u64])
                .chunk(&chunk[..]);
            if deflate {
                b = b.deflate(6);
            }
            b.create("d").unwrap().write_raw(&data).unwrap();
            file.close().unwrap();
            path
        }

        /// How many images the reader holds for `d`.
        fn held(reader: &Hdf5Reader) -> usize {
            let pos = reader.locate("d").unwrap().pos;
            let DataLayoutMessage::ChunkedV4 { index_address, .. } = &reader.datasets[pos].layout
            else {
                panic!("expected a version-4 chunked layout");
            };
            match reader.datasets.held_chunk_cache(pos, *index_address) {
                Some(cache) => cache.images.held(),
                None => 0,
            }
        }

        /// Four consecutive quarter-chunk slices are one chunk read four
        /// times: the first decodes it, the other three place it out of the
        /// image it left, and all four read what the file holds.
        #[test]
        #[cfg(feature = "deflate")]
        fn a_partial_read_keeps_the_chunk_it_did_not_finish() {
            let path = dataset("images_partial", 4096, 1024, true);
            let r = Hdf5Reader::open(&path).unwrap();
            let whole = {
                let fresh = Hdf5Reader::open(&path).unwrap();
                fresh.read_dataset_raw("d").unwrap()
            };

            for q in 0..4u64 {
                let got = r.read_slice("d", &[q * 256], &[256]).unwrap();
                let from = (q as usize) * 256 * 8;
                assert_eq!(got, whole[from..from + 256 * 8], "quarter {q}");
                assert_eq!(held(&r), 1, "quarter {q} left the wrong image count");
            }
            let _ = std::fs::remove_file(&path);
        }

        /// A whole-dataset read takes every chunk entire, so there is nothing
        /// a later read could want more of: it keeps nothing, and never pays
        /// to copy an image it is about to throw away.
        ///
        /// Two-dimensional on purpose. A one-dimensional full read decodes
        /// each chunk straight into the output and so never has an image to
        /// offer in the first place; here every chunk really is materialized,
        /// and only "the read consumed it" keeps it out of the cache.
        #[test]
        #[cfg(feature = "deflate")]
        fn a_whole_dataset_read_keeps_nothing() {
            let path = dataset_2d("images_full", 256, 256, [64, 64], true);
            let r = Hdf5Reader::open(&path).unwrap();
            r.read_dataset_raw("d").unwrap();
            assert_eq!(held(&r), 0, "a full read kept a chunk image");
            let _ = std::fs::remove_file(&path);
        }

        /// The extent cutting the last chunk short does not make a full read
        /// look partial: what that chunk has to give is what the extent
        /// reaches, and the read took all of it.
        #[test]
        #[cfg(feature = "deflate")]
        fn a_whole_read_of_a_ragged_extent_keeps_nothing() {
            let path = dataset("images_ragged", 3000, 1024, true);
            let r = Hdf5Reader::open(&path).unwrap();
            r.read_dataset_raw("d").unwrap();
            assert_eq!(held(&r), 0, "the ragged edge chunk was kept");
            let _ = std::fs::remove_file(&path);
        }

        /// An unfiltered chunk never reaches the cache, whatever a read does
        /// with it: its stored bytes are the dataset's bytes, so a partial
        /// read has nothing to inflate and nothing to save by inflating once.
        ///
        /// A single-column selection is the case that would bite: it leaves
        /// every chunk it touches partly unconsumed, which is what makes a
        /// filtered chunk's image worth keeping.
        #[test]
        fn an_unfiltered_partial_read_keeps_nothing() {
            let path = dataset_2d("images_plain", 256, 256, [64, 64], false);
            let r = Hdf5Reader::open(&path).unwrap();
            let column = r.read_slice("d", &[0, 0], &[256, 1]).unwrap();
            assert_eq!(column.len(), 256 * 8);
            assert_eq!(held(&r), 0, "an unfiltered chunk reached the cache");
            let _ = std::fs::remove_file(&path);
        }

        /// The same single-column walk over a *filtered* dataset is the
        /// region-of-interest case the cache exists for: each column of chunks
        /// inflates once however many columns are read out of it.
        #[test]
        #[cfg(feature = "deflate")]
        fn a_filtered_column_walk_reuses_each_chunk() {
            let path = dataset_2d("images_column", 256, 256, [64, 64], true);
            let warm = Hdf5Reader::open(&path).unwrap();
            for c in 0..4u64 {
                let cold = Hdf5Reader::open(&path).unwrap();
                assert_eq!(
                    warm.read_slice("d", &[0, c], &[256, 1]).unwrap(),
                    cold.read_slice("d", &[0, c], &[256, 1]).unwrap(),
                    "column {c} differed once served from the cache"
                );
            }
            // The four chunks of the first chunk-column, still held after the
            // fourth read of them.
            assert_eq!(held(&warm), 4, "the column walk re-inflated its chunks");
            let _ = std::fs::remove_file(&path);
        }

        /// A chunk whose image is larger than the whole budget would evict
        /// everything to hold one entry, so it is never kept.
        #[test]
        #[cfg(feature = "deflate")]
        fn a_chunk_over_the_budget_is_never_kept() {
            let over = CHUNK_CACHE_BYTES / 8 + 1;
            let path = dataset("images_oversize", over * 2, over, true);
            let r = Hdf5Reader::open(&path).unwrap();
            r.read_slice("d", &[0], &[1024]).unwrap();
            assert_eq!(held(&r), 0, "a chunk over the budget was kept");
            let _ = std::fs::remove_file(&path);
        }

        /// The budget's boundary, on the state machine itself: an image of
        /// exactly the budget is kept, and one byte more is refused — refused
        /// rather than admitted and then evicted, so that what the cache
        /// already holds survives an image that was never going to fit.
        #[test]
        fn an_image_over_the_budget_never_evicts_the_ones_under_it() {
            let cache = ChunkImageCache::default();
            let key = |addr| ChunkImageKey {
                addr,
                len: 1,
                mask: 0,
            };
            for i in 0..3 {
                cache.keep(key(i), vec![0u8; CHUNK_CACHE_BYTES / 4]);
            }
            assert_eq!(cache.held(), 3, "three quarter-budget images did not fit");

            cache.keep(key(9), vec![0u8; CHUNK_CACHE_BYTES + 1]);
            assert_eq!(
                cache.held(),
                3,
                "an image that cannot fit evicted the ones that did"
            );

            cache.keep(key(8), vec![0u8; CHUNK_CACHE_BYTES]);
            assert_eq!(
                cache.held(),
                1,
                "an image of exactly the budget was refused"
            );
        }

        /// The budget is bytes: eight partial reads of eight 256 KiB chunks
        /// leave the four the budget pays for, not eight.
        #[test]
        #[cfg(feature = "deflate")]
        fn the_cache_holds_no_more_than_its_byte_budget() {
            let chunk = 32 * 1024; // f64 -> 256 KiB
            let path = dataset("images_budget", chunk * 8, chunk, true);
            let r = Hdf5Reader::open(&path).unwrap();
            for c in 0..8u64 {
                r.read_slice("d", &[c * chunk as u64], &[1024]).unwrap();
            }
            assert_eq!(
                held(&r),
                CHUNK_CACHE_BYTES / (chunk * 8),
                "the cache outgrew its byte budget"
            );
            let _ = std::fs::remove_file(&path);
        }

        /// Every slice a cache-holding reader returns is the slice a reader
        /// that never cached anything returns, over slices that start inside
        /// a chunk, end inside one, and span several.
        #[test]
        #[cfg(feature = "deflate")]
        fn a_cached_chunk_places_what_a_cold_read_places() {
            let path = dataset("images_differential", 4096, 1024, true);
            let warm = Hdf5Reader::open(&path).unwrap();
            for &(start, count) in &[
                (0u64, 100u64),
                (100, 100),
                (900, 300),
                (1024, 1),
                (1500, 2000),
                (3000, 1096),
                (4095, 1),
                (0, 4096),
            ] {
                let cold = Hdf5Reader::open(&path).unwrap();
                assert_eq!(
                    warm.read_slice("d", &[start], &[count]).unwrap(),
                    cold.read_slice("d", &[start], &[count]).unwrap(),
                    "slice {start}+{count} differed once served from the cache"
                );
            }
            let _ = std::fs::remove_file(&path);
        }
    }

    /// `place_chunk_jobs` is the single owner of "every byte of a chunked
    /// read's output is defined": it skips the blanket fill only when
    /// [`planned_coverage`] proves the plan reaches every output byte, and
    /// fills whatever a plan or a short image leaves behind. The buffer these
    /// hand it is poisoned, so a byte no one defines shows up as `0xAA`.
    mod chunk_fill_plan {
        use super::*;

        /// dims [8] of 1-byte elements in chunks of 4: slot 0 holds `ABCD` at
        /// file offset 0, slot 1 holds `EFGH` at offset 4.
        const DIMS: [u64; 1] = [8];
        const CHUNKS: [u64; 1] = [4];
        const FILL: [u8; 1] = [0x7E];

        fn place(
            name: &str,
            jobs: Vec<Option<ChunkReadJob>>,
            coords: &[u64],
        ) -> (std::path::PathBuf, Vec<u8>) {
            let (path, handle) = handle_over(name, b"ABCDEFGH");
            let geo = ChunkOutputGeometry {
                dims: &DIMS,
                chunk_dims: &CHUNKS,
                element_size: 1,
            };
            let mut out = vec![0xAAu8; 8];
            place_chunk_jobs(
                &handle,
                jobs,
                coords,
                ChunkReadRequest {
                    pipeline: None,
                    target: ChunkTarget::Full,
                    fill: &FillState::User(FILL.to_vec()),
                    fill_time: FILL_TIME_IFSET,
                    dst: ReadDst::Fresh,
                },
                &geo,
                None,
                // SAFETY: a read stores only bytes.
                unsafe { Byte::as_uninit(&mut out) },
            )
            .unwrap();
            (path, out)
        }

        fn job(addr: u64, len: usize) -> Option<ChunkReadJob> {
            Some(ChunkReadJob {
                addr,
                len,
                filter_mask: None,
            })
        }

        /// The owner path: a plan that tiles the output places every byte, so
        /// nothing is filled and nothing is left poisoned.
        #[test]
        fn a_plan_that_covers_the_output_leaves_no_byte_to_fill() {
            let geo = ChunkOutputGeometry {
                dims: &DIMS,
                chunk_dims: &CHUNKS,
                element_size: 1,
            };
            let zeros = [0u64];
            let placement = ChunkPlacement::resolve(&geo, ChunkTarget::Full, &zeros);
            let jobs = vec![job(0, 4), job(4, 4)];
            assert_eq!(
                planned_coverage(&placement, &jobs, &[0, 1]),
                8,
                "a tiling plan must measure as covering the whole output"
            );
            let (path, out) = place("cover_full", jobs, &[0, 1]);
            assert_eq!(out, b"ABCDEFGH");
            let _ = std::fs::remove_file(path);
        }

        /// A slot the plan never reaches reads back as the tiled fill value,
        /// which is what the blanket pre-fill used to guarantee.
        #[test]
        fn a_slot_the_plan_skips_reads_back_as_fill() {
            let (path, out) = place("cover_gap", vec![job(0, 4), None], &[0, 1]);
            assert_eq!(out, b"ABCD~~~~");
            let _ = std::fs::remove_file(path);
        }

        /// A corrupt index naming one chunk-grid slot twice must not be
        /// mistaken for a plan that covers two slots: counting the duplicate
        /// once leaves the coverage short, so the fill still goes down and the
        /// slot no entry named reads as fill rather than as poison.
        #[test]
        fn duplicate_chunk_coordinates_still_leave_defined_output() {
            let (path, out) = place("cover_dup", vec![job(0, 4), job(0, 4)], &[0, 0]);
            assert_eq!(out, b"ABCD~~~~");
            let _ = std::fs::remove_file(path);
        }

        /// A chunk whose stored image is shorter than the read box needs it to
        /// be places no run at all; the plan counted it, so the shortfall is
        /// filled after placement instead of before it.
        #[test]
        fn a_chunk_read_short_has_its_runs_filled_after_placement() {
            let (path, out) = place("cover_short", vec![job(0, 4), job(4, 2)], &[0, 1]);
            assert_eq!(out, b"ABCD~~~~");
            let _ = std::fs::remove_file(path);
        }

        /// A chunk the index places a few bytes short of `u64::MAX` has runs
        /// whose ends do not fit in a `u64`. Two rows of one chunk are the
        /// second run that asks whether it continues the first; the answer
        /// comes from the read at that address, not from the arithmetic.
        #[test]
        fn a_chunk_address_near_u64_max_fails_the_read_not_the_arithmetic() {
            let (path, handle) = handle_over("cover_wrap", b"ABEFCDGH");
            let dims = [2u64, 4];
            let chunks = [2u64, 2];
            let geo = ChunkOutputGeometry {
                dims: &dims,
                chunk_dims: &chunks,
                element_size: 1,
            };
            let run = |out: &mut [MaybeUninit<u8>]| {
                place_chunk_jobs(
                    &handle,
                    vec![job(0, 4), job(u64::MAX - 1, 4)],
                    &[0, 0, 0, 1],
                    ChunkReadRequest {
                        pipeline: None,
                        target: ChunkTarget::Full,
                        fill: &FillState::User(FILL.to_vec()),
                        fill_time: FILL_TIME_IFSET,
                        dst: ReadDst::Fresh,
                    },
                    &geo,
                    None,
                    out,
                )
            };
            let mut out = vec![MaybeUninit::new(0xAA); 8];
            run(&mut out).expect_err("a read at u64::MAX - 1 cannot succeed");
            let _ = std::fs::remove_file(path);
        }
    }

    /// Helper: write a little-endian u64 truncated to `n` bytes.
    fn write_le(buf: &mut Vec<u8>, value: u64, n: usize) {
        buf.extend_from_slice(&value.to_le_bytes()[..n]);
    }

    /// Build a minimal v0 HDF5 file in memory with one dataset containing
    /// `dataset_data`. Returns the complete file bytes.
    ///
    /// The file structure is:
    /// - Superblock v0 with root group STE
    /// - Root group object header (v1) with symbol table message
    /// - Local heap (header + data) with dataset name
    /// - B-tree v1 (group, leaf) pointing to one SNOD
    /// - SNOD with one entry for the dataset
    /// - Dataset object header (v1) with dataspace, datatype, layout messages
    /// - Raw dataset data (contiguous)
    fn build_v0_file(dataset_name: &str, dims: &[u64], data: &[u8]) -> Vec<u8> {
        let sa: usize = 8; // sizeof_addr
        let ss: usize = 8; // sizeof_size
        let ndims = dims.len();
        let element_size = data.len() as u64 / dims.iter().product::<u64>();

        // We'll lay out the file regions in order, computing offsets as we go.
        let mut file = Vec::new();

        // ---- Plan layout offsets ----
        // We need to know the addresses before writing, so let's compute them.
        // Superblock: starts at 0
        let sb_size = 8 + 8 + 4 + 4 * sa + (ss + sa + 4 + 4 + 16); // sig + header + flags + 4 addrs + STE
                                                                   // Pad to 8-byte alignment
        let sb_size_aligned = (sb_size + 7) & !7;

        // Root group object header (v1): after superblock
        let root_ohdr_addr = sb_size_aligned as u64;
        // The root ohdr contains a symbol table message (type 0x11):
        //   btree_addr(8) + heap_addr(8) = 16 bytes
        // v1 message wire format: type(2) + size(2) + flags(1) + reserved(3) + data
        let stab_msg_data_size = 2 * sa; // btree + heap addr
        let stab_msg_wire = 8 + stab_msg_data_size;
        let stab_msg_wire_aligned = (stab_msg_wire + 7) & !7;
        let root_ohdr_data_size = stab_msg_wire_aligned;
        let root_ohdr_total = 16 + root_ohdr_data_size; // v1 16-byte prefix + messages
        let root_ohdr_total_aligned = (root_ohdr_total + 7) & !7;

        // Local heap header: after root ohdr
        let heap_hdr_addr = root_ohdr_addr + root_ohdr_total_aligned as u64;
        let heap_hdr_size = 4 + 1 + 3 + ss + ss + sa;
        let heap_hdr_size_aligned = (heap_hdr_size + 7) & !7;

        // Local heap data: after heap header
        let heap_data_addr = heap_hdr_addr + heap_hdr_size_aligned as u64;
        // Data: empty string at offset 0 (for root), then dataset_name at offset 1
        let name_bytes = dataset_name.as_bytes();
        let heap_data_content_size = 1 + name_bytes.len() + 1; // \0 + name + \0
        let heap_data_size = (heap_data_content_size + 7) & !7;

        // B-tree v1 node: after heap data
        let btree_addr = heap_data_addr + heap_data_size as u64;
        // B-tree header: TREE(4) + type(1) + level(1) + entries_used(2) + left(sa) + right(sa)
        // Plus interleaved keys/children for the full 2K entries of a node
        // (K = btree_internal_k = 32), of which only key[0], child[0] and key[1] are used.
        let btree_size = 4 + 1 + 1 + 2 + 2 * sa + 65 * ss + 64 * sa;
        let btree_size_aligned = (btree_size + 7) & !7;

        // SNOD: after B-tree
        let snod_addr = btree_addr + btree_size_aligned as u64;
        // SNOD header: SNOD(4) + version(1) + reserved(1) + num_symbols(2)
        // + 2 * sym_leaf_k entries of name_offset(ss) + obj_header_addr(sa) + cache_type(4)
        // + reserved(4) + scratch(16), of which only the first is used.
        let entry_size = ss + sa + 4 + 4 + 16;
        let snod_size = 8 + 2 * 4 * entry_size;
        let snod_size_aligned = (snod_size + 7) & !7;

        // Dataset object header (v1): after SNOD
        let ds_ohdr_addr = snod_addr + snod_size_aligned as u64;
        // Messages: dataspace(0x01), datatype(0x03), data_layout(0x08)

        // Dataspace v1: version(1) + ndims(1) + flags(1) + reserved(1) + reserved(4) + ndims*ss
        let ds_msg_data_size = 8 + ndims * ss;
        let ds_msg_wire = 8 + ds_msg_data_size;
        let ds_msg_wire_aligned = (ds_msg_wire + 7) & !7;

        // Datatype: for integer types, 12 bytes
        // Use i32: class=0, version=1, size=4, bit_offset=0, bit_precision=32, signed
        let dt_msg_data_size = 16;
        let dt_msg_wire = 8 + dt_msg_data_size;
        let dt_msg_wire_aligned = (dt_msg_wire + 7) & !7;

        // Data layout v3 contiguous: version(1) + class(1) + addr(sa) + size(ss)
        let dl_msg_data_size = (2 + sa + ss + 7) & !7;
        let dl_msg_wire = 8 + dl_msg_data_size;
        let dl_msg_wire_aligned = (dl_msg_wire + 7) & !7;

        let ds_ohdr_data_size = ds_msg_wire_aligned + dt_msg_wire_aligned + dl_msg_wire_aligned;
        let ds_ohdr_total = 16 + ds_ohdr_data_size; // v1 16-byte prefix
        let ds_ohdr_total_aligned = (ds_ohdr_total + 7) & !7;

        // Raw data: after dataset object header
        let raw_data_addr = ds_ohdr_addr + ds_ohdr_total_aligned as u64;
        let raw_data_size = data.len();

        let eof = raw_data_addr + raw_data_size as u64;

        // ---- Write the file ----

        // 1. Superblock v0
        let sig: [u8; 8] = [0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a];
        file.extend_from_slice(&sig);
        file.push(0); // version 0
        file.push(0); // free-space version
        file.push(0); // root group STE version
        file.push(0); // reserved
        file.push(0); // shared header version
        file.push(sa as u8); // sizeof_addr
        file.push(ss as u8); // sizeof_size
        file.push(0); // reserved
        file.extend_from_slice(&4u16.to_le_bytes()); // sym_leaf_k
        file.extend_from_slice(&32u16.to_le_bytes()); // btree_internal_k
        file.extend_from_slice(&0u32.to_le_bytes()); // file_consistency_flags
                                                     // base_addr
        write_le(&mut file, 0, sa);
        // extension_addr = UNDEF
        write_le(&mut file, UNDEF_ADDR, sa);
        // eof_addr
        write_le(&mut file, eof, sa);
        // driver_info_addr = UNDEF
        write_le(&mut file, UNDEF_ADDR, sa);
        // Root group STE:
        write_le(&mut file, 0, ss); // name_offset
        write_le(&mut file, root_ohdr_addr, sa); // obj_header_addr
        file.extend_from_slice(&1u32.to_le_bytes()); // cache_type = 1 (stab)
        file.extend_from_slice(&0u32.to_le_bytes()); // reserved
                                                     // scratch pad: btree_addr + heap_addr
        write_le(&mut file, btree_addr, sa);
        write_le(&mut file, heap_hdr_addr, sa);
        // Pad superblock
        while file.len() < sb_size_aligned {
            file.push(0);
        }

        // 2. Root group object header (v1, 16-byte prefix)
        assert_eq!(file.len(), root_ohdr_addr as usize);
        file.push(1); // version
        file.push(0); // reserved
        file.extend_from_slice(&1u16.to_le_bytes()); // num_messages = 1
        file.extend_from_slice(&1u32.to_le_bytes()); // obj_ref_count
        file.extend_from_slice(&(root_ohdr_data_size as u32).to_le_bytes());
        file.extend_from_slice(&[0u8; 4]); // reserved padding (v1 alignment)
                                           // Symbol table message (type 0x0011)
        file.extend_from_slice(&0x0011u16.to_le_bytes()); // type
        file.extend_from_slice(&(stab_msg_data_size as u16).to_le_bytes()); // size
        file.push(0); // flags
        file.extend_from_slice(&[0u8; 3]); // reserved
        write_le(&mut file, btree_addr, sa);
        write_le(&mut file, heap_hdr_addr, sa);
        // Pad
        while file.len() < (root_ohdr_addr as usize + root_ohdr_total_aligned) {
            file.push(0);
        }

        // 3. Local heap header
        assert_eq!(file.len(), heap_hdr_addr as usize);
        file.extend_from_slice(b"HEAP");
        file.push(0); // version
        file.extend_from_slice(&[0u8; 3]); // reserved
        write_le(&mut file, heap_data_size as u64, ss); // data_size
        write_le(
            &mut file,
            crate::format::local_heap::LOCAL_HEAP_FREE_NULL,
            ss,
        ); // free_list_offset (none)
        write_le(&mut file, heap_data_addr, sa); // data_addr
        while file.len() < (heap_hdr_addr as usize + heap_hdr_size_aligned) {
            file.push(0);
        }

        // 4. Local heap data
        assert_eq!(file.len(), heap_data_addr as usize);
        file.push(0); // offset 0: empty string (root self-reference)
        file.extend_from_slice(name_bytes); // offset 1: dataset name
        file.push(0); // null terminator
        while file.len() < (heap_data_addr as usize + heap_data_size) {
            file.push(0);
        }

        // 5. B-tree v1 (leaf, 1 entry)
        assert_eq!(file.len(), btree_addr as usize);
        file.extend_from_slice(b"TREE");
        file.push(0); // type = group
        file.push(0); // level = leaf
        file.extend_from_slice(&1u16.to_le_bytes()); // entries_used = 1
        write_le(&mut file, UNDEF_ADDR, sa); // left sibling
        write_le(&mut file, UNDEF_ADDR, sa); // right sibling
                                             // key[0] = 0 (first name offset)
        write_le(&mut file, 0, ss);
        // child[0] = snod_addr
        write_le(&mut file, snod_addr, sa);
        // key[1] = dataset name offset (after root)
        write_le(&mut file, 1, ss);
        while file.len() < (btree_addr as usize + btree_size_aligned) {
            file.push(0);
        }

        // 6. SNOD with 1 entry
        assert_eq!(file.len(), snod_addr as usize);
        file.extend_from_slice(b"SNOD");
        file.push(1); // version
        file.push(0); // reserved
        file.extend_from_slice(&1u16.to_le_bytes()); // num_symbols = 1
                                                     // Entry: dataset
        write_le(&mut file, 1, ss); // name_offset = 1 (index into local heap)
        write_le(&mut file, ds_ohdr_addr, sa); // obj_header_addr
        file.extend_from_slice(&0u32.to_le_bytes()); // cache_type = 0 (not a group)
        file.extend_from_slice(&0u32.to_le_bytes()); // reserved
        file.extend_from_slice(&[0u8; 16]); // scratch pad (unused)
        while file.len() < (snod_addr as usize + snod_size_aligned) {
            file.push(0);
        }

        // 7. Dataset object header (v1, 16-byte prefix)
        assert_eq!(file.len(), ds_ohdr_addr as usize);
        file.push(1); // version
        file.push(0); // reserved
        file.extend_from_slice(&3u16.to_le_bytes()); // num_messages = 3
        file.extend_from_slice(&1u32.to_le_bytes()); // obj_ref_count
        file.extend_from_slice(&(ds_ohdr_data_size as u32).to_le_bytes());
        file.extend_from_slice(&[0u8; 4]); // reserved padding (v1 alignment)

        // Message 1: Dataspace (type 0x01) - version 1
        file.extend_from_slice(&0x0001u16.to_le_bytes());
        file.extend_from_slice(&(ds_msg_data_size as u16).to_le_bytes());
        file.push(0); // flags
        file.extend_from_slice(&[0u8; 3]); // reserved
                                           // Dataspace v1 payload:
        file.push(1); // version = 1
        file.push(ndims as u8);
        file.push(0); // flags (no max dims)
        file.push(0); // reserved
        file.extend_from_slice(&[0u8; 4]); // reserved (4 bytes)
        for &d in dims {
            write_le(&mut file, d, ss);
        }
        // Pad message
        let target = ds_ohdr_addr as usize + 16 + ds_msg_wire_aligned;
        while file.len() < target {
            file.push(0);
        }

        // Message 2: Datatype (type 0x03) - i32
        file.extend_from_slice(&0x0003u16.to_le_bytes());
        file.extend_from_slice(&(dt_msg_data_size as u16).to_le_bytes());
        file.push(0); // flags
        file.extend_from_slice(&[0u8; 3]); // reserved
                                           // Datatype payload: class=0 (fixed point), version=1
        file.push(0x10); // class(0) | version(1)<<4
        file.push(0x08); // byte_order=LE, signed=true (bit 3)
        file.push(0); // flags byte 1
        file.push(0); // flags byte 2
        file.extend_from_slice(&(element_size as u32).to_le_bytes()); // element size
        file.extend_from_slice(&0u16.to_le_bytes()); // bit_offset
        file.extend_from_slice(&((element_size * 8) as u16).to_le_bytes()); // bit_precision
        let target = ds_ohdr_addr as usize + 16 + ds_msg_wire_aligned + dt_msg_wire_aligned;
        while file.len() < target {
            file.push(0);
        }

        // Message 3: Data Layout (type 0x08) - contiguous v3
        file.extend_from_slice(&0x0008u16.to_le_bytes());
        file.extend_from_slice(&(dl_msg_data_size as u16).to_le_bytes());
        file.push(0); // flags
        file.extend_from_slice(&[0u8; 3]); // reserved
                                           // Data layout payload:
        file.push(3); // version = 3
        file.push(1); // class = contiguous
        write_le(&mut file, raw_data_addr, sa); // address
        write_le(&mut file, raw_data_size as u64, ss); // size
        let target = ds_ohdr_addr as usize + ds_ohdr_total_aligned;
        while file.len() < target {
            file.push(0);
        }

        // 8. Raw data
        assert_eq!(file.len(), raw_data_addr as usize);
        file.extend_from_slice(data);

        assert_eq!(file.len(), eof as usize);
        file
    }

    #[test]
    fn test_read_v0_file_with_one_dataset() {
        let dims = [3u64, 4];
        let values: Vec<i32> = (0..12).collect();
        let raw_data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let file_bytes = build_v0_file("my_dataset", &dims, &raw_data);

        // Write to a temp file
        let path = temp_path("v0_reader");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&file_bytes).unwrap();
            f.sync_all().unwrap();
        }

        // Read it back
        let reader = Hdf5Reader::open(&path).unwrap();
        let names = reader.dataset_names();
        assert_eq!(names, vec!["my_dataset"]);

        let shape = reader.dataset_shape("my_dataset").unwrap();
        assert_eq!(shape, vec![3, 4]);

        let data = reader.read_dataset_raw("my_dataset").unwrap();
        assert_eq!(data, raw_data);

        // Verify the values
        let read_values: Vec<i32> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        assert_eq!(read_values, values);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_read_v0_file_1d_dataset() {
        let dims = [5u64];
        let values: Vec<i32> = vec![100, 200, 300, 400, 500];
        let raw_data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let file_bytes = build_v0_file("data_1d", &dims, &raw_data);

        let path = temp_path("v0_1d");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&file_bytes).unwrap();
        }

        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_names(), vec!["data_1d"]);
        assert_eq!(reader.dataset_shape("data_1d").unwrap(), vec![5]);

        let data = reader.read_dataset_raw("data_1d").unwrap();
        let read_values: Vec<i32> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        assert_eq!(read_values, values);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_detect_v2v3_still_works() {
        // Verify that opening a v3 file written by our writer still works
        let path = temp_path("detect_v3");
        {
            use crate::io::writer::Hdf5Writer;
            let writer = Hdf5Writer::create(&path).unwrap();
            let datatype = crate::format::messages::datatype::DatatypeMessage::i32_type();
            let idx = writer.create_dataset("test", datatype, &[4]).unwrap();
            let data = [1i32, 2, 3, 4];
            let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            writer.write_dataset_raw(idx, &raw).unwrap();
            writer.close().unwrap();
        }

        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_names(), vec!["test"]);
        let shape = reader.dataset_shape("test").unwrap();
        assert_eq!(shape, vec![4]);

        let data = reader.read_dataset_raw("test").unwrap();
        let vals: Vec<i32> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        assert_eq!(vals, vec![1, 2, 3, 4]);

        std::fs::remove_file(&path).ok();
    }

    /// Collect the (src_off, out_off, len) runs the coalescer emits.
    fn collect_runs(
        dims: &[u64],
        starts: &[u64],
        counts: &[u64],
        es: u64,
    ) -> Vec<(u64, usize, usize)> {
        let mut v = Vec::new();
        for_each_contiguous_run(dims, starts, counts, es, |s, o, l| {
            v.push((s, o, l));
            Ok(())
        })
        .unwrap();
        v
    }

    #[test]
    fn coalesce_1d_is_single_run() {
        // 1-D selection is always one contiguous run.
        assert_eq!(collect_runs(&[10], &[2], &[3], 1), vec![(2, 0, 3)]);
        // element_size scales offsets and length.
        assert_eq!(collect_runs(&[10], &[2], &[3], 4), vec![(8, 0, 12)]);
    }

    #[test]
    fn coalesce_full_last_dim_merges_into_one_run() {
        // 2-D, full last dim => the whole [r0:r1, :] block is one run.
        // dims=[4,5], select rows 1..3, all 5 columns.
        assert_eq!(collect_runs(&[4, 5], &[1, 0], &[2, 5], 1), vec![(5, 0, 10)]);
    }

    #[test]
    fn coalesce_partial_last_dim_keeps_one_run_per_row() {
        // 2-D, partial last dim => no merge; one run per selected row.
        // dims=[4,5] strides=[5,1]; select rows 1..3, cols 1..4.
        assert_eq!(
            collect_runs(&[4, 5], &[1, 1], &[2, 3], 1),
            vec![(6, 0, 3), (11, 3, 3)]
        );
        // Same shape, element_size=4: strides=[20,4], inner_base=4.
        assert_eq!(
            collect_runs(&[4, 5], &[1, 1], &[2, 3], 4),
            vec![(24, 0, 12), (44, 12, 12)]
        );
    }

    #[test]
    fn coalesce_3d_reported_case_one_run_per_outer_index() {
        // The reported workload: [:, r0:r1, :] of [nproj, nz, nx].
        // dims=[3,4,5] strides=[20,5,1]; select all of dim0, rows 1..3 of
        // dim1, all of dim2. Last dim full => merge dim1+dim2; dim1 partial
        // => one run per dim0 index (3 runs, not 3*2=6 rows).
        assert_eq!(
            collect_runs(&[3, 4, 5], &[0, 1, 0], &[3, 2, 5], 1),
            vec![(5, 0, 10), (25, 10, 10), (45, 20, 10)]
        );
    }

    #[test]
    fn coalesce_3d_full_inner_dims_is_single_run() {
        // [r0:r1, :, :] => both inner dims full => one contiguous run.
        // dims=[3,4,5] strides=[20,5,1]; select rows 1..3 of dim0.
        assert_eq!(
            collect_runs(&[3, 4, 5], &[1, 0, 0], &[2, 4, 5], 1),
            vec![(20, 0, 40)]
        );
    }

    /// Build a contiguous i32 dataset and verify `read_slice` returns the
    /// correct bytes for both coalesced and non-coalesced selections.
    #[test]
    fn read_slice_contiguous_3d_matches_naive_extraction() {
        let dims = [3u64, 4, 5];
        let total: usize = (dims[0] * dims[1] * dims[2]) as usize;
        let values: Vec<i32> = (0..total as i32).collect();
        let raw_data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let file_bytes = build_v0_file("vol", &dims, &raw_data);

        let path = temp_path("slice_3d_contig");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&file_bytes).unwrap();
            f.sync_all().unwrap();
        }
        let reader = Hdf5Reader::open(&path).unwrap();

        // Naive row-major extraction for an arbitrary [starts, counts).
        let expect = |starts: [u64; 3], counts: [u64; 3]| -> Vec<i32> {
            let mut out = Vec::new();
            for i in 0..counts[0] {
                for j in 0..counts[1] {
                    for k in 0..counts[2] {
                        let gi = starts[0] + i;
                        let gj = starts[1] + j;
                        let gk = starts[2] + k;
                        out.push(values[(gi * dims[1] * dims[2] + gj * dims[2] + gk) as usize]);
                    }
                }
            }
            out
        };
        let decode = |raw: Vec<u8>| -> Vec<i32> {
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect()
        };

        // Mix of coalesced and non-coalesced selections.
        let cases: &[([u64; 3], [u64; 3])] = &[
            ([0, 1, 0], [3, 2, 5]), // [:, 1:3, :]  -> coalesced (3 runs)
            ([1, 0, 0], [2, 4, 5]), // [1:3, :, :]  -> single run
            ([0, 0, 1], [3, 4, 3]), // [:, :, 1:4]  -> partial last dim, no merge
            ([1, 2, 1], [2, 2, 4]), // interior block, partial all dims
            ([0, 0, 0], [3, 4, 5]), // whole dataset -> single run
            ([2, 3, 4], [1, 1, 1]), // single element
        ];
        for &(starts, counts) in cases {
            let got = decode(reader.read_slice("vol", &starts, &counts).unwrap());
            assert_eq!(
                got,
                expect(starts, counts),
                "slice starts={starts:?} counts={counts:?}"
            );
        }

        let _ = std::fs::remove_file(&path);
    }

    /// Run the collector against a header built by hand. The handle is only
    /// touched when a message sends the collector to the heap, which none of
    /// these do, so an empty file is enough of a file.
    fn collect_from(
        messages: Vec<crate::format::object_header::ObjectHeaderMessage>,
    ) -> Result<Vec<String>, String> {
        let path = temp_path("collect");
        std::fs::File::create(&path).unwrap();
        let handle = FileHandle::open_read(&path).unwrap();
        let meta = FileMeta {
            ctx: FormatContext {
                sizeof_addr: 8,
                sizeof_size: 8,
            },
            btree: Default::default(),
            sohm: None,
            write_intent: false,
        };
        let header = ObjectHeader {
            flags: 0x02,
            times: None,
            attr_phase_change: None,
            messages,
        };
        let attrs = collect_object_attributes(&handle, &meta, &header, ObjectFormat::Modern, 0);
        drop(handle);
        let _ = std::fs::remove_file(&path);
        attrs
            .complete("obj")
            .map(|e| e.iter().map(|a| a.name().to_string()).collect())
            .map_err(|e| e.to_string())
    }

    fn msg(msg_type: u16, data: Vec<u8>) -> crate::format::object_header::ObjectHeaderMessage {
        crate::format::object_header::ObjectHeaderMessage {
            msg_type,
            flags: 0,
            data,
            creation_index: 0,
        }
    }

    /// An attribute info message that will not decode takes the object's whole
    /// attribute set with it — the dense storage it names is where the
    /// attributes are. The listing must say so rather than come back short.
    #[test]
    fn an_undecodable_attribute_info_message_fails_the_listing() {
        // Version 9: `H5O_AINFO_VERSION_0` is the only one that exists.
        let err = collect_from(vec![msg(MSG_ATTR_INFO, vec![9, 0])]).unwrap_err();
        assert!(
            err.contains("attributes of 'obj' cannot be read whole")
                && err.contains("attribute info message"),
            "{err}"
        );
    }

    /// An attribute message damaged past its own name has no name to be listed
    /// under, so it too is an object-level failure — the one case
    /// [`AttributeEntry::parse`] cannot name.
    #[test]
    fn an_unnameable_attribute_message_fails_the_listing() {
        let err = collect_from(vec![msg(MSG_ATTRIBUTE, vec![1, 0, 0])]).unwrap_err();
        assert!(
            err.contains("attributes of 'obj' cannot be read whole")
                && err.contains("attribute message"),
            "{err}"
        );
    }

    /// The failure is the object's, not one name's: a set that reads whole
    /// still lists, and a compact attribute info message is not dense storage.
    #[test]
    fn a_whole_attribute_set_still_lists() {
        let ctx = FormatContext {
            sizeof_addr: 8,
            sizeof_size: 8,
        };
        let ainfo = crate::format::messages::attr_info::AttributeInfoMessage::compact();
        let names = collect_from(vec![msg(MSG_ATTR_INFO, ainfo.encode(&ctx))]).unwrap();
        assert!(names.is_empty(), "{names:?}");
    }

    /// A space-padded fixed-length string attribute reads back without its
    /// padding: `H5T__conv_s_s` ends the value after the last non-space byte,
    /// and nothing else in the element marks where it stops.
    #[test]
    fn fixed_string_attr_value_honors_the_declared_pad() {
        use crate::format::messages::dataspace::DataspaceMessage;
        use crate::format::messages::datatype::DatatypeMessage;

        let attr = |padding: u8, data: &[u8]| AttributeMessage {
            name: "units".to_string(),
            cset: 0,
            datatype: DatatypeMessage::FixedString {
                size: data.len() as u32,
                padding,
                charset: 0,
            },
            dataspace: DataspaceMessage::scalar(),
            data: data.to_vec(),
        };

        // Space padded: no NUL anywhere, so truncating at the first NUL kept
        // the padding.
        assert_eq!(
            fixed_string_attr_value(&attr(2, b"volt    ")).unwrap(),
            "volt"
        );
        // Null terminated and null padded end at the first NUL, so trailing
        // spaces before it are content.
        assert_eq!(
            fixed_string_attr_value(&attr(0, b"volt  \0\0")).unwrap(),
            "volt  "
        );
        assert_eq!(
            fixed_string_attr_value(&attr(1, b"volt\0\0\0\0")).unwrap(),
            "volt"
        );
        // A reserved rule is named rather than guessed at.
        let err = fixed_string_attr_value(&attr(7, b"volt    ")).unwrap_err();
        assert!(
            err.to_string().contains("padding rule 7"),
            "unexpected error: {err}"
        );
    }

    /// A [`Sieve`] shares a read between runs only where that costs less
    /// than reading each ([`worth_joining`]): runs just inside the line come
    /// in one read, runs on it in one read each, and both land where they go.
    #[test]
    fn a_sieve_shares_a_read_only_inside_the_pread_cost() {
        let file: Vec<u8> = (0..1u32 << 20).map(|i| (i * 7 + i / 251) as u8).collect();
        for (gap, shared) in [(PREAD_COST_BYTES - 5, true), (PREAD_COST_BYTES - 4, false)] {
            let row = RunRow {
                dst: 0,
                src: 3,
                len: 8,
                n: 16,
                dst_step: 8,
                src_step: 8 + gap,
            };
            let mut reads = Vec::new();
            let mut out = vec![0u8; 128];
            let read = |at: u64, into: &mut [MaybeUninit<u8>], _: ReadDst| {
                reads.push(into.len());
                let at = at as usize;
                Byte::copy_in(into, &file[at..at + into.len()]);
                Ok(())
            };
            // SAFETY: a read stores only bytes.
            let room = unsafe { Byte::as_uninit(&mut out) };
            let mut sieve = Sieve::new(read, None, room, ReadDst::Fresh);
            sieve.push(row).unwrap();
            sieve.flush().unwrap();
            drop(sieve);
            let want: Vec<u8> = (0..16)
                .flat_map(|k| {
                    let at = (3 + k * (8 + gap)) as usize;
                    file[at..at + 8].to_vec()
                })
                .collect();
            assert_eq!(out, want, "gap {gap}");
            assert_eq!(reads.len(), if shared { 1 } else { 16 }, "gap {gap}");
        }
    }

    /// A column one element wide is gathered out of whole chunks and sieve
    /// windows, as libhdf5 gathers it (H5Dchunk.c:2891, H5Dcontig.c:1034 at
    /// eeba6ab8): a read or a call per window or row of the selection, rows of
    /// 64 elements or more here, never one per element
    /// (`tests/fixtures/gen_strided_column_reads.py`).
    #[test]
    fn a_column_reads_without_per_element_work() {
        use crate::io::hyperslab::walk_calls;
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/strided_column_reads.h5");
        let r = Hdf5Reader::open(&path).unwrap();
        let xyz: Vec<u8> = (0..6144u64)
            .flat_map(|i| ((3 * i + 1) as f64).to_le_bytes())
            .collect();
        let rgb: Vec<u8> = (0..128 * 128u64)
            .map(|i| ((3 * i + 1) % 251) as u8)
            .collect();
        for (name, starts, counts, want) in [
            ("xyz", &[0, 1][..], &[6144, 1][..], &xyz),
            ("xyz_contig", &[0, 1], &[6144, 1], &xyz),
            ("rgb", &[0, 0, 1], &[128, 128, 1], &rgb),
        ] {
            let elements: u64 = counts.iter().product();
            let (reads, calls) = (r.handle.reads(), walk_calls());
            let column = r.read_slice(name, starts, counts).unwrap();
            let (reads, calls) = (r.handle.reads() - reads, walk_calls() - calls);
            assert_eq!(&column, want, "{name}");
            let gathered = 1..=elements / 8;
            assert!(
                gathered.contains(&reads) && gathered.contains(&calls),
                "{name}: {reads} reads and {calls} calls for {elements} elements"
            );
        }
    }
}

#[cfg(test)]
mod h5py_debug_tests {
    use super::*;
    use crate::format::btree_v1::BTreeV1Node;
    use crate::format::local_heap::{local_heap_get_string, LocalHeapHeader};
    use crate::format::symbol_table::SymbolTableNode;

    #[test]
    fn debug_read_h5py() {
        let path = std::path::Path::new("/tmp/test_h5py_default.h5");
        if !path.exists() {
            return;
        }

        let handle = FileHandle::open_read(path).unwrap();
        let sb_buf = handle.read_at_most(0, 1024).unwrap();
        let version = detect_superblock_version(&sb_buf).unwrap();
        eprintln!("Superblock version: {}", version);

        let sb = SuperblockV0V1::decode(&sb_buf).unwrap();
        eprintln!(
            "sizeof_addr={}, sizeof_size={}",
            sb.sizeof_offsets, sb.sizeof_lengths
        );
        let (ste_btree, ste_heap) = sb
            .root_symbol_table_entry
            .cached_symbol_table()
            .unwrap_or((UNDEF_ADDR, UNDEF_ADDR));
        eprintln!(
            "STE: obj_header={}, cache={:?}, btree={}, heap={}",
            sb.root_symbol_table_entry.obj_header_addr,
            sb.root_symbol_table_entry.cache,
            ste_btree,
            ste_heap
        );

        let ctx = FormatContext {
            sizeof_addr: sb.sizeof_offsets,
            sizeof_size: sb.sizeof_lengths,
        };

        // Read local heap
        let heap_buf = handle.read_at_most(ste_heap, 128).unwrap();
        let heap_hdr = LocalHeapHeader::decode(
            &heap_buf,
            ctx.sizeof_addr as usize,
            ctx.sizeof_size as usize,
        )
        .unwrap();
        eprintln!(
            "Heap data_addr={}, data_size={}",
            heap_hdr.data_addr, heap_hdr.data_size
        );

        let heap_data = handle
            .read_at(heap_hdr.data_addr, heap_hdr.data_size)
            .unwrap();
        eprintln!(
            "Heap data bytes: {:?}",
            &heap_data[..std::cmp::min(64, heap_data.len())]
        );

        // Read btree
        let btree_buf = handle.read_at_most(ste_btree, 8192).unwrap();
        let btree = BTreeV1Node::decode(
            &btree_buf,
            ctx.sizeof_addr as usize,
            ctx.sizeof_size as usize,
            BTreeV1Config::default().snode_max_entries(),
        )
        .unwrap();
        eprintln!(
            "BTree: type={}, level={}, entries={}, children={:?}",
            btree.node_type, btree.level, btree.entries_used, btree.children
        );

        // Read SNOD
        for &child in &btree.children {
            let snod_buf = handle.read_at_most(child, 8192).unwrap();
            let snod = SymbolTableNode::decode(
                &snod_buf,
                ctx.sizeof_addr as usize,
                ctx.sizeof_size as usize,
                BTreeV1Config::default().sym_leaf_max_entries(),
            )
            .unwrap();
            eprintln!("SNOD at {}: {} entries", child, snod.entries.len());
            for entry in &snod.entries {
                let name = local_heap_get_string(&heap_data, entry.name_offset).unwrap();
                eprintln!(
                    "  entry: name='{}' (offset={}), obj_header={}, cache={:?}",
                    name, entry.name_offset, entry.obj_header_addr, entry.cache
                );
            }
        }

        // Try full open
        let reader = Hdf5Reader::open(path).unwrap();
        eprintln!("Datasets found: {:?}", reader.dataset_names());
    }

    // ====================================================================
    // Group/link discovery: continuation blocks, dense links, v0/v1 groups.
    //
    // These tests generate HDF5 fixtures with h5py (HDF5 2.0.0). If the
    // pinned Python interpreter is not present, the test skips so the suite
    // still runs in environments without it.
    // ====================================================================

    /// Per-call unique temp path (PID + atomic counter) to avoid collisions
    /// across concurrent test runs.
    fn temp_path(name: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "rust_hdf5_gap_test_{}_{}_{}.h5",
            name,
            std::process::id(),
            n
        ))
    }

    /// Run a Python snippet to generate a fixture; returns false if Python
    /// is unavailable so the caller can skip the test.
    fn gen_fixture(script: &str) -> bool {
        let Some(py) = crate::test_python::pythons("the h5py fixture")
            .into_iter()
            .next()
        else {
            return false;
        };
        crate::test_python::run_python(&py, &["-c".as_ref(), script.as_ref()]);
        true
    }

    #[test]
    fn gap1_v2_root_continuation_block() {
        let path = temp_path("gap1_cont");
        let p = path.display().to_string();
        // ~6 datasets in a v2 root group forces an object-header
        // continuation block.
        let script = format!(
            "import h5py,numpy as np\n\
             f=h5py.File(r'{p}','w',libver='latest')\n\
             [f.create_dataset('ds_%d'%i,data=np.arange(i*10,i*10+10,dtype='int32')) for i in range(6)]\n\
             f.close()"
        );
        if !gen_fixture(&script) {
            eprintln!("skipping gap1: python unavailable");
            return;
        }

        let reader = Hdf5Reader::open(&path).unwrap();
        let mut names = reader.dataset_names();
        names.sort();
        assert_eq!(
            names,
            vec!["ds_0", "ds_1", "ds_2", "ds_3", "ds_4", "ds_5"],
            "all 6 datasets must be found across the continuation block"
        );
        // Element-exact read of one dataset.
        let raw = reader.read_dataset_raw("ds_3").unwrap();
        let vals: Vec<i32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        assert_eq!(vals, (30..40).collect::<Vec<i32>>());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn gap2_v2_dense_fractal_heap_links() {
        let path = temp_path("gap2_dense");
        let p = path.display().to_string();
        // 14 datasets in one v2 group forces dense (fractal-heap) link
        // storage.
        let script = format!(
            "import h5py,numpy as np\n\
             f=h5py.File(r'{p}','w',libver='latest')\n\
             g=f.create_group('dense')\n\
             [g.create_dataset('d%02d'%i,data=np.full(4,i,dtype='float64')) for i in range(14)]\n\
             f.close()"
        );
        if !gen_fixture(&script) {
            eprintln!("skipping gap2: python unavailable");
            return;
        }

        let reader = Hdf5Reader::open(&path).unwrap();
        let mut names = reader.dataset_names();
        names.sort();
        let expected: Vec<String> = (0..14).map(|i| format!("dense/d{:02}", i)).collect();
        assert_eq!(
            names, expected,
            "all 14 dense-stored links must be recovered from the fractal heap"
        );
        // Element-exact read of one dense-stored dataset.
        let raw = reader.read_dataset_raw("dense/d07").unwrap();
        let vals: Vec<f64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        assert_eq!(vals, vec![7.0; 4]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn gap3_v0v1_legacy_subgroups() {
        let path = temp_path("gap3_legacy");
        let p = path.display().to_string();
        // libver='earliest' => v0 superblock, symbol-table groups; datasets
        // nested inside subgroups.
        let script = format!(
            "import h5py,numpy as np\n\
             f=h5py.File(r'{p}','w',libver='earliest')\n\
             g1=f.create_group('grp1')\n\
             g1.create_dataset('a',data=np.arange(5,dtype='int16'))\n\
             g2=g1.create_group('sub')\n\
             g2.create_dataset('b',data=np.arange(7,dtype='int64'))\n\
             f.create_dataset('top',data=np.arange(3,dtype='int32'))\n\
             f.close()"
        );
        if !gen_fixture(&script) {
            eprintln!("skipping gap3: python unavailable");
            return;
        }

        let reader = Hdf5Reader::open(&path).unwrap();
        let mut names = reader.dataset_names();
        names.sort();
        assert_eq!(
            names,
            vec!["grp1/a", "grp1/sub/b", "top"],
            "datasets nested in legacy symbol-table subgroups must be found"
        );
        // Element-exact read of a doubly-nested dataset.
        let raw = reader.read_dataset_raw("grp1/sub/b").unwrap();
        let vals: Vec<i64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect();
        assert_eq!(vals, (0..7).collect::<Vec<i64>>());
        let _ = std::fs::remove_file(&path);
    }

    /// N-bit chunked datasets with non-zero bit offset and signed types with
    /// negative values must read back element-exact through the crate's
    /// chunked readers. The post-filter datatype conversion shifts/masks/
    /// sign-extends each element after the filter pipeline.
    #[test]
    fn nbit_chunked_post_filter_conversion() {
        let path = temp_path("nbit_conv");
        let p = path.display().to_string();
        // Build N-bit datasets with reduced precision + non-zero offset via
        // h5py's low-level filter API (h5py has no high-level N-bit knob).
        let script = format!(
            "import h5py,numpy as np\n\
             from h5py import h5t,h5p,h5s,h5d,h5f,h5z\n\
             fid=h5f.create(r'{p}'.encode())\n\
             def mk(name,bt,prec,off,npd,vals,chunk):\n\
            \x20dt=bt.copy();dt.set_precision(prec);dt.set_offset(off)\n\
            \x20arr=np.ascontiguousarray(np.asarray(vals,dtype=npd))\n\
            \x20sp=h5s.create_simple(arr.shape)\n\
            \x20dc=h5p.create(h5p.DATASET_CREATE);dc.set_chunk(chunk)\n\
            \x20dc.set_filter(h5z.FILTER_NBIT,h5z.FLAG_OPTIONAL,())\n\
            \x20ds=h5d.create(fid,name.encode(),dt,sp,dc)\n\
            \x20ds.write(h5s.ALL,h5s.ALL,arr);ds.close()\n\
             mk('u4_p17_o3',h5t.STD_U32LE,17,3,'u4',[0,1,1000,65535,131071,70000,42,99999],(4,))\n\
             mk('i4_p13_o5',h5t.STD_I32LE,13,5,'i4',[-5,-1,0,1,7,-4096,4095,-77,42,100,-100,3],(4,))\n\
             mk('i2_p9_o4',h5t.STD_I16LE,9,4,'i2',[-256,-1,0,1,255,-7,7,-200],(3,))\n\
             mk('i4_2d_p11_o6',h5t.STD_I32LE,11,6,'i4',np.array([[-1024,-1,0,5],[1023,-77,88,-3]],dtype='i4'),(1,4))\n\
             fid.close()"
        );
        if !gen_fixture(&script) {
            eprintln!("skipping nbit_chunked_post_filter_conversion: python unavailable");
            return;
        }

        let reader = Hdf5Reader::open(&path).unwrap();

        // Unsigned u4, precision 17, bit offset 3.
        let raw = reader.read_dataset_raw("u4_p17_o3").unwrap();
        let got: Vec<u32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            got,
            vec![0u32, 1, 1000, 65535, 131071, 70000, 42, 99999],
            "u4 N-bit dataset must decode to exact unsigned values"
        );

        // Signed i4 with negatives, precision 13, bit offset 5.
        let raw = reader.read_dataset_raw("i4_p13_o5").unwrap();
        let got: Vec<i32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            got,
            vec![-5i32, -1, 0, 1, 7, -4096, 4095, -77, 42, 100, -100, 3],
            "i4 N-bit dataset must sign-extend negative values"
        );

        // Signed i2 with negatives, precision 9, bit offset 4.
        let raw = reader.read_dataset_raw("i2_p9_o4").unwrap();
        let got: Vec<i16> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        assert_eq!(
            got,
            vec![-256i16, -1, 0, 1, 255, -7, 7, -200],
            "i2 N-bit dataset must sign-extend negative values"
        );

        // 2D signed i4, precision 11, bit offset 6 (1-row chunks).
        let raw = reader.read_dataset_raw("i4_2d_p11_o6").unwrap();
        let got: Vec<i32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            got,
            vec![-1024i32, -1, 0, 5, 1023, -77, 88, -3],
            "2D i4 N-bit dataset must decode element-exact"
        );

        // read_slice path must also apply the conversion exactly once.
        let raw = reader.read_slice("i4_p13_o5", &[4], &[3]).unwrap();
        let got: Vec<i32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        assert_eq!(got, vec![7i32, -4096, 4095], "read_slice must convert too");

        // 2D slice: second row, all columns.
        let raw = reader.read_slice("i4_2d_p11_o6", &[1, 0], &[1, 4]).unwrap();
        let got: Vec<i32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            got,
            vec![1023i32, -77, 88, -3],
            "2D read_slice must convert"
        );

        let _ = std::fs::remove_file(&path);
    }

    /// Partial-slice reads of chunked datasets must skip non-overlapping
    /// chunks yet return exactly the selected region, for every chunk index
    /// type: v1 B-tree (libver=earliest), single chunk, fixed array,
    /// extensible array (one unlimited dim), and v2 B-tree (>1 unlimited dim).
    ///
    /// The dataset is a 5×4×6 int32 `arange`, chunked 2×2×2 so the chunk grid
    /// is ragged (edge chunks) and most selections touch a strict subset of
    /// chunks. Each slice is checked against the row-major `arange` value so a
    /// dropped/misplaced chunk or a mis-sized output buffer is caught.
    #[test]
    fn read_slice_chunked_all_index_types() {
        let latest = temp_path("slice_chunk_latest");
        let earliest = temp_path("slice_chunk_earliest");
        let pl = latest.display().to_string();
        let pe = earliest.display().to_string();
        // libver=latest selects modern indices by maxshape: fixed -> Fixed
        // Array, one unlimited dim -> Extensible Array, >1 unlimited -> v2
        // B-tree, single chunk -> Single Chunk index. libver=earliest always
        // uses the v1 B-tree chunk index.
        let script = format!(
            "import h5py,numpy as np\n\
             a=np.arange(5*4*6,dtype='int32').reshape(5,4,6)\n\
             f=h5py.File(r'{pl}','w',libver='latest')\n\
             f.create_dataset('single',data=a,chunks=(5,4,6))\n\
             f.create_dataset('fa',data=a,chunks=(2,2,2))\n\
             f.create_dataset('ea',data=a,chunks=(2,2,2),maxshape=(None,4,6))\n\
             f.create_dataset('btv2',data=a,chunks=(2,2,2),maxshape=(None,None,6))\n\
             f.close()\n\
             g=h5py.File(r'{pe}','w',libver='earliest')\n\
             g.create_dataset('btv1',data=a,chunks=(2,2,2))\n\
             g.close()"
        );
        if !gen_fixture(&script) {
            eprintln!("skipping read_slice_chunked_all_index_types: python unavailable");
            return;
        }

        let dims = [5u64, 4, 6];
        // Row-major value of element (i,j,k) in the arange dataset.
        let val = |i: u64, j: u64, k: u64| (i * dims[1] * dims[2] + j * dims[2] + k) as i32;
        let expect = |starts: [u64; 3], counts: [u64; 3]| -> Vec<i32> {
            let mut out = Vec::new();
            for i in 0..counts[0] {
                for j in 0..counts[1] {
                    for k in 0..counts[2] {
                        out.push(val(starts[0] + i, starts[1] + j, starts[2] + k));
                    }
                }
            }
            out
        };
        let decode = |raw: Vec<u8>| -> Vec<i32> {
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect()
        };
        let cases: &[([u64; 3], [u64; 3])] = &[
            ([0, 1, 0], [5, 2, 6]), // full last dim, partial mid -> coalesced runs
            ([1, 0, 0], [3, 4, 6]), // partial dim0, inner dims full -> one run
            ([0, 0, 2], [5, 4, 3]), // partial last dim -> one run per (i,j) row
            ([2, 1, 3], [1, 2, 2]), // interior block spanning few chunks
            ([0, 0, 0], [5, 4, 6]), // whole dataset via read_slice
            ([4, 3, 5], [1, 1, 1]), // single element at the far edge chunk
            ([1, 1, 1], [3, 3, 4]), // straddles chunk boundaries on all axes
        ];

        let reader_l = Hdf5Reader::open(&latest).unwrap();
        for name in ["single", "fa", "ea", "btv2"] {
            // Full read sanity first, then every slice.
            let full = decode(reader_l.read_dataset_raw(name).unwrap());
            assert_eq!(full, expect([0, 0, 0], [5, 4, 6]), "{name} full read");
            for &(starts, counts) in cases {
                let got = decode(reader_l.read_slice(name, &starts, &counts).unwrap());
                assert_eq!(
                    got,
                    expect(starts, counts),
                    "{name} slice starts={starts:?} counts={counts:?}"
                );
            }
        }

        let reader_e = Hdf5Reader::open(&earliest).unwrap();
        let full = decode(reader_e.read_dataset_raw("btv1").unwrap());
        assert_eq!(full, expect([0, 0, 0], [5, 4, 6]), "btv1 full read");
        for &(starts, counts) in cases {
            let got = decode(reader_e.read_slice("btv1", &starts, &counts).unwrap());
            assert_eq!(
                got,
                expect(starts, counts),
                "btv1 slice starts={starts:?} counts={counts:?}"
            );
        }

        let _ = std::fs::remove_file(&latest);
        let _ = std::fs::remove_file(&earliest);
    }

    /// A slice read must place the same bytes whichever way a chunk reaches
    /// the output: read run by run straight out of the file — what unfiltered
    /// data allows, its stored bytes being the dataset's bytes — or copied out
    /// of a decoded whole-chunk image, which filtered data always needs and
    /// which runs too small to be worth a positioned read each fall back to.
    /// Both sinks are driven off one array here, so naive extraction is the
    /// shared oracle for the two of them and for every run shape in between.
    #[test]
    #[cfg(feature = "deflate")]
    fn slice_reads_agree_however_the_chunk_reaches_the_output() {
        let path = temp_path("slice_run_placement");
        let (rows, cols) = (8usize, 4096usize); // a chunk row is 32 KiB
        let data: Vec<f64> = (0..rows * cols).map(|i| i as f64).collect();
        let (rows, cols) = (rows as u64, cols as u64);
        {
            let file = crate::H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<f64>()
                .shape([rows, cols])
                .chunk(&[2, cols])
                .create("plain")
                .unwrap();
            ds.write_raw(&data).unwrap();
            let ds = file
                .new_dataset::<f64>()
                .shape([rows, cols])
                .chunk(&[2, cols])
                .deflate(1)
                .create("zipped")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }

        let expect = |starts: [u64; 2], counts: [u64; 2]| -> Vec<f64> {
            let mut out = Vec::new();
            for i in 0..counts[0] {
                for j in 0..counts[1] {
                    out.push(data[((starts[0] + i) * cols + starts[1] + j) as usize]);
                }
            }
            out
        };
        let decode = |raw: Vec<u8>| -> Vec<f64> {
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect()
        };
        let cases: &[([u64; 2], [u64; 2])] = &[
            ([0, 0], [rows, cols]), // whole dataset: one run per chunk
            ([3, 0], [4, cols]),    // straddles chunk rows, full width
            ([1, 7], [5, 3]),       // 24-byte runs: not worth a read each
            ([2, 1000], [2, 2048]), // 16 KiB runs, off the chunk row origin
            ([7, 4095], [1, 1]),    // one element in the last chunk
        ];

        let reader = Hdf5Reader::open(&path).unwrap();
        for name in ["plain", "zipped"] {
            let full = decode(reader.read_dataset_raw(name).unwrap());
            assert_eq!(full, data, "{name} full read");
            for &(starts, counts) in cases {
                let got = decode(reader.read_slice(name, &starts, &counts).unwrap());
                assert_eq!(
                    got,
                    expect(starts, counts),
                    "{name} slice starts={starts:?} counts={counts:?}"
                );
            }
        }

        std::fs::remove_file(&path).ok();
    }
}

#[cfg(test)]
mod open_registry_tests {
    use super::*;

    #[test]
    fn closed_opens_are_swept_and_a_live_one_survives_the_sweep() {
        let registry = OpenRegistry::default();
        let access = DatasetAccess::default();
        let held = registry.join_or_register(DatasetKey::Session(0), &access);
        for i in 1..10_000 {
            drop(registry.join_or_register(DatasetKey::Session(i), &access));
        }
        let kept = registry.opens.read().unwrap().by_key.len();
        assert!(
            kept <= Opens::FLOOR,
            "{kept} entries kept for one live open"
        );
        let live = registry.live(DatasetKey::Session(0)).unwrap();
        assert!(std::sync::Arc::ptr_eq(&live, &held));
    }

    /// What the opens of virtual datasets kept of their sources goes with
    /// the catalog a refresh replaces: here the walk has lost one dataset
    /// and gained another, and the source has grown and been written to.
    #[test]
    fn a_refresh_drops_the_sources_the_opens_kept() {
        use crate::file::H5File;
        use crate::format::selection::{Hyperslab, RegularHyperslab, Selection};
        use crate::io::locking::FileLocking;

        let hyperslab = |start: u64, count: u64| Selection::Hyperslab {
            rank: 1,
            form: Hyperslab::Regular(RegularHyperslab {
                start: vec![start],
                stride: vec![1],
                count: vec![count],
                block: vec![1],
            }),
        };
        let bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let dir = std::env::temp_dir().join(format!(
            "rust_hdf5_refresh_kept_sources_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("f.h5");
        {
            let f = H5File::create(&path).unwrap();
            f.new_dataset::<i32>()
                .shape([4])
                .create("x")
                .unwrap()
                .write_raw(&[90, 91, 92, 93])
                .unwrap();
            f.new_dataset::<i32>()
                .shape([4])
                .max_shape(&[None])
                .chunk(&[2])
                .create("src")
                .unwrap()
                .write_raw(&[0, 1, 2, 3])
                .unwrap();
            drop(
                f.new_dataset::<i32>()
                    .shape([4])
                    .fill_value(-1)
                    .virtual_mapping(Selection::All, ".", "src", [4u64], hyperslab(0, 4))
                    .create("v")
                    .unwrap(),
            );
            drop(
                f.new_dataset::<i32>()
                    .shape([4])
                    .max_shape(&[None])
                    .fill_value(-1)
                    .virtual_mapping(
                        hyperslab(0, u64::MAX),
                        ".",
                        "src",
                        [4u64],
                        hyperslab(0, u64::MAX),
                    )
                    .create("u")
                    .unwrap(),
            );
            f.close().unwrap();
        }

        let mut r = Hdf5Reader::open_with_locking(&path, FileLocking::Disabled).unwrap();
        let access = DatasetAccess::default();
        let _v = r.open_dataset_with("v", &access).unwrap().0;
        let _u = r.open_dataset_with("u", &access).unwrap().0;
        for _ in 0..2 {
            assert_eq!(r.read_slice("v", &[0], &[4]).unwrap(), bytes(&[0, 1, 2, 3]));
            assert_eq!(r.read_slice("u", &[0], &[4]).unwrap(), bytes(&[0, 1, 2, 3]));
        }

        {
            let f = H5File::options()
                .locking(FileLocking::Disabled)
                .open_rw(&path)
                .unwrap();
            f.delete_dataset("x").unwrap();
            f.new_dataset::<i32>()
                .shape([4])
                .create("a")
                .unwrap()
                .write_raw(&[50, 51, 52, 53])
                .unwrap();
            let src = f.dataset("src").unwrap();
            src.append(&[4, 5, 6, 7]).unwrap();
            src.write_slice(&[0], &[1], &[-1]).unwrap();
            drop(src);
            f.close().unwrap();
        }
        r.refresh().unwrap();

        assert_eq!(
            r.read_slice("v", &[0], &[4]).unwrap(),
            bytes(&[-1, 1, 2, 3])
        );
        assert_eq!(
            r.read_slice("u", &[0], &[8]).unwrap(),
            bytes(&[-1, 1, 2, 3, 4, 5, 6, 7])
        );
        drop(r);
        std::fs::remove_dir_all(&dir).ok();
    }
}
