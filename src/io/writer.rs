//! HDF5 file writer.
//!
//! Produces a valid HDF5 file with superblock v3, a root group object header,
//! and datasets with contiguous or chunked storage. The output is readable by `h5dump`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::dataset::DatasetAccess;
use crate::format::btree_v1::{BTreeV1Config, ChunkBTreeV1Node, ChunkBTreeV1Tree, ChunkKey};
use crate::format::chunk_index::btree_v2::Bt2ChunkIndex;
use crate::format::chunk_index::extensible_array::{
    compute_chunk_size_len, compute_ndblk_addrs, compute_nsblk_addrs, EaDblkPath, EaGeometry,
    EaLoc, ExtensibleArrayDataBlock, ExtensibleArrayHeader, ExtensibleArrayIndexBlock,
    ExtensibleArraySuperBlock, FilteredChunkEntry, FilteredDataBlock, FilteredIndexBlock,
    EA_CLS_CHUNK, EA_CLS_FILT_CHUNK,
};
use crate::format::chunk_index::fixed_array::{
    decode_filtered_page, decode_unfiltered_page, encode_filtered_page, encode_unfiltered_page,
    FixedArrayDataBlock, FixedArrayFilteredChunkElement, FixedArrayHeader, FixedArrayPagedPrefix,
    FA_CLIENT_FILT_CHUNK,
};
use crate::format::creation_order::CreationOrder;
use crate::format::dense_attr::build_dense_attributes;
use crate::format::dense_link::build_dense_links;
use crate::format::free_space::{
    self, FreeSection, FreeSpaceClass, FreeSpaceHeader, FreeSpaceManager,
};
use crate::format::local_heap::{
    local_heap_header_size, LocalHeapHeader, LocalHeapImage, LOCAL_HEAP_FREE_NULL,
};
use crate::format::messages::attr_info::{next_creation_index, AttributeInfoMessage};
use crate::format::messages::attribute::{
    AttributeEntry, AttributeMessage, ATTR_FLAG_SPACE_SHARED, ATTR_FLAG_TYPE_SHARED,
};
use crate::format::messages::data_layout::{
    DataLayoutMessage, EarrayParams, FixedArrayParams, LAYOUT_VERSION_DEFAULT,
};
use crate::format::messages::dataspace::{DataspaceClass, DataspaceMessage};
use crate::format::messages::datatype::{ByteOrder, DatatypeMessage, ReferenceKind};
use crate::format::messages::external_file_list::{ExternalFileListMessage, UNLIMITED};
use crate::format::messages::fill_value::{
    FillValueMessage, FILL_TIME_ALLOC, FILL_TIME_IFSET, FILL_TIME_NEVER,
};
use crate::format::messages::filter::{self, FilterPipeline};
use crate::format::messages::group_info::GroupInfoMessage;
use crate::format::messages::link::{CharacterSet, LinkMessage, LinkTarget};
use crate::format::messages::link_info::LinkInfoMessage;
use crate::format::messages::mod_time::ModificationTime;
use crate::format::messages::superblock_ext::{
    FileSpaceInfoMessage, FileSpaceStrategy, SharedMessageTableMessage,
    DEFAULT_FILE_SPACE_PAGE_SIZE, FS_ADDR_COUNT_V1, PAGE_SIZE_MAX, PAGE_SIZE_MIN,
};
use crate::format::messages::virtual_mapping::{
    parse_source_name, VirtualMapping, VirtualMappingList,
};
use crate::format::messages::*;
use crate::format::object_header::{ObjectHeader, ObjectTimes, MAX_MESSAGE_SIZE};
use crate::format::reference::{
    encode_reference_element, encode_revised_blob, ReferenceElementImage, ReferenceTarget,
    REVISED_BLOB_TOKEN_OFFSET,
};
use crate::format::selection::Selection;
use crate::format::sohm::{
    type_flag, SharedMessagePointer, MAX_SOHM_INDEXES, SOHM_HEAP_ID_LEN, SOHM_POINTER_HEAP_ID_AT,
};
use crate::format::sohm_write::{
    build_shared_messages, NestedShare, SharedMessage, SohmIndexContent, SohmIndexSpec,
};
use crate::format::superblock::*;
use crate::format::{FormatContext, LibverBound, ObjectFormat, UNDEF_ADDR};

use crate::format::selection::check_hyperslab;
use crate::format::storage_kind::{AttributeStorage, LinkStorage};
use crate::io::allocator::{FileAllocator, FreeBlock};
use crate::io::file_handle::FileHandle;
use crate::io::hyperslab::{for_each_contiguous_run, for_each_dual_run};
use crate::io::reader::{
    CommittedDatatypeInfo, DatasetMessages, Hdf5Reader, LiveFile, LiveObjects, ObjectAttributes,
    ReferenceStamps, Stamps,
};
use crate::io::symbol_table_io::{free_stab, write_stab, Stab, StabExtents, StabLink, StabTarget};
use crate::io::{FileMeta, IoResult};

/// On-disk size in bytes of a fixed-array data block, for the layout (paged or
/// flat) implied by `hdr`.
///
/// Mirrors `H5FA_DBLOCK_SIZE` (`H5FApkg.h`):
///   - non-paged: `prefix + nelmts * raw_elmt_size + checksum`
///   - paged: `prefix + page_init_bitmap + nelmts * raw_elmt_size
///     + npages * checksum`, where the prefix checksum covers the bitmap.
///
/// `raw_elmt_size` is `sizeof_addr` for an unfiltered array, and
/// `sizeof_addr + chunk_size_len + 4` (the filtered element: address +
/// compressed size + filter mask) for a filtered array. libhdf5 carries this
/// value as `hdr->cparam.raw_elmt_size`, i.e. exactly `hdr.element_size`.
fn fixed_array_dblk_disk_size(ctx: &FormatContext, hdr: &FixedArrayHeader) -> u64 {
    let elem_size = hdr.element_size as u64;
    let sa = ctx.sizeof_addr as u64;
    let nelmts = hdr.num_elmts;
    // Common metadata prefix: signature(4) + version(1) + client_id(1) + header_addr(sa).
    let meta_prefix = 4 + 1 + 1 + sa;
    if hdr.is_paged() {
        let npages = hdr.npages();
        let bitmap_size = npages.div_ceil(8);
        // prefix (incl. its own 4-byte checksum) + elements + per-page checksums.
        (meta_prefix + bitmap_size + 4) + nelmts * elem_size + npages * 4
    } else {
        // prefix + elements + single 4-byte checksum.
        meta_prefix + nelmts * elem_size + 4
    }
}

/// A walk of a v2 B-tree: the file and node geometry the descent reads
/// through, and the two collections it fills — every node's raw record
/// bytes and every node block as read, the latter because `open_append`
/// needs it so the reconstructed [`Bt2DatasetInfo::nodes`] owns the on-disk
/// nodes (the next flush keeps the ones it would write unchanged and
/// supersedes the rest, and a delete frees them).
///
/// `record_size`, `node_size` and `geo` are constant for the whole walk, so
/// [`descend`](Self::descend) takes only what changes per level: the node's
/// address, its depth, and how many records it holds.
struct Bt2Walk<'a> {
    handle: &'a FileHandle,
    ctx: &'a FormatContext,
    record_size: u16,
    node_size: u32,
    geo: &'a crate::format::chunk_index::btree_v2::Bt2Geometry,
    records: Vec<u8>,
    nodes: Vec<crate::format::chunk_index::btree_v2::Bt2NodeBlock>,
}

impl<'a> Bt2Walk<'a> {
    fn new(
        handle: &'a FileHandle,
        ctx: &'a FormatContext,
        record_size: u16,
        node_size: u32,
        geo: &'a crate::format::chunk_index::btree_v2::Bt2Geometry,
    ) -> Self {
        Self {
            handle,
            ctx,
            record_size,
            node_size,
            geo,
            records: Vec::new(),
            nodes: Vec::new(),
        }
    }

    /// The node blocks walked, in [`Bt2Tree::nodes`] order — level by level
    /// from the leaves, left to right — which is the order the descent meets
    /// each depth's nodes in.
    ///
    /// [`Bt2Tree::nodes`]: crate::format::chunk_index::btree_v2::Bt2Tree::nodes
    fn into_nodes(self) -> Vec<crate::format::chunk_index::btree_v2::Bt2NodeBlock> {
        let mut nodes = self.nodes;
        nodes.sort_by_key(|n| n.depth);
        nodes
    }

    /// Walk the subtree rooted at `addr`, at depth `depth` with `nrec`
    /// records, collecting every node's raw record bytes and every node
    /// block as read.
    fn descend(&mut self, addr: u64, depth: u16, nrec: u16) -> IoResult<()> {
        use crate::format::chunk_index::btree_v2::{Bt2InternalNode, Bt2LeafNode, Bt2NodeBlock};

        let buf = self.handle.read_at_most(addr, self.node_size as usize)?;
        if depth == 0 {
            let leaf = Bt2LeafNode::decode(&buf, nrec, self.record_size)?;
            self.records.extend_from_slice(&leaf.record_data);
            self.nodes.push(Bt2NodeBlock {
                depth,
                addr,
                image: buf,
            });
        } else {
            let node = Bt2InternalNode::decode(
                &buf,
                self.ctx,
                depth,
                nrec,
                self.record_size,
                self.geo.max_nrec_size,
                self.geo.child_total_size(depth),
            )?;
            self.nodes.push(Bt2NodeBlock {
                depth,
                addr,
                image: buf,
            });
            // In-order: an internal node's records separate its children, so each
            // one belongs between the subtrees on either side of it.
            let children: Vec<(u64, u16)> = node
                .child_addrs
                .iter()
                .zip(node.child_nrecords.iter())
                .map(|(&a, &n)| (a, n))
                .collect();
            let rec = self.record_size as usize;
            for (i, (child_addr, child_nrec)) in children.into_iter().enumerate() {
                self.descend(child_addr, depth - 1, child_nrec)?;
                if let Some(record) = node.record_data.get(i * rec..(i + 1) * rec) {
                    self.records.extend_from_slice(record);
                }
            }
        }
        Ok(())
    }
}

/// A walk of a version-1 raw-data-chunk B-tree: the file and geometry the
/// descent reads through, and the two collections it fills.
///
/// The v1 counterpart of [`Bt2Walk`], and for the same reason: the
/// records are what [`BtreeV1DatasetInfo::build_tree`] bulk-loads on the next
/// flush, and the addresses are the block pool that flush re-serializes over,
/// so a reopened tree owns the nodes it found instead of leaking them and
/// allocating a second set beside them.
///
/// One value rather than nine parameters threaded through the recursion: only
/// `addr` and `depth` change between one level and the next, so they are what
/// [`descend`](Self::descend) takes and everything else lives here.
struct BtreeV1Walk<'a> {
    handle: &'a FileHandle,
    ctx: &'a FormatContext,
    config: &'a BTreeV1Config,
    /// The chunk edge lengths, *without* the trailing element-size dimension,
    /// so `chunk_dims.len()` is the rank the node keys are decoded at.
    chunk_dims: &'a [u64],
    file_size: u64,
    records: Vec<BtreeV1ChunkRecord>,
    node_addrs: Vec<u64>,
}

impl<'a> BtreeV1Walk<'a> {
    fn new(
        handle: &'a FileHandle,
        ctx: &'a FormatContext,
        config: &'a BTreeV1Config,
        chunk_dims: &'a [u64],
        file_size: u64,
    ) -> Self {
        Self {
            handle,
            ctx,
            config,
            chunk_dims,
            file_size,
            records: Vec::new(),
            node_addrs: Vec::new(),
        }
    }

    /// Walk the subtree rooted at `addr`, collecting every leaf entry as a
    /// [`BtreeV1ChunkRecord`] and every node block's address.
    ///
    /// Records come out in key order because a v1 B-tree's leaves are in key
    /// order and this descends left to right, which is what
    /// [`BtreeV1DatasetInfo::position`]'s binary search needs. The keys store
    /// element offsets (`scaled * chunk_dim`, `H5D__btree_encode_key`), so the
    /// grid position this records is the quotient.
    fn descend(&mut self, addr: u64, depth: u32) -> IoResult<()> {
        // The same bound the reader's walk uses: a node's level is one byte, so
        // no honest tree is deeper than that, and a cyclic index stops here.
        if depth > 256 {
            return Err(crate::io::IoError::InvalidState(
                "chunk B-tree v1 exceeds maximum depth".into(),
            ));
        }
        if addr == UNDEF_ADDR || addr >= self.file_size {
            return Ok(());
        }
        let rank = self.chunk_dims.len();
        let sa = self.ctx.sizeof_addr as usize;
        let node_size = self.config.chunk_btree_node_size(sa, rank);
        let buf = self.handle.read_at_most(addr, node_size)?;
        let node = ChunkBTreeV1Node::decode(&buf, sa, rank, self.config.chunk_max_entries())?;
        self.node_addrs.push(addr);

        if node.level == 0 {
            for (i, &child_addr) in node.children.iter().enumerate() {
                let key = &node.keys[i];
                let scaled: Vec<u64> = key.offsets[..rank]
                    .iter()
                    .zip(self.chunk_dims)
                    .map(|(&offset, &dim)| offset.checked_div(dim).unwrap_or(0))
                    .collect();
                self.records.push(BtreeV1ChunkRecord {
                    scaled,
                    address: child_addr,
                    nbytes: key.chunk_size,
                    filter_mask: key.filter_mask,
                });
            }
        } else {
            for &child_addr in &node.children {
                self.descend(child_addr, depth + 1)?;
            }
        }
        Ok(())
    }
}

/// Encode a fixed-array data block for the layout implied by `hdr`, using the
/// chunk addresses held in `dblk.elements` (unfiltered) or the filtered chunk
/// entries in `dblk.filtered_elements` (filtered, `client_id == 1`).
///
/// For the paged layout (`hdr.is_paged()`), emits the `FADB` prefix with a
/// page-init bitmap followed by `npages` checksummed element pages. A page is
/// marked initialized iff at least one of its chunk addresses is defined,
/// mirroring libhdf5's lazy `H5FA__dblk_page_create`. Uninitialized pages are
/// still written (all `UNDEF_ADDR`, valid checksum) so the file contains no
/// uninitialized bytes; the reader skips them via the bitmap.
fn encode_fixed_array_dblk(
    ctx: &FormatContext,
    hdr: &FixedArrayHeader,
    dblk: &FixedArrayDataBlock,
) -> Vec<u8> {
    let is_filtered = hdr.client_id == FA_CLIENT_FILT_CHUNK;
    let sa = ctx.sizeof_addr as usize;
    // chunk_size_len for filtered entries = element_size - sizeof_addr - 4.
    // libhdf5 carries element_size = sizeof_addr + chunk_size_len + 4.
    let chunk_size_len = (hdr.element_size as usize).saturating_sub(sa + 4);

    if !hdr.is_paged() {
        return if is_filtered {
            dblk.encode_filtered(ctx, chunk_size_len)
        } else {
            dblk.encode_unfiltered(ctx)
        };
    }

    let npages = hdr.npages() as usize;
    let dblk_page_nelmts = hdr.dblk_page_nelmts() as usize;

    // Build the page-init bitmap (MSB-first): a page is initialized iff any of
    // its elements points at a defined address.
    let mut bitmap = vec![0u8; npages.div_ceil(8)];
    let nelmts = if is_filtered {
        dblk.filtered_elements.len()
    } else {
        dblk.elements.len()
    };
    for p in 0..npages {
        let start = p * dblk_page_nelmts;
        let end = ((p + 1) * dblk_page_nelmts).min(nelmts);
        let initialized = if is_filtered {
            dblk.filtered_elements[start..end]
                .iter()
                .any(|e| e.address != UNDEF_ADDR)
        } else {
            dblk.elements[start..end].iter().any(|&a| a != UNDEF_ADDR)
        };
        if initialized {
            bitmap[p / 8] |= 0x80u8 >> (p % 8);
        }
    }

    let prefix = FixedArrayPagedPrefix {
        client_id: hdr.client_id,
        header_addr: dblk.header_addr,
        page_init_bitmap: bitmap,
        prefix_size: 4 + 1 + 1 + sa + npages.div_ceil(8) + 4,
    };

    let mut buf = prefix.encode(ctx);
    debug_assert_eq!(buf.len(), prefix.prefix_size);

    // Append each page: all pages use the full `dblk_page_nelmts` stride;
    // only the last page holds fewer elements (libhdf5 H5FA.c).
    for p in 0..npages {
        let start = p * dblk_page_nelmts;
        let end = ((p + 1) * dblk_page_nelmts).min(nelmts);
        if is_filtered {
            buf.extend_from_slice(&encode_filtered_page(
                &dblk.filtered_elements[start..end],
                ctx,
                chunk_size_len,
            ));
        } else {
            buf.extend_from_slice(&encode_unfiltered_page(&dblk.elements[start..end], ctx));
        }
    }
    buf
}

/// Decode a fixed-array data block for the layout implied by `hdr` — the
/// inverse of [`encode_fixed_array_dblk`], and the single decode dispatch
/// over non-paged/paged × unfiltered/filtered.
///
/// For the paged layout, pages whose bitmap bit is clear are skipped, not
/// decoded: libhdf5 never writes an uninitialized page, so its bytes are
/// arbitrary and carry no valid checksum. Their elements stay at the
/// undefined-address defaults, which is exactly what the bitmap means.
fn decode_fixed_array_dblk(
    ctx: &FormatContext,
    hdr: &FixedArrayHeader,
    buf: &[u8],
    chunk_size_len: usize,
) -> crate::format::FormatResult<FixedArrayDataBlock> {
    let is_filtered = hdr.client_id == FA_CLIENT_FILT_CHUNK;
    let num_elmts = hdr.num_elmts as usize;

    if !hdr.is_paged() {
        return if is_filtered {
            FixedArrayDataBlock::decode_filtered(buf, ctx, num_elmts, chunk_size_len)
        } else {
            FixedArrayDataBlock::decode_unfiltered(buf, ctx, num_elmts)
        };
    }

    let npages = hdr.npages() as usize;
    let dblk_page_nelmts = hdr.dblk_page_nelmts() as usize;
    let prefix = FixedArrayPagedPrefix::decode(buf, ctx, npages as u64)?;

    let mut dblk = if is_filtered {
        FixedArrayDataBlock::new_filtered(prefix.header_addr, num_elmts)
    } else {
        FixedArrayDataBlock::new_unfiltered(prefix.header_addr, num_elmts)
    };
    dblk.client_id = hdr.client_id;

    // Pages follow the prefix back to back; every page spans the full
    // `dblk_page_nelmts` stride except the last, which holds the remainder.
    let mut pos = prefix.prefix_size;
    for p in 0..npages {
        let start = p * dblk_page_nelmts;
        let end = ((p + 1) * dblk_page_nelmts).min(num_elmts);
        let nelmts = end - start;
        if prefix.page_initialized(p) {
            let page_buf = buf.get(pos..).unwrap_or(&[]);
            if is_filtered {
                let elems = decode_filtered_page(page_buf, ctx, nelmts, chunk_size_len)?;
                dblk.filtered_elements[start..end].clone_from_slice(&elems);
            } else {
                let addrs = decode_unfiltered_page(page_buf, ctx, nelmts)?;
                dblk.elements[start..end].copy_from_slice(&addrs);
            }
        }
        pos += nelmts * hdr.element_size as usize + 4;
    }
    Ok(dblk)
}

/// Interior-mutability cell for per-dataset write state, selected by feature.
///
/// This is the §5-B "cfg-selected interior types" from
/// `docs/threadsafe-fine-grained-locking.md`: the single-threaded build uses a
/// `RefCell` (zero overhead, no atomics), while the `threadsafe` build uses a
/// `Mutex` so two threads can write *different* datasets concurrently while the
/// same dataset's writes serialize. Call sites are identical across both via
/// [`Slot::lock`].
#[cfg(not(feature = "threadsafe"))]
pub(crate) struct Slot<T>(std::cell::RefCell<T>);

#[cfg(not(feature = "threadsafe"))]
impl<T> Slot<T> {
    pub(crate) fn new(value: T) -> Self {
        Slot(std::cell::RefCell::new(value))
    }
    /// Borrow the contents mutably (an uncontended `RefCell` borrow).
    pub(crate) fn lock(&self) -> std::cell::RefMut<'_, T> {
        self.0.borrow_mut()
    }
}

#[cfg(feature = "threadsafe")]
pub(crate) struct Slot<T>(std::sync::Mutex<T>);

#[cfg(feature = "threadsafe")]
impl<T> Slot<T> {
    pub(crate) fn new(value: T) -> Self {
        Slot(std::sync::Mutex::new(value))
    }
    /// Lock the contents. Different datasets hold different slots, so this
    /// only contends when two threads write the *same* dataset.
    pub(crate) fn lock(&self) -> std::sync::MutexGuard<'_, T> {
        self.0.lock().unwrap()
    }
}

/// Proof that the create gate (`create_lock`) is held and the new dataset's
/// name passed the uniqueness check. Only [`Hdf5Writer::begin_create`]
/// constructs one and [`Hdf5Writer::push_dataset`] demands one, so a creator
/// cannot reach the dataset registry while skipping either step. Carries
/// the canonical (link-resolved) name the creator must store, so the
/// registry only ever holds tree paths.
pub(crate) struct CreateGuard<'a> {
    #[cfg(not(feature = "threadsafe"))]
    _gate: std::cell::RefMut<'a, ()>,
    #[cfg(feature = "threadsafe")]
    _gate: std::sync::MutexGuard<'a, ()>,
    /// The dataset name with every group hard link in it resolved.
    pub(crate) name: String,
    /// The group that will hold the new dataset's link, resolved from the
    /// path components of `name`; `None` is the root group. Carried here so
    /// [`Hdf5Writer::push_dataset`] registers the child itself and no creator
    /// can leave a dataset whose name says one thing and whose parent group
    /// says another.
    pub(crate) parent: Option<usize>,
}

/// Reference-counted shared pointer, feature-selected. The single-thread
/// build uses `Rc` (no atomics); the `threadsafe` build uses `Arc` so a
/// dataset/group slot can be cloned out of the registry and locked on its
/// own — letting writes to *different* datasets proceed concurrently without
/// holding the registry lock. See `docs/threadsafe-fine-grained-locking.md`
/// (Stage 3).
#[cfg(not(feature = "threadsafe"))]
pub(crate) type Shared<T> = std::rc::Rc<T>;
#[cfg(feature = "threadsafe")]
pub(crate) type Shared<T> = std::sync::Arc<T>;

/// One dataset's cell in the registry: its metadata slot plus the operation
/// lock that serializes whole logical operations on it. Both live in one
/// allocation so they cannot fall out of step — every dataset has its op
/// lock by construction.
pub(crate) struct DatasetCell {
    /// Serializes one *whole* logical operation on this dataset.
    ///
    /// The metadata slot below serializes each individual acquisition, but a
    /// multi-acquisition operation — take the append buffer → write chunks →
    /// re-buffer the tail → extend, or flush-then-overwrite in a slice write
    /// — would interleave with a concurrent same-dataset operation *between*
    /// its acquisitions under `threadsafe`. Public write entries take this
    /// lock and delegate to `_inner` variants; `_inner` variants and the
    /// `pub(crate)` write helpers require the caller to hold it (or to hold
    /// the writer exclusively via `&mut`, as close and the SWMR wrapper do).
    ///
    /// Not reentrant: the single-thread build's `RefCell` panics instantly
    /// on a nested acquisition, so a missed entry/inner split fails loudly
    /// in every test run rather than deadlocking only under `threadsafe`.
    ///
    /// Lock order: `create_lock → op → registry spine → metadata slot`. An
    /// op lock is never held across another dataset's op lock, except by
    /// [`Hdf5Writer::read_live`], which takes several in index order and
    /// waits on no lock a writer holds while it has them; no op-lock holder
    /// takes `create_lock`, so the order is acyclic.
    pub(crate) op: Slot<()>,
    info: Slot<DatasetInfo>,
}

impl DatasetCell {
    pub(crate) fn new(info: DatasetInfo) -> Self {
        DatasetCell {
            op: Slot::new(()),
            info: Slot::new(info),
        }
    }

    /// Borrow the metadata slot (a single acquisition; see [`Self::op`] for
    /// whole-operation serialization).
    #[cfg(not(feature = "threadsafe"))]
    pub(crate) fn lock(&self) -> std::cell::RefMut<'_, DatasetInfo> {
        self.info.lock()
    }

    /// Lock the metadata slot (a single acquisition; see [`Self::op`] for
    /// whole-operation serialization).
    #[cfg(feature = "threadsafe")]
    pub(crate) fn lock(&self) -> std::sync::MutexGuard<'_, DatasetInfo> {
        self.info.lock()
    }
}

/// A single dataset's [`DatasetCell`], reference-counted so a writer can
/// clone it out of the registry (releasing the registry lock) and then lock
/// just this one dataset. Two threads writing different datasets take
/// different `DatasetRef` locks and never contend; the same dataset's writes
/// serialize, which is required because one chunk index is not concurrently
/// mutable.
pub(crate) type DatasetRef = Shared<DatasetCell>;

/// A single group's metadata behind its own [`Slot`], reference-counted like
/// [`DatasetRef`].
pub(crate) type GroupRef = Shared<Slot<GroupInfo>>;

/// Appended frames held back until they complete a chunk.
///
/// The buffer is the sole authority for rows `base .. base + frames`: the
/// file's chunks do not hold them yet, and any operation that writes those
/// rows must go through [`Hdf5Writer::flush_append_buffer`] first. `base` is
/// recorded when the frames are buffered — never derived from the current
/// extent, which an `extend_dataset` can move independently.
pub struct AppendBuffer {
    /// Absolute row of the first buffered frame.
    pub base: u64,
    /// Number of buffered frames.
    pub frames: u64,
    /// The frames' bytes, `frames` whole rows, row-major.
    pub bytes: Vec<u8>,
}

/// One file a dataset's raw data lives in, as the writer holds it: the name
/// the I/O path opens, together with the local-heap offset the External File
/// List message stores that name as.
///
/// The two halves are one entry rather than two parallel lists because they
/// describe one slot — the message encodes `name_offset`, and every read or
/// write of the slot's bytes opens `name`; splitting them is what lets a
/// rewrite pair a name with another slot's offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalFile {
    /// The file name exactly as the heap stores it. Resolved against
    /// `HDF5_EXTFILE_PREFIX` at I/O time, never here — the same rule the read
    /// side follows.
    pub name: String,
    /// Where `name` sits in the local heap at [`ExternalStorage::heap_addr`].
    pub name_offset: u64,
    /// Byte offset within `name` where this slot's region begins.
    pub offset: u64,
    /// Bytes of the dataset's raw data this slot holds.
    pub size: u64,
}

/// A dataset whose contiguous raw data lives outside this file — the External
/// File List message (`H5O_EFL_ID`) and the local heap its names are in.
///
/// The data layout message of such a dataset still says `Contiguous`, with
/// its address left undefined: it is this message's presence that makes
/// libhdf5 route the dataset's I/O through `H5D_LOPS_EFL` (H5Dlayout.c).
#[derive(Debug, Clone)]
pub struct ExternalStorage {
    /// Address of the local heap header holding every slot's name.
    pub heap_addr: u64,
    /// The files, in the order their regions concatenate into the dataset's
    /// logical byte range.
    pub files: Vec<ExternalFile>,
    /// The prefix every one of those names is joined against, and the open
    /// that settled it. Lives here rather than on [`DatasetInfo`] so a
    /// dataset with no external storage cannot carry a prefix and a dataset
    /// with external storage cannot lack one.
    prefix: EfilePrefix,
}

/// The expanded external file prefix in force for one dataset, and the open
/// that decided it — libhdf5's `dset->shared->extfile_prefix`.
///
/// `H5D__build_file_prefix` runs it once per open of the shared info, from
/// the dapl of `H5D__create` (H5Dint.c:1318) or of the `H5D__open` that
/// found no shared info yet (:1537), and both `H5D__efl_read` and
/// `H5D__efl_write` then join against that one answer (H5Defl.c:315-317,
/// :429-431). Measured under libhdf5 1.14.6 and 2.0.0: `H5Dcreate2` with a
/// dapl naming a directory creates the raw data file there at `H5Dwrite`,
/// and `HDF5_EXTFILE_PREFIX` shadows that property on the write path exactly
/// as it does on the read path.
#[derive(Debug, Clone, Default)]
struct EfilePrefix {
    /// The expansion itself; `None` is "no prefix", which leaves a stored
    /// name to resolve against the process's current directory.
    expanded: Option<PathBuf>,
    /// The open that decided [`expanded`](Self::expanded). An expired handle
    /// means no open is holding the answer any more, so the next one settles
    /// it afresh — which is the state a dataset this session reopened starts
    /// in, `H5Fopen` opening no dataset of its own.
    open: std::sync::Weak<()>,
}

impl ExternalStorage {
    /// The message this storage encodes to (`H5O_efl_t`).
    fn message(&self) -> ExternalFileListMessage {
        ExternalFileListMessage {
            heap_addr: self.heap_addr,
            slots: self
                .files
                .iter()
                .map(
                    |f| crate::format::messages::external_file_list::ExternalFileSlot {
                        name_offset: f.name_offset,
                        offset: f.offset,
                        size: f.size,
                    },
                )
                .collect(),
        }
    }

    /// Bytes the slots reserve in total (`H5O_efl_total_size`), saturating
    /// rather than wrapping so an overflowing list reads as "as large as it
    /// gets" and passes any size check instead of failing one.
    fn total_size(&self) -> u64 {
        self.files
            .iter()
            .fold(0u64, |acc, f| acc.saturating_add(f.size))
    }
}

/// A dataset whose elements are read out of other datasets — the virtual
/// layout message (`H5D_VIRTUAL`) and the mapping list it points at.
///
/// The mappings live in one global heap object rather than in the header
/// (`H5D__virtual_store_layout`), so the layout message carries only its
/// address and index; the list itself is kept here so a rewrite of the header
/// can re-emit the message pointing at the same object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualStorage {
    /// Address of the global heap collection holding the mapping list.
    pub heap_addr: u64,
    /// Index of the mapping-list object within that collection.
    pub heap_index: u32,
    /// The mappings themselves, in the order they were declared — which is
    /// the order libhdf5 resolves overlapping ones in.
    pub mappings: Vec<VirtualMapping>,
}

/// Where a contiguous dataset's raw bytes live, read off its registry entry
/// so the write itself can run with the slot unlocked.
///
/// The one place that choice is made; see [`DatasetInfo::contiguous_target`].
enum ContiguousTarget {
    /// A block in this file, starting at this address.
    Local(u64),
    /// The files an External File List names, in dataset order, and the
    /// prefix in force for the open doing the writing — carried together
    /// because a slot name means nothing without it.
    External {
        files: Vec<ExternalFile>,
        prefix: Option<PathBuf>,
    },
    /// Nowhere: the dataset is virtual, and every element of it is stored in
    /// whichever source dataset its mappings send that element to.
    Virtual,
    /// The image its data layout message carries.
    Compact,
}

/// What a writer-mode `H5Dataset` handle is built from — the shape and
/// element width it answers questions with, the chunk index it writes
/// through, and the open it holds.
pub(crate) struct DatasetHandleParts {
    pub(crate) element_size: usize,
    /// `None` for storage that is not chunked.
    pub(crate) chunk_index: Option<ChunkIndexKind>,
    /// Keeps this open alive; see [`Hdf5Writer::bind_efile_prefix`].
    pub(crate) open: Option<crate::io::reader::DatasetOpenToken>,
    pub(crate) access: DatasetAccess,
    pub(crate) is_null: bool,
}

impl ContiguousTarget {
    /// Whether this target is storage bytes can be written into at all —
    /// false only for [`ContiguousTarget::Virtual`], which names sources
    /// rather than storage.
    fn is_storage(&self) -> bool {
        !matches!(self, Self::Virtual)
    }
}

/// The one refusal of a write into a virtual dataset, so the two paths that
/// can reach one — [`Hdf5Writer::write_contiguous_bytes`] and the pre-insert
/// gate of [`Hdf5Writer::write_vlen_strings_slice`] — say the same thing.
///
/// libhdf5 does take this write, pushing each element through the mapping
/// that covers it into the source dataset holding it (`H5D__virtual_write`);
/// this writer never opens a source file, so it refuses rather than dropping
/// the bytes somewhere they cannot be read back from.
/// The legality checks `H5Pset_virtual` runs over one mapping —
/// `H5D_virtual_check_mapping_pre` and `H5D_virtual_check_mapping_post`
/// (H5Dvirtual.c).
///
/// The two upstream checks that need the *source dataset's* own extent (the
/// limited/limited element-count match, and a printf mapping's single-block
/// match) are not run here for the same reason upstream skips them when the
/// source space status is `H5O_VIRTUAL_STATUS_INVALID`: a mapping may name a
/// source that does not exist yet, and nothing here opens one.
fn check_virtual_mapping(dataset: &str, m: &VirtualMapping) -> IoResult<()> {
    for (which, sel) in [
        ("virtual", &m.virtual_selection),
        ("source", &m.source_selection),
    ] {
        if matches!(sel, Selection::Points(_)) {
            return Err(crate::io::IoError::Unsupported(format!(
                "virtual dataset '{dataset}' has a point {which} selection, which \
                 H5D_virtual_check_mapping_pre refuses for every virtual dataset mapping \
                 (\"point selections not currently supported with virtual datasets\")"
            )));
        }
    }

    let unlim_virtual = m.virtual_selection.unlim_dim().is_some();
    let unlim_source = m.source_selection.unlim_dim().is_some();

    // Both sides unbounded: the mapping grows with its source, so the slices
    // they exchange must be the same shape whatever either extent becomes.
    if unlim_virtual && unlim_source {
        if let (Some(v), Some(sr)) = (
            regular_hyperslab(&m.virtual_selection),
            regular_hyperslab(&m.source_selection),
        ) {
            let (nv, ns) = (v.num_elem_non_unlim(), sr.num_elem_non_unlim());
            if nv != ns {
                return Err(crate::io::IoError::InvalidState(format!(
                    "virtual dataset '{dataset}' maps an unlimited source selection onto an \
                     unlimited virtual selection, but a slice of the non-unlimited \
                     dimensions holds {ns:?} source elements and {nv:?} virtual ones"
                )));
            }
        }
    }

    // `H5D_virtual_check_mapping_post`: an unlimited virtual selection over a
    // limited source selection is the printf shape, where each block of the
    // virtual selection is filled by a *different* source dataset named by
    // substituting that block's index. It needs a `%b` to name them, and a
    // hyperslab virtual selection to have blocks at all; every other shape
    // needs the opposite, since a substitution with only one block to fill
    // has nothing to vary over.
    let nsubs = parse_source_name(&m.source_file_name)
        .and_then(|f| Ok(f.nsubs() + parse_source_name(&m.source_dset_name)?.nsubs()))
        .map_err(|e| {
            crate::io::IoError::InvalidState(format!(
                "virtual dataset '{dataset}' source name: {e}"
            ))
        })?;
    if unlim_virtual && !unlim_source {
        if nsubs == 0 {
            return Err(crate::io::IoError::InvalidState(format!(
                "virtual dataset '{dataset}' has an unlimited virtual selection, a limited \
                 source selection, and no printf specifiers in source names"
            )));
        }
        if !matches!(m.virtual_selection, Selection::Hyperslab { .. }) {
            return Err(crate::io::IoError::InvalidState(format!(
                "virtual dataset '{dataset}' has a printf mapping whose virtual selection is \
                 not a hyperslab; the substitution runs over the blocks of that hyperslab"
            )));
        }
    } else if nsubs > 0 {
        return Err(crate::io::IoError::InvalidState(format!(
            "virtual dataset '{dataset}' has printf specifier(s) in source name(s) without \
             an unlimited virtual selection and limited source selection"
        )));
    }
    Ok(())
}

/// The regular (start, stride, count, block) form behind a selection, or
/// `None` — the only form that can carry `H5S_UNLIMITED`, so every unlimited
/// check goes through it.
fn regular_hyperslab(sel: &Selection) -> Option<&crate::format::selection::RegularHyperslab> {
    match sel {
        Selection::Hyperslab {
            form: crate::format::selection::Hyperslab::Regular(r),
            ..
        } => Some(r),
        _ => None,
    }
}

fn virtual_write_refused() -> crate::io::IoError {
    crate::io::IoError::Unsupported(
        "cannot write into a virtual dataset: its elements live in the source datasets \
         its mappings name, and this writer does not write through to them — write the \
         source datasets themselves"
            .into(),
    )
}

/// Metadata for a dataset being written.
///
/// The whole struct lives behind a per-dataset [`Slot`] (via [`DatasetRef`]).
/// The streaming write path locks it only briefly — compression runs *outside*
/// the lock — so writes to different datasets do not contend, and a structural
/// op (create/delete) that scans names only momentarily touches a sibling
/// slot.
pub struct DatasetInfo {
    /// Link name within the root group.
    pub name: String,
    /// Element datatype.
    pub datatype: DatatypeMessage,
    /// The committed datatype this dataset shares, when it was created from
    /// one. The type itself stays in [`datatype`](Self::datatype) — the
    /// dataspace, the element width and every payload check need it — and
    /// this says the header must store a pointer to that object instead of a
    /// datatype message of its own.
    pub committed_type: Option<CommittedTypeRef>,
    /// Dataspace (dimensionality).
    pub dataspace: DataspaceMessage,
    /// The object format the reopen found this dataset's messages written in,
    /// `None` for a dataset this session created.
    ///
    /// A rewrite re-encodes the whole header — the shared-message table is
    /// laid out whole, so every heap ID moves and every header naming one has
    /// to be written again. Re-deriving the message format from the reopened
    /// session's bounds would upgrade messages the file already has, which
    /// libhdf5 never does: it grows a header in place and leaves every
    /// message it did not touch alone. The same rule the reopen already
    /// applies to a group it found in a symbol table
    /// ([`uses_symbol_table`](Hdf5Writer::uses_symbol_table)) — what the file
    /// says governs, not what this session's bound would have chosen.
    pub read_format: Option<ObjectFormat>,
    /// File offset of the dataset's object header (set during finalize).
    pub obj_header_addr: u64,
    /// File offset of the raw data block (contiguous only).
    pub data_addr: u64,
    /// Size of the raw data in bytes (contiguous only).
    pub data_size: u64,
    /// The raw data itself, for a compact dataset — the whole image, which
    /// [`build_dataset_header`](Hdf5Writer::build_dataset_header) puts inside
    /// the data layout message rather than in a block of its own. `Some` is
    /// what makes a dataset compact, and the buffer is created at its final
    /// length (filled, as `H5D__compact_fill` does, before any write), so it
    /// is also the dataset's byte count; `data_addr`/`data_size` stay at the
    /// "no block in the file" values a compact dataset shares with a NULL one.
    pub compact: Option<Vec<u8>>,
    /// The files this dataset's contiguous raw data lives in, when it lives
    /// outside this HDF5 file. `Some` is what makes a contiguous dataset
    /// externally stored: its `data_addr` stays [`UNDEF_ADDR`] and every byte
    /// goes to the files named here instead of to a block of this file's own.
    pub external: Option<ExternalStorage>,
    /// The source datasets this dataset's elements are read from, when it is
    /// virtual. `Some` is what makes it virtual, and it stores nothing of its
    /// own: `data_addr`/`data_size` keep the "no block in this file" values a
    /// compact dataset also has.
    pub virtual_storage: Option<VirtualStorage>,
    /// Chunked storage info (None for contiguous).
    pub chunked: Option<ChunkedDatasetInfo>,
    /// Fixed array chunked storage info.
    pub fixed_array: Option<FixedArrayDatasetInfo>,
    /// B-tree v2 chunked storage info.
    pub btree_v2: Option<Bt2DatasetInfo>,
    /// Implicit (no structure) chunked storage info.
    pub implicit: Option<ImplicitDatasetInfo>,
    /// Single-chunk chunked storage info: the whole (fixed) dataspace is
    /// exactly one chunk.
    pub single_chunk: Option<SingleChunkDatasetInfo>,
    /// Version-1 B-tree chunked storage info — the classic-format index.
    pub btree_v1: Option<BtreeV1DatasetInfo>,
    /// Appended frames not yet written to chunks, `None` when empty.
    pub append: Option<AppendBuffer>,
    /// Attributes attached to this dataset.
    pub attributes: Vec<AttributeEntry>,
    /// File offset where the dataset object header was written (for SWMR in-place rewrites).
    pub obj_header_written_addr: Option<u64>,
    /// Encoded size of the dataset object header (for verifying in-place rewrites fit).
    /// Every block the object's on-disk header occupies, chunk 0 first, or
    /// empty when it has none yet. A rewrite keeps chunk 0's block — its
    /// address is what every reference to the object holds — and frees the
    /// rest, so a continuation block left behind is space no free-space
    /// manager records.
    pub obj_header_blocks: crate::io::object_header_io::HeaderBlocks,
    /// Filter pipeline for compressed chunks.
    pub filter_pipeline: Option<FilterPipeline>,
    /// Soft-deleted: excluded from finalize output.
    pub deleted: bool,
    /// The dataspace extent changed this session (`extend_dataset` /
    /// `set_dataset_extent`). On a reopened dataset the finalize gate
    /// otherwise infers "modified" from `chunks_written` alone, and a
    /// session that only changed the extent would keep the old on-disk
    /// header — silently dropping the new shape.
    pub extent_dirty: bool,
    /// Something the object header encodes changed this session without
    /// touching the dataset's storage — an attribute set or removed, a fill
    /// value defined. See [`header_stale`](DatasetInfo::header_stale).
    pub header_dirty: bool,
    /// The hard link count the on-disk header was written with, so finalize
    /// can tell that this session changed it.
    ///
    /// A count, not a flag, because the count is what the header records and
    /// the ways to change it are many: creating a link, unlinking one,
    /// deleting a link's parent group, promoting a link to a primary name.
    /// Comparing the value closes all of them at once, where a dirty flag
    /// would have to be set at each and would be forgotten at the next one
    /// added.
    pub nlink_written: u32,
    /// When the link naming this dataset was created; see
    /// [`GroupInfo::creation_seq`].
    pub creation_seq: u64,
    /// How this dataset records creation order for its attributes — the
    /// file's creation-order policy captured when the dataset was created,
    /// the way libhdf5 captures the DCPL. A dataset holds no links, so only
    /// the attribute half of [`TrackOrder`] applies to it.
    pub track_attr_order: CreationOrder,
    /// User-defined fill value bytes (exactly one element wide). `None`
    /// means default zero-fill; `Some` is emitted as a `fill_defined = 2`
    /// fill-value message in the dataset object header.
    pub fill_value: Option<Vec<u8>>,
    /// Fill value write time (`H5Pset_fill_time`'s `H5D_fill_time_t`, one of
    /// [`FILL_TIME_ALLOC`], [`FILL_TIME_NEVER`], [`FILL_TIME_IFSET`]),
    /// emitted verbatim into the fill-value message's write-time field.
    /// Defaults to `FILL_TIME_IFSET`, `H5D_CRT_FILL_TIME_DEF` — what a fresh
    /// dataset creation property list carries until `set_dataset_fill_time`
    /// says otherwise.
    pub fill_time: u8,
    /// Layout message version for chunked storage: 4, or 5 when the chunk
    /// index encodes stored chunk sizes in a fixed `sizeof_size` field
    /// (libhdf5 2.0). Chosen at create by `Hdf5Writer::chunk_layout_version`,
    /// preserved from the file on reopen, and emitted verbatim at finalize.
    /// Contiguous datasets ignore it.
    pub layout_version: u8,
    /// The times this object tracks: `Some` exactly when it was created with
    /// `H5Pset_obj_track_times(true)`, `None` when it was not.
    ///
    /// One meaning on both header versions, which store them differently and
    /// store different amounts of them: a version-2 header keeps all four in
    /// its prefix, and a version-1 dataset keeps one, in an `H5O_MTIME_NEW`
    /// message. [`touch_oh`] is the single place that turns this into either
    /// of those, so the four fields are here whichever version the object
    /// has, exactly as `H5O_t` carries `atime`/`mtime`/`ctime`/`btime` for a
    /// version-1 header it never serialises them from.
    pub times: Option<ObjectTimes>,
}

impl DatasetInfo {
    /// Which chunk index this dataset uses, `None` for storage that is not
    /// chunked — the one place the index-carrying fields are turned into an
    /// answer.
    ///
    /// INVARIANT: a chunk index added to this struct is added here. A site
    /// that spells the disjunction out itself is what classifies a new index
    /// as contiguous storage, and contiguous storage is read and written at
    /// [`data_addr`](Self::data_addr) — which a chunked dataset leaves
    /// undefined, so the misclassification is a read or a write at
    /// `UNDEF_ADDR` rather than an error.
    pub(crate) fn chunk_index_kind(&self) -> Option<ChunkIndexKind> {
        if self.chunked.is_some() {
            Some(ChunkIndexKind::ExtensibleArray)
        } else if self.fixed_array.is_some() {
            Some(ChunkIndexKind::FixedArray)
        } else if self.btree_v2.is_some() {
            Some(ChunkIndexKind::BtreeV2)
        } else if self.implicit.is_some() {
            Some(ChunkIndexKind::Implicit)
        } else if self.single_chunk.is_some() {
            Some(ChunkIndexKind::SingleChunk)
        } else if self.btree_v1.is_some() {
            Some(ChunkIndexKind::BtreeV1)
        } else {
            None
        }
    }

    /// Whether this dataset's raw data is stored in chunks — the question
    /// every storage-form test asks, asked in one place.
    pub(crate) fn is_chunked(&self) -> bool {
        self.chunk_index_kind().is_some()
    }

    fn contiguous_size(&self) -> u64 {
        self.compact
            .as_ref()
            .map_or(self.data_size, |image| image.len() as u64)
    }

    /// Where this dataset's contiguous raw bytes live, or `None` when it has
    /// no contiguous storage to write into at all — a chunked dataset, or one
    /// whose block was never allocated.
    ///
    /// INVARIANT: every read and write of a contiguous dataset's raw bytes
    /// picks its storage here and reaches it through
    /// [`Hdf5Writer::read_contiguous_bytes`] or
    /// [`Hdf5Writer::write_contiguous_bytes`]. A site that used `data_addr`
    /// itself would miss a compact image and an external file list — `data_addr`
    /// is [`UNDEF_ADDR`] for both — and would write a virtual dataset's bytes,
    /// which are not this file's to write at all.
    ///
    /// Chunked storage is excluded through
    /// [`chunk_index_kind`](Self::chunk_index_kind) rather than by naming the
    /// index-carrying fields, so an index added to this struct cannot arrive
    /// here as contiguous storage: an implicit-indexed dataset reads
    /// `data_addr` as the base of its chunk grid, which as a contiguous
    /// destination would take a raw write meant for one chunk and lay it over
    /// the whole grid.
    fn contiguous_target(&self) -> Option<ContiguousTarget> {
        if self.is_chunked() {
            return None;
        }
        if self.compact.is_some() {
            return Some(ContiguousTarget::Compact);
        }
        if self.virtual_storage.is_some() {
            return Some(ContiguousTarget::Virtual);
        }
        match &self.external {
            Some(ext) => Some(ContiguousTarget::External {
                files: ext.files.clone(),
                prefix: ext.prefix.expanded.clone(),
            }),
            None => {
                (self.data_addr != UNDEF_ADDR).then_some(ContiguousTarget::Local(self.data_addr))
            }
        }
    }

    /// The one run of file bytes an implicitly indexed dataset's chunk grid
    /// is — its start and its length — or `None` when the dataset is indexed
    /// some other way or its space is not allocated yet.
    ///
    /// That index has no per-chunk structure to hold an address in: every
    /// chunk sits at `data_addr + linear_index * chunk_bytes` and the grid is
    /// allocated whole at create (`H5D__none_idx_get_addr`, H5Dnone.c). So the
    /// run is file space this writer allocated, and it is the *only* storage a
    /// chunk of such a dataset can occupy — the builder refuses external and
    /// virtual storage together with chunked storage, which is why
    /// [`allocated_storage_run`](Self::allocated_storage_run) can name it
    /// [`ContiguousTarget::Local`] and no chunk write can reach the others.
    fn implicit_grid(&self) -> Option<(u64, u64)> {
        let imp = self.implicit.as_ref()?;
        (imp.data_addr != UNDEF_ADDR).then_some((imp.data_addr, imp.data_size))
    }

    /// The run of raw storage this writer *allocated* for the dataset — the
    /// target to initialise it through and its size — or `None` when it
    /// allocated none.
    ///
    /// The two storage forms that are one run of bytes: a contiguous
    /// dataset's data block, and an implicitly indexed dataset's chunk grid.
    /// A compact dataset is excluded (its bytes are its layout message) and so
    /// is every other chunk index, whose chunks are placed one at a time.
    ///
    /// External storage is excluded because this writer does not allocate it:
    /// `H5D__alloc_storage` skips its whole body — the space reservation and
    /// the `H5D__init_storage` that would tile the fill value into it — for a
    /// dataset with an external file list or an empty extent, "we assume that
    /// external storage is already allocated by the caller, or at least will
    /// be before I/O is performed" (H5Dint.c:2270-2274). Measured under
    /// libhdf5 1.14.6 and 2.0.0: a user fill value, `H5D_FILL_TIME_ALLOC` and
    /// `H5D_ALLOC_TIME_EARLY` together leave the raw data file uncreated at
    /// `H5Dcreate2`, and a read before any write fails with "unable to open
    /// external raw data file" rather than reporting the fill.
    ///
    /// INVARIANT: only storage whose bytes this file owns is initialised as
    /// one run, so the allocate-time fill cannot reach the files an external
    /// file list names or the sources a virtual dataset maps.
    fn allocated_storage_run(&self) -> Option<(ContiguousTarget, u64)> {
        match self.implicit_grid() {
            Some((addr, size)) => Some((ContiguousTarget::Local(addr), size)),
            // Not a fallthrough for an unallocated implicit grid:
            // `contiguous_target` answers `None` for every chunked dataset.
            None => match self.contiguous_target() {
                Some(t @ ContiguousTarget::Local(_)) => Some((t, self.data_size)),
                _ => None,
            },
        }
    }

    /// Whether the file is behind this dataset's chunk index, or `None` when
    /// it has no index of its own to write.
    fn index_unflushed(&self) -> Option<bool> {
        self.chunked
            .as_ref()
            .map(|c| c.unflushed)
            .or(self.fixed_array.as_ref().map(|f| f.unflushed))
            .or(self.btree_v2.as_ref().map(|b| b.unflushed))
            .or(self.btree_v1.as_ref().map(|b| b.unflushed))
    }

    /// Whether this session wrote chunk data or changed the extent.
    fn storage_dirty(&self) -> bool {
        self.chunked.as_ref().is_some_and(|c| c.chunks_written > 0)
            || self
                .fixed_array
                .as_ref()
                .is_some_and(|f| f.chunks_written > 0)
            || self.btree_v2.as_ref().is_some_and(|b| b.chunks_written > 0)
            || self.btree_v1.as_ref().is_some_and(|b| b.chunks_written > 0)
            || self
                .single_chunk
                .as_ref()
                .is_some_and(|s| s.chunks_written > 0)
            || self.extent_dirty
    }

    pub(crate) fn fill_value_message(&self) -> FillValueMessage {
        // `H5P__init_def_layout` gives each storage class its own default
        // allocation time: incremental for chunked and for virtual (whose
        // source datasets are allocated as they are written), early for
        // compact (the space is the header, so it exists as soon as the
        // dataset does), late for contiguous. An implicitly indexed dataset is
        // the one chunked exception, and not by default but by definition:
        // early allocation is a *condition* of that index
        // (`H5D__layout_set_latest_indexing`), so a header claiming
        // incremental would describe a file libhdf5 would never have chosen
        // this index for. A single-chunk dataset can go either way — unlike
        // Implicit, early allocation is not one of its selection conditions
        // — so its `early_alloc` flag (set only for an unfiltered dataset
        // created that way) is what this checks instead.
        let alloc_time = if self.compact.is_some()
            || self.implicit.is_some()
            || self.single_chunk.as_ref().is_some_and(|s| s.early_alloc)
        {
            1 // early
        } else if self.is_chunked() || self.virtual_storage.is_some() {
            3 // incremental
        } else {
            2 // late
        };
        // `H5D__update_oh_info` (H5Dint.c:927-943): a variable-length
        // datatype with no explicit fill value forces ALLOC regardless of
        // the declared policy — its heap-reference encoding has no safe
        // all-zero "no fill" representation, so libhdf5 always writes the
        // (empty) fill value at allocation for such a dataset. `IFSET` is
        // the only declared policy this touches: an explicit `ALLOC` is
        // already what it forces, and upstream rejects `NEVER` for a
        // VL-typed dataset at `H5Dcreate` outright — this crate's
        // VL-typed datasets have no builder path to declare `NEVER` in the
        // first place, so that branch cannot be reached here.
        let is_vlen = matches!(
            self.datatype,
            DatatypeMessage::VarLenString { .. } | DatatypeMessage::VarLenSequence { .. }
        );
        let fill_write_time =
            if is_vlen && self.fill_value.is_none() && self.fill_time == FILL_TIME_IFSET {
                FILL_TIME_ALLOC
            } else {
                self.fill_time
            };
        // No fill value of the dataset's own is `fill_defined = 1`, the
        // implicit default zero fill — under the same per-layout-class
        // `alloc_time` (`H5P__set_layout`, H5Pdcpl.c:1864-1877), not
        // `FillValueMessage::default()`'s hardcoded LATE: that was wrong for a
        // compact (EARLY) or virtual (INCR) dataset with no fill value, only
        // coincidentally right for contiguous.
        FillValueMessage {
            alloc_time,
            fill_write_time,
            fill_defined: if self.fill_value.is_some() { 2 } else { 1 },
            fill_value: self.fill_value.clone(),
        }
    }

    pub(crate) fn layout_message(&self) -> DataLayoutMessage {
        let layout_dims = |chunk_dims: &[u64]| {
            let mut dims = chunk_dims.to_vec();
            dims.push(self.datatype.element_size() as u64);
            dims
        };
        if let Some(ref chunked) = self.chunked {
            DataLayoutMessage::chunked_v4_earray(
                self.layout_version,
                layout_dims(&chunked.chunk_dims),
                chunked.earray_params.clone(),
                chunked.ea_header_addr,
            )
        } else if let Some(ref fa) = self.fixed_array {
            DataLayoutMessage::chunked_v4_farray(
                self.layout_version,
                layout_dims(&fa.chunk_dims),
                FixedArrayParams::default_params(),
                fa.fa_header_addr,
            )
        } else if let Some(ref bt2) = self.btree_v2 {
            DataLayoutMessage::chunked_v4_btree_v2(
                self.layout_version,
                layout_dims(&bt2.chunk_dims),
                crate::format::messages::data_layout::Bt2Params {
                    node_size: bt2.index.node_size,
                    split_percent: bt2.index.split_percent,
                    merge_percent: bt2.index.merge_percent,
                },
                bt2.bt2_header_addr,
            )
        } else if let Some(ref imp) = self.implicit {
            DataLayoutMessage::chunked_v4_implicit(
                self.layout_version,
                layout_dims(&imp.chunk_dims),
                imp.data_addr,
            )
        } else if let Some(ref sc) = self.single_chunk {
            let dims = layout_dims(&sc.chunk_dims);
            if self.filter_pipeline.is_some() {
                DataLayoutMessage::chunked_v4_single_filtered(
                    dims,
                    sc.data_addr,
                    sc.nbytes,
                    sc.filter_mask,
                )
            } else {
                DataLayoutMessage::chunked_v4_single(dims, sc.data_addr)
            }
        } else if let Some(ref bt1) = self.btree_v1 {
            // The classic index: a version-3 layout message carrying the
            // address of the tree's root node, which is undefined until a
            // chunk is written.
            DataLayoutMessage::chunked_v3_btree_v1(layout_dims(&bt1.chunk_dims), bt1.root_addr)
        } else if let Some(ref image) = self.compact {
            DataLayoutMessage::compact(image.clone())
        } else if let Some(ref virt) = self.virtual_storage {
            // Version 4 always: the virtual layout class did not exist before
            // it, so the default virtual layout is created at version 4 and
            // `H5Pset_virtual` raises any lower one to it (H5Pdcpl.c),
            // whatever the file's library-version bounds say — which is why a
            // v0-superblock file can still hold one.
            DataLayoutMessage::virtual_layout(4, virt.heap_addr, virt.heap_index)
        } else {
            DataLayoutMessage::contiguous(self.data_addr, self.data_size)
        }
    }

    /// Whether a reopened dataset's on-disk object header no longer describes
    /// it.
    ///
    /// INVARIANT: every mutation of something `build_dataset_header` encodes
    /// must show up here. Finalize keeps the original header when this is
    /// false, so a change this misses is not deferred — it is discarded, with
    /// no error to say so. Attributes were the case that proved it: they are
    /// invisible to the chunk-write counters, so an attribute set on a
    /// reopened dataset vanished at close.
    fn header_stale(&self) -> bool {
        self.storage_dirty() || self.header_dirty
    }

    /// The same question for the one thing the dataset itself cannot see: how
    /// many hard links resolve to it. That count lives in the header — an
    /// Object Reference Count message in a version-2 header, the `nlink`
    /// prefix field of a version-1 one — but it is a property of the file's
    /// link graph, so the caller supplies today's value.
    fn header_stale_with(&self, nlink: u32) -> bool {
        self.header_stale() || nlink != self.nlink_written
    }

    /// Record that this dataset's on-disk object header was just written with
    /// `nlink` in it.
    ///
    /// INVARIANT: every write of a dataset object header passes through here.
    /// [`header_stale_with`](Self::header_stale_with) is the one authority for
    /// "does what is on disk still describe this dataset?", and it answers by
    /// comparing against [`nlink_written`](Self::nlink_written) — so a site
    /// that writes a header without saying so leaves that answer describing an
    /// older write. There are three writers: `finalize`, `finalize_for_swmr`
    /// and `write_dataset_header_inplace`. The last recorded nothing; it could
    /// not drift today only because a count it could write is a count that
    /// makes the header outgrow its block, which it refuses. That is a
    /// property of the reference-count message's size, not a rule anything
    /// states, and it is not what the field's definition rests on.
    fn header_written(&mut self, nlink: u32) {
        self.nlink_written = nlink;
    }
}

/// Runtime metadata for a chunked dataset.
pub struct ChunkedDatasetInfo {
    /// Chunk dimension sizes.
    pub chunk_dims: Vec<u64>,
    /// Extensible array parameters.
    pub earray_params: EarrayParams,
    /// File offset of the EA header.
    pub ea_header_addr: u64,
    /// File offset of the EA index block.
    pub ea_iblk_addr: u64,
    /// In-memory copy of the EA header (for updating statistics).
    pub ea_header: ExtensibleArrayHeader,
    /// In-memory copy of the EA index block (for unfiltered datasets).
    pub ea_iblk: ExtensibleArrayIndexBlock,
    /// Number of chunks written so far.
    pub chunks_written: u64,
    /// Set by every index change; cleared only by [`Hdf5Writer::flush_dataset_synced`].
    pub unflushed: bool,
    /// Filtered index block (for compressed datasets).
    pub filt_iblk: Option<FilteredIndexBlock>,
    /// chunk_size_len for filtered entries.
    pub chunk_size_len: u8,
    ea_cache: EaCache,
}

impl ChunkedDatasetInfo {
    /// The index block's data-block and super-block address slots, from
    /// whichever of the two index-block classes this array has.
    fn iblk_addrs(&self) -> (&[u64], &[u64]) {
        match &self.filt_iblk {
            Some(f) => (&f.dblk_addrs, &f.sblk_addrs),
            None => (&self.ea_iblk.dblk_addrs, &self.ea_iblk.sblk_addrs),
        }
    }

    /// [`iblk_addrs`](Self::iblk_addrs), mutably.
    fn iblk_addrs_mut(&mut self) -> (&mut [u64], &mut [u64]) {
        match &mut self.filt_iblk {
            Some(f) => (&mut f.dblk_addrs, &mut f.sblk_addrs),
            None => (&mut self.ea_iblk.dblk_addrs, &mut self.ea_iblk.sblk_addrs),
        }
    }
}

/// Where an extensible-array entry lives, as
/// [`Hdf5Writer::ea_slot`] resolves it (`H5EA__lookup_elmt`).
#[derive(Clone, Copy)]
enum EaSlot {
    /// Element `elem` of the index block, which is held in memory.
    Index(usize),
    /// Entry `offset` of the `nelmts`-entry block at `addr`.
    Block {
        addr: u64,
        block: EaEntryBlock,
        nelmts: usize,
        offset: usize,
    },
    /// The super block, data block or page that would hold the entry was
    /// never created, so no entry from here up to chunk index `end` exists.
    Absent { end: u64 },
}

/// A block of extensible-array entries.
#[derive(Clone, Copy)]
enum EaEntryBlock {
    /// An unpaged data block, prefix and all.
    Dblk { block_offset: u64 },
    /// One page of a paged data block: its entries and a checksum
    /// (`H5EA__cache_dblk_page_serialize`).
    Page,
}

/// An extensible-array data block or page, byte for byte.
struct EaImage {
    addr: u64,
    /// Where entry 0 starts: past an unpaged block's header, at 0 in a page.
    entries_at: usize,
    /// The whole block, its checksum last; the checksum is stale while
    /// `dirty` is set.
    bytes: Vec<u8>,
    /// The bytes of `bytes` set since the file last got them.
    dirty: Option<std::ops::Range<usize>>,
}

impl EaImage {
    fn entry(&self, k: &EaCodec, i: usize, sizeof_addr: u8) -> FilteredChunkEntry {
        let size = k.raw_elmt_size(sizeof_addr);
        let at = self.entries_at + i * size;
        k.decode_entry(&self.bytes[at..at + size], sizeof_addr)
    }

    fn set_entry(&mut self, k: &EaCodec, i: usize, e: &FilteredChunkEntry, sizeof_addr: u8) {
        let raw = k.encode_entry(e, sizeof_addr);
        let at = self.entries_at + i * raw.len();
        let end = at + raw.len();
        self.bytes[at..end].copy_from_slice(&raw);
        self.dirty = Some(match self.dirty.take() {
            Some(d) => d.start.min(at)..d.end.max(end),
            None => at..end,
        });
    }
}

/// The extensible-array super block and data block or page this dataset's
/// index last went through, held the way libhdf5's metadata cache holds
/// them. An append sets its entry here and writes nothing; the entries
/// reach the file with the index block, at flush, so neither a read-back
/// nor a whole-block checksum is paid per chunk.
///
/// INVARIANT: a held block is what the file holds at its address, except
/// for the held data block's `dirty` bytes and a held super block that is
/// `dirty`. A block [`Hdf5Writer::ea_slot`] creates is held wholly dirty, so
/// its first write already carries the entry it was created for. Data
/// blocks and pages are written only by [`Hdf5Writer::write_ea_entries`]
/// and [`Hdf5Writer::flush_ea_block`], super blocks only by
/// [`Hdf5Writer::flush_ea`], after the held data block: a child reaches the
/// file before the parent that leads a reader to it. `flush_ea` runs before
/// [`Hdf5Writer::flush_dataset_synced`] writes the index block and before
/// another super block replaces the held one; `flush_ea_block` before
/// another block replaces the held one. Nothing frees these blocks while
/// their dataset's [`ChunkedDatasetInfo`] lives.
#[derive(Default)]
struct EaCache {
    sblk: Option<HeldSblk>,
    block: Option<EaImage>,
}

/// An extensible-array super block as [`EaCache`] holds it.
struct HeldSblk {
    addr: u64,
    sb: ExtensibleArraySuperBlock,
    /// Changed since the file last got it, or never written.
    dirty: bool,
}

/// What reading and writing one dataset's extensible-array blocks needs.
struct EaCodec {
    geo: EaGeometry,
    filtered: bool,
    max_nelmts_bits: u8,
    chunk_size_len: u8,
    header_addr: u64,
    /// An unfiltered chunk's stored size, which its entry does not record.
    chunk_bytes: u64,
}

impl EaCodec {
    fn new(c: &ChunkedDatasetInfo, element_size: u64) -> IoResult<Self> {
        let p = &c.earray_params;
        Ok(Self {
            geo: EaGeometry::new(
                p.idx_blk_elmts,
                p.data_blk_min_elmts,
                p.sup_blk_min_data_ptrs,
                p.max_nelmts_bits,
                p.max_dblk_page_nelmts_bits,
            )?,
            filtered: c.filt_iblk.is_some(),
            max_nelmts_bits: p.max_nelmts_bits,
            chunk_size_len: c.chunk_size_len,
            header_addr: c.ea_header_addr,
            chunk_bytes: c.chunk_dims.iter().product::<u64>() * element_size,
        })
    }

    fn class_id(&self) -> u8 {
        if self.filtered {
            EA_CLS_FILT_CHUNK
        } else {
            EA_CLS_CHUNK
        }
    }

    fn raw_elmt_size(&self, sizeof_addr: u8) -> usize {
        if self.filtered {
            FilteredChunkEntry::raw_size(sizeof_addr, self.chunk_size_len) as usize
        } else {
            sizeof_addr as usize
        }
    }

    /// The entry an unfiltered data block or page stores as `addr` alone.
    fn unfiltered_entry(&self, addr: u64) -> FilteredChunkEntry {
        FilteredChunkEntry {
            addr,
            nbytes: self.chunk_bytes,
            filter_mask: 0,
        }
    }

    /// The entry `raw` holds, as a data block or page stores it.
    fn decode_entry(&self, raw: &[u8], sizeof_addr: u8) -> FilteredChunkEntry {
        if self.filtered {
            FilteredChunkEntry::decode(raw, sizeof_addr as usize, self.chunk_size_len as usize)
        } else {
            self.unfiltered_entry(crate::format::bytes::read_le_addr(
                raw,
                sizeof_addr as usize,
            ))
        }
    }

    /// `e` as a data block or page stores it.
    fn encode_entry(&self, e: &FilteredChunkEntry, sizeof_addr: u8) -> Vec<u8> {
        if self.filtered {
            e.encode(sizeof_addr as usize, self.chunk_size_len as usize)
        } else {
            e.addr.to_le_bytes()[..sizeof_addr as usize].to_vec()
        }
    }

    /// Where entry 0 of a `nelmts`-entry `block` starts, and the block's
    /// whole length, checksum included.
    fn extent(&self, block: EaEntryBlock, nelmts: usize, sizeof_addr: u8) -> (usize, usize) {
        let entries = nelmts * self.raw_elmt_size(sizeof_addr);
        match block {
            // The prefix size counts a checksum, which an unpaged block
            // keeps after its entries.
            EaEntryBlock::Dblk { .. } => {
                let header = self.geo.dblk_prefix_size(sizeof_addr, self.max_nelmts_bits) - 4;
                (header, header + entries + 4)
            }
            EaEntryBlock::Page => (0, entries + 4),
        }
    }
}

/// Which attribute list an attribute operation targets: the root group's,
/// a group's (by full path), or a dataset's (by writer index).
#[derive(Clone, Copy)]
pub enum AttrTarget<'a> {
    /// The root group's (file-level) attributes.
    Root,
    /// A group's attributes, by full path.
    Group(&'a str),
    /// A dataset's attributes, by writer index.
    Dataset(usize),
}

#[derive(Clone, Copy)]
pub(crate) enum LiveObject<'a> {
    /// Nothing: an attribute value needs only the heap and reference targets.
    File,
    /// A group by tree path; `/` is the root group.
    Group(&'a str),
    NamedDatatype(&'a str),
}

/// One chunk's bytes on the way to the file, and who filtered them.
///
/// This is what separates a normal chunk write from a direct one; everything
/// else about placing a chunk is identical, so the two share a single dispatch.
#[derive(Clone, Copy)]
pub(crate) enum ChunkBytes<'a> {
    /// The chunk's raw bytes; the dataset's filter pipeline runs before they
    /// are stored.
    Unfiltered(&'a [u8]),
    /// Bytes already in their stored form, with `filter_mask` naming the
    /// filters that were skipped.
    Prefiltered { data: &'a [u8], filter_mask: u32 },
}

/// Which chunk index a dataset uses.
///
/// The five above the line are what `H5D__layout_set_latest_indexing`
/// (H5Dlayout.c) picks between once the file format allows a version-4 data
/// layout message, in this precedence: a v2 B-tree for two or more unlimited
/// dimensions, an extensible array for exactly one, and — for a fixed shape —
/// the single-chunk index whenever exactly one chunk covers the whole
/// dataspace (`dims == max_dims == chunk_dims`, checked before either
/// alternative below and taken regardless of filter or allocation-time), else
/// the implicit index when nothing has to be recorded per chunk (no filter,
/// early allocation), else a fixed array. [`BtreeV1`](Self::BtreeV1) is not
/// one of them: it belongs to the version-3 layout message, and a file whose
/// superblock is older than version 2 can carry no other.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ChunkIndexKind {
    ExtensibleArray,
    FixedArray,
    BtreeV2,
    Implicit,
    SingleChunk,
    BtreeV1,
}

/// A chunked dataset's grid geometry, snapshotted out of its slot.
///
/// The single owner of chunk-grid arithmetic: how many chunks span each
/// dimension, where a coordinate sits in the row-major order the array
/// indices record, and how many bytes one chunk holds.
struct ChunkGeometry {
    kind: ChunkIndexKind,
    dims: Vec<u64>,
    max_dims: Option<Vec<u64>>,
    chunk_dims: Vec<u64>,
    element_size: u64,
}

impl ChunkGeometry {
    /// Unfiltered byte size of one whole chunk.
    fn chunk_bytes(&self) -> u64 {
        self.chunk_dims.iter().product::<u64>() * self.element_size
    }

    /// Row-major position of `coords` in the chunk grid — the linear index an
    /// extensible or fixed array records the chunk under, computed against
    /// the maximum-extent grid by [`crate::io::chunk_grid::linear_index`].
    fn linear_index(&self, coords: &[u64]) -> IoResult<u64> {
        crate::io::chunk_grid::linear_index(
            &self.dims,
            self.max_dims.as_deref(),
            &self.chunk_dims,
            coords,
        )
    }
}

/// Where an attribute arriving at [`Hdf5Writer::insert_attribute`] came from.
///
/// The variable-length setters have to evict before they allocate — the
/// free-before-alloc order — so by the time the replacement is inserted the
/// list no longer holds the entry it replaces, and the ordinary "already
/// present, so keep its index" test cannot see it. `H5A__attr_write` does not
/// create the attribute again, so the index travels with the eviction rather
/// than being stamped afresh; without it a rewritten attribute takes the set's
/// running maximum and moves to the end of the creation order.
#[derive(Debug, Clone, Copy)]
enum AttrOrigin {
    /// A new attribute, which takes the set's next creation index.
    Created,
    /// A value written over an attribute this writer has just evicted, which
    /// keeps that attribute's creation index — `None` when the object tracks
    /// no order, and so records none. An eviction that found nothing to remove
    /// answers `Created`: what follows it is a create like any other.
    Rewritten(Option<u16>),
}
use AttrOrigin::{Created, Rewritten};

/// Take an object's attributes into the append session, or refuse the reopen.
///
/// Append mode rebuilds every object header it touches out of the attributes
/// read from it, so what this returns is what the object will still have when
/// the session finalizes. An attribute set that could not be read whole —
/// `ObjectAttributes::into_complete` refuses it — would come back as the part
/// that did read, silently deleting the rest.
///
/// Left to surface at `finalize`, that failure would land after this session's
/// chunk data and indices had already been written past the allocation point
/// the superblock still records, leaving a file libhdf5 reads as truncated.
/// Refusing the open leaves it untouched.
///
/// Size is no longer a reason to refuse: an attribute too large for a header
/// message goes back out through dense storage, the form libhdf5 read it from.
///
/// The set comes back in creation-index order, which is the order the registry
/// holds attributes in for an object made in this session too. A dense set is
/// read through the name index, so the order it arrives in is the order a hash
/// walk took; sorting here is what makes "the list is in creation order" true
/// of a reopened object as well, without any later stage having to know which
/// storage form the attributes came out of. Attributes of an untracked object
/// carry no index and keep the order they were read in.
fn take_reopened_attributes(
    attrs: crate::io::reader::ObjectAttributes,
    owner: &str,
) -> IoResult<Vec<AttributeEntry>> {
    let mut attrs = attrs.into_complete(owner)?;
    attrs.sort_by_key(|a| a.creation_index());
    Ok(attrs)
}

/// The creation-order policy an on-disk object header declares — the single
/// owner of the recovery rule, used for the root group, every reopened group
/// and (through its attribute half) every reopened dataset.
///
/// The two halves come from two different places, and reading one for both is
/// how a file that sets only one of them came back with both or neither:
///
///   * links — the `Link Info` message's flag bits, which is what
///     `H5Pget_link_creation_order` reads (`H5G__get_create_plist`). A group
///     with no such message (or one this crate cannot decode) tracks nothing;
///     so does every dataset, which has no links to order.
///   * attributes — the object header's own flag bits, which is what
///     `H5Pget_attr_creation_order` reads (`H5Pocpl.c`). The `Attribute Info`
///     message carries the same two bits, but the header is the authority
///     libhdf5 consults, and it is present even when the object has no
///     attributes yet.
fn recover_track_order(
    header: &crate::format::object_header::ObjectHeader,
    ctx: &FormatContext,
) -> TrackOrder {
    let links = header
        .messages
        .iter()
        .find(|m| m.msg_type == crate::format::messages::MSG_LINK_INFO)
        .and_then(|m| LinkInfoMessage::decode(&m.data, ctx).ok())
        .map(|(info, _)| info.creation_order())
        .unwrap_or_default();
    TrackOrder {
        links,
        attrs: header.attribute_creation_order(),
    }
}

/// `H5O_touch_oh` (H5Oint.c:1273): put an object's tracked times where its
/// header version keeps them.
///
/// INVARIANT: every object header this writer builds passes its times through
/// here. The version decides the storage and nothing else does — a caller that
/// set `ObjectHeader::times` itself would hand a version-1 encode a prefix
/// field that version has no room for, and one that added the message itself
/// would put a second copy in a version-2 header.
///
/// `force` is upstream's own parameter, and it is what splits datasets from
/// everything else: it creates the version-1 `H5O_MTIME_NEW` message when the
/// header has none, and only `H5D__update_oh_info` passes it true
/// (H5Dint.c:1022-1026). Every other caller passes false and so creates no
/// message at all, which is why a version-1 group or committed datatype
/// records no time even when it is tracking them. A version-2 header keeps all
/// four times in its prefix whatever `force` says.
fn touch_oh(
    header: &mut ObjectHeader,
    format: ObjectFormat,
    times: Option<ObjectTimes>,
    force: bool,
) {
    let Some(times) = touched_times(times) else {
        return;
    };
    match format {
        ObjectFormat::Modern => header.times = Some(times),
        ObjectFormat::Legacy if force => header.add_message(
            crate::format::messages::MSG_MOD_TIME,
            0x00,
            ModificationTime(times.change).encode(),
        ),
        ObjectFormat::Legacy => {}
    }
}

/// The times a header being (re)written carries, given what the object had.
///
/// Every object header this writer emits is one it is writing *now*, which is
/// what `H5O_touch_oh` is called for: an object that stores times gets its
/// access and change time moved to now, and one that does not store them stays
/// that way — the flag belongs to the object's creation property list, and a
/// rewrite is not a creation.
fn touched_times(times: Option<ObjectTimes>) -> Option<ObjectTimes> {
    times.map(|t| t.touched(now_seconds()))
}

/// Seconds since the epoch, as an object header stores them (`H5_now`).
///
/// Saturates rather than wrapping: the field is a 32-bit count, and a clock
/// past 2106 is better reported as the largest time the format can express
/// than as a time in 1970. A clock before the epoch yields 0, which is what
/// libhdf5 writes for "no time recorded".
fn now_seconds() -> u32 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u32::try_from(d.as_secs()).unwrap_or(u32::MAX))
}

/// The dense storage an on-disk object header names: the fractal heap and the
/// indices its `Attribute Info` and `Link Info` messages point at.
///
/// A rewrite of that header lays fresh storage out and stops naming this, so
/// what this returns is exactly what the rewrite supersedes and must free.
/// Compact storage names no heap and yields `None` — there is nothing to free
/// and nothing that could be freed twice.
fn superseded_dense(
    header: &crate::format::object_header::ObjectHeader,
    ctx: &FormatContext,
) -> (Option<AttributeInfoMessage>, Option<LinkInfoMessage>) {
    let decode = |msg_type: u8| {
        header
            .messages
            .iter()
            .find(|m| m.msg_type == msg_type)
            .map(|m| m.data.as_slice())
    };
    let attrs = decode(crate::format::messages::MSG_ATTR_INFO)
        .and_then(|d| AttributeInfoMessage::decode(d, ctx).ok())
        .map(|(info, _)| info)
        .filter(|info| info.is_dense());
    let links = decode(crate::format::messages::MSG_LINK_INFO)
        .and_then(|d| LinkInfoMessage::decode(d, ctx).ok())
        .map(|(info, _)| info)
        .filter(|info| info.is_dense());
    (attrs, links)
}

/// One collection block with free space that a later vlen insert may
/// fill — an entry in the writer's CWFS list (libhdf5 `f->shared->cwfs`).
struct CwfsEntry {
    /// Block address of the collection.
    addr: u64,
    /// Declared block size; never changes after allocation.
    size: usize,
    /// Bytes its free-space marker owns, per
    /// [`GlobalHeapCollection::free_space_at`](crate::format::global_heap::GlobalHeapCollection::free_space_at).
    free: usize,
}

/// Maximum CWFS entries tracked — libhdf5's `H5HG_NCWFS` (H5HGpkg.h).
const H5HG_NCWFS: usize = 16;

/// Record a collection with `free` bytes in the CWFS list: update its
/// entry if present, append while the list is short, and otherwise
/// replace the entry with the least free space when this one has more —
/// the retention rule of libhdf5's `H5HG_insert`.
fn cwfs_note(cwfs: &mut Vec<CwfsEntry>, addr: u64, size: usize, free: usize) {
    if let Some(p) = cwfs.iter().position(|e| e.addr == addr) {
        cwfs[p].free = free;
        return;
    }
    if cwfs.len() < H5HG_NCWFS {
        cwfs.insert(0, CwfsEntry { addr, size, free });
        return;
    }
    if let Some(p) = (0..cwfs.len()).min_by_key(|&p| cwfs[p].free) {
        if free > cwfs[p].free {
            cwfs[p] = CwfsEntry { addr, size, free };
        }
    }
}

/// The uniform rejection for `delete_dataset` / `delete_group` while SWMR
/// streaming is active: deleting frees the object's blocks, and a live
/// reader may hold any of their addresses.
fn swmr_delete_error(name: &str) -> crate::io::IoError {
    crate::io::IoError::InvalidState(format!(
        "cannot delete '{name}' during SWMR streaming: a reader may hold the \
         object's header and storage addresses (libhdf5 forbids link deletion \
         during SWMR writes too)"
    ))
}

/// Whether the chunk at grid `coords` lies entirely at or beyond `extent` in
/// some dimension — no element of it would survive a shrink to that extent.
fn chunk_outside_extent(coords: &[u64], chunk_dims: &[u64], extent: &[u64]) -> bool {
    coords
        .iter()
        .zip(chunk_dims)
        .zip(extent)
        .any(|((&c, &cd), &e)| c.saturating_mul(cd) >= e)
}

/// Whether the chunk at grid `coords` keeps elements under `extent` but
/// extends past it in some dimension — a shrink must refill its
/// out-of-extent region with the fill value.
fn chunk_straddles_extent(coords: &[u64], chunk_dims: &[u64], extent: &[u64]) -> bool {
    !chunk_outside_extent(coords, chunk_dims, extent)
        && coords
            .iter()
            .zip(chunk_dims)
            .zip(extent)
            .any(|((&c, &cd), &e)| (c + 1).saturating_mul(cd) > e)
}

/// Overwrite, in `data` (one whole chunk, unfiltered, row-major), every
/// element at or beyond `extent` with the matching bytes of `fill` — a
/// same-sized buffer tiled with the fill value. The caller guarantees the
/// chunk at `coords` straddles `extent`, so every dimension keeps at least
/// one element. Returns the replaced bytes, so a vlen dataset's dead
/// heap references can be released rather than stranded.
fn refill_chunk_beyond_extent(
    data: &mut [u8],
    fill: &[u8],
    coords: &[u64],
    chunk_dims: &[u64],
    extent: &[u64],
    element_size: usize,
) -> Vec<u8> {
    let ndims = chunk_dims.len();
    let keep: Vec<usize> = (0..ndims)
        .map(|d| {
            let origin = coords[d] * chunk_dims[d];
            chunk_dims[d].min(extent[d].saturating_sub(origin)) as usize
        })
        .collect();
    // Row-major walk: for every row (all dimensions but the last),
    // overwrite the whole row when its prefix is outside the keep box,
    // else only the row's out-of-extent tail.
    let row_elems = chunk_dims[ndims - 1] as usize;
    let keep_last = keep[ndims - 1];
    let nrows: u64 = chunk_dims[..ndims - 1].iter().product();
    let mut replaced = Vec::new();
    for r in 0..nrows {
        let mut rem = r;
        let mut in_keep = true;
        for d in (0..ndims - 1).rev() {
            let c = rem % chunk_dims[d];
            rem /= chunk_dims[d];
            if c as usize >= keep[d] {
                in_keep = false;
            }
        }
        let start = if in_keep { keep_last } else { 0 };
        if start == row_elems {
            continue;
        }
        let a = (r as usize * row_elems + start) * element_size;
        let b = (r as usize + 1) * row_elems * element_size;
        replaced.extend_from_slice(&data[a..b]);
        data[a..b].copy_from_slice(&fill[a..b]);
    }
    replaced
}

/// Validate caller-supplied chunk geometry at dataset definition, the rule
/// libhdf5 applies in `H5Pset_chunk` (H5Pdcpl.c) and `H5D__chunk_construct`
/// (H5Dchunk.c): the chunk rank must be positive and match the dataspace
/// rank, no chunk dimension may be zero, and a chunk dimension may not
/// exceed a fixed maximum dimension — except in a dimension whose current
/// size is zero, which libhdf5 exempts.
fn validate_chunk_geometry(dims: &[u64], max_dims: &[u64], chunk_dims: &[u64]) -> IoResult<()> {
    if chunk_dims.is_empty() {
        return Err(crate::io::IoError::InvalidState(
            "chunk dimensionality must be positive".into(),
        ));
    }
    let ndims = dims.len();
    if chunk_dims.len() != ndims {
        return Err(crate::io::IoError::InvalidState(format!(
            "chunk shape has {} dimensions but the dataspace has {}",
            chunk_dims.len(),
            ndims
        )));
    }
    if max_dims.len() != ndims {
        return Err(crate::io::IoError::InvalidState(format!(
            "maximum shape has {} dimensions but the dataspace has {}",
            max_dims.len(),
            ndims
        )));
    }
    for d in 0..ndims {
        if chunk_dims[d] == 0 {
            return Err(crate::io::IoError::InvalidState(format!(
                "chunk dimension {d} is zero"
            )));
        }
        if dims[d] != 0 && max_dims[d] != u64::MAX && max_dims[d] < chunk_dims[d] {
            return Err(crate::io::IoError::InvalidState(format!(
                "chunk dimension {} is {} but the maximum dimension size is {}",
                d, chunk_dims[d], max_dims[d]
            )));
        }
    }
    Ok(())
}

/// An extensible-array index requires at most one unlimited dimension —
/// `H5D__chunk_construct` (H5Dchunk.c) only selects this index for exactly
/// one — at any position: `chunk_grid::linear_index` seeds the unlimited
/// dimension into the slot no down-chunks multiplier touches, the same
/// address libhdf5 reaches by swizzling it to the slowest position
/// (`H5VM_swizzle_coords`, H5Dearray.c). Two or more unlimited dimensions
/// have no finite grid at all; that shape needs a v2 B-tree index instead.
fn ensure_at_most_one_unlimited(max_dims: &[u64]) -> IoResult<()> {
    let unlimited: Vec<usize> = max_dims
        .iter()
        .enumerate()
        .filter(|&(_, &m)| m == u64::MAX)
        .map(|(d, _)| d)
        .collect();
    if unlimited.len() > 1 {
        return Err(crate::io::IoError::InvalidState(format!(
            "an extensible-array index supports at most one unlimited dimension, \
             but dimensions {unlimited:?} are all unlimited; a v2 B-tree index \
             handles two or more"
        )));
    }
    Ok(())
}

/// Reject strings the dataset's declared character set cannot label.
///
/// A Rust `&str` is always UTF-8, so only an ASCII declaration (charset 0)
/// can be violated. libhdf5 stores the bytes unvalidated — its vlen write
/// path has no cset check anywhere — which mislabels them for every reader
/// that trusts the declaration (h5py raises on the same mismatch).
fn ensure_vlen_charset(charset: u8, strings: &[&str]) -> IoResult<()> {
    if charset == 0 {
        if let Some((i, s)) = strings.iter().enumerate().find(|(_, s)| !s.is_ascii()) {
            return Err(crate::io::IoError::InvalidState(format!(
                "string {i} ({s:?}) is not ASCII, but the dataset's character set is"
            )));
        }
    }
    Ok(())
}

/// Runtime metadata for a fixed-array-indexed chunked dataset.
pub struct FixedArrayDatasetInfo {
    /// Chunk dimension sizes.
    pub chunk_dims: Vec<u64>,
    /// File offset of the FA header.
    pub fa_header_addr: u64,
    /// File offset of the FA data block.
    pub fa_dblk_addr: u64,
    /// In-memory copy of the FA header.
    pub fa_header: FixedArrayHeader,
    /// In-memory copy of the FA data block.
    pub fa_dblk: FixedArrayDataBlock,
    /// Number of chunks written so far.
    pub chunks_written: u64,
    /// Set by every index change; cleared only by [`Hdf5Writer::flush_dataset_synced`].
    pub unflushed: bool,
}

/// Runtime metadata for an implicitly indexed chunked dataset — the index
/// that is no structure at all (`H5Dnone.c`).
///
/// Every chunk of the maximum-extent grid is allocated at create in one
/// contiguous run, in the row-major order [`crate::io::chunk_grid`] defines,
/// so a chunk's address is `data_addr + linear_index * chunk_bytes` and
/// nothing has to be recorded when one is written. libhdf5 picks this index
/// only when that arithmetic is total: no filter (every chunk is exactly
/// `chunk_bytes` long), no unlimited dimension (the run has a finite length),
/// and early allocation (the run exists before any write).
pub struct ImplicitDatasetInfo {
    /// Chunk dimension sizes.
    pub chunk_dims: Vec<u64>,
    /// File offset of the first chunk — the layout message's index address.
    pub data_addr: u64,
    /// Byte length of the whole chunk run: `nchunks * chunk_bytes`.
    pub data_size: u64,
}

/// Runtime metadata for a single-chunk indexed dataset (`H5Dsingle.c`): a
/// fixed dataspace exactly one chunk wide in every dimension
/// (`dims == max_dims == chunk_dims`), so there is exactly one chunk and its
/// address — and, when filtered, its stored size and filter mask — are held
/// directly in the layout message rather than in any index structure.
///
/// libhdf5 selects this index ahead of the implicit and fixed-array indexes
/// whenever the shape qualifies, whether or not the dataset is filtered or
/// early-allocated (`H5D__layout_set_latest_indexing`, H5Dlayout.c).
pub struct SingleChunkDatasetInfo {
    /// Chunk dimension sizes (equal to the dataspace's `dims`).
    pub chunk_dims: Vec<u64>,
    /// File offset of the chunk, [`UNDEF_ADDR`] until the chunk is written
    /// (or immediately, for an unfiltered dataset created with early
    /// allocation).
    pub data_addr: u64,
    /// The chunk's full unfiltered byte length — `chunk_dims.product() *
    /// element_size`, fixed for the dataset's lifetime.
    pub data_size: u64,
    /// Stored (on-disk) byte length: equal to `data_size` when the dataset
    /// carries no filter pipeline; the filtered length once the chunk has
    /// been written, 0 before then.
    pub nbytes: u64,
    /// Filter mask recorded for the stored chunk (bit *i* set means filter
    /// *i* was skipped); meaningful only when the dataset is filtered.
    pub filter_mask: u32,
    /// Chunks written this session (0 or 1) — `storage_dirty`'s signal that
    /// the layout message's address/size/mask fields must be re-flushed.
    pub chunks_written: u64,
    /// Whether this dataset was created with early allocation
    /// (`H5D_ALLOC_TIME_EARLY`) — distinct from `data_addr` being defined,
    /// which also becomes true the moment an incrementally allocated
    /// dataset's one chunk is written; `build_dataset_header` needs this to
    /// tell the two apart when it reports the fill-value message's
    /// allocation time. Only ever set for an unfiltered dataset: a filtered
    /// chunk's stored length is not known until it is compressed, so there
    /// is nothing to allocate ahead of that write regardless of alloc time
    /// (the same gap `create_fixed_array_dataset_with_pipeline` has).
    pub early_alloc: bool,
}

/// One chunk as the version-1 B-tree records it — the key libhdf5 stores
/// (`H5D_btree_key_t`) plus the address it keys.
pub struct BtreeV1ChunkRecord {
    /// Grid position of the chunk. The key's element offsets are derived from
    /// it at encode time (`scaled * chunk_dim`), so this is the one place the
    /// position is stored and the sort order is over these coordinates.
    pub scaled: Vec<u64>,
    /// File offset of the chunk's bytes.
    pub address: u64,
    /// Stored byte length — the filtered length when the dataset is filtered,
    /// the full chunk otherwise. `u32` because the key's field is.
    pub nbytes: u32,
    /// Filter mask: bit `i` set means filter `i` was skipped for this chunk.
    pub filter_mask: u32,
}

/// Runtime metadata for a chunked dataset indexed by a version-1 B-tree —
/// the classic-format chunk index (`H5Dbtree.c`), and the only one a
/// version-0/1 superblock file can carry.
pub struct BtreeV1DatasetInfo {
    /// Chunk dimension sizes.
    pub chunk_dims: Vec<u64>,
    /// Maximum dimensions (u64::MAX = unlimited).
    pub max_dims: Vec<u64>,
    /// The file's v1-B-tree "K" ranks. Every node's width is derived from
    /// them, and they are recorded only in the superblock this file was
    /// opened with — so they are carried rather than re-derived.
    pub config: BTreeV1Config,
    /// The chunks, in key order (`scaled` ascending, lexicographically).
    pub records: Vec<BtreeV1ChunkRecord>,
    /// Pool of node-size blocks holding the tree's nodes: a flush
    /// re-serializes the whole bulk-loaded tree over them and allocates only
    /// the shortfall, so no flush can orphan a block it replaced.
    pub node_addrs: Vec<u64>,
    /// Address of the tree's root node — what the version-3 data layout
    /// message carries. `UNDEF_ADDR` until a flush puts a node in the file,
    /// which is the state libhdf5 leaves a chunked dataset in until its first
    /// chunk is written.
    pub root_addr: u64,
    /// Number of chunks written so far.
    pub chunks_written: u64,
    /// Set by every index change; cleared only by [`Hdf5Writer::flush_dataset_synced`].
    pub unflushed: bool,
}

impl BtreeV1DatasetInfo {
    /// The chunk shape a key's offsets are scaled by: the chunk dimensions
    /// with the element size appended, which is also what the layout message
    /// stores.
    fn key_dims(&self, element_size: u64) -> Vec<u64> {
        let mut dims = self.chunk_dims.clone();
        dims.push(element_size);
        dims
    }

    /// Bulk-load the tree this index's records describe.
    fn build_tree(&self, element_size: u64, sizeof_addr: usize) -> ChunkBTreeV1Tree {
        let dims = self.key_dims(element_size);
        let entries: Vec<(ChunkKey, u64)> = self
            .records
            .iter()
            .map(|r| {
                (
                    ChunkKey::for_chunk(&r.scaled, &dims, r.nbytes, r.filter_mask),
                    r.address,
                )
            })
            .collect();
        // The right boundary closes the tree past its greatest key, which is
        // the last record's — the records are kept in key order.
        let last = self
            .records
            .last()
            .map_or_else(|| vec![0; self.chunk_dims.len()], |r| r.scaled.clone());
        ChunkBTreeV1Tree::build(
            &entries,
            ChunkKey::right_bound(&last, &dims),
            &self.config,
            sizeof_addr,
        )
    }

    /// Where `scaled` sits in [`records`](Self::records): `Ok` at its record,
    /// `Err` at the position one would be inserted at.
    fn position(&self, scaled: &[u64]) -> Result<usize, usize> {
        self.records
            .binary_search_by(|r| r.scaled.as_slice().cmp(scaled))
    }
}

/// Runtime metadata for a B-tree v2 indexed chunked dataset.
pub struct Bt2DatasetInfo {
    /// Chunk dimension sizes.
    pub chunk_dims: Vec<u64>,
    /// File offset of the BT2 header.
    pub bt2_header_addr: u64,
    /// The node blocks the header on file reaches, with the image each holds,
    /// in [`Bt2Tree::nodes`] order (the index's
    /// [`node_size`](Bt2ChunkIndex::node_size) bytes each).
    ///
    /// The single owner of the tree's node blocks. These are never rewritten:
    /// a flush lays the new tree out over them with [`Bt2Tree::place`], which
    /// keeps the blocks whose image is unchanged and puts every other node in
    /// a fresh one, writes the header, and only then replaces this list and
    /// releases the blocks the new tree no longer reaches.
    pub nodes: Vec<crate::format::chunk_index::btree_v2::Bt2NodeBlock>,
    /// In-memory chunk index.
    pub index: Bt2ChunkIndex,
    /// Number of chunks written so far.
    pub chunks_written: u64,
    /// Set by every index change; cleared only by [`Hdf5Writer::flush_dataset_synced`].
    pub unflushed: bool,
}

/// Metadata for a group being written.
pub struct GroupInfo {
    /// Full path of this group (e.g. "/detector" or "/detector/raw").
    pub name: String,
    /// Index of the parent group in the groups vec, or None for root-level groups.
    pub parent: Option<usize>,
    /// Indices of child datasets (into `datasets` vec).
    pub child_datasets: Vec<usize>,
    /// Indices of child groups (into `groups` vec).
    pub child_groups: Vec<usize>,
    /// File offset of this group's object header (set during finalize).
    pub obj_header_addr: u64,
    /// File offset of the on-disk header a reopen found for this group, so
    /// finalize can free the block it supersedes.
    pub obj_header_written_addr: Option<u64>,
    /// Encoded size of that on-disk header (first block).
    /// Every block the object's on-disk header occupies, chunk 0 first, or
    /// empty when it has none yet. A rewrite keeps chunk 0's block — its
    /// address is what every reference to the object holds — and frees the
    /// rest, so a continuation block left behind is space no free-space
    /// manager records.
    pub obj_header_blocks: crate::io::object_header_io::HeaderBlocks,
    /// Soft-deleted: excluded from finalize output.
    pub deleted: bool,
    /// Attributes attached to this group (e.g. NeXus `NX_class`).
    pub attributes: Vec<AttributeEntry>,
    /// When the link naming this group was created, on the writer's single
    /// monotonic sequence. Groups, datasets and hard links share it, so a
    /// parent can order its links the way they were actually made.
    pub creation_seq: u64,
    /// How this group records creation order for its links and, separately,
    /// for its attributes. Creation-order tracking is a property of the
    /// object's creation property list in libhdf5, so it is captured here
    /// when the group is created rather than read from the writer at
    /// finalize: a later change of policy must not rewrite an object already
    /// made.
    pub track_order: TrackOrder,
    /// The times this group tracks, on the same terms as
    /// [`DatasetInfo::times`]. A version-1 group header records none of them:
    /// nothing calls `H5O_touch_oh` with `force` for a group, so the message a
    /// version-1 dataset gets is never created for one.
    pub times: Option<ObjectTimes>,
}

/// One object's creation-order policy, with the two subsystems libhdf5 keeps
/// apart kept apart here too.
///
/// `H5Pset_link_creation_order` and `H5Pset_attr_creation_order` are separate
/// calls reading back out of separate places on disk — the Link Info message
/// and the object header's own flag bits — and a file may set either alone.
/// Carrying them as one flag made a reopen give a one-of-two file both or
/// neither.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrackOrder {
    /// Creation order of the links this group holds. Meaningless for a
    /// dataset, which is why `DatasetInfo` keeps only the attribute half.
    pub links: CreationOrder,
    /// Creation order of the attributes attached to this object.
    pub attrs: CreationOrder,
}

impl TrackOrder {
    /// The policy the crate's single `track_order` knob selects: both
    /// subsystems tracked *and* indexed, or neither — the pair h5py's
    /// `File(track_order=True)` writes.
    pub fn uniform(track: bool) -> Self {
        let order = if track {
            CreationOrder::Indexed
        } else {
            CreationOrder::Untracked
        };
        Self {
            links: order,
            attrs: order,
        }
    }
}

/// The object a [`HardLink`] resolves to.
#[derive(Clone, Copy)]
pub enum HardLinkTarget {
    /// Index into the writer's `datasets` vec.
    Dataset(usize),
    /// Index into the writer's `groups` vec.
    Group(usize),
}

/// A user-created hard link: an additional name, in some group, for an
/// object that already exists under its own name.
///
/// The HDF5 file format makes every group entry a `name -> object header
/// address` mapping, so a hard link is just a second such entry pointing at
/// an already-written object. No data is copied.
#[derive(Clone)]
pub struct HardLink {
    /// Parent group index (`None` = the root group).
    pub parent: Option<usize>,
    /// Leaf name of the link within the parent group.
    pub name: String,
    /// Object this link resolves to.
    pub target: HardLinkTarget,
    /// When this link was created; see [`GroupInfo::creation_seq`].
    pub creation_seq: u64,
}

/// A user-created symbolic link: a name in a group whose value is a path
/// rather than an object header address.
///
/// A soft link holds a path within this file; an external link holds a file
/// name and a path within that file. Neither names an object this writer
/// owns, so — unlike [`HardLink`] — nothing about it is resolved: the link is
/// stored as written and answered at traversal time, exactly as `H5Lcreate_soft`
/// and `H5Lcreate_external` store theirs.
#[derive(Clone)]
pub struct SymbolicLink {
    /// Parent group index (`None` = the root group).
    pub parent: Option<usize>,
    /// Leaf name of the link within the parent group.
    pub name: String,
    /// The path (and, for an external link, the file) this link names.
    pub target: LinkTarget,
    /// When this link was created; see [`GroupInfo::creation_seq`].
    pub creation_seq: u64,
}

/// A committed (named) datatype: an object header holding one datatype
/// message and nothing else, reached by a link like any other object.
///
/// `H5Tcommit2` makes the type an object in its own right so several datasets
/// can declare they share it; each of those datasets then stores a pointer to
/// this object header in place of its own datatype message. The object's
/// reference count is therefore the links naming it *plus* the datasets
/// sharing it — `H5O__shared_link_adj` counts a share as a link — and an
/// object no link and no dataset reaches is not written at all.
#[derive(Clone)]
pub struct CommittedDatatype {
    /// Full path with no leading `/`, the form dataset names take.
    pub name: String,
    /// Parent group index (`None` = the root group).
    pub parent: Option<usize>,
    /// The committed type.
    pub datatype: DatatypeMessage,
    /// When the link naming it was created; see [`GroupInfo::creation_seq`].
    pub creation_seq: u64,
    /// The times it tracks, on the same terms as [`DatasetInfo::times`]. A
    /// version-1 committed datatype header records none of them, for the same
    /// reason a version-1 group's does not.
    pub times: Option<ObjectTimes>,
    /// File offset of its object header (set during finalize).
    pub obj_header_addr: u64,
}

/// Where the object header a dataset's shared datatype pointer must name
/// comes from.
///
/// A dataset built on a committed type stores no datatype message: it stores
/// the address of the type's object header. Only the address matters at
/// encode time, but it is knowable at two different moments — a type this
/// session commits has no address until finalize lays the file out, while one
/// a reopen found is already at an address this session will not move. Naming
/// both here keeps [`build_dataset_header`](Hdf5Writer::build_dataset_header)
/// the one place that turns a share into a pointer, whichever way the share
/// arrived.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommittedTypeRef {
    /// A type committed in this session, by its index in
    /// [`committed_datatypes`](Hdf5Writer::committed_datatypes); its address
    /// is read from that registry once finalize has stamped one.
    Session(usize),
    /// A committed datatype a reopen kept by its bytes, at the object header
    /// address it already occupies.
    Preserved(u64),
}

/// A link a reopened file already held that this writer cannot express.
///
/// Soft, external and user-defined links have no creation, retarget or delete
/// operation here — only hard links do — so a header rewrite that emits what
/// the registry models would erase them. Their encoded `Link` message rides
/// along instead and is written back byte for byte, which preserves every
/// field (name character set, creation order, the link value) without this
/// writer having to model any of them.
///
/// A *hard* link is preserved the same way when the object it names is one
/// the reopen could not model: writing the link back unchanged leaves that
/// object's header exactly where it is, which is the only way the rewrite can
/// keep what it cannot rebuild.
#[derive(Clone)]
pub struct PreservedLink {
    /// Parent group index (`None` = the root group).
    pub parent: Option<usize>,
    /// Leaf name of the link within the parent group.
    pub name: String,
    /// The link's class, decoded once at collection so listings can report
    /// it. Never the source of what gets written — `encoded` is.
    pub class: crate::io::reader::LinkClass,
    /// The decoded message, for the questions the emitters ask of every link
    /// (does it fit a symbol table entry, what does it name). Never the source
    /// of what gets written — `encoded` is.
    pub link: LinkMessage,
    /// The encoded `Link` message body, exactly as read from the file. The
    /// one byte range the rewrite touches is the creation order, which
    /// `group_links` renumbers together with the modelled links.
    pub encoded: Vec<u8>,
    /// When this link was created; see [`GroupInfo::creation_seq`].
    pub creation_seq: u64,
    /// Why the object this link names could not be modelled, for the callers
    /// that ask for it by name. `None` when the link's own class — not its
    /// target — is what this writer cannot express.
    pub reason: Option<String>,
    /// What the object this link names is, when the walk could tell. A
    /// listing asks this; `reason` is prose for the caller that asks why.
    pub kind: PreservedKind,
}

/// One link of a group as the close emits it, in both forms the emitters
/// ask for: the message for what it says, the bytes for what gets written.
/// A modelled link's bytes are its encoding; a preserved link's are the ones
/// the reopen read, with only the creation order restamped.
pub(crate) struct GroupLink {
    pub(crate) link: LinkMessage,
    pub(crate) encoded: Vec<u8>,
    /// Carried through by its bytes from a reopen, so it pins the group to
    /// compact storage.
    pub(crate) preserved: bool,
}

/// Every link a reopen walk met, split by what the writer can do with it.
/// A header rewrite emits both halves, so a link in neither half is a link
/// the close would destroy.
#[derive(Default)]
struct CollectedLinks {
    /// Hard links whose target the reopen modelled, with the plan that says
    /// how to rebuild it.
    hard: Vec<(HardEntry, CollectedObject)>,
    /// Links written back unchanged: the class this writer cannot express,
    /// and the hard links whose object it cannot model.
    preserved: Vec<PreservedEntry>,
    /// The creation order each link carried on disk (`H5O_LINK_STORE_CORDER`),
    /// by full link path without a leading `/`. Present only for groups that
    /// track link creation order, as every NetCDF-4 group does.
    link_corder: std::collections::HashMap<String, i64>,
}

/// One hard link the reopen walk met: what it names, and the exact message
/// that names it.
#[derive(Clone)]
struct HardEntry {
    /// Full link path, in the no-leading-`/` form the registry uses.
    path: String,
    /// Object header address the link names.
    address: u64,
    /// The encoded `Link` message body, exactly as read from the file.
    encoded: Vec<u8>,
}

/// A link the rewrite writes back exactly as it read it.
struct PreservedEntry {
    path: String,
    class: crate::io::reader::LinkClass,
    encoded: Vec<u8>,
    /// Why the object it names could not be modelled; `None` when the link's
    /// own class is what this writer cannot express.
    reason: Option<String>,
    /// What the object is, when the walk could tell.
    kind: PreservedKind,
}

/// What a reopen can do with one object it reached.
///
/// A header rewrite emits a modelled object out of the registry, so the
/// registry may hold an object only when *every* message the model consumes
/// decoded. A partial read is not a smaller object, it is a different one:
/// before this rule a dataset whose datatype message did not decode was
/// registered as a group, and the close rewrote its header as one.
enum ObjectPlan {
    /// A dataset the rewrite can rebuild.
    Dataset(Box<DatasetParts>),
    /// A group the rewrite can rebuild, and the links it holds.
    Group(GroupParts),
    /// An object this writer cannot model, and why. Its header is never
    /// rewritten and never freed; the link naming it is written back byte for
    /// byte, so the object stays exactly as the file already had it — what
    /// libhdf5 does with the parts of a file it does not understand.
    ///
    /// `kind` is what the walk could still tell about the object it is
    /// keeping. Not modelling an object is not the same as not knowing what
    /// it is, and answering the second question with the first is what made
    /// `named_datatype_names` deny, in write mode, a datatype the same file
    /// reports in read mode.
    Preserve { why: String, kind: PreservedKind },
}

/// What a preserved object is, as far as the reopen walk could tell.
///
/// Deliberately not a copy of the reader's `ObjectKind`: that one carries the
/// decoded object, and a preserved object is precisely the one whose contents
/// the writer does not decode. This says only what a listing needs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PreservedKind {
    /// The walk did not classify it — or the link's own class, not its
    /// target, is what could not be expressed.
    Unclassified,
    /// A committed (named) datatype, by
    /// [`header_is_committed_datatype`](crate::io::reader::header_is_committed_datatype).
    NamedDatatype,
}

impl ObjectPlan {
    /// An object kept by its bytes, of a kind the walk did not classify.
    ///
    /// Every reason that is a *failure* to read reaches this: a message that
    /// did not decode says nothing about what the object was.
    fn preserve(why: impl Into<String>) -> Self {
        ObjectPlan::Preserve {
            why: why.into(),
            kind: PreservedKind::Unclassified,
        }
    }
}

/// The messages a dataset's rewrite is built from, all decoded.
struct DatasetParts {
    /// Every block the header chain occupies, chunk 0 first. All of them are
    /// superseded: the rewrite re-encodes the whole chain into one fresh
    /// chunk, so a continuation left unfreed is space nothing claims.
    header_blocks: crate::io::object_header_io::HeaderBlocks,
    datatype: DatatypeMessage,
    /// The committed datatype object header `datatype` was read *through*,
    /// when the header stores a pointer instead of a message of its own.
    ///
    /// The literal type is in `datatype` either way, because the read resolves
    /// the pointer before anything decodes it; this is what a rewrite needs to
    /// put the pointer back rather than inline a copy of the named type and
    /// leave `H5Tcommitted` false.
    committed_type: Option<u64>,
    dataspace: crate::format::messages::dataspace::DataspaceMessage,
    /// The object format the reopen found this dataset's messages written in,
    /// read from the dataspace message's own version byte.
    ///
    /// A version-2 superblock does not settle it: `H5F__super_init` raises the
    /// superblock for a shared-message table or non-default file-space
    /// properties without touching `H5F_LOW_BOUND` (H5Fsuper.c:1135, :1144), so
    /// a file created at the earliest bound with either can hold version-1
    /// messages under a version-2 superblock — which is what
    /// `tests/fixtures/sohm_*.h5` are.
    read_format: ObjectFormat,
    layout: crate::format::messages::data_layout::DataLayoutMessage,
    filter_pipeline: Option<FilterPipeline>,
    fill_value: Option<Vec<u8>>,
    /// The fill-value message's write-time byte, preserved across a
    /// rewrite the same way `fill_value` is — an appended-to dataset must
    /// keep the policy libhdf5 (or this writer) declared for it, not fall
    /// back to the `H5D_CRT_FILL_TIME_DEF` a fresh dataset gets.
    fill_write_time: u8,
    attributes: Vec<AttributeEntry>,
    /// The creation-order policy the on-disk header declares; a rewrite that
    /// read it from the writer instead would stamp this session's policy onto
    /// an object libhdf5 created under another.
    track_order: TrackOrder,
    /// The times the on-disk header records, for the same reason: whether an
    /// object tracks them is settled when it is created, not when it is
    /// rewritten. Recovered by [`ObjectHeader::recorded_times`].
    times: Option<ObjectTimes>,
    /// The dense storage the rewrite supersedes and must free.
    dense: DenseCarry,
    /// The External File List the header carries, with each slot's name
    /// already read back out of the local heap the message points at. `None`
    /// for a dataset whose raw data is in this file.
    ///
    /// Carried rather than re-derived because the rewrite has to re-emit the
    /// message: a contiguous layout with an undefined address and no EFL
    /// beside it is a dataset with no data at all, so dropping this on a
    /// header rewrite would silently unlink every external byte.
    external: Option<ExternalStorage>,
}

/// The same for a group, plus the links it holds — decoded once, with the
/// bytes they came from, so the walk and the rewrite agree on its contents.
struct GroupParts {
    header_blocks: crate::io::object_header_io::HeaderBlocks,
    attributes: Vec<AttributeEntry>,
    links: Vec<(crate::format::messages::link::LinkMessage, Vec<u8>)>,
    track_order: TrackOrder,
    times: Option<ObjectTimes>,
    dense: DenseCarry,
    /// The symbol-table storage a classic group's header names — the blocks
    /// the rewrite supersedes. `None` for a link-message group, which has
    /// none. Its links are already in `links`: the walk turns each symbol
    /// table entry into the link message it stands for, so nothing downstream
    /// has to know which of the two forms the group was in.
    stab: Option<StabExtents>,
}

/// The dense storage one reopened object's header names, which the rewrite of
/// that header stops naming and therefore has to free. Both halves are read
/// back before this is built — a heap that could not be read makes the object
/// [`ObjectPlan::Preserve`], so nothing here describes storage whose contents
/// were lost.
#[derive(Default)]
struct DenseCarry {
    attrs: Option<AttributeInfoMessage>,
    links: Option<LinkInfoMessage>,
}

/// A modelled object, as the walk hands it to the registry rebuild. A group's
/// links are not here: the walk followed them, and each child is an entry of
/// its own.
enum CollectedObject {
    Dataset(Box<DatasetParts>),
    Group {
        header_blocks: crate::io::object_header_io::HeaderBlocks,
        attributes: Vec<AttributeEntry>,
        track_order: TrackOrder,
        times: Option<ObjectTimes>,
        dense: DenseCarry,
        stab: Option<StabExtents>,
    },
}

/// The reopen's discovery pass: one walk that classifies every object it
/// reaches and descends into the groups among them.
///
/// Every object the close will touch is decided here and nowhere else, so
/// "modelled or preserved" is a property of the walk rather than of whatever
/// each later stage happened to be able to decode.
struct ReopenWalk<'a> {
    handle: &'a mut FileHandle,
    meta: &'a crate::io::FileMeta,
    out: CollectedLinks,
    /// Object headers already descended into, so hard-link cycles end.
    visited: std::collections::HashSet<u64>,
}

impl<'a> ReopenWalk<'a> {
    fn new(handle: &'a mut FileHandle, meta: &'a crate::io::FileMeta) -> Self {
        Self {
            handle,
            meta,
            out: CollectedLinks::default(),
            visited: std::collections::HashSet::new(),
        }
    }

    /// Everything the walk found.
    fn finish(self) -> CollectedLinks {
        self.out
    }

    /// Decide what the reopen can do with the object at `addr`.
    ///
    /// The single gate: every object the rewrite touches is classified here,
    /// and an object is modelled only when each message the model consumes
    /// decoded. See [`ObjectPlan`] for why anything else must keep its bytes.
    fn plan(&mut self, addr: u64) -> IoResult<ObjectPlan> {
        let (handle, meta) = (&mut *self.handle, self.meta);
        let ctx = &meta.ctx;
        use crate::format::messages::data_layout::DataLayoutMessage;
        use crate::format::messages::dataspace::DataspaceMessage;
        use crate::format::messages::link::{CharacterSet, LinkMessage};
        use crate::format::messages::link_info::LinkInfoMessage;
        use crate::format::messages::shared::MSG_FLAG_SHARED;
        use crate::format::messages::{
            MSG_ATTRIBUTE, MSG_DATASPACE, MSG_DATATYPE, MSG_DATA_LAYOUT, MSG_EXTERNAL_FILE_LIST,
            MSG_FILL_VALUE, MSG_FILTER_PIPELINE, MSG_LINK, MSG_LINK_INFO, MSG_SYMBOL_TABLE,
        };

        // The whole chain, messages and blocks alike: a filter pipeline or an
        // attribute that spilled into a continuation is one the rewrite would
        // otherwise drop, and a continuation block it does not know about is
        // one the rewrite would orphan.
        let (header, header_blocks) =
            match crate::io::object_header_io::read_object_header_with_blocks(handle, meta, addr) {
                Ok(h) => h,
                Err(e) => {
                    return Ok(ObjectPlan::preserve(format!(
                        "its object header chain does not read: {e}"
                    )))
                }
            };

        // The policy, the times and the storage the header declares, read once
        // from the whole chain: all three are properties of the object, not of
        // any one message the loop below happens to reach.
        let track_order = recover_track_order(&header, ctx);
        let times = header.recorded_times();
        let (dense_attrs, dense_links) = superseded_dense(&header, ctx);

        // Attributes come from the reader's collector rather than from the
        // loop below, so compact, dense and shared attributes all reach the
        // rewrite by the one path that knows how to read each of them. An
        // object whose set did not read whole is preserved: a short set here
        // would be a rewrite deleting the attributes it could not read.
        let attributes = match take_reopened_attributes(
            crate::io::reader::collect_object_attributes(handle, ctx, &header),
            &format!("the object at {addr:#x}"),
        ) {
            Ok(a) => a,
            Err(e) => {
                return Ok(ObjectPlan::preserve(format!(
                    "its attributes do not read back whole: {e}"
                )))
            }
        };

        let mut datatype = None;
        let mut dataspace = None;
        let mut layout = None;
        let mut filter_pipeline = None;
        let mut fill_value = None;
        // No fill-value message at all is the library default, the same
        // convention the reader-side decode (`Hdf5Reader::dataset_info`)
        // uses for `fill_defined`.
        let mut fill_write_time: u8 = FILL_TIME_IFSET;
        let mut external = None;
        let mut links = Vec::new();
        let mut stab = None;
        // A datatype, dataspace or layout message says the object is not a
        // group, whether or not the three a dataset needs are all there.
        let mut dataset_shaped = false;

        for msg in &header.messages {
            let consumed = matches!(
                msg.msg_type,
                MSG_DATATYPE
                    | MSG_DATASPACE
                    | MSG_DATA_LAYOUT
                    | MSG_FILTER_PIPELINE
                    | MSG_FILL_VALUE
                    | MSG_EXTERNAL_FILE_LIST
                    | MSG_ATTRIBUTE
                    | MSG_LINK
                    | MSG_LINK_INFO
                    | MSG_SYMBOL_TABLE
            );
            // A shared message holds a reference to where its body lives, not
            // the body. Decoding those bytes as one does not fail loudly — the
            // reference's version byte reads as a version and a class of its
            // own — so the guard is the only thing between a shared datatype
            // and a rewrite that invents a type for it.
            if consumed && msg.flags & MSG_FLAG_SHARED != 0 {
                return Ok(ObjectPlan::preserve(format!(
                    "its message of type {:#04x} is a shared-message reference, which this \
                     writer does not resolve",
                    msg.msg_type
                )));
            }
            macro_rules! consume {
                ($decode:expr, $what:literal) => {
                    match $decode {
                        Ok(v) => v,
                        Err(e) => {
                            return Ok(ObjectPlan::preserve(format!(
                                "its {} message does not decode: {e}",
                                $what
                            )))
                        }
                    }
                };
            }
            match msg.msg_type {
                // The pre-1.6 modification time, a formatted date string
                // (`H5O_MTIME`, type 0x0E). `recorded_times` reads only the
                // modern form, and a rewrite emits only that, so an object
                // carrying this one would come back out with the time it
                // recorded gone. Keeping its bytes is the same answer an
                // undecodable message already gets.
                crate::format::messages::MSG_MOD_TIME_OLD => {
                    return Ok(ObjectPlan::preserve(
                        "it carries a pre-1.6 modification time message, which this writer \
                         reads but does not write",
                    ))
                }
                MSG_DATATYPE => {
                    dataset_shaped = true;
                    let (dt, _) = consume!(DatatypeMessage::decode(&msg.data, ctx), "datatype");
                    datatype = Some(dt);
                }
                MSG_DATASPACE => {
                    dataset_shaped = true;
                    let version = msg.data.first().copied().unwrap_or(1);
                    let (ds, _) = consume!(DataspaceMessage::decode(&msg.data, ctx), "dataspace");
                    dataspace = Some((ds, version));
                }
                MSG_DATA_LAYOUT => {
                    dataset_shaped = true;
                    let (dl, _) =
                        consume!(DataLayoutMessage::decode(&msg.data, ctx), "data layout");
                    layout = Some(dl);
                }
                MSG_FILTER_PIPELINE => {
                    let (p, _) = consume!(FilterPipeline::decode(&msg.data), "filter pipeline");
                    if !p.filters.is_empty() {
                        filter_pipeline = Some(p);
                    }
                }
                MSG_FILL_VALUE => {
                    let (fv, _) = consume!(FillValueMessage::decode(&msg.data), "fill value");
                    if fv.fill_defined == 2 {
                        fill_value = fv.fill_value;
                    }
                    fill_write_time = fv.fill_write_time;
                }
                MSG_EXTERNAL_FILE_LIST => {
                    dataset_shaped = true;
                    let (efl, _) = consume!(
                        ExternalFileListMessage::decode(&msg.data, ctx),
                        "external file list"
                    );
                    // The names live in a local heap of their own, so the
                    // rewrite cannot re-emit the message from its bytes alone
                    // — it has to be able to point at the same strings. A heap
                    // that does not read back leaves the object preserved,
                    // which is what keeps its data reachable.
                    let resolved = match crate::io::reader::Hdf5Reader::resolve_external_file_slots(
                        handle, ctx, &efl,
                    ) {
                        Ok(r) => r,
                        Err(e) => {
                            return Ok(ObjectPlan::preserve(format!(
                                "its external file list names do not read back: {e}"
                            )))
                        }
                    };
                    external = Some(ExternalStorage {
                        heap_addr: efl.heap_addr,
                        // `H5Fopen` opens no dataset, so nothing has read a
                        // dapl for this one yet; the first handle it hands
                        // out settles the prefix.
                        prefix: EfilePrefix::default(),
                        files: efl
                            .slots
                            .iter()
                            .zip(resolved)
                            .map(|(slot, seg)| ExternalFile {
                                name: seg.name,
                                name_offset: slot.name_offset,
                                offset: slot.offset,
                                size: slot.size,
                            })
                            .collect(),
                    });
                }
                MSG_LINK => {
                    let (l, _) = consume!(LinkMessage::decode(&msg.data, ctx), "link");
                    links.push((l, msg.data.clone()));
                }
                MSG_LINK_INFO => {
                    let (li, _) = consume!(LinkInfoMessage::decode(&msg.data, ctx), "link info");
                    // Once a group holds enough links libhdf5 moves them into
                    // the fractal heap this message names and writes no `Link`
                    // messages at all. Reading them back is what makes the
                    // rewrite emit the group with its children; a rewrite from
                    // the header messages alone emitted it empty, orphaning
                    // every object below it.
                    if li.fractal_heap_address != UNDEF_ADDR {
                        let dense = match crate::io::reader::Hdf5Reader::read_dense_links(
                            handle,
                            ctx,
                            li.fractal_heap_address,
                        ) {
                            Ok(l) => l,
                            Err(e) => {
                                return Ok(ObjectPlan::preserve(format!(
                                    "its dense link storage does not read: {e}"
                                )))
                            }
                        };
                        // Re-encoded rather than carried as bytes: a heap
                        // object is not a header message, so there are no
                        // message bytes to carry. The encoding round-trips
                        // through the same decoder that just read it.
                        links.extend(dense.into_iter().map(|l| {
                            let bytes = l.encode(ctx);
                            (l, bytes)
                        }));
                    }
                }
                MSG_SYMBOL_TABLE => {
                    // A classic group keeps no link message at all: its links
                    // are symbol table entries in the B-tree this message
                    // names. Turning each into the link message it stands for
                    // is what lets the rest of the reopen — the walk, the
                    // registry, the preserve path — work on one link model
                    // whichever form the group is in.
                    let Some(s) = Stab::decode(&msg.data, ctx) else {
                        return Ok(ObjectPlan::preserve(
                            "its symbol table message is shorter than the two addresses it \
                             must carry",
                        ));
                    };
                    let contents = match crate::io::symbol_table_io::read_stab(handle, meta, s) {
                        Ok(c) => c,
                        Err(e) => {
                            return Ok(ObjectPlan::preserve(format!(
                                "its symbol table does not read: {e}"
                            )))
                        }
                    };
                    stab = Some(contents.extents);
                    links.extend(contents.links.into_iter().map(|l| {
                        let msg = match l.target {
                            StabTarget::Hard { addr, .. } => LinkMessage::hard(&l.name, addr),
                            StabTarget::Soft { value } => LinkMessage::soft(&l.name, &value),
                        };
                        // An entry carries no character set field, so the link
                        // it stands for has the file default whatever its name
                        // looks like (`H5G__ent_to_link`, H5Gent.c:372).
                        // Deriving one from the name would take a group
                        // libhdf5 wrote with a high-byte ASCII name out of its
                        // symbol table on the rewrite.
                        let msg = msg.with_cset(CharacterSet::Ascii);
                        let bytes = msg.encode(ctx);
                        (msg, bytes)
                    }));
                }
                _ => {}
            }
        }

        // libhdf5 refuses a layout that disagrees with its sibling dataspace
        // and datatype as the dataset opens (`H5O__layout_decode` for the
        // chunk rank, `H5D__compact_init` for the compact size); modelled
        // anyway, the disagreement would be read at the wrong rank or past
        // the compact payload, so the dataset keeps its bytes, exactly as
        // unreadable as the file already had it.
        if let (Some((ds, _)), Some(dt), Some(dl)) = (&dataspace, &datatype, &layout) {
            if let Err(e) = dl.check_against_dataset(ds, dt, ctx) {
                return Ok(ObjectPlan::preserve(format!(
                    "its layout doesn't fit its dataspace and datatype: {e}"
                )));
            }
        }

        match (datatype, dataspace, layout) {
            // A layout `rebuild_dataset` has no arm for leaves the registry
            // entry with an undefined data address, and the close then rewrites
            // the header as a contiguous, unallocated dataset — every element
            // gone, silently. Only the layouts that rebuild are modelled; the
            // rest keep their bytes, as an undecodable message already does.
            // The virtual layout is this.
            (Some(_), Some(_), Some(layout)) if !layout_rebuilds(&layout) => {
                Ok(ObjectPlan::preserve(format!(
                    "its data layout is {}, which this writer reads but does not build",
                    layout.describe()
                )))
            }
            (Some(datatype), Some((dataspace, dataspace_version)), Some(layout)) => {
                // Asked of the raw chain, not of `header`: the read above has
                // already put the named type's message in place of the pointer.
                let committed_type = match crate::io::object_header_io::committed_datatype_address(
                    handle, meta, addr,
                ) {
                    Ok(c) => c,
                    Err(e) => {
                        return Ok(ObjectPlan::preserve(format!(
                            "its shared datatype pointer does not decode: {e}"
                        )))
                    }
                };
                Ok(ObjectPlan::Dataset(Box::new(DatasetParts {
                    header_blocks,
                    datatype,
                    committed_type,
                    dataspace,
                    read_format: if dataspace_version <= 1 {
                        ObjectFormat::Legacy
                    } else {
                        ObjectFormat::Modern
                    },
                    layout,
                    filter_pipeline,
                    fill_value,
                    fill_write_time,
                    attributes,
                    track_order,
                    times,
                    dense: DenseCarry {
                        attrs: dense_attrs,
                        links: dense_links,
                    },
                    external,
                })))
            }
            // A committed (named) datatype has a datatype message and neither
            // of the other two; so does a dataset whose header this crate only
            // half understands. Neither is a group, and modelling either as
            // one is what rewrote them into empty groups. They part company
            // here and nowhere else: the datatype is kept by its bytes like
            // the other, but a listing can still name it.
            _ if crate::io::reader::header_is_committed_datatype(&header) => {
                Ok(ObjectPlan::Preserve {
                    why: "it is a committed (named) datatype, which this writer carries by \
                          its bytes rather than re-encoding"
                        .into(),
                    kind: PreservedKind::NamedDatatype,
                })
            }
            _ if dataset_shaped => Ok(ObjectPlan::preserve(
                "it carries a datatype, dataspace or layout message but not the three a \
                 dataset is built from; this writer models only groups and datasets",
            )),
            _ => Ok(ObjectPlan::Group(GroupParts {
                header_blocks,
                attributes,
                links,
                track_order,
                times,
                dense: DenseCarry {
                    attrs: dense_attrs,
                    links: dense_links,
                },
                stab,
            })),
        }
    }

    /// Walk `links` (one group's, already decoded), classifying every object
    /// they name and descending into the groups among them.
    fn group(
        &mut self,
        links: &[(crate::format::messages::link::LinkMessage, Vec<u8>)],
        prefix: &str,
        depth: usize,
    ) -> IoResult<()> {
        // Bound nesting depth so a pathologically deep group chain cannot
        // overflow the stack (the `visited` set bounds total work but not
        // recursion depth).
        if depth > 256 {
            return Ok(());
        }
        use crate::format::messages::link::LinkTarget;
        for (link, encoded) in links {
            let full_name = if prefix.is_empty() {
                link.name.clone()
            } else {
                format!("{}/{}", prefix, link.name)
            };

            if let Some(corder) = link.creation_order {
                self.out.link_corder.insert(full_name.clone(), corder);
            }
            // Only a hard link names an object this writer can rebuild. Every
            // other class is kept by its bytes, because a close that emitted
            // only what the registry models would drop it from the file.
            let LinkTarget::Hard { address } = &link.target else {
                self.out.preserved.push(PreservedEntry {
                    path: full_name,
                    class: crate::io::reader::LinkClass::from_target(&link.target),
                    encoded: encoded.clone(),
                    reason: None,
                    kind: PreservedKind::Unclassified,
                });
                continue;
            };
            let entry = HardEntry {
                path: full_name.clone(),
                address: *address,
                encoded: encoded.clone(),
            };

            match self.plan(*address)? {
                // Kept by its bytes, exactly as a link class this writer
                // cannot express is: writing the link back unchanged is what
                // leaves the object's header where the file already has it.
                ObjectPlan::Preserve { why, kind } => self.out.preserved.push(PreservedEntry {
                    path: full_name,
                    class: crate::io::reader::LinkClass::Hard,
                    encoded: entry.encoded,
                    reason: Some(why),
                    kind,
                }),
                ObjectPlan::Dataset(parts) => {
                    self.out.hard.push((entry, CollectedObject::Dataset(parts)));
                }
                ObjectPlan::Group(parts) => {
                    self.out.hard.push((
                        entry,
                        CollectedObject::Group {
                            header_blocks: parts.header_blocks,
                            attributes: parts.attributes,
                            track_order: parts.track_order,
                            times: parts.times,
                            dense: parts.dense,
                            stab: parts.stab,
                        },
                    ));
                    // Recurse only into a group's header we have not entered
                    // before — breaks hard-link cycles.
                    if self.visited.insert(*address) {
                        self.group(&parts.links, &full_name, depth + 1)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Rebuild one reopened dataset's in-memory registry entry, storage and
/// all, from the header messages the walk decoded.
///
/// Fails when the chunk index the file names does not read back. The
/// caller answers that by preserving the object rather than registering
/// a dataset whose index has forgotten where its chunks are: the close
/// rewrites what the registry holds, so an index rebuilt from the part of
/// it that decoded would strand every chunk it could not read.
fn rebuild_dataset(
    handle: &mut FileHandle,
    meta: &FileMeta,
    file_size: u64,
    name: String,
    obj_addr: u64,
    parts: DatasetParts,
) -> IoResult<DatasetInfo> {
    let ctx = &meta.ctx;
    let DatasetParts {
        header_blocks,
        datatype: dt,
        committed_type,
        dataspace: ds,
        read_format,
        layout: dl,
        filter_pipeline: fp,
        fill_value,
        fill_write_time,
        attributes: attrs,
        track_order,
        times,
        dense: _,
        external,
    } = parts;

    let mut info = DatasetInfo {
        name,
        datatype: dt,
        // The named type's own object is preserved by its bytes, so the
        // address the walk read the pointer from is the address it will still
        // be at when this header is written back.
        committed_type: committed_type.map(CommittedTypeRef::Preserved),
        read_format: Some(read_format),
        external,
        virtual_storage: None,
        dataspace: ds,
        obj_header_addr: obj_addr,
        data_addr: UNDEF_ADDR,
        data_size: 0,
        compact: None,
        chunked: None,
        fixed_array: None,
        implicit: None,
        single_chunk: None,
        btree_v1: None,
        btree_v2: None,
        append: None,
        attributes: attrs,
        obj_header_written_addr: Some(obj_addr),
        obj_header_blocks: header_blocks,
        filter_pipeline: fp,
        deleted: false,
        extent_dirty: false,
        header_dirty: false,
        // Stamped by the caller once the whole link graph is registered: it
        // is the count of links reaching this object, which one dataset's
        // parts cannot see.
        nlink_written: 1,
        // Stamped by the caller, which knows the order the walk met each
        // object; the rebuild sees one dataset at a time.
        creation_seq: 0,
        track_attr_order: track_order.attrs,
        fill_value,
        fill_time: fill_write_time,
        // Preserve the on-disk layout version so finalize re-encodes
        // what it read: a v5 file reopened and appended to must not be
        // silently downgraded to v4 (the filtered indexes keep their
        // 8-byte size fields, which v4 readers would mis-derive).
        layout_version: match &dl {
            DataLayoutMessage::ChunkedV4 { version, .. } => *version,
            // The classic index has no version above its own: a version-3
            // message is the whole of `H5D__chunk_set_info`'s MAX below the
            // version-4 gate, and re-encoding it any higher would name an
            // index the message cannot carry.
            DataLayoutMessage::ChunkedV3 { .. } => LAYOUT_VERSION_DEFAULT,
            _ => 4,
        },
        times,
    };

    // Reconstruct storage-specific metadata
    debug_assert!(
        layout_rebuilds(&dl),
        "ReopenWalk::plan must preserve a layout this has no arm for"
    );
    match &dl {
        DataLayoutMessage::Contiguous { address, size } => {
            info.data_addr = *address;
            info.data_size = *size;
        }
        // The image is the layout message, so the rebuild carries it out of
        // the header it came from: anything that makes this dataset's header
        // stale rewrites the layout message from `compact`, and a rebuild
        // that left it empty would rewrite the dataset as an unallocated
        // contiguous one — dropping every byte.
        DataLayoutMessage::Compact { data } => {
            info.compact = Some(data.clone());
        }
        // The classic chunk index, reconstructed into the same
        // `BtreeV1DatasetInfo` a chunked dataset *created* in this format
        // gets, so the one set of machinery — `build_tree`, the flush's block
        // pool, `write_chunk`, `extend_dataset`, the prune a delete runs —
        // drives a reopened dataset and a fresh one alike. `root_addr` is what
        // the layout message carries and stays undefined for a dataset whose
        // chunks were never written, exactly as libhdf5 leaves it.
        DataLayoutMessage::ChunkedV3 {
            chunk_dims,
            b_tree_address,
        } => {
            let real_chunk_dims: Vec<u64> = chunk_dims[..chunk_dims.len() - 1].to_vec();
            let mut walk = BtreeV1Walk::new(handle, ctx, &meta.btree, &real_chunk_dims, file_size);
            walk.descend(*b_tree_address, 0)?;
            let BtreeV1Walk {
                records,
                node_addrs,
                ..
            } = walk;
            let max_dims = info
                .dataspace
                .max_dims
                .clone()
                .unwrap_or_else(|| info.dataspace.dims.clone());
            info.btree_v1 = Some(BtreeV1DatasetInfo {
                chunk_dims: real_chunk_dims,
                max_dims,
                // The file's own "K" ranks, not this session's defaults: they
                // set every node's width, so a tree bulk-loaded under the
                // wrong ones would re-serialize over blocks of the wrong size.
                config: meta.btree,
                records,
                node_addrs,
                root_addr: *b_tree_address,
                chunks_written: 0,
                unflushed: false,
            });
        }
        DataLayoutMessage::ChunkedV4 {
            chunk_dims,
            index_address,
            index_type,
            earray_params,
            single_chunk_filter,
            ..
        } => {
            let real_chunk_dims: Vec<u64> = chunk_dims[..chunk_dims.len() - 1].to_vec();

            if *index_type == crate::format::messages::data_layout::ChunkIndexType::ExtensibleArray
            {
                if let Some(params) = earray_params {
                    let ep = EarrayParams {
                        max_nelmts_bits: params.max_nelmts_bits,
                        idx_blk_elmts: params.idx_blk_elmts,
                        sup_blk_min_data_ptrs: params.sup_blk_min_data_ptrs,
                        data_blk_min_elmts: params.data_blk_min_elmts,
                        max_dblk_page_nelmts_bits: params.max_dblk_page_nelmts_bits,
                    };
                    let ndblk_addrs = compute_ndblk_addrs(ep.sup_blk_min_data_ptrs)?;
                    let nsblk_addrs = compute_nsblk_addrs(
                        ep.idx_blk_elmts,
                        ep.data_blk_min_elmts,
                        ep.sup_blk_min_data_ptrs,
                        ep.max_nelmts_bits,
                    )?;

                    // The EA header, then its index block. Filtered
                    // datasets store a `FilteredIndexBlock`; unfiltered
                    // ones a plain `ExtensibleArrayIndexBlock`. Both must
                    // be reconstructed so a reopened dataset can append
                    // (write_chunk consults whichever applies).
                    let (ea_header, chunk_size_len, ea_iblk, filt_iblk) =
                        handle.load_metadata(|| {
                            let hdr_buf = handle.read_at_most(*index_address, 256)?;
                            let ea_header = ExtensibleArrayHeader::decode(&hdr_buf, ctx)?;

                            let is_filtered = ea_header.class_id
                                == crate::format::chunk_index::extensible_array::EA_CLS_FILT_CHUNK;
                            let chunk_size_len = if is_filtered {
                                ea_header.raw_elmt_size - ctx.sizeof_addr - 4
                            } else {
                                0
                            };
                            let ea_iblk_addr = ea_header.idx_blk_addr;
                            let (ea_iblk, filt_iblk) = if is_filtered {
                                let placeholder = ExtensibleArrayIndexBlock::new(
                                    *index_address,
                                    ep.idx_blk_elmts,
                                    ndblk_addrs,
                                    nsblk_addrs,
                                );
                                let fib = if ea_iblk_addr != UNDEF_ADDR {
                                    let iblk_buf = handle.read_at_most(ea_iblk_addr, 65536)?;
                                    FilteredIndexBlock::decode(
                                        &iblk_buf,
                                        ctx,
                                        ep.idx_blk_elmts as usize,
                                        ndblk_addrs,
                                        nsblk_addrs,
                                        chunk_size_len,
                                    )?
                                } else {
                                    FilteredIndexBlock::new(
                                        *index_address,
                                        ep.idx_blk_elmts,
                                        ndblk_addrs,
                                        nsblk_addrs,
                                    )
                                };
                                (placeholder, Some(fib))
                            } else {
                                let eib = if ea_iblk_addr != UNDEF_ADDR {
                                    let iblk_buf = handle.read_at_most(ea_iblk_addr, 65536)?;
                                    ExtensibleArrayIndexBlock::decode(
                                        &iblk_buf,
                                        ctx,
                                        ep.idx_blk_elmts as usize,
                                        ndblk_addrs,
                                        nsblk_addrs,
                                    )?
                                } else {
                                    ExtensibleArrayIndexBlock::new(
                                        *index_address,
                                        ep.idx_blk_elmts,
                                        ndblk_addrs,
                                        nsblk_addrs,
                                    )
                                };
                                (eib, None)
                            };
                            Ok::<_, crate::io::IoError>((
                                ea_header,
                                chunk_size_len,
                                ea_iblk,
                                filt_iblk,
                            ))
                        })?;

                    let ea_iblk_addr = ea_header.idx_blk_addr;
                    info.chunked = Some(ChunkedDatasetInfo {
                        chunk_dims: real_chunk_dims,
                        earray_params: ep,
                        ea_header_addr: *index_address,
                        ea_iblk_addr,
                        ea_header,
                        ea_iblk,
                        chunks_written: 0,
                        unflushed: false,
                        filt_iblk,
                        chunk_size_len,
                        ea_cache: EaCache::default(),
                    });
                }
            } else if *index_type
                == crate::format::messages::data_layout::ChunkIndexType::FixedArray
            {
                // Read the FA header and data block back so a
                // reopened dataset is writable and deletable, not
                // re-link only — a placeholder made a delete free
                // just the header and leak every chunk plus the
                // index. Paged data blocks (any FA with more than
                // dblk_page_nelmts chunks, libhdf5 default 1024)
                // reconstruct through the same decode owner; only
                // pages the bitmap marks initialized are decoded.
                let loaded = handle.load_metadata(|| {
                    let hdr_buf = handle.read_at_most(*index_address, 256)?;
                    let fa_header = FixedArrayHeader::decode(&hdr_buf, ctx)?;
                    let is_filtered = fa_header.client_id == FA_CLIENT_FILT_CHUNK;
                    let chunk_size_len = if is_filtered {
                        (fa_header.element_size as usize)
                            .checked_sub(ctx.sizeof_addr as usize + 4)
                            .ok_or_else(|| {
                                crate::io::IoError::InvalidState(
                                    "fixed array filtered element_size too small".into(),
                                )
                            })?
                    } else {
                        0
                    };
                    if fa_header.data_blk_addr == UNDEF_ADDR || chunk_size_len > 8 {
                        return Ok(None);
                    }
                    let dblk_size = fixed_array_dblk_disk_size(ctx, &fa_header) as usize;
                    let dblk_buf = handle.read_at_most(fa_header.data_blk_addr, dblk_size)?;
                    let fa_dblk =
                        decode_fixed_array_dblk(ctx, &fa_header, &dblk_buf, chunk_size_len)?;
                    Ok::<_, crate::io::IoError>(Some((fa_header, fa_dblk)))
                })?;
                if let Some((fa_header, fa_dblk)) = loaded {
                    info.fixed_array = Some(FixedArrayDatasetInfo {
                        chunk_dims: real_chunk_dims,
                        fa_header_addr: *index_address,
                        fa_dblk_addr: fa_header.data_blk_addr,
                        fa_header,
                        fa_dblk,
                        // Chunks written this session, matching the
                        // EA reconstruction above.
                        chunks_written: 0,
                        unflushed: false,
                    });
                }
            } else if *index_type == crate::format::messages::data_layout::ChunkIndexType::BTreeV2 {
                use crate::format::chunk_index::btree_v2::{
                    Bt2Geometry, Bt2Header, BT2_TYPE_CHUNK_FILT, BT2_TYPE_CHUNK_UNFILT,
                };

                // Walk the tree back into the in-memory index and
                // adopt its node blocks as the flush pool. The pool
                // re-serializes at the header's node_size, whatever
                // it is — libhdf5 sizes every node from
                // hdr->node_size (H5B2leaf.c, H5B2internal.c) — so
                // a foreign size reopens too. Only a record type
                // that is not a chunk record, or a node size below
                // the bulk loader's few-records-per-node floor
                // (the same bound creation enforces), stays
                // re-link only.
                // The header and the walk are one load: every node is
                // placed by the header the walk started from.
                let loaded = handle.load_metadata(|| {
                    let hdr_buf = handle.read_at_most(*index_address, 256)?;
                    let bt2_hdr = Bt2Header::decode(&hdr_buf, ctx)?;
                    let is_filt = match bt2_hdr.record_type {
                        BT2_TYPE_CHUNK_UNFILT => Some(false),
                        BT2_TYPE_CHUNK_FILT => Some(true),
                        _ => None,
                    };
                    let (Some(is_filt), true) = (
                        is_filt,
                        bt2_hdr.node_size as usize >= 10 + 3 * bt2_hdr.record_size as usize,
                    ) else {
                        return Ok(None);
                    };
                    let mut walked = (Vec::new(), Vec::new());
                    if bt2_hdr.root_node_addr != UNDEF_ADDR && bt2_hdr.total_num_records > 0 {
                        let geo = Bt2Geometry::new(
                            bt2_hdr.node_size,
                            bt2_hdr.record_size,
                            bt2_hdr.depth,
                            ctx.sizeof_addr,
                        );
                        let mut walk =
                            Bt2Walk::new(handle, ctx, bt2_hdr.record_size, bt2_hdr.node_size, &geo);
                        walk.descend(
                            bt2_hdr.root_node_addr,
                            bt2_hdr.depth,
                            bt2_hdr.num_records_in_root,
                        )?;
                        let records = std::mem::take(&mut walk.records);
                        walked = (walk.into_nodes(), records);
                    }
                    Ok::<_, crate::io::IoError>(Some((bt2_hdr, is_filt, walked)))
                })?;
                let ndims = real_chunk_dims.len();
                if let Some((bt2_hdr, is_filt, (nodes, record_bytes))) = loaded {
                    let mut index = if is_filt {
                        let csl = (bt2_hdr.record_size as usize)
                            .checked_sub(ctx.sizeof_addr as usize + 4 + ndims * 8)
                            .filter(|&c| c <= 8)
                            .ok_or_else(|| {
                                crate::io::IoError::InvalidState(
                                    "v2 B-tree filtered record size does not fit \
                                     its rank and address width"
                                        .into(),
                                )
                            })?;
                        Bt2ChunkIndex::new_filtered(ndims, csl as u8)
                    } else {
                        Bt2ChunkIndex::new_unfiltered(ndims)
                    };
                    // Re-serialize with the creator's parameters:
                    // node blocks keep their size and the rewritten
                    // header keeps its declared split/merge.
                    index.node_size = bt2_hdr.node_size;
                    index.split_percent = bt2_hdr.split_percent;
                    index.merge_percent = bt2_hdr.merge_percent;
                    if !record_bytes.is_empty() {
                        let total = if bt2_hdr.record_size > 0 {
                            record_bytes.len() / bt2_hdr.record_size as usize
                        } else {
                            0
                        };
                        if is_filt {
                            for r in Bt2ChunkIndex::decode_filtered_records(
                                &record_bytes,
                                total,
                                ndims,
                                bt2_hdr.record_size,
                                ctx,
                            )? {
                                index.insert_filtered(
                                    r.scaled_offsets,
                                    r.chunk_address,
                                    r.chunk_size,
                                    r.filter_mask,
                                );
                            }
                        } else {
                            for r in Bt2ChunkIndex::decode_unfiltered_records(
                                &record_bytes,
                                total,
                                ndims,
                                ctx,
                            )? {
                                index.insert(r.scaled_offsets, r.chunk_address);
                            }
                        }
                    }
                    info.btree_v2 = Some(Bt2DatasetInfo {
                        chunk_dims: real_chunk_dims,
                        bt2_header_addr: *index_address,
                        nodes,
                        index,
                        chunks_written: 0,
                        unflushed: false,
                    });
                }
            } else if *index_type == crate::format::messages::data_layout::ChunkIndexType::Implicit
            {
                // Nothing to read back: the index *is* the run of chunk space
                // at `index_address`, and its length is the chunk grid times
                // the chunk size. Reconstructing that length is what lets a
                // delete free the storage and a write address it — a rebuild
                // that left this empty would rewrite the dataset as an
                // unallocated contiguous one, dropping every byte.
                let mut nchunks: u64 = 1;
                for g in crate::io::chunk_grid::index_grid(
                    &info.dataspace.dims,
                    info.dataspace.max_dims.as_deref(),
                    &real_chunk_dims,
                )? {
                    nchunks = nchunks.checked_mul(g).ok_or_else(|| {
                        crate::io::IoError::InvalidState("chunk count overflows u64".into())
                    })?;
                }
                let data_size = nchunks
                    .checked_mul(chunk_dims.iter().product::<u64>())
                    .ok_or_else(|| {
                        crate::io::IoError::InvalidState(
                            "implicit chunk storage overflows u64".into(),
                        )
                    })?;
                info.implicit = Some(ImplicitDatasetInfo {
                    chunk_dims: real_chunk_dims,
                    data_addr: *index_address,
                    data_size,
                });
            } else if *index_type
                == crate::format::messages::data_layout::ChunkIndexType::SingleChunk
            {
                // No index structure to read back either: the one chunk's
                // address, and its stored size and filter mask if the
                // layout's filtered flag is set, are the whole of the
                // layout message. `chunk_dims` already includes the
                // trailing element-size dimension, so its product is the
                // chunk's unfiltered byte length directly (see `data_size`
                // in the Implicit arm above).
                let data_size = chunk_dims.iter().product::<u64>();
                let (nbytes, filter_mask) = match single_chunk_filter {
                    Some(scf) => (scf.nbytes, scf.filter_mask),
                    None => (data_size, 0),
                };
                info.single_chunk = Some(SingleChunkDatasetInfo {
                    chunk_dims: real_chunk_dims,
                    data_addr: *index_address,
                    data_size,
                    nbytes,
                    filter_mask,
                    chunks_written: 0,
                    // Whether this was created with early allocation isn't
                    // recoverable here: `fill_value` above is only the
                    // decoded fill bytes, not the fill-value message's
                    // `alloc_time` byte the layout was chosen under. A
                    // reopened dataset that later gets a header rewrite
                    // therefore reports incremental allocation regardless
                    // of how it was actually created — the same
                    // imprecision a reopened `fixed_array`/`btree_v2`
                    // dataset already has, for the same reason.
                    early_alloc: false,
                });
            }
        }
        // Unreachable by `layout_rebuilds`, which is the gate
        // `ReopenWalk::plan` consults before it ever calls this.
        _ => {}
    }

    Ok(info)
}

/// `H5D__efl_read`/`H5D__efl_write`'s slot walk (H5Defl.c) over the
/// dataset-relative bytes `skip .. skip + len`: `f` gets each slot they touch,
/// the offset in that slot's file, and the matching range of the caller's
/// buffer. Running past the list's total declared size is an error, upstream's
/// "past logical end of file" check.
///
/// An `H5O_EFL_UNLIMITED` slot matches every remaining offset (`skip >=
/// u64::MAX` is never true), so the walk stops there and that slot takes the
/// whole rest.
fn for_each_external_span(
    files: &[ExternalFile],
    mut skip: u64,
    len: usize,
    mut f: impl FnMut(&ExternalFile, u64, std::ops::Range<usize>) -> IoResult<()>,
) -> IoResult<()> {
    let mut slot_idx = 0usize;
    while slot_idx < files.len() && skip >= files[slot_idx].size {
        skip -= files[slot_idx].size;
        slot_idx += 1;
    }

    let mut done = 0usize;
    while done < len {
        let Some(slot) = files.get(slot_idx) else {
            return Err(crate::io::IoError::InvalidState(
                "past the logical end of the external file list".into(),
            ));
        };
        let n = (slot.size - skip).min((len - done) as u64) as usize;
        let at = slot.offset.checked_add(skip).ok_or_else(|| {
            crate::io::IoError::InvalidState(format!(
                "external file '{}' slot offset {} overflows {skip} bytes into the slot",
                slot.name, slot.offset
            ))
        })?;
        f(slot, at, done..done + n)?;
        done += n;
        skip = 0;
        slot_idx += 1;
    }
    Ok(())
}

/// Write `data` at dataset-relative byte offset `skip` into an external file
/// list. Each slot's file is opened create-if-missing and never truncated, so
/// a write touches only the byte range that slot owns.
fn write_external_file_bytes(
    files: &[ExternalFile],
    extfile_prefix: Option<&Path>,
    skip: u64,
    data: &[u8],
) -> IoResult<()> {
    for_each_external_span(files, skip, data.len(), |slot, at, range| {
        let full_path = crate::io::reader::combine_prefixed_path(extfile_prefix, &slot.name);
        let ext_handle = FileHandle::open_or_create_readwrite_with_locking(
            &full_path,
            crate::io::locking::FileLocking::Disabled,
        )
        .map_err(|e| {
            crate::io::IoError::InvalidState(format!(
                "unable to open external raw data file {} for writing: {e}",
                full_path.display()
            ))
        })?;
        ext_handle.write_at(at, &data[range])?;
        // This handle is dropped at the end of the iteration, and `Drop` can
        // only print a flush failure. Empty the accumulator here instead, so a
        // full disk on an external raw-data file reaches the caller.
        ext_handle.flush()?;
        Ok(())
    })
}

/// Read dataset-relative bytes `skip .. skip + out.len()` of an external file
/// list. A file that does not exist yet, or ends early, reads as zeros: the
/// first write is what creates it.
fn read_external_file_bytes(
    files: &[ExternalFile],
    extfile_prefix: Option<&Path>,
    skip: u64,
    out: &mut [u8],
) -> IoResult<()> {
    for_each_external_span(files, skip, out.len(), |slot, at, range| {
        let dst = &mut out[range];
        let full_path = crate::io::reader::combine_prefixed_path(extfile_prefix, &slot.name);
        let ext_handle = match FileHandle::open_read_with_locking(
            &full_path,
            crate::io::locking::FileLocking::Disabled,
        ) {
            Ok(h) => h,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                dst.fill(0);
                return Ok(());
            }
            Err(e) => {
                return Err(crate::io::IoError::InvalidState(format!(
                    "unable to open external raw data file {}: {e}",
                    full_path.display()
                )))
            }
        };
        let got = ext_handle.read_at_most(at, dst.len())?;
        dst[..got.len()].copy_from_slice(&got);
        dst[got.len()..].fill(0);
        Ok(())
    })
}

/// The directory the HDF5 file at `path` sits in — libhdf5's `H5F_t::extpath`,
/// which `H5D__build_file_prefix` expands `${ORIGIN}` to.
///
/// Canonicalized, so the value survives the process changing directory and so
/// a writer and a reader of the same file agree on it. Called once per open,
/// never per I/O, for exactly that reason.
fn source_dir_of(path: &Path) -> IoResult<PathBuf> {
    let canonical = std::fs::canonicalize(path)?;
    Ok(canonical
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_default())
}

/// Whether [`rebuild_dataset`] has an arm that reconstructs this layout.
///
/// The single list: `ReopenWalk::plan` preserves an object whose layout this
/// says no to, so a layout added to one side and not the other cannot happen.
/// Keeping two lists is what would rewrite a modelled dataset as unallocated
/// contiguous storage, or preserve one the writer can now build.
fn layout_rebuilds(layout: &DataLayoutMessage) -> bool {
    matches!(
        layout,
        DataLayoutMessage::Contiguous { .. }
            | DataLayoutMessage::Compact { .. }
            | DataLayoutMessage::ChunkedV3 { .. }
            | DataLayoutMessage::ChunkedV4 { .. }
    )
}

/// Encode an Object Reference Count message (type 0x16) body: a version
/// byte (`H5O_REFCOUNT_VERSION` = 0) followed by the little-endian u32
/// count. Emitted on objects reached by more than one hard link.
fn encode_refcount(refcount: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity(5);
    v.push(0u8);
    v.extend_from_slice(&refcount.to_le_bytes());
    v
}

/// The symbol-table storage of every group that has one, and the single owner
/// of which groups those are.
///
/// A group stores its links in a symbol table because the file was *made* that
/// way — `H5F_LIBVER_EARLIEST` is the one bound `H5G__obj_create_real`
/// (H5Gobj.c:179) writes them at — or because it already had one when the file
/// was reopened. The second is not the first: `H5G_obj_insert` inserts into
/// whatever storage the group is in and converts only when a link will not fit
/// an entry (H5Gobj.c:512), so a symbol table survives a reopen at any bound.
/// A file with shared messages is where the two come apart, because its
/// superblock extension forces a version-2 superblock over symbol-table groups
/// (H5Fsuper.c:1135) — a group the session adds is made as the session's
/// bound says while the groups already there stay symbol tables.
struct SymbolTables {
    /// The scopes the reopen found a Symbol Table message on. Fixed for the
    /// session: a group already in that storage stays in it, whatever bound
    /// the objects added beside it are written at.
    found: HashSet<LinkScope>,
    /// The symbol-table storage each group's header already names, by the
    /// scope whose rewrite supersedes it.
    ///
    /// INVARIANT: every entry is freed exactly once, by
    /// [`Hdf5Writer::prepare_symbol_tables`], which removes it as it frees.
    superseded: Slot<HashMap<LinkScope, StabExtents>>,
    /// The storage that same pass laid out, read by the header builders.
    ///
    /// INVARIANT: an entry exists here only after every block of that group's
    /// heap and B-tree is on disk. `build_group_header` reads it and never
    /// builds — a header is sized and then written by two separate calls, so a
    /// build that allocated would allocate twice.
    written: Slot<HashMap<LinkScope, Stab>>,
}

impl SymbolTables {
    /// What a file being created starts from: no group found in a symbol table
    /// because none was read, and nothing on disk to free.
    fn none_found() -> Self {
        Self {
            found: HashSet::new(),
            superseded: Slot::new(HashMap::new()),
            written: Slot::new(HashMap::new()),
        }
    }
}

/// Everything a version-0/1 (symbol-table) file carries that a version-2/3 one
/// does not.
///
/// Its presence *is* the generation switch — [`Hdf5Writer::message_format`]
/// reads nothing else: libhdf5 at `H5F_LIBVER_EARLIEST` writes a version-0/1
/// superblock over version-1 object headers over symbol-table groups. Which
/// groups are symbol tables is the separate question [`SymbolTables`] answers,
/// because a reopen at a newer bound keeps the ones it finds.
///
/// Two things put one here, and only two: reopening a file that already is in
/// that format, and creating one at that bound
/// ([`LegacyFile::created`]). Neither is distinguished afterwards — a file is
/// classic or it is not, and every encoder asks only that.
struct LegacyFile {
    /// The superblock as it was read, or as [`LegacyFile::created`] built it.
    /// The close re-emits it with only the end of file and the root symbol
    /// table entry recomputed: the "K" ranks in particular are recorded
    /// nowhere else, and every node width in the file is derived from them.
    superblock: SuperblockV0V1,
}

impl LegacyFile {
    /// The classic-format state a file created at `H5F_LIBVER_EARLIEST`
    /// starts from.
    ///
    /// A new file has no symbol table on disk to free and none laid out, so
    /// its [`SymbolTables`] starts empty and every group it makes takes that
    /// storage from the bound rather than from what was found.
    ///
    /// The superblock is the one `H5F__super_init` writes at that bound: the
    /// library-default "K" ranks (`H5F_CRT_SYM_LEAF_DEF`,
    /// `HDF5_BTREE_SNODE_IK_DEF`), no free-space info and no driver info. The
    /// root entry's object header address and cached symbol table are stamped
    /// in by [`Hdf5Writer::write_superblock`] once the root group has one;
    /// its name offset is the empty string at the front of every local heap.
    ///
    /// Version 0, not 1: a version-1 superblock exists only to carry a
    /// non-default chunked-storage "K" value (H5Fsuper.c:1150), and this
    /// writer has no property to set one.
    fn created(ctx: FormatContext, base_address: u64) -> Self {
        let btree = BTreeV1Config::default();
        Self {
            superblock: SuperblockV0V1 {
                version: SUPERBLOCK_V0,
                sizeof_offsets: ctx.sizeof_addr,
                sizeof_lengths: ctx.sizeof_size,
                file_consistency_flags: 0,
                sym_leaf_k: btree.sym_leaf_k,
                btree_internal_k: btree.snode_internal_k,
                indexed_storage_k: None,
                base_address,
                superblock_extension_address: UNDEF_ADDR,
                end_of_file_address: 0,
                driver_info_address: UNDEF_ADDR,
                root_symbol_table_entry: SymbolTableEntry {
                    name_offset: 0,
                    obj_header_addr: UNDEF_ADDR,
                    cache: SymbolTableCache::Nothing,
                },
            },
        }
    }
}

/// The superblock extension a reopen found, and the single owner of the one
/// this file's close writes back.
///
/// The extension is external truth: it is where a file records the things its
/// superblock has no field for — non-default v1 B-tree "K" ranks, a driver's
/// settings, the file space strategy and its persisted free-space managers,
/// and the shared object header message table. `H5F__super_ext_write_msg`
/// modifies one message of it and leaves the rest alone, so a close that lays
/// a fresh extension out from what *this writer* models drops everything it
/// does not — and the K ranks are not decoration: a chunked dataset's version-1
/// B-tree nodes are sized from `chunk_internal_k`, so a reader that has lost
/// the message reads the tree at the default rank and fails outright.
///
/// INVARIANT: every message of the extension read is re-emitted by
/// [`Hdf5Writer::write_superblock_extension`], byte for byte, except the
/// shared-message table — the one message naming storage this session lays out
/// afresh, which [`SohmState`] recomputes. Nothing else here is interpreted,
/// so a message this crate does not model survives exactly as a modelled one
/// does.
struct CarriedExtension {
    /// Every block the extension header occupied — chunk 0 and each
    /// continuation it named — freed once the replacement is laid out. Empty
    /// for a file with no extension, and for one whose extension this session
    /// is the first to write. A rewrite re-encodes the whole chain into one
    /// chunk, so freeing only the first would leave the rest as space no
    /// free-space manager records and no object claims.
    superseded: crate::io::object_header_io::HeaderBlocks,
    /// Every message that header held — the shared-message table,
    /// continuations and null padding excepted. The first two are structure
    /// rather than content; the third is free space.
    carried: Vec<crate::io::object_header_io::ExtensionMessage>,
    /// Where [`Hdf5Writer::write_superblock_extension`] put the replacement,
    /// and the only value the superblock's extension address is read from.
    /// `None` until that pass runs, and for a file that needs no extension.
    addr: Slot<Option<u64>>,
}

/// What a reopen learns from a file's free-space managers, split by who owns
/// it: the sections go to the allocator and the rest stays with the writer.
struct ReopenedFreeSpace {
    /// `None` for a file this writer records no free space for.
    state: Option<Box<FileSpaceState>>,
    /// Every section the managers held, each tagged with the manager it came
    /// out of and merged only within it, address-ordered. Empty whenever
    /// `state` is `None`.
    sections: Vec<FreeBlock>,
}

/// The file-space info message this session is responsible for, and the
/// manager blocks it supersedes.
///
/// A file whose message says `persist` records the space its own edits
/// released in one free-space manager per allocation type: a header block
/// (`FSHD`) naming a sections block (`FSSE`) that lists every free region.
/// Nothing else in the file says those regions are free, so a session that
/// rewrites the file without reading them either leaks the space it frees or
/// hands out space a manager still claims.
///
/// Present for a file this writer *created* with non-default file-space
/// properties as well, where there is nothing to read and the message is this
/// session's to write. `None` — the field, not this struct — is the third
/// case: a reopened file whose message this session must not touch, which the
/// carried extension re-emits byte for byte.
///
/// INVARIANT: the sections read are handed to [`FileAllocator`] and tracked
/// there alone, so there is one account of the file's free space and not two.
/// What stays here is only what the allocator has no place for: the message to
/// write, and the managers' own blocks, which are not free space until the
/// close that replaces them frees them.
struct FileSpaceState {
    /// The message, as read or as the creation options declared it. It is the
    /// only place the manager addresses are recorded, so the close that moves
    /// them rewrites this message.
    info: FileSpaceInfoMessage,
    /// The manager blocks themselves — one header, and one sections block per
    /// manager that had any sections. Freed by the close that lays their
    /// replacements out, the rule every other superseded structure follows.
    /// Empty for a created file, which supersedes nothing.
    superseded: Vec<(u64, u64)>,
}

impl FileSpaceState {
    /// Whether this file keeps free-space managers on disk. Both strategies
    /// that have managers do — paged aggregation has the same managers plus a
    /// large one — while the two aggregator-only strategies and
    /// `persist: false` still carry the message with nothing to write into it.
    fn records_free_space(&self) -> bool {
        self.info.persist
            && matches!(
                self.info.strategy,
                FileSpaceStrategy::FsmAggr | FileSpaceStrategy::Page
            )
    }
}

/// One free-space manager that has been given its own two blocks, and the
/// sections it will write into them.
///
/// Produced by
/// [`settle_free_space_managers`](Hdf5Writer::settle_free_space_managers).
/// Both blocks are ordinary allocations out of the same [`FileAllocator`] the
/// rest of the file uses, because upstream's are too:
/// `H5FS_vfd_alloc_hdr_and_section_info_if_needed` calls `H5MF_alloc`
/// (H5FSsection.c:2352, 2406).
struct PlacedManager {
    /// Which of the file's managers this is; its message slot names it in the
    /// file-space info message.
    manager: FreeSpaceManager,
    /// Header block address.
    hdr_addr: u64,
    /// Sections block address.
    sect_addr: u64,
    /// Bytes the sections block occupies. What the header records as both
    /// `sect_size` and `alloc_sect_size`, so an image shorter than the block
    /// is padded rather than reported short.
    sect_size: u64,
    /// The sections this manager records, in serialization order. Filled on
    /// the settling round, once no allocation can change them.
    sections: Vec<FreeSection>,
}

/// The manager header for `sections`, before its own blocks have addresses.
///
/// Every width the section encoding uses comes from here, and the only one
/// that varies with the content is `serial_sections` — it decides how many
/// bytes a per-size run count takes — so sizing a layout and encoding it must
/// go through this one function or the two disagree.
fn manager_header(sections: &[FreeSection]) -> FreeSpaceHeader {
    FreeSpaceHeader {
        client: free_space::CLIENT_FILE,
        total_space: sections.iter().map(|s| s.len).sum(),
        total_sections: sections.len() as u64,
        // Every class the file client registers is serializable; only a
        // fractal heap's manager has ghost sections.
        serial_sections: sections.len() as u64,
        ghost_sections: 0,
        nclasses: free_space::FILE_SECT_CLASSES,
        shrink_percent: free_space::SHRINK_PERCENT,
        expand_percent: free_space::EXPAND_PERCENT,
        max_sect_addr: free_space::SEC2_MAX_SECT_ADDR,
        max_sect_size: free_space::SEC2_MAXADDR,
        sect_addr: UNDEF_ADDR,
        sect_size: 0,
        alloc_sect_size: 0,
    }
}

impl Default for CarriedExtension {
    /// What a file with no extension carries: nothing to free, nothing to
    /// re-emit, and no address until a shared-message table gives it one.
    fn default() -> Self {
        Self {
            superseded: Vec::new(),
            carried: Vec::new(),
            addr: Slot::new(None),
        }
    }
}

/// Where a file's superblock version comes from — the two cases libhdf5 keeps
/// strictly apart, and this writer's single source for the version it writes
/// back.
///
/// INVARIANT: reopening a file never changes its superblock version.
///
/// libhdf5 splits the same way. `H5F__super_init` is the only place a version
/// is *decided* — content first, then `MAX(super_vers,
/// HDF5_superblock_ver_bounds[low_bound])` (H5Fsuper.c:1128-1154).
/// `H5F__super_read` never recomputes one. Nor does it bound anything by it:
/// the structures a session appends are written at the bound the caller
/// named, or the writer's default, whatever version the superblock has.
/// libhdf5 1.14 raised a reopened file's low bound to the row its superblock
/// version belongs to; libhdf5 2.0 dropped that (HDFGroup/hdf5#4939), and the
/// one raise left is SWMR write access, to `H5F_LIBVER_V110`
/// (H5Fsuper.c:453), which [`reject_swmr`](Hdf5Writer::reject_swmr) asks of
/// the caller instead. One direction only: the bound decides a created
/// file's version, the version never decides the bound.
///
/// Two variants rather than one number with a rule attached, because the
/// number means different things on the two paths — a floor to raise on the
/// create path, a fixed value on the reopen path — and a single field would
/// have every reader re-derive which.
#[derive(Debug, Clone, Copy)]
enum SuperblockVersion {
    /// A file this writer created. The version its creation options start
    /// from, which [`superblock_version_for`](Hdf5Writer::superblock_version_for)
    /// raises to what the content and the named bound need.
    Chosen(u8),
    /// A file this writer reopened: the version already in the file, written
    /// back unchanged. `Existing(0..=1)` and `Hdf5Writer::legacy` say the same
    /// thing from two directions and cannot disagree: `open_append_with_locking`
    /// builds the `LegacyFile` from exactly those versions.
    Existing(u8),
}

/// A registry entry that has held some name.
///
/// Datasets, groups and committed datatypes keep stable indices — their
/// registries only grow, deletion being a flag — so the index can name the
/// exact entry. The link registries shrink as links are unlinked, and a
/// link's path is derived from its parent group's current name, so for those
/// the index records only that the kind once claimed the name and the (short)
/// list itself answers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NameHit {
    Dataset(usize),
    Group(usize),
    Datatype(usize),
    HardLink,
    SymbolicLink,
    PreservedLink,
}

/// Which names the file model already holds, so creating an object does not
/// have to walk every registry to find out.
///
/// INVARIANT: while `map` is `Some`, every name a registry entry currently
/// holds has an entry in `map` covering that entry. The converse is not
/// required: a hit whose object was since deleted, or whose name has since
/// changed, stays in the map and is filtered out by
/// [`Hdf5Writer::name_holder`], which re-runs the very predicates the linear
/// scan used. The index may therefore answer "maybe", never "free" for a name
/// that is taken.
///
/// MUST NOT: no code may give a registry entry a name, or move the path a
/// link is emitted under, without either registering the new name through
/// [`Hdf5Writer::register_name`] or dropping the index through
/// [`Hdf5Writer::forget_name_index`]. State a constructor puts straight into
/// the registries needs neither — `map` starts `None`, and the first query
/// builds it from the registries as they then stand.
struct NameIndex {
    map: Option<HashMap<String, Vec<NameHit>>>,
    /// Bumped whenever the registries move under a build in flight, so that
    /// build's result is discarded instead of being installed stale.
    epoch: u64,
}

impl NameIndex {
    fn new() -> Self {
        NameIndex {
            map: None,
            epoch: 0,
        }
    }

    /// Record that `hit` holds `name`. With no map built there is nothing to
    /// record, but the registries have moved, so any build in flight is
    /// invalidated rather than trusted.
    fn insert(&mut self, name: &str, hit: NameHit) {
        match self.map.as_mut() {
            None => self.epoch += 1,
            Some(map) => {
                let hits = map.entry(name.to_string()).or_default();
                if !hits.contains(&hit) {
                    hits.push(hit);
                }
            }
        }
    }

    /// Throw the index away: the next query rebuilds it from the registries.
    fn forget(&mut self) {
        self.map = None;
        self.epoch += 1;
    }
}

/// HDF5 file writer.
///
/// Usage:
/// 1. `Hdf5Writer::create(path)` to create a new file.
/// 2. `create_dataset(name, datatype, dims)` to define datasets.
/// 3. `write_dataset_raw(index, data)` to write raw data.
/// 4. `close()` to finalize the file (writes superblock, headers, etc.).
pub struct Hdf5Writer {
    handle: FileHandle,
    allocator: FileAllocator,
    ctx: FormatContext,
    /// Dataset registry. The outer [`Slot`] guards the spine (push on create,
    /// index/clone on access) and is held only briefly; each [`DatasetRef`]
    /// carries one dataset's metadata behind its own lock. A writer clones
    /// the `DatasetRef` out (releasing this lock) before doing the long
    /// per-dataset work, so a create never blocks an in-flight write.
    pub(crate) datasets: Slot<Vec<DatasetRef>>,
    /// Group registry, same shape as [`Self::datasets`].
    pub(crate) groups: Slot<Vec<GroupRef>>,
    /// User-created hard links (additional names for existing objects),
    /// resolved and emitted during finalize.
    pub(crate) hard_links: Slot<Vec<HardLink>>,
    /// User-created soft and external links. Held apart from
    /// [`Self::hard_links`] because they name a path rather than an object:
    /// nothing resolves them, and no object's reference count counts them.
    pub(crate) symbolic_links: Slot<Vec<SymbolicLink>>,
    /// Datatypes committed this session, each an object of its own; see
    /// [`CommittedDatatype`].
    pub(crate) committed_datatypes: Slot<Vec<CommittedDatatype>>,
    /// Links a reopened file held that this writer cannot express, carried
    /// through every header rewrite by their encoded bytes. Always empty for
    /// a freshly created file; see [`PreservedLink`].
    pub(crate) preserved_links: Slot<Vec<PreservedLink>>,
    /// Which names the registries above already hold; see [`NameIndex`].
    /// Boxed so this side table costs the writer one pointer: inline, its
    /// map shifted every field after it and cost the attribute path ~5%.
    name_index: Slot<Box<NameIndex>>,
    /// Attributes attached to the root group (file-level attributes).
    pub(crate) root_attributes: Slot<Vec<crate::format::messages::attribute::AttributeEntry>>,
    /// Serializes object creation so name-uniqueness check and registry insert
    /// happen atomically.
    ///
    /// INVARIANT: no two emitted links share a full-path name. Under
    /// `threadsafe`, create methods run on the shared read guard, so without
    /// this gate two threads could both pass the duplicate-name check (which
    /// snapshots a registry and drops its lock) and both push, writing an
    /// invalid HDF5 file with two same-named links. A create holds this lock
    /// across its check *and* its push; the streaming write path never takes
    /// it, so writes to existing datasets stay fully concurrent. It is the
    /// outermost lock a create acquires (create_lock → spine → slot), and no
    /// write path takes it, so it cannot deadlock with the registry locks.
    pub(crate) create_lock: Slot<()>,
    /// The low `H5Pset_libver_bounds` bound the *caller named*, or `None`
    /// when none was: the oldest libhdf5 the objects this writer creates must
    /// stay readable by. It is the one switch the version-bearing messages
    /// read — the datatype message version (`H5O_dtype_ver_bounds`), the data
    /// layout message version (`H5O_layout_ver_bounds`) and with it the chunk
    /// index, and the superblock floor (`HDF5_superblock_ver_bounds`) of a
    /// file this writer creates.
    ///
    /// `None` is not `Some(Earliest)`. No single libhdf5 bound describes this
    /// crate's default file: it takes the earliest row of the datatype and
    /// superblock tables (version-1 datatypes, a version-2 superblock raised
    /// to 3 only by what the content needs) over the v1.10 chunk indexes,
    /// which is the `H5F_LIBVER_V110` row of the layout table. Naming a bound
    /// asks for one whole libhdf5 generation instead, so the two cannot share
    /// a field.
    ///
    /// Nothing reads this directly:
    /// [`session_libver`](Hdf5Writer::session_libver) is the only reader, and
    /// it is where `None` becomes the default of the family asking, the same
    /// on a created file and a reopened one: the superblock a reopened file
    /// already has says nothing about the bound (see [`SuperblockVersion`]).
    libver: Option<LibverBound>,
    closed: bool,
    /// Set once `finalize_for_swmr` has published a readable file.
    ///
    /// A SWMR reader may hold a chunk index that still points at a block this
    /// writer has since replaced, so from that point on a relocated chunk's
    /// old block is kept rather than released for reuse — the same rule as
    /// libhdf5's `H5D__chunk_file_alloc`, which skips `H5MF_xfree` under
    /// `H5F_ACC_SWMR_WRITE`.
    swmr_active: bool,
    /// Collections with free space — libhdf5's `f->shared->cwfs` list. A
    /// vlen insert fills these partially-filled collection blocks before
    /// creating a new one, so many small writes share 4096-byte blocks
    /// instead of each taking their own. Entries hold `(addr, block size,
    /// free bytes)` hints; the block on disk stays the single truth for
    /// contents, and only the two functions that rewrite collection blocks
    /// ([`insert_vlen_objects`](Self::insert_vlen_objects) and
    /// [`release_vlen_references`](Self::release_vlen_references)) may
    /// update this list. In-memory only, like the allocator's free list:
    /// a reopened file's free space is rediscovered as releases touch its
    /// collections. Capped at [`H5HG_NCWFS`] entries.
    cwfs: Slot<Vec<CwfsEntry>>,
    /// Address of the root group object header (set after first finalize).
    root_group_addr: Option<u64>,
    /// Size of the encoded root group object header (for in-place rewrites).
    /// The on-disk root header block a reopen found, `(addr, len)`, so
    /// finalize can free the block its rewrite supersedes.
    superseded_root_header: crate::io::object_header_io::HeaderBlocks,
    /// Where this file's superblock version comes from. The single owner of
    /// the reopen invariant — see [`SuperblockVersion`] and
    /// [`superblock_version_for`](Self::superblock_version_for).
    superblock_version: SuperblockVersion,
    /// Objects whose attributes this finalize spilled to dense storage, and
    /// the `Attribute Info` message naming what was written for each.
    ///
    /// INVARIANT: an entry exists here only after every block of that
    /// object's heap and name index is on disk, and only
    /// [`prepare_dense_attributes`](Self::prepare_dense_attributes) may add
    /// one. `emit_attributes` reads it and never builds — a header is sized
    /// and then written by two separate `build_*_header` calls, so a build
    /// that allocated would allocate twice and leave the sized-for blocks
    /// stranded.
    dense_attributes: Slot<HashMap<AttrScope, AttributeInfoMessage>>,
    /// Each object's attribute set as `finalize_for_swmr` published it,
    /// references resolved. A change after `start_swmr` is committed at
    /// close, so until then a header rewrite carries this set, not the
    /// current one, and the dense storage built for it is the storage that
    /// header names.
    swmr_published_attrs: Slot<HashMap<AttrScope, Vec<AttributeEntry>>>,
    /// Groups whose links this finalize spilled to dense storage, and the
    /// `Link Info` message naming what was written for each.
    ///
    /// INVARIANT: an entry exists here only after every block of that group's
    /// heap and name index is on disk, and only
    /// [`prepare_dense_links`](Self::prepare_dense_links) may add one.
    dense_links: Slot<HashMap<LinkScope, LinkInfoMessage>>,
    /// The dense storage the reopened object headers already name — the heaps
    /// and indices this session's rewrites and deletes supersede.
    ///
    /// `None` for a file this session created: every block such a file will
    /// hold was allocated here, so there is nothing on disk to supersede and
    /// nothing to allocate for the bookkeeping either.
    ///
    /// INVARIANT: every entry is freed exactly once, by
    /// [`release_superseded_dense_attrs`](Self::release_superseded_dense_attrs)
    /// or [`release_superseded_dense_links`](Self::release_superseded_dense_links),
    /// which remove it as they free. Nothing else may remove one: an entry
    /// that leaves without reaching the allocator is a leaked heap, and one
    /// that reaches it twice hands the same blocks to two objects.
    superseded_dense: Slot<Option<Box<SupersededDense>>>,
    /// The creation-order policy in force: whether an object created from
    /// now on records creation order for its links and its attributes. The
    /// h5py `track_order` analogue; see
    /// [`set_track_order`](Self::set_track_order). Each object captures this
    /// at creation, so changing it never rewrites an object already made.
    track_order: TrackOrder,
    /// Whether an object created from now on records the times its header can
    /// hold — `H5Pset_obj_track_times`, whose default is on
    /// (`H5O_CRT_OHDR_FLAGS_DEF` is `H5O_HDR_STORE_TIMES`, H5Opkg.h:74).
    /// Captured by each object at creation for the same reason
    /// [`track_order`](Self::track_order) is: it belongs to the creation
    /// property list, so a later change must not rewrite an object already
    /// made.
    track_times: bool,
    /// The root group's own captured policy. The root is created with the
    /// file, so its value comes from
    /// [`create_with_options`](Self::create_with_options) — or, on reopen,
    /// from the header already on disk.
    root_track_order: TrackOrder,
    /// The root group's stored times, on the same terms as
    /// [`GroupInfo::times`]: whatever a reopened file's root header had, and
    /// `None` for a file this writer created.
    root_times: Option<ObjectTimes>,
    /// Hands out the creation sequence numbers that order a group's links.
    next_creation_seq: Slot<u64>,
    /// Object-reference elements waiting for their target's object header
    /// address, which only exists once finalize has placed every header.
    pending_object_references: Slot<Vec<PendingObjectReference>>,
    /// Heap-backed reference objects waiting for the same address — the
    /// pre-1.12 region form and every 1.12 form whose element is a blob id.
    pending_heap_references: Slot<Vec<PendingHeapReference>>,
    /// What each object-reference attribute's value *means*, so
    /// [`object_attributes`](Hdf5Writer::object_attributes) can say it in
    /// addresses every time an object header is built.
    attribute_references: Slot<Vec<AttributeReferenceValue>>,
    /// Set when this file is in the classic (version-0/1 superblock) format,
    /// whether it was reopened in it or created at `H5F_LIBVER_EARLIEST`.
    /// See [`LegacyFile`]; [`is_legacy`](Self::is_legacy) is the only reader
    /// of whether it is there.
    legacy: Option<Box<LegacyFile>>,
    /// Which groups keep their links in a symbol table, and the storage each
    /// of them has. Empty for a file whose groups all store links in messages;
    /// see [`SymbolTables`], which owns the question.
    symbol_tables: SymbolTables,
    /// The v1 B-tree "K" ranks every node width in this file is derived from,
    /// after the superblock extension has had its say. A property of the file
    /// rather than of its generation: a version-2 superblock records no ranks
    /// of its own but its extension may, and a rewrite that used the library
    /// defaults there would write nodes of the wrong width.
    /// [`btree_v1_config`](Hdf5Writer::btree_v1_config) is the only reader.
    btree: BTreeV1Config,
    /// The superblock extension this file carries, and where the replacement
    /// went; see [`CarriedExtension`].
    extension: Box<CarriedExtension>,
    /// The free-space managers a reopened `persist: true` file carries; see
    /// [`FileSpaceState`]. `None` for every other file — one with no
    /// file-space info message, one that does not persist, one under paged
    /// aggregation, and every file this session created — and those files get
    /// no free-space manager written either.
    free_space: Option<Box<FileSpaceState>>,
    /// The file's shared-message indexes, when it was created with any.
    /// `None` — the default — is a file with no shared-message table, where
    /// [`share_message`](Self::share_message) is the identity.
    sohm: Option<Box<SohmState>>,
    /// The directory holding this HDF5 file, resolved once when it was opened
    /// — libhdf5's `H5F_t::extpath`, and the same value the read side keeps.
    /// External raw-data file names are joined against it when
    /// `HDF5_EXTFILE_PREFIX` names `${ORIGIN}`, so a write and a later read of
    /// the same dataset must resolve a relative name identically; capturing it
    /// at open time rather than reading the process's current directory per
    /// write is what makes that hold.
    source_dir: PathBuf,
    path: PathBuf,
}

/// A file's shared object header messages, from creation to the table on disk.
///
/// INVARIANT: a message body reaches the file either literally or as a pointer
/// to exactly one heap object, never both, and the reference count of that
/// object is the number of headers that hold the pointer.
/// [`share_message`](Hdf5Writer::share_message) is the only place a body is
/// offered to an index, and
/// [`prepare_shared_messages`](Hdf5Writer::prepare_shared_messages) is the
/// only place the phase changes — so counting and substituting are two passes
/// over the same call site rather than two pieces of logic that must agree.
struct SohmState {
    /// The indexes the file was created with, in table order.
    indexes: Vec<SohmIndexSpec>,
    /// What `share_message` does to an eligible message right now.
    phase: Slot<SohmPhase>,
    /// Address of the master table this session laid out, once it has one.
    /// Also the once-only latch on the layout: a second finalize keeps the
    /// table the first one published, and
    /// [`Hdf5Writer::write_superblock_extension`] reads it to name that table
    /// in the extension.
    table_addr: Slot<Option<u64>>,
    /// The blocks the table a reopen found occupies — the master table and
    /// each index's heap and index structure — taken by the finalize that
    /// replaces them. Empty for a file this session created.
    ///
    /// The table is laid out whole from the whole message set, so a reopen
    /// replaces it rather than inserting into it, and every header holding a
    /// pointer into the old one is rewritten in the same finalize
    /// ([`Hdf5Writer::rebuilds_shared_messages`]).
    superseded: Slot<Vec<(u64, u64)>>,
}

/// The passes `share_message` runs in, and the state between them.
enum SohmPhase {
    /// Outside a finalize: every message stays literal.
    Idle,
    /// Measuring headers, before the bodies they will hold are final. A
    /// shareable message answers at the width of a heap pointer over a heap
    /// object that does not exist yet, which is the width the one it ends up
    /// pointing at has: a `H5O_shared_t` in heap form is the same size
    /// whatever it names. Nothing this pass produces is written — it exists so
    /// [`allocate_object_headers`](Hdf5Writer::allocate_object_headers) can
    /// reserve a block for a header whose messages are shared before the
    /// content phase has decided which heap object each one shares.
    ///
    /// The set is [`FirstCopies`], and it is why this pass has state at all:
    /// a message left literal is *wider* than a pointer, so a header can only
    /// be measured by making the same first-copy decision the substituting
    /// pass will make.
    Predict(FirstCopies),
    /// Counting the bodies the file will share. Messages still go in
    /// literally, so nothing this pass builds is written.
    Collect(SohmCollector),
    /// Substituting. A body the collect pass never saw stays literal, which
    /// is a valid file: the record it would have shared simply keeps a
    /// reference count one higher than the pointers that reach it.
    Resolve {
        /// Heap ID per body, from the table this finalize laid out.
        ids: HashMap<(u8, Vec<u8>), [u8; SOHM_HEAP_ID_LEN]>,
        /// The first copies this pass has already handed out; see
        /// [`FirstCopies`].
        first: FirstCopies,
    },
}

/// The bodies a pass has already left literal in the header that offered them
/// first (`H5SM_IN_OH`, H5SM.c:1400-1417).
///
/// INVARIANT: the three passes walk the same object headers in the same order
/// — [`allocate_object_headers`](Hdf5Writer::allocate_object_headers),
/// [`prepare_shared_messages`](Hdf5Writer::prepare_shared_messages) and
/// [`write_object_headers`](Hdf5Writer::write_object_headers) each build every
/// dataset in `datasets` order, then every group, then the root — so "the
/// header that offered this body first" is the same header in all three. Each
/// pass keeps its own set rather than sharing one, so a pass that does not run
/// cannot leave a stale decision behind for the next one. A divergence would
/// make a header wider than the block reserved for it, which
/// [`check_header_size`] refuses rather than writing.
type FirstCopies = std::collections::HashSet<(u8, Vec<u8>)>;

/// The object header a message is being written into — `H5SM_try_share`'s
/// `open_oh` argument, which is what decides whether a first copy has a header
/// to stay literal in at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShareOwner {
    /// `H5SM_try_share(f, NULL, ...)`: the message belongs to no object header
    /// of its own. An attribute's datatype and dataspace are offered this way
    /// (H5Aint.c:375-377) — they live inside the attribute's body, so there is
    /// no header message for a record to name and the body goes to the heap on
    /// first use however shareable its class is.
    Detached,
    /// `H5SM_try_share(f, oh, ...)`: the message is a message of the object
    /// header at this address (`H5O__msg_alloc`, H5Omessage.c:1735).
    Header(u64),
}

impl SohmState {
    /// A file's indexes, plus the blocks of the table they were read out of
    /// when the file was reopened (empty when it was created this session).
    fn new(indexes: Vec<SohmIndexSpec>, superseded: Vec<(u64, u64)>) -> Self {
        Self {
            indexes,
            phase: Slot::new(SohmPhase::Idle),
            table_addr: Slot::new(None),
            superseded: Slot::new(superseded),
        }
    }

    /// The index that would take a `msg_type` message of `body_len` bytes,
    /// as `H5SM_try_share` resolves one: the first index whose type mask
    /// covers the class, and then only if the message reaches that index's
    /// minimum. A message too small for its index is not offered to another —
    /// `H5SM__get_index` picks by type alone and the size check comes after.
    fn index_for(&self, msg_type: u8, body_len: usize) -> Option<usize> {
        let flag = type_flag(msg_type)?;
        let (at, spec) = self
            .indexes
            .iter()
            .enumerate()
            .find(|(_, spec)| spec.mesg_types & flag != 0)?;
        (body_len as u64 >= u64::from(spec.min_mesg_size)).then_some(at)
    }

    /// Whether any index takes attribute messages, which is what makes the
    /// file record message creation indices — `H5SM_init` sets
    /// `store_msg_crt_idx` on exactly this condition (H5SM.c:220).
    fn shares_attributes(&self) -> bool {
        let Some(flag) = type_flag(MSG_ATTRIBUTE) else {
            return false;
        };
        self.indexes.iter().any(|spec| spec.mesg_types & flag != 0)
    }
}

/// What decides whether two offers are the same shared message: the class,
/// the bytes, and the messages the bytes will end up pointing at.
type CollectedKey = (u8, Vec<u8>, Vec<NestedShare>);

/// The shareable message bodies of one collect pass, in first-seen order.
struct SohmCollector {
    /// Per index, its bodies with the number of headers holding each.
    messages: Vec<Vec<SharedMessage>>,
    /// Where a body sits: `(index, position in that index's messages)`, keyed
    /// by everything that decides what will be stored — the class, the bytes,
    /// and the messages the bytes will end up pointing at.
    seen: HashMap<CollectedKey, (usize, usize)>,
}

impl SohmCollector {
    fn new(nindexes: usize) -> Self {
        Self {
            messages: vec![Vec::new(); nindexes],
            seen: HashMap::new(),
        }
    }

    /// Count one message against `index`, adding the body the first time it
    /// is seen, and say whether that body is new.
    ///
    /// `ohdr` is the header this offer would leave the body literal in when it
    /// is the first — `None` when the class cannot be shared in an object
    /// header or the offer names none. It is recorded only for a first copy:
    /// once a body is in the heap, later offers of it are pointers whatever
    /// header they come from.
    ///
    /// Two bodies are the same message only if their nesting agrees as well:
    /// the heap IDs a nesting body will hold are still zero here, so two
    /// attributes that differ only in their datatype are the same bytes at
    /// this point and different bytes on disk.
    fn record(
        &mut self,
        index: usize,
        msg_type: u8,
        body: &[u8],
        nested: &[NestedShare],
        ohdr: Option<u64>,
    ) -> bool {
        let key = (msg_type, body.to_vec(), nested.to_vec());
        match self.seen.get(&key) {
            Some(&(at, pos)) => {
                self.messages[at][pos].ref_count += 1;
                false
            }
            None => {
                let pos = self.messages[index].len();
                self.messages[index].push(SharedMessage {
                    msg_type,
                    body: body.to_vec(),
                    nested: nested.to_vec(),
                    ref_count: 1,
                    ohdr_addr: ohdr,
                });
                self.seen.insert(key, (index, pos));
                true
            }
        }
    }

    /// Give back the reference [`record`](Self::record) took for a body whose
    /// container turned out to be a copy of one already here.
    ///
    /// A body reached only through a shared container is referenced once per
    /// container *record*, not once per object that has one: the pointer to
    /// it lives in the container's heap object, which exists once however
    /// many headers name it. `H5O__attr_create` reaches the same count from
    /// the other side, by building each attribute's components shared and
    /// then calling `H5O__attr_delete` — which decrements exactly the
    /// datatype and dataspace (H5Oattr.c:568-585) — whenever the attribute it
    /// built was not the first copy (H5Oattribute.c:331-366).
    fn release(&mut self, msg_type: u8, body: &[u8]) {
        if let Some(&(at, pos)) = self.seen.get(&(msg_type, body.to_vec(), Vec::new())) {
            let count = &mut self.messages[at][pos].ref_count;
            *count = count.saturating_sub(1);
        }
    }
}

/// The file-creation properties a brand-new file is made with.
///
/// libhdf5 splits these across the file creation and file access property
/// lists (`H5Pset_userblock`, `H5Pset_link_creation_order`,
/// `H5Pset_libver_bounds`, the locking property); what they have in common is
/// that they are read once, when the file is created, and cannot be changed
/// afterwards without rewriting it. Options that *can* change mid-session —
/// the bound for objects created later, the creation-order policy for later
/// objects — have their own setters.
#[derive(Debug, Clone, Copy, Default)]
pub struct FileCreateOptions {
    /// OS-level locking policy for the new file.
    pub locking: crate::io::locking::FileLocking,
    /// Creation-order policy for the root group, and the default for every
    /// object created afterwards; see [`Hdf5Writer::set_track_order`].
    pub track_order: bool,
    /// Time-tracking policy for the root group, and the default for every
    /// object created afterwards; see [`Hdf5Writer::set_track_times`].
    pub track_times: bool,
    /// The file's low library-version bound (`H5Pset_libver_bounds`'s `low`),
    /// or `None` when the caller named none.
    ///
    /// The distinction is not decoration. `Some(LibverBound::Earliest)` is a
    /// request for the format libhdf5 writes at `H5F_LIBVER_EARLIEST` — a
    /// version-0 superblock over symbol-table groups and version-1 object
    /// headers, which is what [`ObjectFormat::Legacy`] encodes. `None` keeps
    /// what this crate has always written for a file whose creator said
    /// nothing: the version-2 superblock and link-message groups of the v1.8
    /// format, with the earliest bound's message versions where they can
    /// express the content. That combination is this crate's own, not one
    /// libhdf5 writes, so it cannot be spelled as a bound.
    pub libver: Option<LibverBound>,
    /// Bytes reserved in front of the superblock for the application's own
    /// use (`H5Pset_userblock`). Zero, the default, places the superblock at
    /// offset 0; otherwise a power of two of at least
    /// [`MIN_USERBLOCK`] bytes, since a reader finds the
    /// superblock by doubling its search offset from there.
    pub userblock: u64,
    /// Shared object header message indexes; see [`SharedMessageConfig`].
    pub shared_messages: SharedMessageConfig,
    /// How the file manages its own space; see [`FileSpaceConfig`].
    pub file_space: FileSpaceConfig,
}

/// The file-space handling properties a new file is created with — the three
/// arguments of `H5Pset_file_space_strategy` and the one of
/// `H5Pset_file_space_page_size`.
///
/// The four together are what `H5F__super_init` compares against the library
/// defaults to decide whether the file needs a file-space info message at all
/// (H5Fsuper.c:1092-1097), which is why the page size belongs here even though
/// only paged aggregation allocates by it: a file that names a page size and
/// nothing else still carries the message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileSpaceConfig {
    /// `H5F_fspace_strategy_t`.
    pub strategy: FileSpaceStrategy,
    /// Whether the free-space managers are written to the file on close.
    pub persist: bool,
    /// The smallest section a manager records; a block freed below it is
    /// space the file leaks rather than tracks.
    pub threshold: u64,
    /// `H5Pset_file_space_page_size`: the file-space page every allocation of
    /// a paged file is shaped by, and the value the message carries whatever
    /// the strategy.
    pub page_size: u64,
}

impl Default for FileSpaceConfig {
    /// `H5F_FILE_SPACE_STRATEGY_DEF`, `H5F_FREE_SPACE_PERSIST_DEF`,
    /// `H5F_FREE_SPACE_THRESHOLD_DEF` and `H5F_FILE_SPACE_PAGE_SIZE_DEF`
    /// (H5Fprivate.h:326-336).
    fn default() -> Self {
        Self {
            strategy: FileSpaceStrategy::FsmAggr,
            persist: false,
            threshold: 1,
            page_size: DEFAULT_FILE_SPACE_PAGE_SIZE,
        }
    }
}

impl FileSpaceConfig {
    /// The properties as `H5P__set_file_space_strategy` (H5Pfcpl.c:1176)
    /// stores them: `persist` and `threshold` are set only for the two
    /// strategies that have free-space managers to persist, and keep their
    /// defaults for the two that do not.
    pub fn new(strategy: FileSpaceStrategy, persist: bool, threshold: u64) -> Self {
        let uses_managers = matches!(
            strategy,
            FileSpaceStrategy::FsmAggr | FileSpaceStrategy::Page
        );
        Self {
            strategy,
            persist: uses_managers && persist,
            threshold: if uses_managers {
                threshold
            } else {
                Self::default().threshold
            },
            ..Self::default()
        }
    }

    /// `H5Pset_file_space_page_size`, the fourth file-space property and the
    /// one libhdf5 sets on its own call.
    ///
    /// Independent of the strategy, as upstream is: the value reaches the
    /// file-space info message whatever the strategy is, and only paged
    /// aggregation allocates by it. Out-of-range sizes are refused where the
    /// file is created ([`validate`](Self::validate)) rather than here, so a
    /// builder chain stays a builder chain.
    pub fn with_page_size(mut self, page_size: u64) -> Self {
        self.page_size = page_size;
        self
    }

    /// Whether the file has to say any of this on disk. `H5F__super_init`
    /// writes the file-space info message only for a file that differs from
    /// the library defaults in one of the four properties (H5Fsuper.c:1092),
    /// and raises such a file's superblock to version 2 so it has an
    /// extension to write it into (H5Fsuper.c:1144).
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Refuse what this writer cannot make. `H5Pset_file_space_strategy`
    /// itself only refuses a strategy outside the enum (H5Pfcpl.c:1223), and
    /// `H5Pset_file_space_page_size` a page size outside `[512, 1 GiB]`
    /// (H5Pfcpl.c:1389-1393) — no power of two required, only the bounds.
    fn validate(&self) -> IoResult<()> {
        if !(PAGE_SIZE_MIN..=PAGE_SIZE_MAX).contains(&self.page_size) {
            return Err(crate::io::IoError::InvalidState(format!(
                "a file-space page size is between {PAGE_SIZE_MIN} bytes and \
                 {PAGE_SIZE_MAX}, not {}",
                self.page_size
            )));
        }
        match self.strategy {
            FileSpaceStrategy::FsmAggr
            | FileSpaceStrategy::Aggr
            | FileSpaceStrategy::None
            | FileSpaceStrategy::Page => Ok(()),
            FileSpaceStrategy::Unknown(b) => Err(crate::io::IoError::InvalidState(format!(
                "invalid file-space strategy {b}"
            ))),
        }
    }

    /// The message a created file carries, before anything is allocated:
    /// every manager address undefined and no end-of-allocation recorded,
    /// which is what `H5F__super_init` writes (H5Fsuper.c:1369-1382).
    fn message(&self) -> FileSpaceInfoMessage {
        FileSpaceInfoMessage {
            // `H5O_fsinfo_set_version` starts at version 1 and only ever
            // raises it, so a created file never carries the version-0 form
            // however low its version bounds are.
            version: 1,
            strategy: self.strategy,
            persist: self.persist,
            threshold: self.threshold,
            page_size: self.page_size,
            pgend_meta_thres: 0,
            eoa_pre_fsm_fsalloc: UNDEF_ADDR,
            fs_addr: vec![UNDEF_ADDR; FS_ADDR_COUNT_V1],
        }
    }
}

/// The shared object header message indexes a new file is created with.
///
/// libhdf5 sets these with three calls on the file creation property list:
/// `H5Pset_shared_mesg_nindexes` fixes how many indexes there are,
/// `H5Pset_shared_mesg_index` gives each one the message types it covers and
/// the smallest message it will take, and `H5Pset_shared_mesg_phase_change`
/// sets the list/B-tree thresholds for all of them at once. The default —
/// no indexes — is a file with no shared-message table, which is what every
/// file this crate wrote before the option existed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SharedMessageConfig {
    /// Indexes in table order; only the first `count` are in use.
    indexes: [SohmIndexSpec; MAX_SOHM_INDEXES],
    /// How many indexes the caller asked for. Kept even when it is more than
    /// the array holds, so file creation can refuse the count the way
    /// `H5Pset_shared_mesg_nindexes` does rather than silently drop indexes.
    count: usize,
}

impl Default for SharedMessageConfig {
    fn default() -> Self {
        Self {
            indexes: [SohmIndexSpec {
                mesg_types: 0,
                min_mesg_size: 0,
                list_max: DEFAULT_SOHM_LIST_MAX,
                btree_min: DEFAULT_SOHM_BTREE_MIN,
            }; MAX_SOHM_INDEXES],
            count: 0,
        }
    }
}

impl SharedMessageConfig {
    /// One index per `(mesg_types, min_mesg_size)` pair — the arguments
    /// `H5Pset_shared_mesg_index` takes, where `mesg_types` is the bit mask
    /// [`type_flag`](crate::format::sohm::type_flag) builds — with the
    /// file-wide phase change `H5Pset_shared_mesg_phase_change` sets: above
    /// `list_max` an index is a v2 B-tree, below `btree_min` it is a list
    /// again, and `list_max == 0` makes it a B-tree from its first message.
    ///
    /// Nothing is validated here; [`Hdf5Writer::create_with_options`] refuses
    /// a configuration libhdf5 would refuse, so an invalid one is reported
    /// where the file is made rather than where the value is typed.
    pub fn new(indexes: &[(u16, u32)], list_max: u16, btree_min: u16) -> Self {
        let mut config = Self {
            count: indexes.len(),
            ..Self::default()
        };
        for (slot, &(mesg_types, min_mesg_size)) in config.indexes.iter_mut().zip(indexes) {
            *slot = SohmIndexSpec {
                mesg_types,
                min_mesg_size,
                list_max,
                btree_min,
            };
        }
        config
    }

    /// The indexes in use, in table order.
    pub(crate) fn specs(&self) -> &[SohmIndexSpec] {
        &self.indexes[..self.count.min(MAX_SOHM_INDEXES)]
    }

    /// Refuse a configuration `H5Pset_shared_mesg_nindexes` or
    /// `H5Pset_shared_mesg_phase_change` would refuse.
    fn validate(&self) -> IoResult<()> {
        if self.count > MAX_SOHM_INDEXES {
            return Err(crate::io::IoError::InvalidState(format!(
                "a file may declare at most {MAX_SOHM_INDEXES} shared-message \
                 indexes, not {}",
                self.count
            )));
        }
        for spec in self.specs() {
            // The two thresholds must not overlap, or an index would convert
            // back and forth on every insert.
            if u32::from(spec.btree_min) > u32::from(spec.list_max) + 1 {
                return Err(crate::io::IoError::InvalidState(format!(
                    "shared-message phase change needs btree_min ({}) at most one \
                     past list_max ({}), or an index converts on every insert",
                    spec.btree_min, spec.list_max
                )));
            }
            if spec.mesg_types == 0 {
                return Err(crate::io::IoError::InvalidState(
                    "a shared-message index covering no message type would never \
                     be used; give it a type mask or drop it"
                        .into(),
                ));
            }
        }
        Ok(())
    }
}

/// One object-reference element written before its value could be known.
///
/// An `H5R_OBJECT1` element is the target's object header address, and
/// addresses are assigned during finalize, so a write records the target by
/// path here and [`Hdf5Writer::write_object_reference_values`] puts the address
/// down once every header has one.
pub(crate) struct PendingObjectReference {
    /// Dataset holding the element.
    dataset: usize,
    /// Element index within that dataset.
    element: u64,
    /// Path of the object the element names; `/` is the root group.
    target: String,
}

/// One heap-backed reference object written before its target's address could
/// be known.
///
/// The *element* of a `H5R_DATASET_REGION1`, and of every 1.12 reference whose
/// encoding does not fit inline, is final at write time — it is the global-heap
/// id of the object the write inserted. What waits is the `sizeof_addr` bytes
/// of that heap object holding the target's object header address, which
/// [`Hdf5Writer::write_heap_reference_values`] stamps in.
pub(crate) struct PendingHeapReference {
    /// Address of the global-heap collection holding the object.
    collection: u64,
    /// The object's index within that collection.
    index: u16,
    /// Where the target's token sits inside that object. The pre-1.12 region
    /// form leads with it (`H5R__encode_token_region_compat`); every 1.12 form
    /// puts the token's length byte first (`H5R__encode_obj_token`).
    token_offset: usize,
    /// What the reference names, and how strictly its path must resolve.
    target: PendingHeapTarget,
}

/// What the path of a heap-backed reference must resolve to.
///
/// The two rules `H5R` applies: a region reference names a *dataset*, since
/// `H5Rcreate_region` takes one dataset's dataspace and every reader
/// dereferences it as one, while an attribute reference names the attribute's
/// owner, which `H5Rcreate_attr` lets be any object.
#[derive(Debug, Clone)]
pub(crate) enum PendingHeapTarget {
    Dataset(String),
    Object(String),
}

/// The value of an attribute whose elements are object references, kept as
/// what it means rather than as what it encodes to.
///
/// An attribute's value is part of its object header message, so it cannot be
/// stamped after the fact the way a dataset element can — the header is one
/// block, written once. What is stored instead is the paths, and
/// [`Hdf5Writer::object_attributes`] turns them into addresses every time the
/// attribute set is built: the measuring pass reads the zeros of objects that
/// have no address yet, the content pass reads the addresses the file will
/// have, and the two agree in length because an address is a fixed-width
/// field. The entry in the object's attribute list carries an image with
/// zeros where the addresses go and is never itself written.
///
/// The address of `targets[i]` lands at byte `i * stride` of that image: the
/// whole element when the attribute is an array of references, the leading
/// member when each element is a compound that carries other fields beside
/// the reference (`REFERENCE_LIST`'s `dimension`), which the stored image
/// already holds.
pub(crate) struct AttributeReferenceValue {
    /// The object the attribute hangs on.
    scope: AttrScope,
    /// The attribute's name within that object.
    name: String,
    /// Paths of the objects the elements name, in element order; `/` is the
    /// root group.
    targets: Vec<String>,
    /// Bytes from one element's address to the next: the element size.
    stride: usize,
}

#[derive(Clone, Copy)]
enum ReferenceAddresses {
    /// Zero for an object this finalize has not assigned one yet.
    Assigned,
    Written,
}

/// The attribute naming the scales attached to each axis of a dataset.
pub(crate) const DIMENSION_LIST: &str = "DIMENSION_LIST";
/// The attribute naming every (dataset, axis) a dimension scale is attached to.
pub(crate) const REFERENCE_LIST: &str = "REFERENCE_LIST";
/// The `CLASS` a dimension scale carries.
const DIMENSION_SCALE_CLASS: &str = "DIMENSION_SCALE";

/// A dataset's `CLASS` attribute as `H5DS` reads it.
enum ClassAttr {
    /// A fixed-length string, with what `H5DSis_scale` checks beside the text.
    Fixed {
        size: u32,
        null_terminated: bool,
        text: String,
    },
    /// A variable-length string.
    VarLen(String),
    /// Not a string at all.
    NotString,
}

/// `bytes` read as a C string: everything before the first NUL.
fn c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Refuse an object header body that is not the length its block was reserved
/// at.
///
/// The one check standing behind
/// [`HeaderLayout`]'s premise that measuring a header before its content is
/// final gives the same length as encoding it after. `what` names the object
/// only when the check fails, so the caller pays for the lookup only then.
fn check_header_size(
    encoded: &[u8],
    reserved: usize,
    what: impl FnOnce() -> String,
) -> IoResult<()> {
    if encoded.len() == reserved {
        return Ok(());
    }
    Err(crate::io::IoError::InvalidState(format!(
        "the object header of {} encodes to {} bytes but was measured at {}; \
         a message in it changed length once the addresses it names were known",
        what(),
        encoded.len(),
        reserved
    )))
}

/// Where one object header goes: chunk 0's block and, when the header does
/// not fit it, a continuation block of its own.
///
/// Produced by [`Hdf5Writer::place_header`] and consumed by
/// [`Hdf5Writer::encode_header_in`]; between the two, everything the header
/// names is built against the address it records. The sizes travel with the
/// addresses because they are what the blocks were reserved at: the writing
/// pass checks each image against them rather than trusting that the two
/// passes agreed.
#[derive(Debug, Clone, Copy)]
struct HeaderPlacement {
    /// Chunk 0's address.
    addr: u64,
    /// Bytes reserved at `addr`. For a fresh header that is the whole image,
    /// a continuation chunk included, since one is laid directly behind
    /// chunk 0 in the same block.
    size: usize,
    /// Whether the block is one the object's existing header already
    /// occupied, which chunk 0 is then held to the size of; a fresh block is
    /// an exact fit.
    kept: bool,
    /// A continuation block of its own, `(address, size)`: what a kept block
    /// too small for every message spills into.
    continuation: Option<(u64, usize)>,
}

impl HeaderPlacement {
    /// A block of `size` bytes at `addr` holding the whole header.
    fn fresh(addr: u64, size: usize) -> Self {
        Self {
            addr,
            size,
            kept: false,
            continuation: None,
        }
    }

    /// The placement as the registry records a written header: chunk 0's
    /// block, then the continuation block when there is one.
    fn blocks(&self) -> crate::io::object_header_io::HeaderBlocks {
        std::iter::once((self.addr, self.size as u64))
            .chain(self.continuation.map(|(a, s)| (a, s as u64)))
            .collect()
    }

    /// The placement a written header's recorded blocks describe, to write
    /// it back over: chunk 0 held to its block, and the continuation chunk,
    /// if it has one, to its own.
    fn over(blocks: &[(u64, u64)]) -> Option<Self> {
        match blocks {
            [(addr, size)] => Some(Self {
                addr: *addr,
                size: *size as usize,
                kept: true,
                continuation: None,
            }),
            [(addr, size), (cont, cont_size)] => Some(Self {
                addr: *addr,
                size: *size as usize,
                kept: true,
                continuation: Some((*cont, *cont_size as usize)),
            }),
            _ => None,
        }
    }
}

/// Where every object header this finalize writes goes.
///
/// Produced by [`Hdf5Writer::allocate_object_headers`] and consumed by
/// [`Hdf5Writer::write_object_headers`].
struct HeaderLayout {
    /// `(dataset index, placement)`, in write order.
    datasets: Vec<(usize, HeaderPlacement)>,
    /// `(group index, placement)`, in write order.
    groups: Vec<(usize, HeaderPlacement)>,
    /// The root group's placement.
    root: HeaderPlacement,
}

/// The chunk-0 blocks existing object headers keep across a rewrite, by
/// object: `(address, length)` of each, as the open-time walk read it.
///
/// Filled by [`Hdf5Writer::supersede_headers`] from the registry's
/// `obj_header_blocks` and consumed by
/// [`Hdf5Writer::allocate_object_headers`].
#[derive(Default)]
struct KeptChunks {
    datasets: std::collections::HashMap<usize, (u64, u64)>,
    groups: std::collections::HashMap<usize, (u64, u64)>,
    root: Option<(u64, u64)>,
}

/// Refuse a region-reference selection the target dataset's extent does not
/// admit — libhdf5's `H5S_select_valid`, which `H5Rcreate` applies before it
/// serializes anything.
///
/// The rank check comes from [`Selection::to_boxes`], which also refuses a
/// regular hyperslab with an unlimited count or block; a region reference has
/// no growable extent to resolve one against.
fn validate_region_selection(selection: &Selection, dims: &[u64], path: &str) -> IoResult<()> {
    let boxes = selection.to_boxes(dims).map_err(|e| {
        crate::io::IoError::InvalidState(format!("region reference over '{path}': {e}"))
    })?;
    for (start, count) in boxes {
        for (d, (&s, &c)) in start.iter().zip(&count).enumerate() {
            if s.checked_add(c).is_none_or(|end| end > dims[d]) {
                return Err(crate::io::IoError::InvalidState(format!(
                    "region reference over '{path}' selects {s}..{} in dimension {d}, \
                     outside the dataset's extent of {}",
                    s.saturating_add(c),
                    dims[d]
                )));
            }
        }
    }
    Ok(())
}

/// What a reopen found already on disk in dense form, by the scope whose
/// header names it.
///
/// Both halves together because they are found together — one walk of the
/// reopened headers fills both — and released together only in the delete
/// path; a finalize supersedes attribute storage before it lays object
/// headers out and link storage after, so each half has its own owner.
#[derive(Debug, Default)]
struct SupersededDense {
    attrs: HashMap<AttrScope, AttributeInfoMessage>,
    links: HashMap<LinkScope, LinkInfoMessage>,
}

/// Which object's attribute list a prepared dense layout belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AttrScope {
    Root,
    Group(usize),
    Dataset(usize),
}

/// Which group's link list a prepared dense layout belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum LinkScope {
    Root,
    Group(usize),
}

/// Attributes an object header keeps before libhdf5 spills the whole set to
/// dense storage (`H5O_CRT_ATTR_MAX_COMPACT_DEF`).
const MAX_COMPACT_ATTRS: usize = 8;

/// Links `H5G__obj_create_real` sizes a new group's object header for
/// (`H5G_CRT_GINFO_EST_NUM_ENTRIES`), and the name length it assumes for each
/// (`H5G_CRT_GINFO_EST_NAME_LEN`). Together with the link info and group info
/// messages they are the whole of chunk 0 — see
/// [`chunk0_capacity`](Hdf5Writer::chunk0_capacity).
const EST_LINK_COUNT: usize = 4;
/// See [`EST_LINK_COUNT`].
const EST_LINK_NAME_LEN: usize = 8;

/// Messages a shared-message index keeps in list form before it becomes a v2
/// B-tree (`H5F_CRT_SHMSG_LIST_MAX_DEF`).
const DEFAULT_SOHM_LIST_MAX: u16 = 50;

/// Messages a shared-message B-tree index drops to before it reverts to a
/// list (`H5F_CRT_SHMSG_BTREE_MIN_DEF`).
const DEFAULT_SOHM_BTREE_MIN: u16 = 40;

/// Links a group header keeps before libhdf5 spills the whole set to dense
/// storage (`H5G_CRT_GINFO_MAX_COMPACT`). This writer emits no phase-change
/// values in the Group Info message, so the default is what applies.
const MAX_COMPACT_LINKS: usize = 8;

/// Bytes a compact dataset's raw image may occupy.
///
/// `H5D__compact_construct` bounds it by `H5O_MESG_MAX_SIZE` less the layout
/// message's own four bytes (version, class, and the 2-byte data length).
/// The constant it subtracts from is 65536, one past what the object header's
/// 2-byte message size field can express, so the ceiling here is taken from
/// [`MAX_MESSAGE_SIZE`] — the largest message that actually encodes — and is
/// one byte below libhdf5's.
pub const MAX_COMPACT_DATA: usize = MAX_MESSAGE_SIZE - 4;

/// Smallest userblock a file can be created with, and the granularity of
/// every larger one: `H5Pset_userblock` takes 0 or a power of two from here
/// up, because `H5FD_locate_signature` looks for the superblock at 0 and then
/// at this offset doubled repeatedly.
pub const MIN_USERBLOCK: u64 = 512;

impl Hdf5Writer {
    /// Create a new HDF5 file at `path` using the env-var-derived locking
    /// policy (controlled by `HDF5_USE_FILE_LOCKING`).
    ///
    /// The superblock (48 bytes for v3 with 8-byte offsets) is reserved at
    /// offset 0 and written during `close()`.
    pub fn create(path: &Path) -> IoResult<Self> {
        Self::create_with_locking(
            path,
            crate::io::locking::FileLocking::from_env_or(Default::default()),
        )
    }

    /// Create a new HDF5 file at `path` with an explicit locking policy.
    pub fn create_with_locking(
        path: &Path,
        locking: crate::io::locking::FileLocking,
    ) -> IoResult<Self> {
        Self::create_with_options(
            path,
            FileCreateOptions {
                locking,
                ..Default::default()
            },
        )
    }

    /// Create a new HDF5 file at `path` with explicit file-creation options.
    pub fn create_with_options(path: &Path, options: FileCreateOptions) -> IoResult<Self> {
        let FileCreateOptions {
            locking,
            track_order,
            track_times,
            libver,
            userblock,
            shared_messages,
            file_space,
        } = options;
        shared_messages.validate()?;
        file_space.validate()?;
        if userblock != 0 && (userblock < MIN_USERBLOCK || !userblock.is_power_of_two()) {
            return Err(crate::io::IoError::InvalidState(format!(
                "a userblock is {MIN_USERBLOCK} bytes or a power of two above it, \
                 not {userblock}: a reader locates the superblock by doubling its \
                 search offset from {MIN_USERBLOCK}, so no other size can hold one"
            )));
        }
        let policy = free_space::SpacePolicy::for_message(&file_space.message());
        // `H5F__super_init` (H5Fsuper.c:1182-1192) refuses a userblock that is
        // not a whole number of allocation units, which for a paged file is
        // the file-space page: everything after the userblock is addressed
        // from its end, so a userblock that is not a page multiple would put
        // every page boundary off the file's own grid.
        if let Some(page) = policy.page() {
            if userblock != 0 && userblock % page != 0 {
                return Err(crate::io::IoError::InvalidState(format!(
                    "a paged file's userblock is a multiple of its {page}-byte \
                     file-space page, not {userblock}"
                )));
            }
        }
        let mut handle = FileHandle::create_with_locking(path, locking)?;
        if userblock != 0 {
            // Written while the handle is still unbased, so offset 0 is the
            // start of the file: the block belongs to the application, not to
            // the HDF5 address space that begins where it ends. libhdf5 zeroes
            // it the same way (`H5F__super_init`), leaving a file whose first
            // `userblock` bytes are the application's to overwrite.
            handle.write_at(0, &vec![0u8; userblock as usize])?;
            handle.set_base(userblock);
        }
        let ctx = FormatContext::default_v3();

        // `H5F_LIBVER_EARLIEST` is the one bound under which libhdf5 writes
        // the classic generation — the version-1 rows of every
        // message-version table, the symbol-table group form
        // (`H5G__obj_create_real`, H5Gobj.c:179) and the version-0 superblock
        // row of `HDF5_superblock_ver_bounds`.
        //
        // Shared object header messages move the last of those three and
        // nothing else. Their master table lives in a superblock extension,
        // which only a version-2 superblock has, so `H5F__super_init` raises
        // the superblock to version 2 whatever the low bound says
        // (H5Fsuper.c:1135) — but it does not touch `H5F_LOW_BOUND`, which is
        // what every other rule reads. So such a file is a version-2
        // superblock over symbol-table groups and version-1 messages, which
        // is what the `tests/fixtures/sohm_*.h5` files libhdf5 itself wrote
        // are.
        let classic = libver == Some(LibverBound::Earliest);
        let legacy = classic.then(|| Box::new(LegacyFile::created(ctx, userblock)));
        // Non-default file-space properties raise the superblock the same way
        // a shared-message table does, and for the same reason: the message
        // that declares them lives in an extension, and only a version-2
        // superblock has one (H5Fsuper.c:1144).
        let superblock_version = SuperblockVersion::Chosen(
            if classic && shared_messages.specs().is_empty() && file_space.is_default() {
                SUPERBLOCK_V0
            } else {
                SUPERBLOCK_V2
            },
        );

        // Reserve the superblock at offset 0. Which version it gets is only
        // known once the file's content is (see `superblock_version_for`),
        // but the two a version-2 file can reach — 2 and 3 — encode to the
        // same size, so the reservation follows the base version alone.
        let superblock_size = match legacy.as_deref() {
            Some(l) if matches!(superblock_version, SuperblockVersion::Chosen(v) if v < SUPERBLOCK_V2) => {
                l.superblock.encoded_size()
            }
            _ => SuperblockV2V3::size_for(ctx.sizeof_addr),
        };
        // The superblock is an ordinary allocation, not a reservation: under
        // paged aggregation it takes the whole of page zero and leaves the
        // rest of that page as a section of the metadata manager, which is
        // what `H5F__super_init` gets from `H5MF_alloc(f, H5FD_MEM_SUPER, ...)`
        // going through `H5MF__alloc_pagefs`. Unpaged it returns offset zero
        // and moves the end of the file to `superblock_size`, which is what
        // reserving it did.
        let allocator = FileAllocator::with_policy(0, policy);
        allocator.allocate(superblock_size as u64, FreeSpaceClass::Metadata);

        Ok(Self {
            handle,
            allocator,
            ctx,
            datasets: Slot::new(Vec::new()),
            groups: Slot::new(Vec::new()),
            hard_links: Slot::new(Vec::new()),
            symbolic_links: Slot::new(Vec::new()),
            committed_datatypes: Slot::new(Vec::new()),
            preserved_links: Slot::new(Vec::new()),
            name_index: Slot::new(Box::new(NameIndex::new())),
            root_attributes: Slot::new(Vec::new()),
            create_lock: Slot::new(()),
            libver,
            closed: false,
            swmr_active: false,
            cwfs: Slot::new(Vec::new()),
            root_group_addr: None,
            superseded_root_header: Vec::new(),
            // A new file starts at the oldest superblock the generation it was
            // created in allows, and finalize raises it if the content needs a
            // newer one.
            superblock_version,
            dense_attributes: Slot::new(HashMap::new()),
            swmr_published_attrs: Slot::new(HashMap::new()),
            dense_links: Slot::new(HashMap::new()),
            superseded_dense: Slot::new(None),
            track_order: TrackOrder::uniform(track_order),
            track_times,
            root_track_order: TrackOrder::uniform(track_order),
            // The root group is created with the file, so it captures the
            // policy the same instant every other field of it is settled.
            root_times: track_times.then(|| ObjectTimes::created_at(now_seconds())),
            next_creation_seq: Slot::new(0),
            pending_object_references: Slot::new(Vec::new()),
            pending_heap_references: Slot::new(Vec::new()),
            attribute_references: Slot::new(Vec::new()),
            legacy,
            symbol_tables: SymbolTables::none_found(),
            // A created file has no extension to carry and no ranks but the
            // library defaults: `H5Pset_sym_k`/`H5Pset_istore_k` have no
            // equivalent on this writer's creation path.
            btree: BTreeV1Config::default(),
            extension: Box::default(),
            // A file created at the library defaults declares no file-space
            // strategy, so it has no message to write and no manager to keep;
            // one created with any other properties owns both.
            free_space: (!file_space.is_default()).then(|| {
                Box::new(FileSpaceState {
                    info: file_space.message(),
                    superseded: Vec::new(),
                })
            }),
            sohm: (!shared_messages.specs().is_empty())
                .then(|| Box::new(SohmState::new(shared_messages.specs().to_vec(), Vec::new()))),
            source_dir: source_dir_of(path)?,
            path: path.to_path_buf(),
        })
    }

    /// Target the libhdf5 2.0 file format for datasets created after this
    /// call: filtered chunked datasets get layout message version 5, whose
    /// chunk indexes store chunk sizes in a fixed `sizeof_size`-byte field
    /// with no overflow limit (see [`Self::chunk_layout_version`]). Off by
    /// default, because readers older than libhdf5 2.0 — including the
    /// 1.14-based h5py wheels — reject version 5.
    ///
    /// `false` names `H5F_LIBVER_EARLIEST`, the far end of the same table,
    /// rather than un-naming the bound: it is `set_libver_bound`'s contract
    /// that applies, chunk index included.
    pub fn set_libver_latest(&mut self, latest: bool) -> IoResult<()> {
        self.set_libver_bound(if latest {
            LibverBound::V200
        } else {
            LibverBound::Earliest
        })
    }

    /// Bytes this file reserves in front of its superblock
    /// (`H5Pget_userblock`).
    ///
    /// The same value for a file created with one and for a file reopened
    /// through [`open_append_with_locking`](Self::open_append_with_locking),
    /// which takes it from where the signature turned up: it is the base of
    /// the handle's address space either way.
    pub fn userblock_size(&self) -> u64 {
        self.handle.base()
    }

    /// Set the file's low libver bound, the equivalent of
    /// `H5Pset_libver_bounds`'s `low` argument. Objects created after this
    /// call encode their messages at the versions that bound calls for.
    ///
    /// On a reopened file the bound is taken as named, above or below the row
    /// the file's superblock version belongs to, as `H5Fopen` takes a fapl's
    /// since libhdf5 2.0 (HDFGroup/hdf5#4939): a version-3 superblock opened
    /// at `Earliest` gets version-1 B-tree chunk indexes appended, as h5py on
    /// libhdf5 2.x appends them. Only a bound the file's format cannot express
    /// at all is refused.
    pub fn set_libver_bound(&mut self, libver: LibverBound) -> IoResult<()> {
        // A classic file cannot honour a newer bound: every encoder in it
        // reads `H5F_LOW_BOUND`, and raising that is what makes libhdf5 write
        // the version-2/3 superblock this file does not have. Refused rather
        // than pinned silently, so the caller learns the bound did not take.
        if libver != LibverBound::Earliest && self.is_legacy() {
            return Err(crate::io::IoError::Unsupported(format!(
                "cannot set the library-version bound to {libver:?} on this file: it is                  in the classic (version-0/1 superblock) format, which libhdf5 writes                  only at H5F_LIBVER_EARLIEST"
            )));
        }
        self.libver = Some(libver);
        Ok(())
    }

    /// The generation the *message* encoders follow — dataspace, datatype,
    /// fill value, attribute.
    ///
    /// A property of the file, not of the object: `H5S__set_version`,
    /// `H5O__fill_set_version`, `H5A__set_version` and `H5T_set_version` all
    /// read `H5F_LOW_BOUND(f)` and nothing about the object they are encoding
    /// for. So a creation-order-tracking group in a classic file still gets
    /// version-1 dataspaces and version-1 attribute messages, even though its
    /// own header is version 2.
    fn message_format(&self) -> ObjectFormat {
        match self.legacy {
            Some(_) => ObjectFormat::Legacy,
            None => ObjectFormat::Modern,
        }
    }

    /// The object header version an object with this creation-order policy
    /// gets — `H5O__set_version` (H5Oint.c:251).
    ///
    /// Version 1 is the floor a classic file's low bound sets, but tracking
    /// creation order of *either* kind raises the object past it: the link
    /// creation index lives in the message envelope and the attribute tracking
    /// flags live in the header prefix, and version 1 has neither. This is a
    /// per-object question in a classic file, which is why the format is not
    /// one switch for the whole file — libhdf5 writes version-2 headers inside
    /// a version-0 superblock whenever the creation property list asks for
    /// creation order.
    fn header_format(&self, track: TrackOrder) -> ObjectFormat {
        let attrs = self.header_attr_order(track.attrs);
        if self.legacy.is_some() && !track.links.is_tracked() && !attrs.is_tracked() {
            ObjectFormat::Legacy
        } else {
            ObjectFormat::Modern
        }
    }

    /// The attribute creation-order policy an object header records, given
    /// what the object's creation property list asked for.
    ///
    /// A file whose shared-message configuration covers attributes records a
    /// creation index on every object header message: a shared attribute is
    /// found again through it, so `H5SM_init` sets `store_msg_crt_idx`
    /// (H5SM.c:220) and `H5O__create_ohdr` then raises every header it creates
    /// to version 2 and ORs `H5O_HDR_ATTR_CRT_ORDER_TRACKED` into its flags
    /// (H5Oint.c:364, H5Oint.c:442) whatever the property list says. So on
    /// such a file the floor is `Tracked` — this is the only place that floor
    /// is applied, and both the header version and the header flags come
    /// through here.
    fn header_attr_order(&self, requested: CreationOrder) -> CreationOrder {
        if requested.is_tracked() || !self.tracks_message_creation_index() {
            return requested;
        }
        CreationOrder::Tracked
    }

    /// Whether this finalize replaces the file's shared-message table.
    ///
    /// It does whenever the file has indexes and no table has been published
    /// this session — every finalize of a file created with them, and the
    /// first finalize after a reopen. `build_shared_messages` lays a table out
    /// whole from the whole message set rather than inserting into an existing
    /// one, so a reopen's table is a *replacement*: every heap ID in the file
    /// is reassigned, which makes every object header that holds one stale
    /// however little else about it changed. A second finalize (a SWMR close)
    /// keeps the table the first published and answers `false`.
    fn rebuilds_shared_messages(&self) -> bool {
        self.sohm
            .as_deref()
            .is_some_and(|s| s.table_addr.lock().is_none())
    }

    /// Whether every object header this writer emits records message creation
    /// indices.
    fn tracks_message_creation_index(&self) -> bool {
        self.sohm
            .as_deref()
            .is_some_and(SohmState::shares_attributes)
    }

    /// Whether the group at `scope` stores its links in a symbol table —
    /// `H5G__obj_create_real` (H5Gobj.c:129) and the conversion
    /// `H5G_obj_insert` performs (H5Gobj.c:512).
    ///
    /// The new group format is used unconditionally from `H5F_LIBVER_V18` up
    /// *for a group being created*, and below it only when the group tracks
    /// link creation order: a symbol table entry has no room for a creation
    /// index. The two axes are independent — a group that tracks only
    /// *attribute* creation order gets a version-2 header over a symbol table,
    /// which is what libhdf5 writes for it.
    ///
    /// A group the reopen found in a symbol table is not being created, and
    /// `H5G_obj_insert` never moves an existing group to the new format for
    /// the bound's sake. So [`SymbolTables::found`] answers for it whatever
    /// generation the rest of this session writes at.
    ///
    /// The content of the group is the third axis. A symbol table entry has
    /// three cache types and no room for a fourth, so an external or
    /// user-defined link cannot go in one; libhdf5 answers by converting that
    /// one group to link messages the moment such a link is inserted, leaving
    /// the superblock version, the object header version and every other group
    /// in the file alone. This writer builds each group's storage once at
    /// finalize rather than link by link, so the same rule reads as a question
    /// about the finished set.
    fn uses_symbol_table(&self, scope: LinkScope, links: CreationOrder) -> bool {
        (self.legacy.is_some() || self.symbol_tables.found.contains(&scope))
            && !links.is_tracked()
            && self.links_fit_symbol_table(scope, links)
    }

    /// Whether every link `scope` holds is one a symbol table entry can
    /// express — `H5G_obj_insert`'s `obj_lnk->cset != H5T_CSET_ASCII ||
    /// obj_lnk->type > H5L_TYPE_BUILTIN_MAX` test (H5Gobj.c:514), asked of the
    /// whole set.
    ///
    /// A link a reopen carried through verbatim counts too, by its decoded
    /// form: the entry would have to be built from that.
    fn links_fit_symbol_table(&self, scope: LinkScope, order: CreationOrder) -> bool {
        self.group_links(scope, order)
            .iter()
            .all(|l| l.link.fits_symbol_table())
    }

    /// The header format of the registered dataset at `index`.
    ///
    /// A dataset has no links, so only the attribute half of the policy can
    /// raise it past version 1.
    fn dataset_header_format(&self, index: usize) -> ObjectFormat {
        let ds = self.ds(index);
        let attrs = ds.lock().track_attr_order;
        self.header_format(TrackOrder {
            links: CreationOrder::default(),
            attrs,
        })
    }

    /// The header format of the registered group at `index`.
    fn group_header_format(&self, index: usize) -> ObjectFormat {
        let grp = self.grp(index);
        let track = grp.lock().track_order;
        self.header_format(track)
    }

    /// The bound one family of encoders is written at, and the single reader
    /// of the `libver` field.
    ///
    /// A bound the caller named is the fapl's `low`, as it was named: since
    /// libhdf5 2.0 `H5F__super_read` raises nothing but an SWMR-write open
    /// (HDFGroup/hdf5#4939), so a reopened file's superblock version says
    /// which generation the file *is* and nothing about the generation this
    /// session appends in. With no bound named the answer is `create_default`,
    /// which differs per family because this crate's default file is two rows
    /// rather than one bound (see the `libver` field, [`encoding_libver`] and
    /// [`layout_version_bound`]) — the same default on a created file, whose
    /// superblock is then written to match, and on a reopened one, whose
    /// superblock is written back as found.
    ///
    /// [`encoding_libver`]: Self::encoding_libver
    /// [`layout_version_bound`]: Self::layout_version_bound
    fn session_libver(&self, create_default: LibverBound) -> LibverBound {
        let bound = self.libver.unwrap_or(create_default);
        match self.message_format() {
            // `H5F_LIBVER_EARLIEST` is the only low bound under which libhdf5
            // writes a version-0/1 superblock at all, so a newer structure
            // inside one is a combination no libhdf5 produces. Refused where
            // the caller asks for it (`set_libver_bound`) rather than silently
            // dropped; capping here is what keeps the encoders honest if a
            // path ever misses that gate.
            ObjectFormat::Legacy => bound.min(LibverBound::Earliest),
            ObjectFormat::Modern => bound,
        }
    }

    /// The bound the message encoders see — dataspace, datatype, fill value,
    /// attribute.
    fn encoding_libver(&self) -> LibverBound {
        self.session_libver(LibverBound::Earliest)
    }

    /// The data layout message version this file's bound calls for —
    /// `H5O_layout_ver_bounds[H5F_LOW_BOUND(f)]` (H5Dlayout.c:44), the term
    /// `H5D__chunk_set_info` weighs against the version a chunk *requires*
    /// (H5Dchunk.c:936, :1046).
    ///
    /// With no bound named the row is `H5F_LIBVER_V110`'s: this crate's
    /// default file uses the v1.10 chunk indexes, which is exactly what that
    /// row says and what no other row does (see the `libver` field for why the
    /// default is not `Earliest` here even though the datatype and superblock
    /// tables read it that way). A reopened file takes the same default: a
    /// version-2 superblock gets v1.10 indexes appended unless a bound below
    /// `V110` is named, whose layout version of 3 has no index-type field at
    /// all and puts the appended chunks on the version-1 B-tree.
    fn layout_version_bound(&self) -> u8 {
        self.session_libver(LibverBound::V110).layout_version()
    }

    /// The data layout version a chunk of `chunk_bytes` *requires* whatever
    /// the bound says — `version_req` in `H5D__chunk_set_info` (H5Dchunk.c:909).
    ///
    /// Only one thing raises it: a chunk over 4 GiB does not fit the version-4
    /// message's 32-bit stored-size field. The floor is the default the
    /// creation property list carries, `H5O_LAYOUT_VERSION_DEFAULT`
    /// (H5Oprivate.h:451), which is why a classic file's chunked dataset is a
    /// version-3 message rather than the version-1 its bound's row names.
    fn required_chunk_layout_version(chunk_bytes: u64) -> u8 {
        if chunk_bytes > u32::MAX as u64 {
            5
        } else {
            LAYOUT_VERSION_DEFAULT
        }
    }

    /// Whether a new chunked dataset of this chunk size is indexed by one of
    /// the v1.10 indexes — extensible array, fixed array, v2 B-tree, single
    /// chunk or implicit — rather than by the version-1 B-tree.
    ///
    /// The gate `H5D__chunk_set_info` puts in front of the whole
    /// index-selection block (H5Dchunk.c:936): the bound's layout version
    /// reaches 4, or the chunk requires a version that does. Only inside it
    /// does the dataspace get to pick between the five; below it the layout
    /// message has no index-type field and the chunks go on the version-1
    /// B-tree. So the format decides before the shape does — a fixed shape
    /// covered by exactly one chunk takes the single-chunk index only on the
    /// near side of this gate.
    pub(crate) fn uses_v110_chunk_indexing(&self, chunk_bytes: u64) -> bool {
        self.layout_version_bound() >= 4 || Self::required_chunk_layout_version(chunk_bytes) >= 4
    }

    /// Refuse an SWMR session this file's format cannot record.
    ///
    /// The two checks `H5F__start_swmr_write` opens with: the superblock must
    /// be at least version 3 (H5Fint.c:3814, hdf5_1.14.6 H5Fint.c:3751) — the
    /// only version with the status-flags field that says a writer is attached
    /// — and the low bound must be at least `H5F_LIBVER_V110` (H5Fint.c:3818),
    /// the oldest bound whose `HDF5_superblock_ver_bounds` row reaches version
    /// 3.
    ///
    /// The first is the [`SuperblockVersion`] question: a reopened file
    /// already has its version and reopening never rewrites one, so it is
    /// checked as found; a file this writer created has no version on disk
    /// yet, and nothing in it says the superblock may not be version 3 — SWMR
    /// is what makes it one. The second is asked of the bound the caller
    /// named on either path, since a reopened file's superblock no longer
    /// raises it (HDFGroup/hdf5#4939); a caller who named none passes,
    /// because the default's layout row is `V110`'s, the row the v1.10 chunk
    /// indexes an SWMR reader follows belong to.
    ///
    /// Named, not silently upgraded. libhdf5 upgrades in the one case where
    /// SWMR is asked for at *create* time (`H5F_ACC_SWMR_WRITE` raises the
    /// bound to V110 in `H5F__super_init`, H5Fsuper.c:1131); on the reopen
    /// path it refuses instead, and so does this.
    fn reject_swmr(&self) -> IoResult<()> {
        let below_v110 = self.libver.is_some_and(|b| b < LibverBound::V110);
        let why = match self.superblock_version {
            SuperblockVersion::Existing(version) if version < SUPERBLOCK_V3 => format!(
                "its superblock is version {version}, and reopening a file never \
                 rewrites that"
            ),
            SuperblockVersion::Chosen(_) if self.is_legacy() => {
                "it is in the classic (version-0/1 superblock) format that \
                 H5F_LIBVER_EARLIEST selects"
                    .to_string()
            }
            _ if below_v110 => "it was asked for at a library-version bound below \
                 H5F_LIBVER_V110, whose superblock row is version 2"
                .to_string(),
            _ => return Ok(()),
        };
        Err(crate::io::IoError::Unsupported(format!(
            "cannot start an SWMR session on this file: {why}, and SWMR needs a \
             version-3 superblock to record that a writer is attached; create the \
             file at H5F_LIBVER_V110 or newer"
        )))
    }

    /// Whether this file is in the classic (version-0/1 superblock) format,
    /// whose groups store their links in symbol tables — either because it
    /// was reopened in it or because it was created at
    /// `H5F_LIBVER_EARLIEST`.
    pub(crate) fn is_legacy(&self) -> bool {
        self.legacy.is_some()
    }

    /// The v1-B-tree "K" ranks in force for this file, from which every v1
    /// node's width is derived.
    ///
    /// A version-0/1 superblock records them in a field of its own and a
    /// version-2/3 one in a B-tree-K message in its superblock extension, so
    /// the file's generation says nothing about whether they are the defaults
    /// — `H5F__super_read` reads both into the same `H5F_shared_t`, and so
    /// does the reopen, into `btree`.
    fn btree_v1_config(&self) -> BTreeV1Config {
        self.btree
    }

    /// Track and index creation order for the links and the attributes of
    /// every object created after this call — the equivalent of setting
    /// `H5Pset_link_creation_order` and `H5Pset_attr_creation_order` to
    /// `H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED` on the creation
    /// property lists those objects are made with.
    ///
    /// Objects already created keep the policy they were made under, exactly
    /// as libhdf5 keeps what their creation property list said. The root
    /// group is created with the file, so its policy comes from
    /// [`create_with_options`](Self::create_with_options) instead.
    pub fn set_track_order(&mut self, track: bool) {
        self.track_order = TrackOrder::uniform(track);
    }

    /// Record the times of every object created after this call —
    /// `H5Pset_obj_track_times` on the creation property lists those objects
    /// are made with.
    ///
    /// Off by default, which is h5py's default and not libhdf5's: h5py's
    /// high-level API sets `track_times=False` on every object it makes
    /// (`_hl/files.py:189`, `_hl/dataset.py:39`, `_hl/group.py:42`), while a
    /// bare creation property list leaves it on (`H5O_CRT_OHDR_FLAGS_DEF` is
    /// `H5O_HDR_STORE_TIMES`, H5Opkg.h:74). A caller after libhdf5's own
    /// bytes turns it on here.
    ///
    /// Objects already created keep the policy they were made under, and the
    /// root group takes its own from
    /// [`create_with_options`](Self::create_with_options) — the same split
    /// [`set_track_order`](Self::set_track_order) has, and for the same
    /// reason: this is a creation property, not a file-wide setting.
    pub fn set_track_times(&mut self, track: bool) {
        self.track_times = track;
    }

    /// The times an object created right now records — all four set to the
    /// current time, as `H5O_apply_ohdr` initialises them (H5Oint.c:411-414),
    /// or `None` when this session is not tracking times.
    ///
    /// INVARIANT: every object this writer registers takes its `times` from
    /// here. The policy belongs to the creation property list, so reading
    /// [`track_times`](Self::track_times) at any later moment — a finalize, a
    /// header rewrite — would stamp a policy the object was not made under.
    fn created_object_times(&self) -> Option<ObjectTimes> {
        self.track_times
            .then(|| ObjectTimes::created_at(now_seconds()))
    }

    /// Layout message version for a new chunked dataset on one of the v1.10
    /// indexes — `H5D__chunk_set_info`'s closing
    /// `MAX3(layout->version, version_req, MIN(bound, version_perf))`
    /// (H5Dchunk.c:1046).
    ///
    /// Version 5 is *required* for a chunk over 4 GiB (pre-2.0 readers cannot
    /// handle one even though the v4 wire format could express it) and
    /// *preferred* for filtered chunks, which is why it takes the file's
    /// bound to get there: the preference is capped by the bound's own row,
    /// so only the 2.0 format lets it through. Everything else stays at
    /// version 4, which every 1.10+ reader accepts.
    fn chunk_layout_version(&self, filtered: bool, chunk_bytes: u64) -> u8 {
        // `version_perf`: 4 for the v1.10 indexes as such, 5 when a filter
        // can make a chunk expand past what version 4 can record.
        let preferred = if filtered { 5 } else { 4 };
        Self::required_chunk_layout_version(chunk_bytes)
            .max(self.layout_version_bound().min(preferred))
            .max(LAYOUT_VERSION_DEFAULT)
    }

    /// Width of the stored-chunk-size field in a filtered chunk index:
    /// version 5 uses the fixed `sizeof_size`; version 4 derives it from the
    /// uncompressed chunk byte count (one spare byte included), the
    /// `H5D_*_COMPUTE_CHUNK_SIZE_LEN` rule shared by the extensible-array,
    /// fixed-array and v2-B-tree indexes.
    fn chunk_size_len_for(&self, layout_version: u8, chunk_bytes: u64) -> u8 {
        if layout_version >= 5 {
            self.ctx.sizeof_size
        } else {
            compute_chunk_size_len(chunk_bytes)
        }
    }

    /// Provide public access to the format context.
    pub fn ctx(&self) -> &FormatContext {
        &self.ctx
    }

    /// Number of dataset slots in the registry (including soft-deleted ones).
    pub(crate) fn dataset_count(&self) -> usize {
        self.datasets.lock().len()
    }

    /// Clone out the [`DatasetRef`] for `index`, releasing the registry lock
    /// immediately. Lock the returned ref to read or mutate that one dataset.
    ///
    /// Panics on an out-of-range index, exactly like the `Vec` indexing it
    /// replaces; bounds-checking callers consult [`Self::dataset_count`] first.
    ///
    /// MUST NOT be called while the registry [`Slot`] is already locked (it
    /// would deadlock the `threadsafe` mutex / panic the single-thread
    /// `RefCell`): collect the refs you need, drop the registry guard, then work.
    pub(crate) fn ds(&self, index: usize) -> DatasetRef {
        Shared::clone(&self.datasets.lock()[index])
    }

    /// Number of group slots in the registry (including soft-deleted ones).
    pub(crate) fn group_count(&self) -> usize {
        self.groups.lock().len()
    }

    /// Clone out the [`GroupRef`] for `index`. Same contract as [`Self::ds`].
    pub(crate) fn grp(&self, index: usize) -> GroupRef {
        Shared::clone(&self.groups.lock()[index])
    }

    /// Enter the create gate: take `create_lock` and check that `name` is not
    /// already taken. The returned witness is what [`Self::push_dataset`]
    /// requires, so the uniqueness check and the registry push are atomic
    /// (see `create_lock`) at every creator by construction.
    pub(crate) fn begin_create(&self, name: &str) -> IoResult<CreateGuard<'_>> {
        let gate = self.create_lock.lock();
        // A creation path through hard links lands in the link's target
        // group, as HDF5 traversal does. Canonicalizing here — the one
        // entry every creator passes — keeps alias forms out of the
        // registry.
        let name = self.canonical_dataset_path(name);
        // A path that leaves this file, or that runs into an object the
        // reopen kept verbatim, is refused here rather than at each creator:
        // this is the one gate every creation passes, so a creator added
        // later cannot forget the check. Both run before the parent lookup,
        // which would otherwise report the group such a path names as absent
        // instead of naming what stops the path. Uniqueness comes first among
        // them: a name already in the file is taken whatever holds it.
        self.reject_external_traversal(&name)?;
        self.ensure_name_free(&name)?;
        self.reject_preserved_object(&name)?;
        let (parent, _leaf) = self.split_parent(&name)?;
        Ok(CreateGuard {
            _gate: gate,
            name,
            parent,
        })
    }

    /// Split an object path into the group that will hold its link and the
    /// leaf link name, resolving every component through the group registry.
    ///
    /// `path` is the registry form — no leading `/`, e.g. `"grp/sub/late"`.
    /// This is what keeps a `/` out of a link name: HDF5 link names are
    /// single path components (`H5G_traverse` splits on `/` before it ever
    /// reaches `H5L_link`), so a name that carries a path must name a group
    /// that exists, or be refused.
    ///
    /// A missing component is an error rather than an implicit group: the
    /// default link creation property list has `H5Pset_create_intermediate_group`
    /// off, and this writer exposes no property list to turn it on with.
    fn split_parent(&self, path: &str) -> IoResult<(Option<usize>, String)> {
        let (parent_path, leaf) = path.rsplit_once('/').unwrap_or(("", path));
        if leaf.is_empty() {
            return Err(crate::io::IoError::InvalidState(format!(
                "'{path}' does not end in a link name"
            )));
        }
        if parent_path.is_empty() {
            return Ok((None, leaf.to_string()));
        }
        let abs = format!("/{parent_path}");
        let groups = self.group_refs();
        let idx = groups
            .iter()
            .position(|g| {
                let gg = g.lock();
                gg.name == abs && !gg.deleted
            })
            .ok_or_else(|| {
                crate::io::IoError::NotFound(format!(
                    "cannot create '{path}': group '{abs}' does not exist"
                ))
            })?;
        Ok((Some(idx), leaf.to_string()))
    }

    /// Push a freshly-built dataset into the registry and return its index.
    /// Takes the registry lock only for the push, so it does not block an
    /// in-flight write that already cloned its own [`DatasetRef`] out.
    /// The [`CreateGuard`] proves the caller entered through
    /// [`Self::begin_create`] and still holds the gate.
    pub(crate) fn push_dataset(&self, create: &CreateGuard<'_>, info: DatasetInfo) -> usize {
        let name = info.name.clone();
        let idx = {
            let mut reg = self.datasets.lock();
            let idx = reg.len();
            reg.push(Shared::new(DatasetCell::new(info)));
            idx
        };
        self.register_name(&name, NameHit::Dataset(idx));
        // The spine guard is dropped before the group slot is taken: the lock
        // order is spine -> slot and never the reverse.
        if let Some(pidx) = create.parent {
            self.grp(pidx).lock().child_datasets.push(idx);
        }
        idx
    }

    /// Push a freshly-built group into the registry and return its index.
    pub(crate) fn push_group(&self, info: GroupInfo) -> usize {
        let name = info.name.trim_start_matches('/').to_string();
        let idx = {
            let mut reg = self.groups.lock();
            let idx = reg.len();
            reg.push(Shared::new(Slot::new(info)));
            idx
        };
        self.register_name(&name, NameHit::Group(idx));
        idx
    }

    /// Snapshot every [`DatasetRef`] (spine lock held only for the clone).
    /// Iterate the snapshot to lock each dataset one at a time — this keeps
    /// the lock order *spine → slot* and never reacquires the spine while a
    /// slot is held, which is what makes the registry deadlock-free.
    pub(crate) fn dataset_refs(&self) -> Vec<DatasetRef> {
        self.datasets.lock().iter().map(Shared::clone).collect()
    }

    /// Snapshot every [`GroupRef`]; see [`Self::dataset_refs`].
    pub(crate) fn group_refs(&self) -> Vec<GroupRef> {
        self.groups.lock().iter().map(Shared::clone).collect()
    }

    /// Snapshot the hard-link list (the lock is held only for the clone), so
    /// callers can resolve each link's target/parent — which locks dataset and
    /// group slots — without holding the hard-link lock.
    /// The next creation sequence number.
    ///
    /// One monotonic counter for datasets, groups and hard links alike: a
    /// group orders its links by it, so an interleaved run of `create_group`
    /// and `create_dataset` comes back out in the order it was made rather
    /// than grouped by kind.
    fn take_creation_seq(&self) -> u64 {
        let mut next = self.next_creation_seq.lock();
        let seq = *next;
        *next += 1;
        seq
    }

    pub(crate) fn hard_links_vec(&self) -> Vec<HardLink> {
        self.hard_links.lock().clone()
    }

    /// Snapshot the symbolic-link list; see [`Self::hard_links_vec`].
    pub(crate) fn symbolic_links_vec(&self) -> Vec<SymbolicLink> {
        self.symbolic_links.lock().clone()
    }

    /// Open an existing HDF5 file for appending new datasets, using the
    /// env-var-derived locking policy.
    ///
    /// Reads existing dataset object headers fully, reconstructing metadata
    /// for chunked datasets so that `write_chunk` and `extend_dataset` work
    /// on reopened datasets.
    pub fn open_append(path: &Path) -> IoResult<Self> {
        Self::open_append_with_locking(
            path,
            crate::io::locking::FileLocking::from_env_or(Default::default()),
        )
    }

    /// Carry a reopened file's shared-message table into the writer's model:
    /// the index specifications the file was created with, and every block the
    /// table occupies so the finalize that replaces it can give them back.
    ///
    /// `H5SM_init` fixes the index count, each index's type mask, its minimum
    /// message size and the file-wide phase-change pair when the file is
    /// created, and nothing afterwards changes any of them — they are file
    /// creation properties. So the master table on disk *is* the
    /// [`SharedMessageConfig`] the file was made with, read back.
    ///
    /// Returns `None` for a file with no shared-message table, which is every
    /// file libhdf5 writes without `H5Pset_shared_mesg_nindexes`.
    /// Read the free-space managers a reopened file persists, if it does.
    ///
    /// `H5F__super_read` copies the file-space info message's addresses into
    /// `f->shared->fs_addr[]` and the library opens each manager lazily; this
    /// reads them all at once, because the writer needs the whole section set
    /// before it allocates anything.
    ///
    /// Returns `None` — nothing read, nothing to write back — for a file with
    /// no file-space info message, one that does not persist, and one whose
    /// strategy keeps no managers at all.
    fn reopen_free_space(
        handle: &mut FileHandle,
        meta: &crate::io::FileMeta,
        ext: &crate::io::reader::SuperblockExtension,
    ) -> IoResult<ReopenedFreeSpace> {
        let none = || ReopenedFreeSpace {
            state: None,
            sections: Vec::new(),
        };
        let Some(info) = ext.file_space_info.as_ref().filter(|i| i.persist) else {
            return Ok(none());
        };
        if !matches!(
            info.strategy,
            FileSpaceStrategy::FsmAggr | FileSpaceStrategy::Page
        ) {
            return Ok(none());
        }
        let found = crate::io::free_space_io::read_managers(handle, &meta.ctx, info)?;
        Ok(ReopenedFreeSpace {
            state: Some(Box::new(FileSpaceState {
                info: info.clone(),
                superseded: found.blocks,
            })),
            sections: found.sections,
        })
    }

    fn reopen_shared_messages(
        handle: &mut FileHandle,
        meta: &crate::io::FileMeta,
        ext: &crate::io::reader::SuperblockExtension,
    ) -> IoResult<Option<Box<SohmState>>> {
        use crate::format::chunk_index::btree_v2::collect_btree_v2_extents;
        use crate::format::fractal_heap::collect_heap_extents;
        use crate::format::sohm::{list_size, SohmMasterTable, SOHM_INDEX_LIST};

        let (Some(table), Some(smt)) = (
            meta.sohm.as_ref().filter(|t| !t.indexes.is_empty()),
            ext.shared_message_table.as_ref(),
        ) else {
            return Ok(None);
        };
        let ctx = &meta.ctx;

        // The extension header itself is superseded by `CarriedExtension`,
        // which owns it whether or not the file has shared messages; what is
        // superseded here is only the storage the table message names.
        let mut superseded = Vec::new();
        superseded.push((
            smt.table_address,
            SohmMasterTable::encoded_size(ctx, smt.nindexes) as u64,
        ));

        let mut specs = Vec::with_capacity(table.indexes.len());
        for index in &table.indexes {
            specs.push(SohmIndexSpec {
                mesg_types: index.mesg_types,
                min_mesg_size: index.min_mesg_size,
                list_max: index.list_max,
                btree_min: index.btree_min,
            });
            superseded.extend(handle.load_metadata(|| {
                let mut reader = crate::io::reader::HandleBlockReader { handle };
                let mut extents = Vec::new();
                if index.heap_addr != UNDEF_ADDR {
                    extents.extend(collect_heap_extents(index.heap_addr, ctx, &mut reader)?);
                }
                if index.index_addr != UNDEF_ADDR {
                    if index.index_type == SOHM_INDEX_LIST {
                        // `H5SM_LIST_SIZE`: the block is sized for `list_max`
                        // records however few are in it.
                        extents.push((index.index_addr, list_size(ctx, index.list_max) as u64));
                    } else {
                        extents.extend(collect_btree_v2_extents(
                            index.index_addr,
                            ctx,
                            &mut reader,
                        )?);
                    }
                }
                Ok::<_, crate::format::FormatError>(extents)
            })?);
        }
        Ok(Some(Box::new(SohmState::new(specs, superseded))))
    }

    /// Open an existing HDF5 file for appending with an explicit locking
    /// policy.
    pub fn open_append_with_locking(
        path: &Path,
        locking: crate::io::locking::FileLocking,
    ) -> IoResult<Self> {
        let mut handle = FileHandle::open_readwrite_with_locking(path, locking)?;
        // The same `H5FD_locate_signature` search the read path makes, through
        // the same handle mechanism: the offset it finds is the file's base
        // address, so the allocator's end-of-file, every write and the
        // superblock rewrite all work in the HDF5 address space, and the
        // userblock in `[0, base)` is not addressable from this writer at all.
        let super_addr = handle
            .locate_signature()?
            .ok_or(crate::format::FormatError::InvalidSignature)?;
        handle.set_base(super_addr);
        let file_size = handle.file_size()?;

        let sb_buf = handle.read_at_most(0, 256)?;
        // Which generation the file is decides everything the close then
        // writes back: version-1 object headers and symbol-table groups over a
        // version-0/1 superblock, or version-2 headers and link-message groups
        // over a version-2/3 one. libhdf5 writes those two combinations and no
        // mixture of them, so the branch is taken once, here, and carried as
        // `legacy`.
        let version = crate::format::superblock::detect_superblock_version(&sb_buf)?;
        let (ctx, sb_btree, root_addr, ext_addr, legacy) = if version <= 1 {
            let sb = SuperblockV0V1::decode(&sb_buf)?;
            let ctx = FormatContext {
                sizeof_addr: sb.sizeof_offsets,
                sizeof_size: sb.sizeof_lengths,
            };
            // Unlike a v2/v3 superblock, a classic one carries the "K" ranks
            // itself; every v1-B-tree and symbol-table node width in the file
            // comes from them.
            let btree = crate::format::btree_v1::BTreeV1Config {
                sym_leaf_k: sb.sym_leaf_k,
                snode_internal_k: sb.btree_internal_k,
                chunk_internal_k: sb.indexed_storage_k.unwrap_or(32),
            };
            let root = sb.root_symbol_table_entry.obj_header_addr;
            let ext = sb.superblock_extension_address;
            (ctx, btree, root, ext, Some(sb))
        } else {
            let sb = crate::io::reader::load_superblock_v2v3(&handle)?;
            let ctx = FormatContext {
                sizeof_addr: sb.sizeof_offsets,
                sizeof_size: sb.sizeof_lengths,
            };
            (
                ctx,
                crate::format::btree_v1::BTreeV1Config::default(),
                sb.root_group_object_header_address,
                sb.superblock_extension_address,
                None,
            )
        };

        // The reopen reads object headers exactly as the reader does, so it
        // needs the same file-level parameters: a v2/v3 superblock carries no
        // B-tree K values, and only the extension can override the defaults.
        let (meta, ext) = crate::io::reader::Hdf5Reader::read_extension_and_meta(
            &mut handle,
            ctx,
            sb_btree,
            ext_addr,
        )?;

        // A file with shared object header messages keeps datatypes,
        // dataspaces and attributes in a fractal heap per index, and each
        // object header holds a heap ID pointing at one. The table is laid out
        // whole from the whole message set (`build_shared_messages`), never
        // grown insert by insert, so a reopen carries the indexes and the
        // bodies forward and the next finalize lays a new table out over the
        // old one's blocks — which is sound exactly while no header keeping
        // its bytes still points into the old heap. The walk below is what
        // settles that.
        let sohm = Self::reopen_shared_messages(&mut handle, &meta, &ext)?;

        // The extension is external truth this close rewrites, so what it held
        // is captured whole here — before anything else reads the file — and
        // re-emitted by `write_superblock_extension`. Read from the raw chain
        // rather than from `ext`, which keeps only the messages this crate
        // models.
        let extension = if ext_addr == UNDEF_ADDR || ext_addr == 0 {
            Box::<CarriedExtension>::default()
        } else {
            let (carried, blocks) = crate::io::object_header_io::superblock_extension_messages(
                &mut handle,
                &meta,
                ext_addr,
            )?;
            Box::new(CarriedExtension {
                superseded: blocks,
                carried,
                addr: Slot::new(None),
            })
        };

        // The managers that extension's file-space info message names, read
        // before anything allocates: the sections they hold are file space
        // this session may hand out, and the close rewrites them.
        let reopened_free_space = Self::reopen_free_space(&mut handle, &meta, &ext)?;

        // Discover links from root group (and subgroups recursively). Every
        // object is classified before it is registered, and the root is the
        // one object with no alternative: its header must be rewritten to
        // hold anything new, so an unmodellable root is refused here rather
        // than rewritten into whatever this writer could read of it.
        let mut walk = ReopenWalk::new(&mut handle, &meta);
        let root = match walk.plan(root_addr)? {
            ObjectPlan::Group(parts) => parts,
            ObjectPlan::Dataset(_) => {
                return Err(crate::io::IoError::InvalidState(
                    "cannot open this file for appending: its root object is a dataset, \
                     not a group"
                        .into(),
                ))
            }
            ObjectPlan::Preserve { why, .. } => {
                return Err(crate::io::IoError::Unsupported(format!(
                    "cannot open this file for appending: {why}. Every append rewrites the \
                     root group's header, and this writer will not rewrite it from the part \
                     of it that it can read"
                )));
            }
        };
        let root_header_blocks = root.header_blocks;
        let root_attributes = root.attributes;
        let root_track_order = root.track_order;
        let root_times = root.times;
        let root_dense = root.dense;
        let root_stab = root.stab;

        walk.group(&root.links, "", 0)?;
        let collected = walk.finish();
        let mut link_entries = collected.hard;
        let mut preserved = collected.preserved;
        let link_corder = collected.link_corder;
        // Objects the loop below could not rebuild, by header address, so the
        // other links to one are preserved with it rather than left pointing
        // at a registry entry that is no longer there.
        let mut unrebuilt: std::collections::HashMap<u64, String> = Default::default();

        // Two link entries can share one object header — hard links. Only
        // the first-walked path becomes the object; the rest are rebuilt
        // as hard-link registry entries further down. Without this split
        // every alias came back as its own DatasetInfo carrying the same
        // storage addresses, so deleting (or finalizing) one freed blocks
        // the others still referenced.
        let mut seen_header_addrs = std::collections::HashSet::new();
        let mut alias_entries: Vec<HardEntry> = Vec::new();
        link_entries.retain(|(entry, _)| {
            if seen_header_addrs.insert(entry.address) {
                true
            } else {
                alias_entries.push(entry.clone());
                false
            }
        });

        // The order the walk met each object, kept before the loop below
        // consumes the entries: `ensure_groups_for` needs parents to precede
        // children.
        let walk_order: Vec<String> = link_entries.iter().map(|(e, _)| e.path.clone()).collect();

        let mut existing_datasets = Vec::new();
        // Non-dataset link targets (groups): the header's chunk-0 address and
        // every block its chain occupies, by link path — so finalize can free
        // the blocks its rewrite supersedes — plus the attributes the header
        // carries, which the group registry below must keep or finalize
        // rewrites the group without them.
        type GroupHeaderInfo = (
            u64,
            crate::io::object_header_io::HeaderBlocks,
            Vec<AttributeEntry>,
            TrackOrder,
            Option<ObjectTimes>,
        );
        let mut group_headers: std::collections::HashMap<String, GroupHeaderInfo> =
            Default::default();
        // The dense storage each rebuilt dataset's header named, by registry
        // index, so finalize frees exactly what its rewrite supersedes. Keyed
        // after the rebuild succeeded: a preserved dataset keeps its header,
        // and freeing the heap that header still names would strand it.
        let mut dataset_dense: Vec<(usize, AttributeInfoMessage)> = Vec::new();
        let mut group_dense: Vec<(String, DenseCarry)> = Vec::new();
        // The same, for the symbol-table storage a classic group's header
        // names: keyed by path here, by registry index once every group has
        // one.
        let mut group_stabs: Vec<(String, StabExtents)> = Vec::new();
        for (entry, object) in link_entries {
            let HardEntry {
                path: name,
                address: obj_addr,
                encoded,
            } = entry;
            let parts = match object {
                CollectedObject::Group {
                    header_blocks,
                    attributes,
                    track_order,
                    times,
                    dense,
                    stab,
                } => {
                    group_dense.push((name.clone(), dense));
                    if let Some(stab) = stab {
                        group_stabs.push((name.clone(), stab));
                    }
                    group_headers.insert(
                        name,
                        (obj_addr, header_blocks, attributes, track_order, times),
                    );
                    continue;
                }
                CollectedObject::Dataset(parts) => *parts,
            };
            let dense_attrs = parts.dense.attrs.clone();
            match rebuild_dataset(&mut handle, &meta, file_size, name.clone(), obj_addr, parts) {
                Ok(info) => {
                    if let Some(ainfo) = dense_attrs {
                        dataset_dense.push((existing_datasets.len(), ainfo));
                    }
                    existing_datasets.push(info);
                }
                // Kept by its bytes for the same reason a header this walk
                // could not decode is: the rewrite would otherwise emit an
                // object whose chunk index no longer names its chunks.
                Err(e) => {
                    let why = format!("this writer could not rebuild its chunk index: {e}");
                    unrebuilt.insert(obj_addr, why.clone());
                    preserved.push(PreservedEntry {
                        path: name,
                        class: crate::io::reader::LinkClass::Hard,
                        encoded,
                        reason: Some(why),
                        // A dataset whose chunk index would not rebuild: the
                        // walk classified it, and it is not a datatype.
                        kind: PreservedKind::Unclassified,
                    });
                }
            }
        }

        // Reconstruct the group registry. Every group is a link entry of its
        // own, whether or not a dataset lives under it, so the registry is
        // built from the discovered links — rebuilding it from dataset paths
        // alone made attribute-only and empty groups vanish at close, and
        // dropped the attributes of the groups that survived.
        let mut groups: Vec<GroupInfo> = Vec::new();
        let mut group_index_map: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();

        // Register the chain of groups "/a", "/a/b", … for the link-style
        // path `link_path` ("a/b"), taking each one's on-disk header block
        // and attributes out of `group_headers` when the link walk saw it.
        fn ensure_groups_for(
            link_path: &str,
            groups: &mut Vec<GroupInfo>,
            group_index_map: &mut std::collections::HashMap<String, usize>,
            group_headers: &mut std::collections::HashMap<String, GroupHeaderInfo>,
        ) {
            let mut path = String::new();
            for part in link_path.split('/') {
                let parent_path = if path.is_empty() {
                    "/".to_string()
                } else {
                    path.clone()
                };
                if path.is_empty() {
                    path = format!("/{}", part);
                } else {
                    path = format!("{}/{}", path, part);
                }
                if group_index_map.contains_key(&path) {
                    continue;
                }
                let parent = if parent_path == "/" {
                    None
                } else {
                    group_index_map.get(&parent_path).copied()
                };
                let gidx = groups.len();
                let (obj_header_written_addr, obj_header_blocks, attributes, track_order, times) =
                    group_headers.remove(path.trim_start_matches('/')).map_or(
                        (None, Vec::new(), Vec::new(), TrackOrder::default(), None),
                        |(addr, blocks, attrs, track, times)| {
                            (Some(addr), blocks, attrs, track, times)
                        },
                    );
                groups.push(GroupInfo {
                    name: path.clone(),
                    parent,
                    creation_seq: 0,
                    track_order,
                    times,
                    child_datasets: Vec::new(),
                    child_groups: Vec::new(),
                    obj_header_addr: 0,
                    obj_header_written_addr,
                    obj_header_blocks,
                    deleted: false,
                    attributes,
                });
                if let Some(pidx) = parent {
                    groups[pidx].child_groups.push(gidx);
                }
                group_index_map.insert(path.clone(), gidx);
            }
        }

        // Every linked group, in link-walk order (parents precede children).
        for name in &walk_order {
            if group_headers.contains_key(name.as_str()) {
                ensure_groups_for(name, &mut groups, &mut group_index_map, &mut group_headers);
            }
        }

        // Assign each dataset to its immediate parent group, creating any
        // group the link walk could not decode (its chain stays placeholder).
        for (di, ds) in existing_datasets.iter().enumerate() {
            let parts: Vec<&str> = ds.name.split('/').collect();
            if parts.len() <= 1 {
                continue; // root-level dataset, no group
            }
            let parent_link_path = parts[..parts.len() - 1].join("/");
            ensure_groups_for(
                &parent_link_path,
                &mut groups,
                &mut group_index_map,
                &mut group_headers,
            );
            let gidx = group_index_map[&format!("/{}", parent_link_path)];
            groups[gidx].child_datasets.push(di);
        }

        // An object the rebuild above gave up on is preserved by its bytes,
        // so the other links to it are preserved too: there is no registry
        // entry for them to name.
        alias_entries.retain(|entry| match unrebuilt.get(&entry.address) {
            None => true,
            Some(why) => {
                preserved.push(PreservedEntry {
                    path: entry.path.clone(),
                    class: crate::io::reader::LinkClass::Hard,
                    encoded: entry.encoded.clone(),
                    reason: Some(why.clone()),
                    kind: PreservedKind::Unclassified,
                });
                false
            }
        });

        // The one thing a rebuilt shared-message table can break: an object
        // kept by its bytes keeps the heap IDs its header holds, and the
        // finalize gives the heap those IDs name back to the allocator. Every
        // object the registry holds is rewritten instead
        // ([`rebuilds_shared_messages`](Self::rebuilds_shared_messages)), so
        // this asks only the preserved ones, and names the object rather than
        // the feature — the file is appendable the moment nothing preserved
        // holds a heap ID or hides a subtree that might.
        if sohm.is_some() {
            for entry in &preserved {
                if !matches!(entry.class, crate::io::reader::LinkClass::Hard) {
                    continue;
                }
                let Ok((link, _)) = LinkMessage::decode(&entry.encoded, &meta.ctx) else {
                    continue;
                };
                let LinkTarget::Hard { address } = link.target else {
                    continue;
                };
                if let Some(blocks) = crate::io::object_header_io::blocks_shared_message_rebuild(
                    &mut handle,
                    &meta,
                    address,
                )? {
                    let why = entry
                        .reason
                        .as_deref()
                        .unwrap_or("this writer cannot model it");
                    return Err(crate::io::IoError::Unsupported(format!(
                        "cannot open this file for appending: '{}' {blocks}, but {why}, so \
                         its header keeps the bytes it has while the append lays the \
                         shared-message table out afresh",
                        entry.path
                    )));
                }
            }
        }

        // Rebuild the hard-link registry from the alias entries set aside
        // above, so the H5Ldelete semantics survive a reopen. An alias whose
        // target the walk could not model is not here at all: it was
        // preserved by its own bytes, exactly as the first link to that
        // object was.
        let mut hard_links: Vec<HardLink> = Vec::new();
        for HardEntry {
            path,
            address: addr,
            ..
        } in alias_entries
        {
            let target = if let Some(di) = existing_datasets
                .iter()
                .position(|d| d.obj_header_addr == addr)
            {
                HardLinkTarget::Dataset(di)
            } else if let Some(gi) = groups
                .iter()
                .position(|g| g.obj_header_written_addr == Some(addr))
            {
                HardLinkTarget::Group(gi)
            } else {
                continue;
            };
            let (parent, link_name) = match path.rsplit_once('/') {
                None => (None, path),
                Some((dir, leaf)) => {
                    ensure_groups_for(dir, &mut groups, &mut group_index_map, &mut group_headers);
                    (
                        group_index_map.get(&format!("/{dir}")).copied(),
                        leaf.to_string(),
                    )
                }
            };
            hard_links.push(HardLink {
                parent,
                name: link_name,
                target,
                creation_seq: 0,
            });
        }

        // Attach every link the writer cannot express to the group that
        // holds it, so the rewrite of that group's header emits it again.
        // `ensure_groups_for` registers the parent chain, which matters for
        // a group whose only content is such a link: nothing else would put
        // it in the registry, and the close would drop group and link alike.
        let mut preserved_links: Vec<PreservedLink> = Vec::new();
        for PreservedEntry {
            path,
            class,
            encoded,
            reason,
            kind,
        } in preserved
        {
            let (parent, link_name) = match path.rsplit_once('/') {
                None => (None, path),
                Some((dir, leaf)) => {
                    ensure_groups_for(dir, &mut groups, &mut group_index_map, &mut group_headers);
                    (
                        group_index_map.get(&format!("/{dir}")).copied(),
                        leaf.to_string(),
                    )
                }
            };
            let (link, _) = LinkMessage::decode(&encoded, &meta.ctx)?;
            preserved_links.push(PreservedLink {
                parent,
                name: link_name,
                class,
                link,
                encoded,
                reason,
                kind,
                creation_seq: 0,
            });
        }

        // Stamp the creation sequence of every reopened link. A group that
        // tracks creation order (every NetCDF-4 group) recorded it on each
        // link, and `group_links` sorts by this sequence before renumbering,
        // so the stored order is what keeps an append session from reordering
        // the group — netcdf-c lists variables, and numbers them, in creation
        // order. Links with no stored order (untracked groups) fall back to
        // discovery order: datasets, then groups, then the hard links found
        // beside them, then the links kept by their bytes, all after every
        // stored order so new links stay last.
        let mut creation_seq = link_corder
            .values()
            .copied()
            .filter(|c| *c >= 0)
            .max()
            .map_or(0, |max| max as u64 + 1);
        let mut stamp = |path: &str| -> u64 {
            match link_corder.get(path.trim_start_matches('/')) {
                Some(&corder) if corder >= 0 => corder as u64,
                _ => {
                    let seq = creation_seq;
                    creation_seq += 1;
                    seq
                }
            }
        };
        for d in &mut existing_datasets {
            d.creation_seq = stamp(&d.name);
        }
        for g in &mut groups {
            g.creation_seq = stamp(&g.name);
        }
        let link_path = |parent: Option<usize>, name: &str| match parent {
            Some(p) => format!("{}/{}", groups[p].name.trim_start_matches('/'), name),
            None => name.to_string(),
        };
        for l in &mut hard_links {
            l.creation_seq = stamp(&link_path(l.parent, &l.name));
        }
        for l in &mut preserved_links {
            l.creation_seq = stamp(&link_path(l.parent, &l.name));
        }

        // The strategy is the file's, not this session's: a paged file
        // allocates on its own page grid however it was opened, `persist`
        // deciding only whether the managers survive the close.
        let allocator = FileAllocator::with_policy(
            file_size,
            ext.file_space_info
                .as_ref()
                .map_or(free_space::SpacePolicy::Aggr, |info| {
                    free_space::SpacePolicy::for_message(info)
                }),
        );
        // The sections the file's own managers recorded are free space, so
        // they are what this session allocates from first — `H5MF_alloc` asks
        // the free-space manager before it bumps the end of the file, and a
        // reopen that skipped this would grow a file that had room.
        allocator.reset_free_list(&reopened_free_space.sections);

        // Now that every object has its registry index, key the dense storage
        // found on disk by the scope that will supersede it. A group the link
        // walk saw but never registered is not rewritten either, so leaving it
        // out is what keeps its storage referenced.
        let mut superseded = SupersededDense {
            attrs: dataset_dense
                .into_iter()
                .map(|(di, ainfo)| (AttrScope::Dataset(di), ainfo))
                .collect(),
            links: HashMap::new(),
        };
        superseded
            .attrs
            .extend(root_dense.attrs.map(|a| (AttrScope::Root, a)));
        superseded
            .links
            .extend(root_dense.links.map(|l| (LinkScope::Root, l)));
        for (name, dense) in group_dense {
            let Some(&gidx) = group_index_map.get(&format!("/{name}")) else {
                continue;
            };
            superseded
                .attrs
                .extend(dense.attrs.map(|a| (AttrScope::Group(gidx), a)));
            superseded
                .links
                .extend(dense.links.map(|l| (LinkScope::Group(gidx), l)));
        }
        let superseded = (!superseded.attrs.is_empty() || !superseded.links.is_empty())
            .then(|| Box::new(superseded));

        // The same keying for the symbol-table storage. Built from the headers
        // alone, not from the superblock version: a group whose header carried
        // no Symbol Table message contributes nothing — what happens to a group
        // libhdf5 wrote at a newer bound inside an otherwise classic file — and
        // one that carried it keeps its storage even where the superblock is
        // version 2, which is what a file with shared messages is.
        let mut stabs: HashMap<LinkScope, StabExtents> = HashMap::new();
        stabs.extend(root_stab.map(|s| (LinkScope::Root, s)));
        for (name, extents) in group_stabs {
            if let Some(&gidx) = group_index_map.get(&format!("/{name}")) {
                stabs.insert(LinkScope::Group(gidx), extents);
            }
        }
        let symbol_tables = SymbolTables {
            found: stabs.keys().copied().collect(),
            superseded: Slot::new(stabs),
            written: Slot::new(HashMap::new()),
        };

        // The superblock the close re-emits, and the generation every message
        // this session encodes belongs to.
        let legacy = legacy.map(|superblock| Box::new(LegacyFile { superblock }));

        // Wrap the reconstructed plain vecs into the per-slot registry. The
        // reconstruction logic above runs single-threaded on local `Vec`s;
        // only the final hand-off needs the `Shared<Slot<_>>` shape.
        let datasets = existing_datasets
            .into_iter()
            .map(|i| Shared::new(DatasetCell::new(i)))
            .collect();
        let groups = groups
            .into_iter()
            .map(|g| Shared::new(Slot::new(g)))
            .collect();

        let writer = Self {
            handle,
            allocator,
            ctx,
            datasets: Slot::new(datasets),
            groups: Slot::new(groups),
            hard_links: Slot::new(hard_links),
            // A reopen carries the soft and external links it found as
            // `preserved_links`, byte for byte; this list holds only the ones
            // created in this session.
            symbolic_links: Slot::new(Vec::new()),
            committed_datatypes: Slot::new(Vec::new()),
            preserved_links: Slot::new(preserved_links),
            name_index: Slot::new(Box::new(NameIndex::new())),
            root_attributes: Slot::new(root_attributes),
            create_lock: Slot::new(()),
            // A reopen names no bound, so the session appends at the same
            // default a create uses. `set_libver_bound` is where a caller
            // names one, exactly as `H5Fopen` takes a fapl.
            libver: None,
            closed: false,
            swmr_active: false,
            cwfs: Slot::new(Vec::new()),
            root_group_addr: None,
            superseded_root_header: root_header_blocks,
            // The version the file already has, written back unchanged.
            superblock_version: SuperblockVersion::Existing(version),
            // The reopened file's own policy, so objects added in this
            // session are made the way the file already declares.
            root_track_order,
            root_times,
            dense_attributes: Slot::new(HashMap::new()),
            swmr_published_attrs: Slot::new(HashMap::new()),
            dense_links: Slot::new(HashMap::new()),
            superseded_dense: Slot::new(superseded),
            track_order: root_track_order,
            // Not recovered from the file the way the creation-order policy
            // is: a version-1 header leaves no trace of whether the object was
            // tracking times, so there is nothing on disk to read the policy
            // back from. An object added to a reopened file gets this writer's
            // own default, the same one a created file starts at.
            track_times: false,
            next_creation_seq: Slot::new(creation_seq),
            pending_object_references: Slot::new(Vec::new()),
            pending_heap_references: Slot::new(Vec::new()),
            attribute_references: Slot::new(Vec::new()),
            legacy,
            symbol_tables,
            // The ranks the superblock or its extension declared, which every
            // v1-B-tree and symbol-table node this session writes is sized by.
            btree: meta.btree,
            extension,
            free_space: reopened_free_space.state,
            // The indexes the file was created with, and the blocks its
            // current table occupies; the next finalize lays a new table out
            // over them from the whole message set.
            sohm,
            source_dir: source_dir_of(path)?,
            path: path.to_path_buf(),
        };
        // The link graph is complete only now, so this is the first point the
        // count each on-disk header was written with can be read off it: in a
        // well-formed file the links the walk found reaching an object *are*
        // that count, so nothing has to be decoded out of the headers.
        for i in 0..writer.dataset_count() {
            let nlink = writer.object_link_count(HardLinkTarget::Dataset(i));
            writer.ds(i).lock().nlink_written = nlink;
        }
        Ok(writer)
    }

    /// Return the names of all datasets created so far.
    pub fn dataset_names(&self) -> Vec<String> {
        self.dataset_refs()
            .iter()
            .filter_map(|d| {
                let g = d.lock();
                (!g.deleted).then(|| g.name.clone())
            })
            .collect()
    }

    /// Find a dataset index by name. Like `H5Dopen`, the name may be any
    /// link path to the dataset: a user hard link's path — or a path
    /// whose group components pass through such links — resolves to its
    /// target.
    pub fn dataset_index(&self, name: &str) -> Option<usize> {
        let name = self.canonical_dataset_path(name);
        self.dataset_refs()
            .iter()
            .position(|d| {
                let g = d.lock();
                g.name == name && !g.deleted
            })
            .or_else(|| {
                self.hard_links_vec().iter().find_map(|l| match l.target {
                    HardLinkTarget::Dataset(i)
                        if self.hard_link_emitted(l) && self.hard_link_full_path(l) == name =>
                    {
                        Some(i)
                    }
                    _ => None,
                })
            })
    }

    /// Reconstruct the fields a writer-mode `H5Dataset` handle needs for the
    /// dataset at `index`, and open it under `access`. Single owner of this
    /// mapping so `H5File::dataset_writer`, `H5Group::dataset_writer`, and
    /// the vlen-string helpers all agree — including on
    /// [`bind_efile_prefix`](Self::bind_efile_prefix), which no handle site
    /// can then forget to run.
    pub(crate) fn dataset_handle_parts(
        &self,
        index: usize,
        access: &DatasetAccess,
    ) -> IoResult<DatasetHandleParts> {
        let open = self.bind_efile_prefix(index, access)?;
        let ds = self.ds(index);
        let g = ds.lock();
        Ok(DatasetHandleParts {
            element_size: g.datatype.element_size() as usize,
            chunk_index: g.chunk_index_kind(),
            open,
            access: access.clone(),
            is_null: g.dataspace.is_null(),
        })
    }

    /// Put `access`'s external file prefix in force for the dataset at
    /// `index`, or join the open that already settled one.
    ///
    /// INVARIANT: every write of an externally stored dataset's raw bytes
    /// joins its slot names against the prefix an *open* settled, and this is
    /// the only place that settles one. `write_contiguous_bytes` reads it and
    /// nothing else writes it, so a write cannot resolve a prefix of its own
    /// and land bytes where a read under the same properties would not look
    /// for them.
    ///
    /// First open wins, and a joining open may not disagree: `H5D__open_name`
    /// compares its own expanded prefix against the open dataset's and fails
    /// when they differ (H5Dint.c:1533-1545). Measured under libhdf5 1.14.6
    /// and 2.0.0, with a dataset created through a dapl naming a directory
    /// and its handle still alive: a second open naming another directory is
    /// refused, one naming the same directory joins, one naming none is
    /// refused too, and with `HDF5_EXTFILE_PREFIX` set — which shadows every
    /// property, so all three expand alike — none of them is. Dropping every
    /// handle releases the answer and the next open settles it afresh, which
    /// the same measurement confirms.
    ///
    /// Returns the token that keeps the open alive, `None` for a dataset
    /// whose raw data is in this file and which therefore has no prefix to
    /// agree about.
    pub(crate) fn bind_efile_prefix(
        &self,
        index: usize,
        access: &DatasetAccess,
    ) -> IoResult<Option<crate::io::reader::DatasetOpenToken>> {
        let ds = self.ds(index);
        let mut g = ds.lock();
        let source_dir = &self.source_dir;
        let Some(ext) = g.external.as_mut() else {
            return Ok(None);
        };
        let want =
            crate::io::reader::resolve_extfile_prefix(access.efile_prefix_value(), source_dir);
        if let Some(open) = ext.prefix.open.upgrade() {
            if ext.prefix.expanded != want {
                let name = g.name.clone();
                return Err(crate::io::IoError::InvalidState(format!(
                    "dataset {name:?} is already open under a different external file                      prefix, and libhdf5 refuses to join an open that disagrees about one"
                )));
            }
            return Ok(Some(open));
        }
        let token: crate::io::reader::DatasetOpenToken = std::sync::Arc::new(());
        ext.prefix = EfilePrefix {
            expanded: want,
            open: std::sync::Arc::downgrade(&token),
        };
        Ok(Some(token))
    }

    /// Reject a name some other link in the file already occupies.
    ///
    /// `name` is the registry's full-path form, with no leading `/`. HDF5
    /// requires link names to be unique within their group, and every kind of
    /// link this writer can emit competes for the same name: a dataset's own
    /// link, a group's, a user hard link, a soft or external link, and a link
    /// a reopen is carrying through verbatim. This is the one place that list
    /// is written down, so a creator cannot be blind to a kind it does not
    /// itself make — nor a kind added after it.
    fn ensure_name_free(&self, name: &str) -> IoResult<()> {
        let holder = self.name_holder(name);
        // The index is a filter over the registries, not a second copy of
        // them, so a debug build re-derives the answer on every create: a
        // name it failed to record surfaces as a failing assertion in the
        // suite rather than as two links of one name in somebody's file.
        #[cfg(debug_assertions)]
        assert_eq!(
            holder,
            self.scan_name_holder(name),
            "the name index disagrees with the registries for '{name}'"
        );
        match holder {
            None => Ok(()),
            Some(kind) => Err(crate::io::IoError::InvalidState(format!(
                "a {kind} named '{name}' already exists"
            ))),
        }
    }

    /// What already holds `name`, or `None` if it is free.
    ///
    /// The kinds answer in a fixed order — dataset, group, committed
    /// datatype, hard link, symbolic link, preserved link — because the
    /// refusal names the first one that holds it. [`NameIndex`] narrows each
    /// kind to the entries that ever took this name; every candidate is then
    /// put through the same predicate the full scan used, so a hit left
    /// behind by a delete or a rename answers exactly as an absent one does.
    fn name_holder(&self, name: &str) -> Option<&'static str> {
        self.build_name_index();
        let hits: Vec<NameHit> = {
            let index = self.name_index.lock();
            index.map.as_ref().and_then(|m| m.get(name))?.clone()
        };
        for hit in &hits {
            if let NameHit::Dataset(i) = *hit {
                let ds = self.ds(i);
                let d = ds.lock();
                if !d.deleted && d.name == name {
                    return Some("dataset");
                }
            }
        }
        for hit in &hits {
            if let NameHit::Group(i) = *hit {
                let grp = self.grp(i);
                let g = grp.lock();
                if !g.deleted && g.name.trim_start_matches('/') == name {
                    return Some("group");
                }
            }
        }
        for hit in &hits {
            if let NameHit::Datatype(i) = *hit {
                // The registry lock goes before `parent_alive` takes a group
                // slot, never across it.
                let (parent, held) = {
                    let reg = self.committed_datatypes.lock();
                    (reg[i].parent, reg[i].name == name)
                };
                if held && self.parent_alive(parent) {
                    return Some("committed datatype");
                }
            }
        }
        if hits.contains(&NameHit::HardLink)
            && self
                .hard_links_vec()
                .iter()
                .any(|l| self.hard_link_emitted(l) && self.hard_link_full_path(l) == name)
        {
            return Some("hard link");
        }
        if hits.contains(&NameHit::SymbolicLink)
            && self
                .symbolic_links_vec()
                .iter()
                .any(|l| self.symbolic_link_emitted(l) && self.symbolic_link_full_path(l) == name)
        {
            return Some("link");
        }
        // A preserved link occupies its name in the group just as a modelled
        // one does; both are emitted, and two link messages of one name in a
        // group is an invalid file.
        if hits.contains(&NameHit::PreservedLink)
            && self.preserved_link_paths().iter().any(|(p, _)| *p == name)
        {
            return Some("link");
        }
        None
    }

    /// The same answer read straight off the registries, which is what the
    /// index is checked against in a debug build.
    #[cfg(debug_assertions)]
    fn scan_name_holder(&self, name: &str) -> Option<&'static str> {
        if self.dataset_refs().iter().any(|d| {
            let g = d.lock();
            !g.deleted && g.name == name
        }) {
            return Some("dataset");
        }
        if self.group_refs().iter().any(|g| {
            let gg = g.lock();
            !gg.deleted && gg.name.trim_start_matches('/') == name
        }) {
            return Some("group");
        }
        if self
            .committed_datatypes_vec()
            .iter()
            .any(|c| self.parent_alive(c.parent) && c.name == name)
        {
            return Some("committed datatype");
        }
        if self
            .hard_links_vec()
            .iter()
            .any(|l| self.hard_link_emitted(l) && self.hard_link_full_path(l) == name)
        {
            return Some("hard link");
        }
        if self
            .symbolic_links_vec()
            .iter()
            .any(|l| self.symbolic_link_emitted(l) && self.symbolic_link_full_path(l) == name)
        {
            return Some("link");
        }
        if self.preserved_link_paths().iter().any(|(p, _)| *p == name) {
            return Some("link");
        }
        None
    }

    /// Build the name index unless it is already built.
    ///
    /// The walk takes the registry spines and their slots, so it runs with no
    /// index lock held — the writer never holds one lock across another — and
    /// the result is kept only if nothing renamed, created or unlinked
    /// anything while it ran.
    fn build_name_index(&self) {
        let epoch = {
            let index = self.name_index.lock();
            if index.map.is_some() {
                return;
            }
            index.epoch
        };
        let mut map: HashMap<String, Vec<NameHit>> = HashMap::new();
        for (i, ds) in self.dataset_refs().iter().enumerate() {
            let d = ds.lock();
            if !d.deleted {
                map.entry(d.name.clone())
                    .or_default()
                    .push(NameHit::Dataset(i));
            }
        }
        for (i, grp) in self.group_refs().iter().enumerate() {
            let g = grp.lock();
            if !g.deleted {
                map.entry(g.name.trim_start_matches('/').to_string())
                    .or_default()
                    .push(NameHit::Group(i));
            }
        }
        for (i, c) in self.committed_datatypes_vec().iter().enumerate() {
            map.entry(c.name.clone())
                .or_default()
                .push(NameHit::Datatype(i));
        }
        for l in self.hard_links_vec().iter() {
            map.entry(self.hard_link_full_path(l))
                .or_default()
                .push(NameHit::HardLink);
        }
        for l in self.symbolic_links_vec().iter() {
            map.entry(self.symbolic_link_full_path(l))
                .or_default()
                .push(NameHit::SymbolicLink);
        }
        for (path, _) in self.preserved_link_paths() {
            map.entry(path).or_default().push(NameHit::PreservedLink);
        }
        let mut index = self.name_index.lock();
        if index.map.is_none() && index.epoch == epoch {
            index.map = Some(map);
        }
    }

    /// Record that `hit` now holds `name` — the one way a new name enters the
    /// index, called from every push that gives a registry entry a name.
    fn register_name(&self, name: &str, hit: NameHit) {
        self.name_index.lock().insert(name, hit);
    }

    /// Drop the index because something moved names wholesale (a group
    /// rename carries its subtree and every link path under it).
    fn forget_name_index(&self) {
        self.name_index.lock().forget();
    }

    /// Delete a dataset name, with libhdf5's `H5Ldelete` semantics: a name
    /// is only a link. If `name` is a user hard link's path, just that
    /// link is removed and the object is untouched. If it is the tree name
    /// and a user hard link still names the object, the object survives
    /// under it — the link becomes the primary name and nothing is freed.
    /// Only deleting the *last* name soft-deletes the object and frees the
    /// file space it owned: its chunk blocks and chunk-index structures
    /// (or contiguous data block), the global-heap objects of its
    /// variable-length data and attributes, and — on a reopened file — the
    /// on-disk object header block. The freed space is reused by later
    /// allocations in this session; the file does not shrink.
    ///
    /// Refused while SWMR streaming is active: a live reader may hold any
    /// of those addresses (libhdf5 forbids link deletion during SWMR
    /// writes too).
    pub fn delete_dataset(&self, name: &str) -> IoResult<()> {
        if self.swmr_active {
            return Err(swmr_delete_error(name));
        }
        self.reject_external_traversal(name)?;
        // The gate keeps the link list and child lists still while this
        // delete reads and rewrites them (create_lock → op → slot order,
        // the same as every creator).
        let _create = self.create_lock.lock();
        // `H5Ldelete` resolves the path through links only *up to* the
        // leaf — the leaf is what gets deleted, so a leaf naming a user
        // link must stay literal and be unlinked, not its target.
        let name = match name.rsplit_once('/') {
            None => name.to_string(),
            Some((dir, leaf)) => format!(
                "{}/{leaf}",
                self.canonical_group_path(&format!("/{dir}"))
                    .trim_start_matches('/')
            ),
        };
        let refs = self.dataset_refs();
        let idx = match refs.iter().position(|d| {
            let g = d.lock();
            g.name == name && !g.deleted
        }) {
            Some(i) => i,
            None => {
                // Not a tree name — the path may name a user hard link,
                // and deleting a link path unlinks just that link (the
                // creation collision checks keep the two namespaces
                // disjoint, so the order of the lookups cannot matter).
                let link = self.hard_links_vec().iter().position(|l| {
                    self.hard_link_emitted(l)
                        && matches!(l.target, HardLinkTarget::Dataset(_))
                        && self.hard_link_full_path(l) == name
                });
                let Some(pos) = link else {
                    return Err(crate::io::IoError::NotFound(name));
                };
                self.hard_links.lock().remove(pos);
                return Ok(());
            }
        };
        // A surviving hard link keeps the object: promote the first one to
        // the primary name and delete nothing.
        let promote = self.hard_links_vec().iter().position(|l| {
            self.hard_link_emitted(l) && matches!(l.target, HardLinkTarget::Dataset(i) if i == idx)
        });
        if let Some(pos) = promote {
            self.promote_dataset_to_link(idx, pos);
            return Ok(());
        }
        refs[idx].lock().deleted = true;
        // Remove from parent group's child_datasets
        for grp in self.group_refs() {
            grp.lock().child_datasets.retain(|&di| di != idx);
        }
        self.purge_dead_links();
        let ds = self.ds(idx);
        let _op = ds.op.lock();
        self.release_dataset_storage(idx)
    }

    /// Soft-delete a group and all its child datasets and sub-groups,
    /// freeing every deleted object's file space the way
    /// [`delete_dataset`](Self::delete_dataset) does — with the same
    /// `H5Ldelete` semantics: a `name` that is a user hard link's path
    /// unlinks just that link, and hard links from *outside* the subtree
    /// keep their targets. A dataset or group such a link names survives,
    /// re-homed under the link (a group brings its whole subtree with
    /// it); a link naming the deleted group itself turns the call into a
    /// pure rename and nothing is freed. Refused while SWMR streaming is
    /// active, same rule as `delete_dataset`.
    pub fn delete_group(&self, name: &str) -> IoResult<()> {
        if self.swmr_active {
            return Err(swmr_delete_error(name));
        }
        self.reject_external_traversal(name)?;
        // Same gate as `delete_dataset`: the pre-scan below and the
        // promotions must see a still link list and child lists.
        let _create = self.create_lock.lock();
        let name = if name.starts_with('/') {
            name.to_string()
        } else {
            format!("/{}", name)
        };
        // Leaf stays literal, directory resolves through links — the
        // same `H5Ldelete` rule as `delete_dataset`.
        let name = match name.rsplit_once('/') {
            Some((dir, leaf)) if !dir.is_empty() => {
                format!("{}/{leaf}", self.canonical_group_path(dir))
            }
            _ => name,
        };
        let groups = self.group_refs();
        let gidx = match groups.iter().position(|g| {
            let gg = g.lock();
            gg.name == name && !gg.deleted
        }) {
            Some(i) => i,
            None => {
                // Same `H5Ldelete` rule as `delete_dataset`: a path naming
                // a user hard link to a group unlinks just that link.
                let trimmed = name.trim_start_matches('/');
                let link = self.hard_links_vec().iter().position(|l| {
                    self.hard_link_emitted(l)
                        && matches!(l.target, HardLinkTarget::Group(_))
                        && self.hard_link_full_path(l) == trimmed
                });
                let Some(pos) = link else {
                    return Err(crate::io::IoError::NotFound(name.clone()));
                };
                self.hard_links.lock().remove(pos);
                return Ok(());
            }
        };

        // A link is "outside" when its parent group does not die with the
        // subtree; only outside links can keep their targets alive.
        fn outside(parent: Option<usize>, doomed_gs: &[usize]) -> bool {
            match parent {
                None => true,
                Some(pi) => !doomed_gs.contains(&pi),
            }
        }
        // A group an outside link names survives, re-homed with its whole
        // subtree under the link. Each promotion moves that subtree out of
        // the doomed set — and can turn a link inside it into an outside
        // one — so rescan from scratch until no promotable group is left.
        // Promoting `gidx` itself makes the delete a pure rename: return.
        let mut doomed_ds = Vec::new();
        let mut doomed_gs = Vec::new();
        loop {
            doomed_ds.clear();
            doomed_gs.clear();
            self.collect_live_subtree(gidx, &mut doomed_ds, &mut doomed_gs);
            let promote = self
                .hard_links_vec()
                .iter()
                .enumerate()
                .find_map(|(pos, l)| match l.target {
                    HardLinkTarget::Group(gi)
                        if self.hard_link_emitted(l)
                            && outside(l.parent, &doomed_gs)
                            && doomed_gs.contains(&gi) =>
                    {
                        Some((pos, gi))
                    }
                    _ => None,
                });
            let Some((pos, gi)) = promote else { break };
            self.promote_group_to_link(gi, pos);
            if gi == gidx {
                return Ok(());
            }
        }
        // A dataset an outside link names survives its container: re-home
        // it under the link now, so the marking pass below never sees it.
        for di in doomed_ds {
            let promote = self.hard_links_vec().iter().position(|l| {
                self.hard_link_emitted(l)
                    && outside(l.parent, &doomed_gs)
                    && matches!(l.target, HardLinkTarget::Dataset(i) if i == di)
            });
            if let Some(pos) = promote {
                self.promote_dataset_to_link(di, pos);
            }
        }

        let mut ds_deleted = Vec::new();
        let mut gs_deleted = Vec::new();
        self.delete_group_recursive(gidx, &mut ds_deleted, &mut gs_deleted);
        // Remove from parent's child_groups
        let parent = groups[gidx].lock().parent;
        if let Some(pidx) = parent {
            groups[pidx].lock().child_groups.retain(|&gi| gi != gidx);
        }
        self.purge_dead_links();
        // Free storage only after the whole subtree is marked: the lists
        // hold each object exactly once (the marking pass skips anything
        // already deleted), so nothing is freed twice.
        for di in ds_deleted {
            let ds = self.ds(di);
            let _op = ds.op.lock();
            self.release_dataset_storage(di)?;
        }
        for gi in gs_deleted {
            self.release_group_storage(gi)?;
        }
        Ok(())
    }

    /// Collect the live (not soft-deleted) members of `gidx`'s subtree,
    /// each exactly once, without changing anything — the read-only twin
    /// of [`delete_group_recursive`](Self::delete_group_recursive), for
    /// the pre-scan that must run before any marking.
    fn collect_live_subtree(&self, gidx: usize, ds_out: &mut Vec<usize>, gs_out: &mut Vec<usize>) {
        if gs_out.contains(&gidx) {
            return;
        }
        let (child_ds, child_gs) = {
            let grp = self.grp(gidx);
            let g = grp.lock();
            if g.deleted {
                return;
            }
            (g.child_datasets.clone(), g.child_groups.clone())
        };
        gs_out.push(gidx);
        for di in child_ds {
            if !self.ds(di).lock().deleted && !ds_out.contains(&di) {
                ds_out.push(di);
            }
        }
        for gi in child_gs {
            self.collect_live_subtree(gi, ds_out, gs_out);
        }
    }

    /// Re-home dataset `idx` under the hard link at `pos` in the link
    /// list — the surviving half of `H5Ldelete`: the link leaves the user
    /// list and becomes the dataset's primary (tree) name, in the link's
    /// parent group. Storage is untouched; any further links to the
    /// dataset stay in the list and keep resolving.
    fn promote_dataset_to_link(&self, idx: usize, pos: usize) {
        let link = self.hard_links.lock().remove(pos);
        let new_name = self.hard_link_full_path(&link);
        for grp in self.group_refs() {
            grp.lock().child_datasets.retain(|&di| di != idx);
        }
        if let Some(pi) = link.parent {
            self.grp(pi).lock().child_datasets.push(idx);
        }
        self.ds(idx).lock().name = new_name.clone();
        self.register_name(&new_name, NameHit::Dataset(idx));
    }

    /// The group counterpart of
    /// [`promote_dataset_to_link`](Self::promote_dataset_to_link): re-home
    /// group `gidx` under the hard link at `pos`, bringing its whole
    /// subtree with it. Names are stored as full paths, so every live
    /// descendant is renamed by prefix.
    fn promote_group_to_link(&self, gidx: usize, pos: usize) {
        let link = self.hard_links.lock().remove(pos);
        let new_name = format!("/{}", self.hard_link_full_path(&link));
        let old_name = self.grp(gidx).lock().name.clone();
        for grp in self.group_refs() {
            grp.lock().child_groups.retain(|&g| g != gidx);
        }
        {
            let grp = self.grp(gidx);
            let mut g = grp.lock();
            g.parent = link.parent;
            g.name = new_name.clone();
        }
        if let Some(pi) = link.parent {
            self.grp(pi).lock().child_groups.push(gidx);
        }

        let mut ds_in = Vec::new();
        let mut gs_in = Vec::new();
        self.collect_live_subtree(gidx, &mut ds_in, &mut gs_in);
        // Group names carry a leading '/' ("/a/b"), dataset names none
        // ("a/b/ds") — two prefix forms of the same rename.
        let old_grp_prefix = format!("{old_name}/");
        let new_grp_prefix = format!("{new_name}/");
        let old_ds_prefix = old_grp_prefix.trim_start_matches('/').to_string();
        let new_ds_prefix = new_grp_prefix.trim_start_matches('/').to_string();
        for gi in gs_in {
            if gi == gidx {
                continue;
            }
            let grp = self.grp(gi);
            let mut g = grp.lock();
            let renamed = g
                .name
                .strip_prefix(&old_grp_prefix)
                .map(|rest| format!("{new_grp_prefix}{rest}"));
            if let Some(n) = renamed {
                g.name = n;
            }
        }
        for di in ds_in {
            let ds = self.ds(di);
            let mut d = ds.lock();
            let renamed = d
                .name
                .strip_prefix(&old_ds_prefix)
                .map(|rest| format!("{new_ds_prefix}{rest}"));
            if let Some(n) = renamed {
                d.name = n;
            }
        }
        // A group carries its subtree and every link path under it, so far
        // more names moved than this function can enumerate: start over.
        self.forget_name_index();
    }

    /// Drop link entries that can no longer be emitted — their parent group
    /// or, for a hard link, their target object was just deleted — so the
    /// lists mirror what the file will hold instead of carrying suppressed
    /// zombies. Both kinds are purged here so a delete cannot clear one list
    /// and leave the other holding a name in a group that is gone.
    fn purge_dead_links(&self) {
        let dead: Vec<usize> = self
            .hard_links_vec()
            .iter()
            .enumerate()
            .filter(|(_, l)| !self.hard_link_emitted(l))
            .map(|(p, _)| p)
            .collect();
        let mut links = self.hard_links.lock();
        for p in dead.into_iter().rev() {
            links.remove(p);
        }
        drop(links);

        let dead: Vec<usize> = self
            .symbolic_links_vec()
            .iter()
            .enumerate()
            .filter(|(_, l)| !self.symbolic_link_emitted(l))
            .map(|(p, _)| p)
            .collect();
        let mut links = self.symbolic_links.lock();
        for p in dead.into_iter().rev() {
            links.remove(p);
        }
    }

    /// Mark `gidx` and its subtree deleted, appending each newly-deleted
    /// object's index to `ds_out` / `gs_out` exactly once — the caller
    /// frees their storage, and an object reachable twice (or a subtree
    /// already deleted) must not be freed twice.
    fn delete_group_recursive(
        &self,
        gidx: usize,
        ds_out: &mut Vec<usize>,
        gs_out: &mut Vec<usize>,
    ) {
        // Mark deleted and snapshot the child lists, releasing the group lock
        // before locking any dataset/child-group slot (spine → slot order).
        let (child_ds, child_gs) = {
            let grp = self.grp(gidx);
            let mut g = grp.lock();
            if g.deleted {
                return;
            }
            g.deleted = true;
            (g.child_datasets.clone(), g.child_groups.clone())
        };
        gs_out.push(gidx);
        for di in child_ds {
            let ds = self.ds(di);
            let mut d = ds.lock();
            if !d.deleted {
                d.deleted = true;
                ds_out.push(di);
            }
        }
        for gi in child_gs {
            self.delete_group_recursive(gi, ds_out, gs_out);
        }
    }

    /// Free everything a soft-deleted dataset owned. The single owner of
    /// delete-time reclamation, called only from the two delete paths with
    /// the dataset already marked deleted and its op lock held.
    ///
    /// A deleted dataset contributes nothing to finalize (the header,
    /// index-flush and append-flush loops all skip it), so nothing in the
    /// finalized file can reference the blocks freed here. Never runs under
    /// SWMR — the delete entry points refuse first.
    fn release_dataset_storage(&self, index: usize) -> IoResult<()> {
        use crate::format::messages::datatype::DatatypeMessage;
        let (indexed, ndims, contiguous, vlen_refs, attrs, header_blocks, mapping_list) = {
            let ds = self.ds(index);
            let mut m = ds.lock();
            let is_vlen = matches!(
                m.datatype,
                DatatypeMessage::VarLenString { .. } | DatatypeMessage::VarLenSequence { .. }
            );
            let mut vlen_refs = Vec::new();
            if is_vlen && m.contiguous_target().is_some_and(|t| t.is_storage()) {
                vlen_refs = vec![0u8; m.contiguous_size() as usize];
                self.read_contiguous_bytes(&m, 0, &mut vlen_refs)?;
            }
            // Buffered rows were never written to a chunk; they die with
            // the dataset instead of being flushed at close.
            m.append = None;
            let indexed = m.is_chunked();
            let contiguous = (!indexed && m.data_addr != UNDEF_ADDR && m.data_size > 0)
                .then_some((m.data_addr, m.data_size));
            m.data_addr = UNDEF_ADDR;
            m.data_size = 0;
            // The external files themselves are the application's, not this
            // file's, and neither is the name heap freed: `H5O_MSG_EFL`
            // installs no file-delete method, so libhdf5 leaves the heap block
            // behind too. Dropping the list is what stops a deleted dataset
            // still claiming storage.
            m.external = None;
            // The mapping list is this file's own metadata, so unlike the
            // external files above it *is* freed — `H5D__virtual_delete`
            // removes the heap object. The source datasets it named are
            // another file's and are left alone.
            let mapping_list = m
                .virtual_storage
                .take()
                .and_then(|v| u16::try_from(v.heap_index).ok().map(|i| (v.heap_addr, i)));
            let attrs = std::mem::take(&mut m.attributes);
            m.obj_header_written_addr = None;
            let header_blocks = std::mem::take(&mut m.obj_header_blocks);
            (
                indexed,
                m.dataspace.dims.len(),
                contiguous,
                vlen_refs,
                attrs,
                header_blocks,
                mapping_list,
            )
        };
        if let Some((addr, idx)) = mapping_list {
            self.remove_heap_objects([(addr, vec![idx])].into_iter().collect())?;
        }
        self.release_vlen_references(&vlen_refs)?;
        if indexed {
            // Prune to a zero extent: every stored chunk is entirely beyond
            // it, so the walk frees each chunk block and collects the vlen
            // references its bytes held (released inside).
            self.prune_chunks_beyond(index, &vec![0; ndims])?;
            self.free_chunk_index(index)?;
        } else if let Some((addr, size)) = contiguous {
            self.allocator.free(addr, size, FreeSpaceClass::RawData);
        }
        for attr in &attrs {
            self.release_attr_vlen(attr)?;
        }
        self.release_superseded_dense_attrs(AttrScope::Dataset(index))?;
        for (addr, size) in header_blocks {
            self.allocator.free(addr, size, FreeSpaceClass::Metadata);
        }
        Ok(())
    }

    /// Free a deleted group's file space: its attributes' global-heap
    /// objects and, on a reopened file, the on-disk header block. The
    /// group counterpart of
    /// [`release_dataset_storage`](Self::release_dataset_storage).
    fn release_group_storage(&self, gidx: usize) -> IoResult<()> {
        let (attrs, header_blocks) = {
            let grp = self.grp(gidx);
            let mut g = grp.lock();
            let attrs = std::mem::take(&mut g.attributes);
            g.obj_header_written_addr = None;
            (attrs, std::mem::take(&mut g.obj_header_blocks))
        };
        for attr in &attrs {
            self.release_attr_vlen(attr)?;
        }
        self.release_superseded_dense_attrs(AttrScope::Group(gidx))?;
        self.release_superseded_dense_links(LinkScope::Group(gidx))?;
        for (addr, size) in header_blocks {
            self.allocator.free(addr, size, FreeSpaceClass::Metadata);
        }
        Ok(())
    }

    /// Free the dense attribute storage a reopened header names, once, when
    /// this session stops naming it — because the header is being rewritten
    /// around fresh storage, or because the object was deleted.
    ///
    /// The single owner of that transition: nothing else removes an attribute
    /// entry from [`superseded_dense`](Self::superseded_dense), and this
    /// removes it as it frees, so no heap is freed twice or left half freed.
    /// An object whose storage was compact, or whose header this session
    /// keeps, has no entry and nothing happens.
    ///
    /// Never under SWMR: a live reader may still be walking the storage the
    /// published headers name, the same rule the superseded-header and
    /// relocated-chunk paths follow. The entry stays in place, unfreed.
    fn release_superseded_dense_attrs(&self, scope: AttrScope) -> IoResult<()> {
        if self.swmr_active {
            return Ok(());
        }
        let taken = self
            .superseded_dense
            .lock()
            .as_mut()
            .and_then(|s| s.attrs.remove(&scope));
        let Some(ainfo) = taken else {
            return Ok(());
        };
        self.release_dense_storage(
            ainfo.fractal_heap_address,
            ainfo.name_btree_address,
            ainfo.creation_order_btree_address,
        )
    }

    /// The link counterpart of
    /// [`release_superseded_dense_attrs`](Self::release_superseded_dense_attrs),
    /// under the same invariant and the same SWMR rule. Split from it because
    /// the two are superseded at different points of a finalize: attribute
    /// storage before the object headers are laid out, link storage after
    /// every one of them has an address.
    fn release_superseded_dense_links(&self, scope: LinkScope) -> IoResult<()> {
        if self.swmr_active {
            return Ok(());
        }
        let taken = self
            .superseded_dense
            .lock()
            .as_mut()
            .and_then(|s| s.links.remove(&scope));
        let Some(linfo) = taken else {
            return Ok(());
        };
        self.release_dense_storage(
            linfo.fractal_heap_address,
            linfo.name_btree_address,
            linfo.creation_order_btree_address,
        )
    }

    /// Return one dense storage's file space to the allocator: the fractal
    /// heap in full, its name index, and the creation-order index when the
    /// object had one.
    ///
    /// The extents come from walking the structures themselves rather than
    /// from re-deriving what a writer would have allocated, so storage
    /// libhdf5 laid out is freed as accurately as storage this crate wrote.
    /// Every walk here already ran once this session — the reopen read every
    /// attribute out of this heap through the same index — so a failure means
    /// the file changed underneath us, and surfacing it beats freeing a
    /// partial extent list.
    fn release_dense_storage(
        &self,
        heap_addr: u64,
        name_bt2_addr: u64,
        corder_bt2_addr: Option<u64>,
    ) -> IoResult<()> {
        use crate::format::chunk_index::btree_v2::collect_btree_v2_extents;
        use crate::format::fractal_heap::collect_heap_extents;

        let extents = self.handle.load_metadata(|| {
            let mut reader = crate::io::reader::HandleBlockReader {
                handle: &self.handle,
            };
            let mut extents = Vec::new();
            if heap_addr != UNDEF_ADDR {
                extents.extend(collect_heap_extents(heap_addr, &self.ctx, &mut reader)?);
            }
            for addr in [Some(name_bt2_addr), corder_bt2_addr]
                .into_iter()
                .flatten()
                .filter(|&a| a != UNDEF_ADDR)
            {
                extents.extend(collect_btree_v2_extents(addr, &self.ctx, &mut reader)?);
            }
            Ok::<_, crate::format::FormatError>(extents)
        })?;
        for (addr, len) in extents {
            self.allocator.free(addr, len, FreeSpaceClass::Metadata);
        }
        Ok(())
    }

    /// Free a deleted dataset's chunk-index structures, after the chunks
    /// themselves were freed by a zero-extent prune. Takes the index info
    /// out of the slot, so the dataset no longer claims chunked storage.
    ///
    /// Every block's size is recovered the way its allocation computed it:
    /// re-encoding the in-memory copy (EA header and index block, FA
    /// header and data block, BT2 header) or from the array geometry (EA
    /// super and data blocks, [`EaGeometry::sblk_size`] and
    /// [`EaGeometry::dblk_size`]; BT2 nodes are all `node_size`).
    fn free_chunk_index(&self, index: usize) -> IoResult<()> {
        let ds = self.ds(index);
        let mut m = ds.lock();
        let is_filtered = m.filter_pipeline.is_some();
        if let Some(c) = m.chunked.take() {
            let k = EaCodec::new(&c, m.datatype.element_size() as u64)?;
            let (sa, bits) = (self.ctx.sizeof_addr, k.max_nelmts_bits);
            let dblk_size =
                |u: usize| -> u64 { k.geo.dblk_size(u, sa, bits, k.raw_elmt_size(sa)) as u64 };
            let iblk_size = match &c.filt_iblk {
                Some(f) => f.encode(&self.ctx, k.chunk_size_len).len() as u64,
                None => c.ea_iblk.encoded_size(&self.ctx) as u64,
            };
            let (dblk_addrs, sblk_addrs) = c.iblk_addrs();
            // Data blocks addressed from the index block belong to the
            // first `iblock_nsblks` super blocks; each of those defines the
            // element count (and so the disk size) of its data blocks.
            let mut g = 0usize;
            'direct: for (u, sblk) in k.geo.sblk.iter().enumerate().take(k.geo.iblock_nsblks) {
                for _ in 0..sblk.ndblks {
                    let Some(&a) = dblk_addrs.get(g) else {
                        break 'direct;
                    };
                    g += 1;
                    if a != UNDEF_ADDR {
                        self.allocator
                            .free(a, dblk_size(u), FreeSpaceClass::Metadata);
                    }
                }
            }
            // A paged data block is one allocation, its pages included.
            for (off, &sa_addr) in sblk_addrs.iter().enumerate() {
                if sa_addr == UNDEF_ADDR {
                    continue;
                }
                let u = k.geo.iblock_nsblks + off;
                // The held super block may be one the file never got.
                let read;
                let sb = match &c.ea_cache.sblk {
                    Some(h) if h.addr == sa_addr => &h.sb,
                    _ => {
                        read = self.read_ea_sblk(&k, u, sa_addr)?;
                        &read
                    }
                };
                for &da in &sb.dblk_addrs {
                    if da != UNDEF_ADDR {
                        self.allocator
                            .free(da, dblk_size(u), FreeSpaceClass::Metadata);
                    }
                }
                self.allocator.free(
                    sa_addr,
                    k.geo.sblk_size(u, sa, bits) as u64,
                    FreeSpaceClass::Metadata,
                );
            }
            self.allocator
                .free(c.ea_iblk_addr, iblk_size, FreeSpaceClass::Metadata);
            self.allocator.free(
                c.ea_header_addr,
                c.ea_header.encoded_size(&self.ctx) as u64,
                FreeSpaceClass::Metadata,
            );
            return Ok(());
        }
        if let Some(fa) = m.fixed_array.take() {
            self.allocator.free(
                fa.fa_dblk_addr,
                fixed_array_dblk_disk_size(&self.ctx, &fa.fa_header),
                FreeSpaceClass::Metadata,
            );
            self.allocator.free(
                fa.fa_header_addr,
                fa.fa_header.encode(&self.ctx).len() as u64,
                FreeSpaceClass::Metadata,
            );
            return Ok(());
        }
        // The implicit index has no structure to free, only the one run of
        // chunk space it was given at create — which is the whole of its
        // storage, so nothing else can be leaked or double-freed here.
        if let Some(imp) = m.implicit.take() {
            self.allocator
                .free(imp.data_addr, imp.data_size, FreeSpaceClass::RawData);
            return Ok(());
        }
        // The single-chunk index has no structure of its own either: its one
        // chunk is the whole of its storage, addressed directly from the
        // layout message rather than any index this function's doc comment's
        // "chunks already freed by a zero-extent prune" applies to — so
        // freeing it here, if it was ever allocated, is the only place it
        // happens.
        if let Some(sc) = m.single_chunk.take() {
            if sc.data_addr != UNDEF_ADDR {
                let len = if is_filtered { sc.nbytes } else { sc.data_size };
                self.allocator
                    .free(sc.data_addr, len, FreeSpaceClass::RawData);
            }
            return Ok(());
        }
        // The version-1 B-tree owns nothing but its node blocks: the header
        // every other index has is, here, the root pointer inside the layout
        // message.
        if let Some(bt1) = m.btree_v1.take() {
            let element_size = m.datatype.element_size() as u64;
            let node_size = bt1
                .build_tree(element_size, self.ctx.sizeof_addr as usize)
                .node_size();
            for &a in &bt1.node_addrs {
                self.allocator
                    .free(a, node_size as u64, FreeSpaceClass::Metadata);
            }
            return Ok(());
        }
        if let Some(bt2) = m.btree_v2.take() {
            let tree = bt2.index.build_tree(&self.ctx);
            for node in &bt2.nodes {
                self.allocator
                    .free(node.addr, tree.node_size as u64, FreeSpaceClass::Metadata);
            }
            self.allocator.free(
                bt2.bt2_header_addr,
                tree.header(UNDEF_ADDR).encode(&self.ctx).len() as u64,
                FreeSpaceClass::Metadata,
            );
        }
        Ok(())
    }

    /// Return the chunk dimensions for a dataset, if chunked.
    ///
    /// Returns an owned `Vec` because the chunk geometry now lives behind the
    /// per-dataset [`Slot`]; it cannot be borrowed past the guard.
    pub fn dataset_chunk_dims(&self, index: usize) -> Option<Vec<u64>> {
        let ds = self.ds(index);
        let m = ds.lock();
        m.chunk_index_kind().map(|kind| match kind {
            ChunkIndexKind::ExtensibleArray => m.chunked.as_ref().unwrap().chunk_dims.clone(),
            ChunkIndexKind::FixedArray => m.fixed_array.as_ref().unwrap().chunk_dims.clone(),
            ChunkIndexKind::BtreeV2 => m.btree_v2.as_ref().unwrap().chunk_dims.clone(),
            ChunkIndexKind::Implicit => m.implicit.as_ref().unwrap().chunk_dims.clone(),
            ChunkIndexKind::SingleChunk => m.single_chunk.as_ref().unwrap().chunk_dims.clone(),
            ChunkIndexKind::BtreeV1 => m.btree_v1.as_ref().unwrap().chunk_dims.clone(),
        })
    }

    /// Return the current dimensions of a dataset.
    ///
    /// Returns an owned `Vec` because the dataspace now lives behind the
    /// per-dataset [`Slot`]; it cannot be borrowed past the guard.
    pub fn dataset_dims(&self, index: usize) -> Vec<u64> {
        self.ds(index).lock().dataspace.dims.clone()
    }

    /// Return the maximum extent a dataset declares, per dimension.
    ///
    /// An absent maximum shape means the shape is fixed at its current extent
    /// (libhdf5 defaults maxdims to dims at creation), so the current
    /// dimensions are returned; `H5S_UNLIMITED` is `u64::MAX`.
    pub fn dataset_max_dims(&self, index: usize) -> Vec<u64> {
        let ds = self.ds(index);
        let m = ds.lock();
        m.dataspace
            .max_dims
            .clone()
            .unwrap_or_else(|| m.dataspace.dims.clone())
    }

    /// Whether a dataset stores its raw data through a filter pipeline.
    ///
    /// The write paths ask before choosing how to hand a chunk over: an
    /// unfiltered chunk's bytes go to the file exactly as the caller holds
    /// them, while a filtered one has to be compressed first.
    pub(crate) fn dataset_is_filtered(&self, index: usize) -> bool {
        self.ds(index).lock().filter_pipeline.is_some()
    }

    /// Return the datatype a dataset declares on disk.
    ///
    /// The typed write paths need it to store bytes in the declared byte
    /// order; a reopened dataset handle has no copy of its own, and a cached
    /// one could disagree with what the header will say.
    pub fn dataset_datatype(&self, index: usize) -> DatatypeMessage {
        self.ds(index).lock().datatype.clone()
    }

    /// Create a group in the file hierarchy.
    ///
    /// `parent_path` is the full path of the parent group (e.g., "/" for root).
    /// `name` is the name of the new group (e.g., "detector").
    ///
    /// Returns the group index in the writer's group list.
    pub fn create_group(&self, parent_path: &str, name: &str) -> IoResult<usize> {
        // Hold the create gate across the uniqueness check and the registry
        // push so the two are atomic (see `create_lock`).
        let _create = self.create_lock.lock();
        // A parent path through hard links creates in the link's target,
        // as HDF5 traversal does.
        let parent_path = self.canonical_group_path(parent_path);
        let parent_path = parent_path.as_str();
        let full_name = if parent_path == "/" {
            format!("/{}", name)
        } else {
            format!("{}/{}", parent_path, name)
        };
        // Same rule as dataset creation: a path through a carried external
        // link names a group in the other file, which this writer cannot make.
        self.reject_external_traversal(&full_name)?;
        // `name` may itself carry path components; resolving the whole thing
        // is what keeps a '/' out of the link this group will be reached by.
        let (parent_idx, _leaf) = self.split_parent(full_name.trim_start_matches('/'))?;

        self.ensure_name_free(full_name.trim_start_matches('/'))?;

        let group_idx = self.push_group(GroupInfo {
            name: full_name,
            parent: parent_idx,
            creation_seq: self.take_creation_seq(),
            track_order: self.track_order,
            times: self.created_object_times(),
            child_datasets: Vec::new(),
            child_groups: Vec::new(),
            obj_header_addr: 0,
            obj_header_written_addr: None,
            obj_header_blocks: Vec::new(),
            deleted: false,
            attributes: Vec::new(),
        });

        // Register this group as a child of its parent
        if let Some(pidx) = parent_idx {
            self.grp(pidx).lock().child_groups.push(group_idx);
        }

        Ok(group_idx)
    }

    /// Register a dataset as belonging to a group.
    ///
    /// `group_path` is the full path of the group (e.g., "/detector").
    /// `ds_index` is the dataset index returned by `create_dataset`.
    pub fn assign_dataset_to_group(&self, group_path: &str, ds_index: usize) -> IoResult<()> {
        let group_path = self.canonical_group_path(group_path);
        let group_path = group_path.as_str();
        let groups = self.group_refs();
        let group_idx = groups
            .iter()
            .position(|g| {
                let gg = g.lock();
                gg.name == group_path && !gg.deleted
            })
            .ok_or_else(|| {
                crate::io::IoError::NotFound(format!("group '{}' not found", group_path))
            })?;
        // A move, not an addition: the create gate has already placed every
        // dataset from the path components of its name, so appending here
        // would leave one dataset linked from two groups at once.
        for g in &groups {
            g.lock().child_datasets.retain(|&d| d != ds_index);
        }
        groups[group_idx].lock().child_datasets.push(ds_index);
        Ok(())
    }

    /// Create a hard link: an additional name for an object that already
    /// exists in the file.
    ///
    /// No data is copied — the link and its target share one object header,
    /// exactly as `h5py` / libhdf5 hard links do.
    ///
    /// * `parent_group_path` — full path of the group that will hold the
    ///   link (`"/"` for the root group).
    /// * `link_name` — leaf name of the new link within that group.
    /// * `target_path` — full path of an existing dataset or group, with or
    ///   without a leading `/`.
    pub fn create_hard_link(
        &self,
        parent_group_path: &str,
        link_name: &str,
        target_path: &str,
    ) -> IoResult<()> {
        if link_name.is_empty() || link_name.contains('/') {
            return Err(crate::io::IoError::InvalidState(format!(
                "hard link name '{link_name}' must be a non-empty leaf name"
            )));
        }

        // Neither end may sit across a carried external link: the target
        // would be an object in the other file, and the link itself would be
        // a name in a group this writer does not own.
        self.reject_external_traversal(target_path)?;
        self.reject_external_traversal(&format!(
            "{}/{link_name}",
            parent_group_path.trim_end_matches('/')
        ))?;

        // Hold the create gate across the collision check and the hard-link
        // push so the two are atomic (see `create_lock`).
        let _create = self.create_lock.lock();
        // Both paths resolve through hard links, as HDF5 traversal does.
        let parent_group_path = self.canonical_group_path(parent_group_path);
        let parent_group_path = parent_group_path.as_str();

        // Resolve the parent group (None == root).
        let parent = if parent_group_path == "/" {
            None
        } else {
            Some(
                self.group_refs()
                    .iter()
                    .position(|g| {
                        let gg = g.lock();
                        gg.name == parent_group_path && !gg.deleted
                    })
                    .ok_or_else(|| {
                        crate::io::IoError::NotFound(format!(
                            "parent group '{parent_group_path}' not found"
                        ))
                    })?,
            )
        };

        // Resolve the target. Dataset names are stored without a leading
        // '/', group names with one — compare on the trimmed form. A
        // trailing '/' is tolerated too.
        let target_rel = self.canonical_dataset_path(target_path.trim_matches('/'));
        let target_rel = target_rel.as_str();
        if target_rel.is_empty() {
            return Err(crate::io::IoError::InvalidState(
                "cannot hard-link the root group".into(),
            ));
        }
        let target = self.resolve_object(target_rel).ok_or_else(|| {
            crate::io::IoError::NotFound(format!("hard link target '{target_path}' not found"))
        })?;

        // Reject a name already taken in the parent group.
        self.ensure_name_free(&self.link_full_path(parent, link_name))?;

        self.hard_links.lock().push(HardLink {
            parent,
            name: link_name.to_string(),
            target,
            creation_seq: self.take_creation_seq(),
        });
        self.register_name(&self.link_full_path(parent, link_name), NameHit::HardLink);
        Ok(())
    }

    /// Whether a hard link will actually be emitted: both its parent group
    /// and its target object must still be present (not soft-deleted).
    fn hard_link_emitted(&self, link: &HardLink) -> bool {
        let parent_ok = self.parent_alive(link.parent);
        let target_ok = match link.target {
            HardLinkTarget::Dataset(i) => !self.ds(i).lock().deleted,
            HardLinkTarget::Group(i) => !self.grp(i).lock().deleted,
        };
        parent_ok && target_ok
    }

    /// The full path a link occupies, with no leading `/` — the same form
    /// dataset names are stored in. The one place a parent index and a leaf
    /// name become a path, so every link kind answers the collision check in
    /// the same spelling.
    fn link_full_path(&self, parent: Option<usize>, name: &str) -> String {
        match parent {
            None => name.to_string(),
            Some(pi) => format!(
                "{}/{name}",
                self.grp(pi).lock().name.trim_start_matches('/')
            ),
        }
    }

    /// The full path a hard link occupies; see [`Self::link_full_path`].
    fn hard_link_full_path(&self, link: &HardLink) -> String {
        self.link_full_path(link.parent, &link.name)
    }

    /// Whether a symbolic link will actually be emitted: its parent group
    /// must still be present. There is no target to check — a soft or
    /// external link is allowed to dangle, and `H5Lcreate_soft` does not look
    /// at the path it stores.
    fn symbolic_link_emitted(&self, link: &SymbolicLink) -> bool {
        self.parent_alive(link.parent)
    }

    /// Whether the group that would hold a link still exists; `None` is the
    /// root group, which cannot be deleted.
    ///
    /// A deleted group's header is never written, so nothing it would have
    /// held is in the file — and the name is free again. Every registry
    /// decides that the same way, through here.
    fn parent_alive(&self, parent: Option<usize>) -> bool {
        match parent {
            None => true,
            Some(pi) => !self.grp(pi).lock().deleted,
        }
    }

    /// The full path a symbolic link occupies; see [`Self::link_full_path`].
    fn symbolic_link_full_path(&self, link: &SymbolicLink) -> String {
        self.link_full_path(link.parent, &link.name)
    }

    /// Create a soft or external link: a name in a group whose value is a
    /// path rather than an object.
    ///
    /// The single owner of symbolic-link creation — `H5Lcreate_soft` and
    /// `H5Lcreate_external` differ only in the value they store, and the
    /// name, parent and collision rules they share are all here.
    ///
    /// * `parent_group_path` — full path of the group that will hold the
    ///   link (`"/"` for the root group).
    /// * `link_name` — leaf name of the new link within that group.
    /// * `target` — the path this link names, and for an external link the
    ///   file holding it. Neither is resolved or required to exist: HDF5
    ///   answers a symbolic link at traversal time, so a dangling one is a
    ///   legal file.
    pub fn create_symbolic_link(
        &self,
        parent_group_path: &str,
        link_name: &str,
        target: LinkTarget,
    ) -> IoResult<()> {
        if link_name.is_empty() || link_name.contains('/') {
            return Err(crate::io::IoError::InvalidState(format!(
                "link name '{link_name}' must be a non-empty leaf name"
            )));
        }
        // `H5Lcreate_external` refuses an empty file or object name, and
        // stores the object path normalized; a link written here and one
        // libhdf5 writes from the same arguments then hold the same bytes.
        let target = match target {
            LinkTarget::External { file, path } => {
                if file.is_empty() || path.is_empty() {
                    return Err(crate::io::IoError::InvalidState(
                        "an external link needs both a file name and an object path".into(),
                    ));
                }
                LinkTarget::External {
                    file,
                    path: crate::format::messages::link::normalize_object_path(&path),
                }
            }
            other => other,
        };
        // The link itself would be a name in a group that lives in another
        // file; its *value* may name anything, including a path this writer
        // cannot follow, because nothing follows it here.
        self.reject_external_traversal(&format!(
            "{}/{link_name}",
            parent_group_path.trim_end_matches('/')
        ))?;

        let _create = self.create_lock.lock();
        let parent_group_path = self.canonical_group_path(parent_group_path);
        let parent_group_path = parent_group_path.as_str();
        let parent = if parent_group_path == "/" {
            None
        } else {
            Some(
                self.group_refs()
                    .iter()
                    .position(|g| {
                        let gg = g.lock();
                        gg.name == parent_group_path && !gg.deleted
                    })
                    .ok_or_else(|| {
                        crate::io::IoError::NotFound(format!(
                            "parent group '{parent_group_path}' not found"
                        ))
                    })?,
            )
        };

        self.ensure_name_free(&self.link_full_path(parent, link_name))?;
        self.symbolic_links.lock().push(SymbolicLink {
            parent,
            name: link_name.to_string(),
            target,
            creation_seq: self.take_creation_seq(),
        });
        self.register_name(
            &self.link_full_path(parent, link_name),
            NameHit::SymbolicLink,
        );
        Ok(())
    }

    // ---------------------------------------------------------- committed types

    /// Snapshot the committed-datatype list; see [`Self::hard_links_vec`].
    pub(crate) fn committed_datatypes_vec(&self) -> Vec<CommittedDatatype> {
        self.committed_datatypes.lock().clone()
    }

    /// The paths of every committed datatype a name still reaches, in
    /// creation order. One inside a deleted group is not among them: no link
    /// to it is emitted, so the file will not hold that name.
    ///
    /// Both halves of the file answer. A datatype an earlier session
    /// committed is carried by its bytes, not re-encoded, so it lives in the
    /// preserved-link list rather than the registry — and listing only the
    /// registry is what made this answer `[]` for a file whose every named
    /// type was committed before it was opened, while a reader of the same
    /// file named them all.
    pub(crate) fn committed_datatype_names(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .committed_datatypes_vec()
            .iter()
            .filter(|c| self.parent_alive(c.parent))
            .map(|c| c.name.clone())
            .collect();
        out.extend(
            self.preserved_links
                .lock()
                .iter()
                .filter(|l| l.kind == PreservedKind::NamedDatatype)
                .map(|l| self.preserved_link_full_path(l)),
        );
        out
    }

    /// Commit `datatype` as an object of its own under `name` —
    /// `H5Tcommit2`. Returns its index in the committed-datatype registry.
    ///
    /// The object holds one datatype message and nothing else. It goes
    /// through [`begin_create`](Self::begin_create) like a dataset, so its
    /// name is resolved to a real parent group, refused if taken, and refused
    /// if it would cross a carried external link.
    pub fn commit_datatype(&self, name: &str, datatype: DatatypeMessage) -> IoResult<usize> {
        let create = self.begin_create(name.trim_start_matches('/'))?;
        let entry = CommittedDatatype {
            name: create.name.clone(),
            parent: create.parent,
            datatype,
            creation_seq: self.take_creation_seq(),
            times: self.created_object_times(),
            obj_header_addr: 0,
        };
        let name = entry.name.clone();
        let idx = {
            let mut reg = self.committed_datatypes.lock();
            let idx = reg.len();
            reg.push(entry);
            idx
        };
        self.register_name(&name, NameHit::Datatype(idx));
        Ok(idx)
    }

    /// Resolve a committed datatype's path to its registry index and the type
    /// it holds — the pair a dataset needs to be built on it.
    ///
    /// Returned together so the caller cannot pair one committed type's index
    /// with another's datatype: the dataset's element width, dataspace and
    /// payload checks all come from the type, and its header names the index.
    pub(crate) fn committed_datatype_for_share(
        &self,
        name: &str,
    ) -> IoResult<(usize, DatatypeMessage)> {
        let name = self.canonical_dataset_path(name.trim_start_matches('/'));
        let all = self.committed_datatypes_vec();
        all.iter()
            .position(|c| self.parent_alive(c.parent) && c.name == name)
            .map(|i| (i, all[i].datatype.clone()))
            .ok_or_else(|| {
                crate::io::IoError::NotFound(format!("no committed datatype named '{name}'"))
            })
    }

    /// Record that dataset `dataset` stores its datatype as a pointer to the
    /// committed datatype `committed`.
    ///
    /// Takes an index [`committed_datatype_for_share`](Self::committed_datatype_for_share)
    /// produced, alongside the datatype from the same call, so the two cannot
    /// disagree and there is nothing here that can fail after the dataset
    /// exists.
    pub(crate) fn share_committed_type(&self, dataset: usize, committed: usize) {
        debug_assert!(committed < self.committed_datatypes.lock().len());
        self.ds(dataset).lock().committed_type = Some(CommittedTypeRef::Session(committed));
    }

    /// How many names reach the committed datatype `index`: the link that
    /// gave it its name, plus every live dataset that shares it.
    ///
    /// `H5O__shared_link_adj` counts a share as a link, which is why a type
    /// h5py commits and then builds one dataset on reports `rc == 2`. Zero
    /// means nothing reaches it at all — the group holding its name was
    /// deleted and no dataset shares it — and then it is not written.
    fn committed_datatype_refcount(&self, index: usize) -> u32 {
        let linked = {
            let parent = self.committed_datatypes.lock()[index].parent;
            u32::from(self.parent_alive(parent))
        };
        let shares = self
            .dataset_refs()
            .iter()
            .filter(|d| {
                let m = d.lock();
                !m.deleted && m.committed_type == Some(CommittedTypeRef::Session(index))
            })
            .count() as u32;
        linked + shares
    }

    /// Append the link naming each committed datatype whose parent group is
    /// `parent`. A committed datatype is reached by an ordinary hard link —
    /// what makes it a datatype rather than a group or a dataset is the one
    /// message in the header it points at.
    ///
    /// Only a live group's links are collected, and a live parent is itself a
    /// reference, so every address named here belongs to a header
    /// `write_committed_datatype_headers` wrote.
    fn push_committed_datatypes(&self, links: &mut Vec<(u64, LinkMessage)>, parent: Option<usize>) {
        for cd in self.committed_datatypes_vec() {
            if cd.parent != parent {
                continue;
            }
            let leaf = cd.name.rsplit('/').next().unwrap_or(&cd.name);
            links.push((cd.creation_seq, LinkMessage::hard(leaf, cd.obj_header_addr)));
        }
    }

    /// Rewrite a group path that passes through hard links into the tree
    /// path of the group it reaches — HDF5 traversal, where any link in a
    /// path component resolves to its target. Group-name form (leading
    /// `/`). Repeats because a substituted target's subtree can hold
    /// further links; bounded like libhdf5's link-traversal limit, so a
    /// link cycle cannot loop forever. A path with no link components
    /// (including one naming nothing at all) comes back unchanged.
    pub(crate) fn canonical_group_path(&self, path: &str) -> String {
        let mut path = path.to_string();
        for _ in 0..64 {
            // The longest emitted group-link path that is the whole of
            // `path` or a '/'-boundary prefix of it.
            let mut best: Option<(usize, usize)> = None; // (prefix len, target)
            for l in self.hard_links_vec() {
                let HardLinkTarget::Group(gi) = l.target else {
                    continue;
                };
                if !self.hard_link_emitted(&l) {
                    continue;
                }
                let lp = format!("/{}", self.hard_link_full_path(&l));
                let covers = path == lp || path.starts_with(&format!("{lp}/"));
                if covers && best.is_none_or(|(len, _)| lp.len() > len) {
                    best = Some((lp.len(), gi));
                }
            }
            let Some((len, gi)) = best else { break };
            let target_name = self.grp(gi).lock().name.clone();
            path = format!("{}{}", target_name, &path[len..]);
        }
        path
    }

    /// [`canonical_group_path`](Self::canonical_group_path) in the
    /// dataset-name form (no leading `/`): the leaf is a dataset, so only
    /// group links can appear as components and the whole path can go
    /// through the group rewrite unchanged.
    fn canonical_dataset_path(&self, name: &str) -> String {
        self.canonical_group_path(&format!("/{name}"))
            .trim_start_matches('/')
            .to_string()
    }

    /// Total number of hard links resolving to an object: its own tree link
    /// plus every emitted user-created hard link pointing at it.
    fn object_link_count(&self, target: HardLinkTarget) -> u32 {
        let same = |a: HardLinkTarget, b: HardLinkTarget| -> bool {
            matches!(
                (a, b),
                (HardLinkTarget::Dataset(x), HardLinkTarget::Dataset(y))
                    | (HardLinkTarget::Group(x), HardLinkTarget::Group(y))
                if x == y
            )
        };
        1 + self
            .hard_links_vec()
            .iter()
            .filter(|l| self.hard_link_emitted(l) && same(l.target, target))
            .count() as u32
    }

    /// The on-disk header address close keeps for dataset `index`, or `None`
    /// when close writes it a new header.
    ///
    /// A shared-message table laid out afresh reassigns every heap ID, so no
    /// existing header can keep its bytes then.
    fn kept_dataset_header(&self, index: usize) -> Option<u64> {
        if self.rebuilds_shared_messages() {
            return None;
        }
        let nlink = self.object_link_count(HardLinkTarget::Dataset(index));
        let ds = self.ds(index);
        let m = ds.lock();
        m.obj_header_written_addr
            .filter(|_| !m.deleted && !m.header_stale_with(nlink))
    }

    /// The object a path names, or `None` when nothing in the file does.
    ///
    /// `path` is the trimmed, hard-link-canonical form (no leading or
    /// trailing `/`) that dataset and group names compare against. The single
    /// owner of path→object resolution on the write side: hard links and
    /// object references must agree on what a path means, including that a
    /// path may itself be a user hard link — links have no chain (each points
    /// straight at the object header, as in libhdf5), so the existing link's
    /// target is the answer.
    pub(crate) fn resolve_object(&self, path: &str) -> Option<HardLinkTarget> {
        if let Some(idx) = self.dataset_refs().iter().position(|d| {
            let g = d.lock();
            !g.deleted && g.name.trim_start_matches('/') == path
        }) {
            return Some(HardLinkTarget::Dataset(idx));
        }
        if let Some(idx) = self.group_refs().iter().position(|g| {
            let gg = g.lock();
            !gg.deleted && gg.name.trim_start_matches('/') == path
        }) {
            return Some(HardLinkTarget::Group(idx));
        }
        self.hard_links_vec().iter().find_map(|l| {
            (self.hard_link_emitted(l) && self.hard_link_full_path(l) == path).then_some(l.target)
        })
    }

    /// The address of dataset `index`'s own contiguous block, for the two
    /// writers that stamp single elements into it by file offset — object and
    /// region references, whose values are only known once finalize has placed
    /// every object header.
    ///
    /// Refuses, rather than handing back an address that is not one, every
    /// dataset that has no such block: chunked, compact, unallocated, or with
    /// its raw data in files outside this one.
    fn local_element_block(&self, index: usize, what: &str) -> IoResult<u64> {
        let ds = self.ds(index);
        let m = ds.lock();
        match m.contiguous_target() {
            Some(ContiguousTarget::Local(addr)) => Ok(addr),
            Some(ContiguousTarget::External { .. }) => {
                Err(crate::io::IoError::InvalidState(format!(
                    "{what} are stamped into the dataset's own contiguous block, and \
                 dataset '{}' has none: its raw data lives in external files",
                    m.name
                )))
            }
            Some(ContiguousTarget::Virtual) => Err(crate::io::IoError::InvalidState(format!(
                "{what} are stamped into the dataset's own contiguous block, and \
                 dataset '{}' has none: it is virtual, and its elements come from \
                 the source datasets its mappings name",
                m.name
            ))),
            Some(ContiguousTarget::Compact) => Err(crate::io::IoError::InvalidState(format!(
                "{what} are stamped into the dataset's own contiguous block, and \
                 dataset '{}' has none: its data is stored compactly in its object header",
                m.name
            ))),
            None => Err(crate::io::IoError::InvalidState(format!(
                "{what} are stamped into contiguous storage; create the dataset \
                 without chunking"
            ))),
        }
    }

    /// Store object references naming `paths` into the elements of dataset
    /// `index` starting at `start`.
    ///
    /// The value of an `H5R_OBJECT1` element is its target's object header
    /// address, which finalize assigns, so what lands here is the target path;
    /// [`Self::write_object_reference_values`] writes the addresses. Elements
    /// never written keep the zero image libhdf5 reads back as a null
    /// reference.
    pub fn write_object_references(
        &self,
        index: usize,
        start: u64,
        paths: &[&str],
    ) -> IoResult<()> {
        let elements = {
            let ds = self.ds(index);
            let m = ds.lock();
            match &m.datatype {
                // Both generations of object reference: `H5T_STD_REF_OBJ` and
                // the 1.12 `H5T_STD_REF`. They differ only in the element
                // image, which `encode_reference_element` owns.
                DatatypeMessage::Reference {
                    kind: ReferenceKind::Object1 | ReferenceKind::Object2,
                    ..
                } => {}
                other => {
                    return Err(crate::io::IoError::InvalidState(format!(
                        "dataset '{}' has datatype {other}, not an object reference",
                        m.name
                    )))
                }
            }
            m.dataspace
                .dims
                .iter()
                .fold(1u64, |a, &d| a.saturating_mul(d))
        };
        // Refused here as well as at fixup time, so a dataset whose storage
        // cannot hold stamped elements is reported at the call that chose it.
        self.local_element_block(index, "object references")?;
        let end = start.saturating_add(paths.len() as u64);
        if end > elements {
            return Err(crate::io::IoError::InvalidState(format!(
                "elements {start}..{end} are outside the dataset's {elements}"
            )));
        }
        // Resolve now as well as at fixup time, so a path that names nothing
        // is reported at the call that got it wrong.
        for path in paths {
            self.object_reference_target(path)?;
        }
        let mut pending = self.pending_object_references.lock();
        for (i, path) in paths.iter().enumerate() {
            pending.push(PendingObjectReference {
                dataset: index,
                element: start + i as u64,
                target: (*path).to_string(),
            });
        }
        Ok(())
    }

    /// Record a hard link count of `rc` in `header`, if this file's format
    /// needs a message to carry it.
    ///
    /// A version-2 header carries the count in an Object Reference Count
    /// message, and only when more than one link reaches the object. A
    /// version-1 header carries it in its prefix and gets no message at all —
    /// `H5O_link_oh` gates every refcount-message operation on
    /// `oh->version > H5O_VERSION_1` (H5Oint.c:851), so a version-1 header
    /// holding one is a shape libhdf5 never writes.
    ///
    /// The message carries `H5O_MSG_FLAG_DONTSHARE`, which both refcount
    /// operations pass (H5Oint.c:874 append, H5Oint.c:864 write): the count is
    /// a property of this one object header, so a shared-message index that
    /// pointed several headers at one copy would make every object with the
    /// same link count share a single number.
    fn emit_refcount(&self, header: &mut ObjectHeader, rc: u32, format: ObjectFormat) {
        if rc > 1 && format == ObjectFormat::Modern {
            header.add_message(MSG_OBJ_REF_COUNT, MSG_FLAG_DONTSHARE, encode_refcount(rc));
        }
    }

    /// Encode `header` as `placement` lays it out, at the version this file's
    /// format calls for and with `rc` as the object's hard link count: every
    /// `(address, image)` pair to write, chunk 0 first.
    ///
    /// The count is passed rather than read off the header because the two
    /// versions carry it in different places — the version-1 prefix's `nlink`
    /// field, the version-2 Reference Count message
    /// [`emit_refcount`](Self::emit_refcount) already added — and only the
    /// caller knows it.
    ///
    /// INVARIANT: an object header's chunk 0 never moves once something in the
    /// file has named its address. A written header is rewritten over the
    /// chunk-0 block it already has, padded when the messages shrank and
    /// spilling into a continuation block of its own when they grew — the way
    /// `H5O__alloc_new_chunk` (H5Oalloc.c) grows a header libhdf5 cannot
    /// extend in place. That is what keeps every object reference already in
    /// the file — in a reference dataset, an attribute, a `REFERENCE_LIST`,
    /// whoever wrote them — resolving after this session. The one exception is
    /// a block too small to hold even the message naming a continuation, which
    /// [`place_header`](Self::place_header) gives up and replaces.
    ///
    /// A fresh header lives in the one block its address and encoded size
    /// describe: one whose messages overflow chunk 0 gets its continuation
    /// chunk immediately behind it in that same block, so the address is
    /// enough to free or supersede the whole header. libhdf5 would have grown
    /// chunk 0 into space that free rather than chaining onto it, but it reads
    /// a continuation chunk by the address and length its message states and
    /// cares nothing for where that lands.
    fn encode_header_in(
        &self,
        header: &ObjectHeader,
        rc: u32,
        format: ObjectFormat,
        placement: &HeaderPlacement,
    ) -> IoResult<Vec<(u64, Vec<u8>)>> {
        let plan = if placement.kept {
            header.plan_chunks_in(format, placement.size, &self.ctx)?
        } else {
            header.plan_chunks(format, self.chunk0_capacity(header, format), &self.ctx)?
        };
        let continuation_addr = match placement.continuation {
            Some((addr, _)) => addr,
            None => placement.addr + plan.chunk0_size as u64,
        };
        let (mut chunk0, continuation) =
            header.encode_chunked(&plan, format, &self.ctx, continuation_addr, rc)?;
        match (placement.continuation, continuation) {
            (Some((addr, _)), Some(image)) => Ok(vec![(placement.addr, chunk0), (addr, image)]),
            (None, Some(image)) => {
                chunk0.extend_from_slice(&image);
                Ok(vec![(placement.addr, chunk0)])
            }
            (None, None) => Ok(vec![(placement.addr, chunk0)]),
            (Some((addr, size)), None) => Err(crate::io::IoError::InvalidState(format!(
                "an object header was placed with a {size}-byte continuation block at \
                 {addr:#x} that it no longer needs; a message in it changed length \
                 once the addresses it names were known"
            ))),
        }
    }

    /// Reserve the blocks `header` will be written over, keeping `kept` — the
    /// chunk-0 block the object's existing header occupies — when there is
    /// one it can be written over.
    ///
    /// A header's layout does not depend on the addresses it carries, which is
    /// what lets the group pass hand every group header an address before it
    /// writes any of their content: every address is a fixed-width field.
    ///
    /// A kept block is given up only when it cannot describe the header at
    /// all: too narrow for the message naming a continuation chunk, or not a
    /// shape the header's version can pad (see `ObjectHeader::plan_chunks_in`).
    /// Then it is freed and the header gets a fresh block, exactly as a new
    /// object does — and the references naming it are the caller's to
    /// restamp, which the writer does for every one it registered.
    fn place_header(
        &mut self,
        header: &ObjectHeader,
        format: ObjectFormat,
        kept: Option<(u64, u64)>,
    ) -> IoResult<HeaderPlacement> {
        if let Some((addr, len)) = kept {
            let plan = usize::try_from(len)
                .ok()
                .and_then(|len| header.plan_chunks_in(format, len, &self.ctx).ok());
            match plan {
                Some(plan) => {
                    let continuation = (plan.continuation_size > 0).then(|| {
                        let size = plan.continuation_size;
                        let addr = self
                            .allocator
                            .allocate(size as u64, FreeSpaceClass::Metadata);
                        (addr, size)
                    });
                    return Ok(HeaderPlacement {
                        addr,
                        size: len as usize,
                        kept: true,
                        continuation,
                    });
                }
                // A block a SWMR reader may be walking stays allocated, as
                // everywhere else under `swmr_active`.
                None if !self.swmr_active => {
                    self.allocator.free(addr, len, FreeSpaceClass::Metadata);
                }
                None => {}
            }
        }
        let plan = header.plan_chunks(format, self.chunk0_capacity(header, format), &self.ctx)?;
        let size = plan.chunk0_size + plan.continuation_size;
        let addr = self
            .allocator
            .allocate(size as u64, FreeSpaceClass::Metadata);
        Ok(HeaderPlacement::fresh(addr, size))
    }

    /// How many bytes of messages `header`'s chunk 0 holds before the rest
    /// spill into a continuation chunk.
    ///
    /// libhdf5 sizes chunk 0 once, when the object header is created, and can
    /// only grow it while the space behind it is still free — so an object
    /// whose creation-time estimate covered every message it would ever hold
    /// keeps one chunk, and one whose estimate was a guess does not. A dataset
    /// or a committed datatype is created from messages already in hand
    /// (`H5D__update_oh_info`, `H5T__commit`), so its estimate is exact and
    /// this writer's exact fit is the same answer.
    ///
    /// A group is the exception: `H5G__obj_create_real` (H5Gobj.c:219) sizes
    /// its header for the link info and group info messages plus
    /// `H5G_CRT_GINFO_EST_NUM_ENTRIES` links of `H5G_CRT_GINFO_EST_NAME_LEN`
    /// characters, and nothing else — attributes above all — is in that
    /// estimate. The Link Info message is what identifies one: it is the
    /// message that makes an object a new-format group, and
    /// `H5G__obj_get_linfo` uses it for exactly this question.
    ///
    /// A version-1 header is written as one chunk whatever it holds: its
    /// groups keep their links in a symbol table, not in the header, so the
    /// estimate that makes a version-2 group spill never applies to one.
    fn chunk0_capacity(&self, header: &ObjectHeader, format: ObjectFormat) -> usize {
        if format == ObjectFormat::Legacy {
            return usize::MAX;
        }
        let envelope = header.message_envelope_size();
        let sized = |msg_type: u8| {
            header
                .messages
                .iter()
                .find(|m| m.msg_type == msg_type)
                .map(|m| envelope + m.data.len())
        };
        let Some(link_info) = sized(MSG_LINK_INFO) else {
            return usize::MAX;
        };
        // One estimated hard link: version, flags, a one-byte name length for
        // a name this short, the name, and the object header address.
        let link = envelope + 1 + 1 + 1 + EST_LINK_NAME_LEN + self.ctx.sizeof_addr as usize;
        link_info + sized(MSG_GROUP_INFO).unwrap_or(0) + EST_LINK_COUNT * link
    }

    /// The object an object reference's path names, as a hard-link target;
    /// `None` for the root group, which has no registry slot.
    fn object_reference_target(&self, path: &str) -> IoResult<Option<HardLinkTarget>> {
        let rel = self.canonical_dataset_path(path.trim_matches('/'));
        if rel.is_empty() {
            return Ok(None);
        }
        self.resolve_object(&rel)
            .map(Some)
            .ok_or_else(|| crate::io::IoError::NotFound(format!("reference target '{path}'")))
    }

    /// The object header address an object reference's `path` names, or zero
    /// when that object has not been given one yet.
    ///
    /// Zero is where the superblock sits, so it is never an object header's
    /// address. It is what every object reads as before
    /// [`allocate_object_headers`](Self::allocate_object_headers) runs, which
    /// is what lets the pass that measures a header stand in for the pass that
    /// writes it: an address is a fixed-width field, so the placeholder is the
    /// same size as the answer.
    fn object_reference_address(&self, path: &str) -> IoResult<u64> {
        Ok(match self.object_reference_target(path)? {
            Some(HardLinkTarget::Dataset(i)) => self.ds(i).lock().obj_header_addr,
            Some(HardLinkTarget::Group(i)) => self.grp(i).lock().obj_header_addr,
            None => self.root_group_addr.unwrap_or(0),
        })
    }

    /// `None` for an object created this session: its header is written at
    /// close.
    fn written_header_address(&self, path: &str) -> IoResult<Option<u64>> {
        Ok(match self.object_reference_target(path)? {
            Some(HardLinkTarget::Dataset(i)) => self.ds(i).lock().obj_header_written_addr,
            Some(HardLinkTarget::Group(i)) => self.grp(i).lock().obj_header_written_addr,
            None => self.superseded_root_header.first().map(|&(addr, _)| addr),
        })
    }

    /// `scope`'s attributes as this finalize will write them: the stored set,
    /// with every object-reference attribute's value said in the object header
    /// addresses assigned so far.
    ///
    /// The single owner of a reference attribute's value, and the only source
    /// an object header build may take an attribute set from. Nothing stored
    /// is mutated, so the pass that measures a header and the pass that writes
    /// it cannot disagree about anything but the addresses — which they cannot
    /// disagree about in length.
    ///
    /// INVARIANT: the stored attribute list is what says which attributes
    /// exist; a recorded reference value can only give a value to one already
    /// in it. So a value left behind by an object whose list was emptied — a
    /// deleted group or dataset — cannot put the attribute back, and a value
    /// whose attribute was replaced by one of another type is dropped at the
    /// replacement instead of reaching it (see
    /// [`forget_attribute_reference`](Self::forget_attribute_reference)).
    fn object_attributes(&self, scope: AttrScope) -> IoResult<Vec<AttributeEntry>> {
        self.stamped_attributes(scope, ReferenceAddresses::Assigned)
    }

    /// A reference attribute naming an object with no header on disk yet is
    /// unreadable: its zeros would read as a null reference.
    fn live_attributes(&self, scope: AttrScope) -> IoResult<Vec<AttributeEntry>> {
        self.stamped_attributes(scope, ReferenceAddresses::Written)
    }

    fn stamped_attributes(
        &self,
        scope: AttrScope,
        addresses: ReferenceAddresses,
    ) -> IoResult<Vec<AttributeEntry>> {
        let mut attrs = match scope {
            AttrScope::Root => self.root_attributes.lock().clone(),
            AttrScope::Group(gi) => self.grp(gi).lock().attributes.clone(),
            AttrScope::Dataset(i) => self.ds(i).lock().attributes.clone(),
        };
        // Snapshot first: resolving a path locks group and dataset slots.
        let values: Vec<(String, Vec<String>, usize)> = self
            .attribute_references
            .lock()
            .iter()
            .filter(|r| r.scope == scope)
            .map(|r| (r.name.clone(), r.targets.clone(), r.stride))
            .collect();
        let width = self.ctx.sizeof_addr as usize;
        for (name, targets, stride) in values {
            let Some(pos) = attrs.iter().position(|a| a.name() == name) else {
                continue;
            };
            let Some(msg) = attrs[pos].readable() else {
                continue;
            };
            let mut msg = msg.clone();
            let mut unwritten = None;
            for (i, target) in targets.iter().enumerate() {
                let at = i * stride;
                let held = msg.data.len();
                let slot = msg.data.get_mut(at..at + width).ok_or_else(|| {
                    crate::io::IoError::InvalidState(format!(
                        "attribute '{name}' holds {held} bytes, too few for reference {i} at {at}"
                    ))
                })?;
                let address = match addresses {
                    ReferenceAddresses::Assigned => self.object_reference_address(target)?,
                    ReferenceAddresses::Written => match self.written_header_address(target)? {
                        Some(address) => address,
                        None => {
                            unwritten = Some(target);
                            break;
                        }
                    },
                };
                slot.copy_from_slice(&address.to_le_bytes()[..width]);
            }
            let creation_index = attrs[pos].creation_index();
            let entry = AttributeEntry::from(msg);
            attrs[pos] = match unwritten {
                None => entry,
                Some(target) => AttributeEntry::unreadable(
                    name,
                    self.encode_attribute(&entry),
                    format!(
                        "it holds a reference to {target}, an object this write session \
                         created, whose address is written when the file is closed"
                    ),
                ),
            }
            .with_creation_index(creation_index);
        }
        Ok(attrs)
    }

    /// The registry scope `target` names — the same object
    /// [`with_attr_list`](Self::with_attr_list) reaches, as the key the
    /// reference-value registry is indexed by. Refuses what that accessor
    /// refuses, and for the same reasons.
    fn attr_scope(&self, target: AttrTarget<'_>) -> IoResult<AttrScope> {
        match target {
            AttrTarget::Root => Ok(AttrScope::Root),
            AttrTarget::Group(path) => self.group_index(path).map(AttrScope::Group),
            AttrTarget::Dataset(index) => {
                let count = self.dataset_count();
                if index >= count {
                    return Err(crate::io::IoError::InvalidState(format!(
                        "dataset index {index} out of range (have {count})"
                    )));
                }
                Ok(AttrScope::Dataset(index))
            }
        }
    }

    fn group_index(&self, path: &str) -> IoResult<usize> {
        let path = self.canonical_group_path(path);
        self.group_refs()
            .iter()
            .position(|g| {
                let gg = g.lock();
                gg.name == path && !gg.deleted
            })
            .ok_or_else(|| crate::io::IoError::NotFound(format!("group '{path}' not found")))
    }

    /// Drop the reference value recorded for `scope`'s attribute `name`.
    ///
    /// Called by both owners of attribute-list mutation —
    /// [`insert_attribute`](Self::insert_attribute) and
    /// [`evict_attr`](Self::evict_attr) — so an attribute that is replaced or
    /// removed cannot leave its value behind for whatever takes its name next.
    /// A string attribute written over a reference attribute is the case that
    /// needs it: without this the string's bytes would be overwritten with
    /// addresses at finalize.
    fn forget_attribute_reference(&self, scope: AttrScope, name: &str) {
        self.attribute_references
            .lock()
            .retain(|r| !(r.scope == scope && r.name == name));
    }

    /// Write every pending object reference element as its target's object
    /// header address.
    ///
    /// INVARIANT: a reference element on disk holds its target's header
    /// address. Reached through [`write_reference_values`](Self::write_reference_values),
    /// which places it after every header has an address; a target that no
    /// longer resolves fails the finalize rather than leaving a placeholder
    /// behind.
    fn write_object_reference_values(&mut self) -> IoResult<()> {
        // Snapshot rather than drain: a SWMR session finalizes twice, and the
        // close-time finalize rebuilds every header at a fresh address, so the
        // elements must be stamped again with the addresses that survive.
        let pending: Vec<(usize, u64, String)> = self
            .pending_object_references
            .lock()
            .iter()
            .map(|p| (p.dataset, p.element, p.target.clone()))
            .collect();
        for (dataset, element, target) in &pending {
            let addr = match self.object_reference_target(target)? {
                Some(HardLinkTarget::Dataset(i)) => self.ds(i).lock().obj_header_addr,
                Some(HardLinkTarget::Group(i)) => self.grp(i).lock().obj_header_addr,
                None => self.root_group_addr.ok_or_else(|| {
                    crate::io::IoError::InvalidState(
                        "root group header address is not assigned yet".into(),
                    )
                })?,
            };
            let image = self.object_reference_image(*dataset, addr)?;
            let data_addr = self.local_element_block(*dataset, "object references")?;
            let at = data_addr + element * image.len() as u64;
            self.handle.write_at(at, &image)?;
        }
        Ok(())
    }

    /// The element of dataset `dataset` naming the object whose header is at
    /// `addr`, in the form the dataset's datatype holds: the pre-1.12 and 1.12
    /// forms differ in width and in layout.
    fn object_reference_image(&self, dataset: usize, addr: u64) -> IoResult<Vec<u8>> {
        let (kind, width) = {
            let ds = self.ds(dataset);
            let m = ds.lock();
            let DatatypeMessage::Reference { kind, size } = &m.datatype else {
                return Err(crate::io::IoError::InvalidState(format!(
                    "dataset '{}' is no longer a reference dataset",
                    m.name
                )));
            };
            (*kind, *size as usize)
        };
        let image = match kind {
            ReferenceKind::Object1 => ReferenceElementImage::Legacy(addr),
            ReferenceKind::Object2 => ReferenceElementImage::Inline(addr),
            other => {
                return Err(crate::io::IoError::InvalidState(format!(
                    "dataset {dataset} now holds {other:?} elements, not object references"
                )))
            }
        };
        Ok(encode_reference_element(&image, width, &self.ctx)?)
    }

    /// Store region references over `targets` into the elements of dataset
    /// `index` starting at `start`.
    ///
    /// Each target is the path of a dataset and a selection over it. What the
    /// element holds is a global-heap id — collection address then object index
    /// (`H5R__encode_heap`) — and the heap object it names is the target's
    /// object header address followed by the serialized selection
    /// (`H5R__encode_token_region_compat`). Both the object and the element are
    /// written here; only the address inside the object waits for
    /// [`Self::write_heap_reference_values`]. Elements never written keep the
    /// zero image libhdf5 reads back as a null reference.
    pub fn write_region_references(
        &self,
        index: usize,
        start: u64,
        targets: &[(&str, Selection)],
    ) -> IoResult<()> {
        let elements = {
            let ds = self.ds(index);
            let m = ds.lock();
            match &m.datatype {
                DatatypeMessage::Reference {
                    kind: ReferenceKind::DatasetRegion1,
                    ..
                } => {}
                other => {
                    return Err(crate::io::IoError::InvalidState(format!(
                        "dataset '{}' has datatype {other}, not a region reference",
                        m.name
                    )))
                }
            }
            m.dataspace
                .dims
                .iter()
                .fold(1u64, |a, &d| a.saturating_mul(d))
        };
        let data_addr = self.local_element_block(index, "region references")?;
        let end = start.saturating_add(targets.len() as u64);
        if end > elements {
            return Err(crate::io::IoError::InvalidState(format!(
                "elements {start}..{end} are outside the dataset's {elements}"
            )));
        }

        // Build every heap object before inserting any: a path that names no
        // dataset, or a selection its extent does not admit, is reported at the
        // call that got it wrong rather than after half the batch is on disk.
        let sa = self.ctx.sizeof_addr as usize;
        let mut blobs = Vec::with_capacity(targets.len());
        for (path, selection) in targets {
            let target = self.region_reference_target(path)?;
            let dims = self.ds(target).lock().dataspace.dims.clone();
            validate_region_selection(selection, &dims, path)?;
            let mut blob = vec![0u8; sa];
            blob.extend_from_slice(&selection.encode()?);
            blobs.push(blob);
        }
        let items: Vec<&[u8]> = blobs.iter().map(Vec::as_slice).collect();
        let placements = self.insert_vlen_objects(&items)?;

        let width = (sa + 4) as u64;
        let mut pending = self.pending_heap_references.lock();
        for (i, &(collection, obj_index)) in placements.iter().enumerate() {
            let mut elem = Vec::with_capacity(width as usize);
            elem.extend_from_slice(&collection.to_le_bytes()[..sa]);
            elem.extend_from_slice(&u32::from(obj_index).to_le_bytes());
            self.handle
                .write_at(data_addr + (start + i as u64) * width, &elem)?;
            pending.push(PendingHeapReference {
                collection,
                index: obj_index,
                token_offset: 0,
                target: PendingHeapTarget::Dataset(targets[i].0.to_string()),
            });
        }
        Ok(())
    }

    /// Store 1.12 references over `targets` into the elements of dataset
    /// `index` starting at `start` — the `H5T_STD_REF` trio.
    ///
    /// One datatype holds all three kinds, because a 1.12 element leads with
    /// the kind it holds; which is why this takes a [`ReferenceTarget`] per
    /// element rather than a fixed kind. `H5R_OBJECT2` needs nothing but the
    /// target's address, so its element is written inline by the same finalize
    /// pass every object reference goes through. The other two encode a
    /// selection or an attribute name alongside the token, which does not fit
    /// an element, so what is stored is a global-heap blob and the element is
    /// its id (`H5T__ref_disk_write`). Elements never written keep the zero
    /// image `H5T__ref_disk_isnull` reads back as a null reference.
    pub fn write_revised_references(
        &self,
        index: usize,
        start: u64,
        targets: &[(&str, ReferenceTarget)],
    ) -> IoResult<()> {
        let (width, elements) = {
            let ds = self.ds(index);
            let m = ds.lock();
            match &m.datatype {
                DatatypeMessage::Reference {
                    kind: ReferenceKind::Object2,
                    size,
                } => (
                    *size as u64,
                    m.dataspace
                        .dims
                        .iter()
                        .fold(1u64, |a, &d| a.saturating_mul(d)),
                ),
                other => {
                    return Err(crate::io::IoError::InvalidState(format!(
                        "dataset '{}' has datatype {other}, not the 1.12 H5T_STD_REF",
                        m.name
                    )))
                }
            }
        };
        let data_addr = self.local_element_block(index, "references")?;
        let end = start.saturating_add(targets.len() as u64);
        if end > elements {
            return Err(crate::io::IoError::InvalidState(format!(
                "elements {start}..{end} are outside the dataset's {elements}"
            )));
        }

        // Build every blob before inserting any, so a path that names nothing,
        // a selection an extent does not admit or an attribute that does not
        // exist is reported at the call that got it wrong rather than after
        // half the batch is on disk.
        let mut blobs: Vec<(u64, ReferenceKind, PendingHeapTarget, Vec<u8>)> = Vec::new();
        let mut inline: Vec<(u64, String)> = Vec::new();
        for (i, (path, target)) in targets.iter().enumerate() {
            let element = start + i as u64;
            // The rank of the extent the selection is over, which only a region
            // reference encodes and takes from the target's dataspace.
            let mut extent_rank = 0;
            let (kind, pending) = match target {
                ReferenceTarget::Object => {
                    self.object_reference_target(path)?;
                    inline.push((element, (*path).to_string()));
                    continue;
                }
                ReferenceTarget::Region(selection) => {
                    let ds = self.region_reference_target(path)?;
                    let dims = self.ds(ds).lock().dataspace.dims.clone();
                    validate_region_selection(selection, &dims, path)?;
                    extent_rank = dims.len();
                    (
                        ReferenceKind::DatasetRegion2,
                        PendingHeapTarget::Dataset((*path).to_string()),
                    )
                }
                ReferenceTarget::Attribute(name) => {
                    let scope = match self.object_reference_target(path)? {
                        Some(HardLinkTarget::Dataset(i)) => AttrScope::Dataset(i),
                        Some(HardLinkTarget::Group(i)) => AttrScope::Group(i),
                        None => AttrScope::Root,
                    };
                    if !self
                        .object_attributes(scope)?
                        .iter()
                        .any(|a| a.name() == name)
                    {
                        return Err(crate::io::IoError::NotFound(format!(
                            "attribute '{name}' of reference target '{path}'"
                        )));
                    }
                    (
                        ReferenceKind::Attr,
                        PendingHeapTarget::Object((*path).to_string()),
                    )
                }
            };
            blobs.push((
                element,
                kind,
                pending,
                encode_revised_blob(0, target, extent_rank, &self.ctx)?,
            ));
        }

        let items: Vec<&[u8]> = blobs.iter().map(|(_, _, _, b)| b.as_slice()).collect();
        let placements = self.insert_vlen_objects(&items)?;

        let mut pending = self.pending_heap_references.lock();
        for ((element, kind, target, blob), &(collection, obj_index)) in
            blobs.iter().zip(&placements)
        {
            // The size the element declares is the heap object's own byte
            // count: `H5VL__native_blob_get` refuses to read one whose size
            // does not match what the element says.
            let image = encode_reference_element(
                &ReferenceElementImage::Blob {
                    kind: *kind,
                    size: blob.len() as u32,
                    collection,
                    index: u32::from(obj_index),
                },
                width as usize,
                &self.ctx,
            )?;
            self.handle.write_at(data_addr + element * width, &image)?;
            pending.push(PendingHeapReference {
                collection,
                index: obj_index,
                token_offset: REVISED_BLOB_TOKEN_OFFSET,
                target: target.clone(),
            });
        }
        drop(pending);

        let mut pending = self.pending_object_references.lock();
        for (element, path) in inline {
            pending.push(PendingObjectReference {
                dataset: index,
                element,
                target: path,
            });
        }
        Ok(())
    }

    /// The dataset a region reference's path names.
    ///
    /// A region reference names a *dataset*: `H5Rcreate` with
    /// `H5R_DATASET_REGION` takes the dataspace of one, and every reader
    /// dereferences it as one. A path that resolves to a group — or to the root
    /// group, which has no registry slot — is refused here rather than stored
    /// as a reference nothing can dereference.
    fn region_reference_target(&self, path: &str) -> IoResult<usize> {
        match self.object_reference_target(path)? {
            Some(HardLinkTarget::Dataset(i)) => Ok(i),
            _ => Err(crate::io::IoError::InvalidState(format!(
                "region reference target '{path}' is not a dataset"
            ))),
        }
    }

    /// Stamp every pending heap-backed reference's object with its target's
    /// object header address.
    ///
    /// The references that are still stamped rather than written once: the
    /// *element* is a global-heap id, so the heap object has to exist at the
    /// call that stores the reference, long before any address does. The object
    /// was inserted with its token zeroed, so its size does not change here:
    /// each collection is read once, patched, and rewritten at its own declared
    /// size, which leaves every element's heap id valid — and leaves the
    /// object's byte count equal to the size the 1.12 element declares, which
    /// `H5VL__native_blob_get` refuses to read past.
    fn write_heap_reference_values(&mut self) -> IoResult<()> {
        use crate::format::global_heap::GlobalHeapCollection;

        // Snapshot rather than drain, for the same reason the object-reference
        // pass does: a SWMR session finalizes twice and the close-time finalize
        // rebuilds every header at a fresh address.
        let pending: Vec<(u64, u16, usize, PendingHeapTarget)> = self
            .pending_heap_references
            .lock()
            .iter()
            .map(|p| (p.collection, p.index, p.token_offset, p.target.clone()))
            .collect();
        if pending.is_empty() {
            return Ok(());
        }
        let sa = self.ctx.sizeof_addr as usize;
        // Group by collection so one holding several references is read and
        // rewritten once.
        let mut per_collection: std::collections::BTreeMap<u64, Vec<(u16, usize, u64)>> =
            Default::default();
        for (collection, index, token_offset, target) in &pending {
            let addr = match target {
                PendingHeapTarget::Dataset(path) => {
                    let ds = self.region_reference_target(path)?;
                    self.ds(ds).lock().obj_header_addr
                }
                PendingHeapTarget::Object(path) => self.object_reference_address(path)?,
            };
            per_collection
                .entry(*collection)
                .or_default()
                .push((*index, *token_offset, addr));
        }
        for (collection, patches) in per_collection {
            // A collection is at least 4096 bytes (H5HG_MINALLOC) and most are
            // exactly that, so one read usually covers the whole image.
            let mut image = self.handle.read_at_most(collection, 4096)?;
            let declared = GlobalHeapCollection::decode_size(&image, &self.ctx)?;
            if declared > image.len() {
                image = self.handle.read_at(collection, declared)?;
            }
            let (mut gcol, _) = GlobalHeapCollection::decode(&image[..declared], &self.ctx)?;
            for (index, token_offset, addr) in patches {
                let token = gcol
                    .objects
                    .iter_mut()
                    .find(|o| o.index == index)
                    .and_then(|o| o.data.get_mut(token_offset..token_offset + sa))
                    .ok_or_else(|| {
                        crate::io::IoError::InvalidState(format!(
                            "object {index} of global heap collection {collection:#x} is no \
                             longer the reference written into it"
                        ))
                    })?;
                token.copy_from_slice(&addr.to_le_bytes()[..sa]);
            }
            let rewritten = gcol.encode_at_size(&self.ctx, declared)?;
            self.handle.write_at(collection, &rewritten)?;
        }
        Ok(())
    }

    /// Give every reference written this session its target's object header
    /// address.
    ///
    /// INVARIANT: no file is closed holding a reference whose target address is
    /// still the placeholder its write left. Both finalize paths call this in
    /// the content phase — after
    /// [`allocate_object_headers`](Self::allocate_object_headers), so every
    /// address exists, and before any object header is written — and this is
    /// the only caller of the per-kind passes, so a reference kind added later
    /// is written at both finalize sites or at neither. A target that no longer
    /// resolves fails the finalize rather than leaving a placeholder behind.
    ///
    /// This covers the two reference kinds whose value lives outside an object
    /// header. An attribute's value lives *inside* one, so it has no pass here:
    /// [`object_attributes`](Self::object_attributes) says it in addresses as
    /// the header is built.
    fn write_reference_values(&mut self) -> IoResult<()> {
        self.write_object_reference_values()?;
        self.write_heap_reference_values()
    }

    /// Append every user-created hard link whose parent group is `parent`
    /// (`None` == the root group). Called while collecting a group's links,
    /// once every object's header address has been assigned.
    fn push_hard_links(&self, links: &mut Vec<(u64, LinkMessage)>, parent: Option<usize>) {
        for link in self.hard_links_vec() {
            if link.parent != parent || !self.hard_link_emitted(&link) {
                continue;
            }
            let addr = match link.target {
                HardLinkTarget::Dataset(i) => self.ds(i).lock().obj_header_addr,
                HardLinkTarget::Group(i) => self.grp(i).lock().obj_header_addr,
            };
            links.push((link.creation_seq, LinkMessage::hard(&link.name, addr)));
        }
    }

    /// Append every user-created symbolic link whose parent group is `parent`
    /// (`None` == the root group).
    ///
    /// Nothing here waits on the layout pass — the link's value is a path, not
    /// an address — but it is collected with the rest so it takes its place in
    /// creation order and counts toward the phase change.
    fn push_symbolic_links(&self, links: &mut Vec<(u64, LinkMessage)>, parent: Option<usize>) {
        for link in self.symbolic_links_vec() {
            if link.parent != parent || !self.symbolic_link_emitted(&link) {
                continue;
            }
            links.push((
                link.creation_seq,
                LinkMessage {
                    name: link.name.clone(),
                    target: link.target.clone(),
                    creation_order: None,
                    cset: CharacterSet::for_name(&link.name),
                },
            ));
        }
    }

    /// Refuse a caller path that would have to leave this file through one of
    /// the external links a reopened file brought in.
    ///
    /// The reader follows such a path into the file the link names; the writer
    /// cannot, because it models one file and would have to write into
    /// another. Saying which link stops the path — rather than reporting the
    /// name as absent, or worse, creating a second link of that name beside
    /// it — is the whole of what write mode does here.
    pub(crate) fn reject_external_traversal(&self, path: &str) -> IoResult<()> {
        let path = path.trim_start_matches('/');
        let crossing = self.preserved_link_paths().into_iter().find(|(p, class)| {
            matches!(class, crate::io::reader::LinkClass::External { .. })
                && (path == p || path.starts_with(&format!("{p}/")))
        });
        match crossing {
            None => Ok(()),
            Some((link, crate::io::reader::LinkClass::External { file, path: target })) => {
                Err(crate::io::IoError::Unsupported(format!(
                    "'{path}' resolves through the external link '{link}' to '{target}' in \
                     '{file}'; this writer carries external links through a rewrite but does \
                     not open the file they name"
                )))
            }
            // `find` matched on the External arm, so no other class reaches here.
            Some(_) => Ok(()),
        }
    }

    /// Resolve `name` to a live dataset index, reporting *why* it does not
    /// resolve rather than collapsing every cause into absence.
    ///
    /// The write-mode counterpart of [`Hdf5Reader::open_dataset`]: the single
    /// gate every by-name dataset lookup in write mode goes through.
    ///
    /// [`Hdf5Reader::open_dataset`]: crate::io::reader::Hdf5Reader::open_dataset
    pub(crate) fn open_dataset_index(&self, name: &str) -> IoResult<usize> {
        self.reject_external_traversal(name)?;
        self.reject_preserved_object(name)?;
        self.dataset_index(name)
            .ok_or_else(|| crate::io::IoError::NotFound(name.to_string()))
    }

    /// Refuse a caller path that names an object the reopen kept by its bytes
    /// rather than modelling.
    ///
    /// Such an object is in the file and stays in it, but this writer holds
    /// none of what it would need to read or rewrite it. Saying so — with the
    /// reason the classification recorded — is the difference between an
    /// object the writer will not touch and a name the file does not have.
    pub(crate) fn reject_preserved_object(&self, path: &str) -> IoResult<()> {
        let path = path.trim_start_matches('/');
        let objects: Vec<(String, String)> = {
            let preserved = self.preserved_links.lock();
            preserved
                .iter()
                .filter_map(|l| {
                    l.reason
                        .as_ref()
                        .map(|why| (self.preserved_link_full_path(l), why.clone()))
                })
                .collect()
        };
        match objects
            .into_iter()
            .find(|(full, _)| path == full || path.starts_with(&format!("{full}/")))
        {
            None => Ok(()),
            Some((link, why)) => Err(crate::io::IoError::Unsupported(format!(
                "'{path}' is, or is inside, the object '{link}', which this file's reopen \
                 kept exactly as it found it because {why}"
            ))),
        }
    }

    /// Every link this writer will emit that names a *path* rather than an
    /// object, with the class a listing reports for it: the soft and external
    /// links created this session, and the ones a reopen is carrying through.
    ///
    /// The object listings answer for hard links, so a write-mode link
    /// listing is this plus those; keeping both sources in one place is what
    /// stops a listing from seeing a kind the class lookup does not, or the
    /// reverse.
    pub(crate) fn path_link_classes(&self) -> Vec<(String, crate::io::reader::LinkClass)> {
        let mut out: Vec<(String, crate::io::reader::LinkClass)> = self
            .symbolic_links_vec()
            .iter()
            .filter(|l| self.symbolic_link_emitted(l))
            .map(|l| {
                (
                    self.symbolic_link_full_path(l),
                    crate::io::reader::LinkClass::from_target(&l.target),
                )
            })
            .collect();
        out.extend(self.preserved_link_paths());
        out
    }

    /// Every link this writer is carrying but cannot express, by full path.
    pub(crate) fn preserved_link_paths(&self) -> Vec<(String, crate::io::reader::LinkClass)> {
        self.preserved_links
            .lock()
            .iter()
            .map(|l| (self.preserved_link_full_path(l), l.class.clone()))
            .collect()
    }

    /// The full path of a preserved link: its parent group's path plus its
    /// leaf name, in the no-leading-`/` form the registry uses.
    fn preserved_link_full_path(&self, link: &PreservedLink) -> String {
        match link.parent {
            None => link.name.clone(),
            Some(gi) => {
                let group = self.grp(gi).lock().name.clone();
                format!("{}/{}", group.trim_start_matches('/'), link.name)
            }
        }
    }

    /// The single owner of "which links does this group hold", in the order
    /// they were created and, when the file tracks creation order, stamped
    /// with it.
    ///
    /// Both the compact form (one `MSG_LINK` per link) and the dense form (the
    /// same messages inside a fractal heap) are built from this one list, so
    /// the phase-change decision, the storage it selects and the creation
    /// order recorded in either can never disagree about what the group
    /// contains. The links a reopen kept by their bytes are in it too: they
    /// take their rank in the same numbering, or a group that tracks
    /// creation order would hold two links with one order.
    fn group_links(&self, scope: LinkScope, order: CreationOrder) -> Vec<GroupLink> {
        let mut links: Vec<(u64, LinkMessage)> = Vec::new();
        match scope {
            LinkScope::Root => {
                // Datasets that belong to a subgroup are that group's links,
                // not the root's. Each group slot is locked one at a time.
                let mut datasets_in_subgroups: std::collections::HashSet<usize> =
                    std::collections::HashSet::new();
                for grp in self.group_refs() {
                    let g = grp.lock();
                    if g.deleted {
                        continue;
                    }
                    datasets_in_subgroups.extend(g.child_datasets.iter().copied());
                }
                // `dataset_refs` preserves registry order, so `enumerate`
                // yields each dataset's true index.
                for (i, ds) in self.dataset_refs().into_iter().enumerate() {
                    let m = ds.lock();
                    if m.deleted || datasets_in_subgroups.contains(&i) {
                        continue;
                    }
                    // The leaf, never the registry path: a link name is one
                    // path component, and `H5G_traverse` would split a '/'
                    // in it before `H5L_link` ever saw the name.
                    let leaf_name = m.name.rsplit('/').next().unwrap_or(&m.name);
                    links.push((
                        m.creation_seq,
                        LinkMessage::hard(leaf_name, m.obj_header_addr),
                    ));
                }
                for grp in self.group_refs() {
                    let g = grp.lock();
                    if g.deleted || g.parent.is_some() {
                        continue;
                    }
                    let leaf_name = g.name.rsplit('/').next().unwrap_or(&g.name);
                    links.push((
                        g.creation_seq,
                        LinkMessage::hard(leaf_name, g.obj_header_addr),
                    ));
                }
                self.push_hard_links(&mut links, None);
                self.push_symbolic_links(&mut links, None);
                self.push_committed_datatypes(&mut links, None);
            }
            LinkScope::Group(group_idx) => {
                // Snapshot the child lists, then drop the slot guard: the
                // per-child reads below re-lock dataset and group slots
                // (including this one).
                let (child_datasets, child_groups) = {
                    let grp = self.grp(group_idx);
                    let g = grp.lock();
                    (g.child_datasets.clone(), g.child_groups.clone())
                };
                for ds_idx in child_datasets {
                    let ds = self.ds(ds_idx);
                    let m = ds.lock();
                    if m.deleted {
                        continue;
                    }
                    let leaf_name = m.name.rsplit('/').next().unwrap_or(&m.name);
                    links.push((
                        m.creation_seq,
                        LinkMessage::hard(leaf_name, m.obj_header_addr),
                    ));
                }
                for child_idx in child_groups {
                    let child_grp = self.grp(child_idx);
                    let g = child_grp.lock();
                    if g.deleted {
                        continue;
                    }
                    let leaf_name = g.name.rsplit('/').next().unwrap_or(&g.name);
                    links.push((
                        g.creation_seq,
                        LinkMessage::hard(leaf_name, g.obj_header_addr),
                    ));
                }
                self.push_hard_links(&mut links, Some(group_idx));
                self.push_symbolic_links(&mut links, Some(group_idx));
                self.push_committed_datatypes(&mut links, Some(group_idx));
            }
        }
        let parent = match scope {
            LinkScope::Root => None,
            LinkScope::Group(i) => Some(i),
        };
        let mut links: Vec<(u64, LinkMessage, Option<Vec<u8>>)> = links
            .into_iter()
            .map(|(seq, link)| (seq, link, None))
            .collect();
        for l in self.preserved_links.lock().iter() {
            if l.parent == parent {
                links.push((l.creation_seq, l.link.clone(), Some(l.encoded.clone())));
            }
        }
        // Creation order, not order by kind: a run of create_group and
        // create_dataset draws from one counter, so this is the order the
        // caller made them in. `H5G_obj_insert` numbers from zero within the
        // group, so the rank here is the link's creation order.
        links.sort_by_key(|(seq, ..)| *seq);
        links
            .into_iter()
            .enumerate()
            .map(|(rank, (_, mut link, preserved))| {
                if order.is_tracked() {
                    link.creation_order = Some(rank as i64);
                }
                let is_preserved = preserved.is_some();
                let encoded = match preserved {
                    None => link.encode(&self.ctx),
                    Some(mut bytes) => {
                        // Only the creation order field changes. Bytes that
                        // have none in a group that tracks it are not a
                        // libhdf5 group's; re-encoding is what gives them one.
                        if let Some(corder) = link.creation_order {
                            if !LinkMessage::restamp_encoded_creation_order(&mut bytes, corder) {
                                bytes = link.encode(&self.ctx);
                            }
                        }
                        bytes
                    }
                };
                GroupLink {
                    link,
                    encoded,
                    preserved: is_preserved,
                }
            })
            .collect()
    }

    /// Whether `links` must live in dense storage rather than in the group's
    /// object header — the `H5G_obj_insert` phase-change rule, applied to the
    /// whole set at once because this writer builds each header from scratch
    /// rather than inserting one link at a time.
    ///
    /// libhdf5 converts when the count *reaches* `max_compact` and another
    /// link arrives, so a set of exactly `max_compact` is still compact; and
    /// separately when one message would not fit the 16-bit size field an
    /// object header message has.
    ///
    /// The answer depends only on the link names and kinds, never on the
    /// addresses they point at, which is what lets a group header be sized
    /// before [`prepare_dense_links`](Self::prepare_dense_links) has run.
    ///
    /// A link a reopen carried through by its bytes pins the group to compact
    /// storage: dense storage would have to re-encode each link into the
    /// heap, which is exactly the byte fidelity preserving them is for.
    fn links_need_dense(&self, links: &[GroupLink]) -> bool {
        !links.iter().any(|l| l.preserved)
            && (links.len() > MAX_COMPACT_LINKS
                || links.iter().any(|l| l.encoded.len() > MAX_MESSAGE_SIZE))
    }

    /// The single owner of link emission into a group object header: the Link
    /// Info and Group Info messages, and then either one `MSG_LINK` per link
    /// or nothing at all when the set has spilled to dense storage.
    ///
    /// The two storage forms are exclusive (`H5G_obj_insert` moves the whole
    /// set at once), and a header carrying both would report every link twice.
    ///
    /// A group whose links are dense but not yet laid out gets a compact Link
    /// Info message here. That is deliberate: the message encodes to the same
    /// length either way — two addresses, defined or not — so the sizing pass
    /// that runs before `prepare_dense_links` still reserves the right number
    /// of bytes, and the write pass that runs after it emits the real heap and
    /// index addresses. It is the same two-pass rule the child link addresses
    /// already follow.
    fn emit_links(
        &self,
        header: &mut ObjectHeader,
        scope: LinkScope,
        links: &[GroupLink],
        order: CreationOrder,
    ) {
        // A symbol-table group holds no link messages at all: its links are the
        // entries of the symbol table `prepare_symbol_tables` laid out, and
        // the header carries only the two addresses naming it. Link Info and
        // Group Info are version-1.8 messages and have no business in a
        // version-1 header — `H5G__stab_valid` reads the Symbol Table message
        // and nothing else.
        if self.uses_symbol_table(scope, order) {
            // Sizing runs before the tables are laid out; the message is the
            // same two addresses wide either way, so the placeholder reserves
            // exactly what the real one needs. Same two-pass rule the child
            // link addresses already follow.
            let stab = self
                .symbol_tables
                .written
                .lock()
                .get(&scope)
                .copied()
                .unwrap_or(Stab {
                    btree_addr: UNDEF_ADDR,
                    heap_addr: UNDEF_ADDR,
                });
            header.add_message(MSG_SYMBOL_TABLE, 0x00, stab.encode(&self.ctx));
            return;
        }
        let dense = self.links_need_dense(links);
        let link_info = self.dense_links.lock().get(&scope).cloned();
        let link_info = link_info.unwrap_or_else(|| {
            let mut info = LinkInfoMessage::compact();
            if order.is_tracked() {
                // `H5G__obj_insert` post-increments `max_corder`, so a group
                // holding n links reports n.
                info.max_creation_order = Some(links.len() as u64);
            }
            if order.is_indexed() {
                // The index address stays undefined while the links live in
                // the header, but the message must still carry the field:
                // `H5Pget_link_creation_order` reads INDEXED off this flag,
                // not off the address.
                info.creation_order_btree_address = Some(UNDEF_ADDR);
            }
            info
        });
        header.add_message(MSG_LINK_INFO, 0x00, link_info.encode(&self.ctx));
        // The link info message takes no flags and the group info message
        // takes `H5O_MSG_FLAG_CONSTANT`, exactly as `H5G__obj_create_real`
        // creates the pair (H5Gobj.c:255, :259) and as
        // `H5G__obj_insert`'s phase change re-creates it (H5Gobj.c:526). The
        // asymmetry is real: the link info message records the group's
        // storage and its creation-order counter, both of which change as
        // links come and go, while the group info message holds the phase
        // change and estimated-name-length constants of the creation property
        // list, which nothing after creation rewrites.
        header.add_message(
            MSG_GROUP_INFO,
            MSG_FLAG_CONSTANT,
            GroupInfoMessage::default().encode(),
        );
        if dense {
            return;
        }
        for link in links {
            header.add_message(MSG_LINK, 0x00, link.encoded.clone());
        }
    }

    /// Lay out and write dense link storage for every group that needs it,
    /// recording the resulting `Link Info` message per group.
    ///
    /// The sole owner of that transition. It must run after every object
    /// header address is assigned — the heap holds encoded link messages, and
    /// those name their targets — and before any group header is written.
    ///
    /// Every group whose header this finalize rewrites passes through here,
    /// dense or not: the storage a reopened header named is superseded by the
    /// rewrite whichever form the new link set takes, and freeing it first is
    /// what lets the replacement reuse those blocks.
    fn prepare_dense_links(&self) -> IoResult<()> {
        let mut scopes: Vec<(LinkScope, Vec<GroupLink>, CreationOrder)> = Vec::new();
        for gi in 0..self.group_count() {
            let (deleted, order) = {
                let grp = self.grp(gi);
                let g = grp.lock();
                (g.deleted, g.track_order.links)
            };
            // A symbol-table group is `prepare_symbol_tables`' business; it
            // has no Link Info message to hold a fractal heap address, and it
            // never had dense storage to release.
            if deleted || self.uses_symbol_table(LinkScope::Group(gi), order) {
                continue;
            }
            self.release_superseded_dense_links(LinkScope::Group(gi))?;
            let links = self.group_links(LinkScope::Group(gi), order);
            if self.links_need_dense(&links) {
                scopes.push((LinkScope::Group(gi), links, order));
            }
        }
        let root_order = self.root_track_order.links;
        if !self.uses_symbol_table(LinkScope::Root, root_order) {
            self.release_superseded_dense_links(LinkScope::Root)?;
            let root_links = self.group_links(LinkScope::Root, root_order);
            if self.links_need_dense(&root_links) {
                scopes.push((LinkScope::Root, root_links, root_order));
            }
        }

        for (scope, links, order) in scopes {
            // `close` after `start_swmr` finalizes a second time over the same
            // groups, so rebuilding here would allocate a whole second heap
            // and strand the one the published headers already name.
            if self.dense_links.lock().contains_key(&scope) {
                continue;
            }
            let messages: Vec<LinkMessage> = links.into_iter().map(|l| l.link).collect();
            let dense = build_dense_links(&messages, &self.ctx, order, &mut |len| {
                self.allocator.allocate(len, FreeSpaceClass::Metadata)
            })?;
            for block in &dense.blocks {
                self.handle.write_at(block.addr, &block.image)?;
            }
            self.dense_links.lock().insert(scope, dense.linfo);
        }
        Ok(())
    }

    /// Lay out whichever of the two forms of link storage this file uses,
    /// before any group header is written.
    ///
    /// The two are exclusive because the formats are: a classic group has no
    /// Link Info message to put a fractal heap address in, and a link-message
    /// group has no symbol table.
    fn prepare_link_storage(&self) -> IoResult<()> {
        self.prepare_dense_links()?;
        self.prepare_symbol_tables()
    }

    /// Lay out and write the symbol table of every classic group, and free the
    /// storage each rewrite supersedes. A no-op on a link-message file.
    ///
    /// The classic counterpart of [`prepare_dense_links`](Self::prepare_dense_links),
    /// and the sole owner of that transition. The same two placement rules
    /// apply for the same two reasons: it runs after every object header has
    /// an address, because a symbol table entry names its target's header, and
    /// before any group header is written, because the header carries the
    /// Symbol Table message naming what this laid out.
    ///
    /// Deepest group first, root last. A hard link to a group caches that
    /// group's own B-tree and heap in the entry's scratch pad
    /// (`H5G__link_to_ent`), so the child's table must exist before the
    /// parent's is built; `H5G__stab_valid` checks the root entry's cache
    /// against the root header's Symbol Table message, so a stale pair there
    /// is not a slow lookup but a file `H5Fopen` rejects.
    ///
    /// Every classic group is rebuilt on every pass — there is no "already
    /// done" short-circuit like the dense one, because the only way this runs
    /// twice is a `Drop` retry after a failed `close`, and the entries of the
    /// first pass name header addresses the second pass has moved. (A SWMR
    /// session, the other double-finalize, cannot reach here: SWMR needs a
    /// version-3 superblock, so `start_swmr` refuses a classic file.)
    fn prepare_symbol_tables(&self) -> IoResult<()> {
        // Depth by parent chain, not by counting separators in the registry
        // path: the chain is what actually says which table has to exist first.
        let mut scopes: Vec<(usize, LinkScope, CreationOrder)> = Vec::new();
        for gi in 0..self.group_count() {
            let (deleted, order, mut parent) = {
                let grp = self.grp(gi);
                let g = grp.lock();
                (g.deleted, g.track_order.links, g.parent)
            };
            if deleted || !self.uses_symbol_table(LinkScope::Group(gi), order) {
                continue;
            }
            let mut depth = 1usize;
            while let Some(p) = parent {
                depth += 1;
                parent = self.grp(p).lock().parent;
            }
            scopes.push((depth, LinkScope::Group(gi), order));
        }
        scopes.sort_by_key(|&(depth, ..)| std::cmp::Reverse(depth));
        let root_order = self.root_track_order.links;
        if self.uses_symbol_table(LinkScope::Root, root_order) {
            scopes.push((0, LinkScope::Root, root_order));
        }

        let meta = self.stab_meta();
        for (_, scope, order) in scopes {
            // Freed before the replacement is laid out, so a rewrite reuses
            // the same blocks instead of growing the file on every open/close
            // cycle — the rule `prepare_dense_links` and the header rewrite
            // already follow. Removed as it is freed, so no second pass can
            // free it twice.
            let superseded = self.symbol_tables.superseded.lock().remove(&scope);
            if let Some(extents) = superseded {
                free_stab(&self.allocator, &extents);
            }
            let links = self.stab_links_for(scope, order)?;
            let stab = write_stab(&self.handle, &self.allocator, &meta, &links)?;
            self.symbol_tables.written.lock().insert(scope, stab);
        }
        Ok(())
    }

    /// The file-level parameters every symbol-table node width is derived from
    /// — the address/length widths and the B-tree "K" ranks. Only a version-0/1
    /// superblock records ranks of its own; [`btree_v1_config`] is the one
    /// place that decides whether this file has any.
    ///
    /// [`btree_v1_config`]: Self::btree_v1_config
    fn stab_meta(&self) -> FileMeta {
        FileMeta {
            ctx: self.ctx,
            btree: self.btree_v1_config(),
            sohm: None,
        }
    }

    /// `scope`'s links as symbol table entries.
    ///
    /// A link a reopen carried through verbatim goes in by its decoded form,
    /// because a classic group has no link message to preserve it into.
    /// Nothing is lost in the round trip: the walk built that message from a
    /// symbol table entry in the first place, and the two forms carry the same
    /// three facts.
    fn stab_links_for(&self, scope: LinkScope, order: CreationOrder) -> IoResult<Vec<StabLink>> {
        let groups = self.group_header_scopes();
        let mut out = Vec::new();
        for link in self.group_links(scope, order) {
            out.push(self.stab_link(&link.link, &groups)?);
        }
        Ok(out)
    }

    /// Where each group's object header now sits, so a hard link that lands on
    /// one can cache that group's symbol table in its scratch pad.
    fn group_header_scopes(&self) -> HashMap<u64, LinkScope> {
        let mut map = HashMap::new();
        for gi in 0..self.group_count() {
            let grp = self.grp(gi);
            let g = grp.lock();
            if !g.deleted {
                map.insert(g.obj_header_addr, LinkScope::Group(gi));
            }
        }
        map
    }

    /// One link as a symbol table entry.
    ///
    /// The scratch pad caches the target group's B-tree and heap when the
    /// target is a group this pass has already laid out — what
    /// `H5G__link_to_ent` does, and what lets `H5G__stab_lookup` walk a path
    /// without opening each header on the way. For anything else the pad stays
    /// `H5G_NOTHING_CACHED`, the value libhdf5 itself writes whenever the
    /// target has no Symbol Table message to read.
    fn stab_link(
        &self,
        link: &LinkMessage,
        groups: &HashMap<u64, LinkScope>,
    ) -> IoResult<StabLink> {
        let target = match &link.target {
            LinkTarget::Hard { address } => {
                let cached = groups
                    .get(address)
                    .and_then(|scope| self.symbol_tables.written.lock().get(scope).copied());
                StabTarget::Hard {
                    addr: *address,
                    cached,
                }
            }
            LinkTarget::Soft { target } => StabTarget::Soft {
                value: target.clone(),
            },
            // Unreachable by construction: a group holding one of these is
            // not a symbol-table group at all
            // ([`LinkMessage::fits_symbol_table`] is what
            // [`Hdf5Writer::uses_symbol_table`] asks), so this pass never
            // visits it. Reported rather than panicked so a future caller
            // that skips that gate learns which link it lost.
            LinkTarget::External { .. } | LinkTarget::UserDefined { .. } => {
                return Err(crate::io::IoError::InvalidState(format!(
                    "cannot store the link {:?} in a symbol table: it holds only \
                     hard and soft links, and this group was not converted to link \
                     messages the way `H5G_obj_insert` converts it",
                    link.name
                )))
            }
        };
        Ok(StabLink {
            name: link.name.clone(),
            target,
        })
    }

    /// The single owner of attribute emission into an object header: appends
    /// the Attribute Info message and then one `MSG_ATTRIBUTE` per attribute.
    ///
    /// On a version-2 object header the two are inseparable.
    /// `H5O__attr_count_real` derives `H5Oget_info().num_attrs` from the
    /// Attribute Info message alone — with no such message the count reads as
    /// zero however many attribute messages follow, which is what made every
    /// rust-written file report `num_attrs == 0` to libhdf5 while
    /// `H5Aiterate2` still yielded the attributes. The message carries no
    /// count of its own: `H5A__get_ainfo` fills `nattrs` from the attribute
    /// messages the header loader actually saw, so compact storage needs
    /// nothing but the message's presence.
    ///
    /// When [`prepare_dense_attributes`](Self::prepare_dense_attributes) has
    /// spilled `scope`'s attributes to a fractal heap, the same message names
    /// that heap instead and *no* attribute message follows: the two storage
    /// forms are exclusive (`H5O__attr_create` moves the whole set at once),
    /// and a header carrying both would report every attribute twice.
    fn emit_attributes(
        &self,
        header: &mut ObjectHeader,
        scope: AttrScope,
        attributes: &[AttributeEntry],
        order: CreationOrder,
        format: ObjectFormat,
        owner: ShareOwner,
    ) {
        // `H5Pget_attr_creation_order` reads the object header's own flags,
        // not the Attribute Info message, so this is what makes the object
        // report creation-ordered attributes — and tracking widens every
        // message envelope by the creation index below.
        let order = self.header_attr_order(order);
        header.set_attribute_creation_order(order);
        if attributes.is_empty() {
            return;
        }
        // A version-1 object header gets the attribute messages alone.
        // `H5O__attr_create` gates every mention of the Attribute Info message
        // on `oh->version > H5O_VERSION_1` (H5Oattribute.c:218), and so does
        // `H5O__attr_count_real`, which is why the count still reads correctly
        // without it: on a version-1 header libhdf5 counts the messages.
        if format == ObjectFormat::Legacy {
            for attr in attributes {
                header.add_message(MSG_ATTRIBUTE, 0x00, self.encode_attribute(attr));
            }
            return;
        }
        // Whether the set spills is a property of the set alone, so it is the
        // same answer in the pass that measures this header and in the pass
        // that writes it — even though the storage itself is laid out between
        // the two, because it can only be laid out once every object header
        // has an address. Sizing therefore falls back to a placeholder message
        // of the same width: only the creation-order flags change the
        // Attribute Info message's length, so the header measured here holds
        // the header written against the storage that replaces it. Same
        // two-pass rule `emit_links` follows for dense links and symbol
        // tables.
        let dense = self.attributes_need_dense(attributes, format);
        let stored = self.dense_attributes.lock().get(&scope).cloned();
        let ainfo = stored.unwrap_or_else(|| {
            let mut ainfo = AttributeInfoMessage::compact();
            if order.is_tracked() {
                ainfo.max_creation_index = Some(next_creation_index(attributes));
            }
            if order.is_indexed() {
                // Compact storage has no index B-tree, but the message still
                // announces one so that its flags match the header's
                // (`H5O__attr_create` asserts they agree).
                ainfo.creation_order_btree_address = Some(UNDEF_ADDR);
            }
            ainfo
        });
        header.add_message(MSG_ATTR_INFO, MSG_FLAG_DONTSHARE, ainfo.encode(&self.ctx));
        if dense {
            return;
        }
        // Each attribute states its own creation index — the one it was
        // created with here, or the one the file it was read from records. An
        // attribute with none belongs to an object that tracks no order, where
        // the field is not encoded at all.
        for attr in attributes {
            let (flags, body) = self.share_attribute(attr, format, owner);
            header.add_message_indexed(
                MSG_ATTRIBUTE,
                flags,
                body,
                attr.creation_index().unwrap_or(0),
            );
        }
    }

    /// One attribute message body, at the version this file's low library
    /// bound calls for (`H5A__set_version`, which reads the bound and nothing
    /// about the object the attribute hangs on).
    fn encode_attribute(&self, attr: &AttributeEntry) -> Vec<u8> {
        attr.encode_for(&self.ctx, self.encoding_libver(), self.message_format())
    }

    /// What a header stores for one attribute: the message flags and the body,
    /// with the attribute's own datatype and dataspace shared wherever an
    /// index covers them.
    ///
    /// `H5A__create` offers both to `H5SM_try_share` (H5Aint.c:375-377) before
    /// `H5O__attr_create` offers the attribute itself (H5Oattribute.c:726), so
    /// the attribute body that reaches the heap already holds their pointers
    /// and says which fields they are in its own flags byte
    /// (`H5O_ATTR_FLAG_TYPE_SHARED` / `H5O_ATTR_FLAG_SPACE_SHARED`,
    /// H5Oattr.c:358-359). Both offers go through
    /// [`share_message`](Self::share_message) like any other, so the pass that
    /// counts references and the pass that substitutes see the same three
    /// messages.
    fn share_attribute(
        &self,
        attr: &AttributeEntry,
        format: ObjectFormat,
        owner: ShareOwner,
    ) -> (u8, Vec<u8>) {
        let libver = self.encoding_libver();
        // Only a readable attribute has pieces to offer: an unreadable one is
        // the bytes it was read from, put back as they were. Version 1 has no
        // flags byte to record a shared field in — `H5O__attr_encode` writes a
        // reserved zero there — so a classic file shares the attribute whole
        // or not at all.
        let Some(message) = attr.readable().filter(|_| format.attribute_version() >= 2) else {
            return self.share_message(
                owner,
                MSG_ATTRIBUTE,
                0x00,
                attr.encode_for(&self.ctx, libver, format),
            );
        };

        let datatype = message.datatype.encode_at(&self.ctx, libver);
        let dataspace = message.dataspace.encode_for(&self.ctx, format);
        // `H5A__create` passes no open header for either (H5Aint.c:375-377):
        // both live inside the attribute's body, so neither has a header
        // message a `H5SM_IN_OH` record could name and both reach the heap on
        // first use.
        let (dt_flags, dt_field) =
            self.share_message(ShareOwner::Detached, MSG_DATATYPE, 0x00, datatype.clone());
        let (ds_flags, ds_field) =
            self.share_message(ShareOwner::Detached, MSG_DATASPACE, 0x00, dataspace.clone());

        let mut attr_flags = 0u8;
        if dt_flags & MSG_FLAG_SHARED != 0 {
            attr_flags |= ATTR_FLAG_TYPE_SHARED;
        }
        if ds_flags & MSG_FLAG_SHARED != 0 {
            attr_flags |= ATTR_FLAG_SPACE_SHARED;
        }
        let encoded = message.encode_with_fields(attr_flags, &dt_field, &ds_field);

        // Each shared field's heap ID sits two bytes into the pointer that
        // replaced it; the body offered below carries whatever
        // `share_message` just produced, which is a zeroed ID in the pass that
        // counts and the real one in the pass that substitutes.
        let mut nested = Vec::new();
        if attr_flags & ATTR_FLAG_TYPE_SHARED != 0 {
            nested.push(NestedShare {
                heap_id_at: encoded.datatype_at + SOHM_POINTER_HEAP_ID_AT,
                target: (MSG_DATATYPE, datatype),
            });
        }
        if attr_flags & ATTR_FLAG_SPACE_SHARED != 0 {
            nested.push(NestedShare {
                heap_id_at: encoded.dataspace_at + SOHM_POINTER_HEAP_ID_AT,
                target: (MSG_DATASPACE, dataspace),
            });
        }
        self.share_nesting_message(owner, MSG_ATTRIBUTE, 0x00, encoded.body, nested)
    }

    /// Whether `attributes` must live in dense storage rather than in the
    /// object header — the `H5O__attr_create` phase-change rule, applied to
    /// the whole set at once because this writer builds each header from
    /// scratch rather than inserting one attribute at a time.
    ///
    /// libhdf5 converts when the count *reaches* `max_compact` and another
    /// attribute arrives, so a set of exactly `max_compact` is still compact;
    /// and separately when one message would not fit the 16-bit size field an
    /// object header message has.
    ///
    /// Never in a classic file. Dense attribute storage is a fractal heap
    /// reached through an Attribute Info message, both introduced in the 1.8
    /// format; at `H5F_LIBVER_EARLIEST` libhdf5 keeps every attribute in the
    /// header however many there are (`H5O__attr_create` reaches the phase
    /// change only when the object header version allows it). An attribute
    /// too large for the 16-bit size field is then an error, which
    /// `ObjectHeader::encode_v1` raises, rather than a reason to spill.
    fn attributes_need_dense(&self, attributes: &[AttributeEntry], format: ObjectFormat) -> bool {
        if format == ObjectFormat::Legacy {
            return false;
        }
        attributes.len() > MAX_COMPACT_ATTRS
            || attributes
                .iter()
                .any(|a| self.encode_attribute(a).len() > MAX_MESSAGE_SIZE)
    }

    /// Every object whose attributes this finalize re-lays-out, with the
    /// creation-order policy each one's storage must follow.
    ///
    /// `datasets` lists the datasets whose headers this finalize will
    /// actually write. A reopened dataset that took no writes keeps its
    /// original header — and with it whatever storage that header already
    /// names — so touching its attribute storage would strand every block of
    /// it.
    ///
    /// The policy is the one the *header* records, not the one the object's
    /// creation property list asked for: those differ on a file whose
    /// shared-message configuration covers attributes, where
    /// [`header_attr_order`](Self::header_attr_order) raises every object to
    /// tracked. Storage laid out against the property list would then omit the
    /// creation indices the header says are there — and, since the Attribute
    /// Info message carries a maximum creation index only when tracked, would
    /// be two bytes shorter than the message the sizing pass measured.
    fn attribute_scopes(&self, datasets: &[usize]) -> Vec<(AttrScope, CreationOrder)> {
        let mut scopes = vec![AttrScope::Root];
        scopes.extend(
            (0..self.group_count())
                .filter(|&gi| !self.grp(gi).lock().deleted)
                .map(AttrScope::Group),
        );
        scopes.extend(datasets.iter().map(|&i| AttrScope::Dataset(i)));
        scopes
            .into_iter()
            .map(|scope| (scope, self.scope_attr_order(scope)))
            .collect()
    }

    fn scope_attr_order(&self, scope: AttrScope) -> CreationOrder {
        self.header_attr_order(match scope {
            AttrScope::Root => self.root_track_order.attrs,
            AttrScope::Group(gi) => self.grp(gi).lock().track_order.attrs,
            AttrScope::Dataset(i) => self.ds(i).lock().track_attr_order,
        })
    }

    /// Lay out and write dense attribute storage for every object that needs
    /// it, recording the resulting `Attribute Info` message per object.
    ///
    /// The sole owner of that transition. It runs after every object header
    /// has an address — an attribute may hold an object reference, and the
    /// heap holds the encoded attribute messages — and before any object
    /// header is written, because the header carries the Attribute Info
    /// message naming what this laid out. Every block is on disk before the
    /// map naming it is populated, so a header written from that map can only
    /// point at bytes that exist. The same placement rule, for the same two
    /// reasons, as [`prepare_dense_links`](Self::prepare_dense_links).
    ///
    /// Which objects spill is not decided here: `emit_attributes` asks
    /// [`attributes_need_dense`](Self::attributes_need_dense) itself, so the
    /// header measured before this ran and the header written after it agree
    /// without either consulting the other.
    fn prepare_dense_attributes(&self, datasets: &[usize]) -> IoResult<()> {
        for (scope, order) in self.attribute_scopes(datasets) {
            // Every scope here has its header rewritten, so the storage a
            // reopen found on it is superseded whether or not the new set is
            // dense again — a free driven by "the new set needs a heap" would
            // never reach an object that dropped back to compact. Freed
            // immediately before its replacement is laid out, so the rewrite
            // lands in the blocks it just gave back instead of growing the
            // file on every open/close cycle.
            self.release_superseded_dense_attrs(scope)?;
            let attributes = self.object_attributes(scope)?;
            // `close` after `start_swmr` finalizes a second time: a set
            // unchanged since it was published keeps the heap its header
            // names, and a changed one gets a new heap, the published one
            // left to the readers that may hold it.
            if self.dense_attributes.lock().contains_key(&scope)
                && self.swmr_published_attrs.lock().get(&scope) == Some(&attributes)
            {
                continue;
            }
            self.dense_attributes.lock().remove(&scope);
            if !self.attributes_need_dense(&attributes, self.attr_scope_format(scope)) {
                continue;
            }
            let dense = build_dense_attributes(&attributes, &self.ctx, order, &mut |len| {
                self.allocator.allocate(len, FreeSpaceClass::Metadata)
            })?;
            for block in &dense.blocks {
                self.handle.write_at(block.addr, &block.image)?;
            }
            self.dense_attributes.lock().insert(scope, dense.ainfo);
        }
        Ok(())
    }

    /// The object header format `scope`'s owner is written at, which is what
    /// decides whether its attributes may spill at all.
    fn attr_scope_format(&self, scope: AttrScope) -> ObjectFormat {
        match scope {
            AttrScope::Root => self.header_format(self.root_track_order),
            AttrScope::Group(gi) => self.group_header_format(gi),
            AttrScope::Dataset(i) => self.dataset_header_format(i),
        }
    }

    /// Whether a dataset's datatype message may be offered to a
    /// shared-message index at all.
    ///
    /// The datatype is the one message class carrying a `can_share` callback
    /// (`H5O__dtype_can_share`, H5Odtype.c:99), and `H5SM__can_share_common`
    /// asks it before any index is consulted (H5SM.c:895-899). It refuses an
    /// immutable type and a committed one (H5Odtype.c:1893-1901); the
    /// committed half is already answered by address at the call site.
    ///
    /// A dataset's type reaches that predicate still immutable only when
    /// `H5D__init_type` kept the caller's own `H5T_t` rather than copying it,
    /// which it does exactly when the type is immutable, is not relocatable,
    /// and the low bound this dataset's messages are written at is below
    /// `H5F_LIBVER_V18` (H5Dint.c:569-572) — the bound the dataset was
    /// *created* under, which for a dataset a reopen found is not this
    /// session's.
    /// Any of the three failing produces an `H5T_COPY_ALL` copy, which is
    /// `H5T_STATE_RDONLY` rather than immutable (H5T.c:4461-4462) and so is
    /// shareable — which is why `H5Tcopy(H5T_STD_I32LE)` shares where
    /// `H5T_STD_I32LE` itself does not (tests/fixtures/gen_sohm.c).
    ///
    /// An attribute has no such branch: `H5A__create` copies unconditionally
    /// (H5Aint.c:341), so its datatype is always eligible and
    /// [`share_attribute`](Self::share_attribute) offers it without asking.
    fn dataset_datatype_shareable(&self, datatype: &DatatypeMessage, libver: LibverBound) -> bool {
        !datatype.is_predefined() || datatype.is_relocatable() || libver >= LibverBound::V18
    }

    /// Whether the first copy of a `msg_type` message may stay literal in the
    /// object header that writes it.
    ///
    /// `H5O_msg_can_share_in_ohdr` reads the class's `H5O_SHARE_IN_OHDR` flag
    /// (H5Omessage.c:1426); the five classes that carry it are datatype
    /// (H5Odtype.c:89), dataspace (H5Osdspace.c:61), both fill value messages
    /// (H5Ofill.c:106 and :130) and the filter pipeline (H5Opline.c:65). The
    /// attribute class does not, which is why an attribute reaches the heap on
    /// its first use.
    const fn shares_in_ohdr(msg_type: u8) -> bool {
        matches!(
            msg_type,
            MSG_DATASPACE
                | MSG_DATATYPE
                | MSG_FILL_VALUE
                | MSG_FILL_VALUE_OLD
                | MSG_FILTER_PIPELINE
        )
    }

    /// What a header stores for a message a shared-message index may cover:
    /// the body itself, or a pointer into the shared-message heap.
    ///
    /// The single point at which a message is offered to an index. Every
    /// header builder routes its shareable messages through here, so the pass
    /// that counts references and the pass that substitutes pointers walk
    /// exactly the same set — the counting and the substituting cannot drift
    /// apart, because they are one call site in two phases.
    ///
    /// `owner` is `H5SM_try_share`'s `open_oh`: the header this message
    /// belongs to, or [`ShareOwner::Detached`] for a body that is part of
    /// another message rather than a message of a header.
    ///
    /// Outside a finalize, and in any file created without indexes, this is
    /// the identity.
    fn share_message(
        &self,
        owner: ShareOwner,
        msg_type: u8,
        flags: u8,
        body: Vec<u8>,
    ) -> (u8, Vec<u8>) {
        self.share_nesting_message(owner, msg_type, flags, body, Vec::new())
    }

    /// [`share_message`](Self::share_message) for a body that itself holds
    /// shared-message pointers.
    ///
    /// `nested` names each heap ID inside `body`, which is zero until the
    /// table is laid out. Two bodies that differ only in what they point at
    /// are the same bytes here and different bytes on disk, so the count and
    /// the substitute are keyed on the pair.
    fn share_nesting_message(
        &self,
        owner: ShareOwner,
        msg_type: u8,
        flags: u8,
        body: Vec<u8>,
        nested: Vec<NestedShare>,
    ) -> (u8, Vec<u8>) {
        let Some(sohm) = self.sohm.as_deref() else {
            return (flags, body);
        };
        // A message already carrying a pointer — a committed datatype — is
        // shared by address and must not be shared again, and the message
        // classes libhdf5 marks `H5O_MSG_FLAG_DONTSHARE` never reach an index.
        if flags & (MSG_FLAG_SHARED | MSG_FLAG_DONTSHARE) != 0 {
            return (flags, body);
        }
        let Some(index) = sohm.index_for(msg_type, body.len()) else {
            return (flags, body);
        };
        // `share_in_ohdr && open_oh` (H5SM.c:1400): the first copy of one of
        // these classes stays where it was written, marked shareable, and only
        // a second use moves the body to the heap.
        let ohdr = match owner {
            ShareOwner::Header(addr) if Self::shares_in_ohdr(msg_type) => Some(addr),
            _ => None,
        };
        // What a pointer to this body looks like: a zeroed heap ID until the
        // table exists, which is the width the real one has.
        let pointer = |id| {
            (
                flags | MSG_FLAG_SHARED,
                SharedMessagePointer::encode_sohm(id),
            )
        };
        match &mut *sohm.phase.lock() {
            SohmPhase::Idle => (flags, body),
            SohmPhase::Predict(first) => {
                if ohdr.is_some() && first.insert((msg_type, body.clone())) {
                    return (flags | MSG_FLAG_SHAREABLE, body);
                }
                pointer([0u8; SOHM_HEAP_ID_LEN])
            }
            // The same substitution `Predict` makes, so that what the collect
            // pass builds around a shared message is the width the resolve
            // pass will build — which is what lets an attribute body assembled
            // in this pass be the body assembled in that one, bar the heap IDs
            // it is here recording a need for.
            SohmPhase::Collect(collector) => {
                let first = collector.record(index, msg_type, &body, &nested, ohdr);
                if !first && !nested.is_empty() {
                    // This body is already here, so the pointers it holds
                    // already exist in the heap and the offers that built
                    // this copy of it must not count a second time.
                    for share in &nested {
                        collector.release(share.target.0, &share.target.1);
                    }
                }
                if ohdr.is_some() && first {
                    return (flags | MSG_FLAG_SHAREABLE, body);
                }
                pointer([0u8; SOHM_HEAP_ID_LEN])
            }
            SohmPhase::Resolve { ids, first } => {
                if ohdr.is_some() && first.insert((msg_type, body.clone())) {
                    return (flags | MSG_FLAG_SHAREABLE, body);
                }
                let key = (msg_type, body);
                match ids.get(&key) {
                    Some(&id) => pointer(id),
                    // The collect pass never saw this body — a dataspace a
                    // SWMR extend changed after the table was laid out, say.
                    // Left literal, which leaves a heap object counted for one
                    // reference more than reaches it and nothing else.
                    None => (flags, key.1),
                }
            }
        }
    }

    /// Answer every shareable message at a heap pointer's width for the rest
    /// of this finalize's allocation phase.
    ///
    /// Half of the bracket [`prepare_shared_messages`](Self::prepare_shared_messages)
    /// closes, and the reason the two can sit on opposite sides of the
    /// allocation: a header cannot be measured until it is known which of its
    /// messages are pointers, and a body cannot be counted until every address
    /// it names exists. Only the width is knowable in the first phase, and the
    /// width is all the measurement needs.
    ///
    /// A finalize that will not lay a table out — a `finalize_for_swmr`, a
    /// second finalize over a table already published — leaves the phase where
    /// it found it, so what that pass measures is what it writes.
    fn begin_shared_message_layout(&self) {
        let Some(sohm) = self.sohm.as_deref() else {
            return;
        };
        let mut phase = sohm.phase.lock();
        if matches!(*phase, SohmPhase::Idle) && sohm.table_addr.lock().is_none() {
            *phase = SohmPhase::Predict(FirstCopies::default());
        }
    }

    /// Lay out the file's shared-message table: count the bodies every header
    /// this finalize writes would share, put them in their index's heap, and
    /// arm the substitution the header builders then apply.
    ///
    /// The sole owner of the transition to `Resolve`. It runs last in the
    /// content phase, after
    /// [`prepare_dense_attributes`](Self::prepare_dense_attributes),
    /// [`prepare_link_storage`](Self::prepare_link_storage) and
    /// [`write_reference_values`](Self::write_reference_values), because a
    /// body is only counted once it is the body the file will hold: an
    /// attribute that spilled into dense storage is not in a header to be
    /// shared at all, and one holding an object reference says an object
    /// header address that exists only after the allocation phase. Counting
    /// either of them earlier would count a body no header ends up carrying,
    /// and leave the header that carries the real one literal — which
    /// [`check_header_size`] would then refuse, the block having been
    /// reserved at a pointer's width.
    ///
    /// Once per file: a second finalize (a SWMR session's close) keeps the
    /// table the first one published rather than allocating a second one and
    /// stranding the first.
    fn prepare_shared_messages(&self, datasets: &[usize]) -> IoResult<()> {
        let Some(sohm) = self.sohm.as_deref() else {
            return Ok(());
        };
        if sohm.table_addr.lock().is_some() {
            return Ok(());
        }

        // Collect: build every header this finalize will write and throw it
        // away, keeping only what its shareable messages were.
        *sohm.phase.lock() = SohmPhase::Collect(SohmCollector::new(sohm.indexes.len()));
        for &i in datasets {
            self.build_dataset_header(i)?;
        }
        for gi in 0..self.group_count() {
            if self.grp(gi).lock().deleted {
                continue;
            }
            self.build_group_header(gi)?;
        }
        self.build_root_group_header()?;
        let SohmPhase::Collect(collector) =
            std::mem::replace(&mut *sohm.phase.lock(), SohmPhase::Idle)
        else {
            return Err(crate::io::IoError::InvalidState(
                "the shared-message collect pass did not finish in the collect phase".into(),
            ));
        };

        let indexes: Vec<SohmIndexContent> = sohm
            .indexes
            .iter()
            .zip(collector.messages)
            .map(|(&spec, messages)| SohmIndexContent { spec, messages })
            .collect();
        // The table a reopen found is superseded whole by the one below, and
        // every header that pointed into it is in this finalize's rewrite set
        // — so its blocks go back immediately before the replacement is laid
        // out, and the new table lands in them instead of growing the file on
        // every open/close cycle. Taken, not read: a second finalize must not
        // free the same blocks twice.
        for (addr, len) in std::mem::take(&mut *sohm.superseded.lock()) {
            self.allocator.free(addr, len, FreeSpaceClass::Metadata);
        }
        let built = build_shared_messages(&indexes, &self.ctx, &mut |len| {
            self.allocator.allocate(len, FreeSpaceClass::Metadata)
        })?;
        for block in &built.blocks {
            self.handle.write_at(block.addr, &block.image)?;
        }

        // Only now, with every block on disk: from here the header builders
        // substitute pointers, and `write_superblock_extension` names the
        // table this laid out.
        *sohm.phase.lock() = SohmPhase::Resolve {
            ids: built.heap_ids,
            first: FirstCopies::default(),
        };
        *sohm.table_addr.lock() = Some(built.table_addr);
        Ok(())
    }

    /// Write the file's free-space managers over the space this close leaves
    /// free, and return the file-space info message body naming them.
    ///
    /// Called from [`write_superblock_extension`](Self::write_superblock_extension)
    /// once every other block of the file has an address, which is what makes
    /// the allocator's free list the file's *final* free space: a block
    /// allocated after this point would land in space a manager still claims.
    ///
    /// INVARIANT: from the moment this returns, every byte the allocator holds
    /// free is a byte some sections block records, and the two blocks each
    /// manager itself occupies are held by neither. Nothing may allocate
    /// between here and the superblock write; `write_object_headers` writes
    /// over blocks reserved in an earlier phase and is the only thing that
    /// runs in between.
    ///
    /// Returns `None` for a file with no message of its own to write — a
    /// reopen whose carried message this session must not touch, and a file
    /// created at the library defaults — which leaves both byte-identical to
    /// what the same close wrote before free space was recorded at all. A file
    /// that carries the message but keeps no managers (either non-manager
    /// strategy, or `persist: false`) gets the message back with every address
    /// undefined, which is what `H5F__super_init` writes for it.
    fn write_free_space_managers(&self) -> IoResult<Option<Vec<u8>>> {
        let Some(fs) = self.free_space.as_deref() else {
            return Ok(None);
        };
        if !fs.records_free_space() {
            return Ok(Some(fs.info.encode(&self.ctx)?));
        }
        // The managers a reopen found are superseded whole by the ones below,
        // so their blocks go back before anything is laid out: the space the
        // old manager occupied is free space the new one records, and the new
        // one may be laid out in it.
        for &(addr, len) in &fs.superseded {
            self.allocator.free(addr, len, FreeSpaceClass::Metadata);
        }

        let hdr_size = FreeSpaceHeader::encoded_size(&self.ctx) as u64;
        let settled = self.settle_free_space_managers(hdr_size, fs.info.threshold)?;

        let mut info = fs.info.clone();
        info.fs_addr = vec![UNDEF_ADDR; info.fs_addr.len()];
        for placed in &settled {
            let mut header = manager_header(&placed.sections);
            // The settle loop sized the block; that the encode agrees is the
            // invariant that makes `sect_size` a length a reader can trust.
            let needed = free_space::sinfo_encoded_size(&header, &placed.sections, &self.ctx);
            if needed > placed.sect_size {
                return Err(crate::io::IoError::InvalidState(format!(
                    "the free-space sections need {needed} bytes, not the {} laid out",
                    placed.sect_size
                )));
            }
            header.sect_addr = placed.sect_addr;
            header.sect_size = placed.sect_size;
            header.alloc_sect_size = placed.sect_size;
            self.handle.write_at(
                placed.sect_addr,
                &free_space::encode_sections(
                    &header,
                    placed.hdr_addr,
                    &placed.sections,
                    placed.sect_size as usize,
                    &self.ctx,
                ),
            )?;
            self.handle
                .write_at(placed.hdr_addr, &header.encode(&self.ctx))?;
            // `H5MF__close_delete_fstype` leaves a manager with no sections
            // without an address, so only the ones written name themselves.
            info.fs_addr[placed.manager.message_slot()] = placed.hdr_addr;
        }
        // The end of the file *after* the settle above, not before it, which
        // the field's name denies: it is 1.10 vintage, where two EOAs were
        // kept — one taken before the self-referential managers were placed
        // and one after (H5MF.c:3305 and 3382 in 1.10.11) — and the message
        // carried the first (1.10.11 H5MF.c:1833, 1999). 1.14 keeps one,
        // `f->shared->eoa_fsm_fsalloc`, read once the allocation loop has run
        // (H5MF.c:3234-3240) and encoded into this field by both close paths
        // (H5MF.c:1759, 1923); H5Fsuper.c:826 names it "the final eoa". A
        // 1.10 reader wants that value and not the older one: equal EOAs are
        // the case `H5MF_tidy_self_referential_fsm_hack` returns on
        // (1.10.11 H5MF.c:3620-3622), which is what leaves the managers this
        // close wrote in place.
        info.eoa_pre_fsm_fsalloc = self.allocator.eof();
        Ok(Some(info.encode(&self.ctx)?))
    }

    /// The file's free space as each manager will record it: address-ordered
    /// per manager, tagged with the section class that manager writes, and
    /// with everything below `threshold` left out.
    ///
    /// The allocator is the single owner of merging — `H5FS__sect_merge`'s
    /// rules, per manager and, on a paged file, per page — so nothing merges
    /// here; overlap is checked because two overlapping sections would be a
    /// manager claiming space another structure holds.
    fn free_sections(&self, threshold: u64) -> IoResult<Vec<(FreeSpaceManager, Vec<FreeSection>)>> {
        let policy = self.allocator.policy();
        let extents = self.allocator.free_extents();
        let mut sets = Vec::new();
        for manager in FreeSpaceManager::ALL {
            let mut sections: Vec<FreeSection> = extents
                .iter()
                .filter(|b| b.manager == manager)
                // `H5FS_sect_add` refuses a section below the file's
                // threshold, so a block smaller than it is space the file
                // leaks rather than records — the same trade the threshold is
                // there to make.
                .filter(|b| b.len >= threshold)
                .map(|b| FreeSection {
                    addr: b.addr,
                    len: b.len,
                    class: policy.section_class(manager),
                })
                .collect();
            sections.sort_unstable_by_key(|s| s.addr);
            if let Some(bad) = sections
                .windows(2)
                .find(|w| w[0].addr + w[0].len > w[1].addr)
            {
                return Err(crate::io::IoError::InvalidState(format!(
                    "this session freed overlapping blocks: {:#x}+{} overlaps {:#x}",
                    bad[0].addr, bad[0].len, bad[1].addr
                )));
            }
            sets.push((manager, sections));
        }
        Ok(sets)
    }

    /// Give every manager that records anything its own header and sections
    /// blocks, and return what each will write.
    ///
    /// Self-referential, which is the whole difficulty: a manager's two blocks
    /// come out of the free space the managers record, and taking them changes
    /// that space, which changes how many bytes the sections block needs.
    /// Upstream reruns the allocation pass until no manager allocates anything
    /// further — the `do { ... } while (continue_alloc_fsm)` loop in
    /// `H5MF_settle_meta_data_fsm` (H5MF.c:3213-3247) around
    /// `H5FS_vfd_alloc_hdr_and_section_info_if_needed`, which allocates
    /// through `H5MF_alloc` like everything else. So does this: the blocks
    /// come out of the same [`FileAllocator`], under the same strategy, so a
    /// paged file's manager blocks land in pages and their page remainders are
    /// recorded like any others.
    ///
    /// Two rules make it terminate. A manager, once placed, stays placed: were
    /// its blocks released because its sections had been consumed, freeing
    /// them would put those sections back and the next round would place it
    /// again. And a sections block only ever grows: upstream frees a block
    /// that turned out too small and reallocates it next round
    /// (H5FSsection.c:2418-2423), and a size that only rises reaches its
    /// bound.
    fn settle_free_space_managers(
        &self,
        hdr_size: u64,
        threshold: u64,
    ) -> IoResult<Vec<PlacedManager>> {
        /// Rounds before the layout is called divergent. A round either places
        /// a manager or grows one sections block, and there are three
        /// managers, so a file that needs more than this is not converging.
        const ROUNDS: usize = 16;

        // Raw data first and metadata last, in `H5MF_settle_raw_data_fsm`'s
        // order (H5C.c:689-696): every manager's own blocks are metadata
        // allocations, so the metadata manager funds all of them and is the
        // one whose section set the others change.
        const ORDER: [FreeSpaceManager; 3] = [
            FreeSpaceManager::RawData,
            FreeSpaceManager::Large,
            FreeSpaceManager::Metadata,
        ];

        let size_of = |sections: &[FreeSection]| {
            let ordered = free_space::serialization_order(sections);
            free_space::sinfo_encoded_size(&manager_header(&ordered), &ordered, &self.ctx)
        };
        let mut placed: Vec<PlacedManager> = Vec::new();
        for _ in 0..ROUNDS {
            let sets = self.free_sections(threshold)?;
            let sections_of = |manager: FreeSpaceManager| {
                sets.iter()
                    .find(|(m, _)| *m == manager)
                    .map(|(_, s)| s.as_slice())
                    .unwrap_or_default()
            };

            let mut changed = false;
            for manager in ORDER {
                let sections = sections_of(manager);
                if sections.is_empty() || placed.iter().any(|p| p.manager == manager) {
                    continue;
                }
                let sect_size = size_of(sections);
                let hdr_addr = self.allocator.allocate(hdr_size, FreeSpaceClass::Metadata);
                let sect_addr = self.allocator.allocate(sect_size, FreeSpaceClass::Metadata);
                placed.push(PlacedManager {
                    manager,
                    hdr_addr,
                    sect_addr,
                    sect_size,
                    sections: Vec::new(),
                });
                changed = true;
            }
            if !changed {
                for p in &mut placed {
                    let needed = size_of(sections_of(p.manager));
                    if needed > p.sect_size {
                        self.allocator
                            .free(p.sect_addr, p.sect_size, FreeSpaceClass::Metadata);
                        p.sect_size = needed;
                        p.sect_addr = self.allocator.allocate(needed, FreeSpaceClass::Metadata);
                        changed = true;
                    }
                }
            }
            if !changed {
                for p in &mut placed {
                    p.sections = free_space::serialization_order(sections_of(p.manager));
                }
                return Ok(placed);
            }
        }
        Err(crate::io::IoError::InvalidState(format!(
            "the free-space managers did not settle in {ROUNDS} rounds"
        )))
    }

    /// Write the file's superblock extension, and the sole owner of that
    /// object header.
    ///
    /// Runs after [`prepare_shared_messages`](Self::prepare_shared_messages),
    /// whose table it names, and before the superblock that names it. What it
    /// writes is [`CarriedExtension`] — every message the reopened file's
    /// extension held — plus the shared-message table message, which is the
    /// one message whose content this session owns: the table moved, so the
    /// message read is stale and the message written names the new address.
    ///
    /// A file with neither carried messages nor shared messages gets no
    /// extension, which is what libhdf5 writes for it: `H5F__super_ext_create`
    /// is called only when there is a message to put in one.
    ///
    /// Version 1, holding its messages in one chunk: the extension is created
    /// before anything raises the file's object header version
    /// (`H5F__super_ext_create` passes `H5O_HDR_STORE_TIMES` off and takes the
    /// version-1 path), so an extension of any generation of file looks the
    /// same.
    fn write_superblock_extension(&self) -> IoResult<()> {
        if self.extension.addr.lock().is_some() {
            return Ok(());
        }
        let table = self.sohm.as_deref().and_then(|sohm| {
            sohm.table_addr
                .lock()
                .map(|addr| (sohm.indexes.len(), addr))
        });
        // A file with file-space properties of its own needs an extension
        // too: the message that declares them is the only place they are
        // recorded, and a file created with them carries nothing else.
        if self.extension.carried.is_empty() && table.is_none() && self.free_space.is_none() {
            return Ok(());
        }

        let mut messages: Vec<crate::io::object_header_io::ExtensionMessage> =
            self.extension.carried.clone();
        if let Some(fs) = self.free_space.as_deref() {
            // The declared message, at exactly the length the one written
            // below will have — every field of it is fixed-width, and only
            // `persist` and the message version change the count of
            // addresses, neither of which the close alters. The image is sized
            // and its block allocated before the managers can be laid out, so
            // the message has to reach its final *length* here even though its
            // content is settled later.
            let declared = fs.info.encode(&self.ctx)?;
            match messages
                .iter_mut()
                .find(|m| m.msg_type == MSG_FILE_SPACE_INFO)
            {
                Some(msg) => msg.body = declared,
                None => messages.push(crate::io::object_header_io::ExtensionMessage {
                    msg_type: MSG_FILE_SPACE_INFO,
                    flags: MSG_FLAG_DONTSHARE | MSG_FLAG_MARK_IF_UNKNOWN,
                    body: declared,
                }),
            }
        }
        if let Some((nindexes, table_addr)) = table {
            let nindexes = u8::try_from(nindexes).map_err(|_| {
                crate::io::IoError::InvalidState(format!("{nindexes} shared-message indexes"))
            })?;
            messages.push(crate::io::object_header_io::ExtensionMessage {
                msg_type: MSG_SHARED_MESSAGE_TABLE,
                flags: MSG_FLAG_CONSTANT | MSG_FLAG_DONTSHARE,
                body: SharedMessageTableMessage {
                    version: 0,
                    table_address: table_addr,
                    nindexes,
                }
                .encode(&self.ctx),
            });
        }
        let encode = |messages: &[crate::io::object_header_io::ExtensionMessage]| {
            let mut extension = ObjectHeader::new();
            for msg in messages {
                extension.add_message(msg.msg_type, msg.flags, msg.body.clone());
            }
            extension.encode_v1(1)
        };
        let image = encode(&messages)?;
        // Freed before the replacement is placed, so a reopen reuses the block
        // instead of stranding one per open/close cycle — the rule every other
        // superseded structure follows.
        for &(addr, len) in &self.extension.superseded {
            self.allocator.free(addr, len, FreeSpaceClass::Metadata);
        }
        let addr = self
            .allocator
            .allocate(image.len() as u64, FreeSpaceClass::Metadata);

        // Every block of this file now has an address, so the allocator holds
        // exactly the file's free space: settle the free-space managers over
        // it and say in this extension where they went.
        let image = match self.write_free_space_managers()? {
            None => image,
            Some(body) => {
                let msg = messages
                    .iter_mut()
                    .find(|m| m.msg_type == MSG_FILE_SPACE_INFO)
                    .ok_or_else(|| {
                        crate::io::IoError::InvalidState(
                            "a persisting file lost its file-space info message".into(),
                        )
                    })?;
                // Same length as the declared body put in above, so the
                // image measured before the block was allocated still fits.
                if body.len() != msg.body.len() {
                    return Err(crate::io::IoError::InvalidState(format!(
                        "the file-space info message was laid out at {} bytes and \
                         written back at {}",
                        msg.body.len(),
                        body.len()
                    )));
                }
                msg.body = body;
                encode(&messages)?
            }
        };
        self.handle.write_at(addr, &image)?;
        *self.extension.addr.lock() = Some(addr);
        Ok(())
    }

    /// Allocate `size` bytes of a dataset's contiguous storage.
    ///
    /// It starts on an eight-byte boundary, the widest alignment of an
    /// element a mapped view reads in place (`crate::mapped::view` refuses
    /// an offset the element type does not permit). Nothing else this writer
    /// allocates is aligned, as libhdf5 aligns nothing by default, so a
    /// chunk or metadata block leaves no fragment behind it.
    fn allocate_contiguous(&self, size: u64) -> u64 {
        self.allocator
            .allocate_aligned(size, FreeSpaceClass::RawData, 8)
    }

    /// Define a new contiguous dataset. Returns the dataset index (used with
    /// `write_dataset_raw`).
    ///
    /// The raw-data region is allocated immediately so that
    /// `write_dataset_raw` can be called at any time before `close()`.
    pub fn create_dataset(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
    ) -> IoResult<usize> {
        let create = self.begin_create(name)?;
        let name = create.name.as_str();
        let total_elements: u64 = if dims.is_empty() {
            1
        } else {
            dims.iter().product()
        };
        let element_size = datatype.element_size() as u64;
        let data_size = total_elements * element_size;

        // Allocate space for the raw data.
        let data_addr = if data_size > 0 {
            self.allocate_contiguous(data_size)
        } else {
            UNDEF_ADDR
        };

        let dataspace = if dims.is_empty() {
            DataspaceMessage::scalar()
        } else {
            DataspaceMessage::simple(dims)
        };

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: None,
                dataspace,
                read_format: None,
                obj_header_addr: 0, // set during finalize
                data_addr,
                data_size,
                compact: None,
                chunked: None,
                fixed_array: None,
                implicit: None,
                single_chunk: None,
                btree_v1: None,
                btree_v2: None,
                append: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: None,
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version: 4,
                times: self.created_object_times(),
            },
        );

        Ok(idx)
    }

    /// Define a new dataset whose raw data lives in files outside this one —
    /// `H5Pset_external`, h5py's `external=[(name, offset, size)]`.
    ///
    /// Each entry names a file, the byte offset in it where that entry's
    /// region starts, and how many bytes of the dataset the region holds; the
    /// entries concatenate, in order, into the dataset's logical byte range,
    /// and together must cover it. Nothing is allocated in this file: the data
    /// layout message says contiguous storage at an undefined address, and it
    /// is the External File List beside it that says where the bytes are
    /// (`H5D__layout_oh_create`).
    ///
    /// A named file is created on first write and never truncated, so several
    /// slots — or several datasets — may own disjoint ranges of one file, the
    /// way `H5D__efl_write` opens them.
    ///
    /// The last slot may take the unlimited size `H5O_EFL_UNLIMITED`, which
    /// makes it absorb however many bytes the dataset comes to hold; a
    /// dataset whose dataspace is unlimited must have one, since nothing
    /// finite could cover it (`H5D__efl_construct`: "unlimited dataspace but
    /// finite storage"). Only the first dimension may be extendible, which is
    /// the same function's other rule.
    pub fn create_external_dataset(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        max_dims: Option<&[u64]>,
        files: &[(&str, u64, u64)],
    ) -> IoResult<usize> {
        if files.is_empty() {
            return Err(crate::io::IoError::InvalidState(format!(
                "external dataset '{name}' names no files; external storage is defined by \
                 the files it lives in, so at least one is required"
            )));
        }
        let create = self.begin_create(name)?;
        let name = create.name.as_str();
        let total_elements: u64 = if dims.is_empty() {
            1
        } else {
            dims.iter().product()
        };
        let data_size = total_elements * datatype.element_size() as u64;

        let mut heap = LocalHeapImage::with_empty_string();
        let mut entries = Vec::with_capacity(files.len());
        for (i, &(file_name, offset, size)) in files.iter().enumerate() {
            if file_name.is_empty() {
                return Err(crate::io::IoError::InvalidState(format!(
                    "external dataset '{name}' has a slot with an empty file name"
                )));
            }
            // `H5Pset_external` refuses to add a slot behind an unlimited one
            // ("previous file size is unlimited"): the unlimited slot already
            // owns every byte from its own start onwards, so nothing after it
            // could ever be reached.
            if size == UNLIMITED && i + 1 != files.len() {
                return Err(crate::io::IoError::InvalidState(format!(
                    "external dataset '{name}' gives slot {i} ('{file_name}') the unlimited \
                     size H5O_EFL_UNLIMITED with {} slot(s) behind it; an unlimited slot \
                     absorbs the rest of the dataset, so it can only be the last",
                    files.len() - i - 1
                )));
            }
            if offset.checked_add(size).is_none() {
                return Err(crate::io::IoError::InvalidState(format!(
                    "external dataset '{name}' slot '{file_name}' spans offset {offset} \
                     plus {size} bytes, past the end of the 64-bit address space"
                )));
            }
            entries.push(ExternalFile {
                name: file_name.to_string(),
                name_offset: heap.insert_str(file_name),
                offset,
                size,
            });
        }
        let external = ExternalStorage {
            // Filled in below, once the heap the names went into has an
            // address; the names' offsets within it are already final.
            heap_addr: UNDEF_ADDR,
            files: entries,
            // Settled by the open this create hands a handle out for, which
            // is `H5D__create` reading the dapl at H5Dint.c:1318.
            prefix: EfilePrefix::default(),
        };
        // `H5D__efl_construct`, over the dataset's *maximum* extent: the
        // slots must reserve at least every byte the dataset could come to
        // hold, and an unlimited extent can only be covered by an unlimited
        // last slot ("unlimited dataspace but finite storage").
        let max_dims = max_dims.unwrap_or(dims);
        if max_dims.len() != dims.len() {
            return Err(crate::io::IoError::InvalidState(format!(
                "external dataset '{name}' has {} dimensions but {} maximum ones",
                dims.len(),
                max_dims.len()
            )));
        }
        for (d, (&max, &cur)) in max_dims.iter().zip(dims).enumerate().skip(1) {
            if max > cur {
                return Err(crate::io::IoError::InvalidState(format!(
                    "external dataset '{name}' makes dimension {d} extendible ({cur} of \
                     {max}); only the first dimension can be extendible for external storage"
                )));
            }
        }
        let reserved = external.total_size();
        if max_dims.contains(&u64::MAX) {
            if reserved != UNLIMITED {
                return Err(crate::io::IoError::InvalidState(format!(
                    "external dataset '{name}' has an unlimited dataspace but its files \
                     reserve only {reserved} bytes; the last slot must take the unlimited \
                     size H5O_EFL_UNLIMITED"
                )));
            }
        } else {
            let max_bytes = max_dims
                .iter()
                .try_fold(datatype.element_size() as u64, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| {
                    crate::io::IoError::InvalidState(format!(
                        "external dataset '{name}' maximum extent times its element size \
                         overflows 64 bits"
                    ))
                })?;
            if reserved < max_bytes {
                return Err(crate::io::IoError::InvalidState(format!(
                    "external dataset '{name}' needs {max_bytes} bytes but its files reserve \
                     only {reserved}"
                )));
            }
        }

        // The names' heap, written now: it is ordinary metadata of this file,
        // and the message the header carries is only an address into it.
        let sa = self.ctx.sizeof_addr as usize;
        let ss = self.ctx.sizeof_size as usize;
        let heap_bytes = heap.as_bytes().to_vec();
        let heap_addr = self.allocator.allocate(
            local_heap_header_size(sa, ss) as u64,
            FreeSpaceClass::Metadata,
        );
        let heap_data_addr = self
            .allocator
            .allocate(heap_bytes.len() as u64, FreeSpaceClass::Metadata);
        let heap_hdr = LocalHeapHeader {
            data_size: heap_bytes.len() as u64,
            // Sized to hold exactly these names, so no block of it is free.
            free_list_offset: LOCAL_HEAP_FREE_NULL,
            data_addr: heap_data_addr,
        };
        self.handle.write_at(heap_addr, &heap_hdr.encode(sa, ss))?;
        self.handle.write_at(heap_data_addr, &heap_bytes)?;
        let external = ExternalStorage {
            heap_addr,
            ..external
        };

        let dataspace = if dims.is_empty() {
            DataspaceMessage::scalar()
        } else {
            let mut ds = DataspaceMessage::simple(dims);
            if max_dims != dims {
                ds.max_dims = Some(max_dims.to_vec());
            }
            ds
        };

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: Some(external),
                virtual_storage: None,
                dataspace,
                read_format: None,
                obj_header_addr: 0, // set during finalize
                // No block of this file's own: the layout message declares
                // contiguous storage at an undefined address, which is what
                // sends a reader to the external file list instead.
                data_addr: UNDEF_ADDR,
                data_size,
                compact: None,
                chunked: None,
                fixed_array: None,
                btree_v2: None,
                implicit: None,
                single_chunk: None,
                btree_v1: None,
                append: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: None,
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version: 4,
                times: self.created_object_times(),
            },
        );

        Ok(idx)
    }

    /// Define a new virtual dataset — `H5Pset_virtual`, h5py's
    /// `create_virtual_dataset(name, VirtualLayout)`.
    ///
    /// Each mapping says which elements of this dataset (`virtual_selection`)
    /// are read from which elements (`source_selection`) of a dataset in
    /// another file; the sources are never opened here, and a mapping naming
    /// one that does not exist yet is perfectly legal — libhdf5 resolves each
    /// at read time, filling from the fill value where nothing maps.
    ///
    /// The mappings do not live in the object header: they are serialized
    /// into one global heap object and the layout message carries only its
    /// address and index (`H5D__virtual_store_layout`), which is why this
    /// allocates a heap object and nothing else.
    ///
    /// An unlimited (`H5S_UNLIMITED`) selection is written as one: the
    /// mapping grows with its source, and the virtual dataset's extent in
    /// that dimension is whatever the sources reachable at read time supply
    /// (`H5D__virtual_set_extent_unlim`). A `printf`-style source name is
    /// written as one too: `%b` substitutes the block index, so one mapping
    /// stands for the family of source datasets that fill the successive
    /// blocks of an unlimited virtual selection.
    pub fn create_virtual_dataset(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        max_dims: Option<&[u64]>,
        mappings: &[VirtualMapping],
    ) -> IoResult<usize> {
        if mappings.is_empty() {
            return Err(crate::io::IoError::InvalidState(format!(
                "virtual dataset '{name}' names no mappings; a virtual dataset is defined \
                 by the source datasets it maps, so at least one is required"
            )));
        }
        for m in mappings {
            check_virtual_mapping(name, m)?;
        }

        let create = self.begin_create(name)?;
        let name = create.name.as_str();

        // The mapping list is ordinary file metadata, written now: the header
        // built at finalize carries only the heap address and object index it
        // lands at.
        let block = VirtualMappingList {
            mappings: mappings.to_vec(),
        }
        .encode(&self.ctx)?;
        let (heap_addr, heap_index) = self.insert_vlen_objects(&[&block])?[0];

        let dataspace = if dims.is_empty() {
            DataspaceMessage::scalar()
        } else {
            let mut ds = DataspaceMessage::simple(dims);
            // A caller that named no maximum gets the current dimensions, the
            // maximum `simple` already filled in: `H5Screate_simple(rank,
            // dims, NULL)` reaches the encoder with `extent.max` set
            // (H5S.c:1293-1299), so leaving it absent here would write a
            // message no upstream API call can produce.
            if let Some(max) = max_dims {
                ds.max_dims = Some(max.to_vec());
            }
            ds
        };

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: Some(VirtualStorage {
                    heap_addr,
                    heap_index: heap_index as u32,
                    mappings: mappings.to_vec(),
                }),
                dataspace,
                read_format: None,
                obj_header_addr: 0, // set during finalize
                // Not a block of this file at all: every element is read out
                // of a source dataset, so there is nothing here to allocate
                // and nothing to free when the dataset is deleted.
                data_addr: UNDEF_ADDR,
                data_size: 0,
                compact: None,
                chunked: None,
                fixed_array: None,
                btree_v2: None,
                implicit: None,
                single_chunk: None,
                btree_v1: None,
                append: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: None,
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version: 4,
                times: self.created_object_times(),
            },
        );

        Ok(idx)
    }

    /// Define a new compact dataset — `H5Pset_layout(dcpl, H5D_COMPACT)`.
    ///
    /// The raw data lives inside the data layout message in the dataset's own
    /// object header, so it costs no block of its own and no extra seek to
    /// read; the price is the ceiling, and that the whole image is rewritten
    /// whenever the header is. The buffer is created at its final length and
    /// zero-filled, which is what `H5D__compact_fill` does at create time, so
    /// a dataset never written still reads back as its fill value.
    ///
    /// Errors when the image exceeds [`MAX_COMPACT_DATA`].
    pub fn create_compact_dataset(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
    ) -> IoResult<usize> {
        let total_elements: u64 = if dims.is_empty() {
            1
        } else {
            dims.iter().product()
        };
        let data_size = total_elements * datatype.element_size() as u64;
        if data_size > MAX_COMPACT_DATA as u64 {
            return Err(crate::io::IoError::InvalidState(format!(
                "compact dataset '{name}' needs {data_size} bytes, above the \
                 {MAX_COMPACT_DATA}-byte ceiling a data layout message can hold; \
                 use contiguous or chunked storage"
            )));
        }

        let create = self.begin_create(name)?;
        let name = create.name.as_str();
        let dataspace = if dims.is_empty() {
            DataspaceMessage::scalar()
        } else {
            DataspaceMessage::simple(dims)
        };

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: None,
                dataspace,
                read_format: None,
                obj_header_addr: 0, // set during finalize
                data_addr: UNDEF_ADDR,
                data_size: 0,
                compact: Some(vec![0u8; data_size as usize]),
                chunked: None,
                fixed_array: None,
                implicit: None,
                single_chunk: None,
                btree_v1: None,
                btree_v2: None,
                append: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: None,
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version: 4,
                times: self.created_object_times(),
            },
        );

        Ok(idx)
    }

    /// Define a new dataset with the NULL dataspace: no elements at all.
    ///
    /// Distinct from a scalar dataset (`create_dataset` with `dims == []`),
    /// which holds exactly one element — a NULL dataspace holds zero, so
    /// there is no raw image to allocate: `data_addr` stays `UNDEF_ADDR` and
    /// `data_size` stays 0 permanently, the same terminal state
    /// `create_dataset` already reaches for a zero-length dimension.
    pub fn create_null_dataset(&self, name: &str, datatype: DatatypeMessage) -> IoResult<usize> {
        let create = self.begin_create(name)?;
        let name = create.name.as_str();

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: None,
                dataspace: DataspaceMessage::null(),
                read_format: None,
                obj_header_addr: 0, // set during finalize
                data_addr: UNDEF_ADDR,
                data_size: 0,
                compact: None,
                chunked: None,
                fixed_array: None,
                implicit: None,
                single_chunk: None,
                btree_v1: None,
                btree_v2: None,
                append: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: None,
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version: 4,
                times: self.created_object_times(),
            },
        );

        Ok(idx)
    }

    /// Define a new chunked dataset with an extensible array index.
    ///
    /// Returns the dataset index. The dataset starts empty (dims[0] = 0 if
    /// the first dimension is unlimited). Use `write_chunk` and
    /// `extend_dataset` to add data.
    pub fn create_chunked_dataset(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        max_dims: &[u64],
        chunk_dims: &[u64],
    ) -> IoResult<usize> {
        let create = self.begin_create(name)?;
        let name = create.name.as_str();
        validate_chunk_geometry(dims, max_dims, chunk_dims)?;
        ensure_at_most_one_unlimited(max_dims)?;
        let chunk_bytes = chunk_dims.iter().product::<u64>() * datatype.element_size() as u64;
        let layout_version = self.chunk_layout_version(false, chunk_bytes);
        let earray_params = EarrayParams::default_params();
        let ndblk_addrs = compute_ndblk_addrs(earray_params.sup_blk_min_data_ptrs)?;
        let nsblk_addrs = compute_nsblk_addrs(
            earray_params.idx_blk_elmts,
            earray_params.data_blk_min_elmts,
            earray_params.sup_blk_min_data_ptrs,
            earray_params.max_nelmts_bits,
        )?;

        // Create EA header
        let mut ea_header = ExtensibleArrayHeader::new_for_chunks(&self.ctx);
        ea_header.max_nelmts_bits = earray_params.max_nelmts_bits;
        ea_header.idx_blk_elmts = earray_params.idx_blk_elmts;
        ea_header.data_blk_min_elmts = earray_params.data_blk_min_elmts;
        ea_header.sup_blk_min_data_ptrs = earray_params.sup_blk_min_data_ptrs;
        ea_header.max_dblk_page_nelmts_bits = earray_params.max_dblk_page_nelmts_bits;

        // Allocate and write EA header (placeholder, will be updated)
        let hdr_encoded = ea_header.encode(&self.ctx);
        let ea_header_addr = self
            .allocator
            .allocate(hdr_encoded.len() as u64, FreeSpaceClass::Metadata);

        // Create EA index block with pre-allocated super block address slots
        let ea_iblk = ExtensibleArrayIndexBlock::new(
            ea_header_addr,
            earray_params.idx_blk_elmts,
            ndblk_addrs,
            nsblk_addrs,
        );

        // Allocate and write EA index block
        let iblk_encoded = ea_iblk.encode(&self.ctx);
        let ea_iblk_addr = self
            .allocator
            .allocate(iblk_encoded.len() as u64, FreeSpaceClass::Metadata);

        // Update header with index block address
        ea_header.idx_blk_addr = ea_iblk_addr;

        // Write both to disk
        let hdr_encoded = ea_header.encode(&self.ctx);
        self.handle.write_at(ea_header_addr, &hdr_encoded)?;
        self.handle.write_at(ea_iblk_addr, &iblk_encoded)?;

        // Build dataspace with max dims
        let dataspace = DataspaceMessage {
            // Chunked storage always requires at least one dimension, so
            // this is never Scalar or Null.
            class: DataspaceClass::Simple,
            dims: dims.to_vec(),
            max_dims: Some(max_dims.to_vec()),
        };

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: None,
                dataspace,
                read_format: None,
                obj_header_addr: 0,
                data_addr: UNDEF_ADDR,
                data_size: 0,
                compact: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: None,
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version,
                times: self.created_object_times(),
                fixed_array: None,
                implicit: None,
                single_chunk: None,
                btree_v1: None,
                btree_v2: None,
                chunked: Some(ChunkedDatasetInfo {
                    chunk_dims: chunk_dims.to_vec(),
                    earray_params,
                    ea_header_addr,
                    ea_iblk_addr,
                    ea_header,
                    ea_iblk,
                    chunks_written: 0,
                    unflushed: true,
                    filt_iblk: None,
                    chunk_size_len: 0,
                    ea_cache: EaCache::default(),
                }),
                append: None,
            },
        );

        Ok(idx)
    }

    /// Read a contiguous dataset's raw bytes at dataset-relative offset `off`
    /// from wherever [`DatasetInfo::contiguous_target`] says they live — the
    /// read side of [`write_contiguous_bytes`](Self::write_contiguous_bytes).
    /// Storage nothing has written yet reads as zeros.
    fn read_contiguous_bytes(&self, m: &DatasetInfo, off: u64, out: &mut [u8]) -> IoResult<()> {
        match m.contiguous_target() {
            Some(ContiguousTarget::Local(addr)) => {
                let got = self.handle.read_at_most(addr + off, out.len())?;
                out[..got.len()].copy_from_slice(&got);
                out[got.len()..].fill(0);
            }
            Some(ContiguousTarget::External { files, prefix }) => {
                read_external_file_bytes(&files, prefix.as_deref(), off, out)?;
            }
            Some(ContiguousTarget::Compact) => {
                let image = m.compact.as_deref().unwrap_or_default();
                let at = off as usize;
                let src = image.get(at..at + out.len()).ok_or_else(|| {
                    crate::io::IoError::InvalidState(format!(
                        "{} bytes at {at} run past the {}-byte compact image",
                        out.len(),
                        image.len()
                    ))
                })?;
                out.copy_from_slice(src);
            }
            Some(ContiguousTarget::Virtual) => {
                return Err(crate::io::IoError::InvalidState(format!(
                    "dataset '{}' is virtual: its elements are stored in the source \
                     datasets its mappings name",
                    m.name
                )))
            }
            None => out.fill(0),
        }
        Ok(())
    }

    /// Write `data` into a contiguous dataset's raw storage at *dataset-
    /// relative* byte offset `off`.
    ///
    /// The single owner of a contiguous raw-data write. Which storage that is
    /// — a block of this file, the files an External File List names, or a
    /// compact image — is decided once, by [`DatasetInfo::contiguous_target`],
    /// and never at a call site.
    ///
    /// A compact target takes the dataset's slot lock, so the caller must not
    /// hold it.
    fn write_contiguous_bytes(
        &self,
        index: usize,
        target: &ContiguousTarget,
        off: u64,
        data: &[u8],
    ) -> IoResult<()> {
        match target {
            ContiguousTarget::Local(addr) => Ok(self.handle.write_at(addr + off, data)?),
            ContiguousTarget::Compact => {
                let ds = self.ds(index);
                let mut m = ds.lock();
                let image = m.compact.as_mut().ok_or_else(|| {
                    crate::io::IoError::InvalidState("dataset is no longer compact".into())
                })?;
                let (at, len) = (off as usize, image.len());
                image
                    .get_mut(at..at + data.len())
                    .ok_or_else(|| {
                        crate::io::IoError::InvalidState(format!(
                            "{} bytes at {at} run past the {len}-byte compact image",
                            data.len()
                        ))
                    })?
                    .copy_from_slice(data);
                m.header_dirty = true;
                Ok(())
            }
            ContiguousTarget::External { files, prefix } => {
                // The prefix the open settled, not one resolved here:
                // `H5D__efl_write` joins against `dset->shared->extfile_prefix`
                // (H5Defl.c:429-431), the same field `H5D__efl_read` joins
                // against, so a relative name lands where a later read looks.
                write_external_file_bytes(files, prefix.as_deref(), off, data)
            }
            ContiguousTarget::Virtual => Err(virtual_write_refused()),
        }
    }

    /// Write raw bytes to a contiguous dataset identified by `index`.
    ///
    /// The caller is responsible for providing data in the correct byte order
    /// and layout. The length must match the total data size declared at
    /// creation time.
    pub fn write_dataset_raw(&self, index: usize, data: &[u8]) -> IoResult<()> {
        let ds = self.ds(index);
        let _op = ds.op.lock();
        let target = {
            let g = ds.lock();
            if g.is_chunked() {
                return Err(crate::io::IoError::InvalidState(
                    "use write_chunk for chunked datasets".into(),
                ));
            }
            let Some(target) = g.contiguous_target() else {
                return Err(crate::io::IoError::InvalidState(
                    "dataset has no data allocated".into(),
                ));
            };
            // A dataset that stores nothing of its own has no byte count to
            // check a write against — `write_contiguous_bytes` refuses it by
            // name below, which is the answer the caller needs.
            let size = g.contiguous_size();
            if target.is_storage() && data.len() as u64 != size {
                return Err(crate::io::IoError::InvalidState(format!(
                    "data size mismatch: expected {size} bytes, got {}",
                    data.len()
                )));
            }
            target
        };
        self.write_contiguous_bytes(index, &target, 0, data)
    }

    /// Write a chunk of data to a chunked dataset.
    ///
    /// `chunk_offset` is the chunk coordinates (e.g., [frame_idx] for a 1D-chunked
    /// streaming dataset where chunk_dims = [1, H, W]).
    /// Only the first (unlimited) dimension index is used for EA indexing.
    ///
    /// `data` must be exactly chunk_size bytes (product of chunk_dims * element_size).
    pub fn write_chunk(&self, index: usize, chunk_idx: u64, data: &[u8]) -> IoResult<()> {
        let ds = self.ds(index);
        let _op = ds.op.lock();
        self.flush_append_buffer(index)?;
        self.write_chunk_inner(index, chunk_idx, data)
    }

    /// [`Self::write_chunk`] body; the caller holds the dataset's op lock or
    /// the writer exclusively.
    pub(crate) fn write_chunk_inner(
        &self,
        index: usize,
        chunk_idx: u64,
        data: &[u8],
    ) -> IoResult<()> {
        let ds = self.ds(index);
        // Read the chunk geometry and filter pipeline under one brief lock,
        // then drop it: compression runs *outside* the lock, and
        // `record_ea_chunk` re-locks the same slot, so the guard must not be
        // held across either.
        let (chunk_bytes, pipeline) = {
            let g = ds.lock();
            let element_size = g.datatype.element_size() as u64;
            let chunked = g
                .chunked
                .as_ref()
                .ok_or_else(|| crate::io::IoError::InvalidState("not a chunked dataset".into()))?;
            (
                chunked.chunk_dims.iter().product::<u64>() * element_size,
                g.filter_pipeline.clone(),
            )
        };

        if data.len() as u64 != chunk_bytes {
            return Err(crate::io::IoError::InvalidState(format!(
                "chunk data size mismatch: expected {} bytes, got {}",
                chunk_bytes,
                data.len()
            )));
        }

        // Apply compression if filter pipeline is set
        let compressed;
        let write_data = if let Some(ref pipeline) = pipeline {
            compressed = filter::apply_filters(pipeline, data)?;
            &compressed
        } else {
            data
        };
        // filter_mask = 0: this path runs the whole pipeline, so no filter is
        // skipped for the chunk.
        self.record_ea_chunk(index, chunk_idx, write_data, 0)
    }

    /// Decide where a chunk's bytes belong and put them there, returning the
    /// address to record in the index.
    ///
    /// `old` is the chunk's current `(address, stored length)` if the index
    /// already holds an entry for it. This is the single owner of the
    /// rewrite-placement rule, mirroring libhdf5's `H5D__chunk_file_alloc`
    /// (`H5Dchunk.c`): a chunk whose stored size is unchanged is overwritten
    /// where it already lives, and only a chunk that no longer fits moves,
    /// releasing its old block. Without this every rewrite would abandon the
    /// old block and grow the file.
    fn place_chunk(&self, old: Option<(u64, u64)>, new_len: u64) -> u64 {
        match old {
            // Same stored size: overwrite in place. This is every unfiltered
            // rewrite (the stored size is fixed by the chunk shape) and every
            // filtered rewrite that compressed to the same length.
            Some((addr, len)) if addr != UNDEF_ADDR && len == new_len => addr,
            Some((addr, len)) if addr != UNDEF_ADDR => {
                // The chunk has to move. Under SWMR a reader may still hold an
                // index that points at the old block, so libhdf5 keeps it
                // (H5D__chunk_file_alloc skips H5MF_xfree when the file is
                // open for SWMR writing); do the same.
                if !self.swmr_active {
                    self.allocator.free(addr, len, FreeSpaceClass::RawData);
                }
                self.allocator.allocate(new_len, FreeSpaceClass::RawData)
            }
            _ => self.allocator.allocate(new_len, FreeSpaceClass::RawData),
        }
    }

    /// Resolve where extensible-array entry `idx` lives, the way
    /// `H5EA__lookup_elmt` does. With `extend` it creates the super block,
    /// data block and page on the way that do not exist yet, each written
    /// before the parent that points at it so a SWMR reader never follows an
    /// address to bytes not yet there; without, it reports the first missing
    /// one as [`EaSlot::Absent`].
    fn ea_slot(
        &self,
        c: &mut ChunkedDatasetInfo,
        k: &EaCodec,
        idx: u64,
        extend: bool,
    ) -> IoResult<EaSlot> {
        let loc = match k.geo.locate(idx)? {
            EaLoc::Index { elem } => return Ok(EaSlot::Index(elem)),
            EaLoc::Dblk(l) => l,
        };
        let u = loc.sblk_idx;
        let s = k.geo.sblk[u];
        let dblk_start = idx - loc.offset_in_dblk;
        let dblk_end = dblk_start + s.dblk_nelmts;
        let unpaged = |addr: u64| EaSlot::Block {
            addr,
            block: EaEntryBlock::Dblk {
                block_offset: loc.dblk_block_offset,
            },
            nelmts: s.dblk_nelmts as usize,
            offset: loc.offset_in_dblk as usize,
        };
        match loc.path {
            EaDblkPath::Direct { idx: di } => {
                // libhdf5 reads an index-block data block whole, never by
                // page, and under the parameters it writes these blocks
                // never reach a page; one that does is not a file it makes.
                if loc.paged {
                    return Err(crate::io::IoError::Unsupported(
                        "extensible array with paged data blocks addressed from the \
                         index block"
                            .into(),
                    ));
                }
                let mut addr = c.iblk_addrs().0[di];
                if addr == UNDEF_ADDR {
                    if !extend {
                        return Ok(EaSlot::Absent { end: dblk_end });
                    }
                    addr = self.create_ea_dblk(c, k, u, loc.dblk_block_offset)?;
                    c.iblk_addrs_mut().0[di] = addr;
                }
                Ok(unpaged(addr))
            }
            EaDblkPath::ViaSblk {
                sblk_off,
                local_dblk,
                sblk_block_offset,
                ..
            } => {
                let sblk_addr = c.iblk_addrs().1[sblk_off];
                if sblk_addr == UNDEF_ADDR && !extend {
                    return Ok(EaSlot::Absent {
                        end: k.geo.idx_blk_elmts + s.start_idx + s.ndblks * s.dblk_nelmts,
                    });
                }
                let mut held = match c.ea_cache.sblk.take_if(|h| h.addr == sblk_addr) {
                    Some(h) => h,
                    None => {
                        // The super block held so far, and its children
                        // first, reach the file before it is let go.
                        self.flush_ea(c)?;
                        if sblk_addr == UNDEF_ADDR {
                            let sb = ExtensibleArraySuperBlock::new(
                                k.class_id(),
                                k.header_addr,
                                sblk_block_offset,
                                s.ndblks as usize,
                                k.geo.sblk_page_init_len(u),
                            );
                            let len = k.geo.sblk_size(u, self.ctx.sizeof_addr, k.max_nelmts_bits);
                            let addr = self
                                .allocator
                                .allocate(len as u64, FreeSpaceClass::Metadata);
                            c.iblk_addrs_mut().1[sblk_off] = addr;
                            c.ea_header.num_sblks_created += 1;
                            c.ea_header.size_sblks_created += len as u64;
                            HeldSblk {
                                addr,
                                sb,
                                dirty: true,
                            }
                        } else {
                            HeldSblk {
                                addr: sblk_addr,
                                sb: self.read_ea_sblk(k, u, sblk_addr)?,
                                dirty: false,
                            }
                        }
                    }
                };
                let mut dblk_addr = held.sb.dblk_addrs[local_dblk];
                if dblk_addr == UNDEF_ADDR {
                    if !extend {
                        c.ea_cache.sblk = Some(held);
                        return Ok(EaSlot::Absent { end: dblk_end });
                    }
                    dblk_addr = self.create_ea_dblk(c, k, u, loc.dblk_block_offset)?;
                    held.sb.dblk_addrs[local_dblk] = dblk_addr;
                    held.dirty = true;
                }
                let slot = if loc.paged {
                    // The page-init bitmap is one MSB-first bit string over
                    // the super block's pages, `local_dblk * npages + page`.
                    let page_nelmts = k.geo.dblk_page_nelmts;
                    let page = loc.offset_in_dblk / page_nelmts;
                    let bit = local_dblk as u64 * k.geo.npages(u) + page;
                    let (byte, mask) = ((bit / 8) as usize, 0x80u8 >> (bit % 8));
                    let page_size = k.geo.dblk_page_size(k.raw_elmt_size(self.ctx.sizeof_addr));
                    let addr = dblk_addr
                        + k.geo
                            .dblk_prefix_size(self.ctx.sizeof_addr, k.max_nelmts_bits)
                            as u64
                        + page * page_size as u64;
                    if held.sb.page_init[byte] & mask == 0 {
                        if !extend {
                            c.ea_cache.sblk = Some(held);
                            return Ok(EaSlot::Absent {
                                end: dblk_start + (page + 1) * page_nelmts,
                            });
                        }
                        // H5EA__dblk_page_create: a page of undefined entries,
                        // and no statistic counts it.
                        let undef = vec![FilteredChunkEntry::undef(); page_nelmts as usize];
                        self.hold_new_ea_block(c, k, addr, EaEntryBlock::Page, &undef)?;
                        held.sb.page_init[byte] |= mask;
                        held.dirty = true;
                    }
                    EaSlot::Block {
                        addr,
                        block: EaEntryBlock::Page,
                        nelmts: page_nelmts as usize,
                        offset: (loc.offset_in_dblk % page_nelmts) as usize,
                    }
                } else {
                    unpaged(dblk_addr)
                };
                c.ea_cache.sblk = Some(held);
                Ok(slot)
            }
        }
    }

    /// Allocate a data block of super block `u` (`H5EA__dblock_create`),
    /// hold it, and count it in the header's statistics. The allocation
    /// covers a paged block's pages too, but only its prefix is held: a page
    /// is held when its first entry is set.
    fn create_ea_dblk(
        &self,
        c: &mut ChunkedDatasetInfo,
        k: &EaCodec,
        u: usize,
        block_offset: u64,
    ) -> IoResult<u64> {
        let s = k.geo.sblk[u];
        let size = k.geo.dblk_size(
            u,
            self.ctx.sizeof_addr,
            k.max_nelmts_bits,
            k.raw_elmt_size(self.ctx.sizeof_addr),
        ) as u64;
        let addr = self.allocator.allocate(size, FreeSpaceClass::Metadata);
        let nelmts = if k.geo.is_sblk_paged(u) {
            0
        } else {
            s.dblk_nelmts as usize
        };
        let undef = vec![FilteredChunkEntry::undef(); nelmts];
        self.hold_new_ea_block(c, k, addr, EaEntryBlock::Dblk { block_offset }, &undef)?;
        c.ea_header.num_dblks_created += 1;
        c.ea_header.size_dblks_created += size;
        c.ea_header.num_elmts_realized += s.dblk_nelmts;
        Ok(addr)
    }

    /// Read super block `u` at `addr`, page-init bitmap and all.
    fn read_ea_sblk(
        &self,
        k: &EaCodec,
        u: usize,
        addr: u64,
    ) -> IoResult<ExtensibleArraySuperBlock> {
        let len = k.geo.sblk_size(u, self.ctx.sizeof_addr, k.max_nelmts_bits);
        self.handle.load_metadata(|| {
            Ok(ExtensibleArraySuperBlock::decode(
                &self.handle.read_at(addr, len)?,
                &self.ctx,
                k.max_nelmts_bits,
                k.geo.sblk[u].ndblks as usize,
                k.geo.sblk_page_init_len(u),
            )?)
        })
    }

    /// The `nelmts` entries of the block at `addr`, from `c`'s held copy
    /// when it is that block.
    fn read_ea_entries(
        &self,
        c: &ChunkedDatasetInfo,
        k: &EaCodec,
        addr: u64,
        block: EaEntryBlock,
        nelmts: usize,
    ) -> IoResult<Vec<FilteredChunkEntry>> {
        let sa = self.ctx.sizeof_addr;
        let (_, len) = k.extent(block, nelmts, sa);
        if let Some(img) = &c.ea_cache.block {
            if img.addr == addr && img.bytes.len() == len {
                return Ok((0..nelmts).map(|i| img.entry(k, i, sa)).collect());
            }
        }
        self.handle.load_metadata(|| {
            self.decode_ea_entries(k, &self.handle.read_at(addr, len)?, block, nelmts)
        })
    }

    /// The `nelmts` entries of `buf`, a whole block, checked against its
    /// checksum.
    fn decode_ea_entries(
        &self,
        k: &EaCodec,
        buf: &[u8],
        block: EaEntryBlock,
        nelmts: usize,
    ) -> IoResult<Vec<FilteredChunkEntry>> {
        Ok(match block {
            EaEntryBlock::Dblk { .. } => {
                if k.filtered {
                    FilteredDataBlock::decode(
                        buf,
                        &self.ctx,
                        k.max_nelmts_bits,
                        nelmts,
                        k.chunk_size_len,
                    )?
                    .elements
                } else {
                    ExtensibleArrayDataBlock::decode(buf, &self.ctx, k.max_nelmts_bits, nelmts)?
                        .elements
                        .into_iter()
                        .map(|a| k.unfiltered_entry(a))
                        .collect()
                }
            }
            EaEntryBlock::Page => {
                if k.filtered {
                    decode_filtered_page(buf, &self.ctx, nelmts, k.chunk_size_len as usize)?
                        .into_iter()
                        .map(|e| FilteredChunkEntry {
                            addr: e.address,
                            nbytes: e.chunk_size,
                            filter_mask: e.filter_mask,
                        })
                        .collect()
                } else {
                    decode_unfiltered_page(buf, &self.ctx, nelmts)?
                        .into_iter()
                        .map(|a| k.unfiltered_entry(a))
                        .collect()
                }
            }
        })
    }

    /// Write `entries` as the block at `addr`, which is then the block
    /// `c` holds.
    fn write_ea_entries(
        &self,
        c: &mut ChunkedDatasetInfo,
        k: &EaCodec,
        addr: u64,
        block: EaEntryBlock,
        entries: &[FilteredChunkEntry],
    ) -> IoResult<()> {
        let enc = self.encode_ea_entries(k, block, entries);
        let (entries_at, _) = k.extent(block, entries.len(), self.ctx.sizeof_addr);
        // Before the write, which may be over the held block itself.
        self.flush_ea_block(c)?;
        self.handle.write_at(addr, &enc)?;
        c.ea_cache.block = Some(EaImage {
            addr,
            entries_at,
            bytes: enc,
            dirty: None,
        });
        Ok(())
    }

    /// Hold `entries` as the block at `addr`, which the file does not have
    /// yet: the block is wholly dirty, and its one write is
    /// [`flush_ea_block`](Self::flush_ea_block)'s.
    fn hold_new_ea_block(
        &self,
        c: &mut ChunkedDatasetInfo,
        k: &EaCodec,
        addr: u64,
        block: EaEntryBlock,
        entries: &[FilteredChunkEntry],
    ) -> IoResult<()> {
        let enc = self.encode_ea_entries(k, block, entries);
        let (entries_at, _) = k.extent(block, entries.len(), self.ctx.sizeof_addr);
        self.flush_ea_block(c)?;
        c.ea_cache.block = Some(EaImage {
            addr,
            entries_at,
            dirty: Some(0..enc.len()),
            bytes: enc,
        });
        Ok(())
    }

    /// `entries` as the image of `block`, its checksum last.
    fn encode_ea_entries(
        &self,
        k: &EaCodec,
        block: EaEntryBlock,
        entries: &[FilteredChunkEntry],
    ) -> Vec<u8> {
        match (block, k.filtered) {
            (EaEntryBlock::Dblk { block_offset }, true) => FilteredDataBlock {
                class_id: EA_CLS_FILT_CHUNK,
                header_addr: k.header_addr,
                block_offset,
                elements: entries.to_vec(),
            }
            .encode(&self.ctx, k.max_nelmts_bits, k.chunk_size_len),
            (EaEntryBlock::Dblk { block_offset }, false) => ExtensibleArrayDataBlock {
                class_id: EA_CLS_CHUNK,
                header_addr: k.header_addr,
                block_offset,
                elements: entries.iter().map(|e| e.addr).collect(),
            }
            .encode(&self.ctx, k.max_nelmts_bits),
            (EaEntryBlock::Page, true) => {
                let elems: Vec<FixedArrayFilteredChunkElement> = entries
                    .iter()
                    .map(|e| FixedArrayFilteredChunkElement {
                        address: e.addr,
                        chunk_size: e.nbytes,
                        filter_mask: e.filter_mask,
                    })
                    .collect();
                encode_filtered_page(&elems, &self.ctx, k.chunk_size_len as usize)
            }
            (EaEntryBlock::Page, false) => {
                let addrs: Vec<u64> = entries.iter().map(|e| e.addr).collect();
                encode_unfiltered_page(&addrs, &self.ctx)
            }
        }
    }

    /// Write the entries set in `c`'s held data block since the file last got
    /// them, then the block's checksum.
    fn flush_ea_block(&self, c: &mut ChunkedDatasetInfo) -> IoResult<()> {
        let Some(img) = c.ea_cache.block.as_mut() else {
            return Ok(());
        };
        let Some(dirty) = img.dirty.clone() else {
            return Ok(());
        };
        let ck = img.bytes.len() - 4;
        let sum = crate::format::checksum::checksum_metadata(&img.bytes[..ck]).to_le_bytes();
        img.bytes[ck..].copy_from_slice(&sum);
        if dirty.end >= ck {
            self.handle
                .write_at(img.addr + dirty.start as u64, &img.bytes[dirty.start..])?;
        } else {
            self.handle
                .write_at(img.addr + dirty.start as u64, &img.bytes[dirty])?;
            self.handle.write_at(img.addr + ck as u64, &sum)?;
        }
        img.dirty = None;
        Ok(())
    }

    /// [`flush_ea_block`](Self::flush_ea_block), then the held super block
    /// if it changed: the blocks it leads to are in the file by then.
    fn flush_ea(&self, c: &mut ChunkedDatasetInfo) -> IoResult<()> {
        self.flush_ea_block(c)?;
        if let Some(h) = c.ea_cache.sblk.as_mut().filter(|h| h.dirty) {
            let bits = c.earray_params.max_nelmts_bits;
            self.handle
                .write_at(h.addr, &h.sb.encode(&self.ctx, bits))?;
            h.dirty = false;
        }
        Ok(())
    }

    /// Make the block at `addr` the data block `c` holds, read off the file
    /// and checked on a miss after the one held before is flushed.
    fn hold_ea_block<'c>(
        &self,
        c: &'c mut ChunkedDatasetInfo,
        k: &EaCodec,
        addr: u64,
        block: EaEntryBlock,
        nelmts: usize,
    ) -> IoResult<&'c mut EaImage> {
        let (entries_at, len) = k.extent(block, nelmts, self.ctx.sizeof_addr);
        let held = c
            .ea_cache
            .block
            .as_ref()
            .is_some_and(|i| i.addr == addr && i.bytes.len() == len);
        if !held {
            self.flush_ea_block(c)?;
            let bytes = self.handle.load_metadata(|| {
                let bytes = self.handle.read_at(addr, len)?;
                self.decode_ea_entries(k, &bytes, block, nelmts)?;
                Ok::<_, crate::io::IoError>(bytes)
            })?;
            c.ea_cache.block = Some(EaImage {
                addr,
                entries_at,
                bytes,
                dirty: None,
            });
        }
        Ok(c.ea_cache.block.as_mut().unwrap())
    }

    /// Place a chunk's already-final bytes (filtered if the dataset is
    /// filtered) in the file and record them in the extensible-array index —
    /// in the index block, a data block, or a super block per the EA geometry.
    /// Shared by write_chunk and write_compressed_chunk.
    ///
    /// The index lookup happens *before* the bytes are placed, because the
    /// entry it finds is what tells [`place_chunk`](Self::place_chunk) whether
    /// this is a rewrite that can stay put.
    fn record_ea_chunk(
        &self,
        index: usize,
        chunk_idx: u64,
        final_bytes: &[u8],
        filter_mask: u32,
    ) -> IoResult<()> {
        let compressed_size = final_bytes.len() as u64;
        let ds = self.ds(index);
        // Hold one slot guard for the whole method: every dataset-state access
        // below goes through `m`, while `self.handle`/`self.allocator`/`self.ctx`
        // are disjoint fields safe to touch with the guard held.
        let mut m = ds.lock();
        let is_filtered = m.filter_pipeline.is_some();
        // For a filtered dataset the chunk's stored size is encoded in the
        // `chunk_size_len`-byte field of each filtered EA entry
        // (`FilteredChunkEntry::encode` writes `nbytes[..chunk_size_len]`,
        // which truncates silently). Reject a size that would not fit, the way
        // libhdf5's H5D_CHUNK_ENCODE_SIZE_CHECK does, instead of corrupting the
        // index. The compress path never exceeds this (chunk_size_len holds the
        // uncompressed chunk size); a direct/raw write with caller-supplied
        // bytes can.
        if is_filtered {
            let chunk_size_len = m.chunked.as_ref().unwrap().chunk_size_len as usize;
            if chunk_size_len < 8 && compressed_size >= (1u64 << (chunk_size_len * 8)) {
                return Err(crate::io::IoError::InvalidState(format!(
                    "filtered chunk size {compressed_size} does not fit in the \
                     {chunk_size_len}-byte extensible-array chunk-size field"
                )));
            }
        }
        let element_size = m.datatype.element_size() as u64;
        let c = m.chunked.as_mut().unwrap();
        c.unflushed = true;
        let k = EaCodec::new(c, element_size)?;
        match self.ea_slot(c, &k, chunk_idx, true)? {
            EaSlot::Index(elem) => {
                let idx_blk_elmts = k.geo.idx_blk_elmts;
                if is_filtered {
                    if let Some(ref mut fiblk) = c.filt_iblk {
                        let old = fiblk.elements[elem];
                        let chunk_addr =
                            self.place_chunk(Some((old.addr, old.nbytes)), compressed_size);
                        self.handle.write_at(chunk_addr, final_bytes)?;
                        fiblk.elements[elem] = FilteredChunkEntry {
                            addr: chunk_addr,
                            nbytes: compressed_size,
                            filter_mask,
                        };
                    }
                } else {
                    // An unfiltered chunk's stored size is fixed by the chunk
                    // shape, so a rewrite always fits where it already is.
                    let old = c.ea_iblk.elements[elem];
                    let chunk_addr =
                        self.place_chunk(Some((old, compressed_size)), compressed_size);
                    self.handle.write_at(chunk_addr, final_bytes)?;
                    c.ea_iblk.elements[elem] = chunk_addr;
                }
                if c.ea_header.num_elmts_realized < idx_blk_elmts {
                    c.ea_header.num_elmts_realized = idx_blk_elmts;
                }
            }
            EaSlot::Block {
                addr,
                block,
                nelmts,
                offset,
            } => {
                let sa = self.ctx.sizeof_addr;
                let img = self.hold_ea_block(c, &k, addr, block, nelmts)?;
                // A block `ea_slot` just created holds only undefined
                // entries, which read here as "no previous chunk".
                let old = img.entry(&k, offset, sa);
                let chunk_addr = self.place_chunk(Some((old.addr, old.nbytes)), compressed_size);
                self.handle.write_at(chunk_addr, final_bytes)?;
                let new = FilteredChunkEntry {
                    addr: chunk_addr,
                    nbytes: compressed_size,
                    filter_mask,
                };
                img.set_entry(&k, offset, &new, sa);
            }
            EaSlot::Absent { .. } => unreachable!("ea_slot creates what it is asked to extend"),
        }
        c.chunks_written += 1;
        if chunk_idx + 1 > c.ea_header.max_idx_set {
            c.ea_header.max_idx_set = chunk_idx + 1;
        }
        Ok(())
    }

    /// Write a slice (hyperslab) of data to a dataset, contiguous or chunked.
    ///
    /// `starts` and `counts` define the N-dimensional selection.
    /// `data` must be exactly `product(counts) * element_size` bytes.
    ///
    /// The selection is validated once here and then handed to the layout's
    /// own writer, so a caller never has to know which storage the dataset
    /// uses.
    pub fn write_slice(
        &self,
        index: usize,
        starts: &[u64],
        counts: &[u64],
        data: &[u8],
    ) -> IoResult<()> {
        let ds = self.ds(index);
        let _op = ds.op.lock();
        self.write_slice_inner(index, starts, counts, data)
    }

    /// [`Self::write_slice`] body; the caller holds the dataset's op lock or
    /// the writer exclusively.
    pub(crate) fn write_slice_inner(
        &self,
        index: usize,
        starts: &[u64],
        counts: &[u64],
        data: &[u8],
    ) -> IoResult<()> {
        let ds_ref = self.ds(index);
        let ds = ds_ref.lock();
        let is_chunked = ds.is_chunked();

        let dims = &ds.dataspace.dims;
        let element_size = ds.datatype.element_size() as u64;
        let ndims = dims.len();

        // Every hyperslab edge must stay inside the dataset; without this an
        // out-of-bounds selection writes raw bytes over neighbouring data.
        check_hyperslab(dims, starts, counts)?;
        if ndims == 0 {
            return Err(crate::io::IoError::InvalidState(
                "write_slice does not support scalar datasets; use write_dataset_raw".into(),
            ));
        }

        let out_elems: u64 = counts.iter().product();
        if data.len() as u64 != out_elems * element_size {
            return Err(crate::io::IoError::InvalidState(format!(
                "data size mismatch: expected {} bytes, got {}",
                out_elems * element_size,
                data.len()
            )));
        }

        // `dims` borrows the dataset slot; collect what the writers below need
        // so the guard can be dropped before they re-lock it.
        let dims = dims.clone();
        let target = ds.contiguous_target();
        drop(ds);

        if is_chunked {
            // Rows the append buffer holds are not in the chunks yet; writing
            // them there anyway would be undone when the buffer flushes at
            // close. Hand them to the chunks first.
            self.flush_append_buffer_if_intersecting(index, starts[0], starts[0] + counts[0])?;
            return self.write_slice_chunked(index, starts, counts, data);
        }
        let Some(target) = target else {
            return Err(crate::io::IoError::InvalidState(
                "dataset has no data allocated".into(),
            ));
        };

        // Write each maximal contiguous run in one write. Trailing
        // full-selected dimensions coalesce, mirroring the read path: a slice
        // with a full last axis becomes one write per outer index instead of
        // one write per last-axis row.
        for_each_contiguous_run(
            &dims,
            starts,
            counts,
            element_size,
            |dst_off, src_off, len| {
                self.write_contiguous_bytes(index, &target, dst_off, &data[src_off..src_off + len])
            },
        )?;

        Ok(())
    }

    /// Write a hyperslab into a chunked dataset, one chunk at a time.
    ///
    /// The selection is already validated by [`write_slice`](Self::write_slice).
    /// For each chunk the selection touches, the chunk's share of `data` is
    /// scattered into a whole-chunk buffer and the chunk is rewritten:
    ///
    /// - a chunk the selection covers completely is built from `data` alone —
    ///   nothing needs reading back (libhdf5 takes the same shortcut with the
    ///   `relax` flag of `H5D__chunk_lock`);
    /// - a chunk covered only in part starts from what is already stored, or
    ///   from a fill-value buffer when the chunk has never been written, so
    ///   neighbouring elements survive and untouched ones read as fill.
    ///
    /// An edge chunk that hangs past the dataset extent is always the partial
    /// case, so the region beyond the extent keeps its fill value.
    fn write_slice_chunked(
        &self,
        index: usize,
        starts: &[u64],
        counts: &[u64],
        data: &[u8],
    ) -> IoResult<()> {
        if counts.contains(&0) {
            return Ok(());
        }
        let geo = self.chunk_geometry(index)?;
        let ndims = geo.dims.len();
        if geo.chunk_dims.len() != ndims {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset chunk shape has {} dimensions but the dataspace has {}",
                geo.chunk_dims.len(),
                ndims
            )));
        }
        if geo.chunk_dims.contains(&0) {
            return Err(crate::io::IoError::InvalidState(
                "chunk shape has a zero-length dimension".into(),
            ));
        }
        let chunk_bytes = geo.chunk_bytes() as usize;

        // Grid range the selection touches, inclusive on both ends.
        let first: Vec<u64> = (0..ndims).map(|d| starts[d] / geo.chunk_dims[d]).collect();
        let last: Vec<u64> = (0..ndims)
            .map(|d| (starts[d] + counts[d] - 1) / geo.chunk_dims[d])
            .collect();

        let mut coords = first.clone();
        loop {
            // Intersect the selection with this chunk. `in_chunk` is the
            // region's origin inside the chunk, `in_data` its origin inside
            // the caller's counts-shaped buffer, `extent` its size.
            let mut in_chunk = vec![0u64; ndims];
            let mut in_data = vec![0u64; ndims];
            let mut extent = vec![0u64; ndims];
            let mut covers_whole_chunk = true;
            for d in 0..ndims {
                let chunk_origin = coords[d] * geo.chunk_dims[d];
                let lo = starts[d].max(chunk_origin);
                let hi = (starts[d] + counts[d]).min(chunk_origin + geo.chunk_dims[d]);
                in_chunk[d] = lo - chunk_origin;
                in_data[d] = lo - starts[d];
                extent[d] = hi - lo;
                if in_chunk[d] != 0 || extent[d] != geo.chunk_dims[d] {
                    covers_whole_chunk = false;
                }
            }

            let mut buf = if covers_whole_chunk {
                // Every byte is overwritten below.
                vec![0u8; chunk_bytes]
            } else {
                match self.read_chunk_at_coords(index, &coords)? {
                    Some(existing) => {
                        if existing.len() != chunk_bytes {
                            return Err(crate::io::IoError::InvalidState(format!(
                                "stored chunk at {coords:?} is {} bytes but the chunk shape \
                                 needs {chunk_bytes}",
                                existing.len()
                            )));
                        }
                        existing
                    }
                    None => self.new_write_chunk_buffer(index, chunk_bytes),
                }
            };

            for_each_dual_run(
                &geo.chunk_dims,
                &in_chunk,
                counts,
                &in_data,
                &extent,
                geo.element_size,
                |dst_off, src_off, len| {
                    let dst = dst_off as usize;
                    let src = src_off as usize;
                    buf[dst..dst + len].copy_from_slice(&data[src..src + len]);
                    Ok(())
                },
            )?;
            self.write_chunk_at_coords(index, &coords, &buf)?;

            // Odometer over the touched grid range.
            let mut d = ndims;
            loop {
                if d == 0 {
                    return Ok(());
                }
                d -= 1;
                if coords[d] < last[d] {
                    coords[d] += 1;
                    break;
                }
                coords[d] = first[d];
            }
        }
    }

    /// Add an attribute to the root group (file-level attribute), replacing
    /// a same-name attribute. See [`set_attribute`](Self::set_attribute).
    pub fn add_root_attribute(&self, attr: AttributeMessage) -> IoResult<()> {
        self.set_attribute(AttrTarget::Root, attr)
    }

    /// Insert `attr` into the attribute list `target` names, replacing a
    /// same-name attribute.
    ///
    /// The single owner of attribute-list mutation: an `AttributeMessage`
    /// that leaves a list here has its vlen global-heap objects released, so
    /// no replacement — vlen over vlen, numeric over vlen — can strand heap
    /// space (the attribute counterpart of issue #10's dataset fix).
    ///
    /// Under SWMR the change is committed at close, when the closing
    /// finalize rewrites the header (a continuation chunk taking what no
    /// longer fits its published block), as libhdf5 1.14 commits
    /// `H5Acreate2`/`H5Awrite` under SWMR; a superseded vlen value keeps its
    /// heap objects, since a streaming reader may hold their references.
    pub fn set_attribute(&self, target: AttrTarget<'_>, attr: AttributeMessage) -> IoResult<()> {
        self.insert_attribute(target, attr, Created)
    }

    /// The body of [`set_attribute`](Self::set_attribute), told whether the
    /// attribute it is inserting is genuinely new — see [`AttrOrigin`].
    fn insert_attribute(
        &self,
        target: AttrTarget<'_>,
        attr: AttributeMessage,
        origin: AttrOrigin,
    ) -> IoResult<()> {
        let scope = self.attr_scope(target)?;
        let tracked = self.scope_attr_order(scope).is_tracked();
        // Whatever this name meant before, it means the incoming message now.
        self.forget_attribute_reference(scope, &attr.name);
        // No size gate: an attribute whose message is too large for the
        // 16-bit size field an object header message has spills the object's
        // whole attribute set to dense storage at finalize, exactly as
        // `H5O__attr_create` does. See `attributes_need_dense`.
        let mut entry = AttributeEntry::from(attr);
        let old = self.with_attr_list(target, |attrs| {
            if let Some(pos) = attrs.iter().position(|a| a.name() == entry.name()) {
                // `H5O__attr_write` replaces an existing attribute's value and
                // leaves its `crt_idx` alone: the attribute was not created
                // again, so its creation index does not move.
                entry.set_creation_index(attrs[pos].creation_index());
                Some(std::mem::replace(&mut attrs[pos], entry))
            } else {
                // `H5O__attr_create` stamps the set's running maximum onto the
                // new attribute and post-increments it — but only a create
                // reaches for it.
                entry.set_creation_index(match origin {
                    Created => tracked.then(|| next_creation_index(attrs)),
                    Rewritten(kept) => kept,
                });
                attrs.push(entry);
                None
            }
        })?;
        match old {
            Some(old) => self.release_attr_vlen(&old),
            None => Ok(()),
        }
    }

    /// Set a variable-length string attribute on `target`, replacing any
    /// same-name attribute.
    ///
    /// Owns the whole replacement sequence: the superseded attribute is
    /// removed and its heap objects released *before* the new value's
    /// collection is allocated — the free-before-alloc order (issue #10)
    /// that lets a reopen-replace loop land in the block it just freed
    /// instead of growing the file every session. The cost, as on the
    /// dataset path: a failure between the eviction and the insert below
    /// loses the attribute rather than leaking its heap space.
    pub fn set_vlen_string_attribute(
        &self,
        target: AttrTarget<'_>,
        name: &str,
        value: &str,
    ) -> IoResult<()> {
        let origin = self.evict_attr(target, name)?;
        let attr = self.vlen_string_attribute(name, value)?;
        self.insert_attribute(target, attr, origin)
    }

    /// The array counterpart of
    /// [`set_vlen_string_attribute`](Self::set_vlen_string_attribute).
    pub fn set_vlen_string_array_attribute(
        &self,
        target: AttrTarget<'_>,
        name: &str,
        values: &[&str],
        dims: &[u64],
    ) -> IoResult<()> {
        let origin = self.evict_attr(target, name)?;
        let attr = self.vlen_string_array_attribute(name, values, dims)?;
        self.insert_attribute(target, attr, origin)
    }

    /// Set an attribute on `target` whose value is the object references
    /// naming `paths` — h5py's `obj.attrs['ref'] = f['/target'].ref`.
    ///
    /// `dims` is the attribute's dataspace: empty for the scalar shape a
    /// single reference takes, `&[n]` for an array of them. Each path names a
    /// dataset or a group (`/` is the root group) and must already exist. What
    /// reaches the file is each target's object header address, which finalize
    /// assigns — so the paths are what is stored, and the attribute's message
    /// is built from them every time an object header is
    /// ([`object_attributes`](Self::object_attributes)). The message carries a
    /// zero image of the final width until then.
    pub fn set_object_reference_attribute(
        &self,
        target: AttrTarget<'_>,
        name: &str,
        paths: &[&str],
        dims: &[u64],
    ) -> IoResult<()> {
        let scope = self.attr_scope(target)?;
        // An empty `dims` is the scalar shape, whose one element the empty
        // product already reports.
        let elements: u64 = dims.iter().product();
        if elements != paths.len() as u64 {
            return Err(crate::io::IoError::InvalidState(format!(
                "attribute '{name}' shape {dims:?} needs {elements} references, got {}",
                paths.len()
            )));
        }
        // Resolve now as well as at finalize, so a path that names nothing is
        // reported at the call that got it wrong.
        for path in paths {
            self.object_reference_target(path)?;
        }
        let datatype = DatatypeMessage::object_reference(&self.ctx);
        let image = vec![0u8; paths.len() * datatype.element_size() as usize];
        let attr = if dims.is_empty() {
            AttributeMessage::scalar_numeric(name, datatype, image)
        } else {
            AttributeMessage::array_numeric(name, datatype, dims, image)
        };
        // Through the same owner as every other attribute, which is also what
        // drops any value this name carried before.
        self.set_attribute(target, attr)?;
        self.attribute_references
            .lock()
            .push(AttributeReferenceValue {
                scope,
                name: name.to_string(),
                targets: paths.iter().map(|p| (*p).to_string()).collect(),
                stride: self.ctx.sizeof_addr as usize,
            });
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Dimension scales — the H5DS high-level API (hl/src/H5DS.c)
    // -----------------------------------------------------------------------

    /// Mark dataset `dsid` as a dimension scale — `H5DSset_scale`.
    ///
    /// Writes `CLASS` as the fixed-length null-terminated ASCII string
    /// `DIMENSION_SCALE` and, when `name` is given, `NAME` the same way: the
    /// `H5LT_set_attribute_string` form, one byte longer than the text so the
    /// terminator is stored, which is what `H5DSis_scale` requires of a scale
    /// (a 16-byte null-terminated `CLASS`). Either attribute already there is
    /// deleted and created anew, as `H5LT_set_attribute_string` does, so it
    /// takes a fresh creation index. A dataset with scales of its own
    /// (`DIMENSION_LIST`) is refused, as upstream refuses it.
    pub fn set_dimension_scale(&self, dsid: usize, name: Option<&str>) -> IoResult<()> {
        let scale_path = self.dataset_name(dsid)?;
        if self.dataset_attribute(dsid, DIMENSION_LIST)?.is_some() {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset '{scale_path}' has dimension scales attached and cannot become one"
            )));
        }
        self.set_fixed_string_attribute(dsid, "CLASS", DIMENSION_SCALE_CLASS)?;
        if let Some(name) = name {
            self.set_fixed_string_attribute(dsid, "NAME", name)?;
        }
        Ok(())
    }

    /// Attach dataset `dsid` as a dimension scale of axis `idx` of dataset
    /// `did` — `H5DSattach_scale`.
    ///
    /// Two attributes record the attachment: `DIMENSION_LIST` on `did`, one
    /// variable-length sequence of object references per axis (a scalar
    /// dataset counts as rank 1), and `REFERENCE_LIST` on `dsid`, an array
    /// of `{dataset: H5T_STD_REF_OBJ, dimension: uint}` compounds naming
    /// every (dataset, axis) the scale is attached to. `dsid` is then made a
    /// scale if it is not one already ([`set_dimension_scale`] with no name).
    /// Both lists are rewritten whole; what an existing list holds is read
    /// back as paths (registered this session, or resolved from the file's
    /// addresses), so an attach in an append session keeps earlier
    /// attachments and every reference is stamped with the address its
    /// target ends up at.
    ///
    /// Refused, as upstream refuses them: `did == dsid`; a `did` that is a
    /// scale or carries a reserved `CLASS` (`IMAGE`, `PALETTE`, `TABLE`); a
    /// `dsid` that has scales of its own; an axis beyond `did`'s rank.
    ///
    /// Attaching a scale already attached to that axis changes nothing. This
    /// is stricter than upstream, which leaves `DIMENSION_LIST` as it is but
    /// still appends a duplicate `REFERENCE_LIST` entry; a second entry for
    /// the same (dataset, axis) tells `H5DSis_attached` nothing the first
    /// does not.
    ///
    /// [`set_dimension_scale`]: Self::set_dimension_scale
    pub fn attach_dimension_scale(&self, did: usize, dsid: usize, idx: usize) -> IoResult<()> {
        let data_path = self.dataset_name(did)?;
        let scale_path = self.dataset_name(dsid)?;
        if did == dsid {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset '{data_path}' cannot be its own dimension scale"
            )));
        }
        if self.is_dimension_scale(did)? {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset '{data_path}' is a dimension scale and cannot have scales attached"
            )));
        }
        if self.dataset_attribute(dsid, DIMENSION_LIST)?.is_some() {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset '{scale_path}' has dimension scales attached and cannot be one"
            )));
        }
        if self.has_reserved_class(did)? {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset '{data_path}' holds an image, palette or table and cannot have \
                 dimension scales"
            )));
        }
        let rank = self.ds(did).lock().dataspace.dims.len().max(1);
        if idx >= rank {
            return Err(crate::io::IoError::InvalidState(format!(
                "axis {idx} is out of range for the rank-{rank} dataset '{data_path}'"
            )));
        }

        let mut lists = match self.dimension_list(did)? {
            Some(lists) => lists,
            None => vec![Vec::new(); rank],
        };
        if lists.len() != rank {
            return Err(crate::io::IoError::InvalidState(format!(
                "DIMENSION_LIST of '{data_path}' has {} entries for a rank-{rank} dataset",
                lists.len()
            )));
        }
        if lists[idx].contains(&scale_path) {
            return Ok(());
        }
        lists[idx].push(scale_path);
        self.write_dimension_list(did, &lists)?;

        let mut entries = self.reference_list(dsid)?;
        entries.push((data_path, idx as u32));
        self.write_reference_list(dsid, &entries)?;

        if !self.is_dimension_scale(dsid)? {
            self.set_dimension_scale(dsid, None)?;
        }
        Ok(())
    }

    /// The registry name of live dataset `index`, or why there is none.
    fn dataset_name(&self, index: usize) -> IoResult<String> {
        let count = self.dataset_count();
        if index >= count {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset index {index} out of range (have {count})"
            )));
        }
        let ds = self.ds(index);
        let m = ds.lock();
        if m.deleted {
            return Err(crate::io::IoError::NotFound(format!(
                "dataset '{}' has been deleted",
                m.name
            )));
        }
        Ok(m.name.clone())
    }

    /// The stored attribute `name` of dataset `index`, without marking the
    /// header dirty the way [`with_attr_list`](Self::with_attr_list) must.
    fn dataset_attribute(&self, index: usize, name: &str) -> IoResult<Option<AttributeEntry>> {
        self.dataset_name(index)?;
        Ok(self
            .ds(index)
            .lock()
            .attributes
            .iter()
            .find(|a| a.name() == name)
            .cloned())
    }

    /// Write the scalar fixed-length string attribute `name` = `value` on
    /// dataset `index` — `H5LT_set_attribute_string`: the string is stored
    /// null-terminated in `strlen + 1` bytes, and an attribute of that name
    /// is deleted first rather than written over.
    fn set_fixed_string_attribute(&self, index: usize, name: &str, value: &str) -> IoResult<()> {
        if value.as_bytes().contains(&0) {
            return Err(crate::io::IoError::InvalidState(format!(
                "attribute '{name}' value holds an interior NUL"
            )));
        }
        let size = u32::try_from(value.len() + 1).map_err(|_| {
            crate::io::IoError::InvalidState(format!(
                "attribute '{name}' value of {} bytes exceeds the fixed-string width field",
                value.len()
            ))
        })?;
        let mut data = value.as_bytes().to_vec();
        data.push(0);
        let attr =
            AttributeMessage::scalar_numeric(name, DatatypeMessage::fixed_string(size), data);
        let target = AttrTarget::Dataset(index);
        self.evict_attr(target, name)?;
        self.insert_attribute(target, attr, Created)
    }

    /// The `CLASS` attribute of dataset `index`, read the way `H5DS` reads
    /// it: as a C string, up to the first NUL.
    fn class_attribute(&self, index: usize) -> IoResult<Option<ClassAttr>> {
        use crate::format::global_heap::decode_vlen_reference;

        let Some(entry) = self.dataset_attribute(index, "CLASS")? else {
            return Ok(None);
        };
        let msg = entry.decoded().map_err(|reason| {
            crate::io::IoError::InvalidState(format!(
                "CLASS attribute of '{}' cannot be decoded: {reason}",
                self.ds(index).lock().name
            ))
        })?;
        Ok(Some(match &msg.datatype {
            DatatypeMessage::FixedString { size, padding, .. } => {
                let avail = (*size as usize).min(msg.data.len());
                ClassAttr::Fixed {
                    size: *size,
                    null_terminated: *padding == 0,
                    text: c_string(&msg.data[..avail]),
                }
            }
            DatatypeMessage::VarLenString { .. } => {
                let (_, addr, obj_idx) = decode_vlen_reference(&msg.data, &self.ctx)?;
                let bytes = if addr == 0 || addr == UNDEF_ADDR {
                    Vec::new()
                } else {
                    let obj_idx = u16::try_from(obj_idx).map_err(|_| {
                        crate::io::IoError::InvalidState(format!(
                            "global heap object index {obj_idx} does not fit the 16-bit on-disk \
                             field"
                        ))
                    })?;
                    self.read_heap_object(addr, obj_idx)?
                };
                ClassAttr::VarLen(c_string(&bytes))
            }
            _ => ClassAttr::NotString,
        }))
    }

    /// `H5DSis_scale`: a `CLASS` that is a string saying `DIMENSION_SCALE` —
    /// and, for a fixed-length string, null-terminated and exactly 16 bytes
    /// wide, the width the spec gives the attribute.
    fn is_dimension_scale(&self, index: usize) -> IoResult<bool> {
        Ok(match self.class_attribute(index)? {
            None | Some(ClassAttr::NotString) => false,
            Some(ClassAttr::Fixed {
                size,
                null_terminated,
                text,
            }) => null_terminated && size == 16 && text == DIMENSION_SCALE_CLASS,
            Some(ClassAttr::VarLen(text)) => text == DIMENSION_SCALE_CLASS,
        })
    }

    /// `H5DS_is_reserved`: a `CLASS` naming an image, palette or table — the
    /// datasets the other high-level APIs own. A `CLASS` that is not a string
    /// is an error here, where [`is_dimension_scale`](Self::is_dimension_scale)
    /// reads it as "not a scale", because that is how upstream splits them.
    fn has_reserved_class(&self, index: usize) -> IoResult<bool> {
        Ok(match self.class_attribute(index)? {
            None => false,
            Some(ClassAttr::NotString) => {
                return Err(crate::io::IoError::InvalidState(format!(
                    "CLASS attribute of '{}' is not a string",
                    self.ds(index).lock().name
                )))
            }
            Some(ClassAttr::Fixed { text, .. }) | Some(ClassAttr::VarLen(text)) => {
                matches!(text.as_str(), "IMAGE" | "PALETTE" | "TABLE")
            }
        })
    }

    /// The bytes of object `index` in the global heap collection at
    /// `collection` — `H5HG_read`.
    fn read_heap_object(&self, collection: u64, index: u16) -> IoResult<Vec<u8>> {
        use crate::format::global_heap::GlobalHeapCollection;

        let mut image = self.handle.read_at_most(collection, 4096)?;
        let declared = GlobalHeapCollection::decode_size(&image, &self.ctx)?;
        if declared > image.len() {
            image = self.handle.read_at(collection, declared)?;
        }
        let (gcol, _) = GlobalHeapCollection::decode(&image[..declared], &self.ctx)?;
        gcol.get_object(index).map(<[u8]>::to_vec).ok_or_else(|| {
            crate::io::IoError::InvalidState(format!(
                "global heap collection {collection:#x} has no object {index}"
            ))
        })
    }

    /// The path of the object whose header is at `addr` in the file as it
    /// was opened — what an object reference read back from an append
    /// session's existing attributes names.
    fn path_of_header_address(&self, addr: u64) -> IoResult<String> {
        for ds in self.dataset_refs() {
            let m = ds.lock();
            if !m.deleted && m.obj_header_written_addr == Some(addr) {
                return Ok(m.name.clone());
            }
        }
        for grp in self.group_refs() {
            let g = grp.lock();
            if !g.deleted && g.obj_header_written_addr == Some(addr) {
                return Ok(g.name.clone());
            }
        }
        Err(crate::io::IoError::InvalidState(format!(
            "object reference to header {addr:#x} names no dataset or group of this file"
        )))
    }

    /// The path a reference slot inside a global heap object names: the one
    /// registered for stamping when this session wrote the slot, else the
    /// one the address on disk resolves to.
    fn heap_reference_path(
        &self,
        collection: u64,
        index: u16,
        token_offset: usize,
        on_disk: &[u8],
    ) -> IoResult<String> {
        let registered = self
            .pending_heap_references
            .lock()
            .iter()
            .find(|p| {
                p.collection == collection && p.index == index && p.token_offset == token_offset
            })
            .map(|p| match &p.target {
                PendingHeapTarget::Dataset(path) | PendingHeapTarget::Object(path) => path.clone(),
            });
        if let Some(path) = registered {
            return Ok(path);
        }
        let mut raw = [0u8; 8];
        raw[..on_disk.len()].copy_from_slice(on_disk);
        self.path_of_header_address(u64::from_le_bytes(raw))
    }

    /// Dataset `did`'s `DIMENSION_LIST` as the paths of the scales on each
    /// axis, or `None` when it has no such attribute.
    fn dimension_list(&self, did: usize) -> IoResult<Option<Vec<Vec<String>>>> {
        use crate::format::global_heap::{decode_vlen_reference, vlen_reference_size};

        let Some(entry) = self.dataset_attribute(did, DIMENSION_LIST)? else {
            return Ok(None);
        };
        let name = || self.ds(did).lock().name.clone();
        let msg = entry.decoded().map_err(|reason| {
            crate::io::IoError::InvalidState(format!(
                "DIMENSION_LIST of '{}' cannot be decoded: {reason}",
                name()
            ))
        })?;
        match &msg.datatype {
            DatatypeMessage::VarLenSequence { base }
                if matches!(
                    **base,
                    DatatypeMessage::Reference {
                        kind: ReferenceKind::Object1,
                        ..
                    }
                ) => {}
            other => {
                return Err(crate::io::IoError::InvalidState(format!(
                    "DIMENSION_LIST of '{}' is {other}; only a sequence of H5T_STD_REF_OBJ \
                     references is supported",
                    name()
                )))
            }
        }
        let sa = self.ctx.sizeof_addr as usize;
        let ref_size = vlen_reference_size(&self.ctx);
        let mut lists = Vec::new();
        for elem in msg.data.chunks_exact(ref_size) {
            let (seq_len, addr, obj_idx) = decode_vlen_reference(elem, &self.ctx)?;
            let seq_len = seq_len as usize;
            let mut paths = Vec::with_capacity(seq_len);
            if seq_len > 0 {
                let index = u16::try_from(obj_idx).map_err(|_| {
                    crate::io::IoError::InvalidState(format!(
                        "global heap object index {obj_idx} does not fit the 16-bit on-disk field"
                    ))
                })?;
                let bytes = self.read_heap_object(addr, index)?;
                if bytes.len() < seq_len * sa {
                    return Err(crate::io::IoError::InvalidState(format!(
                        "DIMENSION_LIST of '{}' names {seq_len} scales in a {}-byte heap object",
                        name(),
                        bytes.len()
                    )));
                }
                for k in 0..seq_len {
                    paths.push(self.heap_reference_path(
                        addr,
                        index,
                        k * sa,
                        &bytes[k * sa..(k + 1) * sa],
                    )?);
                }
            }
            lists.push(paths);
        }
        Ok(Some(lists))
    }

    /// Store `lists` — the scales attached to each axis — as dataset `did`'s
    /// `DIMENSION_LIST`, replacing the one it has.
    ///
    /// Each axis is one global heap object of `sizeof_addr` bytes per scale,
    /// zero until finalize stamps the scale's header address in through
    /// [`write_heap_reference_values`](Self::write_heap_reference_values);
    /// an axis with no scale is an empty heap object, as libhdf5's
    /// `H5VL__native_blob_put` stores an empty sequence. The attribute's
    /// value is the vlen reference to each object, final at write time.
    fn write_dimension_list(&self, did: usize, lists: &[Vec<String>]) -> IoResult<()> {
        use crate::format::global_heap::{
            encode_vlen_reference, vlen_reference_size, vlen_seq_len,
        };

        let target = AttrTarget::Dataset(did);
        let origin = self.evict_attr(target, DIMENSION_LIST)?;
        let sa = self.ctx.sizeof_addr as usize;
        let blobs: Vec<Vec<u8>> = lists.iter().map(|l| vec![0u8; l.len() * sa]).collect();
        let items: Vec<&[u8]> = blobs.iter().map(Vec::as_slice).collect();
        let placements = self.insert_vlen_objects(&items)?;

        let mut data = Vec::with_capacity(lists.len() * vlen_reference_size(&self.ctx));
        let mut pending = self.pending_heap_references.lock();
        for (axis, &(collection, index)) in placements.iter().enumerate() {
            for (k, path) in lists[axis].iter().enumerate() {
                pending.push(PendingHeapReference {
                    collection,
                    index,
                    token_offset: k * sa,
                    target: PendingHeapTarget::Object(path.clone()),
                });
            }
            data.extend_from_slice(&encode_vlen_reference(
                vlen_seq_len(lists[axis].len())?,
                collection,
                u32::from(index),
                &self.ctx,
            ));
        }
        drop(pending);

        let attr = AttributeMessage {
            name: DIMENSION_LIST.to_string(),
            datatype: DatatypeMessage::VarLenSequence {
                base: Box::new(DatatypeMessage::object_reference(&self.ctx)),
            },
            dataspace: DataspaceMessage::simple(&[lists.len() as u64]),
            data,
        };
        self.insert_attribute(target, attr, origin)
    }

    /// Scale `dsid`'s `REFERENCE_LIST` as (dataset path, axis) pairs; empty
    /// when it has no such attribute.
    fn reference_list(&self, dsid: usize) -> IoResult<Vec<(String, u32)>> {
        let Some(entry) = self.dataset_attribute(dsid, REFERENCE_LIST)? else {
            return Ok(Vec::new());
        };
        let name = || self.ds(dsid).lock().name.clone();
        let msg = entry.decoded().map_err(|reason| {
            crate::io::IoError::InvalidState(format!(
                "REFERENCE_LIST of '{}' cannot be decoded: {reason}",
                name()
            ))
        })?;
        let unsupported = |why: String| {
            crate::io::IoError::InvalidState(format!(
                "REFERENCE_LIST of '{}' is {}; {why}",
                name(),
                msg.datatype
            ))
        };
        let DatatypeMessage::Compound { size, members } = &msg.datatype else {
            return Err(unsupported("a compound is required".into()));
        };
        let member = |m: &str| {
            members
                .iter()
                .find(|c| c.name == m)
                .ok_or_else(|| unsupported(format!("member '{m}' is missing")))
        };
        let dataset = member("dataset")?;
        let dimension = member("dimension")?;
        let sa = self.ctx.sizeof_addr as usize;
        if !matches!(
            dataset.datatype,
            DatatypeMessage::Reference {
                kind: ReferenceKind::Object1,
                ..
            }
        ) {
            return Err(unsupported(
                "only an H5T_STD_REF_OBJ 'dataset' member is supported".into(),
            ));
        }
        let DatatypeMessage::FixedPoint {
            size: 4,
            byte_order,
            ..
        } = dimension.datatype
        else {
            return Err(unsupported(
                "a 4-byte integer 'dimension' member is required".into(),
            ));
        };
        let stride = *size as usize;
        let registered: Option<Vec<String>> = self
            .attribute_references
            .lock()
            .iter()
            .find(|r| r.scope == AttrScope::Dataset(dsid) && r.name == REFERENCE_LIST)
            .map(|r| r.targets.clone());
        let mut entries = Vec::with_capacity(msg.data.len() / stride);
        for (i, elem) in msg.data.chunks_exact(stride).enumerate() {
            let at = |offset: u32, len: usize| {
                elem.get(offset as usize..offset as usize + len)
                    .ok_or_else(|| unsupported(format!("element {i} is too short for its members")))
            };
            let path = match &registered {
                Some(targets) => targets.get(i).cloned().ok_or_else(|| {
                    crate::io::IoError::InvalidState(format!(
                        "REFERENCE_LIST of '{}' entry {i} has no registered target",
                        name()
                    ))
                })?,
                None => {
                    let mut raw = [0u8; 8];
                    raw[..sa].copy_from_slice(at(dataset.offset, sa)?);
                    self.path_of_header_address(u64::from_le_bytes(raw))?
                }
            };
            let dim: [u8; 4] = at(dimension.offset, 4)?.try_into().expect("4 bytes");
            let dim = match byte_order {
                ByteOrder::LittleEndian => u32::from_le_bytes(dim),
                ByteOrder::BigEndian => u32::from_be_bytes(dim),
            };
            entries.push((path, dim));
        }
        Ok(entries)
    }

    /// Store `entries` as scale `dsid`'s `REFERENCE_LIST`, replacing the one
    /// it has — deleted and created anew, as upstream does, so it takes a
    /// fresh creation index.
    ///
    /// The element is libhdf5's `ds_list_t` as it lands on disk: the
    /// reference at offset 0, `dimension` right after it, and the struct's
    /// trailing padding — 16 bytes over 8-byte addresses. The addresses are
    /// stamped at finalize through [`object_attributes`](Self::object_attributes)
    /// like any reference attribute's; the `dimension` fields are final here.
    fn write_reference_list(&self, dsid: usize, entries: &[(String, u32)]) -> IoResult<()> {
        use crate::format::messages::datatype::CompoundMember;

        let target = AttrTarget::Dataset(dsid);
        self.evict_attr(target, REFERENCE_LIST)?;
        let sa = self.ctx.sizeof_addr as usize;
        let stride = sa + 8;
        let datatype = DatatypeMessage::compound(
            stride as u32,
            vec![
                CompoundMember {
                    name: "dataset".to_string(),
                    offset: 0,
                    datatype: DatatypeMessage::object_reference(&self.ctx),
                },
                CompoundMember {
                    name: "dimension".to_string(),
                    offset: sa as u32,
                    datatype: DatatypeMessage::u32_type(),
                },
            ],
        );
        let mut data = vec![0u8; entries.len() * stride];
        for (i, (_, dim)) in entries.iter().enumerate() {
            data[i * stride + sa..i * stride + sa + 4].copy_from_slice(&dim.to_le_bytes());
        }
        let attr = AttributeMessage::array_numeric(
            REFERENCE_LIST,
            datatype,
            &[entries.len() as u64],
            data,
        );
        self.insert_attribute(target, attr, Created)?;
        self.attribute_references
            .lock()
            .push(AttributeReferenceValue {
                scope: AttrScope::Dataset(dsid),
                name: REFERENCE_LIST.to_string(),
                targets: entries.iter().map(|(p, _)| p.clone()).collect(),
                stride,
            });
        Ok(())
    }

    /// Take the attribute `name` off `target`'s list, releasing its heap
    /// objects. No-op when absent.
    ///
    /// What it answers is what the insert that follows it must be told: an
    /// attribute that was there is being rewritten and keeps its creation
    /// index, and one that was not is created.
    fn evict_attr(&self, target: AttrTarget<'_>, name: &str) -> IoResult<AttrOrigin> {
        self.forget_attribute_reference(self.attr_scope(target)?, name);
        let old = self.with_attr_list(target, |attrs| {
            attrs
                .iter()
                .position(|a| a.name() == name)
                .map(|pos| attrs.remove(pos))
        })?;
        match old {
            Some(old) => {
                let origin = Rewritten(old.creation_index());
                self.release_attr_vlen(&old)?;
                Ok(origin)
            }
            None => Ok(Created),
        }
    }

    /// Release the global-heap objects a superseded attribute owned.
    /// Recognizes top-level vlen datatypes only: a *compound* attribute
    /// with vlen members — which this crate cannot write, only a foreign
    /// file can carry — keeps its members' heap objects when replaced or
    /// deleted, the storage cost the foreign writer accepted. Every other
    /// class stores its value inline in the message. Per-object removal
    /// keeps collections shared with other refs (libhdf5-written files)
    /// intact. Under SWMR nothing is released: a streaming reader may hold
    /// the references (the same rule `swmr_active` sets for chunks).
    fn release_attr_vlen(&self, old: &AttributeEntry) -> IoResult<()> {
        use crate::format::messages::datatype::DatatypeMessage;
        if self.swmr_active {
            return Ok(());
        }
        // An attribute whose message this crate could not decode keeps
        // whatever heap space it references: releasing objects named by bytes
        // we cannot interpret would free storage that is still live.
        let Some(old) = old.readable() else {
            return Ok(());
        };
        if matches!(
            old.datatype,
            DatatypeMessage::VarLenString { .. } | DatatypeMessage::VarLenSequence { .. }
        ) {
            self.release_vlen_references(&old.data)?;
        }
        Ok(())
    }

    /// Run `f` on the attribute list `target` names — the accessor every
    /// attribute mutation shares.
    fn with_attr_list<R>(
        &self,
        target: AttrTarget<'_>,
        f: impl FnOnce(&mut Vec<AttributeEntry>) -> R,
    ) -> IoResult<R> {
        match target {
            AttrTarget::Root => Ok(f(&mut self.root_attributes.lock())),
            AttrTarget::Group(path) => {
                let path = self.canonical_group_path(path);
                for grp in self.group_refs() {
                    let mut g = grp.lock();
                    if g.name == path && !g.deleted {
                        return Ok(f(&mut g.attributes));
                    }
                }
                Err(crate::io::IoError::NotFound(format!(
                    "group '{path}' not found"
                )))
            }
            AttrTarget::Dataset(index) => {
                let count = self.dataset_count();
                if index >= count {
                    return Err(crate::io::IoError::InvalidState(format!(
                        "dataset index {index} out of range (have {count})"
                    )));
                }
                let ds = self.ds(index);
                let mut m = ds.lock();
                // Every caller of this mutates the list, and a reopened
                // dataset's header is rewritten only when it is marked stale.
                m.header_dirty = true;
                Ok(f(&mut m.attributes))
            }
        }
    }

    /// Store each of `items` as a global heap object and return its
    /// placement `(collection address, object index)`, in input order —
    /// the writer side of libhdf5's `H5HG_insert`.
    ///
    /// Placement follows libhdf5: a collection from the CWFS list takes an
    /// item when its free space holds the object *and* a residual
    /// free-space marker header (`encode_at_size` always emits the
    /// marker); what no listed collection can take goes into a fresh
    /// collection, spilling into another at the 65535-object index cap.
    /// One batch may therefore span several collections — invisible to
    /// readers, which resolve each reference's own collection address. An
    /// empty batch allocates nothing: an empty collection still encodes
    /// to the 4096-byte `H5HG_MINALLOC` minimum, a block nothing would
    /// reference. libhdf5 additionally tries to extend a nearly-full
    /// collection's block in place (`H5MF_try_extend`); this writer does
    /// not — an oversized item always starts a fresh collection.
    ///
    /// The `cwfs` lock is held across every read-modify-rewrite of a
    /// listed collection block: it serializes concurrent inserts (two
    /// datasets' writers can pack the same block) and inserts against
    /// [`release_vlen_references`](Self::release_vlen_references), which
    /// rewrites the same blocks when objects are freed.
    ///
    /// Under SWMR the CWFS list is neither consulted nor updated and every
    /// batch gets fresh collections: packing rewrites a block a streaming
    /// reader may be mid-walk on — the same reason `place_chunk` keeps a
    /// relocated chunk's old block.
    fn insert_vlen_objects(&self, items: &[&[u8]]) -> IoResult<Vec<(u64, u16)>> {
        use crate::format::global_heap::{GlobalHeapCollection, GlobalHeapObject};

        if items.is_empty() {
            return Ok(Vec::new());
        }
        let objhdr = GlobalHeapCollection::object_disk_size(&self.ctx, 0);
        let mut placements = Vec::with_capacity(items.len());
        let mut i = 0;

        // Pack into listed collections while one can take the next item.
        if !self.swmr_active {
            let mut cwfs = self.cwfs.lock();
            while i < items.len() {
                let need = GlobalHeapCollection::object_disk_size(&self.ctx, items[i].len());
                let Some(pos) = cwfs.iter().position(|e| e.free >= need + objhdr) else {
                    // Second pass of libhdf5's H5F_cwfs_find_free_heap: no
                    // listed collection has room, so try to grow one in
                    // place before falling back to a fresh collection.
                    if self.extend_listed_collection(&mut cwfs, need + objhdr)? {
                        continue;
                    }
                    break;
                };
                let (addr, size) = (cwfs[pos].addr, cwfs[pos].size);
                let image = self.handle.read_at(addr, size)?;
                let (mut gcol, _) = GlobalHeapCollection::decode(&image[..size], &self.ctx)?;
                // The disk is the truth for free space; the entry is a hint.
                let Some(mut free) = gcol.free_space_at(&self.ctx, size) else {
                    cwfs.remove(pos);
                    continue;
                };
                let mut next_idx = gcol.max_index();
                let mut took = false;
                while i < items.len() && next_idx < u16::MAX {
                    let need = GlobalHeapCollection::object_disk_size(&self.ctx, items[i].len());
                    if free < need + objhdr {
                        break;
                    }
                    next_idx += 1;
                    gcol.objects.push(GlobalHeapObject {
                        index: next_idx,
                        ref_count: 0,
                        data: items[i].to_vec(),
                    });
                    placements.push((addr, next_idx));
                    free -= need;
                    took = true;
                    i += 1;
                }
                if took {
                    let rewritten = gcol.encode_at_size(&self.ctx, size)?;
                    self.handle.write_at(addr, &rewritten)?;
                    // Correct the entry to the measured free space and move
                    // it to the front — libhdf5 keeps `cwfs` in
                    // most-recently-used order.
                    let mut e = cwfs.remove(pos);
                    e.free = free;
                    cwfs.insert(0, e);
                } else if next_idx == u16::MAX {
                    // At the index cap nothing can be inserted no matter the
                    // free space; drop the entry or the scan re-picks it
                    // forever. (A removal can lower the top index again, and
                    // the release side re-lists the collection then.)
                    cwfs.remove(pos);
                } else {
                    // The hint overstated the block's free space — shrink it
                    // to the measured value so the scan moves on.
                    cwfs[pos].free = free;
                }
            }
        }

        // What remains goes into fresh collections.
        while i < items.len() {
            let mut gcol = GlobalHeapCollection::new();
            // Objects are pushed with a running index: `add_object` rescans
            // for the max index per call, O(n²) across a spill-sized batch.
            let mut next_idx: u16 = 0;
            while i < items.len() && next_idx < u16::MAX {
                next_idx += 1;
                gcol.objects.push(GlobalHeapObject {
                    index: next_idx,
                    ref_count: 0,
                    data: items[i].to_vec(),
                });
                i += 1;
            }
            let encoded = gcol.encode(&self.ctx);
            let addr = self
                .allocator
                .allocate(encoded.len() as u64, FreeSpaceClass::RawData);
            self.handle.write_at(addr, &encoded)?;
            for idx in 1..=next_idx {
                placements.push((addr, idx));
            }
            // List the block's leftover free space for later inserts — the
            // minimum-size padding of a small batch is most of 4096 bytes.
            // Below two object headers not even an empty object fits.
            if !self.swmr_active {
                if let Some(free) = gcol.free_space_at(&self.ctx, encoded.len()) {
                    if free >= 2 * objhdr {
                        cwfs_note(&mut self.cwfs.lock(), addr, encoded.len(), free);
                    }
                }
            }
        }
        Ok(placements)
    }

    /// Try to extend one listed collection in place so it can take an
    /// object needing `want` bytes of free space — the second pass of
    /// libhdf5's `H5F_cwfs_find_free_heap`: grow the file allocation
    /// ([`FileAllocator::try_extend`], mirroring `H5MF_try_extend`) and then
    /// the collection itself (`H5HG_extend`: a larger declared size and a
    /// free-space marker covering the new tail — here by re-encoding at the
    /// grown size, which writes exactly those two things).
    ///
    /// Extension size is `max(collection_size, shortfall)` — at least a
    /// doubling — capped so the result stays within [`GCOL_MAX_SIZE`], both
    /// as upstream computes them. On success the grown entry moves to the
    /// front of the list and the caller's scan re-picks it; the free-space
    /// measurement is taken from the block on disk, not the list's hint, so
    /// the rewrite and the entry agree.
    ///
    /// Caller holds the `cwfs` lock (it passes the guarded list), which is
    /// what serializes this read-modify-rewrite against concurrent inserts
    /// and releases.
    fn extend_listed_collection(&self, cwfs: &mut Vec<CwfsEntry>, want: usize) -> IoResult<bool> {
        use crate::format::global_heap::{GlobalHeapCollection, GCOL_MAX_SIZE};

        let mut pos = 0;
        while pos < cwfs.len() {
            let (addr, size) = (cwfs[pos].addr, cwfs[pos].size);
            let image = self.handle.read_at(addr, size)?;
            let (gcol, _) = GlobalHeapCollection::decode(&image[..size], &self.ctx)?;
            // The disk is the truth for free space; the entry is a hint.
            let Some(free) = gcol.free_space_at(&self.ctx, size) else {
                cwfs.remove(pos);
                continue;
            };
            // A hint can understate the block (upstream's FREE_SIZE is its
            // in-memory truth and cannot): if the block already has room,
            // correct the hint instead of doubling the collection.
            if free >= want {
                cwfs[pos].free = free;
                return Ok(true);
            }
            let new_need = size.max(want.saturating_sub(free));
            if size + new_need > GCOL_MAX_SIZE
                || !self.allocator.try_extend(
                    addr,
                    size as u64,
                    new_need as u64,
                    FreeSpaceClass::RawData,
                )
            {
                pos += 1;
                continue;
            }
            let new_size = size + new_need;
            let rewritten = gcol.encode_at_size(&self.ctx, new_size)?;
            self.handle.write_at(addr, &rewritten)?;
            let mut e = cwfs.remove(pos);
            e.size = new_size;
            e.free = free + new_need;
            cwfs.insert(0, e);
            return Ok(true);
        }
        Ok(false)
    }

    /// Create a variable-length string dataset and write string data.
    ///
    /// Stores strings in the global heap. The dataset raw data consists of
    /// vlen references (collection_addr + object_index pairs).
    ///
    /// `dims` is the dataspace, row-major over `strings`: empty for a scalar
    /// holding one string. `charset` is the datatype's declared character
    /// set (0 = ASCII, 1 = UTF-8). Both are checked before anything is
    /// written, so the dataspace and the type never misdescribe the data.
    pub fn create_vlen_string_dataset(
        &self,
        name: &str,
        strings: &[&str],
        dims: &[u64],
        charset: u8,
    ) -> IoResult<usize> {
        use crate::format::global_heap::encode_vlen_reference;
        use crate::format::messages::datatype::DatatypeMessage;

        let n: u64 = dims.iter().product();
        if n != strings.len() as u64 {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset '{name}' shape {dims:?} needs {n} strings, got {}",
                strings.len()
            )));
        }
        ensure_vlen_charset(charset, strings)?;

        let create = self.begin_create(name)?;
        let name = create.name.as_str();
        let num_strings = strings.len() as u64;

        // Store the strings as heap objects; a batch that fits an earlier
        // collection's free space shares its block.
        let items: Vec<&[u8]> = strings.iter().map(|s| s.as_bytes()).collect();
        let placements = self.insert_vlen_objects(&items)?;

        // Build raw data: vlen references
        let ref_size = crate::format::global_heap::vlen_reference_size(&self.ctx);
        let data_size = (num_strings as usize) * ref_size;
        let mut raw_data = Vec::with_capacity(data_size);
        for (i, &(gcol_addr, obj_idx)) in placements.iter().enumerate() {
            let seq_len = crate::format::global_heap::vlen_seq_len(strings[i].len())?;
            raw_data.extend_from_slice(&encode_vlen_reference(
                seq_len,
                gcol_addr,
                obj_idx as u32,
                &self.ctx,
            ));
        }

        // Allocate and write raw data
        let data_addr = self.allocate_contiguous(data_size as u64);
        self.handle.write_at(data_addr, &raw_data)?;

        // Create the dataset with vlen string datatype
        let datatype = DatatypeMessage::VarLenString {
            padding: 0,
            charset,
        };
        let dataspace = crate::format::messages::dataspace::DataspaceMessage::simple(dims);

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: None,
                dataspace,
                read_format: None,
                obj_header_addr: 0,
                data_addr,
                data_size: data_size as u64,
                compact: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: None,
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version: 4,
                times: self.created_object_times(),
                chunked: None,
                fixed_array: None,
                implicit: None,
                single_chunk: None,
                btree_v1: None,
                btree_v2: None,
                append: None,
            },
        );

        Ok(idx)
    }

    /// Create a 1-D variable-length byte-array dataset.
    ///
    /// The `u8` case of [`create_vlen_sequence_dataset`], where an item's
    /// byte image and its element count are the same number.
    ///
    /// [`create_vlen_sequence_dataset`]: Self::create_vlen_sequence_dataset
    ///
    /// Superseded in production by [`write_vlen_numeric`](crate::H5File::write_vlen_numeric)
    /// (`H5Group::write_vlen_bytes` routes through it, not through here);
    /// kept as a direct entry point for this crate's own white-box tests.
    #[cfg(test)]
    pub fn create_vlen_bytes_dataset(&self, name: &str, items: &[&[u8]]) -> IoResult<usize> {
        use crate::format::messages::datatype::DatatypeMessage;

        self.create_vlen_sequence_dataset(name, DatatypeMessage::u8_type(), items)
    }

    /// Create a 1-D variable-length sequence dataset over `base`.
    ///
    /// Each item is the encoded image of one sequence — `n * base.element_size()`
    /// bytes in the base type's own byte order — and is stored as a global-heap
    /// object; the dataset holds one vlen reference per item, the same on-disk
    /// shape a vlen string dataset has. The `H5T_VLEN` length field counts base
    /// elements rather than bytes, so an image whose length is not a whole
    /// number of elements is refused here rather than stored under a length
    /// that misreads it.
    pub fn create_vlen_sequence_dataset(
        &self,
        name: &str,
        base: DatatypeMessage,
        items: &[&[u8]],
    ) -> IoResult<usize> {
        use crate::format::global_heap::encode_vlen_reference;
        use crate::format::messages::datatype::DatatypeMessage;

        let elem_size = base.element_size() as usize;
        if elem_size == 0 {
            return Err(crate::io::IoError::InvalidState(format!(
                "vlen base datatype {base} has no element size"
            )));
        }
        for (i, item) in items.iter().enumerate() {
            if !item.len().is_multiple_of(elem_size) {
                return Err(crate::io::IoError::InvalidState(format!(
                    "sequence {i} is {} bytes, not a whole number of {elem_size}-byte elements",
                    item.len()
                )));
            }
        }

        let create = self.begin_create(name)?;
        let name = create.name.as_str();
        let num_items = items.len() as u64;

        // Store the sequence images as heap objects, sharing collection
        // blocks as `create_vlen_string_dataset` does.
        let placements = self.insert_vlen_objects(items)?;

        // Build raw data: one vlen reference per item.
        let ref_size = crate::format::global_heap::vlen_reference_size(&self.ctx);
        let data_size = (num_items as usize) * ref_size;
        let mut raw_data = Vec::with_capacity(data_size);
        for (i, &(gcol_addr, obj_idx)) in placements.iter().enumerate() {
            let seq_len = crate::format::global_heap::vlen_seq_len(items[i].len() / elem_size)?;
            raw_data.extend_from_slice(&encode_vlen_reference(
                seq_len,
                gcol_addr,
                obj_idx as u32,
                &self.ctx,
            ));
        }

        // Allocate and write raw data.
        let data_addr = self.allocate_contiguous(data_size as u64);
        self.handle.write_at(data_addr, &raw_data)?;

        let datatype = DatatypeMessage::VarLenSequence {
            base: Box::new(base),
        };
        let dataspace = crate::format::messages::dataspace::DataspaceMessage::simple(&[num_items]);

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: None,
                dataspace,
                read_format: None,
                obj_header_addr: 0,
                data_addr,
                data_size: data_size as u64,
                compact: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: None,
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version: 4,
                times: self.created_object_times(),
                chunked: None,
                fixed_array: None,
                implicit: None,
                single_chunk: None,
                btree_v1: None,
                btree_v2: None,
                append: None,
            },
        );

        Ok(idx)
    }

    /// Create a chunked, compressed variable-length string dataset.
    ///
    /// Strings are stored in the global heap (same as `create_vlen_string_dataset`),
    /// but the vlen references are stored in chunked layout with the given filter
    /// pipeline (e.g., deflate, zstd). `chunk_size` is the number of strings per chunk.
    pub fn create_vlen_string_dataset_compressed(
        &self,
        name: &str,
        strings: &[&str],
        chunk_size: usize,
        pipeline: FilterPipeline,
    ) -> IoResult<usize> {
        use crate::format::global_heap::encode_vlen_reference;
        use crate::format::messages::datatype::DatatypeMessage;

        let create = self.begin_create(name)?;
        let name = create.name.as_str();
        let num_strings = strings.len() as u64;
        validate_chunk_geometry(&[num_strings], &[num_strings], &[chunk_size as u64])?;

        // Store the strings as heap objects; the geometry validation above
        // must precede this so a refused call allocates nothing.
        let items: Vec<&[u8]> = strings.iter().map(|s| s.as_bytes()).collect();
        let placements = self.insert_vlen_objects(&items)?;

        // Build raw data: vlen references
        let ref_size = crate::format::global_heap::vlen_reference_size(&self.ctx);
        let data_size = (num_strings as usize) * ref_size;
        let mut raw_data = Vec::with_capacity(data_size);
        for (i, &(gcol_addr, obj_idx)) in placements.iter().enumerate() {
            let seq_len = crate::format::global_heap::vlen_seq_len(strings[i].len())?;
            raw_data.extend_from_slice(&encode_vlen_reference(
                seq_len,
                gcol_addr,
                obj_idx as u32,
                &self.ctx,
            ));
        }

        // Set up chunked compressed layout
        let datatype = DatatypeMessage::vlen_string_utf8();
        let element_size = datatype.element_size_ctx(&self.ctx) as u64;
        let chunk_dims: Vec<u64> = vec![chunk_size as u64];
        let dims: Vec<u64> = vec![num_strings];
        let max_dims: Vec<u64> = vec![num_strings];
        let chunk_bytes = chunk_size as u64 * element_size;
        let layout_version = self.chunk_layout_version(true, chunk_bytes);
        let chunk_size_len = self.chunk_size_len_for(layout_version, chunk_bytes);

        let earray_params = EarrayParams::default_params();
        let ndblk_addrs = compute_ndblk_addrs(earray_params.sup_blk_min_data_ptrs)?;
        let nsblk_addrs = compute_nsblk_addrs(
            earray_params.idx_blk_elmts,
            earray_params.data_blk_min_elmts,
            earray_params.sup_blk_min_data_ptrs,
            earray_params.max_nelmts_bits,
        )?;

        // Create filtered EA header
        let mut ea_header =
            ExtensibleArrayHeader::new_for_filtered_chunks(&self.ctx, chunk_size_len);
        ea_header.max_nelmts_bits = earray_params.max_nelmts_bits;
        ea_header.idx_blk_elmts = earray_params.idx_blk_elmts;
        ea_header.data_blk_min_elmts = earray_params.data_blk_min_elmts;
        ea_header.sup_blk_min_data_ptrs = earray_params.sup_blk_min_data_ptrs;
        ea_header.max_dblk_page_nelmts_bits = earray_params.max_dblk_page_nelmts_bits;

        let hdr_encoded = ea_header.encode(&self.ctx);
        let ea_header_addr = self
            .allocator
            .allocate(hdr_encoded.len() as u64, FreeSpaceClass::Metadata);

        // Create filtered index block
        let filt_iblk = FilteredIndexBlock::new(
            ea_header_addr,
            earray_params.idx_blk_elmts,
            ndblk_addrs,
            nsblk_addrs,
        );
        let iblk_encoded = filt_iblk.encode(&self.ctx, chunk_size_len);
        let ea_iblk_addr = self
            .allocator
            .allocate(iblk_encoded.len() as u64, FreeSpaceClass::Metadata);

        ea_header.idx_blk_addr = ea_iblk_addr;

        let hdr_encoded = ea_header.encode(&self.ctx);
        self.handle.write_at(ea_header_addr, &hdr_encoded)?;
        self.handle.write_at(ea_iblk_addr, &iblk_encoded)?;

        let dataspace = DataspaceMessage {
            // Chunked storage always requires at least one dimension, so
            // this is never Scalar or Null.
            class: DataspaceClass::Simple,
            dims: dims.to_vec(),
            max_dims: Some(max_dims.to_vec()),
        };

        let ea_iblk = ExtensibleArrayIndexBlock::new(
            ea_header_addr,
            earray_params.idx_blk_elmts,
            ndblk_addrs,
            nsblk_addrs,
        );

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: None,
                dataspace,
                read_format: None,
                obj_header_addr: 0,
                data_addr: UNDEF_ADDR,
                data_size: 0,
                compact: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: Some(pipeline),
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version,
                times: self.created_object_times(),
                fixed_array: None,
                implicit: None,
                single_chunk: None,
                btree_v1: None,
                btree_v2: None,
                chunked: Some(ChunkedDatasetInfo {
                    chunk_dims: chunk_dims.clone(),
                    earray_params,
                    ea_header_addr,
                    ea_iblk_addr,
                    ea_header,
                    ea_iblk,
                    chunks_written: 0,
                    unflushed: true,
                    filt_iblk: Some(filt_iblk),
                    chunk_size_len,
                    ea_cache: EaCache::default(),
                }),
                append: None,
            },
        );

        // Write chunks of vlen references with compression
        let chunk_byte_size = chunk_bytes as usize;
        let num_chunks = raw_data.len().div_ceil(chunk_byte_size);
        for chunk_i in 0..num_chunks {
            let start = chunk_i * chunk_byte_size;
            let end = (start + chunk_byte_size).min(raw_data.len());
            let chunk_data = if end - start < chunk_byte_size {
                // Pad last chunk to full size (vlen datasets carry no user
                // fill value, so this resolves to zero = null vlen reference).
                let mut padded = self.new_chunk_buffer(idx, chunk_byte_size);
                padded[..end - start].copy_from_slice(&raw_data[start..end]);
                padded
            } else {
                raw_data[start..end].to_vec()
            };
            self.write_chunk(idx, chunk_i as u64, &chunk_data)?;
        }

        Ok(idx)
    }

    /// Create an empty chunked vlen string dataset ready for incremental appends.
    ///
    /// The dataset starts with `dims = [0]` and `max_dims = [unlimited]`.
    /// Use `append_vlen_strings` to add data.
    pub fn create_appendable_vlen_string_dataset(
        &self,
        name: &str,
        chunk_size: usize,
        pipeline: Option<FilterPipeline>,
    ) -> IoResult<usize> {
        let datatype = DatatypeMessage::vlen_string_utf8();
        let chunk_dims: Vec<u64> = vec![chunk_size as u64];
        let dims: Vec<u64> = vec![0];
        let max_dims: Vec<u64> = vec![u64::MAX];

        if let Some(ref pl) = pipeline {
            self.create_chunked_dataset_with_pipeline(
                name,
                datatype,
                &dims,
                &max_dims,
                &chunk_dims,
                pl.clone(),
            )
        } else {
            self.create_chunked_dataset(name, datatype, &dims, &max_dims, &chunk_dims)
        }
    }

    /// Append variable-length strings to an existing chunked vlen string dataset.
    ///
    /// Creates a new global heap collection for the strings, builds vlen
    /// references, and appends them as new chunks to the dataset.
    pub fn append_vlen_strings(&self, ds_index: usize, strings: &[&str]) -> IoResult<()> {
        use crate::format::global_heap::encode_vlen_reference;
        use crate::format::messages::datatype::DatatypeMessage;

        if strings.is_empty() {
            return Ok(());
        }

        // Whole-operation guard: buffer take, frame writes, re-buffer and
        // extend below are separate slot acquisitions that a concurrent
        // same-dataset append must not interleave with.
        let cell = self.ds(ds_index);
        let _op = cell.op.lock();

        // The elements about to be written are vlen references; any other
        // element type would be overwritten with them as raw bytes.
        let charset = {
            let ds = self.ds(ds_index);
            let m = ds.lock();
            match m.datatype {
                DatatypeMessage::VarLenString { charset, .. } => charset,
                _ => {
                    return Err(crate::io::IoError::InvalidState(
                        "append_vlen_strings is only for variable-length string datasets".into(),
                    ))
                }
            }
        };
        ensure_vlen_charset(charset, strings)?;

        // Every deterministic rejection must precede the heap write below:
        // a collection written for a batch the append then refuses (a
        // contiguous dataset, or a reopened dataset whose chunk index was
        // not reconstructed) is a 4096-byte orphan nothing references.
        let chunk_dims = self
            .dataset_chunk_dims(ds_index)
            .ok_or_else(|| crate::io::IoError::InvalidState("not a chunked dataset".into()))?
            .to_vec();
        let dims = self.dataset_dims(ds_index).to_vec();

        // Store the batch's strings as heap objects; a batch that fits an
        // earlier collection's free space shares its block.
        let items: Vec<&[u8]> = strings.iter().map(|s| s.as_bytes()).collect();
        let placements = self.insert_vlen_objects(&items)?;

        // Build raw vlen reference bytes
        let ref_size = crate::format::global_heap::vlen_reference_size(&self.ctx);
        let mut raw = Vec::with_capacity(strings.len() * ref_size);
        for (i, &(gcol_addr, obj_idx)) in placements.iter().enumerate() {
            let seq_len = crate::format::global_heap::vlen_seq_len(strings[i].len())?;
            raw.extend_from_slice(&encode_vlen_reference(
                seq_len,
                gcol_addr,
                obj_idx as u32,
                &self.ctx,
            ));
        }

        let n_new_frames = strings.len();
        let current_dim0 = dims[0] as usize;
        let chunk_dim0 = chunk_dims[0] as usize;
        let frame_bytes = ref_size;

        // Merge the buffer with the new frames when it is the dataset's tail;
        // a buffer left mid-extent (the extent moved past it) keeps its
        // recorded place — flush it and start fresh at the current end.
        let taken = { self.ds(ds_index).lock().append.take() };
        let (base_dim0, buffered_frames, mut combined) = match taken {
            Some(b) if b.base + b.frames == current_dim0 as u64 => {
                (b.base as usize, b.frames as usize, b.bytes)
            }
            Some(b) => {
                self.write_append_frames(ds_index, b.base, b.frames, &b.bytes)?;
                (current_dim0, 0, Vec::new())
            }
            None => (current_dim0, 0, Vec::new()),
        };
        combined.extend_from_slice(&raw);

        let total_frames = buffered_frames + n_new_frames;

        // Rows up to the last chunk boundary are written now; the tail that
        // does not complete a chunk goes back in the buffer for the next
        // append (or the flush at close). The boundary can precede
        // `base_dim0` — a reopened file's flushed partial chunk leaves the
        // base mid-chunk — in which case everything is tail.
        let last_boundary = ((base_dim0 + total_frames) / chunk_dim0) * chunk_dim0;
        let write_frames = last_boundary.saturating_sub(base_dim0);
        let tail_frames = total_frames - write_frames;
        if write_frames > 0 {
            self.write_append_frames(
                ds_index,
                base_dim0 as u64,
                write_frames as u64,
                &combined[..write_frames * frame_bytes],
            )?;
        }
        if tail_frames > 0 {
            let ds = self.ds(ds_index);
            let mut m = ds.lock();
            m.append = Some(AppendBuffer {
                base: (base_dim0 + write_frames) as u64,
                frames: tail_frames as u64,
                bytes: combined[write_frames * frame_bytes..].to_vec(),
            });
        }

        // Extend dims
        let logical_dim0 = base_dim0 + total_frames;
        let mut new_dims = dims;
        new_dims[0] = logical_dim0 as u64;
        self.extend_dataset_inner(ds_index, &new_dims)?;

        Ok(())
    }

    /// Replace elements `start .. start + strings.len()` of a 1-D
    /// variable-length string dataset, leaving its extent and every other
    /// element alone.
    ///
    /// The replacements go into the global heap and only the vlen
    /// references of the named elements are rewritten, so the cost is the
    /// new strings plus the chunks those references live in — not the column.
    /// The objects the old references pointed at are freed *before* the
    /// replacement is allocated, so repeated updates reuse space instead of
    /// growing the file — including across close/reopen cycles, where the
    /// in-memory free list starts empty and only this free-first order lets
    /// the session reuse the block it just released. This is what libhdf5
    /// does: `H5T__vlen_disk_write` deletes the reference it read into the
    /// conversion background buffer before storing the new one.
    ///
    /// Elements the append buffer still holds are flushed to their chunks
    /// first, so the whole range is on disk and one write path covers it.
    pub fn write_vlen_strings_slice(
        &self,
        ds_index: usize,
        start: u64,
        strings: &[&str],
    ) -> IoResult<()> {
        use crate::format::global_heap::{encode_vlen_reference, vlen_reference_size};
        use crate::format::messages::datatype::DatatypeMessage;

        // An empty batch is a no-op: nothing to replace, nothing to free.
        if strings.is_empty() {
            return Ok(());
        }

        // Whole-operation guard: the flush, the old-reference reads and the
        // slice write below must not interleave with a concurrent
        // same-dataset operation.
        let cell = self.ds(ds_index);
        let _op = cell.op.lock();

        // Snapshot what the write needs, then drop the guard: `write_slice`
        // below re-locks the same slot.
        let (charset, dims, writable) = {
            let ds = self.ds(ds_index);
            let m = ds.lock();
            let charset = match m.datatype {
                DatatypeMessage::VarLenString { charset, .. } => charset,
                _ => {
                    return Err(crate::io::IoError::InvalidState(
                        "write_vlen_strings_slice is only for variable-length string datasets"
                            .into(),
                    ))
                }
            };
            let writable = if m.is_chunked() {
                Ok(())
            } else {
                match m.contiguous_target() {
                    Some(ContiguousTarget::Virtual) => Err(virtual_write_refused()),
                    Some(_) => Ok(()),
                    None => Err(crate::io::IoError::InvalidState(
                        "dataset has no data allocated".into(),
                    )),
                }
            };
            (charset, m.dataspace.dims.clone(), writable)
        };

        // `write_slice_inner` rejects a dataset with neither chunk machinery
        // nor allocated data (a reopened dataset whose index was not
        // reconstructed), and refuses a virtual one outright — those
        // rejections must come before the heap write below, or every failed
        // call orphans a 4096-byte collection.
        writable?;

        if dims.len() != 1 {
            return Err(crate::io::IoError::InvalidState(format!(
                "write_vlen_strings_slice is only for 1-dimension datasets, this one has {}",
                dims.len()
            )));
        }
        let end = start + strings.len() as u64;
        if end > dims[0] {
            return Err(crate::io::IoError::InvalidState(format!(
                "elements {start}..{end} are outside the dataset's {} elements",
                dims[0]
            )));
        }
        ensure_vlen_charset(charset, strings)?;

        let ref_size = vlen_reference_size(&self.ctx);

        // Elements the append buffer holds are not in the chunks yet: hand
        // them to the chunks first so the whole range is on disk and the one
        // write path below covers it.
        self.flush_append_buffer_if_intersecting(ds_index, start, end)?;

        // The on-disk references about to be overwritten, read before anything
        // moves. libhdf5 reads the same bytes into the conversion background
        // buffer (`H5D__scatgath_write` gathers the file's current elements
        // when `need_bkg` is set) and hands them to `H5T__vlen_disk_write`,
        // which deletes them before storing the new reference.
        let superseded = self.current_element_bytes(ds_index, start, end - start, ref_size)?;

        // Free the superseded objects *before* allocating the replacement,
        // the order `H5T__vlen_disk_write` uses. The freed block satisfies
        // the allocation below within this same session, so a reopen-and-
        // replace loop keeps the file flat — no persisted free-space
        // information exists to carry it across sessions (issue #10). The
        // cost, shared with libhdf5: a failure between here and the ref
        // write below leaves the dataset's old references dangling.
        self.release_vlen_references(&superseded)?;

        // The insert comes after the release above so the space the release
        // recovered — a freed block, or in-collection bytes the release just
        // listed in `cwfs` — can satisfy this batch.
        let items: Vec<&[u8]> = strings.iter().map(|s| s.as_bytes()).collect();
        let placements = self.insert_vlen_objects(&items)?;

        let mut refs = Vec::with_capacity(strings.len() * ref_size);
        for (i, &(gcol_addr, obj_idx)) in placements.iter().enumerate() {
            refs.extend_from_slice(&encode_vlen_reference(
                crate::format::global_heap::vlen_seq_len(strings[i].len())?,
                gcol_addr,
                obj_idx as u32,
                &self.ctx,
            ));
        }

        self.write_slice_inner(ds_index, &[start], &[strings.len() as u64], &refs)?;

        Ok(())
    }

    /// The bytes elements `start .. start + count` of a 1-D dataset currently
    /// hold, whichever layout stores them.
    ///
    /// Elements no write has reached yet read as zeros — for a vlen dataset
    /// that is the nil reference, which names no heap object.
    fn current_element_bytes(
        &self,
        ds_index: usize,
        start: u64,
        count: u64,
        element_size: usize,
    ) -> IoResult<Vec<u8>> {
        let mut out = vec![0u8; count as usize * element_size];
        if count == 0 {
            return Ok(out);
        }

        {
            let ds = self.ds(ds_index);
            let m = ds.lock();
            if !m.is_chunked() {
                self.read_contiguous_bytes(&m, start * element_size as u64, &mut out)?;
                return Ok(out);
            }
        }

        let geo = self.chunk_geometry(ds_index)?;
        let per_chunk = geo.chunk_dims[0];
        // Only a corrupt or crafted file declares a zero-length chunk
        // dimension; the divisions below must reject it the way
        // `write_slice` does, not panic.
        if per_chunk == 0 {
            return Err(crate::io::IoError::InvalidState(
                "chunk shape has a zero-length dimension".into(),
            ));
        }
        let end = start + count;
        for c in (start / per_chunk)..=((end - 1) / per_chunk) {
            let origin = c * per_chunk;
            let lo = start.max(origin);
            let hi = end.min(origin + per_chunk);
            // A chunk with no block yet leaves this span as the zeros above.
            let Some(chunk) = self.read_chunk_at_coords(ds_index, &[c])? else {
                continue;
            };
            let src = ((lo - origin) as usize) * element_size;
            let dst = ((lo - start) as usize) * element_size;
            let len = ((hi - lo) as usize) * element_size;
            if src + len > chunk.len() {
                return Err(crate::io::IoError::InvalidState(format!(
                    "chunk {c} is {} bytes, too short for elements {lo}..{hi}",
                    chunk.len()
                )));
            }
            out[dst..dst + len].copy_from_slice(&chunk[src..src + len]);
        }
        Ok(out)
    }

    /// Free the global heap objects `refs` names, so replacing a vlen element
    /// does not strand what it used to point at.
    ///
    /// Callers pass refs only for *top-level* vlen datatypes (the
    /// `collect_refs` / `is_vlen` decisions at the prune, delete and
    /// attribute-release sites all match `VarLenString`/`VarLenSequence`).
    /// A compound datatype with vlen members — writable only by a foreign
    /// library, never by this crate — keeps its members' heap objects when
    /// its storage is pruned, deleted or replaced.
    ///
    /// This is libhdf5's `H5HG_remove` reached through `H5T__vlen_disk_delete`:
    /// the object leaves its collection, the collection is rewritten at its
    /// existing size with the recovered bytes given to the free-space marker,
    /// and a collection that ends up empty returns its block to the allocator.
    /// A rewritten collection's recovered space is listed in `cwfs` for
    /// [`insert_vlen_objects`](Self::insert_vlen_objects) to pack into; a
    /// freed block leaves the list.
    /// A nil reference (address 0 or `UNDEF_ADDR`) names no object. The
    /// address decides, not the sequence length: this crate's writers store
    /// even the empty string as a real heap object, so a zero-length reference
    /// with a defined address still holds one that must be released. libhdf5
    /// diverges here against itself — `H5T__vlen_disk_delete` returns before
    /// `H5HG_remove` when the sequence length is zero, yet its write path
    /// (`H5VL__native_blob_put`) inserts a heap object even for an empty
    /// sequence, stranding it forever. The address rule frees those objects.
    ///
    /// Heap objects carry no reference count on this path, matching libhdf5:
    /// its vlen code never calls `H5HG_link` (only the virtual-dataset layer
    /// does). Releasing the same reference twice is absorbed by the
    /// missing-index check below, but a crafted file in which two elements
    /// share one heap object would lose it for the survivor when either is
    /// replaced — the same exposure the file has under libhdf5. This crate's
    /// writers never share: each element write inserts its own object.
    ///
    /// Under SWMR nothing is freed and no collection is rewritten: a reader may
    /// be following those references, the same reason `place_chunk` keeps a
    /// relocated chunk's old block.
    fn release_vlen_references(&self, refs: &[u8]) -> IoResult<()> {
        use crate::format::global_heap::{decode_vlen_reference, vlen_reference_size};

        let ref_size = vlen_reference_size(&self.ctx);
        if ref_size == 0 || refs.len() < ref_size {
            return Ok(());
        }

        // Group by collection so one holding several replaced objects is read,
        // rewritten and judged empty exactly once.
        let mut per_collection: std::collections::BTreeMap<u64, Vec<u16>> = Default::default();
        for r in refs.chunks_exact(ref_size) {
            let (_seq_len, addr, obj_idx) = decode_vlen_reference(r, &self.ctx)?;
            if addr == 0 || addr == UNDEF_ADDR {
                continue;
            }
            let Ok(idx) = u16::try_from(obj_idx) else {
                return Err(crate::io::IoError::InvalidState(format!(
                    "global heap object index {obj_idx} does not fit the 16-bit on-disk field"
                )));
            };
            per_collection.entry(addr).or_default().push(idx);
        }
        self.remove_heap_objects(per_collection)
    }

    /// Remove global heap objects — `H5HG_remove` — given the object indices
    /// grouped by the collection they live in.
    ///
    /// The single owner of heap-object removal: the vlen release path above
    /// reaches it with the objects a replaced element used to name, and
    /// [`release_dataset_storage`](Self::release_dataset_storage) with the
    /// one mapping-list object a deleted virtual dataset owned, which is what
    /// `H5D__virtual_delete` frees the same way.
    fn remove_heap_objects(
        &self,
        per_collection: std::collections::BTreeMap<u64, Vec<u16>>,
    ) -> IoResult<()> {
        use crate::format::global_heap::GlobalHeapCollection;

        if self.swmr_active {
            return Ok(());
        }

        // An object on its way out can hold no stamp: a reference this
        // session wrote into it would otherwise be stamped into whatever a
        // later insert puts at the same index. Pruned here, by the one owner
        // of removal, so no release path — attribute replacement, element
        // rewrite, dataset deletion — can leave one behind.
        self.pending_heap_references.lock().retain(|p| {
            !per_collection
                .get(&p.collection)
                .is_some_and(|indices| indices.contains(&p.index))
        });

        // The `cwfs` lock is held across the sweep: it serializes these
        // collection-block rewrites (and frees) against
        // `insert_vlen_objects`, which may be packing new objects into the
        // same blocks.
        let objhdr = GlobalHeapCollection::object_disk_size(&self.ctx, 0);
        let mut cwfs = self.cwfs.lock();
        for (addr, indices) in per_collection {
            // A collection is at least 4096 bytes (H5HG_MINALLOC) and most are
            // exactly that, so one read usually covers the whole image; only
            // an oversized collection needs a second read at its declared size.
            let mut image = self.handle.read_at_most(addr, 4096)?;
            let declared = GlobalHeapCollection::decode_size(&image, &self.ctx)?;
            if declared > image.len() {
                image = self.handle.read_at(addr, declared)?;
            }
            let (mut gcol, _) = GlobalHeapCollection::decode(&image[..declared], &self.ctx)?;
            let mut removed_any = false;
            for idx in indices {
                removed_any |= gcol.remove_object(idx);
            }
            // Every index already gone (a stale or duplicate reference):
            // leave the image alone. Rewriting is not just wasted I/O — a
            // 100%-full collection written by libhdf5 has no free-space
            // marker, so re-encoding it at its declared size cannot fit one
            // and the whole element update would fail.
            if !removed_any {
                continue;
            }
            if gcol.is_empty() {
                self.allocator
                    .free(addr, declared as u64, FreeSpaceClass::RawData);
                // The block is gone; a lingering entry would let an insert
                // pack into space the allocator can hand to anything.
                cwfs.retain(|e| e.addr != addr);
            } else {
                let rewritten = gcol.encode_at_size(&self.ctx, declared)?;
                self.handle.write_at(addr, &rewritten)?;
                // The recovered bytes are packable now — list them, the way
                // libhdf5's `H5HG_remove` adds the heap to `cwfs`.
                if let Some(free) = gcol.free_space_at(&self.ctx, declared) {
                    if free >= 2 * objhdr {
                        cwfs_note(&mut cwfs, addr, declared, free);
                    }
                }
            }
        }
        Ok(())
    }

    /// Add an attribute to a dataset.
    ///
    /// The attribute will be written as a message in the dataset's object
    /// header when the file is finalized.
    pub fn add_dataset_attribute(&self, ds_index: usize, attr: AttributeMessage) -> IoResult<()> {
        self.set_attribute(AttrTarget::Dataset(ds_index), attr)
    }

    /// Build a variable-length UTF-8 string attribute message.
    ///
    /// The string is stored as one object in a global heap collection and the
    /// returned [`AttributeMessage`] carries the vlen reference as its data,
    /// with a vlen-string datatype and scalar dataspace. h5py reads the value
    /// back as a Python `str` (not `bytes`).
    ///
    /// This is the single owner of vlen-string-attribute construction: every
    /// public string-attribute setter (dataset, group, root, and the SWMR
    /// equivalents) routes through it, so a `VarLenUnicode` /
    /// `set_attr_string` value is always stored as a true variable-length
    /// string rather than the fixed-length string it used to be.
    ///
    /// The string's heap object is placed by
    /// [`insert_vlen_objects`](Self::insert_vlen_objects), so consecutive
    /// attributes pack into a shared collection instead of each paying the
    /// 4096-byte `H5HG_MINALLOC` minimum for a block that holds one string.
    fn vlen_string_attribute(&self, name: &str, value: &str) -> IoResult<AttributeMessage> {
        use crate::format::global_heap::encode_vlen_reference;
        use crate::format::messages::dataspace::DataspaceMessage;
        use crate::format::messages::datatype::DatatypeMessage;

        let (gcol_addr, obj_idx) = self.insert_vlen_objects(&[value.as_bytes()])?[0];
        let seq_len = crate::format::global_heap::vlen_seq_len(value.len())?;
        let data = encode_vlen_reference(seq_len, gcol_addr, obj_idx as u32, &self.ctx);
        Ok(AttributeMessage {
            name: name.to_string(),
            datatype: DatatypeMessage::vlen_string_utf8(),
            dataspace: DataspaceMessage::scalar(),
            data,
        })
    }

    /// Build a variable-length UTF-8 string **array** attribute message.
    ///
    /// The N-dimensional counterpart of
    /// [`vlen_string_attribute`](Self::vlen_string_attribute): every element
    /// string is stored as one object in a single global heap collection, and
    /// the attribute data is the row-major concatenation of one vlen reference
    /// per element. The datatype is the same vlen-string datatype; the dataspace
    /// is the simple dataspace described by `shape` (an empty `shape` is a
    /// scalar). h5py reads the value back as a numpy array of Python `str` with
    /// that shape.
    ///
    /// The caller owns the invariant that `values.len()` equals the product of
    /// `shape` (the public setters validate it before calling). The element
    /// objects are placed by
    /// [`insert_vlen_objects`](Self::insert_vlen_objects) — a zero-element
    /// array allocates nothing, and each reference carries its element's
    /// own collection address.
    fn vlen_string_array_attribute(
        &self,
        name: &str,
        values: &[&str],
        shape: &[u64],
    ) -> IoResult<AttributeMessage> {
        use crate::format::global_heap::encode_vlen_reference;
        use crate::format::messages::dataspace::DataspaceMessage;
        use crate::format::messages::datatype::DatatypeMessage;

        debug_assert_eq!(
            values.len() as u64,
            shape.iter().product::<u64>(),
            "vlen_string_array_attribute values.len() must equal product(shape)"
        );

        let items: Vec<&[u8]> = values.iter().map(|v| v.as_bytes()).collect();
        let placements = self.insert_vlen_objects(&items)?;

        let mut data = Vec::with_capacity(values.len() * 16);
        for (i, &(gcol_addr, obj_idx)) in placements.iter().enumerate() {
            data.extend_from_slice(&encode_vlen_reference(
                crate::format::global_heap::vlen_seq_len(values[i].len())?,
                gcol_addr,
                obj_idx as u32,
                &self.ctx,
            ));
        }
        Ok(AttributeMessage {
            name: name.to_string(),
            datatype: DatatypeMessage::vlen_string_utf8(),
            dataspace: DataspaceMessage::simple(shape),
            data,
        })
    }

    /// Set a user-defined fill value for a dataset.
    ///
    /// `bytes` must be exactly one element wide (matching the dataset's
    /// datatype). The value is emitted as a `fill_defined = 2` fill-value
    /// message in the dataset object header when the file is finalized.
    ///
    /// IMPORTANT: for a *contiguous* dataset this also immediately writes
    /// the tiled fill value across the whole data block, so it must be
    /// called BEFORE any `write_dataset_raw` / `write_slice` — otherwise the
    /// fill write clobbers data already written. (The high-level builder
    /// always calls this right after creating the dataset.)
    pub fn set_dataset_fill_value(&self, ds_index: usize, bytes: Vec<u8>) -> IoResult<()> {
        let count = self.dataset_count();
        if ds_index >= count {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset index {} out of range",
                ds_index
            )));
        }
        let ds_ref = self.ds(ds_index);
        let mut ds = ds_ref.lock();
        let es = ds.datatype.element_size() as usize;
        if bytes.len() != es {
            return Err(crate::io::IoError::InvalidState(format!(
                "fill value is {} bytes but dataset element size is {}",
                bytes.len(),
                es
            )));
        }
        // For a dataset with no per-chunk fill path the fill-value message
        // only declares fill-on-allocation — tile the fill value across the
        // storage itself now, so unwritten elements read back as the fill
        // value. Which storage that is depends on the layout: a compact
        // dataset's is the image inside its layout message, a contiguous
        // one's is its data block. (The high-level builder calls this
        // immediately after create, before any data is written; a subsequent
        // write_raw/write_slice overwrites its region.)
        // An implicitly indexed dataset is filled here too, and for the same
        // reason: that index has no per-chunk fill path because it has no
        // per-chunk anything — its whole chunk grid is one run of space,
        // allocated and filled at create like a contiguous block. So the test
        // is not "is it chunked" but "does something else fill its chunks".
        let fills_per_chunk = ds
            .chunk_index_kind()
            .is_some_and(|k| k != ChunkIndexKind::Implicit);
        // `H5D_FILL_TIME_NEVER` means exactly this: the library never writes
        // the fill value into allocated storage. Call `set_dataset_fill_time`
        // before this method to have it observed here — the storage this
        // would otherwise tile keeps whatever zero bytes its allocation
        // already gave it.
        if !fills_per_chunk && ds.fill_time != FILL_TIME_NEVER {
            if let Some(len) = ds.compact.as_ref().map(Vec::len) {
                ds.compact = Some(crate::format::messages::fill_value::tiled_fill(
                    len,
                    Some(&bytes),
                ));
            } else {
                // An implicit index's chunk grid is filled as one run, the
                // same way a contiguous block is, and storage this file did
                // not allocate is not filled at all; `allocated_storage_run`
                // is where both of those are decided.
                let run = ds.allocated_storage_run();
                if let Some((target, data_size)) = run.filter(|&(_, size)| size > 0) {
                    let filled = crate::format::messages::fill_value::tiled_fill(
                        data_size as usize,
                        Some(&bytes),
                    );
                    self.write_contiguous_bytes(ds_index, &target, 0, &filled)?;
                }
            }
        }

        ds.fill_value = Some(bytes);
        ds.header_dirty = true;
        Ok(())
    }

    /// Set when the fill value is written into allocated storage —
    /// `H5Pset_fill_time`. `time` is one of [`FILL_TIME_ALLOC`],
    /// [`FILL_TIME_NEVER`], [`FILL_TIME_IFSET`]; anything else is rejected
    /// the way `H5Pset_fill_time` rejects an out-of-range `H5D_fill_time_t`.
    ///
    /// Call this before [`set_dataset_fill_value`](Self::set_dataset_fill_value)
    /// so that a `FILL_TIME_NEVER` policy is in place before that call
    /// decides whether to eager-tile the value into storage. (The
    /// high-level builder always calls it first.)
    pub fn set_dataset_fill_time(&self, ds_index: usize, time: u8) -> IoResult<()> {
        if !matches!(time, FILL_TIME_ALLOC | FILL_TIME_NEVER | FILL_TIME_IFSET) {
            return Err(crate::io::IoError::InvalidState(format!(
                "invalid fill time {time}; must be {FILL_TIME_ALLOC} (alloc), \
                 {FILL_TIME_NEVER} (never) or {FILL_TIME_IFSET} (if-set)"
            )));
        }
        let count = self.dataset_count();
        if ds_index >= count {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset index {} out of range",
                ds_index
            )));
        }
        let ds_ref = self.ds(ds_index);
        let mut ds = ds_ref.lock();
        ds.fill_time = time;
        ds.header_dirty = true;
        Ok(())
    }

    /// Allocate a `chunk_bytes`-sized buffer pre-filled with dataset
    /// `ds_index`'s fill value (tiled one element wide), or zeros when no
    /// user-defined fill value exists.
    ///
    /// Every partial chunk the writer emits must be built on top of a
    /// buffer from this method, so that the unwritten element region of an
    /// allocated chunk reads back as the fill value rather than zero.
    ///
    /// Unconditional: a shrink's straddler refill
    /// (`refill_chunk_beyond_extent`) calls this to repair data about to
    /// become reachable again, which libhdf5's `H5D__chunk_prune_fill` does
    /// regardless of the fill-time policy. [`new_write_chunk_buffer`](Self::new_write_chunk_buffer)
    /// is the gated counterpart for a chunk touched for the first time
    /// during a write, where the policy does apply.
    pub(crate) fn new_chunk_buffer(&self, ds_index: usize, chunk_bytes: usize) -> Vec<u8> {
        let ds = self.ds(ds_index);
        let m = ds.lock();
        let fv = m.fill_value.as_deref();
        crate::format::messages::fill_value::tiled_fill(chunk_bytes, fv)
    }

    /// The buffer a chunk gets the first time a write touches it — this
    /// dataset's allocation-time fill gate. `H5D__chunk_lock`'s cache-miss
    /// path (H5Dchunk.c:4894) fills such a buffer only for `ALLOC`, or for
    /// `IFSET` with a fill value defined; `NEVER` leaves it as the zeros a
    /// fresh buffer already has. Everything else about the buffer is
    /// [`new_chunk_buffer`](Self::new_chunk_buffer)'s.
    fn new_write_chunk_buffer(&self, ds_index: usize, chunk_bytes: usize) -> Vec<u8> {
        let never = {
            let ds = self.ds(ds_index);
            let m = ds.lock();
            m.fill_time == FILL_TIME_NEVER
        };
        if never {
            vec![0u8; chunk_bytes]
        } else {
            self.new_chunk_buffer(ds_index, chunk_bytes)
        }
    }

    /// Write `n_frames` whole frames whose first row is `base_frame`, for
    /// whichever chunk index the dataset uses and whatever its chunk shape.
    ///
    /// The single owner of an append's chunk writes. The frames are one
    /// hyperslab — rows `base_frame .. base_frame + n_frames` over the full
    /// row shape — so the write goes through
    /// [`write_slice_chunked`](Self::write_slice_chunked), the same engine
    /// `write_slice` uses: a chunk the span covers completely is written
    /// straight through, a partial one is read-modify-write on top of what
    /// is stored (or the fill value), and a chunk row narrower or wider
    /// than the frame row is scattered at the chunk stride. The previous
    /// owner required the extensible-array index and packed rows at the
    /// frame stride, so appends to a fixed-array or v2 B-tree dataset
    /// failed at close and lost the buffered rows.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(crate) fn write_append_frames(
        &self,
        ds_index: usize,
        base_frame: u64,
        n_frames: u64,
        frames: &[u8],
    ) -> IoResult<()> {
        if n_frames == 0 {
            return Ok(());
        }
        let geo = self.chunk_geometry(ds_index)?;
        let mut starts = vec![0u64; geo.dims.len()];
        starts[0] = base_frame;
        let mut counts = geo.dims.clone();
        counts[0] = n_frames;
        let expected = counts.iter().product::<u64>() * geo.element_size;
        if frames.len() as u64 != expected {
            return Err(crate::io::IoError::InvalidState(format!(
                "{n_frames} frames at rows {base_frame}.. need {expected} bytes, got {}",
                frames.len()
            )));
        }
        self.write_slice_chunked(ds_index, &starts, &counts, frames)
    }

    /// Write the dataset's append buffer (if any) into its chunks and clear
    /// it. The single owner of the buffer-to-chunks transition: the flush at
    /// close, an append meeting a non-contiguous buffer, and any operation
    /// about to write rows the buffer holds all come through here.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively —
    /// the take and the frame writes are separate acquisitions.
    pub(crate) fn flush_append_buffer(&self, ds_index: usize) -> IoResult<()> {
        let taken = { self.ds(ds_index).lock().append.take() };
        match taken {
            Some(b) => self.write_append_frames(ds_index, b.base, b.frames, &b.bytes),
            None => Ok(()),
        }
    }

    /// Flush the append buffer when rows `start_row .. end_row` intersect
    /// the buffered range — those rows' current content is the buffer, and
    /// writing them on disk while the buffer still holds them would be
    /// undone by the flush at close.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(crate) fn flush_append_buffer_if_intersecting(
        &self,
        ds_index: usize,
        start_row: u64,
        end_row: u64,
    ) -> IoResult<()> {
        let intersects = {
            let ds = self.ds(ds_index);
            let m = ds.lock();
            m.append
                .as_ref()
                .is_some_and(|b| start_row < b.base + b.frames && end_row > b.base)
        };
        if intersects {
            self.flush_append_buffer(ds_index)
        } else {
            Ok(())
        }
    }

    /// Read an already-written chunk's *decompressed* bytes when the chunk
    /// is allocated and resolvable from the in-memory extensible-array
    /// index. Handles chunks in the index block, data blocks and their
    /// pages, filtered and unfiltered.
    ///
    /// Returns `Ok(None)` only when the chunk has never been written
    /// (address `UNDEF`) or the index genuinely does not reach it, which for
    /// a read-modify-write means the chunk's content is the fill value.
    pub(crate) fn read_chunk_if_present(
        &self,
        ds_index: usize,
        chunk_idx: u64,
    ) -> IoResult<Option<Vec<u8>>> {
        // Hold the slot guard throughout: `chunked` borrows it, while the
        // `self.handle`/`self.ctx` reads below touch disjoint fields.
        let ds = self.ds(ds_index);
        let mut m = ds.lock();
        let element_size = m.datatype.element_size() as u64;
        let pipeline = m.filter_pipeline.clone();
        let Some(chunked) = m.chunked.as_mut() else {
            return Ok(None);
        };
        let k = EaCodec::new(chunked, element_size)?;
        // The mask is the chunk's filter mask (0 for unfiltered), so a chunk
        // written via a direct chunk write with a skipped filter is reversed
        // correctly during read-modify-write.
        let (addr, nbytes, mask) = match self.ea_slot(chunked, &k, chunk_idx, false)? {
            EaSlot::Index(elem) => {
                if k.filtered {
                    let e = &chunked.filt_iblk.as_ref().unwrap().elements[elem];
                    (e.addr, e.nbytes, e.filter_mask)
                } else {
                    (chunked.ea_iblk.elements[elem], k.chunk_bytes, 0)
                }
            }
            EaSlot::Block {
                addr,
                block,
                nelmts,
                offset,
            } => {
                let e = self.read_ea_entries(chunked, &k, addr, block, nelmts)?[offset];
                (e.addr, e.nbytes, e.filter_mask)
            }
            EaSlot::Absent { .. } => return Ok(None),
        };
        self.read_chunk_block(pipeline.as_ref(), addr, nbytes, mask, k.chunk_bytes)
    }

    /// Read one stored chunk block and undo its filters.
    ///
    /// `nbytes` is the *stored* length and `mask` the chunk's filter mask, so
    /// a chunk written by a direct chunk write with a skipped filter is
    /// reversed correctly. `Ok(None)` means the chunk has no block yet — the
    /// single place that judgement is made, shared by every chunk index.
    /// `image_bytes`, the chunk's shape, is what the filters must decode to.
    fn read_chunk_block(
        &self,
        pipeline: Option<&FilterPipeline>,
        addr: u64,
        nbytes: u64,
        mask: u32,
        image_bytes: u64,
    ) -> IoResult<Option<Vec<u8>>> {
        if addr == UNDEF_ADDR || nbytes == 0 {
            return Ok(None);
        }
        let raw = self.handle.read_at(addr, nbytes as usize)?;
        match pipeline {
            Some(pl) => {
                let image = usize::try_from(image_bytes).map_err(|_| {
                    crate::format::FormatError::InvalidData(
                        "chunk image size is not addressable".into(),
                    )
                })?;
                let mut out = vec![0u8; image];
                filter::reverse_filters_masked_into(pl, &raw, mask, &mut out)?;
                Ok(Some(out))
            }
            None => Ok(Some(raw)),
        }
    }

    /// Read the *decompressed* bytes of the chunk at `chunk_coords`, whichever
    /// chunk index the dataset uses, or `Ok(None)` when that chunk has never
    /// been written.
    ///
    /// This is the read half of a partial-chunk read-modify-write: a hyperslab
    /// write that covers only part of a chunk must start from what is already
    /// there. Keeping one entry point for all three index types is what lets
    /// [`write_slice`](Self::write_slice) stay index-agnostic.
    pub(crate) fn read_chunk_at_coords(
        &self,
        ds_index: usize,
        chunk_coords: &[u64],
    ) -> IoResult<Option<Vec<u8>>> {
        let geo = self.chunk_geometry(ds_index)?;
        // Only the linearly-addressed indexes compute a slot; a v2 B-tree is
        // keyed by the coordinates themselves (and may hold unlimited inner
        // dimensions, which have no linear slot).
        match geo.kind {
            ChunkIndexKind::ExtensibleArray => {
                let linear = geo.linear_index(chunk_coords)?;
                self.read_chunk_if_present(ds_index, linear)
            }
            ChunkIndexKind::FixedArray => {
                let linear = geo.linear_index(chunk_coords)?;
                let ds = self.ds(ds_index);
                let m = ds.lock();
                let pipeline = m.filter_pipeline.clone();
                let fa = m.fixed_array.as_ref().unwrap();
                let lidx = linear as usize;
                let (addr, nbytes, mask) = if pipeline.is_some() {
                    match fa.fa_dblk.filtered_elements.get(lidx) {
                        Some(e) => (e.address, e.chunk_size, e.filter_mask),
                        None => return Ok(None),
                    }
                } else {
                    match fa.fa_dblk.elements.get(lidx) {
                        Some(&a) => (a, geo.chunk_bytes(), 0),
                        None => return Ok(None),
                    }
                };
                drop(m);
                self.read_chunk_block(pipeline.as_ref(), addr, nbytes, mask, geo.chunk_bytes())
            }
            ChunkIndexKind::BtreeV2 => {
                let ds = self.ds(ds_index);
                let m = ds.lock();
                let pipeline = m.filter_pipeline.clone();
                let bt2 = m.btree_v2.as_ref().unwrap();
                // A filtered index records the stored size and mask per chunk;
                // an unfiltered one stores whole chunks, so their size is the
                // chunk shape and no filter ran.
                let found = if bt2.index.filtered {
                    bt2.index
                        .lookup_filtered(chunk_coords)
                        .map(|r| (r.chunk_address, r.chunk_size, r.filter_mask))
                } else {
                    bt2.index
                        .lookup(chunk_coords)
                        .map(|r| (r.chunk_address, geo.chunk_bytes(), 0))
                };
                drop(m);
                match found {
                    Some((addr, nbytes, mask)) => self.read_chunk_block(
                        pipeline.as_ref(),
                        addr,
                        nbytes,
                        mask,
                        geo.chunk_bytes(),
                    ),
                    None => Ok(None),
                }
            }
            // Every chunk of an implicitly indexed dataset exists from the
            // moment the dataset does, so there is no "never written" answer
            // to give: an untouched chunk reads back as the fill value the
            // create wrote there.
            ChunkIndexKind::Implicit => {
                let (grid, offset) = self.implicit_chunk_slot(ds_index, &geo, chunk_coords)?;
                self.read_chunk_block(None, grid + offset, geo.chunk_bytes(), 0, geo.chunk_bytes())
            }
            // A single-chunk dataset's one chunk is never written until its
            // first write (unless the dataset was early-allocated and
            // unfiltered, in which case create already gave it an address) —
            // unlike Implicit, `UNDEF_ADDR` here is a real "never written".
            ChunkIndexKind::SingleChunk => {
                let ds = self.ds(ds_index);
                let m = ds.lock();
                let pipeline = m.filter_pipeline.clone();
                let sc = m.single_chunk.as_ref().unwrap();
                if sc.data_addr == UNDEF_ADDR {
                    return Ok(None);
                }
                let (addr, nbytes, mask) = if pipeline.is_some() {
                    (sc.data_addr, sc.nbytes, sc.filter_mask)
                } else {
                    (sc.data_addr, geo.chunk_bytes(), 0)
                };
                drop(m);
                self.read_chunk_block(pipeline.as_ref(), addr, nbytes, mask, geo.chunk_bytes())
            }
            ChunkIndexKind::BtreeV1 => {
                let ds = self.ds(ds_index);
                let m = ds.lock();
                let pipeline = m.filter_pipeline.clone();
                let bt1 = m.btree_v1.as_ref().unwrap();
                let found = bt1
                    .position(chunk_coords)
                    .ok()
                    .map(|i| &bt1.records[i])
                    .map(|r| (r.address, r.nbytes as u64, r.filter_mask));
                drop(m);
                match found {
                    Some((addr, nbytes, mask)) => self.read_chunk_block(
                        pipeline.as_ref(),
                        addr,
                        nbytes,
                        mask,
                        geo.chunk_bytes(),
                    ),
                    None => Ok(None),
                }
            }
        }
    }

    /// The slot one chunk of an implicitly indexed dataset occupies: the
    /// address its whole chunk grid starts at, and the chunk's offset within
    /// that grid. `data_addr + linear_index * chunk_bytes` is the whole of
    /// that index (`H5D__none_idx_get_addr`, H5Dnone.c).
    ///
    /// The one place a chunk of such a dataset is placed — read and write both
    /// come through here, so the bounds check below covers both. The grid it
    /// names is [`DatasetInfo::implicit_grid`], which is why the write side
    /// can hand [`ContiguousTarget::Local`] to
    /// [`write_contiguous_bytes`](Self::write_contiguous_bytes) without asking
    /// anything: the external and virtual destinations that owner also knows
    /// about are unreachable from a chunked dataset.
    fn implicit_chunk_slot(
        &self,
        ds_index: usize,
        geo: &ChunkGeometry,
        chunk_coords: &[u64],
    ) -> IoResult<(u64, u64)> {
        let linear = geo.linear_index(chunk_coords)?;
        let ds = self.ds(ds_index);
        let m = ds.lock();
        let (grid, grid_size) = m.implicit_grid().ok_or_else(|| {
            crate::io::IoError::InvalidState("no implicitly indexed chunk grid".into())
        })?;
        let offset = linear.checked_mul(geo.chunk_bytes()).ok_or_else(|| {
            crate::io::IoError::InvalidState("implicit chunk offset overflows u64".into())
        })?;
        if offset + geo.chunk_bytes() > grid_size {
            return Err(crate::io::IoError::InvalidState(format!(
                "chunk {chunk_coords:?} lies outside the {grid_size} bytes of chunk space \
                 this implicitly indexed dataset was created with"
            )));
        }
        Ok((grid, offset))
    }

    /// Write one whole chunk addressed by its grid coordinates, whichever
    /// chunk index the dataset uses. `data` is the chunk's unfiltered bytes;
    /// the dataset's filter pipeline (if any) runs here.
    ///
    /// The write half of the pair with
    /// [`read_chunk_at_coords`](Self::read_chunk_at_coords). Unlike the
    /// dataset-level `write_chunk_at`, this never grows the dataspace — a
    /// hyperslab write is bounded by the current extent by definition.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(crate) fn write_chunk_at_coords(
        &self,
        ds_index: usize,
        chunk_coords: &[u64],
        data: &[u8],
    ) -> IoResult<()> {
        let geo = self.chunk_geometry(ds_index)?;
        match geo.kind {
            ChunkIndexKind::ExtensibleArray => {
                let linear = geo.linear_index(chunk_coords)?;
                self.write_chunk_inner(ds_index, linear, data)
            }
            ChunkIndexKind::FixedArray => {
                self.write_chunk_fixed_array_inner(ds_index, chunk_coords, data)
            }
            ChunkIndexKind::BtreeV2 => {
                self.write_chunk_btree_v2_inner(ds_index, chunk_coords, data)
            }
            ChunkIndexKind::Implicit => {
                self.write_chunk_implicit_inner(ds_index, chunk_coords, data)
            }
            ChunkIndexKind::SingleChunk => {
                self.write_chunk_single_chunk_inner(ds_index, chunk_coords, data)
            }
            ChunkIndexKind::BtreeV1 => {
                self.write_chunk_btree_v1_inner(ds_index, chunk_coords, data)
            }
        }
    }

    /// Write one whole chunk to a dataset indexed by a version-1 B-tree.
    ///
    /// `chunk_coords` is the chunk's grid position. `data` is the chunk's
    /// unfiltered bytes; the dataset's filter pipeline runs here if it has
    /// one, and the key records the stored size and mask the way libhdf5's
    /// does (`H5D__btree_new_node`).
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(crate) fn write_chunk_btree_v1_inner(
        &self,
        ds_index: usize,
        chunk_coords: &[u64],
        data: &[u8],
    ) -> IoResult<()> {
        // Read what the write needs under a brief guard, then filter OUTSIDE
        // the lock, as every other index's write path does.
        let ds = self.ds(ds_index);
        let (chunk_bytes, pipeline) = {
            let m = ds.lock();
            let element_size = m.datatype.element_size() as u64;
            let bt1 = m.btree_v1.as_ref().ok_or_else(|| {
                crate::io::IoError::InvalidState("not a version-1 B-tree dataset".into())
            })?;
            (
                bt1.chunk_dims.iter().product::<u64>() * element_size,
                m.filter_pipeline.clone(),
            )
        };
        if data.len() as u64 != chunk_bytes {
            return Err(crate::io::IoError::InvalidState(format!(
                "chunk data size mismatch: expected {} bytes, got {}",
                chunk_bytes,
                data.len()
            )));
        }

        let filtered;
        let stored = match pipeline {
            Some(ref pl) => {
                filtered = filter::apply_filters(pl, data)?;
                &filtered[..]
            }
            None => data,
        };
        self.record_btree_v1_chunk(ds_index, chunk_coords, stored, 0)
    }

    /// Write a pre-filtered chunk verbatim to a version-1 B-tree dataset,
    /// recording the caller-supplied `filter_mask` — the classic-index half
    /// of the HDF5 "direct chunk write" (`H5Dwrite_chunk`).
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(crate) fn write_compressed_chunk_btree_v1_inner(
        &self,
        ds_index: usize,
        chunk_coords: &[u64],
        data: &[u8],
        filter_mask: u32,
    ) -> IoResult<()> {
        if self.ds(ds_index).lock().filter_pipeline.is_none() {
            return Err(crate::io::IoError::InvalidState(
                "write_chunk_raw requires a filtered dataset (an unfiltered chunk \
                 is stored at its full size, so there is nothing for a stored size \
                 or a filter mask to say)"
                    .into(),
            ));
        }
        self.record_btree_v1_chunk(ds_index, chunk_coords, data, filter_mask)
    }

    /// Place a chunk's already-final bytes in the file and record them in the
    /// version-1 B-tree under the caller-supplied `filter_mask`.
    ///
    /// Shared by the two writes above, so both reach the index through one
    /// placement rule. The records are kept in key order here — the bulk load
    /// at flush walks them in that order and a lookup bisects them.
    fn record_btree_v1_chunk(
        &self,
        ds_index: usize,
        chunk_coords: &[u64],
        final_bytes: &[u8],
        filter_mask: u32,
    ) -> IoResult<()> {
        let stored_len = final_bytes.len() as u64;
        // The key's size field is 32 bits wide (`H5D_btree_key_t::nbytes`),
        // which is also libhdf5's limit on a chunk in this index.
        let Ok(nbytes) = u32::try_from(stored_len) else {
            return Err(crate::io::IoError::InvalidState(format!(
                "stored chunk size {stored_len} does not fit in the 32-bit size \
                 field of a version-1 B-tree chunk key"
            )));
        };
        let ds = self.ds(ds_index);
        let mut m = ds.lock();
        let bt1 = m.btree_v1.as_ref().ok_or_else(|| {
            crate::io::IoError::InvalidState("not a version-1 B-tree dataset".into())
        })?;
        if chunk_coords.len() != bt1.chunk_dims.len() {
            return Err(crate::io::IoError::InvalidState(format!(
                "chunk_coords has {} entries but the dataset has {} dimensions",
                chunk_coords.len(),
                bt1.chunk_dims.len()
            )));
        }
        // A coordinate past the maximum extent has no chunk to be: unlike the
        // array indexes there is no slot to run out of, so the bound is
        // checked here or not at all. An unlimited dimension has none.
        for (d, ((&c, &cd), &max)) in chunk_coords
            .iter()
            .zip(&bt1.chunk_dims)
            .zip(&bt1.max_dims)
            .enumerate()
        {
            if max != u64::MAX && c.saturating_mul(cd) >= max {
                return Err(crate::io::IoError::InvalidState(format!(
                    "chunk coordinate {c} in dimension {d} is outside the maximum \
                     extent {max}"
                )));
            }
        }
        let slot = bt1.position(chunk_coords);
        let old = slot.ok().map(|i| {
            let r = &bt1.records[i];
            (r.address, r.nbytes as u64)
        });
        // A rewrite whose stored size is unchanged stays where it is (always
        // so when unfiltered), one that no longer fits moves. See `place_chunk`.
        let address = self.place_chunk(old, stored_len);
        self.handle.write_at(address, final_bytes)?;

        let bt1 = m.btree_v1.as_mut().unwrap();
        bt1.unflushed = true;
        let record = BtreeV1ChunkRecord {
            scaled: chunk_coords.to_vec(),
            address,
            nbytes,
            filter_mask,
        };
        match slot {
            Ok(i) => bt1.records[i] = record,
            Err(i) => bt1.records.insert(i, record),
        }
        bt1.chunks_written += 1;
        Ok(())
    }

    /// Write one whole chunk of an implicitly indexed dataset into the slot
    /// its coordinates name. There is no index to record anything in — the
    /// slot is where it always was — so this is the write in full.
    ///
    /// The bytes go through [`write_contiguous_bytes`](Self::write_contiguous_bytes),
    /// the one owner of a raw-byte write, against the grid
    /// [`implicit_chunk_slot`](Self::implicit_chunk_slot) names.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(crate) fn write_chunk_implicit_inner(
        &self,
        ds_index: usize,
        chunk_coords: &[u64],
        data: &[u8],
    ) -> IoResult<()> {
        let geo = self.chunk_geometry(ds_index)?;
        let chunk_bytes = geo.chunk_bytes();
        if data.len() as u64 != chunk_bytes {
            return Err(crate::io::IoError::InvalidState(format!(
                "chunk data size mismatch: expected {} bytes, got {}",
                chunk_bytes,
                data.len()
            )));
        }
        let (grid, offset) = self.implicit_chunk_slot(ds_index, &geo, chunk_coords)?;
        self.write_contiguous_bytes(ds_index, &ContiguousTarget::Local(grid), offset, data)
    }

    /// Snapshot the geometry needed to address a chunked dataset's grid.
    ///
    /// Taken under one brief slot guard so the callers below — which re-lock
    /// the slot through `write_chunk`/`read_chunk_*` — never hold it across
    /// compression or I/O.
    fn chunk_geometry(&self, ds_index: usize) -> IoResult<ChunkGeometry> {
        let ds = self.ds(ds_index);
        let m = ds.lock();
        let Some(kind) = m.chunk_index_kind() else {
            return Err(crate::io::IoError::InvalidState(
                "not a chunked dataset".into(),
            ));
        };
        let chunk_dims = match kind {
            ChunkIndexKind::ExtensibleArray => m.chunked.as_ref().unwrap().chunk_dims.clone(),
            ChunkIndexKind::FixedArray => m.fixed_array.as_ref().unwrap().chunk_dims.clone(),
            ChunkIndexKind::BtreeV2 => m.btree_v2.as_ref().unwrap().chunk_dims.clone(),
            ChunkIndexKind::Implicit => m.implicit.as_ref().unwrap().chunk_dims.clone(),
            ChunkIndexKind::SingleChunk => m.single_chunk.as_ref().unwrap().chunk_dims.clone(),
            ChunkIndexKind::BtreeV1 => m.btree_v1.as_ref().unwrap().chunk_dims.clone(),
        };
        Ok(ChunkGeometry {
            kind,
            dims: m.dataspace.dims.clone(),
            max_dims: m.dataspace.max_dims.clone(),
            chunk_dims,
            element_size: m.datatype.element_size() as u64,
        })
    }

    /// Record one chunk at chunk-grid `coords` through whichever index the
    /// dataset has. The extent is the caller's to move; the caller holds the
    /// dataset's op lock or the writer exclusively.
    pub(crate) fn write_chunk_at_coords_inner(
        &self,
        index: usize,
        coords: &[u64],
        bytes: ChunkBytes<'_>,
    ) -> IoResult<()> {
        let chunk_rank = self
            .dataset_chunk_dims(index)
            .ok_or_else(|| crate::io::IoError::InvalidState("dataset is not chunked".into()))?
            .len();
        let (kind, rank) = {
            let ds = self.ds(index);
            let m = ds.lock();
            (m.chunk_index_kind(), m.dataspace.dims.len())
        };
        let kind = kind.expect("a dataset with chunk dims has a chunk index");
        if coords.len() != rank {
            return Err(crate::io::IoError::InvalidState(format!(
                "chunk_coords has {} entries but the dataset has {rank} dimensions",
                coords.len()
            )));
        }
        if chunk_rank != rank {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset chunk shape has {chunk_rank} dimensions but the dataspace has {rank}"
            )));
        }
        self.flush_append_buffer(index)?;
        use ChunkBytes::{Prefiltered, Unfiltered};
        match (kind, bytes) {
            (ChunkIndexKind::FixedArray, Unfiltered(data)) => {
                self.write_chunk_fixed_array_inner(index, coords, data)
            }
            (ChunkIndexKind::FixedArray, Prefiltered { data, filter_mask }) => {
                self.write_compressed_chunk_fixed_array_inner(index, coords, data, filter_mask)
            }
            (ChunkIndexKind::Implicit, Unfiltered(data)) => {
                self.write_chunk_implicit_inner(index, coords, data)
            }
            (ChunkIndexKind::Implicit, Prefiltered { .. }) => {
                Err(crate::io::IoError::InvalidState(
                    "this dataset uses the implicit chunk index, which stores \
                     every chunk at its full unfiltered size and has nowhere \
                     to record a stored size or a filter mask"
                        .into(),
                ))
            }
            (ChunkIndexKind::SingleChunk, Unfiltered(data)) => {
                self.write_chunk_single_chunk_inner(index, coords, data)
            }
            (ChunkIndexKind::SingleChunk, Prefiltered { data, filter_mask }) => {
                self.write_compressed_chunk_single_chunk_inner(index, coords, data, filter_mask)
            }
            (ChunkIndexKind::BtreeV2, Unfiltered(data)) => {
                self.write_chunk_btree_v2_inner(index, coords, data)
            }
            (ChunkIndexKind::BtreeV2, Prefiltered { data, filter_mask }) => {
                self.write_compressed_chunk_btree_v2_inner(index, coords, data, filter_mask)
            }
            (ChunkIndexKind::BtreeV1, Unfiltered(data)) => {
                self.write_chunk_btree_v1_inner(index, coords, data)
            }
            (ChunkIndexKind::BtreeV1, Prefiltered { data, filter_mask }) => {
                self.write_compressed_chunk_btree_v1_inner(index, coords, data, filter_mask)
            }
            // Extensible array: the chunk's index-grid slot (row-major
            // against the maximum extent).
            (ChunkIndexKind::ExtensibleArray, Unfiltered(data)) => {
                self.write_chunk_inner(index, self.chunk_slot(index, coords)?, data)
            }
            (ChunkIndexKind::ExtensibleArray, Prefiltered { data, filter_mask }) => self
                .write_compressed_chunk_inner(
                    index,
                    self.chunk_slot(index, coords)?,
                    data,
                    filter_mask,
                ),
        }
    }

    /// Index-grid slot of the chunk at grid `coords` (see
    /// [`crate::io::chunk_grid`]).
    pub(crate) fn chunk_slot(&self, ds_index: usize, coords: &[u64]) -> IoResult<u64> {
        self.chunk_geometry(ds_index)?.linear_index(coords)
    }

    /// Grid coordinates of the chunk recorded under index-grid slot `linear`
    /// — the inverse of [`Self::chunk_slot`].
    pub(crate) fn chunk_coords_from_slot(
        &self,
        ds_index: usize,
        linear: u64,
    ) -> IoResult<Vec<u64>> {
        let geo = self.chunk_geometry(ds_index)?;
        crate::io::chunk_grid::coords_of(
            &geo.dims,
            geo.max_dims.as_deref(),
            &geo.chunk_dims,
            linear,
        )
    }

    /// Define a chunked dataset indexed by a fixed array, fixed at its
    /// current shape (`max_dims == dims`). `chunk_dims` defines the chunk
    /// shape. Returns the dataset index. A white-box test entry point; the
    /// SWMR writer goes through [`Self::create_fixed_array_dataset_with_max`].
    #[cfg(test)]
    pub fn create_fixed_array_dataset(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        chunk_dims: &[u64],
    ) -> IoResult<usize> {
        self.create_fixed_array_dataset_with_max(name, datatype, dims, dims, chunk_dims, None)
    }

    /// Define a fixed-shape compressed chunked dataset indexed by a
    /// *filtered* Fixed Array (`max_dims == dims`).
    ///
    /// Like `create_fixed_array_dataset`, but the FA header carries the filtered
    /// client id and a `chunk_size_len`-wide compressed-size field per chunk
    /// (`FixedArrayFilteredChunkElement`), and the dataset gets a filter
    /// pipeline. Chunks written via `write_chunk_fixed_array` are compressed and
    /// their compressed size + filter mask are recorded in the data block.
    ///
    /// A convenience over [`create_fixed_array_dataset_with_max`]'s own
    /// pipeline argument; production dataset creation calls that directly,
    /// so this is kept as a direct entry point for this crate's own
    /// white-box tests.
    ///
    /// [`create_fixed_array_dataset_with_max`]: Self::create_fixed_array_dataset_with_max
    #[cfg(all(test, feature = "deflate"))]
    pub fn create_fixed_array_dataset_with_pipeline(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        chunk_dims: &[u64],
        pipeline: FilterPipeline,
    ) -> IoResult<usize> {
        self.create_fixed_array_dataset_with_max(
            name,
            datatype,
            dims,
            dims,
            chunk_dims,
            Some(pipeline),
        )
    }

    /// Define a chunked dataset indexed by a fixed array, growable up to
    /// `max_dims` (every maximum finite — libhdf5 picks this index exactly
    /// when no dimension is unlimited).
    ///
    /// The array is sized for the chunk grid of the *maximum* extent, the
    /// libhdf5 rule (`H5D__farray_idx_create` uses `max_nchunks`), so the
    /// dataset can be extended to `max_dims` without re-indexing chunks.
    pub fn create_fixed_array_dataset_with_max(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        max_dims: &[u64],
        chunk_dims: &[u64],
        pipeline: Option<FilterPipeline>,
    ) -> IoResult<usize> {
        let create = self.begin_create(name)?;
        let name = create.name.as_str();
        validate_chunk_geometry(dims, max_dims, chunk_dims)?;
        if max_dims.contains(&u64::MAX) {
            return Err(crate::io::IoError::InvalidState(
                "a fixed-array index requires a fixed maximum shape (no unlimited dimension)"
                    .into(),
            ));
        }
        let mut num_chunks: u64 = 1;
        for g in crate::io::chunk_grid::index_grid(dims, Some(max_dims), chunk_dims)? {
            num_chunks = num_chunks.checked_mul(g).ok_or_else(|| {
                crate::io::IoError::InvalidState("chunk count overflows u64".into())
            })?;
        }

        let chunk_bytes: u64 = chunk_dims.iter().product::<u64>() * datatype.element_size() as u64;
        let layout_version = self.chunk_layout_version(pipeline.is_some(), chunk_bytes);

        // Create the FA header. For a filtered FA, chunk_size_len is sized
        // the same way the filtered Extensible Array path computes it:
        // derived from the uncompressed chunk byte count under layout v4,
        // the fixed `sizeof_size` under layout v5.
        let mut fa_header = if pipeline.is_some() {
            let chunk_size_len = self.chunk_size_len_for(layout_version, chunk_bytes);
            FixedArrayHeader::new_for_filtered_chunks(&self.ctx, num_chunks, chunk_size_len)
        } else {
            FixedArrayHeader::new_for_chunks(&self.ctx, num_chunks)
        };
        let hdr_encoded = fa_header.encode(&self.ctx);
        let fa_header_addr = self
            .allocator
            .allocate(hdr_encoded.len() as u64, FreeSpaceClass::Metadata);

        // Create the FA data block. libhdf5 switches to a paged layout once
        // num_elmts exceeds dblk_page_nelmts; both layouts allocate space
        // for `num_chunks` entries up front, but the paged layout also
        // reserves the page-init bitmap and a per-page checksum.
        let fa_dblk = if pipeline.is_some() {
            FixedArrayDataBlock::new_filtered(fa_header_addr, num_chunks as usize)
        } else {
            FixedArrayDataBlock::new_unfiltered(fa_header_addr, num_chunks as usize)
        };
        let dblk_size = fixed_array_dblk_disk_size(&self.ctx, &fa_header);
        let fa_dblk_addr = self.allocator.allocate(dblk_size, FreeSpaceClass::Metadata);

        // Update header with data block address
        fa_header.data_blk_addr = fa_dblk_addr;

        // Write both. The data block content is finalized in `flush_dataset`
        // once all chunk addresses are known; here we just reserve space and
        // write the header so the file is structurally consistent.
        let hdr_encoded = fa_header.encode(&self.ctx);
        self.handle.write_at(fa_header_addr, &hdr_encoded)?;
        let dblk_encoded = encode_fixed_array_dblk(&self.ctx, &fa_header, &fa_dblk);
        debug_assert_eq!(dblk_encoded.len() as u64, dblk_size);
        self.handle.write_at(fa_dblk_addr, &dblk_encoded)?;

        // The maximum is stored even when it equals the dims: it is what
        // `extend_dataset` checks growth against, and the FA capacity above
        // is exactly its chunk grid.
        let dataspace = DataspaceMessage {
            // Chunked storage always requires at least one dimension, so
            // this is never Scalar or Null.
            class: DataspaceClass::Simple,
            dims: dims.to_vec(),
            max_dims: Some(max_dims.to_vec()),
        };

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: None,
                dataspace,
                read_format: None,
                obj_header_addr: 0,
                data_addr: UNDEF_ADDR,
                data_size: 0,
                compact: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: pipeline,
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version,
                times: self.created_object_times(),
                chunked: None,
                btree_v2: None,
                implicit: None,
                single_chunk: None,
                btree_v1: None,
                fixed_array: Some(FixedArrayDatasetInfo {
                    chunk_dims: chunk_dims.to_vec(),
                    fa_header_addr,
                    fa_dblk_addr,
                    fa_header,
                    fa_dblk,
                    chunks_written: 0,
                    unflushed: true,
                }),
                append: None,
            },
        );

        Ok(idx)
    }

    /// Define a chunked dataset with the *implicit* index: no index structure
    /// at all, every chunk of the grid allocated at create in one contiguous
    /// run, addressed by arithmetic (`H5Dnone.c`).
    ///
    /// libhdf5 picks this index only where that arithmetic is total, and this
    /// enforces the same three conditions
    /// (`H5D__layout_set_latest_indexing`, H5Dlayout.c): no filter — a
    /// filtered chunk is not `chunk_bytes` long, so the run would not be a
    /// grid; no unlimited dimension — the run has to have a length; and early
    /// allocation, which is what this creator *does* rather than something it
    /// checks. The dataset's fill-value message says so
    /// (`build_dataset_header`), because a file claiming incremental
    /// allocation is one libhdf5 would never have chosen this index for.
    pub fn create_implicit_dataset(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        chunk_dims: &[u64],
    ) -> IoResult<usize> {
        let create = self.begin_create(name)?;
        let name = create.name.as_str();
        validate_chunk_geometry(dims, dims, chunk_dims)?;
        let mut num_chunks: u64 = 1;
        for g in crate::io::chunk_grid::index_grid(dims, None, chunk_dims)? {
            num_chunks = num_chunks.checked_mul(g).ok_or_else(|| {
                crate::io::IoError::InvalidState("chunk count overflows u64".into())
            })?;
        }
        let chunk_bytes: u64 = chunk_dims.iter().product::<u64>() * datatype.element_size() as u64;
        let data_size = num_chunks.checked_mul(chunk_bytes).ok_or_else(|| {
            crate::io::IoError::InvalidState("implicit chunk storage overflows u64".into())
        })?;
        let layout_version = self.chunk_layout_version(false, chunk_bytes);

        // Early allocation is the whole of this index: the run exists, and
        // holds the fill value, before any chunk is written. It is written
        // out rather than merely reserved because the file's end-of-file
        // address is what libhdf5 checks a file's completeness against — a
        // reserved-but-absent tail is a truncated file to it.
        let data_addr = self.allocator.allocate(data_size, FreeSpaceClass::RawData);
        self.handle.write_at(
            data_addr,
            &crate::format::messages::fill_value::tiled_fill(data_size as usize, None),
        )?;

        let dataspace = DataspaceMessage {
            // Chunked storage always requires at least one dimension, so
            // this is never Scalar or Null.
            class: DataspaceClass::Simple,
            dims: dims.to_vec(),
            max_dims: Some(dims.to_vec()),
        };

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: None,
                dataspace,
                read_format: None,
                obj_header_addr: 0,
                data_addr: UNDEF_ADDR,
                data_size: 0,
                compact: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: None,
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version,
                times: self.created_object_times(),
                chunked: None,
                btree_v2: None,
                fixed_array: None,
                implicit: Some(ImplicitDatasetInfo {
                    chunk_dims: chunk_dims.to_vec(),
                    data_addr,
                    data_size,
                }),
                single_chunk: None,
                btree_v1: None,
                append: None,
            },
        );

        Ok(idx)
    }

    /// Define a chunked dataset indexed by the single-chunk index: a fixed
    /// shape covered by exactly one whole chunk (`chunk_dims == dims`), its
    /// address — and, once written, size and filter mask if filtered — held
    /// directly in the layout message instead of any index structure
    /// (`H5Dsingle.c`). libhdf5 selects this index ahead of both Implicit and
    /// Fixed Array whenever the shape qualifies, filtered or not, early
    /// allocation or not (`H5D__layout_set_latest_indexing`).
    ///
    /// `early_alloc` mirrors [`create_implicit_dataset`](Self::create_implicit_dataset):
    /// when true, the chunk's storage is allocated and filled with the fill
    /// value immediately, matching an early-allocated unfiltered dataset
    /// whose one chunk covers the whole shape. When false, the chunk has no
    /// address until its first write, the same as an unfiltered Fixed Array
    /// element.
    pub fn create_single_chunk_dataset(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        chunk_dims: &[u64],
        early_alloc: bool,
    ) -> IoResult<usize> {
        let create = self.begin_create(name)?;
        let name = create.name.as_str();
        validate_chunk_geometry(dims, dims, chunk_dims)?;
        let data_size = chunk_dims.iter().product::<u64>() * datatype.element_size() as u64;
        let layout_version = self.chunk_layout_version(false, data_size);

        let data_addr = if early_alloc {
            // Same reasoning as `create_implicit_dataset`: the fill-value
            // bytes are written now, not merely reserved, because the
            // file's end-of-file address is what libhdf5 checks a file's
            // completeness against.
            let addr = self.allocator.allocate(data_size, FreeSpaceClass::RawData);
            self.handle.write_at(
                addr,
                &crate::format::messages::fill_value::tiled_fill(data_size as usize, None),
            )?;
            addr
        } else {
            UNDEF_ADDR
        };

        let dataspace = DataspaceMessage {
            // Chunked storage always requires at least one dimension, so
            // this is never Scalar or Null.
            class: DataspaceClass::Simple,
            dims: dims.to_vec(),
            max_dims: Some(dims.to_vec()),
        };

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: None,
                dataspace,
                read_format: None,
                obj_header_addr: 0,
                data_addr: UNDEF_ADDR,
                data_size: 0,
                compact: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: None,
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version,
                times: self.created_object_times(),
                chunked: None,
                btree_v2: None,
                fixed_array: None,
                implicit: None,
                single_chunk: Some(SingleChunkDatasetInfo {
                    chunk_dims: chunk_dims.to_vec(),
                    data_addr,
                    data_size,
                    nbytes: if early_alloc { data_size } else { 0 },
                    filter_mask: 0,
                    chunks_written: 0,
                    early_alloc,
                }),
                btree_v1: None,
                append: None,
            },
        );

        Ok(idx)
    }

    /// Define a fixed-shape compressed chunked dataset — of exactly one
    /// whole chunk — indexed by a *filtered* single-chunk index
    /// (`H5O_LAYOUT_CHUNK_SINGLE_INDEX_WITH_FILTER`, H5Dsingle.c). The
    /// chunk's stored size and filter mask are recorded inline in the
    /// layout message once the chunk is written.
    ///
    /// Like [`create_fixed_array_dataset_with_pipeline`](Self::create_fixed_array_dataset_with_pipeline),
    /// there is nothing to allocate ahead of that first write — a filtered
    /// chunk's stored length isn't known until it is compressed — so this
    /// dataset is always incrementally allocated regardless of the caller's
    /// requested allocation time.
    pub fn create_single_chunk_dataset_with_pipeline(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        chunk_dims: &[u64],
        pipeline: FilterPipeline,
    ) -> IoResult<usize> {
        let create = self.begin_create(name)?;
        let name = create.name.as_str();
        validate_chunk_geometry(dims, dims, chunk_dims)?;
        let data_size = chunk_dims.iter().product::<u64>() * datatype.element_size() as u64;
        let layout_version = self.chunk_layout_version(true, data_size);

        let dataspace = DataspaceMessage {
            // Chunked storage always requires at least one dimension, so
            // this is never Scalar or Null.
            class: DataspaceClass::Simple,
            dims: dims.to_vec(),
            max_dims: Some(dims.to_vec()),
        };

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: None,
                dataspace,
                read_format: None,
                obj_header_addr: 0,
                data_addr: UNDEF_ADDR,
                data_size: 0,
                compact: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: Some(pipeline),
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version,
                times: self.created_object_times(),
                chunked: None,
                btree_v2: None,
                fixed_array: None,
                implicit: None,
                single_chunk: Some(SingleChunkDatasetInfo {
                    chunk_dims: chunk_dims.to_vec(),
                    data_addr: UNDEF_ADDR,
                    data_size,
                    nbytes: 0,
                    filter_mask: 0,
                    chunks_written: 0,
                    early_alloc: false,
                }),
                btree_v1: None,
                append: None,
            },
        );

        Ok(idx)
    }

    /// Define a chunked dataset indexed by a version-1 B-tree — the classic
    /// chunk index, and the only one a version-0/1 superblock file can carry.
    ///
    /// The tree itself is not created here: libhdf5 leaves the layout
    /// message's address undefined until the first chunk is inserted
    /// (`H5D__btree_idx_create` runs on that insert), and so does this — the
    /// flush that bulk-loads the records is what puts a node in the file.
    ///
    /// Unlike the array indexes this one has no grid to size, so it takes any
    /// number of unlimited dimensions: a key *is* the chunk's position, and
    /// the tree is ordered by it.
    pub fn create_btree_v1_dataset(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        max_dims: &[u64],
        chunk_dims: &[u64],
        pipeline: Option<FilterPipeline>,
    ) -> IoResult<usize> {
        let create = self.begin_create(name)?;
        let name = create.name.as_str();
        validate_chunk_geometry(dims, max_dims, chunk_dims)?;
        let chunk_bytes: u64 = chunk_dims.iter().product::<u64>() * datatype.element_size() as u64;
        if chunk_bytes > u32::MAX as u64 {
            return Err(crate::io::IoError::InvalidState(format!(
                "a {chunk_bytes}-byte chunk does not fit the 32-bit size field of a \
                 version-1 B-tree chunk key"
            )));
        }

        let dataspace = DataspaceMessage {
            // Chunked storage always requires at least one dimension, so
            // this is never Scalar or Null.
            class: DataspaceClass::Simple,
            dims: dims.to_vec(),
            max_dims: Some(max_dims.to_vec()),
        };

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: None,
                dataspace,
                read_format: None,
                obj_header_addr: 0,
                data_addr: UNDEF_ADDR,
                data_size: 0,
                compact: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: pipeline,
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                // The version-3 data layout message this index encodes as:
                // `H5O_LAYOUT_VERSION_DEFAULT`, which is the floor of
                // `H5D__chunk_set_info`'s final MAX and the whole of it below
                // the version-4 gate — a bound whose row is lower does not
                // push the message down, it only keeps the v1.10 indexes out.
                layout_version: LAYOUT_VERSION_DEFAULT,
                times: self.created_object_times(),
                chunked: None,
                fixed_array: None,
                btree_v2: None,
                implicit: None,
                single_chunk: None,
                btree_v1: Some(BtreeV1DatasetInfo {
                    chunk_dims: chunk_dims.to_vec(),
                    max_dims: max_dims.to_vec(),
                    config: self.btree_v1_config(),
                    records: Vec::new(),
                    node_addrs: Vec::new(),
                    root_addr: UNDEF_ADDR,
                    chunks_written: 0,
                    unflushed: true,
                }),
                append: None,
            },
        );

        Ok(idx)
    }

    /// Define a chunked dataset indexed by a B-tree v2 (multiple unlimited dimensions).
    ///
    /// Returns the dataset index.
    pub fn create_btree_v2_dataset(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        max_dims: &[u64],
        chunk_dims: &[u64],
    ) -> IoResult<usize> {
        self.create_btree_v2_dataset_inner(name, datatype, dims, max_dims, chunk_dims, None)
    }

    /// Define a *filtered* chunked dataset indexed by a B-tree v2.
    ///
    /// The v2 B-tree counterpart of
    /// [`create_chunked_dataset_with_pipeline`](Self::create_chunked_dataset_with_pipeline):
    /// chunks are compressed on write and the index records each chunk's
    /// stored size and filter mask (record type 11), the same shape libhdf5
    /// builds when a multi-unlimited-dimension dataset has a filter pipeline
    /// (`H5Dbtree2.c`, `H5D_BT2_FILT`).
    pub fn create_btree_v2_dataset_with_pipeline(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        max_dims: &[u64],
        chunk_dims: &[u64],
        pipeline: FilterPipeline,
    ) -> IoResult<usize> {
        self.create_btree_v2_dataset_inner(
            name,
            datatype,
            dims,
            max_dims,
            chunk_dims,
            Some(pipeline),
        )
    }

    fn create_btree_v2_dataset_inner(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        max_dims: &[u64],
        chunk_dims: &[u64],
        pipeline: Option<FilterPipeline>,
    ) -> IoResult<usize> {
        use crate::format::chunk_index::btree_v2::Bt2Header;

        let create = self.begin_create(name)?;
        let name = create.name.as_str();
        validate_chunk_geometry(dims, max_dims, chunk_dims)?;
        let ndims = dims.len();
        let chunk_bytes: u64 = chunk_dims.iter().product::<u64>() * datatype.element_size() as u64;
        let layout_version = self.chunk_layout_version(pipeline.is_some(), chunk_bytes);

        // The filtered record's size field is as wide as libhdf5 will
        // recompute it — from the uncompressed chunk size under layout v4,
        // the fixed `sizeof_size` under layout v5 — exactly as the
        // extensible- and fixed-array filtered paths size theirs.
        let bt2_index = match pipeline {
            Some(_) => {
                let len = self.chunk_size_len_for(layout_version, chunk_bytes);
                Bt2ChunkIndex::new_filtered(ndims, len)
            }
            None => Bt2ChunkIndex::new_unfiltered(ndims),
        };

        // The bulk loader spreads a level's records evenly over its nodes, one
        // separator between adjacent siblings, which needs room for a few
        // records per node. HDF5's rank limit of 32 leaves room for seven; a
        // wider rank than that has no valid geometry, so reject it here rather
        // than emit a tree no reader can walk.
        let record_size = bt2_index.record_size(&self.ctx) as usize;
        let node_size = bt2_index.node_size as usize;
        if node_size < 10 + 3 * record_size {
            return Err(crate::io::IoError::InvalidState(format!(
                "a {ndims}-dimension v2 B-tree record is {record_size} bytes, too wide \
                 for a {node_size}-byte node"
            )));
        }

        // Only the header gets a home now: it names an empty tree, whose root
        // is undefined until the first flush bulk-loads the index into nodes.
        let hdr = if bt2_index.filtered {
            Bt2Header::new_for_filtered_chunks(&self.ctx, ndims, bt2_index.chunk_size_len)
        } else {
            Bt2Header::new_for_chunks(&self.ctx, ndims)
        };
        let hdr_encoded = hdr.encode(&self.ctx);
        let bt2_header_addr = self
            .allocator
            .allocate(hdr_encoded.len() as u64, FreeSpaceClass::Metadata);
        self.handle.write_at(bt2_header_addr, &hdr_encoded)?;

        let dataspace = DataspaceMessage {
            // Chunked storage always requires at least one dimension, so
            // this is never Scalar or Null.
            class: DataspaceClass::Simple,
            dims: dims.to_vec(),
            max_dims: Some(max_dims.to_vec()),
        };

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: None,
                dataspace,
                read_format: None,
                obj_header_addr: 0,
                data_addr: UNDEF_ADDR,
                data_size: 0,
                compact: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: pipeline,
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version,
                times: self.created_object_times(),
                chunked: None,
                fixed_array: None,
                implicit: None,
                single_chunk: None,
                btree_v1: None,
                btree_v2: Some(Bt2DatasetInfo {
                    chunk_dims: chunk_dims.to_vec(),
                    bt2_header_addr,
                    nodes: Vec::new(),
                    index: bt2_index,
                    chunks_written: 0,
                    unflushed: true,
                }),
                append: None,
            },
        );

        Ok(idx)
    }

    /// Create a chunked dataset with a custom filter pipeline.
    pub fn create_chunked_dataset_with_pipeline(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        max_dims: &[u64],
        chunk_dims: &[u64],
        pipeline: FilterPipeline,
    ) -> IoResult<usize> {
        let create = self.begin_create(name)?;
        let name = create.name.as_str();
        validate_chunk_geometry(dims, max_dims, chunk_dims)?;
        ensure_at_most_one_unlimited(max_dims)?;
        let element_size = datatype.element_size() as u64;
        let chunk_bytes: u64 = chunk_dims.iter().product::<u64>() * element_size;
        let layout_version = self.chunk_layout_version(true, chunk_bytes);
        let chunk_size_len = self.chunk_size_len_for(layout_version, chunk_bytes);

        let earray_params = EarrayParams::default_params();
        let ndblk_addrs = compute_ndblk_addrs(earray_params.sup_blk_min_data_ptrs)?;
        let nsblk_addrs = compute_nsblk_addrs(
            earray_params.idx_blk_elmts,
            earray_params.data_blk_min_elmts,
            earray_params.sup_blk_min_data_ptrs,
            earray_params.max_nelmts_bits,
        )?;

        let mut ea_header =
            ExtensibleArrayHeader::new_for_filtered_chunks(&self.ctx, chunk_size_len);
        ea_header.max_nelmts_bits = earray_params.max_nelmts_bits;
        ea_header.idx_blk_elmts = earray_params.idx_blk_elmts;
        ea_header.data_blk_min_elmts = earray_params.data_blk_min_elmts;
        ea_header.sup_blk_min_data_ptrs = earray_params.sup_blk_min_data_ptrs;
        ea_header.max_dblk_page_nelmts_bits = earray_params.max_dblk_page_nelmts_bits;

        let hdr_encoded = ea_header.encode(&self.ctx);
        let ea_header_addr = self
            .allocator
            .allocate(hdr_encoded.len() as u64, FreeSpaceClass::Metadata);

        let filt_iblk = FilteredIndexBlock::new(
            ea_header_addr,
            earray_params.idx_blk_elmts,
            ndblk_addrs,
            nsblk_addrs,
        );
        let iblk_encoded = filt_iblk.encode(&self.ctx, chunk_size_len);
        let ea_iblk_addr = self
            .allocator
            .allocate(iblk_encoded.len() as u64, FreeSpaceClass::Metadata);

        ea_header.idx_blk_addr = ea_iblk_addr;
        let hdr_encoded = ea_header.encode(&self.ctx);
        self.handle.write_at(ea_header_addr, &hdr_encoded)?;
        self.handle.write_at(ea_iblk_addr, &iblk_encoded)?;

        let dataspace = DataspaceMessage {
            // Chunked storage always requires at least one dimension, so
            // this is never Scalar or Null.
            class: DataspaceClass::Simple,
            dims: dims.to_vec(),
            max_dims: Some(max_dims.to_vec()),
        };
        let ea_iblk = ExtensibleArrayIndexBlock::new(
            ea_header_addr,
            earray_params.idx_blk_elmts,
            ndblk_addrs,
            nsblk_addrs,
        );

        let idx = self.push_dataset(
            &create,
            DatasetInfo {
                name: name.to_string(),
                datatype,
                committed_type: None,
                external: None,
                virtual_storage: None,
                dataspace,
                read_format: None,
                obj_header_addr: 0,
                data_addr: UNDEF_ADDR,
                data_size: 0,
                compact: None,
                attributes: Vec::new(),
                obj_header_written_addr: None,
                obj_header_blocks: Vec::new(),
                filter_pipeline: Some(pipeline),
                deleted: false,
                extent_dirty: false,
                header_dirty: false,
                nlink_written: 1,
                creation_seq: self.take_creation_seq(),
                track_attr_order: self.track_order.attrs,
                fill_value: None,
                fill_time: FILL_TIME_IFSET,
                layout_version,
                times: self.created_object_times(),
                fixed_array: None,
                implicit: None,
                single_chunk: None,
                btree_v1: None,
                btree_v2: None,
                chunked: Some(ChunkedDatasetInfo {
                    chunk_dims: chunk_dims.to_vec(),
                    earray_params,
                    ea_header_addr,
                    ea_iblk_addr,
                    ea_header,
                    ea_iblk,
                    chunks_written: 0,
                    unflushed: true,
                    filt_iblk: Some(filt_iblk),
                    chunk_size_len,
                    ea_cache: EaCache::default(),
                }),
                append: None,
            },
        );
        Ok(idx)
    }

    /// Write a chunk to a fixed-array-indexed dataset.
    ///
    /// `chunk_coords` is the multidimensional chunk index (e.g., [row_chunk, col_chunk]).
    /// The uncompressed `data` must be exactly one chunk wide; the filter
    /// pipeline (if any) runs here before the bytes reach the index. A
    /// white-box test entry point; production writes go through
    /// [`Self::write_chunk_at_coords_inner`].
    #[cfg(test)]
    pub fn write_chunk_fixed_array(
        &self,
        index: usize,
        chunk_coords: &[u64],
        data: &[u8],
    ) -> IoResult<()> {
        let ds = self.ds(index);
        let _op = ds.op.lock();
        self.write_chunk_fixed_array_inner(index, chunk_coords, data)
    }

    /// [`Self::write_chunk_fixed_array`] body; the caller holds the dataset's
    /// op lock or the writer exclusively.
    pub(crate) fn write_chunk_fixed_array_inner(
        &self,
        index: usize,
        chunk_coords: &[u64],
        data: &[u8],
    ) -> IoResult<()> {
        // Read what we need under one brief slot guard, then compress
        // OUTSIDE the lock: `record_fixed_array_chunk` re-locks the same slot,
        // so the guard must be dropped before it (and before apply_filters).
        let ds = self.ds(index);
        let (chunk_bytes, pipeline) = {
            let m = ds.lock();
            let element_size = m.datatype.element_size() as u64;
            let fa = m.fixed_array.as_ref().ok_or_else(|| {
                crate::io::IoError::InvalidState("not a fixed-array dataset".into())
            })?;
            (
                fa.chunk_dims.iter().product::<u64>() * element_size,
                m.filter_pipeline.clone(),
            )
        };

        if data.len() as u64 != chunk_bytes {
            return Err(crate::io::IoError::InvalidState(format!(
                "chunk data size mismatch: expected {} bytes, got {}",
                chunk_bytes,
                data.len()
            )));
        }
        let write_data;
        let data_to_write = if let Some(ref pipeline) = pipeline {
            write_data = filter::apply_filters(pipeline, data)?;
            &write_data[..]
        } else {
            data
        };
        // filter_mask = 0: the whole pipeline ran (or the dataset is
        // unfiltered), so no filter is skipped for this chunk.
        self.record_fixed_array_chunk(index, chunk_coords, data_to_write, 0)
    }

    /// Write a pre-filtered chunk verbatim to a fixed-array dataset, recording
    /// the caller-supplied `filter_mask`.
    ///
    /// The bytes are stored exactly as given (no filter pipeline is run); this
    /// is the fixed-array half of the HDF5 "direct chunk write"
    /// (`H5Dwrite_chunk`) operation. `filter_mask` is a bitfield: bit *i* set
    /// means filter *i* of the pipeline was **not** applied to this chunk and
    /// must be skipped on read; pass 0 when the full pipeline was applied
    /// upstream.
    ///
    /// Requires a filtered dataset — only the filtered FA element carries the
    /// size+mask slot.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(crate) fn write_compressed_chunk_fixed_array_inner(
        &self,
        index: usize,
        chunk_coords: &[u64],
        data: &[u8],
        filter_mask: u32,
    ) -> IoResult<()> {
        if self.ds(index).lock().filter_pipeline.is_none() {
            return Err(crate::io::IoError::InvalidState(
                "write_compressed_chunk_fixed_array requires a filtered dataset \
                 (no slot for a compressed size or filter mask on an unfiltered \
                 chunk index)"
                    .into(),
            ));
        }
        self.record_fixed_array_chunk(index, chunk_coords, data, filter_mask)
    }

    /// Place an already-final chunk (`final_bytes` is whatever goes to disk —
    /// filtered if the dataset is filtered, raw otherwise) into a fixed-array
    /// dataset's data block, recording the caller-supplied `filter_mask`.
    /// Shared by [`write_chunk_fixed_array`](Self::write_chunk_fixed_array)
    /// and [`write_compressed_chunk_fixed_array`](Self::write_compressed_chunk_fixed_array).
    fn record_fixed_array_chunk(
        &self,
        index: usize,
        chunk_coords: &[u64],
        final_bytes: &[u8],
        filter_mask: u32,
    ) -> IoResult<()> {
        // Hold one slot guard for the whole method; `self.allocator`/`self.handle`/
        // `self.ctx` below touch disjoint fields safe to use with the guard held.
        let ds = self.ds(index);
        let mut m = ds.lock();
        let is_filtered = m.filter_pipeline.is_some();
        let fa = m
            .fixed_array
            .as_ref()
            .ok_or_else(|| crate::io::IoError::InvalidState("not a fixed-array dataset".into()))?;

        // Linear chunk index in the maximum-extent grid — the slot the fixed
        // array (sized from that grid at create) records the chunk under.
        let linear_idx = crate::io::chunk_grid::linear_index(
            &m.dataspace.dims,
            m.dataspace.max_dims.as_deref(),
            &fa.chunk_dims,
            chunk_coords,
        )?;

        // Update the fixed array data block. The slot is read before the bytes
        // are placed so a rewrite can stay where it is (see `place_chunk`).
        let fa = m.fixed_array.as_mut().unwrap();
        fa.unflushed = true;
        let lidx = linear_idx as usize;
        if is_filtered {
            // Filtered FA: store address + stored size + filter mask. A
            // non-zero mask bit means "filter i was skipped for this chunk".
            let stored_size = final_bytes.len();
            // The stored size is encoded in the FA header's `chunk_size_len`-byte
            // field; libhdf5 errors if it does not fit (H5D_CHUNK_ENCODE_SIZE_CHECK)
            // rather than truncating silently. element_size = sizeof_addr +
            // chunk_size_len + 4 by construction.
            let chunk_size_len = (fa.fa_header.element_size as usize)
                .checked_sub(self.ctx.sizeof_addr as usize + 4)
                .ok_or_else(|| {
                    crate::io::IoError::InvalidState(
                        "filtered fixed-array element size is too small".into(),
                    )
                })?;
            if chunk_size_len < 8 && stored_size >= (1usize << (chunk_size_len * 8)) {
                return Err(crate::io::IoError::InvalidState(format!(
                    "compressed chunk size {stored_size} does not fit in the \
                     {chunk_size_len}-byte fixed-array chunk-size field"
                )));
            }
            if lidx < fa.fa_dblk.filtered_elements.len() {
                let old = &fa.fa_dblk.filtered_elements[lidx];
                let chunk_addr =
                    self.place_chunk(Some((old.address, old.chunk_size)), stored_size as u64);
                self.handle.write_at(chunk_addr, final_bytes)?;
                fa.fa_dblk.filtered_elements[lidx] = FixedArrayFilteredChunkElement {
                    address: chunk_addr,
                    chunk_size: stored_size as u64,
                    filter_mask,
                };
                fa.chunks_written += 1;
            } else {
                return Err(crate::io::IoError::InvalidState(format!(
                    "chunk index {} out of range (max {})",
                    linear_idx,
                    fa.fa_dblk.filtered_elements.len()
                )));
            }
        } else {
            // An unfiltered fixed array stores only addresses — there is no
            // slot for a filter mask, so a non-zero mask cannot be honored.
            if filter_mask != 0 {
                return Err(crate::io::IoError::InvalidState(
                    "filter_mask is non-zero but the dataset is unfiltered".into(),
                ));
            }
            if lidx < fa.fa_dblk.elements.len() {
                // Unfiltered: the stored size is fixed by the chunk shape, so
                // a rewrite always fits its old block.
                let old = fa.fa_dblk.elements[lidx];
                let len = final_bytes.len() as u64;
                let chunk_addr = self.place_chunk(Some((old, len)), len);
                self.handle.write_at(chunk_addr, final_bytes)?;
                fa.fa_dblk.elements[lidx] = chunk_addr;
                fa.chunks_written += 1;
            } else {
                return Err(crate::io::IoError::InvalidState(format!(
                    "chunk index {} out of range (max {})",
                    linear_idx,
                    fa.fa_dblk.elements.len()
                )));
            }
        }

        Ok(())
    }

    /// Write the one chunk of a single-chunk indexed dataset.
    ///
    /// `chunk_coords` is validated against the grid the same way every other
    /// coordinate-addressed index does (`ChunkGeometry::linear_index`), even
    /// though the grid holds exactly one slot — this is what rejects an
    /// out-of-range coordinate instead of silently writing to that slot.
    /// `data` is the chunk's unfiltered bytes; the dataset's filter pipeline
    /// runs here if it has one.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(crate) fn write_chunk_single_chunk_inner(
        &self,
        index: usize,
        chunk_coords: &[u64],
        data: &[u8],
    ) -> IoResult<()> {
        let geo = self.chunk_geometry(index)?;
        geo.linear_index(chunk_coords)?;
        let chunk_bytes = geo.chunk_bytes();
        if data.len() as u64 != chunk_bytes {
            return Err(crate::io::IoError::InvalidState(format!(
                "chunk data size mismatch: expected {} bytes, got {}",
                chunk_bytes,
                data.len()
            )));
        }
        let pipeline = self.ds(index).lock().filter_pipeline.clone();
        let write_data;
        let data_to_write = if let Some(ref pipeline) = pipeline {
            write_data = filter::apply_filters(pipeline, data)?;
            &write_data[..]
        } else {
            data
        };
        // filter_mask = 0: the whole pipeline ran (or the dataset is
        // unfiltered), so no filter is skipped for this chunk.
        self.record_single_chunk(index, data_to_write, 0)
    }

    /// Write a pre-filtered chunk verbatim to a single-chunk dataset,
    /// recording the caller-supplied `filter_mask`.
    ///
    /// The bytes are stored exactly as given (no filter pipeline is run); this
    /// is the single-chunk half of the HDF5 "direct chunk write"
    /// (`H5Dwrite_chunk`) operation. `filter_mask` is a bitfield: bit *i* set
    /// means filter *i* of the pipeline was **not** applied to this chunk and
    /// must be skipped on read; pass 0 when the full pipeline was applied
    /// upstream.
    ///
    /// Requires a filtered dataset — only the filtered single-chunk layout
    /// carries a size+mask slot.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(crate) fn write_compressed_chunk_single_chunk_inner(
        &self,
        index: usize,
        chunk_coords: &[u64],
        data: &[u8],
        filter_mask: u32,
    ) -> IoResult<()> {
        if self.ds(index).lock().filter_pipeline.is_none() {
            return Err(crate::io::IoError::InvalidState(
                "write_compressed_chunk_single_chunk requires a filtered dataset \
                 (no slot for a compressed size or filter mask on an unfiltered \
                 chunk index)"
                    .into(),
            ));
        }
        let geo = self.chunk_geometry(index)?;
        geo.linear_index(chunk_coords)?;
        self.record_single_chunk(index, data, filter_mask)
    }

    /// Place an already-final chunk (`final_bytes` is whatever goes to disk —
    /// filtered if the dataset is filtered, raw otherwise) into a single-chunk
    /// dataset's layout message fields, recording the caller-supplied
    /// `filter_mask`. Shared by
    /// [`write_chunk_single_chunk_inner`](Self::write_chunk_single_chunk_inner)
    /// and
    /// [`write_compressed_chunk_single_chunk_inner`](Self::write_compressed_chunk_single_chunk_inner).
    ///
    /// Unlike the array indexes there is no per-chunk slot to look up — the
    /// dataset has exactly one chunk, and its address/size/mask live directly
    /// in the layout message (`H5Dsingle.c`) — so this only ever rewrites the
    /// one chunk in place, via [`place_chunk`](Self::place_chunk) the same as
    /// every other index's rewrite path.
    fn record_single_chunk(
        &self,
        index: usize,
        final_bytes: &[u8],
        filter_mask: u32,
    ) -> IoResult<()> {
        let ds = self.ds(index);
        let mut m = ds.lock();
        let is_filtered = m.filter_pipeline.is_some();
        if !is_filtered && filter_mask != 0 {
            return Err(crate::io::IoError::InvalidState(
                "filter_mask is non-zero but the dataset is unfiltered".into(),
            ));
        }
        let sc = m
            .single_chunk
            .as_ref()
            .ok_or_else(|| crate::io::IoError::InvalidState("not a single-chunk dataset".into()))?;

        // A rewrite whose stored size is unchanged stays where it is (always
        // so when unfiltered), one that no longer fits moves. See `place_chunk`.
        let old = if sc.data_addr == UNDEF_ADDR {
            None
        } else {
            Some((
                sc.data_addr,
                if is_filtered { sc.nbytes } else { sc.data_size },
            ))
        };
        let stored_size = final_bytes.len() as u64;
        let addr = self.place_chunk(old, stored_size);
        self.handle.write_at(addr, final_bytes)?;

        let sc = m.single_chunk.as_mut().unwrap();
        sc.data_addr = addr;
        sc.nbytes = stored_size;
        sc.filter_mask = filter_mask;
        sc.chunks_written = 1;
        Ok(())
    }

    /// Write a chunk to a B-tree v2 indexed dataset.
    ///
    /// `chunk_coords` is the scaled chunk coordinates (one per dimension).
    /// `data` is the chunk's unfiltered bytes; if the dataset has a filter
    /// pipeline it runs here and the index records the stored size and mask.
    ///
    /// Production writes call [`write_chunk_btree_v2_inner`](Self::write_chunk_btree_v2_inner)
    /// directly (they already hold the dataset's op lock); this self-locking
    /// form is kept as a direct entry point for this crate's own white-box
    /// tests.
    #[cfg(test)]
    pub fn write_chunk_btree_v2(
        &self,
        index: usize,
        chunk_coords: &[u64],
        data: &[u8],
    ) -> IoResult<()> {
        let ds = self.ds(index);
        let _op = ds.op.lock();
        self.write_chunk_btree_v2_inner(index, chunk_coords, data)
    }

    /// [`Self::write_chunk_btree_v2`] body; the caller holds the dataset's op
    /// lock or the writer exclusively.
    pub(crate) fn write_chunk_btree_v2_inner(
        &self,
        index: usize,
        chunk_coords: &[u64],
        data: &[u8],
    ) -> IoResult<()> {
        // Read what the write needs under a brief guard, then compress OUTSIDE
        // the lock — filtering a chunk must not hold the dataset slot.
        let ds = self.ds(index);
        let (chunk_bytes, pipeline) = {
            let m = ds.lock();
            let element_size = m.datatype.element_size() as u64;
            let bt2 = m.btree_v2.as_ref().ok_or_else(|| {
                crate::io::IoError::InvalidState("not a B-tree v2 dataset".into())
            })?;
            (
                bt2.chunk_dims.iter().product::<u64>() * element_size,
                m.filter_pipeline.clone(),
            )
        };

        if data.len() as u64 != chunk_bytes {
            return Err(crate::io::IoError::InvalidState(format!(
                "chunk data size mismatch: expected {} bytes, got {}",
                chunk_bytes,
                data.len()
            )));
        }

        let filtered;
        let stored = match pipeline {
            Some(ref pl) => {
                filtered = filter::apply_filters(pl, data)?;
                &filtered[..]
            }
            None => data,
        };

        // filter_mask = 0: the whole pipeline ran (or the dataset is
        // unfiltered), so no filter is skipped.
        self.record_btree_v2_chunk(index, chunk_coords, stored, 0)
    }

    /// Write a pre-filtered chunk verbatim to a BT2-indexed dataset, recording
    /// the caller-supplied `filter_mask`.
    ///
    /// The v2-B-tree half of the HDF5 "direct chunk write" (`H5Dwrite_chunk`).
    /// The bytes are stored exactly as given; `filter_mask` bit *i* set means
    /// filter *i* of the pipeline was **not** applied and must be skipped on
    /// read. Requires a filtered dataset — only a type-11 record has a slot for
    /// a stored size and mask.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(crate) fn write_compressed_chunk_btree_v2_inner(
        &self,
        index: usize,
        chunk_coords: &[u64],
        data: &[u8],
        filter_mask: u32,
    ) -> IoResult<()> {
        if self.ds(index).lock().filter_pipeline.is_none() {
            return Err(crate::io::IoError::InvalidState(
                "write_compressed_chunk_btree_v2 requires a filtered dataset (no \
                 slot for a compressed size or filter mask on an unfiltered chunk \
                 index)"
                    .into(),
            ));
        }
        self.record_btree_v2_chunk(index, chunk_coords, data, filter_mask)
    }

    /// Place a chunk's already-final bytes (filtered if the dataset is
    /// filtered, raw otherwise) in the file and record them in the v2 B-tree,
    /// under the caller-supplied `filter_mask`.
    ///
    /// Shared by [`write_chunk_btree_v2`](Self::write_chunk_btree_v2) and
    /// [`write_compressed_chunk_btree_v2`](Self::write_compressed_chunk_btree_v2),
    /// so both reach the index through one placement rule.
    fn record_btree_v2_chunk(
        &self,
        index: usize,
        chunk_coords: &[u64],
        final_bytes: &[u8],
        filter_mask: u32,
    ) -> IoResult<()> {
        let stored_len = final_bytes.len() as u64;
        let ds = self.ds(index);
        let mut m = ds.lock();
        let element_size = m.datatype.element_size() as u64;
        let bt2 = m
            .btree_v2
            .as_ref()
            .ok_or_else(|| crate::io::IoError::InvalidState("not a B-tree v2 dataset".into()))?;
        let chunk_bytes = bt2.chunk_dims.iter().product::<u64>() * element_size;
        // A filtered record encodes the stored size in a `chunk_size_len`-byte
        // field that truncates silently. Reject a size that would not fit, as
        // the extensible-array path does — the compress path never exceeds it,
        // but a direct write with caller-supplied bytes can.
        if bt2.index.filtered {
            let chunk_size_len = bt2.index.chunk_size_len as usize;
            if chunk_size_len < 8 && stored_len >= (1u64 << (chunk_size_len * 8)) {
                return Err(crate::io::IoError::InvalidState(format!(
                    "filtered chunk size {stored_len} does not fit in the \
                     {chunk_size_len}-byte v2 B-tree chunk-size field"
                )));
            }
        }
        // Place the bytes: a rewrite whose stored size is unchanged stays
        // where it is (always so when unfiltered — the size is fixed by the
        // chunk shape), and one that no longer fits moves, releasing its old
        // block. See `place_chunk`.
        let old = if bt2.index.filtered {
            bt2.index
                .lookup_filtered(chunk_coords)
                .map(|r| (r.chunk_address, r.chunk_size))
        } else {
            bt2.index
                .lookup(chunk_coords)
                .map(|r| (r.chunk_address, chunk_bytes))
        };
        let chunk_addr = self.place_chunk(old, stored_len);
        self.handle.write_at(chunk_addr, final_bytes)?;

        let bt2 = m.btree_v2.as_mut().unwrap();
        bt2.unflushed = true;
        if bt2.index.filtered {
            bt2.index
                .insert_filtered(chunk_coords.to_vec(), chunk_addr, stored_len, filter_mask);
        } else {
            bt2.index.insert(chunk_coords.to_vec(), chunk_addr);
        }
        bt2.chunks_written += 1;

        Ok(())
    }

    /// Write multiple chunks in a batch, optionally compressing in parallel.
    ///
    /// `chunks` is a list of (chunk_idx, data) pairs for an EA-indexed dataset.
    pub fn write_chunks_batch(&self, ds_index: usize, chunks: &[(u64, &[u8])]) -> IoResult<()> {
        let ds = self.ds(ds_index);
        let _op = ds.op.lock();
        self.flush_append_buffer(ds_index)?;
        self.write_chunks_batch_inner(ds_index, chunks)
    }

    /// [`Self::write_chunks_batch`] body; the caller holds the dataset's op
    /// lock or the writer exclusively.
    pub(crate) fn write_chunks_batch_inner(
        &self,
        ds_index: usize,
        chunks: &[(u64, &[u8])],
    ) -> IoResult<()> {
        #[cfg(feature = "parallel")]
        {
            // If filter pipeline is set, compress all chunks in parallel.
            // Clone the pipeline out under a brief slot guard so the parallel
            // compression below runs off the lock.
            let pipeline = self.ds(ds_index).lock().filter_pipeline.clone();
            if let Some(ref pipeline) = pipeline {
                let chunk_data: Vec<&[u8]> = chunks.iter().map(|&(_, d)| d).collect();
                // Propagate a filter error rather than storing raw bytes under a
                // filter_mask that claims the pipeline ran (see
                // apply_filters_parallel). Ok reaching here means every chunk
                // compressed fully, so filter_mask = 0 is truthful.
                let compressed = filter::apply_filters_parallel(pipeline, &chunk_data)?;
                for ((idx, _), compressed_data) in chunks.iter().zip(compressed.iter()) {
                    self.write_compressed_chunk_inner(ds_index, *idx, compressed_data, 0)?;
                }
                return Ok(());
            }
        }
        // Fallback: sequential
        for (idx, data) in chunks {
            self.write_chunk_inner(ds_index, *idx, data)?;
        }
        Ok(())
    }

    /// Write multiple fixed-array chunks in a batch, compressing them in
    /// parallel when a filter pipeline is set and the `parallel` feature is on.
    ///
    /// The fixed-array analogue of [`write_chunks_batch`](Self::write_chunks_batch):
    /// chunks are addressed by grid coordinates rather than a linear index.
    /// `record_fixed_array_chunk` writes already-compressed bytes verbatim, so
    /// the parallel compressor is the only place a filter runs. Falls back to
    /// per-chunk [`write_chunk_fixed_array`](Self::write_chunk_fixed_array) when
    /// unfiltered or when `parallel` is off.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(crate) fn write_chunks_fixed_array_batch_inner(
        &self,
        ds_index: usize,
        chunks: &[(&[u64], &[u8])],
    ) -> IoResult<()> {
        #[cfg(feature = "parallel")]
        {
            // Clone the pipeline out under a brief slot guard so the parallel
            // compression below runs off the lock.
            let pipeline = self.ds(ds_index).lock().filter_pipeline.clone();
            if let Some(ref pipeline) = pipeline {
                let chunk_data: Vec<&[u8]> = chunks.iter().map(|&(_, d)| d).collect();
                // Same single owner as the EA batch: apply_filters_parallel
                // propagates a filter error instead of storing raw bytes under a
                // filter_mask that claims the pipeline ran. Ok here means every
                // chunk compressed fully, so filter_mask = 0 is truthful.
                let compressed = filter::apply_filters_parallel(pipeline, &chunk_data)?;
                for ((coords, _), compressed_data) in chunks.iter().zip(compressed.iter()) {
                    self.record_fixed_array_chunk(ds_index, coords, compressed_data, 0)?;
                }
                return Ok(());
            }
        }
        // Fallback: sequential (write_chunk_fixed_array_inner compresses per
        // chunk).
        for (coords, data) in chunks {
            self.write_chunk_fixed_array_inner(ds_index, coords, data)?;
        }
        Ok(())
    }

    /// Write a pre-filtered chunk verbatim to an EA-indexed dataset, recording
    /// the caller-supplied `filter_mask`.
    ///
    /// The bytes are stored exactly as given (no filter pipeline is run); this
    /// is the extensible-array half of the HDF5 "direct chunk write"
    /// (`H5Dwrite_chunk`) operation. `filter_mask` is a bitfield: bit *i* set
    /// means filter *i* of the pipeline was **not** applied to this chunk and
    /// must be skipped on read; pass 0 when the full pipeline was applied
    /// upstream.
    ///
    /// Requires a filtered dataset — only the filtered EA entry carries the
    /// size+mask slot. An unfiltered dataset has nowhere to record either.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(crate) fn write_compressed_chunk_inner(
        &self,
        index: usize,
        chunk_idx: u64,
        compressed_data: &[u8],
        filter_mask: u32,
    ) -> IoResult<()> {
        if self.ds(index).lock().filter_pipeline.is_none() {
            return Err(crate::io::IoError::InvalidState(
                "write_compressed_chunk requires a filtered dataset (no slot for \
                 a compressed size or filter mask on an unfiltered chunk index)"
                    .into(),
            ));
        }
        self.record_ea_chunk(index, chunk_idx, compressed_data, filter_mask)
    }

    /// Extend the dimensions of a chunked dataset.
    pub fn extend_dataset(&self, index: usize, new_dims: &[u64]) -> IoResult<()> {
        let ds = self.ds(index);
        let _op = ds.op.lock();
        self.extend_dataset_inner(index, new_dims)
    }

    /// [`Self::extend_dataset`] body; the caller holds the dataset's op lock
    /// or the writer exclusively.
    pub(crate) fn extend_dataset_inner(&self, index: usize, new_dims: &[u64]) -> IoResult<()> {
        let ds = self.ds(index);
        let m = ds.lock();
        if !m.is_chunked() {
            return Err(crate::io::IoError::InvalidState(
                "can only extend chunked datasets".into(),
            ));
        }
        if new_dims.len() != m.dataspace.dims.len() {
            return Err(crate::io::IoError::InvalidState(format!(
                "extend_dataset rank mismatch: dataset has {} dimensions, got {}",
                m.dataspace.dims.len(),
                new_dims.len()
            )));
        }
        // The chunk index and append buffers assume the logical size only
        // grows; shrinking below already-written data desynchronizes them.
        for (d, (&new, &cur)) in new_dims.iter().zip(&m.dataspace.dims).enumerate() {
            if new < cur {
                return Err(crate::io::IoError::InvalidState(format!(
                    "extend_dataset cannot shrink dimension {d} from {cur} to {new}"
                )));
            }
            // An absent maximum shape means the shape is fixed (libhdf5
            // defaults maxdims to dims at creation), so any growth exceeds it.
            match m.dataspace.max_dims {
                Some(ref max) if new > max[d] => {
                    return Err(crate::io::IoError::InvalidState(format!(
                        "extend_dataset dimension {d} ({new}) exceeds the maximum {}",
                        max[d]
                    )));
                }
                None if new > cur => {
                    return Err(crate::io::IoError::InvalidState(format!(
                        "extend_dataset dimension {d} ({new}) exceeds the maximum {cur}: \
                         a dataset without a stored maximum shape is fixed at its extent"
                    )));
                }
                _ => {}
            }
        }
        drop(m);
        self.flush_append_buffer_for_extent(index, new_dims)?;
        let mut m = ds.lock();
        if m.dataspace.dims != new_dims {
            m.dataspace.dims = new_dims.to_vec();
            m.extent_dirty = true;
        }
        Ok(())
    }

    /// The buffered rows are as wide as the extent they were buffered under,
    /// and a shrink can cut into them.
    fn flush_append_buffer_for_extent(&self, index: usize, new_dims: &[u64]) -> IoResult<()> {
        let stranded = {
            let ds = self.ds(index);
            let m = ds.lock();
            m.append.as_ref().is_some_and(|b| {
                new_dims[1..] != m.dataspace.dims[1..] || new_dims[0] < b.base + b.frames
            })
        };
        if stranded {
            self.flush_append_buffer(index)
        } else {
            Ok(())
        }
    }

    /// Set the logical extent of a chunked dataset, growing **or shrinking**
    /// any dimension (unlike [`extend_dataset`](Self::extend_dataset), which
    /// only grows).
    ///
    /// A shrink prunes the stored chunks the way libhdf5's
    /// `H5D__chunk_prune_by_extent` (H5Dchunk.c) does: a chunk entirely
    /// beyond the new extent leaves the chunk index and its block is freed
    /// for reuse (kept under SWMR, where a live reader may still hold its
    /// address — the rule `H5Dearray.c` applies in `idx_remove`), and a
    /// chunk the new extent cuts through has its out-of-extent region
    /// overwritten with the fill value, so growing the extent back exposes
    /// fill values rather than the stale data.
    pub fn set_dataset_extent(&self, index: usize, new_dims: &[u64]) -> IoResult<()> {
        let ds = self.ds(index);
        let _op = ds.op.lock();
        let old_dims = {
            let m = ds.lock();
            if !m.is_chunked() {
                return Err(crate::io::IoError::InvalidState(
                    "can only set the extent of chunked datasets".into(),
                ));
            }
            if new_dims.len() != m.dataspace.dims.len() {
                return Err(crate::io::IoError::InvalidState(format!(
                    "set_extent rank mismatch: dataset has {} dimensions, got {}",
                    m.dataspace.dims.len(),
                    new_dims.len()
                )));
            }
            // An absent maximum shape means the shape is fixed (libhdf5
            // defaults maxdims to dims at creation), so growth is bounded by
            // the extent.
            match m.dataspace.max_dims {
                Some(ref max) => {
                    for (d, (&new, &mx)) in new_dims.iter().zip(max).enumerate() {
                        if new > mx {
                            return Err(crate::io::IoError::InvalidState(format!(
                                "set_extent dimension {d} ({new}) exceeds the maximum {mx}"
                            )));
                        }
                    }
                }
                None => {
                    for (d, (&new, &cur)) in new_dims.iter().zip(&m.dataspace.dims).enumerate() {
                        if new > cur {
                            return Err(crate::io::IoError::InvalidState(format!(
                                "set_extent dimension {d} ({new}) exceeds the maximum {cur}: \
                                 a dataset without a stored maximum shape is fixed at its extent"
                            )));
                        }
                    }
                }
            }
            m.dataspace.dims.clone()
        };
        self.flush_append_buffer_for_extent(index, new_dims)?;
        // A shrink strands chunks; prune them (and refill the straddlers)
        // *before* the dims update — chunk addressing uses the
        // maximum-extent grid, which the update does not change, and the
        // helpers re-lock the slot themselves.
        if new_dims.iter().zip(&old_dims).any(|(&n, &o)| n < o) {
            self.prune_chunks_beyond(index, new_dims)?;
        }
        let mut m = ds.lock();
        if m.dataspace.dims != new_dims {
            m.dataspace.dims = new_dims.to_vec();
            m.extent_dirty = true;
        }
        Ok(())
    }

    /// Remove and refill the chunks a shrink to `new_dims` strands — the
    /// libhdf5 `H5D__chunk_prune_by_extent` behavior. A chunk entirely
    /// beyond the new extent leaves the index and its block is freed (kept
    /// under SWMR, where a live reader may still hold its address); a chunk
    /// the extent cuts through gets its out-of-extent region refilled with
    /// the fill value, so a later regrow reads fill, not stale elements.
    ///
    /// Runs *before* the dims update: the index grid chunks are addressed in
    /// comes from the maximum extent, which a shrink never changes, so every
    /// stored entry still resolves. The caller holds the dataset's op lock.
    fn prune_chunks_beyond(&self, index: usize, new_dims: &[u64]) -> IoResult<()> {
        let geo = self.chunk_geometry(index)?;
        // A vlen dataset's elements are global-heap IDs: the pruned chunks
        // still reference live heap objects, so the walkers read each dead
        // chunk's bytes before freeing its block and the heap objects are
        // released here — otherwise every shrink strands its strings in the
        // file. `release_vlen_references` is a SWMR no-op, so the reads are
        // skipped under SWMR too.
        let collect_refs = !self.swmr_active && {
            let ds = self.ds(index);
            let m = ds.lock();
            matches!(
                m.datatype,
                DatatypeMessage::VarLenString { .. } | DatatypeMessage::VarLenSequence { .. }
            )
        };
        let (straddlers, dead_refs) = match geo.kind {
            ChunkIndexKind::ExtensibleArray => {
                self.prune_ea_chunks(index, &geo, new_dims, collect_refs)?
            }
            ChunkIndexKind::FixedArray => {
                self.prune_fa_chunks(index, &geo, new_dims, collect_refs)?
            }
            ChunkIndexKind::BtreeV2 => {
                self.prune_bt2_chunks(index, &geo, new_dims, collect_refs)?
            }
            // Removing a chunk from the implicit index is
            // `H5D__none_idx_remove`: a no-op, because the chunk's space is
            // the dataset's space and stays allocated either way. Only the
            // straddlers matter, and they are refilled by the caller.
            ChunkIndexKind::Implicit => (self.implicit_straddlers(&geo, new_dims)?, Vec::new()),
            // A single-chunk index has no per-chunk remove either — its one
            // chunk's address lives in the layout message, not an index
            // structure, and stays exactly where it is; a shrink only ever
            // straddles that one chunk (`H5D__single_idx_remove` is likewise
            // a no-op).
            ChunkIndexKind::SingleChunk => (self.implicit_straddlers(&geo, new_dims)?, Vec::new()),
            ChunkIndexKind::BtreeV1 => {
                self.prune_btree_v1_chunks(index, &geo, new_dims, collect_refs)?
            }
        };
        if !dead_refs.is_empty() {
            self.release_vlen_references(&dead_refs)?;
        }
        // Whole-chunk read-modify-write per straddler: an unfiltered chunk
        // rewrites in place, a filtered one re-places through `place_chunk`.
        let chunk_bytes = geo.chunk_bytes() as usize;
        for coords in straddlers {
            let Some(mut data) = self.read_chunk_at_coords(index, &coords)? else {
                continue;
            };
            let fill = self.new_chunk_buffer(index, chunk_bytes);
            let replaced = refill_chunk_beyond_extent(
                &mut data,
                &fill,
                &coords,
                &geo.chunk_dims,
                new_dims,
                geo.element_size as usize,
            );
            // Release before the write-back: a filtered straddler re-places
            // its block, and freed heap space must be visible to that
            // allocation (free-before-alloc, as everywhere else).
            if collect_refs && !replaced.is_empty() {
                self.release_vlen_references(&replaced)?;
            }
            self.write_chunk_at_coords(index, &coords, &data)?;
        }
        Ok(())
    }

    /// Extensible-array half of [`prune_chunks_beyond`](Self::prune_chunks_beyond):
    /// walk every slot the array has ever set, free and clear the entries of
    /// chunks entirely beyond `new_dims`, and return the grid coordinates of
    /// the chunks that straddle it, plus — when `collect_refs` — the dead
    /// chunks' element bytes so the caller can release their heap objects.
    fn prune_ea_chunks(
        &self,
        index: usize,
        geo: &ChunkGeometry,
        new_dims: &[u64],
        collect_refs: bool,
    ) -> IoResult<(Vec<Vec<u64>>, Vec<u8>)> {
        let ds = self.ds(index);
        // One slot guard for the whole walk, the `record_ea_chunk` pattern:
        // `self.handle`/`self.allocator`/`self.ctx` are disjoint fields.
        let mut m = ds.lock();
        let pipeline = m.filter_pipeline.clone();
        let chunk_bytes = geo.chunk_bytes();
        let c = m.chunked.as_mut().unwrap();
        c.unflushed = true;
        let k = EaCodec::new(c, geo.element_size)?;
        let max_idx = c.ea_header.max_idx_set;
        let mut straddlers = Vec::new();
        let mut dead_refs = Vec::new();

        // Collect (when asked) and free the chunk a defined entry names.
        let release = |e: FilteredChunkEntry, dead_refs: &mut Vec<u8>| -> IoResult<()> {
            if collect_refs {
                if let Some(bytes) = self.read_chunk_block(
                    pipeline.as_ref(),
                    e.addr,
                    e.nbytes,
                    e.filter_mask,
                    chunk_bytes,
                )? {
                    dead_refs.extend_from_slice(&bytes);
                }
            }
            if !self.swmr_active {
                self.allocator
                    .free(e.addr, e.nbytes, FreeSpaceClass::RawData);
            }
            Ok(())
        };
        let coords_of = |slot: u64| {
            crate::io::chunk_grid::coords_of(
                &geo.dims,
                geo.max_dims.as_deref(),
                &geo.chunk_dims,
                slot,
            )
        };

        let mut slot = 0u64;
        while slot < max_idx {
            let coords = coords_of(slot)?;
            if !chunk_outside_extent(&coords, &geo.chunk_dims, new_dims) {
                if chunk_straddles_extent(&coords, &geo.chunk_dims, new_dims) {
                    straddlers.push(coords);
                }
                slot += 1;
                continue;
            }
            match self.ea_slot(c, &k, slot, false)? {
                EaSlot::Index(elem) => {
                    if k.filtered {
                        let fiblk = c.filt_iblk.as_mut().unwrap();
                        let e = fiblk.elements[elem];
                        if e.addr != UNDEF_ADDR {
                            release(e, &mut dead_refs)?;
                            fiblk.elements[elem] = FilteredChunkEntry::undef();
                        }
                    } else {
                        let a = c.ea_iblk.elements[elem];
                        if a != UNDEF_ADDR {
                            release(k.unfiltered_entry(a), &mut dead_refs)?;
                            c.ea_iblk.elements[elem] = UNDEF_ADDR;
                        }
                    }
                    slot += 1;
                }
                // Nothing in the range was ever written, so it holds neither
                // a chunk to free nor a straddler to clear.
                EaSlot::Absent { end } => slot = end,
                // Take the rest of the block in one pass, then write it back
                // once if an entry was cleared.
                EaSlot::Block {
                    addr,
                    block,
                    nelmts,
                    offset,
                } => {
                    let first = slot - offset as u64;
                    let end = (first + nelmts as u64).min(max_idx);
                    let mut entries = self.read_ea_entries(c, &k, addr, block, nelmts)?;
                    let mut dirty = false;
                    for s in slot..end {
                        let coords = coords_of(s)?;
                        if !chunk_outside_extent(&coords, &geo.chunk_dims, new_dims) {
                            if chunk_straddles_extent(&coords, &geo.chunk_dims, new_dims) {
                                straddlers.push(coords);
                            }
                            continue;
                        }
                        let e = &mut entries[(s - first) as usize];
                        if e.addr != UNDEF_ADDR {
                            release(*e, &mut dead_refs)?;
                            *e = FilteredChunkEntry::undef();
                            dirty = true;
                        }
                    }
                    if dirty {
                        self.write_ea_entries(c, &k, addr, block, &entries)?;
                    }
                    slot = end;
                }
            }
        }
        Ok((straddlers, dead_refs))
    }

    /// Fixed-array half of [`prune_chunks_beyond`](Self::prune_chunks_beyond):
    /// the whole element array is in memory and flushed at close, so
    /// clearing an entry is pure bookkeeping.
    fn prune_fa_chunks(
        &self,
        index: usize,
        geo: &ChunkGeometry,
        new_dims: &[u64],
        collect_refs: bool,
    ) -> IoResult<(Vec<Vec<u64>>, Vec<u8>)> {
        let ds = self.ds(index);
        let mut m = ds.lock();
        let is_filtered = m.filter_pipeline.is_some();
        let pipeline = m.filter_pipeline.clone();
        let chunk_bytes = geo.chunk_bytes();
        let mut straddlers = Vec::new();
        let mut dead_refs = Vec::new();
        let fa = m.fixed_array.as_mut().unwrap();
        fa.unflushed = true;
        let nslots = if is_filtered {
            fa.fa_dblk.filtered_elements.len()
        } else {
            fa.fa_dblk.elements.len()
        };
        for lidx in 0..nslots {
            let (addr, stored, mask) = if is_filtered {
                let e = &fa.fa_dblk.filtered_elements[lidx];
                (e.address, e.chunk_size, e.filter_mask)
            } else {
                (fa.fa_dblk.elements[lidx], chunk_bytes, 0)
            };
            if addr == UNDEF_ADDR {
                continue;
            }
            let coords = crate::io::chunk_grid::coords_of(
                &geo.dims,
                geo.max_dims.as_deref(),
                &geo.chunk_dims,
                lidx as u64,
            )?;
            if chunk_outside_extent(&coords, &geo.chunk_dims, new_dims) {
                if collect_refs {
                    if let Some(bytes) =
                        self.read_chunk_block(pipeline.as_ref(), addr, stored, mask, chunk_bytes)?
                    {
                        dead_refs.extend_from_slice(&bytes);
                    }
                }
                if !self.swmr_active {
                    self.allocator.free(addr, stored, FreeSpaceClass::RawData);
                }
                if is_filtered {
                    fa.fa_dblk.filtered_elements[lidx] = FixedArrayFilteredChunkElement {
                        address: UNDEF_ADDR,
                        chunk_size: 0,
                        filter_mask: 0,
                    };
                } else {
                    fa.fa_dblk.elements[lidx] = UNDEF_ADDR;
                }
            } else if chunk_straddles_extent(&coords, &geo.chunk_dims, new_dims) {
                straddlers.push(coords);
            }
        }
        Ok((straddlers, dead_refs))
    }

    /// Implicit half of [`prune_chunks_beyond`](Self::prune_chunks_beyond):
    /// the grid coordinates of the chunks a shrink to `new_dims` cuts
    /// through. Nothing is freed or cleared — this index has no per-chunk
    /// state to clear and no per-chunk block to free — so the chunks wholly
    /// beyond the extent keep their bytes, exactly as `H5D__none_idx_remove`
    /// leaves them. That also means their elements stay reachable, so a
    /// variable-length dataset's heap objects must *not* be released here.
    fn implicit_straddlers(
        &self,
        geo: &ChunkGeometry,
        new_dims: &[u64],
    ) -> IoResult<Vec<Vec<u64>>> {
        let mut nchunks: u64 = 1;
        for g in
            crate::io::chunk_grid::index_grid(&geo.dims, geo.max_dims.as_deref(), &geo.chunk_dims)?
        {
            nchunks = nchunks.checked_mul(g).ok_or_else(|| {
                crate::io::IoError::InvalidState("chunk count overflows u64".into())
            })?;
        }
        let mut straddlers = Vec::new();
        for lidx in 0..nchunks {
            let coords = crate::io::chunk_grid::coords_of(
                &geo.dims,
                geo.max_dims.as_deref(),
                &geo.chunk_dims,
                lidx,
            )?;
            if chunk_straddles_extent(&coords, &geo.chunk_dims, new_dims) {
                straddlers.push(coords);
            }
        }
        Ok(straddlers)
    }

    /// V2-B-tree half of [`prune_chunks_beyond`](Self::prune_chunks_beyond):
    /// drop the records of chunks beyond the extent — the next flush
    /// re-serializes the smaller tree over the node pool and releases the
    /// surplus node blocks.
    fn prune_bt2_chunks(
        &self,
        index: usize,
        geo: &ChunkGeometry,
        new_dims: &[u64],
        collect_refs: bool,
    ) -> IoResult<(Vec<Vec<u64>>, Vec<u8>)> {
        let ds = self.ds(index);
        let mut m = ds.lock();
        let pipeline = m.filter_pipeline.clone();
        let chunk_bytes = geo.chunk_bytes();
        let swmr = self.swmr_active;
        let mut straddlers = Vec::new();
        let mut dead_refs = Vec::new();
        let bt2 = m.btree_v2.as_mut().unwrap();
        bt2.unflushed = true;
        if bt2.index.filtered {
            let records = std::mem::take(&mut bt2.index.filtered_records);
            let mut kept = Vec::with_capacity(records.len());
            for r in records {
                if chunk_outside_extent(&r.scaled_offsets, &geo.chunk_dims, new_dims) {
                    if collect_refs {
                        if let Some(bytes) = self.read_chunk_block(
                            pipeline.as_ref(),
                            r.chunk_address,
                            r.chunk_size,
                            r.filter_mask,
                            chunk_bytes,
                        )? {
                            dead_refs.extend_from_slice(&bytes);
                        }
                    }
                    if !swmr {
                        self.allocator
                            .free(r.chunk_address, r.chunk_size, FreeSpaceClass::RawData);
                    }
                } else {
                    if chunk_straddles_extent(&r.scaled_offsets, &geo.chunk_dims, new_dims) {
                        straddlers.push(r.scaled_offsets.clone());
                    }
                    kept.push(r);
                }
            }
            bt2.index.filtered_records = kept;
        } else {
            let records = std::mem::take(&mut bt2.index.records);
            let mut kept = Vec::with_capacity(records.len());
            for r in records {
                if chunk_outside_extent(&r.scaled_offsets, &geo.chunk_dims, new_dims) {
                    if collect_refs {
                        if let Some(bytes) = self.read_chunk_block(
                            pipeline.as_ref(),
                            r.chunk_address,
                            chunk_bytes,
                            0,
                            chunk_bytes,
                        )? {
                            dead_refs.extend_from_slice(&bytes);
                        }
                    }
                    if !swmr {
                        self.allocator
                            .free(r.chunk_address, chunk_bytes, FreeSpaceClass::RawData);
                    }
                } else {
                    if chunk_straddles_extent(&r.scaled_offsets, &geo.chunk_dims, new_dims) {
                        straddlers.push(r.scaled_offsets.clone());
                    }
                    kept.push(r);
                }
            }
            bt2.index.records = kept;
        }
        Ok((straddlers, dead_refs))
    }

    /// Version-1-B-tree half of [`prune_chunks_beyond`](Self::prune_chunks_beyond):
    /// drop the records of chunks beyond the extent — the next flush
    /// re-serializes the smaller tree over the node pool and releases the
    /// surplus node blocks.
    fn prune_btree_v1_chunks(
        &self,
        index: usize,
        geo: &ChunkGeometry,
        new_dims: &[u64],
        collect_refs: bool,
    ) -> IoResult<(Vec<Vec<u64>>, Vec<u8>)> {
        let ds = self.ds(index);
        let mut m = ds.lock();
        let pipeline = m.filter_pipeline.clone();
        let swmr = self.swmr_active;
        let mut straddlers = Vec::new();
        let mut dead_refs = Vec::new();
        let bt1 = m.btree_v1.as_mut().unwrap();
        bt1.unflushed = true;
        let records = std::mem::take(&mut bt1.records);
        let mut kept = Vec::with_capacity(records.len());
        for r in records {
            if chunk_outside_extent(&r.scaled, &geo.chunk_dims, new_dims) {
                if collect_refs {
                    if let Some(bytes) = self.read_chunk_block(
                        pipeline.as_ref(),
                        r.address,
                        r.nbytes as u64,
                        r.filter_mask,
                        geo.chunk_bytes(),
                    )? {
                        dead_refs.extend_from_slice(&bytes);
                    }
                }
                if !swmr {
                    self.allocator
                        .free(r.address, r.nbytes as u64, FreeSpaceClass::RawData);
                }
            } else {
                if chunk_straddles_extent(&r.scaled, &geo.chunk_dims, new_dims) {
                    straddlers.push(r.scaled.clone());
                }
                kept.push(r);
            }
        }
        m.btree_v1.as_mut().unwrap().records = kept;
        Ok((straddlers, dead_refs))
    }

    /// Flush a chunked dataset's index structures to disk (durable).
    ///
    /// Writes the index blocks and issues an `fdatasync` so the data is
    /// durable — the guarantee SWMR readers and standalone callers rely on.
    pub fn flush_dataset(&self, index: usize) -> IoResult<()> {
        let ds = self.ds(index);
        let _op = ds.op.lock();
        self.flush_dataset_synced(index, true)
    }

    /// Flush a chunked dataset's index structures, syncing only if `sync`.
    ///
    /// `finalize` threads its own durability choice here so that a
    /// [`close_no_sync`](Self::close_no_sync) skips this per-dataset
    /// `sync_data` too — otherwise gating only the final `sync_all` would
    /// leave one `fdatasync` per indexed dataset and defeat the fast close.
    fn flush_dataset_synced(&self, index: usize, sync: bool) -> IoResult<()> {
        // Hold one slot guard for the whole method; `self.handle`/`self.ctx`/
        // `self.allocator` below touch disjoint fields.
        let ds = self.ds(index);
        let mut m = ds.lock();
        match m.index_unflushed() {
            None => return Ok(()),
            Some(false) => {
                if sync {
                    self.handle.sync_data()?;
                }
                return Ok(());
            }
            Some(true) => {}
        }

        // EA-indexed dataset
        if let Some(ref mut chunked) = m.chunked {
            // Children before parents: the data block's entries and the
            // super block before the index block that leads a reader to them.
            self.flush_ea(chunked)?;
            if let Some(ref fiblk) = chunked.filt_iblk {
                // Filtered EA
                let iblk_encoded = fiblk.encode(&self.ctx, chunked.chunk_size_len);
                self.handle.write_at(chunked.ea_iblk_addr, &iblk_encoded)?;
            } else {
                // Unfiltered EA
                let iblk_encoded = chunked.ea_iblk.encode(&self.ctx);
                self.handle.write_at(chunked.ea_iblk_addr, &iblk_encoded)?;
            }
            let hdr_encoded = chunked.ea_header.encode(&self.ctx);
            self.handle.write_at(chunked.ea_header_addr, &hdr_encoded)?;
            chunked.unflushed = false;
            if sync {
                self.handle.sync_data()?;
            }
            return Ok(());
        }

        // Fixed-array-indexed dataset
        if let Some(ref fa) = m.fixed_array {
            let dblk_encoded = encode_fixed_array_dblk(&self.ctx, &fa.fa_header, &fa.fa_dblk);
            self.handle.write_at(fa.fa_dblk_addr, &dblk_encoded)?;
            let hdr_encoded = fa.fa_header.encode(&self.ctx);
            self.handle.write_at(fa.fa_header_addr, &hdr_encoded)?;
            m.fixed_array.as_mut().unwrap().unflushed = false;
            if sync {
                self.handle.sync_data()?;
            }
            return Ok(());
        }

        // BT2-indexed dataset
        if let Some(ref bt2) = m.btree_v2 {
            // Bulk-load the index and lay it out copy-on-write: unchanged
            // nodes keep their blocks, changed ones go to fresh blocks, and the
            // header is written last, so a reader holding the previous header
            // walks an intact tree throughout.
            let tree = bt2.index.build_tree(&self.ctx);
            let node_size = tree.node_size as u64;
            let placed = tree.place(&self.ctx, &bt2.nodes, &mut || {
                self.allocator.allocate(node_size, FreeSpaceClass::Metadata)
            });
            let written = placed.writes.iter().try_for_each(|&i| {
                let node = &placed.nodes[i];
                self.handle.write_at(node.addr, &node.image)
            });
            if let Err(e) = written {
                // No header names the fresh blocks yet.
                for &i in &placed.writes {
                    self.allocator
                        .free(placed.nodes[i].addr, node_size, FreeSpaceClass::Metadata);
                }
                return Err(e.into());
            }

            // The root is the last node the bulk load emits.
            let root_addr = placed.nodes.last().map_or(UNDEF_ADDR, |n| n.addr);
            let hdr_encoded = tree.header(root_addr).encode(&self.ctx);
            // A failed header write may still have landed, so the fresh blocks
            // stay allocated and `nodes` keeps naming the previous tree.
            self.handle.write_at(bt2.bt2_header_addr, &hdr_encoded)?;

            // Under SWMR a reader may still be walking the tree the previous
            // header named, so its blocks stay out of the free list — as in
            // libhdf5, whose shadowed nodes are never freed
            // (`H5B2__shadow_leaf`) — the same rule `place_chunk` applies to
            // a relocated chunk.
            if !self.swmr_active {
                for &addr in &placed.superseded {
                    self.allocator
                        .free(addr, node_size, FreeSpaceClass::Metadata);
                }
            }
            let bt2 = m.btree_v2.as_mut().unwrap();
            bt2.nodes = placed.nodes;
            bt2.unflushed = false;

            if sync {
                self.handle.sync_data()?;
            }
            return Ok(());
        }

        // Version-1-B-tree-indexed dataset
        if let Some(ref bt1) = m.btree_v1 {
            // Bulk-loaded over a block pool: every node of a v1 tree is the
            // width its "K" value gives, so a block stays usable however the
            // tree reshapes, and only the shortfall is ever allocated.
            let element_size = m.datatype.element_size() as u64;
            let tree = bt1.build_tree(element_size, self.ctx.sizeof_addr as usize);
            let node_size = tree.node_size() as u64;
            let mut node_addrs = bt1.node_addrs.clone();
            while node_addrs.len() < tree.node_count() {
                node_addrs.push(self.allocator.allocate(node_size, FreeSpaceClass::Metadata));
            }
            // Rewritten in place and the surplus released straight away,
            // where the v2 B-tree goes copy-on-write for a live SWMR reader:
            // this index lives only in a classic file, which `start_swmr`
            // refuses outright (and upstream says the same in
            // `H5D_COPS_BTREE`).
            for addr in node_addrs.split_off(tree.node_count()) {
                self.allocator
                    .free(addr, node_size, FreeSpaceClass::Metadata);
            }
            for (image, &addr) in tree.encode(&node_addrs)?.iter().zip(&node_addrs) {
                self.handle.write_at(addr, image)?;
            }
            // The root is the last node the bulk load emits, and is undefined
            // while the dataset has no chunks — what the version-3 data
            // layout message then carries, exactly as libhdf5 leaves it.
            let root_addr = tree.root_address(&node_addrs);
            let bt1 = m.btree_v1.as_mut().unwrap();
            bt1.node_addrs = node_addrs;
            bt1.root_addr = root_addr;
            bt1.unflushed = false;

            if sync {
                self.handle.sync_data()?;
            }
            return Ok(());
        }

        Ok(())
    }

    /// Whether a virtual source of dataset `index` can be this file, so its
    /// live read has to see every dataset. A printf name counts, since any
    /// block can name this file, as does any existing search candidate rather
    /// than only the first: a dataset the view holds needlessly is never read.
    fn sources_may_be_this_file(&self, index: usize, access: &DatasetAccess) -> bool {
        let names: Vec<String> = self
            .ds(index)
            .lock()
            .virtual_storage
            .as_ref()
            .map(|v| {
                v.mappings
                    .iter()
                    .map(|m| m.source_file_name.clone())
                    .collect()
            })
            .unwrap_or_default();
        names.iter().any(|name| match parse_source_name(name) {
            Ok(parsed) if parsed.nsubs() == 0 => {
                let name = parsed.build(0);
                name == "."
                    || Hdf5Reader::vds_candidates(&self.path, &self.source_dir, access, &name)
                        .iter()
                        .any(|p| self.handle.is_open_at(&self.path, p))
            }
            _ => true,
        })
    }

    /// Writes only the members' buffered appends and chunk indexes; object
    /// headers stay unwritten until close. Each member's op lock and the heap
    /// lock are held across `read`: a write can move the index blocks it walks
    /// and a heap insert rewrites its collection in place.
    pub(crate) fn read_live<R, E: From<crate::io::IoError>>(
        &self,
        index: usize,
        access: &DatasetAccess,
        read: impl FnOnce(&Hdf5Reader, &str) -> Result<R, E>,
    ) -> Result<R, E> {
        let members: Vec<usize> = if self.sources_may_be_this_file(index, access) {
            (0..self.dataset_count()).collect()
        } else {
            vec![index]
        };
        let cells: Vec<DatasetRef> = members.iter().map(|&i| self.ds(i)).collect();
        let _ops: Vec<_> = cells.iter().map(|cell| cell.op.lock()).collect();

        let members: Vec<usize> = members
            .into_iter()
            .filter(|&i| !self.ds(i).lock().deleted)
            .collect();
        for &i in &members {
            self.flush_append_buffer(i)?;
            self.flush_dataset_synced(i, false)?;
        }
        let meta = self.stab_meta();
        let mut view = self
            .handle
            .read_only_view(self.allocator.eof())
            .map_err(crate::io::IoError::from)?;
        let datasets = members
            .iter()
            .map(|&i| self.live_dataset_messages(i, &mut view, &meta))
            .collect::<IoResult<Vec<_>>>()?;
        let name = {
            let ds = self.ds(index);
            let m = ds.lock();
            if m.deleted {
                return Err(crate::io::IoError::NotFound(m.name.clone()).into());
            }
            m.name.clone()
        };

        let file = self.live_file(meta, LiveObjects::default());
        let mut reader = Hdf5Reader::live_view(view, file, datasets)?;
        let _open = reader.apply_dataset_access(&name, access)?;
        let _heap = self.cwfs.lock();
        read(&reader, &name)
    }

    /// [`read_live`](Self::read_live) for what is not a dataset: the view
    /// holds no dataset, and of the groups and committed datatypes only
    /// `object`.
    pub(crate) fn read_live_object<R, E: From<crate::io::IoError>>(
        &self,
        object: LiveObject<'_>,
        read: impl FnOnce(&Hdf5Reader) -> Result<R, E>,
    ) -> Result<R, E> {
        let meta = self.stab_meta();
        let mut view = self
            .handle
            .read_only_view(self.allocator.eof())
            .map_err(crate::io::IoError::from)?;
        let mut objects = LiveObjects::default();
        match object {
            LiveObject::File => {}
            LiveObject::Group("/") => {
                objects.root_attributes = self.live_object_attributes(AttrScope::Root)?;
                objects.root_link_storage =
                    self.live_link_storage(LinkScope::Root, self.root_track_order.links);
            }
            LiveObject::Group(path) => {
                let gi = self.group_index(path)?;
                let links = self.grp(gi).lock().track_order.links;
                let key = path.trim_start_matches('/').to_string();
                objects.group_attributes.insert(
                    key.clone(),
                    self.live_object_attributes(AttrScope::Group(gi))?,
                );
                objects
                    .group_link_storage
                    .insert(key, self.live_link_storage(LinkScope::Group(gi), links));
            }
            LiveObject::NamedDatatype(path) => {
                let key = path.trim_start_matches('/');
                if let Some(info) = self.live_named_datatype(key, &mut view, &meta)? {
                    objects.datatypes.insert(key.to_string(), info);
                }
            }
        }
        let file = self.live_file(meta, objects);
        let reader = Hdf5Reader::live_view(view, file, Vec::new())?;
        let _heap = self.cwfs.lock();
        read(&reader)
    }

    fn live_file(&self, meta: FileMeta, objects: LiveObjects) -> LiveFile {
        LiveFile {
            path: self.path.clone(),
            source_dir: self.source_dir.clone(),
            locking: self.handle.lock_policy(),
            meta,
            superblock_version: self.superblock_version_for(0),
            object_paths: self.written_object_paths(),
            stamps: self.live_reference_stamps(),
            objects,
        }
    }

    /// What close will write for `scope`'s attributes, decided by the same
    /// predicates its header emission asks.
    fn live_object_attributes(&self, scope: AttrScope) -> IoResult<ObjectAttributes> {
        let attributes = self.live_attributes(scope)?;
        let storage = if self.attributes_need_dense(&attributes, self.attr_scope_format(scope)) {
            AttributeStorage::Dense
        } else {
            AttributeStorage::Compact
        };
        Ok(ObjectAttributes::from_entries(
            attributes,
            self.scope_attr_order(scope),
            storage,
        ))
    }

    /// The storage [`emit_links`](Self::emit_links) will give `scope`.
    fn live_link_storage(
        &self,
        scope: LinkScope,
        order: CreationOrder,
    ) -> (LinkStorage, CreationOrder) {
        if self.uses_symbol_table(scope, order) {
            return (LinkStorage::SymbolTable, CreationOrder::Untracked);
        }
        let storage = if self.links_need_dense(&self.group_links(scope, order)) {
            LinkStorage::Dense
        } else {
            LinkStorage::Compact
        };
        (storage, order)
    }

    /// A type this session committed is read from the header close will
    /// write for it; one a reopen carried is read from its header on disk.
    fn live_named_datatype(
        &self,
        path: &str,
        view: &mut FileHandle,
        meta: &FileMeta,
    ) -> IoResult<Option<CommittedDatatypeInfo>> {
        let path = self.canonical_dataset_path(path);
        let committed = self
            .committed_datatypes_vec()
            .iter()
            .position(|c| c.name == path && self.parent_alive(c.parent));
        if let Some(i) = committed {
            let header = self.build_committed_datatype_header(
                i,
                self.committed_datatype_refcount(i),
                self.committed_datatype_header_format(),
            );
            return Ok(Some(Hdf5Reader::committed_datatype(view, &header, meta)));
        }
        let preserved =
            self.preserved_links
                .lock()
                .iter()
                .find_map(|l| match (l.kind, &l.link.target) {
                    (PreservedKind::NamedDatatype, LinkTarget::Hard { address })
                        if self.parent_alive(l.parent)
                            && self.preserved_link_full_path(l) == path =>
                    {
                        Some(*address)
                    }
                    _ => None,
                });
        let Some(address) = preserved else {
            return Ok(None);
        };
        let header = crate::io::object_header_io::read_object_header_full(view, meta, address)?;
        Ok(Some(Hdf5Reader::committed_datatype(view, &header, meta)))
    }

    /// Each message goes through its header encoding and back, so a read here
    /// sees what a reader of the closed file will.
    fn live_dataset_messages(
        &self,
        index: usize,
        view: &mut FileHandle,
        meta: &FileMeta,
    ) -> IoResult<DatasetMessages> {
        let attributes = match self.kept_dataset_header(index) {
            Some(addr) => {
                let header =
                    crate::io::object_header_io::read_object_header_full(view, meta, addr)?;
                Some(crate::io::reader::collect_object_attributes(
                    view, &meta.ctx, &header,
                ))
            }
            None => None,
        };
        let ds = self.ds(index);
        let m = ds.lock();
        let format = m.read_format.unwrap_or_else(|| self.message_format());
        let own = |what: &str, e: crate::format::FormatError| {
            crate::io::IoError::InvalidState(format!(
                "dataset {:?}: its own {what} message does not decode: {e}",
                m.name
            ))
        };
        let (dataspace, _) =
            DataspaceMessage::decode(&m.dataspace.encode_for(&self.ctx, format), &self.ctx)
                .map_err(|e| own("dataspace", e))?;
        let (layout, _) =
            DataLayoutMessage::decode(&m.layout_message().encode(&self.ctx), &self.ctx)
                .map_err(|e| own("data layout", e))?;
        let (fill, _) = FillValueMessage::decode(&m.fill_value_message().encode_for(format))
            .map_err(|e| own("fill value", e))?;
        let filter_pipeline = match m.filter_pipeline.as_ref() {
            Some(p) if !p.filters.is_empty() => Some(
                FilterPipeline::decode(&p.encode_for(format))
                    .map_err(|e| own("filter pipeline", e))?
                    .0,
            ),
            _ => None,
        };
        let external_file_list = match m.external.as_ref() {
            Some(ext) => Some(
                ExternalFileListMessage::decode(&ext.message().encode(&self.ctx), &self.ctx)
                    .map_err(|e| own("external file list", e))?
                    .0,
            ),
            None => None,
        };
        let messages = DatasetMessages {
            name: m.name.clone(),
            object_header_address: m.obj_header_written_addr.unwrap_or(UNDEF_ADDR),
            datatype: m.datatype.clone(),
            dataspace,
            layout,
            filter_pipeline,
            fill,
            external_file_list,
            attributes: ObjectAttributes::default(),
        };
        drop(m);
        let attributes = match attributes {
            Some(attributes) => attributes,
            None => self.live_object_attributes(AttrScope::Dataset(index))?,
        };
        Ok(DatasetMessages {
            attributes,
            ..messages
        })
    }

    fn written_object_paths(&self) -> HashMap<u64, String> {
        let mut paths = HashMap::new();
        if let Some(&(root, _)) = self.superseded_root_header.first() {
            paths.insert(root, "/".to_string());
        }
        for grp in self.group_refs() {
            let g = grp.lock();
            if let (false, Some(addr)) = (g.deleted, g.obj_header_written_addr) {
                paths
                    .entry(addr)
                    .or_insert_with(|| format!("/{}", g.name.trim_start_matches('/')));
            }
        }
        for ds in self.dataset_refs() {
            let m = ds.lock();
            if let (false, Some(addr)) = (m.deleted, m.obj_header_written_addr) {
                paths.entry(addr).or_insert_with(|| format!("/{}", m.name));
            }
        }
        for l in self.preserved_links.lock().iter() {
            if let (PreservedKind::NamedDatatype, LinkTarget::Hard { address }) =
                (l.kind, &l.link.target)
            {
                if self.parent_alive(l.parent) {
                    paths
                        .entry(*address)
                        .or_insert_with(|| format!("/{}", self.preserved_link_full_path(l)));
                }
            }
        }
        paths
    }

    /// What close will stamp into this session's reference values, said in
    /// the addresses their targets have on disk now.
    fn live_reference_stamps(&self) -> ReferenceStamps {
        fn record(entry: &mut Stamps, target: &str, stamp: IoResult<Option<(u64, Vec<u8>)>>) {
            let Ok(patches) = entry else { return };
            match stamp {
                Ok(Some(patch)) => patches.push(patch),
                Ok(None) => {
                    *entry = Err(format!(
                        "it holds a reference to {target}, an object this write session \
                         created, whose address is written when the file is closed"
                    ))
                }
                Err(e) => *entry = Err(e.to_string()),
            }
        }

        let objects: Vec<(usize, u64, String)> = self
            .pending_object_references
            .lock()
            .iter()
            .map(|p| (p.dataset, p.element, p.target.clone()))
            .collect();
        let mut stamps = ReferenceStamps::default();
        for (dataset, element, target) in objects {
            let stamp = self.written_header_address(&target).and_then(|addr| {
                addr.map(|addr| {
                    let image = self.object_reference_image(dataset, addr)?;
                    Ok((element * image.len() as u64, image))
                })
                .transpose()
            });
            let name = self.ds(dataset).lock().name.clone();
            record(
                stamps.datasets.entry(name).or_insert(Ok(Vec::new())),
                &target,
                stamp,
            );
        }

        let heap: Vec<(u64, u16, usize, PendingHeapTarget)> = self
            .pending_heap_references
            .lock()
            .iter()
            .map(|p| (p.collection, p.index, p.token_offset, p.target.clone()))
            .collect();
        let sa = self.ctx.sizeof_addr as usize;
        for (collection, index, token_offset, target) in heap {
            let (path, addr) = match &target {
                PendingHeapTarget::Dataset(path) => (
                    path,
                    self.region_reference_target(path)
                        .map(|ds| self.ds(ds).lock().obj_header_written_addr),
                ),
                PendingHeapTarget::Object(path) => (path, self.written_header_address(path)),
            };
            let stamp = addr
                .map(|addr| addr.map(|a| (token_offset as u64, a.to_le_bytes()[..sa].to_vec())));
            record(
                stamps
                    .heap
                    .entry((collection, index))
                    .or_insert(Ok(Vec::new())),
                path,
                stamp,
            );
        }
        stamps
    }

    /// Finalize and close the file.
    ///
    /// Writes the dataset object headers, root group object header, and
    /// superblock. After this call the file is a valid HDF5 file.
    pub fn close(mut self) -> IoResult<()> {
        self.close_in_place()
    }

    /// [`close`](Self::close) for a holder that cannot give the writer up by
    /// value because it has a `Drop` of its own ([`SwmrWriter`]): the same
    /// one-shot commit, after which this writer's `Drop` is a no-op.
    ///
    /// [`SwmrWriter`]: crate::io::swmr::SwmrWriter
    pub(crate) fn close_in_place(&mut self) -> IoResult<()> {
        // Mark closed BEFORE finalizing: finalize writes external truth
        // (object headers + superblock) and must run exactly once. If we
        // finalized first and it failed, the `?` would return with `closed`
        // still false, and dropping `self` would re-run `finalize` a second
        // time over a half-written file (and print the "call close()" notice
        // the caller already heeded). Committing to the close path first makes
        // `Drop` (the only other finalize site) a no-op regardless of outcome,
        // so the error is reported exactly once via this `Result`.
        self.closed = true;
        self.finalize(true)
    }

    /// Finalize and close the file without a final `fsync`.
    ///
    /// Identical to [`close`](Self::close) — the same object headers and
    /// superblock are written, so on return the file is a complete, valid HDF5
    /// file readable by any process — except that the trailing `sync_all`
    /// (fsync) is skipped. The bytes are handed to the OS but are not
    /// guaranteed durable against power loss or an OS crash until the OS
    /// flushes its page cache; a normal process exit or a same-machine reader
    /// sees the full file regardless.
    ///
    /// This trades durability for speed: `sync_all` typically dominates close
    /// latency, so bulk writers that do not need crash durability (the file can
    /// be regenerated) can use this to avoid that cost. Use [`close`](Self::close)
    /// when durability matters. `Drop` always finalizes durably, so a writer
    /// finalized this way must reach `close_no_sync` explicitly.
    pub fn close_no_sync(mut self) -> IoResult<()> {
        // Same close-once discipline as `close`: commit to the close path
        // before finalizing so `Drop` cannot re-run `finalize` on failure.
        self.closed = true;
        self.finalize(false)
    }

    /// Provide mutable access to the underlying file handle.
    pub fn handle(&mut self) -> &mut FileHandle {
        &mut self.handle
    }

    /// The superblock version this file will be written with.
    ///
    /// `H5F__super_init` takes the oldest version that can describe the file
    /// and raises it to the one the file's library-version low bound implies:
    /// `super_vers = MAX(super_vers, HDF5_superblock_ver_bounds[low_bound])`,
    /// with the bounds table reading 0, 2, 3, 3, 3, 3, 3 for EARLIEST, V18,
    /// V110, V112, V114, V200, LATEST (H5Fsuper.c:68, :1128-1154). A file
    /// created at `H5F_LIBVER_EARLIEST` takes that bound's entry directly
    /// ([`SuperblockVersion::Chosen`], and the classic branch below) — version
    /// 0, or version 2 when the file carries shared messages, whose master
    /// table needs the superblock extension only a version-2 superblock has
    /// (H5Fsuper.c:1135). For every other file the bound is read back from
    /// what this crate writes:
    ///
    /// * The floor is `H5F_LIBVER_V18`, hence version 2. Every group such a
    ///   file holds is a link-message group, which libhdf5 only writes at a
    ///   low bound of V18 or newer (`use_at_least_v18`, H5Gobj.c:179), and
    ///   every object header in it is version 2, which `H5O_obj_ver_bounds`
    ///   likewise puts at V18 (H5Oint.c:125). A version-0 superblock over
    ///   this content would claim a file libhdf5 1.6 can read, and no libhdf5
    ///   writes that combination.
    /// * A chunked dataset — extensible array, fixed array or version-2
    ///   B-tree, all reached through a version-4 or -5 data layout message —
    ///   reads back as V110 (`H5O_layout_ver_bounds`, H5Dlayout.c:44), hence
    ///   version 3.
    /// * SWMR writes version 3 outright (H5Fsuper.c:1129).
    ///
    /// A file whose caller *named* a bound skips the read-back and takes that
    /// bound's row directly, so `V18` stays at version 2 however its chunked
    /// datasets are indexed — which is what libhdf5 does, the layout version
    /// being no input to `H5F__super_init` at all.
    ///
    /// None of that applies to a reopened file. `H5F__super_read` validates
    /// the version it finds and never recomputes one, so the version written
    /// back is the version read, whatever this session appends — see
    /// [`SuperblockVersion`].
    fn superblock_version_for(&self, flags: u8) -> u8 {
        let chosen = match self.superblock_version {
            SuperblockVersion::Existing(version) => return version,
            SuperblockVersion::Chosen(version) => version,
        };
        if self.is_legacy() {
            // A classic file keeps the version it was created at — 0, or 2
            // when its shared messages needed the extension. Nothing a session
            // can add reaches past that: its objects get symbol-table links,
            // its chunked datasets the version-1 B-tree behind a version-3
            // layout message, and the two features that would raise the bound
            // — SWMR and the 2.0 format — are refused where the caller asks
            // for them.
            return chosen;
        }
        let mut version = chosen
            .max(SUPERBLOCK_V2)
            .max(self.effective_libver().superblock_version());
        if self.swmr_active || flags & FLAG_SWMR_WRITE != 0 {
            version = version.max(SUPERBLOCK_V3);
        }
        version
    }

    /// The low bound a modern file this writer *created* is effectively
    /// written at: the one the caller named, or — with none named — the one
    /// its content reads back as. A reopened file never reaches here; its
    /// superblock version is not derived from its content at all.
    ///
    /// The read-back is what `superblock_version_for` needs and the field
    /// alone cannot give: this crate's default file names no bound, and the
    /// generation it writes is not one bound but two rows (see the `libver`
    /// field). The floor is `V18`, the oldest bound under which libhdf5 writes
    /// link-message groups (`use_at_least_v18`, H5Gobj.c:179) and version-2
    /// object headers (`H5O_obj_ver_bounds`, H5Oint.c:125), which is all such
    /// a file holds; a v1.10 chunk index in it raises that to `V110`, the
    /// oldest bound whose `H5O_layout_ver_bounds` row reaches the version-4
    /// layout message that index is written behind.
    fn effective_libver(&self) -> LibverBound {
        self.libver.unwrap_or_else(|| {
            if self.has_v110_chunk_index() {
                LibverBound::V110
            } else {
                LibverBound::V18
            }
        })
    }

    /// Whether any dataset still in the file is indexed by a v1.10 chunk
    /// index — the markers `build_dataset_header` turns into a version-4/5
    /// data layout message, and nothing else it can emit reaches that
    /// version.
    ///
    /// Not "is any dataset chunked": the version-1 B-tree is a chunk index
    /// that encodes as a *version-3* layout message, the version
    /// `H5O_layout_ver_bounds` gives the earliest bound, so a dataset using
    /// it asks nothing of the superblock.
    fn has_v110_chunk_index(&self) -> bool {
        self.dataset_refs().iter().any(|d| {
            let m = d.lock();
            !m.deleted
                && m.chunk_index_kind()
                    .is_some_and(|k| k != ChunkIndexKind::BtreeV1)
        })
    }

    /// Write the superblock at offset 0 with the given flags.
    ///
    /// Requires that the root group has already been written (via `finalize`
    /// or `finalize_for_swmr`).
    pub fn write_superblock(&mut self, flags: u8) -> IoResult<()> {
        let root_addr = self
            .root_group_addr
            .ok_or_else(|| crate::io::IoError::InvalidState("root group not yet written".into()))?;
        // The userblock this file was opened with. `H5F__super_read` prefers
        // the located address over this field, but `H5Pget_userblock` reports
        // it, so a rewrite that zeroed it would hide the block from every
        // reader that asks for its size.
        let base = self.handle.base();
        // The end of file is the one address in the superblock measured from
        // the start of the *file* rather than from the base: `H5F__super_read`
        // sets the EOA to `stored_eof - base_addr` (H5Fsuper.c:635) and calls
        // the file truncated when `eof + base_addr < stored_eof` (:573). The
        // allocator counts in the based space, so the userblock is added back.
        let eof = self.allocator.eof() + base;
        let version = self.superblock_version_for(flags);
        // Which of the two images is written follows the version, not the
        // generation: a classic file carrying shared messages is a version-2
        // superblock over version-1 messages and symbol-table groups
        // (H5Fsuper.c:1135), and only the version-2/3 image has the extension
        // address that table is reached through. Below version 2 the file is
        // always a classic one — the other branch floors at 2.
        if let Some(legacy) = self.legacy.as_deref().filter(|_| version < SUPERBLOCK_V2) {
            // Re-emitted, not rebuilt: the "K" ranks, the userblock size and
            // the driver info address are recorded nowhere else in the file,
            // and every node width in it is derived from the ranks. Only the
            // three things this session can have changed are recomputed.
            let root_stab = self
                .symbol_tables
                .written
                .lock()
                .get(&LinkScope::Root)
                .copied();
            let mut sb = legacy.superblock.clone();
            sb.version = version;
            sb.file_consistency_flags = flags as u32;
            sb.end_of_file_address = eof;
            sb.root_symbol_table_entry.obj_header_addr = root_addr;
            // `H5G__stab_valid` (H5Groot.c) reads this pair back and compares
            // it against the root header's Symbol Table message, repairing the
            // superblock when they disagree. Writing the pair that message now
            // names is what keeps the file from needing that repair. A root
            // that keeps its links in messages has no such pair and no entry
            // in `written`, and gets `H5G_NOTHING_CACHED` — what libhdf5
            // writes for the same root.
            sb.root_symbol_table_entry.cache = match root_stab {
                Some(s) => SymbolTableCache::SymbolTable {
                    btree_addr: s.btree_addr,
                    heap_addr: s.heap_addr,
                },
                None => SymbolTableCache::Nothing,
            };
            self.handle.write_at(0, &sb.encode())?;
            return Ok(());
        }
        let sb = SuperblockV2V3 {
            version,
            sizeof_offsets: self.ctx.sizeof_addr,
            sizeof_lengths: self.ctx.sizeof_size,
            file_consistency_flags: flags,
            base_address: base,
            // Whatever `write_superblock_extension` put there, which is the
            // only place an extension is written.
            superblock_extension_address: self.extension.addr.lock().unwrap_or(UNDEF_ADDR),
            end_of_file_address: eof,
            root_group_object_header_address: root_addr,
        };
        self.handle.write_at(0, &sb.encode())?;
        Ok(())
    }

    /// Re-write a dataset's object header in place (SWMR update).
    ///
    /// The header must have been written by `finalize_for_swmr`, and goes
    /// back over the same blocks: chunk 0 held to its block and the
    /// continuation chunk, when it has one, to its own. Only the dataspace
    /// dimensions are meant to change — attributes are the published set —
    /// and a header that no longer fits is refused rather than moved, since
    /// a reader holds its address.
    pub fn write_dataset_header_inplace(&mut self, index: usize) -> IoResult<()> {
        // Scope the slot guard: `build_dataset_header` re-locks the same slot.
        let placement = {
            let ds = self.ds(index);
            let m = ds.lock();
            HeaderPlacement::over(&m.obj_header_blocks).ok_or_else(|| {
                crate::io::IoError::InvalidState("dataset header not yet written".into())
            })?
        };

        let published = self
            .swmr_published_attrs
            .lock()
            .get(&AttrScope::Dataset(index))
            .cloned()
            .ok_or_else(|| {
                crate::io::IoError::InvalidState("dataset header not yet published".into())
            })?;
        let header = self.build_dataset_header_with(index, published)?;
        let nlink = self.object_link_count(HardLinkTarget::Dataset(index));
        let format = self.dataset_header_format(index);
        let images = self.encode_header_in(&header, nlink, format, &placement)?;
        let reserved = placement.blocks();
        let fits = images.len() == reserved.len()
            && images
                .iter()
                .zip(&reserved)
                .all(|((_, image), &(_, size))| image.len() as u64 == size);
        if !fits {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset header grew from {} to {} bytes; cannot rewrite in place",
                reserved.iter().map(|&(_, size)| size).sum::<u64>(),
                images.iter().map(|(_, image)| image.len()).sum::<usize>()
            )));
        }
        self.write_header_images(&images)?;
        // Only after the bytes are down: a failed write leaves the registry
        // describing the header the file still holds.
        self.ds(index).lock().header_written(nlink);
        Ok(())
    }

    /// Perform a full finalize for SWMR mode.
    ///
    /// This writes all dataset object headers, the root group header, and the
    /// superblock with SWMR flags, then releases the file lock. After this
    /// call, SWMR readers can open the file. Subsequent writes use in-place
    /// updates.
    pub fn finalize_for_swmr(&mut self) -> IoResult<()> {
        self.reject_swmr()?;
        // 0. Flush all chunked dataset index structures.
        for i in 0..self.dataset_count() {
            let is_indexed = {
                let ds = self.ds(i);
                let m = ds.lock();
                !m.deleted && m.is_chunked()
            };
            if is_indexed {
                self.flush_dataset(i)?;
            }
        }

        // 1. Allocate every object header (none for a dataset deleted before
        // start_swmr — its storage was freed at delete time). Same three
        // phases as the full finalize, and for the same reason: nothing a
        // header names can be laid out until every object has an address.
        let live: Vec<usize> = (0..self.dataset_count())
            .filter(|&i| !self.ds(i).lock().deleted)
            .collect();
        let kept = self.supersede_headers(&live);
        // Before any dataset header: a sharing dataset's header names the
        // committed type's address.
        self.write_committed_datatype_headers()?;
        let layout = self.allocate_object_headers(&live, &kept)?;

        // 2. Build content against those addresses.
        self.prepare_dense_attributes(&live)?;
        self.prepare_link_storage()?;
        self.write_reference_values()?;
        for (scope, _) in self.attribute_scopes(&live) {
            let attributes = self.object_attributes(scope)?;
            self.swmr_published_attrs.lock().insert(scope, attributes);
        }

        // 3. Write every object header.
        self.write_object_headers(&layout)?;
        // Where each header is published and how much room it has: what
        // `write_dataset_header_inplace` rewrites within, and what the
        // closing finalize writes over, since a reader may by then hold any
        // of these addresses.
        for &(i, placement) in &layout.datasets {
            let ds = self.ds(i);
            let mut m = ds.lock();
            m.obj_header_written_addr = Some(placement.addr);
            m.obj_header_blocks = placement.blocks();
        }
        for &(gi, placement) in &layout.groups {
            let grp = self.grp(gi);
            let mut g = grp.lock();
            g.obj_header_written_addr = Some(placement.addr);
            g.obj_header_blocks = placement.blocks();
        }
        self.superseded_root_header = layout.root.blocks();

        // 4. Write superblock with SWMR flags: the write that lets a reader
        // in, so from it on, writes reach the file in the order issued.
        self.handle.start_swmr_write()?;
        self.write_superblock(FLAG_WRITE_ACCESS | FLAG_SWMR_WRITE)?;
        self.handle.set_eof(self.allocator.eof())?;

        self.handle.sync_all()?;
        // Readers can now be following this file, so a chunk that moves must
        // leave its old block intact for whoever is still holding the previous
        // index (see `swmr_active`).
        self.swmr_active = true;
        // Last, as `H5F__start_swmr_write` unlocks last: a reader the lock
        // let in finds the SWMR superblock. Released, not downgraded: a
        // shared `LockFileEx` lock would refuse this writer's own writes.
        self.handle.release_lock()?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------

    /// Flush every dataset's append buffer into the chunks it belongs to,
    /// through [`flush_append_buffer`](Self::flush_append_buffer): frames
    /// already in the chunk survive, and the rest of it reads back as the
    /// dataset's fill value (zeros when none is defined).
    fn flush_append_buffers(&mut self) -> IoResult<()> {
        for i in 0..self.dataset_count() {
            if self.ds(i).lock().deleted {
                continue;
            }
            self.flush_append_buffer(i)?;
        }
        Ok(())
    }

    /// Write all object headers and the superblock, producing a complete,
    /// valid HDF5 file.
    ///
    /// `sync == true` issues a final `sync_all` (fsync) so the bytes are
    /// durable against power loss / OS crash before returning. `sync == false`
    /// skips that fsync: the file is still fully written to the OS and readable
    /// by any process, but durability is left to the OS page-cache flush. This
    /// is the only difference between [`close`](Self::close) (durable) and
    /// [`close_no_sync`](Self::close_no_sync) (fast).
    fn finalize(&mut self, sync: bool) -> IoResult<()> {
        // Flush any partial append buffers before finalizing
        self.flush_append_buffers()?;

        // A SWMR session (`finalize_for_swmr` already ran, so
        // `root_group_addr` is `Some`) is closed by the same full finalize as
        // a fresh write: every object header is rebuilt over its chunk 0 and
        // the superblock is written with clean-close flags. A full rebuild —
        // rather than the in-place header rewrite used by the live
        // `SwmrWriter::flush` path — is required so any structural change made
        // after `start_swmr` is committed to the final file. A hard link, in
        // particular, both grows its target's header with an object
        // reference-count message and adds a `MSG_LINK` record to a group
        // header; an in-place rewrite cannot accommodate the grown header and
        // never re-emits group/root headers. The fall-through below already
        // handles datasets whose header was written by `finalize_for_swmr`
        // (`obj_header_written_addr.is_some()`).

        // 0. Flush changed chunk indexes. A clean one is not synced on its
        // own: the closing `sync_all` covers it.
        for i in 0..self.dataset_count() {
            let ds = self.ds(i);
            let unflushed = {
                let m = ds.lock();
                !m.deleted && m.index_unflushed() == Some(true)
            };
            if unflushed {
                self.flush_dataset_synced(i, sync)?;
            }
        }

        // 1. Plan. Which datasets get a header (deleted datasets get none —
        // their storage was already freed at delete time) is settled first,
        // because everything the next phases lay out is laid out only for the
        // headers this finalize actually rewrites; and every header those
        // phases supersede is taken here, before the first allocation, so
        // the rewrite lands over it.
        let mut rewritten: Vec<usize> = Vec::new();
        for i in 0..self.dataset_count() {
            if self.ds(i).lock().deleted {
                continue;
            }
            match self.kept_dataset_header(i) {
                Some(written) => self.ds(i).lock().obj_header_addr = written,
                None => rewritten.push(i),
            }
        }
        let kept = self.supersede_headers(&rewritten);

        // 2. Allocate. Committed datatype headers go down whole: a header of
        // theirs holds a datatype and a reference count, so it waits on
        // nothing, while a dataset sharing the type and the group naming it
        // both store its address. They are written before the shared-message
        // phase opens, so a committed type reaches the file as itself.
        self.write_committed_datatype_headers()?;
        self.begin_shared_message_layout();
        let layout = self.allocate_object_headers(&rewritten, &kept)?;

        // 3. Build content, with every object header's address known. Dense
        // attribute storage holds the attribute messages themselves — an
        // object reference among them is a header address; dense links and
        // symbol tables name header addresses; a reference dataset's elements
        // are header addresses. Nothing here is a fixup: each is written once,
        // with the value the file keeps. The shared-message table comes last:
        // it counts the bodies the headers will hold, and the three above are
        // what settle them.
        self.prepare_dense_attributes(&rewritten)?;
        self.prepare_link_storage()?;
        self.write_reference_values()?;
        self.prepare_shared_messages(&rewritten)?;
        self.write_superblock_extension()?;

        // 4. Write every object header over the block phase 2 reserved for it.
        self.write_object_headers(&layout)?;

        // 5. Write superblock at offset 0.
        self.write_superblock(0)?;

        // 6. End the file where its address space ends (`H5FD_truncate`, which
        // `H5F__dest` calls on every close). Allocated-but-unwritten space at
        // the end would otherwise leave the file shorter than the end-of-file
        // address the superblock just recorded, which libhdf5 reads as a
        // truncated file.
        self.handle.set_eof(self.allocator.eof())?;

        // Durability is opt-in per call: `close` passes `true`, `close_no_sync`
        // passes `false`, and `Drop` passes `true` so an un-`close`d writer is
        // still finalized durably by default.
        if sync {
            self.handle.sync_all()?;
        }
        Ok(())
    }

    /// Take the on-disk header of every object this finalize rewrites — the
    /// datasets in `datasets`, every group, and the root — and hand each
    /// chunk-0 block to [`allocate_object_headers`](Self::allocate_object_headers)
    /// to be written over.
    ///
    /// Chunk 0 stays where it is: its address is what every reference in the
    /// file holds. The continuation blocks behind it go back to the free
    /// list, so the rewrite reuses them instead of growing the file on every
    /// open/close cycle — nothing names one but its own header. Hard links
    /// can alias one header under several names; the set keeps an aliased
    /// chain from being taken twice. The registry forgets each header here,
    /// so a finalize that fails later describes none the file no longer holds.
    fn supersede_headers(&mut self, datasets: &[usize]) -> KeptChunks {
        let mut kept = KeptChunks::default();
        let mut taken = std::collections::HashSet::new();
        for &i in datasets {
            let ds = self.ds(i);
            let mut m = ds.lock();
            let Some(old) = m.obj_header_written_addr.take() else {
                continue;
            };
            let blocks = std::mem::take(&mut m.obj_header_blocks);
            if !blocks.is_empty() && taken.insert(old) {
                kept.datasets.insert(i, self.keep_chunk0(blocks));
            }
        }
        for gi in 0..self.group_count() {
            let grp = self.grp(gi);
            let mut g = grp.lock();
            let Some(old) = g.obj_header_written_addr.take() else {
                continue;
            };
            let blocks = std::mem::take(&mut g.obj_header_blocks);
            if !blocks.is_empty() && taken.insert(old) {
                kept.groups.insert(gi, self.keep_chunk0(blocks));
            }
        }
        let root_blocks = std::mem::take(&mut self.superseded_root_header);
        if root_blocks
            .first()
            .is_some_and(|&(addr, _)| taken.insert(addr))
        {
            kept.root = Some(self.keep_chunk0(root_blocks));
        }
        kept
    }

    /// Keep `blocks`' chunk 0 for a rewrite and free the continuation blocks
    /// behind it — never under SWMR, where a live reader may be walking them,
    /// the same rule `release_vlen_references` and `place_chunk` follow.
    fn keep_chunk0(&self, blocks: crate::io::object_header_io::HeaderBlocks) -> (u64, u64) {
        let mut blocks = blocks.into_iter();
        let chunk0 = blocks.next().expect("a written header has a chunk 0");
        if !self.swmr_active {
            for (addr, len) in blocks {
                self.allocator.free(addr, len, FreeSpaceClass::Metadata);
            }
        }
        chunk0
    }

    /// Give every object header this finalize writes an address, before
    /// anything that names one is built.
    ///
    /// INVARIANT: from the moment this returns until the file is closed, every
    /// object in it has the object header address it will be found at. That is
    /// what lets the phase after this one say an address wherever the format
    /// wants one — in a link message, in a symbol table entry, in a reference
    /// dataset's elements, and in an attribute's value, which is the one of the
    /// four that cannot be revisited after its header is written.
    ///
    /// An object in `kept` is placed over the chunk-0 block it already has, so
    /// its address is the one every reference in the file already holds. A
    /// header is measured before its content is final, which is sound because
    /// no address changes its length: every address is a fixed-width field,
    /// and an object that has none yet reads as zero, which is the same width.
    /// The storage a header names is laid out between the two passes for the
    /// same reason and answers the same way — `emit_attributes` and
    /// `emit_links` each fall back to a size-equal placeholder message. It is
    /// [`write_object_headers`](Self::write_object_headers) that checks this
    /// held, rather than either pass assuming it.
    fn allocate_object_headers(
        &mut self,
        datasets: &[usize],
        kept: &KeptChunks,
    ) -> IoResult<HeaderLayout> {
        let mut layout = HeaderLayout {
            datasets: Vec::with_capacity(datasets.len()),
            groups: Vec::new(),
            root: HeaderPlacement::fresh(0, 0),
        };
        for &i in datasets {
            let header = self.build_dataset_header(i)?;
            let format = self.dataset_header_format(i);
            let placement = self.place_header(&header, format, kept.datasets.get(&i).copied())?;
            self.ds(i).lock().obj_header_addr = placement.addr;
            layout.datasets.push((i, placement));
        }
        for gi in 0..self.group_count() {
            if self.grp(gi).lock().deleted {
                continue;
            }
            let header = self.build_group_header(gi)?;
            let format = self.group_header_format(gi);
            let placement = self.place_header(&header, format, kept.groups.get(&gi).copied())?;
            self.grp(gi).lock().obj_header_addr = placement.addr;
            layout.groups.push((gi, placement));
        }
        let header = self.build_root_group_header()?;
        let format = self.header_format(self.root_track_order);
        let placement = self.place_header(&header, format, kept.root)?;
        self.root_group_addr = Some(placement.addr);
        layout.root = placement;
        Ok(layout)
    }

    /// Write every object header over the blocks
    /// [`allocate_object_headers`](Self::allocate_object_headers) reserved for
    /// it.
    ///
    /// The single owner of object header writing in both finalize paths, and
    /// the only place a header's body meets its block: a body that does not
    /// fill its measurement exactly fails the finalize here rather than
    /// overrunning the next object or leaving a tail of the previous one, which
    /// is how a message whose length turns out to depend on an address would
    /// show up.
    fn write_object_headers(&mut self, layout: &HeaderLayout) -> IoResult<()> {
        for &(i, placement) in &layout.datasets {
            let rc = self.object_link_count(HardLinkTarget::Dataset(i));
            let header = self.build_dataset_header(i)?;
            let format = self.dataset_header_format(i);
            let what = format!("dataset '{}'", self.ds(i).lock().name);
            self.write_header_in(&header, rc, format, &placement, &what)?;
            // Only after the bytes are down: a failed write leaves the registry
            // describing the header the file still holds.
            self.ds(i).lock().header_written(rc);
        }
        for &(gi, placement) in &layout.groups {
            let rc = self.object_link_count(HardLinkTarget::Group(gi));
            let header = self.build_group_header(gi)?;
            let format = self.group_header_format(gi);
            let what = format!("group '{}'", self.grp(gi).lock().name);
            self.write_header_in(&header, rc, format, &placement, &what)?;
        }
        let header = self.build_root_group_header()?;
        let format = self.header_format(self.root_track_order);
        self.write_header_in(&header, 1, format, &layout.root, "the root group")
    }

    /// Encode `header` into `placement` and write it, after checking each
    /// image against the block reserved for it.
    fn write_header_in(
        &mut self,
        header: &ObjectHeader,
        rc: u32,
        format: ObjectFormat,
        placement: &HeaderPlacement,
        what: &str,
    ) -> IoResult<()> {
        let images = self.encode_header_in(header, rc, format, placement)?;
        let reserved =
            std::iter::once(placement.size).chain(placement.continuation.map(|(_, s)| s));
        for ((_, image), size) in images.iter().zip(reserved) {
            check_header_size(image, size, || what.to_string())?;
        }
        self.write_header_images(&images)
    }

    /// Write the chunk images [`encode_header_in`](Self::encode_header_in)
    /// returns, the continuation before chunk 0, whose message names it: a
    /// SWMR reader that reaches chunk 0 finds what it leads to already in the
    /// file. libhdf5 makes every chunk a flush dependency of the chunk naming
    /// it under SWMR (`H5O__cache_chk_notify`).
    fn write_header_images(&self, images: &[(u64, Vec<u8>)]) -> IoResult<()> {
        for (addr, image) in images.iter().rev() {
            self.handle.write_at(*addr, image)?;
        }
        Ok(())
    }

    fn build_dataset_header(&self, index: usize) -> IoResult<ObjectHeader> {
        // Resolving references locks other objects' slots, so before the
        // slot guard below.
        let attributes = self.object_attributes(AttrScope::Dataset(index))?;
        self.build_dataset_header_with(index, attributes)
    }

    /// [`build_dataset_header`](Self::build_dataset_header) carrying
    /// `attributes` instead of the dataset's current set.
    fn build_dataset_header_with(
        &self,
        index: usize,
        attributes: Vec<AttributeEntry>,
    ) -> IoResult<ObjectHeader> {
        // Compute the link count first: object_link_count re-locks dataset and
        // group slots (including this one), so it must run before we take this
        // dataset's slot guard — otherwise it would deadlock on the same slot.
        let rc = self.object_link_count(HardLinkTarget::Dataset(index));
        // Same reason: reading the committed type's address locks the
        // committed-datatype registry, which the slot guard below must not be
        // held across.
        let committed = self.ds(index).lock().committed_type;
        let committed_addr = committed.map(|r| match r {
            CommittedTypeRef::Session(ci) => self.committed_datatypes.lock()[ci].obj_header_addr,
            CommittedTypeRef::Preserved(addr) => addr,
        });

        // Hold one slot guard for the whole header build.
        let ds = self.ds(index);
        let m = ds.lock();
        let mut header = ObjectHeader::new();

        // Every message below is written in the format this dataset already
        // has, not the one this session would pick. libhdf5 grows a header in
        // place and never re-encodes a message it did not touch, so a reopen
        // at a newer bound leaves the version-1 dataspaces an EARLIEST-bound
        // creating session wrote exactly as they are. This writer has to lay
        // the whole header out again whenever the shared-message heap moves,
        // so preserving the encoding is the only way to land on the same
        // bytes.
        let format = m.read_format.unwrap_or_else(|| self.message_format());
        let libver = match format {
            ObjectFormat::Legacy => LibverBound::Earliest,
            ObjectFormat::Modern => self.encoding_libver(),
        };

        // Dataspace message (type 0x01)
        let ds_msg = m.dataspace.encode_for(&self.ctx, format);
        let owner = ShareOwner::Header(m.obj_header_addr);
        let (flags, ds_msg) = self.share_message(owner, MSG_DATASPACE, 0x00, ds_msg);
        header.add_message(MSG_DATASPACE, flags, ds_msg);

        // Datatype message (type 0x03). A dataset built on a committed type
        // stores a pointer to that object header in place of the message, and
        // the shared flag is what says the body is a pointer — the two are one
        // statement, so they are written together.
        match committed_addr {
            Some(addr) => header.add_message(
                MSG_DATATYPE,
                MSG_FLAG_CONSTANT | MSG_FLAG_SHARED,
                SharedMessagePointer::encode_committed(addr, &self.ctx),
            ),
            None => {
                let body = m.datatype.encode_at(&self.ctx, libver);
                let (flags, body) = if self.dataset_datatype_shareable(&m.datatype, libver) {
                    self.share_message(owner, MSG_DATATYPE, MSG_FLAG_CONSTANT, body)
                } else {
                    (MSG_FLAG_CONSTANT, body)
                };
                header.add_message(MSG_DATATYPE, flags, body)
            }
        }

        // Fill Value message (type 0x05)
        let fv = m.fill_value_message();
        let alloc_time = fv.alloc_time;
        // `H5O_MSG_FLAG_CONSTANT`, as `H5D__update_oh_info` appends it
        // (H5Dint.c:965) — the same flag the datatype message beside it
        // carries (H5Dint.c:961) and the old fill value below (H5Dint.c:981).
        // A dataset's fill value is fixed at creation: `H5Pset_fill_value` is
        // a creation property, so nothing can rewrite the message in place and
        // libhdf5 tells the header so.
        let fv_msg = fv.encode_for(format);
        let (flags, fv_msg) = self.share_message(owner, MSG_FILL_VALUE, MSG_FLAG_CONSTANT, fv_msg);
        header.add_message(MSG_FILL_VALUE, flags, fv_msg);

        // The "fill value (old)" message (type 0x04) beside the new one, for a
        // user-defined fill value below the v1.8 bound. `H5D__update_oh_info`
        // (H5Dint.c:1024-1035) appends `H5O_FILL_ID` whenever `fill_prop->buf`
        // is set and `use_at_least_v18` — `H5F_LOW_BOUND(file) >= V18`, which
        // here is exactly a non-`Legacy` message format — is false, so that a
        // reader that predates the new message still finds the value. The body
        // is the size and the bytes and nothing else: no allocation time, no
        // write time, no defined flag (`H5O__fill_old_encode`, H5Ofill.c:512).
        if matches!(format, ObjectFormat::Legacy) {
            if let Some(ref bytes) = m.fill_value {
                let mut old = Vec::with_capacity(4 + bytes.len());
                old.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                old.extend_from_slice(bytes);
                let (flags, old) =
                    self.share_message(owner, MSG_FILL_VALUE_OLD, MSG_FLAG_CONSTANT, old);
                header.add_message(MSG_FILL_VALUE_OLD, flags, old);
            }
        }

        // External Data Files message (type 0x07), before the layout message
        // and marked constant, exactly where `H5D__layout_oh_create` puts it.
        // It is what makes a reader route the dataset's I/O through the files
        // it names rather than through the undefined address the layout
        // message below still declares.
        if let Some(ref ext) = m.external {
            header.add_message(
                MSG_EXTERNAL_FILE_LIST,
                MSG_FLAG_CONSTANT,
                ext.message().encode(&self.ctx),
            );
        }

        // Data Layout message (type 0x08)
        let layout = m.layout_message();
        // `H5D__layout_oh_create` (H5Dlayout.c:530-536) marks the layout
        // message constant only where the storage it names is certain to be
        // there already: allocation time is early, the class is not compact,
        // no filter can change a chunk's size, and the dataspace holds at
        // least one element. Anything else leaves the address undefined at
        // creation and rewrites the message when the space is allocated, so
        // the flag would be a lie. `H5S_GET_EXTENT_NPOINTS` is zero for a
        // NULL dataspace and for any extent with a zero-length dimension.
        let npoints: u64 = if m.dataspace.is_null() {
            0
        } else {
            m.dataspace.dims.iter().product()
        };
        let filtered = m
            .filter_pipeline
            .as_ref()
            .is_some_and(|p| !p.filters.is_empty());
        let layout_flags = if alloc_time == 1 && m.compact.is_none() && !filtered && npoints != 0 {
            MSG_FLAG_CONSTANT
        } else {
            0x00
        };
        let layout_msg = layout.encode(&self.ctx);
        header.add_message(MSG_DATA_LAYOUT, layout_flags, layout_msg);

        // Filter Pipeline message (type 0x0B) -- only if filters are
        // configured. `H5D__layout_oh_create` appends it with
        // `H5O_MSG_FLAG_CONSTANT` (H5Dlayout.c:462), as does the group
        // pipeline for dense links (H5Gobj.c:264): the pipeline is a creation
        // property, and every chunk already written was filtered through it,
        // so it can never be rewritten in place.
        if let Some(ref pipeline) = m.filter_pipeline {
            if !pipeline.filters.is_empty() {
                let (flags, filter_msg) = self.share_message(
                    owner,
                    MSG_FILTER_PIPELINE,
                    MSG_FLAG_CONSTANT,
                    pipeline.encode_for(format),
                );
                header.add_message(MSG_FILTER_PIPELINE, flags, filter_msg);
            }
        }

        // A dataset has no links, so only attribute creation order can raise
        // its header past version 1 (`H5O__set_version`).
        let format = self.header_format(TrackOrder {
            links: CreationOrder::default(),
            attrs: m.track_attr_order,
        });

        // Modification time, here and not earlier: `H5D__update_oh_info` makes
        // this the last message it writes (H5Dint.c:1022-1026), and the
        // attributes below it are added by `H5A` calls that come after the
        // dataset exists.
        touch_oh(&mut header, format, m.times, true);

        // Attribute Info (type 0x15) + attribute messages (type 0x0C).
        self.emit_attributes(
            &mut header,
            AttrScope::Dataset(index),
            &attributes,
            m.track_attr_order,
            format,
            owner,
        );

        self.emit_refcount(&mut header, rc, format);

        Ok(header)
    }

    /// Write the object header of every committed datatype something still
    /// reaches, recording the address each one landed at.
    ///
    /// Runs before the dataset and group headers because both name these
    /// addresses — a sharing dataset in its datatype message, the parent
    /// group in the link. One pass is enough: the header holds a datatype
    /// message and at most a reference count, neither of which depends on an
    /// address.
    fn write_committed_datatype_headers(&mut self) -> IoResult<()> {
        // The count is bound first: a lock guard in the `for` iterator
        // expression would live for the whole loop body, which locks the same
        // registry again.
        let count = self.committed_datatypes.lock().len();
        for i in 0..count {
            let rc = self.committed_datatype_refcount(i);
            if rc == 0 {
                // Its name's group was deleted and no dataset shares it, so
                // nothing in the file could reach the header.
                continue;
            }
            let format = self.committed_datatype_header_format();
            let encoded = self
                .build_committed_datatype_header(i, rc, format)
                .encode_for(format, rc)?;
            let addr = self
                .allocator
                .allocate(encoded.len() as u64, FreeSpaceClass::Metadata);
            self.handle.write_at(addr, &encoded)?;
            self.committed_datatypes.lock()[i].obj_header_addr = addr;
        }
        Ok(())
    }

    /// The header format a committed datatype gets.
    ///
    /// `H5T__commit` creates the header from the datatype creation property
    /// list (H5Tcommit.c:468), which carries no link order and, by default, no
    /// attribute order — so the version is the file's floor exactly as
    /// `H5O__set_version` computes it, and a committed datatype in a classic
    /// file is a version-1 header like every other object in it.
    fn committed_datatype_header_format(&self) -> ObjectFormat {
        self.header_format(TrackOrder::default())
    }

    /// Build the object header for a committed datatype: the type, and the
    /// reference count when more than one name reaches it.
    fn build_committed_datatype_header(
        &self,
        index: usize,
        rc: u32,
        format: ObjectFormat,
    ) -> ObjectHeader {
        let (datatype, times) = {
            let reg = self.committed_datatypes.lock();
            (reg[index].datatype.clone(), reg[index].times)
        };
        let mut header = ObjectHeader::new();
        // No attributes to emit, so nothing else would apply the file-wide
        // floor to this header. `store_msg_crt_idx` is a property of the file,
        // not of the object: every header created under it records creation
        // indices, a committed datatype's included.
        header.set_attribute_creation_order(self.header_attr_order(CreationOrder::default()));
        // `H5T__commit` marks the message constant and unshareable: this
        // header is where shared datatype bodies are read *from*, so its own
        // message must never become a pointer into the shared-message heap.
        header.add_message(
            MSG_DATATYPE,
            MSG_FLAG_CONSTANT | MSG_FLAG_DONTSHARE,
            datatype.encode_at(&self.ctx, self.encoding_libver()),
        );
        touch_oh(&mut header, format, times, false);
        // Through the same owner as every other object's count: a dataset
        // sharing this type raises it (`H5O__shared_link_adj`, H5Oshared.c:249)
        // just as a second name does, and where that count is recorded is the
        // header version's business, not the caller's.
        self.emit_refcount(&mut header, rc, format);
        header
    }

    /// Build the object header for a subgroup.
    fn build_group_header(&self, group_idx: usize) -> IoResult<ObjectHeader> {
        let mut header = ObjectHeader::new();

        // Link Info (type 0x02) + Group Info (type 0x0A) + the links
        // themselves, compact or dense.
        // Snapshot what the header needs, then drop the slot guard: the calls
        // below re-lock group slots (including this one).
        let (track_order, times, owner) = {
            let grp = self.grp(group_idx);
            let g = grp.lock();
            (
                g.track_order,
                g.times,
                ShareOwner::Header(g.obj_header_addr),
            )
        };
        let attributes = self.object_attributes(AttrScope::Group(group_idx))?;
        touch_oh(&mut header, self.header_format(track_order), times, false);

        let links = self.group_links(LinkScope::Group(group_idx), track_order.links);
        self.emit_links(
            &mut header,
            LinkScope::Group(group_idx),
            &links,
            track_order.links,
        );

        // Attribute Info (type 0x15) + attributes (type 0x0C) -- e.g. NeXus
        // `NX_class`.
        let format = self.header_format(track_order);
        self.emit_attributes(
            &mut header,
            AttrScope::Group(group_idx),
            &attributes,
            track_order.attrs,
            format,
            owner,
        );

        self.emit_refcount(
            &mut header,
            self.object_link_count(HardLinkTarget::Group(group_idx)),
            format,
        );

        Ok(header)
    }

    fn build_root_group_header(&self) -> IoResult<ObjectHeader> {
        let mut header = ObjectHeader::new();
        touch_oh(
            &mut header,
            self.header_format(self.root_track_order),
            self.root_times,
            false,
        );

        // Link Info (type 0x02) + Group Info (type 0x0A) + the links
        // themselves, compact or dense.
        let links = self.group_links(LinkScope::Root, self.root_track_order.links);
        self.emit_links(
            &mut header,
            LinkScope::Root,
            &links,
            self.root_track_order.links,
        );

        // Root-level attributes
        let root_attributes = self.object_attributes(AttrScope::Root)?;
        self.emit_attributes(
            &mut header,
            AttrScope::Root,
            &root_attributes,
            self.root_track_order.attrs,
            self.header_format(self.root_track_order),
            ShareOwner::Header(self.root_group_addr.unwrap_or(0)),
        );

        Ok(header)
    }
}

impl Drop for Hdf5Writer {
    fn drop(&mut self) {
        if !self.closed {
            // Best-effort finalize on drop. Drop cannot return a Result, so a
            // failure here is otherwise invisible: it would leave a truncated
            // or unflushed file on disk while the caller believes the write
            // succeeded. Surface it on stderr instead of swallowing it.
            // Callers that need to handle the error must call
            // `H5File::close()` explicitly, which returns the Result.
            if let Err(e) = self.finalize(true) {
                eprintln!(
                    "rust-hdf5: failed to finalize HDF5 file on drop: {e}. \
                     The file may be incomplete or corrupt; call \
                     H5File::close() to handle this error explicitly."
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::messages::datatype::DatatypeMessage;
    use crate::io::reader::Hdf5Reader;

    fn fixture(name: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    /// Copy a fixture so a test that appends does not edit the checked-in file.
    fn fixture_copy(name: &str, tag: &str) -> std::path::PathBuf {
        let path = temp_path(tag);
        std::fs::copy(fixture(name), &path).unwrap();
        path
    }

    fn temp_path(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "rust_hdf5_w_{}_{}_{}.h5",
            std::process::id(),
            tag,
            n
        ))
    }

    /// Whether the block at `addr` is back with the allocator: on its free
    /// list, or past the end of the file, where a release that reached the
    /// end gave it back to the file instead.
    fn reclaimed(writer: &Hdf5Writer, addr: u64) -> bool {
        addr >= writer.allocator.eof()
            || writer
                .allocator
                .free_blocks()
                .iter()
                .any(|&(a, len)| addr >= a && addr < a.saturating_add(len))
    }

    #[test]
    fn a_live_read_writes_only_an_index_that_changed() {
        let path = temp_path("live_index_once");
        let writer = Hdf5Writer::create(&path).unwrap();
        let dt = DatatypeMessage::i32_type();
        let row = |v: i32| -> Vec<u8> { [v; 4].iter().flat_map(|x| x.to_le_bytes()).collect() };
        let unlimited = [u64::MAX, 4];
        let datasets = [
            (
                "ea",
                writer
                    .create_chunked_dataset("ea", dt.clone(), &[2, 4], &unlimited, &[1, 4])
                    .unwrap(),
            ),
            (
                "fa",
                writer
                    .create_fixed_array_dataset("fa", dt.clone(), &[2, 4], &[1, 4])
                    .unwrap(),
            ),
            (
                "bt2",
                writer
                    .create_btree_v2_dataset("bt2", dt.clone(), &[2, 4], &[u64::MAX; 2], &[1, 4])
                    .unwrap(),
            ),
            (
                "bt1",
                writer
                    .create_btree_v1_dataset("bt1", dt.clone(), &[2, 4], &unlimited, &[1, 4], None)
                    .unwrap(),
            ),
        ];
        for (name, idx) in datasets {
            let read = || {
                writer
                    .read_live(idx, &DatasetAccess::default(), |r, n| r.read_dataset_raw(n))
                    .unwrap()
            };
            writer.write_chunk_at_coords(idx, &[0, 0], &row(1)).unwrap();
            assert_eq!(read(), [row(1), row(0)].concat(), "{name}");
            let before = writer.handle.writes();
            assert_eq!(read(), [row(1), row(0)].concat(), "{name}");
            assert_eq!(
                writer.handle.writes(),
                before,
                "{name}: the repeat read wrote"
            );

            writer.write_chunk_at_coords(idx, &[1, 0], &row(2)).unwrap();
            assert_eq!(read(), [row(1), row(2)].concat(), "{name}");
            writer.set_dataset_extent(idx, &[1, 4]).unwrap();
            assert_eq!(read(), row(1), "{name}");
            writer.set_dataset_extent(idx, &[2, 4]).unwrap();
            assert_eq!(
                read(),
                [row(1), row(0)].concat(),
                "{name}: the shrink was lost"
            );
        }
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// A group past the link phase change keeps its links in a fractal heap
    /// with a v2 B-tree name index. The reopen that rewrites that group's
    /// header lays a fresh pair out, so both blocks the old header named must
    /// come back to the allocator — every block of the heap, and the index
    /// header with its nodes.
    ///
    /// Asserted on the free list rather than on the file size: a reopen does
    /// not yet carry dense links forward, so the rewritten group's links (and
    /// the datasets they name) are dropped, and the file size that follows
    /// says more about that than about this.
    #[test]
    fn a_reopen_frees_the_dense_link_storage_its_rewrite_supersedes() {
        let path = temp_path("dense_link_reclaim");

        let writer = Hdf5Writer::create(&path).unwrap();
        writer.create_group("/", "run").unwrap();
        for i in 0..12 {
            writer
                .create_dataset(&format!("run/d{i:02}"), DatatypeMessage::i32_type(), &[2])
                .unwrap();
        }
        writer.close().unwrap();

        let writer = Hdf5Writer::open_append(&path).unwrap();
        let gidx = (0..writer.group_count())
            .find(|&g| writer.grp(g).lock().name == "/run")
            .expect("the reopen registered the group");
        let linfo = writer
            .superseded_dense
            .lock()
            .as_ref()
            .and_then(|s| s.links.get(&LinkScope::Group(gidx)).cloned())
            .expect("the reopen recorded the group's dense link storage");
        assert_ne!(linfo.fractal_heap_address, UNDEF_ADDR);
        assert_ne!(linfo.name_btree_address, UNDEF_ADDR);

        writer
            .release_superseded_dense_links(LinkScope::Group(gidx))
            .unwrap();
        let freed = writer.allocator.free_blocks();
        let covers = |addr: u64| reclaimed(&writer, addr);
        let eof = writer.allocator.eof();
        assert!(
            covers(linfo.fractal_heap_address),
            "heap header: {freed:?}, eof {eof}"
        );
        assert!(
            covers(linfo.name_btree_address),
            "name index: {freed:?}, eof {eof}"
        );

        // And exactly once: the entry is gone, so the finalize that follows
        // cannot hand the same blocks back a second time.
        assert!(writer
            .superseded_dense
            .lock()
            .as_ref()
            .is_none_or(|s| s.links.is_empty()));
        writer
            .release_superseded_dense_links(LinkScope::Group(gidx))
            .unwrap();
        assert_eq!(writer.allocator.free_blocks(), freed);

        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// The rewrite frees what it supersedes even when the replacement is not
    /// dense at all. An attribute set that drops back under `max_compact`
    /// goes into the object header, so nothing names the old heap any more —
    /// and a free driven by "the new set needs dense storage" would never
    /// reach this one.
    #[test]
    fn a_rewrite_that_drops_out_of_dense_storage_still_frees_it() {
        let path = temp_path("dense_attr_to_compact");
        let numeric = |name: &str| {
            AttributeMessage::scalar_numeric(
                name,
                DatatypeMessage::i32_type(),
                7i32.to_le_bytes().to_vec(),
            )
        };

        let writer = Hdf5Writer::create(&path).unwrap();
        for i in 0..12 {
            writer
                .add_root_attribute(numeric(&format!("a{i:02}")))
                .unwrap();
        }
        writer.close().unwrap();

        let writer = Hdf5Writer::open_append(&path).unwrap();
        let ainfo = writer
            .superseded_dense
            .lock()
            .as_ref()
            .and_then(|s| s.attrs.get(&AttrScope::Root).cloned())
            .expect("the reopen recorded the root's dense attribute storage");
        for i in 0..10 {
            writer
                .evict_attr(AttrTarget::Root, &format!("a{i:02}"))
                .unwrap();
        }
        assert!(!writer.attributes_need_dense(&writer.root_attributes.lock(), ObjectFormat::Modern));

        writer.prepare_dense_attributes(&[]).unwrap();
        let freed = writer.allocator.free_blocks();
        let covers = |addr: u64| reclaimed(&writer, addr);
        let eof = writer.allocator.eof();
        assert!(
            covers(ainfo.fractal_heap_address),
            "heap header: {freed:?}, eof {eof}"
        );
        assert!(
            covers(ainfo.name_btree_address),
            "name index: {freed:?}, eof {eof}"
        );
        assert!(writer
            .superseded_dense
            .lock()
            .as_ref()
            .is_none_or(|s| s.attrs.is_empty()));

        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// Deleting a reopened object supersedes its dense storage as surely as
    /// rewriting one does: nothing in the finalized file names the heap, so
    /// the delete owner frees it through the same entry.
    #[test]
    fn deleting_a_reopened_group_frees_its_dense_attribute_storage() {
        let path = temp_path("dense_attr_delete");
        let numeric = |name: &str| {
            AttributeMessage::scalar_numeric(
                name,
                DatatypeMessage::i32_type(),
                7i32.to_le_bytes().to_vec(),
            )
        };

        let writer = Hdf5Writer::create(&path).unwrap();
        writer.create_group("/", "run").unwrap();
        for i in 0..12 {
            writer
                .set_attribute(AttrTarget::Group("/run"), numeric(&format!("a{i:02}")))
                .unwrap();
        }
        writer.close().unwrap();

        let writer = Hdf5Writer::open_append(&path).unwrap();
        let gidx = (0..writer.group_count())
            .find(|&g| writer.grp(g).lock().name == "/run")
            .expect("the reopen registered the group");
        let ainfo = writer
            .superseded_dense
            .lock()
            .as_ref()
            .and_then(|s| s.attrs.get(&AttrScope::Group(gidx)).cloned())
            .expect("the reopen recorded the group's dense attribute storage");

        writer.delete_group("/run").unwrap();
        let freed = writer.allocator.free_blocks();
        let covers = |addr: u64| reclaimed(&writer, addr);
        let eof = writer.allocator.eof();
        assert!(
            covers(ainfo.fractal_heap_address),
            "heap header: {freed:?}, eof {eof}"
        );
        assert!(
            covers(ainfo.name_btree_address),
            "name index: {freed:?}, eof {eof}"
        );
        assert!(writer
            .superseded_dense
            .lock()
            .as_ref()
            .is_none_or(|s| s.attrs.is_empty()));

        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// The charset rule is one owner shared by every vlen string writer:
    /// appends into an ASCII-declared dataset reject non-ASCII strings the
    /// same way the slice writer does, and a dataset whose elements are not
    /// vlen references at all is refused instead of overwritten with them.
    #[test]
    fn append_vlen_strings_checks_the_datatype_and_charset() {
        let path = temp_path("append_vlen_charset");

        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_appendable_vlen_string_dataset("d", 4, None)
            .unwrap();
        writer.ds(idx).lock().datatype = DatatypeMessage::vlen_string_ascii();
        let err = writer
            .append_vlen_strings(idx, &["ok", "안녕"])
            .unwrap_err();
        assert!(
            err.to_string().contains("is not ASCII"),
            "unexpected error: {err}"
        );
        writer.append_vlen_strings(idx, &["ok", "fine"]).unwrap();

        let nums = writer
            .create_chunked_dataset("n", DatatypeMessage::i32_type(), &[0], &[u64::MAX], &[4])
            .unwrap();
        let err = writer.append_vlen_strings(nums, &["x"]).unwrap_err();
        assert!(
            err.to_string()
                .contains("only for variable-length string datasets"),
            "unexpected error: {err}"
        );

        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// `create_chunked_dataset` builds an extensible-array index unconditionally
    /// (the caller — the high-level dataset API — is the one that decides when
    /// two-or-more unlimited dimensions should go to a v2 B-tree instead), so
    /// its own guard is the last line of defense against a shape that index
    /// can't represent at all.
    #[test]
    fn create_chunked_dataset_rejects_two_unlimited_dimensions() {
        let path = temp_path("earray_two_unlimited");
        let writer = Hdf5Writer::create(&path).unwrap();
        let err = writer
            .create_chunked_dataset(
                "d",
                DatatypeMessage::i32_type(),
                &[4, 4],
                &[u64::MAX, u64::MAX],
                &[2, 2],
            )
            .unwrap_err();
        assert!(err.to_string().contains("at most one unlimited"), "{err}");
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// Every creator must enter through `begin_create`; the four that used
    /// to bypass it could push a second dataset under an existing name and
    /// emit an invalid file with two same-named links.
    #[test]
    fn every_creator_rejects_an_existing_dataset_name() {
        let path = temp_path("create_gate");

        let writer = Hdf5Writer::create(&path).unwrap();
        writer
            .create_dataset("d", DatatypeMessage::i32_type(), &[2])
            .unwrap();

        let attempts: [(&str, IoResult<usize>); 4] = [
            (
                "vlen_string",
                writer.create_vlen_string_dataset("d", &["x"], &[1], 1),
            ),
            ("vlen_bytes", writer.create_vlen_bytes_dataset("d", &[b"x"])),
            (
                "vlen_string_compressed",
                writer.create_vlen_string_dataset_compressed(
                    "d",
                    &["x"],
                    1,
                    FilterPipeline::deflate(6),
                ),
            ),
            (
                "chunked_with_pipeline",
                writer.create_chunked_dataset_with_pipeline(
                    "d",
                    DatatypeMessage::i32_type(),
                    &[0],
                    &[u64::MAX],
                    &[4],
                    FilterPipeline::deflate(6),
                ),
            ),
        ];
        for (which, res) in attempts {
            match res {
                Ok(_) => panic!("{which} accepted a duplicate name"),
                Err(e) => assert!(
                    e.to_string().contains("already exists"),
                    "{which}: unexpected error: {e}"
                ),
            }
        }

        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// Every creator and every kind of name meet at `ensure_name_free`.
    ///
    /// The gate's whole value is that it is one list: a creator must be
    /// blind neither to a name kind it does not itself make nor to one added
    /// after it. This crosses the two — six names, one of each kind the
    /// writer can put in a group, against every creator — so a creator that
    /// grows its own check, or a name kind that stops being on the list,
    /// fails here rather than in a file holding two links of one name.
    #[test]
    fn every_creator_refuses_every_kind_of_taken_name() {
        let path = temp_path("create_gate_matrix");
        let writer = Hdf5Writer::create(&path).unwrap();

        let i32t = || DatatypeMessage::i32_type();
        writer.create_dataset("d", i32t(), &[2]).unwrap();
        writer.create_compact_dataset("c", i32t(), &[2]).unwrap();
        writer.create_group("/", "g").unwrap();
        writer.commit_datatype("t", i32t()).unwrap();
        writer.create_hard_link("/", "h", "d").unwrap();
        writer
            .create_symbolic_link(
                "/",
                "s",
                LinkTarget::Soft {
                    target: "/d".into(),
                },
            )
            .unwrap();
        writer
            .create_symbolic_link(
                "/",
                "e",
                LinkTarget::External {
                    file: "other.h5".into(),
                    path: "/x".into(),
                },
            )
            .unwrap();

        for taken in ["d", "c", "g", "t", "h", "s", "e"] {
            let attempts: [(&str, IoResult<()>); 8] = [
                (
                    "dataset",
                    writer.create_dataset(taken, i32t(), &[2]).map(|_| ()),
                ),
                (
                    "compact",
                    writer
                        .create_compact_dataset(taken, i32t(), &[2])
                        .map(|_| ()),
                ),
                (
                    "chunked",
                    writer
                        .create_chunked_dataset(taken, i32t(), &[0], &[u64::MAX], &[4])
                        .map(|_| ()),
                ),
                (
                    "vlen_string",
                    writer
                        .create_vlen_string_dataset(taken, &["x"], &[1], 1)
                        .map(|_| ()),
                ),
                (
                    "committed datatype",
                    writer.commit_datatype(taken, i32t()).map(|_| ()),
                ),
                ("group", writer.create_group("/", taken).map(|_| ())),
                ("hard link", writer.create_hard_link("/", taken, "d")),
                (
                    "soft link",
                    writer.create_symbolic_link(
                        "/",
                        taken,
                        LinkTarget::Soft {
                            target: "/d".into(),
                        },
                    ),
                ),
            ];
            for (which, res) in attempts {
                match res {
                    Ok(()) => panic!("{which} accepted the taken name '{taken}'"),
                    Err(e) => assert!(
                        e.to_string().contains("already exists"),
                        "{which} on '{taken}': unexpected error: {e}"
                    ),
                }
            }
        }

        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// The `H5T_VLEN` length field counts base elements, so an image that is
    /// not a whole number of them has no length that reads back as what was
    /// handed over; it is refused at the call rather than stored truncated.
    #[test]
    fn vlen_sequence_refuses_a_partial_element() {
        let path = temp_path("vlen_partial_element");

        let writer = Hdf5Writer::create(&path).unwrap();
        let err = writer
            .create_vlen_sequence_dataset("d", DatatypeMessage::i32_type(), &[&[1u8, 2, 3, 4, 5]])
            .unwrap_err()
            .to_string();
        assert!(err.contains("5 bytes"), "unexpected error: {err}");
        assert!(err.contains("4-byte elements"), "unexpected error: {err}");

        // The refusal is the length rule alone: the same base takes a whole
        // number of elements, and an empty sequence is a legal one.
        writer
            .create_vlen_sequence_dataset(
                "d",
                DatatypeMessage::i32_type(),
                &[&[1u8, 2, 3, 4], &[][..]],
            )
            .unwrap();

        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// A corrupt file can declare a zero-length chunk dimension; the
    /// superseded-reference read must reject it the way `write_slice` does,
    /// not divide by it.
    #[test]
    fn vlen_slice_rejects_a_zero_chunk_dimension() {
        let path = temp_path("vlen_slice_zero_chunk");

        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_appendable_vlen_string_dataset("d", 2, None)
            .unwrap();
        writer.append_vlen_strings(idx, &["a", "b"]).unwrap();
        writer.ds(idx).lock().chunked.as_mut().unwrap().chunk_dims[0] = 0;
        let err = writer.write_vlen_strings_slice(idx, 0, &["x"]).unwrap_err();
        assert!(
            err.to_string().contains("zero-length dimension"),
            "unexpected error: {err}"
        );

        writer.ds(idx).lock().chunked.as_mut().unwrap().chunk_dims[0] = 2;
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// A libhdf5-written collection can be 100% full — no free-space marker,
    /// content exactly the declared size. When a stale reference names an
    /// index that is not there, nothing is removed, and the collection must
    /// be left alone: re-encoding it at its declared size cannot fit the
    /// free-space marker and would fail the whole update.
    #[test]
    fn release_leaves_a_full_collection_it_removed_nothing_from() {
        use crate::format::global_heap::encode_vlen_reference;

        let path = temp_path("release_full_gcol");
        let writer = Hdf5Writer::create(&path).unwrap();

        // Hand-built full collection: 16-byte header + one 16+8-byte object,
        // declared size exactly 40, no free-space marker.
        let mut img = Vec::new();
        img.extend_from_slice(b"GCOL");
        img.push(1);
        img.extend_from_slice(&[0u8; 3]);
        img.extend_from_slice(&40u64.to_le_bytes());
        img.extend_from_slice(&1u16.to_le_bytes()); // object index 1
        img.extend_from_slice(&1u16.to_le_bytes()); // ref_count
        img.extend_from_slice(&0u32.to_le_bytes()); // reserved
        img.extend_from_slice(&8u64.to_le_bytes()); // data size
        img.extend_from_slice(b"deadbeef");
        assert_eq!(img.len(), 40);
        let addr = writer
            .allocator
            .allocate(img.len() as u64, FreeSpaceClass::RawData);
        writer.handle.write_at(addr, &img).unwrap();

        // The superseded reference names index 2, which the collection does
        // not hold — a no-op removal.
        let refs = encode_vlen_reference(3, addr, 2, &writer.ctx);
        writer.release_vlen_references(&refs).unwrap();
        assert_eq!(writer.handle.read_at(addr, 40).unwrap(), img);

        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// The CWFS second pass (`H5F_cwfs_find_free_heap`): an object too big
    /// for the listed collection's remaining free space extends the
    /// collection in place — the file allocation grows off the end of the
    /// file (`H5MF_try_extend`) and the collection's declared size and
    /// free-space marker grow with it (`H5HG_extend`) — instead of opening
    /// a second collection.
    #[test]
    fn an_oversized_vlen_insert_extends_the_listed_collection() {
        use crate::format::global_heap::GlobalHeapCollection;

        let path = temp_path("cwfs_extend_tail");
        let writer = Hdf5Writer::create(&path).unwrap();
        // A small object opens a minimum-size (4096) listed collection —
        // the file's last allocation, so the extension grows the file end.
        let p1 = writer.insert_vlen_objects(&[b"hello".as_slice()]).unwrap();
        let big = vec![0x41u8; 5000]; // more than the ~4 KiB remaining
        let p2 = writer.insert_vlen_objects(&[big.as_slice()]).unwrap();
        assert_eq!(
            p2[0].0, p1[0].0,
            "the big object opened a second collection"
        );

        // The block on disk is one grown collection holding both objects.
        let img = writer.handle.read_at_most(p1[0].0, 65536).unwrap();
        let (gcol, csize) = GlobalHeapCollection::decode(&img, &writer.ctx).unwrap();
        assert!(csize > 4096, "declared size did not grow: {csize}");
        assert_eq!(gcol.objects.len(), 2);
        assert_eq!(gcol.objects[1].data, big);

        writer.close().unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(
            bytes.windows(4).filter(|w| *w == b"GCOL").count(),
            1,
            "a second collection signature is in the file"
        );
        std::fs::remove_file(&path).ok();
    }

    /// The non-tail counterpart: the collection is pinned away from the end
    /// of the file, but a released block starts right after it, so the
    /// extension consumes the front of that block (`H5MF_try_extend`'s
    /// free-section path) and the remainder stays reusable.
    #[test]
    fn extension_consumes_a_freed_block_after_the_collection() {
        use crate::format::global_heap::GlobalHeapCollection;

        let path = temp_path("cwfs_extend_freed");
        let writer = Hdf5Writer::create(&path).unwrap();
        let p1 = writer.insert_vlen_objects(&[b"hello".as_slice()]).unwrap();
        let addr = p1[0].0;
        // Land a block right after the collection, pin the file end past
        // it, then release it: extension must use the released space.
        let spacer = writer.allocator.allocate(8192, FreeSpaceClass::RawData);
        assert_eq!(spacer, addr + 4096, "spacer not adjacent; layout changed");
        writer.allocator.allocate(8, FreeSpaceClass::RawData);
        writer.allocator.free(spacer, 8192, FreeSpaceClass::RawData);

        let big = vec![0x42u8; 5000];
        let p2 = writer.insert_vlen_objects(&[big.as_slice()]).unwrap();
        assert_eq!(p2[0].0, addr, "the big object opened a second collection");

        let img = writer.handle.read_at_most(addr, 65536).unwrap();
        let (gcol, csize) = GlobalHeapCollection::decode(&img, &writer.ctx).unwrap();
        assert_eq!(csize, 8192, "grew by max(size, shortfall) = 4096");
        assert_eq!(gcol.objects.len(), 2);

        // The remainder of the released block is still allocatable.
        assert_eq!(
            writer.allocator.allocate(4096, FreeSpaceClass::RawData),
            addr + 8192,
            "the freed block's tail was lost"
        );
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// Issue #10: a reopen-and-replace loop on a vlen string must not grow
    /// the file. The superseded heap objects are freed *before* the
    /// replacement is allocated, so each session reuses the block it just
    /// released even though the free list starts empty on reopen. The old
    /// free-after-alloc order failed this by one collection per session.
    #[test]
    fn vlen_replace_across_reopen_keeps_the_file_flat() {
        let path = temp_path("vlen_reopen_flat");
        let payload_a = "a".repeat(64 * 1024);
        let payload_b = "b".repeat(64 * 1024);

        let writer = Hdf5Writer::create(&path).unwrap();
        writer
            .create_vlen_string_dataset("notes", &["initial"], &[1], 1)
            .unwrap();
        writer.close().unwrap();

        let mut sizes = Vec::new();
        for i in 0..8 {
            let writer = Hdf5Writer::open_append(&path).unwrap();
            let payload = if i % 2 == 0 { &payload_a } else { &payload_b };
            writer
                .write_vlen_strings_slice(0, 0, &[payload.as_str()])
                .unwrap();
            writer.close().unwrap();
            sizes.push(std::fs::metadata(&path).unwrap().len());
        }
        // The first replacement grows the file once (the initial collection
        // cannot hold 64 KiB); every later equal-size replacement must land
        // in the block its own session just freed.
        assert_eq!(&sizes[1..], &vec![sizes[0]; 7][..], "sizes: {sizes:?}");

        // The reused blocks still form a valid file holding the last value.
        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(
            reader.read_vlen_strings("notes").unwrap(),
            vec![payload_b.clone()]
        );

        std::fs::remove_file(&path).ok();
    }

    /// Replacing a vlen string attribute must release the superseded
    /// global-heap collection *before* the replacement's collection is
    /// allocated, so a reopen-replace loop lands each new value in the block
    /// it just freed instead of growing the file by one collection per
    /// session — the attribute counterpart of
    /// [`vlen_replace_across_reopen_keeps_the_file_flat`].
    #[test]
    fn vlen_attr_replace_across_reopen_keeps_the_file_flat() {
        let path = temp_path("vlen_attr_reopen_flat");
        let payload_a = "a".repeat(8 * 1024);
        let payload_b = "b".repeat(8 * 1024);

        let writer = Hdf5Writer::create(&path).unwrap();
        writer
            .set_vlen_string_attribute(AttrTarget::Root, "note", &payload_a)
            .unwrap();
        writer.close().unwrap();

        let mut sizes = Vec::new();
        for i in 0..8 {
            let writer = Hdf5Writer::open_append(&path).unwrap();
            let payload = if i % 2 == 0 { &payload_b } else { &payload_a };
            writer
                .set_vlen_string_attribute(AttrTarget::Root, "note", payload)
                .unwrap();
            writer.close().unwrap();
            sizes.push(std::fs::metadata(&path).unwrap().len());
        }
        assert_eq!(&sizes[1..], &vec![sizes[0]; 7][..], "sizes: {sizes:?}");

        // The reused blocks still hold the last value.
        let reader = Hdf5Reader::open(&path).unwrap();
        let attr = reader.root_attr("note").unwrap().clone();
        assert_eq!(reader.attr_string_value(&attr).unwrap(), payload_a);

        std::fs::remove_file(&path).ok();
    }

    /// A numeric attribute replacing a vlen one goes through the same list
    /// owner, so the superseded collection is released even though the new
    /// value holds no heap reference: a later same-size vlen attribute must
    /// land in the freed block, making the file exactly as large as one that
    /// never stored the replaced value.
    #[test]
    fn numeric_replacing_a_vlen_attr_releases_its_collection() {
        let payload = "x".repeat(8 * 1024);
        let numeric = || {
            AttributeMessage::scalar_numeric(
                "x",
                DatatypeMessage::i32_type(),
                7i32.to_le_bytes().to_vec(),
            )
        };

        let path_a = temp_path("vlen_attr_cross_a");
        let writer = Hdf5Writer::create(&path_a).unwrap();
        writer
            .set_vlen_string_attribute(AttrTarget::Root, "x", &payload)
            .unwrap();
        writer.add_root_attribute(numeric()).unwrap();
        writer
            .set_vlen_string_attribute(AttrTarget::Root, "y", &payload)
            .unwrap();
        writer.close().unwrap();

        // The same end state written without the replaced vlen value.
        let path_b = temp_path("vlen_attr_cross_b");
        let writer = Hdf5Writer::create(&path_b).unwrap();
        writer.add_root_attribute(numeric()).unwrap();
        writer
            .set_vlen_string_attribute(AttrTarget::Root, "y", &payload)
            .unwrap();
        writer.close().unwrap();

        assert_eq!(
            std::fs::metadata(&path_a).unwrap().len(),
            std::fs::metadata(&path_b).unwrap().len()
        );

        let reader = Hdf5Reader::open(&path_a).unwrap();
        let y = reader.root_attr("y").unwrap().clone();
        assert_eq!(reader.attr_string_value(&y).unwrap(), payload);

        std::fs::remove_file(&path_a).ok();
        std::fs::remove_file(&path_b).ok();
    }

    /// Reopen/write/close cycles must not leak the object-header blocks
    /// finalize rewrites: the reopened root header, the reopened group
    /// header, and the modified chunked dataset's header are each freed
    /// before their replacements are allocated. The chunk rewrite itself is
    /// in place (unfiltered chunks never move), so a leak of any header
    /// block shows up as monotonic growth here.
    #[test]
    fn reopen_cycles_reuse_superseded_header_blocks() {
        let path = temp_path("header_reuse");
        {
            let writer = Hdf5Writer::create(&path).unwrap();
            writer.create_group("/", "g").unwrap();
            let idx = writer
                .create_chunked_dataset(
                    "g/data",
                    DatatypeMessage::i32_type(),
                    &[4],
                    &[u64::MAX],
                    &[4],
                )
                .unwrap();
            let seed: Vec<u8> = [1i32, 2, 3, 4]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            writer.write_chunk(idx, 0, &seed).unwrap();
            writer.close().unwrap();
        }

        let mut sizes = Vec::new();
        for i in 0..6i32 {
            let writer = Hdf5Writer::open_append(&path).unwrap();
            let data: Vec<u8> = [i; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
            writer.write_chunk(0, 0, &data).unwrap();
            writer.close().unwrap();
            sizes.push(std::fs::metadata(&path).unwrap().len());
        }
        assert_eq!(&sizes[1..], &vec![sizes[0]; 5][..], "sizes: {sizes:?}");

        // The reused header blocks still form a valid file.
        let reader = Hdf5Reader::open(&path).unwrap();
        let raw = reader.read_dataset_raw("g/data").unwrap();
        let values: Vec<i32> = raw
            .chunks(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values, vec![5, 5, 5, 5]);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn create_empty_file() {
        let path = temp_path("empty");

        let writer = Hdf5Writer::create(&path).unwrap();
        writer.close().unwrap();

        // Verify we can read it back
        let reader = Hdf5Reader::open(&path).unwrap();
        assert!(reader.dataset_names().is_empty());

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn create_single_dataset() {
        let path = temp_path("single");

        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_dataset("data", DatatypeMessage::f64_type(), &[4])
            .unwrap();
        let values: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0];
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        writer.write_dataset_raw(idx, &raw).unwrap();
        writer.close().unwrap();

        // Read back
        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_names(), vec!["data"]);
        assert_eq!(reader.dataset_shape("data").unwrap(), vec![4]);
        let readback = reader.read_dataset_raw("data").unwrap();
        assert_eq!(readback, raw);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn create_multiple_datasets() {
        let path = temp_path("multi");

        let writer = Hdf5Writer::create(&path).unwrap();

        let idx0 = writer
            .create_dataset("ints", DatatypeMessage::i32_type(), &[3])
            .unwrap();
        let i_data: Vec<u8> = [10i32, 20, 30]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_dataset_raw(idx0, &i_data).unwrap();

        let idx1 = writer
            .create_dataset("floats", DatatypeMessage::f32_type(), &[2, 2])
            .unwrap();
        let f_data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_dataset_raw(idx1, &f_data).unwrap();

        writer.close().unwrap();

        let reader = Hdf5Reader::open(&path).unwrap();
        let names = reader.dataset_names();
        assert!(names.contains(&"ints"));
        assert!(names.contains(&"floats"));
        assert_eq!(reader.dataset_shape("ints").unwrap(), vec![3]);
        assert_eq!(reader.dataset_shape("floats").unwrap(), vec![2, 2]);
        assert_eq!(reader.read_dataset_raw("ints").unwrap(), i_data);
        assert_eq!(reader.read_dataset_raw("floats").unwrap(), f_data);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn data_size_mismatch() {
        let path = temp_path("mismatch");

        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_dataset("x", DatatypeMessage::u8_type(), &[4])
            .unwrap();
        let err = writer.write_dataset_raw(idx, &[1, 2, 3]); // 3 bytes instead of 4
        assert!(err.is_err());

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn create_chunked_dataset_simple() {
        let path = temp_path("chunked_simple");

        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_chunked_dataset(
                "data",
                DatatypeMessage::f64_type(),
                &[0, 4],        // start empty
                &[u64::MAX, 4], // unlimited first dim
                &[1, 4],        // chunk = [1, 4]
            )
            .unwrap();

        // Write 3 frames (chunks)
        for frame in 0..3u64 {
            let values: Vec<f64> = (0..4).map(|i| (frame * 4 + i) as f64).collect();
            let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            writer.write_chunk(idx, frame, &raw).unwrap();
        }

        // Extend dimensions
        writer.extend_dataset(idx, &[3, 4]).unwrap();

        writer.close().unwrap();

        // Read back
        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_names(), vec!["data"]);
        assert_eq!(reader.dataset_shape("data").unwrap(), vec![3, 4]);

        let raw = reader.read_dataset_raw("data").unwrap();
        let values: Vec<f64> = raw
            .chunks(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), 12);
        for (i, val) in values.iter().enumerate() {
            assert_eq!(*val, i as f64);
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn chunked_dataset_many_frames() {
        let path = temp_path("chunked_many");

        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_chunked_dataset(
                "frames",
                DatatypeMessage::i32_type(),
                &[0, 2],
                &[u64::MAX, 2],
                &[1, 2],
            )
            .unwrap();

        let n_frames = 10u64;
        for frame in 0..n_frames {
            let values = [(frame * 2) as i32, (frame * 2 + 1) as i32];
            let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            writer.write_chunk(idx, frame, &raw).unwrap();
        }

        writer.extend_dataset(idx, &[n_frames, 2]).unwrap();
        writer.close().unwrap();

        // Read back
        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_shape("frames").unwrap(), vec![10, 2]);

        let raw = reader.read_dataset_raw("frames").unwrap();
        let values: Vec<i32> = raw
            .chunks(4)
            .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), 20);
        for (i, val) in values.iter().enumerate() {
            assert_eq!(*val, i as i32);
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn create_fixed_array_dataset_roundtrip() {
        let path = temp_path("fixed_array");

        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_fixed_array_dataset(
                "grid",
                DatatypeMessage::i32_type(),
                &[4, 6], // 4x6 grid
                &[2, 3], // chunk = 2x3
            )
            .unwrap();

        // Write all chunks: 2x2 = 4 chunks
        // chunk (0,0): rows 0-1, cols 0-2
        let c00: Vec<u8> = [0i32, 1, 2, 6, 7, 8]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_chunk_fixed_array(idx, &[0, 0], &c00).unwrap();

        // chunk (0,1): rows 0-1, cols 3-5
        let c01: Vec<u8> = [3i32, 4, 5, 9, 10, 11]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_chunk_fixed_array(idx, &[0, 1], &c01).unwrap();

        // chunk (1,0): rows 2-3, cols 0-2
        let c10: Vec<u8> = [12i32, 13, 14, 18, 19, 20]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_chunk_fixed_array(idx, &[1, 0], &c10).unwrap();

        // chunk (1,1): rows 2-3, cols 3-5
        let c11: Vec<u8> = [15i32, 16, 17, 21, 22, 23]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_chunk_fixed_array(idx, &[1, 1], &c11).unwrap();

        writer.close().unwrap();

        // Read back
        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_names(), vec!["grid"]);
        assert_eq!(reader.dataset_shape("grid").unwrap(), vec![4, 6]);

        let raw = reader.read_dataset_raw("grid").unwrap();
        let values: Vec<i32> = raw
            .chunks(4)
            .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), 24);
        for (i, val) in values.iter().enumerate() {
            assert_eq!(*val, i as i32);
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn fixed_array_paged_dblk_disk_size() {
        let ctx = FormatContext {
            sizeof_addr: 8,
            sizeof_size: 8,
        };
        // 1024 elements per page (bits=10). 3000 chunks => 3 pages.
        let hdr = FixedArrayHeader::new_for_chunks(&ctx, 3000);
        assert!(hdr.is_paged());
        assert_eq!(hdr.npages(), 3);
        // prefix: 4+1+1+8 + bitmap(1) + cksum(4) = 19
        // elements: 3000 * 8 = 24000 ; per-page cksum: 3 * 4 = 12
        assert_eq!(fixed_array_dblk_disk_size(&ctx, &hdr), 19 + 24000 + 12);

        // Non-paged: 1000 elements. prefix(14) + 1000*8 + cksum(4).
        let small = FixedArrayHeader::new_for_chunks(&ctx, 1000);
        assert!(!small.is_paged());
        assert_eq!(fixed_array_dblk_disk_size(&ctx, &small), 14 + 8000 + 4);
    }

    #[test]
    fn fixed_array_paged_encode_matches_reader_layout() {
        let ctx = FormatContext {
            sizeof_addr: 8,
            sizeof_size: 8,
        };
        let mut hdr = FixedArrayHeader::new_for_chunks(&ctx, 2500);
        hdr.data_blk_addr = 0x9000;
        let npages = hdr.npages() as usize; // ceil(2500/1024) = 3

        let mut dblk = FixedArrayDataBlock::new_unfiltered(0x1000, 2500);
        for (i, e) in dblk.elements.iter_mut().enumerate() {
            *e = 0x10000 + (i as u64) * 0x100;
        }

        let encoded = encode_fixed_array_dblk(&ctx, &hdr, &dblk);
        assert_eq!(encoded.len() as u64, fixed_array_dblk_disk_size(&ctx, &hdr));

        // Decode the prefix and pages exactly as the reader does.
        let prefix = FixedArrayPagedPrefix::decode(&encoded, &ctx, npages as u64).unwrap();
        assert_eq!(prefix.header_addr, 0x1000);
        for p in 0..npages {
            assert!(prefix.page_initialized(p), "page {p} should be initialized");
        }

        let dblk_page_nelmts = hdr.dblk_page_nelmts() as usize;
        let page_stride = dblk_page_nelmts * 8 + 4;
        let mut recovered = Vec::new();
        for p in 0..npages {
            let page_nelmts = if p + 1 == npages {
                2500 - p * dblk_page_nelmts
            } else {
                dblk_page_nelmts
            };
            let off = prefix.prefix_size + p * page_stride;
            let page_buf = &encoded[off..];
            let addrs = crate::format::chunk_index::fixed_array::decode_unfiltered_page(
                page_buf,
                &ctx,
                page_nelmts,
            )
            .unwrap();
            recovered.extend(addrs);
        }
        assert_eq!(recovered, dblk.elements);
    }

    #[test]
    fn fixed_array_paged_decode_roundtrip_with_uninitialized_page() {
        let ctx = FormatContext {
            sizeof_addr: 8,
            sizeof_size: 8,
        };
        let hdr = FixedArrayHeader::new_for_chunks(&ctx, 2500);
        let npages = hdr.npages() as usize; // 3
        let page = hdr.dblk_page_nelmts() as usize; // 1024

        // Populate pages 0 and 2; leave page 1 entirely undefined so its
        // bitmap bit stays clear on encode.
        let mut dblk = FixedArrayDataBlock::new_unfiltered(0x1000, 2500);
        for i in (0..page).chain(2 * page..2500) {
            dblk.elements[i] = 0x10000 + (i as u64) * 0x100;
        }

        let mut encoded = encode_fixed_array_dblk(&ctx, &hdr, &dblk);
        let prefix = FixedArrayPagedPrefix::decode(&encoded, &ctx, npages as u64).unwrap();
        assert!(prefix.page_initialized(0));
        assert!(!prefix.page_initialized(1));
        assert!(prefix.page_initialized(2));

        // Corrupt the uninitialized page's bytes the way libhdf5 leaves
        // them: arbitrary, no valid checksum. Decode must not look at it.
        let page_stride = page * 8 + 4;
        let p1 = prefix.prefix_size + page_stride;
        for b in &mut encoded[p1..p1 + page_stride] {
            *b = 0x5A;
        }

        let decoded = decode_fixed_array_dblk(&ctx, &hdr, &encoded, 0).unwrap();
        assert_eq!(decoded.elements, dblk.elements);
        assert_eq!(decoded.header_addr, 0x1000);
    }

    #[test]
    fn fixed_array_paged_decode_filtered_roundtrip() {
        let ctx = FormatContext {
            sizeof_addr: 8,
            sizeof_size: 8,
        };
        let chunk_size_len = 4usize;
        let hdr = FixedArrayHeader::new_for_filtered_chunks(&ctx, 1500, chunk_size_len as u8);
        assert!(hdr.is_paged());

        let mut dblk = FixedArrayDataBlock::new_filtered(0x2000, 1500);
        for (i, e) in dblk.filtered_elements.iter_mut().enumerate() {
            e.address = 0x8000 + (i as u64) * 0x40;
            e.chunk_size = 100 + i as u64;
            e.filter_mask = (i % 3) as u32;
        }

        let encoded = encode_fixed_array_dblk(&ctx, &hdr, &dblk);
        assert_eq!(encoded.len() as u64, fixed_array_dblk_disk_size(&ctx, &hdr));
        let decoded = decode_fixed_array_dblk(&ctx, &hdr, &encoded, chunk_size_len).unwrap();
        assert_eq!(decoded.filtered_elements, dblk.filtered_elements);
        assert_eq!(decoded.client_id, FA_CLIENT_FILT_CHUNK);
    }

    #[test]
    fn create_fixed_array_paged_dataset_roundtrip() {
        let path = temp_path("fixed_array_paged");

        // 1D dataset of 3000 elements, chunk size 1 => 3000 chunks.
        // 3000 > 1024 (one page) => the FA data block must be paged.
        let n: usize = 3000;
        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_fixed_array_dataset("paged", DatatypeMessage::i32_type(), &[n as u64], &[1])
            .unwrap();

        for i in 0..n {
            let v = (i as i32).to_le_bytes();
            writer
                .write_chunk_fixed_array(idx, &[i as u64], &v)
                .unwrap();
        }
        writer.close().unwrap();

        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_shape("paged").unwrap(), vec![n as u64]);
        let raw = reader.read_dataset_raw("paged").unwrap();
        let values: Vec<i32> = raw
            .chunks(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), n);
        for (i, v) in values.iter().enumerate() {
            assert_eq!(*v, i as i32, "element {i}");
        }

        std::fs::remove_file(&path).ok();
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn create_filtered_fixed_array_dataset_roundtrip() {
        // Small compressed fixed-shape chunked dataset: flat filtered FA.
        let path = temp_path("fixed_array_filt");

        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_fixed_array_dataset_with_pipeline(
                "grid",
                DatatypeMessage::i32_type(),
                &[4, 6], // 4x6 grid
                &[2, 3], // chunk = 2x3 => 2x2 = 4 chunks
                FilterPipeline::deflate(6),
            )
            .unwrap();

        let c00: Vec<u8> = [0i32, 1, 2, 6, 7, 8]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_chunk_fixed_array(idx, &[0, 0], &c00).unwrap();
        let c01: Vec<u8> = [3i32, 4, 5, 9, 10, 11]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_chunk_fixed_array(idx, &[0, 1], &c01).unwrap();
        let c10: Vec<u8> = [12i32, 13, 14, 18, 19, 20]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_chunk_fixed_array(idx, &[1, 0], &c10).unwrap();
        let c11: Vec<u8> = [15i32, 16, 17, 21, 22, 23]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_chunk_fixed_array(idx, &[1, 1], &c11).unwrap();

        writer.close().unwrap();

        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_shape("grid").unwrap(), vec![4, 6]);
        let raw = reader.read_dataset_raw("grid").unwrap();
        let values: Vec<i32> = raw
            .chunks(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), 24);
        for (i, v) in values.iter().enumerate() {
            assert_eq!(*v, i as i32, "element {i}");
        }

        std::fs::remove_file(&path).ok();
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn create_filtered_fixed_array_paged_dataset_roundtrip() {
        // Large compressed fixed-shape chunked dataset (>1024 chunks): the
        // filtered FA data block must be paged.
        let path = temp_path("fixed_array_filt_paged");

        let n: usize = 3000;
        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_fixed_array_dataset_with_pipeline(
                "paged",
                DatatypeMessage::i32_type(),
                &[n as u64],
                &[1],
                FilterPipeline::deflate(6),
            )
            .unwrap();

        for i in 0..n {
            let v = (i as i32).to_le_bytes();
            writer
                .write_chunk_fixed_array(idx, &[i as u64], &v)
                .unwrap();
        }
        writer.close().unwrap();

        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_shape("paged").unwrap(), vec![n as u64]);
        let raw = reader.read_dataset_raw("paged").unwrap();
        let values: Vec<i32> = raw
            .chunks(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), n);
        for (i, v) in values.iter().enumerate() {
            assert_eq!(*v, i as i32, "element {i}");
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn filtered_fixed_array_dblk_disk_size_and_encode() {
        // Cross-check filtered FA data-block sizing against the encoded length,
        // for both flat and paged layouts.
        let ctx = FormatContext {
            sizeof_addr: 8,
            sizeof_size: 8,
        };
        let csl = 3u8; // chunk_size_len
        let elem_size = 8 + csl as usize + 4; // addr + size + filter_mask

        // Flat: 100 chunks. prefix(14) + 100*elem_size + cksum(4).
        let mut flat = FixedArrayHeader::new_for_filtered_chunks(&ctx, 100, csl);
        flat.data_blk_addr = 0x4000;
        assert!(!flat.is_paged());
        assert_eq!(
            fixed_array_dblk_disk_size(&ctx, &flat),
            (14 + 100 * elem_size + 4) as u64
        );
        let flat_dblk = FixedArrayDataBlock::new_filtered(0x1000, 100);
        assert_eq!(
            encode_fixed_array_dblk(&ctx, &flat, &flat_dblk).len() as u64,
            fixed_array_dblk_disk_size(&ctx, &flat)
        );

        // Paged: 2500 chunks => 3 pages. prefix(4+1+1+8+1+4=19)
        // + 2500*elem_size + 3*cksum(4).
        let mut paged = FixedArrayHeader::new_for_filtered_chunks(&ctx, 2500, csl);
        paged.data_blk_addr = 0x9000;
        assert!(paged.is_paged());
        assert_eq!(paged.npages(), 3);
        assert_eq!(
            fixed_array_dblk_disk_size(&ctx, &paged),
            (19 + 2500 * elem_size + 12) as u64
        );
        let mut paged_dblk = FixedArrayDataBlock::new_filtered(0x1000, 2500);
        for (i, e) in paged_dblk.filtered_elements.iter_mut().enumerate() {
            e.address = 0x10000 + (i as u64) * 0x100;
            e.chunk_size = (i % 200) as u64;
        }
        let encoded = encode_fixed_array_dblk(&ctx, &paged, &paged_dblk);
        assert_eq!(
            encoded.len() as u64,
            fixed_array_dblk_disk_size(&ctx, &paged)
        );

        // Decode the paged prefix + pages as the reader does.
        let npages = paged.npages() as usize;
        let prefix = FixedArrayPagedPrefix::decode(&encoded, &ctx, npages as u64).unwrap();
        for p in 0..npages {
            assert!(prefix.page_initialized(p), "page {p}");
        }
        let dblk_page_nelmts = paged.dblk_page_nelmts() as usize;
        let page_stride = dblk_page_nelmts * elem_size + 4;
        let mut recovered = Vec::new();
        for p in 0..npages {
            let page_nelmts = if p + 1 == npages {
                2500 - p * dblk_page_nelmts
            } else {
                dblk_page_nelmts
            };
            let off = prefix.prefix_size + p * page_stride;
            let elems = crate::format::chunk_index::fixed_array::decode_filtered_page(
                &encoded[off..],
                &ctx,
                page_nelmts,
                csl as usize,
            )
            .unwrap();
            recovered.extend(elems);
        }
        assert_eq!(recovered, paged_dblk.filtered_elements);
    }

    #[test]
    fn create_btree_v2_dataset_roundtrip() {
        let path = temp_path("btree_v2");

        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_btree_v2_dataset(
                "data",
                DatatypeMessage::f64_type(),
                &[0, 0],               // start empty
                &[u64::MAX, u64::MAX], // both dims unlimited
                &[2, 3],               // chunk = 2x3
            )
            .unwrap();

        // Write chunks for a 4x6 dataset
        // chunk (0,0)
        let c00: Vec<u8> = [0.0f64, 1.0, 2.0, 6.0, 7.0, 8.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_chunk_btree_v2(idx, &[0, 0], &c00).unwrap();

        // chunk (0,1)
        let c01: Vec<u8> = [3.0f64, 4.0, 5.0, 9.0, 10.0, 11.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_chunk_btree_v2(idx, &[0, 1], &c01).unwrap();

        // chunk (1,0)
        let c10: Vec<u8> = [12.0f64, 13.0, 14.0, 18.0, 19.0, 20.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_chunk_btree_v2(idx, &[1, 0], &c10).unwrap();

        // chunk (1,1)
        let c11: Vec<u8> = [15.0f64, 16.0, 17.0, 21.0, 22.0, 23.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_chunk_btree_v2(idx, &[1, 1], &c11).unwrap();

        writer.extend_dataset(idx, &[4, 6]).unwrap();
        writer.close().unwrap();

        // Read back
        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_names(), vec!["data"]);
        assert_eq!(reader.dataset_shape("data").unwrap(), vec![4, 6]);

        let raw = reader.read_dataset_raw("data").unwrap();
        let values: Vec<f64> = raw
            .chunks(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), 24);
        for (i, val) in values.iter().enumerate() {
            assert_eq!(*val, i as f64);
        }

        std::fs::remove_file(&path).ok();
    }

    /// Bytes one chunk of [`btree_v2_flush_probe`]'s dataset occupies: one f64
    /// element, which is also what the file grows by per chunk.
    const BT2_PROBE_CHUNK: u64 = 8;

    /// Write chunks of a 1x1-chunked 2-D BT2 dataset, flushing at each batch
    /// boundary, and report `(published node blocks, file length)` after every
    /// flush. Chunks are addressed down column 0 so the record count — and
    /// hence the tree's shape — grows one record at a time.
    fn btree_v2_flush_probe(
        path: &std::path::Path,
        batches: &[u64],
    ) -> Vec<(Vec<crate::format::chunk_index::btree_v2::Bt2NodeBlock>, u64)> {
        let writer = Hdf5Writer::create(path).unwrap();
        let idx = writer
            .create_btree_v2_dataset(
                "data",
                DatatypeMessage::f64_type(),
                &[0, 0],
                &[u64::MAX, u64::MAX],
                &[1, 1],
            )
            .unwrap();
        let mut written = 0u64;
        let mut out = Vec::new();
        for &upto in batches {
            while written < upto {
                writer
                    .write_chunk_btree_v2(idx, &[written, 0], &(written as f64).to_le_bytes())
                    .unwrap();
                written += 1;
            }
            writer.flush_dataset(idx).unwrap();
            let nodes = writer
                .ds(idx)
                .lock()
                .btree_v2
                .as_ref()
                .unwrap()
                .nodes
                .clone();
            out.push((nodes, std::fs::metadata(path).unwrap().len()));
        }
        writer.extend_dataset(idx, &[written.max(1), 1]).unwrap();
        writer.close().unwrap();
        out
    }

    /// Node addresses of BT2 dataset `idx`'s published tree, in tree order.
    fn btree_v2_node_addrs(writer: &Hdf5Writer, idx: usize) -> Vec<u64> {
        let ds = writer.ds(idx);
        let m = ds.lock();
        m.btree_v2
            .as_ref()
            .unwrap()
            .nodes
            .iter()
            .map(|b| b.addr)
            .collect()
    }

    /// A flush gives up every block its new tree does not keep: the old block
    /// of each node it moved as well as the blocks of nodes the tree no longer
    /// has. Outside SWMR no reader can still hold the previous header, so they
    /// go back to the allocator instead of being stranded. Dropping records is
    /// what a removal path would do — [`Bt2ChunkIndex`] has none today, so the
    /// test drops them itself.
    #[test]
    fn a_btree_v2_flush_frees_the_node_blocks_its_tree_gave_up() {
        use crate::format::chunk_index::btree_v2::BT2_NODE_SIZE;

        let path = temp_path("bt2_node_shrink");
        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_btree_v2_dataset(
                "data",
                DatatypeMessage::f64_type(),
                &[0, 0],
                &[u64::MAX, u64::MAX],
                &[1, 1],
            )
            .unwrap();
        // 85 records is one past a leaf, so the tree is two leaves and a root.
        for i in 0..85u64 {
            writer
                .write_chunk_btree_v2(idx, &[i, 0], &(i as f64).to_le_bytes())
                .unwrap();
        }
        writer.flush_dataset(idx).unwrap();
        let mut grown = btree_v2_node_addrs(&writer, idx);
        assert_eq!(grown.len(), 3, "expected two leaves and a root");

        // Back to 84 records: one leaf, which differs from both old leaves.
        {
            let ds = writer.ds(idx);
            let mut m = ds.lock();
            let bt2 = m.btree_v2.as_mut().unwrap();
            bt2.index.records.truncate(84);
            bt2.unflushed = true;
        }
        writer.flush_dataset(idx).unwrap();
        let shrunk = btree_v2_node_addrs(&writer, idx);
        assert_eq!(shrunk.len(), 1, "expected a single leaf");
        assert!(
            !grown.contains(&shrunk[0]),
            "the changed leaf was written over a published block"
        );

        // All three published blocks went back to the allocator, not on the
        // floor: the next three node-sized allocations are exactly them.
        let mut reused: Vec<u64> = (0..3)
            .map(|_| {
                writer
                    .allocator
                    .allocate(BT2_NODE_SIZE as u64, FreeSpaceClass::Metadata)
            })
            .collect();
        reused.sort_unstable();
        grown.sort_unstable();
        assert_eq!(reused, grown, "a superseded node block was not freed");

        writer.extend_dataset(idx, &[85, 1]).unwrap();
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// Under SWMR a reader may still be walking from the header it loaded
    /// before a flush, so the flush must leave every block that header reaches
    /// untouched. A record inserted ahead of the others is the hard case: the
    /// first leaf keeps its record count while every record in it shifts, so a
    /// leaf rewritten in place passes the reader's count and checksum checks
    /// and hands it the new records under the old separators.
    #[test]
    fn a_btree_v2_flush_leaves_the_tree_a_published_header_reaches_intact() {
        use crate::format::chunk_index::btree_v2::{collect_btree_v2_records, Bt2Header};

        struct Bytes<'a>(&'a [u8]);
        impl crate::format::BlockReader for Bytes<'_> {
            fn read_block(
                &mut self,
                offset: u64,
                len: usize,
            ) -> crate::format::FormatResult<Vec<u8>> {
                let start = (offset as usize).min(self.0.len());
                let end = (start + len).min(self.0.len());
                Ok(self.0[start..end].to_vec())
            }
        }

        let path = temp_path("bt2_published_intact");
        let ctx = FormatContext {
            sizeof_addr: 8,
            sizeof_size: 8,
        };
        let mut writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_btree_v2_dataset(
                "data",
                DatatypeMessage::f64_type(),
                &[0, 0],
                &[u64::MAX, u64::MAX],
                &[1, 1],
            )
            .unwrap();
        // 200 records down column 0: a root over three leaves.
        for i in 0..200u64 {
            writer
                .write_chunk_btree_v2(idx, &[i, 0], &(i as f64 + 1.0).to_le_bytes())
                .unwrap();
        }
        writer.finalize_for_swmr().unwrap();
        let hdr_addr = writer
            .ds(idx)
            .lock()
            .btree_v2
            .as_ref()
            .unwrap()
            .bt2_header_addr;
        let before = std::fs::read(&path).unwrap();
        let published = Bt2Header::decode(&before[hdr_addr as usize..], &ctx).unwrap();
        let records = collect_btree_v2_records(&published, &ctx, &mut Bytes(&before)).unwrap();
        assert_eq!(published.total_num_records, 200);

        // [0, 1] sorts between [0, 0] and [1, 0]: every record of the first
        // leaf shifts right by one, and its count does not change.
        writer
            .write_chunk_btree_v2(idx, &[0, 1], &1000f64.to_le_bytes())
            .unwrap();
        writer.flush_dataset(idx).unwrap();
        let after = std::fs::read(&path).unwrap();
        let current = Bt2Header::decode(&after[hdr_addr as usize..], &ctx).unwrap();
        assert_eq!(current.total_num_records, 201);
        let walked = collect_btree_v2_records(&published, &ctx, &mut Bytes(&after)).unwrap();
        let rec = published.record_size as usize;
        assert!(
            walked == records,
            "the tree the published header reaches changed under it: record {} of {} differs",
            walked
                .chunks(rec)
                .zip(records.chunks(rec))
                .position(|(a, b)| a != b)
                .unwrap_or(walked.len().min(records.len()) / rec),
            records.len() / rec
        );

        writer.extend_dataset(idx, &[200, 2]).unwrap();
        writer.close().unwrap();
        let reader = Hdf5Reader::open(&path).unwrap();
        let values: Vec<f64> = reader
            .read_dataset_raw("data")
            .unwrap()
            .chunks(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), 400);
        for r in 0..200usize {
            assert_eq!(values[2 * r], r as f64 + 1.0, "chunk [{r}, 0]");
            let want = if r == 0 { 1000.0 } else { 0.0 };
            assert_eq!(values[2 * r + 1], want, "chunk [{r}, 1]");
        }
        std::fs::remove_file(&path).ok();
    }

    /// A v2 B-tree whose header declares a non-default node size — libhdf5
    /// built with a different `H5D_BT2_NODE_SIZE`, or any other writer —
    /// reopens for append: the reconstruction adopts the header's node_size,
    /// split and merge instead of refusing everything but 2048, and the next
    /// flush re-serializes at that size (upstream allocates every node at
    /// `hdr->node_size`, H5B2leaf.c / H5B2internal.c).
    #[test]
    fn a_btree_v2_with_a_foreign_node_size_reopens_and_grows() {
        let path = temp_path("bt2_foreign_node_size");
        {
            let writer = Hdf5Writer::create(&path).unwrap();
            let idx = writer
                .create_btree_v2_dataset(
                    "data",
                    DatatypeMessage::f64_type(),
                    &[0, 0],
                    &[u64::MAX, u64::MAX],
                    &[1, 1],
                )
                .unwrap();
            // Act as a foreign writer: 512-byte nodes, non-default tuning.
            // record_size 24 => a 512-byte leaf holds 20 records, so 85
            // records make a depth-1 tree of 512-byte blocks.
            {
                let ds = writer.ds(idx);
                let mut m = ds.lock();
                let index = &mut m.btree_v2.as_mut().unwrap().index;
                index.node_size = 512;
                index.split_percent = 90;
                index.merge_percent = 30;
            }
            for i in 0..85u64 {
                writer
                    .write_chunk_btree_v2(idx, &[i, 0], &(i as f64).to_le_bytes())
                    .unwrap();
            }
            writer.extend_dataset(idx, &[85, 1]).unwrap();
            writer.close().unwrap();
        }
        {
            let writer = Hdf5Writer::open_append(&path).unwrap();
            let idx = writer.dataset_index("data").unwrap();
            {
                let ds = writer.ds(idx);
                let m = ds.lock();
                let index = &m.btree_v2.as_ref().unwrap().index;
                assert_eq!(index.node_size, 512, "header node_size not adopted");
                assert_eq!(index.split_percent, 90);
                assert_eq!(index.merge_percent, 30);
                assert_eq!(index.records.len(), 85, "records not walked back");
            }
            for i in 85..115u64 {
                writer
                    .write_chunk_btree_v2(idx, &[i, 0], &(i as f64).to_le_bytes())
                    .unwrap();
            }
            writer.extend_dataset(idx, &[115, 1]).unwrap();
            writer.close().unwrap();
        }

        let reader = Hdf5Reader::open(&path).unwrap();
        let raw = reader.read_dataset_raw("data").unwrap();
        let values: Vec<f64> = raw
            .chunks(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), 115);
        for (i, v) in values.iter().enumerate() {
            assert_eq!(*v, i as f64, "element {i}");
        }
        std::fs::remove_file(&path).ok();
    }

    /// A freed node block goes to whichever node next needs one, and that node
    /// may hold fewer records than the block's previous occupant. The node
    /// image is padded to the whole block so writing it overwrites the block,
    /// not a prefix of it — otherwise the block keeps the tail of the fuller
    /// node, stale records sitting in a live node block.
    #[test]
    fn a_recycled_btree_v2_node_block_holds_no_stale_records() {
        let path = temp_path("bt2_node_blocks");
        // 84 is one full leaf; 85 splits it into 83 + 1 and frees it; 86 refills
        // the first leaf and frees the 83-record block; 87 grows the last leaf
        // to two records, which takes a freed block.
        let probe = btree_v2_flush_probe(&path, &[84, 85, 86, 87]);
        let (last, earlier) = probe.split_last().unwrap();
        let used = |image: &[u8]| image.iter().rposition(|&b| b != 0).map_or(0, |p| p + 1);
        assert!(
            last.0.iter().any(|b| earlier
                .iter()
                .flat_map(|(nodes, _)| nodes)
                .any(|old| old.addr == b.addr && used(&old.image) > used(&b.image))),
            "this test needs a node written over a block that held a fuller one"
        );

        let bytes = std::fs::read(&path).unwrap();
        for b in &last.0 {
            let block = &bytes[b.addr as usize..b.addr as usize + b.image.len()];
            assert!(
                block == b.image.as_slice(),
                "node block at {:#x} holds {} bytes past its image's {}",
                b.addr,
                used(block),
                used(&b.image)
            );
        }
        std::fs::remove_file(&path).ok();
    }

    /// The published node blocks are the single owner of the tree's file
    /// space, and a flush moves only the nodes that changed. Re-flushing an
    /// unchanged index writes nothing; an append moves only the right end of
    /// each level — the last node, and its left neighbour on the flush where
    /// the level divides exactly ([`Bt2Tree::build`]). Outside SWMR the blocks
    /// a flush gives up are reused, so a flush per record does not grow the
    /// file by a path per flush.
    ///
    /// [`Bt2Tree::build`]: crate::format::chunk_index::btree_v2::Bt2Tree::build
    #[test]
    fn a_btree_v2_flush_moves_only_the_nodes_an_append_changes() {
        use crate::format::chunk_index::btree_v2::BT2_NODE_SIZE;

        let path = temp_path("bt2_pool_growth");
        let mut batches = vec![84u64, 84];
        batches.extend(85..=400);
        batches.push(400);
        let probe = btree_v2_flush_probe(&path, &batches);
        for i in 1..probe.len() {
            let (prev, cur) = (&probe[i - 1].0, &probe[i].0);
            for d in 0..=cur.last().unwrap().depth {
                let level = |nodes: &[crate::format::chunk_index::btree_v2::Bt2NodeBlock]| {
                    nodes
                        .iter()
                        .filter(|b| b.depth == d)
                        .map(|b| b.addr)
                        .collect::<Vec<u64>>()
                };
                let (p, c) = (level(prev), level(cur));
                let fixed = c.len().saturating_sub(2).min(p.len());
                assert_eq!(
                    c[..fixed],
                    p[..fixed],
                    "flush {i} moved a depth-{d} node left of the append"
                );
            }
        }
        // The unchanged re-flushes keep every block and grow nothing.
        assert_eq!(probe[1], probe[0]);
        assert_eq!(probe[probe.len() - 1], probe[probe.len() - 2]);

        // Node space is the live tree plus what one flush can have freed for
        // the next: at most two nodes per level, the root's included.
        let node = BT2_NODE_SIZE as u64;
        let (first_nodes, first_len) = (&probe[0].0, probe[0].1);
        let (nodes, len) = (&probe[probe.len() - 1].0, probe[probe.len() - 1].1);
        let levels = u64::from(nodes.last().unwrap().depth) + 1;
        let data = (400 - 84) * BT2_PROBE_CHUNK;
        let bound = first_len - first_nodes.len() as u64 * node
            + data
            + (nodes.len() as u64 + 2 * levels) * node;
        assert!(
            len <= bound,
            "{} flushes left the file at {len} bytes, past the {bound} the live \
             tree and one flush of freed blocks need",
            probe.len()
        );
        std::fs::remove_file(&path).ok();
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_batch_write_roundtrip() {
        let path = temp_path("parallel_batch");

        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_chunked_dataset(
                "data",
                DatatypeMessage::i32_type(),
                &[0, 4],
                &[u64::MAX, 4],
                &[1, 4],
            )
            .unwrap();

        // Prepare chunks
        let chunks_data: Vec<(u64, Vec<u8>)> = (0..8u64)
            .map(|frame| {
                let values: Vec<i32> = (0..4).map(|i| (frame * 4 + i) as i32).collect();
                let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                (frame, raw)
            })
            .collect();

        let batch: Vec<(u64, &[u8])> = chunks_data
            .iter()
            .map(|(idx, data)| (*idx, data.as_slice()))
            .collect();

        writer.write_chunks_batch(idx, &batch).unwrap();
        writer.extend_dataset(idx, &[8, 4]).unwrap();
        writer.close().unwrap();

        // Read back
        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_shape("data").unwrap(), vec![8, 4]);
        let raw = reader.read_dataset_raw("data").unwrap();
        let values: Vec<i32> = raw
            .chunks(4)
            .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), 32);
        for (i, val) in values.iter().enumerate() {
            assert_eq!(*val, i as i32);
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn swmr_writer_append_frames() {
        use crate::io::swmr::SwmrWriter;

        // Per-call unique path so concurrent cargo invocations and
        // kernel-side flock release races cannot collide.
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_swmr_append_{}_{}.h5",
            std::process::id(),
            n
        ));

        let mut swmr = SwmrWriter::create(&path).unwrap();
        let idx = swmr
            .create_streaming_dataset("detector", DatatypeMessage::u16_type(), &[4, 4])
            .unwrap();

        swmr.start_swmr().unwrap();

        // Append 5 frames
        for frame in 0..5u16 {
            let data: Vec<u16> = (0..16).map(|i| frame * 16 + i).collect();
            let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            swmr.append_frame(idx, &raw).unwrap();
        }

        swmr.flush().unwrap();
        swmr.close().unwrap();

        // Read back
        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_shape("detector").unwrap(), vec![5, 4, 4]);

        let raw = reader.read_dataset_raw("detector").unwrap();
        let values: Vec<u16> = raw
            .chunks(2)
            .map(|chunk| u16::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), 80); // 5 * 4 * 4
                                      // Verify first frame
        for (i, val) in values.iter().enumerate().take(16) {
            assert_eq!(*val, i as u16);
        }
        // Verify last frame
        for (i, val) in values[64..80].iter().enumerate() {
            assert_eq!(*val, 4 * 16 + i as u16);
        }

        std::fs::remove_file(&path).ok();
    }

    /// Chunks whose size is no multiple of eight start where the last one
    /// ended. Aligning each one left a fragment on the free list per frame,
    /// which every later draw scanned, so an append cost grew with the frame
    /// count.
    #[test]
    fn swmr_appends_of_odd_sized_frames_leave_the_free_list_empty() {
        use crate::io::swmr::SwmrWriter;
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_swmr_odd_frames_{}_{}.h5",
            std::process::id(),
            n
        ));

        let mut swmr = SwmrWriter::create(&path).unwrap();
        let idx = swmr
            .create_streaming_dataset("frames", DatatypeMessage::u8_type(), &[5])
            .unwrap();
        swmr.start_swmr().unwrap();
        let frames = 4096u32;
        for frame in 0..frames {
            swmr.append_frame(idx, &[frame as u8; 5]).unwrap();
            if frame % 512 == 511 {
                swmr.flush().unwrap();
            }
        }
        assert_eq!(swmr.writer_mut().allocator.free_blocks(), vec![]);
        swmr.close().unwrap();

        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_shape("frames").unwrap(), vec![4096, 5]);
        let raw = reader.read_dataset_raw("frames").unwrap();
        assert!(raw.chunks(5).enumerate().all(|(i, f)| f == [i as u8; 5]));

        std::fs::remove_file(&path).ok();
    }

    /// A block the extensible array creates is held, and written once, at
    /// flush, with the entry it was created for: a data block off the index
    /// block, a super block with its first data block, and a page of the
    /// first paged data block. Until then the file has nothing at either
    /// address, so neither is written a first time all undefined.
    #[test]
    fn a_new_extensible_array_block_is_written_once_at_flush() {
        let path = temp_path("ea_new_block_once");
        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_chunked_dataset(
                "frames",
                DatatypeMessage::u8_type(),
                &[0, 1],
                &[u64::MAX, 1],
                &[1, 1],
            )
            .unwrap();
        // The block at `addr` whose checksum checks, if the file has it.
        let on_file = |addr: u64, len: usize| {
            let buf = writer.handle.read_at_most(addr, len).unwrap();
            let ck = len - 4;
            (buf.len() == len
                && buf[ck..]
                    == crate::format::checksum::checksum_metadata(&buf[..ck]).to_le_bytes())
            .then_some(buf)
        };
        // Under the default parameters: past the index block's 4 entries,
        // past its direct data blocks' 240, and past super blocks 0 to 12.
        let chunks = [4u64, 244, 131_060];
        for (i, &chunk) in chunks.iter().enumerate() {
            writer.write_chunk(idx, chunk, &[i as u8 + 1]).unwrap();
            let (block, page, sblk) = {
                let ds = writer.ds(idx);
                let m = ds.lock();
                let c = m.chunked.as_ref().unwrap();
                let k = EaCodec::new(c, 1).unwrap();
                let img = c.ea_cache.block.as_ref().unwrap();
                let sblks = c.iblk_addrs().1;
                let sblk = sblks.iter().rposition(|&a| a != UNDEF_ADDR).map(|off| {
                    let u = k.geo.iblock_nsblks + off;
                    let len = k
                        .geo
                        .sblk_size(u, writer.ctx.sizeof_addr, k.max_nelmts_bits);
                    (sblks[off], len)
                });
                ((img.addr, img.bytes.len()), img.entries_at == 0, sblk)
            };
            assert_eq!(page, i == 2, "chunk {chunk}");
            assert_eq!(sblk.is_some(), i > 0, "chunk {chunk}");
            assert!(on_file(block.0, block.1).is_none(), "chunk {chunk}: block");
            if let Some(s) = sblk {
                assert!(on_file(s.0, s.1).is_none(), "chunk {chunk}: super block");
            }
            writer.flush_dataset(idx).unwrap();
            let held = {
                let ds = writer.ds(idx);
                let m = ds.lock();
                let img = m.chunked.as_ref().unwrap().ea_cache.block.as_ref().unwrap();
                assert!(img.dirty.is_none());
                img.bytes.clone()
            };
            assert_eq!(
                on_file(block.0, block.1),
                Some(held),
                "chunk {chunk}: block"
            );
            if let Some(s) = sblk {
                assert!(on_file(s.0, s.1).is_some(), "chunk {chunk}: super block");
            }
        }
        writer.extend_dataset(idx, &[chunks[2] + 1, 1]).unwrap();
        writer.close().unwrap();

        let reader = Hdf5Reader::open(&path).unwrap();
        let raw = reader.read_dataset_raw("frames").unwrap();
        for (i, &chunk) in chunks.iter().enumerate() {
            assert_eq!(raw[chunk as usize], i as u8 + 1, "chunk {chunk}");
        }
        assert_eq!(raw.iter().filter(|&&b| b != 0).count(), chunks.len());
        std::fs::remove_file(&path).ok();
    }

    /// A dataset deleted before its index is flushed frees a super block
    /// the file never got from the copy the writer holds.
    #[test]
    fn deleting_a_dataset_frees_a_super_block_never_flushed() {
        let path = temp_path("ea_delete_held_sblk");
        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_chunked_dataset(
                "frames",
                DatatypeMessage::u8_type(),
                &[0, 1],
                &[u64::MAX, 1],
                &[1, 1],
            )
            .unwrap();
        writer.write_chunk(idx, 244, &[7]).unwrap();
        writer.extend_dataset(idx, &[245, 1]).unwrap();
        writer.delete_dataset("frames").unwrap();
        writer.close().unwrap();

        let reader = Hdf5Reader::open(&path).unwrap();
        assert!(reader.dataset_names().is_empty());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn swmr_writer_tiled_frames() {
        use crate::io::swmr::SwmrWriter;
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_swmr_tiled_{}_{}.h5",
            std::process::id(),
            n
        ));

        let mut swmr = SwmrWriter::create(&path).unwrap();
        // 4x4 frames, tiled into 2x2 chunks -> 4 chunks per frame.
        let idx = swmr
            .create_streaming_dataset_tiled("det", DatatypeMessage::u16_type(), &[4, 4], &[2, 2])
            .unwrap();
        swmr.start_swmr().unwrap();

        for frame in 0..3u16 {
            let data: Vec<u16> = (0..16).map(|i| frame * 100 + i).collect();
            let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            swmr.append_frame(idx, &raw).unwrap();
        }
        swmr.flush().unwrap();
        swmr.close().unwrap();

        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_shape("det").unwrap(), vec![3, 4, 4]);
        let raw = reader.read_dataset_raw("det").unwrap();
        let values: Vec<u16> = raw
            .chunks(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), 48);
        // Every element must survive the frame -> tile split and the
        // tile -> frame reassembly on read.
        for frame in 0..3u16 {
            for i in 0..16usize {
                assert_eq!(values[frame as usize * 16 + i], frame * 100 + i as u16);
            }
        }
        std::fs::remove_file(&path).ok();
    }

    /// A chunk tile larger than the frame is geometry libhdf5 refuses to
    /// create (`H5D__chunk_construct`: chunk must not exceed a fixed maximum
    /// dimension), so no libhdf5-based writer — including the NDFileHDF5
    /// tiling controls this API mirrors — can produce such a file. Until
    /// 0.4.1 we accepted it and zero-padded the frame up to the tile; now
    /// the create is rejected like every other creator's.
    #[test]
    fn swmr_writer_tiled_chunk_larger_than_frame_is_rejected() {
        use crate::io::swmr::SwmrWriter;
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_swmr_bigchunk_{}_{}.h5",
            std::process::id(),
            n
        ));

        let mut swmr = SwmrWriter::create(&path).unwrap();
        let err = swmr
            .create_streaming_dataset_tiled("det", DatatypeMessage::u16_type(), &[3, 3], &[8, 8])
            .unwrap_err();
        assert!(
            err.to_string().contains("maximum dimension size"),
            "unexpected error: {err}"
        );
        swmr.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn swmr_writer_multi_frame_chunks() {
        use crate::io::swmr::SwmrWriter;
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_swmr_mfc_{}_{}.h5",
            std::process::id(),
            n
        ));

        // 3x3 frames, chunk = 4 frames x full frame. 10 frames -> 3 bands
        // of 4, 4, 2 (the last band partial).
        let mut swmr = SwmrWriter::create(&path).unwrap();
        let idx = swmr
            .create_streaming_dataset_chunked(
                "det",
                DatatypeMessage::u16_type(),
                &[3, 3],
                &[4, 3, 3],
            )
            .unwrap();
        swmr.start_swmr().unwrap();
        for frame in 0..10u16 {
            let data: Vec<u16> = (0..9).map(|i| frame * 100 + i).collect();
            let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            swmr.append_frame(idx, &raw).unwrap();
        }
        swmr.flush().unwrap();
        swmr.close().unwrap();

        let reader = Hdf5Reader::open(&path).unwrap();
        // The partial last band must not over-extend the frame count.
        assert_eq!(reader.dataset_shape("det").unwrap(), vec![10, 3, 3]);
        let raw = reader.read_dataset_raw("det").unwrap();
        let values: Vec<u16> = raw
            .chunks(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), 90);
        for frame in 0..10u16 {
            for i in 0..9usize {
                assert_eq!(values[frame as usize * 9 + i], frame * 100 + i as u16);
            }
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn swmr_writer_multi_frame_tiled_chunks() {
        use crate::io::swmr::SwmrWriter;
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_swmr_mftc_{}_{}.h5",
            std::process::id(),
            n
        ));

        // 4x4 frames, chunk = 2 frames x 2x2 tiles. 5 frames -> bands of
        // 2, 2, 1; every frame is also split into a 2x2 tile grid.
        let mut swmr = SwmrWriter::create(&path).unwrap();
        let idx = swmr
            .create_streaming_dataset_chunked(
                "det",
                DatatypeMessage::u16_type(),
                &[4, 4],
                &[2, 2, 2],
            )
            .unwrap();
        swmr.start_swmr().unwrap();
        for frame in 0..5u16 {
            let data: Vec<u16> = (0..16).map(|i| frame * 100 + i).collect();
            let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            swmr.append_frame(idx, &raw).unwrap();
        }
        swmr.flush().unwrap();
        swmr.close().unwrap();

        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_shape("det").unwrap(), vec![5, 4, 4]);
        let raw = reader.read_dataset_raw("det").unwrap();
        let values: Vec<u16> = raw
            .chunks(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values.len(), 80);
        for frame in 0..5u16 {
            for i in 0..16usize {
                assert_eq!(values[frame as usize * 16 + i], frame * 100 + i as u16);
            }
        }
        std::fs::remove_file(&path).ok();
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn swmr_writer_compressed_frames() {
        use crate::io::swmr::SwmrWriter;
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_swmr_comp_{}_{}.h5",
            std::process::id(),
            n
        ));

        let mut swmr = SwmrWriter::create(&path).unwrap();
        let pipeline = crate::format::messages::filter::FilterPipeline::deflate(4);
        let idx = swmr
            .create_streaming_dataset_compressed(
                "detector",
                DatatypeMessage::i32_type(),
                &[8],
                pipeline,
            )
            .unwrap();
        swmr.start_swmr().unwrap();

        for frame in 0..40i32 {
            let raw: Vec<u8> = (0..8).flat_map(|i| (frame * 8 + i).to_le_bytes()).collect();
            swmr.append_frame(idx, &raw).unwrap();
            if frame % 7 == 0 {
                swmr.flush().unwrap();
            }
        }
        swmr.flush().unwrap();
        swmr.close().unwrap();

        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_shape("detector").unwrap(), vec![40, 8]);
        let raw = reader.read_dataset_raw("detector").unwrap();
        let values: Vec<i32> = raw
            .chunks(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values, (0..320).collect::<Vec<i32>>());

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn group_hierarchy_writer_reader() {
        let path = temp_path("group_hierarchy");

        let writer = Hdf5Writer::create(&path).unwrap();

        // Create groups
        let g0 = writer.create_group("/", "group1").unwrap();
        let g1 = writer.create_group("/group1", "sub").unwrap();
        assert_eq!(g0, 0);
        assert_eq!(g1, 1);

        // Create datasets
        let ds_root = writer
            .create_dataset("root_data", DatatypeMessage::f64_type(), &[2])
            .unwrap();
        let raw_root: Vec<u8> = [1.0f64, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        writer.write_dataset_raw(ds_root, &raw_root).unwrap();

        let ds_g0 = writer
            .create_dataset("group1/data", DatatypeMessage::i32_type(), &[3])
            .unwrap();
        let raw_g0: Vec<u8> = [10i32, 20, 30]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_dataset_raw(ds_g0, &raw_g0).unwrap();

        let ds_g1 = writer
            .create_dataset("group1/sub/values", DatatypeMessage::u8_type(), &[4])
            .unwrap();
        writer.write_dataset_raw(ds_g1, &[1u8, 2, 3, 4]).unwrap();

        writer.close().unwrap();

        // Read back
        let reader = Hdf5Reader::open(&path).unwrap();
        let names = reader.dataset_names();
        assert!(names.contains(&"root_data"), "names: {:?}", names);
        assert!(names.contains(&"group1/data"), "names: {:?}", names);
        assert!(names.contains(&"group1/sub/values"), "names: {:?}", names);

        let raw = reader.read_dataset_raw("root_data").unwrap();
        let vals: Vec<f64> = raw
            .chunks(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals, vec![1.0, 2.0]);

        let raw = reader.read_dataset_raw("group1/data").unwrap();
        let vals: Vec<i32> = raw
            .chunks(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals, vec![10, 20, 30]);

        let raw = reader.read_dataset_raw("group1/sub/values").unwrap();
        assert_eq!(raw, vec![1, 2, 3, 4]);

        std::fs::remove_file(&path).ok();
    }

    /// libhdf5 (`H5D__chunk_construct`) rejects a chunk dimension that
    /// exceeds a fixed maximum dimension. Before this check, such a dataset
    /// was created and appends landed rows at the chunk stride instead of
    /// the row stride, reading back [1, 2, 0, 0] for [1, 2, 3, 4].
    #[test]
    fn create_rejects_a_chunk_wider_than_a_fixed_max_dimension() {
        let path = temp_path("chunk_wider_than_max");

        let writer = Hdf5Writer::create(&path).unwrap();
        let err = writer
            .create_chunked_dataset(
                "data",
                DatatypeMessage::f64_type(),
                &[0, 2],
                &[u64::MAX, 2],
                &[2, 4],
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("maximum dimension size"),
            "unexpected error: {err}"
        );

        // The fixed-array creators derive the maximum from the fixed dims.
        let err = writer
            .create_fixed_array_dataset("fa", DatatypeMessage::f64_type(), &[3], &[5])
            .unwrap_err();
        assert!(
            err.to_string().contains("maximum dimension size"),
            "unexpected error: {err}"
        );

        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// libhdf5 exempts a dimension whose *current* size is zero from the
    /// chunk-vs-maximum check (`curr_dims[u] &&` in `H5D__chunk_construct`),
    /// and rejects a zero chunk dimension on every path.
    #[test]
    fn create_mirrors_the_libhdf5_chunk_geometry_exemptions() {
        let path = temp_path("chunk_geometry_exemptions");

        let writer = Hdf5Writer::create(&path).unwrap();
        // dims[1] == 0: chunk 4 > max 2 is allowed, as libhdf5 allows it.
        writer
            .create_chunked_dataset(
                "exempt",
                DatatypeMessage::f64_type(),
                &[0, 0],
                &[u64::MAX, 2],
                &[2, 4],
            )
            .unwrap();

        let err = writer
            .create_chunked_dataset("zero", DatatypeMessage::f64_type(), &[0], &[u64::MAX], &[0])
            .unwrap_err();
        assert!(
            err.to_string().contains("chunk dimension 0 is zero"),
            "unexpected error: {err}"
        );

        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// A rank-0 chunk is refused on both index paths, as `H5Pset_chunk`
    /// refuses it: written anyway, the dataset was gone when the file
    /// reopened.
    #[test]
    fn create_refuses_a_rank_0_chunk() {
        let path = temp_path("rank0_chunk");

        let writer = Hdf5Writer::create(&path).unwrap();
        let errs = [
            writer
                .create_chunked_dataset("ea", DatatypeMessage::f64_type(), &[], &[], &[])
                .unwrap_err(),
            writer
                .create_fixed_array_dataset("fa", DatatypeMessage::f64_type(), &[], &[])
                .unwrap_err(),
        ];
        for err in errs {
            assert!(
                err.to_string()
                    .contains("chunk dimensionality must be positive"),
                "unexpected error: {err}"
            );
        }

        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// A file written by 0.4.0 can carry a chunk row wider than the frame
    /// row — create now rejects that geometry, but reopened files keep it.
    /// Appends must scatter frames at the chunk stride, not pack them at
    /// the frame stride (which read back `[1, 2, 0, 0]` for `[1, 2, 3, 4]`).
    /// The wide shape is simulated by widening the registered chunk dims
    /// after create, which also lands in the layout message at close.
    #[test]
    fn append_scatters_into_a_legacy_wider_than_row_chunk() {
        let path = temp_path("legacy_wide_chunk_append");

        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_chunked_dataset(
                "data",
                DatatypeMessage::i32_type(),
                &[0, 2],
                &[u64::MAX, 2],
                &[2, 2],
            )
            .unwrap();
        writer.ds(idx).lock().chunked.as_mut().unwrap().chunk_dims = vec![2, 4];

        let frames: Vec<u8> = [1i32, 2, 3, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer.write_append_frames(idx, 0, 2, &frames).unwrap();
        writer.extend_dataset(idx, &[2, 2]).unwrap();
        writer.close().unwrap();

        let reader = Hdf5Reader::open(&path).unwrap();
        assert_eq!(reader.dataset_shape("data").unwrap(), vec![2, 2]);
        let raw = reader.read_dataset_raw("data").unwrap();
        let values: Vec<i32> = raw
            .chunks(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values, vec![1, 2, 3, 4]);
        std::fs::remove_file(&path).ok();
    }

    /// The compressed vlen creator sizes its chunked layout from a
    /// caller-supplied chunk size; it goes through the same geometry
    /// validation as every other creator (empty inputs are exempt because
    /// their current size is zero).
    #[test]
    #[cfg(feature = "deflate")]
    fn compressed_vlen_create_validates_its_chunk_size() {
        use crate::format::messages::filter::FilterPipeline;
        let path = temp_path("vlen_compressed_chunk");

        let writer = Hdf5Writer::create(&path).unwrap();
        let err = writer
            .create_vlen_string_dataset_compressed(
                "texts",
                &["a", "b", "c"],
                100,
                FilterPipeline::deflate(6),
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("maximum dimension size"),
            "unexpected error: {err}"
        );

        writer
            .create_vlen_string_dataset_compressed("empty", &[], 16, FilterPipeline::deflate(6))
            .unwrap();

        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// `set_libver_latest` moves *filtered* chunked datasets to layout v5 with
    /// fixed 8-byte chunk-size fields; unfiltered chunked and pre-opt-in
    /// datasets keep v4 with the derived width, matching libhdf5's
    /// `version_perf` rule (only the filtered index arms bump to 5).
    #[cfg(feature = "deflate")]
    #[test]
    fn libver_latest_selects_v5_for_filtered_chunks_only() {
        let path = temp_path("libver_v5_select");

        let mut writer = Hdf5Writer::create(&path).unwrap();
        let before = writer
            .create_chunked_dataset_with_pipeline(
                "d4",
                DatatypeMessage::i32_type(),
                &[0],
                &[u64::MAX],
                &[16],
                FilterPipeline::deflate(4),
            )
            .unwrap();
        writer.set_libver_latest(true).unwrap();
        let ea5 = writer
            .create_chunked_dataset_with_pipeline(
                "ea5",
                DatatypeMessage::i32_type(),
                &[0],
                &[u64::MAX],
                &[16],
                FilterPipeline::deflate(4),
            )
            .unwrap();
        let plain = writer
            .create_chunked_dataset(
                "plain",
                DatatypeMessage::i32_type(),
                &[0],
                &[u64::MAX],
                &[16],
            )
            .unwrap();
        let fa5 = writer
            .create_fixed_array_dataset_with_pipeline(
                "fa5",
                DatatypeMessage::i32_type(),
                &[4, 6],
                &[2, 3],
                FilterPipeline::deflate(6),
            )
            .unwrap();
        let bt5 = writer
            .create_btree_v2_dataset_with_pipeline(
                "bt5",
                DatatypeMessage::i32_type(),
                &[0, 0],
                &[u64::MAX, u64::MAX],
                &[2, 3],
                FilterPipeline::deflate(6),
            )
            .unwrap();

        {
            let d4 = writer.ds(before);
            let d4 = d4.lock();
            assert_eq!(d4.layout_version, 4);
            assert_eq!(
                d4.chunked.as_ref().unwrap().chunk_size_len,
                compute_chunk_size_len(16 * 4)
            );
            let e5 = writer.ds(ea5);
            let e5 = e5.lock();
            assert_eq!(e5.layout_version, 5);
            assert_eq!(e5.chunked.as_ref().unwrap().chunk_size_len, 8);
            assert_eq!(writer.ds(plain).lock().layout_version, 4);
            assert_eq!(writer.ds(fa5).lock().layout_version, 5);
            assert_eq!(writer.ds(bt5).lock().layout_version, 5);
        }

        // Write through the FA and BT2 v5 indexes so their 8-byte chunk-size
        // fields are exercised end to end, not just selected.
        for (coords, vals) in [
            ([0u64, 0], [0i32, 1, 2, 6, 7, 8]),
            ([0, 1], [3, 4, 5, 9, 10, 11]),
            ([1, 0], [12, 13, 14, 18, 19, 20]),
            ([1, 1], [15, 16, 17, 21, 22, 23]),
        ] {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            writer
                .write_chunk_fixed_array(fa5, &coords, &bytes)
                .unwrap();
            writer.write_chunk_btree_v2(bt5, &coords, &bytes).unwrap();
        }
        writer.extend_dataset(bt5, &[4, 6]).unwrap();
        writer.close().unwrap();

        let reader = Hdf5Reader::open(&path).unwrap();
        for name in ["fa5", "bt5"] {
            let raw = reader.read_dataset_raw(name).unwrap();
            let values: Vec<i32> = raw
                .chunks(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(values, (0..24).collect::<Vec<i32>>(), "dataset {name}");
        }

        std::fs::remove_file(&path).ok();
    }

    /// A v5 file reopened for append must stay v5: the decode → `DatasetInfo`
    /// → finalize path carries the version through, so the re-encoded layout
    /// message matches the 8-byte size fields the filtered index was built
    /// with. A silent v4 downgrade here would make libhdf5 derive a narrower
    /// field width than the index uses.
    #[cfg(feature = "deflate")]
    #[test]
    fn v5_layout_survives_reopen_and_append() {
        let path = temp_path("libver_v5_reopen");
        let chunk: usize = 8;

        let mut writer = Hdf5Writer::create(&path).unwrap();
        writer.set_libver_latest(true).unwrap();
        let idx = writer
            .create_chunked_dataset_with_pipeline(
                "d",
                DatatypeMessage::i32_type(),
                &[0],
                &[u64::MAX],
                &[chunk as u64],
                FilterPipeline::deflate(4),
            )
            .unwrap();
        for c in 0..2u64 {
            let data: Vec<u8> = (0..chunk as i32)
                .flat_map(|i| (c as i32 * chunk as i32 + i).to_le_bytes())
                .collect();
            writer.write_chunk(idx, c, &data).unwrap();
        }
        writer.extend_dataset(idx, &[2 * chunk as u64]).unwrap();
        writer.close().unwrap();

        // Reopen: the decoded layout version must be preserved, and appends
        // must keep working against the 8-byte-size-field index.
        let writer = Hdf5Writer::open_append(&path).unwrap();
        assert_eq!(writer.ds(0).lock().layout_version, 5);
        for c in 2..4u64 {
            let data: Vec<u8> = (0..chunk as i32)
                .flat_map(|i| (c as i32 * chunk as i32 + i).to_le_bytes())
                .collect();
            writer.write_chunk(0, c, &data).unwrap();
        }
        writer.extend_dataset(0, &[4 * chunk as u64]).unwrap();
        writer.close().unwrap();

        // Still v5 after the second finalize, and fully readable.
        let writer = Hdf5Writer::open_append(&path).unwrap();
        assert_eq!(writer.ds(0).lock().layout_version, 5);
        writer.close().unwrap();

        let reader = Hdf5Reader::open(&path).unwrap();
        let raw = reader.read_dataset_raw("d").unwrap();
        let values: Vec<i32> = raw
            .chunks(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values, (0..4 * chunk as i32).collect::<Vec<i32>>());

        std::fs::remove_file(&path).ok();
    }

    /// A chunk strictly larger than `u32::MAX` bytes forces layout v5 with no
    /// opt-in — v4's size field cannot represent it — while a chunk of exactly
    /// `u32::MAX` bytes stays v4, matching libhdf5's `version_req` boundary
    /// (`> 0xffffffff`, filtered or not).
    #[test]
    fn oversized_chunk_forces_v5_without_opt_in() {
        let path = temp_path("libver_4gib_force");

        let writer = Hdf5Writer::create(&path).unwrap();
        let at_limit = writer
            .create_chunked_dataset_with_pipeline(
                "at_limit",
                DatatypeMessage::u8_type(),
                &[0],
                &[u64::MAX],
                &[u32::MAX as u64],
                FilterPipeline::deflate(4),
            )
            .unwrap();
        let over = writer
            .create_chunked_dataset_with_pipeline(
                "over",
                DatatypeMessage::u8_type(),
                &[0],
                &[u64::MAX],
                &[u32::MAX as u64 + 1],
                FilterPipeline::deflate(4),
            )
            .unwrap();
        let over_unfiltered = writer
            .create_chunked_dataset(
                "over_plain",
                DatatypeMessage::u8_type(),
                &[0],
                &[u64::MAX],
                &[u32::MAX as u64 + 1],
            )
            .unwrap();

        assert_eq!(writer.ds(at_limit).lock().layout_version, 4);
        {
            let ds = writer.ds(over);
            let ds = ds.lock();
            assert_eq!(ds.layout_version, 5);
            assert_eq!(ds.chunked.as_ref().unwrap().chunk_size_len, 8);
        }
        assert_eq!(writer.ds(over_unfiltered).lock().layout_version, 5);
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// SWMR reaches version 3 on its own, without a chunked dataset to raise
    /// the bound — through the flags `finalize_for_swmr` passes, and then
    /// through `swmr_active` for every superblock written after it. Only a
    /// file with nothing else newer in it can tell the two arms apart, and
    /// the public SWMR API always creates a chunked streaming dataset.
    #[test]
    fn swmr_reaches_version_3_with_no_chunked_dataset_in_the_file() {
        let path = temp_path("swmr_superblock");

        let mut writer = Hdf5Writer::create(&path).unwrap();
        writer
            .create_dataset("d", DatatypeMessage::i32_type(), &[2])
            .unwrap();
        assert_eq!(writer.superblock_version_for(0), SUPERBLOCK_V2);

        writer.finalize_for_swmr().unwrap();
        assert_eq!(std::fs::read(&path).unwrap()[8], SUPERBLOCK_V3);

        // The close-time finalize carries no SWMR flag; the file is still an
        // SWMR file and must not be handed back a version older than the one
        // its readers attached to.
        writer.close().unwrap();
        assert_eq!(std::fs::read(&path).unwrap()[8], SUPERBLOCK_V3);
        std::fs::remove_file(&path).ok();
    }

    /// `finalize_for_swmr` lets readers in, and a reader that locks the file,
    /// as libhdf5's do, takes a shared lock: the writer has to hold none from
    /// then on. On Windows its exclusive lock also refuses every read
    /// through another handle.
    #[test]
    fn finalize_for_swmr_lets_a_locking_reader_attach() {
        let path = temp_path("swmr_unlocked");
        let mut writer =
            Hdf5Writer::create_with_locking(&path, crate::io::locking::FileLocking::Enabled)
                .unwrap();
        writer
            .create_dataset("d", DatatypeMessage::i32_type(), &[2])
            .unwrap();
        writer.finalize_for_swmr().unwrap();

        let reader = std::fs::File::open(&path).unwrap();
        reader
            .try_lock_shared()
            .expect("the SWMR writer still holds its lock");
        drop(reader);
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// A reader holds the fixed-array header `finalize_for_swmr` published,
    /// so the data block it names is live from then on: an entry in it must
    /// not reach the file ahead of the chunk it names. The flush writes the
    /// block first, before the header, and a block this wide is too large to
    /// stage; the file is looked at right after that write, where a reader
    /// can look too.
    #[test]
    fn a_swmr_index_write_never_lands_ahead_of_the_chunk_it_names() {
        let path = temp_path("swmr_write_through");
        let mut writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_fixed_array_dataset("grid", DatatypeMessage::i32_type(), &[3000], &[1])
            .unwrap();
        writer.finalize_for_swmr().unwrap();

        let value = 0x5eed_f00d_i32.to_le_bytes();
        writer.write_chunk_fixed_array(idx, &[7], &value).unwrap();
        // The first write of `flush_dataset_synced`'s fixed-array arm.
        let (dblk_addr, dblk, chunk_addr) = {
            let ds = writer.ds(idx);
            let m = ds.lock();
            let fa = m.fixed_array.as_ref().unwrap();
            let dblk = encode_fixed_array_dblk(&writer.ctx, &fa.fa_header, &fa.fa_dblk);
            (fa.fa_dblk_addr, dblk, fa.fa_dblk.elements[7])
        };
        writer.handle.write_at(dblk_addr, &dblk).unwrap();

        let file = std::fs::read(&path).unwrap();
        let on_disk = |addr: u64, len: usize| file.get(addr as usize..addr as usize + len);
        assert_eq!(on_disk(dblk_addr, dblk.len()), Some(&dblk[..]));
        assert!(
            on_disk(chunk_addr, value.len()) == Some(&value[..]),
            "the data block in the file names chunk 7 at {chunk_addr:#x}, which the file \
             does not hold yet"
        );
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// A named bound below `H5F_LIBVER_V110` refuses the session instead —
    /// the two checks `H5F__start_swmr_write` opens with, a version-3
    /// superblock (H5Fint.c:3814) and a low bound of at least V110
    /// (H5Fint.c:3818). Naming no bound at all is what the test above does,
    /// and that file is free to become version 3.
    #[test]
    fn a_named_bound_below_v110_refuses_an_swmr_session() {
        for bound in [LibverBound::Earliest, LibverBound::V18] {
            let path = temp_path(&format!("swmr_refused_{bound:?}"));
            let mut writer = Hdf5Writer::create_with_options(
                &path,
                FileCreateOptions {
                    libver: Some(bound),
                    ..Default::default()
                },
            )
            .unwrap();
            writer
                .create_dataset("d", DatatypeMessage::i32_type(), &[2])
                .unwrap();

            let err = writer.finalize_for_swmr().unwrap_err().to_string();
            assert!(err.contains("SWMR"), "{bound:?}: {err}");
            assert!(err.contains("H5F_LIBVER_V110"), "{bound:?}: {err}");

            // Refused, not half-done: nothing was published, and the close
            // writes the file the bound asked for.
            writer.close().unwrap();
            let version = std::fs::read(&path).unwrap()[8];
            assert_eq!(version, bound.superblock_version(), "{bound:?}");
            std::fs::remove_file(&path).ok();
        }
    }

    /// A dataset header the SWMR publish could not fit into the chunk 0 it
    /// already had chains into a continuation block, and the in-place rewrite
    /// goes back over both: chunk 0 stays at the address the file's readers
    /// hold, and the continuation chunk at the one chunk 0 names.
    #[test]
    fn inplace_rewrite_goes_over_a_chained_header() {
        let path = temp_path("inplace_rewrite_chained");
        let writer = Hdf5Writer::create_with_options(
            &path,
            FileCreateOptions {
                libver: Some(LibverBound::V110),
                ..Default::default()
            },
        )
        .unwrap();
        writer
            .create_chunked_dataset("d", DatatypeMessage::i32_type(), &[0], &[u64::MAX], &[4])
            .unwrap();
        writer.close().unwrap();

        let mut writer = Hdf5Writer::open_append(&path).unwrap();
        let idx = 0;
        let published = writer.ds(idx).lock().obj_header_written_addr.unwrap();
        for i in 0..4 {
            writer
                .add_dataset_attribute(
                    idx,
                    AttributeMessage::array_numeric(
                        &format!("wide{i}"),
                        DatatypeMessage::f64_type(),
                        &[32],
                        vec![0u8; 256],
                    ),
                )
                .unwrap();
        }
        writer.finalize_for_swmr().unwrap();
        let blocks = writer.ds(idx).lock().obj_header_blocks.clone();
        assert_eq!(blocks.len(), 2, "chunk 0 and a continuation: {blocks:?}");
        assert_eq!(blocks[0].0, published, "chunk 0 stayed where it was");

        writer.write_dataset_header_inplace(idx).unwrap();
        assert_eq!(writer.ds(idx).lock().obj_header_blocks, blocks);
        writer.close().unwrap();

        // The closing finalize wrote over the same chunk 0, and the chained
        // header reads back whole.
        let writer = Hdf5Writer::open_append(&path).unwrap();
        assert_eq!(writer.ds(0).lock().obj_header_written_addr, Some(published));
        assert_eq!(writer.ds(0).lock().attributes.len(), 4);
        std::fs::remove_file(&path).ok();
    }

    /// `H5F__start_swmr_write` refuses a low bound below `H5F_LIBVER_V110`
    /// (H5Fint.c:3818) on a reopened file as on a created one, now that the
    /// superblock no longer raises it: an SWMR reader follows the v1.10 chunk
    /// indexes, which a lower bound's layout version cannot name. No bound
    /// named passes, the default's layout row being `V110`'s.
    #[test]
    fn swmr_on_a_reopened_file_refuses_a_named_bound_below_v110() {
        let path = temp_path("swmr_reopen_bound");
        let writer = Hdf5Writer::create_with_options(
            &path,
            FileCreateOptions {
                libver: Some(LibverBound::V110),
                ..Default::default()
            },
        )
        .unwrap();
        writer
            .create_dataset("d", DatatypeMessage::i32_type(), &[2])
            .unwrap();
        writer.close().unwrap();
        assert_eq!(std::fs::read(&path).unwrap()[8], SUPERBLOCK_V3);

        for bound in [LibverBound::Earliest, LibverBound::V18] {
            let mut writer = Hdf5Writer::open_append(&path).unwrap();
            writer.set_libver_bound(bound).unwrap();
            let err = writer.finalize_for_swmr().unwrap_err().to_string();
            assert!(err.contains("H5F_LIBVER_V110"), "{bound:?}: {err}");
            writer.close().unwrap();
        }
        let mut writer = Hdf5Writer::open_append(&path).unwrap();
        writer.finalize_for_swmr().unwrap();
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// After every writer of a dataset object header, `nlink_written` is the
    /// count that writer encoded.
    ///
    /// `header_stale_with` is the one authority for "does the on-disk header
    /// still describe this dataset?", and it reads `nlink_written`; the three
    /// writers — `finalize`, `finalize_for_swmr` and
    /// `write_dataset_header_inplace` — therefore all record through
    /// `DatasetInfo::header_written`. This walks the SWMR sequence, where the
    /// in-place writer is the one that could drift, and pins why it does not:
    /// a name added after the publish grows the header past the block it was
    /// published into, so the rewrite is refused rather than half-applied and
    /// the count on disk stays the one the registry names.
    #[test]
    fn every_dataset_header_write_records_its_link_count() {
        let path = temp_path("header_write_records_nlink");
        let writer = Hdf5Writer::create(&path).unwrap();
        let idx = writer
            .create_chunked_dataset("d", DatatypeMessage::i32_type(), &[0], &[u64::MAX], &[4])
            .unwrap();
        let mut writer = writer;
        writer.finalize_for_swmr().unwrap();
        assert_eq!(
            writer.ds(idx).lock().nlink_written,
            1,
            "the SWMR publish put one name in the header"
        );
        writer.write_dataset_header_inplace(idx).unwrap();
        assert_eq!(writer.ds(idx).lock().nlink_written, 1);

        // A second name after the publish: the reference-count message it
        // adds does not fit the published block.
        writer.create_hard_link("/", "alias", "d").unwrap();
        assert_eq!(writer.object_link_count(HardLinkTarget::Dataset(idx)), 2);
        let grew = writer
            .write_dataset_header_inplace(idx)
            .unwrap_err()
            .to_string();
        assert!(
            grew.contains("cannot rewrite in place"),
            "a header that outgrew its block must be refused: {grew}"
        );
        assert_eq!(
            writer.ds(idx).lock().nlink_written,
            1,
            "a refused rewrite leaves the registry describing the header the file holds"
        );

        // The close-time finalize is the writer that commits the second name,
        // and a reopen reads the same count back off the link graph.
        writer.close().unwrap();
        let writer = Hdf5Writer::open_append(&path).unwrap();
        assert_eq!(
            writer.ds(0).lock().nlink_written,
            2,
            "finalize wrote two names and the reopen reads two"
        );
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// `H5D__chunk_set_info`'s `version_req` (H5Dchunk.c:909, :936): version 5
    /// is required for a chunk over 4 GiB — the version-4 layout message's
    /// stored-size field is 32 bits and cannot record one — and
    /// `LAYOUT_VERSION_DEFAULT` (3, `H5O_LAYOUT_VERSION_DEFAULT`) is the floor
    /// for everything at or under that limit. Pure arithmetic on the byte
    /// count: no chunk is ever allocated.
    #[test]
    fn required_chunk_layout_version_pins_5_past_4_gib() {
        assert_eq!(
            Hdf5Writer::required_chunk_layout_version(u32::MAX as u64),
            LAYOUT_VERSION_DEFAULT
        );
        assert_eq!(
            Hdf5Writer::required_chunk_layout_version(u32::MAX as u64 + 1),
            5
        );
    }

    /// `H5D__chunk_set_info`'s index-selection gate (H5Dchunk.c:936): a chunk
    /// over 4 GiB reaches the v1.10 chunk indexes even under a bound whose
    /// `H5O_layout_ver_bounds` row (`LibverBound::layout_version`) is below
    /// 4 — `V18` (row 3) and `Earliest` (row 1) both normally keep an
    /// ordinary chunk on the version-1 B-tree, but
    /// `required_chunk_layout_version`'s own escape to 5 overrides that row
    /// for this one chunk. The default bound (`V110`, row 4) already crosses
    /// the threshold on its own, so it is asserted only as the baseline, not
    /// as a distinguishing case for the escape.
    #[test]
    fn uses_v110_chunk_indexing_escapes_past_4_gib_at_every_bound() {
        let over_4gib = u32::MAX as u64 + 1;
        let small = 1024u64;

        let path = temp_path("uses_v110_default");
        let writer = Hdf5Writer::create(&path).unwrap();
        assert!(writer.uses_v110_chunk_indexing(small));
        assert!(writer.uses_v110_chunk_indexing(over_4gib));
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();

        let path = temp_path("uses_v110_v18");
        let mut writer = Hdf5Writer::create(&path).unwrap();
        writer.set_libver_bound(LibverBound::V18).unwrap();
        assert!(
            !writer.uses_v110_chunk_indexing(small),
            "V18's layout row (3) stays below the v1.10 gate for an ordinary chunk"
        );
        assert!(
            writer.uses_v110_chunk_indexing(over_4gib),
            "the >4 GiB escape reaches v1.10 indexing despite V18's row"
        );
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();

        let path = temp_path("uses_v110_earliest");
        let mut writer = Hdf5Writer::create(&path).unwrap();
        writer.set_libver_bound(LibverBound::Earliest).unwrap();
        assert!(
            !writer.uses_v110_chunk_indexing(small),
            "Earliest's layout row (1) stays below the v1.10 gate for an ordinary chunk"
        );
        assert!(
            writer.uses_v110_chunk_indexing(over_4gib),
            "the >4 GiB escape reaches v1.10 indexing despite Earliest's row"
        );
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// `H5D__chunk_set_info`'s closing `MAX3` (H5Dchunk.c:1046): the same
    /// escape pins the layout message itself at version 5 for a chunk over
    /// 4 GiB regardless of bound — `required_chunk_layout_version` dominates
    /// the max chain ahead of both the bound-derived preference and
    /// `LAYOUT_VERSION_DEFAULT`.
    #[test]
    fn chunk_layout_version_pins_5_past_4_gib_at_every_bound() {
        let over_4gib = u32::MAX as u64 + 1;
        let small = 1024u64;

        let path = temp_path("chunk_ver_default");
        let writer = Hdf5Writer::create(&path).unwrap();
        assert_eq!(writer.chunk_layout_version(false, small), 4);
        assert_eq!(writer.chunk_layout_version(false, over_4gib), 5);
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();

        let path = temp_path("chunk_ver_v18");
        let mut writer = Hdf5Writer::create(&path).unwrap();
        writer.set_libver_bound(LibverBound::V18).unwrap();
        assert_eq!(writer.chunk_layout_version(false, small), 3);
        assert_eq!(writer.chunk_layout_version(false, over_4gib), 5);
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();

        let path = temp_path("chunk_ver_earliest");
        let mut writer = Hdf5Writer::create(&path).unwrap();
        writer.set_libver_bound(LibverBound::Earliest).unwrap();
        assert_eq!(
            writer.chunk_layout_version(false, small),
            LAYOUT_VERSION_DEFAULT
        );
        assert_eq!(writer.chunk_layout_version(false, over_4gib), 5);
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }
    /// `fsm_persist.h5` persists two managers — metadata and raw data. The
    /// reopen reads both, hands their merged sections to the allocator, and
    /// claims the four blocks the managers themselves occupy.
    #[test]
    fn a_persisting_file_reopens_with_its_free_sections() {
        let path = fixture_copy("fsm_persist.h5", "fsm_read");
        let writer = Hdf5Writer::open_append(&path).unwrap();
        let fs = writer.free_space.as_deref().expect("managers were read");

        assert!(fs.info.persist);
        assert_eq!(fs.info.strategy, FileSpaceStrategy::FsmAggr);
        assert_eq!(fs.info.threshold, 1);

        let sections = writer.allocator.free_blocks();
        // h5stat -S reports 1910 bytes of tracked free space for this file.
        assert_eq!(sections.iter().map(|s| s.1).sum::<u64>(), 1910);
        // Address-ordered, and no two sections touch: what the two managers
        // held separately came out coalesced.
        for w in sections.windows(2) {
            assert!(w[0].0 + w[0].1 < w[1].0, "{sections:?}");
        }
        // Two headers plus the two sections blocks they name.
        assert_eq!(fs.superseded.len(), 4);
        for &(addr, len) in &fs.superseded {
            assert!(len > 0);
            assert!(
                !sections
                    .iter()
                    .any(|&(a, l)| addr < a + l && a < addr + len),
                "manager block {addr:#x}+{len} sits in a free section"
            );
        }
        drop(writer);
        let _ = std::fs::remove_file(&path);
    }

    /// A file created with non-default file-space properties carries the
    /// message that declares them, and one created to persist gets real
    /// managers as soon as anything is freed.
    #[test]
    fn a_created_file_declares_the_strategy_it_was_made_with() {
        let path = temp_path("fsm_create");
        {
            let w = Hdf5Writer::create_with_options(
                &path,
                FileCreateOptions {
                    file_space: FileSpaceConfig::new(FileSpaceStrategy::FsmAggr, true, 1),
                    ..Default::default()
                },
            )
            .unwrap();
            let i = w
                .create_dataset("keep", DatatypeMessage::i32_type(), &[8])
                .unwrap();
            w.write_dataset_raw(i, &[0u8; 32]).unwrap();
            w.close().unwrap();
        }

        let info = read_only_append(&path)
            .free_space
            .as_deref()
            .expect("the created file declares a strategy")
            .info
            .clone();
        assert_eq!(info.strategy, FileSpaceStrategy::FsmAggr);
        assert!(info.persist);
        assert_eq!(info.threshold, 1);
        assert_eq!(info.page_size, 4096);
        // The creation released nothing, so no manager has an address yet.
        assert!(info.fs_addr.iter().all(|&a| a == UNDEF_ADDR));

        // An append supersedes the root header and the extension, and that
        // freed space is what the managers now record.
        append_one(&path, "added", false);
        assert!(
            tracked_free_space(&path) > 0,
            "the append recorded no free space"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// The two strategies without managers, and the default. All three are
    /// `H5Pset_file_space_strategy` settings; only the default leaves the file
    /// without the message.
    #[test]
    fn a_strategy_without_managers_still_declares_itself() {
        for (strategy, persist) in [
            (FileSpaceStrategy::Aggr, true),
            (FileSpaceStrategy::None, false),
        ] {
            let path = temp_path("fsm_nomgr");
            {
                let w = Hdf5Writer::create_with_options(
                    &path,
                    FileCreateOptions {
                        file_space: FileSpaceConfig::new(strategy, persist, 7),
                        ..Default::default()
                    },
                )
                .unwrap();
                w.create_dataset("d", DatatypeMessage::f64_type(), &[4])
                    .unwrap();
                w.close().unwrap();
            }
            // Read through the reader, not the writer: a reopen only builds
            // free-space state for a file it will rewrite managers for, and
            // these two have none.
            let info = declared_file_space(&path).expect("the strategy is declared");
            assert_eq!(info.strategy, strategy);
            // `H5P__set_file_space_strategy` stores neither for a strategy
            // that has no managers, so both keep the library defaults.
            assert!(!info.persist);
            assert_eq!(info.threshold, 1);
            let _ = std::fs::remove_file(&path);
        }
    }

    /// The library defaults are what a file says by saying nothing.
    #[test]
    fn the_default_strategy_writes_no_message() {
        let path = temp_path("fsm_default");
        {
            let w = Hdf5Writer::create_with_options(
                &path,
                FileCreateOptions {
                    file_space: FileSpaceConfig::new(FileSpaceStrategy::FsmAggr, false, 1),
                    ..Default::default()
                },
            )
            .unwrap();
            w.create_dataset("d", DatatypeMessage::f64_type(), &[4])
                .unwrap();
            w.close().unwrap();
        }
        assert!(declared_file_space(&path).is_none());
        let _ = std::fs::remove_file(&path);
    }

    /// The file-space info message a file carries, read back the way any
    /// reader sees it.
    fn declared_file_space(path: &std::path::Path) -> Option<FileSpaceInfoMessage> {
        crate::io::reader::Hdf5Reader::open(path)
            .unwrap()
            .superblock_extension()
            .file_space_info
            .clone()
    }

    /// A created paged file is laid out on its page grid: the superblock takes
    /// the whole of page zero and the rest of that page is the metadata
    /// manager's first section, which is what `H5MF__alloc_pagefs` gives
    /// `H5F__super_init`'s `H5MF_alloc(f, H5FD_MEM_SUPER, ...)`.
    #[test]
    fn a_created_paged_file_lays_its_pages_out() {
        let path = temp_path("fsm_paged_created");
        {
            let w = Hdf5Writer::create_with_options(
                &path,
                FileCreateOptions {
                    file_space: FileSpaceConfig::new(FileSpaceStrategy::Page, true, 1),
                    ..Default::default()
                },
            )
            .unwrap();
            let i = w
                .create_dataset("keep", DatatypeMessage::i32_type(), &[8])
                .unwrap();
            w.write_dataset_raw(i, &[0u8; 32]).unwrap();
            w.close().unwrap();
        }
        let info = read_only_append(&path)
            .free_space
            .as_deref()
            .expect("the created file declares a strategy")
            .info
            .clone();
        assert_eq!(info.strategy, FileSpaceStrategy::Page);
        assert!(info.persist);
        assert_eq!(info.page_size, 4096);
        assert_eq!(
            std::fs::metadata(&path).unwrap().len() % info.page_size,
            0,
            "a paged file ends on a page boundary"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// A userblock has to be a whole number of pages, or every page boundary
    /// after it is off the file's own grid — `H5F__super_init` refuses one
    /// that is not (H5Fsuper.c:1182-1192).
    #[test]
    fn a_paged_file_refuses_a_userblock_smaller_than_its_page() {
        let path = temp_path("fsm_paged_userblock");
        let Err(err) = Hdf5Writer::create_with_options(
            &path,
            FileCreateOptions {
                file_space: FileSpaceConfig::new(FileSpaceStrategy::Page, true, 1),
                userblock: 512,
                ..Default::default()
            },
        ) else {
            panic!("a 512-byte userblock was accepted on a 4096-byte page");
        };
        assert!(
            format!("{err}").contains("multiple of its 4096-byte"),
            "{err}"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// A page size the builder names is the page the file is actually laid
    /// out in, not just a number the message repeats: every allocation is
    /// shaped by it and the file ends on one of its boundaries.
    #[test]
    fn a_file_created_at_a_non_default_page_size_allocates_by_it() {
        let path = temp_path("fsm_page_size_8k");
        {
            let w = Hdf5Writer::create_with_options(
                &path,
                FileCreateOptions {
                    file_space: FileSpaceConfig::new(FileSpaceStrategy::Page, true, 1)
                        .with_page_size(8192),
                    ..Default::default()
                },
            )
            .unwrap();
            let i = w
                .create_dataset("keep", DatatypeMessage::i32_type(), &[8])
                .unwrap();
            w.write_dataset_raw(i, &[0u8; 32]).unwrap();
            w.close().unwrap();
        }
        let info = read_only_append(&path)
            .free_space
            .as_deref()
            .expect("the created file declares a strategy")
            .info
            .clone();
        assert_eq!(info.page_size, 8192);
        assert_eq!(
            std::fs::metadata(&path).unwrap().len() % 8192,
            0,
            "the file ends on one of the pages it was created with"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// The page size is the fourth of the four properties `H5F__super_init`
    /// compares against the library defaults (H5Fsuper.c:1092-1097), so
    /// naming it is on its own enough to give a file the message — under the
    /// default strategy, which allocates without it.
    #[test]
    fn a_non_default_page_size_alone_gives_the_file_a_message() {
        let path = temp_path("fsm_page_size_only");
        {
            let w = Hdf5Writer::create_with_options(
                &path,
                FileCreateOptions {
                    file_space: FileSpaceConfig::default().with_page_size(1024),
                    ..Default::default()
                },
            )
            .unwrap();
            w.close().unwrap();
        }
        let info = declared_file_space(&path)
            .expect("a file naming only a page size still carries the message");
        assert_eq!(info.strategy, FileSpaceStrategy::FsmAggr);
        assert!(!info.persist);
        assert_eq!(info.page_size, 1024);
        let _ = std::fs::remove_file(&path);
    }

    /// `H5Pset_file_space_page_size` refuses anything below 512 or above
    /// 1 GiB (H5Pfcpl.c:1389-1393), and nothing between: no power of two is
    /// required, so a size the bounds admit is one the file may carry.
    #[test]
    fn a_page_size_outside_the_library_bounds_is_refused() {
        for size in [0, 1, 511, PAGE_SIZE_MAX + 1] {
            let path = temp_path(&format!("fsm_page_size_bad_{size}"));
            let Err(err) = Hdf5Writer::create_with_options(
                &path,
                FileCreateOptions {
                    file_space: FileSpaceConfig::new(FileSpaceStrategy::Page, true, 1)
                        .with_page_size(size),
                    ..Default::default()
                },
            ) else {
                panic!("a {size}-byte file-space page was accepted");
            };
            assert!(
                format!("{err}").contains("between 512 bytes and 1073741824"),
                "{err}"
            );
            let _ = std::fs::remove_file(&path);
        }
        let path = temp_path("fsm_page_size_odd");
        let w = Hdf5Writer::create_with_options(
            &path,
            FileCreateOptions {
                file_space: FileSpaceConfig::new(FileSpaceStrategy::Page, true, 1)
                    .with_page_size(513),
                ..Default::default()
            },
        )
        .expect("513 is inside the bounds, and no power of two is required");
        w.close().unwrap();
        let _ = std::fs::remove_file(&path);
    }

    /// A paged file's managers are read on reopen, the same as any other
    /// file's: paged aggregation changes which manager a request maps to, not
    /// whether the file has managers to rewrite.
    #[test]
    fn a_paged_file_reports_the_managers_it_persists() {
        let path = fixture_copy("fsm_persist_page.h5", "fsm_read_paged");
        let writer = Hdf5Writer::open_append(&path).unwrap();
        let fs = writer.free_space.as_deref().expect("no managers read");
        assert_eq!(fs.info.strategy, FileSpaceStrategy::Page);
        assert!(
            !writer.allocator.free_extents().is_empty(),
            "the sections the file records were not put back in circulation"
        );
        drop(writer);
        let _ = std::fs::remove_file(&path);
    }

    /// A file with no file-space info message at all — every file this crate
    /// creates — has nothing to read and nothing to write back.
    #[test]
    fn a_file_without_a_strategy_has_no_managers() {
        let path = temp_path("fsm_none");
        {
            let w = Hdf5Writer::create(&path).unwrap();
            w.create_dataset("d", DatatypeMessage::f64_type(), &[4])
                .unwrap();
            w.close().unwrap();
        }
        let writer = Hdf5Writer::open_append(&path).unwrap();
        assert!(writer.free_space.is_none());
        drop(writer);
        let _ = std::fs::remove_file(&path);
    }
    /// Sum of the sections the managers a file names actually hold — what
    /// `h5stat -S` prints as "Amount of tracked free space", read back through
    /// this crate's own decoder so a test can assert on it. A reopen seeds the
    /// allocator with exactly those sections, so its free list is the number.
    fn tracked_free_space(path: &std::path::Path) -> u64 {
        read_only_append(path)
            .allocator
            .free_blocks()
            .iter()
            .map(|b| b.1)
            .sum()
    }

    /// Open for append and mark the writer closed, so dropping it releases the
    /// file lock instead of finalizing and rewriting what is being inspected.
    fn read_only_append(path: &std::path::Path) -> Hdf5Writer {
        let mut w = Hdf5Writer::open_append(path).unwrap();
        w.closed = true;
        w
    }

    /// Add one small dataset, the smallest append that still rewrites the root
    /// header, the superblock extension and — on a persisting file — the
    /// free-space manager.
    fn append_one(path: &std::path::Path, name: &str, disable_managers: bool) {
        let mut w = Hdf5Writer::open_append(path).unwrap();
        if disable_managers {
            // Both halves of the change, so the control is the file as this
            // crate wrote it before: the session neither allocates from the
            // recorded sections nor writes any back.
            w.free_space = None;
            w.allocator.reset_free_list(&[]);
        }
        let i = w
            .create_dataset(name, DatatypeMessage::i32_type(), &[8])
            .unwrap();
        w.write_dataset_raw(
            i,
            &(0..8i32).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        w.close().unwrap();
    }

    /// The block list a reopen carries for the superblock extension covers
    /// every chunk of the header, not just the first. The fixture's extension
    /// is a two-chunk header — libhdf5 put the file-space info message in a
    /// continuation — and freeing chunk zero alone left the continuation
    /// allocated with nothing naming it.
    #[test]
    fn a_reopen_carries_every_chunk_of_the_superblock_extension() {
        let path = fixture_copy("fsm_persist.h5", "fsm_ext_chunks");
        let blocks = read_only_append(&path).extension.superseded.clone();
        assert!(
            blocks.len() > 1,
            "the fixture's extension is one chunk, so this proves nothing: {blocks:?}"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// An append on a persisting file both spends and records the space its
    /// managers track: the new dataset comes out of the sections the file
    /// already had, and what the rewrite frees goes back into them.
    #[test]
    fn an_append_reuses_and_records_the_space_the_managers_track() {
        let path = fixture_copy("fsm_persist.h5", "fsm_write");
        let original = std::fs::metadata(&path).unwrap().len();
        let before = tracked_free_space(&path);
        assert_eq!(before, 1910, "the fixture's own managers");

        append_one(&path, "added", false);
        let size = std::fs::metadata(&path).unwrap().len();
        let tracked = tracked_free_space(&path);

        // Negative control: the same append with both halves of this off — no
        // allocating out of the recorded sections and no writing any back —
        // which is what this crate did before it read free space at all.
        let control = fixture_copy("fsm_persist.h5", "fsm_write_control");
        append_one(&control, "added", true);
        let control_size = std::fs::metadata(&control).unwrap().len();
        assert_eq!(
            tracked_free_space(&control),
            before,
            "with the manager rewrite disabled the number must not move"
        );

        // The new dataset's raw data comes out of the raw-data sections the
        // file already recorded, so the append grows the file by less than the
        // same append with the reuse off. It does not stop the growth:
        // `H5MF_alloc` asks one manager and no other, and of this fixture's
        // 1910 free bytes 1848 are raw-data ones, so the metadata the append
        // writes still comes from the end of the file.
        assert!(
            size < control_size,
            "the append took nothing from the {before} bytes free: \
             {original} grew to {size}, the control to {control_size}"
        );
        assert!(
            control_size > original,
            "the control has to grow or it proves nothing"
        );
        // Space no manager and no object claims — `h5stat -S`'s "unaccounted
        // space" — is what the leak was, and it is smaller now.
        assert!(
            size - tracked < control_size - before,
            "unaccounted space went from {} to {}",
            control_size - before,
            size - tracked
        );

        for p in [&path, &control] {
            let _ = std::fs::remove_file(p);
        }
    }

    /// The set the writer holds free when it finishes is exactly the set the
    /// manager it just wrote records — the invariant that makes the on-disk
    /// managers a faithful account of the file's free space.
    #[test]
    fn the_manager_records_the_free_list_the_close_ends_with() {
        let path = fixture_copy("fsm_persist.h5", "fsm_roundtrip");
        let internal = {
            let mut w = Hdf5Writer::open_append(&path).unwrap();
            let i = w
                .create_dataset("added", DatatypeMessage::i32_type(), &[8])
                .unwrap();
            w.write_dataset_raw(i, &[0u8; 32]).unwrap();
            w.finalize(true).unwrap();
            let blocks = w.allocator.free_extents();
            w.closed = true;
            blocks
        };
        assert!(!internal.is_empty(), "the append freed nothing");

        // Classes included: a section read back out of the wrong manager is a
        // section libhdf5 would offer to the wrong kind of allocation.
        let reread = {
            let w = read_only_append(&path);
            assert!(w.free_space.is_some(), "managers were written");
            w.allocator.free_extents()
        };
        assert_eq!(internal, reread);
        let _ = std::fs::remove_file(&path);
    }

    /// The paged half of
    /// [`the_manager_records_the_free_list_the_close_ends_with`]: a paged
    /// file's sections carry a page and a class as well as an address, and a
    /// section written into the wrong manager or split across a page boundary
    /// would come back different.
    #[test]
    fn the_manager_records_the_free_list_a_paged_close_ends_with() {
        let path = fixture_copy("fsm_persist_page.h5", "fsm_paged_roundtrip");
        let internal = {
            let mut w = Hdf5Writer::open_append(&path).unwrap();
            let i = w
                .create_dataset("added", DatatypeMessage::i32_type(), &[8])
                .unwrap();
            w.write_dataset_raw(i, &[0u8; 32]).unwrap();
            w.finalize(true).unwrap();
            let blocks = w.allocator.free_extents();
            w.closed = true;
            blocks
        };
        assert!(!internal.is_empty(), "the append freed nothing");

        let reread = {
            let w = read_only_append(&path);
            assert!(w.free_space.is_some(), "managers were written");
            w.allocator.free_extents()
        };
        assert_eq!(internal, reread);
        let _ = std::fs::remove_file(&path);
    }

    /// Negative control for the paged managers: with the read and the rewrite
    /// both off — the file as this crate handled a paged file before — the
    /// space the append frees is recorded nowhere, and the number this crate
    /// reads back is the fixture's own.
    #[test]
    fn a_paged_append_records_nothing_without_the_manager_rewrite() {
        let path = fixture_copy("fsm_persist_page.h5", "fsm_paged_measured");
        let control = fixture_copy("fsm_persist_page.h5", "fsm_paged_control");
        let before = tracked_free_space(&path);
        let original = std::fs::metadata(&path).unwrap().len();

        append_one(&path, "added", false);
        append_one(&control, "added", true);

        assert_eq!(
            tracked_free_space(&control),
            before,
            "the control moved the number it is there to hold still"
        );
        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            original,
            "the append grew a paged file with {before} bytes recorded free"
        );
        assert!(
            std::fs::metadata(&control).unwrap().len() > original,
            "the control has to grow or it proves nothing"
        );
        assert_ne!(
            tracked_free_space(&path),
            before,
            "the managers came back holding what the fixture wrote"
        );
        for p in [&path, &control] {
            let _ = std::fs::remove_file(p);
        }
    }

    /// A block released from a dataset's raw data is recorded by the manager
    /// `H5MF_ALLOC_TO_FS_AGGR_TYPE` maps `H5FD_MEM_DRAW` to, and nothing else
    /// is: the dichotomy the sec2 driver installs is what decides, and the two
    /// managers it collapses to are the file-space info message's slots 0 and
    /// 2.
    #[test]
    fn a_released_raw_block_lands_in_the_raw_data_manager() {
        let path = temp_path("fsm_dichotomy");
        {
            let w = Hdf5Writer::create_with_options(
                &path,
                FileCreateOptions {
                    file_space: FileSpaceConfig::new(FileSpaceStrategy::FsmAggr, true, 1),
                    ..Default::default()
                },
            )
            .unwrap();
            let i = w
                .create_dataset("bulk", DatatypeMessage::i32_type(), &[256])
                .unwrap();
            w.write_dataset_raw(i, &vec![0u8; 1024]).unwrap();
            w.create_dataset("keep", DatatypeMessage::i32_type(), &[8])
                .unwrap();
            w.close().unwrap();
        }
        let (raw_addr, raw_len) = {
            let w = read_only_append(&path);
            let i = w.dataset_index("bulk").unwrap();
            let ds = w.ds(i);
            let m = ds.lock();
            (m.data_addr, m.data_size)
        };
        assert!(raw_len >= 1024, "the raw block is {raw_len} bytes");
        {
            let w = Hdf5Writer::open_append(&path).unwrap();
            w.delete_dataset("bulk").unwrap();
            w.close().unwrap();
        }

        let mut w = read_only_append(&path);
        let info = w
            .free_space
            .as_deref()
            .expect("the file persists managers")
            .info
            .clone();
        assert_ne!(info.fs_addr[0], UNDEF_ADDR, "no metadata manager");
        assert_ne!(info.fs_addr[2], UNDEF_ADDR, "no raw-data manager");
        for (slot, &addr) in info.fs_addr.iter().enumerate() {
            if slot != 0 && slot != 2 {
                assert_eq!(addr, UNDEF_ADDR, "slot {slot} names a manager");
            }
        }

        let found = crate::io::free_space_io::read_managers(&mut w.handle, &w.ctx, &info).unwrap();
        let inside = |b: &FreeBlock| b.addr >= raw_addr && b.addr + b.len <= raw_addr + raw_len;
        let raw: Vec<&FreeBlock> = found
            .sections
            .iter()
            .filter(|b| b.manager == FreeSpaceManager::RawData)
            .collect();
        assert!(
            !raw.is_empty(),
            "the deleted dataset's bytes were not recorded"
        );
        assert!(
            raw.iter().all(|b| inside(b)),
            "a raw-data section is outside the deleted dataset's block: {raw:?}"
        );
        assert!(
            found
                .sections
                .iter()
                .filter(|b| b.manager == FreeSpaceManager::Metadata)
                .all(|b| !inside(b)),
            "raw-data bytes were recorded by the metadata manager"
        );
        drop(w);
        let _ = std::fs::remove_file(&path);
    }

    /// A reopened paged file's managers are this writer's to rewrite, and the
    /// three the sec2 driver can reach are the only ones it names.
    ///
    /// `H5MF__alloc_to_fs_type` (H5MF.c:265) sends a request of at least one
    /// page to `H5F_MEM_PAGE_GENERIC` unless the driver declares
    /// `H5FD_FEAT_PAGED_AGGR`, which only the multi and split drivers do, so a
    /// sec2 file has the dichotomy's two small managers and that one large
    /// one: message slots 0, 2 and 6.
    #[test]
    fn a_paged_file_names_only_the_managers_sec2_can_reach() {
        let path = fixture_copy("fsm_persist_page.h5", "fsm_write_paged");
        assert!(
            read_only_append(&path).free_space.is_some(),
            "the paged fixture's managers were not read"
        );
        append_one(&path, "added", false);

        let mut w = read_only_append(&path);
        let info = w
            .free_space
            .as_deref()
            .expect("the file persists managers")
            .info
            .clone();
        assert_eq!(info.strategy, FileSpaceStrategy::Page);
        for (slot, &addr) in info.fs_addr.iter().enumerate() {
            if !matches!(slot, 0 | 2 | 6) {
                assert_eq!(addr, UNDEF_ADDR, "slot {slot} names a manager");
            }
        }
        assert!(
            info.fs_addr.iter().any(|&a| a != UNDEF_ADDR),
            "the rewritten file records nothing free"
        );
        crate::io::free_space_io::read_managers(&mut w.handle, &w.ctx, &info).unwrap();
        drop(w);
        let _ = std::fs::remove_file(&path);
    }

    /// Every section a paged file records sits inside one page, and the pages
    /// its small managers use are pages of their own kind — the invariant
    /// `H5MF__alloc_pagefs` maintains by giving each small request a whole
    /// page of its class and recording the rest of it in that class's manager.
    #[test]
    fn a_paged_files_small_sections_stay_inside_one_page_of_one_kind() {
        let path = fixture_copy("fsm_persist_page.h5", "fsm_paged_pages");
        append_one(&path, "added", false);

        let mut w = read_only_append(&path);
        let info = w
            .free_space
            .as_deref()
            .expect("the file persists managers")
            .info
            .clone();
        let page = info.page_size;
        let found = crate::io::free_space_io::read_managers(&mut w.handle, &w.ctx, &info).unwrap();
        let mut kind_of_page: std::collections::HashMap<u64, FreeSpaceManager> =
            std::collections::HashMap::new();
        for section in &found.sections {
            if section.manager == FreeSpaceManager::Large {
                continue;
            }
            assert_eq!(
                section.addr / page,
                (section.addr + section.len - 1) / page,
                "the section at {:#x} crosses a page boundary",
                section.addr
            );
            let owner = kind_of_page
                .entry(section.addr / page)
                .or_insert(section.manager);
            assert_eq!(
                *owner,
                section.manager,
                "page {} holds sections of two kinds",
                section.addr / page
            );
        }
        drop(w);
        let _ = std::fs::remove_file(&path);
    }

    #[derive(Clone, Copy, Debug)]
    enum VlenStorage {
        Compact,
        External,
    }

    fn create_vlen_strings(w: &Hdf5Writer, storage: VlenStorage, raw: &std::path::Path) -> usize {
        let dt = DatatypeMessage::vlen_string_utf8();
        match storage {
            VlenStorage::Compact => w.create_compact_dataset("s", dt, &[2]).unwrap(),
            VlenStorage::External => {
                let name = raw.to_str().unwrap();
                w.create_external_dataset("s", dt, &[2], None, &[(name, 0, 64)])
                    .unwrap()
            }
        }
    }

    fn long_string(i: usize) -> String {
        format!("{i:0>300}")
    }

    #[test]
    fn replacing_strings_releases_what_compact_and_external_storage_held() {
        for storage in [VlenStorage::Compact, VlenStorage::External] {
            let size_after = |updates: usize| {
                let path = temp_path(&format!("vlen_replace_{storage:?}_{updates}"));
                let raw = path.with_extension("raw");
                let w = Hdf5Writer::create(&path).unwrap();
                let idx = create_vlen_strings(&w, storage, &raw);
                for i in 0..updates {
                    let s = long_string(i);
                    w.write_vlen_strings_slice(idx, 0, &[&s, &s]).unwrap();
                }
                w.close().unwrap();
                let n = std::fs::metadata(&path).unwrap().len();
                std::fs::remove_file(&path).ok();
                std::fs::remove_file(&raw).ok();
                n
            };
            assert_eq!(size_after(40), size_after(3), "{storage:?}");
        }
    }

    #[test]
    fn deleting_a_vlen_dataset_releases_what_compact_and_external_storage_held() {
        use crate::format::global_heap::{decode_vlen_reference, vlen_reference_size};
        for storage in [VlenStorage::Compact, VlenStorage::External] {
            let path = temp_path(&format!("vlen_delete_{storage:?}"));
            let raw = path.with_extension("raw");
            let w = Hdf5Writer::create(&path).unwrap();
            let idx = create_vlen_strings(&w, storage, &raw);
            w.write_vlen_strings_slice(idx, 0, &["a", "b"]).unwrap();
            let refs = match storage {
                VlenStorage::Compact => w.ds(idx).lock().compact.clone().unwrap(),
                VlenStorage::External => std::fs::read(&raw).unwrap(),
            };
            let first = &refs[..vlen_reference_size(&w.ctx)];
            let (_, collection, _) = decode_vlen_reference(first, &w.ctx).unwrap();
            assert!(!reclaimed(&w, collection), "{storage:?} before the delete");
            w.delete_dataset("s").unwrap();
            assert!(reclaimed(&w, collection), "{storage:?} after the delete");
            w.close().unwrap();
            std::fs::remove_file(&path).ok();
            std::fs::remove_file(&raw).ok();
        }
    }
}
