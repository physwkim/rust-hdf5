//! Data layout message (type 0x08) — describes how raw data is stored.
//!
//! Binary layout (versions 1 and 2):
//!   Byte 0: version = 1 or 2
//!   Byte 1: dimensionality D
//!   Byte 2: layout class (0=compact, 1=contiguous, 2=chunked)
//!   Bytes 3-7: reserved
//!   address(sizeof_addr), contiguous and chunked only
//!   D 4-byte LE dimension sizes: chunk dims (last is the element size) for
//!   chunked; ignored otherwise
//!   compact only: compact_size u32 LE, then compact_size bytes
//!
//! A contiguous message records no size: `H5D__contig_init` takes it from the
//! dataspace and datatype, the dimensions above being 32-bit and so not
//! trusted, which is why [`DataLayoutMessage::decode`] cannot decode one alone.
//!
//! Binary layout (versions 3, 4 and 5):
//!   Byte 0: version = 3, 4 or 5
//!   Byte 1: layout class (0=compact, 1=contiguous, 2=chunked)
//!
//!   Contiguous (class 1):
//!     address: sizeof_addr bytes
//!     size:    sizeof_size bytes
//!
//!   Compact (class 0):
//!     compact_size: u16 LE
//!     data:         compact_size bytes
//!
//! The compact and contiguous bodies are identical in all three versions —
//! `H5O__layout_decode` reads them without consulting the version — so a
//! contiguous dataset written under `libver` v1.10 bounds (version 4) decodes
//! exactly like the version-3 one written under the default bounds.
//!
//! Binary layout (version 3, chunked):
//!   Byte 0: version = 3
//!   Byte 1: layout class = 2 (chunked)
//!   dimensionality D(1), b_tree_address(sizeof_addr),
//!   D 4-byte LE dimension sizes (chunk dims; last is the element size).
//!   The chunk index is always a version-1 B-tree.
//!
//! Binary layout (versions 4 and 5, chunked only):
//!   Byte 0: version = 4 or 5
//!   Byte 1: layout class = 2 (chunked)
//!   flags(1) + ndims(1) + enc_bytes_per_dim(1)
//!   + dim_sizes(ndims * enc_bytes_per_dim, each LE)
//!   + index_type(1)
//!   + [for earray: 5 param bytes]
//!   + index_address(sizeof_addr)
//!
//! Version 5 (libhdf5 2.0) differs from version 4 only in the version byte;
//! see `VERSION_5` for its effect on filtered chunk indexes.
//!
//! Binary layout (versions 4 and 5, virtual only):
//!   Byte 0: version = 4 or 5
//!   Byte 1: layout class = 3 (virtual)
//!   heap_address(sizeof_addr) + heap_index(4, u32 LE)
//!
//! The virtual mapping list itself (source/virtual file names and
//! selections) is not inline: `heap_address`/`heap_index` name a global
//! heap object holding it (H5D__virtual_load_layout, H5Dvirtual.c) —
//! decoded separately by [`crate::format::messages::virtual_mapping`].

use crate::format::bytes::{read_le_addr as read_addr, read_le_uint as read_size};
use crate::format::messages::dataspace::MAX_RANK;
use crate::format::messages::external_file_list::{ExternalFileListMessage, UNLIMITED};
use crate::format::{FormatContext, FormatError, FormatResult, UNDEF_ADDR};

/// Oldest layout message version libhdf5 accepts (`H5O_LAYOUT_VERSION_1`).
const VERSION_1: u8 = 1;
const VERSION_2: u8 = 2;
const VERSION_3: u8 = 3;
const VERSION_4: u8 = 4;
/// Layout message version 5: structurally identical to version 4; it only
/// changes how filtered-chunk sizes are encoded inside the chunk-index data
/// structures (a fixed `sizeof_size` field). The reader derives that width
/// from the chunk-index header, so v5 is decoded exactly like v4.
const VERSION_5: u8 = 5;

/// `H5O_LAYOUT_VERSION_DEFAULT` (H5Oprivate.h:451), the version a dataset
/// creation property list starts its layout message at (`H5D_DEF_LAYOUT_*`,
/// H5Pdcpl.c:124). Every version-selection rule takes the maximum of this and
/// what the bound or the chunk asks for, so no layout message this writer
/// emits falls below it — not even in a file whose bound's row is version 1.
pub const LAYOUT_VERSION_DEFAULT: u8 = VERSION_3;

/// The chunked layout flag `H5O_LAYOUT_CHUNK_DONT_FILTER_PARTIAL_BOUND_CHUNKS`
/// (H5Oprivate.h:403), which `H5Pset_chunk_opts` sets for
/// `H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS` (H5Pdcpl.c:2639).
pub const CHUNK_DONT_FILTER_PARTIAL_BOUND_CHUNKS: u8 = 0x01;

/// `H5O_LAYOUT_ALL_CHUNK_FLAGS` (H5Oprivate.h:405): every flag a chunked
/// layout may carry.
const CHUNK_ALL_FLAGS: u8 = 0x03;

const CLASS_COMPACT: u8 = 0;
const CLASS_CONTIGUOUS: u8 = 1;
const CLASS_CHUNKED: u8 = 2;
const CLASS_VIRTUAL: u8 = 3;

/// Chunk index type for version-4 chunked layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ChunkIndexType {
    SingleChunk = 1,
    Implicit = 2,
    FixedArray = 3,
    ExtensibleArray = 4,
    BTreeV2 = 5,
}

impl ChunkIndexType {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::SingleChunk),
            2 => Some(Self::Implicit),
            3 => Some(Self::FixedArray),
            4 => Some(Self::ExtensibleArray),
            5 => Some(Self::BTreeV2),
            _ => None,
        }
    }
}

/// Parameters for the extensible array chunk index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EarrayParams {
    pub max_nelmts_bits: u8,
    pub idx_blk_elmts: u8,
    pub sup_blk_min_data_ptrs: u8,
    pub data_blk_min_elmts: u8,
    pub max_dblk_page_nelmts_bits: u8,
}

impl EarrayParams {
    /// Default extensible array parameters (from H5Dpkg.h).
    pub fn default_params() -> Self {
        Self {
            max_nelmts_bits: 32,
            idx_blk_elmts: 4,
            sup_blk_min_data_ptrs: 4,
            data_blk_min_elmts: 16,
            max_dblk_page_nelmts_bits: 10,
        }
    }
}

/// Parameters for the fixed array chunk index (max_dblk_page_nelmts_bits).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixedArrayParams {
    pub max_dblk_page_nelmts_bits: u8,
}

impl FixedArrayParams {
    pub fn default_params() -> Self {
        Self {
            // libhdf5 rejects 0 here; its default is 10 (1024 elements per
            // data-block page). Must match the value the fixed-array
            // header carries.
            max_dblk_page_nelmts_bits: 10,
        }
    }
}

/// Parameters for the v2 B-tree chunk index (node size, split/merge
/// percentages — libhdf5's creation `cparam`). The v2 B-tree header carries
/// authoritative copies; libhdf5 reads these only at creation, but a
/// rewritten object header must not contradict the header of the tree it
/// points at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bt2Params {
    pub node_size: u32,
    pub split_percent: u8,
    pub merge_percent: u8,
}

impl Bt2Params {
    /// This writer's creation defaults, matching libhdf5's
    /// `H5D_BT2_NODE_SIZE` / `H5D_BT2_SPLIT_PERC` / `H5D_BT2_MERGE_PERC`
    /// (`H5Dpkg.h`).
    pub fn default_params() -> Self {
        use crate::format::chunk_index::btree_v2::{
            BT2_MERGE_PERCENT, BT2_NODE_SIZE, BT2_SPLIT_PERCENT,
        };
        Self {
            node_size: BT2_NODE_SIZE,
            split_percent: BT2_SPLIT_PERCENT,
            merge_percent: BT2_MERGE_PERCENT,
        }
    }
}

/// Filtered single-chunk index parameters.
///
/// When a version-4 chunked layout uses the Single Chunk index AND the
/// layout's "single index with filter" flag (`flags & 0x02`) is set,
/// libhdf5 stores the chunk's on-disk (post-filter) size and its per-chunk
/// filter mask inline in the layout message rather than in a separate index
/// structure (H5Olayout.c). The mask must be honored on read: a set bit
/// means the corresponding filter was *not* applied to this chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SingleChunkFilter {
    /// On-disk (filtered) size of the single chunk, in bytes.
    pub nbytes: u64,
    /// Per-chunk filter mask: bit `i` set ⟹ filter `i` (forward pipeline
    /// order) was skipped for this chunk and must not be reversed on read.
    pub filter_mask: u32,
}

/// Data layout message payload.
#[derive(Debug, Clone, PartialEq)]
pub enum DataLayoutMessage {
    /// Contiguous storage — raw data in a single block.
    Contiguous {
        /// Message version byte, as decoded (1 to 5), or 3 for a dataset
        /// created here, as libhdf5 2.0 creates one (H5Dcontig.c:488). One
        /// below 3 encodes as 3.
        version: u8,
        /// Address of raw data.  `UNDEF_ADDR` if not yet allocated.
        address: u64,
        /// Size of raw data in bytes.
        size: u64,
    },
    /// Compact storage — raw data stored within the object header.
    Compact {
        /// Message version byte, as for [`Self::Contiguous`]
        /// (H5Dcompact.c:201).
        version: u8,
        /// The raw data bytes.
        data: Vec<u8>,
    },
    /// Version 3 chunked storage, indexed by a version-1 B-tree.
    ///
    /// This is what libhdf5 / h5py writes for a chunked dataset created
    /// with the default `libver` bounds.
    ChunkedV3 {
        /// Chunk dimension sizes, including the trailing element-size
        /// dimension (so the chunk rank is `chunk_dims.len() - 1`).
        chunk_dims: Vec<u64>,
        /// Address of the version-1 B-tree that indexes the chunks.
        b_tree_address: u64,
    },
    /// Version 4 chunked storage. Version 5 shares this exact wire format —
    /// only the version byte differs — so both decode into this variant.
    ChunkedV4 {
        /// Message version byte: 4 or 5. Version 5 (libhdf5 2.0,
        /// `H5O_LAYOUT_VERSION_5`) declares that the chunk index encodes
        /// filtered-chunk sizes in a fixed `sizeof_size`-byte field instead
        /// of the width derived from the chunk byte count, so a filter may
        /// expand a chunk without overflowing the field. Readers older than
        /// libhdf5 2.0 reject version 5.
        version: u8,
        flags: u8,
        /// Chunk dimension sizes.
        chunk_dims: Vec<u64>,
        /// Type of chunk index structure.
        index_type: ChunkIndexType,
        /// Extensible array parameters (present when index_type == ExtensibleArray).
        earray_params: Option<EarrayParams>,
        /// Fixed array parameters (present when index_type == FixedArray).
        farray_params: Option<FixedArrayParams>,
        /// v2 B-tree parameters (present when index_type == BTreeV2).
        bt2_params: Option<Bt2Params>,
        /// Filtered single-chunk parameters (present when index_type ==
        /// SingleChunk and the layout's filtered flag `0x02` is set).
        single_chunk_filter: Option<SingleChunkFilter>,
        /// Address of the chunk index structure.
        index_address: u64,
    },
    /// Virtual dataset storage (H5D_VIRTUAL): the layout carries no data
    /// address of its own. `heap_address`/`heap_index` name the global
    /// heap object holding the mapping list — decode it with
    /// [`crate::format::messages::virtual_mapping::VirtualMappingList`].
    Virtual {
        /// Message version byte: 4 or 5 (virtual layout did not exist
        /// before version 4; version 5 is identical here).
        version: u8,
        /// Address of the global heap collection holding the mapping list.
        heap_address: u64,
        /// 1-based index of the mapping-list object within that
        /// collection. `0` means no mapping list has been written yet
        /// (a virtual dataset created but never given any mappings).
        heap_index: u32,
    },
}

impl DataLayoutMessage {
    /// The allocation time of a dataset that declares none: `H5P__set_layout`
    /// (H5Pdcpl.c:1865) at create and `H5D__open_oid` (H5Dint.c:1804) at open
    /// pick it from the storage class alone.
    pub(crate) fn default_alloc_time(&self) -> u8 {
        use crate::format::messages::fill_value::{
            ALLOC_TIME_EARLY, ALLOC_TIME_INCR, ALLOC_TIME_LATE,
        };
        match self {
            Self::Compact { .. } => ALLOC_TIME_EARLY,
            Self::Contiguous { .. } => ALLOC_TIME_LATE,
            Self::ChunkedV3 { .. } | Self::ChunkedV4 { .. } | Self::Virtual { .. } => {
                ALLOC_TIME_INCR
            }
        }
    }

    /// The checks libhdf5 makes between a layout and the dataset's sibling
    /// dataspace and datatype messages as the dataset opens, when the
    /// layout's own storage holds its data (no external file list):
    ///
    /// - A chunked layout's stored dimensionality is the chunk rank plus one
    ///   trailing element-size dimension, so it must be exactly one more
    ///   than the dataspace rank (`H5O__layout_decode`, H5Olayout.c;
    ///   HDFGroup/hdf5#6508, CVE-2026-19025). Left to chunk I/O, disagreeing
    ///   ranks decode the index keys at the wrong rank and the chunk grid
    ///   cannot be indexed.
    /// - Its element-size dimension must be the datatype's size, its byte
    ///   size must fit `u64`, and under a version-1 B-tree index it must fit
    ///   the index's 32-bit record (`H5D__chunk_set_sizes` and
    ///   `H5D__chunk_init`, H5Dchunk.c in libhdf5 2.0).
    /// - A compact layout's stored bytes must be exactly the extent's
    ///   element count times the stored element size (`H5D__compact_init`,
    ///   H5Dcompact.c:255-269). Left to I/O, a short payload is read past
    ///   its end by any selection that reaches the missing elements.
    /// - A contiguous layout's extent must have a byte size that fits `u64`
    ///   (`H5D__contig_check`, H5Dcontig.c:384-394).
    ///
    /// Virtual layouts have none and always pass.
    pub fn check_against_dataset(
        &self,
        dataspace: &crate::format::messages::dataspace::DataspaceMessage,
        datatype: &crate::format::messages::datatype::DatatypeMessage,
        ctx: &FormatContext,
    ) -> FormatResult<()> {
        self.check_chunk_rank(dataspace)?;
        match self {
            Self::ChunkedV3 { chunk_dims, .. } | Self::ChunkedV4 { chunk_dims, .. } => {
                let rank = dataspace.dims.len();
                let dt_size = datatype.element_size_ctx(ctx) as u64;
                if chunk_dims[rank] != dt_size {
                    return Err(FormatError::InvalidData(format!(
                        "the chunk's element-size dimension is {} but the datatype is \
                         {dt_size} bytes",
                        chunk_dims[rank]
                    )));
                }
                let Some(chunk_bytes) = chunk_dims.iter().try_fold(1u64, |n, &d| n.checked_mul(d))
                else {
                    return Err(FormatError::InvalidData(format!(
                        "a chunk of {chunk_dims:?} bytes overflows u64"
                    )));
                };
                if matches!(self, Self::ChunkedV3 { .. }) && chunk_bytes > u32::MAX as u64 {
                    return Err(FormatError::InvalidData(format!(
                        "a chunk of {chunk_bytes} bytes is past the 4 GiB a version-1 B-tree \
                         index records"
                    )));
                }
                Ok(())
            }
            Self::Compact { data, .. } => {
                let expected = storage_size(dataspace, datatype, ctx)?;
                if data.len() as u64 != expected {
                    return Err(FormatError::InvalidData(format!(
                        "compact storage holds {} bytes but the dataset's {} elements of \
                         {} bytes need {expected}",
                        data.len(),
                        dataspace.element_count().unwrap_or(0),
                        datatype.element_size_ctx(ctx)
                    )));
                }
                Ok(())
            }
            Self::Contiguous { .. } => storage_size(dataspace, datatype, ctx).map(drop),
            Self::Virtual { .. } => Ok(()),
        }
    }

    /// The chunk rank against the dataspace's, checked as the layout message
    /// decodes whatever later holds the data.
    fn check_chunk_rank(
        &self,
        dataspace: &crate::format::messages::dataspace::DataspaceMessage,
    ) -> FormatResult<()> {
        let (Self::ChunkedV3 { chunk_dims, .. } | Self::ChunkedV4 { chunk_dims, .. }) = self else {
            return Ok(());
        };
        let rank = dataspace.dims.len();
        if chunk_dims.len() != rank + 1 {
            return Err(FormatError::InvalidData(format!(
                "chunk dimensionality {} over a rank-{rank} dataspace; the chunk rank plus the \
                 element-size dimension must be {}",
                chunk_dims.len(),
                rank + 1
            )));
        }
        Ok(())
    }

    /// Every check libhdf5 makes on a dataset's layout as the dataset opens:
    /// its extent as `H5D__open_oid` caches it
    /// (`DataspaceMessage::check_dataset_extent`),
    /// the chunk rank as the message decodes, then the layout `init` its
    /// I/O goes through. With an external file list that is `H5D__efl_init`
    /// whatever the layout class (H5Dlayout.c:455-468), bounding the extent
    /// by the list's total (H5Defl.c:198-215), and none of the layout's own;
    /// without one, [`check_against_dataset`](Self::check_against_dataset),
    /// and `H5D__contig_check` refusing contiguous storage that wraps the
    /// address space or ends past `eoa`, the file's relative end of
    /// allocation (H5Dcontig.c:396-411).
    pub(crate) fn check_at_open(
        &self,
        dataspace: &crate::format::messages::dataspace::DataspaceMessage,
        datatype: &crate::format::messages::datatype::DatatypeMessage,
        ctx: &FormatContext,
        external: Option<&ExternalFileListMessage>,
        eoa: u64,
    ) -> FormatResult<()> {
        dataspace
            .check_dataset_extent()
            .map_err(FormatError::InvalidData)?;
        if let Some(efl) = external {
            self.check_chunk_rank(dataspace)?;
            let size = storage_size(dataspace, datatype, ctx)?;
            let total = efl.total_size()?;
            if total != UNLIMITED && size > total {
                return Err(FormatError::InvalidData(
                    "dataspace size exceeds external storage size".into(),
                ));
            }
            return Ok(());
        }
        self.check_against_dataset(dataspace, datatype, ctx)?;
        let Self::Contiguous { address, .. } = self else {
            return Ok(());
        };
        if *address == UNDEF_ADDR {
            return Ok(());
        }
        let size = storage_size(dataspace, datatype, ctx)?;
        if address
            .checked_add(size)
            .is_none_or(|end| end <= *address || end > eoa)
        {
            return Err(FormatError::InvalidData(
                "invalid dataset size, likely file corruption".into(),
            ));
        }
        Ok(())
    }

    /// The storage class and message version, for a message that has to name
    /// which layout it is talking about.
    pub fn describe(&self) -> &'static str {
        match self {
            Self::Contiguous { .. } => "contiguous",
            Self::Compact { .. } => "compact",
            Self::ChunkedV3 { .. } => "chunked, version-1 B-tree index (layout version 3)",
            Self::ChunkedV4 { .. } => "chunked (layout version 4 or 5)",
            Self::Virtual { .. } => "virtual",
        }
    }

    /// Whether a partial edge chunk is stored without the filter pipeline:
    /// a version-4 chunked layout carrying
    /// [`CHUNK_DONT_FILTER_PARTIAL_BOUND_CHUNKS`].
    pub fn dont_filter_partial_bound_chunks(&self) -> bool {
        matches!(self, Self::ChunkedV4 { flags, .. } if flags & CHUNK_DONT_FILTER_PARTIAL_BOUND_CHUNKS != 0)
    }

    /// This layout with [`CHUNK_DONT_FILTER_PARTIAL_BOUND_CHUNKS`] set when
    /// `on`; only a version-4 chunked layout can carry it.
    pub(crate) fn with_dont_filter_partial_bound_chunks(mut self, on: bool) -> Self {
        if let Self::ChunkedV4 { flags, .. } = &mut self {
            if on {
                *flags |= CHUNK_DONT_FILTER_PARTIAL_BOUND_CHUNKS;
            }
        }
        self
    }

    /// Contiguous layout with no data allocated yet.
    pub fn contiguous_unallocated(version: u8, size: u64) -> Self {
        Self::Contiguous {
            version,
            address: UNDEF_ADDR,
            size,
        }
    }

    /// Contiguous layout pointing to allocated data.
    pub fn contiguous(version: u8, address: u64, size: u64) -> Self {
        Self::Contiguous {
            version,
            address,
            size,
        }
    }

    /// Compact layout with inline data.
    pub fn compact(version: u8, data: Vec<u8>) -> Self {
        Self::Compact { version, data }
    }

    /// Version 3 chunked layout indexed by a version-1 B-tree.
    ///
    /// `chunk_dims` must include the trailing element-size dimension.
    pub fn chunked_v3_btree_v1(chunk_dims: Vec<u64>, b_tree_address: u64) -> Self {
        Self::ChunkedV3 {
            chunk_dims,
            b_tree_address,
        }
    }

    /// Version 4 chunked layout with extensible array index.
    ///
    /// `chunk_dims` should include the trailing element-size dimension.
    /// For example, for a 2D dataset with chunk=(1,4) and element_size=8,
    /// pass chunk_dims = [1, 4, 8].
    pub fn chunked_v4_earray(
        version: u8,
        chunk_dims: Vec<u64>,
        earray_params: EarrayParams,
        index_address: u64,
    ) -> Self {
        Self::ChunkedV4 {
            version,
            flags: 0,
            chunk_dims,
            index_type: ChunkIndexType::ExtensibleArray,
            earray_params: Some(earray_params),
            farray_params: None,
            bt2_params: None,
            single_chunk_filter: None,
            index_address,
        }
    }

    /// Version 4 chunked layout with fixed array index.
    ///
    /// `chunk_dims` should include the trailing element-size dimension.
    pub fn chunked_v4_farray(
        version: u8,
        chunk_dims: Vec<u64>,
        farray_params: FixedArrayParams,
        index_address: u64,
    ) -> Self {
        Self::ChunkedV4 {
            version,
            flags: 0,
            chunk_dims,
            index_type: ChunkIndexType::FixedArray,
            earray_params: None,
            farray_params: Some(farray_params),
            bt2_params: None,
            single_chunk_filter: None,
            index_address,
        }
    }

    /// Version 4 chunked layout with B-tree v2 index.
    ///
    /// `chunk_dims` should include the trailing element-size dimension.
    pub fn chunked_v4_btree_v2(
        version: u8,
        chunk_dims: Vec<u64>,
        bt2_params: Bt2Params,
        index_address: u64,
    ) -> Self {
        Self::ChunkedV4 {
            version,
            flags: 0,
            chunk_dims,
            index_type: ChunkIndexType::BTreeV2,
            earray_params: None,
            farray_params: None,
            bt2_params: Some(bt2_params),
            single_chunk_filter: None,
            index_address,
        }
    }

    /// Version 4 chunked layout with the implicit index — no index structure
    /// at all: `index_address` is the start of one contiguous run holding
    /// every chunk of the maximum-extent grid in row-major order, so a
    /// chunk's address is arithmetic (`H5D__none_idx_get_addr`, H5Dnone.c).
    ///
    /// `chunk_dims` should include the trailing element-size dimension.
    pub fn chunked_v4_implicit(version: u8, chunk_dims: Vec<u64>, index_address: u64) -> Self {
        Self::ChunkedV4 {
            version,
            flags: 0,
            chunk_dims,
            index_type: ChunkIndexType::Implicit,
            earray_params: None,
            farray_params: None,
            bt2_params: None,
            single_chunk_filter: None,
            index_address,
        }
    }

    /// Virtual dataset layout pointing at a global-heap mapping list.
    pub fn virtual_layout(version: u8, heap_address: u64, heap_index: u32) -> Self {
        Self::Virtual {
            version,
            heap_address,
            heap_index,
        }
    }

    /// Version 4 (or 5) chunked layout with single-chunk index.
    ///
    /// `chunk_dims` should include the trailing element-size dimension.
    pub fn chunked_v4_single(version: u8, chunk_dims: Vec<u64>, index_address: u64) -> Self {
        Self::ChunkedV4 {
            version,
            flags: 0,
            chunk_dims,
            index_type: ChunkIndexType::SingleChunk,
            earray_params: None,
            farray_params: None,
            bt2_params: None,
            single_chunk_filter: None,
            index_address,
        }
    }

    /// Version 4 (or 5) chunked layout with a *filtered* single-chunk index: the
    /// "single index with filter" flag (`0x02`) is set and the chunk's
    /// on-disk size and filter mask are carried inline
    /// (`H5O_LAYOUT_CHUNK_SINGLE_INDEX_WITH_FILTER`, H5Dsingle.c).
    ///
    /// `chunk_dims` should include the trailing element-size dimension.
    pub fn chunked_v4_single_filtered(
        version: u8,
        chunk_dims: Vec<u64>,
        index_address: u64,
        nbytes: u64,
        filter_mask: u32,
    ) -> Self {
        Self::ChunkedV4 {
            version,
            flags: 0x02,
            chunk_dims,
            index_type: ChunkIndexType::SingleChunk,
            earray_params: None,
            farray_params: None,
            bt2_params: None,
            single_chunk_filter: Some(SingleChunkFilter {
                nbytes,
                filter_mask,
            }),
            index_address,
        }
    }

    // ------------------------------------------------------------------ encode

    pub fn encode(&self, ctx: &FormatContext) -> Vec<u8> {
        match self {
            Self::Contiguous {
                version,
                address,
                size,
            } => {
                let sa = ctx.sizeof_addr as usize;
                let ss = ctx.sizeof_size as usize;
                let mut buf = Vec::with_capacity(2 + sa + ss);
                buf.push((*version).max(VERSION_3));
                buf.push(CLASS_CONTIGUOUS);
                buf.extend_from_slice(&address.to_le_bytes()[..sa]);
                buf.extend_from_slice(&size.to_le_bytes()[..ss]);
                buf
            }
            Self::Compact { version, data } => {
                let mut buf = Vec::with_capacity(2 + 2 + data.len());
                buf.push((*version).max(VERSION_3));
                buf.push(CLASS_COMPACT);
                buf.extend_from_slice(&(data.len() as u16).to_le_bytes());
                buf.extend_from_slice(data);
                buf
            }
            Self::ChunkedV3 {
                chunk_dims,
                b_tree_address,
            } => {
                let sa = ctx.sizeof_addr as usize;
                let ndims = chunk_dims.len() as u8;
                let mut buf = Vec::with_capacity(3 + sa + chunk_dims.len() * 4);
                buf.push(VERSION_3);
                buf.push(CLASS_CHUNKED);
                buf.push(ndims);
                buf.extend_from_slice(&b_tree_address.to_le_bytes()[..sa]);
                // Dimension sizes are always 4 bytes each (UINT32ENCODE).
                for &d in chunk_dims {
                    buf.extend_from_slice(&(d as u32).to_le_bytes());
                }
                buf
            }
            Self::ChunkedV4 {
                version,
                flags,
                chunk_dims,
                index_type,
                earray_params,
                farray_params,
                bt2_params,
                single_chunk_filter,
                index_address,
            } => {
                let sa = ctx.sizeof_addr as usize;
                let ndims = chunk_dims.len() as u8;

                // Compute enc_bytes_per_dim: minimum bytes to represent the
                // max chunk dimension value.
                let max_dim = chunk_dims.iter().copied().max().unwrap_or(1);
                let enc_bytes = enc_bytes_for_value(max_dim);

                debug_assert!(matches!(*version, VERSION_4 | VERSION_5));
                let mut buf = Vec::with_capacity(64);
                buf.push(*version);
                buf.push(CLASS_CHUNKED);
                buf.push(*flags);
                buf.push(ndims);
                buf.push(enc_bytes);

                // Dimension sizes
                for &d in chunk_dims {
                    buf.extend_from_slice(&d.to_le_bytes()[..enc_bytes as usize]);
                }

                // Index type
                buf.push(*index_type as u8);

                // Index-type-specific parameters
                match *index_type {
                    ChunkIndexType::ExtensibleArray => {
                        if let Some(ref params) = earray_params {
                            buf.push(params.max_nelmts_bits);
                            buf.push(params.idx_blk_elmts);
                            buf.push(params.sup_blk_min_data_ptrs);
                            buf.push(params.data_blk_min_elmts);
                            buf.push(params.max_dblk_page_nelmts_bits);
                        }
                    }
                    ChunkIndexType::FixedArray => {
                        if let Some(ref params) = farray_params {
                            buf.push(params.max_dblk_page_nelmts_bits);
                        }
                    }
                    ChunkIndexType::BTreeV2 => {
                        // node_size(4) + split_percent(1) + merge_percent(1),
                        // the same geometry the B-tree header carries — the
                        // message must agree with the BTHD it points at, so
                        // a reopened foreign node size is preserved, not
                        // stamped over with this writer's default.
                        if let Some(ref params) = bt2_params {
                            buf.extend_from_slice(&params.node_size.to_le_bytes());
                            buf.push(params.split_percent);
                            buf.push(params.merge_percent);
                        }
                    }
                    // A filtered single chunk carries its on-disk size
                    // (sizeof_size bytes) and 4-byte filter mask inline, before
                    // the chunk address (H5Olayout.c). Only emit them when the
                    // filtered flag (0x02) is set; an unfiltered single chunk
                    // falls through to the no-extra-parameters arm below.
                    ChunkIndexType::SingleChunk if *flags & 0x02 != 0 => {
                        if let Some(scf) = single_chunk_filter {
                            let ss = ctx.sizeof_size as usize;
                            buf.extend_from_slice(&scf.nbytes.to_le_bytes()[..ss]);
                            buf.extend_from_slice(&scf.filter_mask.to_le_bytes());
                        }
                    }
                    // Implicit: no extra parameters.
                    _ => {}
                }

                // Index address
                buf.extend_from_slice(&index_address.to_le_bytes()[..sa]);

                buf
            }
            Self::Virtual {
                version,
                heap_address,
                heap_index,
            } => {
                let sa = ctx.sizeof_addr as usize;
                debug_assert!(matches!(*version, VERSION_4 | VERSION_5));
                let mut buf = Vec::with_capacity(2 + sa + 4);
                buf.push(*version);
                buf.push(CLASS_VIRTUAL);
                buf.extend_from_slice(&heap_address.to_le_bytes()[..sa]);
                buf.extend_from_slice(&heap_index.to_le_bytes());
                buf
            }
        }
    }

    // ------------------------------------------------------------------ decode

    /// Decode a message on its own, which a version-1 or -2 contiguous one
    /// cannot be: it takes its size from its dataset's dataspace and datatype.
    pub fn decode(buf: &[u8], ctx: &FormatContext) -> FormatResult<(Self, usize)> {
        Self::decode_with(buf, ctx, |version| {
            Err(FormatError::UnsupportedFeature(format!(
                "a version-{version} contiguous layout message apart from its dataset: it \
                 records no size, which comes from the dataspace and datatype"
            )))
        })
    }

    /// Decode the layout message of a dataset with this dataspace and
    /// datatype, from which a version-1 or -2 contiguous message takes its
    /// size (`H5D__contig_init`).
    pub(crate) fn decode_in_dataset(
        buf: &[u8],
        ctx: &FormatContext,
        dataspace: &crate::format::messages::dataspace::DataspaceMessage,
        datatype: &crate::format::messages::datatype::DatatypeMessage,
    ) -> FormatResult<(Self, usize)> {
        Self::decode_with(buf, ctx, |_| storage_size(dataspace, datatype, ctx))
    }

    fn decode_with(
        buf: &[u8],
        ctx: &FormatContext,
        legacy_contiguous_size: impl FnOnce(u8) -> FormatResult<u64>,
    ) -> FormatResult<(Self, usize)> {
        if buf.len() < 2 {
            return Err(FormatError::BufferTooShort {
                needed: 2,
                available: buf.len(),
            });
        }

        let version = buf[0];
        let class = buf[1];

        // libhdf5 validates the version once and then reads the body by
        // storage class (`H5O__layout_decode`); only the chunked body differs
        // between version 3 and versions 4/5. Enumerating (version, class)
        // pairs instead made every version this decoder had not been taught
        // about look like a bad version — which is how a perfectly ordinary
        // contiguous dataset in a v1.10 file (layout version 4) came back as
        // `InvalidVersion` and vanished from the catalog.
        match version {
            VERSION_1 | VERSION_2 => return Self::decode_legacy(buf, ctx, legacy_contiguous_size),
            VERSION_3 | VERSION_4 | VERSION_5 => {}
            v => return Err(FormatError::InvalidVersion(v)),
        }

        match class {
            CLASS_CONTIGUOUS => {
                let sa = ctx.sizeof_addr as usize;
                let ss = ctx.sizeof_size as usize;
                let mut pos = 2;
                let needed = pos + sa + ss;
                if buf.len() < needed {
                    return Err(FormatError::BufferTooShort {
                        needed,
                        available: buf.len(),
                    });
                }
                let address = read_addr(&buf[pos..], sa);
                pos += sa;
                let size = read_size(&buf[pos..], ss);
                pos += ss;
                Ok((
                    Self::Contiguous {
                        version,
                        address,
                        size,
                    },
                    pos,
                ))
            }
            CLASS_COMPACT => {
                let mut pos = 2;
                if buf.len() < pos + 2 {
                    return Err(FormatError::BufferTooShort {
                        needed: pos + 2,
                        available: buf.len(),
                    });
                }
                let compact_size = u16::from_le_bytes([buf[pos], buf[pos + 1]]) as usize;
                pos += 2;
                if buf.len() < pos + compact_size {
                    return Err(FormatError::BufferTooShort {
                        needed: pos + compact_size,
                        available: buf.len(),
                    });
                }
                let data = buf[pos..pos + compact_size].to_vec();
                pos += compact_size;
                Ok((Self::Compact { version, data }, pos))
            }
            CLASS_CHUNKED if version == VERSION_3 => {
                // version(1) + class(1) + ndims(1) + b_tree_addr(sa)
                // + ndims * 4-byte dimension sizes.
                let sa = ctx.sizeof_addr as usize;
                let mut pos = 2;
                if buf.len() < pos + 1 {
                    return Err(FormatError::BufferTooShort {
                        needed: pos + 1,
                        available: buf.len(),
                    });
                }
                let ndims = buf[pos] as usize;
                pos += 1;

                // libhdf5 (H5Olayout.c) requires 2 <= ndims for chunked
                // storage: the chunk rank plus the trailing element-size
                // dimension. A zero or one is malformed.
                if ndims > MAX_RANK + 1 {
                    return Err(FormatError::InvalidData(format!(
                        "chunked v3 layout dimensionality {ndims} exceeds {}",
                        MAX_RANK + 1
                    )));
                }
                if ndims < 2 {
                    return Err(FormatError::InvalidData(format!(
                        "chunked v3 layout dimensionality {ndims} is too small"
                    )));
                }

                if buf.len() < pos + sa {
                    return Err(FormatError::BufferTooShort {
                        needed: pos + sa,
                        available: buf.len(),
                    });
                }
                let b_tree_address = read_addr(&buf[pos..], sa);
                pos += sa;

                let chunk_dims = chunk_dims_u32(buf, &mut pos, ndims)?;
                Ok((
                    Self::ChunkedV3 {
                        chunk_dims,
                        b_tree_address,
                    },
                    pos,
                ))
            }
            CLASS_CHUNKED => {
                let sa = ctx.sizeof_addr as usize;
                let mut pos = 2;

                // flags(1) + ndims(1) + enc_bytes_per_dim(1)
                if buf.len() < pos + 3 {
                    return Err(FormatError::BufferTooShort {
                        needed: pos + 3,
                        available: buf.len(),
                    });
                }
                let flags = buf[pos];
                pos += 1;
                if flags & !CHUNK_ALL_FLAGS != 0 {
                    return Err(FormatError::InvalidData(format!(
                        "chunked layout flags {flags:#04x} carry a bit outside \
                         {CHUNK_ALL_FLAGS:#04x}"
                    )));
                }
                let ndims = buf[pos] as usize;
                pos += 1;
                let enc_bytes = buf[pos] as usize;
                pos += 1;

                // libhdf5 (H5Olayout.c) requires 1 <= enc_bytes <= 8;
                // 0 produces all-zero dims, > 8 panics read_size.
                if !(1..=8).contains(&enc_bytes) {
                    return Err(FormatError::InvalidData(format!(
                        "chunked layout encoded dimension size {enc_bytes} is out of range"
                    )));
                }
                // Chunked storage carries the chunk rank plus the trailing
                // element-size dimension, so ndims is at least 2.
                if ndims > MAX_RANK + 1 {
                    return Err(FormatError::InvalidData(format!(
                        "chunked v4 layout dimensionality {ndims} exceeds {}",
                        MAX_RANK + 1
                    )));
                }
                if ndims < 2 {
                    return Err(FormatError::InvalidData(format!(
                        "chunked v4 layout dimensionality {ndims} is too small"
                    )));
                }

                // dim sizes
                let dim_data_len = ndims * enc_bytes;
                if buf.len() < pos + dim_data_len {
                    return Err(FormatError::BufferTooShort {
                        needed: pos + dim_data_len,
                        available: buf.len(),
                    });
                }
                let mut chunk_dims = Vec::with_capacity(ndims);
                for _ in 0..ndims {
                    let d = read_size(&buf[pos..], enc_bytes);
                    if d == 0 {
                        return Err(FormatError::InvalidData(
                            "chunked v4 layout has a zero chunk dimension".into(),
                        ));
                    }
                    chunk_dims.push(d);
                    pos += enc_bytes;
                }

                // index type
                if buf.len() < pos + 1 {
                    return Err(FormatError::BufferTooShort {
                        needed: pos + 1,
                        available: buf.len(),
                    });
                }
                let idx_type_raw = buf[pos];
                pos += 1;
                let index_type = ChunkIndexType::from_u8(idx_type_raw).ok_or_else(|| {
                    FormatError::UnsupportedFeature(format!("chunk index type {}", idx_type_raw))
                })?;

                // Index-type-specific parameters
                let mut earray_params = None;
                let mut farray_params = None;
                let mut bt2_params = None;
                let mut single_chunk_filter = None;

                match index_type {
                    ChunkIndexType::ExtensibleArray => {
                        if buf.len() < pos + 5 {
                            return Err(FormatError::BufferTooShort {
                                needed: pos + 5,
                                available: buf.len(),
                            });
                        }
                        let ep = EarrayParams {
                            max_nelmts_bits: buf[pos],
                            idx_blk_elmts: buf[pos + 1],
                            sup_blk_min_data_ptrs: buf[pos + 2],
                            data_blk_min_elmts: buf[pos + 3],
                            max_dblk_page_nelmts_bits: buf[pos + 4],
                        };
                        // libhdf5 rejects a zero in any of these fields.
                        if ep.max_nelmts_bits == 0
                            || ep.idx_blk_elmts == 0
                            || ep.sup_blk_min_data_ptrs == 0
                            || ep.data_blk_min_elmts == 0
                            || ep.max_dblk_page_nelmts_bits == 0
                        {
                            return Err(FormatError::InvalidData(
                                "extensible-array layout parameter is zero".into(),
                            ));
                        }
                        earray_params = Some(ep);
                        pos += 5;
                    }
                    ChunkIndexType::FixedArray => {
                        if buf.len() < pos + 1 {
                            return Err(FormatError::BufferTooShort {
                                needed: pos + 1,
                                available: buf.len(),
                            });
                        }
                        if buf[pos] == 0 {
                            return Err(FormatError::InvalidData(
                                "fixed-array layout parameter is zero".into(),
                            ));
                        }
                        farray_params = Some(FixedArrayParams {
                            max_dblk_page_nelmts_bits: buf[pos],
                        });
                        pos += 1;
                    }
                    ChunkIndexType::BTreeV2 => {
                        // node_size(4) + split_percent(1) + merge_percent(1).
                        // The v2 B-tree header carries authoritative copies;
                        // retained so a rewritten object header re-emits the
                        // creator's values, not this writer's defaults.
                        if buf.len() < pos + 6 {
                            return Err(FormatError::BufferTooShort {
                                needed: pos + 6,
                                available: buf.len(),
                            });
                        }
                        let (split_percent, merge_percent) = (buf[pos + 4], buf[pos + 5]);
                        if !(1..=100).contains(&split_percent)
                            || !(1..=100).contains(&merge_percent)
                        {
                            return Err(FormatError::InvalidData(format!(
                                "v2 B-tree layout split/merge percent {split_percent}/{merge_percent} is outside 1..=100"
                            )));
                        }
                        bt2_params = Some(Bt2Params {
                            node_size: u32::from_le_bytes([
                                buf[pos],
                                buf[pos + 1],
                                buf[pos + 2],
                                buf[pos + 3],
                            ]),
                            split_percent,
                            merge_percent,
                        });
                        pos += 6;
                    }
                    // A single-chunk index whose "single index with
                    // filter" flag (0x02) is set carries the filtered
                    // chunk size (sizeof_size bytes) and a 4-byte filter
                    // mask before the chunk address (H5Olayout.c). Retain
                    // both: the reader needs the exact on-disk size and must
                    // honor the per-chunk mask when reversing filters.
                    ChunkIndexType::SingleChunk if flags & 0x02 != 0 => {
                        let ss = ctx.sizeof_size as usize;
                        let extra = ss + 4;
                        if buf.len() < pos + extra {
                            return Err(FormatError::BufferTooShort {
                                needed: pos + extra,
                                available: buf.len(),
                            });
                        }
                        let nbytes = read_size(&buf[pos..], ss);
                        pos += ss;
                        let filter_mask = u32::from_le_bytes([
                            buf[pos],
                            buf[pos + 1],
                            buf[pos + 2],
                            buf[pos + 3],
                        ]);
                        pos += 4;
                        single_chunk_filter = Some(SingleChunkFilter {
                            nbytes,
                            filter_mask,
                        });
                    }
                    // Implicit, and single-chunk without the filter flag:
                    // no extra parameters.
                    _ => {}
                }

                // index address
                if buf.len() < pos + sa {
                    return Err(FormatError::BufferTooShort {
                        needed: pos + sa,
                        available: buf.len(),
                    });
                }
                let index_address = read_addr(&buf[pos..], sa);
                pos += sa;

                Ok((
                    Self::ChunkedV4 {
                        version: buf[0],
                        flags,
                        chunk_dims,
                        index_type,
                        earray_params,
                        farray_params,
                        bt2_params,
                        single_chunk_filter,
                        index_address,
                    },
                    pos,
                ))
            }
            CLASS_VIRTUAL => {
                // libhdf5 (H5Olayout.c) rejects a virtual layout below
                // version 4 outright ("invalid layout version with virtual
                // layout") — the class did not exist before version 4, so a
                // version-3 message can never legitimately carry it.
                if version == VERSION_3 {
                    return Err(FormatError::InvalidVersion(VERSION_3));
                }
                let sa = ctx.sizeof_addr as usize;
                let mut pos = 2;
                if buf.len() < pos + sa {
                    return Err(FormatError::BufferTooShort {
                        needed: pos + sa,
                        available: buf.len(),
                    });
                }
                let heap_address = read_addr(&buf[pos..], sa);
                pos += sa;

                if buf.len() < pos + 4 {
                    return Err(FormatError::BufferTooShort {
                        needed: pos + 4,
                        available: buf.len(),
                    });
                }
                let heap_index =
                    u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
                pos += 4;

                Ok((
                    Self::Virtual {
                        version: buf[0],
                        heap_address,
                        heap_index,
                    },
                    pos,
                ))
            }
            other => Err(FormatError::UnsupportedFeature(format!(
                "data layout class {}",
                other
            ))),
        }
    }

    /// The pre-version-3 shape (`H5O__layout_decode`, H5Olayout.c:111-215).
    /// A rewrite encodes the result at version 3, as `H5O__layout_encode`
    /// does.
    fn decode_legacy(
        buf: &[u8],
        ctx: &FormatContext,
        contiguous_size: impl FnOnce(u8) -> FormatResult<u64>,
    ) -> FormatResult<(Self, usize)> {
        let need = |n: usize| {
            if buf.len() < n {
                Err(FormatError::BufferTooShort {
                    needed: n,
                    available: buf.len(),
                })
            } else {
                Ok(())
            }
        };
        // version(1) + ndims(1) + class(1) + reserved(5)
        need(8)?;
        let version = buf[0];
        let ndims = buf[1] as usize;
        let class = buf[2];
        if ndims == 0 || ndims > MAX_RANK + 1 {
            return Err(FormatError::InvalidData(format!(
                "layout dimensionality {ndims} is out of range"
            )));
        }
        let mut pos = 8;
        let mut address = || {
            let sa = ctx.sizeof_addr as usize;
            need(pos + sa)?;
            let addr = read_addr(&buf[pos..], sa);
            pos += sa;
            Ok::<_, FormatError>(addr)
        };
        match class {
            CLASS_CHUNKED => {
                if ndims < 2 {
                    return Err(FormatError::InvalidData(format!(
                        "chunked layout dimensionality {ndims} is too small"
                    )));
                }
                let b_tree_address = address()?;
                let chunk_dims = chunk_dims_u32(buf, &mut pos, ndims)?;
                Ok((
                    Self::ChunkedV3 {
                        chunk_dims,
                        b_tree_address,
                    },
                    pos,
                ))
            }
            CLASS_CONTIGUOUS => {
                let address = address()?;
                need(pos + ndims * 4)?;
                pos += ndims * 4;
                let size = contiguous_size(version)?;
                Ok((
                    Self::Contiguous {
                        version,
                        address,
                        size,
                    },
                    pos,
                ))
            }
            CLASS_COMPACT => {
                need(pos + ndims * 4 + 4)?;
                pos += ndims * 4;
                let n = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
                    as usize;
                pos += 4;
                need(pos + n)?;
                let data = buf[pos..pos + n].to_vec();
                Ok((Self::Compact { version, data }, pos + n))
            }
            other => Err(FormatError::InvalidData(format!(
                "layout class {other} in a version-{version} layout message"
            ))),
        }
    }
}

// ========================================================================= helpers

/// The bytes the extent's elements fill on disk, refused in the words
/// `H5D__contig_check`, `H5D__compact_init` and `H5D__efl_init` share.
fn storage_size(
    dataspace: &crate::format::messages::dataspace::DataspaceMessage,
    datatype: &crate::format::messages::datatype::DatatypeMessage,
    ctx: &FormatContext,
) -> FormatResult<u64> {
    dataspace
        .element_count()
        .and_then(|n| n.checked_mul(datatype.element_size_ctx(ctx) as u64))
        .ok_or_else(|| FormatError::InvalidData("size of dataset's storage overflowed".into()))
}

/// `ndims` 4-byte chunk dimensions at `*pos`, none of them zero.
fn chunk_dims_u32(buf: &[u8], pos: &mut usize, ndims: usize) -> FormatResult<Vec<u64>> {
    let end = *pos + ndims * 4;
    let Some(bytes) = buf.get(*pos..end) else {
        return Err(FormatError::BufferTooShort {
            needed: end,
            available: buf.len(),
        });
    };
    *pos = end;
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|d| match u32::from_le_bytes(*d) {
            0 => Err(FormatError::InvalidData(
                "chunked layout has a zero chunk dimension".into(),
            )),
            d => Ok(d as u64),
        })
        .collect()
}

/// Compute the minimum number of bytes (1-8) needed to encode `v`.
fn enc_bytes_for_value(v: u64) -> u8 {
    if v == 0 {
        return 1;
    }
    let bits_needed = 64 - v.leading_zeros(); // 1..=64
    bits_needed.div_ceil(8) as u8
}

// ======================================================================= tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::messages::dataspace::DataspaceMessage;
    use crate::format::messages::datatype::DatatypeMessage;

    fn ctx8() -> FormatContext {
        FormatContext {
            sizeof_addr: 8,
            sizeof_size: 8,
        }
    }

    fn ctx4() -> FormatContext {
        FormatContext {
            sizeof_addr: 4,
            sizeof_size: 4,
        }
    }

    #[test]
    fn roundtrip_contiguous() {
        let msg = DataLayoutMessage::contiguous(VERSION_3, 0x1000, 4096);
        let encoded = msg.encode(&ctx8());
        // 2 + 8 + 8 = 18
        assert_eq!(encoded.len(), 18);
        let (decoded, consumed) = DataLayoutMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(consumed, 18);
        assert_eq!(decoded, msg);
    }

    #[test]
    fn roundtrip_contiguous_ctx4() {
        let msg = DataLayoutMessage::contiguous(VERSION_3, 0x800, 256);
        let encoded = msg.encode(&ctx4());
        // 2 + 4 + 4 = 10
        assert_eq!(encoded.len(), 10);
        let (decoded, consumed) = DataLayoutMessage::decode(&encoded, &ctx4()).unwrap();
        assert_eq!(consumed, 10);
        assert_eq!(decoded, msg);
    }

    #[test]
    fn roundtrip_contiguous_unallocated() {
        let msg = DataLayoutMessage::contiguous_unallocated(VERSION_3, 1024);
        let encoded = msg.encode(&ctx8());
        let (decoded, _) = DataLayoutMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(decoded, msg);
        match decoded {
            DataLayoutMessage::Contiguous { address, size, .. } => {
                assert_eq!(address, UNDEF_ADDR);
                assert_eq!(size, 1024);
            }
            _ => panic!("expected Contiguous"),
        }
    }

    #[test]
    fn roundtrip_contiguous_undef_ctx4() {
        let msg = DataLayoutMessage::contiguous_unallocated(VERSION_3, 512);
        let encoded = msg.encode(&ctx4());
        let (decoded, _) = DataLayoutMessage::decode(&encoded, &ctx4()).unwrap();
        match decoded {
            DataLayoutMessage::Contiguous { address, .. } => {
                assert_eq!(address, UNDEF_ADDR);
            }
            _ => panic!("expected Contiguous"),
        }
    }

    #[test]
    fn roundtrip_compact() {
        let data = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let msg = DataLayoutMessage::compact(VERSION_3, data.clone());
        let encoded = msg.encode(&ctx8());
        // 2 + 2 + 8 = 12
        assert_eq!(encoded.len(), 12);
        let (decoded, consumed) = DataLayoutMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(consumed, 12);
        assert_eq!(decoded, msg);
    }

    #[test]
    fn roundtrip_compact_empty() {
        let msg = DataLayoutMessage::compact(VERSION_3, vec![]);
        let encoded = msg.encode(&ctx8());
        assert_eq!(encoded.len(), 4); // 2 + 2 + 0
        let (decoded, consumed) = DataLayoutMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(consumed, 4);
        assert_eq!(decoded, msg);
    }

    /// A version-1 or -2 message: version, ndims, class, five reserved bytes,
    /// then `tail`.
    fn legacy(version: u8, ndims: u8, class: u8, tail: &[u8]) -> Vec<u8> {
        let mut buf = vec![version, ndims, class, 0, 0, 0, 0, 0];
        buf.extend_from_slice(tail);
        buf
    }

    fn dims_u32(dims: &[u32]) -> Vec<u8> {
        dims.iter().flat_map(|d| d.to_le_bytes()).collect()
    }

    #[test]
    fn legacy_contiguous_is_sized_from_its_dataset() {
        let (space, dtype) = (
            DataspaceMessage::simple(&[3, 5]),
            DatatypeMessage::i32_type(),
        );
        for version in [1u8, 2] {
            let mut tail = 0x800u64.to_le_bytes().to_vec();
            tail.extend(dims_u32(&[3, 5, 4]));
            let buf = legacy(version, 3, CLASS_CONTIGUOUS, &tail);
            match DataLayoutMessage::decode(&buf, &ctx8()).unwrap_err() {
                FormatError::UnsupportedFeature(s) => assert!(s.contains("no size"), "{s}"),
                other => panic!("version {version}: {other:?}"),
            }
            let (msg, used) =
                DataLayoutMessage::decode_in_dataset(&buf, &ctx8(), &space, &dtype).unwrap();
            assert_eq!(used, buf.len());
            assert_eq!(
                msg,
                DataLayoutMessage::Contiguous {
                    version,
                    address: 0x800,
                    size: 60
                }
            );
            assert_eq!(msg.encode(&ctx8())[0], VERSION_3);
        }
        let huge = DataspaceMessage::simple(&[1 << 62, 4]);
        let buf = legacy(1, 3, CLASS_CONTIGUOUS, &[0; 20]);
        assert!(matches!(
            DataLayoutMessage::decode_in_dataset(&buf, &ctx8(), &huge, &dtype),
            Err(FormatError::InvalidData(_))
        ));
    }

    #[test]
    fn legacy_chunked_and_compact_decode_alone() {
        let mut tail = 0x1234u32.to_le_bytes().to_vec();
        tail.extend(dims_u32(&[2, 4]));
        let buf = legacy(1, 2, CLASS_CHUNKED, &tail);
        assert_eq!(
            DataLayoutMessage::decode(&buf, &ctx4()).unwrap(),
            (
                DataLayoutMessage::chunked_v3_btree_v1(vec![2, 4], 0x1234),
                buf.len()
            )
        );

        let mut tail = dims_u32(&[2, 4]);
        tail.extend(3u32.to_le_bytes());
        tail.extend([7, 8, 9]);
        let buf = legacy(2, 2, CLASS_COMPACT, &tail);
        assert_eq!(
            DataLayoutMessage::decode(&buf, &ctx8()).unwrap(),
            (
                DataLayoutMessage::Compact {
                    version: 2,
                    data: vec![7, 8, 9]
                },
                buf.len()
            )
        );
    }

    #[test]
    fn legacy_messages_refuse_what_h5o_layout_decode_refuses() {
        let tail = [0u8; 32];
        for (buf, what) in [
            (legacy(1, 0, CLASS_COMPACT, &tail), "zero ndims"),
            (
                legacy(1, MAX_RANK as u8 + 2, CLASS_COMPACT, &tail),
                "ndims too large",
            ),
            (legacy(1, 1, CLASS_CHUNKED, &tail), "chunked rank 1"),
            (legacy(2, 2, CLASS_VIRTUAL, &tail), "virtual"),
            (legacy(1, 2, CLASS_CHUNKED, &[0; 16]), "zero chunk dim"),
        ] {
            assert!(
                matches!(
                    DataLayoutMessage::decode(&buf, &ctx8()),
                    Err(FormatError::InvalidData(_))
                ),
                "{what}"
            );
        }
        assert!(matches!(
            DataLayoutMessage::decode(&legacy(1, 2, CLASS_COMPACT, &[0; 4]), &ctx8()),
            Err(FormatError::BufferTooShort { .. })
        ));
    }

    #[test]
    fn decode_bad_version() {
        for version in [0u8, 6, 255] {
            let mut buf = vec![version, 1];
            buf.extend_from_slice(&[0u8; 16]);
            let err = DataLayoutMessage::decode(&buf, &ctx8()).unwrap_err();
            match err {
                FormatError::InvalidVersion(v) if v == version => {}
                other => panic!("unexpected error for version {version}: {other:?}"),
            }
        }
    }

    /// The bug this guards: h5py writing under `libver=("v110","v110")` emits
    /// a *version 4* contiguous layout message whose body is byte-identical to
    /// the version-3 one. Rejecting it dropped the dataset from the catalog
    /// entirely, while a chunked dataset in the same file listed fine.
    #[test]
    fn decode_contiguous_and_compact_at_every_modern_version() {
        for version in [3u8, 4, 5] {
            let mut contig = vec![version, CLASS_CONTIGUOUS];
            contig.extend_from_slice(&0x800u64.to_le_bytes());
            contig.extend_from_slice(&64u64.to_le_bytes());
            let (decoded, consumed) = DataLayoutMessage::decode(&contig, &ctx8()).unwrap();
            assert_eq!(consumed, contig.len());
            assert_eq!(
                decoded,
                DataLayoutMessage::Contiguous {
                    version,
                    address: 0x800,
                    size: 64
                }
            );
            assert_eq!(decoded.encode(&ctx8()), contig);

            let payload = [1u8, 2, 3, 4];
            let mut compact = vec![version, CLASS_COMPACT];
            compact.extend_from_slice(&(payload.len() as u16).to_le_bytes());
            compact.extend_from_slice(&payload);
            let (decoded, consumed) = DataLayoutMessage::decode(&compact, &ctx8()).unwrap();
            assert_eq!(consumed, compact.len());
            assert_eq!(
                decoded,
                DataLayoutMessage::Compact {
                    version,
                    data: payload.to_vec()
                }
            );
            assert_eq!(decoded.encode(&ctx8()), compact);
        }
    }

    #[test]
    fn decode_unsupported_class() {
        let buf = [3u8, 4]; // class 4 = unknown (0-3 are all defined)
        let err = DataLayoutMessage::decode(&buf, &ctx8()).unwrap_err();
        match err {
            FormatError::UnsupportedFeature(_) => {}
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn decode_buffer_too_short() {
        let buf = [3u8];
        let err = DataLayoutMessage::decode(&buf, &ctx8()).unwrap_err();
        match err {
            FormatError::BufferTooShort { .. } => {}
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn decode_contiguous_truncated() {
        // version=3, class=1, but not enough bytes for address+size
        let buf = [3u8, 1, 0, 0];
        let err = DataLayoutMessage::decode(&buf, &ctx8()).unwrap_err();
        match err {
            FormatError::BufferTooShort { .. } => {}
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn version_and_class_bytes() {
        let encoded = DataLayoutMessage::contiguous(VERSION_3, 0, 0).encode(&ctx8());
        assert_eq!(encoded[0], 3);
        assert_eq!(encoded[1], 1);

        let encoded = DataLayoutMessage::compact(VERSION_3, vec![]).encode(&ctx8());
        assert_eq!(encoded[0], 3);
        assert_eq!(encoded[1], 0);
    }

    #[test]
    fn roundtrip_chunked_v4_earray() {
        let params = EarrayParams::default_params();
        let msg = DataLayoutMessage::chunked_v4_earray(4, vec![1, 256, 256], params, 0x2000);
        let encoded = msg.encode(&ctx8());
        assert_eq!(encoded[0], 4); // version 4
        assert_eq!(encoded[1], 2); // class chunked
        let (decoded, consumed) = DataLayoutMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, msg);
    }

    #[test]
    fn roundtrip_chunked_v4_earray_ctx4() {
        let params = EarrayParams::default_params();
        let msg = DataLayoutMessage::chunked_v4_earray(4, vec![1, 128], params, 0x1000);
        let encoded = msg.encode(&ctx4());
        let (decoded, consumed) = DataLayoutMessage::decode(&encoded, &ctx4()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, msg);
    }

    /// A version-5 layout differs from v4 only in the version byte; the body
    /// encodes identically and the version must survive the round trip (a
    /// reopen that dropped it would silently downgrade the file to v4 while
    /// its filtered index keeps 8-byte size fields).
    #[test]
    fn roundtrip_chunked_v5_earray() {
        let params = EarrayParams::default_params();
        let v5 = DataLayoutMessage::chunked_v4_earray(5, vec![1, 256, 256], params.clone(), 0x2000);
        let encoded = v5.encode(&ctx8());
        assert_eq!(encoded[0], 5); // version 5
        assert_eq!(encoded[1], 2); // class chunked
        let (decoded, consumed) = DataLayoutMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, v5);

        // Same message at v4: only byte 0 differs.
        let v4 = DataLayoutMessage::chunked_v4_earray(4, vec![1, 256, 256], params, 0x2000);
        let encoded_v4 = v4.encode(&ctx8());
        assert_eq!(encoded[1..], encoded_v4[1..]);
    }

    #[test]
    fn roundtrip_chunked_v4_single() {
        let msg = DataLayoutMessage::chunked_v4_single(VERSION_4, vec![100, 200], 0x3000);
        let encoded = msg.encode(&ctx8());
        let (decoded, consumed) = DataLayoutMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, msg);
    }

    /// The BTreeV2 parameters (node size, split/merge) round-trip through
    /// the message instead of being skipped on decode and re-stamped with
    /// defaults on encode — a rewritten object header must agree with the
    /// BTHD it points at.
    #[test]
    fn roundtrip_chunked_v4_btree_v2_params() {
        for ctx in [ctx8(), ctx4()] {
            let msg = DataLayoutMessage::chunked_v4_btree_v2(
                4,
                vec![2, 2, 8],
                Bt2Params {
                    node_size: 512,
                    split_percent: 90,
                    merge_percent: 30,
                },
                0x2000,
            );
            let encoded = msg.encode(&ctx);
            let (decoded, consumed) = DataLayoutMessage::decode(&encoded, &ctx).unwrap();
            assert_eq!(consumed, encoded.len());
            assert_eq!(decoded, msg);
        }
    }

    /// A filtered single-chunk layout (flag `0x02`) carries the chunk's
    /// on-disk size and per-chunk filter mask inline. Decode must retain both
    /// (not discard them), and encode↔decode must round-trip — including the
    /// nonzero mask the reader needs to skip a filter.
    #[test]
    fn roundtrip_chunked_v4_single_filtered() {
        for ctx in [ctx8(), ctx4()] {
            let msg = DataLayoutMessage::ChunkedV4 {
                version: 4,
                flags: 0x02,
                chunk_dims: vec![100, 200, 4],
                index_type: ChunkIndexType::SingleChunk,
                earray_params: None,
                farray_params: None,
                bt2_params: None,
                single_chunk_filter: Some(SingleChunkFilter {
                    nbytes: 12345,
                    filter_mask: 0b101,
                }),
                index_address: 0x3000,
            };
            let encoded = msg.encode(&ctx);
            let (decoded, consumed) = DataLayoutMessage::decode(&encoded, &ctx).unwrap();
            assert_eq!(consumed, encoded.len());
            assert_eq!(decoded, msg);
            // The decoded layout exposes the retained size and mask.
            match decoded {
                DataLayoutMessage::ChunkedV4 {
                    single_chunk_filter: Some(scf),
                    ..
                } => {
                    assert_eq!(scf.nbytes, 12345);
                    assert_eq!(scf.filter_mask, 0b101);
                }
                other => panic!("expected filtered single-chunk layout, got {other:?}"),
            }
        }
    }

    #[test]
    fn chunked_v4_enc_bytes() {
        // chunk dims [1, 256, 256]: max=256, needs 2 bytes
        let params = EarrayParams::default_params();
        let msg = DataLayoutMessage::chunked_v4_earray(4, vec![1, 256, 256], params, 0x2000);
        let encoded = msg.encode(&ctx8());
        // version(1) + class(1) + flags(1) + ndims(1) + enc_bytes(1)
        // + 3*2 dim bytes + index_type(1) + 5 earray params + 8 addr = 25
        assert_eq!(encoded.len(), 25);
        assert_eq!(encoded[4], 2); // enc_bytes_per_dim = 2
    }

    #[test]
    fn roundtrip_chunked_v3_btree_v1() {
        // 1-D dataset, chunk=(8), element_size=4 -> chunk_dims=[8, 4].
        let msg = DataLayoutMessage::chunked_v3_btree_v1(vec![8, 4], 0x1234);
        let encoded = msg.encode(&ctx8());
        // version(1) + class(1) + ndims(1) + addr(8) + 2*4 dims = 19
        assert_eq!(encoded.len(), 19);
        assert_eq!(encoded[0], 3);
        assert_eq!(encoded[1], 2);
        assert_eq!(encoded[2], 2); // ndims
        let (decoded, consumed) = DataLayoutMessage::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, msg);
    }

    #[test]
    fn roundtrip_chunked_v3_btree_v1_2d_ctx4() {
        // 2-D dataset, chunk=(2,3), element_size=8 -> chunk_dims=[2, 3, 8].
        let msg = DataLayoutMessage::chunked_v3_btree_v1(vec![2, 3, 8], 0x800);
        let encoded = msg.encode(&ctx4());
        // version(1) + class(1) + ndims(1) + addr(4) + 3*4 dims = 19
        assert_eq!(encoded.len(), 19);
        let (decoded, consumed) = DataLayoutMessage::decode(&encoded, &ctx4()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, msg);
    }

    #[test]
    fn chunked_v3_undef_btree_addr() {
        let msg = DataLayoutMessage::chunked_v3_btree_v1(vec![16, 4], UNDEF_ADDR);
        let encoded = msg.encode(&ctx8());
        let (decoded, _) = DataLayoutMessage::decode(&encoded, &ctx8()).unwrap();
        match decoded {
            DataLayoutMessage::ChunkedV3 { b_tree_address, .. } => {
                assert_eq!(b_tree_address, UNDEF_ADDR);
            }
            _ => panic!("expected ChunkedV3"),
        }
    }

    #[test]
    fn chunked_v3_rejects_ndims_too_small() {
        // ndims = 1 is malformed for chunked storage.
        let buf = [3u8, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let err = DataLayoutMessage::decode(&buf, &ctx8()).unwrap_err();
        assert!(matches!(err, FormatError::InvalidData(_)));
    }

    #[test]
    fn chunked_layouts_refuse_a_rank_above_32() {
        for (ndims, ok) in [(33usize, true), (34, false)] {
            let dims = vec![2u64; ndims];
            for msg in [
                DataLayoutMessage::chunked_v3_btree_v1(dims.clone(), 0x800),
                DataLayoutMessage::chunked_v4_implicit(4, dims.clone(), 0x800),
            ] {
                let buf = msg.encode(&ctx8());
                assert_eq!(
                    DataLayoutMessage::decode(&buf, &ctx8()).is_ok(),
                    ok,
                    "{ndims} dims, layout version {}",
                    buf[0]
                );
            }
        }
    }

    #[test]
    fn chunked_v3_rejects_zero_dim() {
        // ndims=2, addr=0, dims=[0, 4] -> zero chunk dimension.
        let mut buf = vec![3u8, 2, 2];
        buf.extend_from_slice(&0u64.to_le_bytes()); // addr
        buf.extend_from_slice(&0u32.to_le_bytes()); // dim 0 == 0
        buf.extend_from_slice(&4u32.to_le_bytes()); // dim 1
        let err = DataLayoutMessage::decode(&buf, &ctx8()).unwrap_err();
        assert!(matches!(err, FormatError::InvalidData(_)));
    }

    #[test]
    fn chunked_v3_truncated() {
        // version=3, class=2, ndims=2, but no room for addr/dims.
        let buf = [3u8, 2, 2];
        let err = DataLayoutMessage::decode(&buf, &ctx8()).unwrap_err();
        assert!(matches!(err, FormatError::BufferTooShort { .. }));
    }

    #[test]
    fn roundtrip_virtual_layout() {
        for ctx in [ctx8(), ctx4()] {
            for version in [4u8, 5u8] {
                let msg = DataLayoutMessage::virtual_layout(version, 0x5000, 3);
                let encoded = msg.encode(&ctx);
                assert_eq!(encoded[0], version);
                assert_eq!(encoded[1], CLASS_VIRTUAL);
                let (decoded, consumed) = DataLayoutMessage::decode(&encoded, &ctx).unwrap();
                assert_eq!(consumed, encoded.len());
                assert_eq!(decoded, msg);
            }
        }
    }

    #[test]
    fn virtual_layout_undefined_heap_address() {
        // A virtual dataset created but never given any mappings: no heap
        // object exists yet, so the address is UNDEF and the index is 0.
        let msg = DataLayoutMessage::virtual_layout(4, UNDEF_ADDR, 0);
        let encoded = msg.encode(&ctx8());
        let (decoded, _) = DataLayoutMessage::decode(&encoded, &ctx8()).unwrap();
        match decoded {
            DataLayoutMessage::Virtual {
                heap_address,
                heap_index,
                ..
            } => {
                assert_eq!(heap_address, UNDEF_ADDR);
                assert_eq!(heap_index, 0);
            }
            other => panic!("expected Virtual, got {other:?}"),
        }
    }

    /// libhdf5 rejects a virtual layout below version 4 outright — the
    /// class did not exist before version 4 (H5Olayout.c: "invalid layout
    /// version with virtual layout").
    #[test]
    fn virtual_layout_rejects_version_3() {
        let buf = [VERSION_3, CLASS_VIRTUAL];
        let err = DataLayoutMessage::decode(&buf, &ctx8()).unwrap_err();
        assert!(matches!(err, FormatError::InvalidVersion(VERSION_3)));
    }

    #[test]
    fn chunked_v4_large_dims() {
        // Large dims requiring 4 bytes each
        let params = EarrayParams::default_params();
        let msg = DataLayoutMessage::chunked_v4_earray(4, vec![1, 65536], params, 0x4000);
        let encoded = msg.encode(&ctx8());
        assert_eq!(encoded[4], 3); // enc_bytes_per_dim = 3 (65536 = 0x10000, needs 3 bytes)
    }

    /// `check_against_dataset` at each boundary of "chunk dimensionality is the
    /// dataspace rank plus one": exactly one more passes, one fewer and one
    /// more than that fail, and a layout without chunks never fails.
    #[test]
    fn check_against_dataset_chunk_rank_boundaries() {
        use crate::format::messages::dataspace::DataspaceMessage;
        use crate::format::messages::datatype::DatatypeMessage;
        let ctx = FormatContext::default_v3();
        let i32_t = DatatypeMessage::i32_type();
        let rank2 = DataspaceMessage::simple(&[3, 4]);
        // chunk_dims = [2, 2, elem] over a rank-2 dataspace: rank + 1.
        let v3 = DataLayoutMessage::chunked_v3_btree_v1(vec![2, 2, 4], 0x1000);
        assert!(v3.check_against_dataset(&rank2, &i32_t, &ctx).is_ok());
        let v4 = DataLayoutMessage::chunked_v4_single(VERSION_4, vec![2, 2, 4], 0x1000);
        assert!(v4.check_against_dataset(&rank2, &i32_t, &ctx).is_ok());

        // One too few: the fixture's patched byte, [2, 2, 4] read as rank-2
        // chunks of 4-byte elements over a rank-3 dataspace.
        let rank3 = DataspaceMessage::simple(&[3, 4, 5]);
        let err = v3.check_against_dataset(&rank3, &i32_t, &ctx).unwrap_err();
        assert!(
            matches!(err, FormatError::InvalidData(ref s) if s.contains("must be 4")),
            "{err}"
        );
        assert!(v4.check_against_dataset(&rank3, &i32_t, &ctx).is_err());

        // One too many, and the scalar extent a chunked layout never fits.
        let rank1 = DataspaceMessage::simple(&[8]);
        assert!(v3.check_against_dataset(&rank1, &i32_t, &ctx).is_err());
        assert!(v3
            .check_against_dataset(&DataspaceMessage::scalar(), &i32_t, &ctx)
            .is_err());

        // No chunks, no rank to disagree.
        let contiguous = DataLayoutMessage::contiguous_unallocated(VERSION_3, 96);
        assert!(contiguous
            .check_against_dataset(&rank3, &i32_t, &ctx)
            .is_ok());
        assert!(contiguous
            .check_against_dataset(&DataspaceMessage::scalar(), &i32_t, &ctx)
            .is_ok());
    }

    #[test]
    fn check_against_dataset_chunk_size_boundaries() {
        use crate::format::messages::dataspace::DataspaceMessage;
        use crate::format::messages::datatype::DatatypeMessage;
        let ctx = FormatContext::default_v3();
        let u8_t = DatatypeMessage::u8_type();
        let i32_t = DatatypeMessage::i32_type();
        let rank1 = DataspaceMessage::simple(&[8]);
        let check =
            |l: DataLayoutMessage, dt: &DatatypeMessage| l.check_against_dataset(&rank1, dt, &ctx);

        assert!(check(
            DataLayoutMessage::chunked_v3_btree_v1(vec![2, 4], 0),
            &i32_t
        )
        .is_ok());
        for elem in [2, 8] {
            let l = DataLayoutMessage::chunked_v3_btree_v1(vec![2, elem], 0);
            assert!(check(l, &i32_t).is_err());
        }

        let at_4g = vec![u32::MAX as u64, 1];
        let past_4g = vec![1 << 32, 1];
        assert!(check(DataLayoutMessage::chunked_v3_btree_v1(at_4g, 0), &u8_t).is_ok());
        let v3_past = DataLayoutMessage::chunked_v3_btree_v1(past_4g.clone(), 0);
        assert!(check(v3_past, &u8_t).is_err());
        let v4_past = DataLayoutMessage::chunked_v4_single(VERSION_4, past_4g, 0);
        assert!(check(v4_past, &u8_t).is_ok());

        let at_u64 = DataLayoutMessage::chunked_v4_single(VERSION_4, vec![u64::MAX, 1], 0);
        assert!(check(at_u64, &u8_t).is_ok());
        let past_u64 =
            DataLayoutMessage::chunked_v4_single(VERSION_4, vec![u64::MAX / 2 + 1, 4], 0);
        assert!(check(past_u64, &i32_t).is_err());
    }

    /// One case per boundary of the compact size rule: exact passes; one
    /// element short or long fails; a scalar holds one element, a null
    /// dataspace none; the vlen size is the stored reference, not the
    /// default; an extent whose product overflows is refused, not wrapped.
    #[test]
    fn check_against_dataset_compact_size_boundaries() {
        use crate::format::messages::dataspace::DataspaceMessage;
        use crate::format::messages::datatype::DatatypeMessage;
        let ctx = FormatContext::default_v3();
        let i32_t = DatatypeMessage::i32_type();
        let d = DataspaceMessage::simple(&[3, 4]);
        let ok = DataLayoutMessage::compact(VERSION_3, vec![0u8; 48]);
        assert!(ok.check_against_dataset(&d, &i32_t, &ctx).is_ok());
        let short = DataLayoutMessage::compact(VERSION_3, vec![0u8; 44]);
        let err = short.check_against_dataset(&d, &i32_t, &ctx).unwrap_err();
        assert!(
            matches!(err, FormatError::InvalidData(ref s) if s.contains("44 bytes") && s.contains("need 48")),
            "{err}"
        );
        let long = DataLayoutMessage::compact(VERSION_3, vec![0u8; 52]);
        assert!(long.check_against_dataset(&d, &i32_t, &ctx).is_err());

        let one = DataLayoutMessage::compact(VERSION_3, vec![0u8; 4]);
        assert!(one
            .check_against_dataset(&DataspaceMessage::scalar(), &i32_t, &ctx)
            .is_ok());
        assert!(one
            .check_against_dataset(&DataspaceMessage::null(), &i32_t, &ctx)
            .is_err());
        let none = DataLayoutMessage::compact(VERSION_3, vec![]);
        assert!(none
            .check_against_dataset(&DataspaceMessage::null(), &i32_t, &ctx)
            .is_ok());
        assert!(none
            .check_against_dataset(&DataspaceMessage::simple(&[0, 5]), &i32_t, &ctx)
            .is_ok());

        // A vlen element is stored as a reference of sizeof_addr + 8 bytes.
        let vlen = DatatypeMessage::vlen_string_ascii();
        let small_ctx = FormatContext {
            sizeof_addr: 4,
            sizeof_size: 4,
        };
        let refs = DataLayoutMessage::compact(VERSION_3, vec![0u8; 2 * 12]);
        assert!(refs
            .check_against_dataset(&DataspaceMessage::simple(&[2]), &vlen, &small_ctx)
            .is_ok());
        assert!(refs
            .check_against_dataset(&DataspaceMessage::simple(&[2]), &vlen, &ctx)
            .is_err());

        let huge = DataspaceMessage::simple(&[u64::MAX, 2]);
        assert!(ok.check_against_dataset(&huge, &i32_t, &ctx).is_err());
        let huge_bytes = DataspaceMessage::simple(&[u64::MAX / 2]);
        assert!(ok.check_against_dataset(&huge_bytes, &i32_t, &ctx).is_err());
    }

    #[test]
    fn contiguous_storage_ends_at_the_end_of_allocation() {
        use crate::format::messages::dataspace::DataspaceMessage;
        use crate::format::messages::datatype::DatatypeMessage;
        let ctx = FormatContext::default_v3();
        let i32_t = DatatypeMessage::i32_type();
        let d = DataspaceMessage::simple(&[100]);
        let at = DataLayoutMessage::contiguous(VERSION_3, 0x800, 400);
        let check = |l: &DataLayoutMessage, d: &DataspaceMessage, eoa| {
            l.check_at_open(d, &i32_t, &ctx, None, eoa)
        };
        let refused = |r: FormatResult<()>| matches!(r, Err(FormatError::InvalidData(ref s)) if s == "invalid dataset size, likely file corruption");
        assert!(check(&at, &d, 0x800 + 400).is_ok());
        assert!(refused(check(&at, &d, 0x800 + 399)));
        assert!(refused(check(
            &at,
            &DataspaceMessage::simple(&[0]),
            u64::MAX
        )));
        let wraps = DataLayoutMessage::contiguous(VERSION_3, u64::MAX - 0xff, 400);
        assert!(refused(check(&wraps, &d, u64::MAX)));
        let unallocated = DataLayoutMessage::contiguous_unallocated(VERSION_3, 400);
        assert!(check(&unallocated, &d, 0).is_ok());
        assert!(check(
            &DataLayoutMessage::compact(VERSION_3, vec![0u8; 400]),
            &d,
            0
        )
        .is_ok());

        let huge = DataspaceMessage::simple(&[u64::MAX / 2]);
        let err = unallocated
            .check_against_dataset(&huge, &i32_t, &ctx)
            .unwrap_err();
        assert!(
            matches!(err, FormatError::InvalidData(ref s) if s == "size of dataset's storage overflowed"),
            "{err}"
        );
    }

    #[test]
    fn external_storage_holds_the_extent() {
        use crate::format::messages::dataspace::DataspaceMessage;
        use crate::format::messages::datatype::DatatypeMessage;
        use crate::format::messages::external_file_list::ExternalFileSlot;
        let ctx = FormatContext::default_v3();
        let i32_t = DatatypeMessage::i32_type();
        let d = DataspaceMessage::simple(&[100]);
        let list = |size| ExternalFileListMessage {
            heap_addr: 0,
            slots: vec![ExternalFileSlot {
                name_offset: 8,
                offset: 0,
                size,
            }],
        };
        let check =
            |l: &DataLayoutMessage, size| l.check_at_open(&d, &i32_t, &ctx, Some(&list(size)), 0);
        let unallocated = DataLayoutMessage::contiguous_unallocated(VERSION_3, 400);
        assert!(check(&unallocated, 400).is_ok());
        assert!(check(&unallocated, UNLIMITED).is_ok());
        for layout in [
            unallocated,
            DataLayoutMessage::compact(VERSION_3, vec![0u8; 400]),
        ] {
            assert!(matches!(
                check(&layout, 399),
                Err(FormatError::InvalidData(ref s)) if s == "dataspace size exceeds external storage size"
            ));
        }
    }

    /// An external file list replaces the layout's own `init`, so a compact
    /// size or chunk element size the layout's storage could not hold
    /// passes; the chunk rank is checked as the message decodes and still
    /// fails.
    #[test]
    fn external_storage_replaces_the_layout_init() {
        use crate::format::messages::dataspace::DataspaceMessage;
        use crate::format::messages::datatype::DatatypeMessage;
        use crate::format::messages::external_file_list::ExternalFileSlot;
        let ctx = FormatContext::default_v3();
        let i32_t = DatatypeMessage::i32_type();
        let d = DataspaceMessage::simple(&[100]);
        let efl = ExternalFileListMessage {
            heap_addr: 0,
            slots: vec![ExternalFileSlot {
                name_offset: 8,
                offset: 0,
                size: 400,
            }],
        };
        let short = DataLayoutMessage::compact(VERSION_3, vec![0u8; 4]);
        let wrong_elem = DataLayoutMessage::chunked_v3_btree_v1(vec![10, 8], UNDEF_ADDR);
        let wrong_rank = DataLayoutMessage::chunked_v3_btree_v1(vec![10, 1, 4], UNDEF_ADDR);
        for l in [&short, &wrong_elem, &wrong_rank] {
            assert!(l.check_at_open(&d, &i32_t, &ctx, None, 0).is_err());
        }
        assert!(short.check_at_open(&d, &i32_t, &ctx, Some(&efl), 0).is_ok());
        assert!(wrong_elem
            .check_at_open(&d, &i32_t, &ctx, Some(&efl), 0)
            .is_ok());
        let err = wrong_rank
            .check_at_open(&d, &i32_t, &ctx, Some(&efl), 0)
            .unwrap_err();
        assert!(
            matches!(err, FormatError::InvalidData(ref s) if s.contains("chunk dimensionality 3")),
            "{err}"
        );
    }
}
