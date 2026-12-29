//! Extensible Array (EA) chunk index structures for HDF5.
//!
//! Implements the on-disk format for the extensible array used to index
//! chunked datasets with one unlimited dimension (the typical SWMR use case).
//!
//! Structures:
//!   - Header (EAHD): metadata and statistics about the extensible array
//!   - Index Block (EAIB): holds direct chunk addresses and pointers to data/super blocks
//!   - Data Block (EADB): holds additional chunk addresses when the index block is full

pub(crate) use crate::format::bytes::read_le_addr as read_addr;
use crate::format::bytes::{read_le_uint as read_size, to_usize};
use crate::format::checksum::checksum_metadata;
use crate::format::{FormatContext, FormatError, FormatResult, UNDEF_ADDR};

/// Signature for the extensible array header.
pub const EAHD_SIGNATURE: [u8; 4] = *b"EAHD";
/// Signature for the extensible array index block.
pub const EAIB_SIGNATURE: [u8; 4] = *b"EAIB";
/// Signature for the extensible array data block.
pub const EADB_SIGNATURE: [u8; 4] = *b"EADB";
/// Signature for the extensible array super block.
pub const EASB_SIGNATURE: [u8; 4] = *b"EASB";

/// Extensible array version.
pub const EA_VERSION: u8 = 0;

/// Class ID for unfiltered chunks (H5EA_CLS_CHUNK).
pub const EA_CLS_CHUNK: u8 = 0;
/// Class ID for filtered chunks (H5EA_CLS_FILT_CHUNK).
pub const EA_CLS_FILT_CHUNK: u8 = 1;

/// A filtered chunk element stored in the extensible array.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilteredChunkEntry {
    /// Address of the compressed chunk data in the file.
    pub addr: u64,
    /// Size of the compressed chunk in bytes.
    pub nbytes: u64,
    /// Filter mask — bit N set means filter N was NOT applied.
    pub filter_mask: u32,
}

impl FilteredChunkEntry {
    pub fn undef() -> Self {
        Self {
            addr: UNDEF_ADDR,
            nbytes: 0,
            filter_mask: 0,
        }
    }

    pub fn is_undef(&self) -> bool {
        self.addr == UNDEF_ADDR
    }

    /// Compute raw element size on disk: sizeof_addr + chunk_size_len + 4.
    pub fn raw_size(sizeof_addr: u8, chunk_size_len: u8) -> u8 {
        sizeof_addr + chunk_size_len + 4
    }

    /// Encode a single filtered entry.
    pub fn encode(&self, sizeof_addr: usize, chunk_size_len: usize) -> Vec<u8> {
        let mut buf = Vec::with_capacity(sizeof_addr + chunk_size_len + 4);
        buf.extend_from_slice(&self.addr.to_le_bytes()[..sizeof_addr]);
        buf.extend_from_slice(&self.nbytes.to_le_bytes()[..chunk_size_len]);
        buf.extend_from_slice(&self.filter_mask.to_le_bytes());
        buf
    }

    /// Decode a single filtered entry.
    pub fn decode(buf: &[u8], sizeof_addr: usize, chunk_size_len: usize) -> Self {
        let addr = read_addr(buf, sizeof_addr);
        let nbytes = read_size(&buf[sizeof_addr..], chunk_size_len);
        let off = sizeof_addr + chunk_size_len;
        let filter_mask = u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
        Self {
            addr,
            nbytes,
            filter_mask,
        }
    }
}

/// Compute chunk_size_len: bytes needed to encode the uncompressed chunk size.
/// Formula from HDF5 C: 1 + (log2(chunk_size) + 8) / 8, capped at 8.
pub fn compute_chunk_size_len(uncompressed_chunk_bytes: u64) -> u8 {
    if uncompressed_chunk_bytes == 0 {
        return 1;
    }
    let log2 = 63 - uncompressed_chunk_bytes.leading_zeros();
    let len = 1 + (log2 + 8) / 8;
    std::cmp::min(len, 8) as u8
}

/// Extensible array header.
///
/// On-disk layout:
/// ```text
/// "EAHD"(4) + version=0(1) + class_id(1)
/// + raw_elmt_size(1) + max_nelmts_bits(1) + idx_blk_elmts(1)
/// + data_blk_min_elmts(1) + sup_blk_min_data_ptrs(1)
/// + max_dblk_page_nelmts_bits(1)
/// + 6 statistics (each sizeof_size bytes)
/// + idx_blk_addr (sizeof_addr)
/// + checksum(4)
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ExtensibleArrayHeader {
    pub class_id: u8,
    pub raw_elmt_size: u8,
    pub max_nelmts_bits: u8,
    pub idx_blk_elmts: u8,
    pub data_blk_min_elmts: u8,
    pub sup_blk_min_data_ptrs: u8,
    pub max_dblk_page_nelmts_bits: u8,
    // statistics
    pub num_sblks_created: u64,
    pub size_sblks_created: u64,
    pub num_dblks_created: u64,
    pub size_dblks_created: u64,
    pub max_idx_set: u64,
    pub num_elmts_realized: u64,
    pub idx_blk_addr: u64,
}

impl ExtensibleArrayHeader {
    /// On-disk length of a header (`H5EA_HEADER_SIZE_FILE`), which depends
    /// only on the file's address and length widths.
    pub fn disk_size(ctx: &FormatContext) -> usize {
        let ss = ctx.sizeof_size as usize;
        let sa = ctx.sizeof_addr as usize;
        4 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 6 * ss + sa + 4
    }

    /// Create a new header for unfiltered chunk indexing.
    pub fn new_for_chunks(ctx: &FormatContext) -> Self {
        Self {
            class_id: EA_CLS_CHUNK,
            raw_elmt_size: ctx.sizeof_addr,
            max_nelmts_bits: 32,
            idx_blk_elmts: 4,
            data_blk_min_elmts: 16,
            sup_blk_min_data_ptrs: 4,
            max_dblk_page_nelmts_bits: 10,
            num_sblks_created: 0,
            size_sblks_created: 0,
            num_dblks_created: 0,
            size_dblks_created: 0,
            max_idx_set: 0,
            num_elmts_realized: 0,
            idx_blk_addr: UNDEF_ADDR,
        }
    }

    /// Create a new header for filtered (compressed) chunk indexing.
    pub fn new_for_filtered_chunks(ctx: &FormatContext, chunk_size_len: u8) -> Self {
        Self {
            class_id: EA_CLS_FILT_CHUNK,
            raw_elmt_size: FilteredChunkEntry::raw_size(ctx.sizeof_addr, chunk_size_len),
            max_nelmts_bits: 32,
            idx_blk_elmts: 4,
            data_blk_min_elmts: 16,
            sup_blk_min_data_ptrs: 4,
            max_dblk_page_nelmts_bits: 10,
            num_sblks_created: 0,
            size_sblks_created: 0,
            num_dblks_created: 0,
            size_dblks_created: 0,
            max_idx_set: 0,
            num_elmts_realized: 0,
            idx_blk_addr: UNDEF_ADDR,
        }
    }

    /// Compute the encoded size (for pre-allocation).
    pub fn encoded_size(&self, ctx: &FormatContext) -> usize {
        Self::disk_size(ctx)
    }

    pub fn encode(&self, ctx: &FormatContext) -> Vec<u8> {
        let ss = ctx.sizeof_size as usize;
        let sa = ctx.sizeof_addr as usize;
        let size = self.encoded_size(ctx);
        let mut buf = Vec::with_capacity(size);

        buf.extend_from_slice(&EAHD_SIGNATURE);
        buf.push(EA_VERSION);
        buf.push(self.class_id);
        buf.push(self.raw_elmt_size);
        buf.push(self.max_nelmts_bits);
        buf.push(self.idx_blk_elmts);
        buf.push(self.data_blk_min_elmts);
        buf.push(self.sup_blk_min_data_ptrs);
        buf.push(self.max_dblk_page_nelmts_bits);

        // Statistics
        buf.extend_from_slice(&self.num_sblks_created.to_le_bytes()[..ss]);
        buf.extend_from_slice(&self.size_sblks_created.to_le_bytes()[..ss]);
        buf.extend_from_slice(&self.num_dblks_created.to_le_bytes()[..ss]);
        buf.extend_from_slice(&self.size_dblks_created.to_le_bytes()[..ss]);
        buf.extend_from_slice(&self.max_idx_set.to_le_bytes()[..ss]);
        buf.extend_from_slice(&self.num_elmts_realized.to_le_bytes()[..ss]);

        // Index block address
        buf.extend_from_slice(&self.idx_blk_addr.to_le_bytes()[..sa]);

        // Checksum
        let cksum = checksum_metadata(&buf);
        buf.extend_from_slice(&cksum.to_le_bytes());

        debug_assert_eq!(buf.len(), size);
        buf
    }

    /// The geometry of this array, which `H5EA_open` takes from the header,
    /// never from the layout message that created it.
    pub(crate) fn geometry(&self) -> FormatResult<EaGeometry> {
        EaGeometry::new(
            self.idx_blk_elmts,
            self.data_blk_min_elmts,
            self.sup_blk_min_data_ptrs,
            self.max_nelmts_bits,
            self.max_dblk_page_nelmts_bits,
        )
    }

    pub fn decode(buf: &[u8], ctx: &FormatContext) -> FormatResult<Self> {
        let ss = ctx.sizeof_size as usize;
        let sa = ctx.sizeof_addr as usize;
        let min_size = Self::disk_size(ctx);

        if buf.len() < min_size {
            return Err(FormatError::BufferTooShort {
                needed: min_size,
                available: buf.len(),
            });
        }

        if buf[0..4] != EAHD_SIGNATURE {
            return Err(FormatError::InvalidSignature);
        }

        let version = buf[4];
        if version != EA_VERSION {
            return Err(FormatError::InvalidVersion(version));
        }

        // Verify checksum
        let data_end = min_size - 4;
        let stored_cksum = u32::from_le_bytes([
            buf[data_end],
            buf[data_end + 1],
            buf[data_end + 2],
            buf[data_end + 3],
        ]);
        let computed_cksum = checksum_metadata(&buf[..data_end]);
        if stored_cksum != computed_cksum {
            return Err(FormatError::ChecksumMismatch {
                expected: stored_cksum,
                computed: computed_cksum,
            });
        }

        let mut pos = 5;
        let class_id = buf[pos];
        pos += 1;
        let raw_elmt_size = buf[pos];
        pos += 1;
        let max_nelmts_bits = buf[pos];
        pos += 1;
        let idx_blk_elmts = buf[pos];
        pos += 1;
        let data_blk_min_elmts = buf[pos];
        pos += 1;
        let sup_blk_min_data_ptrs = buf[pos];
        pos += 1;
        let max_dblk_page_nelmts_bits = buf[pos];
        pos += 1;

        let num_sblks_created = read_size(&buf[pos..], ss);
        pos += ss;
        let size_sblks_created = read_size(&buf[pos..], ss);
        pos += ss;
        let num_dblks_created = read_size(&buf[pos..], ss);
        pos += ss;
        let size_dblks_created = read_size(&buf[pos..], ss);
        pos += ss;
        let max_idx_set = read_size(&buf[pos..], ss);
        pos += ss;
        let num_elmts_realized = read_size(&buf[pos..], ss);
        pos += ss;

        let idx_blk_addr = read_addr(&buf[pos..], sa);

        Ok(Self {
            class_id,
            raw_elmt_size,
            max_nelmts_bits,
            idx_blk_elmts,
            data_blk_min_elmts,
            sup_blk_min_data_ptrs,
            max_dblk_page_nelmts_bits,
            num_sblks_created,
            size_sblks_created,
            num_dblks_created,
            size_dblks_created,
            max_idx_set,
            num_elmts_realized,
            idx_blk_addr,
        })
    }
}

/// Extensible array index block.
///
/// On-disk layout:
/// ```text
/// "EAIB"(4) + version=0(1) + class_id(1)
/// + header_addr(sizeof_addr)
/// + elements (idx_blk_elmts * raw_elmt_size bytes)
/// + data_block_addresses (ndblk_addrs * sizeof_addr)
/// + super_block_addresses (nsblk_addrs * sizeof_addr)
/// + checksum(4)
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ExtensibleArrayIndexBlock {
    pub class_id: u8,
    pub header_addr: u64,
    /// Direct chunk addresses in the index block.
    pub elements: Vec<u64>,
    /// Data block addresses.
    pub dblk_addrs: Vec<u64>,
    /// Super block addresses.
    pub sblk_addrs: Vec<u64>,
}

/// Filtered variant of the extensible array index block.
///
/// Stores `FilteredChunkEntry` elements instead of raw addresses.
#[derive(Debug, Clone, PartialEq)]
pub struct FilteredIndexBlock {
    pub class_id: u8,
    pub header_addr: u64,
    pub elements: Vec<FilteredChunkEntry>,
    pub dblk_addrs: Vec<u64>,
    pub sblk_addrs: Vec<u64>,
}

impl FilteredIndexBlock {
    /// The length of the encoded block, and where in it element `idx` starts.
    pub(crate) fn place(
        &self,
        ctx: &FormatContext,
        chunk_size_len: u8,
        idx: usize,
    ) -> (usize, usize) {
        let sa = usize::from(ctx.sizeof_addr);
        let elmt_size = usize::from(FilteredChunkEntry::raw_size(
            ctx.sizeof_addr,
            chunk_size_len,
        ));
        let elements = 6 + sa;
        let addrs = (self.dblk_addrs.len() + self.sblk_addrs.len()) * sa;
        let len = elements + self.elements.len() * elmt_size + addrs + 4;
        (len, elements + idx * elmt_size)
    }

    pub fn new(
        header_addr: u64,
        idx_blk_elmts: u8,
        ndblk_addrs: usize,
        nsblk_addrs: usize,
    ) -> Self {
        Self {
            class_id: EA_CLS_FILT_CHUNK,
            header_addr,
            elements: vec![FilteredChunkEntry::undef(); idx_blk_elmts as usize],
            dblk_addrs: vec![UNDEF_ADDR; ndblk_addrs],
            sblk_addrs: vec![UNDEF_ADDR; nsblk_addrs],
        }
    }

    pub fn encode(&self, ctx: &FormatContext, chunk_size_len: u8) -> Vec<u8> {
        let sa = ctx.sizeof_addr as usize;
        let elmt_size = FilteredChunkEntry::raw_size(ctx.sizeof_addr, chunk_size_len) as usize;
        let size = 4
            + 1
            + 1
            + sa
            + self.elements.len() * elmt_size
            + self.dblk_addrs.len() * sa
            + self.sblk_addrs.len() * sa
            + 4;
        let mut buf = Vec::with_capacity(size);

        buf.extend_from_slice(&EAIB_SIGNATURE);
        buf.push(EA_VERSION);
        buf.push(self.class_id);
        buf.extend_from_slice(&self.header_addr.to_le_bytes()[..sa]);

        for elem in &self.elements {
            buf.extend_from_slice(&elem.encode(sa, chunk_size_len as usize));
        }
        for &addr in &self.dblk_addrs {
            buf.extend_from_slice(&addr.to_le_bytes()[..sa]);
        }
        for &addr in &self.sblk_addrs {
            buf.extend_from_slice(&addr.to_le_bytes()[..sa]);
        }

        let cksum = checksum_metadata(&buf);
        buf.extend_from_slice(&cksum.to_le_bytes());
        debug_assert_eq!(buf.len(), size);
        buf
    }

    pub fn decode(
        buf: &[u8],
        ctx: &FormatContext,
        idx_blk_elmts: usize,
        ndblk_addrs: usize,
        nsblk_addrs: usize,
        chunk_size_len: u8,
    ) -> FormatResult<Self> {
        let sa = ctx.sizeof_addr as usize;
        let elmt_size = FilteredChunkEntry::raw_size(ctx.sizeof_addr, chunk_size_len) as usize;
        let min_size =
            4 + 1 + 1 + sa + idx_blk_elmts * elmt_size + ndblk_addrs * sa + nsblk_addrs * sa + 4;

        if buf.len() < min_size {
            return Err(FormatError::BufferTooShort {
                needed: min_size,
                available: buf.len(),
            });
        }
        if buf[0..4] != EAIB_SIGNATURE {
            return Err(FormatError::InvalidSignature);
        }
        if buf[4] != EA_VERSION {
            return Err(FormatError::InvalidVersion(buf[4]));
        }

        let data_end = min_size - 4;
        let stored = u32::from_le_bytes([
            buf[data_end],
            buf[data_end + 1],
            buf[data_end + 2],
            buf[data_end + 3],
        ]);
        let computed = checksum_metadata(&buf[..data_end]);
        if stored != computed {
            return Err(FormatError::ChecksumMismatch {
                expected: stored,
                computed,
            });
        }

        let class_id = buf[5];
        let mut pos = 6;
        let header_addr = read_addr(&buf[pos..], sa);
        pos += sa;

        let mut elements = Vec::with_capacity(idx_blk_elmts);
        for _ in 0..idx_blk_elmts {
            elements.push(FilteredChunkEntry::decode(
                &buf[pos..],
                sa,
                chunk_size_len as usize,
            ));
            pos += elmt_size;
        }
        let mut dblk_addrs = Vec::with_capacity(ndblk_addrs);
        for _ in 0..ndblk_addrs {
            dblk_addrs.push(read_addr(&buf[pos..], sa));
            pos += sa;
        }
        let mut sblk_addrs = Vec::with_capacity(nsblk_addrs);
        for _ in 0..nsblk_addrs {
            sblk_addrs.push(read_addr(&buf[pos..], sa));
            pos += sa;
        }

        Ok(Self {
            class_id,
            header_addr,
            elements,
            dblk_addrs,
            sblk_addrs,
        })
    }
}

/// Filtered variant of the extensible array data block.
#[derive(Debug, Clone, PartialEq)]
pub struct FilteredDataBlock {
    pub class_id: u8,
    pub header_addr: u64,
    pub block_offset: u64,
    pub elements: Vec<FilteredChunkEntry>,
}

impl FilteredDataBlock {
    pub fn new(header_addr: u64, block_offset: u64, nelmts: usize) -> Self {
        Self {
            class_id: EA_CLS_FILT_CHUNK,
            header_addr,
            block_offset,
            elements: vec![FilteredChunkEntry::undef(); nelmts],
        }
    }

    pub fn encode(&self, ctx: &FormatContext, max_nelmts_bits: u8, chunk_size_len: u8) -> Vec<u8> {
        let sa = ctx.sizeof_addr as usize;
        let bo_size = ExtensibleArrayDataBlock::block_offset_size(max_nelmts_bits);
        let elmt_size = FilteredChunkEntry::raw_size(ctx.sizeof_addr, chunk_size_len) as usize;
        let size = 4 + 1 + 1 + sa + bo_size + self.elements.len() * elmt_size + 4;
        let mut buf = Vec::with_capacity(size);

        buf.extend_from_slice(&EADB_SIGNATURE);
        buf.push(EA_VERSION);
        buf.push(self.class_id);
        buf.extend_from_slice(&self.header_addr.to_le_bytes()[..sa]);
        buf.extend_from_slice(&self.block_offset.to_le_bytes()[..bo_size]);

        for elem in &self.elements {
            buf.extend_from_slice(&elem.encode(sa, chunk_size_len as usize));
        }

        let cksum = checksum_metadata(&buf);
        buf.extend_from_slice(&cksum.to_le_bytes());
        debug_assert_eq!(buf.len(), size);
        buf
    }

    pub fn decode(
        buf: &[u8],
        ctx: &FormatContext,
        max_nelmts_bits: u8,
        nelmts: usize,
        chunk_size_len: u8,
    ) -> FormatResult<Self> {
        let sa = ctx.sizeof_addr as usize;
        let bo_size = ExtensibleArrayDataBlock::block_offset_size(max_nelmts_bits);
        let elmt_size = FilteredChunkEntry::raw_size(ctx.sizeof_addr, chunk_size_len) as usize;
        let min_size = nelmts
            .saturating_mul(elmt_size)
            .saturating_add(10 + sa + bo_size);

        if buf.len() < min_size {
            return Err(FormatError::BufferTooShort {
                needed: min_size,
                available: buf.len(),
            });
        }
        if buf[0..4] != EADB_SIGNATURE {
            return Err(FormatError::InvalidSignature);
        }
        if buf[4] != EA_VERSION {
            return Err(FormatError::InvalidVersion(buf[4]));
        }

        let data_end = min_size - 4;
        let stored = u32::from_le_bytes([
            buf[data_end],
            buf[data_end + 1],
            buf[data_end + 2],
            buf[data_end + 3],
        ]);
        let computed = checksum_metadata(&buf[..data_end]);
        if stored != computed {
            return Err(FormatError::ChecksumMismatch {
                expected: stored,
                computed,
            });
        }

        let class_id = buf[5];
        let mut pos = 6;
        let header_addr = read_addr(&buf[pos..], sa);
        pos += sa;
        let block_offset = read_size(&buf[pos..], bo_size);
        pos += bo_size;

        let mut elements = Vec::with_capacity(nelmts);
        for _ in 0..nelmts {
            elements.push(FilteredChunkEntry::decode(
                &buf[pos..],
                sa,
                chunk_size_len as usize,
            ));
            pos += elmt_size;
        }

        Ok(Self {
            class_id,
            header_addr,
            block_offset,
            elements,
        })
    }
}

impl ExtensibleArrayIndexBlock {
    /// Create a new empty index block.
    pub fn new(
        header_addr: u64,
        idx_blk_elmts: u8,
        ndblk_addrs: usize,
        nsblk_addrs: usize,
    ) -> Self {
        Self {
            class_id: EA_CLS_CHUNK,
            header_addr,
            elements: vec![UNDEF_ADDR; idx_blk_elmts as usize],
            dblk_addrs: vec![UNDEF_ADDR; ndblk_addrs],
            sblk_addrs: vec![UNDEF_ADDR; nsblk_addrs],
        }
    }

    /// Compute the encoded size.
    pub fn encoded_size(&self, ctx: &FormatContext) -> usize {
        let sa = ctx.sizeof_addr as usize;
        // signature(4) + version(1) + class_id(1)
        // + header_addr(sa)
        // + elements(n * sa)
        // + dblk_addrs(n * sa)
        // + sblk_addrs(n * sa)
        // + checksum(4)
        4 + 1
            + 1
            + sa
            + self.elements.len() * sa
            + self.dblk_addrs.len() * sa
            + self.sblk_addrs.len() * sa
            + 4
    }

    pub fn encode(&self, ctx: &FormatContext) -> Vec<u8> {
        let sa = ctx.sizeof_addr as usize;
        let size = self.encoded_size(ctx);
        let mut buf = Vec::with_capacity(size);

        buf.extend_from_slice(&EAIB_SIGNATURE);
        buf.push(EA_VERSION);
        buf.push(self.class_id);
        buf.extend_from_slice(&self.header_addr.to_le_bytes()[..sa]);

        for &elem in &self.elements {
            buf.extend_from_slice(&elem.to_le_bytes()[..sa]);
        }

        for &addr in &self.dblk_addrs {
            buf.extend_from_slice(&addr.to_le_bytes()[..sa]);
        }

        for &addr in &self.sblk_addrs {
            buf.extend_from_slice(&addr.to_le_bytes()[..sa]);
        }

        let cksum = checksum_metadata(&buf);
        buf.extend_from_slice(&cksum.to_le_bytes());

        debug_assert_eq!(buf.len(), size);
        buf
    }

    pub fn decode(
        buf: &[u8],
        ctx: &FormatContext,
        idx_blk_elmts: usize,
        ndblk_addrs: usize,
        nsblk_addrs: usize,
    ) -> FormatResult<Self> {
        let sa = ctx.sizeof_addr as usize;
        let min_size =
            4 + 1 + 1 + sa + idx_blk_elmts * sa + ndblk_addrs * sa + nsblk_addrs * sa + 4;

        if buf.len() < min_size {
            return Err(FormatError::BufferTooShort {
                needed: min_size,
                available: buf.len(),
            });
        }

        if buf[0..4] != EAIB_SIGNATURE {
            return Err(FormatError::InvalidSignature);
        }

        let version = buf[4];
        if version != EA_VERSION {
            return Err(FormatError::InvalidVersion(version));
        }

        // Verify checksum
        let data_end = min_size - 4;
        let stored_cksum = u32::from_le_bytes([
            buf[data_end],
            buf[data_end + 1],
            buf[data_end + 2],
            buf[data_end + 3],
        ]);
        let computed_cksum = checksum_metadata(&buf[..data_end]);
        if stored_cksum != computed_cksum {
            return Err(FormatError::ChecksumMismatch {
                expected: stored_cksum,
                computed: computed_cksum,
            });
        }

        let class_id = buf[5];
        let mut pos = 6;
        let header_addr = read_addr(&buf[pos..], sa);
        pos += sa;

        let mut elements = Vec::with_capacity(idx_blk_elmts);
        for _ in 0..idx_blk_elmts {
            elements.push(read_addr(&buf[pos..], sa));
            pos += sa;
        }

        let mut dblk_addrs = Vec::with_capacity(ndblk_addrs);
        for _ in 0..ndblk_addrs {
            dblk_addrs.push(read_addr(&buf[pos..], sa));
            pos += sa;
        }

        let mut sblk_addrs = Vec::with_capacity(nsblk_addrs);
        for _ in 0..nsblk_addrs {
            sblk_addrs.push(read_addr(&buf[pos..], sa));
            pos += sa;
        }

        Ok(Self {
            class_id,
            header_addr,
            elements,
            dblk_addrs,
            sblk_addrs,
        })
    }
}

/// Extensible array data block.
///
/// On-disk layout:
/// ```text
/// "EADB"(4) + version=0(1) + class_id(1)
/// + header_addr(sizeof_addr)
/// + block_offset (variable length)
/// + elements(nelmts * raw_elmt_size)
/// + checksum(4)
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ExtensibleArrayDataBlock {
    pub class_id: u8,
    pub header_addr: u64,
    pub block_offset: u64,
    /// Chunk addresses.
    pub elements: Vec<u64>,
}

impl ExtensibleArrayDataBlock {
    /// Create a new empty data block.
    pub fn new(header_addr: u64, block_offset: u64, nelmts: usize) -> Self {
        Self {
            class_id: EA_CLS_CHUNK,
            header_addr,
            block_offset,
            elements: vec![UNDEF_ADDR; nelmts],
        }
    }

    /// Number of bytes needed for the block_offset field.
    pub fn block_offset_size(max_nelmts_bits: u8) -> usize {
        std::cmp::max(1, (max_nelmts_bits as usize).div_ceil(8))
    }

    /// Compute the encoded size.
    pub fn encoded_size(&self, ctx: &FormatContext, max_nelmts_bits: u8) -> usize {
        let sa = ctx.sizeof_addr as usize;
        let bo_size = Self::block_offset_size(max_nelmts_bits);
        // signature(4) + version(1) + class_id(1)
        // + header_addr(sa) + block_offset(bo_size)
        // + elements(n * sa) + checksum(4)
        4 + 1 + 1 + sa + bo_size + self.elements.len() * sa + 4
    }

    pub fn encode(&self, ctx: &FormatContext, max_nelmts_bits: u8) -> Vec<u8> {
        let sa = ctx.sizeof_addr as usize;
        let bo_size = Self::block_offset_size(max_nelmts_bits);
        let size = self.encoded_size(ctx, max_nelmts_bits);
        let mut buf = Vec::with_capacity(size);

        buf.extend_from_slice(&EADB_SIGNATURE);
        buf.push(EA_VERSION);
        buf.push(self.class_id);
        buf.extend_from_slice(&self.header_addr.to_le_bytes()[..sa]);
        buf.extend_from_slice(&self.block_offset.to_le_bytes()[..bo_size]);

        for &elem in &self.elements {
            buf.extend_from_slice(&elem.to_le_bytes()[..sa]);
        }

        let cksum = checksum_metadata(&buf);
        buf.extend_from_slice(&cksum.to_le_bytes());

        debug_assert_eq!(buf.len(), size);
        buf
    }

    pub fn decode(
        buf: &[u8],
        ctx: &FormatContext,
        max_nelmts_bits: u8,
        nelmts: usize,
    ) -> FormatResult<Self> {
        let sa = ctx.sizeof_addr as usize;
        let bo_size = Self::block_offset_size(max_nelmts_bits);
        let min_size = nelmts.saturating_mul(sa).saturating_add(10 + sa + bo_size);

        if buf.len() < min_size {
            return Err(FormatError::BufferTooShort {
                needed: min_size,
                available: buf.len(),
            });
        }

        if buf[0..4] != EADB_SIGNATURE {
            return Err(FormatError::InvalidSignature);
        }

        let version = buf[4];
        if version != EA_VERSION {
            return Err(FormatError::InvalidVersion(version));
        }

        // Verify checksum
        let data_end = min_size - 4;
        let stored_cksum = u32::from_le_bytes([
            buf[data_end],
            buf[data_end + 1],
            buf[data_end + 2],
            buf[data_end + 3],
        ]);
        let computed_cksum = checksum_metadata(&buf[..data_end]);
        if stored_cksum != computed_cksum {
            return Err(FormatError::ChecksumMismatch {
                expected: stored_cksum,
                computed: computed_cksum,
            });
        }

        let class_id = buf[5];
        let mut pos = 6;
        let header_addr = read_addr(&buf[pos..], sa);
        pos += sa;
        let block_offset = read_size(&buf[pos..], bo_size);
        pos += bo_size;

        let mut elements = Vec::with_capacity(nelmts);
        for _ in 0..nelmts {
            elements.push(read_addr(&buf[pos..], sa));
            pos += sa;
        }

        Ok(Self {
            class_id,
            header_addr,
            block_offset,
            elements,
        })
    }
}

// ========================================================================= helpers

/// Compute ndblk_addrs for the index block given the creation params.
///
/// For sup_blk_min_data_ptrs = K:
///   ndblk_addrs = 2 * (K - 1)
///
/// Returns an error if `K` is zero (`K` comes straight out of a decoded
/// file and a malformed value must not underflow).
pub fn compute_ndblk_addrs(sup_blk_min_data_ptrs: u8) -> FormatResult<usize> {
    if sup_blk_min_data_ptrs == 0 {
        return Err(FormatError::InvalidData(
            "extensible-array sup_blk_min_data_ptrs must be non-zero".into(),
        ));
    }
    Ok(2 * (sup_blk_min_data_ptrs as usize - 1))
}

/// `log2` of a power of two.
fn log2_pow2(n: u64) -> u32 {
    debug_assert!(n.is_power_of_two());
    n.trailing_zeros()
}

/// Floor of `log2(n)` for `n >= 1`.
fn log2_floor(n: u64) -> u32 {
    debug_assert!(n >= 1);
    63 - n.leading_zeros()
}

/// Layout of one extensible-array super block (`H5EA_sblk_info_t`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EaSblkInfo {
    /// Number of data blocks in this super block.
    pub ndblks: u64,
    /// Number of elements in each data block of this super block.
    pub dblk_nelmts: u64,
    /// Index of the first element in this super block (excludes `idx_blk_elmts`).
    pub start_idx: u64,
    /// Global index of the first data block in this super block.
    pub start_dblk: u64,
}

/// Where a chunk lives within the extensible array.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EaLoc {
    /// Stored directly in the index block at `elem`.
    Index { elem: usize },
    /// Stored in a data block.
    Dblk(EaChunkLoc),
}

/// Location of a chunk that lives in an EA data block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EaChunkLoc {
    /// Owning super-block index.
    pub sblk_idx: usize,
    /// Elements per data block in that super block.
    pub dblk_nelmts: u64,
    /// Element offset of the chunk within its data block.
    pub offset_in_dblk: u64,
    /// `block_offset` value to stamp into the data block header.
    pub dblk_block_offset: u64,
    /// Whether the data block exceeds the page size, so its elements live in
    /// pages after its prefix.
    pub paged: bool,
    /// How the data block address is reached.
    pub path: EaDblkPath,
}

/// How an EA data block's address is reached from the index block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EaDblkPath {
    /// Address is `index_block.dblk_addrs[idx]`.
    Direct { idx: usize },
    /// Address is `super_block(index_block.sblk_addrs[sblk_off]).dblk_addrs[local_dblk]`.
    ViaSblk {
        sblk_off: usize,
        local_dblk: usize,
        ndblks_in_sblk: usize,
        /// `block_offset` value for the super block header.
        sblk_block_offset: u64,
    },
}

/// Extensible-array geometry derived from the creation parameters, matching
/// the libhdf5 on-disk layout (`H5EA__hdr_init`, `H5EAiblock.c`).
///
/// Only [`new`](Self::new) builds one, and it refuses a count `H5EA__hdr_init`
/// holds in `size_t` (H5EAhdr.c:186, :197-198 at eeba6ab8) that does not fit
/// in `usize`, so narrowing one is lossless.
#[derive(Debug, Clone)]
pub struct EaGeometry {
    idx_blk_elmts: u64,
    data_blk_min_elmts: u64,
    /// Elements per data block page (paging threshold).
    dblk_page_nelmts: u64,
    /// Super blocks whose data-block addresses live in the index block.
    iblock_nsblks: usize,
    /// Data-block address slots in the index block.
    ndblk_addrs: usize,
    /// Super-block address slots in the index block.
    nsblk_addrs: usize,
    /// Per-super-block layout, length = total super-block count.
    sblk: Vec<EaSblkInfo>,
}

impl EaGeometry {
    /// On-disk length of the index block (`H5EA_IBLOCK_SIZE`), whose
    /// elements are `raw_elmt_size` bytes each.
    pub(crate) fn index_block_size(&self, sizeof_addr: usize, raw_elmt_size: usize) -> u64 {
        (4 + 1 + 1 + sizeof_addr + 4) as u64
            + self.idx_blk_elmts * raw_elmt_size as u64
            + (self.ndblk_addrs + self.nsblk_addrs) as u64 * sizeof_addr as u64
    }

    /// Derive the geometry from the EA creation parameters.
    ///
    /// All parameters originate from a decoded file (the extensible-array
    /// header), so this validates them and returns a `FormatError` rather
    /// than panicking on malformed or hostile input.
    pub fn new(
        idx_blk_elmts: u8,
        data_blk_min_elmts: u8,
        sup_blk_min_data_ptrs: u8,
        max_nelmts_bits: u8,
        max_dblk_page_nelmts_bits: u8,
    ) -> FormatResult<Self> {
        let min = data_blk_min_elmts as u64;
        if min == 0 || !min.is_power_of_two() {
            return Err(FormatError::InvalidData(format!(
                "extensible-array data_blk_min_elmts must be a non-zero power \
                 of two, got {data_blk_min_elmts}"
            )));
        }
        let sup = sup_blk_min_data_ptrs as u64;
        if sup == 0 || !sup.is_power_of_two() {
            return Err(FormatError::InvalidData(format!(
                "extensible-array sup_blk_min_data_ptrs must be a non-zero \
                 power of two, got {sup_blk_min_data_ptrs}"
            )));
        }
        // `max_nelmts_bits` bounds the array's index space; keep it small
        // enough that the per-super-block geometry cannot overflow u64.
        let min_bits = log2_pow2(min);
        if max_nelmts_bits as u32 > 64 || (max_nelmts_bits as u32) < min_bits {
            return Err(FormatError::InvalidData(format!(
                "extensible-array max_nelmts_bits {max_nelmts_bits} is out of \
                 range for data_blk_min_elmts {data_blk_min_elmts}"
            )));
        }
        if max_dblk_page_nelmts_bits >= 64 {
            return Err(FormatError::InvalidData(format!(
                "extensible-array max_dblk_page_nelmts_bits \
                 {max_dblk_page_nelmts_bits} is too large"
            )));
        }
        let nsblks = 1 + (max_nelmts_bits as usize - min_bits as usize);
        let iblock_nsblks = 2 * log2_pow2(sup) as usize;
        if iblock_nsblks > nsblks {
            return Err(FormatError::InvalidData(
                "extensible-array index block would hold more super blocks \
                 than the array contains"
                    .into(),
            ));
        }
        let overflow = || {
            FormatError::InvalidData(
                "extensible-array geometry overflows the 64-bit index space".into(),
            )
        };
        let mut sblk = Vec::with_capacity(nsblks);
        let mut start_idx = 0u64;
        let mut start_dblk = 0u64;
        for u in 0..nsblks {
            let ndblks = 1u64 << (u / 2);
            let dblk_nelmts = (1u64 << (u as u64).div_ceil(2)) * min;
            sblk.push(EaSblkInfo {
                ndblks,
                dblk_nelmts,
                start_idx,
                start_dblk,
            });
            start_idx = start_idx
                .checked_add(ndblks.checked_mul(dblk_nelmts).ok_or_else(overflow)?)
                .ok_or_else(overflow)?;
            start_dblk = start_dblk.checked_add(ndblks).ok_or_else(overflow)?;
        }
        let dblk_page_nelmts = 1u64 << max_dblk_page_nelmts_bits;
        Ok(Self {
            idx_blk_elmts: idx_blk_elmts as u64,
            data_blk_min_elmts: min,
            dblk_page_nelmts,
            iblock_nsblks,
            ndblk_addrs: 2 * (sup_blk_min_data_ptrs as usize - 1),
            nsblk_addrs: nsblks - iblock_nsblks,
            sblk,
        })
    }

    pub fn idx_blk_elmts(&self) -> u64 {
        self.idx_blk_elmts
    }

    pub fn dblk_page_nelmts(&self) -> u64 {
        self.dblk_page_nelmts
    }

    pub fn iblock_nsblks(&self) -> usize {
        self.iblock_nsblks
    }

    pub fn ndblk_addrs(&self) -> usize {
        self.ndblk_addrs
    }

    pub fn nsblk_addrs(&self) -> usize {
        self.nsblk_addrs
    }

    pub fn sblk(&self) -> &[EaSblkInfo] {
        &self.sblk
    }

    /// Super-block index containing chunk `idx` (`idx >= idx_blk_elmts`).
    pub fn sblk_index(&self, idx: u64) -> usize {
        let e = idx - self.idx_blk_elmts;
        log2_floor(e / self.data_blk_min_elmts + 1) as usize
    }

    /// Whether super block `u`'s data blocks are paged (data block larger
    /// than one page).
    pub fn is_sblk_paged(&self, u: usize) -> bool {
        self.sblk[u].dblk_nelmts > self.dblk_page_nelmts
    }

    /// Number of pages in each data block of super block `u`.
    pub fn npages(&self, u: usize) -> u64 {
        if self.is_sblk_paged(u) {
            self.sblk[u].dblk_nelmts / self.dblk_page_nelmts
        } else {
            0
        }
    }

    /// Size of the page-init bitmap for one data block of super block `u`.
    pub fn dblk_page_init_size(&self, u: usize) -> u64 {
        self.npages(u).div_ceil(8)
    }

    /// On-disk size of one data block page (`H5EA_DBLK_PAGE_SIZE`).
    pub fn dblk_page_size(&self, raw_elmt_size: usize) -> u64 {
        self.dblk_page_nelmts
            .saturating_mul(raw_elmt_size as u64)
            .saturating_add(4)
    }

    /// On-disk size of a data block prefix (`H5EA_DBLOCK_PREFIX_SIZE`):
    /// magic + version + class + header addr + block offset + checksum.
    pub fn dblk_prefix_size(&self, sizeof_addr: u8, max_nelmts_bits: u8) -> u64 {
        let arr_off = ExtensibleArrayDataBlock::block_offset_size(max_nelmts_bits);
        (4 + 1 + 1 + sizeof_addr as usize + arr_off + 4) as u64
    }

    /// Size of super block `u`'s page-init bitmaps, all its data blocks'
    /// together; 0 when they are not paged.
    pub fn sblk_page_init_len(&self, u: usize) -> u64 {
        self.sblk[u].ndblks * self.dblk_page_init_size(u)
    }

    /// On-disk size of super block `u` (`H5EA_SBLOCK_SIZE`).
    pub fn sblk_size(&self, u: usize, sizeof_addr: u8, max_nelmts_bits: u8) -> u64 {
        let arr_off = ExtensibleArrayDataBlock::block_offset_size(max_nelmts_bits);
        (4 + 1 + 1 + sizeof_addr as usize + arr_off + 4) as u64
            + self.sblk_page_init_len(u)
            + self.sblk[u].ndblks * u64::from(sizeof_addr)
    }

    /// On-disk size of one data block of super block `u` (`H5EA_DBLOCK_SIZE`):
    /// its prefix, every element, and a checksum per page. A paged block's
    /// pages follow its prefix inside this one allocation.
    pub fn dblk_size(
        &self,
        u: usize,
        sizeof_addr: u8,
        max_nelmts_bits: u8,
        raw_elmt_size: usize,
    ) -> u64 {
        self.dblk_prefix_size(sizeof_addr, max_nelmts_bits)
            + self.sblk[u].dblk_nelmts * raw_elmt_size as u64
            + self.npages(u) * 4
    }

    /// Locate chunk `idx` within the array.
    ///
    /// Returns an error when `idx` exceeds the array's capacity (rather than
    /// panicking on an out-of-bounds super-block index).
    pub fn locate(&self, idx: u64) -> FormatResult<EaLoc> {
        if idx < self.idx_blk_elmts {
            return Ok(EaLoc::Index {
                elem: to_usize(idx)?,
            });
        }
        let sblk_idx = self.sblk_index(idx);
        let Some(&s) = self.sblk.get(sblk_idx) else {
            return Err(FormatError::InvalidData(format!(
                "chunk index {idx} exceeds the extensible array's capacity"
            )));
        };
        let elmt = (idx - self.idx_blk_elmts) - s.start_idx;
        let local_dblk = elmt / s.dblk_nelmts;
        let offset_in_dblk = elmt % s.dblk_nelmts;
        let paged = s.dblk_nelmts > self.dblk_page_nelmts;
        let path = if sblk_idx < self.iblock_nsblks {
            let global_dblk = s.start_dblk + local_dblk;
            EaDblkPath::Direct {
                idx: to_usize(global_dblk)?,
            }
        } else {
            EaDblkPath::ViaSblk {
                sblk_off: sblk_idx - self.iblock_nsblks,
                local_dblk: to_usize(local_dblk)?,
                ndblks_in_sblk: to_usize(s.ndblks)?,
                sblk_block_offset: s.start_idx,
            }
        };
        // libhdf5 stamps the data block's block_offset using the *global*
        // data-block index for index-block data blocks, and the local index
        // for super-block data blocks (H5EA__lookup_elmt).
        let dblk_block_offset = match path {
            EaDblkPath::Direct { idx } => s.start_idx + (idx as u64) * s.dblk_nelmts,
            EaDblkPath::ViaSblk { .. } => s.start_idx + local_dblk * s.dblk_nelmts,
        };
        Ok(EaLoc::Dblk(EaChunkLoc {
            sblk_idx,
            dblk_nelmts: s.dblk_nelmts,
            offset_in_dblk,
            dblk_block_offset,
            paged,
            path,
        }))
    }
}

/// Extensible array super block (EASB).
///
/// Holds the data-block addresses for one super block. Used for super blocks
/// whose data-block addresses do not fit in the index block. When those data
/// blocks are paged it also holds which of their pages exist.
///
/// On-disk layout:
/// ```text
/// "EASB"(4) + version(1) + class_id(1)
/// + header_addr(sizeof_addr)
/// + block_offset(arr_off_size)
/// + [page-init bitmaps: ndblks * dblk_page_init_size — only if data blocks paged]
/// + data_block_addresses(ndblks * sizeof_addr)
/// + checksum(4)
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ExtensibleArraySuperBlock {
    pub class_id: u8,
    pub header_addr: u64,
    pub block_offset: u64,
    pub dblk_addrs: Vec<u64>,
    /// Page-init bitmaps (`ndblks * dblk_page_init_size` bytes); empty when
    /// the super block's data blocks are not paged.
    pub page_init: Vec<u8>,
}

impl ExtensibleArraySuperBlock {
    /// Create an empty super block with `ndblks` undefined slots and a
    /// cleared `page_init_len`-byte page-init bitmap
    /// ([`EaGeometry::sblk_page_init_len`]).
    pub fn new(
        class_id: u8,
        header_addr: u64,
        block_offset: u64,
        ndblks: usize,
        page_init_len: usize,
    ) -> Self {
        Self {
            class_id,
            header_addr,
            block_offset,
            dblk_addrs: vec![UNDEF_ADDR; ndblks],
            page_init: vec![0; page_init_len],
        }
    }

    /// [`new`](Self::new), or `None` where the allocator cannot hold it.
    pub(crate) fn try_new(
        class_id: u8,
        header_addr: u64,
        block_offset: u64,
        ndblks: usize,
        page_init_len: usize,
    ) -> Option<Self> {
        let mut dblk_addrs = Vec::new();
        dblk_addrs.try_reserve_exact(ndblks).ok()?;
        let mut page_init = Vec::new();
        page_init.try_reserve_exact(page_init_len).ok()?;
        dblk_addrs.resize(ndblks, UNDEF_ADDR);
        page_init.resize(page_init_len, 0);
        Some(Self {
            class_id,
            header_addr,
            block_offset,
            dblk_addrs,
            page_init,
        })
    }

    pub(crate) fn encoded_size(&self, ctx: &FormatContext, max_nelmts_bits: u8) -> usize {
        let sa = ctx.sizeof_addr as usize;
        let bo = ExtensibleArrayDataBlock::block_offset_size(max_nelmts_bits);
        4 + 1 + 1 + sa + bo + self.page_init.len() + self.dblk_addrs.len() * sa + 4
    }

    pub fn encode(&self, ctx: &FormatContext, max_nelmts_bits: u8) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.encoded_size(ctx, max_nelmts_bits));
        self.encode_into(ctx, max_nelmts_bits, &mut buf);
        buf
    }

    /// [`encode`](Self::encode), or `None` where the allocator cannot hold
    /// the image.
    pub(crate) fn try_encode(&self, ctx: &FormatContext, max_nelmts_bits: u8) -> Option<Vec<u8>> {
        let mut buf = Vec::new();
        buf.try_reserve_exact(self.encoded_size(ctx, max_nelmts_bits))
            .ok()?;
        self.encode_into(ctx, max_nelmts_bits, &mut buf);
        Some(buf)
    }

    fn encode_into(&self, ctx: &FormatContext, max_nelmts_bits: u8, buf: &mut Vec<u8>) {
        let sa = ctx.sizeof_addr as usize;
        let bo = ExtensibleArrayDataBlock::block_offset_size(max_nelmts_bits);
        buf.extend_from_slice(&EASB_SIGNATURE);
        buf.push(EA_VERSION);
        buf.push(self.class_id);
        buf.extend_from_slice(&self.header_addr.to_le_bytes()[..sa]);
        buf.extend_from_slice(&self.block_offset.to_le_bytes()[..bo]);
        buf.extend_from_slice(&self.page_init);
        for &a in &self.dblk_addrs {
            buf.extend_from_slice(&a.to_le_bytes()[..sa]);
        }
        let cksum = checksum_metadata(buf);
        buf.extend_from_slice(&cksum.to_le_bytes());
        debug_assert_eq!(buf.len(), self.encoded_size(ctx, max_nelmts_bits));
    }

    /// Decode a super block. `page_init_total` is the total size of the
    /// page-init bitmap region (`ndblks * dblk_page_init_size`); pass 0 when
    /// the super block's data blocks are not paged.
    pub fn decode(
        buf: &[u8],
        ctx: &FormatContext,
        max_nelmts_bits: u8,
        ndblks: usize,
        page_init_total: usize,
    ) -> FormatResult<Self> {
        let sa = ctx.sizeof_addr as usize;
        let bo = ExtensibleArrayDataBlock::block_offset_size(max_nelmts_bits);
        let min_size = ndblks
            .saturating_mul(sa)
            .saturating_add((10 + sa + bo).saturating_add(page_init_total));
        if buf.len() < min_size {
            return Err(FormatError::BufferTooShort {
                needed: min_size,
                available: buf.len(),
            });
        }
        if buf[0..4] != EASB_SIGNATURE {
            return Err(FormatError::InvalidSignature);
        }
        if buf[4] != EA_VERSION {
            return Err(FormatError::InvalidVersion(buf[4]));
        }
        let data_end = min_size - 4;
        let stored = u32::from_le_bytes([
            buf[data_end],
            buf[data_end + 1],
            buf[data_end + 2],
            buf[data_end + 3],
        ]);
        let computed = checksum_metadata(&buf[..data_end]);
        if stored != computed {
            return Err(FormatError::ChecksumMismatch {
                expected: stored,
                computed,
            });
        }
        let class_id = buf[5];
        let mut pos = 6;
        let header_addr = read_addr(&buf[pos..], sa);
        pos += sa;
        let block_offset = read_size(&buf[pos..], bo);
        pos += bo;
        let page_init = buf[pos..pos + page_init_total].to_vec();
        pos += page_init_total;
        let mut dblk_addrs = Vec::with_capacity(ndblks);
        for _ in 0..ndblks {
            dblk_addrs.push(read_addr(&buf[pos..], sa));
            pos += sa;
        }
        Ok(Self {
            class_id,
            header_addr,
            block_offset,
            dblk_addrs,
            page_init,
        })
    }
}

/// Compute nsblk_addrs for the index block: the number of super block
/// address slots stored in the EAIB.
pub fn compute_nsblk_addrs(
    idx_blk_elmts: u8,
    data_blk_min_elmts: u8,
    sup_blk_min_data_ptrs: u8,
    max_nelmts_bits: u8,
) -> FormatResult<usize> {
    Ok(EaGeometry::new(
        idx_blk_elmts,
        data_blk_min_elmts,
        sup_blk_min_data_ptrs,
        max_nelmts_bits,
        10,
    )?
    .nsblk_addrs)
}

// ======================================================================= tests

#[cfg(test)]
mod tests {
    use super::*;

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
    fn header_roundtrip() {
        let mut hdr = ExtensibleArrayHeader::new_for_chunks(&ctx8());
        hdr.idx_blk_addr = 0x1000;
        hdr.max_idx_set = 3;
        hdr.num_elmts_realized = 4;

        let encoded = hdr.encode(&ctx8());
        assert_eq!(encoded.len(), hdr.encoded_size(&ctx8()));
        assert_eq!(&encoded[..4], b"EAHD");

        let decoded = ExtensibleArrayHeader::decode(&encoded, &ctx8()).unwrap();
        assert_eq!(decoded, hdr);
    }

    #[test]
    fn header_roundtrip_ctx4() {
        let mut hdr = ExtensibleArrayHeader::new_for_chunks(&ctx4());
        hdr.raw_elmt_size = 4;
        hdr.idx_blk_addr = 0x800;

        let encoded = hdr.encode(&ctx4());
        let decoded = ExtensibleArrayHeader::decode(&encoded, &ctx4()).unwrap();
        assert_eq!(decoded, hdr);
    }

    #[test]
    fn header_bad_signature() {
        let mut hdr = ExtensibleArrayHeader::new_for_chunks(&ctx8());
        hdr.idx_blk_addr = 0x1000;
        let mut encoded = hdr.encode(&ctx8());
        encoded[0] = b'X';
        let err = ExtensibleArrayHeader::decode(&encoded, &ctx8()).unwrap_err();
        assert!(matches!(err, FormatError::InvalidSignature));
    }

    #[test]
    fn header_checksum_mismatch() {
        let mut hdr = ExtensibleArrayHeader::new_for_chunks(&ctx8());
        hdr.idx_blk_addr = 0x1000;
        let mut encoded = hdr.encode(&ctx8());
        encoded[6] ^= 0xFF; // corrupt a byte
        let err = ExtensibleArrayHeader::decode(&encoded, &ctx8()).unwrap_err();
        assert!(matches!(err, FormatError::ChecksumMismatch { .. }));
    }

    #[test]
    fn index_block_roundtrip() {
        let ndblk = compute_ndblk_addrs(4).unwrap();
        assert_eq!(ndblk, 6);

        let mut iblk = ExtensibleArrayIndexBlock::new(0x500, 4, ndblk, 0);
        iblk.elements[0] = 0x1000;
        iblk.elements[1] = 0x2000;
        iblk.dblk_addrs[0] = 0x3000;

        let encoded = iblk.encode(&ctx8());
        assert_eq!(encoded.len(), iblk.encoded_size(&ctx8()));
        assert_eq!(&encoded[..4], b"EAIB");

        let decoded = ExtensibleArrayIndexBlock::decode(&encoded, &ctx8(), 4, ndblk, 0).unwrap();
        assert_eq!(decoded, iblk);
    }

    #[test]
    fn index_block_roundtrip_ctx4() {
        let iblk = ExtensibleArrayIndexBlock::new(0x300, 4, 6, 0);
        let encoded = iblk.encode(&ctx4());
        let decoded = ExtensibleArrayIndexBlock::decode(&encoded, &ctx4(), 4, 6, 0).unwrap();
        assert_eq!(decoded, iblk);
    }

    #[test]
    fn index_block_bad_checksum() {
        let iblk = ExtensibleArrayIndexBlock::new(0x500, 4, 6, 0);
        let mut encoded = iblk.encode(&ctx8());
        encoded[8] ^= 0xFF;
        let err = ExtensibleArrayIndexBlock::decode(&encoded, &ctx8(), 4, 6, 0).unwrap_err();
        assert!(matches!(err, FormatError::ChecksumMismatch { .. }));
    }

    #[test]
    fn data_block_roundtrip() {
        let mut dblk = ExtensibleArrayDataBlock::new(0x500, 4, 16);
        dblk.elements[0] = 0xA000;
        dblk.elements[5] = 0xB000;

        let encoded = dblk.encode(&ctx8(), 32);
        assert_eq!(encoded.len(), dblk.encoded_size(&ctx8(), 32));
        assert_eq!(&encoded[..4], b"EADB");

        let decoded = ExtensibleArrayDataBlock::decode(&encoded, &ctx8(), 32, 16).unwrap();
        assert_eq!(decoded, dblk);
    }

    #[test]
    fn data_block_offset_size() {
        assert_eq!(ExtensibleArrayDataBlock::block_offset_size(8), 1);
        assert_eq!(ExtensibleArrayDataBlock::block_offset_size(16), 2);
        assert_eq!(ExtensibleArrayDataBlock::block_offset_size(32), 4);
        assert_eq!(ExtensibleArrayDataBlock::block_offset_size(0), 1);
    }

    #[test]
    fn compute_ndblk_addrs_default() {
        // sup_blk_min_data_ptrs=4 => ndblk=6
        assert_eq!(compute_ndblk_addrs(4).unwrap(), 6);
        assert_eq!(compute_ndblk_addrs(2).unwrap(), 2);
        assert!(compute_ndblk_addrs(0).is_err());
    }

    #[test]
    fn compute_nsblk_addrs_default() {
        // Default params: idx_blk_elmts=4, data_blk_min_elmts=16,
        // sup_blk_min_data_ptrs=4, max_nelmts_bits=32
        // Should give nsblk_addrs=25 (matching HDF5 library)
        assert_eq!(compute_nsblk_addrs(4, 16, 4, 32).unwrap(), 25);
    }

    #[test]
    fn ea_geometry_rejects_malformed_params() {
        // data_blk_min_elmts not a power of two.
        assert!(EaGeometry::new(4, 17, 4, 32, 10).is_err());
        // data_blk_min_elmts zero.
        assert!(EaGeometry::new(4, 0, 4, 32, 10).is_err());
        // sup_blk_min_data_ptrs zero.
        assert!(EaGeometry::new(4, 16, 0, 32, 10).is_err());
        // sup_blk_min_data_ptrs not a power of two.
        assert!(EaGeometry::new(4, 16, 3, 32, 10).is_err());
        // max_nelmts_bits smaller than log2(data_blk_min_elmts).
        assert!(EaGeometry::new(4, 16, 4, 3, 10).is_err());
        // Well-formed default params still succeed.
        assert!(EaGeometry::new(4, 16, 4, 32, 10).is_ok());
    }

    #[test]
    fn ea_locate_rejects_out_of_capacity_index() {
        let g = EaGeometry::new(4, 16, 4, 32, 10).unwrap();
        // 2^32 elements is the capacity; an index past it must error, not panic.
        assert!(g.locate(u64::MAX).is_err());
    }

    #[test]
    fn ea_geometry_matches_libhdf5() {
        // Verified against an h5py/libhdf5-produced EA file (/tmp/ea_ref.h5).
        let g = EaGeometry::new(4, 16, 4, 32, 10).unwrap();
        assert_eq!(g.sblk.len(), 29, "nsblks");
        assert_eq!(g.iblock_nsblks, 4);
        assert_eq!(g.ndblk_addrs, 6);
        assert_eq!(g.nsblk_addrs, 25);
        // (ndblks, dblk_nelmts, start_idx, start_dblk) for the first 5 sblks.
        let expect = [
            (1u64, 16u64, 0u64, 0u64),
            (1, 32, 16, 1),
            (2, 32, 48, 2),
            (2, 64, 112, 4),
            (4, 64, 240, 6),
        ];
        for (u, &(nd, dn, si, sd)) in expect.iter().enumerate() {
            let s = g.sblk[u];
            assert_eq!(
                (s.ndblks, s.dblk_nelmts, s.start_idx, s.start_dblk),
                (nd, dn, si, sd),
                "super block {}",
                u
            );
        }
        // chunk 4 (e=0): super block 0, direct data block 0, block_offset 0.
        match g.locate(4).unwrap() {
            EaLoc::Dblk(l) => {
                assert_eq!(l.sblk_idx, 0);
                assert!(matches!(l.path, EaDblkPath::Direct { idx: 0 }));
                assert_eq!(l.dblk_block_offset, 0);
            }
            _ => panic!("expected data block"),
        }
        // chunk 20 (e=16): super block 1, direct data block 1, block_offset 48.
        match g.locate(20).unwrap() {
            EaLoc::Dblk(l) => {
                assert!(matches!(l.path, EaDblkPath::Direct { idx: 1 }));
                assert_eq!(l.dblk_block_offset, 48);
            }
            _ => panic!("expected data block"),
        }
        // chunk 244 (e=240): super block 4 -> reached via the index block's
        // super-block address array.
        match g.locate(244).unwrap() {
            EaLoc::Dblk(l) => {
                assert_eq!(l.sblk_idx, 4);
                match l.path {
                    EaDblkPath::ViaSblk {
                        sblk_off,
                        local_dblk,
                        sblk_block_offset,
                        ..
                    } => assert_eq!((sblk_off, local_dblk, sblk_block_offset), (0, 0, 240)),
                    _ => panic!("expected super-block path"),
                }
            }
            _ => panic!("expected data block"),
        }
    }
}
