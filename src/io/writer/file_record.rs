//! A chunk's record in the file's copy of its dataset's index, set where it
//! is, so that a chunk written over its old block is found from then on
//! whether or not the index itself is written again.

use super::*;
use crate::format::bytes::{read_le_addr, read_le_uint};
use crate::format::checksum::checksum_metadata;
use crate::format::chunk_index::btree_v2::{find_record_place, Bt2Header};
use crate::format::object_header::find_message;
use crate::format::{BlockReader, FormatError, FormatResult};
use crate::io::object_header_io::read_object_header_with_blocks;

/// A chunk's record, with the part of the index the file has it in.
pub(super) struct FileRecord {
    /// Where `bytes` is in the file.
    pub(super) at: u64,
    pub(super) bytes: Vec<u8>,
    /// Whether `bytes` ends with the checksum of what is before it.
    summed: bool,
    addr: usize,
    /// `None` where every chunk has the same length and no filter.
    stored: Option<StoredForm>,
}

/// Where in a record the stored size and the filter mask are.
struct StoredForm {
    size: usize,
    size_len: usize,
    mask: usize,
}

/// What the file's copy of an index has for one chunk.
pub(super) enum OnFile {
    /// No record of the chunk's block: nothing in the file leads there.
    Nothing,
    Record(FileRecord),
    /// It cannot be told, or not be set by itself.
    Unknown,
}

impl OnFile {
    /// What the record `read` of the file says of the chunk now recorded as
    /// `chunk`.
    fn of(chunk: ChunkRecord, sizeof_addr: u8, read: IoResult<Option<FileRecord>>) -> Self {
        let Ok(read) = read else {
            return OnFile::Unknown;
        };
        match read {
            Some(record) => match record.block(sizeof_addr) {
                (addr, _) if addr != chunk.addr => OnFile::Nothing,
                (_, len) if len.is_none_or(|len| len == chunk.nbytes) => OnFile::Record(record),
                _ => OnFile::Unknown,
            },
            None => OnFile::Nothing,
        }
    }

    pub(super) fn record(self) -> Option<FileRecord> {
        match self {
            OnFile::Record(record) => Some(record),
            OnFile::Nothing | OnFile::Unknown => None,
        }
    }
}

impl FileRecord {
    /// The record at `at` of an array or v2 B-tree block: address, stored
    /// size in `size_len` bytes, filter mask.
    fn in_block(at: u64, bytes: Vec<u8>, entry: usize, sizeof_addr: u8, size_len: usize) -> Self {
        let size = entry + usize::from(sizeof_addr);
        FileRecord {
            at,
            bytes,
            summed: true,
            addr: entry,
            stored: Some(StoredForm {
                size,
                size_len,
                mask: size + size_len,
            }),
        }
    }

    /// The address and, where it has it, the length of the block it names.
    fn block(&self, sizeof_addr: u8) -> (u64, Option<u64>) {
        let addr = read_le_addr(&self.bytes[self.addr..], usize::from(sizeof_addr));
        let len = |form: &StoredForm| read_le_uint(&self.bytes[form.size..], form.size_len);
        (addr, self.stored.as_ref().map(len))
    }

    fn mask(&self) -> u32 {
        let mask = |form: &StoredForm| read_le_uint(&self.bytes[form.mask..], 4) as u32;
        self.stored.as_ref().map_or(0, mask)
    }

    /// Have it name the `len` bytes at `addr`, stored under `mask`. Returns
    /// what changed of `bytes`.
    pub(super) fn set(
        &mut self,
        addr: u64,
        len: u64,
        mask: u32,
        sizeof_addr: u8,
    ) -> std::ops::Range<usize> {
        let mut put = |at: usize, bytes: &[u8]| {
            self.bytes[at..at + bytes.len()].copy_from_slice(bytes);
        };
        put(self.addr, &addr.to_le_bytes()[..usize::from(sizeof_addr)]);
        if let Some(form) = &self.stored {
            put(form.size, &len.to_le_bytes()[..form.size_len]);
            put(form.mask, &mask.to_le_bytes());
        }
        if self.summed {
            set_checksum(&mut self.bytes);
        }
        self.changes(sizeof_addr)
    }

    /// What [`set`](Self::set) changes of `bytes`.
    fn changes(&self, sizeof_addr: u8) -> std::ops::Range<usize> {
        let (mut from, mut to) = (self.addr, self.addr + usize::from(sizeof_addr));
        if let Some(form) = &self.stored {
            (from, to) = (from.min(form.size), to.max(form.mask + 4));
        }
        match self.summed {
            true => from..self.bytes.len(),
            false => from..to,
        }
    }
}

/// End `block` with the checksum of what is before that.
fn set_checksum(block: &mut [u8]) {
    let (summed, sum) = block.split_at_mut(block.len() - 4);
    sum.copy_from_slice(&checksum_metadata(summed).to_le_bytes());
}

/// Reads what the file has, as [`FileHandle::read_on_file`] does.
struct OnFileReader<'a>(&'a FileHandle);

impl BlockReader for OnFileReader<'_> {
    fn read_block(&mut self, offset: u64, len: u64) -> FormatResult<Vec<u8>> {
        (self.0.read_on_file(offset, len))
            .map_err(|e| FormatError::InvalidData(format!("block at {offset}: {e}")))
    }
}

impl Hdf5Writer {
    /// The record of `chunk` in the block at `addr` of an array index: the
    /// block's length with its checksum, and where in it the record starts.
    pub(super) fn array_record(
        &self,
        chunk: ChunkRecord,
        addr: u64,
        (len, entry): (usize, usize),
        size_len: usize,
    ) -> OnFile {
        if addr == UNDEF_ADDR {
            return OnFile::Nothing;
        }
        let sa = self.ctx.sizeof_addr;
        let read = self.handle.read_on_file(addr, len as u64);
        let read = read.map(|bytes| FileRecord::in_block(addr, bytes, entry, sa, size_len));
        OnFile::of(chunk, sa, read.map(Some).map_err(Into::into))
    }

    /// The record of `chunk`, at `coords` in the filtered v2 B-tree whose
    /// header is at `header`.
    pub(super) fn btree_v2_record(
        &self,
        chunk: ChunkRecord,
        header: u64,
        coords: &[u64],
        size_len: usize,
    ) -> OnFile {
        let ctx = &self.ctx;
        let sa = ctx.sizeof_addr;
        let key_at = usize::from(sa) + size_len + 4;
        let find = || -> IoResult<Option<FileRecord>> {
            let bytes = (self.handle).read_on_file(header, Bt2Header::disk_size(ctx) as u64)?;
            let tree = Bt2Header::decode(&bytes, ctx)?;
            let mut reader = OnFileReader(&self.handle);
            let place = find_record_place(&tree, ctx, &mut reader, |_, record| {
                let (key, _) = record.get(key_at..).unwrap_or_default().as_chunks();
                let key = key.iter().map(|at| u64::from_le_bytes(*at));
                Ok::<_, FormatError>(coords.iter().copied().cmp(key))
            })?;
            let Some(place) = place else {
                return Ok(None);
            };
            let bytes = (self.handle).read_on_file(place.node, place.used as u64)?;
            Ok(Some(FileRecord::in_block(
                place.node, bytes, place.at, sa, size_len,
            )))
        };
        OnFile::of(chunk, sa, find())
    }

    /// The record of `chunk`, at `coords` in the v1 B-tree rooted at `root`:
    /// a key and its child.
    pub(super) fn btree_v1_record(
        &self,
        chunk: ChunkRecord,
        root: u64,
        coords: &[u64],
        chunk_dims: &[u64],
    ) -> OnFile {
        let rank = chunk_dims.len();
        let sa = usize::from(self.ctx.sizeof_addr);
        let max_entries = self.btree_v1_config().chunk_max_entries();
        let node_size = self.btree_v1_config().chunk_btree_node_size(sa, rank);
        let key_size = 8 + (rank + 1) * 8;
        let find = || -> IoResult<Option<FileRecord>> {
            let mut addr = root;
            let mut below = None;
            while addr != UNDEF_ADDR {
                let bytes = self.handle.read_on_file(addr, node_size as u64)?;
                let node = ChunkBTreeV1Node::decode(&bytes, sa, rank, max_entries)?;
                check_child_level(node.level, below)?;
                let keys = node.keys.iter().take(node.children.len());
                // The last child that starts no later than the chunk.
                let order = |offsets: &[u64]| {
                    let at = offsets.iter().zip(chunk_dims);
                    let at = at.map(|(&offset, &dim)| offset.checked_div(dim).unwrap_or(0));
                    at.cmp(coords.iter().copied())
                };
                let within = keys
                    .take_while(|key| order(&key.offsets[..rank]).is_le())
                    .count();
                let Some(i) = within.checked_sub(1) else {
                    return Ok(None);
                };
                if node.level > 0 {
                    (addr, below) = (node.children[i], Some(node.level - 1));
                    continue;
                }
                if order(&node.keys[i].offsets[..rank]).is_ne() {
                    return Ok(None);
                }
                let key = 8 + 2 * sa + i * (key_size + sa);
                return Ok(Some(FileRecord {
                    at: addr + key as u64,
                    bytes: bytes[key..key + key_size + sa].to_vec(),
                    summed: false,
                    addr: key_size,
                    stored: Some(StoredForm {
                        size: 0,
                        size_len: 4,
                        mask: 4,
                    }),
                }));
            }
            Ok(None)
        };
        OnFile::of(chunk, self.ctx.sizeof_addr, find())
    }

    /// What the layout message in the file's header of the single-chunk
    /// dataset `m` says of the block `chunk`.
    pub(super) fn layout_record(&self, chunk: ChunkRecord, m: &DatasetInfo) -> OnFile {
        OnFile::of(chunk, self.ctx.sizeof_addr, self.layout_in_file(m))
    }

    /// The record of its chunk in the layout message of the header the file
    /// has of the single-chunk dataset `m`; `None` where it has no header.
    fn layout_in_file(&self, m: &DatasetInfo) -> IoResult<Option<FileRecord>> {
        let sa = usize::from(self.ctx.sizeof_addr);
        let ss = usize::from(self.ctx.sizeof_size);
        // The stored size and the mask of a filtered one, and the address.
        let form_len = m.filter_pipeline.as_ref().map_or(0, |_| ss + 4);
        let Some((at, bytes, record)) = self.layout_end_in_file(m, form_len + sa)? else {
            return Ok(None);
        };
        Ok(Some(FileRecord {
            at,
            summed: has_checksum(&bytes),
            bytes,
            addr: record + form_len,
            stored: (form_len > 0).then_some(StoredForm {
                size: record,
                size_len: ss,
                mask: record + ss,
            }),
        }))
    }

    /// The block of the header the file has of `m` with its layout message:
    /// where it is, its bytes, and where in them the last `len` bytes of the
    /// message are; `None` where the file has no header of it.
    fn layout_end_in_file(
        &self,
        m: &DatasetInfo,
        len: usize,
    ) -> IoResult<Option<(u64, Vec<u8>, usize)>> {
        let header = m.obj_header_addr;
        let blocks = self.on_disk.lock().get(&header).map(|h| h.blocks.clone());
        let blocks = match blocks {
            Some(blocks) => blocks,
            // One the reopen left as it was.
            None if self.opened_kept_headers.lock().contains(&header) => {
                let meta = self.stab_meta();
                read_object_header_with_blocks(&self.handle, &meta, header)?.1
            }
            None => return Ok(None),
        };
        let mut chunks = (blocks.iter())
            .map(|&(at, len)| self.handle.read_on_file(at, len))
            .collect::<Result<Vec<_>, _>>()?;
        let head = m.layout_message().encode(&self.ctx);
        let head = &head[..head.len() - len];
        let place = find_message(&chunks, MSG_DATA_LAYOUT)
            .filter(|(chunk, body)| chunks[*chunk][body.clone()].starts_with(head));
        let Some((chunk, body)) = place else {
            return Err(crate::io::IoError::InvalidState(format!(
                "the header at {header} has another layout message"
            )));
        };
        let end = body.start + head.len();
        if body.end < end + len {
            return Err(FormatError::InvalidData("layout message cut short".into()).into());
        }
        Ok(Some((blocks[chunk].0, chunks.swap_remove(chunk), end)))
    }

    /// Whether `record` may be set where it is.
    pub(super) fn may_set(&self, record: &FileRecord) -> bool {
        let set = record.changes(self.ctx.sizeof_addr);
        self.may_write_over(record.at + set.start as u64, set.len() as u64)
    }

    /// Have the header the file has of the compact dataset `ds` hold the
    /// elements as they are now. Returns whether nothing in the file holds
    /// others.
    pub(super) fn store_compact(&self, ds: &DatasetCell) -> bool {
        let m = ds.lock();
        let Some(elements) = &m.compact else {
            return true;
        };
        let (at, mut bytes, start) = match self.layout_end_in_file(&m, elements.len()) {
            Ok(Some(found)) => found,
            Ok(None) => return true,
            Err(_) => return false,
        };
        let mut end = start + elements.len();
        if has_checksum(&bytes) {
            end = bytes.len();
        }
        let at = at + start as u64;
        if !self.may_write_over(at, (end - start) as u64) || self.settle_new_blocks().is_err() {
            return false;
        }
        let had = bytes[start..].to_vec();
        bytes[start..start + elements.len()].copy_from_slice(elements);
        if has_checksum(&bytes) {
            set_checksum(&mut bytes);
        }
        self.handle.fence();
        let written = self.handle.write_through(at, &bytes[start..end]);
        if written.is_err() {
            // Refused at once, so is this one.
            let _ = self.handle.write_through(at, &had[..end - start]);
        }
        written.is_ok()
    }

    /// Have the single-chunk dataset `m` name the block its header in the file
    /// names, as the one laid out next then does.
    pub(super) fn take_layout_record(&self, m: &mut DatasetInfo) -> IoResult<()> {
        let record = self.layout_in_file(m)?;
        let Some(sc) = &mut m.single_chunk else {
            return Ok(());
        };
        let (addr, len, mask) = match &record {
            Some(record) => {
                let (addr, len) = record.block(self.ctx.sizeof_addr);
                (addr, len.unwrap_or(sc.data_size), record.mask())
            }
            None => (UNDEF_ADDR, 0, 0),
        };
        (sc.data_addr, sc.nbytes, sc.filter_mask) = (addr, len, mask);
        self.dirty_header(m.obj_header_addr);
        Ok(())
    }

    /// Have the header the file has of `ds` name the block the single chunk
    /// has now. Returns whether nothing in the file names another.
    pub(super) fn set_layout_record(&self, ds: &DatasetCell) -> bool {
        let m = ds.lock();
        let Some(sc) = &m.single_chunk else {
            return true;
        };
        let sa = self.ctx.sizeof_addr;
        let mut record = match self.layout_in_file(&m) {
            Ok(Some(record)) => record,
            Ok(None) => return true,
            Err(_) => return false,
        };
        if record.block(sa).0 == sc.data_addr {
            return true;
        }
        if !self.may_set(&record)
            || (sc.data_addr != UNDEF_ADDR && self.settle_new_blocks().is_err())
        {
            return false;
        }
        let had = record.bytes.clone();
        let set = record.set(sc.data_addr, sc.nbytes, sc.filter_mask, sa);
        let at = record.at + set.start as u64;
        let written = self.handle.write_through(at, &record.bytes[set.clone()]);
        if written.is_err() {
            // Refused at once, so is this one.
            let _ = self.handle.write_through(at, &had[set]);
        }
        written.is_ok()
    }
}

/// What `block` has outside `other`.
pub(super) fn outside(
    block: &std::ops::Range<u64>,
    other: &std::ops::Range<u64>,
) -> Vec<std::ops::Range<u64>> {
    let below = block.start..block.end.min(other.start);
    let above = block.start.max(other.end)..block.end;
    let parts = [below, above].into_iter();
    parts.filter(|part| !part.is_empty()).collect()
}

/// Whether `block` of an object header ends with a checksum: every chunk of a
/// version-2 header does.
pub(super) fn has_checksum(block: &[u8]) -> bool {
    block.starts_with(b"OHDR") || block.starts_with(b"OCHK")
}
