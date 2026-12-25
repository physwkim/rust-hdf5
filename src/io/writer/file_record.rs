//! A chunk's record in the file's copy of its dataset's index, set where it
//! is, so that a chunk written over its old block is found from then on
//! whether or not the index itself is written again.

use super::*;
use crate::format::bytes::{read_le_addr, read_le_uint};
use crate::format::checksum::checksum_metadata;
use crate::format::chunk_index::btree_v2::{find_record_place, Bt2Header};
use crate::format::{BlockReader, FormatError, FormatResult};

/// A chunk's record, with the part of the index the file has it in.
pub(super) struct FileRecord {
    /// Where `bytes` is in the file.
    pub(super) at: u64,
    pub(super) bytes: Vec<u8>,
    /// Whether `bytes` ends with the checksum of what is before it.
    summed: bool,
    addr: usize,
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
                (addr, len) if (addr, len) == (chunk.addr, chunk.nbytes) => OnFile::Record(record),
                (addr, _) if addr == chunk.addr => OnFile::Unknown,
                _ => OnFile::Nothing,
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
            size,
            size_len,
            mask: size + size_len,
        }
    }

    /// The address and the length of the block it names.
    fn block(&self, sizeof_addr: u8) -> (u64, u64) {
        let addr = read_le_addr(&self.bytes[self.addr..], usize::from(sizeof_addr));
        (addr, read_le_uint(&self.bytes[self.size..], self.size_len))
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
        put(self.size, &len.to_le_bytes()[..self.size_len]);
        put(self.mask, &mask.to_le_bytes());
        let from = self.addr.min(self.size);
        if !self.summed {
            return from..(self.addr + usize::from(sizeof_addr)).max(self.mask + 4);
        }
        let sum_at = self.bytes.len() - 4;
        let sum = checksum_metadata(&self.bytes[..sum_at]);
        self.bytes[sum_at..].copy_from_slice(&sum.to_le_bytes());
        from..self.bytes.len()
    }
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
                    size: 0,
                    size_len: 4,
                    mask: 4,
                }));
            }
            Ok(None)
        };
        OnFile::of(chunk, self.ctx.sizeof_addr, find())
    }

    /// The record of the filtered single chunk `chunk` in the layout message
    /// of the object header at `header`; `layout` is that message as of now.
    pub(super) fn layout_record(
        &self,
        chunk: ChunkRecord,
        header: u64,
        layout: &DataLayoutMessage,
    ) -> OnFile {
        let blocks = self.on_disk.lock().get(&header).map(|h| h.blocks.clone());
        let Some(blocks) = blocks else {
            // One the reopen left as it was has a record nobody kept a place of.
            return match self.opened_kept_headers.lock().contains(&header) {
                true => OnFile::Unknown,
                false => OnFile::Nothing,
            };
        };
        let sa = usize::from(self.ctx.sizeof_addr);
        let ss = usize::from(self.ctx.sizeof_size);
        // The message ends with the stored size, the mask and the address.
        let mut head = layout.encode(&self.ctx);
        let record_len = ss + 4 + sa;
        head.truncate(head.len() - record_len);
        let mut found = None;
        for (at, len) in blocks {
            let Ok(bytes) = self.handle.read_on_file(at, len) else {
                return OnFile::Unknown;
            };
            let mut places = (bytes.windows(head.len() + record_len).enumerate())
                .filter(|(_, bytes)| bytes.starts_with(&head))
                .map(|(place, _)| place + head.len());
            let Some(size) = places.next() else {
                continue;
            };
            // Which of two is the message cannot be told by its bytes.
            if places.next().is_some() || found.is_some() {
                return OnFile::Unknown;
            }
            found = Some(FileRecord {
                at,
                summed: has_checksum(&bytes),
                bytes,
                addr: size + ss + 4,
                size,
                size_len: ss,
                mask: size + ss,
            });
        }
        match found {
            Some(record) => OnFile::of(chunk, self.ctx.sizeof_addr, Ok(Some(record))),
            None => OnFile::Unknown,
        }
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
