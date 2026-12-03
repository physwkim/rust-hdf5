//! A shared-message index already in the file, changed one message at a time.
//!
//! [`crate::format::sohm_write`] lays a table out whole for a file this
//! session creates; a file a reopen found keeps the table it has, and libhdf5
//! changes that table only in `H5SM_try_share` (H5SM.c:1041) and
//! `H5SM_delete` (H5SM.c:1522): a record is added, its count changes, or it
//! goes, and the index and heap around it stay where they are. This is the
//! index side of those two: the records, the heap holding their bodies, and
//! the list or B-tree the records are written back as.

use std::cmp::Ordering;
use std::collections::HashMap;

use crate::format::chunk_index::btree_v2::{
    build_index, collect_btree_v2_extents, collect_btree_v2_records, Bt2Header,
};
use crate::format::fractal_heap::HeapParams;
use crate::format::fractal_heap_write::{HeapBlock, HeapUpdate};
use crate::format::sohm::{
    decode_list, encode_list, list_size, message_hash, record_size, SohmIndexHeader, SohmRecord,
    SohmRecordLocation, BT2_TYPE_SOHM_INDEX, SOHM_B2_NODE_SIZE, SOHM_HEAP_ID_LEN, SOHM_INDEX_BTREE,
    SOHM_INDEX_LIST,
};
use crate::format::{BlockReader, FormatContext, FormatError, FormatResult, UNDEF_ADDR};

/// Where to read the body of a record kept in an object header: the class,
/// the header's address and the message's index among that class's messages.
pub type HeaderBody<'a> = dyn FnMut(u16, u64, u16) -> FormatResult<Vec<u8>> + 'a;

/// One index of a table a reopen found, with the changes made to it.
pub struct FoundIndex {
    /// The index header, as found until [`finish`](Self::finish) says what
    /// it became.
    header: SohmIndexHeader,
    /// The records, in list order with a hole where one was taken out
    /// (`H5SM_NO_LOC`), or in the order a B-tree index holds them.
    records: Vec<Option<SohmRecord>>,
    /// The heap the bodies are in; `None` until an index with none takes one.
    heap: Option<HeapUpdate>,
    /// The list block, or the B-tree's header and nodes, as found.
    index_extents: Vec<(u64, u64)>,
    /// The body of each record [`push_in_header`](Self::push_in_header)
    /// added, by position: its header is not written yet.
    pushed: HashMap<usize, Vec<u8>>,
    changed: bool,
}

/// What a changed index writes, and gives back.
pub struct IndexWrite {
    /// The index header the master table now holds.
    pub header: SohmIndexHeader,
    /// Blocks to write.
    pub writes: Vec<HeapBlock>,
    /// Extents no longer the index's.
    pub frees: Vec<(u64, u64)>,
}

impl FoundIndex {
    /// The index `header` names, read from the file.
    pub fn open<R: BlockReader>(
        header: &SohmIndexHeader,
        ctx: &FormatContext,
        reader: &mut R,
    ) -> FormatResult<Self> {
        let mut records = Vec::new();
        let mut index_extents = Vec::new();
        if header.index_addr != UNDEF_ADDR {
            if header.index_type == SOHM_INDEX_LIST {
                let len = list_size(ctx, header.list_max) as u64;
                let buf = reader.read_block(header.index_addr, len)?;
                records = decode_list(&buf, ctx, usize::from(header.num_messages))?
                    .into_iter()
                    .map(Some)
                    .collect();
                index_extents.push((header.index_addr, len));
            } else {
                let buf = reader.read_block(header.index_addr, Bt2Header::disk_size(ctx) as u64)?;
                let bt2 = Bt2Header::decode(&buf, ctx)?;
                let raw = collect_btree_v2_records(&bt2, ctx, reader)?;
                records = raw
                    .chunks_exact(record_size(ctx))
                    .map(|r| SohmRecord::decode(r, ctx).map(Some))
                    .collect::<FormatResult<_>>()?;
                index_extents = collect_btree_v2_extents(header.index_addr, ctx, reader)?;
            }
        }
        let heap = match header.heap_addr {
            UNDEF_ADDR => None,
            addr => Some(HeapUpdate::open(addr, ctx, reader)?),
        };
        Ok(Self {
            header: header.clone(),
            records,
            heap,
            index_extents,
            pushed: HashMap::new(),
            changed: false,
        })
    }

    /// Every record, by position.
    pub fn records(&self) -> impl Iterator<Item = (usize, &SohmRecord)> {
        self.records
            .iter()
            .enumerate()
            .filter_map(|(at, r)| r.as_ref().map(|r| (at, r)))
    }

    /// The record at `at`.
    pub fn record(&self, at: usize) -> Option<&SohmRecord> {
        self.records.get(at).and_then(Option::as_ref)
    }

    /// The record whose body is the heap object `id`.
    pub fn find_heap_id(&self, id: &[u8; SOHM_HEAP_ID_LEN]) -> Option<usize> {
        self.records().find_map(|(at, r)| match r.location {
            SohmRecordLocation::InHeap { heap_id, .. } if heap_id == *id => Some(at),
            _ => None,
        })
    }

    /// The record the index held naming message `index` of class `msg_type`
    /// in the header at `oh_addr`, matched by location as
    /// `H5SM__message_compare` does first (H5SMmessage.c:166).
    pub fn find_in_header(&self, msg_type: u16, oh_addr: u64, index: u16) -> Option<usize> {
        self.records().find_map(|(at, r)| match r.location {
            SohmRecordLocation::InObjectHeader {
                msg_type: t,
                index: i,
                oh_addr: a,
            } if t == msg_type && a == oh_addr && i == index && !self.pushed.contains_key(&at) => {
                Some(at)
            }
            _ => None,
        })
    }

    /// The record holding `body` of class `msg_type`, as `H5SM__find_in_list`
    /// finds one: its hash, then the bytes it names.
    pub fn find_body<R: BlockReader>(
        &self,
        msg_type: u16,
        body: &[u8],
        reader: &mut R,
        header_body: &mut HeaderBody<'_>,
    ) -> FormatResult<Option<usize>> {
        let hash = message_hash(body, msg_type);
        for (at, record) in self.records() {
            if record.hash != hash {
                continue;
            }
            let same = match record.location {
                SohmRecordLocation::InHeap { heap_id, .. } => {
                    self.heap_object(&heap_id, reader)? == body
                }
                SohmRecordLocation::InObjectHeader { msg_type: t, .. } => {
                    t == msg_type
                        && stored_matches(&self.record_body(at, reader, header_body)?, body)
                }
            };
            if same {
                return Ok(Some(at));
            }
        }
        Ok(None)
    }

    /// The record holding the body a header stores as `stored`: `stored`
    /// itself, or, from a version-1 header, `stored` less the zeros that pad
    /// it to eight bytes, which the record's hash does not cover.
    pub fn find_stored<R: BlockReader>(
        &self,
        msg_type: u16,
        stored: &[u8],
        reader: &mut R,
        header_body: &mut HeaderBody<'_>,
    ) -> FormatResult<Option<usize>> {
        let shortest = if stored.len().is_multiple_of(8) {
            stored.len().saturating_sub(7).max(1)
        } else {
            stored.len()
        };
        for len in (shortest..=stored.len()).rev() {
            if stored[len..].iter().any(|&b| b != 0) {
                break;
            }
            if let Some(at) = self.find_body(msg_type, &stored[..len], reader, header_body)? {
                return Ok(Some(at));
            }
        }
        Ok(None)
    }

    /// The body of the heap object `id`.
    pub fn heap_object<R: BlockReader>(
        &self,
        id: &[u8; SOHM_HEAP_ID_LEN],
        reader: &mut R,
    ) -> FormatResult<Vec<u8>> {
        let Some(heap) = &self.heap else {
            return Err(FormatError::InvalidData(
                "a shared-message record names a heap its index does not have".into(),
            ));
        };
        heap.object(id, reader)
    }

    /// Put `body` in the index's heap, making the heap if the index has none
    /// (`H5SM__create_index`, H5SM.c:441), and return its heap ID.
    pub fn insert_body(
        &mut self,
        body: Vec<u8>,
        ctx: &FormatContext,
    ) -> FormatResult<[u8; SOHM_HEAP_ID_LEN]> {
        self.changed = true;
        let heap = self
            .heap
            .get_or_insert_with(|| HeapUpdate::create(&HeapParams::object_header(), ctx));
        let id = heap.insert(body)?;
        id.as_slice().try_into().map_err(|_| {
            FormatError::InvalidData(format!(
                "shared-message heap gave a {}-byte ID, not {SOHM_HEAP_ID_LEN}",
                id.len()
            ))
        })
    }

    /// Add `record` in the first free list position, as `H5SM__write_mesg`
    /// does (H5SM.c:1445-1458), and return where it went.
    pub fn push(&mut self, record: SohmRecord) -> usize {
        self.changed = true;
        match self.records.iter().position(Option::is_none) {
            Some(at) => {
                self.records[at] = Some(record);
                at
            }
            None => {
                self.records.push(Some(record));
                self.records.len() - 1
            }
        }
    }

    /// Add `record`, which names a message `body` in a header not written
    /// yet, as [`push`](Self::push) does.
    pub fn push_in_header(&mut self, record: SohmRecord, body: Vec<u8>) -> usize {
        let at = self.push(record);
        self.pushed.insert(at, body);
        at
    }

    /// Replace the record at `at`.
    pub fn set(&mut self, at: usize, record: SohmRecord) {
        self.changed = true;
        if matches!(record.location, SohmRecordLocation::InHeap { .. }) {
            self.pushed.remove(&at);
        }
        self.records[at] = Some(record);
    }

    /// Point each record the index held at a header in `moved` at the
    /// address that header moved to.
    pub fn rehome(&mut self, moved: &HashMap<u64, u64>) {
        for at in 0..self.records.len() {
            if self.pushed.contains_key(&at) {
                continue;
            }
            let Some(record) = self.records[at] else {
                continue;
            };
            if let SohmRecordLocation::InObjectHeader {
                msg_type,
                index,
                oh_addr,
            } = record.location
            {
                if let Some(&to) = moved.get(&oh_addr) {
                    self.set(
                        at,
                        SohmRecord {
                            location: SohmRecordLocation::InObjectHeader {
                                msg_type,
                                index,
                                oh_addr: to,
                            },
                            ..record
                        },
                    );
                }
            }
        }
    }

    /// Take the record at `at` out of the index, and its body out of the
    /// heap (H5SM.c:1826-1854).
    pub fn remove(&mut self, at: usize) -> FormatResult<()> {
        self.changed = true;
        self.pushed.remove(&at);
        let Some(record) = self.records[at].take() else {
            return Ok(());
        };
        if let SohmRecordLocation::InHeap { heap_id, .. } = record.location {
            match &mut self.heap {
                Some(heap) => heap.remove(&heap_id)?,
                None => {
                    return Err(FormatError::InvalidData(
                        "a shared-message record names a heap its index does not have".into(),
                    ))
                }
            }
        }
        Ok(())
    }

    /// Write the index back: emptied, it goes with its heap
    /// (`H5SM__delete_index`, H5SM.c:544); otherwise it is a list while its
    /// records fit `list_max` and a B-tree once they do not, back to a list
    /// below `btree_min` (`H5SM__convert_list_to_btree`, H5SM.c:682,
    /// `H5SM__convert_btree_to_list`, H5SM.c:824). `None` when nothing
    /// changed.
    pub fn finish<R: BlockReader>(
        mut self,
        ctx: &FormatContext,
        reader: &mut R,
        header_body: &mut HeaderBody<'_>,
        alloc: &mut dyn FnMut(u64) -> u64,
    ) -> FormatResult<Option<IndexWrite>> {
        if !self.changed {
            return Ok(None);
        }
        let live: Vec<SohmRecord> = self.records.iter().flatten().copied().collect();
        let mut header = self.header.clone();
        let mut writes = Vec::new();
        let mut frees = self.index_extents.clone();
        if live.is_empty() {
            if let Some(heap) = &self.heap {
                frees.extend(heap.extents()?);
            }
            if header.index_type == SOHM_INDEX_BTREE && header.btree_min > 0 {
                header.index_type = SOHM_INDEX_LIST;
            }
            header.index_addr = UNDEF_ADDR;
            header.heap_addr = UNDEF_ADDR;
            header.num_messages = 0;
            return Ok(Some(IndexWrite {
                header,
                writes,
                frees,
            }));
        }
        header.num_messages = u16::try_from(live.len()).map_err(|_| {
            FormatError::InvalidData(format!(
                "a shared-message index of {} records, more than its count field takes",
                live.len()
            ))
        })?;
        // The order matters only to a B-tree, and a B-tree compares bodies
        // only between records of one hash, so only those are read.
        let mut ordered = Vec::with_capacity(live.len());
        for (at, record) in self.records() {
            let tied = live.iter().filter(|r| r.hash == record.hash).count() > 1;
            let body = if tied {
                Some(self.record_body(at, reader, header_body)?)
            } else {
                None
            };
            ordered.push((*record, body));
        }
        if let Some(heap) = self.heap.take() {
            if let Some(write) = heap.finish(alloc)? {
                header.heap_addr = write.addr;
                writes.extend(write.writes);
                frees.extend(write.frees);
            }
        }
        let btree = match (header.index_addr, header.index_type) {
            (UNDEF_ADDR, _) => header.list_max == 0 || live.len() > usize::from(header.list_max),
            (_, SOHM_INDEX_LIST) => live.len() > usize::from(header.list_max),
            _ => live.len() >= usize::from(header.btree_min),
        };
        if btree {
            ordered.sort_by(|a, b| {
                a.0.hash
                    .cmp(&b.0.hash)
                    .then_with(|| body_order(a.1.as_deref(), b.1.as_deref()))
            });
            let mut image = Vec::with_capacity(ordered.len() * record_size(ctx));
            for (record, _) in &ordered {
                image.extend_from_slice(&record.encode(ctx));
            }
            let (addr, nodes) = build_index(
                BT2_TYPE_SOHM_INDEX,
                record_size(ctx) as u16,
                SOHM_B2_NODE_SIZE,
                &image,
                ctx,
                alloc,
            );
            writes.extend(nodes.into_iter().map(|(addr, image)| HeapBlock {
                addr,
                len: image.len() as u64,
                image,
            }));
            header.index_type = SOHM_INDEX_BTREE;
            header.index_addr = addr;
        } else {
            let len = list_size(ctx, header.list_max) as u64;
            let addr = match (header.index_addr, header.index_type) {
                (UNDEF_ADDR, _) | (_, SOHM_INDEX_BTREE) => alloc(len),
                (addr, _) => {
                    frees.retain(|&(a, _)| a != addr);
                    addr
                }
            };
            writes.push(HeapBlock {
                addr,
                len,
                image: encode_list(&live, ctx),
            });
            header.index_type = SOHM_INDEX_LIST;
            header.index_addr = addr;
        }
        Ok(Some(IndexWrite {
            header,
            writes,
            frees,
        }))
    }

    /// The body the record at `at` names.
    pub fn record_body<R: BlockReader>(
        &self,
        at: usize,
        reader: &mut R,
        header_body: &mut HeaderBody<'_>,
    ) -> FormatResult<Vec<u8>> {
        let Some(record) = self.record(at) else {
            return Err(FormatError::InvalidData(format!(
                "no shared-message record at position {at}"
            )));
        };
        match record.location {
            SohmRecordLocation::InHeap { heap_id, .. } => self.heap_object(&heap_id, reader),
            SohmRecordLocation::InObjectHeader {
                msg_type,
                index,
                oh_addr,
            } => match self.pushed.get(&at) {
                Some(body) => Ok(body.clone()),
                None => header_body(msg_type, oh_addr, index),
            },
        }
    }
}

/// Whether a message an object header stores is `body`: the same bytes, or,
/// in a version-1 header that pads each message to eight bytes, `body`
/// followed by its padding (`H5SM__compare_iter_op`).
fn stored_matches(stored: &[u8], body: &[u8]) -> bool {
    stored == body || (stored.len() == body.len().next_multiple_of(8) && stored.starts_with(body))
}

/// `H5SM__compare_cb`'s order between two bodies of one hash: the shorter
/// first, then by bytes (H5SMmessage.c:76).
fn body_order(a: Option<&[u8]>, b: Option<&[u8]>) -> Ordering {
    match (a, b) {
        (Some(a), Some(b)) => a.len().cmp(&b.len()).then_with(|| a.cmp(b)),
        _ => Ordering::Equal,
    }
}
