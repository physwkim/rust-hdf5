//! The last step of a close: what ends the file and fits a hole below moves
//! there. The file keeps no list of its holes, so one it is closed with is
//! lost to every later session.

use super::*;
use crate::format::free_space::SpacePolicy;
use std::ops::Range;

/// How many bytes of chunks a close moves at most for each byte of the holes
/// that takes out of the file.
const MOVED_PER_HOLE: u64 = 8;

/// How many bytes of chunks a close moves for a hole of any size.
const MOVED_FOR_ANY: u64 = 64 << 10;

/// How many chunks of a dataset, or runs of them, are kept in mind for that at
/// least.
const MOST_NOTED: usize = 1024;

/// Whether `holes` bytes are worth moving `moved` bytes of chunks.
fn pays(moved: u64, holes: u64) -> bool {
    moved <= MOVED_FOR_ANY.max(MOVED_PER_HOLE.saturating_mul(holes))
}

/// What a close may move of a dataset, whose index in the file is the one in
/// memory: the chunks that were stored last, with some that have been stored
/// anew or are gone, and the nodes of a v2 B-tree.
#[derive(Default)]
pub(super) struct Apart {
    runs: VecDeque<Run>,
    bytes: u64,
    /// Whether this session laid the tree.
    pub(super) tree: bool,
}

/// `count` chunks of `len` bytes each, stored one after the other from `addr`
/// on: `first` and, of an extensible array, the slots after it.
struct Run {
    first: Noted,
    count: u64,
    addr: u64,
    len: u64,
}

impl Run {
    /// Whether the chunk of `slot`, stored in `len` bytes at `addr`, is next.
    fn goes_on(&self, slot: u64, addr: u64, len: u64) -> bool {
        matches!(self.first, Noted::EaSlot(first) if first + self.count == slot)
            && self.len == len
            && self.addr + self.count * len == addr
    }

    /// Its chunks and their blocks, the last one first.
    fn into_chunks(self) -> impl Iterator<Item = (Noted, Range<u64>)> {
        (0..self.count).rev().map(move |i| {
            let addr = self.addr + i * self.len;
            let chunk = match &self.first {
                Noted::EaSlot(first) => Noted::EaSlot(first + i),
                Noted::Coords(coords) => Noted::Coords(coords.clone()),
            };
            (chunk, addr..addr + self.len)
        })
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Noted {
    EaSlot(u64),
    Coords(Vec<u64>),
}

/// One of them.
struct Movable {
    dataset: usize,
    chunk: Noted,
    block: Range<u64>,
}

impl Hdf5Writer {
    /// Note the chunk at `at`, stored in `len` bytes at `addr`, for the close
    /// to move.
    pub(super) fn note_apart(&self, ds: &DatasetCell, at: ChunkAt<'_>, addr: u64, len: u64) {
        // An array records an unfiltered chunk by its address alone, which is
        // never changed in place.
        let fixed = matches!(at, ChunkAt::Ea(_) | ChunkAt::FixedArray(_))
            && ds.lock().filter_pipeline.is_none();
        if self.swmr_active || len == 0 || fixed {
            return;
        }
        if let ChunkAt::Ea(slot) = at {
            let mut apart = ds.apart.lock();
            if let Some(run) = (apart.runs.back_mut()).filter(|run| run.goes_on(slot, addr, len)) {
                run.count += 1;
                apart.bytes += len;
                return;
            }
        }
        let first = match at {
            ChunkAt::Ea(slot) => Noted::EaSlot(slot),
            ChunkAt::FixedArray(c) | ChunkAt::BtreeV2(c) | ChunkAt::BtreeV1(c) => {
                Noted::Coords(c.to_vec())
            }
            ChunkAt::Single => Noted::Coords(vec![0; ds.lock().dataspace.dims.len()]),
            ChunkAt::Implicit(_) => return,
        };
        let mut apart = ds.apart.lock();
        apart.runs.push_back(Run {
            first,
            count: 1,
            addr,
            len,
        });
        apart.bytes += len;
        // What is kept becomes holes, that the last chunks may move into.
        while apart.runs.len() > MOST_NOTED && !pays(apart.bytes, ds.replaced.lock().bytes) {
            let Some(run) = apart.runs.pop_front() else {
                break;
            };
            apart.bytes -= run.count * run.len;
        }
    }

    /// Move chunks and v2 B-tree nodes from the end of the file, which has
    /// its headers, into the holes below, and end it where they ended. Each
    /// move leaves a whole file, so a refused one is the last and no error; a
    /// failed sync is one, which the kernel tells of once.
    pub(super) fn move_down(&mut self, sync: bool) -> IoResult<()> {
        let lists_holes = (self.free_space.as_deref()).is_some_and(|fs| fs.info.persist);
        if self.swmr_active
            || lists_holes
            || self.allocator.policy() != SpacePolicy::Aggr
            || !self.allocator.left_holes()
        {
            return Ok(());
        }
        self.allocator.join_holes();
        let Ok(mut chunks) = self.chunks_apart() else {
            return Ok(());
        };
        loop {
            let end = self.allocator.eof();
            let moved = (self.lower_chunks(&mut chunks))
                .and_then(|()| self.lower_nodes())
                .and_then(|()| self.slide_chunks(&mut chunks));
            if moved.is_err() || self.allocator.eof() >= end {
                break;
            }
        }
        let end = self.allocator.eof();
        if end >= self.file_end.stated() {
            return Ok(());
        }
        // The superblock may not end the file below a block a record in it
        // names.
        let settled = match sync {
            true => self.handle.sync_data(),
            false => self.handle.flush(),
        };
        if settled.is_err() || self.file_end.lower(&self.handle, end, false).is_err() {
            self.allocator.raise_eof(self.file_end.stated());
        }
        self.named_end.set(self.file_end.stated());
        Ok(settled?)
    }

    /// The chunks noted, by where they lie: no two at the same place, but some
    /// may be gone.
    fn chunks_apart(&self) -> IoResult<Vec<Movable>> {
        let holes = self.allocator.hole_ranges();
        let holes = holes.iter().map(|hole| hole.end - hole.start).sum();
        let mut found = Vec::new();
        for dataset in 0..self.dataset_count() {
            let ds = self.ds(dataset);
            let mut apart = ds.apart.lock();
            let runs = std::mem::take(&mut apart.runs);
            apart.bytes = 0;
            drop(apart);
            let (mut count, mut bytes) = (0, 0);
            let mut noted: Vec<_> = (runs.into_iter().rev())
                .flat_map(Run::into_chunks)
                .take_while(|(_, block)| {
                    count += 1;
                    bytes += block.end - block.start;
                    count <= MOST_NOTED || pays(bytes, holes)
                })
                .collect();
            noted.sort_by(|a, b| a.0.cmp(&b.0));
            noted.dedup_by(|a, b| a.0 == b.0);
            found.extend(noted.into_iter().map(|(chunk, block)| Movable {
                dataset,
                chunk,
                block,
            }));
        }
        found.sort_unstable_by_key(|chunk| chunk.block.start);
        let mut crossed = vec![false; found.len()];
        let mut last = 0;
        for i in 1..found.len() {
            if found[i].block.start < found[last].block.end {
                (crossed[last], crossed[i]) = (true, true);
            }
            if found[i].block.end > found[last].block.end {
                last = i;
            }
        }
        let mut chunks = Vec::with_capacity(found.len());
        for (chunk, crossed) in found.into_iter().zip(crossed) {
            if !crossed || self.where_indexed(&chunk)?.is_some() {
                chunks.push(chunk);
            }
        }
        Ok(chunks)
    }

    /// Move the last of `chunks` down for as long as it ends the file.
    fn lower_chunks(&self, chunks: &mut Vec<Movable>) -> IoResult<()> {
        while let Some(last) = chunks.last_mut() {
            let end = self.allocator.eof();
            if last.block.end > end {
                chunks.pop();
                continue;
            }
            if last.block.end < end || self.holes_for(last) == 0 {
                break;
            }
            match self.move_chunk(last, To::Hole)? {
                true => chunks.sort_unstable_by_key(|chunk| chunk.block.start),
                false => drop(chunks.pop()),
            }
        }
        Ok(())
    }

    /// Move the holes between those of `chunks` that end the file, or end where
    /// the v2 B-tree nodes that do begin, to its end: each chunk above one goes
    /// to the end and from there into the hole that has its old block too, and
    /// so do the nodes.
    fn slide_chunks(&mut self, chunks: &mut Vec<Movable>) -> IoResult<()> {
        let nodes = self.last_nodes();
        let lowest = loop {
            let (lowest, gains) = self.slide_from(chunks, &nodes);
            if !gains {
                return Ok(());
            }
            let mut gone = None;
            for (i, chunk) in chunks.iter().enumerate().skip(lowest) {
                if self.where_indexed(chunk)?.is_none() {
                    gone = Some(i);
                    break;
                }
            }
            match gone {
                Some(i) => drop(chunks.remove(i)),
                None => break lowest,
            }
        };
        for chunk in &mut chunks[lowest..] {
            if self.move_chunk(chunk, To::End)? && self.holes_for(chunk) > 0 {
                self.move_chunk(chunk, To::Hole)?;
            }
        }
        chunks.sort_unstable_by_key(|chunk| chunk.block.start);
        for dataset in 0..self.dataset_count() {
            if self.mark_nodes(dataset, nodes.start, None) > 0 {
                self.flush_index(dataset, false)?;
            }
        }
        self.lower_nodes()
    }

    /// The first of `chunks` that [`slide_chunks`](Self::slide_chunks) has to
    /// move for the holes that pay, and whether any do.
    fn slide_from(&self, chunks: &[Movable], nodes: &Range<u64>) -> (usize, bool) {
        let holes = self.allocator.hole_ranges();
        let mut below = holes.iter().rev().peekable();
        let (mut from, mut first) = (nodes.start, chunks.len());
        let (mut moved, mut gained) = (nodes.end - nodes.start, 0);
        let (mut lowest, mut gains) = (first, false);
        loop {
            if let Some(hole) = below.next_if(|hole| hole.end == from) {
                from = hole.start;
                gained += hole.end - hole.start;
                if moved > 0 && pays(moved, gained) {
                    (lowest, gains) = (first, true);
                }
            } else if first > 0 && chunks[first - 1].block.end >= from {
                first -= 1;
                let block = &chunks[first].block;
                if block.end == from {
                    from = block.start;
                    moved += block.end - block.start;
                }
            } else {
                return (lowest, gains);
            }
        }
    }

    /// How many chunks of the size of `chunk` the holes have room for.
    fn holes_for(&self, chunk: &Movable) -> usize {
        let len = chunk.block.end - chunk.block.start;
        self.allocator.holes_for(len, FreeSpaceClass::RawData)
    }

    /// The record of `chunk`, if the index has it where it was noted.
    fn where_indexed(
        &self,
        chunk: &Movable,
    ) -> IoResult<Option<(ChunkGeometry, Vec<u64>, ChunkRecord)>> {
        let geo = self.chunk_geometry(chunk.dataset)?;
        let coords = match &chunk.chunk {
            Noted::EaSlot(slot) => crate::io::chunk_grid::coords_of(
                &geo.dims,
                geo.max_dims.as_deref(),
                &geo.chunk_dims,
                *slot,
            )?,
            Noted::Coords(coords) => coords.clone(),
        };
        let record = self.indexed_chunk(chunk.dataset, &geo, &coords)?;
        let here = record
            .and_then(ChunkRecord::stored)
            .filter(|r| r.addr == chunk.block.start && r.addr + r.nbytes == chunk.block.end);
        Ok(here.map(|record| (geo, coords, record)))
    }

    /// Move `chunk`, and tell whether it did: not one that is gone.
    fn move_chunk(&self, chunk: &mut Movable, to: To) -> IoResult<bool> {
        let Some((geo, coords, record)) = self.where_indexed(chunk)? else {
            return Ok(false);
        };
        let bytes = self.handle.read_at(record.addr, record.nbytes)?;
        let addr = self.record_body(
            &self.ds(chunk.dataset),
            geo.place(&coords)?,
            ChunkBody::Move(&bytes, to),
            record.mask,
        )?;
        chunk.block = addr..addr + record.nbytes;
        Ok(addr != record.addr)
    }

    /// Lay the v2 B-tree nodes that end the file, with those above them in
    /// their trees, in the holes below.
    fn lower_nodes(&self) -> IoResult<()> {
        let from = self.last_nodes().start;
        for dataset in 0..self.dataset_count() {
            if self.mark_nodes(dataset, from, Some(&self.allocator)) > 0 {
                self.flush_index(dataset, false)?;
            }
        }
        Ok(())
    }

    /// Where the v2 B-tree nodes that end the file lie.
    fn last_nodes(&self) -> Range<u64> {
        let mut nodes = BTreeMap::new();
        for dataset in 0..self.dataset_count() {
            let ds = self.ds(dataset);
            if !ds.apart.lock().tree {
                continue;
            }
            let m = ds.lock();
            if let Some(bt2) = m.btree_v2.as_ref().and_then(IndexState::allocated) {
                let len = u64::from(bt2.index.node_size);
                nodes.extend(bt2.nodes.iter().map(|node| (node.addr + len, node.addr)));
            }
        }
        let end = self.allocator.eof();
        let mut start = end;
        while let Some(&addr) = nodes.get(&start) {
            start = addr;
        }
        start..end
    }

    /// Have the next flush of dataset `dataset`'s v2 B-tree give the nodes
    /// from `from` on another place, the last ones first and as many as `holes`
    /// has holes for, and return the bytes it lays.
    fn mark_nodes(&self, dataset: usize, from: u64, holes: Option<&FileAllocator>) -> u64 {
        let ds = self.ds(dataset);
        if !ds.apart.lock().tree {
            return 0;
        }
        let mut m = ds.lock();
        let Some(bt2) = m.btree_v2.as_mut().and_then(IndexState::allocated_mut) else {
            return 0;
        };
        let node_size = u64::from(bt2.index.node_size);
        let mut last: Vec<usize> = (0..bt2.nodes.len())
            .filter(|&i| bt2.nodes[i].addr >= from)
            .collect();
        let holes = holes.map_or(usize::MAX, |holes| {
            holes.holes_for(node_size, FreeSpaceClass::Metadata)
        });
        if last.is_empty() || holes == 0 {
            return 0;
        }
        let tree = bt2.index.build_tree(&self.ctx);
        if tree.nodes.len() != bt2.nodes.len() {
            return 0;
        }
        last.sort_unstable_by_key(|&i| std::cmp::Reverse(bt2.nodes[i].addr));
        // The nodes that move with the last `n`: those above name them.
        let moving = |n: usize| {
            let mut moves = vec![false; tree.nodes.len()];
            for &i in &last[..n] {
                moves[i] = true;
            }
            for (i, node) in tree.nodes.iter().enumerate() {
                moves[i] |= node.children.iter().any(|&child| moves[child]);
            }
            moves.iter().filter(|&&moves| moves).count()
        };
        let counts: Vec<usize> = (1..=last.len()).collect();
        let n = counts.partition_point(|&n| moving(n) <= holes);
        if n == 0 {
            return 0;
        }
        for &i in &last[..n] {
            // No node has this image, so its block is not kept.
            bt2.nodes[i].image.clear();
        }
        bt2.unflushed = true;
        moving(n) as u64 * node_size
    }
}
