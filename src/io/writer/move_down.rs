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

/// The version-1 B-tree of a dataset, and its nodes but for the root, which the
/// dataset's header names.
fn movable_v1(m: &DatasetInfo) -> Option<(&BtreeV1DatasetInfo, &[u64])> {
    let bt1 = m.btree_v1.as_ref()?;
    let (_, others) = bt1.node_addrs.split_last()?;
    Some((bt1, others))
}

/// What a close may move of a dataset, whose index in the file is the one in
/// memory: the chunks that were stored last, with some that have been stored
/// anew or are gone, and the nodes of a B-tree.
#[derive(Default)]
pub(super) struct Apart {
    runs: VecDeque<Run>,
    bytes: u64,
    /// Whether this session laid the tree.
    pub(super) tree: bool,
    /// Whether a sync the caller asked for has promised any of it.
    pub(super) promised: bool,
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

/// Where a close moves a chunk.
#[derive(Clone, Copy, PartialEq)]
enum To {
    /// The lowest hole that fits, if any does.
    Hole,
    /// The end of the file, whatever holes there are.
    End,
}

/// Another block with the bytes of a chunk, which the index at `at` is to name.
struct Copied {
    geo: ChunkGeometry,
    at: Vec<u64>,
    block: ChunkRecord,
}

/// The order in which a move reaches the disk: a name after the copy it names,
/// a copy after the names its block had. Without it a power cut in the close
/// can leave neither block of a chunk, though a sync had promised the chunk.
struct Turns {
    ordered: bool,
    /// What a sync has to follow before the other is written.
    last: Option<Wrote>,
}

#[derive(Clone, Copy, PartialEq)]
enum Wrote {
    Copy,
    Name,
}

impl Turns {
    fn before(&mut self, handle: &FileHandle, next: Wrote) -> IoResult<()> {
        if self.last.is_some_and(|last| last != next) {
            handle.sync_data()?;
            self.last = None;
        }
        if self.ordered {
            self.last = Some(next);
        }
        Ok(())
    }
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

    /// Move chunks and B-tree nodes from the end of the file, which has
    /// its headers, into the holes below, and end it where they ended. Each
    /// move leaves a whole file, so a refused one is the last and no error; a
    /// failed sync is one, which the kernel tells of once.
    pub(super) fn move_down(&mut self, sync: bool) -> IoResult<()> {
        let lists_holes = (self.free_space.as_deref()).is_some_and(|fs| fs.info.persist);
        if self.swmr_active
            || lists_holes
            || self.allocator.policy() != SpacePolicy::Aggr
            || !self.allocator.left_holes()
            // It writes over blocks this session let go of.
            || self.crash_safe
        {
            return Ok(());
        }
        self.allocator.join_holes();
        let Ok(mut chunks) = self.chunks_apart() else {
            return Ok(());
        };
        let promised = (0..self.dataset_count()).any(|i| self.ds(i).apart.lock().promised);
        let mut turns = Turns {
            ordered: sync && promised,
            last: (sync && self.headers_freed).then_some(Wrote::Name),
        };
        loop {
            let end = self.allocator.eof();
            let moved = (self.lower_chunks(&mut chunks, &mut turns))
                .and_then(|()| self.lower_nodes(&mut turns))
                .and_then(|()| self.slide_chunks(&mut chunks, &mut turns));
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
    fn lower_chunks(&self, chunks: &mut Vec<Movable>, turns: &mut Turns) -> IoResult<()> {
        let (mut moving, mut copies) = (Vec::new(), Vec::new());
        let mut copied = Ok(());
        while let Some(last) = chunks.last() {
            let eof = self.allocator.eof();
            if last.block.end < eof || (last.block.end == eof && self.holes_for(last) == 0) {
                break;
            }
            let copy = match last.block.end == eof {
                true => self.copy_chunk(last, To::Hole, turns),
                false => Ok(None),
            };
            match copy {
                Ok(copy) => {
                    let Some(last) = chunks.pop() else { break };
                    if let Some(copy) = copy {
                        // At the end of the file, which no copy goes to here,
                        // it is not taken again before the index is set.
                        self.release_chunk(&last.block);
                        moving.push(last);
                        copies.push(Some(copy));
                    }
                }
                Err(e) => {
                    copied = Err(e);
                    break;
                }
            }
        }
        let named = self.name_copies(&mut moving, copies, turns).1;
        // One that could not move has its old block.
        let ends = moving.iter().map(|chunk| chunk.block.end);
        self.allocator.raise_eof(ends.max().unwrap_or(0));
        chunks.append(&mut moving);
        chunks.sort_unstable_by_key(|chunk| chunk.block.start);
        copied.and(named)
    }

    /// Move the holes between those of `chunks` that end the file, or end where
    /// the B-tree nodes that do begin, to its end: each chunk above one goes
    /// to the end and from there into the hole that has its old block too, and
    /// so do the nodes.
    fn slide_chunks(&self, chunks: &mut Vec<Movable>, turns: &mut Turns) -> IoResult<()> {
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
        // A sync for all of them, not for each.
        let together = match turns.ordered {
            true => chunks.len().max(1),
            false => 1,
        };
        for chunks in chunks[lowest..].chunks_mut(together) {
            self.move_chunks(chunks, To::End, turns)?;
            self.move_chunks(chunks, To::Hole, turns)?;
        }
        chunks.sort_unstable_by_key(|chunk| chunk.block.start);
        for dataset in 0..self.dataset_count() {
            if self.mark_nodes(dataset, nodes.start, None) > 0 {
                self.lay_nodes(dataset, turns)?;
            }
        }
        self.lower_nodes(turns)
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

    /// Move `chunks`, without those that are gone and those no hole fits.
    fn move_chunks(&self, chunks: &mut [Movable], to: To, turns: &mut Turns) -> IoResult<()> {
        let mut copies = Vec::with_capacity(chunks.len());
        let mut copied = Ok(());
        for chunk in chunks.iter() {
            match self.copy_chunk(chunk, to, turns) {
                Ok(copy) => copies.push(copy),
                Err(e) => {
                    copied = Err(e);
                    break;
                }
            }
        }
        if copied.is_err() && to == To::End {
            self.drop_copies(copies.iter().flatten());
            return copied;
        }
        let (left, named) = self.name_copies(chunks, copies, turns);
        left.iter().for_each(|block| self.release_chunk(block));
        copied.and(named)
    }

    /// Copy `chunk`, unless it is gone or no hole fits.
    fn copy_chunk(&self, chunk: &Movable, to: To, turns: &mut Turns) -> IoResult<Option<Copied>> {
        let Some((geo, at, record)) = self.where_indexed(chunk)? else {
            return Ok(None);
        };
        let bytes = self.handle.read_at(record.addr, record.nbytes)?;
        turns.before(&self.handle, Wrote::Copy)?;
        let addr = match to {
            To::End => Some(self.allocator.allocate_end(record.nbytes)),
            To::Hole => (self.allocator).allocate_hole(record.nbytes, FreeSpaceClass::RawData),
        };
        let Some(addr) = addr else {
            return Ok(None);
        };
        let block = ChunkRecord { addr, ..record };
        let copy = Copied { geo, at, block };
        match self.write_new(addr, &bytes) {
            Ok(()) => Ok(Some(copy)),
            Err(e) => {
                self.drop_copies([&copy]);
                Err(e)
            }
        }
    }

    /// Have the index name the copies of `chunks`, up to the first one it
    /// cannot, and return the blocks they had.
    fn name_copies(
        &self,
        chunks: &mut [Movable],
        copies: Vec<Option<Copied>>,
        turns: &mut Turns,
    ) -> (Vec<Range<u64>>, IoResult<()>) {
        let mut left = Vec::with_capacity(chunks.len());
        let mut unnamed = Vec::new();
        let mut named = match copies.iter().any(Option::is_some) {
            true => self.names_next(turns),
            false => Ok(()),
        };
        for (chunk, copy) in chunks.iter_mut().zip(copies) {
            let Some(copy) = copy else { continue };
            if named.is_err() {
                unnamed.push(copy);
                continue;
            }
            let record = copy.block;
            let set = (copy.geo.place(&copy.at)).and_then(|at| {
                let ds = self.ds(chunk.dataset);
                self.record_body(&ds, at, ChunkBody::Copy(record), record.mask)
            });
            match set {
                Ok(addr) if addr == record.addr => {
                    let block = addr..addr + record.nbytes;
                    left.push(std::mem::replace(&mut chunk.block, block));
                }
                Ok(_) => {}
                Err(e) => named = Err(e),
            }
        }
        if named.is_err() {
            self.drop_copies(&unnamed);
        }
        (left, named)
    }

    /// Have the file ready to name what was copied.
    fn names_next(&self, turns: &mut Turns) -> IoResult<()> {
        self.settle_new_blocks()?;
        turns.before(&self.handle, Wrote::Name)
    }

    /// Give back copies nothing names, in one go: those still to be written
    /// are dropped from the last on, or a full disk would refuse them later.
    fn drop_copies<'c>(&self, copies: impl IntoIterator<Item = &'c Copied>) {
        let block = |copy: &Copied| (copy.block.addr, copy.block.nbytes, FreeSpaceClass::RawData);
        let blocks: Vec<_> = copies.into_iter().map(block).collect();
        self.give_back(&blocks);
    }

    /// Free the block a chunk had.
    fn release_chunk(&self, block: &Range<u64>) {
        let len = block.end - block.start;
        self.release_block(block.start, len, FreeSpaceClass::RawData);
    }

    /// Lay the B-tree nodes that end the file, with those above them in
    /// their trees, in the holes below.
    fn lower_nodes(&self, turns: &mut Turns) -> IoResult<()> {
        let from = self.last_nodes().start;
        for dataset in 0..self.dataset_count() {
            if self.mark_nodes(dataset, from, Some(&self.allocator)) > 0 {
                self.lay_nodes(dataset, turns)?;
            }
        }
        Ok(())
    }

    /// Write the nodes [`mark_nodes`](Self::mark_nodes) marked.
    fn lay_nodes(&self, dataset: usize, turns: &mut Turns) -> IoResult<()> {
        turns.before(&self.handle, Wrote::Copy)?;
        let ds = self.ds(dataset);
        let mut m = ds.lock();
        match m.btree_v2.as_mut().and_then(IndexState::allocated_mut) {
            Some(bt2) => self.lay_tree(&ds, bt2, || self.names_next(turns)),
            None => self.lay_tree_v1(&ds, &mut m, || self.names_next(turns)),
        }
    }

    /// Where the B-tree nodes that end the file lie.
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
            if let Some((bt1, others)) = movable_v1(&m) {
                let len = bt1.node_size(self.ctx.sizeof_addr);
                nodes.extend(others.iter().map(|&addr| (addr + len, addr)));
            }
        }
        let end = self.allocator.eof();
        let mut start = end;
        while let Some(&addr) = nodes.get(&start) {
            start = addr;
        }
        start..end
    }

    /// Have the next flush of dataset `dataset`'s B-tree give the nodes from
    /// `from` on another place, the last ones first and as many as `holes` has
    /// holes for, and return the bytes it lays. Of a version-1 B-tree all nodes
    /// move but the root, or none.
    fn mark_nodes(&self, dataset: usize, from: u64, holes: Option<&FileAllocator>) -> u64 {
        let ds = self.ds(dataset);
        if !ds.apart.lock().tree {
            return 0;
        }
        let mut m = ds.lock();
        let holes_for = |node_size| {
            holes.map_or(usize::MAX, |holes| {
                holes.holes_for(node_size, FreeSpaceClass::Metadata)
            })
        };
        if let Some((bt1, others)) = movable_v1(&m) {
            let node_size = bt1.node_size(self.ctx.sizeof_addr);
            let moves = others.iter().any(|&addr| addr >= from);
            return match moves && holes_for(node_size) >= others.len() {
                true => others.len() as u64 * node_size,
                false => 0,
            };
        }
        let Some(bt2) = m.btree_v2.as_mut().and_then(IndexState::allocated_mut) else {
            return 0;
        };
        let node_size = u64::from(bt2.index.node_size);
        let mut last: Vec<usize> = (0..bt2.nodes.len())
            .filter(|&i| bt2.nodes[i].addr >= from)
            .collect();
        let holes = holes_for(node_size);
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
