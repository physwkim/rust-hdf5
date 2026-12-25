//! Fractal heap writer.
//!
//! Lays a set of objects out as a fractal heap and hands back the blocks to
//! write plus one heap ID per object. The heap is built whole, in one pass,
//! rather than grown insert by insert the way `H5HF_insert` does — every
//! caller here rewrites its object header from scratch anyway, so there is
//! nothing to grow into.
//!
//! Objects land in one of two places, exactly as `H5HF_insert` chooses:
//!
//! * below the header's `max_man_size`, packed into *managed* direct blocks
//!   whose sizes come from the doubling table;
//! * at or above it, written as a *huge* object in its own file allocation and
//!   indexed by the heap's huge-object v2 B-tree.
//!
//! ("Tiny" objects — those that fit inside the heap ID itself — are a third
//! case libhdf5 uses; this writer does not produce them, and none of its
//! readers require it to. A tiny object is a space optimisation, not a
//! different heap.)
//!
//! References: `H5HFcache.c` (`H5HF__cache_hdr_serialize`,
//! `H5HF__cache_dblock_*`, `H5HF__cache_iblock_serialize`), `H5HFdblock.c`
//! (`H5HF__man_dblock_create`), `H5HFhuge.c` (`H5HF__huge_insert`),
//! `H5HFbtree2.c` (`H5HF__huge_bt2_indir_encode`).

use crate::format::alloc::zeroed;
use crate::format::checksum::checksum_metadata;
use crate::format::chunk_index::btree_v2::{
    Bt2Tree, BT2_SPLIT_PERCENT, BT2_TYPE_FHEAP_HUGE_FILT_INDIR, BT2_TYPE_FHEAP_HUGE_INDIR,
};
use std::collections::HashMap;

use crate::format::chunk_index::btree_v2::collect_btree_v2_extents;
use crate::format::fractal_heap::{
    huge_object_records, indirect_nrows, walk_heap_blocks, FractalHeapHeader, HeapChild,
    HeapFilters, HeapId, HeapParams, ReadableBlocks, FHDB_SIGNATURE, FHIB_SIGNATURE,
};
use crate::format::free_space::FreeSpaceHeader;
use crate::format::{BlockReader, FormatContext, FormatError, FormatResult, UNDEF_ADDR};

/// Node size of the huge-object index (`H5HF_HUGE_BT2_NODE_SIZE`).
const HUGE_BT2_NODE_SIZE: u32 = 512;

/// Heap ID flag byte: current version, "managed" object
/// (`H5HF_ID_VERS_CURR | H5HF_ID_TYPE_MAN`).
const ID_FLAGS_MANAGED: u8 = 0x00;
/// Heap ID flag byte for a "huge" object.
const ID_FLAGS_HUGE: u8 = 0x10;

/// A block of bytes the caller must write at `addr`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeapBlock {
    /// File address the block was allocated at.
    pub addr: u64,
    /// Length of the allocation. Equal to `image.len()` for every block this
    /// writer emits; kept explicitly so a caller freeing the block later does
    /// not have to re-derive it.
    pub len: u64,
    /// The bytes to write there.
    pub image: Vec<u8>,
}

/// A laid-out heap: everything to write, and how to find what was written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltHeap {
    /// Address of the heap header — what an `Attribute Info` message names.
    pub header_addr: u64,
    /// Header, blocks, huge objects and index nodes, in write order.
    pub blocks: Vec<HeapBlock>,
    /// One heap ID per input object, in the order they were given.
    pub ids: Vec<Vec<u8>>,
}

/// A heap whose layout is settled but whose objects have not been written.
///
/// Every block has its address and every object its heap ID, and none of that
/// depends on what the objects contain — only on how long they are. The split
/// exists because a shared-message heap holds objects that name other objects
/// in the same heap by heap ID: `H5A__create` shares an attribute's datatype
/// and dataspace before `H5O__attr_create` shares the attribute itself
/// (H5Aint.c:375-377), so the attribute body that goes into the heap already
/// carries their IDs. A caller reads [`ids`](Self::ids), finishes its objects
/// against them, and hands the result to [`finish`](Self::finish).
///
/// Only an unfiltered heap can be planned: a filtered block is allocated at
/// the length its bytes compress to.
pub struct PlannedHeap {
    layout: Layout,
    ctx: FormatContext,
    header_addr: u64,
    placement: Placement,
}

/// Where every object goes in heap space, and the header describing it.
///
/// Nothing here depends on an object's bytes or on a file address: a managed
/// heap ID is a heap-space offset and a length, a huge one a counter.
struct Layout {
    header: FractalHeapHeader,
    lengths: Vec<usize>,
    ids: Vec<Vec<u8>>,
    built: Vec<DirectBlock>,
    /// Object indices, in placement order, each with the direct block it went
    /// into and the offset of its bytes in that block's object area.
    slots: Vec<(usize, usize, usize)>,
    overhead: usize,
    root: ManagedRoot,
    /// Huge objects by input index, in heap-ID order.
    huge: Vec<usize>,
}

/// What the header's doubling-table address names.
enum ManagedRoot {
    Empty,
    Direct,
    Indirect { rows: usize },
}

/// Where a layout's blocks went in the file.
///
/// The two halves keep their blocks apart because a built heap lists them in
/// the order libhdf5 writes them: the managed side's indirect blocks, then the
/// direct blocks, then the huge objects, then the huge index.
struct Placement {
    direct: Vec<u64>,
    huge: Vec<u64>,
    /// Indirect blocks: their content is addresses, not objects.
    managed_meta: Vec<HeapBlock>,
    /// The huge-object index, likewise.
    huge_meta: Vec<HeapBlock>,
}

/// A direct block or huge object as stored: its bytes and the filters it
/// skipped.
type Stored = (Vec<u8>, u32);

impl PlannedHeap {
    /// One heap ID per object, in the order the lengths were given.
    pub fn ids(&self) -> &[Vec<u8>] {
        &self.layout.ids
    }

    /// Address of the heap header — what an `Attribute Info` message or a
    /// shared-message index header names.
    pub fn header_addr(&self) -> u64 {
        self.header_addr
    }

    /// Write the objects into the layout this planned.
    ///
    /// Every object must still be the length it was planned at — the heap IDs
    /// already handed out record each object's length, so a different one
    /// would describe bytes that are not there.
    pub fn finish(self, objects: &[Vec<u8>]) -> FormatResult<BuiltHeap> {
        let lengths = &self.layout.lengths;
        if objects.len() != lengths.len() || objects.iter().zip(lengths).any(|(o, &n)| o.len() != n)
        {
            return Err(FormatError::InvalidData(
                "fractal heap objects do not match the lengths their layout was planned from"
                    .into(),
            ));
        }
        let direct = self
            .layout
            .direct_images(&self.ctx, self.header_addr, objects)?;
        let huge = self
            .layout
            .huge
            .iter()
            .map(|&i| objects[i].clone())
            .collect();
        Ok(self
            .layout
            .assemble(&self.ctx, self.header_addr, self.placement, direct, huge))
    }
}

/// Lay `objects` out as a fractal heap, run through `filters` when the heap
/// has a pipeline.
///
/// `alloc` allocates `len` bytes of file space and returns the address; it is
/// called once per block, header included, and the returned [`BuiltHeap`]
/// carries every allocation back so a caller that fails afterwards can free
/// them.
pub fn build_heap(
    params: &HeapParams,
    filters: Option<HeapFilters>,
    ctx: &FormatContext,
    objects: &[Vec<u8>],
    alloc: &mut dyn FnMut(u64) -> u64,
) -> FormatResult<BuiltHeap> {
    let lengths: Vec<usize> = objects.iter().map(Vec::len).collect();
    let mut layout = Layout::new(params, filters, ctx, &lengths)?;
    let header_addr = alloc(layout.header.encoded_size(ctx) as u64);

    let store = |image: Vec<u8>| -> FormatResult<Stored> {
        match &layout.header.io_filters {
            None => Ok((image, 0)),
            Some(f) => f.apply(&image),
        }
    };
    let direct = layout
        .direct_images(ctx, header_addr, objects)?
        .into_iter()
        .map(store)
        .collect::<FormatResult<Vec<_>>>()?;
    let huge = layout
        .huge
        .iter()
        .map(|&i| store(objects[i].clone()))
        .collect::<FormatResult<Vec<_>>>()?;

    let forms = |s: &[Stored]| -> Vec<(u64, u32)> {
        s.iter().map(|(b, mask)| (b.len() as u64, *mask)).collect()
    };
    let placement = layout.place(ctx, header_addr, &forms(&direct), &forms(&huge), alloc);
    let bytes = |s: Vec<Stored>| s.into_iter().map(|(b, _)| b).collect();
    Ok(layout.assemble(ctx, header_addr, placement, bytes(direct), bytes(huge)))
}

/// Decide where objects of these `lengths` would go, without needing them.
///
/// The half of [`build_heap`] that takes the file space; see [`PlannedHeap`]
/// for why a caller ever wants the two halves apart.
pub fn plan_heap(
    params: &HeapParams,
    ctx: &FormatContext,
    lengths: &[usize],
    alloc: &mut dyn FnMut(u64) -> u64,
) -> FormatResult<PlannedHeap> {
    let mut layout = Layout::new(params, None, ctx, lengths)?;
    let header_addr = alloc(layout.header.encoded_size(ctx) as u64);
    let direct: Vec<(u64, u32)> = layout.built.iter().map(|b| (b.size, 0)).collect();
    let huge: Vec<(u64, u32)> = layout
        .huge
        .iter()
        .map(|&i| (lengths[i] as u64, 0))
        .collect();
    let placement = layout.place(ctx, header_addr, &direct, &huge, alloc);
    Ok(PlannedHeap {
        layout,
        ctx: *ctx,
        header_addr,
        placement,
    })
}

/// The state every heap-placement function writes through: the file context,
/// the heap header's own address (every block prefix names it), the
/// allocator, and the metadata blocks accumulated so far. Held together so
/// the recursive [`encode_indirect`](Self::encode_indirect) and
/// [`place_huge`](Self::place_huge) take only the header and what is being
/// placed — the shared build state stays on `self`, the way the v2 B-tree
/// record walk holds its constant state.
struct HeapBuilder<'a> {
    ctx: &'a FormatContext,
    header_addr: u64,
    alloc: &'a mut dyn FnMut(u64) -> u64,
    blocks: Vec<HeapBlock>,
    /// Indirect blocks already in the file, by heap offset and rows, which an
    /// indirect block of the same place and shape is written over.
    reuse: HashMap<(u64, usize), u64>,
}

/// Bytes a direct block spends before its object area
/// (`H5HF_MAN_ABS_DIRECT_OVERHEAD`).
fn direct_overhead(header: &FractalHeapHeader, ctx: &FormatContext) -> usize {
    4 + 1
        + ctx.sizeof_addr as usize
        + header.heap_off_size as usize
        + if header.checksum_dblocks { 4 } else { 0 }
}

/// One managed direct block under construction.
struct DirectBlock {
    /// Position in the row-major block sequence.
    seq: usize,
    /// Block size from the doubling table.
    size: u64,
    /// Heap-space offset of the block image.
    block_off: u64,
    /// Object bytes packed so far.
    used: usize,
}

/// Direct blocks reachable from an indirect block of `n` rows, for every `n`
/// the doubling table can produce.
///
/// A row past `max_direct_rows` holds child indirect blocks rather than direct
/// ones, and each child covers that row's block size with rows of its own
/// (`H5HF__dtable_size_to_rows`), so the count is recursive. Every child has
/// strictly fewer rows than the row that names it, which is what lets this be
/// filled in one ascending pass.
fn direct_block_counts(header: &FractalHeapHeader) -> Vec<usize> {
    let width = header.table_width as usize;
    let mut counts = Vec::with_capacity(header.row_block_size.len() + 1);
    counts.push(0);
    for row in 0..header.row_block_size.len() {
        let this_row = if row < header.max_direct_rows as usize {
            width
        } else {
            let child = indirect_nrows(header, header.row_block_size[row]) as usize;
            width * counts[child]
        };
        counts.push(counts[row] + this_row);
    }
    counts
}

/// Heap-space offset one past `nrows` rows of an indirect block, i.e. the span
/// such a block covers.
fn row_span(header: &FractalHeapHeader, nrows: usize) -> u64 {
    match header.row_block_off.get(nrows) {
        Some(&off) => off,
        None => {
            let last = header.row_block_off.len() - 1;
            header.row_block_off[last] + header.row_block_size[last] * header.table_width as u64
        }
    }
}

/// Size and heap offset of the `n`-th managed direct block, walking the rows
/// of the indirect block at `base_off` in heap-offset order and descending
/// into the indirect rows the way `H5HF__man_iter_next` does. `None` once the
/// sequence runs past what this block's rows address.
fn nth_direct_block(
    header: &FractalHeapHeader,
    counts: &[usize],
    base_off: u64,
    nrows: usize,
    mut n: usize,
) -> Option<(u64, u64)> {
    let width = header.table_width as usize;
    for row in 0..nrows.min(header.row_block_size.len()) {
        let size = header.row_block_size[row];
        let row_base = base_off + header.row_block_off[row];
        if row < header.max_direct_rows as usize {
            if n < width {
                return Some((size, row_base + size * n as u64));
            }
            n -= width;
        } else {
            let child_nrows = indirect_nrows(header, size) as usize;
            let per_child = counts[child_nrows];
            for col in 0..width {
                if n < per_child {
                    return nth_direct_block(
                        header,
                        counts,
                        row_base + size * col as u64,
                        child_nrows,
                        n,
                    );
                }
                n -= per_child;
            }
        }
    }
    None
}

impl Layout {
    fn new(
        params: &HeapParams,
        filters: Option<HeapFilters>,
        ctx: &FormatContext,
        lengths: &[usize],
    ) -> FormatResult<Self> {
        // Partition by the same rule as `H5HF_insert`: the size decides, not the
        // caller.
        let (managed, huge): (Vec<usize>, Vec<usize>) =
            (0..lengths.len()).partition(|&i| (lengths[i] as u64) <= params.max_man_size as u64);
        let mut layout = Self {
            header: FractalHeapHeader::new(params, filters, ctx),
            lengths: lengths.to_vec(),
            ids: vec![Vec::new(); lengths.len()],
            built: Vec::new(),
            slots: Vec::new(),
            overhead: 0,
            root: ManagedRoot::Empty,
            huge,
        };
        layout.lay_out_managed(ctx, &managed)?;
        layout.lay_out_huge();
        Ok(layout)
    }

    /// Pack the managed objects into direct blocks and record their heap IDs.
    fn lay_out_managed(&mut self, ctx: &FormatContext, managed: &[usize]) -> FormatResult<()> {
        if managed.is_empty() {
            return Ok(());
        }
        let header = &mut self.header;
        let overhead = direct_overhead(header, ctx);
        let counts = direct_block_counts(header);
        let root_rows = header.row_block_size.len();
        let mut built: Vec<DirectBlock> = Vec::new();
        // Which block each managed object went into, and where inside its object
        // area — the heap ID cannot be encoded until the block's own offset is
        // known, which it is from the start, so this is recorded as it goes.
        let mut placement: Vec<(usize, usize)> = Vec::with_capacity(managed.len());
        let mut cursor = 0usize;

        for &i in managed {
            let len = self.lengths[i];
            loop {
                let Some((size, block_off)) =
                    nth_direct_block(header, &counts, 0, root_rows, cursor)
                else {
                    return Err(FormatError::UnsupportedFeature(format!(
                        "fractal heap needs more than the {} bytes its {}-bit address space \
                         addresses",
                        row_span(header, root_rows),
                        header.max_heap_size_bits
                    )));
                };
                let capacity = size as usize - overhead;
                // A row whose blocks are too small for this object can never take
                // it; skip the row rather than allocating a block it will not fit.
                if len > capacity {
                    cursor += 1;
                    continue;
                }
                let last = built.len().wrapping_sub(1);
                match built.last().map(|b| (b.seq, b.used)) {
                    Some((seq, used)) if seq == cursor && used + len <= capacity => {
                        placement.push((last, used));
                        built[last].used += len;
                        break;
                    }
                    // The current block is full: move on to the next one, leaving
                    // its tail unused. `H5HF__man_insert` reaches the same layout
                    // whenever its free-space search comes up empty.
                    Some((seq, _)) if seq == cursor => {
                        cursor += 1;
                        continue;
                    }
                    _ => built.push(DirectBlock {
                        seq: cursor,
                        size,
                        block_off,
                        used: 0,
                    }),
                }
            }
        }

        let mut slots = Vec::with_capacity(managed.len());
        for (&i, &(bi, off)) in managed.iter().zip(&placement) {
            slots.push((i, bi, off));
            self.ids[i] = managed_id(
                header,
                built[bi].block_off + (overhead + off) as u64,
                self.lengths[i] as u64,
            );
        }

        let last = built.last().expect("a managed object built a block");
        if built.len() == 1 && last.block_off == 0 {
            header.curr_root_rows = 0;
            header.man_size = header.start_block_size;
            // libhdf5 leaves the iterator at zero while the root is a lone direct
            // block (`H5HF__hdr_reset_iter`), and only starts advancing it once a
            // root indirect block exists.
            header.man_iter_off = 0;
            self.root = ManagedRoot::Direct;
        } else {
            // The root needs whatever rows it takes to reach the last block used.
            // libhdf5 grows the root by doubling and can end up with more; either
            // is legal, because `curr_root_rows` is what a reader goes by.
            let end = last.block_off + last.size;
            let rows = (1..=root_rows)
                .find(|&r| row_span(header, r) >= end)
                .expect("the placement loop never runs past the addressable rows");
            header.curr_root_rows = rows as u16;
            header.man_size = row_span(header, rows);
            header.man_iter_off = end;
            self.root = ManagedRoot::Indirect { rows };
        }
        header.man_alloc_size = built.iter().map(|b| b.size).sum();
        header.man_nobjs = managed.len() as u64;
        // Every unused byte past the last object stays unused: this writer keeps
        // no free-space manager, so it claims no free space either rather than
        // advertising bytes nothing can hand out.
        header.total_man_free = 0;
        header.fs_addr = UNDEF_ADDR;

        self.built = built;
        self.slots = slots;
        self.overhead = overhead;
        Ok(())
    }

    /// Give each huge object its heap ID.
    fn lay_out_huge(&mut self) {
        let header = &mut self.header;
        // `H5HF__huge_new_id` pre-increments, so IDs start at 1 and 0 never
        // appears.
        for (n, &i) in self.huge.iter().enumerate() {
            let mut id = Vec::with_capacity(header.id_len as usize);
            id.push(ID_FLAGS_HUGE);
            id.extend_from_slice(&(n as u64 + 1).to_le_bytes()[..header.huge_id_size as usize]);
            id.resize(header.id_len as usize, 0);
            self.ids[i] = id;
            header.huge_size += self.lengths[i] as u64;
        }
        header.huge_nobjs = self.huge.len() as u64;
        header.huge_next_id = self.huge.len() as u64;
    }

    /// Every direct block's unfiltered image, objects in place and checksum
    /// stamped.
    fn direct_images(
        &self,
        ctx: &FormatContext,
        header_addr: u64,
        objects: &[Vec<u8>],
    ) -> FormatResult<Vec<Vec<u8>>> {
        let mut images: Vec<Vec<u8>> = self
            .built
            .iter()
            .map(|b| direct_prefix(&self.header, ctx, header_addr, b.block_off, b.size))
            .collect::<FormatResult<_>>()?;
        for &(object, bi, off) in &self.slots {
            let start = self.overhead + off;
            images[bi][start..start + objects[object].len()].copy_from_slice(&objects[object]);
        }
        for (image, b) in images.iter_mut().zip(&self.built) {
            finish_direct_block(&self.header, ctx, image, b.size as usize);
        }
        Ok(images)
    }

    /// Allocate every block at its stored length and fill in what names them:
    /// the indirect blocks, the huge index, and the header's own addresses.
    ///
    /// `direct` and `huge` give each direct block and huge object, in layout
    /// order, its stored length and filter mask.
    fn place(
        &mut self,
        ctx: &FormatContext,
        header_addr: u64,
        direct: &[(u64, u32)],
        huge: &[(u64, u32)],
        alloc: &mut dyn FnMut(u64) -> u64,
    ) -> Placement {
        let mut builder = HeapBuilder {
            ctx,
            header_addr,
            alloc,
            blocks: Vec::new(),
            reuse: HashMap::new(),
        };
        let direct_addrs: Vec<u64> = direct
            .iter()
            .map(|&(len, _)| (builder.alloc)(len))
            .collect();
        match self.root {
            ManagedRoot::Empty => {}
            ManagedRoot::Direct => {
                self.header.table_addr = direct_addrs[0];
                if let Some(f) = &mut self.header.io_filters {
                    (f.root_direct_size, f.root_filter_mask) = direct[0];
                }
            }
            ManagedRoot::Indirect { rows } => {
                let entries: HashMap<u64, DirectEntry> = self
                    .built
                    .iter()
                    .zip(&direct_addrs)
                    .zip(direct)
                    .map(|((b, &addr), &(len, mask))| {
                        (b.block_off, DirectEntry { addr, len, mask })
                    })
                    .collect();
                self.header.table_addr = builder.encode_indirect(&self.header, &entries, 0, rows);
            }
        }
        let managed_meta = std::mem::take(&mut builder.blocks);
        let huge_addrs = builder.place_huge(&mut self.header, &self.lengths, &self.huge, huge);
        Placement {
            direct: direct_addrs,
            huge: huge_addrs,
            managed_meta,
            huge_meta: builder.blocks,
        }
    }

    /// The header, then every block in write order, each at the address
    /// `placement` gave it.
    fn assemble(
        self,
        ctx: &FormatContext,
        header_addr: u64,
        placement: Placement,
        direct: Vec<Vec<u8>>,
        huge: Vec<Vec<u8>>,
    ) -> BuiltHeap {
        let image = self.header.encode(ctx);
        let mut blocks = vec![HeapBlock {
            addr: header_addr,
            len: image.len() as u64,
            image,
        }];
        blocks.extend(placement.managed_meta);
        for (image, addr) in direct
            .into_iter()
            .zip(placement.direct)
            .chain(huge.into_iter().zip(placement.huge))
        {
            blocks.push(HeapBlock {
                addr,
                len: image.len() as u64,
                image,
            });
        }
        blocks.extend(placement.huge_meta);
        BuiltHeap {
            header_addr,
            blocks,
            ids: self.ids,
        }
    }
}

/// A direct block as its parent indirect block names it.
#[derive(Clone, Copy)]
struct DirectEntry {
    addr: u64,
    /// Stored length; recorded only by a filtered heap.
    len: u64,
    mask: u32,
}

impl HeapBuilder<'_> {
    /// Encode the indirect block covering `base_off` with `nrows` rows,
    /// appending its image — and those of every child indirect block under
    /// it — to `self.blocks`. Returns its address.
    ///
    /// A row below `max_direct_rows` names direct blocks, which `entries`
    /// already places by heap offset; a row at or above it names child
    /// indirect blocks, each covering that row's block size, which this
    /// builds on the way past. An entry with nothing under it is
    /// `UNDEF_ADDR`, exactly as `H5HF__cache_iblock_serialize` writes an
    /// unallocated child, and in a filtered heap a direct entry also carries
    /// its block's stored length and filter mask, zero when unallocated.
    ///
    /// `header` and `entries` are constant for the whole recursion, so
    /// only `base_off` and `nrows` — what changes per level — are threaded
    /// through; the file context, header address, allocator and output blocks
    /// live on `self`.
    fn encode_indirect(
        &mut self,
        header: &FractalHeapHeader,
        entries: &HashMap<u64, DirectEntry>,
        base_off: u64,
        nrows: usize,
    ) -> u64 {
        let sa = self.ctx.sizeof_addr as usize;
        let ss = self.ctx.sizeof_size as usize;
        let filtered = header.io_filters.is_some();
        let width = header.table_width as usize;
        let entry_size = sa + if filtered { ss + 4 } else { 0 };
        let mut image = Vec::with_capacity(
            4 + 1 + sa + header.heap_off_size as usize + nrows * width * entry_size + 4,
        );
        image.extend_from_slice(&FHIB_SIGNATURE);
        image.push(0); // version
        image.extend_from_slice(&self.header_addr.to_le_bytes()[..sa]);
        image.extend_from_slice(&base_off.to_le_bytes()[..header.heap_off_size as usize]);
        for row in 0..nrows {
            let size = header.row_block_size[row];
            for col in 0..width {
                let off = base_off + header.row_block_off[row] + size * col as u64;
                if row < header.max_direct_rows as usize {
                    let e = entries.get(&off).copied().unwrap_or(DirectEntry {
                        addr: UNDEF_ADDR,
                        len: 0,
                        mask: 0,
                    });
                    image.extend_from_slice(&e.addr.to_le_bytes()[..sa]);
                    if filtered {
                        image.extend_from_slice(&e.len.to_le_bytes()[..ss]);
                        image.extend_from_slice(&e.mask.to_le_bytes());
                    }
                    continue;
                }
                let addr = if entries
                    .keys()
                    .any(|&b| b >= off && b < off.saturating_add(size))
                {
                    self.encode_indirect(
                        header,
                        entries,
                        off,
                        indirect_nrows(header, size) as usize,
                    )
                } else {
                    UNDEF_ADDR
                };
                image.extend_from_slice(&addr.to_le_bytes()[..sa]);
            }
        }
        let cksum = checksum_metadata(&image);
        image.extend_from_slice(&cksum.to_le_bytes());

        let len = image.len() as u64;
        let addr = match self.reuse.remove(&(base_off, nrows)) {
            Some(addr) => addr,
            None => (self.alloc)(len),
        };
        self.blocks.push(HeapBlock { addr, len, image });
        addr
    }

    /// Give each huge object its own allocation at its stored length, and
    /// index them by ID. Returns their addresses.
    ///
    /// A filtered heap's records carry the stored length, the filter mask and
    /// the object's own size (`H5HF_huge_bt2_filt_indir_rec_t`).
    fn place_huge(
        &mut self,
        header: &mut FractalHeapHeader,
        lengths: &[usize],
        huge: &[usize],
        stored: &[(u64, u32)],
    ) -> Vec<u64> {
        if huge.is_empty() {
            return Vec::new();
        }
        let sa = self.ctx.sizeof_addr as usize;
        let ss = self.ctx.sizeof_size as usize;
        let filtered = header.io_filters.is_some();
        let (tree_type, record_size) = if filtered {
            (BT2_TYPE_FHEAP_HUGE_FILT_INDIR, sa + ss + 4 + ss + ss)
        } else {
            (BT2_TYPE_FHEAP_HUGE_INDIR, sa + ss + ss)
        };

        // The B-tree orders records by ID, which layout order already gives.
        let mut addrs = Vec::with_capacity(huge.len());
        let mut records = Vec::with_capacity(huge.len() * record_size);
        for (n, (&i, &(len, mask))) in huge.iter().zip(stored).enumerate() {
            let addr = (self.alloc)(len);
            addrs.push(addr);
            records.extend_from_slice(&addr.to_le_bytes()[..sa]);
            records.extend_from_slice(&len.to_le_bytes()[..ss]);
            if filtered {
                records.extend_from_slice(&mask.to_le_bytes());
                records.extend_from_slice(&(lengths[i] as u64).to_le_bytes()[..ss]);
            }
            records.extend_from_slice(&(n as u64 + 1).to_le_bytes()[..ss]);
        }

        let bt2_addr = self.huge_index(tree_type, record_size, &records);
        header.huge_bt2_addr = bt2_addr;
        addrs
    }

    /// Index huge-object `records` — in ID order — and return the B-tree's
    /// header address.
    fn huge_index(&mut self, tree_type: u8, record_size: usize, records: &[u8]) -> u64 {
        let tree = Bt2Tree::build(
            tree_type,
            record_size as u16,
            HUGE_BT2_NODE_SIZE,
            self.ctx.sizeof_addr,
            BT2_SPLIT_PERCENT,
            records,
        );
        let bt2_addr = (self.alloc)(tree.header(UNDEF_ADDR).encoded_size(self.ctx) as u64);
        let node_addrs: Vec<u64> = tree
            .nodes
            .iter()
            .map(|_| (self.alloc)(tree.node_size as u64))
            .collect();
        for (image, &addr) in tree
            .encode(self.ctx, &node_addrs)
            .into_iter()
            .zip(&node_addrs)
        {
            self.blocks.push(HeapBlock {
                addr,
                len: tree.node_size as u64,
                image,
            });
        }
        let root_addr = node_addrs.last().copied().unwrap_or(UNDEF_ADDR);
        let image = tree.header(root_addr).encode(self.ctx);
        self.blocks.push(HeapBlock {
            addr: bt2_addr,
            len: image.len() as u64,
            image,
        });
        bt2_addr
    }
}

/// The fixed prefix of a direct block, zero-padded to its full size.
fn direct_prefix(
    header: &FractalHeapHeader,
    ctx: &FormatContext,
    header_addr: u64,
    block_off: u64,
    size: u64,
) -> FormatResult<Vec<u8>> {
    let sa = ctx.sizeof_addr as usize;
    let mut image = zeroed(size as usize)?;
    image[0..4].copy_from_slice(&FHDB_SIGNATURE);
    image[4] = 0; // version
    image[5..5 + sa].copy_from_slice(&header_addr.to_le_bytes()[..sa]);
    let off_at = 5 + sa;
    let off_size = header.heap_off_size as usize;
    image[off_at..off_at + off_size].copy_from_slice(&block_off.to_le_bytes()[..off_size]);
    Ok(image)
}

/// Stamp a direct block's checksum, once its objects are in place.
///
/// `H5HF__cache_dblock_verify_chksum` sums the *whole* block image with the
/// checksum field zeroed, so it has to be the last thing written.
fn finish_direct_block(
    header: &FractalHeapHeader,
    ctx: &FormatContext,
    image: &mut [u8],
    _size: usize,
) {
    if !header.checksum_dblocks {
        return;
    }
    let at = 4 + 1 + ctx.sizeof_addr as usize + header.heap_off_size as usize;
    let cksum = checksum_metadata(image);
    image[at..at + 4].copy_from_slice(&cksum.to_le_bytes());
}

/// A managed heap ID: flags, the object's heap-space offset, its length.
fn managed_id(header: &FractalHeapHeader, offset: u64, length: u64) -> Vec<u8> {
    let mut id = Vec::with_capacity(header.id_len as usize);
    id.push(ID_FLAGS_MANAGED);
    id.extend_from_slice(&offset.to_le_bytes()[..header.heap_off_size as usize]);
    id.extend_from_slice(&length.to_le_bytes()[..header.heap_len_size as usize]);
    id.resize(header.id_len as usize, 0);
    id
}

/// A fractal heap already in the file, changed the way `H5HF_insert`
/// (H5HF.c:312) and `H5HF_remove` (H5HF.c:690) change one.
///
/// The blocks the heap has stay where they are. A managed object goes into a
/// new direct block at the heap's "next block" iterator, where
/// `H5HF__man_dblock_new` (H5HFdblock.c:321) puts one when the heap's
/// free-space manager has no room for it, and the root grows as
/// `H5HF__man_iblock_root_create` and `H5HF__man_iblock_root_double`
/// (H5HFiblock.c:318, 465) grow it. The free-space manager is left as it is,
/// so every section it records is still free; what this leaves unused in a
/// new block, and what a removed object held, is space nothing records.
pub struct HeapUpdate {
    ctx: FormatContext,
    /// The header's address; `None` for a heap this update creates.
    addr: Option<u64>,
    /// The header as found, which every heap ID found in the heap parses
    /// against.
    found: FractalHeapHeader,
    header: FractalHeapHeader,
    blocks: ReadableBlocks,
    counts: Vec<usize>,
    overhead: usize,
    /// The next direct block the iterator names, in row-major order.
    cursor: usize,
    added: Vec<AddedBlock>,
    /// Every object this update inserted, by heap ID.
    pending: HashMap<Vec<u8>, Vec<u8>>,
    /// The heap's huge objects and index, or why they did not read.
    huge: Result<FoundHuge, String>,
    huge_added: Vec<(u64, Vec<u8>)>,
    huge_removed: Vec<u64>,
    /// The free-space manager's header and sections blocks, or why they did
    /// not read.
    free_space: Result<Vec<(u64, u64)>, String>,
    changed: bool,
}

/// A heap's huge objects as found — ID, address, length — and its
/// huge-object index's extents.
#[derive(Default)]
struct FoundHuge {
    records: Vec<(u64, u64, u64)>,
    index: Vec<(u64, u64)>,
}

/// A direct block an update adds, and the objects packed into it.
struct AddedBlock {
    size: u64,
    block_off: u64,
    used: usize,
    objects: Vec<(usize, Vec<u8>)>,
}

/// What a [`HeapUpdate`] writes, and the file space it gives back.
pub struct HeapWrite {
    /// Address of the heap header.
    pub addr: u64,
    /// Blocks to write, header last.
    pub writes: Vec<HeapBlock>,
    /// Extents no longer the heap's.
    pub frees: Vec<(u64, u64)>,
}

impl HeapUpdate {
    /// The heap whose header is at `addr`. Its blocks are read now, and a
    /// direct block that does not read fails only a read of an object in it.
    pub fn open<R: BlockReader>(
        addr: u64,
        ctx: &FormatContext,
        reader: &mut R,
    ) -> FormatResult<Self> {
        let found = FractalHeapHeader::read(addr, ctx, reader)?;
        if found.io_filters.is_some() {
            return Err(FormatError::UnsupportedFeature(
                "inserting into a fractal heap with I/O filters".into(),
            ));
        }
        let blocks = walk_heap_blocks(&found, ctx, reader);
        let huge = if found.huge_nobjs == 0 {
            Ok(FoundHuge::default())
        } else {
            huge_object_records(&found, ctx, reader)
                .and_then(|records| {
                    let index = collect_btree_v2_extents(found.huge_bt2_addr, ctx, reader)?;
                    let records = records
                        .into_iter()
                        .map(|(id, o)| (id, o.address, o.length))
                        .collect();
                    Ok(FoundHuge { records, index })
                })
                .map_err(|e| e.to_string())
        };
        let free_space = if found.fs_addr == UNDEF_ADDR {
            Ok(Vec::new())
        } else {
            let len = FreeSpaceHeader::encoded_size(ctx) as u64;
            reader
                .read_block(found.fs_addr, len)
                .and_then(|buf| FreeSpaceHeader::decode(&buf, ctx))
                .map(|fs| {
                    let mut extents = vec![(found.fs_addr, len)];
                    if fs.sect_addr != UNDEF_ADDR {
                        extents.push((fs.sect_addr, fs.alloc_sect_size));
                    }
                    extents
                })
                .map_err(|e| e.to_string())
        };
        let mut update = Self::with_header(found, ctx);
        update.addr = Some(addr);
        update.blocks = blocks;
        update.huge = huge;
        update.free_space = free_space;
        update.cursor = update.iterator_slot()?;
        Ok(update)
    }

    /// A heap this update creates, as `H5HF_create` makes one for `params`.
    pub fn create(params: &HeapParams, ctx: &FormatContext) -> Self {
        Self::with_header(FractalHeapHeader::new(params, None, ctx), ctx)
    }

    fn with_header(header: FractalHeapHeader, ctx: &FormatContext) -> Self {
        Self {
            ctx: *ctx,
            addr: None,
            counts: direct_block_counts(&header),
            overhead: direct_overhead(&header, ctx),
            found: header.clone(),
            header,
            blocks: ReadableBlocks::default(),
            cursor: 0,
            added: Vec::new(),
            pending: HashMap::new(),
            huge: Ok(FoundHuge::default()),
            huge_added: Vec::new(),
            huge_removed: Vec::new(),
            free_space: Ok(Vec::new()),
            changed: false,
        }
    }

    /// The direct block the heap's iterator names next: the one at
    /// `man_iter_off`, or the one after a lone root direct block, which
    /// libhdf5 leaves the iterator at zero for.
    fn iterator_slot(&self) -> FormatResult<usize> {
        let h = &self.header;
        if h.table_addr == UNDEF_ADDR {
            return Ok(0);
        }
        if h.curr_root_rows == 0 {
            return Ok(1);
        }
        let rows = h.row_block_size.len();
        let mut n = 0;
        while let Some((_, off)) = nth_direct_block(h, &self.counts, 0, rows, n) {
            if off == h.man_iter_off {
                return Ok(n);
            }
            if off > h.man_iter_off {
                break;
            }
            n += 1;
        }
        Err(FormatError::InvalidData(format!(
            "fractal heap iterator offset {} is not at a direct block",
            h.man_iter_off
        )))
    }

    /// The object `id` names, whether it was in the heap or this update put
    /// it there.
    pub fn object<R: BlockReader>(&self, id: &[u8], reader: &mut R) -> FormatResult<Vec<u8>> {
        if let Some(object) = self.pending.get(id) {
            return Ok(object.clone());
        }
        let id = HeapId::parse(id, &self.found, &self.ctx)?;
        self.blocks.object(&id, &self.found, &self.ctx, reader)
    }

    /// Insert `object` and return its heap ID (`H5HF_insert`).
    pub fn insert(&mut self, object: Vec<u8>) -> FormatResult<Vec<u8>> {
        let len = object.len();
        if len == 0 {
            return Err(FormatError::InvalidData(
                "inserting an empty object into a fractal heap".into(),
            ));
        }
        self.changed = true;
        let id = if len as u64 > u64::from(self.header.max_man_size) {
            self.insert_huge(&object)?
        } else if len <= self.tiny_max_len() {
            self.insert_tiny(&object)
        } else {
            self.insert_managed(&object)?
        };
        self.pending.insert(id.clone(), object);
        Ok(id)
    }

    /// `H5HF__tiny_init`'s limit for this heap's ID length (H5HFtiny.c:98).
    fn tiny_max_len(&self) -> usize {
        let id_len = self.header.id_len as usize;
        match id_len.saturating_sub(1) {
            n if n <= TINY_LEN_SHORT => n,
            n if n == TINY_LEN_SHORT + 1 => TINY_LEN_SHORT,
            _ => id_len - 2,
        }
    }

    /// `H5HF__tiny_insert` (H5HFtiny.c:146-151): the object is its own ID.
    fn insert_tiny(&mut self, object: &[u8]) -> Vec<u8> {
        let id_len = self.header.id_len as usize;
        let enc = object.len() - 1;
        let mut id = Vec::with_capacity(id_len);
        if id_len - 1 <= TINY_LEN_SHORT + 1 {
            id.push(ID_FLAGS_TINY | (enc & 0x0F) as u8);
        } else {
            id.push(ID_FLAGS_TINY | ((enc & 0x0F00) >> 8) as u8);
            id.push((enc & 0xFF) as u8);
        }
        id.extend_from_slice(object);
        id.resize(id_len, 0);
        self.header.tiny_size += object.len() as u64;
        self.header.tiny_nobjs += 1;
        id
    }

    /// `H5HF__huge_insert`: the object in its own allocation, under the next
    /// ID (`H5HF__huge_new_id`, H5HFhuge.c:233).
    fn insert_huge(&mut self, object: &[u8]) -> FormatResult<Vec<u8>> {
        if self.header.huge_ids_direct {
            return Err(FormatError::UnsupportedFeature(
                "inserting a huge object into a heap whose huge IDs are direct".into(),
            ));
        }
        self.header.huge_next_id += 1;
        let n = self.header.huge_next_id;
        self.header.huge_nobjs += 1;
        self.header.huge_size += object.len() as u64;
        self.huge_added.push((n, object.to_vec()));
        let mut id = Vec::with_capacity(self.header.id_len as usize);
        id.push(ID_FLAGS_HUGE);
        id.extend_from_slice(&n.to_le_bytes()[..self.header.huge_id_size as usize]);
        id.resize(self.header.id_len as usize, 0);
        Ok(id)
    }

    /// `H5HF__man_insert` with no free-space section to take it: into the
    /// block this update last added while it has room, else into a new one.
    fn insert_managed(&mut self, object: &[u8]) -> FormatResult<Vec<u8>> {
        let len = object.len();
        let overhead = self.overhead;
        let room = self
            .added
            .last()
            .is_some_and(|b| b.used + len <= b.size as usize - overhead);
        if !room {
            let min = self.min_block_size(len);
            let (size, block_off) = self.next_block(min)?;
            self.header.man_alloc_size += size;
            self.added.push(AddedBlock {
                size,
                block_off,
                used: 0,
                objects: Vec::new(),
            });
        }
        let block = self
            .added
            .last_mut()
            .expect("a block was just made room in");
        let at = block.used;
        block.used += len;
        block.objects.push((at, object.to_vec()));
        let offset = block.block_off + (overhead + at) as u64;
        self.header.man_nobjs += 1;
        self.header.total_man_free = self.header.total_man_free.saturating_sub(len as u64);
        Ok(managed_id(&self.header, offset, len as u64))
    }

    /// The smallest direct block `H5HF__man_dblock_new` takes for a request
    /// of `request` bytes (H5HFdblock.c:337-346).
    fn min_block_size(&self, request: usize) -> u64 {
        let start = self.header.start_block_size;
        let request = request as u64;
        let mut min = if request < start {
            start
        } else {
            1u64 << (1 + (63 - request.leading_zeros()))
        };
        if min < self.overhead as u64 + request {
            min *= 2;
        }
        min
    }

    /// Free space a whole row of the doubling table adds to the heap, per
    /// block (`row_tot_dblock_free`, H5HFhdr.c `H5HF__hdr_compute_free_space`
    /// for an indirect row).
    fn row_free(&self, row: usize) -> u64 {
        let h = &self.header;
        if row < h.max_direct_rows as usize {
            return h.row_block_size[row] - self.overhead as u64;
        }
        let size = h.row_block_size[row];
        let (mut heap, mut free, mut r) = (0u64, 0u64, 0usize);
        while heap < size {
            heap += h.row_block_size[r] * u64::from(h.table_width);
            free += self.row_free(r) * u64::from(h.table_width);
            r += 1;
        }
        free
    }

    /// Free space rows `from..to` of the root add.
    fn rows_free(&self, from: usize, to: usize) -> u64 {
        (from..to)
            .map(|r| self.row_free(r) * u64::from(self.header.table_width))
            .sum()
    }

    /// `H5HF__dtable_size_to_row` (H5HFdtable.c).
    fn size_to_row(&self, size: u64) -> usize {
        let start = self.header.start_block_size;
        if size == start {
            0
        } else {
            (size.trailing_zeros() - start.trailing_zeros()) as usize + 1
        }
    }

    /// The next direct block of at least `min` bytes at the iterator, growing
    /// the root to reach it and passing over smaller ones.
    fn next_block(&mut self, min: u64) -> FormatResult<(u64, u64)> {
        let start = self.header.start_block_size;
        let empty = self.header.table_addr == UNDEF_ADDR && self.added.is_empty();
        if empty && min == start {
            self.cursor = 1;
            self.header.man_size = start;
            self.header.total_man_free += self.row_free(0);
            return Ok((start, 0));
        }
        let max_rows = self.header.row_block_size.len();
        if self.header.curr_root_rows == 0 {
            let nrows = if self.header.start_root_rows == 0 {
                max_rows
            } else {
                usize::from(self.header.start_root_rows).max(1 + self.size_to_row(min))
            };
            let direct = if empty { 0 } else { self.row_free(0) };
            self.header.total_man_free += self.rows_free(0, nrows) - direct;
            self.header.curr_root_rows = nrows as u16;
            self.header.man_size = row_span(&self.header, nrows);
            self.cursor = usize::from(!empty);
            self.header.man_iter_off = if empty { 0 } else { start };
        }
        loop {
            let Some((size, off)) =
                nth_direct_block(&self.header, &self.counts, 0, max_rows, self.cursor)
            else {
                return Err(FormatError::UnsupportedFeature(
                    "a fractal heap with no room left in its address space".into(),
                ));
            };
            let rows = usize::from(self.header.curr_root_rows);
            if off >= row_span(&self.header, rows) {
                let min_rows = if rows < self.header.max_direct_rows as usize && min > size {
                    1 + self.size_to_row(min)
                } else {
                    0
                };
                let grown = min_rows.max((2 * rows).min(max_rows));
                if grown <= rows {
                    return Err(FormatError::UnsupportedFeature(
                        "a fractal heap whose root cannot grow".into(),
                    ));
                }
                self.header.total_man_free += self.rows_free(rows, grown);
                self.header.curr_root_rows = grown as u16;
                self.header.man_size = row_span(&self.header, grown);
                continue;
            }
            self.cursor += 1;
            self.header.man_iter_off = off + size;
            if size >= min {
                return Ok((size, off));
            }
        }
    }

    /// Take the object `id` names out of the heap (`H5HF_remove`).
    pub fn remove(&mut self, id: &[u8]) -> FormatResult<()> {
        self.changed = true;
        match HeapId::parse(id, &self.found, &self.ctx)? {
            HeapId::Managed { length, .. } => {
                // `H5HF__man_remove` (H5HFman.c:523).
                self.header.man_nobjs = self.header.man_nobjs.saturating_sub(1);
                self.header.total_man_free += length;
            }
            HeapId::Tiny { data } => {
                self.header.tiny_nobjs = self.header.tiny_nobjs.saturating_sub(1);
                self.header.tiny_size = self.header.tiny_size.saturating_sub(data.len() as u64);
            }
            HeapId::HugeIndirect { id } => {
                let Some(&(_, _, len)) = self.found_huge()?.records.iter().find(|r| r.0 == id)
                else {
                    return Err(FormatError::InvalidData(format!(
                        "huge object ID {id} is not in the heap's huge-object index"
                    )));
                };
                self.header.huge_nobjs = self.header.huge_nobjs.saturating_sub(1);
                self.header.huge_size = self.header.huge_size.saturating_sub(len);
                self.huge_removed.push(id);
            }
            HeapId::HugeDirect { .. } => {
                return Err(FormatError::UnsupportedFeature(
                    "removing a huge object whose ID is direct".into(),
                ))
            }
        }
        Ok(())
    }

    fn found_huge(&self) -> FormatResult<&FoundHuge> {
        self.huge.as_ref().map_err(|e| {
            FormatError::InvalidData(format!("the huge-object index does not read: {e}"))
        })
    }

    /// Every extent the heap occupies, for `H5HF_delete`: the header, each
    /// block its doubling table names, its huge objects and their index, and
    /// its free-space manager.
    pub fn extents(&self) -> FormatResult<Vec<(u64, u64)>> {
        let Some(addr) = self.addr else {
            return Ok(Vec::new());
        };
        let mut extents = vec![(addr, self.found.encoded_size(&self.ctx) as u64)];
        for child in self.blocks.children()? {
            let len = match child.nrows {
                Some(nrows) => indirect_len(&self.found, &self.ctx, nrows as usize),
                None if child.block_off == 0 && self.found.curr_root_rows == 0 => {
                    self.found.start_block_size
                }
                None => child.size,
            };
            extents.push((child.addr, len));
        }
        let huge = self.found_huge()?;
        extents.extend(huge.records.iter().map(|&(_, addr, len)| (addr, len)));
        extents.extend(huge.index.iter().copied());
        extents.extend(self.free_space.as_ref().map_err(|e| {
            FormatError::InvalidData(format!("the free-space manager does not read: {e}"))
        })?);
        Ok(extents)
    }

    /// Lay out what this update changed: its new direct blocks, the indirect
    /// blocks over them, the huge objects and their index, and the header.
    /// `None` when nothing changed.
    pub fn finish(mut self, alloc: &mut dyn FnMut(u64) -> u64) -> FormatResult<Option<HeapWrite>> {
        if !self.changed {
            return Ok(None);
        }
        let ctx = self.ctx;
        let addr = match self.addr {
            Some(addr) => addr,
            None => alloc(self.header.encoded_size(&ctx) as u64),
        };
        let mut writes = Vec::new();
        let mut frees = Vec::new();
        if !self.added.is_empty() {
            let children = self.blocks.children()?.to_vec();
            let mut entries: HashMap<u64, DirectEntry> = children
                .iter()
                .filter(|c| c.nrows.is_none())
                .map(|c| {
                    let entry = DirectEntry {
                        addr: c.addr,
                        len: 0,
                        mask: 0,
                    };
                    (c.block_off, entry)
                })
                .collect();
            for block in &self.added {
                let block_addr = alloc(block.size);
                let mut image =
                    direct_prefix(&self.header, &ctx, addr, block.block_off, block.size)?;
                for (at, object) in &block.objects {
                    let from = self.overhead + at;
                    image[from..from + object.len()].copy_from_slice(object);
                }
                finish_direct_block(&self.header, &ctx, &mut image, block.size as usize);
                entries.insert(
                    block.block_off,
                    DirectEntry {
                        addr: block_addr,
                        len: 0,
                        mask: 0,
                    },
                );
                writes.push(HeapBlock {
                    addr: block_addr,
                    len: block.size,
                    image,
                });
            }
            let rows = usize::from(self.header.curr_root_rows);
            if rows == 0 {
                self.header.table_addr = entries[&0].addr;
            } else {
                let indirect: Vec<HeapChild> =
                    children.into_iter().filter(|c| c.nrows.is_some()).collect();
                let mut builder = HeapBuilder {
                    ctx: &ctx,
                    header_addr: addr,
                    alloc,
                    blocks: Vec::new(),
                    reuse: indirect
                        .iter()
                        .map(|c| ((c.block_off, c.nrows.unwrap_or(0) as usize), c.addr))
                        .collect(),
                };
                self.header.table_addr = builder.encode_indirect(&self.header, &entries, 0, rows);
                for c in &indirect {
                    let nrows = c.nrows.unwrap_or(0) as usize;
                    if builder.reuse.contains_key(&(c.block_off, nrows)) {
                        frees.push((c.addr, indirect_len(&self.found, &ctx, nrows)));
                    }
                }
                writes.extend(builder.blocks);
            }
        }
        if !self.huge_added.is_empty() || !self.huge_removed.is_empty() {
            let FoundHuge { records, index } = self.found_huge()?;
            let mut kept: Vec<(u64, u64, u64)> = Vec::new();
            for &(id, at, len) in records {
                if self.huge_removed.contains(&id) {
                    frees.push((at, len));
                } else {
                    kept.push((id, at, len));
                }
            }
            for (id, object) in &self.huge_added {
                let at = alloc(object.len() as u64);
                writes.push(HeapBlock {
                    addr: at,
                    len: object.len() as u64,
                    image: object.clone(),
                });
                kept.push((*id, at, object.len() as u64));
            }
            frees.extend(index.iter().copied());
            kept.sort_by_key(|r| r.0);
            let sa = ctx.sizeof_addr as usize;
            let ss = ctx.sizeof_size as usize;
            let mut records = Vec::with_capacity(kept.len() * (sa + ss + ss));
            for &(id, at, len) in &kept {
                records.extend_from_slice(&at.to_le_bytes()[..sa]);
                records.extend_from_slice(&len.to_le_bytes()[..ss]);
                records.extend_from_slice(&id.to_le_bytes()[..ss]);
            }
            self.header.huge_bt2_addr = if kept.is_empty() {
                UNDEF_ADDR
            } else {
                let mut builder = HeapBuilder {
                    ctx: &ctx,
                    header_addr: addr,
                    alloc,
                    blocks: Vec::new(),
                    reuse: HashMap::new(),
                };
                let bt2 = builder.huge_index(BT2_TYPE_FHEAP_HUGE_INDIR, sa + ss + ss, &records);
                writes.extend(builder.blocks);
                bt2
            };
        }
        let image = self.header.encode(&ctx);
        writes.push(HeapBlock {
            addr,
            len: image.len() as u64,
            image,
        });
        Ok(Some(HeapWrite {
            addr,
            writes,
            frees,
        }))
    }
}

/// `H5HF_TINY_LEN_SHORT` (H5HFtiny.c:41).
const TINY_LEN_SHORT: usize = 16;

/// Heap ID flag byte for a "tiny" object (`H5HF_ID_TYPE_TINY`).
const ID_FLAGS_TINY: u8 = 0x20;

/// On-disk length of an unfiltered indirect block of `nrows` rows
/// (`H5HF_MAN_INDIRECT_SIZE`).
fn indirect_len(header: &FractalHeapHeader, ctx: &FormatContext, nrows: usize) -> u64 {
    let sa = ctx.sizeof_addr as u64;
    let entries = nrows as u64 * u64::from(header.table_width);
    (4 + 1 + sa + u64::from(header.heap_off_size) + 4) + entries * sa
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::fractal_heap::{collect_managed_blocks, read_heap_object, HeapId};
    use crate::format::messages::filter::{
        Filter, FilterPipeline, FILTER_FLETCHER32, FLAG_OPTIONAL,
    };
    use crate::format::BlockReader;

    /// A file image the builder's blocks are written into, so the reader can
    /// be pointed straight back at what the writer produced.
    struct MemFile {
        bytes: Vec<u8>,
    }

    impl MemFile {
        fn new() -> Self {
            // Leave the first block unused so address 0 never means "unset".
            Self { bytes: vec![0; 16] }
        }
        fn alloc(&mut self, len: u64) -> u64 {
            let addr = self.bytes.len() as u64;
            self.bytes.resize(self.bytes.len() + len as usize, 0);
            addr
        }
        fn put(&mut self, block: &HeapBlock) {
            let at = block.addr as usize;
            self.bytes[at..at + block.image.len()].copy_from_slice(&block.image);
        }
    }

    impl BlockReader for MemFile {
        fn read_block(&mut self, offset: u64, len: u64) -> FormatResult<Vec<u8>> {
            let start = offset as usize;
            if start > self.bytes.len() {
                return Err(FormatError::BufferTooShort {
                    needed: start,
                    available: self.bytes.len(),
                });
            }
            let end = (start + len as usize).min(self.bytes.len());
            Ok(self.bytes[start..end].to_vec())
        }
    }

    fn ctx() -> FormatContext {
        FormatContext {
            sizeof_addr: 8,
            sizeof_size: 8,
        }
    }

    /// Build a heap of `objects`, then read every one of them back through
    /// the reader that parses libhdf5's own heaps.
    fn round_trip(objects: &[Vec<u8>]) -> Vec<Vec<u8>> {
        round_trip_with(&HeapParams::object_header(), None, objects).1
    }

    /// [`round_trip`] for a heap of `params` filtered through `filters`; also
    /// returns the header as read back.
    fn round_trip_with(
        params: &HeapParams,
        filters: Option<HeapFilters>,
        objects: &[Vec<u8>],
    ) -> (FractalHeapHeader, Vec<Vec<u8>>) {
        let ctx = ctx();
        let mut file = MemFile::new();
        let built = {
            let mut alloc = |len: u64| file.alloc(len);
            build_heap(params, filters, &ctx, objects, &mut alloc).unwrap()
        };
        for block in &built.blocks {
            file.put(block);
        }

        let header = FractalHeapHeader::read(built.header_addr, &ctx, &mut file).unwrap();
        let blocks = collect_managed_blocks(&header, &ctx, &mut file).unwrap();
        let read = built
            .ids
            .iter()
            .map(|id| {
                let parsed = HeapId::parse(id, &header, &ctx).unwrap();
                read_heap_object(&parsed, &header, &ctx, &blocks, &mut file).unwrap()
            })
            .collect();
        (header, read)
    }

    fn filters(pipeline: Vec<Filter>) -> Option<HeapFilters> {
        Some(HeapFilters::new(FilterPipeline { filters: pipeline }.encode()).unwrap())
    }

    /// A filter id nothing implements, so applying it always fails.
    fn unknown(flags: u16) -> Filter {
        Filter {
            id: 200,
            flags,
            cd_values: Vec::new(),
            name: None,
        }
    }

    fn fletcher32() -> Filter {
        Filter {
            id: FILTER_FLETCHER32,
            flags: 0,
            cd_values: Vec::new(),
            name: None,
        }
    }

    fn obj(seed: u8, len: usize) -> Vec<u8> {
        (0..len).map(|i| seed.wrapping_add(i as u8)).collect()
    }

    #[test]
    fn a_single_object_round_trips_through_a_root_direct_block() {
        let objects = vec![obj(1, 40)];
        assert_eq!(round_trip(&objects), objects);
    }

    #[test]
    fn the_root_stays_a_direct_block_while_one_block_holds_everything() {
        let ctx = ctx();
        let params = HeapParams::object_header();
        let objects: Vec<Vec<u8>> = (0..10).map(|i| obj(i, 33)).collect();
        let mut file = MemFile::new();
        let built = {
            let mut alloc = |len: u64| file.alloc(len);
            build_heap(&params, None, &ctx, &objects, &mut alloc).unwrap()
        };
        for block in &built.blocks {
            file.put(block);
        }
        let heap_buf = file.read_block(built.header_addr, 512).unwrap();
        let header = FractalHeapHeader::decode(&heap_buf, &ctx).unwrap();
        assert_eq!(header.curr_root_rows, 0);
        assert_eq!(header.man_size, 1024);
        assert_eq!(header.man_alloc_size, 1024);
        assert_eq!(header.man_nobjs, 10);
        assert_eq!(round_trip(&objects), objects);
    }

    #[test]
    fn objects_past_one_block_grow_a_root_indirect_block() {
        // 1002 usable bytes per row-0 block, so 60 objects of 100 bytes need
        // seven of them — two rows of the doubling table.
        let objects: Vec<Vec<u8>> = (0..60).map(|i| obj(i, 100)).collect();
        let ctx = ctx();
        let params = HeapParams::object_header();
        let mut file = MemFile::new();
        let built = {
            let mut alloc = |len: u64| file.alloc(len);
            build_heap(&params, None, &ctx, &objects, &mut alloc).unwrap()
        };
        for block in &built.blocks {
            file.put(block);
        }
        let heap_buf = file.read_block(built.header_addr, 512).unwrap();
        let header = FractalHeapHeader::decode(&heap_buf, &ctx).unwrap();
        assert!(header.curr_root_rows >= 2, "{}", header.curr_root_rows);
        assert_eq!(round_trip(&objects), objects);
    }

    /// Past the doubling table's direct rows the root's next row holds child
    /// *indirect* blocks, each with rows of its own. 130 objects of 4000
    /// bytes overrun the 504 KiB the direct rows address, so the writer must
    /// build that second level for them.
    #[test]
    fn objects_past_the_direct_rows_grow_child_indirect_blocks() {
        let objects: Vec<Vec<u8>> = (0..130).map(|i| obj(i as u8, 4000)).collect();
        let ctx = ctx();
        let params = HeapParams::object_header();
        let mut file = MemFile::new();
        let built = {
            let mut alloc = |len: u64| file.alloc(len);
            build_heap(&params, None, &ctx, &objects, &mut alloc).unwrap()
        };
        for block in &built.blocks {
            file.put(block);
        }
        let heap_buf = file.read_block(built.header_addr, 512).unwrap();
        let header = FractalHeapHeader::decode(&heap_buf, &ctx).unwrap();
        assert!(
            header.curr_root_rows as u32 > header.max_direct_rows,
            "{} rows does not reach the indirect ones ({} direct)",
            header.curr_root_rows,
            header.max_direct_rows
        );
        assert_eq!(header.man_nobjs, 130);
        assert_eq!(round_trip(&objects), objects);
    }

    /// Deep enough that a child indirect block has indirect rows of its own:
    /// the root's row 11 covers 1 MiB, which needs nine rows, one more than
    /// the eight the table's direct rows fill.
    #[test]
    fn a_heap_deep_enough_nests_indirect_blocks_two_levels() {
        let objects: Vec<Vec<u8>> = (0..1000).map(|i| obj(i as u8, 4000)).collect();
        let ctx = ctx();
        let params = HeapParams::object_header();
        let mut file = MemFile::new();
        let built = {
            let mut alloc = |len: u64| file.alloc(len);
            build_heap(&params, None, &ctx, &objects, &mut alloc).unwrap()
        };
        for block in &built.blocks {
            file.put(block);
        }
        let heap_buf = file.read_block(built.header_addr, 512).unwrap();
        let header = FractalHeapHeader::decode(&heap_buf, &ctx).unwrap();
        assert!(header.curr_root_rows >= 12, "{}", header.curr_root_rows);
        assert_eq!(round_trip(&objects), objects);
    }

    #[test]
    fn an_object_too_big_for_a_managed_block_goes_huge() {
        // Only past `max_man_size` does an object leave the managed blocks.
        let objects = vec![obj(7, 4097), obj(9, 4096), obj(3, 100_000)];
        let ctx = ctx();
        let params = HeapParams::object_header();
        let mut file = MemFile::new();
        let built = {
            let mut alloc = |len: u64| file.alloc(len);
            build_heap(&params, None, &ctx, &objects, &mut alloc).unwrap()
        };
        for block in &built.blocks {
            file.put(block);
        }
        let heap_buf = file.read_block(built.header_addr, 512).unwrap();
        let header = FractalHeapHeader::decode(&heap_buf, &ctx).unwrap();
        assert_eq!(header.huge_nobjs, 2);
        assert_eq!(header.huge_size, 4097 + 100_000);
        assert_eq!(header.man_nobjs, 1);
        assert_ne!(header.huge_bt2_addr, UNDEF_ADDR);
        assert!(matches!(
            HeapId::parse(&built.ids[0], &header, &ctx).unwrap(),
            HeapId::HugeIndirect { .. }
        ));
        assert!(matches!(
            HeapId::parse(&built.ids[1], &header, &ctx).unwrap(),
            HeapId::Managed { .. }
        ));
        assert_eq!(round_trip(&objects), objects);
    }

    /// A heap of nothing but huge objects has no managed block at all, so the
    /// doubling table's root stays undefined — the state the reader must not
    /// mistake for a missing block.
    #[test]
    fn a_heap_of_only_huge_objects_has_no_managed_blocks() {
        let objects: Vec<Vec<u8>> = (0..3).map(|i| obj(i, 5000)).collect();
        assert_eq!(round_trip(&objects), objects);
    }

    #[test]
    fn an_object_larger_than_a_row_skips_to_a_row_that_fits() {
        // 3000 bytes cannot go in a 1024-byte row-0 block; it must land in a
        // row whose blocks are big enough, and the small object beside it
        // must still be findable.
        let objects = vec![obj(1, 50), obj(2, 3000), obj(3, 50)];
        assert_eq!(round_trip(&objects), objects);
    }

    /// The header's derived fields must survive the round trip unchanged:
    /// heap IDs are only parseable against them.
    #[test]
    fn header_round_trips_with_its_derived_widths() {
        let ctx = ctx();
        let params = HeapParams::object_header();
        let built = FractalHeapHeader::new(&params, None, &ctx);
        let decoded = FractalHeapHeader::decode(&built.encode(&ctx), &ctx).unwrap();
        assert_eq!(decoded.heap_off_size, 5);
        assert_eq!(decoded.heap_len_size, 2);
        assert_eq!(decoded.huge_id_size, 7);
        assert!(!decoded.huge_ids_direct);
        assert_eq!(decoded.max_direct_rows, 8);
        assert_eq!(decoded.row_block_size[..4], [1024, 1024, 2048, 4096]);
        assert_eq!(decoded.row_block_off[..4], [0, 4096, 8192, 16384]);
        assert_eq!(decoded.start_root_rows, params.start_root_rows);
    }

    #[cfg(feature = "deflate")]
    fn deflate() -> Option<HeapFilters> {
        Some(HeapFilters::new(FilterPipeline::deflate(6).encode()).unwrap())
    }

    /// The root direct block has no parent to record its stored form, so the
    /// header does (`H5HF_hdr_t::pline_root_direct_size`).
    #[cfg(feature = "deflate")]
    #[test]
    fn a_filtered_root_direct_block_is_stored_compressed() {
        let params = HeapParams::group_links();
        let objects: Vec<Vec<u8>> = (0..9).map(|i| obj(i, 30)).collect();
        let (header, read) = round_trip_with(&params, deflate(), &objects);
        assert_eq!(read, objects);
        assert_eq!(header.curr_root_rows, 0);
        let f = header.io_filters.unwrap();
        assert!(
            f.root_direct_size > 0 && f.root_direct_size < params.start_block_size,
            "{}",
            f.root_direct_size
        );
        assert_eq!(f.root_filter_mask, 0);
    }

    /// Under a root indirect block each direct entry carries its block's
    /// stored size and mask, and the header's root fields are zero.
    #[cfg(feature = "deflate")]
    #[test]
    fn filtered_direct_blocks_are_named_with_their_stored_sizes() {
        let objects: Vec<Vec<u8>> = (0..60).map(|i| obj(i, 100)).collect();
        let (header, read) = round_trip_with(&HeapParams::group_links(), deflate(), &objects);
        assert_eq!(read, objects);
        assert!(header.curr_root_rows >= 2, "{}", header.curr_root_rows);
        let f = header.io_filters.unwrap();
        assert_eq!((f.root_direct_size, f.root_filter_mask), (0, 0));
    }

    /// Child indirect blocks name their direct blocks the same filtered way.
    #[cfg(feature = "deflate")]
    #[test]
    fn filtered_direct_blocks_under_child_indirect_blocks_round_trip() {
        let objects: Vec<Vec<u8>> = (0..140).map(|i| obj(i as u8, 4000)).collect();
        let (header, read) = round_trip_with(&HeapParams::group_links(), deflate(), &objects);
        assert!(header.curr_root_rows as u32 > header.max_direct_rows);
        assert_eq!(read, objects);
    }

    /// A filtered huge object is indexed by its stored length and mask, and
    /// counted in `huge_size` by its own.
    #[cfg(feature = "deflate")]
    #[test]
    fn a_filtered_huge_object_is_stored_compressed() {
        let objects = vec![obj(1, 20), vec![b'a'; 5000]];
        let (header, read) = round_trip_with(&HeapParams::group_links(), deflate(), &objects);
        assert_eq!(read, objects);
        assert_eq!((header.huge_nobjs, header.huge_size), (1, 5000));
    }

    /// `H5Z_pipeline` skips an optional filter that fails and records it in
    /// the block's mask, for the root direct block and a huge object alike.
    #[test]
    fn an_optional_filter_that_fails_is_skipped_and_masked() {
        let objects = vec![obj(1, 20), obj(2, 5000)];
        let (header, read) = round_trip_with(
            &HeapParams::group_links(),
            filters(vec![unknown(FLAG_OPTIONAL), fletcher32()]),
            &objects,
        );
        assert_eq!(read, objects);
        let f = header.io_filters.unwrap();
        assert_eq!(f.root_filter_mask, 1);
        assert_eq!(f.root_direct_size, header.start_block_size + 4);
    }

    #[test]
    fn a_mandatory_filter_that_fails_fails_the_heap() {
        let mut file = MemFile::new();
        let err = build_heap(
            &HeapParams::group_links(),
            filters(vec![unknown(0)]),
            &ctx(),
            &[obj(1, 20)],
            &mut |len| file.alloc(len),
        )
        .unwrap_err();
        assert!(matches!(err, FormatError::UnsupportedFeature(_)), "{err:?}");
    }
}
