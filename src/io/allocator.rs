use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;

use crate::format::free_space::{FreeSpaceClass, FreeSpaceManager, SpacePolicy};
use crate::io::file_handle::FileHandle;

/// `H5F_META_BLOCK_SIZE_DEF` and `H5F_SDATA_BLOCK_SIZE_DEF`
/// (H5Fprivate.h:349-351): the metadata and small-data aggregators' block
/// sizes.
const META_BLOCK: u64 = 2048;
const SDATA_BLOCK: u64 = 2048;

/// Which of the free blocks that fit is taken.
#[derive(Clone, Copy)]
enum Pick {
    /// So that a large region stays for a large chunk.
    Smallest,
    Lowest,
}
/// The page a kill is not taken in the middle of copying into.
pub(crate) const PAGE: u64 = 4096;

/// Whether a write of the `len` bytes at `addr` can be cut between two pages.
pub(crate) fn straddles_page(addr: u64, len: u64) -> bool {
    addr / PAGE != (addr + len.saturating_sub(1)) / PAGE
}

/// One released, reusable region of the file, and the free-space manager that
/// records it.
///
/// The manager is decided where the block is released, from the class the
/// caller names and the block's own length — `H5MF_xfree` asks
/// `H5MF__alloc_to_fs_type` the same question with the same two arguments —
/// and read again on close, when the list is split across the managers the
/// file-space info message names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FreeBlock {
    pub(crate) addr: u64,
    pub(crate) len: u64,
    pub(crate) manager: FreeSpaceManager,
}

/// File space allocator: bump-the-end-of-file, with reuse of released blocks.
///
/// Hands out file offsets by bumping an end-of-file pointer. An allocation
/// starts wherever the end of the file is, as libhdf5's default alignment of
/// one (`H5F_ALIGN_DEF`) leaves it; only a request through
/// [`allocate_aligned`](Self::allocate_aligned) skips to a boundary.
///
/// The end-of-file pointer is an [`AtomicU64`], so `allocate` takes `&self`
/// and is safe to call concurrently: two threads allocating at once each get
/// a distinct, non-overlapping offset. This is the lock-free
/// foundation that lets the `threadsafe` writer hand out chunk space without
/// a global lock (see `docs/threadsafe-fine-grained-locking.md`).
/// [`allocate`](Self::allocate) skips the free list's lock entirely while
/// the manager it would draw from holds no section, so the streaming path
/// keeps that lock-free fast path.
///
/// [`free`](Self::free) returns a block for reuse — the counterpart of
/// libhdf5's `H5MF_xfree`, called when a rewritten chunk no longer fits its
/// old location. Where the list comes from and where it goes both follow the
/// file. A file whose file-space info message says `persist` opens with the
/// sections its on-disk free-space managers recorded already in the list, so
/// this session allocates out of them the way `H5MF_alloc` does, and gets
/// what is left written back to the managers on close
/// (`Hdf5Writer::write_free_space_managers`). Every other file starts with an
/// empty list, and — like libhdf5's default, non-persistent strategy — a
/// block it released but did not reuse stays as slack.
///
/// Every released block carries the [`FreeSpaceManager`] its bytes belong to,
/// which is what lets the close split the list across the managers the file's
/// strategy defines, and what stops two adjacent blocks in different managers
/// from merging into one section no manager could hold. Reuse reads it too:
/// a request is served only out of its own manager's sections, the one
/// `H5MF_alloc` searches, so a block's manager is fixed for the life of the
/// file and the two accounts cannot drift apart.
pub struct FileAllocator {
    eof: AtomicU64,
    /// How the file's strategy maps requests onto managers and pages. Fixed
    /// for the allocator's life: it is a file creation property.
    policy: SpacePolicy,
    /// Whether [`join_holes`](Self::join_holes) has made the holes one kind.
    joined: bool,
    /// Whether [`release`](Self::release) has freed a block that was in use.
    released: AtomicBool,
    /// End of a created file's first metadata block, zero when there is
    /// none; see [`with_meta_block`](Self::with_meta_block).
    meta_block: u64,
    /// Free regions of the file, sorted by address with adjacent regions
    /// merged: blocks this session released, and — for a persisting file —
    /// the sections it opened holding.
    ///
    /// A plain `Mutex` regardless of the `threadsafe` feature: the allocator
    /// is shared across threads in both builds (see
    /// `concurrent_allocations_are_disjoint`), and this lock is only ever
    /// taken on the rare free/reuse path.
    free_list: Mutex<Vec<FreeBlock>>,
    /// One bit per [`FreeSpaceManager`] holding a section of `free_list`,
    /// readable without the lock, so a request whose manager holds nothing
    /// costs one load.
    free_managers: AtomicU8,
    /// Set for a crash-safe file; see [`keep_freed`](Self::keep_freed).
    kept: Option<Mutex<Vec<FreeBlock>>>,
}

impl FileAllocator {
    /// Create a new allocator whose free region starts at `initial_eof`, for
    /// a file with no page structure.
    #[cfg(test)]
    pub(crate) fn new(initial_eof: u64) -> Self {
        Self::with_policy(initial_eof, SpacePolicy::Aggr)
    }

    /// Create a new allocator whose free region starts at `initial_eof`,
    /// for a file whose strategy is known.
    pub fn with_policy(initial_eof: u64, policy: SpacePolicy) -> Self {
        Self {
            eof: AtomicU64::new(initial_eof),
            policy,
            joined: false,
            released: AtomicBool::new(false),
            meta_block: 0,
            free_list: Mutex::new(Vec::new()),
            free_managers: AtomicU8::new(0),
            kept: None,
        }
    }

    /// Start a created file's large raw-data draws past its first
    /// `H5F_META_BLOCK_SIZE_DEF` bytes, the metadata aggregator's first
    /// block: libhdf5 serves a raw-data request of at least
    /// `H5F_SDATA_BLOCK_SIZE_DEF` from the end of the file
    /// (`H5MF__aggr_alloc`, H5MFaggr.c:218-255), which that block has
    /// already moved past.
    pub(crate) fn with_meta_block(self) -> Self {
        Self {
            meta_block: META_BLOCK,
            ..self
        }
    }

    /// From here on, a released block is never handed out again by this
    /// allocator, since what is on disk may still point at it: it is only
    /// listed in [`free_extents`](Self::free_extents), for the close to
    /// record. Blocks of at most a [`PAGE`] are also placed inside one page,
    /// so that one rewritten in place is one page copy.
    pub(crate) fn keep_freed(&mut self) {
        self.kept.get_or_insert_with(Default::default);
    }

    /// Where a `size`-byte block starting at or after `addr` goes.
    fn placed(&self, addr: u64, size: u64, align: u64) -> u64 {
        let at = addr.next_multiple_of(align);
        if self.kept.is_some() && size <= PAGE && at % PAGE + size > PAGE {
            at.next_multiple_of(PAGE.max(align))
        } else {
            at
        }
    }

    /// How this file's strategy maps requests onto managers and pages.
    pub(crate) fn policy(&self) -> SpacePolicy {
        self.policy
    }

    /// The boundary an allocation drawn from `manager` must start on, for a
    /// request that asks for `align`.
    ///
    /// `H5MF__open_fstype` (H5MF.c:325-330) gives a paged file's large manager
    /// an alignment of one page and every other manager `H5F_ALIGN_DEF`, one
    /// byte. The request's own alignment is on top of that, the same in every
    /// manager whose sections may start anywhere; a large section starts on
    /// the page grid and nowhere else.
    fn draw_alignment(&self, manager: FreeSpaceManager, align: u64) -> u64 {
        match (self.policy, manager) {
            (SpacePolicy::Paged { page }, FreeSpaceManager::Large) => page,
            _ => align,
        }
    }

    /// Carve `size` bytes out of `block` at its first multiple of `align`,
    /// or `None` when they do not fit there. The head the alignment skipped
    /// and the tail the request left are returned to stay in `block`'s
    /// manager, as `H5MF__find_sect` re-adds a remainder to the manager it
    /// carved it from.
    fn carve(&self, block: FreeBlock, size: u64, align: u64) -> Option<(u64, [FreeBlock; 2])> {
        let addr = self.placed(block.addr, size, align);
        // Exactly `size`: what a caller is handed is what it will hand back,
        // so a block released later returns every byte drawn here. Rounding
        // the draw up to the alignment instead left the difference inside a
        // live block — bytes no structure holds and no free-space manager
        // records, which is what `h5stat -S` counts as unaccounted space.
        let tail = (block.addr + block.len).checked_sub(addr + size)?;
        let head = FreeBlock {
            addr: block.addr,
            len: addr - block.addr,
            manager: block.manager,
        };
        let tail = FreeBlock {
            addr: addr + size,
            len: tail,
            manager: block.manager,
        };
        Some((addr, [head, tail]))
    }

    /// Allocate `size` bytes for `class`, returning the starting offset.
    ///
    /// A released block in the manager the request maps to is reused before
    /// the file grows; otherwise the end-of-file pointer is bumped. The bump
    /// is lock-free: it is published with a compare-and-swap loop, so
    /// concurrent callers never overlap (an aligned draw's start depends on
    /// the end it read, so a plain `fetch_add` could not serve both).
    ///
    /// `class` is `H5MF_alloc`'s `alloc_type` reduced through the sec2
    /// driver's dichotomy. It decides which manager the request is served
    /// from and which one records whatever the request leaves over — an
    /// aligned draw's fragment before it, the page remainder after it. Without it
    /// those bytes would be held by nothing and recorded by no manager, which
    /// is what `h5stat -S` counts as unaccounted space.
    pub fn allocate(&self, size: u64, class: FreeSpaceClass) -> u64 {
        self.allocate_aligned(size, class, 1)
    }

    /// [`allocate`](Self::allocate) starting on a multiple of `align`, a
    /// power of two. A paged file's request of a page or more starts on the
    /// page grid instead, which a page size that is a multiple of `align`
    /// already satisfies.
    ///
    /// Every aligned draw from the end of the file can leave a fragment
    /// behind it, so this is for an allocation that is read in place at a
    /// typed address, not for one made per chunk or per metadata block.
    pub fn allocate_aligned(&self, size: u64, class: FreeSpaceClass, align: u64) -> u64 {
        match self.policy {
            SpacePolicy::Aggr => self.allocate_aggr(size, class, align),
            SpacePolicy::Paged { page } => self.allocate_paged(size, class, page, align),
        }
    }

    /// [`allocate_aligned`](Self::allocate_aligned) for a file with no page
    /// structure.
    ///
    /// Rounding the end-of-file pointer up skips the bytes between the old
    /// pointer and the aligned address; nothing else will ever name them, so
    /// they go on the free list under the class of the allocation that
    /// displaced them. That is `H5MF__aggr_alloc`'s own alignment fragment,
    /// which it hands to `H5MF_xfree(f, alloc_type, eoa_frag_addr,
    /// eoa_frag_size)` (H5MFaggr.c:339-341). The rest of the first metadata
    /// block a large raw-data request skips stays metadata, as that block's
    /// unused tail does when `H5MF__aggr_free` releases it.
    fn allocate_aggr(&self, size: u64, class: FreeSpaceClass, align: u64) -> u64 {
        if let Some(addr) = self.take_free(size, self.manager(class, size), align, Pick::Smallest) {
            return addr;
        }
        let floor = if class == FreeSpaceClass::RawData && size >= SDATA_BLOCK {
            self.meta_block
        } else {
            0
        };
        let mut cur = self.eof.load(Ordering::Acquire);
        let aligned = loop {
            let aligned = self.placed(cur.max(floor), size, align);
            match self.eof.compare_exchange_weak(
                cur,
                aligned + size,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break aligned,
                Err(actual) => cur = actual,
            }
        };
        let meta_tail = cur.max(floor);
        self.free(cur, meta_tail - cur, FreeSpaceClass::Metadata);
        self.free(meta_tail, aligned - meta_tail, class);
        aligned
    }

    /// [`allocate`](Self::allocate) under paged aggregation —
    /// `H5MF__alloc_pagefs` (H5MF.c:858).
    ///
    /// A request of at least one page is served from the end of the file and
    /// the misaligned tail between it and the next page boundary
    /// (`H5MF_EOA_MISALIGN`) becomes a section of the large manager, which
    /// keeps the end-of-file pointer on a page boundary for the next one. A
    /// smaller request takes a whole page — itself a large request, so it
    /// comes from a free page if there is one — and the rest of that page
    /// becomes a section of the small manager for the request's own class,
    /// which is what keeps one page to one kind of data. The smaller request
    /// is carved from that page at `align`, as from any small section.
    fn allocate_paged(&self, size: u64, class: FreeSpaceClass, page: u64, align: u64) -> u64 {
        if size == 0 {
            return self.eof.load(Ordering::Acquire);
        }
        let manager = self.manager(class, size);
        if let Some(addr) = self.take_free(size, manager, align, Pick::Smallest) {
            return addr;
        }
        if manager != FreeSpaceManager::Large {
            let new_page = FreeBlock {
                addr: self.allocate(page, class),
                len: page,
                manager,
            };
            // A page that is not a multiple of `align` can start too close
            // to its end for an aligned draw; the draw must still stay in
            // the page, so it takes the page's own start.
            let (addr, rest) = self
                .carve(new_page, size, align)
                .or_else(|| self.carve(new_page, size, 1))
                .expect("a small request fits a page");
            for b in rest {
                self.record(b.addr, b.len, manager);
            }
            return addr;
        }
        let mut cur = self.eof.load(Ordering::Acquire);
        let (start, addr, frag) = loop {
            // `H5MF__alloc_pagefs` asserts the end of the file is on a page
            // boundary and computes only the tail fragment
            // (`H5MF_EOA_MISALIGN`). The head below is what makes that true
            // rather than assumed: every allocation here leaves the end on a
            // boundary, so the only way `cur` is off one is a reopened file
            // whose end was, and rounding up puts the file back on its own
            // grid instead of laying a page-aligned block at an unaligned
            // address.
            let addr = cur.next_multiple_of(page);
            let frag = (page - (addr + size) % page) % page;
            match self.eof.compare_exchange_weak(
                cur,
                addr + size + frag,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break (cur, addr, frag),
                Err(actual) => cur = actual,
            }
        };
        if addr > start {
            self.record(start, addr - start, FreeSpaceManager::Large);
        }
        if frag > 0 {
            self.record(addr + size, frag, FreeSpaceManager::Large);
        }
        addr
    }

    /// Release `len` bytes at `addr` for reuse by later allocations.
    ///
    /// The caller must have already dropped every reference to the block (for
    /// a chunk: the index entry must be about to point elsewhere). Which
    /// manager records it is `H5MF__alloc_to_fs_type`'s answer for the class
    /// the caller names and the length being freed, so a released block of at
    /// least one page goes to a paged file's large manager whatever it held.
    pub fn free(&self, addr: u64, len: u64, class: FreeSpaceClass) {
        if len == 0 {
            return;
        }
        self.give_back(addr, len, self.manager(class, len));
    }

    /// Put one section into `manager`, merging it with what is already there.
    fn record(&self, addr: u64, len: u64, manager: FreeSpaceManager) {
        if len == 0 {
            return;
        }
        let mut list = self.free_list.lock().unwrap();
        self.insert_section(&mut list, FreeBlock { addr, len, manager });
        self.publish(&list);
    }

    /// Record which managers `list` holds sections of.
    fn publish(&self, list: &[FreeBlock]) {
        let held = list.iter().fold(0, |held, b| held | 1 << b.manager as u8);
        self.free_managers.store(held, Ordering::Release);
    }

    /// Whether `manager` may hold a section, read without the lock.
    fn may_hold(&self, manager: FreeSpaceManager) -> bool {
        self.free_managers.load(Ordering::Acquire) & 1 << manager as u8 != 0
    }

    /// Whether `a` and the section that follows it merge into one.
    ///
    /// Only within one manager: `H5FS__sect_merge` only ever sees the manager
    /// it was called for, so two adjacent sections in different managers are
    /// two sections upstream as well. A paged file's small sections carry the
    /// further rule that the merged section may not cross a page boundary
    /// (`H5MF__sect_small_can_merge`, H5MFsection.c:684-686); its large
    /// sections merge like simple ones.
    fn joins(&self, a: &FreeBlock, b: &FreeBlock) -> bool {
        if a.addr + a.len != b.addr || a.manager != b.manager {
            return false;
        }
        match self.policy {
            SpacePolicy::Paged { page } if a.manager != FreeSpaceManager::Large => {
                a.addr / page == (b.addr + b.len - 1) / page
            }
            _ => true,
        }
    }

    /// Insert `block` in address order and merge it with its neighbours.
    ///
    /// A small section that grows to exactly one page stops being a small
    /// section: `H5MF__sect_small_merge` (H5MFsection.c:728-733) hands the
    /// whole page back through `H5MF_xfree`, which re-maps it to the large
    /// manager, where it can then merge with the pages around it. The loop is
    /// that hand-back.
    fn insert_section(&self, list: &mut Vec<FreeBlock>, block: FreeBlock) {
        let mut block = block;
        loop {
            let mut pos = list.partition_point(|x| x.addr < block.addr);
            list.insert(pos, block);
            if pos + 1 < list.len() && self.joins(&list[pos], &list[pos + 1]) {
                list[pos].len += list[pos + 1].len;
                list.remove(pos + 1);
            }
            if pos > 0 && self.joins(&list[pos - 1], &list[pos]) {
                list[pos - 1].len += list[pos].len;
                list.remove(pos);
                pos -= 1;
            }
            match self.policy {
                SpacePolicy::Paged { page }
                    if list[pos].manager != FreeSpaceManager::Large && list[pos].len == page =>
                {
                    block = FreeBlock {
                        manager: FreeSpaceManager::Large,
                        ..list[pos]
                    };
                    list.remove(pos);
                }
                _ => {
                    self.shrink_to(list, pos);
                    return;
                }
            }
        }
    }

    /// Give the file back the section at `pos` if it is the end of the file.
    ///
    /// Space past the end of the file is not free space, it is space that was
    /// never allocated: recording it would have a manager name bytes the
    /// superblock's own end-of-file address says are not there. `H5MF_xfree`
    /// hands such a section to `H5MF__sect_simple_shrink`, which lowers the
    /// EOA by the whole of it (H5MFsection.c:428-460); a paged file's large
    /// section gives back only whole pages and keeps the part below the page
    /// boundary, so the end stays on the grid
    /// (`H5MF__sect_large_shrink`, H5MFsection.c:902-940), and a small section
    /// never reaches the end at all because it lives inside a page.
    ///
    /// The end of file is moved by compare-and-swap against the exact value
    /// this section ends at, so a concurrent [`allocate`](Self::allocate) that
    /// already moved it wins and the section simply stays on the list.
    fn shrink_to(&self, list: &mut Vec<FreeBlock>, pos: usize) {
        let block = list[pos];
        let keep = match self.policy {
            SpacePolicy::Aggr => 0,
            SpacePolicy::Paged { page } if block.manager == FreeSpaceManager::Large => {
                if block.len < page {
                    return;
                }
                (page - block.addr % page) % page
            }
            SpacePolicy::Paged { .. } => return,
        };
        if self
            .eof
            .compare_exchange(
                block.addr + block.len,
                block.addr + keep,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return;
        }
        if keep == 0 {
            list.remove(pos);
        } else {
            list[pos].len = keep;
        }
    }

    /// Take the smallest released block that fits `size`, splitting off the
    /// remainder. Returns `None` when nothing fits (or nothing was freed).
    ///
    /// Only `manager`'s own sections are searched, which is what `H5MF_alloc`
    /// does — it asks `fs_man[fs_type]` and nothing else. That a block belongs
    /// to one manager for its whole life is what makes the manager a property
    /// of the bytes: a request served out of another manager's section would
    /// hand those bytes back to its own manager when it released them, and the
    /// two accounts would drift a block apart on every reuse.
    fn take_free(
        &self,
        size: u64,
        manager: FreeSpaceManager,
        align: u64,
        pick: Pick,
    ) -> Option<u64> {
        if size == 0 || !self.may_hold(manager) {
            return None;
        }
        let mut list = self.free_list.lock().unwrap();
        // What a block can actually hand out: the bytes before the first
        // aligned address in it can hold no allocation.
        let align = self.draw_alignment(manager, align);
        let usable = |b: &FreeBlock| {
            b.len
                .saturating_sub(self.placed(b.addr, size, align) - b.addr)
        };
        let pos = list
            .iter()
            .enumerate()
            .filter(|(_, b)| b.manager == manager)
            .filter(|(_, b)| usable(b) >= size)
            .min_by_key(|(_, b)| match pick {
                Pick::Smallest => usable(b),
                Pick::Lowest => b.addr,
            })
            .map(|(i, _)| i)?;
        let (addr, [head, tail]) = self
            .carve(list[pos], size, align)
            .expect("`usable` measured the fit");
        // Both remainders stay free, and stay in the manager the block was in,
        // so a large section carved below a page is still a large section. A
        // remainder too short to start an aligned allocation is kept anyway:
        // `usable` will pass it over, but it stays recorded, and it merges
        // the moment a neighbour is released.
        list.remove(pos);
        for b in [tail, head] {
            if b.len > 0 {
                list.insert(pos, b);
            }
        }
        self.publish(&list);
        Some(addr)
    }

    /// Try to grow the allocation `[addr, addr + len)` by `extra` bytes in
    /// place — libhdf5's `H5MF_try_extend`. Returns whether the block now
    /// extends to `addr + len + extra`.
    ///
    /// Two ways it can succeed, tried in `H5MF_try_extend`'s order: the
    /// block ends at the end of the file, so the end-of-file pointer moves
    /// (published by compare-and-swap, so a concurrent `allocate` cannot be
    /// handed the same region); or a released block starts exactly at
    /// `addr + len` and is large enough, so the front of it is consumed —
    /// exactly `extra` bytes of it, an extension being contiguous by
    /// definition, so there is no address to choose here.
    ///
    /// `class` names the manager the extension may draw from, the one
    /// `H5FS_sect_try_extend` is called on. On a paged file the end-of-file
    /// route also lays down the page fragment the growth leaves behind, so
    /// the file's end stays on a page boundary.
    pub fn try_extend(&self, addr: u64, len: u64, extra: u64, class: FreeSpaceClass) -> bool {
        if extra == 0 {
            return true;
        }
        let end = addr + len;
        if self.kept.is_some() && len <= PAGE && addr % PAGE + len + extra > PAGE {
            return false;
        }
        // The manager is the one for the block as it stands, not as it will
        // stand: `H5MF_try_extend` maps `size`, not `size + extra_requested`
        // (H5MF.c:1304), so a small block grows within the small manager and
        // never becomes a large one by growing.
        let manager = self.manager(class, len);
        if let SpacePolicy::Paged { page } = self.policy {
            // A small block lives inside one page, so it can only grow while
            // it stays there (H5MF.c:1285-1289); growing across the boundary
            // would make one block out of two pages of possibly different
            // kinds.
            if manager != FreeSpaceManager::Large && addr / page != (end + extra - 1) / page {
                return false;
            }
        }
        let mut cur = self.eof.load(Ordering::Acquire);
        while cur == end {
            // Only a large block reaches the end of a paged file — the end is
            // on a page boundary, so a small block that ended there could not
            // have grown without crossing it — which is what
            // `H5MF_try_extend` asserts before it lays the fragment down
            // (H5MF.c:1325-1327).
            let frag = match self.policy {
                SpacePolicy::Paged { page } if manager == FreeSpaceManager::Large => {
                    (page - (end + extra) % page) % page
                }
                _ => 0,
            };
            match self.eof.compare_exchange_weak(
                end,
                end + extra + frag,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if frag > 0 {
                        self.record(end + extra, frag, FreeSpaceManager::Large);
                    }
                    return true;
                }
                Err(actual) => cur = actual,
            }
        }

        if !self.may_hold(manager) {
            return false;
        }
        let mut list = self.free_list.lock().unwrap();
        // Exactly `extra`, for the reason `take_free` draws exactly `size`.
        let used = extra;
        let Some(pos) = list
            .iter()
            .position(|b| b.addr == end && b.len >= used && b.manager == manager)
        else {
            return false;
        };
        let block = list[pos];
        if block.len > used {
            list[pos] = FreeBlock {
                addr: block.addr + used,
                len: block.len - used,
                manager: block.manager,
            };
        } else {
            list.remove(pos);
        }
        self.publish(&list);
        true
    }

    /// Free `len` bytes at `addr`, all or part of a block of `of` bytes, and
    /// drop what `handle` has yet to write there, as `H5MF__xfree` does by
    /// `H5F__accum_free`: a full disk would refuse it, and what waits with it.
    /// The block is not written to again before the file has the write that
    /// left nothing to name it.
    pub(crate) fn release(
        &self,
        handle: &FileHandle,
        addr: u64,
        len: u64,
        of: u64,
        class: FreeSpaceClass,
    ) {
        handle.forget(addr, len);
        handle.fence();
        self.released.store(true, Ordering::Relaxed);
        self.give_back(addr, len, self.manager(class, of));
    }

    /// [`record`](Self::record), or keep a crash-safe file's block out of use.
    fn give_back(&self, addr: u64, len: u64, manager: FreeSpaceManager) {
        match &self.kept {
            Some(kept) => kept.lock().unwrap().push(FreeBlock { addr, len, manager }),
            None => self.record(addr, len, manager),
        }
    }

    /// Where the block `[addr, addr + len)` goes when it is to hold `new_len`
    /// bytes: to the smallest space that fits, that of the block itself
    /// counted as free: nothing in the file may lead to it. The new block is
    /// the caller's, and so is what the old one has outside it, to release.
    pub(crate) fn replace(&self, addr: u64, len: u64, new_len: u64, class: FreeSpaceClass) -> u64 {
        let manager = self.manager(class, len);
        if new_len == 0 || self.kept.is_some() || self.manager(class, new_len) != manager {
            return self.allocate(new_len, class);
        }
        let align = self.draw_alignment(manager, 1);
        let start_in = |b: &FreeBlock| b.addr.next_multiple_of(align);
        let usable = |b: &FreeBlock| (b.addr + b.len).saturating_sub(start_in(b));

        let mut list = self.free_list.lock().unwrap();
        let at = list.partition_point(|b| b.addr < addr);
        let mut hole = FreeBlock { addr, len, manager };
        let mut joined = at..at;
        if at > 0 && self.joins(&list[at - 1], &hole) {
            joined.start = at - 1;
            hole.addr = list[at - 1].addr;
            hole.len += list[at - 1].len;
        }
        if at < list.len() && self.joins(&hole, &list[at]) {
            joined.end = at + 1;
            hole.len += list[at].len;
        }
        let hole_end = hole.addr + hole.len;
        let start = start_in(&hole);
        let end = start + new_len;
        let last = hole_end == self.eof()
            && (self.policy == SpacePolicy::Aggr || manager == FreeSpaceManager::Large);
        let spare = (list.iter().enumerate())
            .filter(|(i, b)| b.manager == manager && !joined.contains(i))
            .map(|(_, b)| usable(b))
            .filter(|&room| room >= new_len)
            .min();
        let here = match spare {
            Some(room) => !last && usable(&hole) >= new_len && usable(&hole) < room,
            None => last || usable(&hole) >= new_len,
        };
        // How far the space around the block goes once the file has grown.
        let to = match self.policy {
            SpacePolicy::Paged { page } if end > hole_end => end.next_multiple_of(page),
            _ => end.max(hole_end),
        };
        let grown = |from: u64| {
            let moved = (self.eof).compare_exchange(from, to, Ordering::AcqRel, Ordering::Acquire);
            moved.is_ok()
        };
        if !here || (to > hole_end && !grown(hole_end)) {
            drop(list);
            return self.allocate(new_len, class);
        }
        // What is free around the old block and stays so around the new one.
        let left = [(hole.addr, addr), (addr + len, to)]
            .into_iter()
            .flat_map(|(a, b)| [(a, b.min(start)), (a.max(end), b)])
            .filter(|(a, b)| a < b)
            .map(|(a, b)| FreeBlock {
                addr: a,
                len: b - a,
                manager,
            });
        list.splice(joined, left);
        self.publish(&list);
        start
    }

    /// Return the current end-of-file offset.
    pub fn eof(&self) -> u64 {
        self.eof.load(Ordering::Acquire)
    }

    /// End the file at `end` or later, whatever lies before it.
    pub(crate) fn raise_eof(&self, end: u64) {
        self.eof.fetch_max(end, Ordering::AcqRel);
    }

    /// Count all holes as one kind from here on, for a file that keeps no list
    /// of them and is about to be closed.
    pub(crate) fn join_holes(&mut self) {
        self.joined = true;
        let holes = std::mem::take(self.free_list.get_mut().unwrap());
        for hole in holes {
            self.record(hole.addr, hole.len, FreeSpaceManager::RawData);
        }
    }

    /// The manager of a block of `size` bytes for `class`.
    fn manager(&self, class: FreeSpaceClass, size: u64) -> FreeSpaceManager {
        match self.joined {
            true => FreeSpaceManager::RawData,
            false => self.policy.manager(class, size),
        }
    }

    /// Whether the file has holes, and blocks in use have left some.
    pub(crate) fn left_holes(&self) -> bool {
        self.released.load(Ordering::Relaxed) && self.free_managers.load(Ordering::Acquire) != 0
    }

    /// The holes in the file, by address.
    pub(crate) fn hole_ranges(&self) -> Vec<std::ops::Range<u64>> {
        let list = self.free_list.lock().unwrap();
        list.iter().map(|b| b.addr..b.addr + b.len).collect()
    }

    /// [`allocate`](Self::allocate) at the end of a file with no page
    /// structure, whatever holes it has.
    pub(crate) fn allocate_end(&self, size: u64) -> u64 {
        self.eof.fetch_add(size, Ordering::AcqRel)
    }

    /// [`allocate`](Self::allocate) from the lowest hole that fits, if any
    /// does.
    pub(crate) fn allocate_hole(&self, size: u64, class: FreeSpaceClass) -> Option<u64> {
        self.take_free(size, self.manager(class, size), 1, Pick::Lowest)
    }

    /// How many blocks of `len` bytes the holes in the file have room for.
    pub(crate) fn holes_for(&self, len: u64, class: FreeSpaceClass) -> usize {
        let manager = self.manager(class, len);
        let list = self.free_list.lock().unwrap();
        let holes = list.iter().filter(|b| b.manager == manager);
        holes.map(|b| (b.len / len) as usize).sum()
    }

    /// Snapshot of the free list, as `(addr, len)` sorted by address with
    /// adjacent blocks already merged.
    ///
    /// The set a persisting file writes to its free-space manager on close,
    /// and the seam a reclamation test asserts on where the file size cannot
    /// show the reuse — a session that reuses the freed space immediately, or
    /// one whose file is dominated by something else.
    #[cfg(test)]
    pub(crate) fn free_blocks(&self) -> Vec<(u64, u64)> {
        self.free_list
            .lock()
            .unwrap()
            .iter()
            .map(|b| (b.addr, b.len))
            .collect()
    }

    /// Snapshot of the free list with each block's class, the form the close
    /// splits across the file's managers.
    pub(crate) fn free_extents(&self) -> Vec<FreeBlock> {
        let mut blocks = self.free_list.lock().unwrap().clone();
        if let Some(kept) = &self.kept {
            blocks.extend_from_slice(&kept.lock().unwrap());
            blocks.sort_unstable_by_key(|b| b.addr);
            blocks.dedup_by(|b, a| {
                let joins = a.addr + a.len == b.addr && self.joins(a, b);
                if joins {
                    a.len += b.len;
                }
                joins
            });
        }
        blocks
    }

    /// Install `blocks` as the whole free list, replacing what is there.
    ///
    /// How a reopen puts the sections a file's free-space managers recorded
    /// back into circulation. They go in one at a time through the same
    /// [`insert_section`](Self::insert_section) every release uses, so the
    /// merge rules have one owner: sections that libhdf5 left separate because
    /// they sit in different managers, or in different pages of one, stay
    /// separate here too, and two that it would have merged merge. `blocks`
    /// must be non-overlapping, and need not be aligned — a file's sections
    /// sit at whatever addresses the file gave them.
    pub(crate) fn reset_free_list(&self, blocks: &[FreeBlock]) {
        let mut list = self.free_list.lock().unwrap();
        list.clear();
        for &block in blocks.iter().filter(|b| b.len > 0) {
            self.insert_section(&mut list, block);
        }
        self.publish(&list);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const META: FreeSpaceClass = FreeSpaceClass::Metadata;
    const RAW: FreeSpaceClass = FreeSpaceClass::RawData;

    /// A metadata free block, which is what every test that does not care
    /// about the class is exercising.
    fn block(addr: u64, len: u64) -> FreeBlock {
        FreeBlock {
            addr,
            len,
            manager: FreeSpaceManager::Metadata,
        }
    }

    #[test]
    fn a_replaced_block_goes_to_the_smallest_space_that_fits() {
        let replace = |free: &[(u64, u64)], new_len| {
            let alloc = FileAllocator::new(1000);
            for &(addr, len) in free {
                alloc.free(addr, len, RAW);
            }
            let addr = alloc.replace(500, 100, new_len, RAW);
            (addr, alloc.free_blocks(), alloc.eof())
        };
        // Its own, whole or in part.
        assert_eq!(replace(&[], 60), (500, vec![], 1000));
        assert_eq!(replace(&[(100, 200)], 60), (500, vec![(100, 200)], 1000));
        // Its own with a hole beside it.
        assert_eq!(replace(&[(600, 50)], 130), (500, vec![(630, 20)], 1000));
        assert_eq!(replace(&[(450, 50)], 130), (450, vec![], 1000));
        // A smaller one.
        assert_eq!(replace(&[(100, 70)], 60), (100, vec![(160, 10)], 1000));
        // None is large enough.
        assert_eq!(replace(&[(450, 50)], 160), (1000, vec![(450, 50)], 1160));

        // At the end of the file it grows there.
        let alloc = FileAllocator::new(600);
        assert_eq!(alloc.replace(500, 100, 160, RAW), 500);
        assert_eq!((alloc.free_blocks(), alloc.eof()), (vec![], 660));
    }

    /// Every byte is of one block or free, whatever was replaced.
    #[test]
    fn replaced_blocks_share_no_space() {
        for policy in [SpacePolicy::Aggr, SpacePolicy::Paged { page: 512 }] {
            for seed in 1..200 {
                let alloc = FileAllocator::with_policy(1024, policy);
                let mut x: u64 = seed;
                let mut next = |n: u64| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (x >> 33) % n
                };
                let mut live: Vec<(u64, u64)> = Vec::new();
                for step in 0..80 {
                    let most = if next(5) == 0 { 1500 } else { 200 };
                    let len = 1 + next(most);
                    if live.len() < 4 || next(3) == 0 {
                        live.push((alloc.allocate(len, RAW), len));
                    } else {
                        let at = next(live.len() as u64) as usize;
                        let (old, old_len) = live.swap_remove(at);
                        if next(3) == 0 {
                            alloc.free(old, old_len, RAW);
                        } else {
                            let addr = alloc.replace(old, old_len, len, RAW);
                            live.push((addr, len));
                            let (end, old_end) = (addr + len, old + old_len);
                            for (from, to) in [(old, old_end.min(addr)), (old.max(end), old_end)] {
                                if from < to {
                                    alloc.record(
                                        from,
                                        to - from,
                                        alloc.policy.manager(RAW, old_len),
                                    );
                                }
                            }
                        }
                    }
                    let mut all = alloc.free_blocks();
                    all.extend(&live);
                    all.sort_unstable();
                    let end = all.iter().fold(1024, |end, &(addr, len)| {
                        assert_eq!(addr, end, "{policy:?}, seed {seed}, step {step}");
                        addr + len
                    });
                    assert_eq!(end, alloc.eof(), "{policy:?}, seed {seed}, step {step}");
                }
            }
        }
    }

    /// Adjacent blocks merge only inside one manager: `H5FS__sect_merge` is
    /// called per manager, so two sections that touch across the metadata /
    /// raw-data line are two sections upstream too.
    #[test]
    fn adjacent_blocks_of_different_classes_do_not_merge() {
        let alloc = FileAllocator::new(1024);
        alloc.free(100, 50, META);
        alloc.free(150, 50, RAW);
        assert_eq!(
            alloc.free_extents(),
            vec![
                FreeBlock {
                    addr: 100,
                    len: 50,
                    manager: FreeSpaceManager::Metadata
                },
                FreeBlock {
                    addr: 150,
                    len: 50,
                    manager: FreeSpaceManager::RawData
                },
            ]
        );
    }

    #[test]
    fn adjacent_blocks_of_one_class_merge() {
        let alloc = FileAllocator::new(1024);
        alloc.free(100, 50, RAW);
        alloc.free(150, 50, RAW);
        assert_eq!(
            alloc.free_extents(),
            vec![FreeBlock {
                addr: 100,
                len: 100,
                manager: FreeSpaceManager::RawData
            }]
        );
    }

    /// The block that fills a gap merges with a same-class neighbour on each
    /// side and leaves an other-class neighbour alone.
    #[test]
    fn a_gap_filler_merges_only_with_its_own_class() {
        let alloc = FileAllocator::new(1024);
        alloc.free(100, 20, META);
        alloc.free(140, 20, RAW);
        alloc.free(120, 20, META);
        assert_eq!(
            alloc.free_extents(),
            vec![
                FreeBlock {
                    addr: 100,
                    len: 40,
                    manager: FreeSpaceManager::Metadata
                },
                FreeBlock {
                    addr: 140,
                    len: 20,
                    manager: FreeSpaceManager::RawData
                },
            ]
        );
    }

    /// The remainder of a carved block stays in the manager the block was in
    /// — `H5MF__find_sect` re-adds it to the manager it carved it from.
    #[test]
    fn the_remainder_of_a_reused_block_keeps_its_manager() {
        let alloc = FileAllocator::new(1024);
        alloc.free(200, 64, RAW);
        assert_eq!(alloc.allocate(16, RAW), 200);
        assert_eq!(
            alloc.free_extents(),
            vec![FreeBlock {
                addr: 216,
                len: 48,
                manager: FreeSpaceManager::RawData
            }]
        );
    }

    /// A request is served out of its own manager and no other, which is what
    /// `H5MF_alloc` does — it asks `fs_man[fs_type]` alone. Space the raw-data
    /// manager holds is not space a metadata request may take, however well it
    /// would fit: the byte would come back to the metadata manager when it was
    /// released, and the file's two accounts would drift a block apart.
    #[test]
    fn a_request_is_not_served_out_of_another_managers_section() {
        let alloc = FileAllocator::new(1024);
        alloc.free(200, 64, RAW);
        assert_eq!(alloc.allocate(16, META), 1024, "took the raw-data section");
        assert_eq!(free_blocks(&alloc), vec![(200, 64)]);
    }

    #[test]
    fn basic_allocation() {
        let alloc = FileAllocator::new(48);
        let a = alloc.allocate(100, META);
        assert_eq!(a, 48);
        assert_eq!(alloc.eof(), 148);
    }

    /// A plain draw starts at the end of the file, as libhdf5's does at its
    /// default alignment of one. Only an aligned draw skips to a boundary,
    /// and the bytes it skips go on the list under its own class.
    #[test]
    fn alignment() {
        let alloc = FileAllocator::new(50); // not 8-aligned
        assert_eq!(alloc.allocate(10, META), 50);
        assert_eq!(alloc.allocate_aligned(10, RAW, 8), 64);
        assert_eq!(alloc.eof(), 74);
        assert_eq!(
            alloc.free_extents(),
            vec![FreeBlock {
                addr: 60,
                len: 4,
                manager: FreeSpaceManager::RawData
            }]
        );
    }

    /// Odd-sized draws of both classes, as a stream of compressed chunks and
    /// the index blocks between them makes them, tile the file: none leaves
    /// a fragment, so the list every later draw searches stays empty.
    #[test]
    fn odd_sized_draws_leave_nothing_on_the_list() {
        let alloc = FileAllocator::new(0);
        let mut end = 0;
        for (i, size) in [5u64, 13, 1, 7, 4093, 3].into_iter().enumerate() {
            let class = if i % 2 == 0 { RAW } else { META };
            assert_eq!(alloc.allocate(size, class), end);
            end += size;
        }
        assert_eq!(alloc.eof(), end);
        assert!(free_blocks(&alloc).is_empty());
        assert_eq!(alloc.free_managers.load(Ordering::Relaxed), 0);
    }

    /// A raw-data draw of 2048 bytes or more starts past a created file's
    /// first metadata block while the end is inside it, and what it skipped
    /// serves metadata; a smaller draw, a draw once the end is past the
    /// block, and a file without the block take the end of the file.
    #[test]
    fn a_large_raw_draw_skips_the_first_metadata_block() {
        let alloc = FileAllocator::new(48).with_meta_block();
        assert_eq!(alloc.allocate(2047, RAW), 48);
        assert_eq!(alloc.allocate(2048, RAW), 2095);
        assert!(free_blocks(&alloc).is_empty());

        let alloc = FileAllocator::new(48).with_meta_block();
        assert_eq!(alloc.allocate(2048, RAW), 2048);
        assert_eq!(free_blocks(&alloc), [(48, 2000)]);
        assert!(!alloc.may_hold(FreeSpaceManager::RawData));
        assert_eq!(alloc.allocate(64, RAW), 4096);
        assert_eq!(alloc.allocate(64, META), 48);
        assert_eq!(alloc.allocate(4096, RAW), 4160);

        let alloc = FileAllocator::new(48);
        assert_eq!(alloc.allocate(2048, RAW), 48);
    }

    #[test]
    fn zero_size_allocation() {
        let alloc = FileAllocator::new(48);
        let a = alloc.allocate(0, META);
        assert_eq!(a, 48);
        assert_eq!(alloc.eof(), 48);
    }

    #[test]
    fn successive_allocations() {
        let alloc = FileAllocator::new(0);
        let a1 = alloc.allocate(10, META);
        let a2 = alloc.allocate(20, META);
        let a3 = alloc.allocate(5, META);
        assert_eq!(a1, 0);
        assert_eq!(a2, 10);
        assert_eq!(a3, 30);
    }

    // Concurrent allocation must hand out distinct, non-overlapping ranges
    // — the property the fine-grained-locking writer relies on to let
    // threads claim chunk space without a global lock. Half the threads draw
    // aligned, so the fragments they release race the plain draws that
    // reuse them.
    #[test]
    fn concurrent_allocations_are_disjoint() {
        use std::sync::Arc;
        use std::thread;

        let alloc = Arc::new(FileAllocator::new(0));
        let n_threads = 8;
        let per_thread = 1000;
        let size = 7u64; // unaligned, so every aligned draw skips bytes

        let mut handles = Vec::new();
        for t in 0..n_threads {
            let a = Arc::clone(&alloc);
            handles.push(thread::spawn(move || {
                let align = if t % 2 == 0 { 1 } else { 8 };
                let mut offs = Vec::with_capacity(per_thread);
                for _ in 0..per_thread {
                    let off = a.allocate_aligned(size, META, align);
                    assert_eq!(off % align, 0, "offset {off} not {align}-aligned");
                    offs.push(off);
                }
                offs
            }));
        }
        let mut all: Vec<u64> = handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect();
        all.sort_unstable();
        for w in all.windows(2) {
            assert!(
                w[1] >= w[0] + size,
                "ranges overlap: {} + {} > {}",
                w[0],
                size,
                w[1]
            );
        }
        assert_eq!(all.len(), n_threads * per_thread);
        // Every byte below the end of the file is either handed out or on
        // the list: no skipped byte went unrecorded.
        let recorded: u64 = free_blocks(&alloc).iter().map(|(_, len)| len).sum();
        assert_eq!(all.len() as u64 * size + recorded, alloc.eof());
    }

    /// Snapshot of the free list for assertions.
    fn free_blocks(alloc: &FileAllocator) -> Vec<(u64, u64)> {
        alloc.free_blocks()
    }

    #[test]
    fn freed_block_is_reused_before_the_file_grows() {
        let alloc = FileAllocator::new(0);
        let a = alloc.allocate(64, META);
        alloc.allocate(64, META);
        let eof_before = alloc.eof();

        alloc.free(a, 64, META);
        assert_eq!(alloc.allocate(64, META), a, "exact-fit reuse");
        assert_eq!(alloc.eof(), eof_before, "file must not grow on reuse");
        assert!(free_blocks(&alloc).is_empty());
    }

    /// A partial reuse hands out exactly the bytes asked for, so the remainder
    /// starts wherever that ends — aligned or not. Rounding the draw up would
    /// bury the difference inside a live allocation, where no free-space
    /// manager can record it.
    #[test]
    fn reusing_part_of_a_block_leaves_exactly_the_undrawn_remainder() {
        let alloc = FileAllocator::new(0);
        let a = alloc.allocate(64, META);
        alloc.allocate(8, META);
        let eof_before = alloc.eof();

        alloc.free(a, 64, META);
        assert_eq!(alloc.allocate(10, META), a);
        assert_eq!(free_blocks(&alloc), vec![(a + 10, 54)]);
        // An aligned draw out of the rest starts on the boundary; the six
        // bytes that costs stay on the list instead of disappearing into the
        // allocation before them.
        assert_eq!(alloc.allocate_aligned(48, META, 8), a + 16);
        assert_eq!(free_blocks(&alloc), vec![(a + 10, 6)]);
        assert_eq!(alloc.eof(), eof_before);
    }

    /// An aligned draw from an unaligned end of file leaves the bytes between
    /// that end and the next boundary held by nothing, so `allocate_aligned`
    /// records them rather than stepping over them — `H5MF__aggr_alloc` hands the same fragment to
    /// `H5MF_xfree` (H5MFaggr.c:339-341). That is what lets the managers'
    /// own blocks come out of this allocator at all: `settle_free_space_managers`
    /// re-reads the section set each round, so a fragment one round leaves is
    /// inside the set the next round records, and no byte below the end of
    /// the file is outside every account.
    #[test]
    fn allocating_at_the_end_leaves_no_alignment_gap() {
        let alloc = FileAllocator::new(0);
        alloc.allocate(5, META);
        assert_eq!(alloc.eof(), 5);

        // 5 is not a multiple of eight, so the draw starts at 8 — and 5..8
        // lands on the free list instead of becoming a byte no structure
        // holds and no manager names.
        assert_eq!(alloc.allocate_aligned(16, META, 8), 8);
        assert_eq!(alloc.eof(), 24);
        assert_eq!(free_blocks(&alloc), vec![(5, 3)]);

        // Every byte below the end of the file is now either allocated or on
        // the list: 0..5 and 8..24 are held, 5..8 is recorded.
        let recorded: u64 = free_blocks(&alloc).iter().map(|(_, len)| len).sum();
        assert_eq!(5 + 16 + recorded, alloc.eof());
    }

    #[test]
    fn a_request_larger_than_every_free_block_grows_the_file() {
        let alloc = FileAllocator::new(0);
        let a = alloc.allocate(32, META);
        alloc.allocate(32, META);
        let eof_before = alloc.eof();

        alloc.free(a, 32, META);
        let big = alloc.allocate(33, META);
        assert_eq!(big, eof_before, "must come from the end of the file");
        assert_eq!(
            free_blocks(&alloc),
            vec![(a, 32)],
            "the block that did not fit stays available"
        );
    }

    #[test]
    fn best_fit_picks_the_smallest_sufficient_block() {
        let alloc = FileAllocator::new(0);
        // Separators keep the three blocks apart, so freeing them cannot
        // merge them into one and the choice between them is a real one.
        let small = alloc.allocate(16, META);
        alloc.allocate(8, META);
        let mid = alloc.allocate(32, META);
        alloc.allocate(8, META);
        let big = alloc.allocate(64, META);
        alloc.allocate(8, META);
        alloc.free(big, 64, META);
        alloc.free(small, 16, META);
        alloc.free(mid, 32, META);

        assert_eq!(
            alloc.allocate(20, META),
            mid,
            "20 fits 32 more tightly than 64"
        );
        assert_eq!(alloc.allocate(16, META), small);
        assert_eq!(alloc.allocate(64, META), big);
    }

    #[test]
    fn adjacent_freed_blocks_merge() {
        let alloc = FileAllocator::new(0);
        let a = alloc.allocate(32, META);
        let b = alloc.allocate(32, META);
        let c = alloc.allocate(32, META);
        alloc.allocate(8, META);

        // Free the outer two first: they are not adjacent, so they stay apart.
        alloc.free(a, 32, META);
        alloc.free(c, 32, META);
        assert_eq!(free_blocks(&alloc), vec![(a, 32), (c, 32)]);

        // Filling the hole between them collapses all three into one block,
        // which is then large enough for a 96-byte request.
        alloc.free(b, 32, META);
        assert_eq!(free_blocks(&alloc), vec![(a, 96)]);
        let eof_before = alloc.eof();
        assert_eq!(alloc.allocate(96, META), a);
        assert_eq!(alloc.eof(), eof_before);
    }

    #[test]
    fn try_extend_grows_the_file_when_the_block_ends_at_eof() {
        let alloc = FileAllocator::new(0);
        let a = alloc.allocate(64, META);
        assert!(alloc.try_extend(a, 64, 32, META));
        assert_eq!(alloc.eof(), 96);
        // The extension owns [64, 96): the next allocation starts after it.
        assert_eq!(alloc.allocate(8, META), 96);
    }

    #[test]
    fn try_extend_consumes_the_front_of_an_adjacent_free_block() {
        let alloc = FileAllocator::new(0);
        let a = alloc.allocate(64, META);
        let b = alloc.allocate(64, META);
        alloc.allocate(8, META); // pin: the freed block is not at EOF
        alloc.free(b, 64, META);

        assert!(alloc.try_extend(a, 64, 16, META));
        assert_eq!(free_blocks(&alloc), vec![(b + 16, 48)]);
        // Growing into the whole remainder empties the list.
        assert!(alloc.try_extend(a, 80, 48, META));
        assert!(free_blocks(&alloc).is_empty());
    }

    #[test]
    fn try_extend_fails_without_room_past_the_block() {
        let alloc = FileAllocator::new(0);
        let a = alloc.allocate(64, META);
        alloc.allocate(64, META); // live block right after `a`
        let c = alloc.allocate(16, META);
        alloc.allocate(8, META); // keeps `c` off the end of the file
        alloc.free(c, 16, META); // free space exists, but not at a + 64

        assert!(!alloc.try_extend(a, 64, 8, META));
        assert_eq!(free_blocks(&alloc), vec![(c, 16)], "nothing consumed");
    }

    #[test]
    fn try_extend_fails_when_the_adjacent_block_is_too_small() {
        let alloc = FileAllocator::new(0);
        let a = alloc.allocate(64, META);
        let b = alloc.allocate(32, META);
        alloc.allocate(8, META);
        alloc.free(b, 32, META);

        assert!(!alloc.try_extend(a, 64, 40, META), "32 free < 40 wanted");
        assert_eq!(free_blocks(&alloc), vec![(b, 32)], "nothing consumed");
    }

    /// A section read out of a file's free-space manager starts wherever the
    /// file put it. An aligned draw out of it still comes back aligned, and
    /// the bytes alignment skipped stay free rather than becoming untracked
    /// slack.
    #[test]
    fn an_unaligned_block_is_carved_from_its_first_aligned_address() {
        let alloc = FileAllocator::new(4096);
        alloc.reset_free_list(&[block(185, 15)]);

        assert_eq!(alloc.allocate_aligned(8, META, 8), 192);
        // The seven bytes before 192 stay on the list; the block ends exactly
        // where the allocation does, so there is no tail.
        assert_eq!(free_blocks(&alloc), vec![(185, 7)]);
        assert_eq!(
            alloc.eof(),
            4096,
            "the file must not grow while it has room"
        );
    }

    /// Both remainders at once: the head alignment skipped and the tail the
    /// allocation did not reach.
    #[test]
    fn carving_an_unaligned_block_keeps_the_head_and_the_tail() {
        let alloc = FileAllocator::new(4096);
        alloc.reset_free_list(&[block(2038, 100)]);

        assert_eq!(alloc.allocate_aligned(16, META, 8), 2040);
        assert_eq!(free_blocks(&alloc), vec![(2038, 2), (2056, 82)]);
    }

    /// A draw that takes a block's usable part to its end leaves only the head
    /// alignment cost, and nothing past the block: the draw is `size`, never
    /// `size` rounded up.
    #[test]
    fn a_block_whose_usable_part_exactly_fits_leaves_only_the_head() {
        let alloc = FileAllocator::new(4096);
        alloc.reset_free_list(&[block(2038, 12)]);

        // Ten usable bytes from 2040, and ten are asked for.
        assert_eq!(alloc.allocate_aligned(10, META, 8), 2040);
        assert_eq!(free_blocks(&alloc), vec![(2038, 2)]);
    }

    /// Best fit is by what a block can hand out, not by its length: for an
    /// aligned draw the longer but badly aligned block loses to the shorter
    /// aligned one.
    #[test]
    fn best_fit_measures_the_usable_part_of_a_block() {
        let alloc = FileAllocator::new(4096);
        alloc.reset_free_list(&[block(1001, 9), block(2000, 8)]);

        assert_eq!(alloc.allocate_aligned(8, META, 8), 2000);
        assert_eq!(free_blocks(&alloc), vec![(1001, 9)]);
        // Nothing left can hold eight aligned bytes, so the file grows.
        assert_eq!(alloc.allocate_aligned(8, META, 8), 4096);
    }

    #[test]
    fn freeing_nothing_is_a_no_op() {
        let alloc = FileAllocator::new(0);
        let a = alloc.allocate(16, META);
        alloc.allocate(8, META); // keeps `a` off the end of the file
        alloc.free(a, 0, META);
        assert!(free_blocks(&alloc).is_empty());
        // A zero-size request never consumes a free block either.
        alloc.free(a, 16, META);
        assert_eq!(alloc.allocate(0, META), alloc.eof());
        assert_eq!(free_blocks(&alloc), vec![(a, 16)]);
    }

    /// Space at the end of the file is given back to the file rather than
    /// recorded: `H5MF__sect_simple_shrink` lowers the EOA by the whole
    /// section, because a manager that recorded it would be naming bytes the
    /// superblock's own end-of-file address says are not there.
    #[test]
    fn freeing_the_end_of_the_file_shrinks_it() {
        let alloc = FileAllocator::new(0);
        alloc.allocate(64, META);
        let b = alloc.allocate(32, META);
        alloc.free(b, 32, META);
        assert_eq!(alloc.eof(), 64);
        assert!(free_blocks(&alloc).is_empty());
    }

    /// The shrink takes the merged section, not the block just released:
    /// `H5FS__sect_merge` runs before the shrink callback, so a block released
    /// against a section that already reached the end gives back both.
    #[test]
    fn a_release_that_merges_into_the_end_of_the_file_shrinks_all_of_it() {
        let alloc = FileAllocator::new(0);
        alloc.allocate(64, META);
        let b = alloc.allocate(32, META);
        let c = alloc.allocate(16, META);
        alloc.allocate(8, RAW); // raw-data space, which cannot merge with `c`
        alloc.free(c, 16, META);
        assert_eq!(alloc.eof(), 120, "a metadata block behind live space");
        alloc.free(112, 8, RAW);
        assert_eq!(alloc.eof(), 112, "only the raw-data block came back");
        alloc.free(b, 32, META);
        assert_eq!(alloc.eof(), 64, "the merged metadata section came back");
        assert!(free_blocks(&alloc).is_empty());
    }

    /// A paged file's small draw starts on the alignment it asks for, carved
    /// out of a page's remainder like any other section, and the byte it
    /// skips stays recorded. Contiguous storage asks for eight, and a byte
    /// dataset of odd length before it used to push it off the boundary.
    #[test]
    fn a_paged_small_draw_is_carved_at_its_alignment() {
        let page = 4096;
        let alloc = FileAllocator::with_policy(0, SpacePolicy::Paged { page });
        assert_eq!(alloc.allocate(7, RAW), 0);
        assert_eq!(alloc.allocate_aligned(64, RAW, 8), 8);
        assert_eq!(free_blocks(&alloc), vec![(7, 1), (72, page - 72)]);
        // A fresh page starts on the grid, so a draw from it is aligned.
        assert_eq!(alloc.allocate_aligned(64, META, 8), page);
        assert_eq!(alloc.allocate(5, META), page + 64);
        assert_eq!(alloc.allocate_aligned(16, META, 8), page + 72);
        assert_eq!(
            free_blocks(&alloc),
            vec![
                (7, 1),
                (72, page - 72),
                (page + 69, 3),
                (page + 88, page - 88)
            ]
        );
    }

    /// H5Pset_file_space_page_size only bounds the page size, so the grid is
    /// every multiple of a page that is not a power of two as well.
    #[test]
    fn a_page_size_that_is_not_a_power_of_two_keeps_its_grid() {
        let page = 513;
        let alloc = FileAllocator::with_policy(0, SpacePolicy::Paged { page });
        assert_eq!(alloc.allocate(7, RAW), 0);
        assert_eq!(alloc.allocate(1000, RAW), page);
        assert_eq!(alloc.eof(), 3 * page);
        // A fresh page off the 8-byte grid is carved at the alignment, or at
        // its start when the aligned draw would run past the page.
        assert_eq!(alloc.allocate_aligned(64, META, 8), 3 * page + 5);
        assert_eq!(alloc.allocate_aligned(511, META, 8), 4 * page);
        // A freed run of pages is drawn from at its first boundary.
        alloc.free(page, 1000, RAW);
        assert_eq!(alloc.allocate(page, META), page);
    }

    /// A paged file gives back whole pages and keeps what is below the page
    /// boundary, so its end stays on the grid — `H5MF__sect_large_shrink`.
    #[test]
    fn a_paged_file_shrinks_by_whole_pages() {
        let page = 4096;
        let alloc = FileAllocator::with_policy(0, SpacePolicy::Paged { page });
        alloc.allocate(64, META); // takes page 0, records the rest of it
        let big = alloc.allocate(3 * page, META);
        assert_eq!(big, page);
        assert_eq!(alloc.eof(), 4 * page);
        // Giving back two of the three pages leaves the end on a boundary.
        alloc.free(2 * page, 2 * page, META);
        assert_eq!(alloc.eof(), 2 * page);
        assert_eq!(free_blocks(&alloc), vec![(64, page - 64)]);
    }
}
