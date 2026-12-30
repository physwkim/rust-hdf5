//! A fixed array's data block as the writer holds it: its entries, and which
//! of them the file does not have yet.
//!
//! libhdf5 caches a paged block as its prefix and one entry per page
//! (`H5FA_set`, H5FA.c:385-415 at 1.10): setting an entry dirties its page,
//! and the first set in a page also creates the page, which dirties the
//! prefix whose bitmap records it. A flush writes those and nothing else, so
//! its cost follows the entries set, not the array's length.

use std::collections::BTreeSet;

use crate::format::chunk_index::fixed_array::{
    encode_filtered_page, encode_unfiltered_page, FixedArrayDataBlock,
    FixedArrayFilteredChunkElement, FixedArrayHeader, FixedArrayPagedPrefix, FA_CLIENT_FILT_CHUNK,
};
use crate::format::{FormatContext, UNDEF_ADDR};
use crate::io::IoResult;

pub(crate) struct FaBlock {
    entries: FixedArrayDataBlock,
    pages: Pages,
}

enum Pages {
    /// One image under one checksum: any change rewrites it.
    Unpaged { changed: bool },
    Paged {
        page_nelmts: usize,
        /// The page-init bitmap, MSB first: pages created so far.
        created: Vec<u8>,
        /// Pages set since the last write.
        changed: BTreeSet<usize>,
        /// Whether a page was created since the last write.
        prefix: bool,
    },
}

impl FaBlock {
    /// A new array's block: every entry undefined and no page created, so
    /// what is due is the prefix alone, or the whole image of an unpaged
    /// block. `None` where the entries cannot be allocated.
    pub(crate) fn empty(hdr: &FixedArrayHeader, header_addr: u64) -> Option<Self> {
        let entries = FixedArrayDataBlock::try_empty(hdr, header_addr)?;
        Some(Self {
            pages: Pages::new(hdr, &entries, true),
            entries,
        })
    }

    /// A block read from the file, which has all of it. A page holding a
    /// defined entry is a created one.
    pub(crate) fn loaded(hdr: &FixedArrayHeader, entries: FixedArrayDataBlock) -> Self {
        Self {
            pages: Pages::new(hdr, &entries, false),
            entries,
        }
    }

    pub(crate) fn elements(&self) -> &[u64] {
        &self.entries.elements
    }

    pub(crate) fn filtered_elements(&self) -> &[FixedArrayFilteredChunkElement] {
        &self.entries.filtered_elements
    }

    pub(crate) fn set(&mut self, idx: usize, addr: u64) {
        self.entries.elements[idx] = addr;
        self.pages.touch(idx);
    }

    pub(crate) fn set_filtered(&mut self, idx: usize, entry: FixedArrayFilteredChunkElement) {
        self.entries.filtered_elements[idx] = entry;
        self.pages.touch(idx);
    }

    /// Where entry `idx` is: the offset from the block's address and the
    /// length of the image it shares a checksum with, and where in that image
    /// the entry starts. `None` in a page not created yet.
    pub(crate) fn place(
        &self,
        ctx: &FormatContext,
        hdr: &FixedArrayHeader,
        idx: usize,
    ) -> Option<(u64, usize, usize)> {
        let nelmts = self.filtered_elements().len().max(self.elements().len());
        let size = usize::from(hdr.element_size);
        match &self.pages {
            Pages::Unpaged { .. } => {
                let prefix = 6 + usize::from(ctx.sizeof_addr);
                Some((0, prefix + nelmts * size + 4, prefix + idx * size))
            }
            Pages::Paged {
                page_nelmts,
                created,
                ..
            } => {
                let page = idx / page_nelmts;
                if created[page / 8] & (0x80 >> (page % 8)) == 0 {
                    return None;
                }
                let first = page * page_nelmts;
                let len = (nelmts - first).min(*page_nelmts) * size + 4;
                Some((page_offset(ctx, hdr, page), len, (idx - first) * size))
            }
        }
    }

    /// Whether the file lacks a change.
    pub(crate) fn is_due(&self) -> bool {
        match &self.pages {
            Pages::Unpaged { changed } => *changed,
            Pages::Paged {
                changed, prefix, ..
            } => *prefix || !changed.is_empty(),
        }
    }

    /// Count the whole block, every page created so far, as what the file
    /// lacks: it is about to go to an address that has none of it.
    /// It names the header at `header_addr`.
    pub(crate) fn touch_all(&mut self, header_addr: u64) {
        self.entries.header_addr = header_addr;
        match &mut self.pages {
            Pages::Unpaged { changed } => *changed = true,
            Pages::Paged {
                created,
                changed,
                prefix,
                ..
            } => {
                changed.extend(
                    (0..created.len() * 8).filter(|p| created[p / 8] & (0x80 >> (p % 8)) != 0),
                );
                *prefix = true;
            }
        }
    }

    /// Hand `write` every change the file lacks, at offsets from the block's
    /// address.
    pub(crate) fn store(
        &mut self,
        ctx: &FormatContext,
        hdr: &FixedArrayHeader,
        mut write: impl FnMut(u64, &[u8]) -> IoResult<()>,
    ) -> IoResult<()> {
        for (offset, bytes) in self.due_writes(ctx, hdr) {
            write(offset, &bytes)?;
        }
        self.written();
        Ok(())
    }

    /// The writes [`store`](Self::store) makes, at offsets from the block's
    /// address: each changed page, then the prefix if a page was created, so
    /// a SWMR reader the new bitmap sends to a page finds it.
    pub(super) fn due_writes(
        &self,
        ctx: &FormatContext,
        hdr: &FixedArrayHeader,
    ) -> Vec<(u64, Vec<u8>)> {
        match &self.pages {
            Pages::Unpaged { changed: false } => Vec::new(),
            Pages::Unpaged { changed: true } => {
                let image = if hdr.client_id == FA_CLIENT_FILT_CHUNK {
                    self.entries
                        .encode_filtered(ctx, filtered_size_len(ctx, hdr))
                } else {
                    self.entries.encode_unfiltered(ctx)
                };
                vec![(0, image)]
            }
            Pages::Paged {
                created,
                changed,
                prefix,
                ..
            } => {
                let mut writes: Vec<(u64, Vec<u8>)> = changed
                    .iter()
                    .map(|&p| {
                        (
                            page_offset(ctx, hdr, p),
                            encode_page(ctx, hdr, &self.entries, p),
                        )
                    })
                    .collect();
                if *prefix {
                    writes.push((
                        0,
                        encode_prefix(ctx, hdr, self.entries.header_addr, created),
                    ));
                }
                writes
            }
        }
    }

    fn written(&mut self) {
        match &mut self.pages {
            Pages::Unpaged { changed } => *changed = false,
            Pages::Paged {
                changed, prefix, ..
            } => {
                changed.clear();
                *prefix = false;
            }
        }
    }
}

impl Pages {
    fn new(hdr: &FixedArrayHeader, entries: &FixedArrayDataBlock, fresh: bool) -> Self {
        if !hdr.is_paged() {
            return Pages::Unpaged { changed: fresh };
        }
        let page_nelmts = hdr.dblk_page_nelmts() as usize;
        Pages::Paged {
            page_nelmts,
            created: defined_pages(hdr, entries),
            changed: BTreeSet::new(),
            prefix: fresh,
        }
    }

    fn touch(&mut self, idx: usize) {
        match self {
            Pages::Unpaged { changed } => *changed = true,
            Pages::Paged {
                page_nelmts,
                created,
                changed,
                prefix,
            } => {
                let p = idx / *page_nelmts;
                let bit = 0x80u8 >> (p % 8);
                if created[p / 8] & bit == 0 {
                    created[p / 8] |= bit;
                    *prefix = true;
                }
                changed.insert(p);
            }
        }
    }
}

/// The page-init bitmap of a paged block whose pages are those holding a
/// defined entry.
pub(super) fn defined_pages(hdr: &FixedArrayHeader, entries: &FixedArrayDataBlock) -> Vec<u8> {
    let npages = hdr.npages() as usize;
    let page_nelmts = hdr.dblk_page_nelmts() as usize;
    let mut bitmap = vec![0u8; npages.div_ceil(8)];
    for p in 0..npages {
        let defined = if hdr.client_id == FA_CLIENT_FILT_CHUNK {
            let n = entries.filtered_elements.len();
            entries.filtered_elements[page_range(p, page_nelmts, n)]
                .iter()
                .any(|e| e.address != UNDEF_ADDR)
        } else {
            let n = entries.elements.len();
            entries.elements[page_range(p, page_nelmts, n)]
                .iter()
                .any(|&a| a != UNDEF_ADDR)
        };
        if defined {
            bitmap[p / 8] |= 0x80u8 >> (p % 8);
        }
    }
    bitmap
}

/// The prefix of a paged block: header address and page-init bitmap.
pub(super) fn encode_prefix(
    ctx: &FormatContext,
    hdr: &FixedArrayHeader,
    header_addr: u64,
    created: &[u8],
) -> Vec<u8> {
    FixedArrayPagedPrefix {
        client_id: hdr.client_id,
        header_addr,
        page_init_bitmap: created.to_vec(),
        prefix_size: prefix_size(ctx, hdr),
    }
    .encode(ctx)
}

/// Page `p` of a paged block, from its offset: entries and checksum.
pub(super) fn encode_page(
    ctx: &FormatContext,
    hdr: &FixedArrayHeader,
    entries: &FixedArrayDataBlock,
    p: usize,
) -> Vec<u8> {
    let page_nelmts = hdr.dblk_page_nelmts() as usize;
    if hdr.client_id == FA_CLIENT_FILT_CHUNK {
        let all = &entries.filtered_elements;
        encode_filtered_page(
            &all[page_range(p, page_nelmts, all.len())],
            ctx,
            filtered_size_len(ctx, hdr),
        )
    } else {
        let all = &entries.elements;
        encode_unfiltered_page(&all[page_range(p, page_nelmts, all.len())], ctx)
    }
}

/// Where page `p` starts in a paged block: past the prefix, every page
/// before it a full stride (H5FA.c:388-389).
pub(super) fn page_offset(ctx: &FormatContext, hdr: &FixedArrayHeader, p: usize) -> u64 {
    let stride = hdr.dblk_page_nelmts() * hdr.element_size as u64 + 4;
    prefix_size(ctx, hdr) as u64 + p as u64 * stride
}

fn prefix_size(ctx: &FormatContext, hdr: &FixedArrayHeader) -> usize {
    4 + 1 + 1 + ctx.sizeof_addr as usize + (hdr.npages() as usize).div_ceil(8) + 4
}

fn page_range(p: usize, page_nelmts: usize, n: usize) -> std::ops::Range<usize> {
    p * page_nelmts..((p + 1) * page_nelmts).min(n)
}

/// The chunk-size field of a filtered entry: libhdf5's element size is the
/// address, that field and the 4-byte filter mask.
fn filtered_size_len(ctx: &FormatContext, hdr: &FixedArrayHeader) -> usize {
    (hdr.element_size as usize).saturating_sub(ctx.sizeof_addr as usize + 4)
}
