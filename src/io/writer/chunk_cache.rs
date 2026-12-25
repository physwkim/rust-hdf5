//! A dataset's raw-data chunk cache in a write session, as libhdf5's
//! `H5D_rdcc_t` (H5Dchunk.c at eeba6ab8): every write, and every read in the
//! session, of a chunk no larger than the cache goes through it
//! (`H5D__chunk_lock`, `H5D__chunk_unlock`), and a written chunk is encoded
//! and stored when it is evicted or flushed.
//!
//! INVARIANT: while the cache holds chunk X, its entry is X's only authority,
//! and once a written X is evicted, its outgoing image is, until it is
//! stored: an entry a read makes for X meanwhile holds none of it
//! ([`Image::Leaving`]). One the storage has no room for waits there, and the next
//! operation that writes the dataset stores it first
//! ([`Hdf5Writer::store_refused_chunks`]). Both reach the file only through [`Hdf5Writer::store_chunk_images`],
//! before anything reads X's stored bytes or index entry: reads in the
//! session go through the cache ([`SessionChunks`],
//! [`Hdf5Writer::cached_chunk_image`]), a lookup of X's stored block stores X
//! first ([`Hdf5Writer::flush_cached_chunk`]), every gate that publishes a
//! dataset's index flushes its cache, and an extent change or delete that
//! rewrites or frees chunks empties it first. A chunk stored whole by any
//! other path supersedes X's entry and outgoing image
//! ([`DatasetCell::supersede_cached_chunk`]).

use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::{Begun, DatasetCell, GivenUp, Hdf5Writer, Refusal};
use crate::format::alloc::{copied, zeroed, NoRoom};
use crate::format::messages::dataspace::MAX_RANK;
use crate::format::messages::filter::{self, FilterPipeline};
use crate::io::reader::SessionChunks;
use crate::io::IoResult;

/// libhdf5 2.0's raw-data chunk cache defaults (H5Pfapl.c:89-99 at eeba6ab8).
const NSLOTS: u64 = 8191;
const NBYTES_MAX: u64 = 8 * 1024 * 1024;
const W0: f64 = 0.75;

/// Evicted images an operation lets wait before it stores them together,
/// one batch the pipeline encodes in parallel under `parallel`: the window a
/// whole-image chunk write encodes at a time.
const OUTGOING_BATCH: usize = 256;

/// Bytes of image buffers each thread keeps for its next images: libhdf5's
/// bound on all block free lists (`H5FL_blk_glb_mem_lim`, H5FL.c:45 at
/// eeba6ab8), the lists `H5D__chunk_mem_alloc` takes chunks from
/// (H5Dchunk.c:1606).
const FREE_BLOCK_BYTES: usize = 16 * 1024 * 1024;

/// Kept buffers by length, and the bytes they hold.
type FreeBlocks = (Vec<(usize, Vec<Vec<u8>>)>, usize);

thread_local! {
    /// Image buffers let go on this thread, by length: like the `H5FL_BLK`
    /// list, it outlives the dataset and file that freed them.
    static FREE_BLOCKS: std::cell::RefCell<FreeBlocks> =
        const { std::cell::RefCell::new((Vec::new(), 0)) };
}

/// A `len`-byte buffer for a chunk image, its bytes whatever they are: one an
/// image let go, or a new one.
fn take_block(len: usize) -> Result<Vec<u8>, NoRoom> {
    let kept = FREE_BLOCKS.with(|f| {
        let (lists, bytes) = &mut *f.borrow_mut();
        let block = lists.iter_mut().find(|(l, _)| *l == len)?.1.pop()?;
        *bytes -= len;
        Some(block)
    });
    kept.map_or_else(|| zeroed(len), Ok)
}

/// Keep `image`'s buffer for a later image while the kept ones stay within
/// [`FREE_BLOCK_BYTES`]; `H5FL_blk_free` frees blocks past that (H5FL.c:894).
fn free_block(image: Vec<u8>) {
    let len = image.len();
    FREE_BLOCKS.with(|f| {
        let (lists, bytes) = &mut *f.borrow_mut();
        if len == 0 || *bytes + len > FREE_BLOCK_BYTES {
            return;
        }
        *bytes += len;
        match lists.iter_mut().find(|(l, _)| *l == len) {
            Some((_, list)) => list.push(image),
            None => lists.push((len, vec![image])),
        }
    });
}

/// What an entry, or an outgoing image, holds.
enum Image {
    Dirty(Vec<u8>),
    Clean(Vec<u8>),
    /// Written whole by the write call in progress, whose buffer holds the
    /// bytes until the call packs them ([`Hdf5Writer::end_write_call`]) or
    /// [`Lending`] copies them, as it returns.
    Lent,
    /// [`Image::Dirty`] in the stored form the pipeline gave it while the
    /// write call that lent it still held its bytes, and opened back into
    /// its image when an access needs one ([`ChunkCache::open`]).
    DirtyPacked(Packed),
    /// [`Image::Clean`] in the stored form: a packed image a flush stored.
    CleanPacked(Packed),
    /// Handed to its store by a flush.
    Storing,
    /// Made room for by a read that is still decoding it.
    Loading,
    /// Met by a read while its evicted image waits to be stored: the image
    /// stays the chunk's one copy, and the entry takes it, clean, once it
    /// is stored, or goes with it ([`ChunkCache::settle`]).
    Leaving,
}

/// A written chunk on its way to the file.
#[derive(Clone, Copy)]
enum Stored<'a> {
    Image(&'a [u8]),
    Packed(&'a Packed),
}

/// A chunk's stored bytes, the pipeline that made them and the mask of the
/// filters they skipped.
pub(super) struct Packed {
    stored: Vec<u8>,
    mask: u32,
    pipeline: Arc<FilterPipeline>,
}

impl Packed {
    /// The image packed here, of `len` bytes.
    fn unpack(&self, len: usize) -> IoResult<Vec<u8>> {
        let mut image = take_block(len)?;
        let got = filter::reverse_filters_masked_into(
            &self.pipeline,
            &self.stored,
            self.mask,
            &mut image,
        )?;
        if got != len {
            return Err(crate::io::IoError::InvalidState(format!(
                "a packed chunk opened to {got} bytes, not its {len}"
            )));
        }
        Ok(image)
    }
}

impl Image {
    fn bytes(&self) -> Option<&[u8]> {
        match self {
            Image::Dirty(b) | Image::Clean(b) => Some(b),
            _ => None,
        }
    }

    /// What a store of it writes, for a written image.
    fn stored(&self) -> Option<Stored<'_>> {
        match self {
            Image::Dirty(b) => Some(Stored::Image(b)),
            Image::DirtyPacked(p) => Some(Stored::Packed(p)),
            _ => None,
        }
    }

    /// Whether it holds the chunk, as an image, packed, or in the image
    /// waiting to be stored.
    fn held(&self) -> bool {
        matches!(
            self,
            Image::Dirty(_)
                | Image::Clean(_)
                | Image::DirtyPacked(_)
                | Image::CleanPacked(_)
                | Image::Leaving
        )
    }
}

/// A chunk's scaled coordinates, held inline as `H5D_rdcc_ent_t::scaled`
/// holds them (H5Dpkg.h at eeba6ab8), so an entry allocates nothing of its
/// own.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Scaled {
    rank: usize,
    at: [u64; MAX_RANK],
}

impl Scaled {
    fn new(scaled: &[u64]) -> Self {
        let mut at = [0; MAX_RANK];
        at[..scaled.len()].copy_from_slice(scaled);
        Scaled {
            rank: scaled.len(),
            at,
        }
    }
}

impl std::ops::Deref for Scaled {
    type Target = [u64];
    fn deref(&self) -> &[u64] {
        &self.at[..self.rank]
    }
}

struct Entry {
    scaled: Scaled,
    image: Image,
    /// The image it has did not store, a full disk aside.
    unfit: bool,
    /// `H5D_rdcc_ent_t::rd_count` and `wr_count`: chunk bytes no read, and
    /// no write, has reached since the entry was made.
    unread: u64,
    unwritten: u64,
    /// The hash slot the entry occupies, or `None` once an extent change
    /// gave its slot to another entry and it waits to be evicted.
    slot: Option<u64>,
    prev: Option<usize>,
    next: Option<usize>,
}

impl Entry {
    fn unstored(&self) -> bool {
        matches!(
            self.image,
            Image::Dirty(_) | Image::DirtyPacked(_) | Image::Lent | Image::Storing
        )
    }
}

/// A written chunk's image, [`Image::Dirty`], [`Image::DirtyPacked`] or
/// [`Image::Lent`], evicted and not yet stored.
struct Outgoing {
    scaled: Scaled,
    image: Image,
}

/// An image's stored bytes and filter mask, as its pipeline encoded it.
type Encoded = (Vec<u8>, u32);

/// What `encode_chunk_images` encoded: each image's, and the pack's.
type Wave = (
    Vec<Option<IoResult<Encoded>>>,
    Option<Vec<IoResult<Encoded>>>,
);

/// One dataset's cache. Every method is a step of `H5D__chunk_lock`,
/// `H5D__chunk_unlock`, `H5D__chunk_cache_prune` or
/// `H5D__chunk_update_cache`; none writes the file.
pub(crate) struct ChunkCache {
    chunk_dims: Vec<u64>,
    chunk_bytes: u64,
    /// Whether `H5D__set_extent` changed the extent since the dataset was
    /// opened: it counts whole chunks where `H5D__chunk_init` counts partial
    /// ones too.
    moved: bool,
    /// `H5D_rdcc_t::scaled_encode_bits` the entries are hashed with, `Some`
    /// exactly while there are entries: they are a function of the extent
    /// and [`Self::moved`], so the first entry takes them from the extent
    /// then and an extent change rehashes only a cache that holds some.
    encode_bits: Option<Vec<u32>>,
    slots: HashMap<u64, usize, BuildHasherDefault<SlotHasher>>,
    /// Entries out of the slots: an extent change gave their slot to another
    /// entry, and their eviction has yet to succeed.
    unslotted: usize,
    entries: Vec<Option<Entry>>,
    vacant: Vec<usize>,
    /// Least recently used first.
    head: Option<usize>,
    tail: Option<usize>,
    nused: usize,
    nbytes_used: u64,
    /// How many entries are [`Image::Lent`].
    lent: usize,
    /// Written images evicted and not yet stored, in the order they left.
    outgoing: Vec<Outgoing>,
    /// How many of them, at the front, found the disk full already.
    waits: usize,
    /// How many times images were handed over to be stored.
    pub(super) stores: u64,
    /// Whether the cache is storing one of its own images: a chunk stored
    /// whole now is that image, and supersedes nothing.
    storing: bool,
}

/// A slot is a hash value already: spread it over the table's bits.
#[derive(Default)]
struct SlotHasher(u64);

impl Hasher for SlotHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("a slot is hashed as a u64")
    }
    fn write_u64(&mut self, slot: u64) {
        self.0 = slot.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

fn power2up_bits(n: u64) -> u32 {
    n.checked_next_power_of_two().map_or(63, u64::ilog2)
}

/// The bits of `dim`'s count of `chunk`-long chunks: rounded up as
/// `H5D__chunk_init` counts them (H5Dchunk.c:1141-1161), or down once the
/// extent has `moved`, as `H5D__set_extent` does (H5Dint.c:3106-3141).
fn dim_bits(dim: u64, chunk: u64, moved: bool) -> u32 {
    let chunk = chunk.max(1);
    power2up_bits(if moved {
        dim / chunk
    } else {
        dim.div_ceil(chunk)
    })
}

/// `scaled_encode_bits` of extent `dims`; a rank of 1 keeps none.
fn encode_bits(dims: &[u64], chunk_dims: &[u64], moved: bool) -> Vec<u32> {
    if dims.len() < 2 {
        return Vec::new();
    }
    dims.iter()
        .zip(chunk_dims)
        .map(|(&d, &c)| dim_bits(d, c, moved))
        .collect()
}

/// `H5D__chunk_hash_val` (H5Dchunk.c:4015).
fn hash(bits: &[u32], scaled: &[u64]) -> u64 {
    let mut val = scaled[0];
    for (&s, &b) in scaled.iter().zip(bits).skip(1) {
        val = (val << b) ^ s;
    }
    val % NSLOTS
}

impl ChunkCache {
    /// The cache of a dataset chunked as `chunk_dims` (`None` for a dataset
    /// that is not chunked).
    pub(super) fn new(chunk_dims: Option<&[u64]>, element_size: u64) -> Self {
        let chunk_dims = chunk_dims.unwrap_or_default().to_vec();
        ChunkCache {
            chunk_bytes: chunk_dims.iter().product::<u64>() * element_size,
            moved: false,
            encode_bits: None,
            slots: HashMap::default(),
            unslotted: 0,
            entries: Vec::new(),
            vacant: Vec::new(),
            head: None,
            tail: None,
            nused: 0,
            nbytes_used: 0,
            lent: 0,
            outgoing: Vec::new(),
            waits: 0,
            stores: 0,
            storing: false,
            chunk_dims,
        }
    }

    /// Whether a chunk of this dataset may enter: `H5D__chunk_lock` caches
    /// one no larger than the cache (H5Dchunk.c:4925).
    pub(super) fn admits_chunks(&self) -> bool {
        #[cfg(all(test, unix, feature = "deflate"))]
        if crate::io::full_disk::uncached() {
            return false;
        }
        !self.chunk_dims.is_empty() && self.chunk_bytes <= NBYTES_MAX
    }

    /// Whether the cache holds nothing, entry or outgoing image.
    pub(super) fn is_empty(&self) -> bool {
        self.nused == 0 && self.outgoing.is_empty()
    }

    fn entry(&self, id: usize) -> &Entry {
        self.entries[id].as_ref().expect("a linked entry is live")
    }

    fn entry_mut(&mut self, id: usize) -> &mut Entry {
        self.entries[id].as_mut().expect("a linked entry is live")
    }

    fn find(&self, scaled: &[u64]) -> Option<usize> {
        let bits = self.encode_bits.as_deref()?;
        if let Some(&id) = self.slots.get(&hash(bits, scaled)) {
            if *self.entry(id).scaled == *scaled {
                return Some(id);
            }
        }
        if self.unslotted == 0 {
            return None;
        }
        let mut at = self.head;
        while let Some(id) = at {
            let e = self.entry(id);
            if e.slot.is_none() && *e.scaled == *scaled {
                return Some(id);
            }
            at = e.next;
        }
        None
    }

    /// The image an entry holds.
    fn image(&self, id: usize) -> Option<&[u8]> {
        self.entry(id).image.bytes()
    }

    /// Where chunk `scaled`'s outgoing image waits.
    fn outgoing_at(&self, scaled: &[u64]) -> Option<usize> {
        self.outgoing.iter().position(|o| *o.scaled == *scaled)
    }

    /// Whether the cache holds chunk `scaled`, in its entry or its outgoing
    /// image.
    fn holds(&self, scaled: &[u64]) -> bool {
        match self.find(scaled) {
            Some(id) => self.entry(id).image.held(),
            None => self
                .outgoing_at(scaled)
                .is_some_and(|at| self.outgoing[at].image.held()),
        }
    }

    /// A copy of the image the cache holds for chunk `scaled`, from its
    /// entry, opened, or its outgoing image.
    fn image_copy(&mut self, scaled: &[u64]) -> IoResult<Option<Vec<u8>>> {
        if let Some(id) = self.find(scaled) {
            if !matches!(self.entry(id).image, Image::Leaving) {
                self.open(id)?;
                return Ok(self.image(id).map(copied).transpose()?);
            }
        }
        let Some(at) = self.outgoing_at(scaled) else {
            return Ok(None);
        };
        match &self.outgoing[at].image {
            Image::DirtyPacked(p) => self.unpack(p).map(Some),
            image => Ok(image.bytes().map(copied).transpose()?),
        }
    }

    /// The image of chunk `scaled` waiting to be stored, opened when packed.
    fn waiting_image(&self, scaled: &[u64]) -> Option<IoResult<Cow<'_, [u8]>>> {
        let at = self.outgoing_at(scaled)?;
        Some(match &self.outgoing[at].image {
            Image::DirtyPacked(p) => self.unpack(p).map(Cow::Owned),
            image => Ok(Cow::Borrowed(
                image.bytes().expect("a read meets no lent image"),
            )),
        })
    }

    /// Settle the entry a read made for chunk `scaled` while its `image`
    /// waited, now `stored` or not: the entry takes the image, clean, or
    /// goes with it. Any other image is let go.
    fn settle(&mut self, scaled: &[u64], image: Image, stored: bool) {
        let leaving =
            (self.find(scaled)).filter(|&id| matches!(self.entry(id).image, Image::Leaving));
        match (leaving, image, stored) {
            (Some(id), Image::Dirty(b), true) => self.entry_mut(id).image = Image::Clean(b),
            (Some(id), Image::DirtyPacked(p), true) => {
                self.entry_mut(id).image = Image::CleanPacked(p)
            }
            (leaving, image, _) => {
                if let Some(id) = leaving {
                    self.remove(id);
                }
                if let Image::Dirty(b) = image {
                    free_block(b);
                }
            }
        }
    }

    /// The image packed in `p`.
    fn unpack(&self, p: &Packed) -> IoResult<Vec<u8>> {
        p.unpack(self.chunk_bytes as usize)
    }

    /// Give entry `id` its image back from the stored form it was packed in,
    /// dirty or clean as it was.
    fn open(&mut self, id: usize) -> IoResult<()> {
        let image = match &self.entry(id).image {
            Image::DirtyPacked(p) => Image::Dirty(self.unpack(p)?),
            Image::CleanPacked(p) => Image::Clean(self.unpack(p)?),
            _ => return Ok(()),
        };
        self.entry_mut(id).image = image;
        Ok(())
    }

    /// A hit: the entry moves one place toward the most recently used end,
    /// as `H5D__chunk_lock` moves it (H5Dchunk.c:4729-4742).
    fn touch(&mut self, id: usize) {
        let Some(next) = self.entry(id).next else {
            return;
        };
        let prev = self.entry(id).prev;
        let after = self.entry(next).next;
        match after {
            Some(a) => self.entry_mut(a).prev = Some(id),
            None => self.tail = Some(id),
        }
        self.entry_mut(next).prev = prev;
        match prev {
            Some(p) => self.entry_mut(p).next = Some(next),
            None => self.head = Some(next),
        }
        let e = self.entry_mut(id);
        e.prev = Some(next);
        e.next = after;
        self.entry_mut(next).next = Some(id);
    }

    /// `naccessed` bytes of an entry were written, or read
    /// (`H5D__chunk_unlock`, H5Dchunk.c:5114, :5117).
    fn unlock(&mut self, id: usize, written: bool, naccessed: u64) {
        let e = self.entry_mut(id);
        let count = match written {
            true => &mut e.unwritten,
            false => &mut e.unread,
        };
        *count -= (*count).min(naccessed);
    }

    /// Write into an entry's image, which is dirty from then on.
    fn patch<R>(&mut self, id: usize, patch: impl FnOnce(&mut [u8]) -> R) -> R {
        let e = self.entry_mut(id);
        e.unfit = false;
        if let Image::Clean(image) = &mut e.image {
            e.image = Image::Dirty(std::mem::take(image));
        }
        match &mut e.image {
            Image::Dirty(image) => patch(image),
            _ => unreachable!("no store or load is in flight while a chunk is written"),
        }
    }

    /// Whether `H5D__chunk_cache_prune`'s first pointer may take an entry:
    /// one read or written whole, and not partly either (H5Dchunk.c:4524).
    fn preemptible(&self, id: usize) -> bool {
        let (e, size) = (self.entry(id), self.chunk_bytes);
        let (read, written) = (e.unread, e.unwritten);
        (read == 0 && (written == 0 || written == size)) || (read == size && written == 0)
    }

    /// The entries to evict, in order, before chunk `scaled` can enter: the
    /// one in its slot (H5Dchunk.c:4934), then those
    /// `H5D__chunk_cache_prune` preempts to make room for it (:4482).
    fn victims_for(&self, scaled: &[u64]) -> Vec<usize> {
        let mut gone = Vec::new();
        let Some(bits) = self.encode_bits.as_deref() else {
            return gone;
        };
        let mut used = self.nbytes_used;
        if let Some(&id) = self.slots.get(&hash(bits, scaled)) {
            gone.push(id);
            used -= self.chunk_bytes;
        }
        let is_gone = |gone: &[usize], id| gone.contains(&id);
        let next_of = |gone: &[usize], id: usize| {
            let mut n = self.entry(id).next;
            while let Some(x) = n.filter(|&x| is_gone(gone, x)) {
                n = self.entry(x).next;
            }
            n
        };
        let mut head = self.head;
        while let Some(h) = head.filter(|&h| is_gone(&gone, h)) {
            head = self.entry(h).next;
        }
        let total = NBYTES_MAX;
        let size = self.chunk_bytes;
        let nused = self.nused - gone.len();
        let mut w0 = (nused as f64 * W0) as i64;
        let mut p: [Option<usize>; 2] = [head, None];
        while (p[0].is_some() || p[1].is_some()) && used + size > total {
            if w0 == 0 {
                p[1] = self.live_head(&gone);
            }
            let mut n = [
                p[0].and_then(|x| next_of(&gone, x)),
                p[1].and_then(|x| next_of(&gone, x)),
            ];
            for i in 0..2 {
                if used + size <= total {
                    break;
                }
                let cur = match (i, p[i]) {
                    (0, Some(x)) if self.preemptible(x) => Some(x),
                    (1, Some(x)) => Some(x),
                    _ => None,
                };
                if let Some(cur) = cur {
                    let after = next_of(&gone, cur);
                    for j in 0..2 {
                        if p[j] == Some(cur) {
                            p[j] = None;
                        }
                        if n[j] == Some(cur) {
                            n[j] = after;
                        }
                    }
                    gone.push(cur);
                    used -= size;
                }
            }
            p = n;
            w0 -= 1;
        }
        gone
    }

    fn live_head(&self, gone: &[usize]) -> Option<usize> {
        let mut head = self.head;
        while let Some(h) = head.filter(|h| gone.contains(h)) {
            head = self.entry(h).next;
        }
        head
    }

    /// Let entries `ids` go, as `H5D__chunk_cache_evict` does
    /// (H5Dchunk.c:4405): a written image waits to be stored, in the order
    /// it left; a read one leaves its buffer for the next image.
    fn evict(&mut self, ids: &[usize]) {
        for &id in ids {
            let Entry { scaled, image, .. } = self.remove(id);
            match image {
                Image::Clean(image) => free_block(image),
                Image::CleanPacked(_) | Image::Loading | Image::Leaving => {}
                Image::Storing => unreachable!("no store is in flight while a chunk enters"),
                image @ (Image::Dirty(_) | Image::DirtyPacked(_) | Image::Lent) => {
                    debug_assert!(self.outgoing_at(&scaled).is_none());
                    self.outgoing.push(Outgoing { scaled, image })
                }
            }
        }
    }

    /// Make room for chunk `scaled`, the extent being `dims`, and add it,
    /// holding `image`, at the most recently used end, as `H5D__chunk_lock`
    /// adds it (H5Dchunk.c:4925-4983): nothing of it read or written yet.
    fn admit(&mut self, scaled: &[u64], image: Image, dims: &[u64]) -> usize {
        let victims = self.victims_for(scaled);
        self.evict(&victims);
        let (chunk_dims, moved) = (&self.chunk_dims, self.moved);
        let bits = self
            .encode_bits
            .get_or_insert_with(|| encode_bits(dims, chunk_dims, moved));
        let slot = hash(bits, scaled);
        self.lent += usize::from(matches!(image, Image::Lent));
        let entry = Entry {
            scaled: Scaled::new(scaled),
            image,
            unfit: false,
            unread: self.chunk_bytes,
            unwritten: self.chunk_bytes,
            slot: Some(slot),
            prev: self.tail,
            next: None,
        };
        let id = match self.vacant.pop() {
            Some(id) => {
                self.entries[id] = Some(entry);
                id
            }
            None => {
                self.entries.push(Some(entry));
                self.entries.len() - 1
            }
        };
        let displaced = self.slots.insert(slot, id);
        debug_assert!(displaced.is_none(), "the slot was emptied first");
        match self.tail {
            Some(t) => self.entry_mut(t).next = Some(id),
            None => self.head = Some(id),
        }
        self.tail = Some(id);
        self.nused += 1;
        self.nbytes_used += self.chunk_bytes;
        id
    }

    /// Hand a dirty entry's image, or its packed image, to its store, or
    /// `None` for any other.
    fn begin_write(&mut self, id: usize) -> Option<(Vec<u64>, Image)> {
        let e = self.entry_mut(id);
        match std::mem::replace(&mut e.image, Image::Storing) {
            image @ (Image::Dirty(_) | Image::DirtyPacked(_)) => Some((e.scaled.to_vec(), image)),
            other => {
                e.image = other;
                None
            }
        }
    }

    /// Take back the image [`begin_write`](Self::begin_write) handed out:
    /// clean when its store succeeded, still dirty when it failed.
    fn end_write(&mut self, id: usize, image: Image, stored: bool) {
        let e = self.entry_mut(id);
        e.unfit = !stored;
        e.image = match (image, stored) {
            (Image::Dirty(b), true) => Image::Clean(b),
            (Image::DirtyPacked(p), true) => Image::CleanPacked(p),
            (image, _) => image,
        };
    }

    fn is_dirty(&self, id: usize) -> bool {
        matches!(
            self.entry(id).image,
            Image::Dirty(_) | Image::DirtyPacked(_) | Image::Lent
        )
    }

    /// Whether the file has every image that was written.
    pub(super) fn all_stored(&self) -> bool {
        !self.storing
            && self.outgoing.is_empty()
            && !self.entries.iter().flatten().any(Entry::unstored)
    }

    /// The grid coordinates of the images written that the file has yet to
    /// take. One that failed for another reason than a full disk is told.
    pub(super) fn unstored(&self) -> Vec<Vec<u64>> {
        let entries = (self.entries.iter().flatten()).filter(|e| e.unstored() && !e.unfit);
        let outgoing = self.outgoing.iter().map(|out| &out.scaled);
        (entries.map(|e| &e.scaled).chain(outgoing))
            .map(|scaled| scaled.at[..scaled.rank].to_vec())
            .collect()
    }

    /// Unlink an entry and hand it back: `H5D__chunk_cache_evict`'s list and
    /// slot bookkeeping (H5Dchunk.c:4405).
    fn remove(&mut self, id: usize) -> Entry {
        let e = self.entries[id].take().expect("a linked entry is live");
        match e.prev {
            Some(p) => self.entry_mut(p).next = e.next,
            None => self.head = e.next,
        }
        match e.next {
            Some(n) => self.entry_mut(n).prev = e.prev,
            None => self.tail = e.prev,
        }
        match e.slot {
            Some(slot) => {
                if self.slots.get(&slot) == Some(&id) {
                    self.slots.remove(&slot);
                }
            }
            None => self.unslotted -= 1,
        }
        self.lent -= usize::from(matches!(e.image, Image::Lent));
        self.vacant.push(id);
        self.nused -= 1;
        self.nbytes_used -= self.chunk_bytes;
        if self.nused == 0 {
            self.encode_bits = None;
        }
        e
    }

    /// Let chunk `scaled` go unstored: its entry, and an image of it waiting
    /// to be stored.
    fn drop_chunk(&mut self, scaled: &[u64]) {
        if let Some(id) = self.find(scaled) {
            if let Image::Dirty(image) | Image::Clean(image) = self.remove(id).image {
                free_block(image);
            }
        }
        if let Some(at) = self.outgoing_at(scaled) {
            if let Image::Dirty(image) = self.take_outgoing(at).image {
                free_block(image);
            }
        }
    }

    fn take_outgoing(&mut self, at: usize) -> Outgoing {
        self.waits -= usize::from(at < self.waits);
        self.outgoing.remove(at)
    }

    /// The first `limit` outgoing images, to be stored.
    fn take_batch(&mut self, limit: usize) -> Vec<Outgoing> {
        let rest = self.outgoing.split_off(limit.min(self.outgoing.len()));
        let batch = std::mem::replace(&mut self.outgoing, rest);
        self.waits = self.waits.saturating_sub(batch.len());
        batch
    }

    /// Keep `images`, which met a full disk, before those that have not.
    fn wait(&mut self, mut images: Vec<Outgoing>) {
        self.waits += images.len();
        images.append(&mut self.outgoing);
        self.outgoing = images;
    }

    /// Put the image of chunk `scaled` that waits back into its entry, the
    /// extent being `dims`: a write goes there.
    fn reclaim(&mut self, scaled: &[u64], dims: &[u64]) {
        let Some(at) = self.outgoing_at(scaled) else {
            return;
        };
        let image = self.take_outgoing(at).image;
        match self.find(scaled) {
            Some(id) => {
                let e = self.entry_mut(id);
                (e.image, e.unfit) = (image, false);
            }
            None => {
                self.admit(scaled, image, dims);
            }
        }
    }

    /// Let every chunk that lies wholly past `dims` go unstored: its entry,
    /// and an image of it waiting to be stored. Returns the held chunks
    /// `dims` cuts through.
    fn drop_beyond(&mut self, dims: &[u64]) -> Vec<Vec<u64>> {
        let chunk_dims = &self.chunk_dims;
        let past = |scaled: &[u64]| {
            (scaled.iter().zip(chunk_dims).zip(dims)).any(|((&s, &k), &d)| s * k >= d)
        };
        let gone: Vec<Scaled> = (self.ids().into_iter())
            .map(|id| self.entry(id).scaled)
            .chain(self.outgoing.iter().map(|o| o.scaled))
            .filter(|s| past(s))
            .collect();
        for scaled in gone {
            self.drop_chunk(&scaled);
        }
        let waiting = (self.outgoing.iter()).filter(|o| self.find(&o.scaled).is_none());
        (self.ids().into_iter())
            .map(|id| self.entry(id).scaled.to_vec())
            .chain(waiting.map(|o| o.scaled.to_vec()))
            .filter(|s| super::chunk_straddles_extent(s, &self.chunk_dims, dims))
            .collect()
    }

    /// Entries in list order.
    fn ids(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.nused);
        let mut at = self.head;
        while let Some(id) = at {
            out.push(id);
            at = self.entry(id).next;
        }
        out
    }

    /// The lent entries in list order, found from the end new entries go to.
    fn lent_ids(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.lent);
        let mut at = self.tail;
        while out.len() < self.lent {
            let id = at.expect("every lent entry is linked");
            let e = self.entry(id);
            if matches!(e.image, Image::Lent) {
                out.push(id);
            }
            at = e.prev;
        }
        out.reverse();
        out
    }

    /// Give lent entry `id` an image of its own.
    fn own(&mut self, id: usize, image: Image) {
        let lent = std::mem::replace(&mut self.entry_mut(id).image, image);
        debug_assert!(matches!(lent, Image::Lent));
        self.lent -= 1;
    }

    /// The written chunks that keep elements under the extent `dims`.
    pub(super) fn written_within(&self, dims: &[u64]) -> Vec<Vec<u64>> {
        (self.ids().into_iter())
            .filter(|&id| self.is_dirty(id))
            .map(|id| self.entry(id).scaled.to_vec())
            .chain(self.outgoing.iter().map(|o| o.scaled.to_vec()))
            .filter(|s| !super::chunk_outside_extent(s, &self.chunk_dims, dims))
            .collect()
    }

    /// Forget every entry, and the storage that held them. The caller has
    /// stored the written ones.
    pub(super) fn clear(&mut self) {
        debug_assert!(self.ids().iter().all(|&id| !self.is_dirty(id)));
        for e in std::mem::take(&mut self.entries).into_iter().flatten() {
            if let Image::Clean(image) = e.image {
                free_block(image);
            }
        }
        self.encode_bits = None;
        self.slots = HashMap::default();
        self.unslotted = 0;
        self.vacant = Vec::new();
        self.head = None;
        self.tail = None;
        self.nused = 0;
        self.nbytes_used = 0;
    }

    /// The dataset is deleted: let every chunk go unstored.
    pub(super) fn discard(&mut self) {
        for id in self.ids() {
            self.remove(id);
        }
        self.outgoing = Vec::new();
        self.waits = 0;
        self.clear();
    }

    /// The dataset closed, every entry evicted: forget the storage that held
    /// them, and that its extent moved, which the next open counts afresh.
    fn close(&mut self) {
        debug_assert_eq!(self.nused, 0);
        self.clear();
        self.moved = false;
    }

    /// The extent moved to `dims`: `H5D__set_extent` updates the scaled
    /// dimensions (H5Dint.c:3106-3141) and, when their encoding changed,
    /// `H5D__chunk_update_cache` rehashes every entry (H5Dchunk.c:6770). The
    /// entries that lost their slot are returned, to be evicted.
    fn move_extent(&mut self, dims: &[u64]) -> Vec<usize> {
        self.moved = true;
        let Some(old) = &self.encode_bits else {
            return Vec::new();
        };
        let same = |(&b, (&d, &c)): (&u32, (&u64, &u64))| b == dim_bits(d, c, true);
        if old.iter().zip(dims.iter().zip(&self.chunk_dims)).all(same) {
            return Vec::new();
        }
        let bits = encode_bits(dims, &self.chunk_dims, true);
        // Entries a failed eviction left out of the slots are still to go.
        let mut displaced: Vec<usize> = self
            .ids()
            .into_iter()
            .filter(|&id| self.entry(id).slot.is_none())
            .collect();
        let mut taken: Vec<usize> = Vec::new();
        for id in self.ids() {
            let Some(old) = self.entry(id).slot else {
                continue;
            };
            let new = hash(&bits, &self.entry(id).scaled);
            if old == new {
                continue;
            }
            if let Some(other) = self.slots.insert(new, id) {
                taken.push(other);
            }
            match taken.iter().position(|&x| x == id) {
                Some(at) => {
                    taken.remove(at);
                }
                None => {
                    self.slots.remove(&old);
                }
            }
            self.entry_mut(id).slot = Some(new);
        }
        for &id in &taken {
            self.entry_mut(id).slot = None;
        }
        self.unslotted += taken.len();
        self.encode_bits = Some(bits);
        displaced.extend(taken);
        displaced
    }
}

fn lock(cache: &Mutex<ChunkCache>) -> MutexGuard<'_, ChunkCache> {
    cache.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The session's reads go through the cache as `H5D__chunk_read` locks each
/// chunk (H5Dchunk.c:3129-3166): a hit moves the entry and counts what was
/// read, and a stored chunk read whole enters, clean.
impl SessionChunks for Mutex<ChunkCache> {
    fn holds_any(&self) -> bool {
        !lock(self).is_empty()
    }

    fn holds(&self, scaled: &[u64]) -> bool {
        lock(self).holds(scaled)
    }

    fn read_cached(
        &self,
        scaled: &[u64],
        naccessed: u64,
        dims: &[u64],
        read: &mut dyn FnMut(&[u8]) -> IoResult<()>,
    ) -> Option<IoResult<()>> {
        let mut cache = lock(self);
        let id = match cache.find(scaled) {
            Some(id) => {
                cache.touch(id);
                if let Err(e) = cache.open(id) {
                    return Some(Err(e));
                }
                id
            }
            // libhdf5 stored it as it left and reads it back; it is read
            // from its image, which its store settles.
            None => {
                cache.outgoing_at(scaled)?;
                cache.admit(scaled, Image::Leaving, dims)
            }
        };
        cache.unlock(id, false, naccessed);
        if let Some(image) = cache.image(id) {
            return Some(read(image));
        }
        let image = cache
            .waiting_image(scaled)
            .expect("a chunk a read meets is not in flight");
        Some(image.and_then(|image| {
            let read = read(&image);
            if let Cow::Owned(image) = image {
                free_block(image);
            }
            read
        }))
    }

    fn admit(&self, scaled: &[u64], naccessed: u64, dims: &[u64]) {
        let mut cache = lock(self);
        let id = cache.admit(scaled, Image::Loading, dims);
        cache.unlock(id, false, naccessed);
    }

    fn loaded(&self, scaled: &[u64], image: Option<Vec<u8>>) {
        let mut cache = lock(self);
        let loading = cache
            .find(scaled)
            .filter(|&id| matches!(cache.entry(id).image, Image::Loading));
        match (loading, image) {
            (Some(id), Some(image)) => cache.entry_mut(id).image = Image::Clean(image),
            (Some(id), None) => {
                cache.remove(id);
            }
            (None, Some(image)) => free_block(image),
            (None, None) => {}
        }
    }
}

/// What came of storing written chunks: the first failure of each kind.
#[derive(Default)]
pub(super) struct Stores {
    /// A chunk that does not store, whatever room there is: its filter
    /// refuses it, or the storage fails.
    failed: Option<crate::io::IoError>,
    /// A chunk the storage has no room for, which waits.
    refused: Option<crate::io::IoError>,
}

impl Stores {
    fn note(&mut self, stored: IoResult<()>) {
        match stored {
            Ok(()) => {}
            Err(e) if e.storage_full() => {
                self.refused.get_or_insert(e);
            }
            Err(e) => {
                self.failed.get_or_insert(e);
            }
        }
    }

    fn and(self, later: Stores) -> Stores {
        Stores {
            failed: self.failed.or(later.failed),
            refused: self.refused.or(later.refused),
        }
    }

    /// The failure of a chunk that is gone; one that waits is not told.
    pub(super) fn failed(self) -> IoResult<()> {
        self.failed.map_or(Ok(()), Err)
    }

    /// Whether a chunk waits.
    pub(super) fn waits(&self) -> bool {
        self.refused.is_some()
    }

    pub(super) fn into_result(self) -> IoResult<()> {
        self.failed.or(self.refused).map_or(Ok(()), Err)
    }
}

impl DatasetCell {
    /// Have the next operation that writes the dataset store first the images
    /// its cache was left with, if any.
    pub(super) fn chunks_wait(&self) {
        if self.cache().outgoing.is_empty() {
            return;
        }
        let mut unfinished = self.unfinished.lock();
        if !unfinished.iter().any(|b| matches!(b, Begun::Chunks)) {
            let at = usize::from(matches!(unfinished.first(), Some(Begun::Index)));
            unfinished.insert(at, Begun::Chunks);
        }
    }

    /// A written chunk was given up: it reads as the file has it, with the
    /// objects it names.
    fn chunk_dropped(&self) {
        self.replaced.lock().named = GivenUp::default();
    }

    pub(super) fn cache(&self) -> MutexGuard<'_, ChunkCache> {
        lock(&self.chunk_cache)
    }

    /// How many chunks the cache holds as entries and how many out of them.
    #[cfg(all(test, unix, feature = "deflate"))]
    pub(crate) fn cached_chunks(&self) -> (usize, usize) {
        let cache = self.cache();
        (cache.nused, cache.outgoing.len())
    }

    /// Rehash the cache for the extent `dims` and have what lost its slot
    /// leave.
    pub(super) fn move_cache_extent(&self, dims: &[u64]) {
        let mut cache = self.cache();
        let displaced = cache.move_extent(dims);
        cache.evict(&displaced);
    }

    /// The cache as the session's reads of this dataset go through it, when
    /// its chunks may enter.
    pub(super) fn session_chunks(&self) -> Option<std::sync::Arc<dyn SessionChunks>> {
        let admits = self.cache().admits_chunks();
        admits
            .then(|| std::sync::Arc::clone(&self.chunk_cache) as std::sync::Arc<dyn SessionChunks>)
    }

    /// Drop chunk `coords`'s entry and outgoing image: a store of the whole
    /// chunk by another path has just superseded them, as
    /// `H5D__chunk_direct_write` evicts the entry unflushed
    /// (H5Dchunk.c:478-484). A store the cache makes of its own image
    /// supersedes nothing.
    pub(super) fn supersede_cached_chunk(
        &self,
        coords: impl FnOnce() -> IoResult<Vec<u64>>,
    ) -> IoResult<()> {
        let mut cache = self.cache();
        if cache.is_empty() || cache.storing {
            return Ok(());
        }
        cache.drop_chunk(&coords()?);
        Ok(())
    }
}

/// A write call in progress: `data` holds the elements `starts`/`counts`
/// selects, over chunks of `chunk_dims`. A chunk it writes whole enters the
/// cache lent ([`Image::Lent`]): one evicted before the call returns is
/// stored from `data`, and [`Lending`] copies the others as the call
/// returns, the copy `H5D__chunk_write` makes of every chunk (H5Dchunk.c:3379).
pub(super) struct WriteCall<'a> {
    data: &'a [u8],
    starts: &'a [u64],
    counts: &'a [u64],
    chunk_dims: &'a [u64],
    element_size: u64,
    chunk_bytes: usize,
    refusal: Refusal,
}

impl<'a> WriteCall<'a> {
    /// The call, refused when `data` does not hold the selection.
    pub(super) fn new(
        data: &'a [u8],
        starts: &'a [u64],
        counts: &'a [u64],
        chunk_dims: &'a [u64],
        element_size: u64,
        chunk_bytes: usize,
        refusal: Refusal,
    ) -> IoResult<Self> {
        let selected = counts
            .iter()
            .try_fold(element_size, |n, &c| n.checked_mul(c));
        if selected != Some(data.len() as u64) || chunk_dims.len() != counts.len() {
            return Err(crate::io::IoError::InvalidState(format!(
                "a write of {counts:?} elements of {element_size} bytes was given {} bytes",
                data.len()
            )));
        }
        Ok(Self {
            data,
            starts,
            counts,
            chunk_dims,
            element_size,
            chunk_bytes,
            refusal,
        })
    }

    /// What `stores`, made within the call, are to it: a call that goes on
    /// past a refused chunk leaves its own waiting too.
    fn outcome(&self, stores: Stores) -> IoResult<()> {
        match self.refusal {
            Refusal::Stops => stores.into_result(),
            Refusal::Passed => stores.failed(),
        }
    }

    /// Where whole chunk `coords` starts in the selection.
    fn origin(&self, coords: &[u64]) -> Vec<u64> {
        (coords.iter().zip(self.chunk_dims).zip(self.starts))
            .map(|((&c, &k), &s)| c * k - s)
            .collect()
    }

    /// Whole chunk `coords`'s bytes: a span of `data` when the chunk is one
    /// run of it, gathered otherwise.
    fn bytes(&self, coords: &[u64]) -> Result<Cow<'a, [u8]>, NoRoom> {
        let rank = self.counts.len();
        let first = self.chunk_dims.iter().position(|&k| k > 1).unwrap_or(0);
        if (first + 1..rank).any(|d| self.chunk_dims[d] != self.counts[d]) {
            return self.owned(coords).map(Cow::Owned);
        }
        let at = (self.origin(coords).iter().zip(self.counts)).fold(0, |at, (&o, &c)| at * c + o)
            * self.element_size;
        let at = at as usize;
        Ok(Cow::Borrowed(&self.data[at..at + self.chunk_bytes]))
    }

    /// Whole chunk `coords`'s bytes, in a buffer of their own.
    fn owned(&self, coords: &[u64]) -> Result<Vec<u8>, NoRoom> {
        let mut image = take_block(self.chunk_bytes)?;
        let rank = self.counts.len();
        crate::io::hyperslab::for_each_dual_row(
            self.chunk_dims,
            &vec![0; rank],
            self.counts,
            &self.origin(coords),
            self.chunk_dims,
            self.element_size,
            |row| crate::io::hyperslab::copy_row(&mut image, self.data, &row),
        )
        .expect("WriteCall::new checked that data holds every chunk the call covers");
        Ok(image)
    }
}

/// Gives every image `call` lent to `cell`'s cache bytes of its own when it
/// drops, on every way out of the call: no lent image outlives its call.
pub(super) struct Lending<'w, 'a> {
    pub(super) cell: &'w DatasetCell,
    pub(super) call: &'w WriteCall<'a>,
}

impl Lending<'_, '_> {
    /// End the call's lending. A chunk whose buffer is refused leaves the
    /// cache unwritten, as a chunk that does not store leaves it; the first
    /// refusal is returned.
    pub(super) fn end(self) -> Result<(), NoRoom> {
        let ended = self.copy_lent();
        std::mem::forget(self);
        ended
    }

    fn copy_lent(&self) -> Result<(), NoRoom> {
        let call = self.call;
        let mut copied = Ok(());
        let mut cache = self.cell.cache();
        for id in cache.lent_ids() {
            match call.owned(&cache.entry(id).scaled) {
                Ok(image) => cache.own(id, Image::Dirty(image)),
                Err(e) => {
                    cache.remove(id);
                    copied = copied.and(Err(e));
                }
            }
        }
        debug_assert_eq!(cache.lent, 0);
        cache.outgoing.retain_mut(|o| {
            if matches!(o.image, Image::Lent) {
                match call.owned(&o.scaled) {
                    Ok(image) => o.image = Image::Dirty(image),
                    Err(e) => {
                        copied = copied.and(Err(e));
                        return false;
                    }
                }
            }
            true
        });
        copied
    }
}

impl Drop for Lending<'_, '_> {
    fn drop(&mut self) {
        let _ = self.copy_lent();
    }
}

/// The chunks a write call lent `cell`'s cache that its pipeline filters,
/// and that pipeline: what [`Hdf5Writer::end_write_call`] packs.
fn lent_to_pack(cell: &DatasetCell) -> (Vec<(usize, Scaled)>, Option<Arc<FilterPipeline>>) {
    let m = cell.lock();
    let Some(pipeline) = &m.filter_pipeline else {
        return (Vec::new(), None);
    };
    let cache = cell.cache();
    let lent = (cache.lent_ids().into_iter())
        .map(|id| (id, cache.entry(id)))
        .filter(|(_, e)| m.chunk_pipeline(&e.scaled) == Some(pipeline))
        .map(|(id, e)| (id, e.scaled))
        .collect();
    (lent, Some(Arc::new(pipeline.clone())))
}

/// Patch chunk `coords` where `cell`'s cache holds it, `naccessed` bytes of
/// it written, as `H5D__chunk_lock` finds it there and `H5D__chunk_unlock`
/// lets it go dirty (H5Dchunk.c:4729-4742, :5114); `patch` back, unused,
/// when the cache does not hold it.
fn patch_held<F: FnOnce(&mut [u8]) -> IoResult<()>>(
    cell: &DatasetCell,
    coords: &[u64],
    naccessed: u64,
    patch: F,
) -> Result<IoResult<()>, F> {
    let mut cache = cell.cache();
    if cache.waits > 0 && cache.outgoing_at(coords).is_some_and(|at| at < cache.waits) {
        drop(cache);
        let m = cell.lock();
        cache = cell.cache();
        cache.reclaim(coords, &m.dataspace.dims);
    }
    let Some(id) = cache.find(coords) else {
        return Err(patch);
    };
    cache.touch(id);
    let patched = cache.open(id).and_then(|()| cache.patch(id, patch));
    cache.unlock(id, true, naccessed);
    drop(cache);
    cell.stores.bump();
    Ok(patched)
}

/// The stored form of each of `images` that `pipeline` encodes (`filtered`),
/// made as [`Hdf5Writer::write_chunks_batch_inner`] makes a batch's; `None`
/// for a packed image, for an image stored raw, and for all of them when
/// fewer than two are encoded. Each of `pack` is encoded too, in the same
/// wave, when the wave encodes one of `images`; `None` for them otherwise.
#[cfg(feature = "parallel")]
fn encode_chunk_images<'a>(
    images: &[(&[u64], Stored<'a>)],
    pipeline: Option<&FilterPipeline>,
    filtered: &[bool],
    pack: &[&[u8]],
) -> Wave {
    let encoded = |(image, &f): (&(&[u64], Stored<'a>), &bool)| match image.1 {
        Stored::Image(image) if f => Some(image),
        _ => None,
    };
    let none = || images.iter().map(|_| None).collect();
    let Some(pipeline) = pipeline else {
        return (none(), None);
    };
    let mut encode: Vec<&[u8]> = images.iter().zip(filtered).filter_map(encoded).collect();
    let n = encode.len();
    if n == 0 || n + pack.len() < 2 {
        return (none(), None);
    }
    encode.extend_from_slice(pack);
    let mut stored = encode_each(pipeline, &encode);
    let packed = stored.split_off(n);
    let mut stored = stored.into_iter();
    let stored = (images.iter().zip(filtered))
        .map(|i| encoded(i).and_then(|_| stored.next()))
        .collect();
    (stored, Some(packed))
}

#[cfg(not(feature = "parallel"))]
fn encode_chunk_images(
    images: &[(&[u64], Stored<'_>)],
    _pipeline: Option<&FilterPipeline>,
    _filtered: &[bool],
    _pack: &[&[u8]],
) -> Wave {
    (images.iter().map(|_| None).collect(), None)
}

/// Each of `images` encoded through `pipeline`, each on its own; in parallel
/// under the `parallel` feature.
fn encode_each(pipeline: &FilterPipeline, images: &[&[u8]]) -> Vec<IoResult<Encoded>> {
    let encode = |image: &&[u8]| Ok(filter::apply_filters_masked(pipeline, image)?);
    #[cfg(feature = "parallel")]
    if images.len() > 1 {
        use rayon::prelude::*;
        if let Some(encoded) = crate::parallel::install(|| images.par_iter().map(encode).collect())
        {
            return encoded;
        }
    }
    images.iter().map(encode).collect()
}

impl Hdf5Writer {
    /// Write the part of `call` that falls in chunk `coords` through dataset
    /// `index`'s cache, as `H5D__chunk_write`
    /// locks the chunk (H5Dchunk.c:3360-3404): `patch` copies the part into
    /// the chunk's image, `naccessed` bytes of it. A cached chunk is patched
    /// where it lies. A part that covers its chunk `whole` reads nothing (the
    /// `relax` flag of `H5D__chunk_lock`, :4790) and enters lent from `call`;
    /// any other starts from the stored chunk or the fill value, and enters
    /// dirty. A chunk evicted earlier in the call is stored first, with those
    /// that left before it, as libhdf5 stored it as it left (:4405). A chunk
    /// too large for the cache is stored at once.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(super) fn write_cached_part(
        &self,
        index: usize,
        call: &WriteCall<'_>,
        coords: &[u64],
        whole: bool,
        naccessed: u64,
        patch: impl FnOnce(&mut [u8]) -> IoResult<()>,
    ) -> IoResult<()> {
        let cell = self.ds(index);
        let mut patch = match patch_held(&cell, coords, naccessed, patch) {
            Ok(patched) => return patched,
            Err(patch) => patch,
        };
        let cache = cell.cache();
        let admits = cache.admits_chunks();
        let waiting = cache.outgoing_at(coords).is_some();
        drop(cache);
        if waiting {
            self.store_waiting(index, call)?;
            patch = match patch_held(&cell, coords, naccessed, patch) {
                Ok(patched) => return patched,
                Err(patch) => patch,
            };
        }
        let start = match whole {
            true => None,
            false => Some(match self.read_chunk_at_coords(index, coords)? {
                Some(stored) if stored.len() == call.chunk_bytes => stored,
                Some(stored) => {
                    return Err(crate::io::IoError::InvalidState(format!(
                        "stored chunk at {coords:?} is {} bytes but the chunk shape needs \
                         {}",
                        stored.len(),
                        call.chunk_bytes
                    )))
                }
                None => self.new_write_chunk_buffer(index, call.chunk_bytes)?,
            }),
        };
        let image = match start {
            Some(mut image) => {
                patch(&mut image)?;
                Image::Dirty(image)
            }
            None => Image::Lent,
        };
        if !admits {
            return match image {
                Image::Dirty(image) => self.write_chunk_at_coords(index, coords, &image),
                _ => self.write_chunk_at_coords(index, coords, &call.bytes(coords)?),
            };
        }
        let full = {
            let m = cell.lock();
            let mut cache = cell.cache();
            let id = cache.admit(coords, image, &m.dataspace.dims);
            cache.unlock(id, true, naccessed);
            cache.outgoing.len() >= cache.waits + OUTGOING_BATCH
        };
        cell.stores.bump();
        if full {
            self.store_waiting(index, call)?;
        }
        Ok(())
    }

    /// Fill part of chunk `coords` of dataset `index` through its cache,
    /// `naccessed` bytes of it, as `H5D__chunk_prune_fill` locks the chunk,
    /// scatters the fill value into it and unlocks it dirty
    /// (H5Dchunk.c:6135-6175): `fill` patches the cached image, or the
    /// stored one, which enters; a chunk neither cached nor stored is left
    /// alone.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(super) fn fill_cached_chunk(
        &self,
        index: usize,
        coords: &[u64],
        naccessed: u64,
        fill: impl FnOnce(&mut [u8]) -> IoResult<()>,
    ) -> IoResult<()> {
        let cell = self.ds(index);
        {
            let m = cell.lock();
            cell.cache().reclaim(coords, &m.dataspace.dims);
        }
        let fill = match patch_held(&cell, coords, naccessed, fill) {
            Ok(filled) => return filled,
            Err(fill) => fill,
        };
        let Some(mut image) = self.read_chunk_at_coords(index, coords)? else {
            return Ok(());
        };
        fill(&mut image)?;
        {
            let m = cell.lock();
            let mut cache = cell.cache();
            let id = cache.admit(coords, Image::Dirty(image), &m.dataspace.dims);
            cache.unlock(id, true, naccessed);
        }
        cell.stores.bump();
        Ok(())
    }

    /// Let the cached chunks of dataset `index` that lie wholly past `dims`
    /// go unstored, as `H5D__chunk_prune_by_extent` evicts them unflushed
    /// (H5Dchunk.c:6548-6551). Returns the cached chunks `dims` cuts
    /// through, which the prune fills whether or not they were ever stored
    /// (:6107-6108).
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(super) fn drop_cached_chunks_beyond(&self, index: usize, dims: &[u64]) -> Vec<Vec<u64>> {
        self.ds(index).cache().drop_beyond(dims)
    }

    /// Store the images evicted from dataset `cell`'s cache, in the order
    /// they left it, as `H5D__chunk_cache_evict` flushes each as it goes
    /// (H5Dchunk.c:4405), whatever became of the others. One that fails is
    /// dropped, as the evict frees it past the point of no return (:4283,
    /// :4384); one the storage has no room for waits.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(super) fn store_outgoing(&self, cell: &DatasetCell) -> Stores {
        let batch = cell.cache().take_batch(usize::MAX);
        match batch.is_empty() {
            true => Stores::default(),
            false => self.store_batch(cell, batch, None, false),
        }
    }

    /// Store the images of dataset `cell` that wait, a full disk being met
    /// with one of them.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(super) fn store_refused_chunks(&self, cell: &DatasetCell) -> Stores {
        let mut stores = Stores::default();
        let mut limit = 1;
        while !stores.waits() {
            let batch = cell.cache().take_batch(limit);
            if batch.is_empty() {
                break;
            }
            stores = stores.and(self.store_batch(cell, batch, None, false));
            limit = (limit * 2).min(OUTGOING_BATCH);
        }
        stores
    }

    /// What becomes of a change that ends with `stores`: a chunk that waits
    /// leaves it begun, and one given up meanwhile is told at the next flush
    /// or close.
    pub(super) fn end_with(&self, stores: Stores) -> IoResult<()> {
        if !stores.waits() {
            return stores.failed();
        }
        if let Some(e) = stores.failed {
            self.dropped_chunks.lock().get_or_insert(e);
        }
        stores.refused.map_or(Ok(()), Err)
    }

    /// [`store_outgoing`](Self::store_outgoing) within write call `call`,
    /// whose lent images are stored from its buffer.
    fn store_waiting(&self, index: usize, call: &WriteCall<'_>) -> IoResult<()> {
        let cell = self.ds(index);
        let batch = cell.cache().take_batch(usize::MAX);
        call.outcome(self.store_batch(&cell, batch, Some(call), false))
    }

    /// The end of write call `call`: what it evicted is stored as
    /// [`store_waiting`](Self::store_waiting) stores it and, when `pack`,
    /// each chunk it lent the cache that a pipeline filters is packed from
    /// `call`'s buffer, in the same encode wave: the stored form
    /// [`store_chunk_images`](Self::store_chunk_images) would make when the
    /// chunk leaves, placed then as it would place it. A chunk stays lent,
    /// for [`Lending`] to copy, when its pack fails or an evicted image
    /// fails to store.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(super) fn end_write_call(
        &self,
        cell: &DatasetCell,
        call: &WriteCall<'_>,
        pack: bool,
    ) -> IoResult<()> {
        let batch = cell.cache().take_batch(usize::MAX);
        call.outcome(self.store_batch(cell, batch, Some(call), pack))
    }

    /// Store `batch`, taken from what left the cache of dataset `cell`.
    fn store_batch(
        &self,
        cell: &DatasetCell,
        batch: Vec<Outgoing>,
        call: Option<&WriteCall<'_>>,
        pack: bool,
    ) -> Stores {
        let pack = call.filter(|_| pack);
        let (mut to_pack, pipeline) = match pack {
            Some(_) => lent_to_pack(cell),
            None => (Vec::new(), None),
        };
        if batch.is_empty() && to_pack.is_empty() {
            return Stores::default();
        }
        let mut pack_bytes: Vec<Cow<'_, [u8]>> = Vec::with_capacity(to_pack.len());
        if let Some(pack) = pack {
            to_pack.retain(|(_, s)| pack.bytes(s).map(|b| pack_bytes.push(b)).is_ok());
        }
        let lent: Vec<Option<Result<Cow<'_, [u8]>, NoRoom>>> = batch
            .iter()
            .map(|o| match (&o.image, call) {
                (Image::Lent, Some(call)) => Some(call.bytes(&o.scaled)),
                _ => None,
            })
            .collect();
        let images: Vec<(&[u64], Stored<'_>)> = batch
            .iter()
            .zip(&lent)
            .filter_map(|(o, lent)| {
                let stored = match lent {
                    Some(lent) => Stored::Image(lent.as_deref().ok()?),
                    None => (o.image.stored())
                        .expect("an outgoing image is written, and lent only within its call"),
                };
                Some((&*o.scaled, stored))
            })
            .collect();
        let pack_images: Vec<&[u8]> = pack_bytes.iter().map(|b| &**b).collect();
        let (stored, packed) = self.store_chunk_images(cell.index, cell, &images, &pack_images);
        drop(images);
        drop(pack_images);
        let mut placed = stored.into_iter();
        let mut stored: Vec<IoResult<()>> = Vec::with_capacity(batch.len());
        for lent in lent {
            let bytes = lent.transpose();
            stored.push(match &bytes {
                Err(e) => Err((*e).into()),
                Ok(_) => placed.next().expect("each image given has its result"),
            });
            if let Ok(Some(Cow::Owned(b))) = bytes {
                free_block(b);
            }
        }
        for b in pack_bytes {
            if let Cow::Owned(b) = b {
                free_block(b);
            }
        }
        let all = stored.iter().all(Result::is_ok);
        let mut stores = Stores::default();
        let mut refused = Vec::new();
        let mut dropped = false;
        let mut cache = cell.cache();
        for (mut gone, stored) in batch.into_iter().zip(stored) {
            // A lent image goes with the call it belongs to, unless that goes on.
            let full = stored.as_ref().is_err_and(|e| e.storage_full());
            if let (true, Image::Lent, Some(call)) = (full, &gone.image, call) {
                if call.refusal == Refusal::Passed {
                    match call.owned(&gone.scaled) {
                        Ok(image) => gone.image = Image::Dirty(image),
                        Err(e) => {
                            stores.failed.get_or_insert(e.into());
                        }
                    }
                }
            }
            match (full, &gone.image) {
                (true, Image::Dirty(_) | Image::DirtyPacked(_)) => refused.push(gone),
                _ => {
                    dropped |= stored.is_err();
                    cache.settle(&gone.scaled, gone.image, stored.is_ok())
                }
            }
            stores.note(stored);
        }
        let wait = !refused.is_empty();
        cache.wait(refused);
        if let Some(pipeline) = pipeline.filter(|_| all) {
            for ((id, _), packed) in to_pack.into_iter().zip(packed) {
                if let Ok((stored, mask)) = packed {
                    let packed = Packed {
                        stored,
                        mask,
                        pipeline: Arc::clone(&pipeline),
                    };
                    cache.own(id, Image::DirtyPacked(packed));
                }
            }
        }
        drop(cache);
        if dropped {
            cell.chunk_dropped();
        }
        if wait {
            cell.chunks_wait();
        }
        stores
    }

    /// Store the dirty ones of entries `ids`, which stay: clean, or dirty
    /// when they fail, as `H5D__chunk_flush_entry` marks clean only an entry
    /// it stored (H5Dchunk.c:4355). One the storage has no room for waits
    /// with those the cache let go.
    fn store_cached_entries(&self, index: usize, cell: &DatasetCell, ids: &[usize]) -> Stores {
        let batch: Vec<(usize, Vec<u64>, Image)> = {
            let mut cache = cell.cache();
            ids.iter()
                .filter_map(|&id| {
                    let (coords, image) = cache.begin_write(id)?;
                    Some((id, coords, image))
                })
                .collect()
        };
        if batch.is_empty() {
            return Stores::default();
        }
        let images: Vec<(&[u64], Stored<'_>)> = batch
            .iter()
            .map(|(_, coords, image)| {
                let stored = image
                    .stored()
                    .expect("begin_write hands out a written image");
                (coords.as_slice(), stored)
            })
            .collect();
        let (stored, _) = self.store_chunk_images(index, cell, &images, &[]);
        drop(images);
        let mut cache = cell.cache();
        let mut stores = Stores::default();
        let mut refused = Vec::new();
        for ((id, _, image), stored) in batch.into_iter().zip(stored) {
            match &stored {
                Err(e) if e.storage_full() => {
                    let scaled = cache.remove(id).scaled;
                    refused.push(Outgoing { scaled, image });
                }
                _ => cache.end_write(id, image, stored.is_ok()),
            }
            stores.note(stored);
        }
        let wait = !refused.is_empty();
        cache.wait(refused);
        drop(cache);
        if wait {
            cell.chunks_wait();
        }
        stores
    }

    /// The single owner of a cached image's way to the file
    /// (`H5D__chunk_flush_entry`, H5Dchunk.c:4218): the dataset's pipeline
    /// encodes `images`, in parallel under the `parallel` feature as a batch
    /// chunk write encodes, and the chunks are placed and indexed in that
    /// order as any whole chunk write places one. A packed image is placed as
    /// it was packed while the chunk's pipeline is the one that packed it, and
    /// opened and stored as an image otherwise. Each is stored or fails on
    /// its own, as `H5D__chunk_flush` flushes each entry (:3697-3701).
    /// Returns, too, each of `pack` encoded, stored nowhere: in the wave that
    /// encodes `images` when one does, and otherwise after they are placed,
    /// where its buffers reuse the ones their encodes let go.
    fn store_chunk_images(
        &self,
        index: usize,
        cell: &DatasetCell,
        images: &[(&[u64], Stored<'_>)],
        pack: &[&[u8]],
    ) -> (Vec<IoResult<()>>, Vec<IoResult<Encoded>>) {
        let (kind, pipeline, filtered, chunk_bytes) = {
            let m = cell.lock();
            let filtered: Vec<bool> = images
                .iter()
                .map(|(coords, _)| m.chunk_pipeline(coords).is_some())
                .collect();
            let chunk_bytes = {
                let mut cache = cell.cache();
                cache.stores += 1;
                cache.chunk_bytes as usize
            };
            let pipeline = m.filter_pipeline.clone();
            (m.chunk_index_kind(), pipeline, filtered, chunk_bytes)
        };
        let (encoded, packed) = encode_chunk_images(images, pipeline.as_ref(), &filtered, pack);
        let mut encoded = encoded.into_iter();
        let mut results = Vec::with_capacity(images.len());
        for (&(coords, image), &filtered) in images.iter().zip(&filtered) {
            let encoded = encoded.next().flatten();
            cell.cache().storing = true;
            let stored = match (image, encoded, kind) {
                (_, Some(Err(e)), _) => Err(e),
                (_, Some(Ok((data, filter_mask))), Some(kind)) => self.index_chunk(
                    index,
                    kind,
                    coords,
                    super::ChunkBytes::Prefiltered {
                        data: &data,
                        filter_mask,
                    },
                ),
                (Stored::Packed(p), _, Some(kind))
                    if filtered && pipeline.as_ref() == Some(&*p.pipeline) =>
                {
                    self.index_chunk(
                        index,
                        kind,
                        coords,
                        super::ChunkBytes::Prefiltered {
                            data: &p.stored,
                            filter_mask: p.mask,
                        },
                    )
                }
                (Stored::Packed(p), ..) => p.unpack(chunk_bytes).and_then(|image| {
                    let stored = self.write_chunk_at_coords(index, coords, &image);
                    free_block(image);
                    stored
                }),
                (Stored::Image(image), ..) => self.write_chunk_at_coords(index, coords, image),
            };
            cell.cache().storing = false;
            results.push(stored);
        }
        let packed = packed.unwrap_or_else(|| {
            pipeline.map_or_else(Vec::new, |pipeline| encode_each(&pipeline, pack))
        });
        (results, packed)
    }

    /// Store every image of dataset `index`'s cache that is written: those
    /// evicted first, in the order they left, then the dirty entries in
    /// list order, which stay (`H5D__chunk_flush`, H5Dchunk.c:3680). A
    /// failure stops none of the others; the first is returned.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(super) fn flush_chunk_cache(&self, index: usize) -> IoResult<()> {
        self.store_cache(index).into_result()
    }

    /// [`flush_chunk_cache`](Self::flush_chunk_cache), telling the chunks
    /// that wait from those that are gone.
    pub(super) fn store_cache(&self, index: usize) -> Stores {
        let cell = self.ds(index);
        if cell.cache().is_empty() {
            return Stores::default();
        }
        let evicted = self.store_outgoing(&cell);
        let ids = cell.cache().ids();
        evicted.and(self.store_cached_entries(index, &cell, &ids))
    }

    /// [`close_ended_opens`](Self::close_ended_opens), then
    /// [`store_chunk_caches`](Self::store_chunk_caches) of every dataset.
    pub(crate) fn flush_chunk_caches(&mut self) -> IoResult<()> {
        self.close_ended_opens();
        self.store_chunk_caches(0..self.dataset_count())
    }

    /// [`flush_chunk_cache`](Self::flush_chunk_cache) of each live one of
    /// `datasets`, each whatever the others did; the first failure is
    /// returned, one a close met before them first.
    pub(crate) fn store_chunk_caches(
        &mut self,
        datasets: impl IntoIterator<Item = usize>,
    ) -> IoResult<()> {
        self.room_of_dropped(None);
        let mut flushed = self.dropped_chunks.get_mut().take().map_or(Ok(()), Err);
        for i in datasets {
            let cell = self.ds(i);
            if cell.lock().life.freed() {
                continue;
            }
            let stored = (self.finish_steps(&cell))
                .and_then(|()| self.flush_chunk_cache(i))
                .and_then(|()| self.finish_begun(&cell));
            flushed = flushed.and(stored);
        }
        flushed
    }

    /// Store dataset `index`'s written chunks and forget them all, before an
    /// operation that rewrites or frees stored chunks through the index.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(super) fn empty_chunk_cache(&self, index: usize) -> IoResult<()> {
        self.flush_chunk_cache(index)?;
        self.ds(index).cache().clear();
        Ok(())
    }

    /// The image chunk `coords` holds in dataset `index`'s cache.
    pub(super) fn cached_chunk_image(
        &self,
        index: usize,
        coords: &[u64],
    ) -> IoResult<Option<Vec<u8>>> {
        let cell = self.ds(index);
        let mut cache = cell.cache();
        cache.image_copy(coords)
    }

    /// Store chunk `coords` if the cache holds it written, so its stored
    /// block and index entry are current, as `H5D__chunk_direct_read`
    /// flushes it (H5Dchunk.c:560-583). An evicted image is stored with
    /// those that left before it, and one that waits by itself.
    pub(super) fn flush_cached_chunk(&self, index: usize, coords: &[u64]) -> IoResult<()> {
        let cell = self.ds(index);
        let batch = {
            let mut cache = cell.cache();
            match cache.outgoing_at(coords) {
                None => Vec::new(),
                Some(at) if at < cache.waits => vec![cache.take_outgoing(at)],
                Some(_) => cache.take_batch(usize::MAX),
            }
        };
        let left = self.store_batch(&cell, batch, None, false);
        let id = cell.cache().find(coords);
        let stores = match id {
            Some(id) => left.and(self.store_cached_entries(index, &cell, &[id])),
            None => left,
        };
        let waits = cell.cache().outgoing_at(coords).is_some();
        match waits {
            true => stores.into_result(),
            false => stores.failed(),
        }
    }

    /// Store chunk `coords` of dataset `index` if the cache holds it
    /// written, and let it go, as `H5D__chunk_direct_read` evicts it before
    /// it reads the stored chunk (H5Dchunk.c:564-583).
    pub(crate) fn evict_cached_chunk(&self, index: usize, coords: &[u64]) -> IoResult<()> {
        let cell = self.ds(index);
        let _op = cell.read_op();
        self.finish_steps(&cell)?;
        self.flush_cached_chunk(index, coords)?;
        let mut cache = cell.cache();
        if let Some(id) = cache.find(coords) {
            if let Image::Clean(image) = cache.remove(id).image {
                free_block(image);
            }
        }
        Ok(())
    }

    /// The extent of dataset `cell` moved to `dims`: rehash its cache and
    /// evict what lost its slot.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(super) fn move_chunk_cache_extent(&self, cell: &DatasetCell, dims: &[u64]) -> IoResult<()> {
        cell.move_cache_extent(dims);
        self.store_outgoing(cell).into_result()
    }

    /// The end of a read of dataset `index`: what its chunks evicted goes
    /// out, as libhdf5 stores each as it leaves. A full disk is no failure of
    /// the read, and what it refuses waits; while a change is unfinished
    /// nothing is tried.
    ///
    /// The caller holds the dataset's op lock.
    pub(super) fn end_read(&self, index: usize) -> IoResult<()> {
        let cell = self.ds(index);
        if cell.unfinished.lock().is_empty() {
            return self.store_outgoing(&cell).failed();
        }
        cell.chunks_wait();
        Ok(())
    }

    /// Store and free the cached chunks of each dataset whose open ended and
    /// that no open holds again, as `H5D_close` destroys the cache
    /// (`H5D__chunk_dest`, H5Dchunk.c:3781). A close has no caller to fail
    /// here, so the failure `H5Dclose` would return is kept for the file's
    /// next flush or close; and a dataset an operation holds, which a
    /// handle's drop cannot wait on, is left to the next call.
    pub(crate) fn close_ended_opens(&self) {
        let mut busy = Vec::new();
        for index in self.opens.take_ended() {
            let cell = self.ds(index);
            if cell.lock().life.freed() || self.dataset_is_open(index) {
                continue;
            }
            let Some(_op) = cell.try_close_op() else {
                busy.push(index);
                continue;
            };
            // A chunk that waits is told by the operation that meets it.
            if let Err(e) = self.free_chunk_cache(index).failed() {
                self.dropped_chunks.lock().get_or_insert(e);
            }
        }
        self.opens.end_later(busy);
    }

    /// The end of an operation that reached dataset `index` by name: with no
    /// open of it alive, the open the operation made is closed, as libhdf5's
    /// open, write and close of the dataset would close it.
    ///
    /// The caller holds the dataset's op lock or the writer exclusively.
    pub(super) fn close_unopened_chunk_cache(&self, index: usize) -> IoResult<()> {
        if self.dataset_is_open(index) {
            return Ok(());
        }
        self.free_chunk_cache(index).into_result()
    }

    /// Whether an open of dataset `index` is alive.
    pub(super) fn dataset_is_open(&self, index: usize) -> bool {
        let key = crate::io::reader::DatasetKey::Session(index);
        self.opens.live(key).is_some()
    }

    /// Whether dataset `index`'s chunks enter its cache.
    pub(crate) fn chunks_enter_cache(&self, index: usize) -> bool {
        self.ds(index).cache().admits_chunks()
    }

    /// Store every written chunk of dataset `index`, then evict every entry,
    /// storing again what is still written and dropping what fails, as
    /// `H5D_close` flushes the dataset and `H5D__chunk_dest` evicts each
    /// entry whatever the others did (H5Dint.c:1957, H5Dchunk.c:3803). What
    /// the storage has no room for waits; while a change is unfinished
    /// nothing is tried.
    pub(super) fn free_chunk_cache(&self, index: usize) -> Stores {
        let cell = self.ds(index);
        let tries = cell.unfinished.lock().is_empty();
        let mut stores = match tries {
            true => self.store_cache(index),
            false => Stores::default(),
        };
        {
            let mut cache = cell.cache();
            let ids = cache.ids();
            cache.evict(&ids);
        }
        if tries && !stores.waits() {
            stores = stores.and(self.store_outgoing(&cell));
        }
        let waits = {
            let mut cache = cell.cache();
            cache.close();
            !cache.is_empty()
        };
        if waits {
            cell.chunks_wait();
            let mut closed = self.closed_waiting.lock();
            closed.push(index);
            self.closed_wait.store(true, Ordering::Relaxed);
        }
        stores
    }

    /// Store what closed datasets were left with, before dataset `cell`,
    /// whose op lock the caller holds, takes in more: refused chunks are
    /// never more than the caches of the datasets open together hold. Only a
    /// full disk refuses `cell` its operation: what one that fails otherwise
    /// has left is for the next flush or close, which tells the failure.
    #[cold]
    pub(super) fn finish_closed(&self, cell: &DatasetCell) -> IoResult<()> {
        let mut closed = std::mem::take(&mut *self.closed_waiting.lock());
        closed.sort_unstable();
        closed.dedup();
        let mut finished = Ok(());
        closed.retain(|&index| {
            let other = self.ds(index);
            if index == cell.index || other.lock().life.freed() {
                return false;
            }
            if finished.is_ok() {
                // One an operation holds is finished by that.
                if let Some(_op) = other.try_close_op() {
                    match self.finish_begun(&other) {
                        Err(e) if !e.storage_full() => {
                            self.dropped_chunks.lock().get_or_insert(e);
                        }
                        ended => finished = ended,
                    }
                    return finished.is_err();
                }
            }
            true
        });
        let mut waiting = self.closed_waiting.lock();
        waiting.append(&mut closed);
        (self.closed_wait).store(!waiting.is_empty(), Ordering::Relaxed);
        finished
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache(chunk: &[u64], element_size: u64) -> ChunkCache {
        ChunkCache::new(Some(chunk), element_size)
    }

    fn order(c: &ChunkCache) -> Vec<Vec<u64>> {
        c.ids()
            .into_iter()
            .map(|id| c.entry(id).scaled.to_vec())
            .collect()
    }

    #[test]
    fn the_hash_shifts_each_inner_coordinate_by_its_encoding_bits() {
        // 10 x 20 chunks: dimension 1 needs 5 bits (32 >= 20).
        let bits = encode_bits(&[100, 200], &[10, 10], false);
        assert_eq!(bits, [4, 5]);
        assert_eq!(hash(&bits, &[3, 7]), ((3 << 5) ^ 7) % NSLOTS);
        // Rank 1 keeps no scaled dimensions; the coordinate is the hash.
        let bits = encode_bits(&[100], &[10], false);
        assert_eq!(hash(&bits, &[9000]), 9000 % NSLOTS);
    }

    /// 25 x 25 in 10 x 10 chunks is 3 x 3 chunks as an open counts them and
    /// 2 x 2 once the extent moved, so chunk [1, 0] hashes to 1 << 2 or
    /// 1 << 1; a close forgets the move.
    #[test]
    fn an_open_counts_partial_chunks_and_a_moved_extent_does_not() {
        let slot_of_first_entry = |c: &mut ChunkCache, dims: &[u64]| {
            let id = c.admit(&[1, 0], Image::Dirty(vec![0; 100]), dims);
            let slot = c.entry(id).slot;
            c.remove(id);
            slot
        };
        let mut c = cache(&[10, 10], 1);
        assert_eq!(slot_of_first_entry(&mut c, &[25, 25]), Some(4));
        assert!(c.move_extent(&[25, 26]).is_empty());
        assert_eq!(slot_of_first_entry(&mut c, &[25, 26]), Some(2));
        c.close();
        assert_eq!(slot_of_first_entry(&mut c, &[25, 26]), Some(4));
    }

    #[test]
    fn a_clear_keeps_the_clean_images_buffers_for_the_next_images() {
        let mut c = cache(&[4099], 1);
        let image = vec![5; 4099];
        let at = image.as_ptr();
        c.admit(&[0], Image::Clean(image), &[4099]);
        c.clear();
        let next = take_block(4099).unwrap();
        assert_eq!(next.as_ptr(), at);
    }

    #[test]
    fn a_hit_moves_the_entry_one_place_toward_the_tail() {
        let mut c = cache(&[10], 1);
        for i in 0..4 {
            c.admit(&[i], Image::Dirty(vec![0; 10]), &[40]);
        }
        let id = c.find(&[1]).unwrap();
        c.touch(id);
        assert_eq!(order(&c), [[0], [2], [1], [3]]);
        let id = c.find(&[3]).unwrap();
        c.touch(id);
        assert_eq!(order(&c), [[0], [2], [1], [3]]);
    }

    /// Eight 1 MiB chunks, each accessed as `access` says, fill the
    /// cache; the chunks the ninth's entry evicts.
    fn victims_of_ninth(access: impl Fn(&mut ChunkCache, usize, u64)) -> Vec<Vec<u64>> {
        let mib = 1024 * 1024;
        let mut c = cache(&[mib], 1);
        for i in 0..8 {
            let id = c.admit(&[i], Image::Dirty(Vec::new()), &[64 * mib]);
            access(&mut c, id, i);
        }
        let ids = c.victims_for(&[8]);
        ids.iter().map(|&id| c.entry(id).scaled.to_vec()).collect()
    }

    #[test]
    fn prune_takes_entries_read_or_written_whole_first_then_any_from_the_head() {
        let mib = 1024 * 1024;
        let written_whole_at = |at: u64| {
            move |c: &mut ChunkCache, id: usize, i: u64| {
                c.unlock(id, true, if i == at { mib } else { 1 })
            }
        };
        assert_eq!(victims_of_ninth(written_whole_at(5)), [[5]]);
        // Read whole and never written, or both.
        let read_whole_at_3 = |c: &mut ChunkCache, id: usize, i: u64| {
            c.unlock(id, false, if i == 3 { mib } else { 1 })
        };
        assert_eq!(victims_of_ninth(read_whole_at_3), [[3]]);
        let both_at_6 = |c: &mut ChunkCache, id: usize, i: u64| {
            c.unlock(id, true, 1);
            if i == 6 {
                c.unlock(id, true, mib);
                c.unlock(id, false, mib);
            }
        };
        assert_eq!(victims_of_ninth(both_at_6), [[6]]);
        // Read whole but written in part is not taken first.
        let read_whole_written_part = |c: &mut ChunkCache, id: usize, _: u64| {
            c.unlock(id, true, 1);
            c.unlock(id, false, mib);
        };
        // With no entry taken first, the second pointer takes the head
        // once the first has walked w0 = 0.75 of the list.
        assert_eq!(victims_of_ninth(read_whole_written_part), [[0]]);
        assert_eq!(victims_of_ninth(written_whole_at(9)), [[0]]);
    }

    #[test]
    fn a_slot_collision_evicts_the_occupant() {
        let mut c = cache(&[1], 1);
        c.admit(&[3], Image::Dirty(vec![0]), &[100_000]);
        let ids = c.victims_for(&[3 + NSLOTS]);
        assert_eq!(ids, [c.find(&[3]).unwrap()]);
    }

    /// The bytes every dataset of `file`'s session holds cached.
    fn cached_bytes(file: &crate::H5File) -> u64 {
        let inner = crate::file::borrow_inner(&file.inner).unwrap();
        let crate::file::H5FileInner::Writer(w) = &*inner else {
            panic!("a write session");
        };
        (0..w.dataset_count())
            .map(|i| w.ds(i).cache().nbytes_used)
            .sum()
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "rust_hdf5_chunk_cache_{tag}_{}.h5",
            std::process::id()
        ))
    }

    /// Each dataset's cache lives while a handle on it does: thousands of
    /// datasets written in part, each handle dropped, hold nothing cached.
    #[test]
    fn the_last_handle_frees_the_cache_of_its_dataset() {
        let path = scratch("handles");
        let file = crate::H5File::create(&path).unwrap();
        let make = |name: &str| {
            let ds = file
                .new_dataset::<i32>()
                .shape([16, 16])
                .chunk(&[16, 16])
                .create(name)
                .unwrap();
            ds.write_slice(&[0, 0], &[1, 16], &[1; 16]).unwrap();
            ds
        };
        let kept: Vec<_> = (0..4).map(|i| make(&format!("kept{i}"))).collect();
        assert_eq!(cached_bytes(&file), 4 * 1024);
        for i in 0..2000 {
            drop(make(&format!("d{i}")));
            assert_eq!(cached_bytes(&file), 4 * 1024);
        }
        // A second handle keeps the open: the first one's drop frees nothing.
        let again = file.dataset_writer("kept0").unwrap();
        drop(kept);
        assert_eq!(cached_bytes(&file), 1024);
        drop(again);
        assert_eq!(cached_bytes(&file), 0);
        file.close().unwrap();
        let back = crate::H5File::open(&path).unwrap();
        for name in ["kept0", "kept3", "d0", "d1999"] {
            let got = back.dataset(name).unwrap().read_raw::<i32>().unwrap();
            assert_eq!(&got[..17], &[[1; 16].as_slice(), &[0]].concat(), "{name}");
        }
        std::fs::remove_file(&path).ok();
    }

    /// A last handle's drop that meets an operation holding the dataset or
    /// the file leaves the open to the next flush, which closes it.
    #[test]
    fn a_drop_that_cannot_close_leaves_the_open_to_the_next_flush() {
        let path = scratch("parked");
        let file = crate::H5File::create(&path).unwrap();
        let make = |name: &str| {
            let ds = file
                .new_dataset::<i32>()
                .shape([16])
                .chunk(&[16])
                .create(name)
                .unwrap();
            ds.write_slice(&[0], &[1], &[1]).unwrap();
            ds
        };
        let ds = make("op");
        {
            let inner = crate::file::borrow_inner(&file.inner).unwrap();
            let crate::file::H5FileInner::Writer(w) = &*inner else {
                panic!("a write session");
            };
            let cell = w.ds(0);
            let _op = cell.read_op();
            drop(ds);
        }
        let ds = make("file");
        {
            let _held = crate::file::borrow_inner_mut(&file.inner).unwrap();
            drop(ds);
        }
        assert_eq!(cached_bytes(&file), 2 * 64);
        file.flush().unwrap();
        assert_eq!(cached_bytes(&file), 0);
        file.close().unwrap();
        let back = crate::H5File::open(&path).unwrap();
        for name in ["op", "file"] {
            let got = back.dataset(name).unwrap().read_raw::<i32>().unwrap();
            assert_eq!(got[..2], [1, 0], "{name}");
        }
        std::fs::remove_file(&path).ok();
    }

    /// A virtual dataset's open holds the opens of the sources it read
    /// (H5Dvirtual.c:955), so a source whose last handle went first closes
    /// with it.
    #[test]
    fn a_source_a_virtual_open_held_closes_with_it() {
        let path = scratch("vds_source");
        let file = crate::H5File::create(&path).unwrap();
        let src = file
            .new_dataset::<i32>()
            .shape([16])
            .chunk(&[16])
            .create("src")
            .unwrap();
        src.write_slice(&[0], &[1], &[1]).unwrap();
        let v = file
            .new_dataset::<i32>()
            .shape([16])
            .virtual_mapping(
                crate::Selection::All,
                ".",
                "src",
                [16u64],
                crate::Selection::All,
            )
            .create("v")
            .unwrap();
        assert_eq!(v.read_raw::<i32>().unwrap()[..2], [1, 0]);
        drop(src);
        assert_eq!(cached_bytes(&file), 64);
        drop(v);
        assert_eq!(cached_bytes(&file), 0);
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// An append by name holds no handle, so the chunk it patched is written
    /// and freed at its end, as libhdf5's open, write and close would.
    #[test]
    fn an_append_by_name_closes_what_it_opened() {
        let path = scratch("by_name");
        {
            let file = crate::H5File::create(&path).unwrap();
            drop(file.create_appendable_vlen_dataset("s", 4, None).unwrap());
            file.append_vlen_strings("s", &["a", "b", "c"]).unwrap();
            file.close().unwrap();
        }
        let file = crate::H5File::open_rw(&path).unwrap();
        // Rows 3.. of the stored partial chunk 0 are patched through the cache.
        file.append_vlen_strings("s", &["d", "e", "f"]).unwrap();
        assert_eq!(cached_bytes(&file), 0);
        let held = file.dataset_writer("s").unwrap();
        file.append_vlen_strings("s", &["g", "h"]).unwrap();
        drop(held);
        file.close().unwrap();
        let got = crate::H5File::open(&path)
            .unwrap()
            .dataset("s")
            .unwrap()
            .read_vlen_strings()
            .unwrap();
        assert_eq!(got, ["a", "b", "c", "d", "e", "f", "g", "h"]);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_grow_that_changes_the_encoding_rehashes_and_evicts_collisions() {
        // 2 x 2 chunks: dimension 1 encodes in 1 bit, so [0, 4] hashes to 4
        // and [1, 0] to 2. At 2 x 4 it takes 2 bits and [1, 0] moves to 4,
        // which [0, 4] held: [0, 4] waits to be evicted.
        let mut c = cache(&[10, 10], 1);
        c.admit(&[0, 4], Image::Dirty(vec![0; 100]), &[20, 20]);
        c.admit(&[1, 0], Image::Dirty(vec![0; 100]), &[20, 20]);
        assert_eq!(c.encode_bits.as_deref(), Some([1, 1].as_slice()));
        assert!(c.move_extent(&[20, 21]).is_empty());
        assert_eq!(c.encode_bits.as_deref(), Some([1, 1].as_slice()));
        let a = c.find(&[0, 4]).unwrap();
        assert_eq!(c.move_extent(&[20, 40]), [a]);
        assert_eq!(c.encode_bits.as_deref(), Some([1, 2].as_slice()));
        assert_eq!(c.find(&[1, 0]), Some(1));
        // Out of its slot, the displaced entry is still found until it goes.
        assert_eq!(c.find(&[0, 4]), Some(a));
        c.remove(a);
        assert_eq!(c.find(&[0, 4]), None);
        assert_eq!(c.find(&[1, 0]), Some(1));
    }
}
