use std::fs::{File, OpenOptions};
use std::mem::MaybeUninit;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::atomic::{fence, AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError, RwLock};

use crate::format::alloc::append;
use crate::format::defined::Byte;
#[cfg(all(test, unix, feature = "deflate"))]
use crate::io::full_disk;
use crate::io::held::{Held, Which};
use crate::io::io_error_again;
use crate::io::locking::{self, FileLocking, LockMode};

// The `threadsafe` writer's safety rests on positioned I/O: concurrent
// pread/pwrite at distinct offsets on a shared `&File` never race because each
// call carries its own explicit offset and never consults a shared file cursor.
// (On Windows, `seek_read`/`seek_write` may update the file position as a side
// effect, but since no concurrent positioned op reads that position, distinct
// offsets still cannot race.) On a target that is neither Unix nor
// Windows there is no positioned API, so the pwrite_all/pread fallbacks below
// fall back to seek+read/write on the shared cursor — which IS a data race
// when the writer methods run concurrently through the shared read guard. The
// in-fallback comment assumes "the writer must stay serialized," but under
// `threadsafe` it is not. Rather than let that silent-corruption path be
// reachable, refuse to build the feature where its premise does not hold.
#[cfg(all(feature = "threadsafe", not(any(unix, windows))))]
compile_error!(
    "the `threadsafe` feature requires positioned file I/O (pread/pwrite), \
     which is only available on Unix and Windows targets; on this target the \
     seek-based fallback would race the shared file cursor across threads"
);

/// What makes two opens one file. Unix compares device and inode, as
/// libhdf5's sec2 driver does (`H5FD__sec2_cmp`), so a hard link counts;
/// elsewhere the canonical path, which a symlink shares and a hard link does
/// not.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct FileId {
    #[cfg(unix)]
    dev_ino: (u64, u64),
    #[cfg(not(unix))]
    canonical: std::path::PathBuf,
}

impl FileId {
    /// The file `path` names now.
    pub(crate) fn of_path(path: &Path) -> std::io::Result<Self> {
        #[cfg(unix)]
        {
            Ok(Self::of(&std::fs::metadata(path)?))
        }
        #[cfg(not(unix))]
        {
            Ok(Self {
                canonical: std::fs::canonicalize(path)?,
            })
        }
    }

    #[cfg(unix)]
    fn of(meta: &std::fs::Metadata) -> Self {
        use std::os::unix::fs::MetadataExt;
        Self {
            dev_ino: (meta.dev(), meta.ino()),
        }
    }
}

/// That the writer of a [`FileHandle`] failed, and why: an operation on it
/// panicked part way. Every write holds it shared for as long as it writes
/// and refuses once it is set, and it is set held exclusively, so from then
/// on no byte of the file changes: a write already under way finishes first,
/// none starts after, and what the accumulator still holds is never written.
#[derive(Default)]
pub(crate) struct Failure(RwLock<Option<String>>);

impl Failure {
    /// Record `why`, unless a failure is recorded already.
    pub(crate) fn record(&self, why: String) {
        self.0
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .get_or_insert(why);
    }

    pub(crate) fn get(&self) -> Option<String> {
        self.0
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Let one write through: no failure is recorded while the returned
    /// guard lives. Refused with the failure once one is.
    pub(crate) fn admit(&self) -> std::io::Result<impl Sized + '_> {
        let held = self.0.read().unwrap_or_else(PoisonError::into_inner);
        match &*held {
            Some(why) => Err(std::io::Error::other(why.clone())),
            None => Ok(held),
        }
    }

    /// Wait for the writes under way and let none start while the returned
    /// guard lives.
    fn hold_writes(&self) -> std::io::Result<impl Sized + '_> {
        let held = self.0.write().unwrap_or_else(PoisonError::into_inner);
        match &*held {
            Some(why) => Err(std::io::Error::other(why.clone())),
            None => Ok(held),
        }
    }
}

#[cfg(test)]
thread_local! {
    /// The syncs this thread asked any handle for.
    pub(crate) static SYNCS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Wraps `std::fs::File` with positioned (pread / pwrite) I/O convenience
/// methods.
///
/// Every read and write takes an explicit byte offset and never consults a
/// shared file cursor. Positioned operations at distinct offsets on a
/// shared `&File` are safe to issue concurrently — on Windows the cursor may
/// move as a side effect, but nothing consults it — which is what lets the
/// `threadsafe` fine-grained writer read and write chunk data from `&self`
/// without holding a global lock (see
/// `docs/threadsafe-fine-grained-locking.md`).
///
/// There is no application-level read buffer. The structural reads the
/// reader makes are at scattered offsets and already over-read whole structures
/// per call (`read_at_most` grabs e.g. a 64 KiB window), so a `BufReader` —
/// whose buffer is discarded on every non-adjacent `seek` — added little for
/// this access pattern, and a buffer would have blocked the `&self` positioned
/// reads the concurrent write path needs.
///
/// Writes do go through one: [`Accum`], the write accumulator, which is the
/// same trade `H5Faccum.c` makes for the C library's sec2 driver. Metadata
/// leaves the writer in 30-to-500-byte pieces laid down in address order, and
/// one `pwrite` per piece costs far more in syscalls than the memcpy that
/// coalesces them. Until SWMR writing starts: see
/// [`start_swmr_write`](Self::start_swmr_write).
pub struct FileHandle {
    /// Shared with this handle's map and its [`read_only_view`]s, so an open
    /// holds one descriptor, as libhdf5's does.
    ///
    /// [`read_only_view`]: Self::read_only_view
    file: Arc<OpenFile>,
    /// Where this handle's reads come from. Every read entry point goes
    /// through it; `file` is private, so no caller can reach the descriptor
    /// around it.
    source: ReadSource,
    /// The writes taken and not yet in the file, shared with this handle's
    /// [`read_only_view`]s. Only [`write_at`](Self::write_at) puts bytes in
    /// it; `file` is private, so no caller can reach the descriptor around it.
    ///
    /// [`read_only_view`]: Self::read_only_view
    pending: Arc<Pending>,
    /// Whether [`write_at`](Self::write_at) may stage a write in `pending`.
    /// Cleared only by [`start_swmr_write`](Self::start_swmr_write), after it
    /// empties `pending`, and never set again: so that stays empty from then
    /// on, and every write is in the file before the next is issued.
    accumulate: bool,
    /// Locked by every sync of `file` for as long as it runs: the kernel
    /// tells an open file of an error once, so the next one has to see how
    /// this one ended. Nothing is waited for while it is held.
    order: Mutex<Order>,
    /// How many syncs of `file` have begun, counted with `order` locked.
    begun: AtomicU64,
    /// Set by [`order_writes`](Self::order_writes): every write and change of
    /// length takes `order` too, with `failure` and `pending` held.
    ordered: bool,
    /// False for files opened read-only; [`write_at`](Self::write_at) then
    /// errors instead of attempting a write.
    writable: bool,
    /// Shared with every operation entered on this handle's writer, which
    /// records it when a panic unwinds through one.
    failure: Arc<Failure>,
    /// Active locking policy. Used when downgrading the lock for SWMR.
    /// When the policy is [`FileLocking::Disabled`], no lock was taken.
    lock_policy: FileLocking,
    /// True if a lock is currently held on the underlying file.
    lock_held: bool,
    /// Why an `fsync` failed. The kernel tells it once and may have dropped
    /// the pages, so no later `fsync` can vouch for them.
    unsynced: OnceLock<std::io::Error>,
    /// `file` opened once more for the byte of [`sync_len`](Self::sync_len),
    /// so that a sync running beside it cannot be told its error instead.
    lengthens: OnceLock<File>,
    /// No byte of [`sync_len`](Self::sync_len) is tried any more: the file
    /// refused one, or can never be opened once more.
    syncs_whole: AtomicBool,
    /// Byte offset of the HDF5 address space within the file: 0 unless the
    /// file has a userblock. Every offset passed to this handle is relative to
    /// it, which is what `H5FD_set_base_addr` does for the C library's
    /// drivers — no caller can forget to add it.
    base: u64,
    alloc: Allocation,
    /// How many times [`load_metadata`](Self::load_metadata) runs a load
    /// whose checksum fails before giving up: libhdf5's
    /// `H5Pset_metadata_read_attempts`, 1 unless the file is read under SWMR.
    read_attempts: std::sync::atomic::AtomicU32,
    #[cfg(test)]
    writes: std::sync::atomic::AtomicU64,
    #[cfg(test)]
    written: std::sync::atomic::AtomicU64,
    /// Reads issued and lends served.
    #[cfg(test)]
    reads: std::sync::atomic::AtomicU64,
}

/// Where a [`FileHandle`]'s bytes come from — the one place that decides, so
/// that no read entry point picks for itself and none can be added that skips
/// the choice.
///
/// INVARIANT: a handle is `Mapped` only when it was opened read-only.
/// [`FileHandle::new_read_only`] is the only constructor that installs a map
/// and the only one that passes `writable: false`, and
/// [`FileHandle::refresh_read_source`] can only retake a map on a handle that
/// already has one. So a writable handle is never mapped, and a map can never
/// go stale against the write accumulator: on a mapped handle
/// [`FileHandle::write_at`] refuses before it can stage a byte.
///
/// A mapped handle serves the file as it was when the map was taken, and its
/// [`ReadSource::len`] is the mapped length — so a read past it fails with
/// `UnexpectedEof` exactly as a `pread` past the end of a file of that length
/// does. Bytes a concurrent SWMR writer appends are outside the map until
/// [`FileHandle::refresh_read_source`] retakes it.
enum ReadSource {
    /// Positioned reads (`pread`) against the descriptor.
    Pread,
    /// A read-only map of the whole file as of the moment it was taken, held
    /// only while the handle holds its shared lock ([`Self::for_read_only`]).
    /// Reads up to [`MAP_MAX_READ`] come out of it; larger ones still go
    /// through `pread` — see there for why.
    ///
    /// Held behind an `Arc` because a zero-copy view handed to a caller
    /// borrows nothing: it clones this handle, so the pages stay mapped for
    /// as long as the view lives even after
    /// [`FileHandle::refresh_read_source`] has retaken the map or the handle
    /// itself is gone — and, the share being a [`LockedMap`], so does the
    /// shared lock the map was taken under.
    #[cfg(feature = "mmap")]
    Mapped(Arc<LockedMap>),
}

/// A read-only map of the file together with the shared lock it was taken
/// under.
///
/// The lock goes only when the file is closed, which the handle's descriptor
/// held here puts off for as long as the map is: a share of the map that
/// outlives its handle — a zero-copy view — still keeps out every writer that
/// honours locks, and a truncation under the map stays impossible for as long
/// as the map is reachable. The one way the lock could go first,
/// [`FileHandle::release_lock`], refuses read-only handles for this reason.
#[cfg(feature = "mmap")]
pub(crate) struct LockedMap {
    map: memmap2::Mmap,
    /// Declared after `map`, so the pages go before the lock does.
    _lock: Arc<OpenFile>,
}

#[cfg(feature = "mmap")]
impl std::ops::Deref for LockedMap {
    type Target = memmap2::Mmap;

    fn deref(&self) -> &memmap2::Mmap {
        &self.map
    }
}

/// Largest read a mapped handle serves out of its map.
///
/// A mapped read trades one syscall entry for faulting the source pages in.
/// Which side of that trade wins depends on the size of the read and on
/// whether the buffer it lands in is one the caller already owns. Measured on
/// this box (tmpfs, 128 MiB file read through in pieces of the given size,
/// fresh map per round, minimum of eight), as the mapped read's time over the
/// same read through `pread`:
///
/// ```text
/// piece      4 KiB  16 KiB  64 KiB  256 KiB  1 MiB   4 MiB  128 MiB
/// warm dst    0.69    0.84    0.94     0.94   0.94    0.94     0.65
/// cold dst    0.92    1.08    1.12     1.14   1.14    1.13     1.24
/// ```
///
/// "Cold" is a buffer freshly allocated for the read, whose own pages have to
/// be faulted in as they are filled; "warm" is one the reader already had.
/// With a cold destination the fault cost of the destination dominates
/// everything, and the map's source-side faults are pure addition — `pread`
/// reaches the same page cache through the kernel's own huge-page mapping and
/// pays nothing per page for it. So the map only pays off for reads small
/// enough that the syscall is the larger half of the work.
///
/// 8 KiB is where this library's reads divide. Metadata windows, small
/// datasets, and filtered chunk images are at or below it — opening and
/// reading 2000 small datasets is 2000 reads of 1 KiB and 2000 of 8 KiB, and
/// it runs 27% faster mapped. A selected run out of a chunked dataset is
/// 64 KiB and a whole chunk is megabytes; those stay on `pread`, and it
/// matters that they do: at a 64 KiB ceiling the 1000-random-slice read
/// workload lost 7.7%, which this ceiling gives back.
///
/// The ceiling only prices the cold row of the table. A read whose
/// destination the caller keeps — [`ReadDst::Reused`] or
/// [`ReadDst::Rewritten`], asserted by the public `*_into` dataset reads —
/// is the warm row, where the map wins at
/// every size, so it is served from the map with no ceiling at all.
#[cfg(feature = "mmap")]
const MAP_MAX_READ: usize = 8 << 10;

/// Where a read's bytes land: the read's own allocation, or a buffer the
/// caller holds. Callers state the fact, and [`ReadDst::background`] alone
/// decides what the bytes a read writes no value to hold.
#[cfg_attr(
    feature = "mmap",
    doc = "The table on [`MAP_MAX_READ`] is priced by the destination: `Fresh` is its cold row \
           (faulted in as it fills), a caller's buffer its warm row (already \
           faulted), and [`ReadSource::map_for`] alone turns it into a choice."
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ReadDst {
    /// The destination was allocated for this read, and may hold nothing
    /// yet; the read defines every byte of it.
    Fresh,
    /// The destination is a buffer the caller reuses across reads. A byte
    /// the read writes no value to keeps what the caller left there, as
    /// `H5Dread` keeps it, and is never read: a struct's padding holds no
    /// value.
    Reused,
    /// A buffer the caller reuses, of which the read defines every byte, as
    /// of a fresh one: for a read whose bytes are converted in place after.
    Rewritten,
}

impl ReadDst {
    /// This destination, for a read that must define every byte of it.
    pub(crate) fn defined(self) -> Self {
        match self {
            ReadDst::Reused => ReadDst::Rewritten,
            dst => dst,
        }
    }

    /// `out`, a destination of this kind, ready for a read that writes no
    /// value to some of its bytes: zeroed now, unless those keep the
    /// caller's.
    pub(crate) fn background(self, out: &mut [MaybeUninit<u8>]) -> &mut [MaybeUninit<u8>] {
        if self != ReadDst::Reused {
            out.fill(MaybeUninit::new(0));
        }
        out
    }
}

impl ReadSource {
    /// The best source a read-only handle can have: a whole-file map when one
    /// can be had under a held shared lock, positioned reads otherwise.
    ///
    /// A map is taken only with `lock_held`. A page of it that a truncation
    /// takes away faults the process on its next touch, and the shared lock
    /// is what keeps a writer that honours locks from opening the file while
    /// the map is out; the one writer that streams with its lock released, a
    /// SWMR writer, only ever grows the file. A handle whose policy waived
    /// the lock, or whose filesystem could not give one, reads through the
    /// descriptor, where a truncated file is an `UnexpectedEof` and never a
    /// fault. This is the one place the rule is applied, so no handle can be
    /// mapped without its lock, and [`FileHandle::release_lock`] drops the
    /// map with the lock.
    ///
    /// Mapping failure is not an open failure. An empty file (`mmap` rejects a
    /// zero length), a file longer than the address space holds, a filesystem
    /// or platform that refuses `mmap` — each lands on `Pread`, which every
    /// caller already cannot tell from a map.
    fn for_read_only(file: &Arc<OpenFile>, lock_held: bool) -> Self {
        #[cfg(feature = "mmap")]
        {
            let len = file.metadata().map(|m| m.len()).unwrap_or(0);
            if lock_held && len > 0 && usize::try_from(len).is_ok() {
                // SAFETY: mapping a file is unsafe because another process
                // can change its bytes, or truncate it out from under the
                // mapping, while it is mapped. The read-only opener holds a
                // shared lock (checked just above), which is the same
                // protection the C library's `H5FD_lock` gives its drivers
                // against a writer that honours locks, and the reader treats
                // the mapped bytes as a snapshot: nothing here caches a
                // borrowed slice, so a concurrent modification can only be
                // seen or not seen, never half-seen.
                if let Ok(map) = unsafe { memmap2::Mmap::map(&***file) } {
                    let _lock = Arc::clone(file);
                    return ReadSource::Mapped(Arc::new(LockedMap { map, _lock }));
                }
            }
        }
        let _ = (file, lock_held);
        ReadSource::Pread
    }

    /// The map to serve a read of `len` bytes from, or `None` when this read
    /// goes to the descriptor — either because the handle has no map, or
    /// because the read is too big to be worth taking out of one
    /// ([`MAP_MAX_READ`]) for the destination it lands in ([`ReadDst`]).
    /// The one place that decides, so that no read entry point can pick for
    /// itself and none can be added that skips the choice.
    #[cfg(feature = "mmap")]
    fn map_for(&self, len: usize, dst: ReadDst) -> Option<&LockedMap> {
        match self {
            ReadSource::Mapped(map) if dst != ReadDst::Fresh || len <= MAP_MAX_READ => Some(map),
            _ => None,
        }
    }

    /// Bytes this source can serve, counted from the start of the file.
    fn len(&self, file: &File) -> std::io::Result<u64> {
        match self {
            #[cfg(feature = "mmap")]
            ReadSource::Mapped(map) => Ok(map.len() as u64),
            ReadSource::Pread => Ok(file.metadata()?.len()),
        }
    }

    /// The one read of the file: up to `buf.len()` bytes at absolute offset
    /// `at`, straight into `buf`; how many it stored, from the front. Past
    /// the file's last byte: zeros when `zeros`, filling `buf`.
    #[cfg_attr(
        feature = "mmap",
        doc = "From the map or the descriptor, as [`map_for`](Self::map_for) decides."
    )]
    fn read_into(
        &self,
        file: &File,
        at: u64,
        buf: &mut [MaybeUninit<u8>],
        dst: ReadDst,
        zeros: bool,
    ) -> std::io::Result<usize> {
        #[cfg(feature = "mmap")]
        if let Some(bytes) = self
            .map_for(buf.len(), dst)
            .and_then(|map| mapped_range(map, at, buf.len()))
        {
            Byte::copy_in(buf, bytes);
            return Ok(buf.len());
        }
        if dst == ReadDst::Fresh {
            populate(buf);
        }
        let read = pread_upto(file, at, buf)?;
        if !zeros {
            return Ok(read);
        }
        buf[read..].fill(MaybeUninit::new(0));
        Ok(buf.len())
    }

    /// The `len` bytes at absolute offset `at` in the map, where
    /// [`read_into`](Self::read_into) would serve `piece`-byte
    /// parts of them into `dst` from it.
    fn lend(&self, at: u64, len: u64, piece: usize, dst: ReadDst) -> Option<&[u8]> {
        #[cfg(feature = "mmap")]
        if let Some(map) = self.map_for(piece, dst) {
            return mapped_range(map, at, usize::try_from(len).ok()?);
        }
        let _ = (at, len, piece, dst);
        None
    }
}

/// Which reads the end of the file's allocated space (absolute) holds.
#[derive(Clone, Copy, Debug)]
enum Allocation {
    /// None is known: reads stop at the file's last byte.
    Unbound,
    /// Every read: past it a read fails (`H5FD_read`, H5FDint.c:245-260).
    Reads(u64),
    /// Only a speculative metadata load (`H5C__verify_len_eoa`): a SWMR
    /// reader's driver holds no read to it (H5FDint.c:245).
    Loads(u64),
}

impl Allocation {
    /// Whether a read past the file's last byte gets zeros, as it does
    /// through `H5FD__sec2_read` (H5FDsec2.c:668) once an end of allocation
    /// is known, held to reads or not.
    fn zero_fills(self) -> bool {
        self.loads().is_some()
    }

    fn reads(self) -> Option<u64> {
        match self {
            Allocation::Reads(eoa) => Some(eoa),
            Allocation::Unbound | Allocation::Loads(_) => None,
        }
    }

    fn loads(self) -> Option<u64> {
        match self {
            Allocation::Reads(eoa) | Allocation::Loads(eoa) => Some(eoa),
            Allocation::Unbound => None,
        }
    }
}

fn buffer_len(len: u64) -> std::io::Result<usize> {
    crate::format::bytes::to_usize(len)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))
}

/// Refuse a read of `len` bytes at absolute offset `at` that ends past `eoa`,
/// in `H5FD_read`'s words (H5FDint.c:257-260). A read of nothing is refused
/// nowhere, as `H5FD_read` returns before the check for one (:235-236).
fn within_eoa(at: u64, len: u64, eoa: u64) -> std::io::Result<()> {
    if len > 0 && at.checked_add(len).is_none_or(|end| end > eoa) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("addr overflow, addr = {at}, size = {len}, eoa = {eoa}"),
        ));
    }
    Ok(())
}

/// `len` bytes of `map` at absolute offset `at`, or `None` where the map
/// does not hold them all and the read goes to the file, which may have
/// grown past the map or ended before it.
///
/// Every mapped read comes through here, so a length or address the file
/// itself supplied can never produce an out-of-bounds slice, nor the
/// `SIGBUS` a raw pointer walk off the end of the mapping would take.
#[cfg(feature = "mmap")]
fn mapped_range(map: &memmap2::Mmap, at: u64, len: usize) -> Option<&[u8]> {
    if len == 0 {
        // A read of nothing succeeds wherever it is asked for, which is what
        // `read_exact_at` does with an empty buffer: it fills it without
        // looking at the offset at all.
        return Some(&[]);
    }
    let end = at.checked_add(len as u64)?;
    map.get(usize::try_from(at).ok()?..usize::try_from(end).ok()?)
}

/// A new buffer of the first bytes `read` stores to in `len` bytes of room,
/// as many as it reports, or an error where `vec![0; len]` would abort: a
/// length the file supplies is bounded by no end of allocation under SWMR
/// read. `read` may report only bytes it stored to, from the front.
fn read_new(
    len: usize,
    read: impl FnOnce(&mut [MaybeUninit<u8>]) -> std::io::Result<usize>,
) -> std::io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::OutOfMemory,
            format!("cannot allocate {len} bytes for a read (file may be corrupt)"),
        )
    })?;
    let n = read(&mut buf.spare_capacity_mut()[..len])?;
    assert!(n <= len, "{n} bytes read into {len}");
    // SAFETY: `read`'s contract: it stored to the first `n` bytes.
    unsafe { buf.set_len(n) };
    Ok(buf)
}

/// Below this a new buffer may be one the allocator recycled with its pages
/// still present, where populating them costs more than the faults it saves;
/// glibc serves a request this large from a fresh `mmap` whatever it freed
/// before (`DEFAULT_MMAP_THRESHOLD_MAX`).
#[cfg(target_os = "linux")]
const POPULATE_MIN: usize = 32 << 20;

/// Fault in the pages of `buf`, fresh room this thread's read is about to
/// fill, before the read stores to it: one `madvise` instead of a page fault
/// per page inside the kernel's copy. Only the filler of a region may do it:
/// populating a whole image from the calling thread serializes the faults
/// that parallel decode workers otherwise take side by side.
#[cfg(target_os = "linux")]
fn populate(buf: &mut [MaybeUninit<u8>]) {
    // The largest page arm64 and ppc64 use, so both ends are page boundaries
    // under any of their page sizes.
    const ALIGN: usize = 64 << 10;
    if buf.len() < POPULATE_MIN {
        return;
    }
    let addr = buf.as_mut_ptr() as usize;
    let start = addr.next_multiple_of(ALIGN);
    let end = (addr + buf.len()) & !(ALIGN - 1);
    // SAFETY: `start..end` lies inside `buf`, and MADV_POPULATE_WRITE only
    // faults its pages in, loading and storing no byte the program sees; a
    // failure, such as EINVAL from a kernel before 5.14, leaves them as they
    // were.
    unsafe {
        libc::madvise(
            start as *mut libc::c_void,
            end - start,
            libc::MADV_POPULATE_WRITE,
        )
    };
}

#[cfg(not(target_os = "linux"))]
fn populate(_: &mut [MaybeUninit<u8>]) {}

/// Upper bound on the buffered range, as `H5F_ACCUM_MAX_SIZE` bounds
/// libhdf5's accumulator.
const ACCUM_MAX: usize = 1 << 20;

/// A write of at least this many bytes goes straight to `pwrite`.
///
/// Raw data must not be copied through the buffer — a chunk write is already
/// one large syscall and staging it would only add a pass over memory — but
/// `FileHandle` is handed offsets and bytes, never the `H5FD_mem_t` class that
/// tells libhdf5 metadata from raw data. Size stands in for the class: every
/// metadata structure the writer emits is far below this, and every raw write
/// worth passing through is above it.
#[cfg(not(feature = "threadsafe"))]
const ACCUM_PASSTHROUGH: usize = 8 << 10;

/// Whether a write of `len` bytes is worth staging rather than issuing.
#[cfg(not(feature = "threadsafe"))]
fn stageable(len: usize) -> bool {
    len < ACCUM_PASSTHROUGH
}

/// Never, under `threadsafe`: every write goes straight out.
///
/// Coalescing is a single-writer trade. This build's whole premise is that
/// many threads issue positioned writes at distinct offsets at once
/// (`docs/threadsafe-fine-grained-locking.md`), and one shared run is exactly
/// the queue that design exists to remove — two threads writing unrelated
/// datasets would take turns flushing each other's bytes, and a run bridged
/// across a gap would read back and rewrite bytes another thread owns.
/// libhdf5 can accumulate because its accumulator sits behind the global API
/// lock; this build has no such lock, so it keeps the behaviour it had before
/// the accumulator existed.
#[cfg(feature = "threadsafe")]
fn stageable(_len: usize) -> bool {
    false
}

/// The accumulator bridges a gap narrower than this to keep one run going,
/// and to write it with one `pwrite`.
///
/// Blocks one flush writes need not be adjacent: between two of them can lie
/// bytes the flush does not rewrite, a block written earlier or one released.
/// Bridging that slack keeps one run going where breaking it would cost a
/// `pwrite` per block. No page lies whole in a gap narrower than one, so a
/// write along it asks the disk for no room its two sides do not need.
const ACCUM_MAX_GAP: u64 = 4096;

/// The write accumulator: one contiguous run of bytes waiting for a single
/// `pwrite`, the trade `H5F__accum_write` (H5Faccum.c) makes for the C
/// library's sec2 driver.
///
/// INVARIANT: `buf` holds the bytes the file must end up with over
/// `start .. start + buf.len()`, and `gaps` names every sub-range of it that
/// holds none: no write filled it, or the block there was given back. A gap
/// is a placeholder, never a value: [`Accum::flush`] either passes over it or
/// writes it along, one no write filled read back off the file before. So
/// joining a run across a gap puts no byte in the file that no write put in
/// the run, whatever in the file still names a block given back.
///
/// A run the file refuses stays: every write in it was answered as done. The
/// next flush tries it again, and a read finds it here.
struct Accum {
    /// Absolute file offset of `buf[0]`. Meaningless while `buf` is empty.
    start: u64,
    buf: Vec<u8>,
    /// Disjoint and ascending, and none at the end of the run.
    gaps: Vec<Gap>,
    /// The file refused the run as it stands, and a caller has the error.
    refused: bool,
    /// The next write is to find the run in the file: see
    /// [`FileHandle::fence`].
    fenced: bool,
}

/// A part of the run that holds no value, as offsets into its `buf`.
#[derive(Clone, Debug, PartialEq)]
struct Gap {
    at: std::ops::Range<usize>,
    /// `buf` has there what a write put, in a block given back since. Else it
    /// has nothing, and the file's bytes are to stay.
    written: bool,
}

impl Accum {
    fn new() -> Self {
        Accum {
            start: 0,
            buf: Vec::new(),
            gaps: Vec::new(),
            refused: false,
            fenced: false,
        }
    }

    /// Absolute file offset one past the last buffered byte.
    fn end(&self) -> u64 {
        self.start + self.buf.len() as u64
    }

    /// Write the buffered run out and empty it.
    fn flush(&mut self, file: &File) -> std::io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let result = self.write_out(file);
        match result {
            Ok(()) => self.clear(),
            Err(_) => self.refused = true,
        }
        result
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.gaps.clear();
        self.refused = false;
        self.fenced = false;
    }

    /// What the run holds between its gaps.
    fn pieces(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        let from = std::iter::once(0).chain(self.gaps.iter().map(|g| g.at.end));
        let to = self.gaps.iter().map(|g| g.at.start);
        from.zip(to.chain(std::iter::once(self.buf.len())))
            .map(|(from, to)| from..to)
            .filter(|piece| !piece.is_empty())
    }

    /// Write out what the file takes of the run, and empty it.
    fn give_up(&mut self, file: &File) {
        if self.flush(file).is_ok() {
            return;
        }
        for piece in self.pieces() {
            let _ = self.write_piece(file, piece);
        }
        self.clear();
    }

    /// Write the run out if it shares a byte with `at .. end`.
    fn make_way(&mut self, file: &File, at: u64, end: u64) -> std::io::Result<()> {
        if at < self.end() && end > self.start {
            self.flush(file)?;
        }
        Ok(())
    }

    /// Write the run out if it is to go before a write to `at .. end`.
    fn make_way_for_write(&mut self, file: &File, at: u64, end: u64) -> std::io::Result<()> {
        if self.fenced {
            self.flush(file)?;
        }
        self.make_way(file, at, end)
    }

    /// Lay the run over `out`, whose first `read` bytes the file gave from
    /// absolute offset `at` on; how many `out` holds then. What the file
    /// lacks before the run reads as the zeros of a hole.
    fn lay_over(&self, at: u64, out: &mut [MaybeUninit<u8>], read: usize) -> usize {
        let room = out.len() as u64;
        let within = |offset: u64| offset.saturating_sub(at).min(room) as usize;
        if self.buf.is_empty() || within(self.end()) == 0 {
            return read;
        }
        let holds = within(self.end()).max(read);
        out[read..holds].fill(MaybeUninit::new(0));
        for piece in self.pieces() {
            let (a, b) = (
                within(self.start + piece.start as u64),
                within(self.start + piece.end as u64),
            );
            if a < b {
                let skip = (at + a as u64 - self.start) as usize;
                Byte::copy_in(&mut out[a..b], &self.buf[skip..skip + (b - a)]);
            }
        }
        holds
    }

    /// Write the run out along its narrow gaps, and where that is refused each
    /// piece by itself: a gap can be a hole, which a full disk has no room for
    /// where it has the pieces around it, or a sector gone bad.
    fn write_out(&mut self, file: &File) -> std::io::Result<()> {
        if self.gaps.is_empty() {
            return pwrite_all(file, self.start, &self.buf);
        }
        self.read_back(file)
            .and_then(|()| self.write_pieces(file, ACCUM_MAX_GAP as usize))
            .or_else(|_| self.write_pieces(file, 0))
    }

    /// Put every gap no write filled to the bytes the file holds there.
    fn read_back(&mut self, file: &File) -> std::io::Result<()> {
        if self.gaps.iter().all(|gap| gap.written) {
            return Ok(());
        }
        // The tail of a run that reaches past the end of the file reads
        // as the zeros a hole holds.
        let on_disk = read_new(self.buf.len(), |buf| {
            ReadSource::Pread.read_into(file, self.start, buf, ReadDst::Fresh, true)
        })?;
        for gap in self.gaps.iter().filter(|gap| !gap.written) {
            self.buf[gap.at.clone()].copy_from_slice(&on_disk[gap.at.clone()]);
        }
        Ok(())
    }

    /// Write the pieces, one `pwrite` for those less than `gap` apart.
    fn write_pieces(&self, file: &File, gap: usize) -> std::io::Result<()> {
        let mut pieces = self.pieces();
        let Some(mut joined) = pieces.next() else {
            return Ok(());
        };
        for piece in pieces {
            if piece.start - joined.end < gap {
                joined.end = piece.end;
            } else {
                self.write_piece(file, std::mem::replace(&mut joined, piece))?;
            }
        }
        self.write_piece(file, joined)
    }

    fn write_piece(&self, file: &File, piece: std::ops::Range<usize>) -> std::io::Result<()> {
        pwrite_all(file, self.start + piece.start as u64, &self.buf[piece])
    }

    /// Put `data` at absolute file offset `at` into the run, breaking the run
    /// and starting a new one where it cannot join.
    fn stage(&mut self, file: &File, at: u64, end: u64, data: &[u8]) -> std::io::Result<()> {
        self.refused = false;
        let joins = !self.buf.is_empty() && !self.fenced;
        if joins && end.saturating_sub(self.start) as usize <= ACCUM_MAX {
            // Overwrites part of the run, or extends it: splice in place.
            if at >= self.start && at <= self.end() {
                let off = (at - self.start) as usize;
                if off + data.len() > self.buf.len() {
                    self.buf.resize(off + data.len(), 0);
                }
                self.buf[off..off + data.len()].copy_from_slice(data);
                self.fill_gaps(off..off + data.len());
                return Ok(());
            }
            // Sits a short way past the run: bridge the untouched bytes in
            // between rather than pay a syscall to break the run here.
            if at > self.end() && at - self.end() < ACCUM_MAX_GAP {
                let at = self.buf.len()..(at - self.start) as usize;
                self.buf.resize(at.end, 0);
                self.buf.extend_from_slice(data);
                let written = false;
                self.gaps.push(Gap { at, written });
                return Ok(());
            }
        }
        self.flush(file)?;
        self.buf.extend_from_slice(data);
        self.start = at;
        Ok(())
    }

    /// Drop what the run holds of `at .. end`, bytes nothing is to read any
    /// more.
    fn forget(&mut self, at: u64, end: u64) {
        let within = |offset: u64| (offset.clamp(self.start, self.end()) - self.start) as usize;
        let (mut from, to) = (within(at), within(end));
        let mut i = self.gaps.partition_point(|gap| gap.at.end <= from);
        while from < to {
            let next = self.gaps.get(i).map_or(to, |gap| gap.at.start.min(to));
            if from < next {
                let (at, written) = (from..next, true);
                self.gaps.insert(i, Gap { at, written });
                i += 1;
            }
            from = self.gaps.get(i).map_or(to, |gap| gap.at.end);
            i += 1;
        }
        while let Some(gap) = self.gaps.pop_if(|gap| gap.at.end == self.buf.len()) {
            self.buf.truncate(gap.at.start);
        }
    }

    /// Take `range` out of the gaps: a write has filled it.
    fn fill_gaps(&mut self, range: std::ops::Range<usize>) {
        let from = self.gaps.partition_point(|gap| gap.at.end <= range.start);
        let met = self.gaps[from..].partition_point(|gap| gap.at.start < range.end);
        let met = from..from + met;
        let rest = |gap: &Gap, at: std::ops::Range<usize>| {
            let written = gap.written;
            (!at.is_empty()).then_some(Gap { at, written })
        };
        let cut = &self.gaps[met.clone()];
        let (Some(first), Some(last)) = (cut.first(), cut.last()) else {
            return;
        };
        let left = [
            rest(first, first.at.start..range.start),
            rest(last, range.end..last.at.end),
        ];
        self.gaps.splice(met, left.into_iter().flatten());
    }
}

/// When a write reaches the file.
#[derive(Clone, Copy, PartialEq)]
enum Goes {
    /// At once.
    Now,
    /// With others: it may wait in the accumulator.
    Later,
    /// So, and after every other that is held back.
    Last,
}

/// The writes a [`FileHandle`] has answered as done and its file does not
/// have yet.
struct Pending {
    writes: Mutex<Writes>,
    /// Whether `writes` holds anything or is to hold the next write, kept
    /// outside the mutex so that a read, or a write large enough to go
    /// straight out, can tell there is nothing to flush without taking it.
    /// That matters under `threadsafe`, where many threads issue positioned
    /// writes at once and must not queue behind one another on a lock they
    /// have no bytes in.
    dirty: AtomicBool,
}

/// INVARIANT: where both hold a byte, `held` has the newer one.
struct Writes {
    accum: Accum,
    held: Held,
}

impl Pending {
    fn new() -> Self {
        Self {
            writes: Mutex::new(Writes {
                accum: Accum::new(),
                held: Held::default(),
            }),
            dirty: AtomicBool::new(false),
        }
    }

    fn is_empty(&self) -> bool {
        !self.dirty.load(Ordering::Acquire)
    }

    /// Run `f` on the writes, and keep `dirty` true to them.
    fn with<T>(&self, f: impl FnOnce(&mut Writes) -> T) -> T {
        let mut writes = self.writes.lock().unwrap();
        let result = f(&mut writes);
        let Writes { accum, held } = &*writes;
        let dirty = !accum.buf.is_empty() || held.holding || !held.is_empty();
        self.dirty.store(dirty, Ordering::Release);
        result
    }
}

/// The longest [`FileHandle::load_metadata`] sleeps between two attempts,
/// about a millisecond.
pub(crate) const MAX_RETRY_SLEEP_NS: u64 = 1 << 20;

/// The error a metadata load ends in, which [`FileHandle::load_metadata`]
/// asks whether it is the one failure it retries.
pub(crate) trait LoadError {
    fn is_checksum_mismatch(&self) -> bool;
}

impl LoadError for crate::format::FormatError {
    fn is_checksum_mismatch(&self) -> bool {
        matches!(self, Self::ChecksumMismatch { .. })
    }
}

impl LoadError for crate::io::IoError {
    fn is_checksum_mismatch(&self) -> bool {
        matches!(self, Self::Format(e) if e.is_checksum_mismatch())
    }
}

/// Whether a [`FileHandle::load_metadata`] is already running on this thread.
struct LoadDepth;

thread_local! {
    static IN_LOAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl LoadDepth {
    /// `Some` for the outermost load on this thread, which owns the retry;
    /// dropping it ends that load.
    fn enter() -> Option<Self> {
        // No guard is built for an inner load: its drop would end the outer.
        IN_LOAD.with(|d| if d.replace(true) { None } else { Some(Self) })
    }
}

impl Drop for LoadDepth {
    fn drop(&mut self) {
        IN_LOAD.with(|d| d.set(false));
    }
}

/// The descriptor of an open file, with whatever lock was taken on it. The
/// last holder unlocks before the close: a child forked meanwhile has the
/// descriptor until its exec, and would keep the lock past a close.
struct OpenFile(File);

impl OpenFile {
    fn locked(
        file: File,
        mode: LockMode,
        policy: FileLocking,
    ) -> std::io::Result<(Arc<Self>, bool)> {
        let lock_held = locking::try_acquire(&file, mode, policy)?;
        Ok((Arc::new(Self(file)), lock_held))
    }
}

impl std::ops::Deref for OpenFile {
    type Target = File;

    fn deref(&self) -> &File {
        &self.0
    }
}

impl Drop for OpenFile {
    fn drop(&mut self) {
        let _ = locking::release(&self.0);
    }
}

impl FileHandle {
    /// Wrap an already-opened file. Every constructor goes through here, so
    /// every handle starts with an empty accumulator over its own descriptor.
    fn new(file: Arc<OpenFile>, writable: bool, lock_policy: FileLocking, lock_held: bool) -> Self {
        #[cfg(all(test, unix, feature = "deflate"))]
        if writable {
            full_disk::opened(&file);
        }
        Self {
            file,
            source: ReadSource::Pread,
            pending: Arc::new(Pending::new()),
            accumulate: true,
            order: Mutex::default(),
            begun: AtomicU64::new(0),
            ordered: false,
            writable,
            failure: Arc::default(),
            lock_policy,
            lock_held,
            unsynced: OnceLock::new(),
            lengthens: OnceLock::new(),
            syncs_whole: AtomicBool::new(false),
            base: 0,
            alloc: Allocation::Unbound,
            read_attempts: NonZeroU32::MIN.get().into(),
            #[cfg(test)]
            writes: std::sync::atomic::AtomicU64::new(0),
            #[cfg(test)]
            written: std::sync::atomic::AtomicU64::new(0),
            #[cfg(test)]
            reads: std::sync::atomic::AtomicU64::new(0),
        }
    }

    #[cfg(test)]
    pub(crate) fn writes(&self) -> u64 {
        self.writes.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn written(&self) -> u64 {
        self.written.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn reads(&self) -> u64 {
        self.reads.load(Ordering::Relaxed)
    }

    /// Holds no lock of its own (this handle's outlives it) and reads by
    /// `pread`, never a map, since the file keeps growing. `eoa` is the end of
    /// the space allocated so far, which reads as zeros where it is not yet
    /// written, and what this handle holds back reads as it was written.
    pub(crate) fn read_only_view(&self, eoa: u64) -> std::io::Result<Self> {
        let mut view = Self::new(Arc::clone(&self.file), false, self.lock_policy, false);
        view.pending = Arc::clone(&self.pending);
        view.alloc = Allocation::Reads(self.abs(eoa)?);
        view.base = self.base;
        view.set_metadata_read_attempts(self.metadata_read_attempts());
        Ok(view)
    }

    /// The file this handle has open. `opened_as`, the path it was opened
    /// with, is read only where the metadata carries no identity.
    pub(crate) fn id(&self, opened_as: &Path) -> std::io::Result<FileId> {
        #[cfg(unix)]
        {
            let _ = opened_as;
            Ok(FileId::of(&self.file.metadata()?))
        }
        #[cfg(not(unix))]
        {
            FileId::of_path(opened_as)
        }
    }

    /// Whether `path` names the file this handle has open.
    pub(crate) fn is_open_at(&self, opened_as: &Path, path: &Path) -> bool {
        matches!((self.id(opened_as), FileId::of_path(path)), (Ok(open), Ok(named)) if open == named)
    }

    pub(crate) fn lock_policy(&self) -> FileLocking {
        self.lock_policy
    }

    /// Wrap a file opened read-only. The only constructor that can install a
    /// map — which is what makes `Mapped` imply read-only (see
    /// [`ReadSource`]).
    fn new_read_only(file: Arc<OpenFile>, lock_policy: FileLocking, lock_held: bool) -> Self {
        let source = ReadSource::for_read_only(&file, lock_held);
        let mut handle = Self::new(file, false, lock_policy, lock_held);
        handle.source = source;
        handle
    }

    /// Create a new file with the env-var-derived locking policy.
    #[cfg(test)]
    pub fn create(path: &Path) -> std::io::Result<Self> {
        Self::create_with_locking(path, FileLocking::from_env_or(FileLocking::default()))
    }

    /// Create a new file (truncating if it already exists) opened for
    /// read/write access, with an explicit locking policy.
    ///
    /// The lock is acquired *before* the file is truncated, so a lock
    /// conflict on an existing file does not destroy its contents.
    pub fn create_with_locking(path: &Path, policy: FileLocking) -> std::io::Result<Self> {
        // Open without O_TRUNC first so that we can validate the lock
        // before destroying any existing data.
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        let (file, lock_held) = OpenFile::locked(file, LockMode::Exclusive, policy)?;
        // Now that the lock is held (or skipped per policy), truncate — but
        // only when there is something to truncate. An ftruncate-to-0, even on
        // a brand-new empty file, arms ext4's auto_da_alloc
        // (replace-via-truncate protection), which turns the final close(2)
        // into an implicit writeback of everything written since (~330 ms for
        // a 512^3 f32 dataset) and silently defeats `close_no_sync`.
        if file.metadata()?.len() > 0 {
            set_len(&file, 0)?;
        }
        Ok(Self::new(file, true, policy, lock_held))
    }

    /// Open a file for read/write access, creating it when it does not exist
    /// and keeping whatever it already holds — `O_CREAT | O_RDWR` with no
    /// `O_TRUNC`.
    ///
    /// What `H5D__efl_write` (H5Defl.c) opens an external raw-data file with.
    /// A dataset's External File List slot owns one byte range of a file this
    /// library does not otherwise manage, so a write to it must neither
    /// require the file to exist already nor destroy the ranges its other
    /// slots — or another dataset's — hold in the same file.
    pub fn open_or_create_readwrite_with_locking(
        path: &Path,
        policy: FileLocking,
    ) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        let (file, lock_held) = OpenFile::locked(file, LockMode::Exclusive, policy)?;
        Ok(Self::new(file, true, policy, lock_held))
    }

    /// Open an existing file for read-only access with the env-var-derived
    /// locking policy.
    #[cfg(test)]
    pub fn open_read(path: &Path) -> std::io::Result<Self> {
        Self::open_read_with_locking(path, FileLocking::from_env_or(FileLocking::default()))
    }

    /// Open an existing file for read-only access with an explicit locking
    /// policy. A shared lock is taken so multiple readers can coexist.
    pub fn open_read_with_locking(path: &Path, policy: FileLocking) -> std::io::Result<Self> {
        let file = OpenOptions::new().read(true).open(path)?;
        // The lock goes on before the map is taken, so the map cannot capture
        // a file another opener is in the middle of writing.
        let (file, lock_held) = OpenFile::locked(file, LockMode::Shared, policy)?;
        Ok(Self::new_read_only(file, policy, lock_held))
    }

    /// Open an existing file for read/write access with an explicit locking
    /// policy. An exclusive lock is taken.
    pub fn open_readwrite_with_locking(path: &Path, policy: FileLocking) -> std::io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        let (file, lock_held) = OpenFile::locked(file, LockMode::Exclusive, policy)?;
        Ok(Self::new(file, true, policy, lock_held))
    }

    /// Byte offset of the HDF5 address space within the file — the userblock
    /// size. Zero for a file without one.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Move this handle's address space to start at `base`
    /// (`H5FD_set_base_addr`). Every later offset is taken relative to it.
    pub fn set_base(&mut self, base: u64) {
        self.base = base;
    }

    /// How many times a metadata load whose checksum fails is attempted.
    pub fn metadata_read_attempts(&self) -> NonZeroU32 {
        NonZeroU32::new(self.read_attempts.load(Ordering::Relaxed)).unwrap_or(NonZeroU32::MIN)
    }

    /// Set how many times a metadata load whose checksum fails is attempted
    /// (`H5Pset_metadata_read_attempts`).
    pub fn set_metadata_read_attempts(&self, attempts: NonZeroU32) {
        self.read_attempts.store(attempts.get(), Ordering::Relaxed);
    }

    /// Set this handle up for SWMR writing, the way `H5F__start_swmr_write`
    /// does (H5Fint.c:3978-3996): write out the accumulator and stop using
    /// it, and retry checksummed loads, since another opener may now be
    /// rewriting what this writer reads back.
    ///
    /// A staged write reaches the file after writes issued later: any wide
    /// one that goes straight out, and, within its run, any at a lower
    /// address. Under SWMR that order is what a reader sees, and the writer
    /// lays down every child before the parent that leads to it, so each
    /// write has to be in the file before the next is issued.
    ///
    /// For good: libhdf5 turns the accumulator back on when a start fails,
    /// but only together with taking the SWMR flag back off the superblock,
    /// which this crate's writer never does.
    pub fn start_swmr_write(&mut self) -> std::io::Result<()> {
        self.write_in_order()?;
        self.set_metadata_read_attempts(crate::io::reader::SWMR_METADATA_READ_ATTEMPTS);
        Ok(())
    }

    /// From here on every write is in the file before the next is issued.
    pub(crate) fn write_in_order(&mut self) -> std::io::Result<()> {
        self.flush()?;
        self.accumulate = false;
        Ok(())
    }

    /// From here on, a write over bytes a sync has covered is issued only
    /// once everything written before it is on disk.
    pub(crate) fn order_writes(&mut self) -> std::io::Result<()> {
        if self.ordered {
            return Ok(());
        }
        self.write_in_order()?;
        let mut order = self.lock_order();
        order.high = self.file.metadata()?.len();
        order.unsynced = true;
        self.sync_ordered(&mut order)?;
        drop(order);
        self.ordered = true;
        Ok(())
    }

    /// Put what [`order_writes`](Self::order_writes) holds unsynced on disk.
    pub(crate) fn barrier(&self) -> std::io::Result<()> {
        if !self.ordered {
            return Ok(());
        }
        self.sync_ordered(&mut self.lock_order())
    }

    fn lock_order(&self) -> MutexGuard<'_, Order> {
        self.order.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn sync_ordered(&self, order: &mut Order) -> std::io::Result<()> {
        self.sound()?;
        if order.unsynced {
            self.sync_whole(order, Reach::Data, File::sync_data)?;
        }
        Ok(())
    }

    /// Every sync of the file, whole or in part. One that fails may have
    /// dropped what it was to write, so none that ends later succeeds. No two
    /// at once may be of the same open file.
    fn fsync<T>(&self, sync: impl FnOnce() -> std::io::Result<T>) -> std::io::Result<T> {
        self.sound()?;
        let done = sync().map_err(|e| self.lost(e))?;
        self.sound()?;
        Ok(done)
    }

    fn sound(&self) -> std::io::Result<()> {
        self.unsynced().map_or(Ok(()), Err)
    }

    fn sync_whole(
        &self,
        order: &mut Order,
        reach: Reach,
        sync: fn(&File) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let nth = self.begun.fetch_add(1, Ordering::Relaxed) + 1;
        // Of a write to the file and this count, as in `sync`, one side sees
        // the other's.
        fence(Ordering::SeqCst);
        #[cfg(all(test, unix, feature = "deflate"))]
        let sync = |file: &File| super::full_disk::admit_sync().and_then(|()| sync(file));
        self.fsync(|| sync(&self.file))?;
        #[cfg(test)]
        journal::record(|| journal::Op::Sync);
        order.synced = order.high;
        order.unsynced = false;
        order.data = nth;
        if reach == Reach::All {
            order.all = nth;
        }
        Ok(())
    }

    /// Every write that does not go through the accumulator.
    fn put(&self, at: u64, data: &[u8]) -> std::io::Result<()> {
        if !self.ordered {
            return pwrite_all(&self.file, at, data);
        }
        let mut order = self.lock_order();
        // The superblock's page is always ordered: a new file has no synced
        // bytes yet for its first superblock to be told apart by.
        if at < order.synced.max(self.base + crate::io::allocator::PAGE) {
            self.sync_ordered(&mut order)?;
        }
        order.unsynced = true;
        order.high = order.high.max(at + data.len() as u64);
        pwrite_all(&self.file, at, data)
    }

    /// Every change of the file's length.
    fn resize(&self, len: u64) -> std::io::Result<()> {
        if !self.ordered {
            return set_len(&self.file, len);
        }
        let mut order = self.lock_order();
        // A shrink that reached the disk before the superblock naming the new
        // end would leave the file shorter than the old one says.
        if len < self.file.metadata()?.len() {
            self.sync_ordered(&mut order)?;
        }
        order.unsynced = true;
        set_len(&self.file, len)?;
        order.high = order.high.min(len);
        order.synced = order.synced.min(len);
        Ok(())
    }

    /// Run `load` — one read and decode of checksummed metadata — again while
    /// its checksum fails, up to [`metadata_read_attempts`] times, and return
    /// the last failure unchanged when none passes.
    ///
    /// This is `H5C__load_entry`'s loop: a SWMR writer can be part way through
    /// rewriting the bytes a reader reads, and the checksum is how the reader
    /// tells a torn image from a corrupt one. `load` must re-read everything
    /// its decode depends on, since a stale parent image places the child's
    /// checksum wrongly however often the child itself is re-read.
    ///
    /// libhdf5 sleeps 1 ns after the first failure and doubles the sleep after
    /// each; the doubling stops at [`MAX_RETRY_SLEEP_NS`] so that the SWMR
    /// default of 100 attempts ends in well under a second on an image that
    /// is corrupt rather than torn.
    ///
    /// Only the outermost load on a thread retries: a load that runs inside
    /// another returns its failure at once and the outer one re-runs both, so
    /// attempts do not multiply through nesting.
    ///
    /// [`metadata_read_attempts`]: Self::metadata_read_attempts
    pub(crate) fn load_metadata<T, E: LoadError>(
        &self,
        mut load: impl FnMut() -> Result<T, E>,
    ) -> Result<T, E> {
        let Some(_outermost) = LoadDepth::enter() else {
            return load();
        };
        let mut sleep_ns = 1u64;
        let mut attempt = 1;
        loop {
            match load() {
                Err(e)
                    if e.is_checksum_mismatch()
                        && attempt < self.metadata_read_attempts().get() =>
                {
                    std::thread::sleep(std::time::Duration::from_nanos(sleep_ns));
                    sleep_ns = (sleep_ns * 2).min(MAX_RETRY_SLEEP_NS);
                    attempt += 1;
                }
                result => return result,
            }
        }
    }

    /// Absolute file offset of the HDF5 superblock signature, or `None` when
    /// the file holds no signature at all.
    ///
    /// `H5FD_locate_signature` looks at offset 0 and then at every power of
    /// two from 512 up to the file size: a userblock is a multiple-of-512
    /// power-of-two prefix, so those are the only places a superblock can
    /// start. Called before [`set_base`](Self::set_base), so it reads absolute
    /// offsets.
    pub fn locate_signature(&self) -> std::io::Result<Option<u64>> {
        use crate::format::superblock::HDF5_SIGNATURE;
        self.settle()?;
        let file_len = self.len()?;
        let mut buf = [0u8; HDF5_SIGNATURE.len()];
        let mut addr = 0u64;
        loop {
            if addr + HDF5_SIGNATURE.len() as u64 <= file_len {
                // SAFETY: a read stores only bytes.
                let room = unsafe { Byte::as_uninit(&mut buf) };
                #[cfg(test)]
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.read_exact_into(addr, room, ReadDst::Fresh)?;
                if buf == HDF5_SIGNATURE {
                    return Ok(Some(addr));
                }
            }
            // 0, then 512, 1024, 2048, ... while the probe is inside the file.
            addr = if addr == 0 { 512 } else { addr * 2 };
            if addr >= file_len {
                return Ok(None);
            }
        }
    }

    /// Release the OS-level lock so concurrent SWMR readers (and other
    /// openers) can attach. No-op if the policy is
    /// [`FileLocking::Disabled`] or no lock is held.
    ///
    /// We don't try to *downgrade* the exclusive lock to shared here:
    /// Windows' `LockFileEx` is a mandatory range lock, and an
    /// `unlock` followed by `try_lock_shared` on the same handle leaves
    /// the file in a state where subsequent `WriteFile` calls through
    /// that handle can fail with `ERROR_LOCK_VIOLATION`. Instead we
    /// release the lock entirely — matching the HDF5 C library, which
    /// also doesn't enforce reader/writer separation purely through
    /// OS locks during SWMR streaming.
    ///
    /// A read-only handle is refused: nothing needs to attach behind a
    /// reader, the release being the SWMR writer's downgrade.
    #[cfg_attr(
        feature = "mmap",
        doc = "Its shared lock is also the map's and every live share of the map's \
               ([`LockedMap`]), and releasing it here would release it under them too."
    )]
    pub fn release_lock(&mut self) -> std::io::Result<()> {
        if !self.writable {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "a read-only handle keeps its shared lock: its map, and every view of it, \
                 were taken under it",
            ));
        }
        if !self.lock_held || matches!(self.lock_policy, FileLocking::Disabled) {
            return Ok(());
        }
        // A reader attaches the moment the lock is gone, so the accumulator
        // must not still be holding bytes it would then miss.
        self.flush()?;
        locking::release(&self.file)?;
        self.lock_held = false;
        Ok(())
    }

    /// Leave the file to whoever opens it next. The bytes still buffered that
    /// it does not take are given up: a later flush would write them into a
    /// file that is another's by then.
    pub(crate) fn abandon(&mut self) {
        if let Ok(_admitted) = self.failure.admit() {
            self.pending.with(|w| w.accum.give_up(&self.file));
        }
        let _ = self.release_lock();
    }

    /// Write `data` at the given byte offset.
    ///
    /// Uses a positioned write (`pwrite`) that neither moves nor depends on the
    /// file's seek cursor, so distinct, non-overlapping offsets are safe to
    /// write concurrently. Takes `&self` for exactly that reason.
    pub fn write_at(&self, offset: u64, data: &[u8]) -> std::io::Result<()> {
        self.write(offset, data, Goes::Later)
    }

    /// [`write_at`](Self::write_at) whose answer is the file's: it has the
    /// bytes, unless every write is held back from it.
    pub(crate) fn write_through(&self, offset: u64, data: &[u8]) -> std::io::Result<()> {
        self.write(offset, data, Goes::Now)
    }

    /// Have every write from here on find those before it in the file, or be
    /// refused with them: for a block to be given back that one of them has
    /// the file name no more. Writes held back keep the order they have.
    pub(crate) fn fence(&self) {
        if !self.pending.is_empty() {
            (self.pending).with(|w| w.accum.fenced = !w.accum.buf.is_empty());
        }
    }

    /// Write `data` over bytes that nothing is to name any more once all other
    /// writes are in the file: after those before it, and where writes are
    /// held back, after those still to come.
    pub(crate) fn write_last(&self, offset: u64, data: &[u8]) -> std::io::Result<()> {
        self.fence();
        self.write(offset, data, Goes::Last)
    }

    /// Write `data` over what the file has at `offset`, or refused, leave it as
    /// it was; what is held back to go there stays held.
    pub(crate) fn write_under_held(&self, offset: u64, data: &[u8]) -> std::io::Result<()> {
        let had = self.read_under_held(offset, data.len())?;
        let at = self.abs(offset)?;
        let _admitted = self.failure.admit()?;
        let end = at + data.len() as u64;
        (self.pending).with(|w| w.accum.make_way_for_write(&self.file, at, end))?;
        self.put(at, data).inspect_err(|_| {
            // Refused where that was at once, so is this one.
            let _ = self.put(at, &had);
        })
    }

    /// Up to `max_len` bytes at `offset` as the file has them, whatever is held
    /// back to go over them.
    pub(crate) fn read_under_held(&self, offset: u64, max_len: usize) -> std::io::Result<Vec<u8>> {
        let at = self.abs(offset)?;
        {
            let _admitted = self.failure.admit()?;
            let end = at.saturating_add(max_len as u64);
            (self.pending).with(|w| w.accum.make_way(&self.file, at, end))?;
        }
        let zeros = self.alloc.zero_fills();
        read_new(max_len, |buf| {
            (self.source).read_into(&self.file, at, buf, ReadDst::Fresh, zeros)
        })
    }

    /// Read `len` bytes at `offset` as the file has them, once what waits to
    /// be written there is written. Where a write is held back they cannot
    /// be told, which is an error.
    pub(crate) fn read_on_file(&self, offset: u64, len: u64) -> std::io::Result<Vec<u8>> {
        if !self.pending.is_empty() {
            let _admitted = self.failure.admit()?;
            let at = self.abs(offset)?;
            let end = at.saturating_add(len);
            self.pending.with(|w| {
                if w.held.keeps(at, end) {
                    return Err(std::io::ErrorKind::WouldBlock.into());
                }
                w.accum.make_way(&self.file, at, end)
            })?;
        }
        self.read_at(offset, len)
    }

    /// The first `len` bytes the file has by now. No other handle may read
    /// them on Windows, where the lock forbids it.
    #[cfg(test)]
    pub(crate) fn in_file(&self, len: usize) -> Vec<u8> {
        read_new(len, |buf| pread_upto(&self.file, 0, buf)).unwrap()
    }

    /// Write `data` at `offset`.
    fn write(&self, offset: u64, data: &[u8], goes: Goes) -> std::io::Result<()> {
        #[cfg(test)]
        {
            self.writes.fetch_add(1, Ordering::Relaxed);
            self.written.fetch_add(data.len() as u64, Ordering::Relaxed);
        }
        if !self.writable {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "file opened read-only",
            ));
        }
        let _admitted = self.failure.admit()?;
        let at = self.abs(offset)?;
        let end = at.checked_add(data.len() as u64).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "write of {} bytes at {offset} overflows the address space",
                    data.len()
                ),
            )
        })?;
        let put = |held: &mut Held| match goes {
            Goes::Last => held.put_last(at, data),
            Goes::Later | Goes::Now => held.put(at, data),
        };
        if goes != Goes::Now && self.stages(data.len()) {
            return self.pending.with(|w| {
                if w.held.holding {
                    return put(&mut w.held);
                }
                w.held.cut(at, end)?;
                w.accum.stage(&self.file, at, end, data)
            });
        }
        // Buffered bytes under this write are older than it, so they have
        // to reach the file first or the flush would undo it. The write
        // itself then goes out with no lock held, which is what keeps
        // concurrent positioned writes at distinct offsets overlapping.
        if !self.pending.is_empty() {
            let held = self.pending.with(|w| {
                if w.held.holding {
                    return put(&mut w.held).map(|()| true);
                }
                w.held.cut(at, end)?;
                (w.accum.make_way_for_write(&self.file, at, end)).map(|()| false)
            })?;
            if held {
                return Ok(());
            }
        }
        self.put(at, data)
    }

    /// Whether a write of `len` bytes waits in the accumulator.
    pub(crate) fn stages(&self, len: usize) -> bool {
        #[cfg(all(test, unix, feature = "deflate"))]
        if full_disk::direct() {
            return false;
        }
        self.accumulate && stageable(len)
    }

    /// Hold every write from here on back from the file, until
    /// [`release_held`](Self::release_held). `fresh` is the space nothing in
    /// the file leads to, as starts and ends in order and apart.
    pub(crate) fn hold(&self, fresh: impl Iterator<Item = (u64, u64)>) {
        let at = |a: u64| a.saturating_add(self.base);
        let fresh = fresh.map(|(start, end)| (at(start), at(end))).collect();
        self.pending.with(|w| w.held.start(fresh));
    }

    /// Hold back this write, whatever becomes of others, until the next
    /// [`write_held`](Self::write_held) or [`drop_held_for`](Self::drop_held_for)
    /// its `dataset`.
    pub(crate) fn hold_write(
        &self,
        dataset: usize,
        offset: u64,
        data: &[u8],
    ) -> std::io::Result<()> {
        let _admitted = self.failure.admit()?;
        let at = self.abs(offset)?;
        self.pending.with(|w| w.held.put_for(dataset, at, data))
    }

    /// Give up the write held back for `dataset` at `offset`, if there is one.
    pub(crate) fn take_held_for(&self, dataset: usize, offset: u64) -> bool {
        let at = offset.saturating_add(self.base);
        self.pending.with(|w| w.held.take_for(dataset, at))
    }

    /// Give up the writes held back for `dataset`.
    pub(crate) fn drop_held_for(&self, dataset: usize) {
        self.pending.with(|w| w.held.drop_for(dataset));
    }

    /// Let writes reach the file again. What is held stays held, for
    /// [`write_held`](Self::write_held).
    pub(crate) fn release_held(&self) {
        self.pending.with(|w| w.held.holding = false);
    }

    /// Give up every write held back, and hold no more.
    pub(crate) fn drop_held(&self) {
        self.pending.with(|w| w.held = Held::default());
    }

    /// Write out the accumulator, then `which` of what is held, in the order
    /// it was written. Refused, all of that stays held, and there alone: to be
    /// given up it is not to go out with a later run.
    pub(crate) fn write_held(&self, which: Which) -> std::io::Result<()> {
        let _admitted = self.failure.admit()?;
        self.pending.with(|Writes { accum, held }| {
            accum.flush(&self.file)?;
            let mut lasts = false;
            held.each(which, |at, data, last| {
                accum.fenced |= last && !std::mem::replace(&mut lasts, last);
                let end = at + data.len() as u64;
                if self.stages(data.len()) {
                    return accum.stage(&self.file, at, end, data);
                }
                accum.make_way_for_write(&self.file, at, end)?;
                self.put(at, data)
            })
            .and_then(|()| accum.flush(&self.file))
            .inspect_err(|_| accum.clear())?;
            held.written(which);
            Ok(())
        })
    }

    /// Write out everything the accumulator holds.
    ///
    /// The one finalizer: every `fsync`, the lock release SWMR opens its
    /// window with, and `Drop` come through here, so no exit leaves buffered
    /// bytes unwritten.
    pub fn flush(&self) -> std::io::Result<()> {
        // A view's pending writes are its writer's to write.
        if self.pending.is_empty() || !self.writable {
            return Ok(());
        }
        let _admitted = self.failure.admit()?;
        self.write_out_accum()
    }

    /// [`flush`](Self::flush) for a caller already admitted: a second shared
    /// hold of [`Failure`] can wait forever behind a recording queued between
    /// the two.
    fn write_out_accum(&self) -> std::io::Result<()> {
        self.pending.with(|w| w.accum.flush(&self.file))
    }

    /// [`flush`](Self::flush) ahead of a read. What the file refuses fails no
    /// read, which finds it in the accumulator: the next write, flush or
    /// close reports it.
    pub(crate) fn settle(&self) -> std::io::Result<()> {
        if self.pending.is_empty() || !self.writable {
            return Ok(());
        }
        let _admitted = self.failure.admit()?;
        self.pending.with(|Writes { accum, .. }| {
            let refused = accum.refused;
            if accum.flush(&self.file).is_err() {
                accum.refused = refused;
            }
        });
        Ok(())
    }

    /// The one read of the file and of what it still lacks: as
    /// [`ReadSource::read_into`], with every pending write over it.
    fn read_into(
        &self,
        at: u64,
        buf: &mut [MaybeUninit<u8>],
        dst: ReadDst,
    ) -> std::io::Result<usize> {
        let zeros = self.alloc.zero_fills();
        if self.pending.is_empty() {
            return self.source.read_into(&self.file, at, buf, dst, zeros);
        }
        // Held over the read: a flush between the two would leave neither
        // with the bytes.
        let writes = self.pending.writes.lock().unwrap();
        let read = self.source.read_into(&self.file, at, buf, dst, zeros)?;
        let read = writes.accum.lay_over(at, buf, read);
        Ok(writes.held.lay_over(at, buf, read))
    }

    /// Exactly `buf.len()` bytes at absolute offset `at`, straight into
    /// `buf`. Past the end of the file: zeros where this handle knows an end
    /// of allocation, and otherwise `UnexpectedEof`.
    fn read_exact_into(
        &self,
        at: u64,
        buf: &mut [MaybeUninit<u8>],
        dst: ReadDst,
    ) -> std::io::Result<()> {
        if self.read_into(at, buf, dst)? < buf.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "failed to fill whole buffer",
            ));
        }
        Ok(())
    }

    /// Exactly `len` bytes at absolute offset `at`, in a fresh `Vec`, as
    /// [`read_exact_into`](Self::read_exact_into) reads them.
    fn read_vec(&self, at: u64, len: usize) -> std::io::Result<Vec<u8>> {
        read_new(len, |buf| {
            self.read_exact_into(at, buf, ReadDst::Fresh)?;
            Ok(len)
        })
    }

    /// Up to `max_len` bytes at absolute offset `at`, stopping where the file
    /// does, unless what lies past it reads as zeros.
    fn read_vec_upto(&self, at: u64, max_len: usize) -> std::io::Result<Vec<u8>> {
        read_new(max_len, |buf| self.read_into(at, buf, ReadDst::Fresh))
    }

    /// The file's length, counting every pending write in.
    fn len(&self) -> std::io::Result<u64> {
        let len = self.source.len(&self.file)?;
        if self.pending.is_empty() {
            return Ok(len);
        }
        let writes = self.pending.writes.lock().unwrap();
        let pending = writes.accum.end().max(writes.held.end());
        Ok(self.source.len(&self.file)?.max(pending))
    }

    /// The failure record of this handle's writer.
    pub(crate) fn failure(&self) -> &Arc<Failure> {
        &self.failure
    }

    /// Read exactly `len` bytes starting at the given byte offset.
    pub fn read_at(&self, offset: u64, len: u64) -> std::io::Result<Vec<u8>> {
        let buf_len = buffer_len(len)?;
        self.settle()?;
        let start = self.abs(offset)?;
        match self.alloc {
            Allocation::Reads(eoa) => within_eoa(start, len, eoa)?,
            Allocation::Loads(_) => {}
            Allocation::Unbound => {
                let file_len = self.len()?;
                if start.checked_add(len).is_none_or(|e| e > file_len) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        format!("read past end: offset={offset} len={len} file_size={file_len}"),
                    ));
                }
            }
        }
        #[cfg(test)]
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.read_vec(start, buf_len)
    }

    /// Read exactly `buf.len()` bytes at `offset` directly into `buf`.
    ///
    /// Like [`read_at`](Self::read_at) but writes into a caller-owned buffer,
    /// so a coalesced block read can land straight in the output without an
    /// intermediate `Vec` allocation per block.
    ///
    /// Unlike `read_at`, this does not `fstat` the file first: `read_at`'s
    /// up-front length check exists to bound an allocation sized from a
    /// possibly-corrupt on-disk length field, but here the buffer is owned by
    /// the caller and already sized from the validated selection, so there is
    /// no allocation to bound. A read past EOF still fails — the positioned
    /// read returns `UnexpectedEof` when it cannot fill `buf` — but without
    /// paying a per-call `fstat` on the hot coalesced-read path.
    ///
    /// `dst` is the caller's word on where `buf` came from ([`ReadDst`]):
    /// a reused buffer lets a mapped handle serve the read from its map at
    /// any size. The fact is a required argument, not a defaulted wrapper,
    /// so no call site can leave it unstated.
    ///
    /// `buf` may be room nothing has stored to yet; on `Ok` every byte of it
    /// is stored to.
    pub(crate) fn read_exact_at_into<B: Byte>(
        &self,
        offset: u64,
        buf: &mut [B],
        dst: ReadDst,
    ) -> std::io::Result<()> {
        // SAFETY: a read stores only bytes.
        let buf = unsafe { B::as_uninit(buf) };
        self.settle()?;
        let at = self.abs(offset)?;
        if let Some(eoa) = self.alloc.reads() {
            within_eoa(at, buf.len() as u64, eoa)?;
        }
        #[cfg(test)]
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.read_exact_into(at, buf, dst)
    }

    /// The `len` bytes at `offset` in place, where this handle would serve
    /// [`read_exact_at_into`](Self::read_exact_at_into) reads of
    /// `piece`-byte parts of them into `dst` out of its map, and the map
    /// holds them all. A caller that copies runs out of a stretch takes them
    /// from here with no read at all. `None` where those reads go to the
    /// descriptor, or would fail; reading the runs says why.
    pub(crate) fn lend_at(
        &self,
        offset: u64,
        len: u64,
        piece: usize,
        dst: ReadDst,
    ) -> Option<&[u8]> {
        let at = self.abs(offset).ok()?;
        if let Some(eoa) = self.alloc.reads() {
            within_eoa(at, len, eoa).ok()?;
        }
        let lent = self.source.lend(at, len, piece, dst);
        #[cfg(test)]
        if lent.is_some() {
            self.reads.fetch_add(1, Ordering::Relaxed);
        }
        lent
    }

    /// Read up to `max_len` bytes starting at the given byte offset, as
    /// many as the end of allocation, or of the file, leaves where it binds
    /// reads. One that starts at or past the end of allocation fails as
    /// [`read_at`] does.
    ///
    /// [`read_at`]: Self::read_at
    pub fn read_at_most(&self, offset: u64, max_len: u64) -> std::io::Result<Vec<u8>> {
        self.settle()?;
        let start = self.abs(offset)?;
        let end = match self.alloc {
            Allocation::Reads(eoa) => {
                if start >= eoa {
                    within_eoa(start, max_len, eoa)?;
                }
                Some(eoa)
            }
            Allocation::Loads(_) => None,
            Allocation::Unbound => Some(self.len()?),
        };
        let len = end.map_or(max_len, |end| max_len.min(end.saturating_sub(start)));
        #[cfg(test)]
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.read_vec_upto(start, buffer_len(len)?)
    }

    /// Load the metadata object at `offset` as libhdf5 loads one it cannot
    /// size before reading it (`H5C__load_entry`, H5Centry.c:1132-1180):
    /// up to `initial` bytes, then as many as `final_len` reads from those
    /// say it spans. The image returned holds at least that many.
    ///
    /// Held to the end of allocation (`H5C__verify_len_eoa`,
    /// H5Centry.c:949-988), under SWMR read as well: the first read is cut
    /// short there and refused when nothing is left of it, and an object
    /// that runs past it is refused.
    pub(crate) fn load_speculative(
        &self,
        offset: u64,
        initial: usize,
        final_len: impl FnOnce(&[u8]) -> usize,
    ) -> std::io::Result<Vec<u8>> {
        self.settle()?;
        let start = self.abs(offset)?;
        let eoa = self.alloc.loads();
        let end = match eoa {
            Some(eoa) if start >= eoa => {
                let what = if start > eoa {
                    "address of object past end of allocation"
                } else {
                    "len not positive after adjustment for EOA"
                };
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("{what}, addr = {start}, eoa = {eoa}"),
                ));
            }
            Some(eoa) => eoa,
            None => self.len()?,
        };
        let len = (initial as u64).min(end.saturating_sub(start)) as usize;
        #[cfg(test)]
        self.reads.fetch_add(1, Ordering::Relaxed);
        let mut image = self.read_vec_upto(start, len)?;
        let actual = final_len(&image);
        if actual > image.len() {
            if let Some(eoa) = eoa {
                if start.checked_add(actual as u64).is_none_or(|e| e > eoa) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "actual len exceeds EOA, addr = {start}, len = {actual}, eoa = {eoa}"
                        ),
                    ));
                }
            }
            let rest = self.read_at(offset + image.len() as u64, (actual - image.len()) as u64)?;
            append(&mut image, &rest)?;
        }
        Ok(image)
    }

    /// Refuse a read of `len` bytes at address `offset` that runs past this
    /// handle's end of allocation, as every read through it is refused.
    #[cfg(feature = "mmap")]
    pub(crate) fn check_within_eoa(&self, offset: u64, len: u64) -> std::io::Result<()> {
        match self.alloc.reads() {
            Some(eoa) => within_eoa(self.abs(offset)?, len, eoa),
            None => Ok(()),
        }
    }

    /// From here on, refuse reads past `eoa` (absolute) and read zeros
    /// between the file's last byte and it.
    pub(crate) fn hold_reads(&mut self, eoa: u64) {
        self.alloc = Allocation::Reads(eoa);
    }

    /// From here on, refuse speculative loads past `eoa` (absolute), as a
    /// SWMR reader does, and no other read; a read past the file's last
    /// byte gets zeros.
    pub(crate) fn hold_loads(&mut self, eoa: u64) {
        self.alloc = Allocation::Loads(eoa);
    }

    /// The relative address `H5F_get_eoa` reports: the end of allocation
    /// held, or the file's last byte while none is.
    pub(crate) fn end_of_allocation(&self) -> std::io::Result<u64> {
        let eoa = match self.alloc.loads() {
            Some(eoa) => eoa,
            None => {
                self.settle()?;
                self.len()?
            }
        };
        Ok(eoa.wrapping_sub(self.base))
    }

    /// Hand [`end_of_allocation`](Self::end_of_allocation) over to a
    /// writer's allocator, which owns it from here on, and hold no read to
    /// it any longer: libhdf5 allocates from the end of allocation the
    /// superblock records (`H5F__super_read`, H5Fsuper.c:635;
    /// `H5FD__extend`, H5FDspace.c:86-115), not from the file's last byte.
    pub(crate) fn hand_over_end_of_allocation(&mut self) -> std::io::Result<u64> {
        let eoa = self.end_of_allocation()?;
        self.alloc = Allocation::Unbound;
        Ok(eoa)
    }

    /// The end of allocation a superblock found at this handle's base
    /// records: its `end_of_file_address` moved by however far the
    /// superblock now sits from the `base_address` it records
    /// (`H5F__super_read`, H5Fsuper.c:475-478, in its unsigned arithmetic).
    pub(crate) fn stored_eoa(&self, end_of_file_address: u64, base_address: u64) -> u64 {
        end_of_file_address
            .wrapping_sub(base_address)
            .wrapping_add(self.base)
    }

    /// Refuse a file that ends before `eoa` (absolute), the end of
    /// allocation its superblock records, in `H5F__super_read`'s words
    /// (H5Fsuper.c:568-577).
    pub(crate) fn check_not_truncated(&self, eoa: u64) -> std::io::Result<()> {
        self.settle()?;
        let len = self.len()?;
        if len < eoa {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!(
                    "truncated file: eof = {}, sblock->base_addr = {}, stored_eof = {eoa}",
                    len.saturating_sub(self.base),
                    self.base
                ),
            ));
        }
        Ok(())
    }

    /// Retake this handle's read source against the file as it is now.
    ///
    /// A mapped handle serves the file as it was when the map was taken, so a
    /// SWMR writer's appends are past its end — and read as such — until the
    /// map is retaken. Every refresh comes through here before it decodes
    /// anything, so the bytes a refreshed reader decodes are as new as the
    /// metadata it decodes them with.
    ///
    /// Only a handle that already has a map takes a new one: `Mapped` implies
    /// read-only (see [`ReadSource`]), so this cannot hand a map to a writable
    /// handle, and a handle that never mapped has nothing that can go stale.
    /// A remap that fails leaves the handle on `Pread`, which no caller can
    /// tell from a mapped one.
    pub fn refresh_read_source(&mut self) {
        #[cfg(feature = "mmap")]
        if matches!(self.source, ReadSource::Mapped(_)) {
            // Drop the old mapping before taking the new one so the address
            // space of a large file is not held twice.
            self.source = ReadSource::Pread;
            self.source = ReadSource::for_read_only(&self.file, self.lock_held);
        }
    }

    /// A share of the map this handle reads through, or `None` when it reads
    /// through `pread`.
    ///
    /// The one way the map leaves this type. A caller that holds the clone
    /// holds the pages: [`refresh_read_source`](Self::refresh_read_source)
    /// dropping this handle's share, or the handle itself going away, unmaps
    /// nothing while a share is outstanding, so a view built on it stays
    /// readable and keeps showing the file as it was when the map was taken.
    ///
    /// The bytes are the file's own, so a caller must not assume they stop
    /// changing: another process writing the file in place through a shared
    /// mapping is seen through this one too, and a truncation past the map's
    /// end takes `SIGBUS` on the pages that went away. The share carries the
    /// shared lock the map was taken under ([`LockedMap`]), which keeps out
    /// every writer that honours locks for as long as the share is alive;
    /// one that waives them is outside what any guard in this process can
    /// see.
    #[cfg(feature = "mmap")]
    pub fn map_snapshot(&self) -> Option<Arc<LockedMap>> {
        match &self.source {
            ReadSource::Mapped(map) => Some(Arc::clone(map)),
            ReadSource::Pread => None,
        }
    }

    /// Whether this handle reads through a map. Only the tests that pin the
    /// map's boundary behaviour ask; every other caller is meant not to be
    /// able to tell.
    #[cfg(test)]
    fn is_mapped(&self) -> bool {
        // Written against `Pread` rather than `Mapped` so it reads the same
        // in a build that has no `Mapped` variant to name.
        !matches!(self.source, ReadSource::Pread)
    }

    /// Translate an HDF5 address into a file offset. Fails rather than wraps
    /// when a corrupt address plus the userblock would overflow.
    fn abs(&self, offset: u64) -> std::io::Result<u64> {
        offset.checked_add(self.base).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "address {offset} overflows past the userblock at {}",
                    self.base
                ),
            )
        })
    }

    /// Flush file data (not necessarily metadata) to disk.
    pub fn sync_data(&self) -> std::io::Result<()> {
        self.sync(Reach::Data, File::sync_data)
    }

    /// Flush both file data and metadata to disk.
    pub fn sync_all(&self) -> std::io::Result<()> {
        self.sync(Reach::All, File::sync_all)
    }

    /// Why no `fsync` can succeed any more.
    pub(crate) fn unsynced(&self) -> Option<std::io::Error> {
        self.unsynced.get().map(io_error_again)
    }

    fn sync(&self, reach: Reach, sync: fn(&File) -> std::io::Result<()>) -> std::io::Result<()> {
        self.sound()?;
        self.flush()?;
        #[cfg(test)]
        SYNCS.with(|n| n.set(n.get() + 1));
        fence(Ordering::SeqCst);
        let begun = self.begun.load(Ordering::Relaxed);
        // After the flush, which may take this lock inside that of `pending`.
        let mut order = self.lock_order();
        let done = match reach {
            Reach::Data => order.data,
            Reach::All => order.all,
        };
        if done > begun {
            // That one began with all in the file this one is to sync.
            return self.sound();
        }
        self.sync_whole(&mut order, reach, sync)
    }

    /// Make the file `eof` long at least, and have the disk keep it so,
    /// without the wait for all the file has yet to write.
    ///
    /// A byte goes after the last one, over none by that, and what comes later
    /// goes over it. Synced, it takes the length along. Where the file refuses
    /// it, for want of a block or of such a write, it is synced as a whole, now
    /// and from then on.
    pub(crate) fn sync_len(&self, eof: u64) -> std::io::Result<()> {
        self.extend_to(eof)?;
        if !self.syncs_whole.load(Ordering::Relaxed) {
            // None but this byte makes the file longer now: an error after it
            // did is the sync's.
            let (_admitted, _order, _held);
            if self.ordered {
                _admitted = self.failure.admit()?;
                _order = self.lock_order();
            } else {
                _held = self.failure.hold_writes()?;
            }
            let len = self.file.metadata()?.len();
            let for_good = match self.opened_again() {
                Ok(file) => {
                    let kept = self.fsync(|| match append_synced(file) {
                        Err(e) if file.metadata()?.len() > len => Err(e),
                        appended => Ok(appended.is_ok()),
                    })?;
                    if kept {
                        return Ok(());
                    }
                    true
                }
                // There is no `/proc`. A descriptor may be free next time.
                Err(e) => e.kind() == std::io::ErrorKind::NotFound,
            };
            self.syncs_whole.store(for_good, Ordering::Relaxed);
        }
        self.sync_data()
    }

    fn opened_again(&self) -> std::io::Result<&File> {
        if let Some(file) = self.lengthens.get() {
            return Ok(file);
        }
        #[cfg(all(test, unix, feature = "deflate"))]
        full_disk::admit_opening()?;
        let file = open_again(&self.file)?;
        Ok(self.lengthens.get_or_init(|| file))
    }

    /// A sync failed with `e`.
    fn lost(&self, e: std::io::Error) -> std::io::Error {
        let again = io_error_again(&e);
        let _ = self.unsynced.set(e);
        again
    }

    /// Return the current file size, in the same address space as every offset
    /// this handle takes: the userblock is not part of it, so the result is
    /// directly comparable against an HDF5 address (which is what
    /// `H5FD_get_eof` returns for the same reason).
    ///
    /// A handle with an end of allocation past the file's last byte reads
    /// the bytes between as zeros, so for it the file runs that far.
    pub fn file_size(&self) -> std::io::Result<u64> {
        self.settle()?;
        let len = self.len()?.max(self.alloc.loads().unwrap_or(0));
        Ok(len.saturating_sub(self.base))
    }

    /// Set the file's length to `eof` in this handle's address space —
    /// `H5FD_truncate`, which every close calls so the file on disk ends where
    /// the superblock says the address space does.
    ///
    /// A file shorter than its recorded end of file is one libhdf5 refuses as
    /// truncated (`H5F__super_read`, H5Fsuper.c:573); a longer one has bytes
    /// no structure in it accounts for, which is what `h5stat -S` reports as
    /// unaccounted space. Both are closed here rather than by a rule that
    /// every allocation must be written, which nothing can enforce.
    pub fn set_eof(&self, eof: u64) -> std::io::Result<()> {
        // Buffered bytes first: they can be what makes the file the length it
        // should already be, and a truncation that ran before them would cut
        // off bytes this handle then wrote back past the new end.
        let _admitted = self.failure.admit()?;
        self.write_out_accum()?;
        let want = eof + self.base;
        if self.file.metadata()?.len() != want {
            self.resize(want)?;
        }
        Ok(())
    }

    /// Make the file reach `eof` if it ends before it.
    pub(crate) fn extend_to(&self, eof: u64) -> std::io::Result<()> {
        let want = self.abs(eof)?;
        let short = || Ok::<_, std::io::Error>(self.file.metadata()?.len() < want);
        if !short()? {
            return self.failure.admit().map(drop);
        }
        // Asked again: a write that has made it longer since would be cut off.
        let _held = self.failure.hold_writes()?;
        if short()? {
            self.resize(want)?;
        }
        Ok(())
    }

    /// Drop what waits to be written of the `len` bytes at `offset`, a block
    /// that goes back to the allocator: a run the file refuses for them would
    /// hold up the writes before them.
    pub(crate) fn forget(&self, offset: u64, len: u64) {
        if self.pending.is_empty() {
            return;
        }
        if let Ok(at) = self.abs(offset) {
            let end = at.saturating_add(len);
            self.pending.with(|w| {
                w.accum.forget(at, end);
                // Refused memory, it keeps bytes no write leads to.
                let _ = w.held.cut(at, end);
            });
        }
    }

    /// End the file at `end`, giving up what waits to be written past it and
    /// what the file refuses before it.
    pub(crate) fn end_at(&self, end: u64) -> std::io::Result<()> {
        self.forget(end, u64::MAX);
        {
            let _admitted = self.failure.admit()?;
            self.pending.with(|w| w.accum.give_up(&self.file));
        }
        self.set_eof(end)
    }

    /// End the file at `end` if it goes on past it. `end` is asked for with
    /// no write under way and none starting, so where each write is to space
    /// allocated before, the end of allocation is past every byte written.
    pub(crate) fn cut_past(&self, end: impl FnOnce() -> u64) -> std::io::Result<u64> {
        let _held = self.failure.hold_writes()?;
        let end = end();
        let want = self.abs(end)?;
        if self.file.metadata()?.len() > want {
            self.resize(want)?;
        }
        Ok(end)
    }
}

impl Drop for FileHandle {
    fn drop(&mut self) {
        // Backstop. Every ordinary exit — close, `sync_data`/`sync_all`,
        // `set_eof`, `release_lock` — has already been through `flush` and
        // returned its error to a caller who could act on it.
        // Reaching here with bytes still buffered means the handle was
        // abandoned without one of those, so report rather than swallow, the
        // way `Hdf5Writer::drop` reports a failed finalize. A run refused
        // before is tried once more, its error already told. A failed
        // writer's handle has nothing it may write.
        if self.failure.get().is_some() {
            return;
        }
        let told = self.pending.writes.lock().unwrap().accum.refused;
        match self.flush() {
            Err(e) if !told => eprintln!(
                "rust-hdf5: failed to flush buffered file writes on drop: {e}. \
                 The file may be incomplete or corrupt; call H5File::close() \
                 to handle this error explicitly."
            ),
            _ => {}
        }
    }
}

/// Write all of `data` to `file` starting at `offset` using a positioned
/// write.
///
/// A positioned write neither consults nor moves the file's seek cursor, so
/// concurrent calls at distinct, non-overlapping offsets against a shared
/// `&File` do not race — the property the `threadsafe` fine-grained writer
/// relies on to write chunk data without holding a global lock (see
/// `docs/threadsafe-fine-grained-locking.md`).
fn pwrite_all(file: &File, offset: u64, data: &[u8]) -> std::io::Result<()> {
    #[cfg(all(test, unix, feature = "deflate"))]
    {
        let fits = full_disk::admit(file, offset, data)?;
        if fits < data.len() {
            put_all(file, offset, &data[..fits])?;
            return Err(full_disk::full());
        }
    }
    put_all(file, offset, data)
}

/// The same file, with a report of its own on what the disk refuses.
#[cfg(target_os = "linux")]
fn open_again(file: &File) -> std::io::Result<File> {
    use std::os::fd::AsRawFd;
    let path = format!("/proc/thread-self/fd/{}", file.as_raw_fd());
    File::options().write(true).open(path)
}

/// No byte is synced alone here.
#[cfg(not(target_os = "linux"))]
fn open_again(file: &File) -> std::io::Result<File> {
    file.try_clone()
}

/// Write a byte after the last one of `file`, and sync no more than that.
fn append_synced(file: &File) -> std::io::Result<()> {
    #[cfg(all(test, unix, feature = "deflate"))]
    full_disk::append_synced(file)?;
    append_synced_raw(file)?;
    #[cfg(test)]
    if journal::recording() {
        let len = file.metadata()?.len();
        journal::record(|| journal::Op::Len(len));
    }
    Ok(())
}

/// By number: a C library may be older than the call.
#[cfg(target_os = "linux")]
fn append_synced_raw(file: &File) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    let byte = std::io::IoSlice::new(&[0]);
    let (nowhere, flags) = (0 as libc::c_long, libc::RWF_APPEND | libc::RWF_DSYNC);
    // SAFETY: an `IoSlice` is laid out as an `iovec`, and one is passed.
    let wrote = unsafe {
        libc::syscall(
            libc::SYS_pwritev2,
            file.as_raw_fd(),
            &byte,
            1,
            nowhere,
            nowhere,
            flags,
        )
    };
    match wrote {
        1 => Ok(()),
        0 => Err(std::io::ErrorKind::WriteZero.into()),
        _ => Err(std::io::Error::last_os_error()),
    }
}

#[cfg(not(target_os = "linux"))]
fn append_synced_raw(_: &File) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

/// Every write and length change this thread made, for the replay that stands
/// in for a kill after each of them.
#[cfg(test)]
pub(crate) mod journal {
    use std::cell::RefCell;

    pub(crate) enum Op {
        Write(u64, Vec<u8>),
        Len(u64),
        /// A commit the caller made: its number.
        Commit(usize),
        Sync,
    }

    thread_local!(static OPS: RefCell<Option<Vec<Op>>> = const { RefCell::new(None) });

    pub(crate) fn start() {
        OPS.with(|ops| *ops.borrow_mut() = Some(Vec::new()));
    }

    pub(crate) fn recording() -> bool {
        OPS.with(|ops| ops.borrow().is_some())
    }

    pub(crate) fn take() -> Vec<Op> {
        OPS.with(|ops| ops.borrow_mut().take()).unwrap_or_default()
    }

    pub(crate) fn record(op: impl FnOnce() -> Op) {
        OPS.with(|ops| {
            if let Some(ops) = ops.borrow_mut().as_mut() {
                ops.push(op());
            }
        });
    }
}

/// The syncs, and the writes made with this locked, in absolute offsets: none
/// of these before [`FileHandle::order_writes`].
#[derive(Default)]
struct Order {
    /// The end of the bytes written when the last sync ran.
    synced: u64,
    /// The end of the bytes written now.
    high: u64,
    unsynced: bool,
    /// Which sync, by [`FileHandle::begun`], was the last to succeed.
    data: u64,
    /// The last to succeed of those that reach [`All`](Reach::All).
    all: u64,
}

/// What a sync of the whole file puts on disk.
#[derive(Clone, Copy, PartialEq)]
enum Reach {
    Data,
    /// The file's own metadata too.
    All,
}

/// The one way this handle changes a file's length.
fn set_len(file: &File, len: u64) -> std::io::Result<()> {
    #[cfg(all(test, unix, feature = "deflate"))]
    full_disk::cut(file, len)?;
    file.set_len(len)?;
    #[cfg(test)]
    journal::record(|| journal::Op::Len(len));
    Ok(())
}

fn put_all(file: &File, offset: u64, data: &[u8]) -> std::io::Result<()> {
    put_raw(file, offset, data)?;
    #[cfg(test)]
    journal::record(|| journal::Op::Write(offset, data.to_vec()));
    Ok(())
}

#[cfg(unix)]
fn put_raw(file: &File, offset: u64, data: &[u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(data, offset)
}

#[cfg(windows)]
fn put_raw(file: &File, mut offset: u64, mut data: &[u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    // `seek_write` is positioned but may write fewer bytes than requested, so
    // loop until the whole buffer lands.
    while !data.is_empty() {
        match file.seek_write(data, offset) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "failed to write whole buffer",
                ));
            }
            Ok(n) => {
                data = &data[n..];
                offset += n as u64;
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn put_raw(file: &File, offset: u64, data: &[u8]) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    // No positioned-write API on this platform; fall back to seek+write on a
    // shared `&File`. This moves the shared cursor and is therefore NOT
    // concurrency-safe — on such a platform the writer must stay serialized.
    let mut f = file;
    f.seek(SeekFrom::Start(offset))?;
    f.write_all(data)
}

/// Positioned read of up to `buf.len()` bytes from `file` at `offset` into
/// `buf`, storing to the bytes it counts and no others; how many (may be
/// short). Does not move the seek cursor; safe to issue concurrently with
/// positioned writes at other offsets.
#[cfg(unix)]
fn pread(file: &File, offset: u64, buf: &mut [MaybeUninit<u8>]) -> std::io::Result<usize> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    use libc::{off64_t as Offset, pread64 as pread_raw};
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    use libc::{off_t as Offset, pread as pread_raw};
    use std::os::fd::AsRawFd;
    // The most one call takes, as std's `read_at` caps it.
    const MAX: usize = if cfg!(target_vendor = "apple") {
        i32::MAX as usize - 1
    } else {
        isize::MAX as usize
    };
    let offset = Offset::try_from(offset).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("read offset {offset} is past what the platform addresses"),
        )
    })?;
    let len = buf.len().min(MAX);
    // SAFETY: `buf` is valid for `len` bytes of stores, and `pread` stores
    // only bytes, as many as it returns.
    let n = unsafe { pread_raw(file.as_raw_fd(), buf.as_mut_ptr().cast(), len, offset) };
    if n < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(n as usize)
}

/// [`pread`] where std reads only into initialized bytes: `buf` is zeroed
/// first.
#[cfg(not(unix))]
fn pread(file: &File, offset: u64, buf: &mut [MaybeUninit<u8>]) -> std::io::Result<usize> {
    let buf = <MaybeUninit<u8> as Byte>::init(buf);
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        file.seek_read(buf, offset)
    }
    #[cfg(not(windows))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file;
        f.seek(SeekFrom::Start(offset))?;
        f.read(buf)
    }
}

/// Positioned read of as much of `buf` as the file holds at `offset`; how
/// many bytes it stored, from the front, leaving the rest as they were.
///
/// The accumulator reads a run's gaps back through this before flushing, and a
/// run may reach past the end of the file — where a plain `pread_exact` would
/// fail on bytes that a `pwrite` is about to create as a zero-filled hole.
pub(crate) fn pread_upto(
    file: &File,
    offset: u64,
    buf: &mut [MaybeUninit<u8>],
) -> std::io::Result<usize> {
    #[cfg(all(test, unix, feature = "deflate"))]
    full_disk::admit_read()?;
    let mut total = 0;
    while total < buf.len() {
        match pread(file, offset + total as u64, &mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp(label: &str) -> std::path::PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rust_hdf5_accum_{}_{}_{}",
            label,
            std::process::id(),
            n
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("f.bin")
    }

    /// Hand one piece straight to the accumulator, the way `write_at` does
    /// for a write below the pass-through size.
    fn stage(accum: &mut Accum, file: &File, at: u64, data: &[u8]) {
        accum.stage(file, at, at + data.len() as u64, data).unwrap();
    }

    fn scratch() -> (std::path::PathBuf, File) {
        let path = tmp("accum_unit");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        (path, file)
    }

    /// The owner path: consecutive pieces land in one run, so one `pwrite`
    /// carries what used to be three.
    #[test]
    fn adjoining_writes_join_one_run() {
        let (_p, file) = scratch();
        let mut accum = Accum::new();
        stage(&mut accum, &file, 100, &[1u8; 10]);
        stage(&mut accum, &file, 110, &[2u8; 10]);
        stage(&mut accum, &file, 120, &[3u8; 10]);
        assert_eq!(accum.start, 100);
        assert_eq!(accum.buf.len(), 30);
        assert!(accum.gaps.is_empty());
        assert_eq!(file.metadata().unwrap().len(), 0, "nothing written yet");
        accum.flush(&file).unwrap();
        assert_eq!(file.metadata().unwrap().len(), 130);
    }

    /// What waits when a block is given back is in the file before what is
    /// written next, whether that waits as well or not.
    #[test]
    fn a_fence_has_the_run_in_the_file_before_the_next_write() {
        for next in [10, ACCUM_MAX * 2] {
            let path = tmp("fence");
            let handle = FileHandle::create(&path).unwrap();
            handle.write_at(0, &[1; 10]).unwrap();
            handle.fence();
            handle.write_at(10, &vec![2; next]).unwrap();
            assert_eq!(handle.in_file(10), [1; 10]);
        }
    }

    /// A short hop past the run is bridged rather than breaking it, and the
    /// bridged bytes are recorded as a gap, not as a value.
    #[test]
    fn a_short_hop_is_bridged_and_recorded() {
        let (_p, file) = scratch();
        let mut accum = Accum::new();
        stage(&mut accum, &file, 100, &[1u8; 10]);
        stage(&mut accum, &file, 116, &[2u8; 10]);
        assert_eq!(accum.start, 100);
        let bridged = Gap {
            at: 10..16,
            written: false,
        };
        assert_eq!(accum.gaps, [bridged]);
        // Beyond the bridge width the run breaks instead.
        stage(&mut accum, &file, 116 + 10 + ACCUM_MAX_GAP, &[3u8; 10]);
        assert_eq!(accum.start, 116 + 10 + ACCUM_MAX_GAP);
        assert!(accum.gaps.is_empty());
    }

    /// What a refused run holds of blocks given back is not asked of the file
    /// again, in whatever order they are, nor are the holes between them.
    #[cfg(all(unix, feature = "deflate"))]
    #[test]
    fn a_refused_run_forgets_blocks_in_any_order() {
        use crate::io::full_disk::{leave, punch, unlimited};
        let blocks = [(4400u64, 300usize), (8000, 300), (4800, 3100)];
        #[rustfmt::skip]
        let orders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        for order in orders {
            let (path, file) = scratch();
            file.set_len(9000).unwrap();
            leave(0);
            punch(4096..8512);
            let mut accum = Accum::new();
            stage(&mut accum, &file, 4000, &[1; 90]);
            for (at, len) in blocks {
                stage(&mut accum, &file, at, &vec![2; len]);
            }
            stage(&mut accum, &file, 8600, &[3; 90]);
            accum.flush(&file).unwrap_err();
            for (at, len) in order.map(|i: usize| blocks[i]) {
                accum.forget(at, at + len as u64);
            }
            let flushed = accum.flush(&file);
            unlimited();
            flushed.unwrap_or_else(|e| panic!("{order:?}: {e}"));
            let kept = std::fs::read(&path).unwrap();
            assert_eq!(kept[4000..4090], [1; 90], "{order:?}");
            assert_eq!(kept[8600..8690], [3; 90], "{order:?}");
        }
    }

    /// On a full disk a run goes out just when each block its live bytes lie in
    /// is there, whenever blocks in it are given back; what it holds reads as
    /// written; and no byte gets into the file but by a write.
    #[cfg(all(unix, feature = "deflate"))]
    #[test]
    fn a_run_is_refused_for_its_live_bytes_alone() {
        use crate::io::full_disk::{leave, punch, unlimited};
        const LEN: usize = 24 << 10;
        #[derive(Clone, Copy, PartialEq)]
        enum Is {
            InFile(u8),
            Live(u8),
            Dead,
        }
        for seed in 1..=300u64 {
            let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut below = |n: usize| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as usize % n
            };
            let (path, file) = scratch();
            file.set_len(LEN as u64).unwrap();
            let mut hole = vec![false; LEN];
            leave(0);
            for _ in 0..1 + below(4) {
                let from = below(LEN / 64) * 64;
                let to = LEN.min(from + 64 * (1 + below(100)));
                punch(from as u64..to as u64);
                hole[from..to].fill(true);
            }
            let mut model: Vec<Is> = vec![Is::InFile(0); LEN];
            for at in (0..LEN).step_by(64).filter(|&at| !hole[at]) {
                pwrite_all(&file, at as u64, &[0xEE; 64]).unwrap();
                model[at..at + 64].fill(Is::InFile(0xEE));
            }
            // The bytes it had, and of each the steps that wrote it.
            let had = std::fs::read(&path).unwrap();
            let mut wrote = vec![0u64; LEN];
            let mut accum = Accum::new();
            let mut blocks: Vec<std::ops::Range<usize>> = Vec::new();
            for step in 1..=60 {
                let fits = |model: &[Is]| {
                    let mut bytes = model.iter().zip(&hole);
                    !bytes.any(|(is, &hole)| hole && matches!(is, Is::Live(_)))
                };
                let what = format!("seed {seed}, step {step}");
                match below(8) {
                    0 => assert_eq!(accum.flush(&file).is_ok(), fits(&model), "{what}"),
                    given @ 1..=3 if !blocks.is_empty() => {
                        let mut block = blocks.swap_remove(below(blocks.len()));
                        if given == 1 {
                            block.start = block.start.saturating_sub(below(900));
                            block.end = LEN.min(block.end + below(900));
                        }
                        accum.forget(block.start as u64, block.end as u64);
                        model[block].fill(Is::Dead);
                    }
                    _ => {
                        let at = below(LEN - 1);
                        let most = [80, 700, 6000][below(3)];
                        let end = LEN.min(at + 1 + below(most));
                        let data = vec![step as u8; end - at];
                        wrote[at..end].iter_mut().for_each(|w| *w |= 1 << step);
                        let staged = accum.stage(&file, at as u64, end as u64, &data);
                        assert!(staged.is_ok() || !fits(&model), "{what}");
                        if staged.is_ok() {
                            model[at..end].fill(Is::Live(step as u8));
                            blocks.push(at..end);
                        }
                    }
                }
                let mut read = std::fs::read(&path).unwrap();
                for (at, &byte) in read.iter().enumerate() {
                    let written = byte < 64 && wrote[at] >> byte & 1 == 1;
                    assert!(byte == had[at] || written, "{what}, byte {at}: {byte}");
                }
                let bytes = read.as_mut_ptr().cast::<MaybeUninit<u8>>();
                // SAFETY: `lay_over` writes initialized bytes alone.
                let out = unsafe { std::slice::from_raw_parts_mut(bytes, LEN) };
                assert_eq!(accum.lay_over(0, out, LEN), LEN);
                for (at, is) in model.iter().enumerate() {
                    if let Is::InFile(byte) | Is::Live(byte) = *is {
                        assert_eq!(read[at], byte, "{what}, byte {at}");
                    }
                }
            }
            unlimited();
            accum.flush(&file).unwrap();
            let file = std::fs::read(&path).unwrap();
            for (at, is) in model.iter().enumerate() {
                if let Is::InFile(byte) | Is::Live(byte) = *is {
                    assert_eq!(file[at], byte, "seed {seed}, byte {at}");
                }
            }
        }
    }

    /// Blocks given back take none of the room a full disk has left.
    #[cfg(all(unix, feature = "deflate"))]
    #[test]
    fn a_block_given_back_takes_no_room() {
        use crate::io::full_disk::{leave, punch, unlimited};
        let (path, file) = scratch();
        file.set_len(20 << 10).unwrap();
        leave(1);
        punch(1024..16 << 10);
        let mut accum = Accum::new();
        stage(&mut accum, &file, 0, &[1; 1024]);
        stage(&mut accum, &file, 1024, &[2; 9 << 10]);
        stage(&mut accum, &file, 10 << 10, &[3; 64]);
        accum.forget(1024, 10 << 10);
        let flushed = accum.flush(&file);
        unlimited();
        flushed.unwrap();
        assert_eq!(std::fs::read(&path).unwrap()[10 << 10..][..64], [3; 64]);
    }

    /// Writes held back that the file refused are not written once they are
    /// given up, not even those it would have taken.
    #[cfg(all(unix, feature = "deflate"))]
    #[test]
    fn a_refused_held_write_waits_as_held_alone() {
        use crate::io::full_disk::{leave, punch, unlimited};
        let path = tmp("held_alone");
        let handle = FileHandle::create(&path).unwrap();
        handle.write_at(0, &[7; 1024]).unwrap();
        handle.flush().unwrap();
        leave(0);
        punch(0..64);
        handle.hold(std::iter::empty());
        handle.write_at(0, &[8; 32]).unwrap();
        handle.write_at(512, &[8; 32]).unwrap();
        let written = handle.write_held(Which::All);
        let read = handle.read_at(512, 32);
        handle.drop_held();
        let flushed = handle.flush();
        unlimited();
        written.unwrap_err();
        assert_eq!(read.unwrap(), [8; 32]);
        flushed.unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), [7; 1024]);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// The reason a bridge is safe: whatever the file already holds under the
    /// gap is read back and written out unchanged. Reclaimed space can hold
    /// anything, so zero fill would corrupt it.
    #[test]
    fn a_bridge_keeps_the_bytes_already_under_it() {
        let path = tmp("bridge_keeps");
        let handle = FileHandle::create(&path).unwrap();
        handle.write_at(0, &[0xABu8; 64]).unwrap();
        handle.flush().unwrap();

        handle.write_at(0, &[1, 2, 3, 4]).unwrap();
        handle.write_at(60, &[5, 6, 7, 8]).unwrap();
        handle.flush().unwrap();

        let got = handle.read_at(0, 64).unwrap();
        assert_eq!(&got[0..4], &[1, 2, 3, 4]);
        assert_eq!(&got[4..60], &[0xABu8; 56]);
        assert_eq!(&got[60..64], &[5, 6, 7, 8]);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// A write landing inside an already-bridged gap owns those bytes: the
    /// flush must keep them, not restore what the file held.
    #[test]
    fn a_write_into_a_bridged_gap_wins_over_the_read_back() {
        let path = tmp("gap_overwrite");
        let handle = FileHandle::create(&path).unwrap();
        handle.write_at(0, &[0xABu8; 64]).unwrap();
        handle.flush().unwrap();

        handle.write_at(0, &[1, 2, 3, 4]).unwrap();
        handle.write_at(60, &[5, 6, 7, 8]).unwrap();
        handle.write_at(30, &[9, 9]).unwrap();
        handle.flush().unwrap();

        let got = handle.read_at(0, 64).unwrap();
        assert_eq!(&got[28..34], &[0xAB, 0xAB, 9, 9, 0xAB, 0xAB]);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// `read_at` used to go straight to the descriptor. It must not be able
    /// to read around bytes the accumulator is still holding.
    #[test]
    fn a_read_sees_writes_still_in_the_accumulator() {
        let path = tmp("read_through");
        let handle = FileHandle::create(&path).unwrap();
        handle.write_at(0, &[7u8; 32]).unwrap();
        assert_eq!(handle.read_at(0, 32).unwrap(), vec![7u8; 32]);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// So must `file_size`, which used to `fstat` straight through, and
    /// `set_eof`, which used to truncate against that stale length.
    #[test]
    fn the_file_length_accounts_for_buffered_writes() {
        let path = tmp("file_len");
        let handle = FileHandle::create(&path).unwrap();
        handle.write_at(0, &[7u8; 300]).unwrap();
        assert_eq!(handle.file_size().unwrap(), 300);
        handle.write_at(300, &[8u8; 100]).unwrap();
        handle.set_eof(400).unwrap();
        assert_eq!(handle.file_size().unwrap(), 400);
        assert_eq!(handle.read_at(299, 2).unwrap(), vec![7, 8]);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// A write too large to be worth staging goes straight out, but only
    /// after the older bytes it covers have. Under `threadsafe` nothing is
    /// ever staged, so there is no older run for it to overtake.
    #[cfg(not(feature = "threadsafe"))]
    #[test]
    fn a_pass_through_write_lands_after_the_bytes_it_covers() {
        let path = tmp("pass_through");
        let handle = FileHandle::create(&path).unwrap();
        handle.write_at(0, &[1u8; 64]).unwrap();
        handle.write_at(0, &vec![2u8; ACCUM_PASSTHROUGH]).unwrap();
        handle.flush().unwrap();
        assert_eq!(handle.read_at(0, 64).unwrap(), vec![2u8; 64]);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    fn syncs(work: impl FnOnce()) -> usize {
        journal::start();
        work();
        let ops = journal::take();
        ops.iter()
            .filter(|o| matches!(o, journal::Op::Sync))
            .count()
    }

    /// A write over bytes a sync has put on disk needs no other sync.
    #[test]
    fn a_rewrite_after_a_sync_makes_no_other_sync() {
        let path = tmp("synced_rewrite");
        let mut handle = FileHandle::create(&path).unwrap();
        handle.write_at(0, &[1; 16384]).unwrap();
        handle.order_writes().unwrap();
        for sync in [FileHandle::sync_data, FileHandle::sync_all] {
            for at in [0, 8192, 16384] {
                let write = |h: &FileHandle| h.write_at(at, &[2; 64]).unwrap();
                let work = |h: &FileHandle| {
                    write(h);
                    sync(h).unwrap();
                    write(h);
                };
                handle.barrier().unwrap();
                assert_eq!(syncs(|| work(&handle)), 1, "at {at}");
                assert_eq!(
                    syncs(|| write(&handle)),
                    1,
                    "at {at}, over an unsynced write"
                );
            }
        }
        drop(handle);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// Once a sync of any kind has put a block on disk, the writes since then
    /// go down before a rewrite of it, though no barrier has covered it.
    #[test]
    fn a_block_any_sync_put_on_disk_is_rewritten_after_the_writes_before() {
        let path = tmp("synced_append");
        let mut handle = FileHandle::create(&path).unwrap();
        handle.write_at(0, &[1; 16384]).unwrap();
        handle.order_writes().unwrap();
        let mut end = 16384;
        for sync in [FileHandle::sync_data, FileHandle::sync_all] {
            handle.barrier().unwrap();
            handle.write_at(end, &[2; 64]).unwrap();
            sync(&handle).unwrap();
            journal::start();
            handle.write_at(end + 64, &[3; 64]).unwrap();
            handle.write_at(end, &[4; 64]).unwrap();
            let ops = journal::take();
            use journal::Op::{Sync, Write};
            assert!(
                matches!(&ops[..], [Write(a, _), Sync, Write(b, _)] if (*a, *b) == (end + 64, end)),
                "rewritten at {end} with the write after it unsynced"
            );
            end += 128;
        }
        drop(handle);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// The sync may not have it: one over it has to sync first.
    #[test]
    fn a_write_made_during_a_sync_does_not_count_as_synced() {
        static HANDLE: OnceLock<FileHandle> = OnceLock::new();
        let path = tmp("write_in_sync");
        let mut handle = FileHandle::create(&path).unwrap();
        handle.write_at(0, &[1; 16384]).unwrap();
        handle.order_writes().unwrap();
        let handle = HANDLE.get_or_init(|| handle);
        static WRITER: Mutex<Option<std::thread::JoinHandle<()>>> = Mutex::new(None);
        let sync = |file: &File| {
            let write = || HANDLE.get().unwrap().write_at(8192, &[2; 64]).unwrap();
            *WRITER.lock().unwrap() = Some(std::thread::spawn(write));
            std::thread::sleep(std::time::Duration::from_millis(50));
            file.sync_data()
        };
        handle.sync(Reach::Data, sync).unwrap();
        WRITER.lock().unwrap().take().unwrap().join().unwrap();
        assert_eq!(syncs(|| handle.write_at(8192, &[3; 64]).unwrap()), 1);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// One asked for while another waits its turn or runs is done by that one
    /// if it began later than the asking and reaches as far.
    #[test]
    #[cfg(all(unix, feature = "deflate"))]
    fn a_sync_is_done_by_another_begun_since_that_reaches_as_far() {
        use full_disk::{during_next_sync, fail_sync_after};
        type Asked = (
            std::sync::mpsc::Receiver<bool>,
            std::thread::JoinHandle<bool>,
        );
        // Tells whether it ran one of its own, and whether it succeeded.
        fn ask(h: &Arc<FileHandle>, reach: Reach) -> Asked {
            let (h, (ran, runs)) = (Arc::clone(h), std::sync::mpsc::channel());
            let asked = std::thread::spawn(move || {
                during_next_sync(move || ran.send(true).unwrap());
                match reach {
                    Reach::Data => h.sync_data().is_ok(),
                    Reach::All => h.sync_all().is_ok(),
                }
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            (runs, asked)
        }
        let path = tmp("done_by_another");
        for ordered in [false, true] {
            for (runs, asks) in [
                (Reach::Data, Reach::Data),
                (Reach::Data, Reach::All),
                (Reach::All, Reach::Data),
                (Reach::All, Reach::All),
            ] {
                for (during, fails) in [(false, false), (true, false), (false, true), (true, true)]
                {
                    let mut h = FileHandle::create(&path).unwrap();
                    h.write_at(0, &[1; 16384]).unwrap();
                    if ordered {
                        h.order_writes().unwrap();
                    }
                    let h = Arc::new(h);
                    let mut order = h.lock_order();
                    let (tell, told) = std::sync::mpsc::channel();
                    if during {
                        let h = Arc::clone(&h);
                        during_next_sync(move || tell.send(ask(&h, asks)).unwrap());
                    } else {
                        tell.send(ask(&h, asks)).unwrap();
                    }
                    if fails {
                        fail_sync_after(0);
                    }
                    let synced = h.sync_whole(&mut order, runs, File::sync_data);
                    drop(order);
                    assert_eq!(synced.is_err(), fails);
                    let (own, asked) = told.recv().unwrap();
                    let when = format!("ordered {ordered}, during {during}, fails {fails}");
                    assert_eq!(asked.join().unwrap(), !fails, "{when}");
                    let needs_own = during || (runs, asks) == (Reach::Data, Reach::All);
                    assert_eq!(own.recv().is_ok(), needs_own && !fails, "{when}");
                }
            }
        }
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// Dropping a handle without any of the explicit exits still flushes.
    #[test]
    fn drop_flushes_what_is_left() {
        let path = tmp("drop_flush");
        {
            let handle = FileHandle::create(&path).unwrap();
            handle.write_at(0, &[42u8; 16]).unwrap();
        }
        assert_eq!(std::fs::read(&path).unwrap(), vec![42u8; 16]);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// A userblock shifts the address space; the accumulator works in
    /// absolute offsets, so a run spanning the shift is still one write.
    #[test]
    fn a_userblock_does_not_break_the_run() {
        let path = tmp("userblock");
        let mut handle = FileHandle::create(&path).unwrap();
        handle.write_at(0, &[0u8; 512]).unwrap();
        handle.set_base(512);
        handle.write_at(0, &[3u8; 8]).unwrap();
        handle.write_at(8, &[4u8; 8]).unwrap();
        handle.flush().unwrap();
        assert_eq!(handle.file_size().unwrap(), 16);
        // The handle's lock is mandatory on Windows: reading through a
        // second handle needs it gone first.
        drop(handle);
        assert_eq!(std::fs::read(&path).unwrap().len(), 528);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}

/// The read source's boundary behaviour.
///
/// A read-only handle reads through a memory map when the `mmap` feature is
/// on and the platform allows one, and through `pread` otherwise. The two
/// must be indistinguishable: same bytes, same error at the same boundary.
/// Every test here runs in both builds and asserts the behaviour that must
/// hold either way; the `mmap`-gated assertions pin what is specific to the
/// map (that it is taken at all, and that it is a snapshot until retaken).
#[cfg(test)]
mod lock_release_tests {
    use super::*;

    #[test]
    fn closing_unlocks_though_a_child_has_the_descriptor() {
        let path = std::env::temp_dir().join(format!("rust_hdf5_unlock_{}", std::process::id()));
        std::fs::write(&path, b"x").unwrap();
        type Open = fn(&Path, FileLocking) -> std::io::Result<FileHandle>;
        let opens: [(&str, Open); 4] = [
            ("create", FileHandle::create_with_locking),
            (
                "open_or_create",
                FileHandle::open_or_create_readwrite_with_locking,
            ),
            ("readwrite", FileHandle::open_readwrite_with_locking),
            ("read", FileHandle::open_read_with_locking),
        ];
        for (name, open) in opens {
            let handle = open(&path, FileLocking::Enabled).unwrap();
            let child = handle.file.try_clone().unwrap();
            drop(handle);
            let free = File::open(&path).unwrap().try_lock();
            assert!(free.is_ok(), "{name}: {free:?}");
            drop(child);
        }
        std::fs::remove_file(&path).unwrap();
    }
}

#[cfg(test)]
mod read_source_tests {
    use super::*;

    fn dir(label: &str) -> std::path::PathBuf {
        use std::sync::atomic::AtomicU64;
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rust_hdf5_source_{}_{}_{}",
            label,
            std::process::id(),
            n
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A read-only open maps; a writable one never does, which is what keeps
    /// a map from ever coexisting with buffered writes.
    #[test]
    fn only_a_read_only_open_maps() {
        let d = dir("only_read_only");
        let path = d.join("f.bin");
        std::fs::write(&path, vec![7u8; 4096]).unwrap();

        let writable =
            FileHandle::open_readwrite_with_locking(&path, FileLocking::Disabled).unwrap();
        assert!(!writable.is_mapped());
        drop(writable);

        let created = FileHandle::create(&d.join("created.bin")).unwrap();
        assert!(!created.is_mapped());
        drop(created);

        let read_only = FileHandle::open_read(&path).unwrap();
        assert_eq!(read_only.is_mapped(), cfg!(feature = "mmap"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A map is only taken under the shared lock: a handle whose policy
    /// waived it reads through the descriptor, and one that gives its lock
    /// up drops its map with it and does not take another.
    #[test]
    fn a_map_needs_the_shared_lock() {
        let d = dir("map_needs_lock");
        let path = d.join("f.bin");
        std::fs::write(&path, vec![7u8; 4096]).unwrap();

        let waived = FileHandle::open_read_with_locking(&path, FileLocking::Disabled).unwrap();
        assert!(!waived.is_mapped());
        assert_eq!(waived.read_at(0, 4).unwrap(), vec![7u8; 4]);
        drop(waived);

        let mut locked = FileHandle::open_read_with_locking(&path, FileLocking::Enabled).unwrap();
        assert_eq!(locked.is_mapped(), cfg!(feature = "mmap"));
        // The lock is the map's, and every share of the map's: a read-only
        // handle has no way to give it up.
        assert!(locked.release_lock().is_err());
        assert_eq!(locked.is_mapped(), cfg!(feature = "mmap"));
        assert_eq!(locked.read_at(0, 4).unwrap(), vec![7u8; 4]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A share of the map carries the shared lock it was taken under: a
    /// writer that honours locks is refused while the share is alive, even
    /// once the handle that took the map is gone, and admitted after.
    #[cfg(feature = "mmap")]
    #[test]
    fn a_map_share_keeps_the_shared_lock_after_its_handle() {
        let d = dir("map_keeps_lock");
        let path = d.join("f.bin");
        std::fs::write(&path, vec![7u8; 4096]).unwrap();

        let handle = FileHandle::open_read_with_locking(&path, FileLocking::Enabled).unwrap();
        let share = handle
            .map_snapshot()
            .expect("a locked read-only handle maps");
        drop(handle);
        assert!(
            FileHandle::open_readwrite_with_locking(&path, FileLocking::Enabled).is_err(),
            "a writer took the lock under a live map share"
        );
        assert_eq!(&share[..4], &[7u8; 4]);
        drop(share);
        FileHandle::open_readwrite_with_locking(&path, FileLocking::Enabled).unwrap();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A read that ends exactly at the end of the file is a read, not an
    /// error — including the zero-length one that starts there.
    #[test]
    fn a_read_ending_at_eof_succeeds() {
        let d = dir("at_eof");
        let path = d.join("f.bin");
        let bytes: Vec<u8> = (0..1000u32).map(|i| i as u8).collect();
        std::fs::write(&path, &bytes).unwrap();

        let handle = FileHandle::open_read(&path).unwrap();
        assert_eq!(handle.file_size().unwrap(), 1000);
        assert_eq!(handle.read_at(990, 10).unwrap(), bytes[990..].to_vec());
        assert_eq!(handle.read_at(1000, 0).unwrap(), Vec::<u8>::new());
        assert_eq!(handle.read_at_most(1000, 64).unwrap(), Vec::<u8>::new());
        assert_eq!(handle.read_at_most(990, 64).unwrap(), bytes[990..].to_vec());
        let mut out = [0u8; 10];
        handle
            .read_exact_at_into(990, &mut out, ReadDst::Fresh)
            .unwrap();
        assert_eq!(&out, &bytes[990..]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A read reaching past the end fails with the error a short `pread`
    /// gives — never a panic, and never the `SIGBUS` a walk off the end of a
    /// mapping would take.
    #[test]
    fn a_read_past_eof_fails_as_unexpected_eof() {
        let d = dir("past_eof");
        let path = d.join("f.bin");
        std::fs::write(&path, vec![3u8; 1000]).unwrap();

        let handle = FileHandle::open_read(&path).unwrap();
        for (offset, len) in [(1000u64, 1usize), (999, 2), (0, 1001)] {
            let err = handle.read_at(offset, len as u64).unwrap_err();
            assert_eq!(
                err.kind(),
                std::io::ErrorKind::UnexpectedEof,
                "read_at({offset}, {len})"
            );
            let mut out = vec![0u8; len];
            let err = handle
                .read_exact_at_into(offset, &mut out, ReadDst::Fresh)
                .unwrap_err();
            assert_eq!(
                err.kind(),
                std::io::ErrorKind::UnexpectedEof,
                "read_exact_at_into({offset}, {len})"
            );
        }
        // An offset past what the OS will take an address for is refused by
        // both sources, though not with the same word for it: the descriptor
        // reports `InvalidInput` where the map reports `UnexpectedEof`. What
        // the two owe each other is that neither reads.
        assert!(handle.read_at(u64::MAX, 8).is_err());
        assert!(handle
            .read_exact_at_into(u64::MAX, &mut [0u8; 8], ReadDst::Fresh)
            .is_err());

        // `read_at_most` is the one that reports a short read by returning
        // what there was, so past the end it returns nothing.
        assert!(handle.read_at_most(1000, 64).unwrap().is_empty());
        assert!(handle.read_at_most(u64::MAX, 64).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A userblock shifts the address space for the map exactly as it does
    /// for `pread`: the same address reads the same bytes through either.
    #[test]
    fn a_userblock_shifts_the_source_the_same_way() {
        let d = dir("userblock");
        let path = d.join("f.bin");
        let mut bytes = vec![0xEEu8; 512];
        bytes.extend((0..500u32).map(|i| i as u8));
        std::fs::write(&path, &bytes).unwrap();

        let mut handle = FileHandle::open_read(&path).unwrap();
        handle.set_base(512);
        assert_eq!(handle.file_size().unwrap(), 500);
        assert_eq!(handle.read_at(0, 4).unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(handle.read_at(499, 1).unwrap(), vec![243]);
        assert_eq!(
            handle.read_at(500, 1).unwrap_err().kind(),
            std::io::ErrorKind::UnexpectedEof
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A file that grows under a SWMR writer: the new bytes are past the end
    /// of what the handle reads from until the source is retaken, and a read
    /// of them until then fails the way a read past the end of a shorter file
    /// does.
    #[test]
    fn growth_is_picked_up_when_the_source_is_retaken() {
        use std::io::Write;
        let d = dir("growth");
        let path = d.join("f.bin");
        std::fs::write(&path, vec![1u8; 4096]).unwrap();

        // The appender below writes through a second handle while this one
        // is open. A shared `flock` lets it; a Windows shared lock forbids it,
        // so there the handle waives the lock and, with it, the map.
        let policy = if cfg!(windows) {
            FileLocking::Disabled
        } else {
            FileLocking::Enabled
        };
        let mut handle = FileHandle::open_read_with_locking(&path, policy).unwrap();
        assert_eq!(handle.file_size().unwrap(), 4096);

        let mut appender = OpenOptions::new().append(true).open(&path).unwrap();
        appender.write_all(&vec![2u8; 4096]).unwrap();
        appender.flush().unwrap();

        // A map is a snapshot: the appended bytes are outside it, and reading
        // them errors rather than faulting.
        #[cfg(all(feature = "mmap", not(windows)))]
        {
            assert!(handle.is_mapped());
            assert_eq!(handle.file_size().unwrap(), 4096);
            assert_eq!(
                handle.read_at(4096, 4096).unwrap_err().kind(),
                std::io::ErrorKind::UnexpectedEof
            );
        }

        handle.refresh_read_source();
        assert_eq!(handle.file_size().unwrap(), 8192);
        assert_eq!(handle.read_at(4096, 4096).unwrap(), vec![2u8; 4096]);
        assert_eq!(handle.read_at(0, 4096).unwrap(), vec![1u8; 4096]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A handle lends a stretch in place exactly where it would serve reads
    /// of its pieces out of the map. A stretch the map does not hold, and a
    /// piece too large to copy from it into a fresh buffer, go to the read.
    #[test]
    fn a_map_lends_what_its_reads_would_copy() {
        let d = dir("lend");
        let path = d.join("f.bin");
        let bytes: Vec<u8> = (0..16384u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();

        let handle = FileHandle::open_read(&path).unwrap();
        let mapped = handle.is_mapped();
        let lent = handle.lend_at(100, 1000, 8, ReadDst::Fresh);
        assert_eq!(lent, mapped.then_some(&bytes[100..1100]));
        assert_eq!(handle.lend_at(16000, 1000, 8, ReadDst::Fresh), None);
        if mapped {
            assert_eq!(handle.lend_at(0, 16384, 16384, ReadDst::Fresh), None);
            let whole = handle.lend_at(0, 16384, 16384, ReadDst::Reused);
            assert_eq!(whole, Some(&bytes[..]));
        }
        drop(handle);

        let writable =
            FileHandle::open_readwrite_with_locking(&path, FileLocking::Disabled).unwrap();
        assert_eq!(writable.lend_at(0, 8, 8, ReadDst::Fresh), None);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// An empty file cannot be mapped. The handle falls back and reads from
    /// the descriptor, so an opener cannot tell the mapping failed.
    #[test]
    fn an_empty_file_falls_back_to_the_descriptor() {
        let d = dir("empty");
        let path = d.join("f.bin");
        std::fs::write(&path, []).unwrap();

        let mut handle = FileHandle::open_read(&path).unwrap();
        assert!(!handle.is_mapped());
        assert_eq!(handle.file_size().unwrap(), 0);
        assert!(handle.read_at_most(0, 64).unwrap().is_empty());
        assert_eq!(
            handle.read_at(0, 1).unwrap_err().kind(),
            std::io::ErrorKind::UnexpectedEof
        );
        assert!(handle.locate_signature().unwrap().is_none());
        // Retaking the source on a handle that never mapped leaves it alone:
        // a map begets a map, so a fallback can never turn into one.
        handle.refresh_read_source();
        assert!(!handle.is_mapped());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The two sources return the same bytes for the same request, at every
    /// shape of request the reader makes — including the reads either side of
    /// the size above which a mapped handle goes back to the descriptor, so
    /// that the rule about where bytes come from cannot change what they are.
    #[test]
    fn a_map_and_a_descriptor_read_the_same_bytes() {
        let d = dir("differential");
        let path = d.join("f.bin");
        let bytes: Vec<u8> = (0..70_000u32).map(|i| (i * 31) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();

        let handle = FileHandle::open_read(&path).unwrap();
        for (offset, len) in [
            (0u64, 8usize),
            (1, 1),
            (4095, 4098),
            // Either side of the size above which a mapped handle hands the
            // read back to the descriptor.
            (100, 8 * 1024 - 1),
            (100, 8 * 1024),
            (100, 8 * 1024 + 1),
            (65_536, 4464),
            (69_999, 1),
            (0, 70_000),
        ] {
            let want = &bytes[offset as usize..offset as usize + len];
            assert_eq!(handle.read_at(offset, len as u64).unwrap(), want, "read_at");
            assert_eq!(
                handle.read_at_most(offset, len as u64 + 100).unwrap(),
                &bytes[offset as usize..(offset as usize + len + 100).min(bytes.len())],
                "read_at_most"
            );
            let mut out = vec![0u8; len];
            handle
                .read_exact_at_into(offset, &mut out, ReadDst::Fresh)
                .unwrap();
            assert_eq!(out, want, "read_exact_at_into");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_view_reads_allocated_unwritten_space_as_zeros_up_to_its_end() {
        let d = dir("view_eoa");
        let path = d.join("f.bin");
        let handle = FileHandle::create(&path).unwrap();
        handle.write_at(0, &[1, 2, 3, 4]).unwrap();
        let view = handle.read_only_view(8).unwrap();
        assert_eq!(view.read_at(0, 8).unwrap(), [1, 2, 3, 4, 0, 0, 0, 0]);
        assert_eq!(view.read_at_most(2, 64).unwrap(), [3, 4, 0, 0, 0, 0]);
        let mut buf = [9u8; 6];
        view.read_exact_at_into(2, &mut buf, ReadDst::Fresh)
            .unwrap();
        assert_eq!(buf, [3, 4, 0, 0, 0, 0]);
        let overflow = "addr overflow, addr = 4, size = 5, eoa = 8";
        assert_eq!(view.read_at(4, 5).unwrap_err().to_string(), overflow);
        assert_eq!(
            view.read_exact_at_into(4, &mut [0; 5], ReadDst::Fresh)
                .unwrap_err()
                .to_string(),
            overflow
        );
        assert!(view.read_at(8, 0).unwrap().is_empty());
        assert_eq!(
            view.read_at_most(8, 64).unwrap_err().to_string(),
            "addr overflow, addr = 8, size = 64, eoa = 8"
        );
        assert_eq!(
            view.load_speculative(2, 64, |_| 6).unwrap(),
            [3, 4, 0, 0, 0, 0]
        );
        assert_eq!(
            view.load_speculative(2, 2, |_| 6).unwrap(),
            [3, 4, 0, 0, 0, 0]
        );
        assert_eq!(
            view.load_speculative(2, 2, |_| 7).unwrap_err().to_string(),
            "actual len exceeds EOA, addr = 2, len = 7, eoa = 8"
        );
        assert_eq!(
            view.load_speculative(8, 64, |b| b.len())
                .unwrap_err()
                .to_string(),
            "len not positive after adjustment for EOA, addr = 8, eoa = 8"
        );
        assert_eq!(
            view.load_speculative(9, 64, |b| b.len())
                .unwrap_err()
                .to_string(),
            "address of object past end of allocation, addr = 9, eoa = 8"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_swmr_reader_holds_only_speculative_loads_to_its_end() {
        let d = dir("loads_eoa");
        let path = d.join("f.bin");
        std::fs::write(&path, [1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let mut handle = FileHandle::open_read(&path).unwrap();
        handle.hold_loads(4);
        assert_eq!(handle.read_at(2, 6).unwrap(), [3, 4, 5, 6, 7, 8]);
        assert_eq!(handle.read_at(6, 4).unwrap(), [7, 8, 0, 0]);
        let mut buf = [9u8; 4];
        handle
            .read_exact_at_into(6, &mut buf, ReadDst::Reused)
            .unwrap();
        assert_eq!(buf, [7, 8, 0, 0]);
        let mut want = vec![5, 6, 7, 8];
        want.resize(64, 0);
        assert_eq!(handle.read_at_most(4, 64).unwrap(), want);
        assert_eq!(handle.load_speculative(0, 64, |_| 4).unwrap(), [1, 2, 3, 4]);
        assert_eq!(
            handle
                .load_speculative(0, 64, |_| 5)
                .unwrap_err()
                .to_string(),
            "actual len exceeds EOA, addr = 0, len = 5, eoa = 4"
        );
        assert_eq!(
            handle
                .load_speculative(4, 64, |b| b.len())
                .unwrap_err()
                .to_string(),
            "len not positive after adjustment for EOA, addr = 4, eoa = 4"
        );
        handle.hold_loads(16);
        assert_eq!(
            handle.load_speculative(4, 64, |b| b.len()).unwrap(),
            [5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            handle.load_speculative(4, 2, |_| 6).unwrap(),
            [5, 6, 7, 8, 0, 0]
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    // Windows locks are mandatory: no other handle can append while this
    // one's shared lock is held, and without the lock there is no map.
    #[cfg(not(windows))]
    #[test]
    fn a_read_past_the_map_reads_the_file_as_it_now_stands() {
        let d = dir("past_map");
        let path = d.join("f.bin");
        std::fs::write(&path, [1, 2, 3, 4]).unwrap();
        for loads in [false, true] {
            let mut handle = FileHandle::open_read(&path).unwrap();
            assert_eq!(handle.is_mapped(), cfg!(feature = "mmap"));
            if loads {
                handle.hold_loads(4);
            } else {
                handle.hold_reads(12);
            }
            {
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new()
                    .append(true)
                    .open(&path)
                    .unwrap();
                f.write_all(&[5, 6]).unwrap();
            }
            assert_eq!(handle.read_at(2, 6).unwrap(), [3, 4, 5, 6, 0, 0], "{loads}");
            let mut buf = [9u8; 6];
            handle
                .read_exact_at_into(2, &mut buf, ReadDst::Reused)
                .unwrap();
            assert_eq!(buf, [3, 4, 5, 6, 0, 0], "{loads}");
            assert_eq!(
                handle.read_at_most(2, 6).unwrap(),
                [3, 4, 5, 6, 0, 0],
                "{loads}"
            );
            drop(handle);
            std::fs::write(&path, [1, 2, 3, 4]).unwrap();
        }
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[cfg(test)]
mod load_metadata_tests {
    use super::*;
    use crate::format::FormatError;
    use crate::io::IoError;
    use std::cell::Cell;

    fn handle(attempts: u32) -> FileHandle {
        use std::sync::atomic::AtomicU64;
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_load_metadata_{}_{n}.bin",
            std::process::id()
        ));
        std::fs::write(&path, [0u8; 8]).unwrap();
        let h = FileHandle::open_read_with_locking(&path, FileLocking::Disabled).unwrap();
        let _ = std::fs::remove_file(&path);
        h.set_metadata_read_attempts(NonZeroU32::new(attempts).unwrap());
        h
    }

    fn mismatch() -> IoError {
        IoError::Format(FormatError::ChecksumMismatch {
            expected: 1,
            computed: 2,
        })
    }

    #[test]
    fn a_checksum_failure_is_loaded_again_until_the_attempts_run_out() {
        let h = handle(5);
        let calls = Cell::new(0);
        let r: Result<(), _> = h.load_metadata(|| {
            calls.set(calls.get() + 1);
            Err(mismatch())
        });
        assert!(r.unwrap_err().is_checksum_mismatch());
        assert_eq!(calls.get(), 5);

        let calls = Cell::new(0);
        let r = h.load_metadata(|| {
            calls.set(calls.get() + 1);
            if calls.get() < 3 {
                Err(mismatch())
            } else {
                Ok(7)
            }
        });
        assert_eq!(r.unwrap(), 7);
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn one_attempt_unless_set() {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_load_metadata_default_{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, [0u8; 8]).unwrap();
        let h = FileHandle::open_read_with_locking(&path, FileLocking::Disabled).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(h.metadata_read_attempts().get(), 1);
        let calls = Cell::new(0);
        let _: Result<(), _> = h.load_metadata(|| {
            calls.set(calls.get() + 1);
            Err(mismatch())
        });
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn only_a_checksum_failure_is_loaded_again() {
        let h = handle(5);
        for err in [
            || IoError::Format(FormatError::InvalidSignature),
            || IoError::InvalidState("short".into()),
            || IoError::Io(std::io::ErrorKind::UnexpectedEof.into()),
        ] {
            let calls = Cell::new(0);
            let r: Result<(), _> = h.load_metadata(|| {
                calls.set(calls.get() + 1);
                Err(err())
            });
            assert!(!r.unwrap_err().is_checksum_mismatch());
            assert_eq!(calls.get(), 1);
        }
        // A bare `FormatError` load is gated the same way.
        let calls = Cell::new(0);
        let r: Result<(), FormatError> = h.load_metadata(|| {
            calls.set(calls.get() + 1);
            Err(FormatError::ChecksumMismatch {
                expected: 1,
                computed: 2,
            })
        });
        assert!(r.is_err());
        assert_eq!(calls.get(), 5);
    }

    #[test]
    fn a_nested_load_fails_through_to_the_outer_one() {
        let h = handle(3);
        let (outer, inner) = (Cell::new(0), Cell::new(0));
        let r: Result<(), _> = h.load_metadata(|| {
            outer.set(outer.get() + 1);
            h.load_metadata(|| {
                inner.set(inner.get() + 1);
                Err(mismatch())
            })
        });
        assert!(r.unwrap_err().is_checksum_mismatch());
        assert_eq!((outer.get(), inner.get()), (3, 3));

        // The outer load has ended, so the next one owns the retry again.
        let calls = Cell::new(0);
        let _: Result<(), _> = h.load_metadata(|| {
            calls.set(calls.get() + 1);
            Err(mismatch())
        });
        assert_eq!(calls.get(), 3);
    }
}
