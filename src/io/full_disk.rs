//! A disk that runs out, for the tests of what a refused write leaves behind.
//!
//! The model is a file system's: a file takes room block by block as its
//! blocks are first written, a block it has can always be written again, and
//! a write that needs a block too many stores what fits before it fails.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Error, ErrorKind};
use std::os::unix::fs::{FileExt, MetadataExt};

/// Small, so that a test which steps the room block by block refuses every
/// write of a close in turn.
const BLOCK: u64 = 64;

struct Disk {
    free: usize,
    /// Where a file not written yet has none: see [`punch`].
    holes: Vec<std::ops::Range<u64>>,
    /// By device and inode.
    files: HashMap<(u64, u64), HashSet<u64>>,
}

/// By device and inode, the blocks a file was made longer by and that were
/// not written since: it has none there.
type Extended = HashMap<(u64, u64), Vec<std::ops::Range<u64>>>;

/// What was done to a file.
enum Did {
    Wrote(u64, Vec<u8>),
    Cut(u64),
    Synced,
    /// The disk keeps the file this long at least.
    Kept(u64),
}

impl Did {
    fn overlaps(&self, other: &Did) -> bool {
        match (self, other) {
            (Did::Wrote(at, bytes), Did::Wrote(from, others)) => {
                *at < from + others.len() as u64 && *from < at + bytes.len() as u64
            }
            _ => false,
        }
    }

    fn to(&self, file: &mut Vec<u8>) {
        match self {
            Did::Wrote(at, bytes) => {
                let (at, end) = (*at as usize, *at as usize + bytes.len());
                file.resize(file.len().max(end), 0);
                file[at..end].copy_from_slice(bytes);
            }
            Did::Cut(len) => file.resize(*len as usize, 0),
            Did::Synced => {}
            Did::Kept(len) => file.resize(file.len().max(*len as usize), 0),
        }
    }
}

thread_local! {
    static DID: RefCell<Option<Vec<Did>>> = const { RefCell::new(None) };
    static DISK: RefCell<Option<Disk>> = const { RefCell::new(None) };
    static EXTENDED: RefCell<Option<Extended>> = const { RefCell::new(None) };
    static DIRECT: Cell<bool> = const { Cell::new(false) };
    static UNCACHED: Cell<bool> = const { Cell::new(false) };
    static READS: Cell<Option<usize>> = const { Cell::new(None) };
    static SYNCS: Cell<Option<usize>> = const { Cell::new(None) };
    static DURING_SYNC: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    /// What a synced byte is refused with after so many more, and whether the
    /// disk is full from then on.
    static NO_SYNCED_BYTE: Cell<Option<(usize, ErrorKind, bool)>> = const { Cell::new(None) };
    /// The error that refuses a file its second opening, and how many were tried.
    static NO_OPENING: Cell<Option<i32>> = const { Cell::new(None) };
    static OPENINGS: Cell<usize> = const { Cell::new(0) };
    static BAD: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    static SOUND: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Leave this thread's writes `blocks` more blocks than the files it writes
/// already take. A file is known from the first write on, with a block
/// everywhere below its end but where this thread only extended it.
pub(crate) fn leave(blocks: usize) {
    DISK.with_borrow_mut(|d| match d {
        Some(d) => d.free = blocks,
        None => {
            *d = Some(Disk {
                free: blocks,
                holes: Vec::new(),
                files: HashMap::new(),
            })
        }
    });
}

/// The files have no blocks in `hole`, as if it had been written past and
/// never written.
pub(crate) fn punch(hole: std::ops::Range<u64>) {
    let hole = hole.start.div_ceil(BLOCK)..hole.end / BLOCK;
    DISK.with_borrow_mut(|d| {
        if let Some(d) = d {
            for held in d.files.values_mut() {
                held.retain(|b| !hole.contains(b));
            }
            d.holes.push(hole);
        }
    });
}

/// Until [`unlimited`], hold no write of this thread back in an accumulator:
/// each is refused, or not, where it is made.
pub(crate) fn write_direct() {
    DIRECT.set(true);
}

pub(super) fn direct() -> bool {
    DIRECT.get()
}

/// Until [`unlimited`], no chunk this thread writes is small enough for the
/// chunk cache.
fn write_uncached() {
    UNCACHED.set(true);
}

pub(super) fn uncached() -> bool {
    UNCACHED.get()
}

/// This thread's writes to a byte of `bad` fail, whatever room there is.
fn spoil(bad: std::ops::Range<u64>) {
    BAD.set((bad.start, bad.end));
}

/// The place of this thread's write after the next `writes` fails that write
/// and every later one.
fn spoil_after(writes: usize) {
    SOUND.set(Some(writes));
}

/// Of this thread's next reads all but the first `reads` fail, with an error
/// that says nothing of the file.
fn leave_reads(reads: usize) {
    READS.set(Some(reads));
}

pub(super) fn admit_read() -> std::io::Result<()> {
    match READS.get() {
        Some(0) => Err(Error::other("the read failed (test)")),
        left => {
            READS.set(left.map(|n| n - 1));
            Ok(())
        }
    }
}

/// This thread's `fsync` after the next `syncs` fails, and those after it
/// do not, as the kernel tells of dropped pages once.
pub(super) fn fail_sync_after(syncs: usize) {
    SYNCS.set(Some(syncs));
}

/// This thread's next sync runs `f` before it ends.
pub(super) fn during_next_sync(f: impl FnOnce() + 'static) {
    DURING_SYNC.set(Some(Box::new(f)));
}

pub(super) fn admit_sync() -> std::io::Result<()> {
    admit_sync_of(Did::Synced)
}

fn admit_sync_of(what: Did) -> std::io::Result<()> {
    if let Some(f) = DURING_SYNC.take() {
        f();
    }
    let left = SYNCS.get();
    SYNCS.set(left.and_then(|n| n.checked_sub(1)));
    match left {
        Some(0) => Err(Error::other("the fsync failed (test)")),
        _ => {
            did(|| what);
            Ok(())
        }
    }
}

pub(super) fn admit_opening() -> std::io::Result<()> {
    OPENINGS.set(OPENINGS.get() + 1);
    match NO_OPENING.get() {
        Some(errno) => Err(Error::from_raw_os_error(errno)),
        None => Ok(()),
    }
}

/// Elsewhere the file is synced as a whole to have it keep its length.
const SYNCS_A_BYTE: bool = cfg!(target_os = "linux");

/// `file` gets a synced byte after its last one.
pub(super) fn append_synced(file: &File) -> std::io::Result<()> {
    match NO_SYNCED_BYTE.take() {
        Some((0, why, full)) => {
            if full {
                leave(0);
            }
            return Err(why.into());
        }
        left => NO_SYNCED_BYTE.set(left.map(|(n, why, full)| (n - 1, why, full))),
    }
    if !SYNCS_A_BYTE {
        return Err(ErrorKind::Unsupported.into());
    }
    let len = file.metadata()?.len();
    if admit(file, len, &[0])? == 0 {
        return Err(full());
    }
    if let Err(e) = admit_sync_of(Did::Kept(len + 1)) {
        file.write_at(&[0], len)?;
        return Err(e);
    }
    Ok(())
}

/// End the limit.
pub(crate) fn unlimited() {
    DISK.set(None);
    READS.set(None);
    SYNCS.set(None);
    NO_SYNCED_BYTE.set(None);
    NO_OPENING.set(None);
    BAD.set((0, 0));
    SOUND.set(None);
    DIRECT.set(false);
    UNCACHED.set(false);
}

fn did(what: impl FnOnce() -> Did) {
    DID.with_borrow_mut(|did| {
        if let Some(did) = did {
            did.push(what());
        }
    });
}

/// Remember what this thread does from now on to the one file it writes, for
/// [`power_cuts`].
fn remember() {
    DID.set(Some(Vec::new()));
}

/// The files a power cut can leave where what was done since
/// [`remember`] started from `had`: of what lies between two syncs, any one
/// thing alone, or all the others. Alone it comes with the file made longer
/// before it, and writes over the same bytes are one thing: the disk is given
/// what they left.
fn power_cuts(mut had: Vec<u8>, mut left: impl FnMut(&[u8])) {
    let did = DID.take().unwrap_or_default();
    for window in did.split_inclusive(|did| matches!(did, Did::Synced)) {
        let mut longer = had.clone();
        for (i, one) in window.iter().enumerate() {
            let grows = matches!(one, Did::Cut(len) if *len > longer.len() as u64);
            if grows || matches!(one, Did::Kept(_)) {
                one.to(&mut longer);
            }
            let same = |did: &Did| std::ptr::eq(did, one) || did.overlaps(one);
            let mut file = longer.clone();
            (window[..=i].iter().filter(|did| same(did))).for_each(|did| did.to(&mut file));
            left(&file);
            let mut file = had.clone();
            (window.iter().filter(|did| !same(did))).for_each(|did| did.to(&mut file));
            left(&file);
        }
        window.iter().for_each(|did| did.to(&mut had));
        left(&had);
    }
}

/// The files a kill can leave where what was done since [`remember`] started
/// from `had`, each with how many writes it has.
fn kills(mut had: Vec<u8>, mut left: impl FnMut(usize, &[u8])) {
    for (n, did) in DID.take().unwrap_or_default().iter().enumerate() {
        left(n, &had);
        did.to(&mut had);
    }
}

fn blocks_of<'d>(disk: &'d mut Disk, file: &File) -> std::io::Result<&'d mut HashSet<u64>> {
    let meta = file.metadata()?;
    let id = (meta.dev(), meta.ino());
    Ok(disk.files.entry(id).or_insert_with(|| {
        let mut holes = disk.holes.clone();
        EXTENDED
            .with_borrow(|e| holes.extend(e.iter().flat_map(|e| e.get(&id)).flatten().cloned()));
        let blocks = 0..meta.len().div_ceil(BLOCK);
        blocks
            .filter(|b| !holes.iter().any(|hole| hole.contains(b)))
            .collect()
    }))
}

/// A writer opened `file`, which may be another one than had its inode.
pub(super) fn opened(file: &File) {
    EXTENDED.with_borrow_mut(|extended| {
        if let (Some(extended), Ok(meta)) = (extended, file.metadata()) {
            extended.remove(&(meta.dev(), meta.ino()));
        }
    });
}

/// `file` has blocks in `written` now, or none past its end.
fn no_hole(file: &File, written: std::ops::Range<u64>) -> std::io::Result<()> {
    EXTENDED.with_borrow_mut(|extended| {
        let Some(extended) = extended else {
            return Ok(());
        };
        let meta = file.metadata()?;
        if let Some(holes) = extended.get_mut(&(meta.dev(), meta.ino())) {
            let left = |hole: &std::ops::Range<u64>| {
                let below = hole.start..hole.end.min(written.start);
                [below, hole.start.max(written.end)..hole.end]
            };
            *holes = holes
                .iter()
                .flat_map(left)
                .filter(|h| !h.is_empty())
                .collect();
        }
        Ok(())
    })
}

/// How many of `bytes` the disk takes at `offset`.
pub(super) fn admit(file: &File, offset: u64, bytes: &[u8]) -> std::io::Result<usize> {
    let len = bytes.len();
    let sound = SOUND.get();
    SOUND.set(sound.and_then(|n| n.checked_sub(1)));
    if sound == Some(0) {
        spoil(offset..offset + len as u64);
    }
    let (bad, good) = BAD.get();
    if offset < good && offset + len as u64 > bad {
        return Err(Error::other("the write failed (test)"));
    }
    let fits = DISK.with_borrow_mut(|disk| {
        let Some(disk) = disk else { return Ok(len) };
        let end = offset + len as u64;
        let mut free = disk.free;
        let held = blocks_of(disk, file)?;
        let mut fits = len;
        for block in offset / BLOCK..end.div_ceil(BLOCK) {
            if held.contains(&block) {
                continue;
            }
            if free == 0 {
                fits = (block * BLOCK).saturating_sub(offset) as usize;
                break;
            }
            free -= 1;
            held.insert(block);
        }
        disk.free = free;
        Ok::<_, Error>(fits)
    })?;
    if fits > 0 {
        no_hole(file, offset / BLOCK..(offset + fits as u64).div_ceil(BLOCK))?;
        did(|| Did::Wrote(offset, bytes[..fits].to_vec()));
    }
    Ok(fits)
}

/// The file now ends at `len`: the blocks past it are free again.
pub(super) fn cut(file: &File, len: u64) -> std::io::Result<()> {
    did(|| Did::Cut(len));
    let meta = file.metadata()?;
    no_hole(file, len.div_ceil(BLOCK)..u64::MAX)?;
    if meta.len() < len {
        EXTENDED.with_borrow_mut(|extended| {
            let holes = extended.get_or_insert_default();
            let holes = holes.entry((meta.dev(), meta.ino())).or_default();
            holes.push(meta.len().div_ceil(BLOCK)..len.div_ceil(BLOCK));
        });
    }
    DISK.with_borrow_mut(|disk| {
        let Some(disk) = disk else { return Ok(()) };
        let held = blocks_of(disk, file)?;
        let before = held.len();
        held.retain(|&b| b < len.div_ceil(BLOCK));
        let freed = before - held.len();
        disk.free += freed;
        Ok(())
    })
}

pub(super) fn full() -> Error {
    Error::new(ErrorKind::StorageFull, "No space left on device (test)")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::file::H5File;
    use crate::format::checksum::checksum_metadata;
    use crate::format::global_heap::{decode_vlen_reference, vlen_reference_size};
    use crate::format::messages::attribute::AttributeMessage;
    use crate::format::messages::dataspace::DataspaceMessage;
    use crate::format::messages::datatype::DatatypeMessage;
    use crate::format::messages::fill_value::ALLOC_TIME_EARLY;
    use crate::format::messages::filter::{apply_filters, FilterPipeline};
    use crate::format::messages::superblock_ext::FileSpaceStrategy;
    use crate::format::messages::virtual_mapping::VirtualMapping;
    use crate::format::reference::ReferenceTarget;
    use crate::format::selection::Selection;
    use crate::format::LibverBound;
    use crate::io::file_handle::FileHandle;
    use crate::io::reader::{read_heap_collection_from, FileAttr, Hdf5Reader};
    use crate::io::swmr::SwmrWriter;
    use crate::io::writer::{AttrTarget, FileCreateOptions, FileSpaceConfig, Hdf5Writer, Writes};
    use crate::io::IoResult;
    use crate::swmr::SwmrFileWriter;
    use std::path::{Path, PathBuf};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{mpsc, Arc};
    use std::time::Duration;

    mod file_length;
    mod freed;
    mod generated;
    // Under `threadsafe` the entries of a block and its checksum go out in two
    // writes, and a kill between them loses the block whoever wrote it.
    #[cfg(not(feature = "threadsafe"))]
    mod index_left;
    mod power_cut;
    mod refused_place;
    mod rewrites;
    mod rewritten_strings;
    mod synced_end;
    mod tree_in_place;

    struct TmpDir(PathBuf);

    impl TmpDir {
        fn new(label: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static N: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "rh5_full_disk_{label}_{}_{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            TmpDir(dir)
        }

        fn file(&self) -> PathBuf {
            self.0.join("f.h5")
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            unlimited();
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn read(path: &Path, name: &str) -> Vec<u8> {
        Hdf5Reader::open(path)
            .unwrap_or_else(|e| panic!("the file does not open: {e}"))
            .read_dataset_raw(name)
            .unwrap_or_else(|e| panic!("{name} does not read: {e}"))
    }

    /// Small writes answered as done stay with the handle while the disk
    /// refuses them: reads and the length count them in, and a later flush
    /// puts them in the file.
    #[test]
    #[cfg(not(feature = "threadsafe"))]
    fn a_refused_run_stays_until_it_is_written() {
        let dir = TmpDir::new("run");
        let h = FileHandle::create(&dir.file()).unwrap();
        h.write_at(0, &[1; 4096]).unwrap();
        h.flush().unwrap();
        leave(0);
        h.write_at(4090, &[2; 10]).unwrap();
        h.write_at(4200, &[3; 10]).unwrap();
        let want = |at: usize| match at {
            0..4090 => 1,
            4090..4100 => 2,
            4200..4210 => 3,
            _ => 0,
        };
        let check = |h: &FileHandle| {
            assert_eq!(h.file_size().unwrap(), 4210);
            for (at, len) in [(0, 4210), (4080, 20), (4095, 1), (4100, 100), (4150, 60)] {
                let got = h.read_at(at as u64, len as u64).unwrap();
                assert!(got.iter().zip(at..).all(|(&b, at)| b == want(at)), "{at}");
            }
        };
        check(&h);
        check(&h.read_only_view(4210).unwrap());
        for _ in 0..2 {
            assert_eq!(h.flush().unwrap_err().kind(), ErrorKind::StorageFull);
        }
        check(&h);
        h.write_at(1 << 20, &[4; 10]).unwrap_err();
        check(&h);
        leave(1);
        h.flush().unwrap_err();
        leave(1);
        h.flush().unwrap();
        check(&h);
        let file = std::fs::read(dir.file()).unwrap();
        assert!(file.iter().zip(0..).all(|(&b, at)| b == want(at)));
        assert_eq!(file.len(), 4210);
    }

    /// The last handle writes a refused run once there is room.
    #[test]
    #[cfg(not(feature = "threadsafe"))]
    fn a_dropped_handle_writes_its_refused_run() {
        let dir = TmpDir::new("drop");
        let h = FileHandle::create(&dir.file()).unwrap();
        leave(0);
        h.write_at(0, &[5; 100]).unwrap();
        h.flush().unwrap_err();
        leave(2);
        drop(h);
        assert_eq!(std::fs::read(dir.file()).unwrap(), [5; 100]);
    }

    /// The band of the first dataset does not fit; that of the second does.
    #[test]
    fn a_close_writes_the_bands_that_fit() {
        let dir = TmpDir::new("bands");
        let mut w = SwmrWriter::create(&dir.file()).unwrap();
        let u8_type = DatatypeMessage::u8_type;
        let mut sets = Vec::new();
        for (name, frame) in [("a", 4), ("big", 8192), ("c", 4), ("d", 4)] {
            let i = w
                .create_streaming_dataset_chunked(name, u8_type(), &[frame], &[2, frame])
                .unwrap();
            sets.push((i, name, frame as usize));
        }
        for &(i, _, frame) in &sets {
            w.append_frame(i, &vec![7; frame]).unwrap();
        }
        leave(200);
        w.close().unwrap_err();
        for (_, name, frame) in sets {
            let want = vec![7; if name == "big" { 0 } else { frame }];
            assert_eq!(read(&dir.file(), name), want, "{name}");
        }
    }

    /// Appended rows that do not fill a chunk are written at the close, each
    /// dataset's whatever the file refuses of the others.
    #[test]
    fn a_close_writes_the_appended_rows_that_fit() {
        let dir = TmpDir::new("rows");
        let sets = [("a", 4), ("big", 8192), ("c", 4), ("d", 4)];
        let file = H5File::create(dir.file()).unwrap();
        for (name, row) in sets {
            file.new_dataset::<u8>()
                .shape([0, row])
                .chunk(&[2, row])
                .resizable()
                .create(name)
                .unwrap()
                .append(&vec![7u8; row as usize])
                .unwrap();
        }
        leave(200);
        file.close().unwrap_err();
        for (name, row) in sets {
            let want = vec![7; if name == "big" { 0 } else { row as usize }];
            assert_eq!(read(&dir.file(), name), want, "{name}");
        }
    }

    /// Rows over chunks too large for the cache go to the file as the close
    /// writes them out, and a row it refuses a chunk of is not counted.
    #[test]
    fn a_close_counts_no_row_it_wrote_in_part() {
        const WIDTH: usize = 9 << 20;
        let dir = TmpDir::new("wide");
        let file = H5File::create(dir.file()).unwrap();
        let mut row = noise(1, WIDTH);
        row.resize(2 * WIDTH, 7);
        file.new_dataset::<u8>()
            .shape([0, 2 * WIDTH as u64])
            .chunk(&[2, WIDTH as u64])
            .resizable()
            .deflate(1)
            .create("wide")
            .unwrap()
            .append(&row)
            .unwrap();
        leave(2000);
        file.close().unwrap_err();
        assert_eq!(read(&dir.file(), "wide"), []);
    }

    /// A dataset keeps the extent a close gave it, whatever a later one
    /// refuses: a program goes on writing to it.
    #[test]
    fn a_refused_close_leaves_a_dataset_its_extent() {
        let mut refused = 0;
        for libver in [LibverBound::Earliest, LibverBound::V114] {
            for blocks in 0.. {
                let dir = TmpDir::new("extent");
                let path = dir.file();
                let file = H5File::options().libver(libver).create(&path).unwrap();
                let new = file.new_dataset::<u8>().shape([9, 220]).chunk(&[2, 110]);
                new.create("d").unwrap();
                file.close_no_sync().unwrap();
                let write = |row: u64, v: u8| {
                    let file = H5File::open_rw(&path).unwrap();
                    let d = file.dataset_writer("d").unwrap();
                    assert_eq!(d.shape().unwrap(), [9, 220], "{blocks} blocks");
                    d.write_slice(&[row, 0], &[1, 220], &[v; 220]).unwrap();
                    drop(d);
                    file
                };
                let file = write(1, 7);
                leave(blocks);
                let closed = file.close_no_sync();
                unlimited();
                write(5, 8).close_no_sync().unwrap();
                let got = read(&path, "d");
                assert!(got[5 * 220..6 * 220].iter().all(|&v| v == 8));
                assert_eq!(got.len(), 9 * 220);
                if closed.is_ok() {
                    assert!(got[220..440].iter().all(|&v| v == 7));
                    break;
                }
                refused += 1;
            }
        }
        assert!(refused > 0);
    }

    /// Grow the dataset `d` of `rows` rows to eight chunks and write the new
    /// ones, then chunks of `again` with what does not compress, over old ones
    /// that nearly do not. Returns the
    /// refused closes that showed each number of rows, the rows of old chunks
    /// having been read back each time as they were or as written.
    fn rows_after_refused_closes(
        case: &str,
        rows: usize,
        partial: bool,
        swmr: bool,
        again: &[usize],
    ) -> HashMap<u64, usize> {
        const C: usize = 1 << 15;
        let dir = TmpDir::new(case);
        let made = dir.0.join("made.h5");
        let file = H5File::options().libver(LibverBound::V114).create(&made);
        let file = file.unwrap();
        let mut old = noise(1, rows);
        for chunk in old.chunks_mut(C) {
            let n = chunk.len();
            chunk[..n / 4].fill(1);
        }
        let new = file.new_dataset::<u8>().shape([rows as u64]);
        let new = new.chunk(&[C as u64]).max_shape(&[None]).deflate(1);
        let new = if partial {
            new.dont_filter_partial_chunks()
        } else {
            new
        };
        new.create("d").unwrap().write_raw(&old).unwrap();
        file.close().unwrap();
        let (c, len) = (C as u64, 8 * C as u64);
        let from = rows.next_multiple_of(C);
        let mut whole = old.clone();
        whole.resize(from, 0);
        whole.resize(8 * C, 7);
        let fresh = noise(4, C);
        let mut written = whole.clone();
        for &i in again {
            written[i * C..][..C].copy_from_slice(&fresh);
        }
        let mut shown = HashMap::new();
        for blocks in (0..).step_by(5) {
            std::fs::copy(&made, dir.file()).unwrap();
            let closed = if swmr {
                let mut w = SwmrFileWriter::open_append(dir.file()).unwrap();
                let i = w.dataset_index("d").unwrap().unwrap();
                w.start_swmr().unwrap();
                w.set_extent(i, &[len]).unwrap();
                let at = from as u64;
                w.write_slice(i, &[at], &[len - at], &whole[from..])
                    .unwrap();
                for &chunk in again {
                    w.write_slice(i, &[chunk as u64 * c], &[c], &fresh).unwrap();
                }
                leave(blocks);
                w.close()
            } else {
                let file = H5File::open_rw(dir.file()).unwrap();
                let d = file.dataset_writer("d").unwrap();
                d.extend(&[len]).unwrap();
                let at = from as u64;
                d.write_slice(&[at], &[len - at], &whole[from..]).unwrap();
                file.flush().unwrap();
                leave(blocks);
                for &chunk in again {
                    d.write_slice(&[chunk as u64 * c], &[c], &fresh).unwrap();
                }
                drop(d);
                file.close()
            };
            unlimited();
            let r = Hdf5Reader::open(&dir.file()).unwrap();
            let got = r.read_dataset_raw("d");
            let got = got.unwrap_or_else(|e| panic!("{case}, {blocks} blocks: {e}"));
            assert!(got.len() >= rows, "{case}, {blocks} blocks: {}", got.len());
            for (i, got) in got.chunks(C).enumerate() {
                let is = |of: &[u8]| of[i * C..][..got.len()] == *got;
                assert!(is(&whole) || is(&written), "{case}, {blocks}: chunk {i}");
            }
            if closed.is_ok() {
                assert_eq!(got, written, "{case}");
                return shown;
            }
            *shown.entry(got.len() as u64 / c).or_default() += 1;
        }
        unreachable!()
    }

    /// The rewrite of a chunk the file showed already hides no new row when
    /// the disk refuses it, and that of a new chunk only those from it on.
    #[test]
    fn a_refused_rewrite_hides_no_row_the_file_has() {
        const C: usize = 1 << 15;
        for (case, again, most) in [("old", &[0][..], 8), ("old-new", &[0, 7], 7)] {
            for (partial, swmr) in [(false, false), (true, false), (true, true)] {
                let rows = if partial { 3 * C + 1000 } else { 4 * C };
                let case = format!("rewrite-{case}-{partial}-{swmr}");
                let shown = rows_after_refused_closes(&case, rows, partial, swmr, again);
                assert!(shown.get(&most) > Some(&0), "{case}: {shown:?}");
            }
        }
    }

    /// A chunk on the edge of the extent, stored anew as the extent goes past
    /// it, is read in the form the index in the file has it in, whichever the
    /// extent a refused close leaves.
    #[test]
    fn a_refused_edge_chunk_is_read_in_its_form() {
        const C: usize = 1 << 15;
        for swmr in [false, true] {
            let case = format!("edge-form-{swmr}");
            let shown = rows_after_refused_closes(&case, 3 * C + 1000, true, swmr, &[3]);
            assert!(shown.get(&3) > Some(&0), "{case}: {shown:?}");
        }
    }

    /// Rows across whole chunks and one row of a grid: neither the refused
    /// rewrite of an old chunk nor that of a new one hides the rows between.
    #[test]
    fn a_refused_rewrite_hides_no_row_of_a_grid() {
        const C: usize = 1 << 15;
        let c = C as u64;
        let dir = TmpDir::new("rewrite-grid");
        let made = dir.0.join("made.h5");
        let file = H5File::options().libver(LibverBound::V114).create(&made);
        let file = file.unwrap();
        let new = file.new_dataset::<u8>().shape([4, c]).chunk(&[1, c]);
        let new = new.max_shape(&[None, Some(c)]).deflate(1);
        new.create("d")
            .unwrap()
            .write_raw(&vec![3u8; 4 * C])
            .unwrap();
        file.close().unwrap();
        for (again, rows) in [(&[0][..], 8), (&[0, 7], 7)] {
            std::fs::copy(&made, dir.file()).unwrap();
            let file = H5File::open_rw(dir.file()).unwrap();
            let d = file.dataset_writer("d").unwrap();
            d.extend(&[8, c]).unwrap();
            d.write_slice(&[4, 0], &[4, c], &vec![7u8; 4 * C]).unwrap();
            file.flush().unwrap();
            leave(40);
            for &row in again {
                d.write_slice(&[row, 0], &[1, c], &noise(4, C)).unwrap();
            }
            drop(d);
            file.close().unwrap_err();
            unlimited();
            let got = read(&dir.file(), "d");
            assert_eq!(got.len(), rows * C, "{again:?}");
            assert!(got[..4 * C].iter().all(|&v| v == 3), "{again:?}");
            assert!(got[4 * C..].iter().all(|&v| v == 7), "{again:?}");
        }
    }

    /// A chunk index the file refuses at the close leaves the other datasets
    /// with theirs.
    #[test]
    fn a_close_writes_the_indexes_that_fit() {
        let dir = TmpDir::new("indexes");
        let mut w = latest(&dir.file());
        let sets = [("a", 4), ("big", 4096), ("c", 4), ("d", 4)];
        for (name, chunks) in sets {
            // Two dimensions without end: a version-2 B-tree, which takes its
            // nodes as it is written.
            let i = w
                .create_btree_v2_dataset(name, u8_type(), &[chunks, 4], &[MAX, MAX], &[1, 4])
                .unwrap();
            for c in 0..chunks {
                w.write_chunk_at_coords(i, &[c, 0], &[7; 4]).unwrap();
            }
        }
        w.flush_chunk_caches().unwrap();
        w.handle().flush().unwrap();
        leave(200);
        w.close().unwrap_err();
        for (name, chunks) in sets {
            let chunks = if name == "big" { 0 } else { chunks as usize };
            assert_eq!(read(&dir.file(), name), vec![7; chunks * 4], "{name}");
        }
    }

    /// A live flush publishes the datasets the file takes. Of the one it
    /// refuses a reader sees no more than before, until a flush writes it.
    #[test]
    fn a_live_flush_publishes_the_datasets_that_fit() {
        let dir = TmpDir::new("live");
        let mut w = SwmrWriter::create(&dir.file()).unwrap();
        let sets = [("a", 4), ("big", 8192), ("c", 4)];
        for (name, frame) in sets {
            w.create_streaming_dataset_chunked(name, u8_type(), &[frame], &[2, frame])
                .unwrap();
        }
        w.start_swmr().unwrap();
        let check = |frames: [u64; 3]| {
            let r = Hdf5Reader::open_swmr(&dir.file()).unwrap();
            for ((name, frame), n) in sets.into_iter().zip(frames) {
                assert_eq!(r.dataset_shape(name).unwrap(), [n, frame], "{name}");
                let want = vec![7; (n * frame) as usize];
                assert!(r.read_dataset_raw(name).unwrap() == want, "{name}");
            }
        };
        for (i, (_, frame)) in sets.into_iter().enumerate() {
            w.append_frame(i, &vec![7; frame as usize]).unwrap();
        }
        for _ in 0..2 {
            leave(200);
            w.flush().unwrap_err();
            check([1, 0, 1]);
        }
        w.append_frame(0, &[7; 4]).unwrap();
        w.append_frame(1, &[7; 8192]).unwrap_err();
        w.flush().unwrap_err();
        check([2, 0, 1]);
        unlimited();
        w.flush().unwrap();
        check([2, 1, 1]);
        w.close().unwrap();
        check([2, 1, 1]);
    }

    /// The frame that completes a band is written with it, and where the file
    /// refuses it the frame is neither kept nor counted, however often it is
    /// tried: before the band's first write and after one, in place and
    /// encoded whole.
    #[test]
    fn a_refused_append_keeps_no_frame_of_a_band() {
        const FRAME: usize = 8192;
        for (filtered, flushed) in [(false, false), (false, true), (true, false), (true, true)] {
            let dir = TmpDir::new("band_append");
            let mut w = SwmrWriter::create(&dir.file()).unwrap();
            let shape = [FRAME as u64 / 2];
            let chunk = [3, FRAME as u64 / 2];
            let u16_type = DatatypeMessage::u16_type();
            let i = match filtered {
                true => w.create_streaming_dataset_chunked_compressed(
                    "d",
                    u16_type,
                    &shape,
                    &chunk,
                    deflate(),
                ),
                false => w.create_streaming_dataset_chunked("d", u16_type, &shape, &chunk),
            }
            .unwrap();
            w.start_swmr().unwrap();
            let mut want = Vec::new();
            let mut append = |w: &mut SwmrWriter, seed: u64, taken: bool| {
                let frame = noise(seed, FRAME);
                assert_eq!(w.append_frame(i, &frame).is_ok(), taken, "frame {seed}");
                if taken {
                    want.extend(frame);
                }
                want.clone()
            };
            let label = format!("filtered {filtered}, flushed {flushed}");
            for seed in 0..5 {
                append(&mut w, seed, true);
            }
            if flushed {
                w.flush().unwrap();
            }
            leave(0);
            punch(0..u64::MAX);
            for seed in 5..25 {
                append(&mut w, seed, false);
            }
            unlimited();
            append(&mut w, 25, true);
            let taken = append(&mut w, 26, true);
            w.flush().unwrap();
            let live = Hdf5Reader::open_swmr(&dir.file()).unwrap();
            assert!(
                live.read_dataset_raw("d").unwrap() == taken,
                "{label}: live"
            );
            w.close().unwrap();
            assert!(read(&dir.file(), "d") == taken, "{label}: closed");
        }
    }

    /// A streaming session with frames buffered, before and after its start.
    #[test]
    fn a_refused_swmr_start_or_close_can_be_made_again() {
        const SETS: [(&str, u64); 3] = [("a", 4), ("big", 300), ("c", 40)];
        let dir = TmpDir::new("restart");
        let append = |w: &mut SwmrWriter, frame: u8| {
            for (i, (_, len)) in SETS.into_iter().enumerate() {
                w.append_frame(i, &vec![frame; len as usize])?;
            }
            IoResult::Ok(())
        };
        let check = |frames: u8, when: &str| {
            let r = Hdf5Reader::open_swmr(&dir.file()).unwrap_or_else(|e| panic!("{when}: {e}"));
            for (name, len) in SETS {
                let want: Vec<u8> = (1..=frames).flat_map(|f| vec![f; len as usize]).collect();
                assert!(
                    r.read_dataset_raw(name).unwrap() == want,
                    "{when}: {name} of {frames}"
                );
            }
        };
        let create = || {
            unlimited();
            let mut w = SwmrWriter::create(&dir.file()).unwrap();
            for (name, len) in SETS {
                w.create_streaming_dataset_chunked(name, u8_type(), &[len], &[2, len])
                    .unwrap();
            }
            for frame in 1..=3 {
                append(&mut w, frame).unwrap();
            }
            w
        };
        for room in 0.. {
            let when = format!("room for {room} blocks to start");
            let mut w = create();
            leave(room);
            let started = w.start_swmr();
            unlimited();
            if started.is_err() {
                w.start_swmr().unwrap_or_else(|e| panic!("{when}: {e}"));
            }
            check(3, &when);
            append(&mut w, 4).unwrap();
            append(&mut w, 5).unwrap();
            w.flush().unwrap();
            check(5, &when);
            w.close().unwrap();
            check(5, &when);
            if started.is_ok() {
                break;
            }

            let mut w = create();
            leave(room);
            w.start_swmr().unwrap_err();
            unlimited();
            w.close().unwrap_or_else(|e| panic!("{when}, closed: {e}"));
            check(3, &when);
        }
        for room in 0.. {
            let when = format!("room for {room} blocks to close");
            let live = || {
                let mut w = create();
                w.start_swmr().unwrap();
                append(&mut w, 4).unwrap();
                w.flush().unwrap();
                w.writer_mut()
                    .add_dataset_attribute(0, number("added", 1))
                    .unwrap();
                leave(room);
                let appended = append(&mut w, 5);
                (w, appended.is_ok())
            };
            let (mut w, appended) = live();
            if w.try_close().is_ok() {
                assert!(appended, "{when}");
                check(5, &when);
                break;
            }
            unlimited();
            w.try_close().unwrap_or_else(|e| panic!("{when}: {e}"));
            if appended {
                check(5, &when);
            }

            let (w, _) = live();
            w.close().unwrap_err();
            unlimited();
            let r = Hdf5Reader::open(&dir.file()).unwrap_or_else(|e| panic!("{when}: {e}"));
            for (name, len) in SETS {
                let got = r.read_dataset_raw(name).unwrap();
                let frames: Vec<_> = got.chunks(len as usize).map(|f| f[0]).collect();
                assert!(got
                    .chunks(len as usize)
                    .all(|f| f.iter().all(|&b| b == f[0])));
                // The last one not stored is there as the fill value.
                let known: [&[u8]; 3] = [&[1, 2, 3, 4], &[1, 2, 3, 4, 0], &[1, 2, 3, 4, 5]];
                assert!(known.contains(&&frames[..]), "{when}: {name}: {frames:?}");
            }
        }
    }

    /// A file that was readable stays so when the session that reopened it
    /// cannot start SWMR, and is given up or starts it later.
    #[test]
    fn a_refused_swmr_start_leaves_a_reopened_file_readable() {
        const FRAME: usize = 40;
        let dir = TmpDir::new("reopened");
        let made = dir.0.join("made");
        let mut w = SwmrWriter::create(&made).unwrap();
        for name in ["a", "b"] {
            w.create_streaming_dataset(name, u8_type(), &[FRAME as u64])
                .unwrap();
        }
        let append = |w: &mut SwmrWriter, frame: u8| {
            (0..2).for_each(|i| w.append_frame(i, &[frame; FRAME]).unwrap());
        };
        (1..=20).for_each(|frame| append(&mut w, frame));
        w.close().unwrap();

        let check = |known: &[u8], when: &str| {
            let r = Hdf5Reader::open_swmr(&dir.file()).unwrap_or_else(|e| panic!("{when}: {e}"));
            for name in ["a", "b"] {
                let got = r
                    .read_dataset_raw(name)
                    .unwrap_or_else(|e| panic!("{when}: {name}: {e}"));
                let frames = (got.len() / FRAME) as u8;
                assert!(known.contains(&frames), "{when}: {frames} of {name}");
                let want: Vec<u8> = (1..=frames).flat_map(|f| [f; FRAME]).collect();
                assert!(got == want, "{when}: {name}");
            }
        };
        for room in 0.. {
            let when = format!("room for {room} blocks");
            let reopen = || {
                unlimited();
                std::fs::copy(&made, dir.file()).unwrap();
                let mut w = SwmrWriter::open_append(&dir.file()).unwrap();
                (21..=60).for_each(|frame| append(&mut w, frame));
                w.writer_mut()
                    .add_dataset_attribute(0, number("added", 1))
                    .unwrap();
                leave(room);
                let started = w.start_swmr();
                (w, started)
            };
            let (mut w, started) = reopen();
            unlimited();
            if started.is_err() {
                w.start_swmr().unwrap_or_else(|e| panic!("{when}: {e}"));
            }
            check(&[60], &when);
            append(&mut w, 61);
            w.close().unwrap();
            check(&[61], &when);
            if started.is_ok() {
                assert!(room > 0);
                break;
            }

            let (w, _) = reopen();
            drop(w);
            unlimited();
            check(&[20, 60], &when);
        }
    }

    /// A chunk the disk refuses takes no room in the file.
    #[test]
    fn a_refused_chunk_gives_its_room_back() {
        let dir = TmpDir::new("room");
        let mut w = SwmrWriter::create(&dir.file()).unwrap();
        let i = w
            .create_streaming_dataset("frames", DatatypeMessage::u8_type(), &[16384])
            .unwrap();
        w.append_frame(i, &[1; 16384]).unwrap();
        leave(100);
        for _ in 0..50 {
            w.append_frame(i, &[2; 16384]).unwrap_err();
        }
        leave(10_000);
        w.append_frame(i, &[3; 16384]).unwrap();
        w.close().unwrap();
        let len = std::fs::metadata(dir.file()).unwrap().len();
        assert!(len < 3 * 16384, "the file is {len} bytes long");
        assert_eq!(
            read(&dir.file(), "frames"),
            [[1; 16384], [3; 16384]].concat()
        );
    }

    type Step = Box<dyn Fn(&Hdf5Writer) -> IoResult<()>>;

    #[derive(Default)]
    struct Steps(Vec<(String, Step)>);

    impl Steps {
        fn add(&mut self, name: &str, step: impl Fn(&Hdf5Writer) -> IoResult<()> + 'static) {
            self.0.push((name.into(), Box::new(step)));
        }

        /// Chunks 0..n of `dataset`, then half of them again with other bytes.
        fn chunks(&mut self, dataset: &'static str, n: u64, width: usize) {
            for (seed, c) in (0..n).chain((0..n).step_by(2)).enumerate() {
                self.add(&format!("chunk {c} of {dataset}"), move |w| {
                    w.write_chunk_at_coords(at(w, dataset), &[c], &noise(seed as u64, width))
                });
            }
        }
    }

    fn at(w: &Hdf5Writer, name: &str) -> usize {
        w.dataset_index(name).unwrap().unwrap()
    }

    /// Of another compressed length for each `seed`.
    fn noise(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed * 2 + 1;
        let vary = len as u64 * (seed % 5 + 1) / 6;
        (0..len as u64)
            .map(|i| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                if i < vary {
                    (x >> 40) as u8
                } else {
                    0
                }
            })
            .collect()
    }

    /// Make every write of every step the refused one in turn: the step
    /// answers with the error, and made again on a roomier disk it leaves the
    /// file it leaves when nothing was refused, byte for byte.
    fn check_steps(label: &str, create: fn(&Path) -> Hdf5Writer, steps: Steps) {
        check_steps_by(label, create, steps, |path| std::fs::read(path).unwrap());
    }

    /// [`check_steps`], but the files are the same when `view` says so and no
    /// refusal makes them longer.
    fn check_steps_by<T: PartialEq>(
        label: &str,
        create: fn(&Path) -> Hdf5Writer,
        Steps(steps): Steps,
        view: impl Fn(&Path) -> T,
    ) {
        let dir = TmpDir::new(label);
        let run = |refused: Option<(usize, usize)>| {
            let w = create(&dir.file());
            let mut held = true;
            for (s, (name, step)) in steps.iter().enumerate() {
                write_direct();
                if let Some((_, room)) = refused.filter(|&(at, _)| at == s) {
                    leave(room);
                    held = match step(&w) {
                        Ok(()) => true,
                        Err(crate::io::IoError::Io(e)) if e.kind() == ErrorKind::StorageFull => {
                            false
                        }
                        Err(e) => panic!("{name} with {room} blocks: {e}"),
                    };
                    unlimited();
                    write_direct();
                    if held {
                        continue;
                    }
                }
                step(&w).unwrap_or_else(|e| panic!("{name} after {refused:?}: {e}"));
            }
            w.close().unwrap();
            unlimited();
            let len = std::fs::metadata(dir.file()).unwrap().len();
            (held, len, view(&dir.file()))
        };
        let (_, want_len, want) = run(None);
        for (s, (name, _)) in steps.iter().enumerate() {
            for room in 0.. {
                let (held, len, got) = run(Some((s, room)));
                assert!(
                    len <= want_len,
                    "{label}: {name} refused after {room} blocks: {len} bytes, not {want_len}"
                );
                assert!(
                    got == want,
                    "{label}: {name} refused after {room} blocks changes the file"
                );
                if held {
                    break;
                }
            }
        }
    }

    const MAX: u64 = u64::MAX;

    fn u8_type() -> DatatypeMessage {
        DatatypeMessage::u8_type()
    }

    fn deflate() -> FilterPipeline {
        FilterPipeline::deflate(1)
    }

    fn latest(path: &Path) -> Hdf5Writer {
        let mut w = Hdf5Writer::create(path).unwrap();
        w.set_track_times(false);
        w
    }

    #[test]
    fn a_refused_step_leaves_nothing_behind_extensible_array() {
        let mut steps = Steps::default();
        steps.add("create ea", |w| {
            w.create_chunked_dataset("ea", u8_type(), &[4800], &[MAX], &[96])
                .map(drop)
        });
        steps.chunks("ea", 50, 96);
        steps.add("create eaf", |w| {
            w.create_chunked_dataset_with_pipeline(
                "eaf",
                u8_type(),
                &[4800],
                &[MAX],
                &[96],
                deflate(),
            )
            .map(drop)
        });
        steps.chunks("eaf", 50, 96);
        check_steps("ea", latest, steps);
    }

    /// The oldest format, whose chunks a version-1 B-tree indexes.
    fn classic(path: &Path) -> Hdf5Writer {
        let mut w = Hdf5Writer::create_with_options(
            path,
            FileCreateOptions {
                libver: Some(LibverBound::Earliest),
                ..Default::default()
            },
        )
        .unwrap();
        w.set_track_times(false);
        w
    }

    #[test]
    fn a_refused_step_leaves_nothing_behind_fixed_array() {
        let mut steps = Steps::default();
        steps.add("create fa", |w| {
            w.create_fixed_array_dataset("fa", u8_type(), &[1920], &[96])
                .map(drop)
        });
        steps.chunks("fa", 20, 96);
        steps.add("create faf", |w| {
            let (dims, chunk) = ([1920], [96]);
            w.create_fixed_array_dataset_with_pipeline("faf", u8_type(), &dims, &chunk, deflate())
                .map(drop)
        });
        steps.chunks("faf", 20, 96);
        // Of more than one page of 1024 elements.
        steps.add("create paged", |w| {
            w.create_fixed_array_dataset("paged", u8_type(), &[1100 * 8], &[8])
                .map(drop)
        });
        for c in [0, 1099, 0] {
            steps.add(&format!("chunk {c} of paged"), move |w| {
                w.write_chunk_at_coords(at(w, "paged"), &[c], &noise(c, 8))
            });
        }
        check_steps("fa", latest, steps);
    }

    #[test]
    fn a_refused_step_leaves_nothing_behind_btree_v2() {
        let mut steps = Steps::default();
        steps.add("create bt2", |w| {
            let (dims, max, chunk) = ([96, 30], [MAX, MAX], [96, 1]);
            w.create_btree_v2_dataset("bt2", u8_type(), &dims, &max, &chunk)
                .map(drop)
        });
        steps.add("create bt2f", |w| {
            let (dims, max, chunk) = ([96, 30], [MAX, MAX], [96, 1]);
            w.create_btree_v2_dataset_with_pipeline(
                "bt2f",
                u8_type(),
                &dims,
                &max,
                &chunk,
                deflate(),
            )
            .map(drop)
        });
        for name in ["bt2", "bt2f"] {
            for (seed, c) in (0..30).chain((0..30).step_by(2)).enumerate() {
                steps.add(&format!("chunk {c} of {name}"), move |w| {
                    w.write_chunk_at_coords(at(w, name), &[0, c], &noise(seed as u64, 96))
                });
                if c == 20 {
                    steps.add(&format!("flush {name}"), move |w| {
                        w.flush_dataset_no_sync(at(w, name))
                    });
                }
            }
        }
        check_steps("bt2", latest, steps);
    }

    #[test]
    fn a_refused_step_leaves_nothing_behind_btree_v1() {
        let mut steps = Steps::default();
        for name in ["bt1", "bt1f"] {
            steps.add(&format!("create {name}"), move |w| {
                let filter = (name == "bt1f").then(deflate);
                w.create_btree_v1_dataset(name, u8_type(), &[96 * 80], &[MAX], &[96], filter)
                    .map(drop)
            });
            steps.chunks(name, 80, 96);
            steps.add(&format!("flush {name}"), move |w| {
                w.flush_dataset_no_sync(at(w, name))
            });
        }
        check_steps("bt1", classic, steps);
    }

    #[test]
    fn a_refused_step_leaves_nothing_behind_one_block() {
        let mut steps = Steps::default();
        steps.add("create contiguous", |w| {
            w.create_dataset("contiguous", u8_type(), &[500]).map(drop)
        });
        for seed in 0..2 {
            steps.add("write contiguous", move |w| {
                w.write_dataset_raw(at(w, "contiguous"), &noise(seed, 500))
            });
        }
        steps.add("create sliced", |w| {
            w.create_dataset("sliced", u8_type(), &[500]).map(drop)
        });
        for start in [100, 0, 300] {
            steps.add("write sliced", move |w| {
                w.write_slice(at(w, "sliced"), &[start], &[200], &noise(start, 200))
            });
        }
        steps.add("create implicit", |w| {
            w.create_implicit_dataset("implicit", u8_type(), &[960], &[96])
                .map(drop)
        });
        steps.chunks("implicit", 10, 96);
        steps.add("create single", |w| {
            w.create_single_chunk_dataset("single", u8_type(), &[400], &[400])
                .map(drop)
        });
        steps.chunks("single", 1, 400);
        steps.add("create singlef", |w| {
            let dims = [400];
            w.create_single_chunk_dataset_with_pipeline(
                "singlef",
                u8_type(),
                &dims,
                &dims,
                deflate(),
            )
            .map(drop)
        });
        for seed in [0, 3, 1] {
            steps.add("write singlef", move |w| {
                w.write_chunk_at_coords(at(w, "singlef"), &[0], &noise(seed, 400))
            });
        }
        check_steps("block", latest, steps);
    }

    fn strings(seed: u64, n: usize) -> Vec<String> {
        (0..n)
            .map(|i| format!("{seed} {i} {}", "x".repeat((i * 37 + seed as usize) % 90)))
            .collect()
    }

    /// Strings that do not fit where [`strings`] were.
    fn longer(seed: u64, n: usize) -> Vec<String> {
        let mut strings = strings(seed, n);
        for s in &mut strings {
            s.push_str(&"y".repeat(100));
        }
        strings
    }

    fn strs(strings: &[String]) -> Vec<&str> {
        strings.iter().map(String::as_str).collect()
    }

    #[test]
    fn a_refused_step_leaves_nothing_behind_strings() {
        let mut steps = Steps::default();
        steps.add("create strings", |w| {
            w.create_vlen_string_dataset("strings", &strs(&strings(1, 70)), &[70], 1)
                .map(drop)
        });
        steps.add("create sequences", |w| {
            let items = [noise(1, 200), noise(2, 5000), noise(3, 7)];
            let items: Vec<&[u8]> = items.iter().map(Vec::as_slice).collect();
            w.create_vlen_sequence_dataset("sequences", u8_type(), &items)
                .map(drop)
        });
        steps.add("create appended", |w| {
            w.create_appendable_vlen_string_dataset("appended", 16, None)
                .map(drop)
        });
        for n in [5, 30, 1, 60] {
            steps.add(&format!("append {n}"), move |w| {
                w.append_vlen_strings(at(w, "appended"), &strs(&strings(n, n as usize)))
            });
        }
        steps.add("attribute", |w| {
            let target = AttrTarget::Dataset(at(w, "strings"));
            w.set_vlen_string_attribute(target, "note", &"n".repeat(300))
        });
        steps.add("replace", |w| {
            w.write_vlen_strings_slice(at(w, "strings"), 10, &strs(&strings(9, 40)))
        });
        // The order in which collections and chunks take a hole may differ.
        check_steps_by("strings", latest, steps, |path| {
            let r = Hdf5Reader::open(path).unwrap();
            ["strings", "appended"].map(|name| r.read_vlen_strings(name).unwrap())
        });
    }

    /// A move of the extent stores chunks: every new one of an
    /// early-allocated dataset, and each that a dataset filtering only whole
    /// chunks keeps in another form at the edge.
    #[test]
    fn a_refused_step_leaves_nothing_behind_extent() {
        let mut steps = Steps::default();
        steps.add("create early", |w| {
            w.create_chunked_dataset("early", u8_type(), &[10], &[MAX], &[96])
                .map(drop)
        });
        steps.add("allocate early", |w| {
            w.allocate_dataset_early(at(w, "early"))
        });
        steps.add("create edge", |w| {
            let (dims, max, chunk) = ([40, 40], [MAX, 400], [30, 30]);
            let edge = w.create_chunked_dataset_with_pipeline(
                "edge",
                u8_type(),
                &dims,
                &max,
                &chunk,
                deflate(),
            )?;
            w.set_dont_filter_partial_chunks(edge);
            Ok(())
        });
        for c in [[0, 0], [0, 1], [1, 0], [1, 1]] {
            steps.add(&format!("chunk {c:?}"), move |w| {
                w.write_chunk_at_coords(at(w, "edge"), &c, &noise(c[0] * 2 + c[1], 900))
            });
        }
        steps.add("create early edge", |w| {
            let (dims, max, chunk) = ([40, 40], [MAX, 400], [30, 30]);
            let kind = u8_type();
            let i = w.create_chunked_dataset_with_pipeline(
                "early edge",
                kind,
                &dims,
                &max,
                &chunk,
                deflate(),
            )?;
            w.set_dont_filter_partial_chunks(i);
            Ok(())
        });
        steps.add("allocate early edge", |w| {
            w.allocate_dataset_early(at(w, "early edge"))
        });
        for to in [700, 150, 400] {
            steps.add(&format!("early to {to}"), move |w| {
                w.set_dataset_extent(at(w, "early"), &[to])
            });
        }
        for to in [[60, 60], [70, 45], [30, 60], [90, 90]] {
            for name in ["edge", "early edge"] {
                steps.add(&format!("{name} to {to:?}"), move |w| {
                    w.set_dataset_extent(at(w, name), &to)
                });
            }
        }
        // The order in which chunks take a hole may differ.
        check_steps_by("extent", latest, steps, |path| {
            ["early", "edge", "early edge"].map(|name| read(path, name))
        });
    }

    type Create = fn(&Path) -> Hdf5Writer;
    type Define = fn(&Hdf5Writer) -> IoResult<usize>;

    /// The same nine chunks under the index that drops none.
    const IMPLICIT: (&str, Create, Define) = ("implicit", latest, |w| {
        w.create_implicit_dataset("d", u8_type(), &[90, 90], &[30, 30])
    });

    /// A 90 by 90 dataset "d" of nine chunks under each index that drops some.
    fn nine_chunks() -> [(&'static str, Create, Define); 4] {
        [
            ("extensible array", latest, |w| {
                let (dims, max, chunk) = ([90, 90], [MAX, 90], [30, 30]);
                w.create_chunked_dataset_with_pipeline(
                    "d",
                    u8_type(),
                    &dims,
                    &max,
                    &chunk,
                    deflate(),
                )
            }),
            ("fixed array", latest, |w| {
                let (dims, chunk) = ([90, 90], [30, 30]);
                w.create_fixed_array_dataset_with_pipeline("d", u8_type(), &dims, &chunk, deflate())
            }),
            ("btree v2", latest, |w| {
                let (dims, max, chunk) = ([90, 90], [MAX, MAX], [30, 30]);
                w.create_btree_v2_dataset_with_pipeline(
                    "d",
                    u8_type(),
                    &dims,
                    &max,
                    &chunk,
                    deflate(),
                )
            }),
            ("btree v1", classic, |w| {
                let (dims, max, chunk) = ([90, 90], [MAX, 90], [30, 30]);
                w.create_btree_v1_dataset("d", u8_type(), &dims, &max, &chunk, Some(deflate()))
            }),
        ]
    }

    /// What [`fill_nine_chunks`] writes at row `r`, column `c`.
    fn chunk_value(r: u64, c: u64) -> u8 {
        (r / 30 * 3 + c / 30 + 1) as u8
    }

    fn fill_nine_chunks(w: &Hdf5Writer, i: usize) {
        for (r, c) in (0..3).flat_map(|r| (0..3).map(move |c| (r, c))) {
            w.write_chunk_at_coords(i, &[r, c], &[chunk_value(r * 30, c * 30); 900])
                .unwrap();
        }
        w.flush_dataset(i).unwrap();
    }

    /// A shrink answered with an error shows each row the extent keeps as it
    /// was, not as fill, and made again it cuts what it was to cut.
    #[test]
    fn a_refused_shrink_shows_no_row_it_cut() {
        let mut refused = 0;
        for (kind, create, define) in nine_chunks().into_iter().chain([IMPLICIT]) {
            for skip_partial in [true, false] {
                if skip_partial && ["btree v1", "implicit"].contains(&kind) {
                    continue;
                }
                for to in [[45, 90], [45, 45], [90, 20], [60, 70]] {
                    for again in [false, true] {
                        for room in 0.. {
                            let what = format!(
                                "{kind}, {skip_partial}, to {to:?} with {room} blocks, {again}"
                            );
                            let dir = TmpDir::new("shrink");
                            let w = create(&dir.file());
                            let i = define(&w).unwrap();
                            if skip_partial {
                                w.set_dont_filter_partial_chunks(i);
                            }
                            fill_nine_chunks(&w, i);
                            write_direct();
                            leave(room);
                            let shrunk = w.set_dataset_extent(i, &to);
                            unlimited();
                            if again {
                                w.set_dataset_extent(i, &to).unwrap();
                                w.set_dataset_extent(i, &[90, 90]).unwrap();
                            }
                            w.close().unwrap();
                            let r = Hdf5Reader::open(&dir.file()).unwrap();
                            let dims = r.dataset_shape("d").unwrap();
                            let got = r.read_dataset_raw("d").unwrap();
                            for (at, &v) in got.iter().enumerate() {
                                let (r, c) = (at as u64 / dims[1], at as u64 % dims[1]);
                                let cut = again && (r >= to[0] || c >= to[1]);
                                let want = if cut { 0 } else { chunk_value(r, c) };
                                assert_eq!(v, want, "{what}: row {r}, column {c} of {dims:?}");
                            }
                            if shrunk.is_ok() {
                                assert_eq!(dims, if again { [90, 90] } else { to }, "{what}");
                                break;
                            }
                            refused += 1;
                        }
                    }
                }
            }
        }
        assert!(refused > 0);
    }

    /// What a refused shrink left in the chunks past the extent is gone before
    /// the extent, or a chunk written past it, gets there again.
    #[test]
    fn a_refused_shrink_is_finished_before_the_extent_grows() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Next {
            Again,
            Grow,
            Chunk,
            Reopen,
        }
        let mut refused = 0;
        let kinds = nine_chunks().into_iter().chain([IMPLICIT]);
        for ((kind, create, define), skip_partial) in kinds.flat_map(|k| [(k, false), (k, true)]) {
            if skip_partial && ["btree v1", "implicit"].contains(&kind) {
                continue;
            }
            for to in [[45, 90], [60, 90], [90, 20]] {
                for next in [Next::Again, Next::Grow, Next::Chunk, Next::Reopen] {
                    for room in 0.. {
                        let what = format!(
                            "{kind}, {skip_partial}, to {to:?} with {room} blocks, then {next:?}"
                        );
                        let dir = TmpDir::new("unfinished");
                        write_direct();
                        write_uncached();
                        let mut w = create(&dir.file());
                        let mut i = define(&w).unwrap();
                        if skip_partial {
                            w.set_dont_filter_partial_chunks(i);
                        }
                        fill_nine_chunks(&w, i);
                        leave(room);
                        // Every block is written anew.
                        punch(0..u64::MAX);
                        let shrunk = w.set_dataset_extent(i, &to);
                        DISK.set(None);
                        let mut kept = w.dataset_dims(i);
                        match next {
                            Next::Again => {
                                w.set_dataset_extent(i, &to).unwrap();
                                kept = to.to_vec();
                            }
                            Next::Grow => {}
                            Next::Chunk => {
                                let cell = w.ds(i);
                                let op = w.write_op(&cell, Writes::Elements).unwrap();
                                w.write_chunk_at_coords(i, &[2, 1], &[99; 900]).unwrap();
                                w.extend_dataset_inner(&op, &[90, 90]).unwrap();
                            }
                            Next::Reopen => {
                                w.close().unwrap();
                                w = Hdf5Writer::open_append(&dir.file()).unwrap();
                                i = at(&w, "d");
                            }
                        }
                        w.set_dataset_extent(i, &[90, 90]).unwrap();
                        w.close().unwrap();
                        let got = read(&dir.file(), "d");
                        for (at, &v) in got.iter().enumerate() {
                            let (r, c) = (at as u64 / 90, at as u64 % 90);
                            let want = if next == Next::Chunk && r >= 60 && (30..60).contains(&c) {
                                99
                            } else if r < kept[0] && c < kept[1] {
                                chunk_value(r, c)
                            } else {
                                0
                            };
                            assert_eq!(v, want, "{what}: row {r}, column {c}");
                        }
                        if shrunk.is_ok() {
                            break;
                        }
                        refused += 1;
                    }
                }
            }
        }
        assert!(refused > 0);
    }

    /// A grow the disk refuses takes back the chunks it stored, though it may
    /// first have the room for that in a later operation, or in the close.
    #[test]
    fn a_refused_grow_is_taken_back_before_anything_else() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Next {
            Again,
            Less,
            Chunk,
            Reopen,
        }
        let mut refused = 0;
        let forms = [(false, true), (true, false), (true, true)];
        let kinds = nine_chunks().into_iter().chain([IMPLICIT]);
        for ((kind, create, define), (skip_partial, early)) in
            kinds.flat_map(|k| forms.map(|form| (k, form)))
        {
            if skip_partial && ["btree v1", "implicit"].contains(&kind) {
                continue;
            }
            for next in [Next::Again, Next::Less, Next::Chunk, Next::Reopen] {
                for room in 0.. {
                    let what = format!(
                        "{kind}, skip partial {skip_partial}, early {early}, {room} blocks, \
                         then {next:?}"
                    );
                    let dir = TmpDir::new("grow");
                    write_direct();
                    write_uncached();
                    let mut w = create(&dir.file());
                    let mut i = define(&w).unwrap();
                    if skip_partial {
                        w.set_dont_filter_partial_chunks(i);
                    }
                    fill_nine_chunks(&w, i);
                    w.set_dataset_extent(i, &[45, 90]).unwrap();
                    if early {
                        w.allocate_dataset_early(i).unwrap();
                    }
                    w.flush_dataset(i).unwrap();
                    leave(room);
                    punch(0..u64::MAX);
                    let grown = w.set_dataset_extent(i, &[90, 90]);
                    DISK.set(None);
                    let kept = if grown.is_ok() { 90 } else { 45 };
                    assert_eq!(w.dataset_dims(i), [kept, 90], "{what}");
                    match next {
                        Next::Again => w.set_dataset_extent(i, &[90, 90]).unwrap(),
                        Next::Less => w.set_dataset_extent(i, &[75, 90]).unwrap(),
                        Next::Chunk => {
                            let cell = w.ds(i);
                            let op = w.write_op(&cell, Writes::Elements).unwrap();
                            w.write_chunk_at_coords(i, &[1, 1], &[99; 900]).unwrap();
                            w.extend_dataset_inner(&op, &[90, 90]).unwrap();
                        }
                        Next::Reopen => {
                            w.close().unwrap();
                            w = Hdf5Writer::open_append(&dir.file()).unwrap();
                            i = at(&w, "d");
                            w.set_dataset_extent(i, &[90, 90]).unwrap();
                        }
                    }
                    w.close().unwrap();
                    for (at, &v) in read(&dir.file(), "d").iter().enumerate() {
                        let (r, c) = (at as u64 / 90, at as u64 % 90);
                        let want = if next == Next::Chunk
                            && (30..60).contains(&r)
                            && (30..60).contains(&c)
                        {
                            99
                        } else if r < 45 {
                            chunk_value(r, c)
                        } else {
                            0
                        };
                        assert_eq!(v, want, "{what}: row {r}, column {c}");
                    }
                    if grown.is_ok() {
                        break;
                    }
                    refused += 1;
                }
            }
        }
        assert!(refused > 0);
    }

    /// Strings a refused write took out of the heap read as empty, never as
    /// an object that is gone, though the nulls may first have the room for
    /// that in the close: of a chunk no cache holds, and of an append.
    #[test]
    fn a_refused_write_of_strings_names_no_string_it_removed() {
        let old = strings(1, 200);
        let new = strings(2, 100);
        let (mut refused, mut taken) = (0, 0);
        for (uncached, append) in [(true, false), (false, false), (false, true)] {
            for room in 0.. {
                let what = format!("uncached {uncached}, append {append}, {room} blocks");
                let dir = TmpDir::new("strings");
                unlimited();
                write_direct();
                if uncached {
                    write_uncached();
                }
                let w = latest(&dir.file());
                let i =
                    (w.create_appendable_vlen_string_dataset("d", 64, Some(deflate()))).unwrap();
                w.append_vlen_strings(i, &strs(&old)).unwrap();
                w.flush_dataset(i).unwrap();
                leave(room);
                let wrote = if append {
                    w.append_vlen_strings(i, &strs(&new))
                } else {
                    w.write_vlen_strings_slice(i, 50, &strs(&new))
                };
                DISK.set(None);
                w.close().unwrap();
                let r = Hdf5Reader::open(&dir.file()).unwrap();
                let got = (r.read_vlen_strings("d")).unwrap_or_else(|e| panic!("{what}: {e}"));
                let mut want = old.clone();
                if wrote.is_ok() {
                    if append {
                        want.extend(new.clone());
                    } else {
                        want.splice(50..150, new.clone());
                    }
                    assert!(got == want, "{what}");
                    break;
                }
                refused += 1;
                want.resize(got.len(), String::new());
                for (at, got) in got.iter().enumerate() {
                    let replaced = !append && (50..150).contains(&at);
                    let new = replaced && *got == new[at - 50];
                    taken += usize::from(new);
                    assert!(*got == want[at] || new, "{what}: {at} is {got:?}");
                }
            }
        }
        assert!(refused > 0, "{taken}");
    }

    /// The objects a refused write of strings left are nobody else's: what is
    /// written after it stays, and so do the strings.
    #[test]
    fn a_write_after_a_refused_one_of_strings_takes_no_place_in_use() {
        let mut refused = 0;
        for uncached in [true, false] {
            for room in 0.. {
                let what = format!("uncached {uncached}, {room} blocks");
                let dir = TmpDir::new("strings-again");
                unlimited();
                write_direct();
                if uncached {
                    write_uncached();
                }
                let (a, b, c) = (strings(1, 100), longer(2, 50), longer(3, 50));
                let w = latest(&dir.file());
                let make = |name| {
                    let i = (w.create_appendable_vlen_string_dataset(name, 64, Some(deflate())))
                        .unwrap();
                    w.append_vlen_strings(i, &strs(&a)).unwrap();
                    w.flush_dataset(i).unwrap();
                    i
                };
                let (d, e) = (make("d"), make("e"));
                leave(room);
                let wrote = w.write_vlen_strings_slice(d, 25, &strs(&b));
                DISK.set(None);
                w.write_vlen_strings_slice(e, 0, &strs(&c)).unwrap();
                w.write_vlen_strings_slice(d, 25, &strs(&c)).unwrap();
                w.write_vlen_strings_slice(d, 50, &strs(&b)).unwrap();
                w.write_vlen_strings_slice(e, 50, &strs(&b)).unwrap();
                w.close().unwrap();
                let r = Hdf5Reader::open(&dir.file()).unwrap();
                let read =
                    |name| (r.read_vlen_strings(name)).unwrap_or_else(|e| panic!("{what}: {e}"));
                let want = [&a[..25], &c[..25], &b[..]].concat();
                assert!(read("d") == want, "{what}");
                assert!(read("e") == [&c[..], &b[..]].concat(), "{what}");
                if wrote.is_ok() {
                    break;
                }
                refused += 1;
            }
        }
        assert!(refused > 0);
    }

    /// Strings a session replaces, in a dataset or an attribute, read as the
    /// old ones or the new ones after a close the disk refuses.
    #[test]
    fn a_refused_close_leaves_replaced_strings_readable() {
        let (old, new) = (strings(1, 90), longer(2, 90));
        let mut refused = 0;
        for (kind, create) in [("classic", classic as Create), ("latest", latest)] {
            for contiguous in [false, true] {
                for flush in [false, true] {
                    for room in 0.. {
                        let what = format!("{kind} {contiguous} {flush}, {room} blocks");
                        let dir = TmpDir::new("strings-close");
                        unlimited();
                        write_direct();
                        let mut w = create(&dir.file());
                        if contiguous {
                            w.create_vlen_string_dataset("d", &strs(&old), &[90], 1)
                                .unwrap();
                        } else {
                            let i =
                                (w.create_appendable_vlen_string_dataset("d", 64, Some(deflate())))
                                    .unwrap();
                            w.append_vlen_strings(i, &strs(&old)).unwrap();
                        }
                        w.set_vlen_string_attribute(AttrTarget::Root, "a", &old[0])
                            .unwrap();
                        w.set_vlen_string_attribute(AttrTarget::Root, "gone", &old[1])
                            .unwrap();
                        w.set_vlen_string_attribute(AttrTarget::Root, "text", &old[2])
                            .unwrap();
                        w.close_in_place(false).unwrap();
                        drop(w);

                        let mut w = Hdf5Writer::open_append(&dir.file()).unwrap();
                        let i = at(&w, "d");
                        leave(room);
                        let wrote = w
                            .write_vlen_strings_slice(i, 0, &strs(&new))
                            .and(w.set_vlen_string_attribute(AttrTarget::Root, "a", &new[0]))
                            .and(w.set_vlen_string_attribute(AttrTarget::Root, "gone", &new[1]))
                            .and(w.set_attribute(AttrTarget::Root, number("text", 5)))
                            .and(if flush { w.flush_dataset(i) } else { Ok(()) });
                        let closed = wrote.and(w.close_in_place(false));
                        drop(w);
                        DISK.set(None);
                        let r = Hdf5Reader::open(&dir.file()).unwrap();
                        let got = r
                            .read_vlen_strings("d")
                            .unwrap_or_else(|e| panic!("{what}: {e}"));
                        let attr = |name| {
                            let a = (r.root_attr(name))
                                .unwrap_or_else(|e| panic!("{what}: {name}: {e}"));
                            a.string_value()
                                .unwrap_or_else(|e| panic!("{what}: {name}: {e}"))
                        };
                        let (a, gone) = (attr("a"), attr("gone"));
                        let text = r.root_attr("text").unwrap();
                        if text.message().data[..] != [5] {
                            assert!(closed.is_err(), "{what}");
                            assert_eq!(attr("text"), old[2], "{what}");
                        }
                        if closed.is_ok() {
                            assert!(got == new && a == new[0] && gone == new[1], "{what}");
                            break;
                        }
                        refused += 1;
                        assert_eq!(got.len(), 90, "{what}");
                        for (at, got) in got.iter().enumerate() {
                            assert!(
                                *got == old[at] || *got == new[at],
                                "{what}: {at} is {got:?}"
                            );
                        }
                        assert!(a == old[0] || a == new[0], "{what}: {a}");
                        assert!(gone == old[1] || gone == new[1], "{what}: {gone}");
                    }
                }
            }
        }
        assert!(refused > 0);
    }

    /// What it was to put on disk may be lost: no write goes over what an
    /// earlier sync did.
    #[test]
    fn after_a_failed_sync_no_synced_byte_is_rewritten() {
        let dir = TmpDir::new("fsync-order");
        let mut h = FileHandle::create(&dir.file()).unwrap();
        h.write_at(0, &[1; 16384]).unwrap();
        h.order_writes().unwrap();
        h.write_at(16384, &[2; 64]).unwrap();
        fail_sync_after(0);
        h.sync_data().unwrap_err();
        unlimited();
        for _ in 0..2 {
            h.write_at(8192, &[3; 64]).unwrap_err();
            h.sync_all().unwrap_err();
        }
        assert!(std::fs::read(dir.file()).unwrap()[..16384] == [1; 16384]);
    }

    type SyncOf = fn(&FileHandle) -> std::io::Result<()>;
    const SYNCS_OF: [(&str, SyncOf); 4] = [
        ("sync_data", FileHandle::sync_data),
        ("sync_all", FileHandle::sync_all),
        ("sync_len", |h| h.sync_len(h.file_size()?)),
        ("barrier", |h| h.barrier()),
    ];

    /// For every pair of syncs, without and with ordered writes: a file, the
    /// sync that begins first, the one that begins while it runs, whether they
    /// can run at once, and a name.
    fn for_two_syncs(name: &str, f: impl Fn(&Arc<FileHandle>, SyncOf, SyncOf, bool, &str)) {
        let dir = TmpDir::new(name);
        for ordered in [false, true] {
            let syncs = &SYNCS_OF[..if ordered { 4 } else { 3 }];
            for (first, a) in syncs {
                for (second, b) in syncs {
                    let mut h = FileHandle::create(&dir.file()).unwrap();
                    h.write_at(0, &[1; 16384]).unwrap();
                    if ordered {
                        h.order_writes().unwrap();
                        h.write_at(16384, &[2; 64]).unwrap();
                    }
                    let when = format!("{second} during {first}, ordered {ordered}");
                    let one_byte = (*first == "sync_len") != (*second == "sync_len");
                    let apart = SYNCS_A_BYTE && !ordered && one_byte;
                    f(&Arc::new(h), *a, *b, apart, &when);
                }
            }
        }
    }

    const A_WHILE: Duration = Duration::from_millis(100);

    /// The kernel tells one of two syncs that run at once. A synced byte and
    /// a sync of the file are each told: one may succeed before the other fails.
    #[test]
    fn a_sync_begun_during_one_that_fails_fails() {
        for_two_syncs("two-syncs", |h, first, second, apart, when| {
            let (told, tells) = mpsc::channel();
            let ended_during = Rc::new(Cell::new(false));
            let (other, sees) = (Arc::clone(h), Rc::clone(&ended_during));
            during_next_sync(move || {
                let (ended, ends) = mpsc::channel();
                std::thread::spawn(move || {
                    let synced = second(&other);
                    let _ = ended.send(());
                    told.send(synced).unwrap();
                });
                sees.set(ends.recv_timeout(A_WHILE).is_ok());
            });
            fail_sync_after(0);
            first(h).expect_err(when);
            let synced = tells.recv().unwrap();
            assert!(synced.is_err() || apart && ended_during.get(), "{when}");
            h.sync_data().expect_err(when);
        });
    }

    #[test]
    fn a_sync_does_not_succeed_after_one_begun_during_it_failed() {
        for_two_syncs("two-syncs-2", |h, first, second, _, when| {
            let (told, tells) = mpsc::channel();
            let (ended, ends) = mpsc::channel();
            let ended_during = Rc::new(Cell::new(false));
            let (other, sees) = (Arc::clone(h), Rc::clone(&ended_during));
            during_next_sync(move || {
                std::thread::spawn(move || {
                    fail_sync_after(0);
                    let failed = second(&other);
                    let _ = ended.send(());
                    told.send(failed).unwrap();
                });
                sees.set(ends.recv_timeout(A_WHILE).is_ok());
            });
            let synced = first(h);
            // A barrier with nothing left to sync makes none that could fail.
            let failed = tells.recv().unwrap().is_err();
            assert!(!(failed && ended_during.get()) || synced.is_err(), "{when}");
            assert_eq!(h.sync_data().is_err(), failed, "{when}");
        });
    }

    /// Nor does one that has the disk keep the file longer first.
    #[test]
    fn a_write_out_of_order_waits_for_no_sync() {
        let dir = TmpDir::new("write-during-sync");
        for (name, sync) in &SYNCS_OF[..2] {
            let h = Arc::new(FileHandle::create(&dir.file()).unwrap());
            h.write_at(0, &[1; 16384]).unwrap();
            let (started, starts) = mpsc::channel();
            let (wrote, writes) = mpsc::channel();
            let syncing = Arc::clone(&h);
            let syncing = std::thread::spawn(move || {
                during_next_sync(move || {
                    started.send(()).unwrap();
                    writes.recv_timeout(Duration::from_secs(5)).unwrap();
                });
                sync(&syncing).unwrap();
            });
            starts.recv().unwrap();
            if SYNCS_A_BYTE {
                h.sync_len(32768).unwrap();
            }
            h.write_at(4096, &[3; 4096]).unwrap();
            h.flush().unwrap();
            let _ = wrote.send(());
            syncing.join().expect(name);
        }
    }

    /// How many syncs reach the disk when `asked` are asked for, all while
    /// `first` runs, after a write each if that is said. The first of `asked`
    /// to run fails if `fails`; how each ended is returned.
    fn syncs_for(
        ordered: bool,
        first: SyncOf,
        asked: &[SyncOf],
        writes_too: bool,
        fails: bool,
    ) -> (usize, Vec<bool>) {
        let dir = TmpDir::new("shared-sync");
        let mut h = FileHandle::create(&dir.file()).unwrap();
        h.write_at(0, &[1; 16384]).unwrap();
        if ordered {
            h.order_writes().unwrap();
            h.write_at(16384, &[2; 64]).unwrap();
        }
        let h = Arc::new(h);
        let ran = Arc::new(AtomicUsize::new(0));
        let (tell, told) = mpsc::channel();
        let (other, asked, count) = (Arc::clone(&h), asked.to_vec(), Arc::clone(&ran));
        let threads = asked.len();
        during_next_sync(move || {
            for f in asked {
                let (h, tell, count) = (Arc::clone(&other), tell.clone(), Arc::clone(&count));
                std::thread::spawn(move || {
                    if fails {
                        fail_sync_after(0);
                    }
                    during_next_sync(move || {
                        count.fetch_add(1, Ordering::SeqCst);
                    });
                    // Ordered, this waits for the sync under way.
                    let wrote = !writes_too || h.write_at(20480, &[3; 64]).is_ok();
                    tell.send(wrote && f(&h).is_ok()).unwrap();
                });
            }
            std::thread::sleep(A_WHILE);
        });
        first(&h).unwrap();
        let ended = (0..threads)
            .map(|_| told.recv_timeout(Duration::from_secs(60)).unwrap())
            .collect();
        let ran = ran.load(Ordering::SeqCst);
        (ran, ended)
    }

    #[test]
    fn syncs_that_wait_share_the_next_one() {
        let (data, all): (SyncOf, SyncOf) = (FileHandle::sync_data, FileHandle::sync_all);
        for ordered in [false, true] {
            // What runs began before they asked: one more does for them all.
            assert_eq!(
                syncs_for(ordered, all, &[data; 6], false, false),
                (1, vec![true; 6])
            );
            assert_eq!(
                syncs_for(ordered, all, &[all; 6], false, false),
                (1, vec![true; 6])
            );
            // One that fails fails them all, and none runs after it.
            assert_eq!(
                syncs_for(ordered, all, &[data; 6], false, true),
                (1, vec![false; 6])
            );
        }
        assert_eq!(
            syncs_for(false, data, &[data; 6], true, false),
            (1, vec![true; 6])
        );
    }

    /// Whose write came after the sync it waited for had begun is not on disk
    /// by that one.
    #[test]
    fn a_sync_takes_no_earlier_one_for_its_own() {
        let dir = TmpDir::new("own-sync");
        for ordered in [false, true] {
            let mut h = FileHandle::create(&dir.file()).unwrap();
            h.write_at(0, &[1; 16384]).unwrap();
            if ordered {
                h.order_writes().unwrap();
            }
            let count = |sync: SyncOf| {
                let ran = Rc::new(Cell::new(false));
                let sees = Rc::clone(&ran);
                during_next_sync(move || sees.set(true));
                sync(&h).unwrap();
                DURING_SYNC.take();
                ran.get()
            };
            for sync in [FileHandle::sync_data, FileHandle::sync_all] {
                h.write_at(16384, &[2; 64]).unwrap();
                assert!(count(sync), "ordered {ordered}");
                assert!(count(sync), "ordered {ordered}");
            }
        }
    }

    #[test]
    fn writes_and_syncs_of_every_kind_at_once_all_end() {
        let dir = TmpDir::new("syncs-at-once");
        for ordered in [false, true] {
            let mut h = FileHandle::create(&dir.file()).unwrap();
            h.write_at(0, &[1; 16384]).unwrap();
            if ordered {
                h.order_writes().unwrap();
            }
            let h = Arc::new(h);
            let (ended, ends) = mpsc::channel();
            let writes: [SyncOf; 2] = [
                |h| h.write_at(4096, &[2; 4096]),
                |h| h.write_at(h.file_size()?, &[3; 64]),
            ];
            for f in SYNCS_OF.iter().map(|(_, f)| *f).chain(writes) {
                let (h, ended) = (Arc::clone(&h), ended.clone());
                std::thread::spawn(move || {
                    let done = (0..300).try_for_each(|_| f(&h));
                    ended.send(done).unwrap();
                });
            }
            for _ in 0..SYNCS_OF.len() + writes.len() {
                ends.recv_timeout(Duration::from_secs(60)).unwrap().unwrap();
            }
        }
    }

    /// The kernel tells of a failed `fsync` once. The writer tells of it at
    /// every close from then on, whenever in the session it came, and the file
    /// is the next writer's.
    #[test]
    fn a_failed_fsync_fails_every_later_close() {
        let dir = TmpDir::new("fsync");
        for live in [false, true] {
            let mut failed = 0;
            for syncs in 0.. {
                let when = format!("live {live}, {syncs} syncs");
                unlimited();
                let mut w = SwmrWriter::create(&dir.file()).unwrap();
                w.create_streaming_dataset("d", u8_type(), &[40]).unwrap();
                w.append_frame(0, &[1; 40]).unwrap();
                fail_sync_after(syncs);
                let mut session = || {
                    if live {
                        w.start_swmr()?;
                    }
                    w.append_frame(0, &[2; 40])?;
                    w.flush()?;
                    w.append_frame(0, &[3; 40])
                };
                let told = session();
                let closed = w.try_close();
                if SYNCS.get().is_some() {
                    told.and(closed).unwrap();
                    break;
                }
                failed += 1;
                let next = H5File::open_rw(dir.file()).unwrap();
                let d = next
                    .new_dataset::<u8>()
                    .shape([500])
                    .create("next")
                    .unwrap();
                d.write_raw(&[7u8; 500]).unwrap();
                drop(d);
                next.close().unwrap();
                let left = std::fs::read(dir.file()).unwrap();
                for closed in [closed, w.try_close(), w.start_swmr(), w.try_close()] {
                    let e = closed.expect_err(&when).to_string();
                    assert!(e.contains("the fsync failed"), "{when}: {e}");
                }
                assert!(w.enter().is_err(), "{when}");
                drop(w);
                assert!(std::fs::read(dir.file()).unwrap() == left, "{when}");
                let frames = read(&dir.file(), "d");
                assert!(frames[..40] == [1; 40], "{when}");
                assert!(frames[40..] == [[2; 40], [3; 40]].concat()[..frames.len() - 40]);
                assert_eq!(read(&dir.file(), "next"), [7; 500]);
            }
            assert!(failed > usize::from(live), "live {live}: {failed}");
        }
    }

    /// A dataset handle alive over a refused close does not keep the file: the
    /// next writer has it, and what the first still held stays out of it.
    #[test]
    fn a_refused_close_lets_the_file_go_with_a_handle_alive() {
        let dir = TmpDir::new("handle");
        let closes: [fn(H5File) -> crate::Result<()>; 2] = [H5File::close, H5File::close_no_sync];
        for (existed, close) in [false, true]
            .into_iter()
            .flat_map(|e| closes.map(|c| (e, c)))
        {
            let mut refused = 0;
            for room in 0.. {
                let when = format!("existed {existed}, room {room}");
                unlimited();
                let _ = std::fs::remove_file(dir.file());
                if existed {
                    let f = H5File::create(dir.file()).unwrap();
                    let d = f.new_dataset::<u8>().shape([40]).create("old").unwrap();
                    d.write_raw(&[7u8; 40]).unwrap();
                    f.close().unwrap();
                }
                let f = match existed {
                    true => H5File::open_rw(dir.file()),
                    false => H5File::create(dir.file()),
                }
                .unwrap();
                let d = f
                    .new_dataset::<u8>()
                    .shape([0, 100])
                    .chunk(&[8, 100])
                    .max_shape(&[None, Some(100)])
                    .create("d")
                    .unwrap();
                d.extend(&[10, 100]).unwrap();
                leave(room);
                let told = d.write_slice(&[0, 0], &[10, 100], &[5u8; 1000]);
                let closed = close(f);
                unlimited();
                match (told, closed) {
                    (Ok(()), Ok(())) => break,
                    // What the write was refused, the close does not owe.
                    (Err(_), Ok(())) => continue,
                    (_, Err(_)) => refused += 1,
                }
                let locked =
                    |e: crate::Hdf5Error| assert!(!e.to_string().contains("lock"), "{when}: {e}");
                let _ = H5File::open(dir.file()).map_err(locked);
                match H5File::open_rw(dir.file()) {
                    Ok(_) => {}
                    Err(e) if existed => panic!("{when}: {e}"),
                    Err(e) => locked(e),
                }
                let next = H5File::create(dir.file()).unwrap_or_else(|e| panic!("{when}: {e}"));
                let n = next
                    .new_dataset::<u8>()
                    .shape([9000])
                    .create("next")
                    .unwrap();
                n.write_raw(&[9u8; 9000]).unwrap();
                next.close().unwrap();
                let left = std::fs::read(dir.file()).unwrap();
                assert!(
                    d.write_slice(&[0, 0], &[1, 100], &[6u8; 100]).is_err(),
                    "{when}"
                );
                drop(d);
                assert!(std::fs::read(dir.file()).unwrap() == left, "{when}");
            }
            assert!(refused > 20, "existed {existed}: {refused}");
        }
    }

    /// A writer that has closed its file leaves it alone, to the next one.
    #[test]
    fn a_closed_writer_starts_no_swmr() {
        let dir = TmpDir::new("closed");
        let mut w = SwmrWriter::create(&dir.file()).unwrap();
        w.create_streaming_dataset("d", u8_type(), &[40]).unwrap();
        w.append_frame(0, &[1; 40]).unwrap();
        w.try_close().unwrap();
        let next = Hdf5Writer::open_append(&dir.file()).unwrap();
        let i = next.create_dataset("next", u8_type(), &[9000]).unwrap();
        next.write_dataset_raw(i, &noise(1, 9000)).unwrap();
        next.close().unwrap();
        let left = std::fs::read(dir.file()).unwrap();
        w.start_swmr().unwrap_err();
        w.writer_mut().finalize_for_swmr().unwrap_err();
        w.try_close().unwrap();
        drop(w);
        assert!(std::fs::read(dir.file()).unwrap() == left);
    }

    /// The chunks an index in the file names stay where they are until it is
    /// written again, also when no header names that index before the close
    /// that refuses its next copy.
    #[test]
    fn a_refused_index_names_no_chunk_of_another_dataset() {
        let define = |w: &mut Hdf5Writer, name: &str| {
            let (dims, chunk) = ([40, 96], [1, 96]);
            w.create_btree_v2_dataset_with_pipeline(
                name,
                u8_type(),
                &dims,
                &[MAX, MAX],
                &chunk,
                deflate(),
            )
        };
        let mut refused = 0;
        for room in (0..60).step_by(4) {
            let dir = TmpDir::new("index-foreign");
            let path = dir.file();
            let mut w = latest(&path);
            for name in ["d", "other"] {
                define(&mut w, name).unwrap();
            }
            w.close().unwrap();

            write_direct();
            write_uncached();
            let mut w = Hdf5Writer::open_append(&path).unwrap();
            let (d, other) = (at(&w, "d"), at(&w, "other"));
            for c in 0..40 {
                w.write_chunk_at_coords(d, &[c, 0], &noise(1, 96)).unwrap();
            }
            w.flush_dataset(d).unwrap();
            w.set_dataset_extent(d, &[20, 96]).unwrap();
            for c in 0..40 {
                // As long as the first ones of "d".
                w.write_chunk_at_coords(other, &[c, 0], &noise(6, 96))
                    .unwrap();
            }
            // The index takes more nodes than it has.
            w.set_dataset_extent(d, &[400, 96]).unwrap();
            for c in 40..400 {
                w.write_chunk_at_coords(d, &[c, 0], &noise(1, 96)).unwrap();
            }
            leave(room);
            refused += usize::from(w.close_in_place(false).is_err());
            drop(w);
            unlimited();

            let own = [vec![0; 96], noise(1, 96)];
            let rows = read(&path, "d");
            assert!(rows.chunks(96).all(|row| own.contains(&row.to_vec())));
        }
        assert!(refused > 0);
    }

    /// Where the disk refuses the index that names the chunks a session wrote
    /// anew, the file still names the old ones: no later session takes their
    /// place.
    #[test]
    fn a_refused_index_leaves_the_chunks_it_replaces_to_nobody() {
        // Of another stored size each time, so that none is written in place.
        let bytes = |c: u64, session: u64| {
            let mut bytes = noise(2 * c + session, 96);
            bytes[(8 + (c * 13 + session * 29) % 80) as usize..].fill(7);
            bytes
        };
        let create = |path: &Path| {
            let options = FileCreateOptions {
                file_space: FileSpaceConfig::new(FileSpaceStrategy::FsmAggr, true, 1),
                ..Default::default()
            };
            Hdf5Writer::create_with_options(path, options).unwrap()
        };
        let defines: [(&str, Define); 3] = [
            ("extensible array", |w| {
                w.create_chunked_dataset_with_pipeline(
                    "d",
                    u8_type(),
                    &[40, 96],
                    &[MAX, 96],
                    &[1, 96],
                    deflate(),
                )
            }),
            ("fixed array", |w| {
                w.create_fixed_array_dataset_with_pipeline(
                    "d",
                    u8_type(),
                    &[40, 96],
                    &[1, 96],
                    deflate(),
                )
            }),
            ("btree v2", |w| {
                w.create_btree_v2_dataset_with_pipeline(
                    "d",
                    u8_type(),
                    &[40, 96],
                    &[MAX, MAX],
                    &[1, 96],
                    deflate(),
                )
            }),
        ];
        for (kind, define, anew) in defines
            .iter()
            .flat_map(|&(k, d)| [(k, d, false), (k, d, true)])
        {
            for room in 0.. {
                let what = format!("{kind}, each block anew: {anew}, {room} blocks");
                let dir = TmpDir::new("replaced");
                unlimited();
                let w = create(&dir.file());
                let i = define(&w).unwrap();
                for c in 0..40 {
                    w.write_chunk_at_coords(i, &[c, 0], &bytes(c, 0)).unwrap();
                }
                w.close().unwrap();
                let mut w = Hdf5Writer::open_append(&dir.file()).unwrap();
                for c in 0..30 {
                    w.write_chunk_at_coords(i, &[c, 0], &bytes(c, 1)).unwrap();
                }
                leave(room);
                if anew {
                    punch(0..u64::MAX);
                }
                write_direct();
                let closed = w.close_in_place(false);
                drop(w);
                unlimited();
                let w = Hdf5Writer::open_append(&dir.file()).unwrap();
                for k in 0..60 {
                    let i = w
                        .create_dataset(&format!("later {k}"), u8_type(), &[60])
                        .unwrap();
                    w.write_dataset_raw(i, &[77; 60]).unwrap();
                }
                w.close().unwrap();
                let got = read(&dir.file(), "d");
                assert_eq!(got.len(), 40 * 96, "{what}");
                for (c, got) in (0..).zip(got.chunks(96)) {
                    let new = c < 30 && got == bytes(c, 1);
                    let old = (c >= 30 || closed.is_err()) && got == bytes(c, 0);
                    assert!(new || old, "{what}, {closed:?}: chunk {c}");
                }
                if closed.is_ok() {
                    assert!(room > 0, "{what}");
                    break;
                }
            }
        }
    }

    /// Replacing the strings of a file over and over keeps it at the size of
    /// three generations of them, with more of them than a collection has
    /// indices for, and with no flush in between.
    #[test]
    fn strings_replaced_over_and_over_keep_the_file_flat() {
        for (count, rounds) in [(300usize, 200), (40_000, 6)] {
            let dir = TmpDir::new("strings-flat");
            unlimited();
            let w = latest(&dir.file());
            let i = (w.create_appendable_vlen_string_dataset("d", 4096, None)).unwrap();
            w.append_vlen_strings(i, &strs(&strings(1, count))).unwrap();
            w.flush_dataset(i).unwrap();
            let once: usize = strings(1, count).iter().map(|s| s.len() + 40).sum();
            for round in 0..rounds {
                w.write_vlen_strings_slice(i, 0, &strs(&strings(round, count)))
                    .unwrap();
            }
            w.close().unwrap();
            let size = std::fs::metadata(dir.file()).unwrap().len() as usize;
            assert!(size < 4 * once + (256 << 10), "{count}: {size} for {once}");
            let r = Hdf5Reader::open(&dir.file()).unwrap();
            assert!(r.read_vlen_strings("d").unwrap() == strings(rounds - 1, count));
        }
    }

    /// A read that fails refuses the shrink with nothing changed, or breaks it
    /// off, and it is finished as one the disk had no room for.
    #[test]
    fn a_shrink_a_read_failed_is_finished_before_the_extent_grows() {
        for uncached in [false, true] {
            for (kind, create, define) in nine_chunks() {
                let (mut refused, mut broken) = (0, 0);
                for reads in 0.. {
                    let what = format!("{kind}, uncached: {uncached}, {reads} reads");
                    let dir = TmpDir::new("failed-read");
                    write_direct();
                    let mut w = create(&dir.file());
                    let mut i = define(&w).unwrap();
                    fill_nine_chunks(&w, i);
                    w.close().unwrap();
                    if uncached {
                        write_uncached();
                    }
                    w = Hdf5Writer::open_append(&dir.file()).unwrap();
                    i = at(&w, "d");
                    leave_reads(reads);
                    let shrunk = w.set_dataset_extent(i, &[45, 90]);
                    let kept = w.dataset_dims(i)[0];
                    if shrunk.is_err() {
                        let again = w.set_dataset_extent(i, &[90, 90]);
                        assert_eq!(again.is_ok(), kept == 90, "{what}");
                    }
                    READS.set(None);
                    w.set_dataset_extent(i, &[90, 90]).unwrap();
                    w.close().unwrap();
                    for (at, &v) in read(&dir.file(), "d").iter().enumerate() {
                        let (r, c) = (at as u64 / 90, at as u64 % 90);
                        let want = if r < kept { chunk_value(r, c) } else { 0 };
                        assert_eq!(v, want, "{what}: row {r}, column {c}");
                    }
                    if shrunk.is_ok() {
                        break;
                    }
                    refused += usize::from(kept == 90);
                    broken += usize::from(kept < 90);
                }
                assert!(refused > 0 && broken > 0, "{kind}: {refused} {broken}");
            }
        }
    }

    /// Has the first bytes of the stored block of `value` not decode.
    fn damage_chunk(w: &mut Hdf5Writer, path: &Path, value: u8) {
        let stored = apply_filters(&deflate(), &[value; 900]).unwrap();
        let file = std::fs::read(path).unwrap();
        let addr = file.windows(stored.len()).position(|b| b == stored);
        w.handle().write_at(addr.unwrap() as u64, &[0; 8]).unwrap();
    }

    /// A chunk that does not decode does not refuse the shrink that drops it.
    #[test]
    fn a_shrink_past_an_unreadable_chunk_drops_it() {
        for (kind, create, define) in nine_chunks() {
            let dir = TmpDir::new("unreadable-past");
            write_uncached();
            let mut w = create(&dir.file());
            let i = define(&w).unwrap();
            if kind != "btree v1" {
                w.set_dont_filter_partial_chunks(i);
            }
            fill_nine_chunks(&w, i);
            damage_chunk(&mut w, &dir.file(), chunk_value(60, 0));
            w.set_dataset_extent(i, &[60, 90])
                .unwrap_or_else(|e| panic!("{kind}: {e}"));
            w.close().unwrap();
            let got = read(&dir.file(), "d");
            assert_eq!(got.len(), 60 * 90, "{kind}");
            assert_eq!(got[59 * 90 + 89], chunk_value(59, 89), "{kind}");
        }
    }

    /// A chunk that does not decode refuses the shrink that goes through it
    /// with nothing changed, and nothing after that.
    #[test]
    fn a_shrink_through_an_unreadable_chunk_changes_nothing() {
        let kinds = nine_chunks().into_iter();
        for ((kind, create, define), skip_partial) in kinds.flat_map(|k| [(k, false), (k, true)]) {
            if skip_partial && kind == "btree v1" {
                continue;
            }
            for bad in [0, 1] {
                let what = format!("{kind}, {skip_partial}, chunk {bad}");
                let dir = TmpDir::new("unreadable");
                write_uncached();
                let mut w = create(&dir.file());
                let i = define(&w).unwrap();
                if skip_partial {
                    w.set_dont_filter_partial_chunks(i);
                }
                fill_nine_chunks(&w, i);
                damage_chunk(&mut w, &dir.file(), chunk_value(30, bad * 30));
                w.set_dataset_extent(i, &[45, 90]).unwrap_err();
                assert_eq!(w.dataset_dims(i), [90, 90], "{what}");
                for (chunk, value) in [([0, 0], 7), ([1, bad], 8)] {
                    let cell = w.ds(i);
                    let _op = w.write_op(&cell, Writes::Elements).unwrap();
                    w.write_chunk_at_coords(i, &chunk, &[value; 900]).unwrap();
                }
                w.close().unwrap_or_else(|e| panic!("{what}: {e}"));
                for (at, &v) in read(&dir.file(), "d").iter().enumerate() {
                    let (r, c) = (at as u64 / 90, at as u64 % 90);
                    let want = match [r / 30, c / 30] {
                        [0, 0] => 7,
                        chunk if chunk == [1, bad] => 8,
                        _ => chunk_value(r, c),
                    };
                    assert_eq!(v, want, "{what}: row {r}, column {c}");
                }
            }
        }
    }

    fn without_encoder() -> FilterPipeline {
        let mut unknown = deflate();
        unknown.filters[0].id = 40000;
        unknown.filters[0].flags = 0;
        unknown
    }

    /// A cached chunk that stays, whose index block is damaged, refuses the
    /// shrink that needs its room in the cache before a chunk is dropped.
    #[test]
    fn a_shrink_that_evicts_past_a_damaged_index_changes_nothing() {
        // Two of them are more than the cache holds.
        const CHUNK: u64 = 600_000;
        const CHUNKS: u64 = 41;
        let dir = TmpDir::new("damaged-evict");
        let w = latest(&dir.file());
        let i = w
            .create_chunked_dataset_with_pipeline(
                "d",
                u8_type(),
                &[CHUNK * CHUNKS],
                &[MAX],
                &[CHUNK],
                deflate(),
            )
            .unwrap();
        for c in 0..CHUNKS {
            w.write_chunk_at_coords(i, &[c], &vec![c as u8 + 1; CHUNK as usize])
                .unwrap();
        }
        w.close().unwrap();
        // The first data block names chunks 4 to 19.
        let mut file = std::fs::read(dir.file()).unwrap();
        let block = file.windows(4).position(|b| b == b"EADB").unwrap();
        file[block + 20] ^= 1;
        std::fs::write(dir.file(), file).unwrap();
        let w = Hdf5Writer::open_append(&dir.file()).unwrap();
        let i = at(&w, "d");
        w.write_slice(i, &[10 * CHUNK], &[CHUNK], &vec![99; CHUNK as usize])
            .unwrap();
        w.set_dataset_extent(i, &[25 * CHUNK + 1]).unwrap_err();
        assert_eq!(w.dataset_dims(i), [CHUNK * CHUNKS]);
        for (c, value) in [(10, 99), (25, 26), (40, 41)] {
            let got = w.read_chunk_at_coords(i, &[c]).unwrap().unwrap();
            assert!(got.iter().all(|&v| v == value), "chunk {c}");
        }
    }

    /// A shrink makes room for a cached chunk the full disk does not take.
    #[test]
    fn a_shrink_goes_on_with_a_cached_chunk_the_disk_has_no_room_for() {
        for (kind, create, define) in nine_chunks() {
            let dir = TmpDir::new("shrink-room");
            unlimited();
            let w = create(&dir.file());
            let i = define(&w).unwrap();
            fill_nine_chunks(&w, i);
            w.flush_dataset(i).unwrap();
            let new = noise(3, 900);
            w.write_slice(i, &[0, 0], &[30, 30], &new).unwrap();
            leave(0);
            w.set_dataset_extent(i, &[30, 90])
                .unwrap_or_else(|e| panic!("{kind}: {e}"));
            unlimited();
            w.close().unwrap();
            let got = read(&dir.file(), "d");
            assert_eq!(got.len(), 30 * 90, "{kind}");
            for r in 0..30 {
                assert_eq!(got[r * 90..][..30], new[r * 30..][..30], "{kind}: row {r}");
                assert_eq!(got[r * 90 + 30], chunk_value(r as u64, 30), "{kind}");
            }
        }
    }

    /// A row that fills an eighth of the chunk cache.
    const WIDE: u64 = 1 << 20;

    /// A chunk the full disk refuses, whatever has it leave the cache, is
    /// read as written, fails each flush, and is stored once there is room.
    fn check_waits_for_room(kind: &str, libver: LibverBound, max: [Option<u64>; 2]) {
        const ROW: usize = WIDE as usize;
        for (filtered, way) in [
            (false, "read"),
            (false, "slice"),
            (false, "drop"),
            (false, "flush"),
            (true, "drop"),
        ] {
            let label = format!("{kind}, deflate {filtered}, {way}");
            let dir = TmpDir::new("waits");
            unlimited();
            let file = H5File::options().libver(libver).create(dir.file()).unwrap();
            let new = file.new_dataset::<u8>().shape([12, WIDE]);
            let new = new.chunk(&[1, WIDE]).max_shape(&max);
            let new = if filtered { new.deflate(1) } else { new };
            let d = new.create("d").unwrap();
            let mut rows = noise(1, 10 * ROW);
            d.write_slice(&[0, 0], &[10, WIDE], &rows).unwrap();
            drop(d);
            file.close().unwrap();
            // Opened again, the file knows no free space of its own.
            let file = H5File::open_rw(dir.file()).unwrap();
            let d = file.dataset_writer("d").unwrap();

            leave(0);
            write_direct();
            let session = noise(2, 2 * ROW);
            d.write_slice(&[10, 0], &[2, WIDE], &session).unwrap();
            rows.extend(&session);
            rows.resize(12 * ROW, 0);
            let live = |when: &str| {
                let got = file.dataset("d").unwrap().read_raw::<u8>();
                let got = got.unwrap_or_else(|e| panic!("{label}, {when}: {e}"));
                // What a refused slice stored of its rows is not fixed.
                let kept = 8 * ROW;
                assert!(got[kept..] == rows[kept..], "{label}, {when}");
            };
            // As much as the cache holds.
            let other = noise(3, 8 * ROW);
            let slice = || {
                let d = file.dataset_writer("d").unwrap();
                d.write_slice(&[0, 0], &[8, WIDE], &other)
            };
            match way {
                "read" => live("full"),
                "slice" => assert!(slice().is_err(), "{label}"),
                "drop" => drop(d),
                _ => {}
            }
            for _ in 0..2 {
                assert!(file.flush().is_err(), "{label}");
                live("refused");
            }
            assert!(slice().is_err(), "{label}: taken in on a full disk");

            unlimited();
            slice().unwrap_or_else(|e| panic!("{label}: {e}"));
            rows[..other.len()].copy_from_slice(&other);
            file.close().unwrap_or_else(|e| panic!("{label}: {e}"));
            assert!(read(&dir.file(), "d") == rows, "{label}: after the close");
        }
    }

    #[test]
    fn a_refused_chunk_waits_for_room_extensible_array() {
        check_waits_for_room("extensible array", LibverBound::V114, [None, Some(WIDE)]);
    }

    #[test]
    fn a_refused_chunk_waits_for_room_fixed_array() {
        check_waits_for_room("fixed array", LibverBound::V114, [Some(12), Some(WIDE)]);
    }

    #[test]
    fn a_refused_chunk_waits_for_room_btree_v2() {
        check_waits_for_room("btree v2", LibverBound::V114, [None, None]);
    }

    #[test]
    fn a_refused_chunk_waits_for_room_btree_v1() {
        check_waits_for_room("btree v1", LibverBound::Earliest, [None, Some(WIDE)]);
    }

    /// The value the test writes last at row `r`, column `c`, and before.
    fn cell(r: u64, c: u64, session: bool) -> u8 {
        (1 + (r * 31 + c * 7) % 120 + 120 * u64::from(session)) as u8
    }

    /// Close a file at every point the disk can fill up in: a reader is shown
    /// no less than before, and beyond that only what was written.
    fn check_no_row_reads_as_fill(kind: &str, libver: LibverBound, max: [Option<u64>; 2]) {
        const OLD: u64 = 10;
        const ALL: u64 = 30;
        // Chunks smaller than the index, and larger than it and the headers.
        for (wide, step) in [(40, 1), (2000, 23)] {
            let max = [max[0], max[1].and(Some(wide))];
            let one = kind == "single chunk";
            let chunk = if one { [ALL, wide] } else { [4, wide / 2] };
            let rows = |from: u64, to: u64, session| -> Vec<u8> {
                let cells = (from..to).flat_map(|r| (0..wide).map(move |c| (r, c)));
                cells.map(|(r, c)| cell(r, c, session)).collect()
            };
            for case in 0..16 {
                let (filtered, reopened) = (case % 2 == 1, case / 2 % 2 == 1);
                let way = ["wait", "stored", "again", "open"][case / 4];
                let label =
                    format!("{kind}, {wide} wide, deflate {filtered}, reopened {reopened}, {way}");
                // A dataset of fixed size has its extent from the start.
                let first = max[0].unwrap_or(OLD);
                let before = |path: &Path| {
                    let file = H5File::options().libver(libver).create(path).unwrap();
                    let new = file.new_dataset::<u8>().shape([first, wide]);
                    let new = new.chunk(&chunk).max_shape(&max);
                    let new = if filtered { new.deflate(1) } else { new };
                    let d = new.create("d").unwrap();
                    d.write_slice(&[0, 0], &[OLD, wide], &rows(0, OLD, false))
                        .unwrap();
                    drop(d);
                    file
                };
                let mut blocks = 0;
                loop {
                    unlimited();
                    let dir = TmpDir::new("fill");
                    let mut file = before(&dir.file());
                    if reopened {
                        file.close_no_sync().unwrap();
                        file = H5File::open_rw(dir.file()).unwrap();
                    }
                    let d = file.dataset_writer("d").unwrap();
                    if max[0].is_none() {
                        d.extend(&[ALL, wide]).unwrap();
                    }
                    // The last of them do not fill their chunks.
                    let from = if way == "again" { 5 } else { OLD };
                    d.write_slice(
                        &[from, 0],
                        &[ALL - 1 - from, wide],
                        &rows(from, ALL - 1, true),
                    )
                    .unwrap();
                    // With the chunks in the cache still, or handed on.
                    let d = (way == "open").then_some(d);
                    if way == "stored" {
                        file.flush().unwrap();
                    }
                    leave(blocks);
                    write_direct();
                    let closed = file.close_no_sync();
                    drop(d);
                    unlimited();
                    let label = format!("{label}, {blocks} blocks");
                    match Hdf5Reader::open(&dir.file()) {
                        Ok(r) if r.dataset_shape("d").is_ok() => {
                            let shape = r.dataset_shape("d").unwrap();
                            let got = r.read_dataset_raw("d");
                            let got = got.unwrap_or_else(|e| panic!("{label}: {e}"));
                            if reopened {
                                assert!(
                                    shape[0] >= first && shape[1] == wide,
                                    "{label}: {shape:?}"
                                );
                            }
                            for (i, &got) in got.iter().enumerate() {
                                let (r, c) = (i as u64 / shape[1], i as u64 % shape[1]);
                                let old = if r < OLD { cell(r, c, false) } else { 0 };
                                let new = if r < from || r == ALL - 1 {
                                    old
                                } else {
                                    cell(r, c, true)
                                };
                                // As it was written, or in what the file showed.
                                let had = reopened && r < first.max(OLD.next_multiple_of(chunk[0]));
                                assert!(
                                    got == new || had && got == old,
                                    "{label}, {closed:?}, {shape:?}: {got} at {r}, {c}"
                                );
                            }
                            if closed.is_ok() {
                                assert_eq!(shape, [ALL, wide], "{label}");
                            }
                        }
                        Ok(_) | Err(_) => assert!(!reopened && closed.is_err(), "{label}"),
                    }
                    if closed.is_ok() {
                        break;
                    }
                    blocks += step;
                }
            }
        }
    }

    #[test]
    fn no_row_reads_as_fill_after_a_refused_close_single_chunk() {
        check_no_row_reads_as_fill("single chunk", LibverBound::V114, [Some(30), Some(40)]);
    }

    #[test]
    fn no_row_reads_as_fill_after_a_refused_close_fixed_array() {
        check_no_row_reads_as_fill("fixed array", LibverBound::V114, [Some(30), Some(40)]);
    }

    #[test]
    fn no_row_reads_as_fill_after_a_refused_close_extensible_array() {
        check_no_row_reads_as_fill("extensible array", LibverBound::V114, [None, Some(40)]);
    }

    #[test]
    fn no_row_reads_as_fill_after_a_refused_close_btree_v2() {
        check_no_row_reads_as_fill("btree v2", LibverBound::V114, [None, None]);
    }

    #[test]
    fn no_row_reads_as_fill_after_a_refused_close_btree_v1() {
        check_no_row_reads_as_fill("btree v1", LibverBound::Earliest, [None, Some(40)]);
        check_no_row_reads_as_fill(
            "btree v1, fixed",
            LibverBound::Earliest,
            [Some(30), Some(40)],
        );
    }

    /// What waits for room does not grow with the writes refused after it.
    #[test]
    fn ten_thousand_refused_writes_keep_nothing() {
        const FRAME: usize = 2048;
        const FRAMES: u64 = 11_000;
        for (kind, create) in [
            ("extensible array", latest as Create),
            ("btree v1", classic as Create),
        ] {
            let dir = TmpDir::new("refused-writes");
            unlimited();
            let w = create(&dir.file());
            let wide = FRAME as u64;
            let (dims, max, chunk) = ([FRAMES, wide], [MAX, wide], [1, wide]);
            let i = match kind {
                "btree v1" => w.create_btree_v1_dataset("d", u8_type(), &dims, &max, &chunk, None),
                _ => w.create_chunked_dataset("d", u8_type(), &dims, &max, &chunk),
            }
            .unwrap();
            leave(0);
            write_direct();
            let frame = |n: u64| noise(n + 1, FRAME);
            let write = |n: u64| w.write_slice(i, &[n, 0], &[1, wide], &frame(n));
            let taken = (0..FRAMES).find(|&n| write(n).is_err()).unwrap();
            let kept = w.ds(i).cached_chunks();
            for n in 0..10_000 {
                assert!(write(taken + n % 1000).is_err(), "{kind}: {n}");
            }
            assert_eq!(w.ds(i).cached_chunks(), kept, "{kind}");
            unlimited();
            w.close().unwrap();
            let got = read(&dir.file(), "d");
            for n in 0..taken {
                let at = n as usize * FRAME;
                assert!(got[at..][..FRAME] == frame(n), "{kind}: frame {n}");
            }
        }
    }

    /// Only a full disk has the chunks of a closed dataset wait, and others
    /// wait for them. One that fails otherwise is told of once and dropped:
    /// met at the close itself, and when it waited for room before.
    #[test]
    fn a_failed_chunk_of_a_closed_dataset_holds_up_no_other() {
        use crate::error::Hdf5Error;

        for full_first in [false, true] {
            let dir = TmpDir::new("failed-chunk");
            let old = noise(1, 600);
            unlimited();
            let file = H5File::create(dir.file()).unwrap();
            for name in ["a", "b"] {
                let new = file.new_dataset::<u8>().shape([600]).chunk(&[200]);
                new.create(name).unwrap().write_raw(&old).unwrap();
            }
            file.close().unwrap();
            let bytes = std::fs::read(dir.file()).unwrap();
            let is_bad = |b: &[u8]| *b == old[200..400];
            let bad = bytes.windows(200).position(is_bad).unwrap() as u64;
            let file = H5File::open_rw(dir.file()).unwrap();
            let write = |name: &str| {
                let d = file.dataset_writer(name).unwrap();
                d.write_slice(&[0], &[600], &[2u8; 600])
            };
            let full =
                |e: &Hdf5Error| matches!(e, Hdf5Error::Io(e) if e.kind() == ErrorKind::StorageFull);
            write_direct();
            if full_first {
                leave(0);
                punch(0..u64::MAX);
                write("a").unwrap();
                assert!(full(&write("b").unwrap_err()));
                leave(1000);
            }
            spoil(bad..bad + 1);
            if !full_first {
                write("a").unwrap();
            }
            write("b").unwrap();
            let told = file.flush().unwrap_err();
            assert!(!full(&told), "{told}");
            file.flush().unwrap();
            file.close().unwrap();
            let kept = [&[2; 200], &old[200..400], &[2; 200]].concat();
            assert_eq!(read(&dir.file(), "a"), kept, "full first {full_first}");
            assert_eq!(read(&dir.file(), "b"), [2; 600], "full first {full_first}");
        }
    }

    /// Where the storage fails one of the chunks a closed dataset was left
    /// with, those behind it that a full disk refuses still wait.
    #[test]
    fn a_failed_chunk_of_a_closed_dataset_leaves_the_others_waiting() {
        let dir = TmpDir::new("failed-among-waiting");
        let old = noise(1, 600);
        unlimited();
        let file = H5File::create(dir.file()).unwrap();
        for name in ["a", "b"] {
            let new = file.new_dataset::<u8>().shape([600]).chunk(&[200]);
            new.create(name).unwrap().write_raw(&old).unwrap();
        }
        file.close().unwrap();
        let bytes = std::fs::read(dir.file()).unwrap();
        let is_bad = |b: &[u8]| *b == old[..200];
        let bad = bytes.windows(200).position(is_bad).unwrap() as u64;
        let file = H5File::open_rw(dir.file()).unwrap();
        let write = |name: &str| {
            let d = file.dataset_writer(name).unwrap();
            d.write_slice(&[0], &[600], &[2u8; 600])
        };
        write_direct();
        leave(0);
        punch(0..u64::MAX);
        write("a").unwrap();
        spoil(bad..bad + 1);
        let full = write("b").unwrap_err();
        assert!(full.to_string().contains("No space left"), "{full}");
        leave(1000);
        write("b").unwrap();
        let told = file.flush().unwrap_err();
        assert!(told.to_string().contains("the write failed"), "{told}");
        file.flush().unwrap();
        file.close().unwrap();
        assert_eq!(read(&dir.file(), "a"), [&old[..200], &[2; 400]].concat());
        assert_eq!(read(&dir.file(), "b"), [2; 600]);
    }

    /// Datasets closed on a full disk do not add up in memory: no other takes
    /// data in while the chunks of one wait. A deleted one takes its along.
    #[test]
    fn chunks_of_a_closed_dataset_wait_before_another_takes_any() {
        let dir = TmpDir::new("closed-wait");
        let file = H5File::create(dir.file()).unwrap();
        let name = |k: usize| format!("d{k}");
        for k in 0..20 {
            let new = file.new_dataset::<u8>().shape([4, 100]).chunk(&[2, 100]);
            let d = new.create(&name(k)).unwrap();
            d.write_slice(&[0, 0], &[2, 100], &[1; 200]).unwrap();
        }
        file.close().unwrap();
        // Opened again, the file knows no free space of its own.
        let file = H5File::open_rw(dir.file()).unwrap();
        leave(0);
        write_direct();
        let half = |k: usize| noise(k as u64 + 1, 200);
        let write = |k: usize| {
            let d = file.dataset_writer(&name(k)).unwrap();
            d.write_slice(&[2, 0], &[2, 100], &half(k)).is_ok()
        };
        let taken: Vec<usize> = (0..20).filter(|&k| write(k)).collect();
        assert_eq!(taken, [0]);
        file.delete_dataset(&name(0)).unwrap();
        // The deleted one leaves room for one chunk.
        let taken: Vec<usize> = (1..20).filter(|&k| write(k)).collect();
        assert_eq!(taken, [1, 2]);
        unlimited();
        assert!(write(3));
        file.close().unwrap();
        for k in 1..5 {
            let mut want = vec![1; 200];
            want.extend(if k < 4 { half(k) } else { vec![0; 200] });
            assert_eq!(read(&dir.file(), &name(k)), want, "{k}");
        }
    }

    /// Of the chunks a shrink drops, only those stored cost it time.
    #[test]
    fn a_shrink_of_a_sparse_extent_visits_only_the_chunks_that_stay() {
        let dir = TmpDir::new("sparse");
        let (kind, create, define) = nine_chunks()[2];
        assert_eq!(kind, "btree v2");
        let w = create(&dir.file());
        let i = define(&w).unwrap();
        w.set_dont_filter_partial_chunks(i);
        w.write_chunk_at_coords(i, &[0, 0], &[5; 900]).unwrap();
        w.ds(i).lock().dataspace.dims = vec![30_000_000; 2];
        w.set_dataset_extent(i, &[30, 20]).unwrap();
        w.close().unwrap();
        assert_eq!(read(&dir.file(), "d"), [5; 600]);
    }

    /// A filter this build has no encoder for refuses the shrink that has to
    /// store through it, a chunk it cuts through or the fill of an early
    /// allocation, with nothing changed, and nothing after that.
    #[test]
    fn a_shrink_without_an_encoder_changes_nothing() {
        for (to, early) in [([45, 90], false), ([60, 90], true)] {
            let dir = TmpDir::new("encoder");
            write_uncached();
            let (kind, create, define) = nine_chunks()[2];
            assert_eq!(kind, "btree v2");
            let w = create(&dir.file());
            let i = define(&w).unwrap();
            w.ds(i).lock().filter_pipeline = Some(without_encoder());
            if early {
                w.ds(i).lock().alloc_time = Some(ALLOC_TIME_EARLY);
            }
            let write = |coords: [u64; 2], value: u8| {
                let cell = w.ds(i);
                let _op = w.write_op(&cell, Writes::Stored)?;
                w.write_compressed_chunk_btree_v2_inner(i, &coords, &[value; 900], 1)
            };
            for r in 0..3 {
                write([r, 0], r as u8 + 1).unwrap();
            }
            w.set_dataset_extent(i, &to).unwrap_err();
            write([0, 0], 7).unwrap();
            w.close().unwrap();
            let got = read(&dir.file(), "d");
            let row = |r: usize| got[r * 90];
            let rows = (got.len(), row(0), row(59), row(89));
            assert_eq!(rows, (90 * 90, 7, 2, 3), "to {to:?}");
        }
    }

    /// The same for a chunk that stays, written in the chunk cache.
    #[test]
    fn a_shrink_with_a_cached_chunk_without_an_encoder_changes_nothing() {
        let dir = TmpDir::new("encoder-cached");
        let (_, create, define) = nine_chunks()[2];
        let w = create(&dir.file());
        let i = define(&w).unwrap();
        fill_nine_chunks(&w, i);
        w.flush_dataset(i).unwrap();
        w.write_slice(i, &[0, 0], &[30, 30], &[7; 900]).unwrap();
        let pipeline = w.ds(i).lock().filter_pipeline.replace(without_encoder());
        w.set_dataset_extent(i, &[60, 90]).unwrap_err();
        w.ds(i).lock().filter_pipeline = pipeline;
        w.close().unwrap();
        let got = read(&dir.file(), "d");
        assert_eq!((got.len(), got[0]), (90 * 90, 7));
        assert_eq!(got[89 * 90], chunk_value(89, 0));
    }

    /// The same for a chunk that another dimension, growing, fills up.
    #[test]
    fn a_shrink_that_fills_up_a_chunk_without_an_encoder_changes_nothing() {
        let dir = TmpDir::new("encoder-edge");
        write_uncached();
        let (kind, create, define) = nine_chunks()[2];
        assert_eq!(kind, "btree v2");
        let w = create(&dir.file());
        let i = define(&w).unwrap();
        w.set_dont_filter_partial_chunks(i);
        w.set_dataset_extent(i, &[90, 80]).unwrap();
        w.write_chunk_at_coords(i, &[0, 2], &[5; 900]).unwrap();
        w.ds(i).lock().filter_pipeline = Some(without_encoder());
        w.set_dataset_extent(i, &[60, 90]).unwrap_err();
        assert_eq!(w.dataset_dims(i), [90, 80]);
        w.write_op(&w.ds(i), Writes::Stored).map(drop).unwrap();
        w.close().unwrap();
        let got = read(&dir.file(), "d");
        assert_eq!(got.len(), 90 * 80);
        assert_eq!(got.iter().filter(|&&v| v == 5).count(), 30 * 20);
    }

    /// A damaged index block refuses the shrink that goes through it with
    /// nothing changed, in the file or in the chunk cache, and nothing after
    /// that.
    #[test]
    fn a_shrink_through_a_damaged_index_changes_nothing() {
        // The index block names chunks 0 to 3, its first data block 4 to 19.
        const CHUNKS: u64 = 41;
        for (skip_partial, dirty) in [(false, 30), (true, 30), (false, 10), (true, 10)] {
            let what = format!("skip partial: {skip_partial}, dirty: {dirty}");
            let dir = TmpDir::new("damaged-index");
            let w = latest(&dir.file());
            let (dims, u8s) = ([96 * CHUNKS - 56], u8_type());
            let i = w
                .create_chunked_dataset_with_pipeline("d", u8s, &dims, &[MAX], &[96], deflate())
                .unwrap();
            if skip_partial {
                w.set_dont_filter_partial_chunks(i);
            }
            for c in 0..CHUNKS {
                w.write_chunk_at_coords(i, &[c], &noise(c, 96)).unwrap();
            }
            w.close().unwrap();
            let mut before = read(&dir.file(), "d");
            let flip = || {
                let mut file = std::fs::read(dir.file()).unwrap();
                let block = file.windows(4).position(|b| b == b"EADB").unwrap();
                file[block + 20] ^= 1;
                std::fs::write(dir.file(), file).unwrap();
            };
            flip();
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            let i = at(&w, "d");
            // In the cache: two chunks the walk drops before it gets to the
            // damaged block, one of them stored, and one in or behind it.
            for c in [1, 2, dirty] {
                let new = noise(c + 50, 96);
                w.write_slice(i, &[c * 96], &[96], &new).unwrap();
                if c == 1 {
                    w.flush_dataset(i).unwrap();
                }
                if c != 10 {
                    before[c as usize * 96..][..96].copy_from_slice(&new);
                }
            }
            w.set_dataset_extent(i, &[50]).unwrap_err();
            assert_eq!(w.dataset_dims(i), dims, "{what}");
            for c in [1, 2] {
                let got = w.read_chunk_at_coords(i, &[c]).unwrap().unwrap();
                assert_eq!(got, before[c as usize * 96..][..96], "{what}: chunk {c}");
            }
            for value in [7, 8] {
                let cell = w.ds(i);
                let _op = w.write_op(&cell, Writes::Elements).unwrap();
                w.write_chunk_at_coords(i, &[0], &[value; 96]).unwrap();
            }
            assert_eq!(w.close().is_ok(), dirty != 10, "{what}");
            flip();
            before[..96].fill(8);
            let got = read(&dir.file(), "d");
            for (c, (got, want)) in got.chunks(96).zip(before.chunks(96)).enumerate() {
                assert_eq!(got, want, "{what}: chunk {c}");
            }
        }
    }

    /// A chunk that names no place in the file refuses the shrink that goes
    /// through it with nothing changed: the other chunks at the edge keep
    /// their rows and their form.
    #[test]
    fn a_shrink_through_a_misplaced_edge_chunk_changes_nothing() {
        let dir = TmpDir::new("edge-form");
        let made = dir.0.join("made.h5");
        let w = latest(&made);
        let (dims, max, chunk) = ([60, 50], [MAX, 50], [30, 30]);
        let i = w
            .create_chunked_dataset_with_pipeline("d", u8_type(), &dims, &max, &chunk, deflate())
            .unwrap();
        w.set_dont_filter_partial_chunks(i);
        for (r, c) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let value = chunk_value(30 * r, 30 * c);
            w.write_chunk_at_coords(i, &[r, c], &[value; 900]).unwrap();
        }
        w.close().unwrap();
        // The last chunk, partial under either extent, goes past the file: its
        // address in the index block, before three bytes of size and a mask.
        let mut file = std::fs::read(&made).unwrap();
        let block = file.windows(4).position(|b| b == b"EAIB").unwrap();
        let sum = |file: &[u8], end: usize| checksum_metadata(&file[block..end]).to_le_bytes();
        let entry = block + 14 + 3 * 15;
        let end = (entry..)
            .find(|&end| file[end..end + 4] == sum(&file, end))
            .unwrap();
        assert_eq!(file[entry + 8..entry + 15], [0x84, 3, 0, 0, 0, 0, 0]);
        file[entry + 5] = 1;
        let new = sum(&file, end);
        file[end..end + 4].copy_from_slice(&new);
        std::fs::write(&made, file).unwrap();

        for (write_next, cached) in [(true, false), (false, false), (true, true), (false, true)] {
            let what = format!("write next: {write_next}, cached: {cached}");
            unlimited();
            std::fs::copy(&made, dir.file()).unwrap();
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            let i = at(&w, "d");
            if !cached {
                write_uncached();
            }
            w.set_dataset_extent(i, &[45, 50]).unwrap_err();
            assert_eq!(w.dataset_dims(i), dims, "{what}");
            if write_next {
                w.write_op(&w.ds(i), Writes::Elements).map(drop).unwrap();
            }
            w.close().unwrap_or_else(|e| panic!("{what}: {e}"));
            let r = Hdf5Reader::open(&dir.file()).unwrap();
            assert_eq!(r.dataset_shape("d").unwrap(), dims, "{what}");
            let got = r.read_slice("d", &[0, 0], &[60, 30]).unwrap();
            assert_eq!(got[..900], [chunk_value(0, 0); 900], "{what}");
            assert_eq!(got[900..], [chunk_value(30, 0); 900], "{what}");
        }
    }

    /// The heap objects the variable-length elements of `chunk` name that
    /// are there.
    fn heap_objects(w: &mut Hdf5Writer, chunk: &[u8]) -> Vec<(u64, u16)> {
        let ctx = *w.ctx();
        let size = vlen_reference_size(&ctx);
        let named = chunk.chunks_exact(size).filter_map(|r| {
            let (_, addr, index) = decode_vlen_reference(r, &ctx).unwrap();
            (addr != 0).then_some((addr, index as u16))
        });
        let handle = w.handle();
        let there = |&(addr, index): &(u64, u16)| {
            let heap = read_heap_collection_from(handle, &ctx, addr).unwrap();
            heap.0.get_object(index).is_some()
        };
        named.filter(there).collect()
    }

    /// Finished later, a shrink frees the strings of the chunks it drops,
    /// which are filtered as they were under the extent it started from.
    #[test]
    fn a_shrink_finished_later_frees_the_strings_it_cuts() {
        let dir = TmpDir::new("cut-strings");
        write_direct();
        let mut w = latest(&dir.file());
        let i = (w.create_appendable_vlen_string_dataset("d", 2, Some(deflate()))).unwrap();
        w.set_dont_filter_partial_chunks(i);
        let all: Vec<String> = (0..40).map(|n| format!("string {n}")).collect();
        w.append_vlen_strings(i, &strs(&all)).unwrap();
        w.flush_dataset(i).unwrap();
        let mut refs = Vec::new();
        for c in 0..20 {
            refs.extend(w.read_chunk_at_coords(i, &[c]).unwrap().unwrap());
        }
        assert_eq!(heap_objects(&mut w, &refs).len(), 40);
        leave(0);
        punch(0..u64::MAX);
        w.set_dataset_extent(i, &[9]).unwrap_err();
        DISK.set(None);
        w.set_dataset_extent(i, &[9]).unwrap();
        // The index in the file names the chunks cut until it is written.
        w.flush_dataset(i).unwrap();
        let kept = refs.len() / 40 * 9;
        assert_eq!(heap_objects(&mut w, &refs[..kept]).len(), 9);
        assert_eq!(heap_objects(&mut w, &refs[kept..]), []);
        w.append_vlen_strings(i, &["another"]).unwrap();
        w.close().unwrap();
        let mut want = all[..9].to_vec();
        want.push("another".into());
        let r = Hdf5Reader::open(&dir.file()).unwrap();
        assert_eq!(r.read_vlen_strings("d").unwrap(), want);
    }

    /// A shrink frees a cut string only once no stored chunk names it, so
    /// that finishing it later frees no string that took its place.
    #[test]
    fn a_shrink_finished_later_frees_no_other_string() {
        const CHUNK: u64 = 1 << 15;
        const CHUNKS: u64 = 12;
        let dir = TmpDir::new("other-strings");
        write_direct();
        let w = latest(&dir.file());
        // More than the chunk cache holds, and the last string of the heap, whose
        // place the next one takes, in the chunk it evicts first.
        let dims = [2, CHUNKS * CHUNK];
        let kind = DatatypeMessage::vlen_string_utf8();
        let i = (w.create_chunked_dataset("d", kind, &dims, &[MAX, dims[1]], &[2, CHUNK])).unwrap();
        for c in (0..CHUNKS).rev() {
            for row in 0..2 {
                let string = format!("row {row} of {c}");
                w.write_vlen_strings_slice_nd(i, &[row, c * CHUNK], &[1, 1], &[&string])
                    .unwrap();
            }
        }
        w.flush_dataset(i).unwrap();
        // Room to write the heap anew, but no chunk.
        leave(1000);
        punch(0..u64::MAX);
        w.set_dataset_extent(i, &[1, dims[1]]).unwrap_err();
        DISK.set(None);
        let others: Vec<String> = (0..CHUNKS).map(|c| format!("other {c}")).collect();
        w.create_vlen_string_dataset("others", &strs(&others), &[CHUNKS], 1)
            .unwrap();
        w.set_dataset_extent(i, &dims).unwrap();
        w.close().unwrap();
        let r = Hdf5Reader::open(&dir.file()).unwrap();
        assert_eq!(r.read_vlen_strings("others").unwrap(), others);
        let got = r.read_vlen_strings("d").unwrap();
        for c in 0..CHUNKS {
            assert_eq!(got[(c * CHUNK) as usize], format!("row 0 of {c}"));
            assert_eq!(got[(dims[1] + c * CHUNK) as usize], "");
        }
    }

    /// A create that writes elements leaves no dataset when it is refused.
    #[test]
    fn a_refused_step_leaves_nothing_behind_filtered_strings() {
        let mut steps = Steps::default();
        steps.add("create filtered", |w| {
            let all = strings(1, 50);
            w.create_vlen_string_dataset_compressed("filtered", &strs(&all), 16, deflate())
                .map(drop)
        });
        // The space a refused create gave back lets the close move the rest.
        check_steps_by("filtered", latest, steps, |path| {
            Hdf5Reader::open(path)
                .unwrap()
                .read_vlen_strings("filtered")
                .unwrap()
        });
    }

    /// References store what they lead to in the file's global heap, and an
    /// external dataset its file names in a local one.
    #[test]
    fn a_refused_step_leaves_nothing_behind_heaps() {
        let mut steps = Steps::default();
        steps.add("create target", |w| {
            w.create_dataset("target", u8_type(), &[500]).map(drop)
        });
        steps.add("create regions", |w| {
            w.create_dataset("regions", DatatypeMessage::region_reference(w.ctx()), &[40])
                .map(drop)
        });
        steps.add("create revised", |w| {
            let kind = DatatypeMessage::std_object_reference(w.ctx());
            w.create_dataset("revised", kind, &[40]).map(drop)
        });
        for start in [0, 20, 10] {
            steps.add(&format!("regions from {start}"), move |w| {
                let targets = vec![("/target", Selection::All); 20];
                w.write_region_references(at(w, "regions"), start, &targets)
            });
            steps.add(&format!("revised from {start}"), move |w| {
                let targets = vec![("/target", ReferenceTarget::Region(Selection::All)); 20];
                w.write_revised_references(at(w, "revised"), start, &targets)
            });
        }
        steps.add("create external", |w| {
            let name = "e".repeat(300);
            w.create_external_dataset(
                "external",
                u8_type(),
                DataspaceMessage::extent(&[10], None)?,
                &[(&name, 0, 10)],
            )
            .map(drop)
        });
        // An element written before the refusal names an object of its own,
        // which the element written again no longer does.
        check_steps_by("heaps", latest, steps, |path| {
            let r = Hdf5Reader::open(path).unwrap();
            ["regions", "revised"].map(|name| r.read_references(name).unwrap())
        });
    }

    /// Every group, attribute value and dataset's bytes, and the elements of
    /// `strings`; of a dataset `deleted` and a string `replaced` only that
    /// they are there, as something else may have taken their space.
    fn contents(path: &Path, when: &str) -> HashMap<String, Vec<Vec<u8>>> {
        let r = Hdf5Reader::open(path).unwrap_or_else(|e| panic!("{when}: {e}"));
        let mut all = HashMap::new();
        let mut attribute = |of: &str, name: &str, value: IoResult<FileAttr<'_>>| {
            let value = value.unwrap_or_else(|e| panic!("{when}: {name} of {of}: {e}"));
            let data = match &value.message().datatype {
                DatatypeMessage::VarLenString { .. } if name.contains("replaced") => Vec::new(),
                DatatypeMessage::VarLenString { .. } => {
                    let text = value.string_value();
                    let text = text.unwrap_or_else(|e| panic!("{when}: {name} of {of}: {e}"));
                    text.into_bytes()
                }
                _ => value.message().data.clone(),
            };
            all.insert(format!("{of}@{name}"), vec![data]);
        };
        for name in r.root_attr_names().unwrap() {
            attribute("/", &name, r.root_attr(&name));
        }
        for group in r.visit_groups() {
            for name in r.group_attr_names(&group).unwrap() {
                attribute(&group, &name, r.group_attr(&group, &name));
            }
        }
        for dataset in r.dataset_names() {
            // One without its mapping lists no attribute.
            if dataset == "deleted map" {
                continue;
            }
            for name in r.dataset_attr_names(&dataset).unwrap() {
                attribute(&dataset, &name, r.dataset_attr(&dataset, &name));
            }
        }
        for group in r.visit_groups() {
            all.insert(format!("{group}/"), Vec::new());
        }
        for name in r.dataset_names() {
            let pieces = if name.contains("deleted") {
                Vec::new()
            } else if name == "strings" {
                let strings = r.read_vlen_strings(&name).unwrap();
                strings.into_iter().map(String::into_bytes).collect()
            } else {
                let data = r.read_dataset_raw(&name);
                let data = data.unwrap_or_else(|e| panic!("{when}: {name}: {e}"));
                data.chunks(96).map(<[u8]>::to_vec).collect()
            };
            all.insert(name, pieces);
        }
        all
    }

    /// Every piece `before` a session has is there as it was, or as `after`
    /// it; one only the session has may be unwritten too, and what it deleted
    /// be gone.
    fn assert_readable(
        got: &HashMap<String, Vec<Vec<u8>>>,
        before: &HashMap<String, Vec<Vec<u8>>>,
        after: &HashMap<String, Vec<Vec<u8>>>,
        when: &str,
    ) {
        for (name, before) in before {
            let after = after.get(name);
            let Some(got) = got.get(name) else {
                assert!(after.is_none(), "{when}: no {name}");
                continue;
            };
            let zeros = |piece: &Vec<u8>| piece.iter().all(|&b| b == 0);
            let had = before.iter().rposition(|piece| !zeros(piece));
            let had = had.map_or(0, |last| last + 1);
            assert!(
                got.len() >= had.min(after.map_or(0, Vec::len)),
                "{when}: {name}"
            );
            for (i, piece) in got.iter().enumerate() {
                let new = after.and_then(|a| a.get(i));
                // The extent may be the one of the other: it cuts the piece,
                // or shows nothing written after it.
                let shows = |of: &Vec<u8>| {
                    let (same, past) = piece.split_at(piece.len().min(of.len()));
                    of.starts_with(same) && past.iter().all(|&b| b == 0)
                };
                let known = before.get(i).is_some_and(shows) || new.is_some_and(shows);
                let unwritten = (before.get(i).is_none_or(zeros) || new.is_none()) && zeros(piece);
                assert!(known || unwritten, "{when}: piece {i} of {name}");
            }
        }
    }

    /// A close the disk refuses, whichever of its writes, leaves what the
    /// file had before the session readable, for later sessions too; closed
    /// again on a roomier disk, it has all the session wrote.
    ///
    /// `made` are the steps that make the file, `session` those of the
    /// session on it.
    fn check_closes(label: &str, create: fn(&Path) -> Hdf5Writer, made: Steps, session: Steps) {
        let dir = TmpDir::new(label);
        let made_path = dir.0.join("made.h5");
        let w = create(&made_path);
        for (name, step) in made.0 {
            step(&w).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        w.close().unwrap();
        let before = contents(&made_path, "made");
        let run = |room: Option<usize>| {
            unlimited();
            std::fs::copy(&made_path, dir.file()).unwrap();
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            if let Some(room) = room {
                leave(room);
            }
            let mut refused = Vec::new();
            for (i, (_, step)) in session.0.iter().enumerate() {
                if step(&w).is_err() {
                    refused.push(i);
                }
            }
            (w, refused)
        };
        run(None).0.close().unwrap();
        let after = contents(&dir.file(), "whole");
        let mut closes = 0;
        for room in 0.. {
            let when = format!("{label}, room for {room} blocks");
            let (mut w, refused) = run(Some(room));
            if !refused.is_empty() && room % 4 != 0 {
                continue;
            }
            // What these had goes before the new is written.
            let mut before = before.clone();
            if !refused.is_empty() {
                before.retain(|name, _| name != "strings" && !name.ends_with(" cut"));
            }
            let check = |when: &str| {
                let got = contents(&dir.file(), when);
                assert_readable(&got, &before, &after, when);
                got == after
            };
            if w.try_close(true).is_ok() {
                drop(w);
                assert_eq!(check(&when), refused.is_empty(), "{when}");
                if refused.is_empty() {
                    break;
                }
                continue;
            }
            closes += usize::from(refused.is_empty());

            // Closed again with room for what was refused.
            leave(1 << 20);
            let all = w.is_open();
            for i in refused {
                if all {
                    let (name, step) = &session.0[i];
                    step(&w).unwrap_or_else(|e| panic!("{when}: {name}: {e}"));
                }
            }
            w.try_close(true).unwrap_or_else(|e| panic!("{when}: {e}"));
            drop(w);
            let same = check(&when);
            assert!(same || !all, "{when}: some of the session is lost");

            // Given up, by a close that may not be made again or by none.
            let (mut w, _) = run(Some(room));
            if room % 2 == 0 {
                w.try_close(true).unwrap_err();
                drop(w);
            } else {
                w.close().unwrap_err();
            }
            unlimited();
            check(&format!("{when}, given up"));
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            for name in ["later", "latest"] {
                w.create_dataset(name, u8_type(), &[4096])
                    .and_then(|i| w.write_dataset_raw(i, &noise(4, 4096)))
                    .unwrap();
            }
            w.close().unwrap();
            check(&format!("{when}, written again"));
        }
        assert!(closes > 20, "{label}: {closes} closes were refused");
    }

    fn number(name: &str, value: u8) -> AttributeMessage {
        AttributeMessage::scalar_numeric(name, u8_type(), vec![value])
    }

    /// Links and attributes enough for storage outside the headers.
    fn names(steps: &mut Steps, dataset: &'static str) {
        for i in 0..10u8 {
            steps.add("name a group", move |w| {
                w.create_group("/", &format!("group {i}")).map(drop)
            });
            steps.add("name attributes", move |w| {
                let attribute = number(&format!("attribute {i}"), i);
                w.add_root_attribute(attribute.clone())?;
                w.add_dataset_attribute(at(w, dataset), attribute)
            });
        }
    }

    fn latest_files() -> (Steps, Steps) {
        let (mut made, mut session) = (Steps::default(), Steps::default());
        made.add("create", |w| {
            let (n, c) = ([96 * 12], [96]);
            for name in ["ea", "eaf", "shrunk"] {
                if name == "eaf" {
                    w.create_chunked_dataset_with_pipeline(
                        name,
                        u8_type(),
                        &n,
                        &[MAX],
                        &c,
                        deflate(),
                    )?;
                } else {
                    w.create_chunked_dataset(name, u8_type(), &n, &[MAX], &c)?;
                }
            }
            w.create_fixed_array_dataset_with_pipeline("fa", u8_type(), &n, &c, deflate())?;
            w.create_btree_v2_dataset_with_pipeline(
                "bt2",
                u8_type(),
                &[12, 96],
                &[MAX, MAX],
                &[1, 96],
                deflate(),
            )?;
            w.create_implicit_dataset("implicit", u8_type(), &n, &c)?;
            w.create_single_chunk_dataset_with_pipeline("single", u8_type(), &n, &n, deflate())?;
            w.create_single_chunk_dataset_with_pipeline("unwritten", u8_type(), &n, &n, deflate())?;
            w.create_dataset("contiguous", u8_type(), &n)?;
            w.create_vlen_string_dataset("strings", &strs(&strings(1, 40)), &[40], 1)?;
            Ok(())
        });
        // Of `fa` only half: the session writes chunks between them.
        for (seed, c) in (0..12).enumerate() {
            let data = move || noise(seed as u64, 96);
            made.add("write a chunk", move |w| {
                for name in ["ea", "eaf", "shrunk", "implicit"] {
                    w.write_chunk_at_coords(at(w, name), &[c], &data())?;
                }
                if c % 2 == 0 {
                    w.write_chunk_at_coords(at(w, "fa"), &[c], &data())?;
                }
                w.write_chunk_at_coords(at(w, "bt2"), &[c, 0], &data())
            });
        }
        made.add("write a block", |w| {
            w.write_chunk_at_coords(at(w, "single"), &[0], &noise(2, 96 * 12))?;
            w.write_dataset_raw(at(w, "contiguous"), &noise(3, 96 * 12))
        });

        for c in (0..30u64).step_by(3) {
            for name in ["ea", "eaf", "bt2", "fa"] {
                session.add(&format!("chunk {c} of {name}"), move |w| {
                    let i = at(w, name);
                    let (to, coords): (&[u64], &[u64]) = match name {
                        "bt2" => (&[30, 96], &[c, 0]),
                        _ => (&[96 * 30], &[c]),
                    };
                    match name {
                        "fa" if c >= 12 => return Ok(()),
                        "fa" => {}
                        _ => w.extend_dataset(i, to)?,
                    }
                    w.write_chunk_at_coords(i, coords, &noise(c + 50, 96))
                });
            }
        }
        session.add("write a block", |w| {
            for name in ["single", "unwritten"] {
                w.write_chunk_at_coords(at(w, name), &[0], &noise(4, 96 * 12))?;
            }
            w.write_dataset_raw(at(w, "contiguous"), &noise(5, 96 * 12))
        });
        session.add("write strings", |w| {
            w.write_vlen_strings_slice(at(w, "strings"), 5, &strs(&strings(2, 10)))
        });
        session.add("shrink", |w| {
            w.set_dataset_extent(at(w, "shrunk"), &[96 * 5])
        });
        (made, session)
    }

    /// A file with links and attributes in storage of their own, and a session
    /// that changes and deletes some of each.
    fn named_objects() -> (Steps, Steps) {
        let (mut made, mut session) = (Steps::default(), Steps::default());
        made.add("create", |w| {
            for name in ["kept", "deleted", "deleted later"] {
                w.create_dataset(name, u8_type(), &[96])
                    .and_then(|i| w.write_dataset_raw(i, &noise(1, 96)))?;
            }
            for i in 0..12 {
                w.create_group("/", &format!("group {i}"))?;
            }
            for i in 0..12 {
                for parent in ["/group 0", "/group 1"] {
                    w.create_group(parent, &format!("member {i}"))?;
                }
            }
            w.create_dataset("group 0/deleted too", u8_type(), &[10])?;
            w.create_vlen_string_dataset("deleted strings", &strs(&strings(4, 9)), &[9], 1)?;
            let source = VirtualMapping {
                source_file_name: ".".into(),
                source_dset_name: "kept".into(),
                source_selection: Selection::All,
                virtual_selection: Selection::All,
            };
            let extent = DataspaceMessage::simple(&[96]);
            let mappings = [(source, vec![96])];
            for name in ["mapped", "deleted map"] {
                w.create_virtual_dataset(name, u8_type(), extent.clone(), &mappings)?;
            }
            for name in ["text", "replaced text"] {
                w.set_vlen_string_attribute(AttrTarget::Root, name, name)?;
                w.set_vlen_string_attribute(AttrTarget::Group("group 1"), name, name)?;
            }
            for i in 0..12 {
                let attribute = || number(&format!("attribute {i}"), i);
                w.add_root_attribute(attribute())?;
                for name in ["kept", "deleted"] {
                    w.add_dataset_attribute(at(w, name), attribute())?;
                }
                for name in ["group 0", "group 1"] {
                    w.set_attribute(AttrTarget::Group(name), attribute())?;
                }
            }
            Ok(())
        });
        for (name, len) in [("new", 500), ("newer", 4000)] {
            session.add("delete", move |w| match name {
                "new" => {
                    w.delete_dataset("deleted map")?;
                    w.delete_dataset("deleted strings")?;
                    w.delete_dataset("deleted")
                }
                _ => {
                    w.delete_dataset("deleted later")?;
                    w.delete_group("group 0")
                }
            });
            // What the delete gives up is taken at once.
            session.add("create", move |w| {
                let there = w.dataset_names().iter().any(|n| n == name);
                let i = match there {
                    true => at(w, name),
                    false => w.create_dataset(name, u8_type(), &[len])?,
                };
                w.write_dataset_raw(i, &noise(2, len as usize))
            });
        }
        session.add("change attributes", |w| {
            for i in 0..80 {
                let attribute = || number(&format!("attribute {i}"), 100 + i);
                w.add_root_attribute(attribute())?;
                w.add_dataset_attribute(at(w, "kept"), attribute())?;
                w.set_attribute(AttrTarget::Group("group 1"), attribute())?;
            }
            for target in [AttrTarget::Root, AttrTarget::Group("group 1")] {
                w.set_vlen_string_attribute(target, "replaced text", "another")?;
            }
            Ok(())
        });
        session.add("change links", |w| {
            w.delete_group("group 1/member 3")?;
            w.create_group("/group 1", "another member")?;
            w.delete_group("group 5")?;
            w.create_group("/", "another group").map(drop)
        });
        (made, session)
    }

    #[test]
    fn a_refused_close_leaves_the_names_as_they_were() {
        let (made, session) = named_objects();
        check_closes("names", latest, made, session);
    }

    #[test]
    fn a_refused_close_leaves_the_symbol_tables_as_they_were() {
        let (made, session) = named_objects();
        check_closes("tables", classic, made, session);
    }

    #[test]
    fn a_refused_close_leaves_the_file_as_it_was() {
        let (made, mut session) = latest_files();
        names(&mut session, "ea");
        check_closes("close", latest, made, session);
    }

    /// Its superblock extension lists the free space, which the session
    /// takes from.
    #[test]
    fn a_refused_close_leaves_a_file_with_a_free_list_as_it_was() {
        let create = |path: &Path| {
            let file_space = FileSpaceConfig::new(FileSpaceStrategy::FsmAggr, true, 1);
            let options = FileCreateOptions {
                file_space,
                ..Default::default()
            };
            let mut w = Hdf5Writer::create_with_options(path, options).unwrap();
            w.set_track_times(false);
            w
        };
        let (mut made, session) = latest_files();
        made.add("free", |w| {
            let i = w.create_dataset("freed", u8_type(), &[3000])?;
            w.write_dataset_raw(i, &noise(4, 3000))?;
            w.create_dataset("last", u8_type(), &[10])
                .and_then(|i| w.write_dataset_raw(i, &[1; 10]))?;
            w.delete_dataset("freed")
        });
        check_closes("list", create, made, session);
    }

    #[test]
    fn a_refused_close_leaves_a_classic_file_as_it_was() {
        let (mut made, mut session) = (Steps::default(), Steps::default());
        for name in ["bt1", "bt1f", "emptied", "shrunk"] {
            made.add("create", move |w| {
                let filter = (name != "bt1").then(deflate);
                let n = [96 * 40];
                w.create_btree_v1_dataset(name, u8_type(), &n, &[MAX], &[96], filter)
                    .map(drop)
            });
            for c in 0..40 {
                made.add("write a chunk", move |w| {
                    w.write_chunk_at_coords(at(w, name), &[c], &noise(c, 96))
                });
            }
        }
        made.add("create a block", |w| {
            let i = w.create_dataset("contiguous", u8_type(), &[96])?;
            w.write_dataset_raw(i, &noise(3, 96))
        });
        for c in (0..150u64).step_by(4) {
            for name in ["bt1", "bt1f"] {
                session.add(&format!("chunk {c} of {name}"), move |w| {
                    let i = at(w, name);
                    w.extend_dataset(i, &[96 * 150])?;
                    w.write_chunk_at_coords(i, &[c], &noise(c + 50, 96))
                });
            }
        }
        for (name, to) in [("emptied", 0), ("shrunk", 96 * 3)] {
            session.add("shrink", move |w| w.set_dataset_extent(at(w, name), &[to]));
        }
        session.add("write a block", |w| {
            w.write_dataset_raw(at(w, "contiguous"), &noise(5, 96))
        });
        names(&mut session, "bt1");
        check_closes("classic", classic, made, session);
    }

    /// A chunk at the edge that is filtered once it is whole, or no longer
    /// once it is partial, takes the form the extent in the file asks for.
    #[test]
    fn a_refused_close_leaves_the_chunks_at_the_edge_in_their_form() {
        for headers_grow in [true, false] {
            let (made, session) = edge_files(headers_grow);
            check_closes("edge", latest, made, session);
        }
    }

    /// Space the file has but the disk does not, below the end the headers in
    /// the file know: a chunk or an index block that goes there can be
    /// refused after all, so it is down before anything names it.
    #[test]
    fn a_refused_close_leaves_nothing_named_in_a_hole() {
        for headers_grow in [true, false] {
            let (mut made, mut session) = edge_files(headers_grow);
            made.add("create", |w| {
                w.create_dataset("deleted data", u8_type(), &[1 << 14])?;
                let max = [MAX, MAX];
                w.create_btree_v2_dataset("deleted index", u8_type(), &[400, 4], &max, &[1, 4])?;
                (0..400).try_for_each(|c| {
                    let i = at(w, "deleted index");
                    w.write_chunk_at_coords(i, &[c, 0], &[7; 4])
                })
            });
            let delete = |w: &Hdf5Writer| {
                w.delete_dataset("deleted data")?;
                w.delete_dataset("deleted index")?;
                for (at, len) in w.free_blocks() {
                    punch(at..at + len);
                }
                Ok(())
            };
            let step = ("make a hole".into(), Box::new(delete) as _);
            session.0.insert(0, step);
            check_closes("hole", latest, made, session);
        }
    }

    /// A SWMR flush gives the file the index of a dataset whose edge chunks
    /// change form together with its extent, and one a full disk refuses
    /// leaves both as they were.
    #[test]
    fn a_swmr_flush_writes_the_extent_with_the_form_of_its_chunks() {
        const C: usize = 1 << 15;
        let c = C as u64;
        let rows = noise(1, 6 * C);
        let extensible = (vec![], vec![None]);
        let fixed = (vec![], vec![Some(8 * c)]);
        let btree = (vec![1], vec![None, None]);
        for (row, max) in [extensible, fixed, btree] {
            let shape = |rows: usize| [&[rows as u64], &row[..]].concat();
            let dir = TmpDir::new("swmr-form");
            let file = H5File::options()
                .libver(LibverBound::V114)
                .create(dir.file())
                .unwrap();
            let new = file.new_dataset::<u8>().shape(shape(C + 1000));
            let new = new.chunk(&shape(C)).max_shape(&max).deflate(1);
            let new = new.dont_filter_partial_chunks().create("d").unwrap();
            new.write_raw(&rows[..C + 1000]).unwrap();
            drop(new);
            file.close().unwrap();
            let mut w = SwmrFileWriter::open_append(dir.file()).unwrap();
            let i = w.dataset_index("d").unwrap().unwrap();
            w.start_swmr().unwrap();
            let live = || {
                let r = Hdf5Reader::open_swmr(&dir.file()).unwrap();
                r.read_dataset_raw("d").unwrap()
            };
            let at = |at: usize| [&[at as u64], &vec![0; row.len()][..]].concat();
            let mut dims = C + 1000;
            for to in [2 * C, 4 * C + 7, 3 * C + 9, 6 * C, 5 * C + 1] {
                w.set_extent(i, &shape(to)).unwrap();
                assert_eq!(live(), rows[..dims], "{max:?}: {dims} to {to}");
                if to > dims {
                    w.write_slice(i, &at(dims), &shape(to - dims), &rows[dims..to])
                        .unwrap();
                    leave(0);
                    w.flush().unwrap_err();
                    unlimited();
                    assert_eq!(live(), rows[..dims], "{max:?}: {dims} to {to}");
                }
                w.flush().unwrap();
                assert_eq!(live(), rows[..to], "{max:?}: {dims} to {to}");
                dims = to;
            }
            w.set_extent(i, &shape(4 * C)).unwrap();
            w.write_slice(i, &at(0), &shape(C), &noise(4, C)).unwrap();
            leave(0);
            w.close().unwrap_err();
            unlimited();
            // As it was, where the headers found no room either.
            let got = read(&dir.file(), "d");
            assert!(
                [4 * C, 5 * C + 1].contains(&got.len()),
                "{max:?}: {}",
                got.len()
            );
            assert_eq!(got, rows[..got.len()], "{max:?}");
        }
    }

    /// What waited for the headers of a file is in it once a SWMR session
    /// has begun, and nothing written later waits.
    #[test]
    fn no_index_waits_once_a_swmr_session_has_begun() {
        let dir = TmpDir::new("edge-swmr");
        let (made, session) = edge_files(false);
        let w = latest(&dir.file());
        made.0.iter().for_each(|(_, step)| step(&w).unwrap());
        w.close().unwrap();
        let mut w = Hdf5Writer::open_append(&dir.file()).unwrap();
        session.0.iter().for_each(|(_, step)| step(&w).unwrap());
        w.finalize_for_swmr().unwrap();
        let new = vec![5; 96];
        let names = w.dataset_names();
        for name in &names {
            let i = at(&w, name);
            let coords = [0, 0];
            let rank = w.dataset_dims(i).len();
            w.write_chunk_at_coords(i, &coords[..rank], &new).unwrap();
            w.flush_dataset(i).unwrap();
        }
        let read = contents(&dir.file(), "live");
        w.close().unwrap();
        let closed = contents(&dir.file(), "closed");
        for name in &names {
            let rows = closed[name].concat();
            assert!(rows.iter().take(96).all(|&row| row == 5), "{name}");
            // The record of a single chunk is in the header, for the close.
            assert!(
                name.starts_with("one ") || read[name] == closed[name],
                "{name}"
            );
        }
    }

    /// An index that waits for the headers and is refused at the last close,
    /// whole or in part, keeps its dataset at the extent it had, and the
    /// others get theirs.
    #[test]
    fn a_close_writes_the_headers_of_the_indexes_that_fit() {
        const SETS: [&str; 3] = ["a", "edge", "c"];
        // An extensible array goes on from one data block to the next: the
        // first is written over, and the second is what the disk refuses.
        for (kind, whole, chunks) in [("btree v2", 3, 4), ("extensible array", 5, 21)] {
            let dir = TmpDir::new("waiting");
            let made = dir.0.join("made.h5");
            let rank = if kind == "btree v2" { 2 } else { 1 };
            let w = latest(&made);
            for name in SETS {
                let (dims, max, chunk) = ([96 * whole + 40, 1], [MAX, MAX], [96, 1]);
                let (dims, max, chunk) = (&dims[..rank], &max[..rank], &chunk[..rank]);
                let (u8s, filter) = (u8_type(), deflate());
                let i = if kind == "btree v2" {
                    w.create_btree_v2_dataset_with_pipeline(name, u8s, dims, max, chunk, filter)
                } else {
                    w.create_chunked_dataset_with_pipeline(name, u8s, dims, max, chunk, filter)
                }
                .unwrap();
                if name == "edge" {
                    w.set_dont_filter_partial_chunks(i);
                }
                for c in 0..=whole {
                    w.write_chunk_at_coords(i, &[c, 0][..rank], &noise(c, 96))
                        .unwrap();
                }
            }
            w.close().unwrap();
            let before = contents(&made, "made");
            let run = |room: usize| {
                unlimited();
                std::fs::copy(&made, dir.file()).unwrap();
                let mut w = Hdf5Writer::open_append(&dir.file()).unwrap();
                // From here on it tells what the file writes from what it
                // only reaches past.
                leave(1 << 20);
                write_direct();
                for name in SETS {
                    w.set_dataset_extent(at(&w, name), &[96 * chunks, 1][..rank])
                        .unwrap();
                }
                w.write_chunk_at_coords(at(&w, "edge"), &[chunks - 1, 0][..rank], &noise(9, 96))
                    .unwrap();
                w.handle().flush().unwrap();
                leave(room);
                w.close()
            };
            run(1 << 20).unwrap();
            let after = contents(&dir.file(), "whole");
            let mut kept = 0;
            for room in 0.. {
                let closed = run(room);
                let when = format!("{kind}, room for {room} blocks");
                let got = contents(&dir.file(), &when);
                if closed.is_ok() {
                    assert!(got == after, "{when}");
                    break;
                }
                assert!(got["edge"] == before["edge"], "{when}");
                kept += usize::from(got["a"] == after["a"] && got["c"] == after["c"]);
            }
            assert!(kept > 0, "{kind}");
        }
    }

    /// Datasets whose partial edge chunks go unfiltered, and a session that
    /// moves the edge. Unless its `headers_grow`, only what it writes and the
    /// indexes take room.
    fn edge_files(headers_grow: bool) -> (Steps, Steps) {
        let (mut made, mut session) = (Steps::default(), Steps::default());
        // With the chunk written once the edge has moved.
        let ways: [(&str, &[u64], u64); 5] = [
            ("grown", &[96 * 4], 1),
            ("shrunk", &[200], 1),
            ("absent", &[96 * 4], 3),
            ("cut", &[96 * 3, 96 * 4], 3),
            ("far", &[96 * 8], 6),
        ];
        let one: [(&str, &[u64], u64); 3] = [
            ("grown", &[96], 0),
            ("shrunk", &[40], 0),
            ("grown twice", &[96, 40, 96], 0),
        ];
        let several = ["ea", "fixed", "bt2"]
            .into_iter()
            .flat_map(|kind| ways.map(|way| (kind, way)));
        for (kind, (way, extents, next)) in one.map(|way| ("one", way)).into_iter().chain(several) {
            let name = format!("{kind} {way}");
            let rank = if kind == "bt2" { 2 } else { 1 };
            let created = name.clone();
            made.add("create", move |w| {
                let name = created.as_str();
                let (dims, chunk) = (&[96 * 3 + 40, 1][..rank], &[96, 1][..rank]);
                let (u8s, filter) = (u8_type(), deflate());
                let i = if kind == "one" {
                    let i = w.create_single_chunk_dataset_with_pipeline(
                        name, u8s, chunk, chunk, filter,
                    )?;
                    w.set_dont_filter_partial_chunks(i);
                    if way != "shrunk" {
                        w.set_dataset_extent(i, &[40])?;
                    }
                    return w.write_chunk_at_coords(i, &[0], &noise(0, 96));
                } else if kind == "fixed" {
                    let (max, filter) = ([96 * 8], Some(filter));
                    w.create_fixed_array_dataset_with_max(name, u8s, dims, &max, chunk, filter)?
                } else if kind == "ea" {
                    w.create_chunked_dataset_with_pipeline(name, u8s, dims, &[MAX], chunk, filter)?
                } else {
                    let max = [MAX, MAX];
                    w.create_btree_v2_dataset_with_pipeline(name, u8s, dims, &max, chunk, filter)?
                };
                w.set_dont_filter_partial_chunks(i);
                for c in 0..if way == "absent" { 3 } else { 4 } {
                    w.write_chunk_at_coords(i, &[c, 0][..rank], &noise(c, 96))?;
                }
                Ok(())
            });
            let write = move |w: &Hdf5Writer, name: &str, c: u64, seed: u64| {
                let i = at(w, name);
                let mut rows = noise(seed, 96);
                if kind == "one" {
                    // Zeros from 40 on, which is what a cut to there leaves.
                    rows[40..].fill(0);
                }
                w.write_chunk_at_coords(i, &[c, 0][..rank], &rows)?;
                match headers_grow {
                    true => w.flush_dataset(i),
                    false => Ok(()),
                }
            };
            let written = name.clone();
            session.add("write", move |w| write(w, &written, 0, 7));
            let moved = name.clone();
            session.add("move the edge", move |w| {
                extents
                    .iter()
                    .try_for_each(|&n| w.set_dataset_extent(at(w, &moved), &[n, 1][..rank]))
            });
            let named = name.clone();
            // What is written twice is the same: either is in the file.
            let seed = if kind == "one" { 7 } else { 8 };
            session.add("write on", move |w| write(w, &name, next, seed));
            if !headers_grow {
                continue;
            }
            session.add("name attributes", move |w| {
                (0..20).try_for_each(|i| {
                    let attribute = number(&format!("attribute {i}"), i);
                    w.add_dataset_attribute(at(w, &named), attribute)
                })
            });
        }
        (made, session)
    }
}
