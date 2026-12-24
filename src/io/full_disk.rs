//! A disk that runs out, for the tests of what a refused write leaves behind.
//!
//! The model is a file system's: a file takes room block by block as its
//! blocks are first written, a block it has can always be written again, and
//! a write that needs a block too many stores what fits before it fails.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Error, ErrorKind};
use std::os::unix::fs::MetadataExt;

/// Small, so that a test which steps the room block by block refuses every
/// write of a close in turn.
const BLOCK: u64 = 64;

struct Disk {
    free: usize,
    /// By device and inode.
    files: HashMap<(u64, u64), HashSet<u64>>,
}

thread_local! {
    static DISK: RefCell<Option<Disk>> = const { RefCell::new(None) };
    static DIRECT: Cell<bool> = const { Cell::new(false) };
}

/// Leave this thread's writes `blocks` more blocks than the files it writes
/// already take. A file is known from the first write on, with a block
/// everywhere below its end.
pub(crate) fn leave(blocks: usize) {
    DISK.with_borrow_mut(|d| match d {
        Some(d) => d.free = blocks,
        None => {
            *d = Some(Disk {
                free: blocks,
                files: HashMap::new(),
            })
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

/// End the limit.
pub(crate) fn unlimited() {
    DISK.set(None);
    DIRECT.set(false);
}

fn blocks_of<'d>(disk: &'d mut Disk, file: &File) -> std::io::Result<&'d mut HashSet<u64>> {
    let meta = file.metadata()?;
    Ok(disk
        .files
        .entry((meta.dev(), meta.ino()))
        .or_insert_with(|| (0..meta.len().div_ceil(BLOCK)).collect()))
}

/// How many of the `len` bytes at `offset` the disk takes.
pub(super) fn admit(file: &File, offset: u64, len: usize) -> std::io::Result<usize> {
    DISK.with_borrow_mut(|disk| {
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
        Ok(fits)
    })
}

/// The file now ends at `len`: the blocks past it are free again.
pub(super) fn cut(file: &File, len: u64) -> std::io::Result<()> {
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
    use crate::format::messages::attribute::AttributeMessage;
    use crate::format::messages::dataspace::DataspaceMessage;
    use crate::format::messages::datatype::DatatypeMessage;
    use crate::format::messages::filter::FilterPipeline;
    use crate::format::messages::superblock_ext::FileSpaceStrategy;
    use crate::format::messages::virtual_mapping::VirtualMapping;
    use crate::format::reference::ReferenceTarget;
    use crate::format::selection::Selection;
    use crate::format::LibverBound;
    #[cfg(not(feature = "threadsafe"))]
    use crate::io::file_handle::FileHandle;
    use crate::io::reader::{FileAttr, Hdf5Reader};
    use crate::io::swmr::SwmrWriter;
    use crate::io::writer::{AttrTarget, FileCreateOptions, FileSpaceConfig, Hdf5Writer};
    use crate::io::IoResult;
    use std::path::{Path, PathBuf};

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
            let want = if name == "big" { 0 } else { 7 };
            assert_eq!(read(&dir.file(), name), vec![want; frame], "{name}");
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
            let want = if name == "big" { 0 } else { 7 };
            assert_eq!(read(&dir.file(), name), vec![want; row as usize], "{name}");
        }
    }

    /// Rows over chunks too large for the cache go to the file as the close
    /// writes them out, and one it refuses does not keep the next from it.
    #[test]
    fn a_close_writes_the_chunks_of_a_row_that_fit() {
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
        let got = read(&dir.file(), "wide");
        assert!(got[..WIDTH].iter().all(|&b| b == 0));
        assert!(got[WIDTH..].iter().all(|&b| b == 7));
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
            if name != "big" {
                assert_eq!(read(&dir.file(), name), vec![7; chunks as usize * 4]);
            }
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
        check([2, 2, 1]);
        w.close().unwrap();
        check([2, 2, 1]);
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

    /// [`check_steps`], but the files are the same when `view` says so.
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
                assert_eq!(
                    len, want_len,
                    "{label}: {name} refused after {room} blocks changes the file's length"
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
        for to in [700, 150, 400] {
            steps.add(&format!("early to {to}"), move |w| {
                w.set_dataset_extent(at(w, "early"), &[to])
            });
        }
        for to in [[60, 60], [70, 45], [30, 60], [90, 90]] {
            steps.add(&format!("edge to {to:?}"), move |w| {
                w.set_dataset_extent(at(w, "edge"), &to)
            });
        }
        // The order in which chunks take a hole may differ.
        check_steps_by("extent", latest, steps, |path| {
            ["early", "edge"].map(|name| read(path, name))
        });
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
        check_steps("filtered", latest, steps);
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
            assert!(got.len() >= before.len().min(after.map_or(0, Vec::len)));
            for (i, piece) in got.iter().enumerate() {
                let new = after.and_then(|a| a.get(i));
                let known = [before.get(i), new].contains(&Some(piece));
                let unwritten =
                    (before.get(i).is_none() || new.is_none()) && piece.iter().all(|&b| b == 0);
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
            // The old strings are freed before the new ones are written.
            let mut before = before.clone();
            if !refused.is_empty() {
                before.remove("strings");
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
                let i = w.create_dataset(name, u8_type(), &[len])?;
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
}
