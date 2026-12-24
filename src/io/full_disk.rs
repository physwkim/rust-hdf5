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
    use crate::format::messages::dataspace::DataspaceMessage;
    use crate::format::messages::datatype::DatatypeMessage;
    use crate::format::messages::filter::FilterPipeline;
    use crate::format::reference::ReferenceTarget;
    use crate::format::selection::Selection;
    use crate::format::LibverBound;
    #[cfg(not(feature = "threadsafe"))]
    use crate::io::file_handle::FileHandle;
    use crate::io::reader::Hdf5Reader;
    use crate::io::swmr::SwmrWriter;
    use crate::io::writer::{AttrTarget, FileCreateOptions, Hdf5Writer};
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
}
