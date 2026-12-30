//! Blocks an earlier session wrote across a page end, where a kill cuts a
//! write: what a crash-safe session writes of them.

use std::io::{BufRead, BufReader};
use std::ops::Range;
use std::path::Path;
use std::process::{Command, Stdio};

use super::{append, appended, commit, options, replay, replay_from_here, PAGE};
use crate::format::checksum::checksum_metadata;
use crate::format::object_header::{OCHK_SIGNATURE, OHDR_SIGNATURE};
use crate::swmr::SwmrFileReader;
use crate::{FileLocking, H5Dataset, H5File, H5FileOptions, H5Type, LibverBound};

/// The block of an object header that holds the attribute `name`, and in it
/// the body of its message.
fn attribute(image: &[u8], name: &str) -> (Range<usize>, Range<usize>) {
    let named = |w: &[u8]| w == name.as_bytes();
    let body = image.windows(name.len()).position(named).unwrap() - 9;
    assert_eq!((image[body - 4], image[body]), (0x0c, 3), "{name}");
    let len = u16::from_le_bytes([image[body - 3], image[body - 2]]);
    let signed = |at: &usize| {
        [OHDR_SIGNATURE, OCHK_SIGNATURE].contains(&image[*at..][..4].try_into().unwrap())
    };
    let start = (0..body).rev().find(signed).unwrap();
    let sealed = |end: &usize| {
        image[end - 4..*end] == checksum_metadata(&image[start..end - 4]).to_le_bytes()
    };
    let end = (body..=image.len()).find(sealed).unwrap();
    (start..end, body..body + usize::from(len))
}

pub(super) fn reseal(image: &mut [u8], block: &Range<usize>) {
    let sum = checksum_metadata(&image[block.start..block.end - 4]);
    image[block.end - 4..block.end].copy_from_slice(&sum.to_le_bytes());
}

/// The attribute that tells the header of `name`.
fn mark(name: &str) -> String {
    format!("<{name}>")
}

fn named(kind: char, before: impl IntoIterator<Item = usize>) -> Vec<(String, usize)> {
    let name = |k| (format!("{kind}{k:03}"), k);
    before.into_iter().map(name).collect()
}

fn is_group(path: &str) -> bool {
    path.rsplit('/').next().unwrap().starts_with('g')
}

fn create_marked(file: &H5File, name: &str) {
    match is_group(name) {
        true => drop(file.create_group(name).unwrap()),
        false => appended(file, name, None),
    }
    set_attr(file, name, &mark(name), &[0i64]);
}

pub(super) fn set_attr<T: H5Type>(file: &H5File, path: &str, name: &str, to: &[T]) {
    if is_group(path) {
        let group = file.root_group().group(path).unwrap();
        group.set_attr_array_numeric(name, to).unwrap();
    } else {
        let dataset = file.dataset_writer(path).unwrap();
        let attr = dataset.new_attr::<T>().shape([to.len() as u64]);
        attr.create(name).unwrap().write_array(to).unwrap();
    }
}

/// Create a file of `objects`, each made by `create`, which marks it, so that
/// the page ends after so many bytes of its header. The headers of datasets go
/// into the file before those of groups.
fn create_across(path: &Path, objects: &[(String, usize)], create: impl Fn(&H5File, &str)) {
    create_across_in(path, H5File::options, objects, create);
}

fn create_across_in(
    path: &Path,
    options: impl Fn() -> H5FileOptions,
    objects: &[(String, usize)],
    create: impl Fn(&H5File, &str),
) {
    let mut pads = vec![300; objects.len()];
    for laid_out in [false, true] {
        let file = options().create(path).unwrap();
        for ((name, _), pad) in objects.iter().zip(&pads) {
            let before = format!("{name}-pad");
            create_marked(&file, &before);
            set_attr(&file, &before, "pad", &vec![0u8; *pad]);
            create(&file, name);
        }
        file.close().unwrap();
        let image = std::fs::read(path).unwrap();
        let mut moved = 0;
        for ((name, before), pad) in objects.iter().zip(&mut pads) {
            let (block, _) = attribute(&image, &mark(name));
            let more = (2 * PAGE - (block.start + moved) % PAGE - before) % PAGE;
            assert!(!laid_out || more == 0 && block.len() > *before, "{name}");
            *pad += more;
            moved += more;
        }
    }
}

fn read_attr(file: &H5File, path: &str, name: &str) -> i64 {
    let attr = match is_group(path) {
        true => file.root_group().group(path).unwrap().attr(name),
        false => file.dataset(path).unwrap().attr(name),
    };
    attr.unwrap().read_numeric().unwrap()
}

/// Each object is linked twice, from groups that no later session writes, so
/// one whose header moved is found as it was.
#[test]
fn headers_across_a_page_survive_a_kill_anywhere() {
    replay("headers-across", |path| {
        let mut objects = named('d', [32, 40, 44, 50, 60, 100, 140]);
        // Where the page ends in the first bytes, a header has no room there
        // to name another block: a group's changes past them.
        objects.extend(named('g', [1, 6, 7, 12, 30, 60, 90]));
        create_across(path, &objects, create_marked);
        let file = H5File::open_rw(path).unwrap();
        let links = file.create_group("links").unwrap();
        for (name, _) in &objects {
            links.link(name, &format!("/{name}")).unwrap();
        }
        file.close().unwrap();
        replay_from_here(path);
        for n in 1..=2i64 {
            let file = options().open_rw(path).unwrap();
            for (name, _) in &objects {
                if !is_group(name) {
                    append(&file, name, n as usize, 1);
                }
                set_attr(&file, name, &mark(name), &[n]);
                set_attr(&file, name, &format!("n{n}"), &[n]);
            }
            file.close().unwrap();
            commit();
            let file = H5File::open(path).unwrap();
            for (name, _) in &objects {
                for path in [name.clone(), format!("links/{name}")] {
                    assert_eq!(read_attr(&file, &path, &mark(name)), n, "{path}");
                    assert_eq!(read_attr(&file, &path, &format!("n{n}")), n, "{path}");
                    if !is_group(name) {
                        assert_eq!(file.dataset(&path).unwrap().shape().unwrap(), [n as u64]);
                    }
                }
            }
        }
    });
}

/// An object the reopen keeps by its bytes, for a message beside it that it
/// cannot decode, has its header written in the same way.
#[test]
fn a_kept_header_across_a_page_keeps_its_place() {
    let path = std::env::temp_dir().join(format!("kept-across-{}.h5", std::process::id()));
    let objects = named('d', [40, 60, 90]);
    create_across(&path, &objects, create_marked);
    let file = H5File::open_rw(&path).unwrap();
    create_marked(&file, "g");
    let group = file.root_group().group("g").unwrap();
    for (name, _) in &objects {
        group.link(name, &format!("/{name}")).unwrap();
        file.root_group().delete_link(name).unwrap();
    }
    file.close().unwrap();
    let mut image = std::fs::read(&path).unwrap();
    let (block, body) = attribute(&image, &mark("g"));
    image[body.start] = 9;
    reseal(&mut image, &block);
    std::fs::write(&path, &image).unwrap();

    let file = options().open_rw(&path).unwrap();
    for (name, _) in &objects {
        set_attr(&file, &format!("g/{name}"), &mark(name), &[7i64]);
    }
    file.close().unwrap();
    let file = H5File::open(&path).unwrap();
    for (name, _) in &objects {
        assert_eq!(read_attr(&file, &format!("g/{name}"), &mark(name)), 7);
    }
    std::fs::remove_file(&path).ok();
}

/// Loading a header with two null messages side by side makes them one, and a
/// close without the option writes that back.
#[test]
fn a_loaded_header_across_a_page_survives_a_kill_anywhere() {
    replay("loaded-across", |path| {
        let objects = named('d', (1..=12).map(|k| k * 18));
        let unused = |name: &str| ["u", "v"].map(|kind| format!("{kind}{name}"));
        create_across(path, &objects, |file, name| {
            create_marked(file, name);
            for unused in unused(name) {
                set_attr(file, name, &unused, &[1i32]);
            }
        });
        let mut image = std::fs::read(path).unwrap();
        for unused in objects.iter().flat_map(|(name, _)| unused(name)) {
            let (block, body) = attribute(&image, &unused);
            image[body.start - 4] = 0;
            image[body].fill(0);
            reseal(&mut image, &block);
        }
        let load = |options: H5FileOptions| {
            std::fs::write(path, &image).unwrap();
            replay_from_here(path);
            let file = options.open_rw(path).unwrap();
            for (name, _) in &objects {
                file.dataset(name).unwrap().read_raw::<i32>().unwrap();
            }
            file.close().unwrap();
        };
        load(H5File::options());
        assert!(std::fs::read(path).unwrap() != image, "nothing to write");
        load(options());
        commit();
    });
}

/// A header that takes more than a page is given the start of one, for the
/// next session to keep: here, the place behind the first ends a page 20 bytes
/// into the second.
#[test]
fn a_header_larger_than_a_page_is_made_to_survive_a_kill() {
    replay("made-larger", |path| {
        let mut pad = 5000;
        for _ in 0..2 {
            let file = options().create(path).unwrap();
            for (name, pad) in [("d1", pad), ("d2", 5000)] {
                create_marked(&file, name);
                set_attr(&file, name, "pad", &vec![0u8; pad]);
            }
            file.close().unwrap();
            let image = std::fs::read(path).unwrap();
            let (block, _) = attribute(&image, &mark("d2"));
            pad += (2 * PAGE - 20 - block.start % PAGE) % PAGE;
        }
        replay_from_here(path);
        for n in 1..=2 {
            let file = options().open_rw(path).unwrap();
            append(&file, "d2", n, 1);
            file.close().unwrap();
            commit();
        }
    });
}

#[test]
fn what_a_header_gives_up_past_its_page_is_used_again() {
    let path = std::env::temp_dir().join(format!("given-up-{}.h5", std::process::id()));
    let file = options().create(&path).unwrap();
    create_marked(&file, "d");
    set_attr(&file, "d", "pad", &[0u8; 20000]);
    file.close().unwrap();
    let file = options().open_rw(&path).unwrap();
    set_attr(&file, "d", &mark("d"), &[1i64]);
    file.close().unwrap();
    let size = || std::fs::metadata(&path).unwrap().len();
    let had = size();
    let file = H5File::open_rw(&path).unwrap();
    create_marked(&file, "g");
    set_attr(&file, "g", "pad", &[0u8; 15000]);
    file.close().unwrap();
    assert!(size() <= had);
    std::fs::remove_file(&path).ok();
}

/// The record of a chunk and the checksum over it are pages apart but for the
/// last chunks of an array, here one unpaged and one paged.
#[test]
#[cfg(feature = "deflate")]
fn records_across_a_page_survive_a_kill_anywhere() {
    replay("records-across", |path| {
        let sets = [("flat", 600), ("paged", 1100)];
        let file = options().create(path).unwrap();
        for (name, chunks) in sets {
            let dataset = file.new_dataset::<i32>().shape([chunks]).chunk(&[1]);
            let dataset = dataset.deflate(4).create(name).unwrap();
            let values: Vec<i32> = (0..chunks as i32).collect();
            dataset.write_raw(&values).unwrap();
        }
        file.close().unwrap();
        replay_from_here(path);
        for n in 0..4 {
            let file = options().open_rw(path).unwrap();
            for (name, chunks) in sets {
                let at = [0, 280, chunks / 2, chunks - 1][n];
                let dataset = file.dataset(name).unwrap();
                dataset.write_slice(&[at], &[1], &[-1i32]).unwrap();
            }
            file.close().unwrap();
            commit();
        }
    });
}

/// The record of a single chunk and the elements of a compact dataset are in
/// the header, and go there without it: the record at a flush, the elements
/// once the strings they replaced take up much of the file.
#[test]
#[cfg(feature = "deflate")]
fn data_in_a_header_across_a_page_survives_a_kill_anywhere() {
    use crate::format::messages::datatype::DatatypeMessage;
    let text = "text ".repeat(4000);
    let texts = [text.as_str(); 4];
    replay("data-in-header", |path| {
        let mut objects = named('c', [80, 140, 200]);
        objects.extend(named('s', [40, 60, 80, 100, 120, 140]));
        create_across(path, &objects, |file, name| {
            if name.starts_with('c') {
                let dataset = file.new_dataset::<u8>().shape([4]).compact();
                let dataset = dataset.datatype(DatatypeMessage::vlen_string_utf8());
                dataset.create(name).unwrap();
            } else {
                let dataset = file.new_dataset::<i32>().shape([8]).chunk(&[8]);
                dataset.deflate(4).create(name).unwrap();
            }
            set_attr(file, name, &mark(name), &[0i64]);
        });
        for (n, options) in [(0, H5File::options()), (1, options()), (2, options())] {
            let file = options.open_rw(path).unwrap();
            for (name, _) in &objects {
                let dataset = file.dataset(name).unwrap();
                if name.starts_with('s') {
                    dataset.write_raw(&[n; 8]).unwrap();
                    dataset.flush().unwrap();
                    continue;
                }
                for _ in 0..2 {
                    dataset.write_vlen_strings_slice(0, &texts).unwrap();
                }
            }
            file.close().unwrap();
            match n {
                0 => replay_from_here(path),
                _ => commit(),
            }
        }
    });
}

fn numbers(count: usize) -> Vec<i32> {
    (0..count as i32).collect()
}

/// Create the dataset "e" with the index of which `sign` signs a block, whose
/// first `chunks` chunks each hold their number, where the page ends `before`
/// bytes into the last block so signed, and `header` bytes into its header.
fn lay_index_across(
    path: &Path,
    libver: LibverBound,
    (sign, before): (&[u8], usize),
    chunks: usize,
    header: Option<usize>,
) {
    let room = chunks as u64 + 3;
    let (shape, max) = match sign {
        b"BTHD" => (vec![room, 1], vec![None; 2]),
        b"FAHD" => (vec![room], vec![Some(room)]),
        _ => (vec![room], vec![None]),
    };
    let mut pads = (2 * PAGE, 300);
    for laid_out in [false, true] {
        let file = H5File::options().libver(libver).create(path).unwrap();
        let padding = file.new_dataset::<u8>().shape([pads.0 as u64]);
        let padding = padding.create("padding").unwrap();
        padding.write_raw(&vec![0u8; pads.0]).unwrap();
        file.close().unwrap();
        let file = H5File::open_rw(path).unwrap();
        file.set_libver_bound(libver).unwrap();
        if header.is_some() {
            create_marked(&file, "between");
            set_attr(&file, "between", "pad", &vec![0u8; pads.1]);
        }
        let dataset = file.new_dataset::<i32>().shape(&shape).max_shape(&max);
        let dataset = dataset.chunk(&vec![1; shape.len()]).create("e").unwrap();
        let mut count = shape.clone();
        count[0] = chunks as u64;
        dataset
            .write_slice(&vec![0; count.len()], &count, &numbers(chunks))
            .unwrap();
        if header.is_some() {
            set_attr(&file, "e", &mark("e"), &[0i64]);
        }
        file.close().unwrap();
        let image = std::fs::read(path).unwrap();
        let at = image.windows(sign.len()).rposition(|w| w == sign).unwrap();
        let more = (2 * PAGE - at % PAGE - before) % PAGE;
        assert!(!laid_out || more == 0, "{path:?}");
        pads.0 += more;
        if let Some(before) = header {
            let at = attribute(&image, &mark("e")).0.start + more;
            let more = (2 * PAGE - at % PAGE - before) % PAGE;
            assert!(!laid_out || more == 0, "{path:?}");
            pads.1 += more;
        }
    }
}

/// Make `change` to a file of [`lay_index_across`] in three sessions. A change
/// leaves the shape or makes it smaller, and tells how many chunks hold their
/// number after it.
fn index_across(
    name: &str,
    libver: LibverBound,
    block: (&[u8], usize),
    chunks: usize,
    change: impl Fn(&Path, usize) -> usize,
) {
    replay(name, |path| {
        lay_index_across(path, libver, block, chunks, None);
        replay_from_here(path);
        for n in 0..3 {
            let count = change(path, n);
            commit();
            let dataset = H5File::open(path).unwrap().dataset("e").unwrap();
            let read = dataset.read_raw::<i32>().unwrap();
            assert_eq!(read[..count], numbers(count), "{name}");
        }
    });
}

fn first_column(dataset: &H5Dataset, at: usize) -> Vec<u64> {
    let mut start = vec![0; dataset.shape().unwrap().len()];
    start[0] = at as u64;
    start
}

fn fill_one(path: &Path, at: usize) -> usize {
    let file = options().open_rw(path).unwrap();
    let dataset = file.dataset("e").unwrap();
    let start = first_column(&dataset, at);
    dataset
        .write_slice(&start, &vec![1; start.len()], &[at as i32])
        .unwrap();
    file.close().unwrap();
    at + 1
}

pub(super) fn fill_one_swmr(path: &Path, at: usize) -> usize {
    let file = H5File::open(path).unwrap();
    let start = first_column(&file.dataset("e").unwrap(), at);
    file.close().unwrap();
    let mut writer = options().open_swmr(path).unwrap();
    writer.start_swmr().unwrap();
    // On Windows a reader's lock would refuse the writer's writes.
    let mut reader = SwmrFileReader::open_with_locking(path, FileLocking::Disabled).unwrap();
    assert_eq!(reader.read_dataset::<i32>("e").unwrap()[at], 0);
    let dataset = writer.dataset_index("e").unwrap().unwrap();
    let value = (at as i32).to_le_bytes();
    writer
        .write_chunks_at(dataset, &[(&start, &value)])
        .unwrap();
    writer.flush().unwrap();
    reader.refresh().unwrap();
    assert_eq!(reader.read_dataset::<i32>("e").unwrap()[at], at as i32);
    writer.close().unwrap();
    at + 1
}

pub(super) fn append_by_swmr(path: &Path, names: &[&str]) {
    let mut writer = options().open_swmr(path).unwrap();
    writer.start_swmr().unwrap();
    for name in names {
        let dataset = writer.dataset_index(name).unwrap().unwrap();
        writer.append_frame(dataset, &7i32.to_le_bytes()).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
}

/// Of 300 chunks some are in data blocks a super block names, which do not
/// move with the blocks that are written over in place.
#[test]
fn an_extensible_array_across_a_page_survives_a_kill_anywhere() {
    let across = |name, block, chunks, change: fn(&Path, usize) -> usize| {
        index_across(name, LibverBound::V110, block, chunks, change)
    };
    across("array-data-block", (b"EADB", 100), 8, |path, n| {
        fill_one(path, 8 + n)
    });
    across("array-index-block", (b"EAIB", 100), 3, |path, n| {
        fill_one(path, 3 + n)
    });
    across("array-header", (b"EAHD", 64), 300, |path, n| {
        fill_one(path, 300 + n)
    });
    across("array-shrink", (b"EADB", 100), 8, |path, n| {
        let file = options().open_rw(path).unwrap();
        let dataset = file.dataset("e").unwrap();
        dataset.set_extent(&[7 - n as u64]).unwrap();
        file.close().unwrap();
        7 - n
    });
    across("array-swmr", (b"EADB", 100), 8, |path, n| {
        fill_one_swmr(path, 8 + n)
    });
    across("array-header-swmr", (b"EAHD", 64), 300, |path, n| {
        fill_one_swmr(path, 300 + n)
    });
}

/// The dataset's header holds the shape, which grows with each frame.
#[test]
fn a_header_across_a_page_survives_a_kill_of_a_swmr_writer() {
    for before in [62, 78] {
        let header = (&b"OHDR"[..], before);
        index_across("header-swmr", LibverBound::V110, header, 8, |path, _| {
            append_by_swmr(path, &["e"]);
            8
        });
    }
}

/// A crash-safe session left few of the header's messages in the page its
/// chunk 0 begins in, and one without the option put the others across the
/// next page end: the checksum over the shape comes after it.
#[test]
fn the_rest_of_a_header_across_a_page_survives_a_kill_of_a_swmr_writer() {
    replay("header-rest-swmr", |path| {
        let mut pad = 2 * PAGE;
        for laid_out in [false, true] {
            lay_index_across(path, LibverBound::V110, (b"OHDR", 40), 8, None);
            for (n, options) in [options(), H5File::options()].into_iter().enumerate() {
                let file = options.open_rw(path).unwrap();
                file.set_libver_bound(LibverBound::V110).unwrap();
                if n == 1 {
                    let between = file.new_dataset::<u8>().shape([pad as u64]);
                    let between = between.create("between").unwrap();
                    between.write_raw(&vec![0u8; pad]).unwrap();
                }
                set_attr(&file, "e", &mark(["cut", "rest"][n]), &[0i64]);
                file.close().unwrap();
            }
            let image = std::fs::read(path).unwrap();
            let (rest, _) = attribute(&image, &mark("rest"));
            assert!(image[rest.start..].starts_with(&OCHK_SIGNATURE));
            let more = (2 * PAGE - (rest.end - 4) % PAGE) % PAGE;
            assert!(!laid_out || more == 0);
            pad += more;
        }
        replay_from_here(path);
        append_by_swmr(path, &["e"]);
        commit();
    });
}

fn example(name: &str, path: &Path) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    std::fs::copy(fixtures.join(name), path).unwrap();
}

fn start_swmr_only(path: &Path) {
    replay_from_here(path);
    let mut writer = options().open_swmr(path).unwrap();
    writer.start_swmr().unwrap();
    writer.close().unwrap();
    commit();
}

/// Where the page ends in the first bytes of a header there is no room to name
/// another block, so one the session does not change stays as it is, and with
/// it the index it names.
#[test]
fn a_header_a_page_end_leaves_no_room_in_survives_a_swmr_start() {
    replay("swmr-start-libhdf5", |path| {
        example("swmr_untouched_header_across_page.h5", path);
        start_swmr_only(path);
    });
    for (sign, chunks) in [(b"BTHD", 90), (b"FAHD", 1000), (b"EAHD", 300)] {
        replay("swmr-start-index", |path| {
            lay_index_across(path, LibverBound::V110, (sign, 20), chunks, Some(20));
            start_swmr_only(path);
        });
    }
    replay("swmr-start", |path| {
        let objects = named('g', [6, 12, 24, 40, 54, 62]);
        let timed = || {
            let options = H5File::options().libver(LibverBound::V110);
            options.track_times(true)
        };
        create_across_in(path, timed, &objects, create_marked);
        let mut image = std::fs::read(path).unwrap();
        for (name, _) in &objects {
            let (block, _) = attribute(&image, &mark(name));
            image[block.start + 6..][..16].fill(1);
            reseal(&mut image, &block);
        }
        std::fs::write(path, &image).unwrap();
        start_swmr_only(path);
    });
}

/// libhdf5 finds an index by the address the dataset's header had when it
/// opened the dataset, and reads nothing of it before the first chunk.
#[test]
fn a_reader_let_in_before_a_chunk_is_written_reads_it() {
    const READER: &str = r#"
import sys, h5py
with h5py.File(sys.argv[1], "r", libver="latest", swmr=True) as f:
    d = f[sys.argv[2]]
    print("open", flush=True)
    sys.stdin.read()
    print(d[int(sys.argv[3])].flat[0])
"#;
    let path = std::env::temp_dir().join(format!("let-in-{}.h5", std::process::id()));
    let reads = |py: &Path, name: &str, chunk: &[u64], at: usize, len: usize| {
        let mut writer = options().open_swmr(&path).unwrap();
        writer.start_swmr().unwrap();
        let mut reader = Command::new(py)
            .args(["-I", "-c", READER])
            .arg(&path)
            .args([name, &at.to_string()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut said = BufReader::new(reader.stdout.take().unwrap()).lines();
        assert_eq!(said.next().unwrap().unwrap(), "open");
        let dataset = writer.dataset_index(name).unwrap().unwrap();
        let values = 77i32.to_le_bytes().repeat(len);
        writer
            .write_chunks_at(dataset, &[(chunk, &values)])
            .unwrap();
        writer.flush().unwrap();
        drop(reader.stdin.take());
        let read = said.next().map(Result::unwrap);
        assert_eq!(read.as_deref(), Some("77"), "{name}, {chunk:?}");
        assert!(reader.wait().unwrap().success());
        writer.close().unwrap();
    };
    for py in crate::test_python::pythons("a reader let in") {
        example("swmr_gzip_fixed_array_header_across_page.h5", &path);
        if cfg!(feature = "deflate") {
            reads(&py, "d", &[0], 0, 4);
        }
        for (sign, chunks) in [(b"BTHD", 90), (b"FAHD", 1000), (b"EAHD", 300)] {
            for header in [None, Some(20)] {
                lay_index_across(&path, LibverBound::V110, (sign, 20), chunks, header);
                let file = H5File::open(&path).unwrap();
                let start = first_column(&file.dataset("e").unwrap(), chunks);
                file.close().unwrap();
                reads(&py, "e", &start, chunks, 1);
            }
        }
    }
    std::fs::remove_file(&path).ok();
}

/// The header of a v2 B-tree counts the chunks, that of a fixed array names a
/// data block that moves, here one larger than a page.
#[test]
fn an_index_header_across_a_page_survives_a_kill_anywhere() {
    for (name, block, chunks) in [
        ("tree-header", (&b"BTHD"[..], 32), 90),
        ("fixed-array-header", (b"FAHD", 22), 1000),
    ] {
        index_across(name, LibverBound::V110, block, chunks, |path, n| {
            fill_one(path, chunks + n)
        });
        let swmr = format!("{name}-swmr");
        index_across(&swmr, LibverBound::V110, block, chunks, |path, n| {
            fill_one_swmr(path, chunks + n)
        });
    }
}

/// A version 1 node has no checksum, so one cut in its write is read.
#[test]
fn a_tree_root_across_a_page_survives_a_kill_anywhere() {
    let root = (&b"TREE\x01"[..], 351);
    index_across("tree-root", LibverBound::V18, root, 20, |path, n| {
        fill_one(path, 20 + n)
    });
}
