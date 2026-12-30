//! Chunks written again at another stored length, over the blocks they had.

use super::file_length::end;
use super::*;
use crate::format::messages::filter::{Filter, FILTER_FLETCHER32};
use crate::io::writer::ChunkBytes;

pub(super) const C: u64 = 1024;

/// Chunks of one column, compressed, in each index that records a length.
pub(super) const KINDS: [&str; 5] = ["one", "fixed", "ea", "bt2", "bt1"];

pub(super) fn create(kind: &str, path: &Path) -> Hdf5Writer {
    match kind {
        "bt1" => classic(path),
        _ => latest(path),
    }
}

pub(super) fn rank(kind: &str) -> usize {
    if kind == "bt2" {
        2
    } else {
        1
    }
}

/// The dataset `d` of `rows` rows, which can grow unless it is of one chunk.
pub(super) fn define(w: &Hdf5Writer, kind: &str, rows: u64) -> IoResult<usize> {
    define_with(w, kind, rows, deflate())
}

fn define_with(w: &Hdf5Writer, kind: &str, rows: u64, filter: FilterPipeline) -> IoResult<usize> {
    let u8s = u8_type();
    let (dims, max) = (&[rows, 1][..rank(kind)], &[MAX, MAX][..rank(kind)]);
    let chunk = &[C, 1][..rank(kind)];
    match kind {
        "one" => w.create_single_chunk_dataset_with_pipeline("d", u8s, dims, dims, filter),
        "fixed" => {
            let max = [C * 3000];
            w.create_fixed_array_dataset_with_max("d", u8s, dims, &max, chunk, Some(filter))
        }
        "ea" => w.create_chunked_dataset_with_pipeline("d", u8s, dims, max, chunk, filter),
        "bt2" => w.create_btree_v2_dataset_with_pipeline("d", u8s, dims, max, chunk, filter),
        _ => w.create_btree_v1_dataset("d", u8s, dims, max, chunk, Some(filter)),
    }
}

/// Chunk `c` as session `s` writes it: of another stored length each time.
fn bytes(c: u64, s: u64) -> Vec<u8> {
    noise(c * 7 + s, C as usize)
}

pub(super) fn put(w: &Hdf5Writer, kind: &str, c: u64, bytes: &[u8]) -> IoResult<()> {
    w.write_chunk_at_coords(at(w, "d"), &[c, 0][..rank(kind)], bytes)
}

fn size(path: &Path) -> u64 {
    std::fs::metadata(path).unwrap().len()
}

/// A kill between any two writes leaves a chunk as one of its writes had it:
/// longer, shorter or stored as it is, its bytes are nowhere in the file under
/// a length or a filter mask of others. Fletcher32 has its sum in the last
/// bytes, and zstd takes none after its frame.
#[test]
fn a_kill_leaves_a_chunk_written_again_readable() {
    unlimited();
    let mut summed = deflate();
    summed.filters.push(Filter {
        id: FILTER_FLETCHER32,
        flags: 0,
        cd_values: Vec::new(),
        name: None,
    });
    let mut filters = vec![("deflate", deflate()), ("fletcher32", summed)];
    if cfg!(feature = "zstd") {
        filters.push(("zstd", FilterPipeline::zstd(1)));
    }
    // How many bytes of each write do not compress; where all of them do not,
    // the chunk is stored as it is.
    let writes = [300, 500, 200, 900, C, 400, C, 100, 700, 650, 90];
    let value = |n: usize| {
        let mut bytes = noise(n as u64 * 5 + 4, C as usize * 2);
        bytes.truncate(writes[n] as usize);
        bytes.resize(C as usize, 0);
        bytes
    };
    let mut lost = Vec::new();
    for (kind, (name, filter)) in KINDS
        .iter()
        .flat_map(|&k| filters.iter().map(move |f| (k, f)))
    {
        let dir = TmpDir::new("rewritten-kill");
        let w = create(kind, &dir.file());
        define_with(&w, kind, C, filter.clone()).unwrap();
        put(&w, kind, 0, &value(0)).unwrap();
        w.close().unwrap();
        let had = std::fs::read(dir.file()).unwrap();
        let w = Hdf5Writer::open_append(&dir.file()).unwrap();
        write_uncached();
        remember();
        for (n, &len) in writes.iter().enumerate().skip(1) {
            let (data, coords) = (&value(n)[..], &[0, 0][..rank(kind)]);
            let bytes = match len {
                C => ChunkBytes::Prefiltered {
                    data,
                    filter_mask: (1 << filter.filters.len()) - 1,
                },
                _ => ChunkBytes::Unfiltered(data),
            };
            w.write_chunk_at_coords_inner(at(&w, "d"), coords, bytes)
                .unwrap();
        }
        w.close().unwrap();
        let left = dir.0.join("left.h5");
        let mut last = 0;
        kills(had, |n, file| {
            std::fs::write(&left, file).unwrap();
            let r = Hdf5Reader::open(&left).unwrap();
            let got = r.read_slice("d", &[0, 0][..rank(kind)], &[C, 1][..rank(kind)]);
            match (got.as_ref().ok()).and_then(|got| (0..writes.len()).find(|&n| *got == value(n)))
            {
                Some(write) => last = write,
                None => lost.push(format!(
                    "{kind}, {name}: {n} writes, after {} bytes {}: {:?}",
                    writes[last],
                    writes.get(last + 1).unwrap_or(&0),
                    got.map(|_| "other bytes")
                )),
            }
        });
        unlimited();
    }
    assert!(lost.is_empty(), "{} lost:\n{}", lost.len(), lost.join("\n"));
}

/// Sessions on end that write chunks again, or cut some off and write them
/// anew, use the space of the old ones: the file grows by less than a quarter
/// of what they write, for the holes between chunks a close forgets.
#[test]
fn sessions_that_rewrite_chunks_use_their_space_again() {
    unlimited();
    const SESSIONS: u64 = 60;
    for kind in KINDS {
        let n = if kind == "one" { 1 } else { 40 };
        for cut in [false, true] {
            if cut && kind == "one" {
                continue;
            }
            let dir = TmpDir::new("flat");
            let made = |s: u64| {
                let w = create(kind, &dir.file());
                define(&w, kind, C * n).unwrap();
                (0..n).for_each(|c| put(&w, kind, c, &bytes(c, s)).unwrap());
                w.close().unwrap();
                size(&dir.file())
            };
            let once = (0..5).map(made).max().unwrap();
            let mut have = vec![4; n as usize];
            for s in 0..SESSIONS {
                let w = Hdf5Writer::open_append(&dir.file()).unwrap();
                if cut {
                    for rows in [C * n / 2, C * n] {
                        let i = at(&w, "d");
                        w.set_dataset_extent(i, &[rows, 1][..rank(kind)]).unwrap();
                    }
                }
                for c in if cut { n / 2 } else { 0 }..n {
                    put(&w, kind, c, &bytes(c, s)).unwrap();
                    have[c as usize] = s;
                }
                w.close().unwrap();
            }
            let got = read(&dir.file(), "d");
            for (c, got) in got.chunks(C as usize).enumerate() {
                assert!(got == bytes(c as u64, have[c]), "{kind}, {cut}: chunk {c}");
            }
            let end = size(&dir.file());
            let most = once + SESSIONS * once / 4;
            assert!(end < most, "{kind}, {cut}: {end}, {once} at once");
        }
    }
}

/// So do sessions that append less than a chunk each. A chunk filled up costs
/// its unfiltered size once where partial chunks go unfiltered, and the leaf
/// of a v2 B-tree that names the next one.
#[test]
fn sessions_that_append_keep_the_file_flat() {
    unlimited();
    const SESSIONS: u64 = 120;
    const ROWS: u64 = C / 8 + 1;
    for (kind, partial) in ["fixed", "ea", "bt2", "bt1"]
        .into_iter()
        .flat_map(|kind| [(kind, false), (kind, true)])
        .filter(|&case| case != ("bt1", true))
    {
        let dir = TmpDir::new("append");
        let whole = noise(4, (SESSIONS * ROWS) as usize);
        let extent = |rows: u64| [rows, 1][..rank(kind)].to_vec();
        let append = |w: &Hdf5Writer, from: u64, rows: u64| {
            let i = at(w, "d");
            w.set_dataset_extent(i, &extent(from + rows)).unwrap();
            let (start, count) = (&[from, 0][..rank(kind)], extent(rows));
            let new = &whole[from as usize..][..rows as usize];
            w.write_slice(i, start, &count, new).unwrap();
        };
        let start = || {
            let w = create(kind, &dir.file());
            let i = define(&w, kind, 0).unwrap();
            if partial {
                w.set_dont_filter_partial_chunks(i);
            }
            w
        };
        let w = start();
        append(&w, 0, SESSIONS * ROWS);
        w.close().unwrap();
        let once = size(&dir.file());

        start().close().unwrap();
        for s in 0..SESSIONS {
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            append(&w, s * ROWS, ROWS);
            w.close().unwrap();
        }
        assert!(read(&dir.file(), "d") == whole, "{kind}, {partial}");
        let end = size(&dir.file());
        let unfiltered = if partial { C } else { 0 };
        let leaf = if kind == "bt2" { 2048 } else { 0 };
        let most = once * 5 / 4 + SESSIONS * ROWS / C * (unfiltered + leaf);
        assert!(end < most, "{kind}, {partial}: {end}, {once} at once");

        for s in 0..SESSIONS {
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            let last = SESSIONS * ROWS - 1;
            let start = &[last, 0][..rank(kind)];
            w.write_slice(at(&w, "d"), start, &extent(1), &[s as u8])
                .unwrap();
            w.close().unwrap();
        }
        let again = size(&dir.file());
        assert!(again <= end + 64, "{kind}, {partial}: {end}, then {again}");
    }
}

/// Chunks whose records lie in every sort of block an index has: the header
/// and each block it leads to, paged ones too, and more than one leaf.
fn places(kind: &str) -> Vec<u64> {
    match kind {
        "one" => vec![0],
        "fixed" => vec![0, 1, 1023, 1024, 2047, 2048, 2999],
        "ea" => vec![0, 3, 4, 19, 20, 52, 1000, 5000, 40_000, 140_000],
        _ => (0..300).collect(),
    }
}

/// A chunk written again is found in the file a refused close leaves, as it
/// was or as written, wherever its record is.
#[test]
fn a_refused_close_leaves_rewritten_chunks_readable() {
    for kind in KINDS {
        let dir = TmpDir::new("rewritten");
        let made = dir.0.join("made.h5");
        unlimited();
        let places = places(kind);
        let rows = C * (places.last().unwrap() + 1);
        let w = create(kind, &made);
        define(&w, kind, rows).unwrap();
        for &c in &places {
            put(&w, kind, c, &bytes(c, 0)).unwrap();
        }
        w.close().unwrap();
        let (mut refused, mut changed) = (0, 0);
        let step = if places.len() > 100 { 7 } else { 3 };
        for room in (0..).step_by(step) {
            std::fs::copy(&made, dir.file()).unwrap();
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            leave(room);
            write_uncached();
            let mut have: HashMap<u64, Vec<u64>> = places.iter().map(|&c| (c, vec![0])).collect();
            for (s, step) in [(1, 1), (3, 2), (2, 3)] {
                for &c in places.iter().step_by(step) {
                    if put(&w, kind, c, &bytes(c, s)).is_ok() {
                        have.get_mut(&c).unwrap().push(s);
                    }
                }
            }
            // Its headers need room.
            let more = (0..40).try_for_each(|i| {
                let value = number(&format!("a long name for attribute {i}"), i);
                w.add_dataset_attribute(at(&w, "d"), value)
            });
            let closed = more.and(w.close());
            unlimited();
            let when = format!("{kind}, {room} blocks");
            let r = Hdf5Reader::open(&dir.file()).unwrap_or_else(|e| panic!("{when}: {e}"));
            for &c in &places {
                let (from, count) = ([c * C, 0], [C, 1]);
                let got = r.read_slice("d", &from[..rank(kind)], &count[..rank(kind)]);
                let got = got.unwrap_or_else(|e| panic!("{when}: chunk {c}: {e}"));
                let s = have[&c].iter().find(|&&s| got == bytes(c, s));
                let s = s.unwrap_or_else(|| panic!("{when}: chunk {c} is none it was"));
                changed += usize::from(*s != 0 && closed.is_err());
            }
            if closed.is_ok() {
                break;
            }
            refused += 1;
        }
        assert!(refused > 0 && changed > 0, "{kind}: {refused}, {changed}");
    }
}

/// A block the disk takes no write over any more, as one shared with a copy
/// of the file, keeps its chunk.
#[test]
fn a_refused_overwrite_leaves_the_chunk_as_it_was() {
    for kind in KINDS {
        for s in 1..5 {
            let mut refused = 0;
            for room in 0.. {
                let dir = TmpDir::new("overwrite");
                unlimited();
                write_direct();
                write_uncached();
                let n = if kind == "one" { 1 } else { 9 };
                let w = create(kind, &dir.file());
                define(&w, kind, C * n).unwrap();
                (0..n).for_each(|c| put(&w, kind, c, &bytes(c, 0)).unwrap());
                w.close().unwrap();
                let w = Hdf5Writer::open_append(&dir.file()).unwrap();
                leave(room);
                punch(0..u64::MAX);
                let written = put(&w, kind, n / 2, &bytes(n / 2, s));
                leave(1 << 20);
                let check = |s: u64, when: &str| {
                    let copy = dir.0.join("copy.h5");
                    std::fs::copy(dir.file(), &copy).unwrap();
                    let got = read(&copy, "d");
                    for (c, got) in (0..).zip(got.chunks(C as usize)) {
                        let s = if c == n / 2 { s } else { 0 };
                        assert!(got == bytes(c, s), "{kind}, {s}, {room}, {when}: chunk {c}");
                    }
                };
                if written.is_ok() {
                    w.close().unwrap();
                    check(s, "written");
                    break;
                }
                refused += 1;
                check(0, "refused");
                put(&w, kind, n / 2, &bytes(n / 2, s)).unwrap();
                w.close().unwrap();
                check(s, "written later");
            }
            assert!(refused > 0, "{kind}, {s}");
        }
    }
}

/// What needs room next lands where the chunks a run of shrinks dropped lay,
/// and the shrinks themselves write nothing.
#[test]
fn chunks_a_shrink_dropped_make_room_for_what_comes_next() {
    const ROW: usize = 4000;
    const ROW64: u64 = ROW as u64;
    for next in ["chunks", "cached", "early", "new"] {
        let dir = TmpDir::new("dropped");
        unlimited();
        let w = latest(&dir.file());
        for (name, rows, written) in [("cut", 8, 8), ("chunks", 6, 1), ("early", 0, 0)] {
            // An extensible array drops an element where it lies.
            let (dims, max) = ([rows, ROW64], [MAX, MAX]);
            let i = w.create_btree_v2_dataset(name, u8_type(), &dims, &max, &[1, ROW64]);
            let i = i.unwrap();
            if name == "early" {
                w.allocate_dataset_early(i).unwrap();
            }
            let data = vec![1; written as usize * ROW];
            w.write_slice(i, &[0, 0], &[written, ROW64], &data).unwrap();
        }
        w.close().unwrap();
        let before = std::fs::read(dir.file()).unwrap();

        let mut w = Hdf5Writer::open_append(&dir.file()).unwrap();
        write_direct();
        let (cut, chunks, early) = (at(&w, "cut"), at(&w, "chunks"), at(&w, "early"));
        let (six, rows) = (vec![2; 6 * ROW], [6, ROW64]);
        if next == "cached" {
            w.write_slice(chunks, &[0, 0], &rows, &six).unwrap();
        }
        for rows in (1..8).rev() {
            w.set_dataset_extent(cut, &[rows, ROW64]).unwrap();
        }
        assert!(std::fs::read(dir.file()).unwrap() == before, "{next}");
        match next {
            "chunks" => {
                write_uncached();
                w.write_slice(chunks, &[0, 0], &rows, &six).unwrap();
            }
            "cached" => w.flush_chunk_caches().unwrap(),
            "early" => w.set_dataset_extent(early, &rows).unwrap(),
            _ => {
                let new = w.create_implicit_dataset(next, u8_type(), &rows, &[1, ROW64]);
                new.unwrap();
            }
        }
        w.close().unwrap();
        // Two nodes of an index are new at most.
        let most = before.len() + 2 * 2048;
        let len = std::fs::metadata(dir.file()).unwrap().len() as usize;
        assert!(len <= most, "{next}: {} to {len}", before.len());
        assert_eq!(read(&dir.file(), "cut"), [1; ROW], "{next}");
        match next {
            "chunks" | "cached" => assert_eq!(read(&dir.file(), "chunks"), six),
            _ => assert_eq!(read(&dir.file(), next), [0; 6 * ROW]),
        }
    }
}

/// A shrink refused for the cached chunk it pushes out leaves the room of
/// those it dropped to another dataset.
#[test]
fn chunks_a_refused_shrink_dropped_make_room_too() {
    // Two chunks fill the cache.
    const ROW: u64 = 1_500_000;
    let dir = TmpDir::new("refused-shrink");
    unlimited();
    let w = latest(&dir.file());
    let (chunk, one) = ([2, ROW], vec![1; 2 * ROW as usize]);
    for (name, rows) in [("cut", 20), ("other", 2)] {
        let (dims, max) = ([rows, ROW], [MAX, MAX]);
        let i = w.create_btree_v2_dataset(name, u8_type(), &dims, &max, &chunk);
        for row in (4..rows).step_by(2) {
            w.write_slice(*i.as_ref().unwrap(), &[row, 0], &chunk, &one)
                .unwrap();
        }
    }
    w.close().unwrap();
    let w = Hdf5Writer::open_append(&dir.file()).unwrap();
    let (cut, other) = (at(&w, "cut"), at(&w, "other"));
    write_direct();
    leave(0);
    let two = vec![2; 4 * ROW as usize];
    w.write_slice(cut, &[0, 0], &[4, ROW], &two).unwrap();
    let full = w.set_dataset_extent(cut, &[9, ROW]).unwrap_err();
    assert!(full.to_string().contains("No space left"), "{full}");
    // For the nodes of the two indexes.
    leave(128);
    write_uncached();
    w.write_slice(other, &[0, 0], &chunk, &one).unwrap();
    w.close().unwrap();
    assert_eq!(read(&dir.file(), "other"), one);
    let cut = read(&dir.file(), "cut");
    assert!(cut[..two.len()] == two && cut.len() == 9 * ROW as usize);
}

/// The one chunk of a dataset, filtered only where the extent fills it, is
/// left in the form the extent in the file gives it.
#[test]
fn a_refused_close_leaves_a_single_chunk_in_its_form() {
    let dir = TmpDir::new("single-form");
    let made = dir.0.join("made.h5");
    let mut mixed = 0;
    for (from, extents) in [(400, &[C][..]), (C, &[400]), (400, &[C, 400, C])] {
        unlimited();
        let w = latest(&made);
        let i = define(&w, "one", C).unwrap();
        w.set_dont_filter_partial_chunks(i);
        w.set_dataset_extent(i, &[from]).unwrap();
        let old = bytes(0, 4);
        w.write_slice(i, &[0], &[from], &old[..from as usize])
            .unwrap();
        w.close().unwrap();
        for room in 0.. {
            std::fs::copy(&made, dir.file()).unwrap();
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            leave(room);
            let mut had = vec![old[..from as usize].to_vec()];
            let mut session = || -> IoResult<()> {
                let i = at(&w, "d");
                for (s, &to) in (1..).zip(extents) {
                    w.set_dataset_extent(i, &[to])?;
                    let last = had.last().unwrap();
                    had.push(
                        (0..to as usize)
                            .map(|at| last.get(at).map_or(0, |&b| b))
                            .collect(),
                    );
                    let new = bytes(0, s * 5 + 4)[..to as usize].to_vec();
                    w.write_slice(i, &[0], &[to], &new)?;
                    had.push(new);
                }
                Ok(())
            };
            let made = session();
            let closed = made.and(w.close());
            unlimited();
            let got = read(&dir.file(), "d");
            let when = format!("{from} to {extents:?}, {room} blocks, {closed:?}");
            let shown = |had: &Vec<u8>| had.starts_with(&got) || got.starts_with(had);
            assert!(
                had.iter().any(shown),
                "{when}: {} rows of none it had",
                got.len()
            );
            if closed.is_ok() {
                assert_eq!(&got, had.last().unwrap());
                break;
            }
            mixed += 1;
        }
    }
    assert!(mixed > 0);
}

/// A dataset the file has no chunk of, whose extent then gives chunks another
/// form more than once, reads after any refusal: the index such a session
/// makes is not named with an extent it is not for.
#[test]
fn a_refused_close_names_no_index_of_another_extent() {
    const HALF: u64 = C / 2;
    let paths = [
        [C + HALF, C * 2, C * 9 + 1],
        [C * 2, C + HALF, C * 9],
        [C + HALF, C * 2, C + HALF],
        [C * 9, C * 2 + HALF, C * 9],
    ];
    let cases = (KINDS[1..].iter()).flat_map(|k| paths.iter().map(move |p| (*k, *p)));
    for (kind, [from, first, second]) in cases {
        let dir = TmpDir::new("other-extent");
        let made = dir.0.join("made.h5");
        unlimited();
        let w = create(kind, &made);
        let i = define(&w, kind, from).unwrap();
        w.set_dont_filter_partial_chunks(i);
        w.close().unwrap();
        for room in 0.. {
            std::fs::copy(&made, dir.file()).unwrap();
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            // The rows after each step.
            let mut had = vec![vec![0; from as usize]];
            let mut go_on = |to: u64, s: u64| {
                w.set_dataset_extent(at(&w, "d"), &[to, 1][..rank(kind)])?;
                let mut now = had.last().unwrap().clone();
                now.resize(to as usize, 0);
                for c in 0..to.div_ceil(C) {
                    let mut new = bytes(c, s * 5);
                    new[C.min(to - c * C) as usize..].fill(0);
                    put(&w, kind, c, &new)?;
                    let rows = now[(c * C) as usize..].iter_mut();
                    rows.zip(new).for_each(|(row, new)| *row = new);
                    had.push(now.clone());
                }
                w.flush_dataset(at(&w, "d"))
            };
            go_on(first, 1).unwrap();
            leave(room);
            let closed = go_on(second, 2).and(w.close());
            unlimited();
            let when = format!("{kind}, {from} to {first} to {second}, {room} blocks");
            let r = Hdf5Reader::open(&dir.file()).unwrap_or_else(|e| panic!("{when}: {e}"));
            let rows = r.dataset_shape("d").unwrap()[0];
            let (start, count) = ([0, 0], [rows, 1]);
            let got = r.read_slice("d", &start[..rank(kind)], &count[..rank(kind)]);
            let got: Vec<u8> = got.unwrap_or_else(|e| panic!("{when}: {rows} rows: {e}"));
            if closed.is_ok() {
                assert_eq!(&got, had.last().unwrap(), "{when}");
                assert!(room > 0, "{when}");
                break;
            }
            for (c, got) in got.chunks(C as usize).enumerate() {
                let of = |had: &Vec<u8>| {
                    let had = had.iter().skip(c * C as usize).chain(std::iter::repeat(&0));
                    got.iter().eq(had.take(got.len()))
                };
                assert!(had.iter().any(of), "{when}: chunk {c} of {rows} rows");
            }
        }
    }
}

/// What the close moves down is found where the file it leaves says, whichever
/// of the writes for that the disk refuses.
#[test]
fn a_refused_move_leaves_the_chunks_readable() {
    const N: u64 = 16;
    // Lengths that grow leave holes, smaller than any chunk; a refilled
    // dataset lies above the space it had.
    let grown = |c: u64, s: u64| (s * (3 + c % 5)).min(40) as usize;
    let chunk = |c: u64, s: u64| {
        let mut bytes = noise(c + 1, C as usize);
        bytes[500 + grown(c, s)..].fill(0);
        bytes
    };
    for (kind, refill) in (KINDS[1..].iter()).flat_map(|&kind| [(kind, false), (kind, true)]) {
        let dir = TmpDir::new("moved");
        let made = dir.0.join("made.h5");
        unlimited();
        let w = create(kind, &made);
        let i = define(&w, kind, C * N).unwrap();
        w.set_dont_filter_partial_chunks(i);
        put(&w, kind, 0, &chunk(0, 0)).unwrap();
        w.close().unwrap();
        // The others above the headers.
        let w = Hdf5Writer::open_append(&made).unwrap();
        (1..N).for_each(|c| put(&w, kind, c, &chunk(c, 0)).unwrap());
        w.close().unwrap();
        let run = |room: usize, sync: Option<usize>| {
            unlimited();
            std::fs::copy(&made, dir.file()).unwrap();
            let mut w = Hdf5Writer::open_append(&dir.file()).unwrap();
            leave(room);
            punch(0..u64::MAX);
            if let Some(syncs) = sync {
                fail_sync_after(syncs);
            }
            let i = at(&w, "d");
            let made = if refill {
                w.set_dataset_extent(i, &[0, 1][..rank(kind)])
                    .and_then(|()| w.set_dataset_extent(i, &[C * N, 1][..rank(kind)]))
                    .and_then(|()| (0..N).try_for_each(|c| put(&w, kind, c, &chunk(c, 1))))
            } else {
                (0..N).try_for_each(|c| put(&w, kind, c, &chunk(c, 1)))
            };
            let closed = made.and(w.try_close(sync.is_some()));
            unlimited();
            closed
        };
        let check = |when: &str, refused: bool| {
            let r = Hdf5Reader::open(&dir.file()).unwrap_or_else(|e| panic!("{when}: {e}"));
            for c in 0..N {
                let (from, count) = ([c * C, 0], [C, 1]);
                let got = r.read_slice("d", &from[..rank(kind)], &count[..rank(kind)]);
                let got = got.unwrap_or_else(|e| panic!("{when}: chunk {c}: {e}"));
                // What is refilled was cut off before.
                let gone = refill && got.iter().all(|&b| b == 0);
                assert!(
                    got == chunk(c, 1) || refused && (gone || got == chunk(c, 0)),
                    "{when}: chunk {c}"
                );
            }
        };
        run(1 << 20, None).unwrap();
        check(kind, false);
        let whole = size(&dir.file());
        let mut sizes = std::collections::BTreeSet::new();
        for room in 0.. {
            if run(room, None).is_err() {
                continue;
            }
            check(&format!("{kind}, refilled {refill}, {room} blocks"), false);
            if size(&dir.file()) == whole {
                break;
            }
            sizes.insert(size(&dir.file()));
        }
        let moves = !sizes.is_empty();
        assert!(
            refill || moves,
            "{kind}, refilled {refill}: {sizes:?} {whole}"
        );
        remember();
        run(1 << 20, Some(usize::MAX)).unwrap();
        let did = DID.take().unwrap();
        let ends = did.iter().filter(|d| matches!(d, Did::Kept(_))).count();
        let whole = did.iter().filter(|d| matches!(d, Did::Synced)).count();
        // One more where the chunks move to what the headers gave back, one
        // for each end stated, and one where the file is made longer before.
        let mut stated = end(&std::fs::read(&made).unwrap());
        let longer = |did: &&[Did]| {
            let [Did::Synced, Did::Cut(to), Did::Synced, Did::Wrote(0, superblock)] = did else {
                return false;
            };
            *to == end(superblock)
        };
        let mut raises = did.windows(4).filter(longer).count();
        for did in did.windows(2) {
            if let [before, Did::Wrote(0, superblock)] = did {
                let was = std::mem::replace(&mut stated, end(superblock));
                raises += usize::from(stated > was && matches!(before, Did::Synced));
            }
        }
        let expect = 2 + raises + usize::from(moves) + usize::from(moves && refill);
        assert_eq!(whole, expect, "{kind}, refilled {refill}");
        let mut failed = 0;
        while run(1 << 20, Some(failed)).is_err() {
            check(&format!("{kind}, refilled {refill}, sync {failed}"), true);
            failed += 1;
        }
        let told = "a failed sync is told of";
        assert_eq!(failed, ends + whole, "{kind}, refilled {refill}: {told}");
    }
}

/// A close whose file has everything does not fail for want of room to move
/// its chunks.
#[test]
fn a_close_with_no_room_to_move_chunks_is_no_failure() {
    const N: u64 = 40;
    let chunk = |c: u64, kept: usize| {
        let mut bytes = noise(c + 1, C as usize);
        bytes[kept..].fill(0);
        bytes
    };
    for kind in &KINDS[1..] {
        for sync in [false, true] {
            for room in [0, 1, 2, 3, 5, 8, 13, 21, 34] {
                let when = format!("{kind}, synced {sync}, {room} blocks");
                let dir = TmpDir::new("no-room");
                unlimited();
                let w = create(kind, &dir.file());
                define(&w, kind, C * N).unwrap();
                put(&w, kind, 0, &chunk(0, 900)).unwrap();
                w.close().unwrap();
                let w = Hdf5Writer::open_append(&dir.file()).unwrap();
                let i = at(&w, "d");
                (0..N).for_each(|c| put(&w, kind, c, &chunk(c, 900)).unwrap());
                w.flush_dataset_no_sync(i).unwrap();
                // Each over the block it had, with a hole behind it.
                let kept = |c: u64| 400 + (c as usize % 7) * 9;
                (0..N).for_each(|c| put(&w, kind, c, &chunk(c, kept(c))).unwrap());
                match sync {
                    true => w.flush_dataset(i).unwrap(),
                    false => w.flush_dataset_no_sync(i).unwrap(),
                }
                leave(room);
                let closed = w.close();
                unlimited();
                closed.unwrap_or_else(|e| panic!("{when}: {e}"));
                let r = Hdf5Reader::open(&dir.file()).unwrap();
                for c in 0..N {
                    let (from, count) = ([c * C, 0], [C, 1]);
                    let got = r.read_slice("d", &from[..rank(kind)], &count[..rank(kind)]);
                    let got = got.unwrap_or_else(|e| panic!("{when}, chunk {c}: {e}"));
                    assert!(got == chunk(c, kept(c)), "{when}: chunk {c}");
                }
            }
        }
    }
}

/// Where the disk refuses the index a session changed, the file keeps the one
/// it had, with the extent and the form of the last chunk that go with it,
/// also where the space of another dataset would have room for the new one.
#[test]
fn a_refused_index_is_not_written_by_a_move() {
    const N: u64 = 40;
    for kind in &KINDS[1..] {
        let dir = TmpDir::new("stays");
        let made = dir.0.join("made.h5");
        unlimited();
        let w = create(kind, &made);
        let big = w.create_dataset("big", u8_type(), &[1 << 15]).unwrap();
        w.write_dataset_raw(big, &noise(5, 1 << 15)).unwrap();
        let i = define(&w, kind, C * N + C / 2).unwrap();
        w.set_dont_filter_partial_chunks(i);
        w.close().unwrap();
        // The chunks, and the index of them all, above the headers.
        let w = Hdf5Writer::open_append(&made).unwrap();
        (0..=N).for_each(|c| put(&w, kind, c, &bytes(c, 0)).unwrap());
        w.close().unwrap();
        let mut kept = 0;
        for room in 0.. {
            std::fs::copy(&made, dir.file()).unwrap();
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            leave(room);
            w.delete_dataset("big").unwrap();
            let grown = [C * (N + 8), 1];
            let _ = w.set_dataset_extent(at(&w, "d"), &grown[..rank(kind)]);
            let stored: Vec<bool> = (0..N + 8)
                .map(|c| c % 9 == 0 && put(&w, kind, c, &bytes(c, 1)).is_ok())
                .collect();
            let closed = w.close();
            unlimited();
            let when = format!("{kind}, {room} blocks");
            let r = Hdf5Reader::open(&dir.file()).unwrap_or_else(|e| panic!("{when}: {e}"));
            let rows = r.dataset_shape("d").unwrap()[0];
            kept += usize::from(rows == C * N + C / 2);
            for c in 0..rows.div_ceil(C) {
                let n = C.min(rows - c * C);
                let (from, count) = ([c * C, 0], [n, 1]);
                let got = r.read_slice("d", &from[..rank(kind)], &count[..rank(kind)]);
                let got: Vec<u8> = got.unwrap_or_else(|e| panic!("{when}: chunk {c}: {e}"));
                let is = |want: Vec<u8>, n: u64| got[..n as usize] == want[..n as usize];
                let old = match c.cmp(&N) {
                    std::cmp::Ordering::Less => is(bytes(c, 0), n),
                    std::cmp::Ordering::Equal => is(bytes(c, 0), C / 2),
                    std::cmp::Ordering::Greater => is(vec![0; C as usize], n),
                };
                assert!(
                    old || stored[c as usize] && is(bytes(c, 1), n),
                    "{when}: chunk {c} of {rows} rows"
                );
            }
            if closed.is_ok() {
                break;
            }
        }
        // Only a v2 B-tree is laid anew.
        assert_eq!(kept > 0, *kind == "bt2", "{kind}");
    }
}

/// A chunk stored in no bytes has none for the close to move.
#[test]
fn a_chunk_of_no_bytes_stays_out_of_the_way() {
    for kind in &KINDS[1..] {
        let dir = TmpDir::new("empty");
        let w = create(kind, &dir.file());
        define(&w, kind, C * 8).unwrap();
        (0..8).for_each(|c| put(&w, kind, c, &bytes(c, 0)).unwrap());
        w.close().unwrap();
        let file = H5File::open_rw(dir.file()).unwrap();
        let d = file.dataset_writer("d").unwrap();
        let at = |c: u64| [c, 0];
        for c in 0..4 {
            let whole = noise(c + 90, C as usize);
            d.write_chunk_at(&at(c)[..rank(kind)], &whole).unwrap();
        }
        d.write_chunk_raw_at(&at(7)[..rank(kind)], &[], 0).unwrap();
        file.close().unwrap();
        let r = Hdf5Reader::open(&dir.file()).unwrap();
        for c in 0..7 {
            let (from, count) = ([c * C, 0], [C, 1]);
            let got = r.read_slice("d", &from[..rank(kind)], &count[..rank(kind)]);
            let want = match c {
                0..4 => noise(c + 90, C as usize),
                _ => bytes(c, 0),
            };
            assert!(got.unwrap() == want, "{kind}: chunk {c}");
        }
    }
}

/// Where the disk writes a block over by taking a new one, any write may be
/// the refused one, also that of the superblock. A later session takes no
/// block for free that the file names.
#[test]
fn a_full_copy_on_write_disk_leaves_the_chunks_readable() {
    let options = || FileCreateOptions {
        file_space: FileSpaceConfig::new(FileSpaceStrategy::FsmAggr, true, 1),
        ..Default::default()
    };
    for (kind, persist) in KINDS.iter().flat_map(|&kind| [(kind, false), (kind, true)]) {
        let dir = TmpDir::new("cow");
        let made = dir.0.join("made.h5");
        let n = if kind == "one" { 1 } else { 9 };
        let w = match persist {
            true => Hdf5Writer::create_with_options(&made, options()).unwrap(),
            false => create(kind, &made),
        };
        let gone = w.create_dataset("gone", u8_type(), &[3000]).unwrap();
        w.write_dataset_raw(gone, &noise(1, 3000)).unwrap();
        define(&w, kind, C * n).unwrap();
        (0..n).for_each(|c| put(&w, kind, c, &bytes(c, 0)).unwrap());
        w.close().unwrap();
        let w = Hdf5Writer::open_append(&made).unwrap();
        w.delete_dataset("gone").unwrap();
        w.close().unwrap();
        for s in 1..3 {
            for room in 0.. {
                let when = format!("{kind}, persist {persist}, rewrite {s}, {room} blocks");
                std::fs::copy(&made, dir.file()).unwrap();
                let w = Hdf5Writer::open_append(&dir.file()).unwrap();
                leave(room);
                punch(0..u64::MAX);
                write_uncached();
                let told: Vec<bool> = (0..n)
                    .map(|c| put(&w, kind, c, &bytes(c, s)).is_err())
                    .collect();
                let closed = w.close();
                unlimited();
                let w =
                    Hdf5Writer::open_append(&dir.file()).unwrap_or_else(|e| panic!("{when}: {e}"));
                let later = w.create_dataset("later", u8_type(), &[700]).unwrap();
                w.write_dataset_raw(later, &[77; 700]).unwrap();
                w.close().unwrap();
                let r = Hdf5Reader::open(&dir.file()).unwrap();
                for c in 0..n {
                    let (from, count) = ([c * C, 0], [C, 1]);
                    let got = r
                        .read_slice("d", &from[..rank(kind)], &count[..rank(kind)])
                        .unwrap_or_else(|e| panic!("{when}: chunk {c}: {e}"));
                    let old = (closed.is_err() || told[c as usize]) && got == bytes(c, 0);
                    assert!(old || got == bytes(c, s), "{when}: chunk {c} is lost");
                }
                if closed.is_ok() && !told.contains(&true) {
                    break;
                }
            }
        }
    }
}

/// The nodes of a version-2 B-tree move down with no chunk to move.
#[test]
fn a_close_moves_the_nodes_alone() {
    let (rows, width) = (120, 3000);
    let dir = TmpDir::new("nodes-alone");
    let f = H5File::options().libver(LibverBound::V110);
    let f = f.create(dir.file()).unwrap();
    let d = (f.new_dataset::<u8>().shape([rows, width]))
        .chunk(&[1, width])
        .max_shape(&[None, None])
        .create("d")
        .unwrap();
    let values = noise(4, (rows * width) as usize);
    d.write_raw(&values).unwrap();
    f.close().unwrap();
    let f = H5File::open_rw(dir.file()).unwrap();
    let d = f.dataset_writer("d").unwrap();
    d.set_extent(&[rows - 1, width]).unwrap();
    d.flush().unwrap();
    f.close().unwrap();
    let f = H5File::open(dir.file()).unwrap();
    let got = f.dataset("d").unwrap().read_raw::<u8>().unwrap();
    assert!(got == values[..((rows - 1) * width) as usize]);
}
