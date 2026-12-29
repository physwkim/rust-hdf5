//! Strings written again, whose old ones go once nothing in the file names
//! them.

use super::rewrites::create;
use super::*;

const N: usize = 100;

/// The string an element holds after `s` writes of it.
fn string(at: usize, s: usize) -> String {
    let len = 300 + (at * 131 + s * 197) % 400;
    format!("{at}.{s}.").chars().cycle().take(len).collect()
}

fn define(w: &Hdf5Writer, kind: &str) -> usize {
    let made: Vec<_> = (0..N).map(|at| string(at, 0)).collect();
    match kind {
        "compact" => {
            let space = DataspaceMessage::simple(&[N as u64]);
            let i = (w.create_compact_dataset("d", DatatypeMessage::vlen_string_utf8(), space))
                .unwrap();
            w.write_vlen_strings_slice(i, 0, &strs(&made)).unwrap();
            i
        }
        "contiguous" => (w.create_vlen_string_dataset("d", &strs(&made), &[N as u64], 1)).unwrap(),
        _ => {
            let filter = (kind != "plain").then(deflate);
            let i = (w.create_appendable_vlen_string_dataset("d", 16, filter)).unwrap();
            w.append_vlen_strings(i, &strs(&made)).unwrap();
            i
        }
    }
}

/// Each session writes far more than the strings hold, one at a time.
#[test]
fn sessions_that_rewrite_strings_keep_the_file_flat() {
    unlimited();
    for kind in ["ea", "bt1", "compact", "contiguous"] {
        let dir = TmpDir::new("strings-flat");
        let w = create(kind, &dir.file());
        define(&w, kind);
        w.close().unwrap();
        let size = || std::fs::metadata(dir.file()).unwrap().len();
        let mut sizes = Vec::new();
        let mut have = [0; N];
        for s in 0..12 {
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            let i = at(&w, "d");
            for n in 0..200 {
                let e = (n * 37 + s) % N;
                have[e] += 1;
                w.write_vlen_strings_slice(i, e as u64, &[&string(e, have[e])])
                    .unwrap();
            }
            w.close().unwrap();
            sizes.push(size());
        }
        let got = (Hdf5Reader::open(&dir.file()).unwrap())
            .read_vlen_strings("d")
            .unwrap();
        for (e, got) in got.iter().enumerate() {
            assert_eq!(*got, string(e, have[e]), "{kind}: {e}");
        }
        assert!(size() < 2 * sizes[0], "{kind}: {sizes:?}");
    }
}

/// A chunked dataset of strings to empty and fill again: `partial` for chunks
/// the extent cuts through to stay as they are, unfiltered.
fn define_log(w: &Hdf5Writer, filter: FilterPipeline, partial: bool) {
    let made: Vec<_> = (0..N).map(|at| string(at, 0)).collect();
    let i = (w.create_appendable_vlen_string_dataset("d", 16, Some(filter))).unwrap();
    if partial {
        w.set_dont_filter_partial_chunks(i);
    }
    w.append_vlen_strings(i, &strs(&made)).unwrap();
}

/// Cut the dataset to its first `kept` rows and append the others, as they are
/// after `s` writes.
fn refill(w: &Hdf5Writer, kept: usize, s: usize) {
    let i = at(w, "d");
    w.set_dataset_extent(i, &[kept as u64]).unwrap();
    let new: Vec<_> = (kept..N).map(|at| string(at, s)).collect();
    w.append_vlen_strings(i, &strs(&new)).unwrap();
}

/// One session empties the dataset, or cuts it to its first rows, and fills it
/// again, over and over: the file stays small while it is open too.
#[test]
fn strings_given_up_by_one_session_keep_the_file_small() {
    unlimited();
    for (kind, partial) in [("ea", false), ("ea", true), ("bt1", false)] {
        for kept in [0, 53] {
            let dir = TmpDir::new("strings-given-up");
            let w = create(kind, &dir.file());
            define_log(&w, deflate(), partial);
            w.close().unwrap();
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            for s in 1..=200 {
                refill(&w, kept, s);
            }
            let open = std::fs::metadata(dir.file()).unwrap().len();
            w.close().unwrap();
            assert!(open < 1 << 20, "{kind}, {partial}, {kept}: {open} bytes");
            let got = Hdf5Reader::open(&dir.file()).unwrap();
            for (e, got) in got.read_vlen_strings("d").unwrap().iter().enumerate() {
                let s = if e < kept { 0 } else { 200 };
                assert_eq!(*got, string(e, s), "{kind}, {partial}, {kept}: {e}");
            }
        }
    }
}

/// So does each of many sessions, though none knows what the one before left
/// empty.
#[test]
fn strings_given_up_by_many_sessions_keep_the_file_small() {
    unlimited();
    for kind in ["ea", "bt1", "plain"] {
        for kept in [0, 53] {
            let dir = TmpDir::new("strings-sessions");
            let w = create(kind, &dir.file());
            define(&w, kind);
            w.close().unwrap();
            let mut sizes = Vec::new();
            for s in 1..=40 {
                let w = Hdf5Writer::open_append(&dir.file()).unwrap();
                refill(&w, kept, s);
                w.close().unwrap();
                sizes.push(std::fs::metadata(dir.file()).unwrap().len());
            }
            assert!(sizes[39] < 2 * sizes[0], "{kind}, {kept}: {sizes:?}");
            let got = Hdf5Reader::open(&dir.file()).unwrap();
            for (e, got) in got.read_vlen_strings("d").unwrap().iter().enumerate() {
                let s = if e < kept { 0 } else { 40 };
                assert_eq!(*got, string(e, s), "{kind}, {kept}: {e}");
            }
        }
    }
}

/// So does each that cuts one dataset and appends to another, and where the
/// strings cut away take less than a collection.
#[test]
fn strings_cut_away_make_room_for_the_next_of_any_dataset() {
    unlimited();
    let short = [
        (1, 20, 50, 0),
        (1, 20, 50, 5),
        (2, 20, 50, 5),
        (2, 20, 50, 0),
    ];
    let cases = || short.into_iter().chain([(2, N, 700, 53), (2, N, 700, 0)]);
    for (kind, case) in ["ea", "bt1", "plain"]
        .iter()
        .flat_map(|kind| cases().map(move |c| (*kind, c)))
    {
        let (logs, rows, long, kept) = case;
        // An emptied version-1 B-tree leaves a node of its own at the close.
        if (kind, logs, kept) == ("bt1", 2, 0) {
            continue;
        }
        let set = |rows: std::ops::Range<usize>, s| -> Vec<String> {
            let cut = |at| string(at, s).chars().take(long).collect();
            rows.map(cut).collect()
        };
        let dir = TmpDir::new("strings-in-turn");
        let w = create(kind, &dir.file());
        for (name, rows) in [("0", rows), ("1", kept)].into_iter().take(logs) {
            let filter = (kind != "plain").then(deflate);
            let i = (w.create_appendable_vlen_string_dataset(name, 16, filter)).unwrap();
            w.append_vlen_strings(i, &strs(&set(0..rows, 0))).unwrap();
        }
        w.close().unwrap();
        let mut sizes = Vec::new();
        for s in 1..=40 {
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            let [from, to] = [s - 1, s].map(|s| at(&w, &(s % logs).to_string()));
            w.set_dataset_extent(from, &[kept as u64]).unwrap();
            w.append_vlen_strings(to, &strs(&set(kept..rows, s)))
                .unwrap();
            w.close().unwrap();
            sizes.push(std::fs::metadata(dir.file()).unwrap().len());
        }
        assert!(sizes[39] < 2 * sizes[0], "{kind}, {case:?}: {sizes:?}");
        let got = Hdf5Reader::open(&dir.file()).unwrap();
        let got = got.read_vlen_strings("0").unwrap();
        let want = [set(0..kept, 0), set(kept..rows, 40)].concat();
        assert!(got == want, "{kind}, {case:?}: {got:?}");
    }
}

/// Whichever write of its close is refused, such a session leaves each element
/// a string it had, or none where it cut the element away.
#[test]
fn a_refused_close_leaves_strings_given_up_readable() {
    let cases =
        [FilterPipeline::shuffle(), deflate()].map(|f| [0, 53, 96].map(|kept| (f.clone(), kept)));
    for (filter, kept) in cases.into_iter().flatten() {
        let dir = TmpDir::new("strings-refused");
        unlimited();
        let w = latest(&dir.file());
        define_log(&w, filter, true);
        w.close().unwrap();
        let had = std::fs::read(dir.file()).unwrap();
        for writes in 0.. {
            std::fs::write(dir.file(), &had).unwrap();
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            let i = at(&w, "d");
            for s in 1..5 {
                refill(&w, kept, s);
                let new: Vec<_> = (0..N).map(|at| string(at, s + 8)).collect();
                w.write_vlen_strings_slice(i, 0, &strs(&new)).unwrap();
            }
            spoil_after(writes);
            let closed = w.close();
            let refused = SOUND.get().is_none();
            unlimited();
            let when = format!("{kept} kept, write {writes}, {closed:?}");
            let r = Hdf5Reader::open(&dir.file()).unwrap_or_else(|e| panic!("{when}: {e}"));
            let got = r.read_vlen_strings("d");
            let got = got.unwrap_or_else(|e| panic!("{when}: {e}"));
            for (e, got) in got.iter().enumerate() {
                let had = (0..13).any(|s| *got == string(e, s));
                let cut = e >= kept && got.is_empty();
                assert!(had || cut, "{when}: {e} is {got:?}");
            }
            if !refused {
                closed.unwrap();
                break;
            }
        }
    }
}

/// A process killed at any write leaves each element a string it had: none is
/// removed while the file names it.
#[test]
fn a_kill_leaves_rewritten_strings_readable() {
    unlimited();
    for kind in ["plain", "compact", "contiguous"] {
        let dir = TmpDir::new("strings-kill");
        let w = create(kind, &dir.file());
        define(&w, kind);
        w.close().unwrap();
        let w = Hdf5Writer::open_append(&dir.file()).unwrap();
        let i = at(&w, "d");
        let had = std::fs::read(dir.file()).unwrap();
        remember();
        let mut have = [0; N];
        for n in 0..120 {
            let e = n * 37 % N;
            have[e] += 1;
            w.write_vlen_strings_slice(i, e as u64, &[&string(e, have[e])])
                .unwrap();
        }
        w.close().unwrap();
        let left = dir.0.join("left.h5");
        kills(had, |n, file| {
            std::fs::write(&left, file).unwrap();
            let r = Hdf5Reader::open(&left).unwrap_or_else(|e| panic!("{kind}, {n}: {e}"));
            let got = r.read_vlen_strings("d");
            let got = got.unwrap_or_else(|e| panic!("{kind}, {n} writes: {e}"));
            for (e, got) in got.iter().enumerate() {
                let had = (0..=have[e]).any(|s| *got == string(e, s));
                assert!(had, "{kind}, {n} writes: {e} is {got:?}");
            }
        });
    }
}

/// So does one killed in a session that cuts the dataset and fills it again,
/// each string it had not cut away; the others are of one session or none. A
/// compressed chunk that keeps some of its rows is left out: it goes over
/// itself in the file.
#[test]
fn a_kill_leaves_strings_appended_after_a_cut_readable() {
    unlimited();
    let cases = [("ea", 0), ("ea", 48), ("bt1", 0), ("bt1", 48)];
    for (kind, kept) in cases.into_iter().chain([("plain", 0), ("plain", 53)]) {
        // A kill between the two writes of an array block, see `index_left`.
        if cfg!(feature = "threadsafe") && kind != "bt1" {
            continue;
        }
        let dir = TmpDir::new("strings-refill-kill");
        let w = create(kind, &dir.file());
        define(&w, kind);
        w.close().unwrap();
        let had = std::fs::read(dir.file()).unwrap();
        remember();
        for s in [1, 3, 5] {
            let w = Hdf5Writer::open_append(&dir.file()).unwrap();
            refill(&w, kept, s);
            refill(&w, kept, s + 1);
            w.close().unwrap();
        }
        let left = dir.0.join("left.h5");
        kills(had, |n, file| {
            let when = format!("{kind}, {kept} kept, {n} writes");
            std::fs::write(&left, file).unwrap();
            let r = Hdf5Reader::open(&left).unwrap_or_else(|e| panic!("{when}: {e}"));
            let got = r.read_vlen_strings("d");
            let got = got.unwrap_or_else(|e| panic!("{when}: {e}"));
            assert!(got.len() >= kept, "{when}: {} left", got.len());
            for (e, got) in got.iter().enumerate() {
                let had = (0..7).any(|s| *got == string(e, s));
                let cut = e >= kept && got.is_empty();
                assert!(had || cut, "{when}: {e} is {got:?}");
            }
        });
    }
}

/// So does it string attributes, which are in the file with their object's
/// header.
#[test]
fn a_kill_leaves_rewritten_string_attributes_readable() {
    unlimited();
    let dir = TmpDir::new("attributes-kill");
    let set = |w: &Hdf5Writer, s: usize| {
        for at in 0..6 {
            let (name, value) = (format!("a{at}"), string(at, s));
            (w.set_vlen_string_attribute(AttrTarget::Root, &name, &value)).unwrap();
        }
    };
    let w = create("ea", &dir.file());
    set(&w, 0);
    w.close().unwrap();
    let had = std::fs::read(dir.file()).unwrap();
    remember();
    for s in 1..4 {
        let w = Hdf5Writer::open_append(&dir.file()).unwrap();
        set(&w, s);
        w.close().unwrap();
    }
    let left = dir.0.join("left.h5");
    kills(had, |n, file| {
        std::fs::write(&left, file).unwrap();
        let r = Hdf5Reader::open(&left).unwrap_or_else(|e| panic!("{n} writes: {e}"));
        for at in 0..6 {
            let got = r.root_attr(&format!("a{at}")).unwrap().string_value();
            let got = got.unwrap_or_else(|e| panic!("{n} writes: a{at}: {e}"));
            assert!((0..4).any(|s| got == string(at, s)), "{n} writes: a{at}");
        }
    });
}
