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
            let i = at(&w, "d");
            for s in 1..=200 {
                w.set_dataset_extent(i, &[kept as u64]).unwrap();
                let new: Vec<_> = (kept..N).map(|at| string(at, s)).collect();
                w.append_vlen_strings(i, &strs(&new)).unwrap();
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
                w.set_dataset_extent(i, &[kept as u64]).unwrap();
                let new: Vec<_> = (kept..N).map(|at| string(at, s)).collect();
                w.append_vlen_strings(i, &strs(&new)).unwrap();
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
