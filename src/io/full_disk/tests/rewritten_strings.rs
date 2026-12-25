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
