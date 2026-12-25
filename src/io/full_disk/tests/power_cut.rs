//! What a sync has promised outlives a power cut in whatever comes after it.

use super::rewrites::{create, define, put, rank, C, KINDS};
use super::*;

const N: u64 = 16;

/// Chunk `c` as session `s` writes it: of another stored length each time.
fn chunk(c: u64, s: u64) -> Vec<u8> {
    let mut bytes = noise(c + 1, C as usize);
    bytes[500 + (s * (3 + c % 5)).min(40) as usize..].fill(0);
    bytes
}

/// A close that moves chunks and headers ends the file lower.
#[test]
fn a_power_cut_in_a_close_leaves_a_file_that_opens() {
    for &kind in &KINDS[1..] {
        let dir = TmpDir::new("power");
        let path = dir.file();
        let w = create(kind, &path);
        define(&w, kind, C * N).unwrap();
        put(&w, kind, 0, &chunk(0, 0)).unwrap();
        w.close().unwrap();
        let w = Hdf5Writer::open_append(&path).unwrap();
        (0..N).for_each(|c| put(&w, kind, c, &chunk(c, 1)).unwrap());
        w.flush_dataset(at(&w, "d")).unwrap();

        let had = std::fs::read(&path).unwrap();
        remember();
        w.close().unwrap();
        let left = dir.0.join("left.h5");
        let mut ends = Vec::new();
        power_cuts(had, |file| {
            std::fs::write(&left, file).unwrap();
            let opened = Hdf5Reader::open(&left).map(|_| ());
            opened.unwrap_or_else(|e| panic!("{kind}, {} bytes: {e}", file.len()));
            ends.push(file.len());
        });
        assert!(ends[0] > ends[ends.len() - 1], "{kind}: {ends:?}");
    }
}

/// A close has the chunks a flush has synced lie elsewhere, and the headers.
#[test]
fn a_power_cut_in_a_close_leaves_what_a_flush_promised() {
    for (kind, header) in KINDS[1..].iter().flat_map(|k| [(*k, false), (*k, true)]) {
        let dir = TmpDir::new("power");
        let path = dir.file();
        let w = create(kind, &path);
        define(&w, kind, C * N).unwrap();
        put(&w, kind, 0, &chunk(0, 0)).unwrap();
        w.close().unwrap();
        let w = Hdf5Writer::open_append(&path).unwrap();
        (1..N).for_each(|c| put(&w, kind, c, &chunk(c, 0)).unwrap());
        w.close().unwrap();

        let w = Hdf5Writer::open_append(&path).unwrap();
        let i = at(&w, "d");
        (0..N).for_each(|c| put(&w, kind, c, &chunk(c, 1)).unwrap());
        w.flush_dataset(i).unwrap();
        if header {
            let name = "a".repeat(600);
            w.add_dataset_attribute(i, number(&name, 1)).unwrap();
        }
        let had = std::fs::read(&path).unwrap();
        remember();
        w.close().unwrap();
        let left = dir.0.join("left.h5");
        let mut cuts = 0;
        power_cuts(had, |file| {
            cuts += 1;
            let when = format!("{kind}, header {header}, cut {cuts}");
            std::fs::write(&left, file).unwrap();
            let r = Hdf5Reader::open(&left).unwrap_or_else(|e| panic!("{when}: {e}"));
            for c in 0..N {
                let (from, count) = ([c * C, 0], [C, 1]);
                let got = r.read_slice("d", &from[..rank(kind)], &count[..rank(kind)]);
                let got = got.unwrap_or_else(|e| panic!("{when}: chunk {c}: {e}"));
                assert!(got == chunk(c, 1), "{when}: chunk {c}");
            }
        });
    }
}
