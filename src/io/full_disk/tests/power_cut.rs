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

/// A close that moves chunks and headers ends the file lower: a few flushes
/// before it leave a synced byte past the end, more a longer file.
#[test]
fn a_power_cut_in_a_close_leaves_a_file_that_opens() {
    for (&kind, flushes) in KINDS[1..].iter().flat_map(|k| [(k, 1), (k, 6)]) {
        let dir = TmpDir::new("power");
        let path = dir.file();
        let w = create(kind, &path);
        define(&w, kind, C * N).unwrap();
        put(&w, kind, 0, &chunk(0, 0)).unwrap();
        w.close().unwrap();
        let w = Hdf5Writer::open_append(&path).unwrap();
        for s in 1..=flushes {
            (0..N).for_each(|c| put(&w, kind, c, &chunk(c, s)).unwrap());
            w.flush_dataset(at(&w, "d")).unwrap();
        }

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
        let lower = ends[0] > ends[ends.len() - 1];
        assert!(lower || flushes == 1 && !SYNCS_A_BYTE, "{kind}: {ends:?}");
    }
}

/// The superblock may state an end the file does not have yet.
#[test]
fn a_power_cut_in_a_session_leaves_a_file_that_opens() {
    for &kind in &KINDS[1..] {
        let dir = TmpDir::new("power");
        let path = dir.file();
        let w = create(kind, &path);
        define(&w, kind, C * N).unwrap();
        (0..N).for_each(|c| put(&w, kind, c, &chunk(c, 0)).unwrap());
        w.close().unwrap();

        let had = std::fs::read(&path).unwrap();
        remember();
        let w = Hdf5Writer::open_append(&path).unwrap();
        for s in 1..4 {
            (0..N).for_each(|c| put(&w, kind, c, &chunk(c, s)).unwrap());
        }
        let left = dir.0.join("left.h5");
        power_cuts(had, |file| {
            std::fs::write(&left, file).unwrap();
            let opened = Hdf5Reader::open(&left).map(|_| ());
            opened.unwrap_or_else(|e| panic!("{kind}, {} bytes: {e}", file.len()));
        });
        w.close().unwrap();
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

/// Chunks move where headers lay, once the file has those that replace them.
#[test]
fn a_power_cut_in_a_close_leaves_a_header_that_moved() {
    // Not in the old format: it writes a group's names and its entries over,
    // each in its place.
    for kind in ["fixed", "ea", "bt2"] {
        let dir = TmpDir::new("power");
        let path = dir.file();
        let grow = |w: &Hdf5Writer, dataset: &str, name: &str, len: usize| {
            let attribute = number(&name.repeat(len), 1);
            w.add_dataset_attribute(at(w, dataset), attribute).unwrap();
        };
        let w = create(kind, &path);
        for name in ["moves", "gone"] {
            let i = w.create_dataset(name, u8_type(), &[8]).unwrap();
            w.write_dataset_raw(i, &[1; 8]).unwrap();
        }
        grow(&w, "gone", "a", 1500);
        define(&w, kind, C * N).unwrap();
        put(&w, kind, 0, &chunk(0, 0)).unwrap();
        w.close().unwrap();
        let w = Hdf5Writer::open_append(&path).unwrap();
        grow(&w, "moves", "a", 600);
        w.close().unwrap();
        // Room for what "moves" gets next, in a hole no header leads to.
        let w = Hdf5Writer::open_append(&path).unwrap();
        w.delete_dataset("gone").unwrap();
        w.close().unwrap();

        let w = Hdf5Writer::open_append(&path).unwrap();
        put(&w, kind, 1, &chunk(1, 0)).unwrap();
        grow(&w, "moves", "b", 600);
        let had = std::fs::read(&path).unwrap();
        remember();
        w.close().unwrap();
        let left = dir.0.join("left.h5");
        let mut cuts = 0;
        power_cuts(had, |file| {
            cuts += 1;
            std::fs::write(&left, file).unwrap();
            let read = Hdf5Reader::open(&left).and_then(|r| r.read_dataset_raw("moves"));
            let read = read.unwrap_or_else(|e| panic!("{kind}, cut {cuts}: {e}"));
            assert_eq!(read, [1; 8], "{kind}, cut {cuts}");
        });
    }
}

/// The last header of the file goes, which ends it lower and leaves no hole:
/// no chunk moves there before the file has the headers that do without it.
#[test]
fn a_power_cut_in_a_close_leaves_a_file_whose_last_header_went() {
    let chunk = |c: u64, kept: usize| {
        let mut bytes = noise(c + 1, C as usize);
        bytes[kept..].fill(0);
        bytes
    };
    for (kind, synced) in (KINDS[1..].iter()).flat_map(|&kind| [(kind, false), (kind, true)]) {
        let dir = TmpDir::new("power");
        let path = dir.file();
        let w = create(kind, &path);
        define(&w, kind, C * N).unwrap();
        put(&w, kind, 0, &chunk(0, 900)).unwrap();
        w.close().unwrap();
        let w = Hdf5Writer::open_append(&path).unwrap();
        (1..N).for_each(|c| put(&w, kind, c, &chunk(c, 900)).unwrap());
        w.create_dataset("last", u8_type(), &[8]).unwrap();
        w.close().unwrap();

        let mut w = Hdf5Writer::open_append(&path).unwrap();
        (4..N).for_each(|c| put(&w, kind, c, &chunk(c, 700)).unwrap());
        match synced {
            true => w.flush_dataset(at(&w, "d")).unwrap(),
            false => w.flush_dataset_no_sync(at(&w, "d")).unwrap(),
        }
        w.delete_dataset("last").unwrap();
        w.handle().flush().unwrap();
        let had = std::fs::read(&path).unwrap();
        remember();
        w.close().unwrap();
        let left = dir.0.join("left.h5");
        let mut cuts = 0;
        power_cuts(had, |file| {
            cuts += 1;
            let when = format!("{kind}, synced {synced}, cut {cuts}");
            std::fs::write(&left, file).unwrap();
            // The superblock with the lower end may come before the root that
            // does without the header, as ever: only that.
            if let Err(e) = Hdf5Reader::open(&left) {
                assert!(e.to_string().contains("addr overflow"), "{when}: {e}");
            }
        });
    }
}
