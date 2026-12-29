//! The writes over the array blocks a session goes on from wait for the next
//! flush of the index.

use super::rewrites::{create, define, C};
use super::*;

const ROWS: u64 = C * 372;

/// Chunks of two blocks the index block leads to, and of two a super block
/// does.
fn used() -> impl Iterator<Item = u64> {
    (4..52).chain(244..372).step_by(3)
}

/// Chunk `c` as write `n` of it, or a file made before (0), has it: of another
/// compressed length for each.
fn value(c: u64, n: u64) -> Vec<u8> {
    noise(c * 7 + n, C as usize)
}

fn put(w: &Hdf5Writer, name: &str, c: u64, n: u64) {
    w.write_chunk_at_coords(at(w, name), &[c], &value(c, n))
        .unwrap()
}

fn chunk(r: &Hdf5Reader, name: &str, c: u64) -> IoResult<Vec<u8>> {
    r.read_slice(name, &[c * C], &[C])
}

/// A kill between any two writes leaves every chunk but the one being written
/// as one of its writes had it, and none of before out.
#[test]
fn a_kill_loses_no_chunk_for_them() {
    unlimited();
    for seed in 0..4 {
        let dir = TmpDir::new("index-left");
        let w = create("ea", &dir.file());
        define(&w, "ea", ROWS).unwrap();
        let (dims, max) = ([ROWS], [MAX]);
        w.create_chunked_dataset_with_pipeline("e", u8_type(), &dims, &max, &[C], deflate())
            .unwrap();
        // In blocks each filled in part.
        let old: Vec<u64> = used().filter(|c| c % 4 == seed % 4).collect();
        let used: Vec<u64> = used().collect();
        for name in ["d", "e"] {
            old.iter().for_each(|&c| put(&w, name, c, 0));
        }
        w.close().unwrap();

        let mut file = std::fs::read(dir.file()).unwrap();
        let w = Hdf5Writer::open_append(&dir.file()).unwrap();
        write_uncached();
        remember();
        let done = || DID.with_borrow(|did| did.as_ref().map_or(0, Vec::len));
        // Each chunk written, as which write, and the file's writes by then.
        let mut puts: Vec<(&str, u64, u64, std::ops::Range<usize>)> = Vec::new();
        let mut x = seed * 2 + 1;
        for n in 1..=60 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(7);
            let any = used[(x >> 40) as usize % used.len()];
            let (name, c) = match (x >> 33) % 8 {
                0 => {
                    w.flush_dataset(at(&w, "e")).unwrap();
                    continue;
                }
                1 | 2 => ("e", any),
                3 => ("d", old[any as usize % old.len()]),
                // One written in this session.
                4 | 5 if !puts.is_empty() => {
                    let (name, c, ..) = puts[any as usize % puts.len()];
                    (name, c)
                }
                _ => ("d", any),
            };
            let from = done();
            put(&w, name, c, n);
            puts.push((name, c, n, from..done()));
        }
        w.close().unwrap();
        let did = DID.take().unwrap();
        unlimited();
        let left = dir.0.join("left.h5");
        for (i, did) in did.iter().enumerate() {
            did.to(&mut file);
            std::fs::write(&left, &file).unwrap();
            let r = Hdf5Reader::open(&left).unwrap();
            for (name, &c) in ["d", "e"]
                .iter()
                .flat_map(|&d| used.iter().map(move |c| (d, c)))
            {
                let mut puts = puts.iter().filter(|put| (put.0, put.1) == (name, c));
                if puts.clone().any(|put| put.3.contains(&(i + 1))) {
                    continue;
                }
                let what = format!("{seed}: {name}, chunk {c}, write {i}");
                let got = chunk(&r, name, c).unwrap_or_else(|e| panic!("{what}: {e}"));
                let before = match old.contains(&c) {
                    true => value(c, 0),
                    false => vec![0; C as usize],
                };
                let known =
                    got == before || puts.any(|put| put.3.start <= i && got == value(c, put.2));
                assert!(known, "{what}");
            }
        }
    }
}

/// A chunk written again after its block was left is where the file's copy of
/// the block says, once a chunk of before in that block is written again.
#[test]
fn a_block_cached_again_is_not_left_as_it_was() {
    unlimited();
    for (n, other) in (1..6).flat_map(|n| (1..6).map(move |m| (n, m))) {
        let dir = TmpDir::new("index-left-again");
        let w = create("ea", &dir.file());
        define(&w, "ea", ROWS).unwrap();
        [6, 30].iter().for_each(|&c| put(&w, "d", c, 0));
        w.close().unwrap();
        let w = Hdf5Writer::open_append(&dir.file()).unwrap();
        write_uncached();
        put(&w, "d", 7, n);
        put(&w, "d", 31, n);
        put(&w, "d", 7, n + other);
        put(&w, "d", 6, other);
        let left = dir.0.join("left.h5");
        std::fs::copy(dir.file(), &left).unwrap();
        let r = Hdf5Reader::open(&left).unwrap();
        for (c, known) in [(6, vec![0, other]), (7, vec![n, n + other]), (30, vec![0])] {
            let got = chunk(&r, "d", c).unwrap_or_else(|e| panic!("{n}, {other}: {c}: {e}"));
            let fill = c == 7 && got == [0; C as usize];
            assert!(
                fill || known.iter().any(|&n| got == value(c, n)),
                "{n}, {other}: {c}"
            );
        }
    }
}

/// A close whose index is refused counts no row whose chunk was in a block
/// left to it.
#[test]
fn a_refused_close_counts_no_row_it_has_not() {
    unlimited();
    let dir = TmpDir::new("index-left-refused");
    let w = create("ea", &dir.file());
    define(&w, "ea", 40 * C).unwrap();
    (0..40).for_each(|c| put(&w, "d", c, 0));
    w.close().unwrap();
    let had = std::fs::read(dir.file()).unwrap();
    for writes in 0.. {
        std::fs::write(dir.file(), &had).unwrap();
        let w = Hdf5Writer::open_append(&dir.file()).unwrap();
        write_uncached();
        w.extend_dataset(at(&w, "d"), &[120 * C]).unwrap();
        (40..120)
            .filter(|&c| c != 45)
            .for_each(|c| put(&w, "d", c, 0));
        w.flush_dataset(at(&w, "d")).unwrap();
        put(&w, "d", 45, 0);
        put(&w, "d", 100, 1);
        spoil_after(writes);
        let closed = w.close();
        unlimited();
        let r = Hdf5Reader::open(&dir.file()).unwrap();
        let rows = r.dataset_shape("d").unwrap()[0];
        assert!(rows >= 40 * C, "{writes}: {rows}");
        for c in (0..rows / C).filter(|&c| c != 100) {
            assert!(chunk(&r, "d", c).unwrap() == value(c, 0), "{writes}: {c}");
        }
        if closed.is_ok() {
            assert_eq!(rows, 120 * C, "{writes}");
            break;
        }
    }
}
