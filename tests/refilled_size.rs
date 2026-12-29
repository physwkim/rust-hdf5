//! A dataset cleared, cut, grown and written again, over and over and across
//! sessions, stays in the space it has: a file is after 200 rounds what it was
//! after five, whatever index names its chunks.

use std::path::{Path, PathBuf};

use rust_hdf5::{H5Dataset, H5File, LibverBound};

const CHUNK: [u64; 2] = [32, 16];
const SEEDS: u64 = 16;

struct TestFile(PathBuf);

impl TestFile {
    fn new(name: &str) -> Self {
        let name = format!("refilled-size-{}-{name}.h5", std::process::id());
        Self(std::env::temp_dir().join(name))
    }
}

impl Drop for TestFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        const MUL: u64 = 6364136223846793005;
        self.0 = self.0.wrapping_mul(MUL).wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn to(&mut self, end: u64) -> u64 {
        self.next() % end
    }
}

#[derive(Clone, Copy, Debug)]
enum Op {
    /// Cut to so many rows and grow again.
    Cut(u64),
    Refill,
    Rows(u64, u64),
    Chunk(u64, u64),
    /// Write and flush another dataset.
    Other,
    Flush,
    Reopen,
}

/// The operations of a round, on `rows` rows of `cols`.
fn round(rng: &mut Rng, kind: &str, rows: u64, cols: u64) -> Vec<Op> {
    let mut ops = Vec::new();
    for _ in 0..1 + rng.to(4) {
        // A contiguous dataset has no chunk and one extent.
        let op = match rng.to(if kind == "contiguous" { 4 } else { 9 }) {
            0 => Op::Rows(rng.to(rows), 1 + rng.to(rows)),
            1 => Op::Other,
            2 => Op::Flush,
            3 => Op::Reopen,
            4 => Op::Chunk(rng.to(rows / CHUNK[0]), rng.to(cols / CHUNK[1])),
            5 => Op::Cut(0),
            6 => Op::Cut(rng.to(rows)),
            _ => Op::Refill,
        };
        ops.push(op);
        if matches!(op, Op::Cut(_)) && rng.to(4) > 0 {
            ops.push(Op::Refill);
        }
    }
    if rng.to(3) > 0 {
        ops.push(Op::Reopen);
    }
    ops
}

fn create(path: &Path, kind: &str, filter: &str, [rows, cols]: [u64; 2]) -> H5File {
    let libver = match kind {
        "btree v1" => LibverBound::Earliest,
        _ => LibverBound::V110,
    };
    let file = H5File::options().libver(libver).create(path).unwrap();
    let mut data = file.new_dataset::<i32>().shape([rows, cols]);
    if kind != "contiguous" {
        data = data.chunk(&CHUNK);
    }
    data = match kind {
        "single" | "fixed array" | "implicit" => data.max_shape(&[Some(rows), Some(cols)]),
        "extensible array" | "btree v1" => data.max_shape(&[None, Some(cols)]),
        "btree v2" => data.max_shape(&[None, None]),
        _ => data,
    };
    if kind == "implicit" {
        data = data.early_allocation();
    }
    if filter != "none" {
        data = data.deflate(1);
    }
    if filter == "whole chunks" {
        data = data.dont_filter_partial_chunks();
    }
    data.create("data").unwrap();
    file.new_dataset::<i32>().shape([4]).create("o").unwrap();
    file
}

/// Run the round of `seed` 200 times: the size after five and after all.
fn sizes(kind: &str, filter: &str, seed: u64) -> (u64, u64, String) {
    let file = TestFile::new(&format!("{kind}-{filter}-{seed}"));
    let path = file.0.as_path();
    let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0x51ab);
    let (mut rows, mut cols) = (CHUNK[0], CHUNK[1]);
    if kind != "single" {
        rows *= 1 + rng.to(4);
        cols *= 1 + rng.to(2);
    }
    let ops = round(&mut rng, kind, rows, cols);
    let of = format!("{kind}, filter {filter}, seed {seed}: {rows} x {cols}, {ops:?}");
    // Noise, so that a chunk compresses to the same length but for a few bytes.
    let noise = |rng: &mut Rng, rows: &mut [Vec<i32>]| {
        let values = rows.iter_mut().flatten();
        values.for_each(|value| *value = (rng.next() >> 8 ^ rng.next() << 11) as i32);
    };
    let size = || std::fs::metadata(path).unwrap().len();

    let mut want = vec![vec![0; cols as usize]; rows as usize];
    noise(&mut rng, &mut want);
    let file = create(path, kind, filter, [rows, cols]);
    let data = |file: &H5File| -> H5Dataset { file.dataset_writer("data").unwrap() };
    data(&file).write_raw(&want.concat()).unwrap();
    file.close_no_sync().unwrap();
    let mut file = H5File::open_rw(path).unwrap();
    let mut early = 0;
    for n in 1..=200 {
        for &op in &ops {
            match op {
                Op::Cut(to) => {
                    data(&file).set_extent(&[to, cols]).unwrap();
                    data(&file).set_extent(&[rows, cols]).unwrap();
                    want[to as usize..].iter_mut().for_each(|row| row.fill(0));
                }
                Op::Refill => {
                    noise(&mut rng, &mut want);
                    let all = want.concat();
                    data(&file)
                        .write_slice(&[0, 0], &[rows, cols], &all)
                        .unwrap();
                }
                Op::Rows(at, n) => {
                    let n = n.min(rows - at);
                    let some = &mut want[at as usize..(at + n) as usize];
                    noise(&mut rng, some);
                    data(&file)
                        .write_slice(&[at, 0], &[n, cols], &some.concat())
                        .unwrap();
                }
                Op::Chunk(row, col) => {
                    let mut chunk = vec![vec![0; CHUNK[1] as usize]; CHUNK[0] as usize];
                    noise(&mut rng, &mut chunk);
                    let (top, left) = ((row * CHUNK[0]) as usize, (col * CHUNK[1]) as usize);
                    for (row, new) in want[top..].iter_mut().zip(&chunk) {
                        row[left..left + new.len()].copy_from_slice(new);
                    }
                    let bytes: Vec<u8> = chunk
                        .concat()
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    data(&file).write_chunk_at(&[row, col], &bytes).unwrap();
                }
                Op::Other => {
                    let other = file.dataset_writer("o").unwrap();
                    other.write_raw(&[n; 4]).unwrap();
                    other.flush().unwrap();
                }
                Op::Flush => file.flush().unwrap(),
                Op::Reopen => {
                    file.close_no_sync().unwrap();
                    file = H5File::open_rw(path).unwrap();
                }
            }
        }
        if n == 5 {
            early = size();
        }
    }
    file.close_no_sync().unwrap();
    let read = H5File::open(path).unwrap().dataset("data").unwrap();
    assert!(read.read_raw::<i32>().unwrap() == want.concat(), "{of}");
    (early, size(), of)
}

fn stays(kind: &str, filters: &[&str]) {
    let made = |filter: &&&str| cfg!(feature = "deflate") || **filter == "none";
    let grown: Vec<_> = (filters.iter().filter(made))
        .flat_map(|filter| (0..SEEDS).map(|seed| sizes(kind, filter, seed)))
        .filter(|(early, late, _)| *late > early + early / 4)
        .collect();
    assert!(grown.is_empty(), "{}: {grown:#?}", grown.len());
}

const FILTERS: [&str; 3] = ["none", "all chunks", "whole chunks"];

#[test]
fn a_single_chunk_stays() {
    stays("single", &FILTERS);
}

#[test]
fn chunks_in_a_fixed_array_stay() {
    stays("fixed array", &FILTERS);
}

#[test]
fn chunks_in_an_extensible_array_stay() {
    stays("extensible array", &FILTERS);
}

#[test]
fn chunks_in_a_v1_btree_stay() {
    stays("btree v1", &FILTERS);
}

#[test]
fn chunks_in_a_v2_btree_stay() {
    stays("btree v2", &FILTERS);
}

#[test]
fn an_implicit_grid_stays() {
    stays("implicit", &["none"]);
}

#[test]
fn a_contiguous_dataset_stays() {
    stays("contiguous", &["none"]);
}
