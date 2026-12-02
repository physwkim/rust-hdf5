//! Parallel reads through one open file under the `threadsafe` feature.
//!
//! Every thread reads every dataset of one shared `H5File` at once: chunked
//! datasets, whose chunk-index caches the threads fill and share, and a
//! virtual dataset whose sources sit in other files, which the first reads
//! race to open. Each round opens the file afresh so those first touches race
//! again, and every value read is checked, so a race shows up as a wrong
//! read rather than passing silently.

#![cfg(feature = "threadsafe")]

use std::path::{Path, PathBuf};

use rust_hdf5::{H5File, Hyperslab, RegularHyperslab, Selection};

const SOURCES: usize = 4;
const LEN: usize = 4096;
const CHUNK: usize = 256;
const THREADS: usize = 8;
const ROUNDS: usize = 10;

/// Distinct per (dataset, element), so a mix-up between datasets or chunks
/// reads as a wrong value.
fn value(k: usize, i: usize) -> i32 {
    (k * 1_000_000 + i) as i32
}

fn tmp_dir() -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rust_hdf5_par_read_{}_{}", std::process::id(), n));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn block(start: usize, len: usize) -> Selection {
    Selection::Hyperslab {
        rank: 1,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![start as u64],
            stride: vec![len as u64],
            count: vec![1],
            block: vec![len as u64],
        }),
    }
}

/// `src{k}.h5` holding chunked `data` = `value(k, ..)`, and `main.h5` holding
/// the same data as chunked `c{k}` plus virtual `v`, the sources end to end.
fn build(dir: &Path) -> PathBuf {
    for k in 0..SOURCES {
        let file = H5File::create(dir.join(format!("src{k}.h5"))).unwrap();
        let data: Vec<i32> = (0..LEN).map(|i| value(k, i)).collect();
        file.new_dataset::<i32>()
            .shape([LEN as u64])
            .chunk(&[CHUNK as u64])
            .create("data")
            .unwrap()
            .write_raw(&data)
            .unwrap();
        file.close().unwrap();
    }
    let path = dir.join("main.h5");
    let file = H5File::create(&path).unwrap();
    for k in 0..SOURCES {
        let data: Vec<i32> = (0..LEN).map(|i| value(k, i)).collect();
        file.new_dataset::<i32>()
            .shape([LEN as u64])
            .chunk(&[CHUNK as u64])
            .create(&format!("c{k}"))
            .unwrap()
            .write_raw(&data)
            .unwrap();
    }
    let mut vds = file.new_dataset::<i32>().shape([(SOURCES * LEN) as u64]);
    for k in 0..SOURCES {
        vds = vds.virtual_mapping(
            block(k * LEN, LEN),
            &format!("src{k}.h5"),
            "data",
            [LEN as u64],
            Selection::All,
        );
    }
    vds.create("v").unwrap();
    file.close().unwrap();
    path
}

#[test]
fn threads_reading_one_file_at_once_all_read_true_values() {
    let dir = tmp_dir();
    let path = build(&dir);
    let whole: Vec<i32> = (0..SOURCES)
        .flat_map(|k| (0..LEN).map(move |i| value(k, i)))
        .collect();

    for round in 0..ROUNDS {
        let file = H5File::open(&path).unwrap();
        let chunked: Vec<_> = (0..SOURCES)
            .map(|k| file.dataset(&format!("c{k}")).unwrap())
            .collect();
        let vds = file.dataset("v").unwrap();
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let (chunked, vds, whole) = (&chunked, &vds, &whole);
                s.spawn(move || {
                    // Threads start on different datasets, so first touches of
                    // one cache and of one source file overlap.
                    for j in 0..SOURCES {
                        let k = (t + j) % SOURCES;
                        let got = chunked[k].read_raw::<i32>().unwrap();
                        assert!(
                            got.iter().enumerate().all(|(i, &x)| x == value(k, i)),
                            "c{k}, thread {t}, round {round}"
                        );
                        let at = (t * 997 + j * 131) % (LEN - 300);
                        let got = chunked[k].read_slice::<i32>(&[at as u64], &[300]).unwrap();
                        assert_eq!(got, whole[k * LEN + at..k * LEN + at + 300]);
                    }
                    assert_eq!(&vds.read_raw::<i32>().unwrap(), whole, "v, thread {t}");
                    // Straddles a source boundary.
                    let at = (t % (SOURCES - 1) + 1) * LEN - 100;
                    let got = vds.read_slice::<i32>(&[at as u64], &[200]).unwrap();
                    assert_eq!(got, whole[at..at + 200], "v slice, thread {t}");
                });
            }
        });
    }
    std::fs::remove_dir_all(&dir).ok();
}
