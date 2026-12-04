//! A call made from a worker of another rayon pool never waits on the
//! crate's pool by running its own pool's queued jobs: such a job may be
//! another call to the same dataset, which then blocks on the dataset lock
//! its own thread already holds.

#![cfg(all(feature = "parallel", feature = "threadsafe"))]

use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use rayon::prelude::*;
use rust_hdf5::{DatasetAccess, H5Dataset, H5File};

/// `job` as each of 4000 jobs on rayon's global pool; a wait that steals
/// blocks the pool for good.
fn on_rayon_workers(job: impl Fn(usize) + Sync) {
    let (done, finished) = mpsc::channel();
    std::thread::scope(|s| {
        s.spawn(|| {
            (0..4000).into_par_iter().for_each(&job);
            done.send(()).unwrap();
        });
        if finished.recv_timeout(Duration::from_secs(60)).is_err() {
            // The pool's threads stay blocked; nothing else ends the test.
            eprintln!("the jobs did not finish in 60 s");
            std::process::exit(101);
        }
    });
}

/// 300 µs of work that takes no lock.
fn busy() {
    let t = std::time::Instant::now();
    while t.elapsed() < Duration::from_micros(300) {
        std::hint::spin_loop();
    }
}

/// `write` from 500 of the jobs, the others busy. The dataset holds two
/// chunks of `chunk` elements, and is unlimited when `max` is `None`.
fn from_rayon_workers(
    path: &Path,
    chunk: usize,
    max: Option<u64>,
    write: impl Fn(&H5Dataset, &[i32]) + Sync,
) -> Vec<i32> {
    let file = H5File::create(path).unwrap();
    let ds = file
        .new_dataset::<i32>()
        .shape([2 * chunk as u64])
        .chunk(&[chunk as u64])
        .max_shape(&[max])
        .deflate(1)
        .create("d")
        .unwrap();
    let data: Vec<i32> = (0..2 * chunk as i32)
        .map(|i| i.wrapping_mul(-1_640_531_535) >> 7)
        .collect();
    on_rayon_workers(|i| match i % 8 {
        0 => write(&ds, &data),
        _ => busy(),
    });
    file.close().unwrap();
    let back = H5File::open(path)
        .unwrap()
        .dataset("d")
        .unwrap()
        .read_raw::<i32>()
        .unwrap();
    assert_eq!(back, data);
    std::fs::remove_file(path).ok();
    back
}

#[test]
fn batch_writes_from_rayon_workers_to_one_dataset_finish() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_rayon_wait_batch_{}.h5",
        std::process::id()
    ));
    from_rayon_workers(&path, 1 << 14, None, |ds, data| {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (a, b) = bytes.split_at(bytes.len() / 2);
        ds.write_chunks_batch(&[(0, a), (1, b)]).unwrap();
    });
}

/// The chunks a call leaves lent are encoded before it returns, under the
/// dataset's lock. A stealing wait hangs about half the rounds.
#[test]
fn cached_writes_from_rayon_workers_to_one_dataset_finish() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_rayon_wait_cached_{}.h5",
        std::process::id()
    ));
    for _ in 0..4 {
        from_rayon_workers(&path, 1 << 17, Some(1 << 18), |ds, data| {
            ds.write_slice(&[0], &[data.len() as u64], data).unwrap();
        });
    }
}

/// Reads of dataset `d` of the file at `path` from 500 of the jobs, holding
/// the file shared, and opens of it with an access list, which hold it
/// exclusively, from 500 more: a read that waits by stealing runs such an
/// open, which waits for the read.
fn reads_from_rayon_workers(path: &Path, want: &[i32]) {
    let file = H5File::open(path).unwrap();
    let ds = file.dataset("d").unwrap();
    on_rayon_workers(|i| match i % 8 {
        0 => assert_eq!(ds.read_raw::<i32>().unwrap(), want),
        4 => drop(file.dataset_with("d", DatasetAccess::new()).unwrap()),
        _ => busy(),
    });
}

/// The read decodes its two chunks on the pool.
#[test]
fn reads_from_rayon_workers_finish() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_rayon_wait_read_{}.h5",
        std::process::id()
    ));
    let chunk: i32 = 1 << 16;
    let data: Vec<i32> = (0..2 * chunk)
        .map(|i| i.wrapping_mul(-1_640_531_535) >> 7)
        .collect();
    let file = H5File::create(&path).unwrap();
    file.new_dataset::<i32>()
        .shape([data.len() as u64])
        .chunk(&[chunk as u64])
        .deflate(1)
        .create("d")
        .unwrap()
        .write_raw(&data)
        .unwrap();
    file.close().unwrap();
    reads_from_rayon_workers(&path, &data);
    std::fs::remove_file(&path).ok();
}

/// The read decodes its one chunk's blosc blocks on the pool.
#[cfg(feature = "blosc")]
#[test]
fn blosc_reads_from_rayon_workers_finish() {
    let want: Vec<i32> = (0..1 << 19).collect();
    reads_from_rayon_workers(Path::new("tests/fixtures/rayon_wait_blosc.h5"), &want);
}
