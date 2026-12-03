//! Partial writes into compact storage land in the layout message's image.

use rust_hdf5::H5File;

fn tmp(name: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rust_hdf5_compact_slice_{name}_{}_{n}.h5",
        std::process::id()
    ))
}

fn read(path: &std::path::Path) -> Vec<i32> {
    H5File::open(path)
        .unwrap()
        .dataset("c")
        .unwrap()
        .read_raw::<i32>()
        .unwrap()
}

#[test]
fn write_slice_into_a_new_compact_dataset() {
    let path = tmp("new");
    let file = H5File::create(&path).unwrap();
    let ds = file
        .new_dataset::<i32>()
        .shape([2, 3])
        .compact()
        .create("c")
        .unwrap();
    ds.write_slice(&[0, 1], &[2, 2], &[1, 2, 4, 5]).unwrap();
    assert_eq!(ds.read_raw::<i32>().unwrap(), [0, 1, 2, 0, 4, 5]);
    drop(ds);
    file.close().unwrap();
    assert_eq!(read(&path), [0, 1, 2, 0, 4, 5]);
    std::fs::remove_file(&path).ok();
}

#[test]
fn write_slice_into_a_reopened_compact_dataset() {
    let path = tmp("reopened");
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([4])
            .compact()
            .create("c")
            .unwrap()
            .write_raw(&[1, 2, 3, 4])
            .unwrap();
        file.close().unwrap();
    }
    let file = H5File::open_rw(&path).unwrap();
    file.dataset("c")
        .unwrap()
        .write_slice(&[1], &[2], &[20, 30])
        .unwrap();
    file.close().unwrap();
    assert_eq!(read(&path), [1, 20, 30, 4]);
    std::fs::remove_file(&path).ok();
}
