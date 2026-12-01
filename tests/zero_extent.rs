//! An extent with a zero dimension holds no elements however large the other
//! dimensions are; libhdf5 creates and reads such datasets.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const H: usize = 1 << 32;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/zero_extent.h5")
}

fn temp(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_zero_extent_{tag}_{}.h5",
        std::process::id()
    ))
}

fn assert_empty(f: &H5File, name: &str) {
    let d = f.dataset(name).unwrap();
    assert_eq!(d.shape(), [H, H, 0], "{name}");
    assert_eq!(d.total_elements(), 0, "{name}");
    assert!(d.read_raw::<u8>().unwrap().is_empty(), "{name}");
    assert!(d
        .read_slice::<u8>(&[0, 0, 0], &[H, H, 0])
        .unwrap()
        .is_empty());
    assert!(d
        .read_hyperslab::<u8>(&[0, 0, 0], &[1, 1, 1], &[H, H, 0], &[1, 1, 1])
        .unwrap()
        .is_empty());
}

#[test]
fn a_libhdf5_zero_extent_reads_as_empty() {
    let f = H5File::open(fixture()).unwrap();
    for name in ["contig", "chunked"] {
        assert_empty(&f, name);
    }
}

#[test]
fn a_libhdf5_zero_extent_reads_as_empty_under_open_rw() {
    let p = temp("rw");
    std::fs::copy(fixture(), &p).unwrap();
    let f = H5File::open_rw(&p).unwrap();
    for name in ["contig", "chunked"] {
        assert_empty(&f, name);
    }
    f.close().unwrap();
    let f = H5File::open(&p).unwrap();
    for name in ["contig", "chunked"] {
        assert_empty(&f, name);
    }
    drop(f);
    std::fs::remove_file(&p).ok();
}

#[test]
fn a_zero_extent_dataset_is_created() {
    let p = temp("create");
    let f = H5File::create(&p).unwrap();
    let contig = f
        .new_dataset::<u8>()
        .shape([H, H, 0])
        .create("contig")
        .unwrap();
    let chunked = f
        .new_dataset::<u8>()
        .shape([H, H, 0])
        .chunk(&[1, 1, 1])
        .max_shape(&[None, None, None])
        .create("chunked")
        .unwrap();
    for d in [&contig, &chunked] {
        d.write_slice::<u8>(&[0, 0, 0], &[H, H, 0], &[]).unwrap();
        d.write_raw::<u8>(&[]).unwrap();
    }
    drop((contig, chunked));
    f.close().unwrap();
    let f = H5File::open(&p).unwrap();
    for name in ["contig", "chunked"] {
        assert_empty(&f, name);
    }
    drop(f);
    std::fs::remove_file(&p).ok();
}
