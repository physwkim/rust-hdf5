//! An extent with a zero dimension holds no elements however large the other
//! dimensions are; libhdf5 creates and reads such datasets.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const H: u64 = 1 << 32;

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
    assert_eq!(d.shape().unwrap(), [H, H, 0], "{name}");
    assert_eq!(d.total_elements().unwrap(), 0, "{name}");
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

#[test]
fn an_empty_reference_batch_into_a_zero_extent_writes_nothing() {
    let p = temp("refs");
    let f = H5File::create(&p).unwrap();
    f.new_dataset::<u8>().shape([1u64]).create("t").unwrap();
    let obj = f
        .new_dataset::<u64>()
        .object_references()
        .shape([0u64])
        .create("obj")
        .unwrap();
    let region = f
        .new_dataset::<u64>()
        .region_references()
        .shape([0u64])
        .create("region")
        .unwrap();
    let std = f
        .new_dataset::<u64>()
        .std_region_references()
        .shape([0u64])
        .create("std")
        .unwrap();
    obj.write_object_references(&[]).unwrap();
    region.write_region_references(&[]).unwrap();
    std.write_std_region_references(&[]).unwrap();
    std.write_attribute_references(&[]).unwrap();
    let err = obj.write_object_references(&["/t"]).unwrap_err();
    assert!(err.to_string().contains("outside the dataset's 0"), "{err}");
    drop((obj, region, std));
    f.close().unwrap();
    let f = H5File::open(&p).unwrap();
    for name in ["obj", "region", "std"] {
        assert_eq!(f.dataset(name).unwrap().shape().unwrap(), [0], "{name}");
    }
    drop(f);
    std::fs::remove_file(&p).ok();
}
