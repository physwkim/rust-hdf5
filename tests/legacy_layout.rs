//! Datasets whose layout message is version 1 or 2, as libhdf5 before 1.6.3
//! wrote them. The fixtures are upstream's `test/testfiles/{fill_old,deflate,
//! btree_idx_1_6,tlayouto,filespace_1_6}.h5`.

use rust_hdf5::{H5File, StorageLayout};

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

#[cfg(feature = "deflate")]
fn work_copy(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_legacy_layout_{}_{name}",
        std::process::id()
    ));
    std::fs::copy(fixture(name), &path).unwrap();
    path
}

#[test]
fn version_1_contiguous_reads_its_data() {
    let f = H5File::open(fixture("fill_old.h5")).unwrap();
    for (name, value) in [("dset1", 0i32), ("dset2", 4444)] {
        let d = f.dataset(name).unwrap();
        assert_eq!(d.shape().unwrap(), [8, 8]);
        assert_eq!(d.storage_layout().unwrap(), StorageLayout::Contiguous);
        assert_eq!(d.read_raw::<i32>().unwrap(), vec![value; 64], "{name}");
    }
}

#[test]
#[cfg(feature = "deflate")]
fn version_1_chunked_reads_its_data() {
    let f = H5File::open(fixture("deflate.h5")).unwrap();
    let d = f.dataset("Dataset1").unwrap();
    assert_eq!(d.shape().unwrap(), [100, 200]);
    assert_eq!(d.chunk_dims(), Some(vec![50, 50]));
    let expect: Vec<i32> = (0..100 * 200).map(|k| k % 200 % 5).collect();
    assert_eq!(d.read_raw::<i32>().unwrap(), expect);

    let f = H5File::open(fixture("btree_idx_1_6.h5")).unwrap();
    for name in ["dset", "dset_filter"] {
        let d = f.dataset(name).unwrap();
        assert_eq!(d.read_raw::<i32>().unwrap(), (0..10).collect::<Vec<_>>());
    }
}

/// The version-2 message's 32-bit dimensions cannot hold this dataset's
/// 2^33 x (2^28 + 1) extent; its size comes from the dataspace instead.
#[test]
fn version_2_contiguous_is_sized_from_its_dataspace() {
    let f = H5File::open(fixture("tlayouto.h5")).unwrap();
    let d = f.dataset("Dataset").unwrap();
    assert_eq!(d.shape().unwrap(), [1 << 33, (1 << 28) + 1]);
    let last = [(1u64 << 33) - 1, 1 << 28];
    assert_eq!(d.read_slice::<i32>(&last, &[1, 1]).unwrap(), [0]);
}

#[test]
#[cfg(feature = "deflate")]
fn a_rewrite_keeps_legacy_datasets_readable() {
    let path = work_copy("btree_idx_1_6.h5");
    {
        let f = H5File::open_rw(&path).unwrap();
        let d = f.dataset("dset_filter").unwrap();
        d.write_slice(&[4], &[2], &[10i32, 11]).unwrap();
        f.close().unwrap();
    }
    let f = H5File::open(&path).unwrap();
    let mut expect: Vec<i32> = (0..10).collect();
    expect[4..6].copy_from_slice(&[10, 11]);
    assert_eq!(
        f.dataset("dset_filter").unwrap().read_raw::<i32>().unwrap(),
        expect
    );
    assert_eq!(
        f.dataset("dset").unwrap().read_raw::<i32>().unwrap(),
        (0..10).collect::<Vec<_>>()
    );
    std::fs::remove_file(&path).ok();

    let path = work_copy("filespace_1_6.h5");
    {
        let f = H5File::open_rw(&path).unwrap();
        f.dataset("dset")
            .unwrap()
            .write_slice(&[90], &[3], &[7i32; 3])
            .unwrap();
        f.close().unwrap();
    }
    let f = H5File::open(&path).unwrap();
    let mut expect: Vec<i32> = (0..100).collect();
    expect[90..93].fill(7);
    assert_eq!(
        f.dataset("dset").unwrap().read_raw::<i32>().unwrap(),
        expect
    );
    std::fs::remove_file(&path).ok();
}
