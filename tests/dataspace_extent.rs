//! A dataset extent `H5Screate_simple` refuses — a dimension above its
//! maximum, or an unlimited current dimension — and a storage or chunk size
//! past `u64` are refused at create, so the writer cannot produce a dataset
//! libhdf5 will not open.

use std::path::PathBuf;

use rust_hdf5::H5File;

fn path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_dataspace_extent_{tag}_{}.h5",
        std::process::id()
    ))
}

#[test]
fn an_extent_h5screate_simple_refuses_is_refused_and_leaves_its_name_free() {
    let p = path("dataset");
    let ext = path("external").with_extension("bin");
    let ext_name = ext.to_str().unwrap();
    let f = H5File::create(&p).unwrap();
    assert!(f
        .new_dataset::<u8>()
        .shape([4])
        .max_shape(&[Some(2)])
        .chunk(&[1])
        .create("x")
        .is_err());
    assert!(f
        .new_dataset::<u8>()
        .shape([u64::MAX])
        .chunk(&[1])
        .create("x")
        .is_err());
    assert!(f
        .new_dataset::<u8>()
        .shape([4])
        .max_shape(&[Some(2)])
        .external(&[(ext_name, 0, 4)])
        .create("x")
        .is_err());
    f.new_dataset::<u8>()
        .shape([4])
        .max_shape(&[Some(8)])
        .chunk(&[2])
        .create("x")
        .unwrap()
        .write_raw(&[1u8, 2, 3, 4])
        .unwrap();
    f.close().unwrap();

    let f = H5File::open(&p).unwrap();
    let x = f.dataset("x").unwrap();
    assert_eq!(x.max_shape().unwrap(), [Some(8)]);
    assert_eq!(x.read_raw::<u8>().unwrap(), [1, 2, 3, 4]);
    drop(f);
    std::fs::remove_file(&p).ok();
    std::fs::remove_file(&ext).ok();
}

#[test]
fn a_dataset_whose_storage_or_chunk_overflows_u64_is_refused_and_leaves_its_name_free() {
    let p = path("overflow");
    let ext = path("overflow_external").with_extension("bin");
    let f = H5File::create(&p).unwrap();
    let huge = 1usize << 62;
    assert!(f
        .new_dataset::<u64>()
        .shape([huge as u64])
        .create("x")
        .is_err());
    assert!(f
        .new_dataset::<u64>()
        .shape([huge as u64])
        .compact()
        .create("x")
        .is_err());
    assert!(f
        .new_dataset::<u64>()
        .shape([huge as u64])
        .external(&[(ext.to_str().unwrap(), 0, u64::MAX)])
        .create("x")
        .is_err());
    assert!(f
        .new_dataset::<u64>()
        .shape([0])
        .max_shape(&[None])
        .chunk(&[huge as u64])
        .create("x")
        .is_err());
    assert!(f
        .new_dataset::<u64>()
        .shape([huge as u64])
        .chunk(&[huge as u64])
        .create("x")
        .is_err());
    f.new_dataset::<u64>()
        .shape([2])
        .create("x")
        .unwrap()
        .write_raw(&[5u64, 6])
        .unwrap();
    f.close().unwrap();

    let f = H5File::open(&p).unwrap();
    assert_eq!(f.dataset("x").unwrap().read_raw::<u64>().unwrap(), [5, 6]);
    drop(f);
    std::fs::remove_file(&p).ok();
}
