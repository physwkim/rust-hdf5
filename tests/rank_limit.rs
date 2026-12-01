//! libhdf5 refuses an extent of more than 32 dimensions when one is created
//! (`H5Screate_simple`) and when one is read, so a file the writer produced
//! past that rank would not open anywhere else.

use std::path::PathBuf;

use rust_hdf5::H5File;

fn path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_rank_limit_{tag}_{}.h5",
        std::process::id()
    ))
}

#[test]
fn a_dataset_of_rank_33_is_refused_and_leaves_its_name_free() {
    let p = path("dataset");
    let f = H5File::create(&p).unwrap();
    let over = vec![1usize; 33];
    assert!(f.new_dataset::<u8>().shape(&over).create("x").is_err());
    assert!(f
        .new_dataset::<u8>()
        .shape(&over)
        .chunk(&over)
        .create("x")
        .is_err());
    assert!(f
        .new_dataset::<u8>()
        .shape(&over)
        .compact()
        .create("x")
        .is_err());
    f.new_dataset::<u8>()
        .shape(vec![1usize; 32])
        .create("x")
        .unwrap()
        .write_raw(&[7u8])
        .unwrap();
    f.close().unwrap();

    let f = H5File::open(&p).unwrap();
    let x = f.dataset("x").unwrap();
    assert_eq!(x.shape(), vec![1usize; 32]);
    assert_eq!(x.read_raw::<u8>().unwrap(), [7]);
    drop(f);
    std::fs::remove_file(&p).ok();
}

#[test]
fn an_attribute_of_rank_33_is_refused_and_keeps_the_value_it_would_replace() {
    let p = path("attribute");
    let f = H5File::create(&p).unwrap();
    let root = f.root_group();
    root.set_attr_string("s", "old").unwrap();
    let over = vec![1usize; 33];
    assert!(root.set_attr_string_array_nd("s", &["new"], &over).is_err());
    assert!(root.set_attr_array_numeric_nd("n", &[1u8], &over).is_err());
    root.set_attr_array_numeric_nd("n", &[1u8], &[1usize; 32])
        .unwrap();
    f.close().unwrap();

    let f = H5File::open(&p).unwrap();
    let root = f.root_group();
    assert_eq!(root.attr_string("s").unwrap(), "old");
    assert_eq!(root.attr("n").unwrap().read_raw().unwrap(), [1]);
    drop(f);
    std::fs::remove_file(&p).ok();
}
