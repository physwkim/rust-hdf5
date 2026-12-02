//! `H5Attribute::shape` gives what `H5Sget_simple_extent_dims` gives for
//! `H5Aget_space`, and `H5Attribute::is_null` tells the NULL dataspace from a
//! scalar, which share an empty shape. The fixture's answers are libhdf5's,
//! 1.14.6 and 2.0 alike (`fixtures/gen_attribute_shape.py`).

use rust_hdf5::{H5Attribute, H5File};

const FIXTURE: &str = "tests/fixtures/attribute_shape.h5";

const EXPECTED: [(&str, &[u64], bool); 8] = [
    ("scalar", &[], false),
    ("vec", &[3], false),
    ("grid", &[2, 3], false),
    ("cube", &[2, 1, 4], false),
    ("zero", &[0], false),
    ("null", &[], true),
    ("s", &[], false),
    ("sv", &[2], false),
];

fn check(file: &H5File) {
    let ds = file.dataset("d").unwrap();
    for (name, dims, null) in EXPECTED {
        for (on, attr) in [("/", file.attr(name)), ("/d", ds.attr(name))] {
            let attr = attr.unwrap();
            assert_eq!(attr.shape().unwrap(), dims, "{on} {name}");
            assert_eq!(attr.is_null().unwrap(), null, "{on} {name}");
        }
    }
}

#[test]
fn an_attributes_shape_is_its_dataspaces_dims() {
    check(&H5File::open(FIXTURE).unwrap());
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_attribute_shape_{}.h5",
        std::process::id()
    ));
    std::fs::copy(FIXTURE, &path).unwrap();
    let rw = H5File::open_rw(&path).unwrap();
    check(&rw);
    rw.close().unwrap();
    std::fs::remove_file(&path).ok();
}

#[test]
fn an_attribute_this_crate_writes_has_the_shape_it_was_given() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_attribute_shape_written_{}.h5",
        std::process::id()
    ));
    let file = H5File::create(&path).unwrap();
    let ds = file.new_dataset::<i32>().shape([4]).create("d").unwrap();
    let grid: H5Attribute = ds.new_attr::<i32>().shape([2, 3]).create("grid").unwrap();
    assert!(grid.shape().is_err());
    grid.write_array(&[0i32; 6]).unwrap();
    ds.new_attr::<f64>()
        .shape(())
        .create("one")
        .unwrap()
        .write_numeric(&1.5f64)
        .unwrap();
    assert_eq!(ds.attr("grid").unwrap().shape().unwrap(), [2, 3]);
    file.close().unwrap();
    let file = H5File::open(&path).unwrap();
    let ds = file.dataset("d").unwrap();
    assert_eq!(ds.attr("grid").unwrap().shape().unwrap(), [2, 3]);
    let one = ds.attr("one").unwrap();
    assert_eq!(one.shape().unwrap(), Vec::<u64>::new());
    assert!(!one.is_null().unwrap());
    std::fs::remove_file(&path).ok();
}
