//! `H5Attribute::shape` gives what `H5Sget_simple_extent_dims` gives for
//! `H5Aget_space`, and `H5Attribute::is_null` tells the NULL dataspace from a
//! scalar, which share an empty shape. The fixture's answers are libhdf5's,
//! 1.14.6 and 2.0 alike (`fixtures/gen_attribute_shape.py`).

use rust_hdf5::{H5Attribute, H5File};

const FIXTURE: &str = "tests/fixtures/attribute_shape.h5";
const PINNED_PYTHON: &str = "/home/stevek/micromamba/envs/tomo/bin/python";

/// What libhdf5 reads of the attributes the crate wrote to `d` of `path`.
fn libhdf5_reads(path: &std::path::Path) {
    let py = std::env::var("RUST_HDF5_TEST_PYTHON")
        .or_else(|_| std::env::var("RUST_HDF5_ORACLE_PYTHON"))
        .unwrap_or_else(|_| PINNED_PYTHON.to_string());
    if !std::path::Path::new(&py).exists() {
        eprintln!("skipping the libhdf5 check: {py} not present");
        return;
    }
    let script = format!(
        "import h5py\n\
         with h5py.File(r'{}', 'r') as f:\n\
         \x20   a = f['d'].attrs\n\
         \x20   got = (a['grid'].shape, a['grid'].tolist(), a['one'].shape, float(a['one']))\n\
         assert got == ((2, 3), [[0, 1, 2], [3, 4, 5]], (), 1.5), got\n",
        path.display()
    );
    let status = std::process::Command::new(py)
        .arg("-I")
        .arg("-c")
        .arg(&script)
        .status()
        .unwrap();
    assert!(status.success(), "libhdf5 reads {}", path.display());
}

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
    // `H5Aget_space` gives the dataspace an attribute was created with,
    // before and after a write (H5Aint.c:1013 at eeba6ab8).
    let grid: H5Attribute = ds.new_attr::<i32>().shape([2, 3]).create("grid").unwrap();
    assert_eq!(grid.shape().unwrap(), [2, 3]);
    assert!(!grid.is_null().unwrap());
    grid.write_array(&[0i32; 6]).unwrap();
    assert_eq!(grid.shape().unwrap(), [2, 3]);
    let one = ds.new_attr::<f64>().shape(()).create("one").unwrap();
    assert_eq!(one.shape().unwrap(), Vec::<u64>::new());
    one.write_numeric(&1.5f64).unwrap();
    // A write through an opened attribute keeps its dataspace, as `H5Awrite`.
    let opened = ds.attr("grid").unwrap();
    assert_eq!(opened.shape().unwrap(), [2, 3]);
    opened.write_array(&[0i32, 1, 2, 3, 4, 5]).unwrap();
    file.close().unwrap();
    let file = H5File::open(&path).unwrap();
    let ds = file.dataset("d").unwrap();
    assert_eq!(ds.attr("grid").unwrap().shape().unwrap(), [2, 3]);
    assert_eq!(
        ds.attr("grid").unwrap().read_numeric_as::<i32>().unwrap(),
        [0, 1, 2, 3, 4, 5]
    );
    let one = ds.attr("one").unwrap();
    assert_eq!(one.shape().unwrap(), Vec::<u64>::new());
    assert!(!one.is_null().unwrap());
    libhdf5_reads(&path);
    std::fs::remove_file(&path).ok();
}
