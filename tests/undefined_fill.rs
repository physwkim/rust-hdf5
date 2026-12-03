//! A dataset libhdf5 created with no fill value (`H5Pset_fill_value` with a
//! null value) has no data until it is written.

use std::path::{Path, PathBuf};

use rust_hdf5::{FillValue, H5File};

const NAMES: [&str; 3] = ["contig", "never", "chunked"];

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/undefined_fill.h5")
}

fn copy(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "rust_hdf5_undefined_fill_{tag}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture(), &p).unwrap();
    p
}

#[test]
fn a_rewrite_keeps_the_fill_value_undefined() {
    let p = copy("rewrite");
    let f = H5File::open_rw(&p).unwrap();
    for name in NAMES {
        f.dataset(name)
            .unwrap()
            .write_slice::<i32>(&[0], &[2], &[5, 6])
            .unwrap();
    }
    f.close().unwrap();
    let f = H5File::open(&p).unwrap();
    for name in NAMES {
        let d = f.dataset(name).unwrap();
        assert_eq!(d.fill_value().unwrap(), FillValue::Undefined, "{name}");
        assert_eq!(d.read_raw::<i32>().unwrap(), [5, 6, 0, 0], "{name}");
    }
    drop(f);
    std::fs::remove_file(&p).ok();
}

fn assert_no_data(f: &H5File) {
    for name in ["contig", "chunked"] {
        let d = f.dataset(name).unwrap();
        let errors = [
            d.read_raw::<i32>().unwrap_err(),
            d.read_slice::<i32>(&[1], &[2]).unwrap_err(),
        ];
        for err in errors {
            assert!(
                err.to_string().contains("no data can be read"),
                "{name}: {err}"
            );
        }
    }
    assert_eq!(
        f.dataset("never").unwrap().read_raw::<i32>().unwrap(),
        [0; 4]
    );
}

#[test]
fn an_unwritten_dataset_with_no_fill_value_has_no_data() {
    assert_no_data(&H5File::open(fixture()).unwrap());
    let p = copy("unwritten");
    let f = H5File::open_rw(&p).unwrap();
    assert_no_data(&f);
    f.close().unwrap();
    std::fs::remove_file(&p).ok();
}
