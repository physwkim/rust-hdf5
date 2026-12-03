//! libhdf5 allocates contiguous storage at the first write, so a dataset it
//! created and never wrote has no block; writing it under `open_rw` places
//! the block, as `H5Dwrite` does.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/late_alloc.h5")
}

fn assert_written(f: &H5File) {
    assert_eq!(
        f.dataset("plain").unwrap().read_raw::<i32>().unwrap(),
        [0, 5, 6, 0]
    );
    assert_eq!(
        f.dataset("filled").unwrap().read_raw::<i32>().unwrap(),
        [7, 5, 6, 7]
    );
    assert_eq!(
        f.dataset("whole").unwrap().read_raw::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    let refs = f.dataset("refs").unwrap().read_references().unwrap();
    assert_eq!(refs[0].path(), Some("/plain"));
    assert_eq!(refs[1], rust_hdf5::Reference::Null);
    assert_eq!(
        f.dataset("strings").unwrap().read_vlen_strings().unwrap(),
        ["", "b", ""]
    );
}

#[test]
fn a_late_allocated_contiguous_dataset_is_placed_on_write() {
    let p = std::env::temp_dir().join(format!("rust_hdf5_late_alloc_{}.h5", std::process::id()));
    std::fs::copy(fixture(), &p).unwrap();
    let f = H5File::open_rw(&p).unwrap();
    f.dataset("plain")
        .unwrap()
        .write_slice::<i32>(&[1], &[2], &[5, 6])
        .unwrap();
    f.dataset("filled")
        .unwrap()
        .write_slice::<i32>(&[1], &[2], &[5, 6])
        .unwrap();
    f.dataset("whole")
        .unwrap()
        .write_raw::<i32>(&[1, 2, 3, 4])
        .unwrap();
    f.dataset("refs")
        .unwrap()
        .write_object_references(&["/plain"])
        .unwrap();
    f.dataset("strings")
        .unwrap()
        .write_vlen_strings_slice(1, &["b"])
        .unwrap();
    assert_written(&f);
    f.close().unwrap();
    let f = H5File::open(&p).unwrap();
    assert_written(&f);
    drop(f);
    std::fs::remove_file(&p).ok();
}

fn assert_unwritten(f: &H5File) {
    assert_eq!(
        f.dataset("filled").unwrap().read_raw::<i32>().unwrap(),
        [7; 4]
    );
    assert_eq!(
        f.dataset("refs").unwrap().read_references().unwrap(),
        [rust_hdf5::Reference::Null, rust_hdf5::Reference::Null]
    );
    let strings = f.dataset("strings").unwrap();
    assert_eq!(strings.read_vlen_strings().unwrap(), ["", "", ""]);
    assert_eq!(
        strings.read_vlen_bytes().unwrap(),
        [Vec::<u8>::new(), vec![], vec![]]
    );
}

#[test]
fn an_unwritten_dataset_reads_one_fill_value_per_element() {
    assert_unwritten(&H5File::open(fixture()).unwrap());
    let p = std::env::temp_dir().join(format!(
        "rust_hdf5_late_alloc_unwritten_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture(), &p).unwrap();
    let f = H5File::open_rw(&p).unwrap();
    assert_unwritten(&f);
    f.close().unwrap();
    std::fs::remove_file(&p).ok();
}
