//! A reference or a variable-length string read through an external link is
//! an address in the file the link lands in, so it resolves there: libhdf5
//! dereferences against the file of the object it was read from.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::swmr::SwmrFileReader;
use rust_hdf5::types::VarLenUnicode;
use rust_hdf5::{H5File, Reference, TargetPath};

fn tmp_dir() -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_external_link_decode_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `main.h5` linking `ext_payload`, `ext_refs` and `ext_g` into `tgt.h5`,
/// whose `/payload` carries a string and a reference attribute, `/refs`
/// references `/payload`, and `/g` carries a string attribute. `main.h5`
/// holds a dataset of its own first, so its objects sit where `tgt.h5`'s do.
fn linked() -> PathBuf {
    let dir = tmp_dir();
    let tgt = H5File::create(dir.join("tgt.h5")).unwrap();
    let payload = tgt
        .new_dataset::<i32>()
        .shape([3])
        .create("payload")
        .unwrap();
    payload.write_raw(&[1, 2, 3]).unwrap();
    payload
        .new_attr::<VarLenUnicode>()
        .shape(())
        .create("units")
        .unwrap()
        .write_string("volts")
        .unwrap();
    payload
        .new_attr::<u64>()
        .shape(())
        .create("source")
        .unwrap()
        .write_object_references(&["/payload"])
        .unwrap();
    tgt.new_dataset::<u64>()
        .object_references()
        .shape([1])
        .create("refs")
        .unwrap()
        .write_object_references(&["/payload"])
        .unwrap();
    tgt.create_group("g")
        .unwrap()
        .set_attr_string("units", "amps")
        .unwrap();
    tgt.close().unwrap();

    let main = dir.join("main.h5");
    let file = H5File::create(&main).unwrap();
    let own = file.new_dataset::<i32>().shape([3]).create("own").unwrap();
    own.write_raw(&[7, 8, 9]).unwrap();
    own.new_attr::<VarLenUnicode>()
        .shape(())
        .create("units")
        .unwrap()
        .write_string("local")
        .unwrap();
    let root = file.root_group();
    root.create_external_link("ext_payload", "tgt.h5", "/payload")
        .unwrap();
    root.create_external_link("ext_refs", "tgt.h5", "/refs")
        .unwrap();
    root.create_external_link("ext_g", "tgt.h5", "/g").unwrap();
    file.close().unwrap();
    main
}

fn cleanup(main: &Path) {
    let _ = std::fs::remove_dir_all(main.parent().unwrap());
}

fn names_payload(refs: &[Reference]) -> bool {
    matches!(refs, [Reference::Object { path: TargetPath::Named(p), file: None, .. }] if p == "/payload")
}

#[test]
fn a_reference_dataset_resolves_in_the_file_it_was_read_from() {
    let main = linked();
    let file = H5File::open(&main).unwrap();
    let refs = file.dataset("ext_refs").unwrap().read_references().unwrap();
    assert!(names_payload(&refs), "{refs:?}");
    drop(file);
    cleanup(&main);
}

#[test]
fn a_dataset_attribute_resolves_in_the_file_it_was_read_from() {
    let main = linked();
    let file = H5File::open(&main).unwrap();
    let ds = file.dataset("ext_payload").unwrap();
    assert_eq!(ds.attr("units").unwrap().read_string().unwrap(), "volts");
    let refs = ds.attr("source").unwrap().read_references().unwrap();
    assert!(names_payload(&refs), "{refs:?}");
    assert_eq!(
        file.dataset("own")
            .unwrap()
            .attr("units")
            .unwrap()
            .read_string()
            .unwrap(),
        "local"
    );
    drop(file);
    cleanup(&main);
}

#[test]
fn a_swmr_reader_resolves_an_attribute_in_the_file_it_was_read_from() {
    let main = linked();
    let mut r = SwmrFileReader::open(&main).unwrap();
    assert_eq!(
        r.dataset_attr_string("ext_payload", "units").unwrap(),
        "volts"
    );
    assert_eq!(r.group_attr_string("ext_g", "units").unwrap(), "amps");
    assert_eq!(r.dataset_attr_string("own", "units").unwrap(), "local");
    drop(r);
    cleanup(&main);
}
