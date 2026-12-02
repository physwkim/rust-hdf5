//! Soft links whose values hold `.`, `..` and doubled or trailing `/`:
//! `H5G__traverse_real` walks a value as it walks any path, so `.` and empty
//! components are no step and `..` is a link name like any other, here one
//! that does not exist. Measured under libhdf5 1.14.6 and 2.0.0, read-only
//! and read-write. Fixture from `fixtures/gen_soft_link_dots.py`.

use rust_hdf5::{H5File, Hdf5Error};

/// The values that reach `/g/s` read; `/g/up` dangles, which a writer
/// reports as the absence it reports any dangling soft link as.
fn assert_values(file: &H5File, writer: bool) {
    for link in ["g/rel", "g/reldots", "g/relslash", "abs"] {
        let read = file.dataset(link).and_then(|d| d.read_raw::<i32>());
        assert_eq!(read.ok(), Some(vec![0, 1, 2]), "{link}");
    }
    match file.dataset("g/up").map(|_| ()) {
        Err(Hdf5Error::DanglingLink { .. }) => {}
        Err(Hdf5Error::NotFound(_)) if writer => {}
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_soft_link_value_walks_dot_dot_as_a_link_name() {
    let fixture = "tests/fixtures/soft_link_dots.h5";
    assert_values(&H5File::open(fixture).unwrap(), false);
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_soft_link_dots_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture, &path).unwrap();
    assert_values(&H5File::open_rw(&path).unwrap(), true);
    std::fs::remove_file(&path).ok();
}
