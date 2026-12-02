//! A value written through a handle a write session opened on a group's
//! attribute, the root's included, reaches the file, as `H5Awrite` writes
//! it; libhdf5 1.14.6 and 2.0 read back the values asserted here. Fixture
//! from `fixtures/gen_group_attr_handle_writes.py`.

use rust_hdf5::H5File;

#[test]
fn a_group_attribute_handle_writes_in_a_write_session() {
    let work = std::env::temp_dir().join(format!(
        "rust_hdf5_group_attr_handle_writes_{}.h5",
        std::process::id()
    ));
    std::fs::copy("tests/fixtures/group_attr_handle_writes.h5", &work).unwrap();
    let f = H5File::open_rw(&work).unwrap();
    let root = f.root_group();
    root.attr("r").unwrap().write_numeric(&2i32).unwrap();
    root.group("g")
        .unwrap()
        .attr("a")
        .unwrap()
        .write_numeric(&3i32)
        .unwrap();
    f.close().unwrap();
    let f = H5File::open(&work).unwrap();
    let root = f.root_group();
    let read =
        |g: &rust_hdf5::H5Group, name: &str| g.attr(name).unwrap().read_numeric::<i32>().unwrap();
    assert_eq!(read(&root, "r"), 2);
    assert_eq!(read(&root.group("g").unwrap(), "a"), 3);
    std::fs::remove_file(&work).ok();
}
