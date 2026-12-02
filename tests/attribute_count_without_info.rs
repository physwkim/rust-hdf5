//! A version-2 header with attribute messages but no attribute info message:
//! `H5O__attr_count_real` counts its attributes as none (H5Oattribute.c:1640
//! at eeba6ab8), while listing and opening them still find them. libhdf5
//! adds the message only when an attribute is created on the object
//! (`H5O__attr_create`, H5Oattribute.c:299).

use std::path::Path;

use rust_hdf5::H5File;

#[test]
fn a_v2_header_without_attribute_info_counts_no_attributes() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/attribute_count_without_info.h5");
    let f = H5File::open(&fixture).unwrap();
    let d = f.dataset("d").unwrap();
    assert_eq!(d.header_attr_count().unwrap(), 0);
    assert_eq!(d.attr_names().unwrap(), ["x", "y"]);
    assert_eq!(d.attr("y").unwrap().read_numeric::<i32>().unwrap(), 2);
    let g = f.root_group().group("g").unwrap();
    assert_eq!(g.header_attr_count().unwrap(), 0);
    assert_eq!(g.attr_names().unwrap(), ["z"]);
    let t = f.named_datatype("t").unwrap();
    assert_eq!(t.header_attr_count().unwrap(), 0);
    assert_eq!(t.attr_names().unwrap(), ["w"]);

    // Read-write, each keeps its header as it is.
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_attribute_count_without_info_{}.h5",
        std::process::id()
    ));
    std::fs::copy(&fixture, &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    assert_eq!(f.dataset("d").unwrap().header_attr_count().unwrap(), 0);
    let g = f.root_group().group("g").unwrap();
    assert_eq!(g.header_attr_count().unwrap(), 0);
    assert_eq!(g.attr_names().unwrap(), ["z"]);
    assert_eq!(
        f.named_datatype("t").unwrap().header_attr_count().unwrap(),
        0
    );
    f.close().unwrap();
    std::fs::remove_file(&path).unwrap();
}

fn changed(label: &str, change: impl FnOnce(&H5File)) -> H5File {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/attribute_count_without_info.h5");
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_attribute_count_without_info_{label}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(&fixture, &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    change(&f);
    f.close().unwrap();
    let f = H5File::open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    f
}

#[test]
fn a_rewritten_header_adds_no_attribute_info() {
    let f = changed("rewritten", |f| {
        let g = f.root_group().group("g").unwrap();
        g.create_group("n").unwrap();
        g.link("alias", "/d").unwrap();
        g.set_attr_numeric("z", &5i32).unwrap();
        assert_eq!(g.header_attr_count().unwrap(), 0);
        assert_eq!(f.dataset("d").unwrap().header_attr_count().unwrap(), 0);
    });
    let g = f.root_group().group("g").unwrap();
    assert_eq!(g.header_attr_count().unwrap(), 0);
    assert_eq!(g.attr("z").unwrap().read_numeric::<i32>().unwrap(), 5);
    let d = f.dataset("g/alias").unwrap();
    assert_eq!(d.header_attr_count().unwrap(), 0);
    assert_eq!(d.attr_names().unwrap(), ["x", "y"]);
}

#[test]
fn an_attribute_created_adds_the_attribute_info() {
    let f = changed("created", |f| {
        f.root_group()
            .group("g")
            .unwrap()
            .set_attr_numeric("q", &9i32)
            .unwrap();
        f.dataset("d")
            .unwrap()
            .new_attr::<i32>()
            .shape(())
            .create("q")
            .unwrap()
            .write_numeric(&9i32)
            .unwrap();
    });
    let g = f.root_group().group("g").unwrap();
    assert_eq!(g.header_attr_count().unwrap(), 2);
    assert_eq!(g.attr_names().unwrap(), ["q", "z"]);
    assert_eq!(f.dataset("d").unwrap().header_attr_count().unwrap(), 3);
}
