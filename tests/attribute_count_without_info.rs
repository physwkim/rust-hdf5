//! A version-2 header with attribute messages but no attribute info message:
//! `H5O__attr_count_real` counts its attributes as none (H5Oattribute.c:1640
//! at eeba6ab8), while listing and opening them still find them.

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
