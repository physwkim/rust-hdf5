//! Datatype messages as libhdf5 before 1.4 wrote them. The fixture is
//! upstream's `test/testfiles/tarrold.h5`.

use rust_hdf5::H5File;

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// A version-1 compound member with dimensions is an array of its type, and
/// `h5debug` lists that array at version 1 between the compound and the base.
#[test]
fn a_dimensioned_member_is_listed_as_its_array() {
    let f = H5File::open(fixture("tarrold.h5")).unwrap();
    let nodes: Vec<_> = f
        .object_datatype_versions("Dataset2")
        .unwrap()
        .into_iter()
        .map(|n| (n.depth, n.class, n.version))
        .collect();
    assert_eq!(
        nodes,
        [
            (0, "compound", 1),
            (1, "integer", 1),
            (1, "array", 1),
            (2, "float", 1),
            (1, "array", 1),
            (2, "integer", 1),
            (1, "float", 1),
        ]
    );
}
