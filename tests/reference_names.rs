//! An object reference names its target by the first path libhdf5's visit of
//! the file meets it by (`H5G_get_name_by_addr`, H5Gname.c:1085-1151 at
//! eeba6ab8): depth first from the root, each group's links in its native
//! order. Fixtures from `fixtures/gen_reference_names.py`; libhdf5 1.14.6
//! and 2.0 give the names below.

use rust_hdf5::H5File;

const CASES: [(&str, &[&str]); 2] = [
    (
        "tests/fixtures/reference_names_v1.h5",
        &["/aa/d", "/aa/t", "/aa/sub", "/plain"],
    ),
    (
        "tests/fixtures/reference_names_v2.h5",
        &[
            "/zz/d",
            "/zz/t",
            "/zz/sub",
            "/k_after/alias",
            "/k_first/orig",
        ],
    ),
];

#[test]
fn a_reference_names_its_target_by_the_first_path_libhdf5_visits() {
    for (fixture, want) in CASES {
        let file = H5File::open(fixture).unwrap();
        let names: Vec<_> = file
            .dataset("refs")
            .unwrap()
            .read_references()
            .unwrap()
            .iter()
            .map(|r| r.path().map(str::to_string))
            .collect();
        let want: Vec<_> = want.iter().map(|n| Some(n.to_string())).collect();
        assert_eq!(names, want, "{fixture}");
    }
}

/// The header of a committed type is found by every path to it, not only
/// by the one that names it.
#[test]
fn every_path_to_a_committed_type_reaches_its_header() {
    for (fixture, _) in CASES {
        let file = H5File::open(fixture).unwrap();
        let flags: Vec<_> = ["zz/t", "aa/t", "dense/t"]
            .iter()
            .map(|p| file.object_message_flags(p).map_err(|e| e.to_string()))
            .collect();
        assert!(flags[0].is_ok(), "{fixture}: {:?}", flags[0]);
        assert!(flags.iter().all(|f| *f == flags[0]), "{fixture}: {flags:?}");
    }
}
