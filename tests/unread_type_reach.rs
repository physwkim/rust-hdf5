//! A committed type whose attributes do not read, kept only by what a delete
//! lets go of, is not let go of either: the attribute of a type the delete
//! frees, a group's attribute, a link a group carries by its bytes. libhdf5
//! 1.14.6 and 2.0 fail each delete, as freeing the type decodes each of its
//! messages (`H5O__delete_mesg`, H5Omessage.c:1912 at eeba6ab8). Fixtures
//! from `fixtures/gen_unread_type_reach.py`.

use rust_hdf5::H5File;

const FIXTURES: [&str; 2] = [
    "tests/fixtures/unread_type_reach.h5",
    "tests/fixtures/unread_type_reach_v1.h5",
];

#[test]
fn a_delete_that_frees_an_unread_type_through_what_it_lets_go_of_is_refused() {
    for fixture in FIXTURES {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_unread_type_reach_{}_{}",
            std::process::id(),
            fixture.rsplit('/').next().unwrap()
        ));
        std::fs::copy(fixture, &path).unwrap();
        let f = H5File::open_rw(&path).unwrap();
        let refused = |what: &str, err: rust_hdf5::Hdf5Error| {
            let err = err.to_string();
            assert!(
                err.contains("its attributes do not read back whole"),
                "{fixture} {what}: {err}"
            );
        };
        refused("ta", f.delete_link("ta").unwrap_err());
        refused("g", f.delete_group("g").unwrap_err());
        f.delete_group("gx").unwrap();
        refused("gc", f.delete_group("gc").unwrap_err());
        f.close().unwrap();

        let f = H5File::open(&path).unwrap();
        let mut names = f.root_group().link_names().unwrap();
        names.sort();
        assert_eq!(names, ["g", "gc", "ta"], "{fixture}");
        drop(f);
        std::fs::remove_file(&path).unwrap();
    }
}
