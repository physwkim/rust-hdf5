//! A committed type whose attributes do not read is not let go of where that
//! frees it: its last name, the group holding that name, the last dataset or
//! attribute sharing it. libhdf5 1.14.6 and 2.0 fail each of these, the link
//! or attribute left in place, since freeing the type decodes each of its
//! messages (`H5O__delete_mesg`, H5Omessage.c:1912 at eeba6ab8); a name of
//! several goes. Fixtures from `fixtures/gen_unread_type_free.py`.

use rust_hdf5::{DatatypeMessage, H5File};

const FIXTURES: [&str; 2] = [
    "tests/fixtures/unread_type_free.h5",
    "tests/fixtures/unread_type_free_v1.h5",
];

#[test]
fn a_committed_type_whose_attributes_do_not_read_is_not_freed() {
    for fixture in FIXTURES {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_unread_type_free_{}_{}",
            std::process::id(),
            fixture.rsplit('/').next().unwrap()
        ));
        std::fs::copy(fixture, &path).unwrap();
        let f = H5File::open_rw(&path).unwrap();
        let refused = |err: rust_hdf5::Hdf5Error| {
            let err = err.to_string();
            assert!(
                err.contains("its attributes do not read back whole"),
                "{fixture}: {err}"
            );
        };
        refused(f.delete_link("t").unwrap_err());
        f.delete_link("t2").unwrap();
        refused(f.delete_group("gt").unwrap_err());
        f.delete_link("t4").unwrap();
        refused(f.delete_dataset("d4").unwrap_err());
        f.delete_link("tx").unwrap();
        let x = f.dataset("x").unwrap();
        refused(
            x.set_attr_typed(
                "a",
                DatatypeMessage::i32_type(),
                5i32.to_le_bytes().to_vec(),
            )
            .unwrap_err(),
        );
        f.close().unwrap();

        let f = H5File::open(&path).unwrap();
        let mut names = f.root_group().link_names().unwrap();
        names.sort();
        assert_eq!(names, ["d4", "gt", "t", "t2b", "x"], "{fixture}");
        assert_eq!(
            f.root_group().group("gt").unwrap().link_names().unwrap(),
            ["t3"],
            "{fixture}"
        );
        assert_eq!(f.dataset("d4").unwrap().read_raw::<i32>().unwrap(), [0, 1]);
        assert_eq!(
            f.dataset("x")
                .unwrap()
                .attr("a")
                .unwrap()
                .read_numeric::<i32>()
                .unwrap(),
            3,
            "{fixture}"
        );
        drop(f);
        std::fs::remove_file(&path).unwrap();
    }
}
