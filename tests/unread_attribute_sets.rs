//! An object whose attribute set does not read back whole is modelled, the
//! set carried as stored. libhdf5 1.14.6 and 2.0 read none of an object's
//! attributes to add or remove its links, lower its link count or write its
//! data, and fail to free it, the link left in place: freeing decodes each
//! message (`H5O__delete_mesg`, H5Omessage.c:1912 at eeba6ab8). Each file
//! below reads in h5py as libhdf5's own session leaves it, but where
//! libhdf5's failed delete of a group frees its children first. Fixtures
//! from `fixtures/gen_kept_dataset_reads.py` and
//! `fixtures/gen_kept_attr_writes.py`.

use rust_hdf5::H5File;

const LATEST: &str = "tests/fixtures/kept_dataset_reads.h5";

fn session(fixture: &str, work: impl FnOnce(&H5File)) -> H5File {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_unread_attribute_sets_{}_{}.h5",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::copy(fixture, &path).unwrap();
    let file = H5File::open_rw(&path).unwrap();
    work(&file);
    file.close().unwrap();
    let after = H5File::open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    after
}

fn members(f: &H5File, group: &str) -> Vec<String> {
    let mut names = f.root_group().group(group).unwrap().link_names().unwrap();
    names.sort();
    names
}

#[test]
fn a_session_that_changes_nothing_leaves_the_file_as_it_was() {
    for fixture in [
        LATEST,
        "tests/fixtures/kept_dataset_reads_v1.h5",
        "tests/fixtures/kept_attr_writes.h5",
        "tests/fixtures/kept_attr_writes_v1.h5",
    ] {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_unread_attribute_sets_same_{}.h5",
            std::process::id()
        ));
        std::fs::copy(fixture, &path).unwrap();
        H5File::open_rw(&path).unwrap().close().unwrap();
        assert!(
            std::fs::read(&path).unwrap() == std::fs::read(fixture).unwrap(),
            "{fixture}"
        );
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn a_link_inside_a_group_whose_attributes_do_not_read_is_added_and_deleted() {
    let f = session("tests/fixtures/kept_attr_writes.h5", |f| {
        f.delete_link("k/room").unwrap()
    });
    assert_eq!(members(&f, "k"), ["dense", "eight", "full", "sub"]);
    let f = session("tests/fixtures/kept_attr_writes_v1.h5", |f| {
        f.delete_link("k/d").unwrap()
    });
    assert!(members(&f, "k").is_empty());
    let f = session(LATEST, |f| {
        f.delete_link("in_kept/d").unwrap();
        f.new_dataset::<i32>()
            .shape([2u64])
            .create("in_kept/new")
            .unwrap()
            .write_raw(&[1i32, 2])
            .unwrap();
    });
    assert_eq!(
        members(&f, "in_kept"),
        ["alias", "kid", "new", "soft", "sub", "t"]
    );
    assert_eq!(
        f.dataset("in_kept/new").unwrap().read_raw::<i32>().unwrap(),
        [1, 2]
    );
    let g = f.root_group().group("in_kept").unwrap();
    assert_eq!(g.attr("g").unwrap().read_numeric::<i32>().unwrap(), 3);
    assert!(g.attr_names().is_err());
}

#[test]
fn an_object_whose_attributes_do_not_read_loses_a_link_but_is_not_freed() {
    let f = session(LATEST, |f| {
        f.delete_link("attr_bad_alias").unwrap();
        f.delete_link("in_kept2").unwrap();
        for name in ["attr_bad", "in_kept", "vds_kept"] {
            let err = f.delete_link(name).unwrap_err().to_string();
            assert!(
                err.contains("its attributes do not read back whole"),
                "{err}"
            );
        }
    });
    let names = f.root_group().link_names().unwrap();
    for name in ["attr_bad", "in_kept", "vds_kept"] {
        assert!(names.iter().any(|n| n == name), "{name}");
    }
    for name in ["attr_bad_alias", "in_kept2"] {
        assert!(!names.iter().any(|n| n == name), "{name}");
    }
    assert_eq!(
        f.dataset("attr_bad").unwrap().read_raw::<i32>().unwrap(),
        [0, 1, 2, 3]
    );
    assert_eq!(
        members(&f, "in_kept"),
        ["alias", "d", "kid", "soft", "sub", "t"]
    );
}
