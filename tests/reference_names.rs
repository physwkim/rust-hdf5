//! An object reference names its target by the first path libhdf5's visit of
//! the file meets it by (`H5G_get_name_by_addr`, H5Gname.c:1085-1151 at
//! eeba6ab8): depth first from the root, each group's links in its native
//! order. Fixtures from `fixtures/gen_reference_names.py`; libhdf5 1.14.6
//! and 2.0 give the names below, in a read-only open and in a write session.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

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

fn names(file: &H5File) -> Vec<Option<String>> {
    file.dataset("refs")
        .unwrap()
        .read_references()
        .unwrap()
        .iter()
        .map(|r| r.path().map(str::to_string))
        .collect()
}

fn work_copy(fixture: &str) -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let work = std::env::temp_dir().join(format!(
        "rust_hdf5_reference_names_{}_{}.h5",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::copy(fixture, &work).unwrap();
    work
}

fn link_a0(file: &H5File) -> rust_hdf5::Result<()> {
    let g = file.create_group("a0")?;
    g.link("x", "/zz/d")?;
    g.link("y", "/plain")
}

type Edit = fn(&H5File) -> rust_hdf5::Result<()>;

/// Edits made in a write session, each with the names libhdf5 gives in that
/// session and once it closes, which are the same.
const SESSIONS: [(&str, Edit, &[&str]); 4] = [
    (
        "tests/fixtures/reference_names_v2.h5",
        |f| f.root_group().group("zz")?.link("p2", "/plain"),
        &["/zz/d", "/zz/t", "/zz/sub", "/zz/p2", "/k_first/orig"],
    ),
    (
        "tests/fixtures/reference_names_v1.h5",
        link_a0,
        &["/a0/x", "/aa/t", "/aa/sub", "/a0/y"],
    ),
    (
        "tests/fixtures/reference_names_v2.h5",
        link_a0,
        &["/aa/d", "/aa/t", "/aa/sub", "/k_after/alias", "/plain2"],
    ),
    (
        "tests/fixtures/reference_names_v1.h5",
        |f| f.delete_link("aa"),
        &["/dense/d", "/dense/t", "/dense/sub", "/plain"],
    ),
];

/// A write session names a target by the first path the visit of the file
/// it will close meets it by: the session's groups with their links in the
/// order close writes them, the groups the reopen kept by their bytes as
/// the file holds them.
#[test]
fn a_write_session_names_a_reference_target_by_the_first_path_libhdf5_visits() {
    let some = |want: &[&str]| -> Vec<_> { want.iter().map(|n| Some(n.to_string())).collect() };
    for (fixture, want) in CASES {
        let file = H5File::open_rw(work_copy(fixture)).unwrap();
        assert_eq!(names(&file), some(want), "{fixture}");
    }
    for (i, (fixture, edit, want)) in SESSIONS.iter().enumerate() {
        let work = work_copy(fixture);
        let file = H5File::open_rw(&work).unwrap();
        edit(&file).unwrap();
        assert_eq!(names(&file), some(want), "edit {i} in session");
        file.close().unwrap();
        assert_eq!(
            names(&H5File::open(&work).unwrap()),
            some(want),
            "edit {i} closed"
        );
    }
}

#[test]
fn a_reference_names_its_target_by_the_first_path_libhdf5_visits() {
    for (fixture, want) in CASES {
        let file = H5File::open(fixture).unwrap();
        let want: Vec<_> = want.iter().map(|n| Some(n.to_string())).collect();
        assert_eq!(names(&file), want, "{fixture}");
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
