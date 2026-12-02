//! A reference's target is named by libhdf5's search of the file for its
//! address, which fails once it meets an object header or a group's links it
//! cannot read before it reaches the target (`H5G_get_name_by_addr`,
//! H5Gname.c:1115 at eeba6ab8). Every answer here is the one libhdf5 1.14.6
//! and 2.0 give, in a read-only open and in a write session. From
//! `fixtures/gen_reference_name_search.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::{H5File, Reference, TargetPath};

const FAILED: &str = "search failed";

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

fn answers(refs: &[Reference]) -> Vec<String> {
    refs.iter()
        .map(|r| {
            assert!(r.address().is_some());
            match r.target_path().unwrap() {
                TargetPath::Named(path) => path.clone(),
                TargetPath::Unnamed => String::new(),
                TargetPath::SearchFailed(why) => {
                    assert!(!why.is_empty());
                    FAILED.to_string()
                }
            }
        })
        .collect()
}

fn names(kind: &str) -> Vec<String> {
    let path = fixture(&format!("reference_name_search_{kind}"));
    let read = |f: H5File| {
        let refs = f.root_group().attr("refs").unwrap();
        answers(&refs.read_references().unwrap())
    };
    let work = std::env::temp_dir().join(format!(
        "rust_hdf5_reference_name_search_{kind}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(&path, &work).unwrap();
    let ro = read(H5File::open(&path).unwrap());
    let rw = read(H5File::open_rw(&work).unwrap());
    std::fs::remove_file(&work).ok();
    assert_eq!(rw, ro, "{kind} in a write session");
    ro
}

const F: &str = FAILED;

/// The object whose header does not load is named: the search compares its
/// address before it loads it (H5Gint.c:1067-1072). So is one only this
/// crate cannot read.
#[test]
fn a_header_that_does_not_load_stops_the_search_past_it() {
    assert_eq!(names("header"), ["/a", "/g/x", "/time", "/bad", F, "/g"]);
}

/// A compact group's link messages are decoded together before any of them
/// is visited (H5Gcompact.c:376).
#[test]
fn a_compact_group_whose_links_do_not_read_stops_the_search_at_it() {
    assert_eq!(names("compact"), ["/a", "/g", F, F, F]);
}

/// A dense group is visited in its name index's order, and the search stops
/// at the record that does not read (H5Gdense.c:957).
#[test]
fn a_dense_record_that_does_not_read_stops_the_search_at_it() {
    assert_eq!(
        names("dense"),
        [
            "/a", "/g", "/g/d00", F, "/g/d02", "/g/d03", "/g/d04", "/g/d05", F, F, F, "/g/d09", F,
            F
        ]
    );
}

/// A dense group's name index is walked in order, child before record
/// (H5B2int.c:1669), and the search stops at the first node that does not
/// read.
#[test]
fn a_dense_index_node_that_does_not_read_stops_the_search_at_it() {
    let mut want = vec!["/a", "/g", "/g/d00", F, "/g/d02", "/g/d03", F, "/g/d05"];
    want.extend([F; 10]);
    want.push("/g/d16");
    want.extend([F; 4]);
    assert_eq!(names("node"), want);
}

/// A symbol table is visited entry by entry, and each entry is looked up by
/// its name, which fails for every name whose search meets the entry that
/// does not read (H5Gnode.c:932, H5Gint.c:1053).
#[test]
fn a_symbol_table_entry_that_does_not_read_stops_the_search_at_the_first_lookup_it_fails() {
    let mut want = vec!["/a", "/g", "/g/e00", "/g/e01", "/g/e02", "/g/e03"];
    want.extend([F; 8]);
    want.push("/b");
    assert_eq!(names("stab"), want);
}

#[test]
fn a_reference_no_path_reaches_is_unnamed() {
    assert_eq!(names("unnamed"), ["/a", ""]);
}

/// `nlink_bad`'s link count message does not decode, and the search meets
/// it first in the root's name index for every target but `plain`.
#[test]
fn a_header_a_dense_root_reaches_first_stops_the_search() {
    let f = H5File::open(fixture("kept_dataset_reads")).unwrap();
    let refs = f.dataset("refs").unwrap().read_references().unwrap();
    assert_eq!(answers(&refs), [F, F, "/plain"]);
    let rk = f.dataset("plain").unwrap().attr("rk").unwrap();
    assert_eq!(answers(&rk.read_references().unwrap()), [F]);
}
