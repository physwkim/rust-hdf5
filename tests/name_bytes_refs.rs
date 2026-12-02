//! libhdf5 names a reference's target by the first path its search reaches
//! it by (`H5G_get_name_by_addr`, H5Gname.c:1115 at eeba6ab8), in each
//! group's native order, and a link whose name is not UTF-8 is a step of
//! that search like any other. Where the first path holds such a name this
//! crate answers that the search failed, saying why; every other answer is
//! libhdf5 1.14.6's and 2.0's. From `fixtures/gen_name_bytes_refs.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::{H5File, TargetPath};

const F: &str = "not UTF-8";

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

fn names(file: &H5File) -> Vec<String> {
    file.root_group()
        .attr("refs")
        .unwrap()
        .read_references()
        .unwrap()
        .iter()
        .map(|r| match r.target_path().unwrap() {
            TargetPath::Named(path) => path.clone(),
            TargetPath::SearchFailed(why) if why.contains("not UTF-8") => F.to_string(),
            other => panic!("{other:?}"),
        })
        .collect()
}

fn work_copy(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_name_bytes_refs_{}_{name}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture(name), &path).unwrap();
    path
}

/// `want` holds the names in the file whose root holds the links; the same
/// links inside a group `h` give the same names below `/h`, read and in a
/// write session.
fn check(name: &str, want: [&str; 7]) {
    assert_eq!(names(&H5File::open(fixture(name)).unwrap()), want, "{name}");
    let inside = name.replacen("name_bytes_refs", "name_bytes_refs_in", 1);
    let want: Vec<String> = want
        .iter()
        .map(|w| match *w {
            F => F.to_string(),
            w => format!("/h{w}"),
        })
        .collect();
    assert_eq!(
        names(&H5File::open(fixture(&inside)).unwrap()),
        want,
        "{inside}"
    );
    let rw = H5File::open_rw(work_copy(&inside)).unwrap();
    assert_eq!(names(&rw), want, "{inside} rw");
}

/// A symbol table is searched in name order, so `zz` is first reached as
/// `b\xff`.
#[test]
fn a_symbol_table_names_by_the_first_path_in_name_order() {
    check("name_bytes_refs", ["/a", F, F, F, F, "/g/x", "/g"]);
}

/// A compact group is searched in the order of its link messages, so `zz`
/// is reached by its own name before `b\xff`.
#[test]
fn a_compact_group_names_by_the_first_path_in_message_order() {
    check(
        "name_bytes_refs_latest",
        ["/a", "/zz", F, F, F, "/g/x", "/g"],
    );
}

/// A dense group is searched in its name index's order, which reaches `a`
/// as `y\xe9` first.
#[test]
fn a_dense_group_names_by_the_first_path_in_index_order() {
    check("name_bytes_refs_dense", [F, "/zz", F, F, F, "/g/x", "/g"]);
}
