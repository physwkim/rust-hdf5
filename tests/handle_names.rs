//! A handle opens by any path to its object and is named by that path, as
//! `H5Iget_name` names it, not by where the path leads; every name here is
//! the one libhdf5 1.14.6 and 2.0 give. From `fixtures/gen_handle_names.py`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use rust_hdf5::H5File;

const FIXTURES: [&str; 2] = ["handle_names", "handle_names_other"];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

/// A copy of the fixtures, the file its external link names beside it.
fn work_copy() -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_handle_names_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    for name in FIXTURES {
        std::fs::copy(fixture(name), dir.join(format!("{name}.h5"))).unwrap();
    }
    dir.join("handle_names.h5")
}

/// Each way of opening a handle, with the name libhdf5 gives it.
fn names(f: &H5File) -> Vec<(String, String)> {
    let root = f.root_group();
    let mut out = Vec::new();
    for path in [
        "g", "alias", "soft", "rel", "alias/s", "soft/s", "ext", "ext/ec",
    ] {
        out.push((
            path.to_string(),
            root.group(path).unwrap().name().to_string(),
        ));
    }
    for (group, child) in [("alias", "s"), ("soft", "s"), ("ext", "ec")] {
        let name = root.group(group).unwrap().group(child).unwrap();
        out.push((format!("{group} {child}"), name.name().to_string()));
    }
    for group in ["g", "alias", "soft"] {
        let t = root.group(group).unwrap().named_datatype("t").unwrap();
        out.push((format!("{group} t"), t.name().to_string()));
    }
    for path in ["g/t", "/g/t"] {
        let t = f.named_datatype(path).unwrap();
        out.push((path.to_string(), t.name().to_string()));
    }
    out
}

const EXPECTED: [(&str, &str); 16] = [
    ("g", "/g"),
    ("alias", "/alias"),
    ("soft", "/soft"),
    ("rel", "/rel"),
    ("alias/s", "/alias/s"),
    ("soft/s", "/soft/s"),
    ("ext", "/eg"),
    ("ext/ec", "/eg/ec"),
    ("alias s", "/alias/s"),
    ("soft s", "/soft/s"),
    ("ext ec", "/eg/ec"),
    ("g t", "/g/t"),
    ("alias t", "/alias/t"),
    ("soft t", "/soft/t"),
    ("g/t", "/g/t"),
    ("/g/t", "/g/t"),
];

fn expected() -> Vec<(String, String)> {
    EXPECTED
        .iter()
        .map(|&(p, n)| (p.to_string(), n.to_string()))
        .collect()
}

#[test]
fn a_handle_is_named_by_the_path_it_was_opened_by() {
    assert_eq!(
        names(&H5File::open(fixture("handle_names")).unwrap()),
        expected()
    );
    assert_eq!(names(&H5File::open_rw(work_copy()).unwrap()), expected());
}

/// A group made through a link is named by that path, as `H5L__link_cb`
/// names it; through an external link, by its path in the other file.
#[test]
fn a_created_group_is_named_by_the_path_it_was_made_by() {
    let f = H5File::open_rw(work_copy()).unwrap();
    let root = f.root_group();
    let made = [
        root.group("alias").unwrap().create_group("n1").unwrap(),
        root.create_group("alias/n2").unwrap(),
        root.group("soft").unwrap().create_group("n3").unwrap(),
        root.create_group("soft/n4").unwrap(),
        root.create_group("ext/n5").unwrap(),
        root.group("ext").unwrap().create_group("n6").unwrap(),
    ];
    let names: Vec<&str> = made.iter().map(|g| g.name()).collect();
    assert_eq!(
        names,
        [
            "/alias/n1",
            "/alias/n2",
            "/soft/n3",
            "/soft/n4",
            "/eg/n5",
            "/eg/n6"
        ]
    );
}

/// Each open is the first of its session: a write session's view holds no
/// committed type until one is opened.
#[test]
fn a_committed_type_opens_by_any_path_to_it() {
    let want = H5File::open(fixture("handle_names"))
        .unwrap()
        .named_datatype("g/t")
        .unwrap()
        .datatype()
        .unwrap()
        .to_string();
    for (path, name) in [
        ("alias/t", "/alias/t"),
        ("soft/t", "/soft/t"),
        ("/alias/t", "/alias/t"),
    ] {
        for f in [
            H5File::open(fixture("handle_names")).unwrap(),
            H5File::open_rw(work_copy()).unwrap(),
        ] {
            let t = f.named_datatype(path).unwrap();
            assert_eq!(t.name(), name);
            assert_eq!(t.datatype().unwrap().to_string(), want);
        }
    }
}
