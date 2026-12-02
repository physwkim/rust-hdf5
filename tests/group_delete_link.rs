//! `H5Group::delete_link`, libhdf5's `H5Ldelete` from a group: a name is
//! taken from the group, or from the root when it starts with `/`, and the
//! link it ends in is removed without being followed, whatever kind it is.
//! The deletes and what they leave are the ones libhdf5 1.14.6 and 2.0 make
//! and leave (`fixtures/gen_group_delete_link.py`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use rust_hdf5::{H5File, Hdf5Error};

const OTHER: &str = "group_delete_link_other";
const PINNED_PYTHON: &str = "/home/stevek/micromamba/envs/tomo/bin/python";

const DELETES: [(&str, &str); 8] = [
    ("soft", "s"),
    ("g", "e"),
    ("g", "h"),
    ("g", "t"),
    ("g", "sub/y"),
    ("g", "/x"),
    ("ext", "ed"),
    ("g", "d"),
];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

/// A copy of `main` and the file its external link names, side by side.
fn work_copy(main: &str) -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_group_delete_link_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    for name in [main, OTHER] {
        std::fs::copy(fixture(name), dir.join(format!("{name}.h5"))).unwrap();
    }
    dir.join(format!("{main}.h5"))
}

fn python() -> Option<String> {
    let candidate = std::env::var("RUST_HDF5_TEST_PYTHON")
        .or_else(|_| std::env::var("RUST_HDF5_ORACLE_PYTHON"))
        .unwrap_or_else(|_| PINNED_PYTHON.to_string());
    if Path::new(&candidate).exists() {
        Some(candidate)
    } else {
        eprintln!("skipping the libhdf5 check: {candidate} not present");
        None
    }
}

/// What libhdf5 leaves after the deletes, as `visit_links` lists it.
const LEFT: &str = "['ext', 'g', 'g/sub', 'soft']";
const LEFT_OTHER: &str = "['eg', 'eg/keep']";

fn libhdf5_reads(main: &Path) {
    let Some(py) = python() else { return };
    let script = format!(
        "import h5py\n\
         def links(path):\n\
         \x20   with h5py.File(path, 'r') as f:\n\
         \x20       out = []\n\
         \x20       f.visit_links(out.append)\n\
         \x20       return str(sorted(out))\n\
         assert links(r'{main}') == \"{LEFT}\", links(r'{main}')\n\
         assert links(r'{other}') == \"{LEFT_OTHER}\", links(r'{other}')\n\
         with h5py.File(r'{other}', 'r') as o:\n\
         \x20   assert o['eg/keep'][()].tolist() == [0]\n",
        main = main.display(),
        other = main.with_file_name(format!("{OTHER}.h5")).display(),
    );
    let status = std::process::Command::new(py)
        .arg("-I")
        .arg("-c")
        .arg(&script)
        .status()
        .unwrap();
    assert!(status.success(), "libhdf5 reads {}", main.display());
}

fn not_found(what: &str, got: rust_hdf5::Result<()>) {
    assert!(
        matches!(got, Err(Hdf5Error::NotFound(_))),
        "{what}: {got:?}"
    );
}

#[test]
fn a_link_is_deleted_from_the_group_a_handle_names() {
    for main in ["group_delete_link", "group_delete_link_latest"] {
        let path = work_copy(main);
        {
            let f = H5File::open_rw(&path).unwrap();
            let root = f.root_group();
            let g = root.group("g").unwrap();
            assert!(matches!(g.delete_link(""), Err(Hdf5Error::InvalidState(_))));
            for name in [".", "nope", "sub/nope"] {
                not_found(&format!("{main} g {name}"), g.delete_link(name));
            }
            for (group, name) in DELETES {
                root.group(group)
                    .unwrap()
                    .delete_link(name)
                    .unwrap_or_else(|e| panic!("{main} {group} {name}: {e}"));
            }
            not_found(&format!("{main} again"), g.delete_link("d"));
            f.close().unwrap();
        }
        let f = H5File::open(&path).unwrap();
        let root = f.root_group();
        assert_eq!(root.link_names().unwrap(), ["ext", "g", "soft"], "{main}");
        assert_eq!(root.group("g").unwrap().link_names().unwrap(), ["sub"]);
        assert!(root
            .group("g/sub")
            .unwrap()
            .link_names()
            .unwrap()
            .is_empty());
        assert_eq!(root.group("ext").unwrap().link_names().unwrap(), ["keep"]);
        drop(f);
        libhdf5_reads(&path);
    }
}

#[test]
fn a_delete_needs_a_name_and_a_write_session() {
    let f = H5File::open(fixture("group_delete_link")).unwrap();
    let g = f.root_group().group("g").unwrap();
    assert!(matches!(
        g.delete_link("d"),
        Err(Hdf5Error::InvalidState(_))
    ));
    assert!(matches!(
        f.delete_link("x"),
        Err(Hdf5Error::InvalidState(_))
    ));
    assert_eq!(g.link_names().unwrap(), ["d", "e", "h", "s", "sub", "t"]);
    let rw = H5File::open_rw(work_copy("group_delete_link")).unwrap();
    assert!(matches!(
        rw.delete_link(""),
        Err(Hdf5Error::InvalidState(_))
    ));
}
