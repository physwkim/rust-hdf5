//! A read-write session writes back what loading a header changed in it for
//! every header libhdf5's search for a reference's name loads: each object it
//! reaches before the target, never the target (`H5G_get_name_by_addr`,
//! H5Gname.c:1115, H5Gint.c:1072 at eeba6ab8). Each patched header here has
//! a null its load merges; the `_libhdf5` twin is the file after libhdf5
//! loaded every one of them. libhdf5 1.14.6 and 2.0 rewrite the headers
//! listed. From `fixtures/gen_name_search_loads.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

type Blocks = &'static [(usize, usize)];

const V1: [(&str, Blocks); 5] = [
    ("a", &[(800, 272)]),
    ("g/b", &[(4216, 272)]),
    ("k/kd", &[(5480, 272)]),
    ("c", &[(6160, 272)]),
    ("z", &[(6432, 272)]),
];

const V2: [(&str, Blocks); 5] = [
    ("a", &[(179, 268)]),
    ("g/b", &[(578, 268)]),
    ("k/kd", &[(977, 268)]),
    ("c", &[(1245, 268)]),
    ("z", &[(1513, 268)]),
];

const ALL: &[&str] = &["a", "g/b", "k/kd", "c", "z"];

/// Each dataset of references, the name libhdf5 gives its one reference, and
/// the headers it rewrites once a session has named it: a symbol table
/// visits the root's links by name, the version-2 root as its header stores
/// them, `z` first.
type Sessions = [(&'static str, &'static str, &'static [&'static str]); 4];

const SESSIONS_V1: Sessions = [
    ("r_a", "/a", &[]),
    ("r_b", "/g/b", &["a", "c"]),
    ("r_z", "/z", &["a", "g/b", "k/kd", "c"]),
    ("r_gone", "", ALL),
];

const SESSIONS_V2: Sessions = [
    ("r_a", "/a", &["z"]),
    ("r_b", "/g/b", &["a", "c", "z"]),
    ("r_z", "/z", &[]),
    ("r_gone", "", ALL),
];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

/// The file after a session named the references of `refs`.
fn after(stem: &str, refs: &str, name: &str) -> Vec<u8> {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_name_search_loads_{stem}_{refs}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture(stem), &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    let named = f.dataset(refs).unwrap().read_references().unwrap();
    assert_eq!(named[0].path().unwrap_or(""), name, "{stem} {refs}");
    f.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    bytes
}

#[test]
fn a_session_writes_back_the_headers_the_name_search_loads() {
    for (stem, table, sessions) in [
        ("name_search_loads_v1", V1, SESSIONS_V1),
        ("name_search_loads_v2", V2, SESSIONS_V2),
    ] {
        let before = std::fs::read(fixture(stem)).unwrap();
        let loaded = std::fs::read(fixture(&format!("{stem}_libhdf5"))).unwrap();
        for (refs, name, expected) in sessions {
            let ours = after(stem, refs, name);
            for (object, blocks) in table {
                let want = if expected.contains(&object) {
                    &loaded
                } else {
                    &before
                };
                for &(at, len) in blocks {
                    let block = at..at + len;
                    assert_eq!(
                        ours[block.clone()],
                        want[block],
                        "{stem}, {refs}: {object} @{at} (loaded: {})",
                        expected.contains(&object)
                    );
                }
            }
        }
    }
}
