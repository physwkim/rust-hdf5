//! A read-write session writes back what loading a header changed in it for
//! every header the libhdf5 equivalent of its calls loads: an object a
//! listing by kind classifies (H5Oint.c:1608 at eeba6ab8), the committed
//! datatype of a dataset it opens or of an attribute it decodes, reading it
//! or looking a name up to write it (H5Oshared.c:170, H5Aint.c:302), the
//! source a virtual dataset read opens (H5Dvirtual.c:1439); not one a listing
//! of link names passes. Each patched header here has a null its load merges;
//! the `_libhdf5` twin is the file after libhdf5 loaded every one of them.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

type Blocks = &'static [(usize, usize)];

const V1: [(&str, Blocks); 5] = [
    ("a", &[(800, 272)]),
    ("src", &[(1400, 272)]),
    ("plain", &[(1672, 272)]),
    ("g/b", &[(4760, 272)]),
    ("t", &[(1984, 40), (10272, 128)]),
];

const V2: [(&str, Blocks); 5] = [
    ("a", &[(179, 268)]),
    ("src", &[(447, 268)]),
    ("plain", &[(715, 268)]),
    ("g/b", &[(1114, 268)]),
    ("t", &[(1382, 49), (1699, 33), (4470, 142)]),
];

const ALL: &[&str] = &["a", "src", "plain", "g/b", "t"];

type Session = fn(&H5File);

const SESSIONS: [(&str, Session, &[&str]); 19] = [
    (
        "link names",
        |f| {
            f.root_group().link_names().unwrap();
            f.root_group().group("g").unwrap().link_names().unwrap();
        },
        &[],
    ),
    (
        "dataset names",
        |f| {
            f.dataset_names().unwrap();
        },
        ALL,
    ),
    (
        "named datatype names",
        |f| {
            f.named_datatype_names().unwrap();
        },
        ALL,
    ),
    (
        "group g dataset names",
        |f| {
            f.root_group().group("g").unwrap().dataset_names().unwrap();
        },
        &["g/b"],
    ),
    (
        "root group names",
        |f| {
            f.root_group().group_names().unwrap();
        },
        &["a", "src", "plain", "t"],
    ),
    (
        "open d_t",
        |f| {
            f.dataset("d_t").unwrap();
        },
        &["t"],
    ),
    (
        "open d_a",
        |f| {
            f.dataset("d_a").unwrap();
        },
        &[],
    ),
    (
        "d_a attr x",
        |f| {
            f.dataset("d_a").unwrap().attr("x").unwrap();
        },
        &["t"],
    ),
    (
        "d_a attr w",
        |f| {
            f.dataset("d_a").unwrap().attr("w").unwrap();
        },
        &[],
    ),
    (
        "d_a attr names",
        |f| {
            f.dataset("d_a").unwrap().attr_names().unwrap();
        },
        &["t"],
    ),
    (
        "root attr r",
        |f| {
            f.attr("r").unwrap();
        },
        &["t"],
    ),
    (
        "root attr names",
        |f| {
            f.attr_names().unwrap();
        },
        &["t"],
    ),
    (
        "group g attr y",
        |f| {
            f.root_group().group("g").unwrap().attr("y").unwrap();
        },
        &["t"],
    ),
    (
        "d_a create z",
        |f| {
            let d = f.dataset("d_a").unwrap();
            d.new_attr::<i32>()
                .create("z")
                .unwrap()
                .write_numeric(&3)
                .unwrap();
        },
        &["t"],
    ),
    (
        "root create z",
        |f| {
            f.set_attr_numeric("z", &3i32).unwrap();
        },
        &["t"],
    ),
    (
        "group g create z",
        |f| {
            let g = f.root_group().group("g").unwrap();
            g.set_attr_numeric("z", &3i32).unwrap();
        },
        &["t"],
    ),
    (
        "d_a write w",
        |f| {
            let d = f.dataset("d_a").unwrap();
            d.new_attr::<i32>()
                .create("w")
                .unwrap()
                .write_numeric(&9)
                .unwrap();
        },
        &[],
    ),
    (
        "open v",
        |f| {
            f.dataset("v").unwrap();
        },
        &[],
    ),
    (
        "read v",
        |f| {
            let v = f.dataset("v").unwrap().read_raw::<i32>().unwrap();
            assert_eq!(v, [0, 1, 2, 3]);
        },
        &["src"],
    ),
];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

fn after(stem: &str, n: usize, session: Session) -> Vec<u8> {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_header_load_write_back_{stem}_{n}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture(stem), &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    session(&f);
    f.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    bytes
}

#[test]
fn a_session_writes_back_the_headers_libhdf5_would_load() {
    for (stem, table) in [
        ("header_load_write_back_v1", V1),
        ("header_load_write_back_v2", V2),
    ] {
        let before = std::fs::read(fixture(stem)).unwrap();
        let loaded = std::fs::read(fixture(&format!("{stem}_libhdf5"))).unwrap();
        for (n, (what, session, expected)) in SESSIONS.iter().enumerate() {
            let ours = after(stem, n, *session);
            for (name, blocks) in table {
                let want = if expected.contains(&name) {
                    &loaded
                } else {
                    &before
                };
                for &(at, len) in blocks {
                    let block = at..at + len;
                    assert_eq!(
                        ours[block.clone()],
                        want[block],
                        "{stem}, {what}: {name} @{at} (loaded: {})",
                        expected.contains(&name)
                    );
                }
            }
        }
    }
}
