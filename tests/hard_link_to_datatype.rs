//! A hard link to a committed datatype is made, and counted on the type, as
//! libhdf5 1.14.6 and 2.0 make one: `H5L__create_hard` finds its target with
//! `H5G_loc_find` whatever the object is (H5Lint.c:819 at eeba6ab8), and
//! `H5G_obj_insert` adds the link to its count (H5Gobj.c:583-592). Fixtures
//! and the expected reads from `fixtures/gen_hard_link_to_datatype.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::format::messages::datatype::DatatypeMessage;
use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::H5File;

const STEMS: [&str; 3] = [
    "hard_link_to_datatype_v1",
    "hard_link_to_datatype_v2",
    "hard_link_to_datatype_sohm",
];

/// What libhdf5 reads after each session, as the generator printed it.
const LINKED: &str = "[('t', 3, 'int32'), ('lnk', 3, 'int32'), ('g/t2', 2, 'float64'), \
                      ('g/l2', 2, 'float64'), ('c', 2, 'uint16'), ('c2', 2, 'uint16')]\n\
                      [True, True, True] [0, 1, 2, 3] int32\n";
const DELETED: &str = "[('lnk', 2, 'int32'), ('g/t2', 1, 'float64')]\n[] [0, 1, 2, 3] int32\n";
const SWMR: &str = "[('t', 3, 'int32'), ('lnk', 3, 'int32'), ('g/t2', 1, 'float64')]\n\
                    [True] [0, 1, 2, 3] int32\n";

const STATE: &str = r#"
import h5py, sys
with h5py.File(sys.argv[1], "r") as f:
    names = [n for n in ["t", "lnk", "g/t2", "g/l2", "c", "c2"] if n in f]
    print([(n, h5py.h5o.get_info(f.id, n.encode()).rc, str(f[n].dtype)) for n in names])
    print([f[a] == f[b] for a, b in [("lnk", "t"), ("g/l2", "g/t2"), ("c2", "c")]
           if a in f and b in f], f["d"][:].tolist(), f["d"].dtype)
"#;

/// libhdf5 1.14.6, then 2.0; one that is absent is skipped.
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

fn copy(stem: &str, tag: &str) -> PathBuf {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{stem}.h5"));
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_hard_link_to_datatype_{stem}_{tag}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture, &path).unwrap();
    path
}

fn assert_libhdf5_reads(path: &Path, expected: &str) {
    for py in PYTHONS {
        if !Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new("timeout")
            .args(["15", py, "-I", "-c", STATE])
            .arg(path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8(out.stdout).unwrap(),
            expected,
            "{py} {path:?}"
        );
    }
}

#[test]
fn a_hard_link_to_a_committed_datatype_is_a_second_name_for_it() {
    for stem in STEMS {
        let path = copy(stem, "linked");
        let f = H5File::open_rw(&path).unwrap();
        f.root_group().link("lnk", "/t").unwrap();
        f.root_group().group("g").unwrap().link("l2", "t2").unwrap();
        f.commit_datatype("c", DatatypeMessage::u16_type()).unwrap();
        f.root_group().link("c2", "/c").unwrap();
        f.close().unwrap();

        let f = H5File::open(&path).unwrap();
        for (name, datatype) in [
            ("lnk", DatatypeMessage::i32_type()),
            ("g/l2", DatatypeMessage::f64_type()),
            ("c2", DatatypeMessage::u16_type()),
        ] {
            assert_eq!(
                f.named_datatype(name).unwrap().datatype().unwrap(),
                datatype,
                "{stem} {name}"
            );
        }
        drop(f);
        assert_libhdf5_reads(&path, LINKED);
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn a_committed_datatype_outlives_the_name_it_was_committed_under() {
    for stem in STEMS {
        let path = copy(stem, "deleted");
        let f = H5File::open_rw(&path).unwrap();
        f.root_group().link("lnk", "/t").unwrap();
        f.delete_link("t").unwrap();
        f.close().unwrap();
        assert_libhdf5_reads(&path, DELETED);
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn the_swmr_writer_links_a_committed_datatype() {
    let path = copy("hard_link_to_datatype_v2", "swmr");
    let mut w = SwmrFileWriter::open_append(&path).unwrap();
    w.create_hard_link("/", "lnk", "/t").unwrap();
    w.start_swmr().unwrap();
    w.close().unwrap();
    assert_libhdf5_reads(&path, SWMR);
    std::fs::remove_file(&path).unwrap();
}
