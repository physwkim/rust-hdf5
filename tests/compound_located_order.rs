//! libhdf5 stores and reports each compound holding a variable-length or
//! reference type with its members sorted by offset, as `H5T_set_loc`
//! leaves it (H5T.c:6948-6949 at eeba6ab8): at create (H5Dint.c:584,
//! H5Aint.c:350, H5Tcommit.c:453) and again at open (H5Dint.c:1748,
//! H5Oattribute.c:501, H5Tcommit.c:1048). A plain compound keeps its
//! insertion order. The crate makes the objects of
//! `fixtures/gen_compound_located_order.py` again and stores the same
//! datatype messages; it reads both that fixture and its copy holding the
//! types unsorted in the order libhdf5 1.14.6 and 2.0 report, and, opening
//! that copy to change it, leaves each stored type as stored, as libhdf5,
//! which never encodes a stored type again, leaves it.

use rust_hdf5::format::messages::datatype::{CompoundMember, DatatypeMessage, ReferenceKind};
use rust_hdf5::{H5File, LibverBound};

const FIXTURE: &str = "tests/fixtures/compound_located_order.h5";
const UNSORTED: &str = "tests/fixtures/compound_located_order_unsorted.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const DATASETS: [&str; 5] = ["vl", "ref", "nested_vl", "plain", "ds_ct"];

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn compound(size: u32, members: Vec<(&str, u32, DatatypeMessage)>) -> DatatypeMessage {
    DatatypeMessage::compound(
        size,
        members
            .into_iter()
            .map(|(name, offset, datatype)| CompoundMember {
                name: name.into(),
                offset,
                datatype,
            })
            .collect(),
    )
}

fn vl() -> DatatypeMessage {
    use DatatypeMessage as D;
    compound(
        28,
        vec![
            ("v", 8, D::vlen_bytes()),
            ("a", 0, D::i32_type()),
            ("b", 24, D::i32_type()),
            ("c", 4, D::i32_type()),
        ],
    )
}

fn types() -> Vec<(&'static str, DatatypeMessage)> {
    use DatatypeMessage as D;
    let reference = D::Reference {
        size: 8,
        kind: ReferenceKind::Object1,
    };
    let inner = compound(
        28,
        vec![
            ("v", 8, D::vlen_bytes()),
            ("a", 0, D::i32_type()),
            ("b", 24, D::i32_type()),
        ],
    );
    vec![
        ("vl", vl()),
        (
            "plain",
            compound(
                12,
                vec![
                    ("b", 8, D::i32_type()),
                    ("a", 0, D::i32_type()),
                    ("c", 4, D::i16_type()),
                ],
            ),
        ),
        (
            "ref",
            compound(
                16,
                vec![
                    ("r", 8, reference),
                    ("a", 0, D::i32_type()),
                    ("c", 4, D::i16_type()),
                ],
            ),
        ),
        (
            "nested_vl",
            compound(32, vec![("n", 4, inner), ("z", 0, D::i32_type())]),
        ),
    ]
}

fn python(py: &str, script: &str, args: &[&str]) -> String {
    let out = std::process::Command::new(py)
        .args(["-I", "-c", script])
        .args(args)
        .output()
        .expect("failed to spawn python");
    assert!(
        out.status.success(),
        "{py} {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

/// Each named object's stored datatype message, as hex.
const STORED: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
from layout_messages import messages
buf = open(sys.argv[1], "rb").read()
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        print(name, dict(messages(buf, h5py.h5o.get_info(f.id, name.encode()).addr))[0x03].hex())
"#;

/// The member names libhdf5 reports: each dataset's, the committed type's
/// and the root attribute's, where the file has them.
const REPORTED: &str = r#"
import sys, h5py
with h5py.File(sys.argv[1], "r") as f:
    for name in sys.argv[2:]:
        print(name, ",".join(f[name].dtype.names))
    print("ct_vl", ",".join(f["ct_vl"].dtype.names))
    if "vl" in f.attrs:
        print("attr", ",".join(f.attrs["vl"].dtype.names))
"#;

fn names(dt: DatatypeMessage) -> String {
    let DatatypeMessage::Compound { members, .. } = dt else {
        panic!("{dt} is no compound")
    };
    members
        .iter()
        .map(|m| m.name.as_str())
        .collect::<Vec<_>>()
        .join(",")
}

/// What the crate reports of `path`, in the form of [`REPORTED`].
fn crate_reports(path: &str, attr: bool) -> String {
    let file = H5File::open(path).unwrap();
    let mut out = String::new();
    for name in DATASETS {
        let dt = file.dataset(name).unwrap().datatype().unwrap();
        out += &format!("{name} {}\n", names(dt));
    }
    let dt = file.named_datatype("ct_vl").unwrap().datatype().unwrap();
    out += &format!("ct_vl {}\n", names(dt));
    if attr {
        let dt = file.attr("vl").unwrap().datatype().unwrap();
        out += &format!("attr {}\n", names(dt));
    }
    out
}

#[test]
fn the_crate_stores_a_compound_as_libhdf5_locates_it() {
    let ours = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_compound_located_order_{}.h5",
        std::process::id()
    )));
    let file = H5File::options()
        .libver(LibverBound::Earliest)
        .create(&ours.0)
        .unwrap();
    for (name, dt) in types() {
        let d = file
            .new_dataset::<u8>()
            .datatype(dt)
            .shape([2])
            .create(name)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        if name == "vl" {
            let DatatypeMessage::Compound { members, .. } = d.datatype().unwrap() else {
                unreachable!()
            };
            let order: Vec<&str> = members.iter().map(|m| m.name.as_str()).collect();
            assert_eq!(order, ["a", "c", "v", "b"], "held while open");
        }
    }
    file.commit_datatype("ct_vl", vl()).unwrap();
    file.new_dataset::<u8>()
        .committed_type("ct_vl")
        .shape([2])
        .create("ds_ct")
        .unwrap();
    file.close().unwrap();

    let ours = ours.0.to_str().unwrap();
    let stored = ["vl", "ref", "nested_vl", "plain", "ct_vl"];
    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let describe = |path: &str| {
            let mut args = vec![path];
            args.extend(stored);
            python(py, STORED, &args)
        };
        assert_eq!(describe(ours), describe(FIXTURE), "{py}");
        let report = |path: &str| {
            let mut args = vec![path];
            args.extend(DATASETS);
            python(py, REPORTED, &args)
        };
        assert_eq!(report(ours), crate_reports(ours, false), "{py}");
    }
}

#[test]
fn the_crate_reads_a_compound_in_the_order_libhdf5_reports() {
    for path in [FIXTURE, UNSORTED] {
        let ours = crate_reports(path, true);
        let mut seen = 0;
        for py in PYTHONS {
            if !std::path::Path::new(py).exists() {
                eprintln!("skipping {py}: not present");
                continue;
            }
            let mut args = vec![path];
            args.extend(DATASETS);
            assert_eq!(python(py, REPORTED, &args), ours, "{py} on {path}");
            seen += 1;
        }
        if seen == 0 {
            assert!(ours.contains("vl a,c,v,b"), "{path}: {ours}");
        }
    }
}

/// The changes [`a_reopened_compound_keeps_the_order_it_stores`] makes: an
/// attribute on "vl", whose type is stored inline, on the root, beside the
/// attribute "vl", and on "ds_ct", whose type is "ct_vl"; and a dataset of
/// "ct_vl".
const CHANGE: &str = r#"
import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r+") as f:
    for at in [f["vl"], f, f["ds_ct"]]:
        at.attrs["x"] = np.array([1], "<i8")
    f.create_dataset("new_ct", shape=(2,), dtype=f["ct_vl"])
"#;

/// The datatype and attribute messages of each changed object, as hex.
const CHANGED: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
from layout_messages import messages
buf = open(sys.argv[1], "rb").read()
with h5py.File(sys.argv[1], "r") as f:
    for name in ["vl", "ds_ct", "ct_vl", "new_ct", "."]:
        for kind, body in messages(buf, h5py.h5o.get_info(f.id, name.encode()).addr):
            if kind in (0x03, 0x0C):
                print(name, kind, body.hex())
"#;

#[test]
fn a_reopened_compound_keeps_the_order_it_stores() {
    let copy = |who: &str| {
        let path = Scratch(std::env::temp_dir().join(format!(
            "rust_hdf5_compound_located_order_{who}_{}.h5",
            std::process::id()
        )));
        std::fs::copy(UNSORTED, &path.0).unwrap();
        path
    };
    let ours = copy("ours");
    let file = H5File::open_rw(&ours.0).unwrap();
    for name in ["vl", "ds_ct"] {
        file.dataset(name)
            .unwrap()
            .new_attr::<i64>()
            .shape([1u64])
            .create("x")
            .unwrap()
            .write_array(&[1i64])
            .unwrap();
    }
    file.root_group()
        .set_attr_array_numeric("x", &[1i64])
        .unwrap();
    file.new_dataset::<u8>()
        .committed_type("ct_vl")
        .shape([2])
        .create("new_ct")
        .unwrap();
    file.close().unwrap();
    assert_eq!(
        crate_reports(ours.0.to_str().unwrap(), true),
        crate_reports(UNSORTED, true)
    );

    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let theirs = copy("theirs");
        let theirs = theirs.0.to_str().unwrap();
        python(py, CHANGE, &[theirs]);
        let changed = |path: &str| python(py, CHANGED, &[path]);
        let stored = python(py, STORED, &[UNSORTED, "vl", "ct_vl"]);
        for line in stored.lines() {
            let (name, hex) = line.split_once(' ').unwrap();
            assert!(
                changed(theirs).contains(&format!("{name} 3 {hex}")),
                "{py}: {line}"
            );
        }
        assert_eq!(changed(ours.0.to_str().unwrap()), changed(theirs), "{py}");
    }
}
