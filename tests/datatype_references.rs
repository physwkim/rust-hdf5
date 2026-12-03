//! An object or attribute reference may lead to a committed datatype:
//! libhdf5 1.14.6 and 2.0 reach the target of `H5Rcreate`,
//! `H5Rcreate_object` and `H5Rcreate_attr` through `H5G_loc_find` whatever
//! the object is (H5R.c:133, H5Rdeprec.c:440, H5VLnative_object.c:370 at
//! eeba6ab8). `fixtures/datatype_references.h5` and the `describe` lines
//! are from `fixtures/gen_datatype_references.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::format::messages::datatype::DatatypeMessage;
use rust_hdf5::{H5File, Reference};

const FIXTURE: &str = "tests/fixtures/datatype_references.h5";

/// `describe` of the fixture, the same under 1.14.6 and 2.0.
const DESCRIBED: [&str; 11] = [
    "/@r1[0] /t datatype",
    "/@rs[0] /t datatype",
    "/@rs[1] /g/u datatype",
    "/d@dr[0] /t datatype",
    "/d@dr[1] /g/u datatype",
    "/g@rg[0] /g/u datatype",
    "arefs[0] /t@a datatype",
    "orefs[0] /t datatype",
    "orefs[1] /g/u datatype",
    "srefs[0] /t datatype",
    "srefs[1] /g/u datatype",
];

/// libhdf5 1.14.6, then 2.0; one that is absent is skipped.
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

/// Whether `py` is here to run its libhdf5 check; stderr says when it is not.
fn present(py: &str) -> bool {
    let here = std::path::Path::new(py).exists();
    if !here {
        eprintln!("skipping {py}: not present");
    }
    here
}

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_datatype_references_{name}_{}.h5",
        std::process::id()
    ))
}

/// `describe(path)` of the generator under each installed libhdf5.
fn describe(path: &Path) -> Vec<(&'static str, Vec<String>)> {
    let script = "import sys\n\
         sys.dont_write_bytecode = True\n\
         sys.path.insert(0, 'tests/fixtures')\n\
         from gen_datatype_references import describe\n\
         print('\\n'.join(describe(sys.argv[1])))\n";
    PYTHONS
        .iter()
        .filter(|py| present(py))
        .map(|&py| {
            let out = std::process::Command::new("timeout")
                .args(["15", py, "-I", "-c", script])
                .arg(path)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{py}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let lines = String::from_utf8(out.stdout).unwrap();
            (py, lines.lines().map(str::to_string).collect())
        })
        .collect()
}

/// The crate's reading of `holders`, in `describe`'s form; a holder is
/// `<object>@<attribute>` or a dataset of the root.
fn read(path: &Path, holders: &[&str]) -> Vec<String> {
    let f = H5File::open(path).unwrap();
    let mut lines = Vec::new();
    for holder in holders {
        let refs: Vec<Reference> = match holder.split_once('@') {
            Some(("/", attr)) => f.attr(attr).unwrap().read_references(),
            Some(("/g", attr)) => f
                .root_group()
                .group("g")
                .unwrap()
                .attr(attr)
                .unwrap()
                .read_references(),
            Some((obj, attr)) => f
                .dataset(obj)
                .unwrap()
                .attr(attr)
                .unwrap()
                .read_references(),
            None => f.dataset(holder).unwrap().read_references(),
        }
        .unwrap();
        for (i, r) in refs.iter().enumerate() {
            let target = r.path().unwrap_or("?");
            let kind = match f.named_datatype(target) {
                Ok(_) => "datatype",
                Err(_) => "other",
            };
            let attr = r
                .attribute_name()
                .map(|a| format!("@{a}"))
                .unwrap_or_default();
            lines.push(format!("{holder}[{i}] {target}{attr} {kind}"));
        }
    }
    lines
}

/// The holders of `lines`, in order.
fn holders<'a>(lines: &[&'a str]) -> Vec<&'a str> {
    let mut holders: Vec<&str> = lines.iter().map(|l| l.split('[').next().unwrap()).collect();
    holders.dedup();
    holders
}

#[test]
fn references_libhdf5_made_to_committed_datatypes_lead_to_them() {
    assert_eq!(read(Path::new(FIXTURE), &holders(&DESCRIBED)), DESCRIBED);
}

#[test]
fn references_the_crate_makes_to_committed_datatypes_lead_to_them() {
    let path = tmp("new");
    let f = H5File::create(&path).unwrap();
    f.commit_datatype("t", DatatypeMessage::i16_type()).unwrap();
    let g = f.create_group("g").unwrap();
    g.commit_datatype("u", DatatypeMessage::u8_type()).unwrap();
    let d = f.new_dataset::<i64>().shape([2]).create("d").unwrap();
    d.write_raw(&[0i64, 1]).unwrap();
    f.set_attr_object_reference("r1", "/t").unwrap();
    f.set_attr_object_references("rs", &["/t", "/g/u"]).unwrap();
    g.set_attr_object_references("rg", &["u"]).unwrap();
    d.new_attr::<u64>()
        .shape([2])
        .create("dr")
        .unwrap()
        .write_object_references(&["/t", "/g/u"])
        .unwrap();
    for (name, revised) in [("orefs", false), ("srefs", true)] {
        let b = f.new_dataset::<u64>().shape([2]);
        let b = if revised {
            b.std_object_references()
        } else {
            b.object_references()
        };
        b.create(name)
            .unwrap()
            .write_object_references(&["/t", "/g/u"])
            .unwrap();
    }
    drop((g, d));
    f.close().unwrap();

    // No call here makes an attribute on a committed datatype, so nothing
    // for an attribute reference to name.
    let want: Vec<&str> = DESCRIBED
        .into_iter()
        .filter(|l| !l.starts_with("arefs"))
        .collect();
    for (py, got) in describe(&path) {
        assert_eq!(got, want, "{py}");
    }
    assert_eq!(read(&path, &holders(&want)), want);
    std::fs::remove_file(&path).ok();
}

#[test]
fn references_the_crate_adds_to_committed_datatypes_libhdf5_made_lead_to_them() {
    let path = tmp("reopened");
    std::fs::copy(FIXTURE, &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    f.set_attr_object_reference("x1", "/t").unwrap();
    f.root_group()
        .group("g")
        .unwrap()
        .set_attr_object_references("xg", &["u"])
        .unwrap();
    f.dataset_writer("d")
        .unwrap()
        .new_attr::<u64>()
        .shape([1])
        .create("xd")
        .unwrap()
        .write_object_references(&["/g/u"])
        .unwrap();
    f.new_dataset::<u64>()
        .attribute_references()
        .shape([1])
        .create("xarefs")
        .unwrap()
        .write_attribute_references(&[("/t", "a")])
        .unwrap();
    f.new_dataset::<u64>()
        .object_references()
        .shape([2])
        .create("xorefs")
        .unwrap()
        .write_object_references(&["/g/u", "/t"])
        .unwrap();
    f.close().unwrap();

    let want = [
        "/@r1[0] /t datatype",
        "/@rs[0] /t datatype",
        "/@rs[1] /g/u datatype",
        "/@x1[0] /t datatype",
        "/d@dr[0] /t datatype",
        "/d@dr[1] /g/u datatype",
        "/d@xd[0] /g/u datatype",
        "/g@rg[0] /g/u datatype",
        "/g@xg[0] /g/u datatype",
        "arefs[0] /t@a datatype",
        "orefs[0] /t datatype",
        "orefs[1] /g/u datatype",
        "srefs[0] /t datatype",
        "srefs[1] /g/u datatype",
        "xarefs[0] /t@a datatype",
        "xorefs[0] /g/u datatype",
        "xorefs[1] /t datatype",
    ];
    for (py, got) in describe(&path) {
        assert_eq!(got, want, "{py}");
    }
    assert_eq!(read(&path, &holders(&want)), want);
    std::fs::remove_file(&path).ok();
}
