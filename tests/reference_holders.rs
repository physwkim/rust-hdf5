//! A reference's holder deleted, overwritten or rewritten before close takes
//! the reference with it, and close writes what replaced it: libhdf5 writes
//! each reference into its holder when it is made (`H5Dwrite`, `H5Awrite`),
//! so nothing of it is left to fail or to land over what came after. A
//! committed datatype a reference names, deleted in the same session, leaves
//! the reference dangling. Each case is built by libhdf5 into
//! `fixtures/reference_holders_<case>.h5` and read as
//! `fixtures/reference_holders.txt` holds, both from
//! `fixtures/gen_reference_holders.py`; 1.14.6 and 2.0 agree.

use std::path::{Path, PathBuf};

use rust_hdf5::format::messages::datatype::DatatypeMessage;
use rust_hdf5::{H5Dataset, H5File, Hyperslab, Reference, RegularHyperslab, Selection};

const PLAN: &str = include_str!("fixtures/reference_holders.txt");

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

fn plan(case: &str) -> Vec<&'static str> {
    let prefix = format!("{case}: ");
    PLAN.lines()
        .filter_map(|line| line.strip_prefix(prefix.as_str()))
        .collect()
}

fn tmp(case: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_reference_holders_{case}_{}.h5",
        std::process::id()
    ))
}

/// Element 0 of a rank-1 extent.
fn element0() -> Selection {
    Selection::Hyperslab {
        rank: 1,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![0],
            stride: vec![1],
            count: vec![1],
            block: vec![1],
        }),
    }
}

fn references(f: &H5File, name: &str, revised: bool) -> H5Dataset {
    let b = f.new_dataset::<u64>().shape([1]);
    let b = if revised {
        b.std_object_references()
    } else {
        b.object_references()
    };
    b.create(name).unwrap()
}

/// What the generator's `make` does for `case`, through the crate.
fn build(case: &str, path: &Path) {
    let f = H5File::create(path).unwrap();
    let a = f.new_dataset::<i64>().shape([4]).create("a").unwrap();
    a.write_raw(&[0i64, 1, 2, 3]).unwrap();
    a.new_attr::<i32>()
        .shape(())
        .create("n")
        .unwrap()
        .write_numeric(&1)
        .unwrap();
    drop(a);
    references(&f, "keep", false)
        .write_object_references(&["/a"])
        .unwrap();

    match case {
        "deleted" => {
            references(&f, "o", false)
                .write_object_references(&["/a"])
                .unwrap();
            f.new_dataset::<u64>()
                .region_references()
                .shape([1])
                .create("rr")
                .unwrap()
                .write_region_references(&[("/a", element0())])
                .unwrap();
            references(&f, "so", true)
                .write_object_references(&["/a"])
                .unwrap();
            f.new_dataset::<u64>()
                .std_region_references()
                .shape([1])
                .create("sr")
                .unwrap()
                .write_std_region_references(&[("/a", element0())])
                .unwrap();
            f.new_dataset::<u64>()
                .attribute_references()
                .shape([1])
                .create("sa")
                .unwrap()
                .write_attribute_references(&[("/a", "n")])
                .unwrap();
            let x = f.new_dataset::<i64>().shape([2]).create("x").unwrap();
            x.write_raw(&[0i64, 1]).unwrap();
            x.new_attr::<u64>()
                .shape([1])
                .create("r")
                .unwrap()
                .write_object_references(&["/a"])
                .unwrap();
            drop(x);
            f.create_group("g")
                .unwrap()
                .set_attr_object_reference("r", "/a")
                .unwrap();
            for name in ["o", "rr", "so", "sr", "sa", "x", "g"] {
                f.delete_link(name).unwrap();
            }
        }
        "overwritten" => {
            f.set_attr_object_reference("r", "/a").unwrap();
            let g = f.create_group("g").unwrap();
            g.set_attr_object_reference("r", "/a").unwrap();
            f.set_attr_numeric("r", &7u64).unwrap();
            g.set_attr_numeric("r", &7u64).unwrap();
        }
        "rewritten" => {
            let o = references(&f, "o", false);
            o.write_object_references(&["/a"]).unwrap();
            o.write_raw_bytes(&[0; 8]).unwrap();
            let so = references(&f, "so", true);
            so.write_object_references(&["/a"]).unwrap();
            so.write_std_region_references(&[("/a", element0())])
                .unwrap();
        }
        "typedeleted" => {
            f.commit_datatype("t", DatatypeMessage::i16_type()).unwrap();
            f.set_attr_object_reference("r", "/t").unwrap();
            references(&f, "o", false)
                .write_object_references(&["/t"])
                .unwrap();
            references(&f, "so", true)
                .write_object_references(&["/t"])
                .unwrap();
            f.delete_link("t").unwrap();
        }
        _ => unreachable!("{case}"),
    }
    f.close().unwrap();
}

/// `describe(path)` of the generator under each installed libhdf5.
fn describe(path: &Path) -> Vec<(&'static str, Vec<String>)> {
    let script = "import sys\n\
         sys.dont_write_bytecode = True\n\
         sys.path.insert(0, 'tests/fixtures')\n\
         from gen_reference_holders import describe\n\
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

/// The crate's reading of the reference lines of `lines`, in their form,
/// with `-` for a reference that leads to no named object (libhdf5's `ERR`
/// and `-`).
fn read(path: &Path, lines: &[&str]) -> Vec<String> {
    let f = H5File::open(path).unwrap();
    let mut holders: Vec<&str> = lines
        .iter()
        .filter(|l| !l.contains(" = "))
        .map(|l| l.split('[').next().unwrap())
        .collect();
    holders.dedup();
    let mut got = Vec::new();
    for holder in holders {
        let refs: Vec<Reference> = match holder.split_once('@') {
            Some(("/", attr)) => f.attr(attr).unwrap().read_references(),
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
            let (kind, target) = match r {
                Reference::Null => ("obj", "NULL"),
                Reference::Object { .. } => ("obj", r.path().unwrap_or("-")),
                Reference::Region { .. } => ("region", r.path().unwrap_or("-")),
                Reference::Attr { .. } => ("attr", r.path().unwrap_or("-")),
            };
            let attr = r
                .attribute_name()
                .map(|a| format!("@{a}"))
                .unwrap_or_default();
            got.push(format!("{holder}[{i}] {kind} {target}{attr}"));
        }
    }
    got
}

/// The reference lines of `lines`, with libhdf5's `ERR` as `-`.
fn references_of(lines: &[&str]) -> Vec<String> {
    lines
        .iter()
        .filter(|l| !l.contains(" = "))
        .map(|l| match l.strip_suffix(" ERR") {
            Some(head) => format!("{head} -"),
            None => l.to_string(),
        })
        .collect()
}

fn check(case: &str) {
    let want = plan(case);
    assert!(!want.is_empty(), "{case}");
    let fixture = format!("tests/fixtures/reference_holders_{case}.h5");
    assert_eq!(
        read(Path::new(&fixture), &want),
        references_of(&want),
        "{case}: the crate reading libhdf5's file"
    );

    let path = tmp(case);
    build(case, &path);
    for (py, got) in describe(&path) {
        assert_eq!(got, want, "{case}: {py}");
    }
    assert_eq!(read(&path, &want), references_of(&want), "{case}");
    std::fs::remove_file(&path).ok();
}

#[test]
fn a_deleted_holder_takes_its_references_with_it() {
    check("deleted");
}

#[test]
fn an_overwritten_reference_attribute_keeps_the_new_value() {
    check("overwritten");
}

#[test]
fn a_rewritten_reference_element_keeps_what_was_written_last() {
    check("rewritten");
}

#[test]
fn a_reference_to_a_committed_datatype_deleted_in_the_session_dangles() {
    check("typedeleted");
}
