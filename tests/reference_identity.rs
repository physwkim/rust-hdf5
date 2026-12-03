//! A reference names the object its name led to when it was written:
//! `H5Rcreate`, `H5Rcreate_object`, `H5Rcreate_region` and `H5Rcreate_attr`
//! turn the name into a token there (H5R.c:132-147, H5Rdeprec.c:439-450,
//! H5VLnative_object.c:370 at eeba6ab8). A later rename of the holder, a
//! relink and delete of the target, a delete outright or a new object under
//! the old name leaves the token where it was, and close writes it. Each
//! case is built by libhdf5 into `fixtures/reference_identity_<case>.h5`
//! and read as `fixtures/reference_identity.txt` holds, both from
//! `fixtures/gen_reference_identity.py`; 1.14.6 and 2.0 agree. The lists
//! `H5DSattach_scale` keeps are references too, and keep their objects.

use std::path::{Path, PathBuf};

use rust_hdf5::{H5Dataset, H5File, Hyperslab, Reference, RegularHyperslab, Selection};

const PLAN: &str = include_str!("fixtures/reference_identity.txt");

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

/// libhdf5's reading of `case`, as `describe` prints it.
fn plan(case: &str) -> Vec<&'static str> {
    let prefix = format!("{case}: ");
    PLAN.lines()
        .filter_map(|line| line.strip_prefix(prefix.as_str()))
        .collect()
}

fn tmp(case: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_reference_identity_{case}_{}.h5",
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

fn attr_n(holder: &H5Dataset) {
    holder
        .new_attr::<i32>()
        .shape(())
        .create("n")
        .unwrap()
        .write_numeric(&1)
        .unwrap();
}

/// What the generator's `make` does, through the crate.
fn build(case: &str, path: &Path) {
    let f = H5File::create(path).unwrap();
    let a = f.new_dataset::<i64>().shape([4]).create("a").unwrap();
    a.write_raw(&[0i64, 1, 2, 3]).unwrap();
    attr_n(&a);
    let g = f.create_group("g").unwrap();
    let target = if case == "renamed" { "." } else { "/a" };

    let o = g
        .new_dataset::<u64>()
        .object_references()
        .shape([1])
        .create("o")
        .unwrap();
    attr_n(&o);
    o.write_object_references(&[target]).unwrap();
    let rr = g
        .new_dataset::<u64>()
        .region_references()
        .shape([1])
        .create("rr")
        .unwrap();
    attr_n(&rr);
    rr.write_region_references(&[(target, element0())]).unwrap();
    let so = g
        .new_dataset::<u64>()
        .std_object_references()
        .shape([1])
        .create("so")
        .unwrap();
    attr_n(&so);
    so.write_object_references(&[target]).unwrap();
    let sr = g
        .new_dataset::<u64>()
        .std_region_references()
        .shape([1])
        .create("sr")
        .unwrap();
    attr_n(&sr);
    sr.write_std_region_references(&[(target, element0())])
        .unwrap();
    let sa = g
        .new_dataset::<u64>()
        .attribute_references()
        .shape([1])
        .create("sa")
        .unwrap();
    attr_n(&sa);
    sa.write_attribute_references(&[(target, "n")]).unwrap();
    let x = g.new_dataset::<i64>().shape([2]).create("x").unwrap();
    x.write_raw(&[0i64, 1]).unwrap();
    attr_n(&x);
    x.new_attr::<u64>()
        .shape([1])
        .create("r")
        .unwrap()
        .write_object_references(&[target])
        .unwrap();
    if case != "renamed" {
        f.set_attr_object_reference("r", "/a").unwrap();
    }
    drop((a, o, rr, so, sr, sa, x, g));

    let root = f.root_group();
    if case == "renamed" {
        root.link("h", "/g").unwrap();
        f.delete_link("g").unwrap();
    }
    if case == "relinked" || case == "recreated" {
        root.link("b", "/a").unwrap();
    }
    if case != "renamed" {
        f.delete_link("a").unwrap();
    }
    if case == "recreated" {
        let a = f.new_dataset::<i64>().shape([1]).create("a").unwrap();
        a.write_raw(&[7i64]).unwrap();
    }
    f.close().unwrap();
}

/// `describe(path)` of the generator under each installed libhdf5.
fn describe(path: &Path) -> Vec<(&'static str, Vec<String>)> {
    let script = "import sys\n\
         sys.dont_write_bytecode = True\n\
         sys.path.insert(0, 'tests/fixtures')\n\
         from gen_reference_identity import describe\n\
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

/// The crate's reading of the holders of `lines`, in their form, with `-`
/// for a reference that leads to no named object (libhdf5's `ERR` and `-`)
/// and `NULL` for a null one.
fn read(path: &Path, lines: &[&str]) -> Vec<String> {
    let f = H5File::open(path).unwrap();
    let mut holders: Vec<&str> = lines.iter().map(|l| l.split('[').next().unwrap()).collect();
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
            let attr = r
                .attribute_name()
                .map(|a| format!("@{a}"))
                .unwrap_or_default();
            let target = match r {
                Reference::Null => "NULL",
                r => r.path().unwrap_or("-"),
            };
            got.push(format!("{holder}[{i}] {target}{attr}"));
        }
    }
    got
}

fn unnamed_as_dash(lines: &[&str]) -> Vec<String> {
    lines
        .iter()
        .map(|l| match l.split_once(" ERR") {
            Some((head, tail)) => format!("{head} -{tail}"),
            None => l.to_string(),
        })
        .collect()
}

fn check(case: &str) {
    let want = plan(case);
    assert!(!want.is_empty(), "{case}");
    let fixture = format!("tests/fixtures/reference_identity_{case}.h5");
    assert_eq!(
        read(Path::new(&fixture), &want),
        unnamed_as_dash(&want),
        "{case}: the crate reading libhdf5's file"
    );

    let path = tmp(case);
    build(case, &path);
    for (py, got) in describe(&path) {
        assert_eq!(got, want, "{case}: {py}");
    }
    assert_eq!(read(&path, &want), unnamed_as_dash(&want), "{case}");
    std::fs::remove_file(&path).ok();
}

#[test]
fn a_reference_through_its_holder_stays_on_it_after_a_rename() {
    check("renamed");
}

#[test]
fn a_reference_follows_its_target_to_the_name_left_after_a_delete() {
    check("relinked");
}

#[test]
fn a_reference_to_a_deleted_target_is_left_dangling() {
    check("deleted");
}

#[test]
fn a_reference_keeps_its_target_when_a_new_object_takes_the_name() {
    check("recreated");
}

#[test]
fn a_dimension_scale_renamed_after_it_is_attached_stays_attached() {
    let want = plan("scale");
    let path = tmp("scale");
    let f = H5File::create(&path).unwrap();
    let d = f.new_dataset::<i64>().shape([3]).create("d").unwrap();
    d.write_raw(&[0i64, 1, 2]).unwrap();
    let s = f.new_dataset::<i64>().shape([3]).create("s").unwrap();
    s.write_raw(&[0i64, 1, 2]).unwrap();
    s.set_scale(None).unwrap();
    d.attach_scale(0, &s).unwrap();
    drop((d, s));
    f.root_group().link("t", "/s").unwrap();
    f.delete_link("s").unwrap();
    f.close().unwrap();

    let script = "import sys\n\
         sys.dont_write_bytecode = True\n\
         sys.path.insert(0, 'tests/fixtures')\n\
         from gen_reference_identity import scales\n\
         print(scales(sys.argv[1]))\n";
    for py in PYTHONS.iter().filter(|py| present(py)) {
        let out = std::process::Command::new("timeout")
            .args(["15", py, "-I", "-c", script])
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8(out.stdout).unwrap().trim_end(),
            want[0],
            "{py}"
        );
    }
    std::fs::remove_file(&path).ok();
}
