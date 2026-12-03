//! A reference written through a dataset, or through an attribute of a
//! dataset or a committed datatype, resolves its name from that object, as
//! libhdf5 1.14.6 and 2.0 resolve `H5Rcreate`, `H5Rcreate_object`,
//! `H5Rcreate_region` and `H5Rcreate_attr` with it as `loc_id`: an absolute
//! name from the root, `.` the object itself, and any other relative name
//! not at all, since the object holds no links. Each `<kind> <name> ->`
//! line of `fixtures/dataset_reference_paths.txt` is libhdf5's answer, the
//! rest is how libhdf5 reads `fixtures/dataset_reference_paths.h5`; both
//! from `fixtures/gen_dataset_reference_paths.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::{H5Dataset, H5File, Hdf5Error, Hyperslab, RegularHyperslab, Selection};

const FIXTURE: &str = "tests/fixtures/dataset_reference_paths.h5";
const PLAN: &str = include_str!("fixtures/dataset_reference_paths.txt");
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

/// The names libhdf5 tried for `kind`, each with whether it resolved.
fn plan(kind: &str) -> Vec<(&'static str, bool)> {
    PLAN.lines()
        .filter_map(|line| {
            let (case, want) = line.split_once(" -> ")?;
            let (k, name) = case.split_once(' ')?;
            (k == kind).then_some((name, want != "ERR"))
        })
        .collect()
}

/// libhdf5's reading of the fixture's `holder`, as `describe` prints it.
fn described(holder: &str) -> &'static str {
    PLAN.lines()
        .find(|line| line.split(' ').next() == Some(holder) && !line.contains(" -> "))
        .unwrap()
}

/// The names of `kind` that resolve, in plan order.
fn resolving(kind: &str) -> Vec<&'static str> {
    plan(kind)
        .into_iter()
        .filter_map(|(name, ok)| ok.then_some(name))
        .collect()
}

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_dataset_reference_paths_{name}_{}.h5",
        std::process::id()
    ))
}

/// Element 0 of a rank-1 extent.
fn first() -> Selection {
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

/// Write the reference of `kind` to `names` through its holder.
fn write(kind: &str, holder: &H5Dataset, names: &[&str]) -> rust_hdf5::Result<()> {
    match kind {
        "obj" => holder.write_object_references(names),
        "reg1" => {
            let targets: Vec<(&str, Selection)> = names.iter().map(|&n| (n, first())).collect();
            holder.write_region_references(&targets)
        }
        "reg2" => {
            let targets: Vec<(&str, Selection)> = names.iter().map(|&n| (n, first())).collect();
            holder.write_std_region_references(&targets)
        }
        "attr" => {
            let targets: Vec<(&str, &str)> = names.iter().map(|&n| (n, "a")).collect();
            holder.write_attribute_references(&targets)
        }
        _ => unreachable!("{kind}"),
    }
}

/// Each name refused where libhdf5 refuses it, with the error a failed
/// traversal gives, and taken where libhdf5 takes it.
fn check_each(kind: &str, try_one: impl Fn(&str) -> rust_hdf5::Result<()>) -> Vec<String> {
    let mut wrong = Vec::new();
    for (name, ok) in plan(kind) {
        match try_one(name) {
            Ok(()) if ok => {}
            Err(Hdf5Error::NotFound(_)) if !ok => {}
            got => wrong.push(format!("{kind} {name}: {got:?}, libhdf5 resolves: {ok}")),
        }
    }
    wrong
}

/// The file the generator lays out, with no references yet; the holders
/// are sized to the names that resolve.
fn layout(path: &Path) -> (H5File, Vec<(&'static str, H5Dataset)>) {
    let file = H5File::create(path).unwrap();
    let x = file.new_dataset::<i64>().shape([2]).create("x").unwrap();
    x.write_raw(&[0i64, 1]).unwrap();
    let g = file.create_group("g").unwrap();
    g.create_group("sub")
        .unwrap()
        .set_attr_numeric("a", &1i32)
        .unwrap();
    x.new_attr::<i32>()
        .shape(())
        .create("a")
        .unwrap()
        .write_numeric(&1)
        .unwrap();
    let n = |kind| resolving(kind).len() as u64;
    let holders = vec![
        (
            "obj",
            g.new_dataset::<u64>()
                .object_references()
                .shape([n("obj")])
                .create("orefs")
                .unwrap(),
        ),
        (
            "reg1",
            g.new_dataset::<u64>()
                .region_references()
                .shape([n("reg1")])
                .create("rrefs")
                .unwrap(),
        ),
        (
            "reg2",
            g.new_dataset::<u64>()
                .std_region_references()
                .shape([n("reg2")])
                .create("srefs")
                .unwrap(),
        ),
        (
            "attr",
            g.new_dataset::<u64>()
                .attribute_references()
                .shape([n("attr")])
                .create("arefs")
                .unwrap(),
        ),
    ];
    for i in [0, 3] {
        holders[i]
            .1
            .new_attr::<i32>()
            .shape(())
            .create("a")
            .unwrap()
            .write_numeric(&1)
            .unwrap();
    }
    (file, holders)
}

/// `describe(path)` of the generator under each installed libhdf5.
fn describe(path: &Path) -> Vec<(&'static str, Vec<String>)> {
    let script = "import sys\n\
         sys.dont_write_bytecode = True\n\
         sys.path.insert(0, 'tests/fixtures')\n\
         from gen_dataset_reference_paths import describe\n\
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

#[test]
fn a_reference_through_a_dataset_resolves_from_it_as_libhdf5_does() {
    // Every name alone, in a file of its own so no trial outlives itself.
    let trials = tmp("trials");
    let (file, holders) = layout(&trials);
    let mut wrong = Vec::new();
    for (kind, holder) in &holders {
        wrong.extend(check_each(kind, |name| write(kind, holder, &[name])));
    }
    let x = file.dataset_writer("x").unwrap();
    let n = resolving("dsattr").len() as u64;
    let attr = x.new_attr::<u64>().shape([n]).create("orefs").unwrap();
    wrong.extend(check_each("dsattr", |name| {
        attr.write_object_references(&vec![name; n as usize])
    }));
    drop((attr, x, holders));
    file.close().unwrap();
    std::fs::remove_file(&trials).ok();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));

    // Every name that resolves, together, read back by libhdf5.
    let path = tmp("all");
    let (file, holders) = layout(&path);
    for (kind, holder) in &holders {
        write(kind, holder, &resolving(kind)).unwrap();
    }
    let x = file.dataset_writer("x").unwrap();
    x.new_attr::<u64>()
        .shape([n])
        .create("orefs")
        .unwrap()
        .write_object_references(&resolving("dsattr"))
        .unwrap();
    drop((x, holders));
    file.close().unwrap();
    let want: Vec<&str> = ["g/orefs", "g/rrefs", "g/srefs", "g/arefs", "x@orefs"]
        .map(described)
        .to_vec();
    for (py, got) in describe(&path) {
        assert_eq!(got, want, "{py}");
    }
    std::fs::remove_file(&path).ok();
}

/// An attribute libhdf5 made on a dataset and on a committed datatype,
/// rewritten through its handle in a session reopened on the fixture.
#[test]
fn a_reference_through_a_stored_attribute_resolves_from_its_object() {
    let path = tmp("stored");
    std::fs::copy(FIXTURE, &path).unwrap();
    let file = H5File::open_rw(&path).unwrap();
    let dsattr = file.dataset_writer("x").unwrap().attr("orefs").unwrap();
    let dtattr = file.named_datatype("t").unwrap().attr("orefs").unwrap();
    let n = resolving("dsattr").len();
    let mut wrong = check_each("dsattr", |name| {
        dsattr.write_object_references(&vec![name; n])
    });
    wrong.extend(check_each("dtattr", |name| {
        dtattr.write_object_references(&vec![name; n])
    }));
    dsattr
        .write_object_references(&resolving("dsattr"))
        .unwrap();
    dtattr
        .write_object_references(&resolving("dtattr"))
        .unwrap();
    drop((dsattr, dtattr));
    file.close().unwrap();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    for (py, got) in describe(&path) {
        for holder in ["x@orefs", "t@orefs"] {
            let line = got
                .iter()
                .find(|line| line.split(' ').next() == Some(holder))
                .unwrap();
            assert_eq!(line, described(holder), "{py}");
        }
    }
    std::fs::remove_file(&path).ok();
}
