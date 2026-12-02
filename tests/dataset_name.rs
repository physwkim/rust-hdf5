//! A dataset handle is named by the path it was opened or created by, as
//! `H5Iget_name` names it, and gives the file it is in, as `H5Iget_file_id`
//! does; every name here is the one libhdf5 1.14.6 and 2.0 give. From
//! `fixtures/gen_dataset_name.py`, whose report prints them.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use rust_hdf5::{FilterPipeline, H5Dataset, H5File};

const FIXTURES: [&str; 2] = ["dataset_name", "dataset_name_other"];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.h5"))
}

fn work_dir(tag: &str) -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_dataset_name_{tag}_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A copy of the fixtures, the file its external links name beside it.
fn work_copy() -> PathBuf {
    let dir = work_dir("copy");
    for name in FIXTURES {
        std::fs::copy(fixture(name), dir.join(format!("{name}.h5"))).unwrap();
    }
    dir.join("dataset_name.h5")
}

/// The datasets of the file a handle gives, which tells the two files apart.
fn in_file(ds: &H5Dataset) -> Vec<String> {
    ds.file().dataset_names().unwrap()
}

const MAIN: &[&str] = &["alias/d"];
const OTHER: &[&str] = &["eg/ed"];

const OPENS: [(&str, &str, &[&str]); 9] = [
    ("g/d", "/g/d", MAIN),
    ("/g/d", "/g/d", MAIN),
    ("alias/d", "/alias/d", MAIN),
    ("soft/d", "/soft/d", MAIN),
    ("rel", "/rel", MAIN),
    ("dsoft", "/dsoft", MAIN),
    ("dhard", "/dhard", MAIN),
    ("ext/ed", "/eg/ed", OTHER),
    ("edirect", "/eg/ed", OTHER),
];

fn check_opens(f: &H5File) {
    for (path, name, file) in OPENS {
        let ds = f.dataset(path).unwrap();
        assert_eq!(ds.name(), name, "{path}");
        assert_eq!(in_file(&ds), file, "{path}");
    }
}

#[test]
fn an_opened_dataset_is_named_by_the_path_it_was_opened_by() {
    check_opens(&H5File::open(fixture("dataset_name")).unwrap());
    let f = H5File::open_rw(work_copy()).unwrap();
    check_opens(&f);
    let root = f.root_group();
    for (group, name, want) in [
        ("alias", "d", "/alias/d"),
        ("soft", "d", "/soft/d"),
        ("ext", "ed", "/eg/ed"),
    ] {
        let ds = root.group(group).unwrap().dataset_writer(name).unwrap();
        assert_eq!(ds.name(), want, "{group} {name}");
    }
    assert_eq!(root.dataset_writer("dsoft").unwrap().name(), "/dsoft");
    assert_eq!(f.dataset_writer("soft/d").unwrap().name(), "/soft/d");
}

/// A dataset made through a link is named by that path; through an external
/// link, by its path in the other file, which is the file it gives.
#[test]
fn a_created_dataset_is_named_by_the_path_it_was_made_by() {
    let f = H5File::open_rw(work_copy()).unwrap();
    let root = f.root_group();
    let soft = root.group("soft").unwrap();
    let ext = root.group("ext").unwrap();
    let made = [
        root.new_dataset::<i32>()
            .shape([1])
            .create("soft/m")
            .unwrap(),
        soft.new_dataset::<i32>().shape([1]).create("n").unwrap(),
        root.group("alias")
            .unwrap()
            .new_dataset::<i32>()
            .shape([1])
            .create("n2")
            .unwrap(),
        ext.new_dataset::<i32>().shape([1]).create("x").unwrap(),
        root.new_dataset::<i32>()
            .shape([1])
            .create("ext/y")
            .unwrap(),
        f.new_dataset::<i32>().shape([1]).create("soft/m3").unwrap(),
        soft.write_vlen_strings("v", &["a"]).unwrap(),
        ext.write_vlen_numeric::<i32>("w", &[&[1]]).unwrap(),
        f.write_vlen_strings("ext/z", &["a"]).unwrap(),
    ];
    let names: Vec<&str> = made.iter().map(|d| d.name()).collect();
    assert_eq!(
        names,
        [
            "/soft/m",
            "/soft/n",
            "/alias/n2",
            "/eg/x",
            "/eg/y",
            "/soft/m3",
            "/soft/v",
            "/eg/w",
            "/eg/z"
        ]
    );
    assert_eq!(in_file(&made[3]), ["eg/ed", "eg/w", "eg/x", "eg/y", "eg/z"]);
    assert_eq!(in_file(&made[0])[0], "alias/d");
}

/// The chunked creators, on a file this crate makes, keep the soft link's
/// path as the others do.
#[test]
fn a_chunked_dataset_is_named_by_the_path_it_was_made_by() {
    let f = H5File::create(work_dir("chunked").join("made.h5")).unwrap();
    let root = f.root_group();
    root.create_group("g").unwrap();
    root.create_soft_link("s", "/g").unwrap();
    let s = root.group("s").unwrap();
    let deflate = || FilterPipeline::deflate(1);
    let made = [
        f.create_appendable_vlen_dataset("s/a", 4, None).unwrap(),
        s.create_appendable_vlen_dataset("b", 4, None).unwrap(),
        f.write_vlen_strings_compressed("s/c", &["x"], 1, deflate())
            .unwrap(),
        s.write_vlen_strings_compressed("e", &["x"], 1, deflate())
            .unwrap(),
    ];
    let names: Vec<&str> = made.iter().map(|d| d.name()).collect();
    assert_eq!(names, ["/s/a", "/s/b", "/s/c", "/s/e"]);
}

/// A dataset the write session keeps by its bytes, and one reached through
/// a kept group, are named by their path as any other is.
#[test]
fn a_kept_dataset_is_named_by_the_path_it_was_opened_by() {
    let dir = work_dir("kept");
    let path = dir.join("kept_dataset_reads.h5");
    std::fs::copy(fixture("kept_dataset_reads"), &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    for name in [
        "attr_bad_alias",
        "in_kept2/d",
        "in_kept/soft",
        "in_kept2/alias",
    ] {
        assert_eq!(f.dataset(name).unwrap().name(), format!("/{name}"));
    }
}

/// The file a handle gives is the one it shares, not a new open: dropping it
/// leaves the dataset readable, and what it writes the dataset's file holds.
#[test]
fn the_file_a_dataset_gives_is_its_own() {
    let f = H5File::open_rw(work_copy()).unwrap();
    let ds = f.dataset("ext/ed").unwrap();
    drop(ds.file());
    assert_eq!(ds.read_raw::<i32>().unwrap(), [0, 1]);
    ds.file()
        .new_dataset::<i32>()
        .shape([1])
        .create("eg/made")
        .unwrap();
    assert!(f.dataset("ext/made").is_ok());
}
