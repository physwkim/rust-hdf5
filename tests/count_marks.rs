//! A session that changes an object's link count writes the count it ends
//! with, for a dataset, a group and a committed datatype alike: libhdf5
//! marks the header at each change (`H5O__link_oh`, H5Oint.c:816 at
//! eeba6ab8). One session per way a count changes, each on its own copy of
//! the fixture from `fixtures/gen_count_marks.py`, whose replay of the same
//! sessions gives the counts checked here on libhdf5 1.14.6 and 2.0.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const TEST_PYTHONS: [&str; 3] = [
    "/Users/stevek/mamba/envs/bs2026.1/bin/python",
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

fn pythons() -> Vec<String> {
    let candidates: Vec<String> = match std::env::var("RUST_HDF5_TEST_PYTHON") {
        Ok(p) => vec![p],
        Err(_) => TEST_PYTHONS.iter().map(|p| p.to_string()).collect(),
    };
    candidates
        .into_iter()
        .filter(|c| Path::new(c).exists())
        .collect()
}

/// The fixture, copied and changed by `change` in one session.
fn session(label: &str, change: impl FnOnce(&H5File)) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_count_marks_{label}_{}.h5",
        std::process::id()
    ));
    std::fs::copy("tests/fixtures/count_marks.h5", &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    change(&f);
    f.close().unwrap();
    path
}

/// libhdf5 reads `counts`, by object name; "t" is read through "s" once
/// its own name is gone.
fn libhdf5_counts(path: &Path, counts: &str) {
    let pythons = pythons();
    if pythons.is_empty() {
        eprintln!("skipping the libhdf5 check: no python with h5py");
    }
    let script = format!(
        "import h5py, sys\n\
         with h5py.File(sys.argv[1], 'r') as f:\n\
         \x20   def rc(n):\n\
         \x20       obj = f['s'].id.get_type() if n == 't' and 't' not in f else f[n].id\n\
         \x20       return h5py.h5o.get_info(obj).rc\n\
         \x20   want = {counts}\n\
         \x20   got = {{n: rc(n) for n in want}}\n\
         \x20   assert got == want, got"
    );
    for py in pythons {
        let out = std::process::Command::new(&py)
            .args(["-I", "-c", &script])
            .arg(path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_second_name_counts_on_a_dataset_and_a_group() {
    let path = session("linked", |f| {
        f.root_group().link("hd", "/d").unwrap();
        f.root_group().link("hg", "/g").unwrap();
    });
    libhdf5_counts(&path, "{'d': 2, 'g': 2}");
}

#[test]
fn a_sharing_dataset_deleted_leaves_the_type_one_count_less() {
    let path = session("dataset", |f| f.delete_link("s").unwrap());
    libhdf5_counts(&path, "{'t': 2}");
}

#[test]
fn a_group_whose_attribute_shares_the_type_deleted_leaves_it_one_count_less() {
    let path = session("group", |f| f.delete_link("a").unwrap());
    libhdf5_counts(&path, "{'t': 2}");
}

#[test]
fn the_types_own_name_deleted_leaves_it_one_count_less() {
    let path = session("name", |f| f.delete_link("t").unwrap());
    libhdf5_counts(&path, "{'t': 2}");
}

#[test]
fn a_sharing_attribute_replaced_leaves_the_type_one_count_less() {
    let path = session("replaced", |f| {
        f.root_group()
            .group("a")
            .unwrap()
            .set_attr_numeric("x", &2.0f64)
            .unwrap();
    });
    libhdf5_counts(&path, "{'t': 2}");
}

#[test]
fn a_second_name_made_and_removed_leaves_the_count() {
    let path = session("relinked", |f| {
        f.root_group().link("he", "/e").unwrap();
        f.delete_link("he").unwrap();
    });
    libhdf5_counts(&path, "{'e': 1}");
}
