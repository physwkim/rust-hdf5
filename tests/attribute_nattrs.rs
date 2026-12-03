//! libhdf5 decides where an object's next attribute goes, and counts its
//! attributes, by the Attribute Info message's `nattrs`, which the file does
//! not store: a load counts the set, the first create on a header without the
//! message starts it at 0, and each create and delete steps it
//! (`H5A__get_ainfo`, `H5O__attr_create`, `H5O__attr_remove_update`). The set
//! goes dense when a create finds `nattrs == max_compact`, and compact again
//! when a delete leaves `nattrs < min_dense`. Fixture from
//! `fixtures/gen_attribute_nattrs.py`, whose replay of each case passes on
//! libhdf5 1.14.6 and 2.0.

use std::path::{Path, PathBuf};

use rust_hdf5::format::storage_kind::AttributeStorage;
use rust_hdf5::H5File;

const TEST_PYTHONS: [&str; 3] = [
    "/Users/stevek/mamba/envs/bs2026.1/bin/python",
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

fn pythons() -> Vec<String> {
    let candidates: Vec<String> = match std::env::var("RUST_HDF5_TEST_PYTHON") {
        Ok(p) => vec![p],
        Err(_) => TEST_PYTHONS.iter().map(|p| p.to_string()).collect(),
    };
    candidates.into_iter().filter(|c| present(c)).collect()
}

/// `(num_attrs, storage, attributes listed)` of each object in `expect`, as
/// every libhdf5 under test reads `path`.
fn libhdf5_reads(path: &Path, expect: &[(&str, u64, &str, usize)]) {
    let checks: String = expect
        .iter()
        .map(|(n, count, form, listed)| {
            format!("assert state(f, '{n}') == ({count}, '{form}', {listed}), ('{n}', state(f, '{n}'))\n")
        })
        .collect();
    let script = format!(
        "import h5py\n\
         def state(f, n):\n\
         \x20   i = h5py.h5o.get_info(f[n].id)\n\
         \x20   return i.num_attrs, 'dense' if i.meta_size.attr.index_size else 'compact', len(list(f[n].attrs))\n\
         f = h5py.File(r'{}', 'r')\n\
         {checks}",
        path.display()
    );
    for py in pythons() {
        let out = std::process::Command::new(&py)
            .args(["-I", "-c", &script])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn copied(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_attribute_nattrs_{label}_{}.h5",
        std::process::id()
    ));
    std::fs::copy("tests/fixtures/attribute_nattrs.h5", &path).unwrap();
    path
}

#[test]
fn one_create_on_a_header_without_attribute_info_stays_compact() {
    let path = copied("one");
    let f = H5File::open_rw(&path).unwrap();
    let d = f.dataset("d8").unwrap();
    d.new_attr::<i32>()
        .shape(())
        .create("new")
        .unwrap()
        .write_numeric(&9i32)
        .unwrap();
    assert_eq!(d.header_attr_count().unwrap(), 1);
    assert_eq!(d.attr_storage().unwrap(), AttributeStorage::Compact);
    f.close().unwrap();
    let f = H5File::open(&path).unwrap();
    let d = f.dataset("d8").unwrap();
    assert_eq!(d.header_attr_count().unwrap(), 9);
    assert_eq!(d.attr_storage().unwrap(), AttributeStorage::Compact);
    libhdf5_reads(&path, &[("d8", 9, "compact", 9)]);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_compact_set_past_max_compact_stays_compact() {
    let path = copied("past");
    let f = H5File::open_rw(&path).unwrap();
    f.dataset("c9")
        .unwrap()
        .new_attr::<i32>()
        .shape(())
        .create("new")
        .unwrap()
        .write_numeric(&9i32)
        .unwrap();
    f.close().unwrap();
    libhdf5_reads(&path, &[("c9", 10, "compact", 10)]);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn the_create_that_finds_max_compact_turns_the_set_dense() {
    let path = copied("ninth");
    let f = H5File::open_rw(&path).unwrap();
    let g = f.root_group().group("g8").unwrap();
    for k in 0..8 {
        g.set_attr_numeric(&format!("n{k}"), &9i32).unwrap();
    }
    assert_eq!(g.header_attr_count().unwrap(), 8);
    assert_eq!(g.attr_storage().unwrap(), AttributeStorage::Compact);
    g.set_attr_numeric("n8", &9i32).unwrap();
    assert_eq!(g.header_attr_count().unwrap(), 9);
    assert_eq!(g.attr_storage().unwrap(), AttributeStorage::Dense);
    f.close().unwrap();
    libhdf5_reads(&path, &[("g8", 17, "dense", 17)]);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_delete_below_min_dense_turns_the_set_compact() {
    let path = copied("below");
    let f = H5File::open_rw(&path).unwrap();
    let s = f.dataset("s6").unwrap();
    s.set_scale(Some("t")).unwrap();
    assert_eq!(s.header_attr_count().unwrap(), 6);
    assert_eq!(s.attr_storage().unwrap(), AttributeStorage::Compact);
    f.close().unwrap();
    libhdf5_reads(&path, &[("s6", 6, "compact", 6)]);
    std::fs::remove_file(&path).unwrap();
}
