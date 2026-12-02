//! A chunk written into an index the file already holds leaves the dataset's
//! object header as it is: libhdf5 marks the header dirty only when the
//! layout or dataspace message changes (`H5D__mark`, H5Dint.c:3506 at
//! eeba6ab8), and every header here records its times, so a rewrite would
//! show. A chunk that changes what the layout message records — the first
//! one, or a filtered single chunk that no longer fits — still rewrites it.
//! Fixture from `fixtures/gen_clean_chunk_writes.py`, whose replay of the
//! same writes shows both on libhdf5 1.14.6 and 2.0.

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

/// Runs `check`, a Python body with `f` open read-only on `path`.
fn libhdf5_reads(path: &Path, check: &str) {
    let pythons = pythons();
    if pythons.is_empty() {
        eprintln!("skipping the libhdf5 check: no python with h5py");
    }
    let script = format!(
        "import h5py, numpy as np, sys\n\
         with h5py.File(sys.argv[1], 'r') as f:\n{}",
        check
            .lines()
            .map(|l| format!("\x20   {l}\n"))
            .collect::<String>()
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
}

/// Each dataset's object header in the fixture: one chunk, at `.1`, of
/// `.2` bytes.
const HEADERS: [(&str, usize, usize); 8] = [
    ("v1", 800, 272),
    ("ea", 3800, 284),
    ("fa", 4156, 284),
    ("bt", 4766, 284),
    ("sc", 5138, 284),
    ("v0", 3496, 272),
    ("e0", 5422, 284),
    ("sf", 9944, 284),
];

fn header<'a>(file: &'a [u8], name: &str) -> &'a [u8] {
    let &(_, at, len) = HEADERS.iter().find(|h| h.0 == name).unwrap();
    &file[at..at + len]
}

/// The fixture, copied and changed by `change`, with its bytes before.
fn changed(label: &str, change: impl FnOnce(&H5File)) -> (PathBuf, Vec<u8>) {
    let fixture = std::fs::read("tests/fixtures/clean_chunk_writes.h5").unwrap();
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_clean_chunk_writes_{label}_{}.h5",
        std::process::id()
    ));
    std::fs::write(&path, &fixture).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    change(&f);
    f.close().unwrap();
    (path, fixture)
}

#[test]
fn a_chunk_written_into_an_index_leaves_the_header() {
    let (path, before) = changed("kept", |f| {
        for name in ["v1", "ea", "fa"] {
            f.dataset(name)
                .unwrap()
                .write_slice(&[8], &[4], &[2i32; 4])
                .unwrap();
        }
        f.dataset("bt")
            .unwrap()
            .write_slice(&[2, 2], &[2, 2], &[2i32; 4])
            .unwrap();
        f.dataset("sc").unwrap().write_raw(&[2i32; 4]).unwrap();
    });
    let after = std::fs::read(&path).unwrap();
    for name in ["v1", "ea", "fa", "bt", "sc"] {
        assert_eq!(
            header(&after, name),
            header(&before, name),
            "{name}'s header changed"
        );
    }
    let f = H5File::open(&path).unwrap();
    for name in ["v1", "ea", "fa"] {
        let v: Vec<i32> = f.dataset(name).unwrap().read_raw().unwrap();
        assert_eq!(v[..12], [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2], "{name}");
    }
    let v: Vec<i32> = f.dataset("bt").unwrap().read_raw().unwrap();
    assert_eq!(v, [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 2, 2, 0, 0, 2, 2]);
    let v: Vec<i32> = f.dataset("sc").unwrap().read_raw().unwrap();
    assert_eq!(v, [2; 4]);
    libhdf5_reads(
        &path,
        "for n in ['v1', 'ea', 'fa']:\n\
         \x20   assert list(f[n][:12]) == [1] * 8 + [2] * 4, (n, f[n][:])\n\
         assert (f['bt'][:] == np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 2, 2], [0, 0, 2, 2]])).all(), f['bt'][:]\n\
         assert list(f['sc'][:]) == [2] * 4, f['sc'][:]",
    );
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_chunk_that_changes_the_layout_rewrites_the_header() {
    let data: Vec<i32> = (0..256).collect();
    let (path, before) = changed("moved", |f| {
        for name in ["v0", "e0"] {
            f.dataset(name)
                .unwrap()
                .write_slice(&[0], &[4], &[3i32; 4])
                .unwrap();
        }
        f.dataset("sf").unwrap().write_raw(&data).unwrap();
    });
    let after = std::fs::read(&path).unwrap();
    for name in ["v0", "e0", "sf"] {
        assert_ne!(
            header(&after, name),
            header(&before, name),
            "{name}'s header was kept"
        );
    }
    let f = H5File::open(&path).unwrap();
    for name in ["v0", "e0"] {
        let v: Vec<i32> = f.dataset(name).unwrap().read_raw().unwrap();
        assert_eq!(v[..8], [3, 3, 3, 3, 0, 0, 0, 0], "{name}");
    }
    let v: Vec<i32> = f.dataset("sf").unwrap().read_raw().unwrap();
    assert_eq!(v, data);
    libhdf5_reads(
        &path,
        "for n in ['v0', 'e0']:\n\
         \x20   assert list(f[n][:8]) == [3] * 4 + [0] * 4, (n, f[n][:])\n\
         assert list(f['sf'][:]) == list(range(256)), f['sf'][:]",
    );
    std::fs::remove_file(&path).unwrap();
}
