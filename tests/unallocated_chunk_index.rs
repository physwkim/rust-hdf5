//! A chunked dataset never written has no chunk index in the file: libhdf5
//! creates the extensible array, fixed array or version-2 B-tree with the
//! first chunk (`H5D__alloc_storage`, H5Dint.c:2351-2362 at eeba6ab8), and
//! for an empty extent not even under early allocation (H5Dint.c:2326 at
//! eeba6ab8). Such a file reopens for writing unchanged, takes its first
//! chunk, and takes an SWMR append, and libhdf5 1.14.6 and 2.0 read the
//! result. Fixtures from `fixtures/gen_unallocated_chunk_index.py`; the h5py
//! read-backs skip without an interpreter.

use std::path::{Path, PathBuf};

use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::H5File;

const LATEST: &str = "tests/fixtures/unallocated_chunk_index.h5";
const GZ: &str = "tests/fixtures/unallocated_chunk_index_gz.h5";
const EARLY: &str = "tests/fixtures/unallocated_chunk_index_early.h5";
const V1: &str = "tests/fixtures/unallocated_chunk_index_v1.h5";
const INDEX_MAGIC: [&[u8; 4]; 3] = [b"EAHD", b"FAHD", b"BTHD"];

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

fn copy(fixture: &str, test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_unallocated_chunk_index_{test}_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join(Path::new(fixture).file_name().unwrap());
    std::fs::copy(fixture, &p).unwrap();
    p
}

/// Every interpreter reads each `(name, values)` of `path` as `values`, in
/// the dataset's own shape, and finds `storage` bytes allocated for it when
/// `storage` is given.
fn h5py_reads(path: &Path, datasets: &[(&str, &[i32], Option<u64>)]) {
    let expected: Vec<String> = datasets
        .iter()
        .map(|(n, v, s)| {
            let vals: Vec<String> = v.iter().map(|x| x.to_string()).collect();
            let storage = s.map_or("None".to_string(), |s| s.to_string());
            format!("('{n}', [{}], {storage})", vals.join(", "))
        })
        .collect();
    for py in pythons() {
        let script = format!(
            "import h5py, numpy as np\n\
             with h5py.File(r'{}', 'r') as f:\n\
             \x20   for n, v, storage in [{}]:\n\
             \x20       if v:\n\
             \x20           got = f[n][()].ravel().tolist()\n\
             \x20           assert got == v, (n, got)\n\
             \x20       else:\n\
             \x20           assert f[n].id.get_space().get_simple_extent_npoints() == 0, n\n\
             \x20       if storage is not None:\n\
             \x20           assert f[n].id.get_storage_size() == storage, (n, f[n].id.get_storage_size())\n",
            path.display(),
            expected.join(", ")
        );
        let out = std::process::Command::new(&py)
            .args(["-I", "-c", &script])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py} on {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// libhdf5's own read-write and SWMR-write open and close leave these files
/// byte-identical (the generator checks the former); the version-1 file,
/// with no SWMR superblock, is opened read-write only.
#[test]
fn reopening_a_never_written_index_changes_no_byte() {
    for fixture in [LATEST, GZ, EARLY] {
        let orig = std::fs::read(fixture).unwrap();
        let p = copy(fixture, "noop");
        H5File::open_rw(&p).unwrap().close().unwrap();
        assert!(std::fs::read(&p).unwrap() == orig, "{fixture}: open_rw");
        SwmrFileWriter::open_append(&p).unwrap().close().unwrap();
        assert!(std::fs::read(&p).unwrap() == orig, "{fixture}: SWMR");
        std::fs::remove_file(&p).ok();
    }
    let orig = std::fs::read(V1).unwrap();
    let p = copy(V1, "noop");
    H5File::open_rw(&p).unwrap().close().unwrap();
    assert!(std::fs::read(&p).unwrap() == orig, "{V1}: open_rw");
    std::fs::remove_file(&p).ok();
}

#[test]
fn the_first_chunk_creates_the_index() {
    for fixture in [LATEST, GZ] {
        let p = copy(fixture, "first");
        let names = ["bt2", "ea", "fa", "single"];
        let f = H5File::open_rw(&p).unwrap();
        for n in names {
            f.dataset(n)
                .unwrap()
                .write_slice(&[1, 2], &[1, 1], &[42i32])
                .unwrap();
        }
        f.close().unwrap();
        let first = [0, 0, 0, 0, 0, 42];
        let f = H5File::open(&p).unwrap();
        for n in names {
            let got = f.dataset(n).unwrap().read_raw::<i32>().unwrap();
            assert_eq!(got, first, "{fixture} {n}");
        }
        drop(f);
        let expected: Vec<(&str, &[i32], Option<u64>)> =
            names.iter().map(|&n| (n, &first[..], None)).collect();
        h5py_reads(&p, &expected);

        // The index the first write created takes the next chunk.
        let f = H5File::open_rw(&p).unwrap();
        for n in names {
            f.dataset(n)
                .unwrap()
                .write_slice(&[0, 0], &[1, 1], &[7i32])
                .unwrap();
        }
        f.close().unwrap();
        let both = [7, 0, 0, 0, 0, 42];
        let expected: Vec<(&str, &[i32], Option<u64>)> =
            names.iter().map(|&n| (n, &both[..], None)).collect();
        h5py_reads(&p, &expected);
        std::fs::remove_file(&p).ok();
    }
}

/// Under early allocation the extent that gives the dataset its chunks
/// allocates all of them (H5Dint.c:3200-3201 at eeba6ab8), so the index is
/// created there.
#[test]
fn an_early_index_is_created_by_the_extent_that_gives_it_chunks() {
    let p = copy(EARLY, "early");
    let f = H5File::open_rw(&p).unwrap();
    for n in ["bt2", "ea"] {
        f.dataset(n).unwrap().set_extent(&[2, 3]).unwrap();
    }
    f.close().unwrap();
    let bytes = std::fs::read(&p).unwrap();
    for magic in [b"EAHD", b"BTHD"] {
        assert!(bytes.windows(4).any(|w| w == magic));
    }
    let zeros = [0; 6];
    h5py_reads(&p, &[("bt2", &zeros, Some(24)), ("ea", &zeros, Some(24))]);
    std::fs::remove_file(&p).ok();
}

#[test]
fn the_version_1_btree_takes_its_first_chunk() {
    let p = copy(V1, "v1");
    let f = H5File::open_rw(&p).unwrap();
    for n in ["bt1", "bt1_gz"] {
        f.dataset(n)
            .unwrap()
            .write_slice(&[1, 2], &[1, 1], &[42i32])
            .unwrap();
    }
    f.close().unwrap();
    let first = [0, 0, 0, 0, 0, 42];
    h5py_reads(&p, &[("bt1", &first, None), ("bt1_gz", &first, None)]);
    std::fs::remove_file(&p).ok();
}

#[test]
fn swmr_appends_to_a_never_written_index() {
    for fixture in [LATEST, GZ] {
        let p = copy(fixture, "swmr");
        let mut w = SwmrFileWriter::open_append(&p).unwrap();
        let frame: Vec<u8> = [7i32, 8, 9].iter().flat_map(|v| v.to_le_bytes()).collect();
        for n in ["ea", "fa"] {
            let i = w.dataset_index(n).unwrap().unwrap();
            w.append_frame(i, &frame).unwrap();
        }
        w.close().unwrap();
        let rows = [0, 0, 0, 0, 0, 0, 7, 8, 9];
        h5py_reads(&p, &[("ea", &rows, None), ("fa", &rows, None)]);
        std::fs::remove_file(&p).ok();
    }
}

/// The crate's own never-written datasets carry no index either, so
/// libhdf5 finds no storage allocated for them, a zero-axis grid included.
#[test]
fn a_new_chunked_dataset_has_no_index_until_written() {
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_unallocated_chunk_index_new_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("new.h5");
    let f = H5File::create(&p).unwrap();
    let b = || f.new_dataset::<i32>().shape([2u64, 3]).chunk(&[1, 1]);
    b().create("fa").unwrap();
    b().max_shape(&[None, Some(3)]).create("ea").unwrap();
    b().max_shape(&[None, None]).create("bt2").unwrap();
    #[cfg(feature = "deflate")]
    b().max_shape(&[None, Some(3)])
        .deflate(1)
        .create("ea_gz")
        .unwrap();
    f.new_dataset::<i32>()
        .shape([1u64 << 32, 1 << 32, 0])
        .chunk(&[1, 1, 1])
        .create("fa_zero")
        .unwrap();
    f.close().unwrap();
    let bytes = std::fs::read(&p).unwrap();
    for magic in INDEX_MAGIC {
        assert!(
            !bytes.windows(4).any(|w| w == magic),
            "{}",
            String::from_utf8_lossy(magic)
        );
    }
    let zeros = [0; 6];
    let mut expected: Vec<(&str, &[i32], Option<u64>)> = vec![
        ("fa", &zeros, Some(0)),
        ("ea", &zeros, Some(0)),
        ("bt2", &zeros, Some(0)),
        ("fa_zero", &[], Some(0)),
    ];
    if cfg!(feature = "deflate") {
        expected.push(("ea_gz", &zeros, Some(0)));
    }
    h5py_reads(&p, &expected);
    std::fs::remove_file(&p).ok();
}
