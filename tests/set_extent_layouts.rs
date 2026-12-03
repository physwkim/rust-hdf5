//! `H5Dset_extent` on a dataset that is not chunked: `H5D__set_extent`
//! refuses compact storage and contiguous storage without an external file
//! list (H5Dint.c:3077-3080 at eeba6ab8), grows or shrinks an external one,
//! and lets a virtual dataset shrink only as far as its mappings' bounded
//! dimensions reach (`H5D_virtual_check_min_dims`, :3174).
//! Each change is made by this crate, then the file is read by this crate
//! and by libhdf5 1.14.6 and 2.0, which must hold what libhdf5's own change
//! leaves (`fixtures/gen_set_extent_layouts.py`).

use std::path::{Path, PathBuf};

use rust_hdf5::format::messages::external_file_list::UNLIMITED;
use rust_hdf5::{H5File, Hyperslab, RegularHyperslab, Selection};

const EXPECTED: &str = include_str!("fixtures/set_extent_layouts.txt");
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

/// libhdf5's answer for `case`: whether the call succeeds, the shape the
/// open dataset reports after it, and what the closed file holds.
fn expected(case: &str) -> (bool, String, String) {
    let line = EXPECTED
        .lines()
        .find_map(|l| l.strip_prefix(&format!("{case} ")))
        .unwrap();
    let (verdict, rest) = line.split_once(' ').unwrap();
    let (session, held) = rest.split_once(' ').unwrap();
    (verdict == "ok", session.to_string(), held.to_string())
}

fn shape(dims: &[u64]) -> String {
    dims.iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join("x")
}

/// `"<shape> <values>"` of dataset `name` in `path`, as this crate reads it.
fn crate_held(path: &Path, name: &str) -> String {
    let file = H5File::open(path).unwrap();
    let d = file.dataset(name).unwrap();
    let values = d
        .read_raw::<i32>()
        .unwrap()
        .iter()
        .map(i32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    format!("{} {values}", shape(&d.shape().unwrap()))
}

/// The same, as each installed libhdf5 reads it.
fn libhdf5_held(path: &Path, name: &str) -> Vec<String> {
    let script = "import h5py, sys\n\
         with h5py.File(sys.argv[1], 'r') as f:\n\
         \x20   d = f[sys.argv[2]]\n\
         \x20   print('x'.join(map(str, d.shape)), ','.join(map(str, d[...].ravel().tolist())))\n";
    PYTHONS
        .iter()
        .filter(|py| present(py))
        .map(|py| {
            let out = std::process::Command::new("timeout")
                .args(["15", py, "-I", "-c", script, path.to_str().unwrap(), name])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{py}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8(out.stdout).unwrap().trim().to_string()
        })
        .collect()
}

fn scratch(case: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_set_extent_layouts_{case}_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn check_held(path: &Path, name: &str, case: &str, held: &str) {
    assert_eq!(crate_held(path, name), held, "{case}: this crate");
    for got in libhdf5_held(path, name) {
        assert_eq!(got, held, "{case}: libhdf5");
    }
}

#[test]
fn each_layout_takes_the_extent_libhdf5_gives() {
    let cases: [(&str, &str, &[u64]); 13] = [
        ("v_grow", "v", &[12]),
        ("v_same", "v", &[8]),
        ("v_shrink_below", "v", &[4]),
        ("u_shrink", "u", &[4]),
        ("u_grow", "u", &[12]),
        ("f_grow", "f", &[12]),
        ("f_shrink", "f", &[4]),
        ("f_shrink_below", "f", &[3]),
        ("w_grow", "w", &[5, 8]),
        ("w_shrink", "w", &[3, 4]),
        ("w_shrink_below", "w", &[2, 6]),
        ("k_shrink", "k", &[2]),
        ("c_shrink", "c", &[2]),
    ];
    for (case, name, new) in cases {
        let (ok, session, held) = expected(case);
        let dir = scratch(case);
        let path = dir.join("f.h5");
        std::fs::copy("tests/fixtures/set_extent_layouts.h5", &path).unwrap();
        let file = H5File::open_rw(&path).unwrap();
        let d = file.dataset(name).unwrap();
        let result = d.set_extent(new);
        assert_eq!(result.is_ok(), ok, "{case}: {result:?}");
        // A refused call leaves this crate's dataset as it was, where
        // libhdf5's keeps the extent `H5S_set_extent` already wrote before
        // the check that refused it; the file holds the old one in both.
        let session = if ok {
            session
        } else {
            held.split_once(' ').unwrap().0.to_string()
        };
        assert_eq!(shape(&d.shape().unwrap()), session, "{case}: session");
        drop(d);
        file.close().unwrap();
        check_held(&path, name, case, &held);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn an_external_dataset_takes_the_extent_libhdf5_gives() {
    for (case, new) in [("e_grow", 8u64), ("e_shrink", 2)] {
        let (ok, session, held) = expected(case);
        assert!(ok, "{case}");
        let dir = scratch(case);
        let path = dir.join("f.h5");
        let raw = dir.join("e.raw");
        let file = H5File::create(&path).unwrap();
        let d = file
            .new_dataset::<i32>()
            .shape([4u64])
            .max_shape(&[None])
            .external(&[(raw.to_str().unwrap(), 0, UNLIMITED)])
            .create("e")
            .unwrap();
        d.write_raw(&[0i32, 1, 2, 3]).unwrap();
        d.set_extent(&[new]).unwrap();
        assert_eq!(shape(&d.shape().unwrap()), session, "{case}: session");
        if new > 4 {
            let tail: Vec<i32> = (10..10 + (new as i32 - 4)).collect();
            d.write_slice(&[4], &[new - 4], &tail).unwrap();
        }
        drop(d);
        file.close().unwrap();
        check_held(&path, "e", case, &held);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// A virtual dataset this crate made in the same session moves as one it
/// reopened: libhdf5's "v_grow" and "v_shrink_below".
#[test]
fn a_virtual_dataset_made_this_session_takes_the_same_extent() {
    let first_eight = || Selection::Hyperslab {
        rank: 1,
        form: Hyperslab::Regular(RegularHyperslab {
            start: vec![0],
            stride: vec![1],
            count: vec![1],
            block: vec![8],
        }),
    };
    let dir = scratch("session");
    let path = dir.join("f.h5");
    let file = H5File::create(&path).unwrap();
    file.new_dataset::<i32>()
        .shape([8u64])
        .max_shape(&[None])
        .chunk(&[4])
        .create("s")
        .unwrap()
        .write_raw(&(0..8).collect::<Vec<i32>>())
        .unwrap();
    let v = file
        .new_dataset::<i32>()
        .shape([8u64])
        .max_shape(&[None])
        .virtual_mapping(first_eight(), ".", "s", [8], first_eight())
        .create("v")
        .unwrap();
    assert!(v.set_extent(&[4]).is_err());
    assert_eq!(v.shape().unwrap(), [8]);
    v.set_extent(&[12]).unwrap();
    assert_eq!(v.shape().unwrap(), [12]);
    drop(v);
    file.close().unwrap();
    check_held(&path, "v", "session", &expected("v_grow").2);
    std::fs::remove_dir_all(&dir).unwrap();
}
