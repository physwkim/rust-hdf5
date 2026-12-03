//! `H5Dextend` on a dataset that is not chunked: it raises each dimension
//! to the larger of the current and the asked size and hands that to
//! `H5D__set_extent` (H5Ddeprec.c:267-269, :276 at eeba6ab8), so an
//! external or virtual dataset grows, a dimension asked to shrink stays, and
//! compact or contiguous storage is refused.
//! Each change is made by this crate, then the file is read by this crate
//! and by libhdf5 1.14.6 and 2.0, which must hold what libhdf5's own change
//! leaves (`fixtures/gen_extend_layouts.py`).

use std::path::{Path, PathBuf};

use rust_hdf5::format::messages::external_file_list::UNLIMITED;
use rust_hdf5::H5File;

const EXPECTED: &str = include_str!("fixtures/extend_layouts.txt");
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

/// libhdf5's answer for `case`: whether the call succeeds, and the shape and
/// the values the closed file holds.
fn expected(case: &str) -> (bool, String) {
    let line = EXPECTED
        .lines()
        .find_map(|l| l.strip_prefix(&format!("{case} ")))
        .unwrap();
    let (verdict, held) = line.split_once(' ').unwrap();
    (verdict == "ok", held.to_string())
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
        "rust_hdf5_extend_layouts_{case}_{}",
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
fn each_layout_takes_the_extend_libhdf5_gives() {
    let cases: [(&str, &str, &[u64]); 8] = [
        ("v_grow", "v", &[10]),
        ("v_less", "v", &[4]),
        ("f_grow", "f", &[12]),
        ("w_grow", "w", &[3, 8]),
        ("w_mixed", "w", &[2, 8]),
        ("k_grow", "k", &[8]),
        ("k_same", "k", &[4]),
        ("c_same", "c", &[4]),
    ];
    for (case, name, new) in cases {
        let (ok, held) = expected(case);
        let dir = scratch(case);
        let path = dir.join("f.h5");
        std::fs::copy("tests/fixtures/set_extent_layouts.h5", &path).unwrap();
        let file = H5File::open_rw(&path).unwrap();
        let d = file.dataset(name).unwrap();
        let result = d.extend(new);
        assert_eq!(result.is_ok(), ok, "{case}: {result:?}");
        assert_eq!(
            shape(&d.shape().unwrap()),
            held.split_once(' ').unwrap().0,
            "{case}: session"
        );
        drop(d);
        file.close().unwrap();
        check_held(&path, name, case, &held);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn an_external_dataset_takes_the_extend_libhdf5_gives() {
    for (case, new) in [("e_grow", 8u64), ("e_less", 2)] {
        let (ok, held) = expected(case);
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
        d.extend(&[new]).unwrap();
        let n = d.shape().unwrap()[0];
        if n > 4 {
            let tail: Vec<i32> = (10..10 + (n as i32 - 4)).collect();
            d.write_slice(&[4], &[n - 4], &tail).unwrap();
        }
        drop(d);
        file.close().unwrap();
        check_held(&path, "e", case, &held);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
