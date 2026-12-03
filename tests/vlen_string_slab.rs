//! A hyperslab of a variable-length string dataset of rank 2 or 3 reads
//! and writes as `H5Dread`/`H5Dwrite` with a hyperslab file selection do:
//! contiguous and chunked, and a growing dataset extended and then written
//! a slab at a time. A replaced element's heap object is freed, as
//! `H5T__vlen_disk_write` deletes it, so rewriting a slab does not grow the
//! file. Each line of `fixtures/vlen_string_slab.txt` is libhdf5's answer
//! (1.14.6 and 2.0.0 agree); what this crate writes is read back by both.

use std::path::{Path, PathBuf};

use rust_hdf5::{DatatypeMessage, H5File};

const FIXTURE: &str = "tests/fixtures/vlen_string_slab.h5";
const PLAN: &str = include_str!("fixtures/vlen_string_slab.txt");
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

fn nums(field: &str) -> Vec<u64> {
    field.split(',').map(|n| n.parse().unwrap()).collect()
}

fn work_copy(tag: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_vlen_string_slab_{tag}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(FIXTURE, &path).unwrap();
    path
}

/// The whole of dataset `name` as each installed libhdf5 reads it, values
/// joined by `|`.
fn libhdf5(path: &Path, name: &str) -> Vec<String> {
    let script = "import h5py, sys\n\
         with h5py.File(sys.argv[1], 'r') as f:\n\
         \x20   print('|'.join(f[sys.argv[2]].asstr()[...].ravel().tolist()))\n";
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
            String::from_utf8(out.stdout)
                .unwrap()
                .trim_end_matches('\n')
                .to_string()
        })
        .collect()
}

#[test]
fn a_slab_reads_as_libhdf5_reads_it() {
    let file = H5File::open(FIXTURE).unwrap();
    let session = work_copy("read");
    let rw = H5File::open_rw(&session).unwrap();
    for line in PLAN.lines().filter(|l| l.starts_with("read\t")) {
        let f: Vec<&str> = line.split('\t').collect();
        let (starts, counts) = (nums(f[2]), nums(f[3]));
        let want: Vec<&str> = f[4].split('|').collect();
        let got = file
            .dataset(f[1])
            .unwrap()
            .read_strings_slice(&starts, &counts)
            .unwrap();
        assert_eq!(got, want, "{line}");
        let got = rw
            .dataset(f[1])
            .unwrap()
            .read_strings_slice(&starts, &counts)
            .unwrap();
        assert_eq!(got, want, "r+ {line}");
    }
    rw.close().unwrap();
    std::fs::remove_file(&session).ok();
}

#[test]
fn a_slab_writes_as_libhdf5_writes_it() {
    for (i, line) in PLAN
        .lines()
        .filter(|l| l.starts_with("write\t") || l.starts_with("grow\t"))
        .enumerate()
    {
        let f: Vec<&str> = line.split('\t').collect();
        let grow = f[0] == "grow";
        let at = usize::from(grow);
        let (starts, counts) = (nums(f[2 + at]), nums(f[3 + at]));
        let values: Vec<&str> = f[4 + at].split('|').collect();
        let whole = f[5 + at];

        let path = work_copy(&format!("write{i}"));
        let file = H5File::open_rw(&path).unwrap();
        let ds = file.dataset_writer(f[1]).unwrap();
        if grow {
            ds.extend(&nums(f[2])).unwrap();
        }
        ds.write_vlen_strings_slice_nd(&starts, &counts, &values)
            .unwrap();
        drop(ds);
        file.close().unwrap();

        let got = H5File::open(&path)
            .unwrap()
            .dataset(f[1])
            .unwrap()
            .read_strings()
            .unwrap();
        assert_eq!(got.join("|"), whole, "{line}");
        for got in libhdf5(&path, f[1]) {
            assert_eq!(got, whole, "{line}");
        }
        std::fs::remove_file(&path).ok();
    }
}

/// Rewriting one slab again and again frees what each rewrite replaces,
/// so the file ends the size one rewrite leaves.
#[test]
fn rewriting_a_slab_frees_what_it_replaces() {
    let size_after = |rounds: usize| {
        let path = work_copy(&format!("rewrite{rounds}"));
        let file = H5File::open_rw(&path).unwrap();
        let ds = file.dataset_writer("chunked").unwrap();
        let mut last = Vec::new();
        for round in 0..rounds {
            // Six of these fill most of a 4096-byte heap collection, so
            // objects left behind would need new ones.
            last = (0..6)
                .map(|k| format!("round {round} element {k} {}", "x".repeat(600)))
                .collect();
            let refs: Vec<&str> = last.iter().map(String::as_str).collect();
            ds.write_vlen_strings_slice_nd(&[1, 1], &[2, 3], &refs)
                .unwrap();
        }
        drop(ds);
        file.close().unwrap();
        let got = H5File::open(&path)
            .unwrap()
            .dataset("chunked")
            .unwrap()
            .read_strings_slice(&[1, 1], &[2, 3])
            .unwrap();
        assert_eq!(got, last);
        for whole in libhdf5(&path, "chunked") {
            let whole: Vec<&str> = whole.split('|').collect();
            assert_eq!(&whole[7..10], &last[..3]);
            assert_eq!(&whole[13..16], &last[3..]);
        }
        let size = std::fs::metadata(&path).unwrap().len();
        std::fs::remove_file(&path).ok();
        size
    };
    assert_eq!(size_after(6), size_after(1));
}

/// A dataset this crate makes, grown a slab at a time.
#[test]
fn a_growing_dataset_is_written_a_slab_at_a_time() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_vlen_string_slab_grow_{}.h5",
        std::process::id()
    ));
    let file = H5File::create(&path).unwrap();
    let ds = file
        .new_dataset::<u8>()
        .datatype(DatatypeMessage::vlen_string_utf8())
        .shape([2, 3])
        .chunk(&[2, 2])
        .max_shape(&[None, Some(3)])
        .create("grid")
        .unwrap();
    let cell = |r: usize, c: usize| format!("{r}.{c}{}", "가".repeat((r + c) % 3));
    let rows = |lo: usize, hi: usize| -> Vec<String> {
        (lo..hi)
            .flat_map(|r| (0..3).map(move |c| cell(r, c)))
            .collect()
    };
    for (lo, hi) in [(0, 2), (2, 4), (4, 5)] {
        if lo > 0 {
            ds.extend(&[hi as u64, 3]).unwrap();
        }
        let slab = rows(lo, hi);
        let refs: Vec<&str> = slab.iter().map(String::as_str).collect();
        ds.write_vlen_strings_slice_nd(&[lo as u64, 0], &[(hi - lo) as u64, 3], &refs)
            .unwrap();
    }
    drop(ds);
    file.close().unwrap();
    let want = rows(0, 5).join("|");
    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("grid")
            .unwrap()
            .read_strings()
            .unwrap()
            .join("|"),
        want
    );
    drop(file);
    for got in libhdf5(&path, "grid") {
        assert_eq!(got, want);
    }
    std::fs::remove_file(&path).ok();
}
