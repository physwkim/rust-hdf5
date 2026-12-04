//! A shrink lets the cached chunks past the new extent go unstored and
//! fills the cached chunk it cuts in the cache, as
//! `H5D__chunk_prune_by_extent` evicts the former unflushed and locks the
//! latter (H5Dchunk.c:6548-6551, :6107-6175 at eeba6ab8): what is made after
//! the shrink is placed before the surviving chunks, which are stored at the
//! close. `fixtures/shrink_cached.h5` is libhdf5's file for the same calls
//! (`gen_shrink_cached.py`); 1.14.6 and 2.0 agree on it.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/shrink_cached.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

/// Each dataset's values, the storage blocks in address order, and the
/// stored bytes of the chunk the shrink cut.
const LAYOUT: &str = "import h5py, sys\n\
    with h5py.File(sys.argv[1], 'r') as f:\n\
    \x20   at = []\n\
    \x20   for n in sorted(f):\n\
    \x20       d = f[n]\n\
    \x20       print(n, d[...].tolist())\n\
    \x20       if d.chunks:\n\
    \x20           at += [(i.byte_offset, n + str(i.chunk_offset[0] // d.chunks[0])) for i in\n\
    \x20                  map(d.id.get_chunk_info, range(d.id.get_num_chunks()))]\n\
    \x20       else:\n\
    \x20           at.append((d.id.get_offset(), n))\n\
    \x20   print(' '.join(k for _, k in sorted(at)))\n\
    \x20   print(list(f['d'].id.read_direct_chunk((4,))[1]))\n";

/// What `script` prints for `path` under each installed libhdf5.
fn libhdf5(path: &Path, script: &str) -> Vec<String> {
    PYTHONS
        .iter()
        .filter(|py| Path::new(py).exists())
        .map(|py| {
            let out = std::process::Command::new("timeout")
                .args(["15", py, "-I", "-c", script, path.to_str().unwrap()])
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

fn tmp(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_shrink_cached_{label}_{}.h5",
        std::process::id()
    ))
}

#[test]
fn a_shrink_drops_the_cached_chunks_past_it_and_keeps_the_rest_cached() {
    let path = tmp("layout");
    let file = H5File::create(&path).unwrap();
    let d = file
        .new_dataset::<i32>()
        .shape([16])
        .chunk(&[4])
        .max_shape(&[None])
        .create("d")
        .unwrap();
    d.write_slice(&[0], &[16], &(0..16).collect::<Vec<i32>>())
        .unwrap();
    d.set_extent(&[6]).unwrap();
    let e = file.new_dataset::<i32>().shape([8]).create("e").unwrap();
    e.write_raw(&[7; 8]).unwrap();
    file.close().unwrap();

    let file = H5File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        (0..6).collect::<Vec<i32>>()
    );
    assert_eq!(
        file.dataset("e").unwrap().read_raw::<i32>().unwrap(),
        [7; 8]
    );
    drop(file);

    let want = libhdf5(Path::new(FIXTURE), LAYOUT);
    if want.is_empty() {
        eprintln!("skipping the layout check: no h5py interpreter installed");
    }
    for want in &want {
        assert_eq!(
            want,
            "d [0, 1, 2, 3, 4, 5]\ne [7, 7, 7, 7, 7, 7, 7, 7]\ne d0 d1\n[4, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]"
        );
    }
    for (got, want) in libhdf5(&path, LAYOUT).iter().zip(&want) {
        assert_eq!(got, want);
    }
    std::fs::remove_file(&path).ok();
}
