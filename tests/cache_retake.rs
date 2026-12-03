//! A write that meets a chunk it evicted earlier in the same call stores the
//! chunks evicted so far first and starts that chunk from the file, as
//! libhdf5 stored it as it left (`H5D__chunk_cache_evict`, H5Dchunk.c:4405
//! at eeba6ab8) and locks it afresh; and every call stores what it evicted
//! before it returns. libhdf5 1.14.6 and 2.0 write the same writes
//! (`fixtures/gen_cache_retake.py`, run into a scratch path) and place every
//! chunk in the order this crate does.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const GEN: &str = "tests/fixtures/gen_cache_retake.py";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

fn tmp(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_cache_retake_{label}_{}.h5",
        std::process::id()
    ))
}

/// Whether each dataset of `argv[1]` holds the elements and places its
/// chunks in the order of the same dataset in `argv[2]`.
const SAME_ORDER: &str = "import h5py, sys\n\
    def order(path):\n\
    \x20   with h5py.File(path, 'r') as f:\n\
    \x20       for k in sorted(f):\n\
    \x20           d = f[k]\n\
    \x20           info = [d.id.get_chunk_info(i) for i in range(d.id.get_num_chunks())]\n\
    \x20           o = [c.chunk_offset for c in sorted(info, key=lambda c: c.byte_offset)]\n\
    \x20           yield k, o, d[...]\n\
    print(';'.join(f'{k}={o == p and (v == w).all()}'\n\
    \x20              for (k, o, v), (_, p, w) in zip(order(sys.argv[1]), order(sys.argv[2]))))\n";

fn write(ds: &rust_hdf5::H5Dataset, rows: [u64; 2], cols: [u64; 2], v: i32) {
    let (nr, nc) = (rows[1] - rows[0], cols[1] - cols[0]);
    ds.write_slice(&[rows[0], cols[0]], &[nr, nc], &vec![v; (nr * nc) as usize])
        .unwrap();
}

#[test]
fn a_write_meeting_a_chunk_it_evicted_places_chunks_as_libhdf5_does() {
    let path = tmp("crate");
    let file = H5File::create(&path).unwrap();
    let ds = file
        .new_dataset::<i32>()
        .shape([1024u64, 4096])
        .chunk(&[64, 64])
        .create("retake")
        .unwrap();
    write(&ds, [64, 1024], [0, 2048], 1);
    write(&ds, [0, 64], [0, 2048], 2);
    write(&ds, [0, 128], [0, 2112], 3);
    for (name, max) in [
        ("fa", None),
        ("ea", Some([None, Some(2048)])),
        ("bt2", Some([None, None])),
    ] {
        let mut b = file
            .new_dataset::<i32>()
            .shape([2048u64, 2048])
            .chunk(&[64, 64]);
        if let Some(max) = max {
            b = b.max_shape(&max);
        }
        let ds = b.create(name).unwrap();
        write(&ds, [0, 1], [0, 2048], 1);
        write(&ds, [0, 2048], [0, 1], 2);
        write(&ds, [64, 1088], [64, 1088], 3);
        write(&ds, [1000, 2048], [0, 2048], 4);
        write(&ds, [0, 2048], [1030, 1031], 5);
        write(&ds, [5, 6], [0, 2048], 6);
    }
    drop(ds);
    file.close().unwrap();

    for py in PYTHONS.iter().filter(|py| Path::new(py).exists()) {
        let theirs = tmp("libhdf5");
        let run = |args: &[&std::ffi::OsStr]| {
            let out = std::process::Command::new("timeout")
                .args(["120", py, "-I"])
                .args(args)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{py}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8(out.stdout).unwrap()
        };
        run(&[GEN.as_ref(), theirs.as_os_str()]);
        let got = run(&[
            "-c".as_ref(),
            SAME_ORDER.as_ref(),
            path.as_os_str(),
            theirs.as_os_str(),
        ]);
        assert_eq!(got.trim(), "bt2=True;ea=True;fa=True;retake=True", "{py}");
        std::fs::remove_file(&theirs).ok();
    }
    std::fs::remove_file(&path).ok();
}
