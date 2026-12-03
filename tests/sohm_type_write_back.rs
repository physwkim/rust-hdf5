//! A committed datatype a write session loaded is written back where loading
//! it changed it, as libhdf5 writes back every header it loads
//! (H5Ocache.c:1541-1549 at eeba6ab8), in a file whose shared-message table
//! the session lays out afresh: rewriting every header that table names
//! leaves the type's header to its load. Reading "d" loads "t"
//! (`H5O__shared_read`, H5Oshared.c:170). Fixture from
//! `fixtures/gen_sohm_type_write_back.py`; libhdf5 1.14.6 and 2.0 write back
//! the same bytes of "t".

use std::path::Path;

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

const TYPE_BLOCKS: [(usize, usize); 2] = [(266, 49), (583, 142)];

#[test]
fn a_loaded_type_is_written_back_while_the_shared_table_is_laid_out_afresh() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_sohm_type_write_back_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixtures.join("sohm_type_write_back.h5"), &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    assert_eq!(
        f.dataset("d").unwrap().read_raw::<i64>().unwrap(),
        [0, 1, 2, 3]
    );
    f.close().unwrap();

    let ours = std::fs::read(&path).unwrap();
    let libhdf5 = std::fs::read(fixtures.join("sohm_type_write_back_libhdf5.h5")).unwrap();
    for (at, len) in TYPE_BLOCKS {
        assert_eq!(ours[at..at + len], libhdf5[at..at + len], "t @{at}");
    }
    for py in TEST_PYTHONS.iter().filter(|p| present(p)) {
        let out = std::process::Command::new(py)
            .args([
                "-I",
                "-c",
                "import h5py, sys\n\
                 with h5py.File(sys.argv[1], 'r') as f:\n\
                 \x20   assert list(f['d'][:]) == [0, 1, 2, 3]\n\
                 \x20   assert f['d'].id.get_type().committed()",
            ])
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    std::fs::remove_file(&path).unwrap();
}
