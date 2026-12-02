//! A version-4 chunked layout may carry only the flags libhdf5 defines
//! (`H5O_LAYOUT_ALL_CHUNK_FLAGS`); `H5O__layout_decode` refuses any other bit
//! as "bad flag value for message", so the dataset is listed but does not
//! open, and a read-write open leaves it as it found it. Fixture from
//! `fixtures/gen_layout_unknown_chunk_flag.py`: "d" carries flag 0x04, "ok"
//! is the same dataset unpatched.

#![cfg(feature = "deflate")]

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/layout_unknown_chunk_flag.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

/// libhdf5 lists both datasets, reads "ok" and refuses to open "d".
const CHECK: &str = r#"
import sys, h5py
with h5py.File(sys.argv[1], "r") as f:
    assert list(f.keys()) == ["d", "ok"], list(f.keys())
    assert f["ok"][...].tolist() == list(range(1, 11))
    try:
        f["d"]
    except KeyError as e:
        assert "bad flag value for message" in str(e), e
    else:
        raise SystemExit("d opened")
"#;

fn libhdf5_refuses_d(path: &std::path::Path) {
    let found: Vec<_> = PYTHONS
        .iter()
        .filter(|p| std::path::Path::new(p).exists())
        .collect();
    if found.is_empty() {
        eprintln!("skipping the libhdf5 read-back: no pinned python present");
    }
    for py in found {
        let out = std::process::Command::new(py)
            .args(["-I", "-c", CHECK])
            .arg(path)
            .output()
            .expect("failed to spawn python");
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn an_unknown_chunk_layout_flag_is_listed_but_refused_at_open() {
    let file = H5File::open(FIXTURE).unwrap();
    let mut names = file.dataset_names().unwrap();
    names.sort();
    assert_eq!(names, ["d", "ok"]);
    assert_eq!(
        file.dataset("ok").unwrap().read_raw::<i32>().unwrap(),
        (1..=10).collect::<Vec<_>>()
    );
    let err = file
        .dataset("d")
        .err()
        .expect("a layout with an unknown chunk flag opened")
        .to_string();
    assert!(err.contains("flags 0x04"), "{err}");
}

#[test]
fn a_read_write_open_keeps_the_dataset_as_it_found_it() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_layout_unknown_chunk_flag_{}.h5",
        std::process::id()
    ));
    std::fs::copy(FIXTURE, &path).unwrap();
    let file = H5File::open_rw(&path).unwrap();
    let err = file
        .dataset_writer("d")
        .err()
        .expect("a layout with an unknown chunk flag opened for writing")
        .to_string();
    assert!(
        err.contains("kept exactly as it found it") && err.contains("flags 0x04"),
        "{err}"
    );
    file.close().unwrap();
    libhdf5_refuses_d(&path);
    let _ = std::fs::remove_file(&path);
}
