//! An external link's value is a version byte, then the file name and the
//! object path, each NUL-terminated. `H5Lunpack_elink_val` and, since
//! upstream 8117f4c75fd, `H5L__extern_traverse` refuse a value that does not
//! end on a NUL or that ends with the file name, with no object path after
//! it; taking the bytes that are there instead follows the link to an object
//! the file never named.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::{H5File, LibverBound};

fn tmp_dir() -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_external_link_value_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

const VALUE: &[u8] = b"\x00tgt.h5\x00/payload\x00";

/// `main.h5` with `ext`, an external link to `tgt.h5:/payload`, whose value
/// is cut to its first `len` bytes with `edits` applied; `tgt.h5` holds both
/// `/payload` and `/payloadX`. The classic format keeps the link in a
/// version-1 header, which has no checksum to redo.
fn linked(len: u16, edits: &[(usize, u8)]) -> PathBuf {
    let dir = tmp_dir();
    let tgt = H5File::create(dir.join("tgt.h5")).unwrap();
    for name in ["payload", "payloadX"] {
        tgt.new_dataset::<i32>()
            .shape([3usize])
            .create(name)
            .unwrap()
            .write_raw(&[1, 2, 3])
            .unwrap();
    }
    tgt.close().unwrap();

    let main = dir.join("main.h5");
    let file = H5File::options()
        .libver(LibverBound::Earliest)
        .create(&main)
        .unwrap();
    file.root_group()
        .create_external_link("ext", "tgt.h5", "/payload")
        .unwrap();
    file.close().unwrap();

    let mut bytes = std::fs::read(&main).unwrap();
    let hits: Vec<usize> = bytes
        .windows(VALUE.len())
        .enumerate()
        .filter(|&(_, w)| w == VALUE)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(hits.len(), 1, "link values at {hits:?}");
    let at = hits[0];
    assert_eq!(bytes[at - 2..at], (VALUE.len() as u16).to_le_bytes());
    bytes[at - 2..at].copy_from_slice(&len.to_le_bytes());
    for &(off, b) in edits {
        bytes[at + off] = b;
    }
    std::fs::write(&main, &bytes).unwrap();
    main
}

fn cleanup(main: &Path) {
    let _ = std::fs::remove_dir_all(main.parent().unwrap());
}

fn read_ext(main: &Path) -> Result<Vec<i32>, String> {
    let file = H5File::open(main).map_err(|e| e.to_string())?;
    let ds = file.dataset("ext").map_err(|e| e.to_string())?;
    ds.read_raw::<i32>().map_err(|e| e.to_string())
}

#[test]
fn an_intact_external_link_is_followed() {
    let main = linked(VALUE.len() as u16, &[]);
    assert_eq!(read_ext(&main).unwrap(), [1, 2, 3]);
    cleanup(&main);
}

/// `"\0tgt.h5\0/payloadX"`: the object path runs to the end of the value.
#[test]
fn an_object_path_without_its_nul_is_refused() {
    let main = linked(VALUE.len() as u16, &[(VALUE.len() - 1, b'X')]);
    let err = read_ext(&main).unwrap_err();
    assert!(err.contains("not NUL-terminated"), "{err}");
    cleanup(&main);
}

/// `"\0tgt.h5\0"`: the value ends with the file name.
#[test]
fn a_value_with_no_object_path_is_refused() {
    let main = linked(8, &[]);
    let err = read_ext(&main).unwrap_err();
    assert!(err.contains("no object path"), "{err}");
    cleanup(&main);
}
