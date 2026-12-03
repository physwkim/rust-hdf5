//! An external link's value is a version byte, then the file name and the
//! object path, each NUL-terminated. `H5Lunpack_elink_val` and, since
//! upstream 8117f4c75fd, `H5L__extern_traverse` refuse a value that does not
//! end on a NUL or that ends with the file name, with no object path after
//! it; taking the bytes that are there instead follows the link to an object
//! the file never named. `H5O__link_decode` keeps the value as it is, so the
//! file still opens and lists the link; only following it fails. A version
//! or flag it does not know fails the link's info as well
//! (`H5L__extern_query`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::{H5File, Hdf5Error, LibverBound, LinkClass};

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
            .shape([3u64])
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

/// `ext`'s class: a link it cannot follow, or, with `no_info`, the reason
/// it has no info at all.
fn assert_class(file: &H5File, no_info: Option<&str>) {
    match (file.root_group().link_class("ext"), no_info) {
        (Ok(class), None) => assert_eq!(class, LinkClass::UserDefined { link_type: 64 }),
        (Err(Hdf5Error::Unsupported(msg)), Some(why)) => assert!(msg.contains(why), "{msg}"),
        (other, _) => panic!("{other:?}"),
    }
}

/// `main` opens, reports `ext` as `assert_class` says, refuses to follow
/// it, and keeps its value through a rewrite.
fn assert_listed_but_refused(main: &Path, no_info: Option<&str>) {
    let before = std::fs::read(main).unwrap();
    let file = H5File::open(main).unwrap();
    assert_class(&file, no_info);
    assert!(file.dataset("ext").is_err());
    drop(file);
    assert!(read_ext(main).is_err());

    let file = H5File::open_rw(main).unwrap();
    file.new_dataset::<i32>()
        .shape([1u64])
        .create("added")
        .unwrap()
        .write_raw(&[7])
        .unwrap();
    file.close().unwrap();
    let after = std::fs::read(main).unwrap();
    let value = |bytes: &[u8]| {
        let at = bytes.windows(7).position(|w| w == b"tgt.h5\0").unwrap() - 1;
        bytes[at - 2..at + u16::from_le_bytes([bytes[at - 2], bytes[at - 1]]) as usize].to_vec()
    };
    assert_eq!(value(&after), value(&before));
    let file = H5File::open(main).unwrap();
    assert_class(&file, no_info);
    assert_eq!(
        file.dataset("added").unwrap().read_raw::<i32>().unwrap(),
        [7]
    );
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
    assert_listed_but_refused(&main, None);
    cleanup(&main);
}

/// `"\0tgt.h5\0"`: the value ends with the file name.
#[test]
fn a_value_with_no_object_path_is_refused() {
    let main = linked(8, &[]);
    assert_listed_but_refused(&main, None);
    cleanup(&main);
}

/// A version or flag `H5Lunpack_elink_val` does not know.
#[test]
fn an_unknown_version_or_flag_is_refused() {
    for (byte, why) in [(0x10, "bad version number"), (0x01, "bad flags")] {
        let main = linked(VALUE.len() as u16, &[(0, byte)]);
        assert_listed_but_refused(&main, Some(why));
        cleanup(&main);
    }
}
