//! The superblock extension stays where it is while no message in it
//! changes, as libhdf5 1.14.6 and 2.0 leave it: libhdf5 writes a message into
//! it only when that message changes (`H5F__super_ext_write_msg`,
//! H5Fsuper.c:1711 at eeba6ab8), and writes back what loading it changed as it
//! does any header (H5Ocache.c:1541-1549). Fixtures from
//! `fixtures/gen_extension_in_place.py`.

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const EXTENSION: (usize, usize) = (48, 49);

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// The file after a read-write session that changes nothing.
fn session(name: &str) -> Vec<u8> {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_extension_in_place_{}_{name}",
        std::process::id()
    ));
    std::fs::copy(fixture(name), &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    assert_eq!(
        f.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        [0, 1, 2, 3]
    );
    f.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    bytes
}

#[test]
fn an_unchanged_extension_keeps_its_bytes() {
    assert!(
        session("extension_in_place.h5")
            == std::fs::read(fixture("extension_in_place.h5")).unwrap()
    );
}

#[test]
fn an_extension_whose_load_changed_it_is_written_back_in_place() {
    let ours = session("extension_in_place_split.h5");
    let before = std::fs::read(fixture("extension_in_place_split.h5")).unwrap();
    let libhdf5 = std::fs::read(fixture("extension_in_place_split_libhdf5.h5")).unwrap();
    let (at, len) = EXTENSION;
    assert_ne!(before[at..at + len], libhdf5[at..at + len]);
    assert_eq!(ours[at..at + len], libhdf5[at..at + len]);
    assert!(ours[..at] == before[..at] && ours[at + len..] == before[at + len..]);
}

/// The superblock SWMR writing starts with names the extension the file
/// holds, which no close has written yet.
#[test]
fn the_swmr_superblock_names_the_extension_the_file_holds() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_extension_in_place_swmr_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture("extension_in_place.h5"), &path).unwrap();
    let ext_addr = |bytes: &[u8]| u64::from_le_bytes(bytes[20..28].try_into().unwrap());
    let before = std::fs::read(&path).unwrap();
    assert_eq!(ext_addr(&before), EXTENSION.0 as u64);
    let mut w = rust_hdf5::swmr::SwmrFileWriter::open_append(&path).unwrap();
    w.start_swmr().unwrap();
    assert_eq!(ext_addr(&std::fs::read(&path).unwrap()), EXTENSION.0 as u64);
    w.close().unwrap();
    assert_eq!(ext_addr(&std::fs::read(&path).unwrap()), EXTENSION.0 as u64);
    std::fs::remove_file(&path).unwrap();
}
