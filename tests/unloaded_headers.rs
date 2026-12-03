//! A file listing fails at an object whose header does not load, as
//! `H5Ovisit` fails loading each object it reaches for its type, and so does
//! a group's listing that tells each link's kind; a listing of names does
//! not load the objects and lists it. A header that loads only for a
//! read-only open fails a write session's listings alone. Fixtures from
//! `fixtures/gen_unloaded_headers.py`, and `gen_kept_dataset_reads.py` for an
//! old-format modification time that does not decode, which libhdf5 1.14.6
//! loads and 2.0 does not (`H5O__chunk_deserialize` decodes it from 2.0).

use rust_hdf5::swmr::SwmrFileReader;
use rust_hdf5::{H5File, Hdf5Error};

const HEADERS: &str = "tests/fixtures/unloaded_headers.h5";
const WRITE: &str = "tests/fixtures/unloaded_write.h5";
const MTIME: &str = "tests/fixtures/kept_dataset_reads_v1.h5";

fn unsupported<T: std::fmt::Debug>(what: &str, got: rust_hdf5::Result<T>) {
    assert!(
        matches!(got, Err(Hdf5Error::Unsupported(_))),
        "{what}: {got:?}"
    );
}

fn work_copy(fixture: &str, tag: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_unloaded_headers_{tag}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(fixture, &path).unwrap();
    path
}

fn assert_header_case(file: &H5File) {
    unsupported("dataset_names", file.dataset_names());
    unsupported("named_datatype_names", file.named_datatype_names());
    let root = file.root_group();
    assert_eq!(root.dataset_names().unwrap(), ["a"]);
    assert_eq!(root.group_names().unwrap(), ["g"]);
    let g = root.group("g").unwrap();
    assert_eq!(g.link_names().unwrap(), ["hdr_bad", "in"]);
    unsupported("g.dataset_names", g.dataset_names());
    unsupported("g.group_names", g.group_names());
    unsupported("g.named_datatype_names", g.named_datatype_names());
    assert_eq!(
        file.dataset("g/in").unwrap().read_raw::<i64>().unwrap(),
        [0, 1]
    );
    unsupported("g/hdr_bad", file.dataset("g/hdr_bad").map(|_| ()));
}

#[test]
fn a_file_listing_fails_at_a_header_that_does_not_load() {
    assert_header_case(&H5File::open(HEADERS).unwrap());
    let swmr = SwmrFileReader::open(HEADERS).unwrap();
    unsupported("swmr dataset_names", swmr.dataset_names());
    unsupported("swmr group_paths", swmr.group_paths());
    let path = work_copy(HEADERS, "rw");
    let rw = H5File::open_rw(&path).unwrap();
    assert_header_case(&rw);
    rw.close().unwrap();
    std::fs::remove_file(&path).ok();
}

#[test]
fn a_header_that_loads_only_for_reading_fails_a_write_sessions_listing() {
    let ro = H5File::open(WRITE).unwrap();
    assert_eq!(ro.dataset_names().unwrap(), ["a", "unknown_w"]);
    assert_eq!(ro.root_group().dataset_names().unwrap(), ["a", "unknown_w"]);
    let path = work_copy(WRITE, "write");
    let rw = H5File::open_rw(&path).unwrap();
    unsupported("dataset_names", rw.dataset_names());
    unsupported("root dataset_names", rw.root_group().dataset_names());
    assert_eq!(rw.root_group().link_names().unwrap(), ["a", "unknown_w"]);
    assert_eq!(rw.dataset("a").unwrap().read_raw::<i64>().unwrap(), [0, 1]);
    rw.close().unwrap();
    std::fs::remove_file(&path).ok();
}

#[test]
fn a_modification_time_that_does_not_decode_leaves_the_header_loading() {
    let ro = H5File::open(MTIME).unwrap();
    assert_eq!(ro.dataset_names().unwrap(), ["mtime_bad", "plain"]);
    let path = work_copy(MTIME, "mtime");
    let rw = H5File::open_rw(&path).unwrap();
    assert_eq!(rw.dataset_names().unwrap(), ["mtime_bad", "plain"]);
    rw.close().unwrap();
    std::fs::remove_file(&path).ok();
}
