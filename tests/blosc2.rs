//! hdf5plugin's Blosc2 filter wrote each dataset of `fixtures/blosc2.h5`
//! (`fixtures/gen_blosc2.py`) next to `ref/<name>`, the same values stored
//! with gzip; both libhdf5 1.14.6 and 2.0 read each pair as equal.
#![cfg(all(feature = "blosc", feature = "deflate", feature = "zstd"))]

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/blosc2.h5";

#[test]
fn blosc2_reads_what_hdf5plugin_wrote() {
    let file = H5File::open(FIXTURE).unwrap();
    let names = file.root_group().dataset_names().unwrap();
    assert_eq!(names.len(), 42);
    for name in names {
        let ours = file
            .dataset(&name)
            .unwrap()
            .read_raw_bytes()
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let reference = file
            .dataset(&format!("ref/{name}"))
            .unwrap()
            .read_raw_bytes()
            .unwrap();
        assert!(ours == reference, "{name}");
    }
}

/// Frames that c-blosc2 2.21.2 writes and hdf5plugin's filter reads
/// (`fixtures/gen_blosc2_frames.py`): B2ND arrays of edge and padded chunks
/// and blocks under delta and shuffle, 900 chunks behind compressed offsets,
/// one chunk of 3-byte rows compressed and stored, one decoded straight into
/// the array, and a plain frame, of which the filter reads chunk 0.
#[test]
fn blosc2_reads_multi_chunk_frames() {
    let file = H5File::open("tests/fixtures/blosc2_frames.h5").unwrap();
    for name in [
        "multi_b2nd_delta",
        "multi_b2nd_shuffle",
        "multi_b2nd_many",
        "multi_plain",
        "rows_b2nd",
        "rows_b2nd_stored",
        "whole_b2nd_delta",
    ] {
        let ours = file
            .dataset(name)
            .unwrap()
            .read_raw_bytes()
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let reference = file
            .dataset(&format!("ref/{name}"))
            .unwrap()
            .read_raw_bytes()
            .unwrap();
        assert!(ours == reference, "{name}");
    }
}
