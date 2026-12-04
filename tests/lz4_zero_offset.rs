//! A match at offset 0 in an LZ4 stream decodes as zeros, as lz4 1.10.0's
//! `LZ4_decompress_safe` stores them, which hdf5plugin's bitshuffle, Blosc
//! and Blosc2 filters decode with: libhdf5 1.14.6 and 2.0 read these chunks
//! as `ref/<name>` (`fixtures/gen_lz4_zero_offset.py`).
#![cfg(any(feature = "lz4", feature = "blosc"))]

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/lz4_zero_offset.h5";

fn reads_as_ref(names: &[&str]) {
    let file = H5File::open(FIXTURE).unwrap();
    for name in names {
        let reference = file
            .dataset(&format!("ref/{name}"))
            .unwrap()
            .read_raw_bytes()
            .unwrap();
        match file.dataset(name).unwrap().read_raw_bytes() {
            Ok(values) => assert!(values == reference, "{name}: values differ"),
            Err(e) => panic!("{name}: {e}"),
        }
    }
}

#[cfg(feature = "lz4")]
#[test]
fn bitshuffle_lz4_reads_a_zero_offset_as_libhdf5_does() {
    reads_as_ref(&["bshuf_lz4"]);
}

#[cfg(feature = "blosc")]
#[test]
fn blosc_lz4_reads_a_zero_offset_as_libhdf5_does() {
    reads_as_ref(&["blosc_lz4", "blosc_lz4hc", "blosc2_lz4"]);
}
