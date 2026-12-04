//! A BloscLZ stream that ends on a match does not decode, as c-blosc's
//! `blosclz_decompress` will not: libhdf5 1.14.6 and 2.0 fail `*_end` and
//! read each `*_ctl`, the same bytes ending on a literal, as `ref/<case>`
//! (`fixtures/gen_blosclz_match_at_end.py`).
#![cfg(feature = "blosc")]

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/blosclz_match_at_end.h5";

#[test]
fn blosclz_refuses_a_stream_ending_on_a_match_as_libhdf5_does() {
    let file = H5File::open(FIXTURE).unwrap();
    for case in ["near", "far"] {
        let reference = file
            .dataset(&format!("ref/{case}"))
            .unwrap()
            .read_raw_bytes()
            .unwrap();
        let control = file.dataset(&format!("{case}_ctl")).unwrap();
        match control.read_raw_bytes() {
            Ok(values) => assert!(values == reference, "{case}_ctl: values differ"),
            Err(e) => panic!("{case}_ctl: {e}"),
        }
        let end = file.dataset(&format!("{case}_end")).unwrap();
        assert!(end.read_raw_bytes().is_err(), "{case}_end read");
    }
}
