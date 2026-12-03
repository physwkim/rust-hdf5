//! IEEE binary16, binary32 and binary64 in either byte order, and a binary32
//! whose pad fields are not the native one's, convert by the path libhdf5
//! 1.14.6 and 2.0 take: a hard cast between native floats, a byte swap
//! between two that differ in byte order alone, `H5T__conv_f_f` otherwise
//! (`tests/fixtures/gen_float_paths.py`).

use rust_hdf5::H5File;

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/float_paths.h5");

const TYPES: [&str; 7] = ["f16", "f16be", "f32", "f32be", "f64", "f64be", "f32pad"];

/// The elements of `got` and `want`, `size` bytes each, that differ.
fn differing(got: &[u8], want: &[u8], size: usize) -> Vec<(usize, Vec<u8>, Vec<u8>)> {
    assert_eq!(got.len(), want.len());
    got.chunks(size)
        .zip(want.chunks(size))
        .enumerate()
        .filter(|(_, (g, w))| g != w)
        .map(|(i, (g, w))| (i, g.to_vec(), w.to_vec()))
        .collect()
}

fn bytes32(v: Vec<f32>) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

fn bytes64(v: Vec<f64>) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

#[test]
fn a_virtual_source_converts_to_the_virtual_type_as_libhdf5_does() {
    let f = H5File::open(FIXTURE).unwrap();
    for s in TYPES {
        for v in TYPES.into_iter().filter(|&v| v != s) {
            let got = f
                .dataset(&format!("{s}_as_{v}"))
                .unwrap()
                .read_raw_bytes()
                .unwrap();
            let want = f
                .dataset(&format!("ref_{s}_as_{v}"))
                .unwrap()
                .read_raw_bytes()
                .unwrap();
            let size = want.len() / 160;
            assert_eq!(differing(&got, &want, size), [], "{s} as {v}");
        }
    }
}

#[test]
fn a_typed_read_converts_to_the_native_float_as_libhdf5_does() {
    let f = H5File::open(FIXTURE).unwrap();
    for s in TYPES {
        let ds = f.dataset(&format!("src_{s}")).unwrap();
        let attr = ds.attr("a").unwrap();
        let want = |m: &str| {
            f.dataset(&format!("typed_{s}_{m}"))
                .unwrap()
                .read_raw_bytes()
                .unwrap()
        };
        let want64 = want("f64");
        let got = bytes64(ds.read_numeric_as::<f64>().unwrap());
        assert_eq!(differing(&got, &want64, 8), [], "{s} as f64");
        let got = bytes64(attr.read_numeric_as::<f64>().unwrap());
        assert_eq!(differing(&got, &want64, 8), [], "attribute {s} as f64");
        if !s.starts_with("f64") {
            let want32 = want("f32");
            let got = bytes32(ds.read_numeric_as::<f32>().unwrap());
            assert_eq!(differing(&got, &want32, 4), [], "{s} as f32");
            let got = bytes32(attr.read_numeric_as::<f32>().unwrap());
            assert_eq!(differing(&got, &want32, 4), [], "attribute {s} as f32");
        }
    }
}
