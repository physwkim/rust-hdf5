//! Floats with each normalization and numeric types with padding set to one,
//! made by libhdf5 (`tests/fixtures/gen_float_normalization.py`): they keep
//! both through a read-write session, read as libhdf5 1.14.6 and 2.0 convert
//! them, and a typed write converts to them as libhdf5 does.

use std::path::{Path, PathBuf};

use rust_hdf5::{BitPad, DatatypeMessage, FloatNormalization, H5File};

const FIXTURE: &str = "tests/fixtures/float_normalization.h5";

const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

const FLOATS: [&str; 4] = ["none4", "none8", "padded4", "padded_none4"];

const VALUES: [f64; 16] = [
    1.0,
    -2.5,
    0.15625,
    3.0e30,
    0.0,
    -0.0,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    1.0e-40,
    3.4028235e38,
    1.0e-45,
    -1.0 / 3.0,
    6.0e-39,
    1.0e300,
    1.0e-300,
];

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE)
}

fn scratch(what: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "float_normalization_{what}_{}.h5",
        std::process::id()
    ))
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn check_with_libhdf5(made: &Path) {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for python in PYTHONS {
        if !Path::new(python).exists() {
            eprintln!("skipping {python}: not present");
            continue;
        }
        let out = std::process::Command::new("timeout")
            .args(["60", python, "-I", "gen_float_normalization.py", "check"])
            .arg(made)
            .current_dir(&script)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{python}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn padding_and_normalization_are_kept() {
    let f = H5File::open(fixture()).unwrap();
    for (name, norm, pad) in [
        ("none4", FloatNormalization::None, BitPad::Zero),
        ("none8", FloatNormalization::None, BitPad::Zero),
        ("msbset4", FloatNormalization::MsbSet, BitPad::Zero),
        ("padded4", FloatNormalization::Implied, BitPad::One),
        ("padded_none4", FloatNormalization::None, BitPad::One),
    ] {
        let DatatypeMessage::FloatingPoint {
            normalization,
            lsb_pad,
            msb_pad,
            internal_pad,
            ..
        } = f.dataset(name).unwrap().datatype().unwrap()
        else {
            panic!("{name}: not a float");
        };
        assert_eq!(normalization, norm, "{name}");
        assert_eq!([lsb_pad, msb_pad, internal_pad], [pad; 3], "{name}");
    }
    for name in ["int_pad", "bits_pad"] {
        let (DatatypeMessage::FixedPoint {
            lsb_pad, msb_pad, ..
        }
        | DatatypeMessage::BitField {
            lsb_pad, msb_pad, ..
        }) = f.dataset(name).unwrap().datatype().unwrap()
        else {
            panic!("{name}: not an integer");
        };
        assert_eq!([lsb_pad, msb_pad], [BitPad::One; 2], "{name}");
    }
}

#[test]
fn an_unchanged_read_write_session_keeps_every_byte() {
    let path = scratch("rw");
    std::fs::copy(fixture(), &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    for name in ["none4", "padded_none4", "int_pad", "bits_pad"] {
        f.dataset(name).unwrap().read_raw_bytes().unwrap();
    }
    f.close().unwrap();
    let same = std::fs::read(&path).unwrap() == std::fs::read(fixture()).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(same);
}

/// Adding an attribute to every object rewrites its header, each message
/// encoded again from what the crate decoded.
#[test]
fn rewritten_headers_keep_padding_and_normalization() {
    let path = scratch("touched");
    std::fs::copy(fixture(), &path).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    let one = || 1i32.to_le_bytes().to_vec();
    for name in FLOATS.iter().chain(&["msbset4", "int_pad", "bits_pad"]) {
        let d = f.dataset(name).unwrap();
        d.set_attr_typed("touched", DatatypeMessage::i32_type(), one())
            .unwrap();
    }
    f.set_attr_typed("touched", DatatypeMessage::i32_type(), one())
        .unwrap();
    f.close().unwrap();
    check_with_libhdf5(&path);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn reads_convert_as_libhdf5_does() {
    let f = H5File::open(fixture()).unwrap();
    let mut floats: Vec<String> = FLOATS.iter().map(|n| n.to_string()).collect();
    floats.extend(FLOATS.iter().map(|n| format!("{n}_raw")));
    floats.extend(["msbset4_raw".into(), "msbset4_special".into()]);
    for name in &floats {
        let want = f.dataset(&format!("{name}_f64")).unwrap().read_raw::<f64>();
        let got = f.dataset(name).unwrap().read_numeric_as::<f64>();
        assert_eq!(bits(&got.unwrap()), bits(&want.unwrap()), "{name}");
    }
    for name in FLOATS.iter().chain(&["msbset4"]) {
        let want = f.dataset(name).unwrap().read_raw_bytes().unwrap();
        let attr = f.attr(name).unwrap();
        assert_eq!(attr.read_raw().unwrap(), want, "{name}");
        if *name != "msbset4" {
            let got = attr.read_numeric_as::<f64>().unwrap();
            let want = f.dataset(&format!("{name}_f64")).unwrap().read_raw::<f64>();
            assert_eq!(bits(&got), bits(&want.unwrap()), "attribute {name}");
        }
    }
    for name in ["int_pad", "int_pad_raw"] {
        let want = f.dataset(&format!("{name}_i64")).unwrap().read_raw::<i64>();
        let got = f.dataset(name).unwrap().read_numeric_as::<i64>().unwrap();
        assert_eq!(got, want.unwrap(), "{name}");
    }
    for name in ["bits_pad", "bits_pad_raw"] {
        let want = f.dataset(&format!("{name}_b16")).unwrap().read_raw::<u16>();
        let got = f.dataset(name).unwrap().read_numeric_as::<u16>().unwrap();
        assert_eq!(got, want.unwrap(), "{name}");
    }

    // libhdf5 converts no normalized value of an MSBSET float.
    let err = f.dataset("msbset4").unwrap().read_numeric_as::<f64>();
    assert!(
        err.unwrap_err().to_string().contains("H5T_NORM_MSBSET"),
        "msbset4"
    );
    // A float no Rust float lays out like is converted, never reinterpreted.
    for name in ["none4", "padded4", "msbset4_special"] {
        let err = f.dataset(name).unwrap().read_raw::<f32>().unwrap_err();
        assert!(err.to_string().contains("read_numeric_as"), "{name}: {err}");
    }
    assert!(f.dataset("none8").unwrap().read_raw::<f64>().is_err());
}

#[test]
fn typed_writes_store_what_libhdf5_converts_to() {
    let f = H5File::open(fixture()).unwrap();
    let path = scratch("write");
    let out = H5File::create(&path).unwrap();
    for name in FLOATS.iter().chain(&["msbset4"]) {
        let d = f.dataset(name).unwrap();
        let dt = d.datatype().unwrap();
        let want = d.read_raw_bytes().unwrap();
        let made = if dt.element_size() == 4 {
            let vals: Vec<f32> = VALUES.iter().map(|&v| v as f32).collect();
            let made = out
                .new_dataset::<f32>()
                .shape([vals.len() as u64])
                .datatype(dt)
                .create(name)
                .unwrap();
            made.write_raw(&vals).unwrap();
            made
        } else {
            let made = out
                .new_dataset::<f64>()
                .shape([VALUES.len() as u64])
                .datatype(dt)
                .create(name)
                .unwrap();
            made.write_raw(&VALUES).unwrap();
            made
        };
        assert_eq!(made.read_raw_bytes().unwrap(), want, "{name}");
    }
    out.close().unwrap();
    check_with_libhdf5(&path);
    std::fs::remove_file(&path).unwrap();
}
