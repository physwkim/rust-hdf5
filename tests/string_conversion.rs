//! A fixed string converts to a fixed string of another size or padding as
//! libhdf5 1.14.6 and 2.0 convert it with `H5T__conv_s_s`, alone and as a
//! compound member or array element, through a virtual dataset and through
//! a typed write, and an ASCII string and a UTF-8 one are refused
//! (`tests/fixtures/gen_string_conversion.py`).

use rust_hdf5::format::messages::datatype::CompoundMember;
use rust_hdf5::{DatatypeMessage, H5File, H5Type};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/string_conversion.h5"
);

const PAIRS: [(&str, &str); 10] = [
    ("nt5", "nt3"),
    ("nt5", "np8"),
    ("nt5", "sp8"),
    ("sp6", "nt4"),
    ("sp6", "np6"),
    ("np4", "sp2"),
    ("u_nt5", "u_sp7"),
    ("u_nt5", "u_nt3"),
    ("c_str", "c_str2"),
    ("a_np3", "a_sp5"),
];

/// A fixed string of `size` bytes, null-terminated (0), null-padded (1) or
/// space-padded (2), in ASCII (0) or UTF-8 (1).
fn string(size: u32, padding: u8, charset: u8) -> DatatypeMessage {
    DatatypeMessage::FixedString {
        size,
        padding,
        charset,
    }
}

/// A memory type whose value is the image of `$size` bytes of `$type`.
macro_rules! image_type {
    ($name:ident, $size:literal, $type:expr) => {
        #[derive(Clone, Copy)]
        #[repr(transparent)]
        struct $name([u8; $size]);

        unsafe impl H5Type for $name {
            fn hdf5_type() -> DatatypeMessage {
                $type
            }
            fn element_size() -> usize {
                $size
            }
        }
    };
}

image_type!(Nt5, 5, string(5, 0, 0));
image_type!(Sp6, 6, string(6, 2, 0));
image_type!(Np4, 4, string(4, 1, 0));
image_type!(UNt5, 5, string(5, 0, 1));
image_type!(
    CStr,
    12,
    DatatypeMessage::Compound {
        size: 12,
        members: vec![
            CompoundMember {
                name: "s".into(),
                offset: 0,
                datatype: string(5, 0, 0),
            },
            CompoundMember {
                name: "i".into(),
                offset: 8,
                datatype: DatatypeMessage::i32_type(),
            },
        ],
    }
);
image_type!(
    ANp3,
    6,
    DatatypeMessage::Array {
        dims: vec![2],
        base: Box::new(string(3, 1, 0)),
    }
);

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_string_conversion_{name}_{}.h5",
        std::process::id()
    ))
}

fn bytes(fx: &H5File, name: &str) -> Vec<u8> {
    fx.dataset(name).unwrap().read_raw::<u8>().unwrap()
}

/// The datasets of `tests/fixtures`' `w_` and `s_` made by this crate:
/// `bg_<D>` written as bytes, then `vals_<S>` as `T` over all of it, or over
/// its elements from 2 on.
fn write_case<T: H5Type>(fx: &H5File, out: &H5File, (s, d): (&str, &str)) -> rust_hdf5::Result<()> {
    let vals: Vec<T> = bytes(fx, &format!("vals_{s}"))
        .chunks_exact(T::element_size())
        // Safety: `T` is a `repr(transparent)` image of `T::element_size()`
        // bytes.
        .map(|e| unsafe { std::ptr::read_unaligned(e.as_ptr().cast::<T>()) })
        .collect();
    let dt = fx.dataset(&format!("{s}_as_{d}"))?.datatype()?;
    let bg = bytes(fx, &format!("bg_{d}"));
    let n = vals.len() as u64;
    let new = |name: String| {
        let ds = out
            .new_dataset::<T>()
            .datatype(dt.clone())
            .shape([n])
            .create(&name)?;
        ds.write_raw_bytes(&bg)?;
        Ok::<_, rust_hdf5::Hdf5Error>(ds)
    };
    new(format!("w_{s}_as_{d}"))?.write_raw(&vals)?;
    new(format!("s_{s}_as_{d}"))?.write_slice(&[2], &[n - 2], &vals[2..])
}

fn write_pair(fx: &H5File, out: &H5File, pair: (&str, &str)) -> rust_hdf5::Result<()> {
    match pair.0 {
        "nt5" => write_case::<Nt5>(fx, out, pair),
        "sp6" => write_case::<Sp6>(fx, out, pair),
        "np4" => write_case::<Np4>(fx, out, pair),
        "u_nt5" => write_case::<UNt5>(fx, out, pair),
        "c_str" => write_case::<CStr>(fx, out, pair),
        "a_np3" => write_case::<ANp3>(fx, out, pair),
        s => panic!("no memory type {s}"),
    }
}

#[test]
fn a_virtual_source_converts_to_the_virtual_string_as_libhdf5_does() {
    let f = H5File::open(FIXTURE).unwrap();
    for (s, d) in PAIRS {
        let got = f.dataset(&format!("{s}_as_{d}")).unwrap();
        let want = f.dataset(&format!("ref_{s}_as_{d}")).unwrap();
        assert_eq!(
            got.read_raw_bytes().unwrap(),
            want.read_raw_bytes().unwrap(),
            "{s} as {d}"
        );
    }
}

#[test]
fn a_typed_write_converts_into_the_stored_string_as_libhdf5_does() {
    let fx = H5File::open(FIXTURE).unwrap();
    let path = tmp("writes");
    let out = H5File::create(&path).unwrap();
    for pair in PAIRS {
        write_pair(&fx, &out, pair).unwrap_or_else(|e| panic!("{pair:?}: {e}"));
    }
    out.close().unwrap();
    let out = H5File::open(&path).unwrap();
    for (s, d) in PAIRS {
        for p in ["w", "s"] {
            let name = format!("{p}_{s}_as_{d}");
            assert_eq!(
                out.dataset(&name).unwrap().read_raw_bytes().unwrap(),
                fx.dataset(&name).unwrap().read_raw_bytes().unwrap(),
                "{name}"
            );
        }
    }
    std::fs::remove_file(&path).ok();
}

/// An ASCII string converted to a UTF-8 one, or back, is refused, as in
/// libhdf5.
#[test]
fn a_string_of_another_character_set_is_refused() {
    let fx = H5File::open(FIXTURE).unwrap();
    let path = tmp("refused");
    let out = H5File::create(&path).unwrap();
    for pair in [("nt5", "u_nt5"), ("u_nt5", "nt5")] {
        let err = fx
            .dataset(&format!("{}_as_{}", pair.0, pair.1))
            .unwrap()
            .read_raw_bytes()
            .unwrap_err();
        assert!(err.to_string().contains("no conversion"), "{pair:?}: {err}");
        let err = write_pair(&fx, &out, pair).unwrap_err();
        assert!(err.to_string().contains("no conversion"), "{pair:?}: {err}");
    }
    drop(out);
    std::fs::remove_file(&path).ok();
}
