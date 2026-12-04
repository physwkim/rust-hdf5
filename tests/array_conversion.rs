//! An array converts to an array of the same dimensions as libhdf5 1.14.6
//! and 2.0 convert it with `H5T__conv_array`, element by element on its
//! base's path, through a virtual dataset and through a typed write, and
//! arrays of other dimensions are refused
//! (`tests/fixtures/gen_array_conversion.py`).

use rust_hdf5::format::messages::datatype::{CompoundMember, EnumMember};
use rust_hdf5::{DatatypeMessage, H5File, H5Type};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/array_conversion.h5"
);

const PAIRS: [(&str, &str); 5] = [
    ("i32_3", "i16be_3"),
    ("f64_2x3", "f32_2x3"),
    ("abc_2", "xyz_2"),
    ("xy_2", "xyz_c2"),
    ("c_arr", "c_arr2"),
];

fn array(dims: &[u32], base: DatatypeMessage) -> DatatypeMessage {
    DatatypeMessage::Array {
        dims: dims.to_vec(),
        base: Box::new(base),
    }
}

fn member(name: &str, offset: u32, datatype: DatatypeMessage) -> CompoundMember {
    CompoundMember {
        name: name.into(),
        offset,
        datatype,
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

image_type!(I32x3, 12, array(&[3], DatatypeMessage::i32_type()));
image_type!(F64x2x3, 48, array(&[2, 3], DatatypeMessage::f64_type()));
image_type!(
    Abc2,
    4,
    array(
        &[2],
        DatatypeMessage::Enum {
            base: Box::new(DatatypeMessage::i16_type()),
            members: [("a", 1i16), ("b", 2), ("c", 3)]
                .map(|(name, value)| EnumMember {
                    name: name.into(),
                    value: value.to_le_bytes().to_vec(),
                })
                .to_vec(),
        }
    )
);
image_type!(
    Xy2,
    32,
    array(
        &[2],
        DatatypeMessage::Compound {
            size: 16,
            members: vec![
                member("x", 0, DatatypeMessage::i32_type()),
                member("y", 8, DatatypeMessage::f64_type()),
            ],
        }
    )
);
image_type!(
    CArr,
    16,
    DatatypeMessage::Compound {
        size: 16,
        members: vec![
            member("v", 0, array(&[3], DatatypeMessage::i32_type())),
            member("w", 12, DatatypeMessage::u8_type()),
        ],
    }
);

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_array_conversion_{name}_{}.h5",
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
        "i32_3" => write_case::<I32x3>(fx, out, pair),
        "f64_2x3" => write_case::<F64x2x3>(fx, out, pair),
        "abc_2" => write_case::<Abc2>(fx, out, pair),
        "xy_2" => write_case::<Xy2>(fx, out, pair),
        "c_arr" => write_case::<CArr>(fx, out, pair),
        s => panic!("no memory type {s}"),
    }
}

#[test]
fn a_virtual_source_converts_to_the_virtual_array_as_libhdf5_does() {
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

/// What a typed write stores for `name`: libhdf5's bytes, except where
/// `H5T__conv_struct`'s subset copy (H5Tconv_compound.c:823-833 at eeba6ab8)
/// carries the caller's `xy` padding, 0xaa, into 4..8 of each `xyz` written.
/// The crate reads no byte `T::hdf5_type()` leaves undescribed, so it stores
/// zeros there.
fn written(fx: &H5File, name: &str) -> Vec<u8> {
    let mut want = fx.dataset(name).unwrap().read_raw_bytes().unwrap();
    if name.ends_with("_xy_2_as_xyz_c2") {
        let from = if name.starts_with("s_") { 2 } else { 0 };
        for xyz in want
            .as_chunks_mut::<48>()
            .0
            .iter_mut()
            .skip(from)
            .flat_map(|e| e.as_chunks_mut::<24>().0)
        {
            assert_eq!(xyz[4..8], [0xaa; 4], "{name}");
            xyz[4..8].fill(0);
        }
    }
    want
}

#[test]
fn a_typed_write_converts_into_the_stored_array_as_libhdf5_does() {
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
                written(&fx, &name),
                "{name}"
            );
        }
    }
    std::fs::remove_file(&path).ok();
}

/// An array converted to one of other dimensions is refused, as in libhdf5,
/// though its elements number the same.
#[test]
fn an_array_of_other_dimensions_is_refused() {
    let fx = H5File::open(FIXTURE).unwrap();
    let path = tmp("refused");
    let out = H5File::create(&path).unwrap();
    for d in ["f64_6", "f64_3x2"] {
        let err = fx
            .dataset(&format!("f64_2x3_as_{d}"))
            .unwrap()
            .read_raw_bytes()
            .unwrap_err();
        assert!(err.to_string().contains("same dimensions"), "{d}: {err}");
        let err = write_pair(&fx, &out, ("f64_2x3", d)).unwrap_err();
        assert!(err.to_string().contains("same dimensions"), "{d}: {err}");
    }
    drop(out);
    std::fs::remove_file(&path).ok();
}
