//! A native integer converts to native binary16 and back as libhdf5 1.14.6
//! and 2.0, both built with `_Float16`, convert it on their hard paths,
//! through a virtual dataset and through a typed write; where C leaves the
//! conversion undefined the value saturates (`tests/fixtures/gen_f16_int.py`).

use rust_hdf5::{DatatypeMessage, H5File, H5Type};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/f16_int.h5");

const INTS: [&str; 8] = ["i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"];

#[derive(Clone, Copy)]
#[repr(transparent)]
struct F16(u16);

unsafe impl H5Type for F16 {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::f16_type()
    }
    fn element_size() -> usize {
        2
    }
}

/// Calls `$f::<T>($args)` with `T` the integer type named `$name`.
macro_rules! with_int {
    ($name:expr, $f:ident($($arg:expr),*)) => {
        match $name {
            "i8" => $f::<i8>($($arg),*),
            "u8" => $f::<u8>($($arg),*),
            "i16" => $f::<i16>($($arg),*),
            "u16" => $f::<u16>($($arg),*),
            "i32" => $f::<i32>($($arg),*),
            "u32" => $f::<u32>($($arg),*),
            "i64" => $f::<i64>($($arg),*),
            "u64" => $f::<u64>($($arg),*),
            i => panic!("no integer type {i}"),
        }
    };
}

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_f16_int_{name}_{}.h5",
        std::process::id()
    ))
}

fn bytes(f: &H5File, name: &str) -> Vec<u8> {
    f.dataset(name).unwrap().read_raw_bytes().unwrap()
}

/// `vals` written over a new dataset `w_<dst>` of `dst`'s datatype.
fn write<T: H5Type>(fx: &H5File, out: &H5File, dst: &str, vals: &[T]) {
    let dt = fx.dataset(dst).unwrap().datatype().unwrap();
    out.new_dataset::<T>()
        .datatype(dt)
        .shape([vals.len() as u64])
        .create(&format!("w_{dst}"))
        .unwrap()
        .write_raw(vals)
        .unwrap_or_else(|e| panic!("{dst}: {e}"));
}

/// `src_<I>` written as `T` into an f16 dataset, and `src_f16_<I>` written as
/// f16 into a dataset of `I`.
fn write_int<T: H5Type>(fx: &H5File, out: &H5File, i: &str) {
    let ints = fx
        .dataset(&format!("src_{i}"))
        .unwrap()
        .read_raw::<T>()
        .unwrap();
    write(fx, out, &format!("{i}_as_f16"), &ints);
    let halves: Vec<F16> = fx
        .dataset(&format!("src_f16_{i}"))
        .unwrap()
        .read_raw::<u16>()
        .unwrap()
        .into_iter()
        .map(F16)
        .collect();
    write(fx, out, &format!("f16_as_{i}"), &halves);
}

#[test]
fn a_virtual_source_converts_between_native_integer_and_f16_as_libhdf5_does() {
    let f = H5File::open(FIXTURE).unwrap();
    for i in INTS {
        for name in [format!("{i}_as_f16"), format!("f16_as_{i}")] {
            assert_eq!(
                bytes(&f, &name),
                bytes(&f, &format!("ref_{name}")),
                "{name}"
            );
        }
    }
}

#[test]
fn a_typed_write_converts_between_native_integer_and_f16_as_libhdf5_does() {
    let fx = H5File::open(FIXTURE).unwrap();
    let path = tmp("writes");
    let out = H5File::create(&path).unwrap();
    for i in INTS {
        with_int!(i, write_int(&fx, &out, i));
    }
    out.close().unwrap();
    let out = H5File::open(&path).unwrap();
    for i in INTS {
        for name in [format!("w_{i}_as_f16"), format!("w_f16_as_{i}")] {
            assert_eq!(bytes(&out, &name), bytes(&fx, &name), "{name}");
        }
    }
    std::fs::remove_file(&path).ok();
}

fn edge<T: H5Type + Copy + PartialEq + std::fmt::Debug + Bounded>(f: &H5File, i: &str) {
    let halves = f
        .dataset(&format!("edge_f16_{i}"))
        .unwrap()
        .read_raw::<u16>()
        .unwrap();
    let got = f
        .dataset(&format!("edge_f16_as_{i}"))
        .unwrap()
        .read_raw::<T>()
        .unwrap();
    let want: Vec<T> = halves
        .iter()
        .map(|&h| {
            let (sign, nan) = (h & 0x8000 != 0, h & 0x7c00 == 0x7c00 && h & 0x3ff != 0);
            match (nan, sign) {
                (true, _) => T::ZERO,
                (false, false) => T::MAX,
                (false, true) => T::MIN,
            }
        })
        .collect();
    assert_eq!(got, want, "{i}: {halves:04x?}");
}

trait Bounded {
    const MIN: Self;
    const MAX: Self;
    const ZERO: Self;
}

macro_rules! bounded {
    ($($t:ty),*) => {$(
        impl Bounded for $t {
            const MIN: Self = <$t>::MIN;
            const MAX: Self = <$t>::MAX;
            const ZERO: Self = 0;
        }
    )*};
}
bounded!(i8, u8, i16, u16, i32, u32, i64, u64);

/// A NaN, an infinity, a negative into an unsigned type converted unchecked,
/// or 32768 into a short: C leaves each undefined, and x86 builds of libhdf5
/// return what the instruction leaves, such as `INT_MIN` for a NaN into an
/// int. This crate saturates them instead, NaN to 0, a deliberate difference.
#[test]
fn an_f16_whose_integer_c_leaves_undefined_saturates() {
    let f = H5File::open(FIXTURE).unwrap();
    for i in INTS {
        with_int!(i, edge(&f, i));
    }
}
