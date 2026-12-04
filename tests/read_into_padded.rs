//! A typed read into a caller's buffer of `#[repr(C)]` structs, whose
//! padding holds no value, stores to the bytes it converts and leaves the
//! others as the caller's without reading them; the members match what
//! libhdf5 1.14.6 and 2.0 read into a buffer of 0x77
//! (`tests/fixtures/gen_be_compound.py`, `gen_vds_background.py`,
//! `gen_read_into_padded.py`). Run under Miri with
//! `-Zmiri-recursive-validation -Zmiri-disable-isolation`.

use rust_hdf5::format::messages::datatype::CompoundMember;
use rust_hdf5::{DatatypeMessage, H5File, H5Type};

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn want(f: &H5File, name: &str) -> Vec<u8> {
    f.dataset(name).unwrap().read_raw::<u8>().unwrap()
}

fn at<const N: usize>(image: &[u8], offset: usize) -> [u8; N] {
    image[offset..offset + N].try_into().unwrap()
}

fn compound(size: u32, members: &[(&str, u32, DatatypeMessage)]) -> DatatypeMessage {
    DatatypeMessage::Compound {
        size,
        members: members
            .iter()
            .map(|(name, offset, datatype)| CompoundMember {
                name: (*name).into(),
                offset: *offset,
                datatype: datatype.clone(),
            })
            .collect(),
    }
}

/// `be` of `be_compound.h5` in host order: padding at 4..8 and 23.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
struct Be {
    a: i32,
    b: f64,
    c: u16,
    d: [i16; 2],
    e: u8,
}

unsafe impl H5Type for Be {
    fn hdf5_type() -> DatatypeMessage {
        compound(
            24,
            &[
                ("a", 0, DatatypeMessage::i32_type()),
                ("b", 8, DatatypeMessage::f64_type()),
                ("c", 16, DatatypeMessage::u16_type()),
                (
                    "d",
                    18,
                    DatatypeMessage::Array {
                        dims: vec![2],
                        base: Box::new(DatatypeMessage::i16_type()),
                    },
                ),
                ("e", 22, DatatypeMessage::u8_type()),
            ],
        )
    }
    fn element_size() -> usize {
        24
    }
}

impl Be {
    const CALLER: Be = Be {
        a: 0x7777_7777,
        b: f64::from_bits(0x7777_7777_7777_7777),
        c: 0x7777,
        d: [0x7777; 2],
        e: 0x77,
    };

    fn of(image: &[u8]) -> Vec<Be> {
        image
            .as_chunks::<24>()
            .0
            .iter()
            .map(|e| Be {
                a: i32::from_le_bytes(at(e, 0)),
                b: f64::from_le_bytes(at(e, 8)),
                c: u16::from_le_bytes(at(e, 16)),
                d: [i16::from_le_bytes(at(e, 18)), i16::from_le_bytes(at(e, 20))],
                e: e[22],
            })
            .collect()
    }
}

/// The compound of `vds_background.h5`'s virtual datasets: padding at 4..8
/// and 18..24.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
struct Xyz {
    x: i32,
    y: f64,
    z: i16,
}

unsafe impl H5Type for Xyz {
    fn hdf5_type() -> DatatypeMessage {
        compound(
            24,
            &[
                ("x", 0, DatatypeMessage::i32_type()),
                ("y", 8, DatatypeMessage::f64_type()),
                ("z", 16, DatatypeMessage::i16_type()),
            ],
        )
    }
    fn element_size() -> usize {
        24
    }
}

impl Xyz {
    const CALLER: Xyz = Xyz {
        x: 0x7777_7777,
        y: f64::from_bits(0x7777_7777_7777_7777),
        z: 0x7777,
    };

    fn of(image: &[u8]) -> Vec<Xyz> {
        image
            .as_chunks::<24>()
            .0
            .iter()
            .map(|e| Xyz {
                x: i32::from_le_bytes(at(e, 0)),
                y: f64::from_le_bytes(at(e, 8)),
                z: i16::from_le_bytes(at(e, 16)),
            })
            .collect()
    }
}

/// `sparse` of `read_into_padded.h5`: padding at 4..8.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
struct Xy {
    x: i32,
    y: f64,
}

unsafe impl H5Type for Xy {
    fn hdf5_type() -> DatatypeMessage {
        compound(
            16,
            &[
                ("x", 0, DatatypeMessage::i32_type()),
                ("y", 8, DatatypeMessage::f64_type()),
            ],
        )
    }
    fn element_size() -> usize {
        16
    }
}

impl Xy {
    const CALLER: Xy = Xy {
        x: 0x7777_7777,
        y: f64::from_bits(0x7777_7777_7777_7777),
    };

    fn of(image: &[u8]) -> Vec<Xy> {
        image
            .as_chunks::<16>()
            .0
            .iter()
            .map(|e| Xy {
                x: i32::from_le_bytes(at(e, 0)),
                y: f64::from_le_bytes(at(e, 8)),
            })
            .collect()
    }
}

#[test]
fn a_foreign_order_compound_converts_into_padded_structs() {
    let f = H5File::open(fixture("be_compound.h5")).unwrap();
    let ds = f.dataset("be").unwrap();
    let mut out = vec![Be::CALLER; 4];
    ds.read_raw_into(&mut out).unwrap();
    assert_eq!(out, Be::of(&want(&f, "caller_be")));
    let mut out = vec![Be::CALLER; 2];
    ds.read_slice_into(&mut out, &[1], &[2]).unwrap();
    assert_eq!(out, Be::of(&want(&f, "slice_be")));
}

#[test]
fn a_virtual_compound_reads_into_padded_structs() {
    let f = H5File::open(fixture("vds_background.h5")).unwrap();
    let reads: [(&str, &[u64], &[u64]); 4] = [
        ("whole", &[1], &[2]),
        ("part", &[0], &[3]),
        ("block", &[0, 0], &[4, 3]),
        ("nested", &[3], &[3]),
    ];
    for (name, starts, counts) in reads {
        let ds = f.dataset(name).unwrap();
        let n = ds.shape().unwrap().iter().product::<u64>() as usize;
        let mut out = vec![Xyz::CALLER; n];
        ds.read_raw_into(&mut out).unwrap();
        assert_eq!(out, Xyz::of(&want(&f, &format!("caller_{name}"))), "{name}");
        let mut out = vec![Xyz::CALLER; counts.iter().product::<u64>() as usize];
        ds.read_slice_into(&mut out, starts, counts).unwrap();
        assert_eq!(
            out,
            Xyz::of(&want(&f, &format!("slice_{name}"))),
            "{name} slice"
        );
    }
}

#[test]
fn a_missing_chunk_keeps_the_callers_padded_structs() {
    let f = H5File::open(fixture("read_into_padded.h5")).unwrap();
    let ds = f.dataset("sparse").unwrap();
    let want = Xy::of(&want(&f, "caller_sparse"));
    let mut out = vec![Xy::CALLER; 8];
    ds.read_raw_into(&mut out).unwrap();
    assert_eq!(out, want);
    let mut out = vec![Xy::CALLER; 4];
    ds.read_slice_into(&mut out, &[2], &[4]).unwrap();
    assert_eq!(out, want[2..6]);
}
