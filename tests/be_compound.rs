//! A compound whose members are big-endian reads as libhdf5 1.14.6 and 2.0
//! read it into the compound of its layout with little-endian members,
//! member by member, keeping the bytes of a caller's buffer no member writes
//! and zeroing them in the read's own; a fill value given in that compound
//! is stored as libhdf5 stores it (`tests/fixtures/gen_be_compound.py`).

use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::swmr::{SwmrFileReader, SwmrFileWriter};
use rust_hdf5::{DatatypeMessage, FileLocking, H5File, H5Type};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/be_compound.h5");

/// An element of `N` bytes; its datatype is the one a read names, here only
/// its size, since a typed read reinterprets the host image.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct Element<const N: usize>([u8; N]);

unsafe impl<const N: usize> H5Type for Element<N> {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::Opaque {
            size: N as u32,
            tag: String::new(),
        }
    }
    fn element_size() -> usize {
        N
    }
}

fn image<const N: usize>(elements: &[Element<N>]) -> Vec<u8> {
    elements.iter().flat_map(|e| e.0).collect()
}

fn want(f: &H5File, name: &str) -> Vec<u8> {
    f.dataset(name).unwrap().read_raw::<u8>().unwrap()
}

fn tmp(name: &str) -> std::path::PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "rust_hdf5_be_compound_{name}_{}_{}.h5",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ))
}

fn reads<const N: usize>(name: &str) {
    let f = H5File::open(FIXTURE).unwrap();
    let ds = f.dataset(name).unwrap();
    let fresh = want(&f, &format!("fresh_{name}"));
    let elements = |range: std::ops::Range<usize>| fresh[range.start * N..range.end * N].to_vec();

    assert_eq!(
        image(&ds.read_raw::<Element<N>>().unwrap()),
        fresh,
        "{name}"
    );
    let mut out = vec![Element([0x77; N]); 4];
    ds.read_raw_into(&mut out).unwrap();
    assert_eq!(image(&out), want(&f, &format!("caller_{name}")), "{name}");

    let slice = ds.read_slice::<Element<N>>(&[1], &[2]).unwrap();
    assert_eq!(image(&slice), elements(1..3), "{name} slice");
    let mut out = vec![Element([0x77; N]); 2];
    ds.read_slice_into(&mut out, &[1], &[2]).unwrap();
    assert_eq!(
        image(&out),
        want(&f, &format!("slice_{name}")),
        "{name} slice"
    );
    let strided = ds
        .read_hyperslab::<Element<N>>(&[0], &[2], &[2], &[1])
        .unwrap();
    assert_eq!(
        image(&strided),
        [elements(0..1), elements(2..3)].concat(),
        "{name} hyperslab"
    );
    let points = ds.read_points::<Element<N>>(&[vec![3], vec![0]]).unwrap();
    assert_eq!(
        image(&points),
        [elements(3..4), elements(0..1)].concat(),
        "{name} points"
    );

    let mut r = SwmrFileReader::open_with_locking(FIXTURE, FileLocking::Disabled).unwrap();
    let whole = r.read_dataset::<Element<N>>(name).unwrap();
    assert_eq!(image(&whole), fresh, "{name} swmr");
    let slice = r.read_slice::<Element<N>>(name, &[1], &[2]).unwrap();
    assert_eq!(image(&slice), elements(1..3), "{name} swmr slice");
}

#[test]
fn a_big_endian_compound_reads_member_by_member_as_libhdf5_does() {
    reads::<24>("be");
}

#[test]
fn a_nested_big_endian_compound_reads_member_by_member_as_libhdf5_does() {
    reads::<12>("nested");
}

/// The fill value's host image converts into the stored compound over zeros,
/// so its padding is zero whatever the host image held there.
#[test]
fn a_big_endian_compound_fill_value_is_stored_as_libhdf5_stores_it() {
    let f = H5File::open(FIXTURE).unwrap();
    let datatype = f.dataset("be").unwrap().datatype().unwrap();
    let host = want(&f, "fill_host");
    let fill = want(&f, "fill_be");

    let path = tmp("builder");
    let out = H5File::create(&path).unwrap();
    out.new_dataset::<Element<24>>()
        .datatype(datatype.clone())
        .shape([3])
        .fill_value_bytes(&host)
        .create("filled")
        .unwrap();
    out.close().unwrap();
    let got = H5File::open(&path).unwrap();
    assert_eq!(
        got.dataset("filled").unwrap().read_raw_bytes().unwrap(),
        fill
    );
    std::fs::remove_file(&path).ok();

    let path = tmp("swmr");
    let mut w = SwmrFileWriter::create_with_locking(&path, FileLocking::Disabled).unwrap();
    let ds = w
        .create_grid_dataset_with_datatype("filled", datatype, &[3], &[3])
        .unwrap();
    w.set_dataset_fill_value_bytes(ds, &host).unwrap();
    w.close().unwrap();
    let got = H5File::open(&path).unwrap();
    assert_eq!(
        got.dataset("filled").unwrap().read_raw_bytes().unwrap(),
        fill
    );
    std::fs::remove_file(&path).ok();
}
