//! A virtual dataset whose fill value is undefined leaves an element no
//! mapping places as the read's buffer held it, as libhdf5 1.14.6 and 2.0
//! leave it: the caller's bytes in a buffer the caller gave, zeros in one the
//! read allocates; whole or by selection, beside a source file that is
//! absent, under a printf mapping and under another virtual dataset. A
//! defined fill value still fills (`tests/fixtures/gen_vds_fill_undefined.py`).

use rust_hdf5::swmr::SwmrFileReader;
use rust_hdf5::{FileLocking, H5File};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/vds_fill_undefined.h5"
);

/// Each virtual dataset read, with the hyperslab its `slice_` reads.
const READS: [(&str, u64, u64); 5] = [
    ("whole", 0, 3),
    ("absent", 1, 4),
    ("printf", 1, 4),
    ("nested", 3, 3),
    ("defined", 4, 2),
];

fn want(f: &H5File, name: &str) -> Vec<i32> {
    f.dataset(name)
        .unwrap()
        .read_raw::<u8>()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| i32::from_le_bytes(b))
        .collect()
}

#[test]
fn an_unmapped_element_of_undefined_fill_keeps_the_callers_bytes_as_libhdf5_does() {
    let f = H5File::open(FIXTURE).unwrap();
    for (name, start, count) in READS {
        let ds = f.dataset(name).unwrap();
        let n = ds.shape().unwrap()[0] as usize;
        let mut out = vec![0x7777_7777; n];
        ds.read_raw_into(&mut out).unwrap();
        assert_eq!(out, want(&f, &format!("caller_{name}")), "{name}");

        let mut out = vec![0x7777_7777; count as usize];
        ds.read_slice_into(&mut out, &[start], &[count]).unwrap();
        assert_eq!(out, want(&f, &format!("slice_{name}")), "{name} slice");
    }
}

#[test]
fn an_unmapped_element_of_undefined_fill_is_zero_in_the_reads_own_buffer() {
    let f = H5File::open(FIXTURE).unwrap();
    let mut swmr = SwmrFileReader::open_with_locking(FIXTURE, FileLocking::Disabled).unwrap();
    for (name, start, count) in READS {
        let ds = f.dataset(name).unwrap();
        let zeroed = want(&f, &format!("zeroed_{name}"));
        assert_eq!(ds.read_raw::<i32>().unwrap(), zeroed, "{name}");
        let image: Vec<u8> = zeroed.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(ds.read_raw_bytes().unwrap(), image, "{name} bytes");
        assert_eq!(
            swmr.read_dataset::<i32>(name).unwrap(),
            zeroed,
            "{name} swmr"
        );

        let zslice = want(&f, &format!("zslice_{name}"));
        assert_eq!(
            ds.read_slice::<i32>(&[start], &[count]).unwrap(),
            zslice,
            "{name} slice"
        );
        assert_eq!(
            swmr.read_slice::<i32>(name, &[start], &[count]).unwrap(),
            zslice,
            "{name} swmr slice"
        );
        let n = zeroed.len() as u64;
        assert_eq!(
            ds.read_hyperslab::<i32>(&[0], &[2], &[n.div_ceil(2)], &[1])
                .unwrap(),
            zeroed.iter().step_by(2).copied().collect::<Vec<_>>(),
            "{name} hyperslab"
        );
        let points: Vec<Vec<u64>> = (0..n).rev().map(|i| vec![i]).collect();
        assert_eq!(
            ds.read_points::<i32>(&points).unwrap(),
            zeroed.iter().rev().copied().collect::<Vec<_>>(),
            "{name} points"
        );
    }
}
