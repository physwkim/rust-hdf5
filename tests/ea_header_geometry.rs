//! An extensible array keeps the geometry its header records, which
//! `H5EA_open` reads in place of the layout message's creation parameters,
//! so a layout whose parameters differ still reads and writes as libhdf5
//! does.

use std::path::{Path, PathBuf};

use rust_hdf5::format::checksum::checksum_metadata;
use rust_hdf5::H5File;

fn path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_ea_header_geometry_{tag}_{}.h5",
        std::process::id()
    ))
}

fn refresh_ohdr_checksum(bytes: &mut [u8], at: usize) {
    let ohdr = bytes[..at]
        .windows(4)
        .rposition(|w| w == b"OHDR")
        .expect("an OHDR before the patched bytes");
    let flags = bytes[ohdr + 5];
    let mut p = ohdr + 6;
    if flags & 0x20 != 0 {
        p += 16;
    }
    if flags & 0x10 != 0 {
        p += 4;
    }
    let width = 1usize << (flags & 3);
    let mut chunk0 = 0u64;
    for i in 0..width {
        chunk0 |= (bytes[p + i] as u64) << (8 * i);
    }
    p += width;
    let end = p + chunk0 as usize;
    let sum = checksum_metadata(&bytes[ohdr..end]);
    bytes[end..end + 4].copy_from_slice(&sum.to_le_bytes());
}

fn values() -> Vec<u8> {
    (0..200u8).map(|i| i.wrapping_mul(7) | 1).collect()
}

/// 200 one-element chunks under the default geometry, whose layout message
/// then has its parameter at `offset` set to `value`.
fn write_with_layout_parameter(p: &Path, offset: usize, value: u8) {
    let f = H5File::create(p).unwrap();
    f.new_dataset::<u8>()
        .shape([200usize])
        .chunk(&[1])
        .max_shape(&[None])
        .create("d")
        .unwrap()
        .write_raw(&values())
        .unwrap();
    f.close().unwrap();

    let mut b = std::fs::read(p).unwrap();
    let params = [4u8, 32, 4, 4, 16, 10];
    let at: Vec<usize> = b
        .windows(params.len())
        .enumerate()
        .filter(|(_, w)| *w == params)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(at.len(), 1, "layout parameters found at {at:?}");
    b[at[0] + offset] = value;
    refresh_ohdr_checksum(&mut b, at[0]);
    std::fs::write(p, b).unwrap();
}

#[test]
fn the_header_geometry_reads_and_writes() {
    for (name, offset, value) in [
        ("max_nelmts_bits", 1, 40),
        ("idx_blk_elmts", 2, 8),
        ("sup_blk_min_data_ptrs", 3, 8),
        ("data_blk_min_elmts", 4, 8),
        ("max_dblk_page_nelmts_bits", 5, 2),
    ] {
        let p = path(name);
        write_with_layout_parameter(&p, offset, value);

        let f = H5File::open(&p).unwrap();
        assert_eq!(
            f.dataset("d").unwrap().read_raw::<u8>().unwrap(),
            values(),
            "{name}"
        );
        drop(f);

        let f = H5File::open_rw(&p).unwrap();
        f.dataset_writer("d")
            .unwrap()
            .write_chunk(150, &[0])
            .unwrap();
        f.close().unwrap();

        let mut want = values();
        want[150] = 0;
        let f = H5File::open(&p).unwrap();
        assert_eq!(
            f.dataset("d").unwrap().read_raw::<u8>().unwrap(),
            want,
            "{name}"
        );
        drop(f);
        std::fs::remove_file(&p).ok();
    }
}
