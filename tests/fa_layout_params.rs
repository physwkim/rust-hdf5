//! A reopened fixed array rewrites its layout message with the creation
//! parameters it found there, not this writer's defaults.

use std::path::PathBuf;

use rust_hdf5::format::checksum::checksum_metadata;
use rust_hdf5::H5File;

fn path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_fa_layout_params_{tag}_{}.h5",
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

/// The page-bits byte of the fixed-array layout message naming the header
/// at `header`: index type 3, the byte, then the header address.
fn page_bits_at(b: &[u8], header: u64) -> usize {
    let at: Vec<usize> = (0..b.len() - 10)
        .filter(|&i| b[i] == 3 && b[i + 2..i + 10] == header.to_le_bytes())
        .collect();
    assert_eq!(at.len(), 1, "layout found at {at:?}");
    at[0] + 1
}

#[test]
fn a_reopened_fixed_array_keeps_its_layout_parameters() {
    let p = path("page_bits");
    let f = H5File::create(&p).unwrap();
    f.new_dataset::<u8>()
        .shape([8usize])
        .chunk(&[1])
        .create("d")
        .unwrap()
        .write_raw(&[1u8; 8])
        .unwrap();
    f.close().unwrap();

    let mut b = std::fs::read(&p).unwrap();
    let header = b.windows(4).position(|w| w == b"FAHD").unwrap() as u64;
    let at = page_bits_at(&b, header);
    b[at] = 8;
    refresh_ohdr_checksum(&mut b, at);
    std::fs::write(&p, b).unwrap();

    let f = H5File::open_rw(&p).unwrap();
    f.dataset_writer("d").unwrap().write_chunk(3, &[9]).unwrap();
    f.close().unwrap();

    let b = std::fs::read(&p).unwrap();
    assert_eq!(b[page_bits_at(&b, header)], 8);
    let f = H5File::open(&p).unwrap();
    assert_eq!(
        f.dataset("d").unwrap().read_raw::<u8>().unwrap(),
        [1, 1, 1, 9, 1, 1, 1, 1]
    );
    drop(f);
    std::fs::remove_file(&p).ok();
}
