//! The layout decode refuses the chunk-index creation parameters
//! `H5O__layout_decode` refuses, and a read-write open keeps such a dataset
//! by its bytes.

use std::path::PathBuf;

use rust_hdf5::format::checksum::checksum_metadata;
use rust_hdf5::H5File;

fn path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_layout_index_params_{tag}_{}.h5",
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

/// Where the layout message naming the index header `sig` carries its
/// address, found by the index type byte `params + 1` bytes before it; the
/// parameters sit between the two.
fn index_address_at(b: &[u8], sig: &[u8; 4], index_type: u8, params: usize) -> usize {
    let header = b.windows(4).position(|w| w == sig).unwrap() as u64;
    let at: Vec<usize> = (params + 1..b.len() - 8)
        .filter(|&i| b[i - params - 1] == index_type && b[i..i + 8] == header.to_le_bytes())
        .collect();
    assert_eq!(at.len(), 1, "address found at {at:?}");
    at[0]
}

#[test]
fn a_layout_parameter_libhdf5_refuses_is_refused() {
    for (tag, fixed, back, value, reason) in [
        (
            "fa_page",
            true,
            1,
            0,
            "fixed-array layout parameter is zero",
        ),
        ("bt2_split0", false, 2, 0, "split/merge percent 0/"),
        ("bt2_split101", false, 2, 101, "split/merge percent 101/"),
        ("bt2_merge0", false, 1, 0, "/0 is outside"),
    ] {
        let p = path(tag);
        let f = H5File::create(&p).unwrap();
        let b = f.new_dataset::<u8>().shape([8usize, 1]).chunk(&[1, 1]);
        let b = if fixed { b } else { b.max_shape(&[None, None]) };
        b.create("d").unwrap().write_raw(&[1u8; 8]).unwrap();
        f.close().unwrap();

        let mut b = std::fs::read(&p).unwrap();
        let at = if fixed {
            index_address_at(&b, b"FAHD", 3, 1)
        } else {
            index_address_at(&b, b"BTHD", 5, 6)
        } - back;
        b[at] = value;
        refresh_ohdr_checksum(&mut b, at);
        std::fs::write(&p, b).unwrap();

        let before = std::fs::read(&p).unwrap();
        let f = H5File::open_rw(&p).unwrap();
        let err = f.dataset_writer("d").err().unwrap().to_string();
        assert!(
            err.contains("kept exactly as it found it") && err.contains(reason),
            "{tag}: {err}"
        );
        f.close().unwrap();
        assert!(before == std::fs::read(&p).unwrap(), "{tag}");

        let f = H5File::open(&p).unwrap();
        let err = f.dataset("d").and_then(|d| d.read_raw::<u8>()).unwrap_err();
        assert!(err.to_string().contains(reason), "{tag}: {err}");
        drop(f);
        std::fs::remove_file(&p).ok();
    }
}
