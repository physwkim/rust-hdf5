//! The fixed array chunk index is sized from its element count: libhdf5
//! creates it with the dataset's first chunk, so a dataset whose data block
//! cannot be built is created and refused at that write, and a header
//! claiming more elements than the file holds is kept by its bytes on a
//! read-write open instead of sizing the rebuild.

use std::path::{Path, PathBuf};

use rust_hdf5::format::checksum::checksum_metadata;
use rust_hdf5::H5File;

fn path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_fixed_array_size_{tag}_{}.h5",
        std::process::id()
    ))
}

#[test]
fn a_fixed_array_too_large_to_build_is_refused_at_its_first_write() {
    let p = path("create");
    let f = H5File::create(&p).unwrap();
    let wide = f
        .new_dataset::<u64>()
        .shape([1usize << 62])
        .chunk(&[1])
        .create("wide")
        .unwrap();
    let err = wide.write_slice(&[0], &[1], &[1u64]).unwrap_err();
    assert!(err.to_string().contains("fixed array"), "{err}");
    let long = f
        .new_dataset::<u8>()
        .shape([1usize << 58])
        .chunk(&[1])
        .create("long")
        .unwrap();
    let err = long.write_slice(&[0], &[1], &[1u8]).unwrap_err();
    assert!(err.to_string().contains("fixed array"), "{err}");
    let filtered = f
        .new_dataset::<u8>()
        .shape([1usize << 59])
        .chunk(&[1])
        .deflate(1)
        .create("filtered")
        .unwrap();
    let err = filtered.write_slice(&[0], &[1], &[1u8]).unwrap_err();
    assert!(err.to_string().contains("fixed array"), "{err}");
    f.new_dataset::<u64>()
        .shape([2])
        .chunk(&[1])
        .create("x")
        .unwrap()
        .write_raw(&[3u64, 4])
        .unwrap();
    f.close().unwrap();

    let f = H5File::open(&p).unwrap();
    assert_eq!(f.dataset("x").unwrap().read_raw::<u64>().unwrap(), [3, 4]);
    assert_eq!(f.dataset("wide").unwrap().shape(), [1usize << 62]);
    drop(f);
    std::fs::remove_file(&p).ok();
}

/// Rewrites the fixed array header's element size and count, and its
/// checksum.
fn claim_elements(p: &Path, element_size: u8, num_elmts: u64) {
    let mut b = std::fs::read(p).unwrap();
    let at = b.windows(4).position(|w| w == b"FAHD").unwrap();
    b[at + 6] = element_size;
    b[at + 8..at + 16].copy_from_slice(&num_elmts.to_le_bytes());
    let end = at + 24;
    let c = checksum_metadata(&b[at..end]);
    b[end..end + 4].copy_from_slice(&c.to_le_bytes());
    std::fs::write(p, b).unwrap();
}

#[test]
fn a_fixed_array_claiming_more_than_the_file_survives_a_read_write_reopen() {
    for (tag, element_size, num_elmts) in [
        ("paged", 8, 1u64 << 62),
        ("max", 8, u64::MAX),
        ("zero_size", 0, u64::MAX),
    ] {
        let p = path(tag);
        let f = H5File::create(&p).unwrap();
        f.new_dataset::<u64>()
            .shape([4096usize])
            .chunk(&[1])
            .create("d")
            .unwrap()
            .write_raw(&vec![7u64; 4096])
            .unwrap();
        f.close().unwrap();
        claim_elements(&p, element_size, num_elmts);

        let f = H5File::open_rw(&p).unwrap();
        let err = f.dataset_writer("d").err().unwrap().to_string();
        assert!(
            err.contains("kept exactly as it found it") && err.contains("fixed array declares"),
            "{err}"
        );
        f.close().unwrap();
        let f = H5File::open(&p).unwrap();
        let err = f.dataset("d").unwrap().read_raw::<u64>().unwrap_err();
        assert!(err.to_string().contains("fixed array declares"), "{err}");
        drop(f);
        std::fs::remove_file(&p).ok();
    }
}
