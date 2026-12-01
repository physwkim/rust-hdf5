//! A filtered chunk index whose element size leaves no room for its address
//! and filter mask, or a chunk-size field wider than 8 bytes, is refused by
//! the reader, and a read-write open keeps the dataset by its bytes with the
//! reader's reason.

#![cfg(feature = "deflate")]

use std::path::PathBuf;

use rust_hdf5::format::checksum::checksum_metadata;
use rust_hdf5::H5File;

fn path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_filtered_element_size_{tag}_{}.h5",
        std::process::id()
    ))
}

/// A deflated dataset whose index header, found by `sig` and checksummed over
/// its first `len` bytes, claims `size`-byte elements.
fn write_with_element_size(p: &PathBuf, unlimited: bool, sig: &[u8; 4], len: usize, size: u8) {
    let f = H5File::create(p).unwrap();
    let b = f.new_dataset::<u8>().shape([8usize]).chunk(&[1]).deflate(1);
    let b = if unlimited { b.max_shape(&[None]) } else { b };
    b.create("d").unwrap().write_raw(&[1u8; 8]).unwrap();
    f.close().unwrap();

    let mut b = std::fs::read(p).unwrap();
    let at = b.windows(4).position(|w| w == sig).unwrap();
    b[at + 6] = size;
    let c = checksum_metadata(&b[at..at + len]);
    b[at + len..at + len + 4].copy_from_slice(&c.to_le_bytes());
    std::fs::write(p, b).unwrap();
}

#[test]
fn a_filtered_element_size_the_reader_refuses_survives_a_read_write_reopen() {
    for (index, unlimited, sig, len) in [
        ("extensible array", true, b"EAHD", 68),
        ("fixed array", false, b"FAHD", 24),
    ] {
        for (size, reason) in [
            (4, "filtered element_size too small"),
            (255, "exceeds 8 bytes"),
        ] {
            let p = path(&format!("{}_{size}", &index[..5]));
            write_with_element_size(&p, unlimited, sig, len, size);

            let f = H5File::open_rw(&p).unwrap();
            let err = f.dataset_writer("d").err().unwrap().to_string();
            assert!(
                err.contains("kept exactly as it found it")
                    && err.contains(index)
                    && err.contains(reason),
                "{err}"
            );
            f.close().unwrap();

            let f = H5File::open(&p).unwrap();
            let err = f.dataset("d").unwrap().read_raw::<u8>().unwrap_err();
            assert!(err.to_string().contains(reason), "{index} {size}: {err}");
            drop(f);
            std::fs::remove_file(&p).ok();
        }
    }
}
