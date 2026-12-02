//! An extensible-array header without its index block, which libhdf5
//! creates on the array's first set, reopens for writing: the first write
//! creates the block, and deleting the dataset frees only what exists.

use std::path::{Path, PathBuf};

use rust_hdf5::format::checksum::checksum_metadata;
use rust_hdf5::H5File;

fn path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_ea_without_index_block_{tag}_{}.h5",
        std::process::id()
    ))
}

/// An unlimited `u8` dataset of four one-element chunks, deflated when
/// `filtered`, whose index header names no index block. The header exists
/// once a chunk is stored, so the chunks are written before the patch.
fn write_without_index_block(p: &Path, filtered: bool) {
    let f = H5File::create(p).unwrap();
    let b = f
        .new_dataset::<u8>()
        .shape([4usize])
        .chunk(&[1])
        .max_shape(&[None]);
    let b = if filtered { b.deflate(1) } else { b };
    b.create("d").unwrap().write_raw(&[0u8; 4]).unwrap();
    f.close().unwrap();

    let mut b = std::fs::read(p).unwrap();
    let h = b.windows(4).position(|w| w == b"EAHD").unwrap();
    b[h + 60..h + 68].fill(0xff);
    let c = checksum_metadata(&b[h..h + 68]);
    b[h + 68..h + 72].copy_from_slice(&c.to_le_bytes());
    std::fs::write(p, b).unwrap();
}

#[test]
#[cfg(feature = "deflate")]
fn the_first_write_creates_the_index_block() {
    for filtered in [false, true] {
        let p = path(&format!("write_{filtered}"));
        write_without_index_block(&p, filtered);

        let f = H5File::open_rw(&p).unwrap();
        f.dataset_writer("d")
            .unwrap()
            .write_raw(&[1u8, 2, 3, 4])
            .unwrap();
        f.close().unwrap();

        let f = H5File::open(&p).unwrap();
        assert_eq!(
            f.dataset("d").unwrap().read_raw::<u8>().unwrap(),
            [1, 2, 3, 4],
            "filtered {filtered}"
        );
        drop(f);
        std::fs::remove_file(&p).ok();
    }
}

#[test]
fn deleting_the_dataset_frees_no_index_block() {
    let p = path("delete");
    write_without_index_block(&p, false);

    let f = H5File::open_rw(&p).unwrap();
    f.delete_dataset("d").unwrap();
    for i in 0..8u8 {
        f.new_dataset::<u8>()
            .shape([2usize])
            .create(&format!("e{i}"))
            .unwrap()
            .write_raw(&[i, i])
            .unwrap();
    }
    f.close().unwrap();

    let f = H5File::open(&p).unwrap();
    for i in 0..8u8 {
        let d = f.dataset(&format!("e{i}")).unwrap();
        assert_eq!(d.read_raw::<u8>().unwrap(), [i, i]);
    }
    drop(f);
    std::fs::remove_file(&p).ok();
}
