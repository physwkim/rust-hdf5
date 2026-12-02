//! An extensible array whose geometry asks for a block larger than memory
//! can hold refuses the write that needs it, as libhdf5 does, instead of
//! aborting the process, and the file stays writable and readable.

use std::path::PathBuf;

use rust_hdf5::format::checksum::checksum_metadata;
use rust_hdf5::H5File;

fn path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_ea_block_alloc_{tag}_{}.h5",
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

/// An unlimited `u8` dataset of four one-element chunks whose index counts
/// elements in 62 bits with two-element data block pages, so that the
/// super block for chunk `2^62 - 12` carries a 2^58-byte page bitmap. Its
/// index block is left for the first write to create, at the new geometry;
/// the header exists once a chunk is stored, so they are written first.
#[test]
fn a_block_larger_than_memory_is_refused() {
    let p = path("sblk");
    let f = H5File::create(&p).unwrap();
    f.new_dataset::<u8>()
        .shape([4u64])
        .chunk(&[1])
        .max_shape(&[None])
        .create("d")
        .unwrap()
        .write_raw(&[0u8; 4])
        .unwrap();
    f.close().unwrap();

    let mut b = std::fs::read(&p).unwrap();
    let params = [4u8, 32, 4, 4, 16, 10];
    let at: Vec<usize> = b
        .windows(params.len())
        .enumerate()
        .filter(|(_, w)| *w == params)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(at.len(), 1, "layout parameters found at {at:?}");
    b[at[0] + 1] = 62;
    b[at[0] + 5] = 1;
    refresh_ohdr_checksum(&mut b, at[0]);
    let h = b.windows(4).position(|w| w == b"EAHD").unwrap();
    b[h + 7] = 62;
    b[h + 11] = 1;
    b[h + 60..h + 68].fill(0xff);
    let c = checksum_metadata(&b[h..h + 68]);
    b[h + 68..h + 72].copy_from_slice(&c.to_le_bytes());
    std::fs::write(&p, b).unwrap();

    let far = (1u64 << 62) - 12;
    let f = H5File::open_rw(&p).unwrap();
    let ds = f.dataset_writer("d").unwrap();
    ds.extend(&[(far + 1)]).unwrap();
    let err = ds.write_chunk(far, &[7]).unwrap_err().to_string();
    assert!(
        err.contains("cannot allocate an extensible array super block"),
        "{err}"
    );
    ds.write_chunk(1, &[5]).unwrap();
    drop(ds);
    f.close().unwrap();

    let f = H5File::open(&p).unwrap();
    let d = f.dataset("d").unwrap();
    assert_eq!(d.shape().unwrap(), [far + 1]);
    assert_eq!(d.read_slice::<u8>(&[0], &[4]).unwrap(), [0, 5, 0, 0]);
    assert_eq!(d.read_slice::<u8>(&[far], &[1]).unwrap(), [0]);
    drop(f);
    std::fs::remove_file(&p).ok();
}
