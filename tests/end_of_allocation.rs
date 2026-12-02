//! The superblock's end of allocation binds an open as `H5F__super_read`
//! binds it (H5Fsuper.c:475-478, :560-577): a file shorter than the stored
//! end is refused, with the end taken from where the superblock was found,
//! except under SWMR read of a version-3 superblock. Under every open, a
//! metadata object loaded before its size is known is held to that end
//! (`H5C__verify_len_eoa`, H5Centry.c:949-988).

use std::path::{Path, PathBuf};

use rust_hdf5::format::checksum::checksum_metadata;
use rust_hdf5::swmr::SwmrFileReader;
use rust_hdf5::{H5File, H5FileOptions, LibverBound};

const V0_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/btree_idx_1_6.h5"
);

fn tmp(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_end_of_allocation_{label}_{}.h5",
        std::process::id()
    ))
}

/// The bytes of a file `options` creates holding `c`, 64 contiguous bytes.
fn created(label: &str, options: H5FileOptions) -> Vec<u8> {
    let path = tmp(label);
    let file = options.create(&path).unwrap();
    file.new_dataset::<u8>()
        .shape([64])
        .create("c")
        .unwrap()
        .write_raw(&[0xC1u8; 64])
        .unwrap();
    file.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    bytes
}

/// Rewrite the stored end of file of the superblock at `sb`, resealing a
/// version-2/3 superblock's checksum.
fn with_stored_eof(mut bytes: Vec<u8>, sb: usize, eof: u64) -> Vec<u8> {
    let version = bytes[sb + 8];
    let at = sb + if version == 0 { 40 } else { 28 };
    bytes[at..at + 8].copy_from_slice(&eof.to_le_bytes());
    if version >= 2 {
        let sum = checksum_metadata(&bytes[sb..sb + 44]);
        bytes[sb + 44..sb + 48].copy_from_slice(&sum.to_le_bytes());
    }
    bytes
}

fn written(label: &str, bytes: &[u8]) -> PathBuf {
    let path = tmp(label);
    std::fs::write(&path, bytes).unwrap();
    path
}

fn open_err(path: &Path) -> String {
    H5File::open(path).err().unwrap().to_string()
}

fn open_rw_err(path: &Path) -> String {
    H5File::open_rw(path).err().unwrap().to_string()
}

fn swmr_err(path: &Path) -> String {
    SwmrFileReader::open(path).err().unwrap().to_string()
}

fn truncated(eof: u64, base: u64, stored: u64) -> String {
    format!("truncated file: eof = {eof}, sblock->base_addr = {base}, stored_eof = {stored}")
}

#[test]
fn a_file_one_byte_short_is_refused_by_every_open() {
    let bytes = created("short", H5File::options());
    let len = bytes.len() as u64;
    let path = written("short", &bytes[..bytes.len() - 1]);
    let want = truncated(len - 1, 0, len);
    assert!(open_err(&path).contains(&want), "{}", open_err(&path));
    assert!(open_rw_err(&path).contains(&want), "{}", open_rw_err(&path));
    std::fs::remove_file(&path).unwrap();

    let fixture = std::fs::read(V0_FIXTURE).unwrap();
    assert_eq!(fixture[8], 0);
    let len = fixture.len() as u64;
    let path = written("short_v0", &fixture[..fixture.len() - 1]);
    let want = truncated(len - 1, 0, len);
    assert!(open_err(&path).contains(&want), "{}", open_err(&path));
    assert!(open_rw_err(&path).contains(&want), "{}", open_rw_err(&path));
    assert!(swmr_err(&path).contains(&want), "{}", swmr_err(&path));
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn the_end_of_file_is_counted_from_where_the_superblock_was_found() {
    let bytes = created("userblock", H5File::options().userblock(512));
    let len = bytes.len() as u64;
    let path = written("userblock", &bytes[..bytes.len() - 1]);
    assert!(
        open_err(&path).contains(&truncated(len - 1 - 512, 512, len)),
        "{}",
        open_err(&path)
    );
    std::fs::remove_file(&path).unwrap();

    // Prepending bytes moves the superblock without rewriting its stored end,
    // which is then shifted by the distance the superblock moved.
    let bytes = created("shifted", H5File::options());
    let len = bytes.len() as u64;
    let mut shifted = vec![0u8; 512];
    shifted.extend_from_slice(&bytes);
    let path = written("shifted", &shifted);
    assert_eq!(
        H5File::open(&path)
            .unwrap()
            .dataset("c")
            .unwrap()
            .read_raw::<u8>()
            .unwrap(),
        [0xC1u8; 64]
    );
    std::fs::write(&path, &shifted[..shifted.len() - 1]).unwrap();
    assert!(
        open_err(&path).contains(&truncated(len - 1, 512, len + 512)),
        "{}",
        open_err(&path)
    );
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn swmr_read_skips_the_check_only_for_a_version_3_superblock() {
    let bytes = created("raised", H5File::options().libver(LibverBound::V110));
    assert_eq!(bytes[8], 3);
    let len = bytes.len() as u64;
    let path = written("raised", &with_stored_eof(bytes, 0, len + 4096));
    let want = truncated(len, 0, len + 4096);
    assert!(open_err(&path).contains(&want), "{}", open_err(&path));
    assert!(open_rw_err(&path).contains(&want), "{}", open_rw_err(&path));
    let mut reader = SwmrFileReader::open(&path).unwrap();
    assert_eq!(reader.read_dataset_raw("c").unwrap(), [0xC1u8; 64]);
    drop(reader);
    std::fs::remove_file(&path).unwrap();

    let fixture = std::fs::read(V0_FIXTURE).unwrap();
    let len = fixture.len() as u64;
    let path = written("raised_v0", &with_stored_eof(fixture, 0, len + 1));
    let want = truncated(len, 0, len + 1);
    assert!(swmr_err(&path).contains(&want), "{}", swmr_err(&path));
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn an_object_header_past_the_end_of_allocation_is_refused_under_swmr_too() {
    let bytes = created("lowered", H5File::options().libver(LibverBound::V110));
    let len = bytes.len() as u64;
    let path = written("lowered", &with_stored_eof(bytes, 0, len - 1));
    for err in [open_err(&path), swmr_err(&path)] {
        assert!(err.contains("actual len exceeds EOA"), "{err}");
        assert!(err.contains(&format!("eoa = {}", len - 1)), "{err}");
    }
    std::fs::remove_file(&path).unwrap();
}

/// Move the one chunked dataset's fixed-array header to 8 bytes before the
/// end of the file, resealing the object header that holds its address.
fn with_index_header_at_the_end(mut bytes: Vec<u8>) -> (Vec<u8>, u64) {
    let find = |b: &[u8], pat: &[u8]| b.windows(pat.len()).position(|w| w == pat);
    let from = find(&bytes, b"FAHD").unwrap() as u64;
    let to = bytes.len() as u64 - 8;
    let mut heads: Vec<usize> = (0..bytes.len() - 4)
        .filter(|&i| &bytes[i..i + 4] == b"OHDR")
        .collect();
    heads.push(bytes.len());
    for w in heads.windows(2) {
        let (s, e) = (w[0], w[1]);
        assert_eq!(
            checksum_metadata(&bytes[s..e - 4]).to_le_bytes(),
            bytes[e - 4..e]
        );
        if let Some(j) = find(&bytes[s..e], &from.to_le_bytes()) {
            bytes[s + j..s + j + 8].copy_from_slice(&to.to_le_bytes());
            let sum = checksum_metadata(&bytes[s..e - 4]);
            bytes[e - 4..e].copy_from_slice(&sum.to_le_bytes());
            return (bytes, to);
        }
    }
    panic!("no object header holds the index address");
}

#[test]
fn a_chunk_index_header_crossing_the_end_of_allocation_is_refused() {
    let path = tmp("index");
    let file = H5File::options().create(&path).unwrap();
    file.new_dataset::<u8>()
        .shape([64])
        .chunk(&[16])
        .create("k")
        .unwrap()
        .write_raw(&[0xC2u8; 64])
        .unwrap();
    file.close().unwrap();
    let (bytes, at) = with_index_header_at_the_end(std::fs::read(&path).unwrap());
    std::fs::write(&path, &bytes).unwrap();
    let err = H5File::open(&path)
        .and_then(|f| f.dataset("k")?.read_raw::<u8>())
        .err()
        .unwrap()
        .to_string();
    let want = format!(
        "addr overflow, addr = {at}, size = 28, eoa = {}",
        bytes.len()
    );
    assert!(err.contains(&want), "{err}");
    std::fs::remove_file(&path).unwrap();
}
