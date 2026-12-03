//! Every index the format keeps is a tree. A version-2 B-tree node or a
//! fractal heap block that two entries point at is a corrupt file: a full
//! walk refuses it rather than listing its records twice, and a reopen for
//! writing keeps the object it indexes as found instead of rewriting one
//! block as two nodes.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::format::checksum::checksum_metadata;
use rust_hdf5::format::chunk_index::btree_v2::{Bt2Geometry, Bt2Header};
use rust_hdf5::format::fractal_heap::FractalHeapHeader;
use rust_hdf5::format::{BlockReader, FormatContext, FormatResult};
use rust_hdf5::{H5File, LibverBound};

fn tmp(label: &str) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_index_walk_shared_block_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(format!("{label}.h5"))
}

fn cleanup(path: &Path) {
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

const LINK_NAMES: u8 = 5;
const CHUNKS: u8 = 10;

/// A file holding `d`, 400 chunks under a version-2 B-tree index, and `g`,
/// 400 links in dense storage.
fn deep_indexes(label: &str) -> PathBuf {
    let path = tmp(label);
    let file = H5File::options()
        .libver(LibverBound::V110)
        .create(&path)
        .unwrap();
    file.new_dataset::<i8>()
        .shape([20, 20])
        .chunk(&[1, 1])
        .max_shape(&[None, None])
        .create("d")
        .unwrap()
        .write_raw(&(0..400).map(|i| (i % 100) as i8).collect::<Vec<_>>())
        .unwrap();
    let g = file.create_group("g").unwrap();
    for i in 0..400 {
        g.create_soft_link(&format!("x{i:04}"), "/d").unwrap();
    }
    file.close().unwrap();
    path
}

fn patch(path: &Path, f: impl FnOnce(&mut [u8])) {
    let mut bytes = std::fs::read(path).unwrap();
    f(&mut bytes);
    std::fs::write(path, bytes).unwrap();
}

fn ctx() -> FormatContext {
    FormatContext::default_v3()
}

fn reseal(bytes: &mut [u8], start: usize, sum_at: usize) {
    let sum = checksum_metadata(&bytes[start..sum_at]);
    bytes[sum_at..sum_at + 4].copy_from_slice(&sum.to_le_bytes());
}

/// Point the second child of the root of the one version-2 B-tree of
/// `record_type` at the first child's block.
fn share_bt2_child(bytes: &mut [u8], record_type: u8) {
    let headers: Vec<Bt2Header> = bytes
        .windows(4)
        .enumerate()
        .filter(|&(i, w)| w == b"BTHD" && bytes[i + 5] == record_type)
        .map(|(i, _)| Bt2Header::decode(&bytes[i..], &ctx()).unwrap())
        .collect();
    assert_eq!(headers.len(), 1);
    let hdr = &headers[0];
    assert_eq!(
        hdr.depth, 1,
        "the fixture's tree must have a root over leaves"
    );
    let geo = Bt2Geometry::new(hdr.node_size, hdr.record_size, hdr.depth, 8);
    let r = hdr.root_node_addr as usize;
    let children = r + 6 + hdr.num_records_in_root as usize * hdr.record_size as usize;
    let entry = 8 + geo.max_nrec_size as usize;
    bytes.copy_within(children..children + entry, children + entry);
    let sum_at = children + (hdr.num_records_in_root as usize + 1) * entry;
    reseal(bytes, r, sum_at);
}

struct Bytes<'a>(&'a [u8]);

impl BlockReader for Bytes<'_> {
    fn read_block(&mut self, offset: u64, len: u64) -> FormatResult<Vec<u8>> {
        let at = (offset as usize).min(self.0.len());
        Ok(self.0[at..(at + len as usize).min(self.0.len())].to_vec())
    }
}

/// Point the second direct block of the one fractal heap's root indirect
/// block at the first.
fn share_heap_block(bytes: &mut [u8]) {
    let heaps: Vec<usize> = bytes
        .windows(4)
        .enumerate()
        .filter(|&(_, w)| w == b"FRHP")
        .map(|(i, _)| i)
        .collect();
    assert_eq!(heaps.len(), 1);
    let hdr = FractalHeapHeader::read(heaps[0] as u64, &ctx(), &mut Bytes(bytes)).unwrap();
    assert!(
        hdr.curr_root_rows > 0,
        "the fixture's heap must have an indirect root"
    );
    assert!(hdr.io_filters.is_none());
    let r = hdr.table_addr as usize;
    let entries = r + 5 + 8 + hdr.heap_off_size as usize;
    let direct_rows = (hdr.curr_root_rows as usize).min(hdr.max_direct_rows as usize);
    let count = hdr.curr_root_rows as usize * hdr.table_width as usize;
    assert!(direct_rows * hdr.table_width as usize >= 2);
    bytes.copy_within(entries..entries + 8, entries + 8);
    reseal(bytes, r, entries + count * 8);
}

fn assert_reached_twice(err: impl std::fmt::Display) {
    let text = err.to_string();
    assert!(text.contains("reached twice"), "{text}");
}

#[test]
fn a_chunk_index_reopened_for_writing_refuses_a_v2_node_two_parents_share() {
    let path = deep_indexes("bt2_chunks");
    patch(&path, |b| share_bt2_child(b, CHUNKS));
    let read = |path: &Path| {
        H5File::open(path)
            .unwrap()
            .dataset("d")
            .unwrap()
            .read_raw::<i8>()
            .unwrap()
    };
    let before = read(&path);
    let err = H5File::open_rw(&path)
        .and_then(|f| {
            f.dataset_writer("d")?;
            Ok(())
        })
        .unwrap_err();
    assert_reached_twice(err);
    assert_eq!(read(&path), before);
    cleanup(&path);
}

#[test]
fn a_dense_link_listing_refuses_a_v2_node_two_parents_share() {
    let path = deep_indexes("bt2_names");
    patch(&path, |b| share_bt2_child(b, LINK_NAMES));
    let err = H5File::open(&path)
        .and_then(|f| f.root_group().group("g")?.link_names())
        .unwrap_err();
    assert_reached_twice(err);
    let err = H5File::open_rw(&path)
        .and_then(|f| f.root_group().group("g")?.link_names())
        .unwrap_err();
    assert_reached_twice(err);
    cleanup(&path);
}

#[test]
fn a_dense_link_listing_refuses_a_heap_block_two_entries_share() {
    let path = deep_indexes("heap_block");
    patch(&path, share_heap_block);
    let err = H5File::open(&path)
        .and_then(|f| f.root_group().group("g")?.link_names())
        .unwrap_err();
    assert_reached_twice(err);
    let err = H5File::open_rw(&path)
        .and_then(|f| f.root_group().group("g")?.link_names())
        .unwrap_err();
    assert_reached_twice(err);
    cleanup(&path);
}
