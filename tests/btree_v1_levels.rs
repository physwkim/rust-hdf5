//! A child of a level-`n` version-1 B-tree node is a level-`n - 1` node
//! (`H5B_find_helper`, `H5B__iterate_helper`, H5B.c). Every walk of a chunk
//! index or a symbol table checks it, so a corrupt level byte or a node that
//! points back at an ancestor fails the walk instead of being read through
//! or silently cut short. A walk of the whole tree also refuses a node two
//! entries share, the one corruption no level byte shows.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::{H5File, LibverBound};

fn tmp(label: &str) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_btree_v1_levels_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(format!("{label}.h5"))
}

fn cleanup(path: &Path) {
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

const CHUNK_NODE: u8 = 1;
const GROUP_NODE: u8 = 0;

/// A classic file holding `d`, 100 one-element chunks under a two-level
/// chunk B-tree, and `g`, 400 links under a two-level symbol-table B-tree.
fn two_level_trees(label: &str) -> PathBuf {
    let path = tmp(label);
    let file = H5File::options()
        .libver(LibverBound::Earliest)
        .create(&path)
        .unwrap();
    file.new_dataset::<i8>()
        .shape([100])
        .chunk(&[1])
        .create("d")
        .unwrap()
        .write_raw(&(0..100).collect::<Vec<i8>>())
        .unwrap();
    let g = file.create_group("g").unwrap();
    for i in 0..400 {
        g.create_soft_link(&format!("x{i:04}"), "/d").unwrap();
    }
    file.close().unwrap();
    path
}

/// Offset of the one level-1 node of `node_type`.
fn root(bytes: &[u8], node_type: u8) -> usize {
    let roots: Vec<usize> = bytes
        .windows(4)
        .enumerate()
        .filter(|&(i, w)| w == b"TREE" && bytes[i + 4] == node_type && bytes[i + 5] == 1)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(roots.len(), 1, "level-1 nodes of type {node_type}");
    roots[0]
}

fn patch(path: &Path, f: impl FnOnce(&mut Vec<u8>)) {
    let mut bytes = std::fs::read(path).unwrap();
    f(&mut bytes);
    std::fs::write(path, bytes).unwrap();
}

/// Mark the root one level higher than it is: its children are leaves.
fn skip_a_level(path: &Path, node_type: u8) {
    patch(path, |b| {
        let r = root(b, node_type);
        b[r + 5] = 2;
    });
}

/// Point the group root's last child back at the root.
fn cycle_group_root(path: &Path) {
    patch(path, |b| {
        let r = root(b, GROUP_NODE);
        let used = u16::from_le_bytes([b[r + 6], b[r + 7]]) as usize;
        // Header 24 bytes, then key, child, key, child, ... with 8-byte keys.
        let at = r + 24 + 8 + (used - 1) * 16;
        b[at..at + 8].copy_from_slice(&(r as u64).to_le_bytes());
    });
}

/// Point child 1 of the node at `node` at child 0's block. `key` is the
/// node's key size: children sit between keys after the 24-byte header.
fn share_first_child(bytes: &mut [u8], node: usize, key: usize) -> u64 {
    let child = |i: usize| node + 24 + key + i * (key + 8);
    let first = u64::from_le_bytes(bytes[child(0)..child(0) + 8].try_into().unwrap());
    bytes[child(1)..child(1) + 8].copy_from_slice(&first.to_le_bytes());
    first
}

/// A rank-1 chunk key: size, filter mask, and two 8-byte offsets.
const CHUNK_KEY: usize = 4 + 4 + 2 * 8;
const GROUP_KEY: usize = 8;

fn assert_reached_twice(err: impl std::fmt::Display) {
    let text = err.to_string();
    assert!(text.contains("reached twice"), "{text}");
}

fn assert_level_error(err: impl std::fmt::Display) {
    let text = err.to_string();
    assert!(text.contains("level"), "{text}");
}

#[test]
fn a_chunk_read_refuses_a_root_whose_children_skip_a_level() {
    let path = two_level_trees("chunk_read");
    skip_a_level(&path, CHUNK_NODE);
    let file = H5File::open(&path).unwrap();
    let err = file.dataset("d").unwrap().read_raw::<i8>().unwrap_err();
    assert_level_error(err);
    drop(file);
    cleanup(&path);
}

#[test]
fn a_chunk_index_reopened_for_writing_refuses_a_skipped_level() {
    let path = two_level_trees("chunk_rw");
    skip_a_level(&path, CHUNK_NODE);
    let err = H5File::open_rw(&path)
        .and_then(|f| f.dataset_writer("d").map(|_| ()))
        .unwrap_err();
    assert_level_error(err);
    cleanup(&path);
}

#[test]
fn a_group_listing_refuses_a_root_whose_children_skip_a_level() {
    let path = two_level_trees("group_read");
    skip_a_level(&path, GROUP_NODE);
    let err = H5File::open(&path)
        .and_then(|f| f.root_group().group("g")?.link_names())
        .unwrap_err();
    assert_level_error(err);
    cleanup(&path);
}

#[test]
fn a_group_listing_refuses_a_node_that_points_at_itself() {
    let path = two_level_trees("group_cycle");
    cycle_group_root(&path);
    let err = H5File::open(&path)
        .and_then(|f| f.root_group().group("g")?.link_names())
        .unwrap_err();
    assert_level_error(err);
    cleanup(&path);
}

#[test]
fn a_group_reopened_for_writing_refuses_a_node_that_points_at_itself() {
    let path = two_level_trees("group_rw");
    cycle_group_root(&path);
    let err = H5File::open_rw(&path)
        .and_then(|f| f.root_group().group("g")?.link_names())
        .unwrap_err();
    assert_level_error(err);
    cleanup(&path);
}

#[test]
fn a_chunk_index_reopened_for_writing_refuses_a_node_two_parents_share() {
    let path = two_level_trees("chunk_shared");
    let mut held = 0;
    patch(&path, |b| {
        let r = root(b, CHUNK_NODE);
        let leaf = share_first_child(b, r, CHUNK_KEY) as usize;
        held = u16::from_le_bytes([b[leaf + 6], b[leaf + 7]]) as usize;
    });
    // A read follows one path to each chunk, as `H5B_find` does: the chunks
    // only the replaced child led to read as fill.
    let file = H5File::open(&path).unwrap();
    let values = file.dataset("d").unwrap().read_raw::<i8>().unwrap();
    assert_eq!(values[..held], (0..held as i8).collect::<Vec<_>>());
    assert_eq!(values[held], 0);
    drop(file);
    let err = H5File::open_rw(&path)
        .and_then(|f| f.dataset_writer("d").map(|_| ()))
        .unwrap_err();
    assert_reached_twice(err);
    cleanup(&path);
}

#[test]
fn a_group_listing_refuses_a_subtree_two_parents_share() {
    let path = two_level_trees("group_shared");
    patch(&path, |b| {
        let r = root(b, GROUP_NODE);
        share_first_child(b, r, GROUP_KEY);
    });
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
fn a_group_listing_refuses_a_symbol_table_node_two_entries_share() {
    let path = two_level_trees("snod_shared");
    patch(&path, |b| {
        let r = root(b, GROUP_NODE);
        let leaf = u64::from_le_bytes(b[r + 32..r + 40].try_into().unwrap()) as usize;
        share_first_child(b, leaf, GROUP_KEY);
    });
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

/// libhdf5 keeps the root of a tree it took every chunk from
/// (`H5B__remove_helper`, H5B.c), and the dataset's header goes on naming it.
#[test]
fn an_empty_root_outlives_a_session() {
    let path = tmp("empty_root");
    let file = H5File::options()
        .libver(LibverBound::Earliest)
        .create(&path)
        .unwrap();
    file.new_dataset::<i32>()
        .shape([8])
        .chunk(&[4])
        .create("d")
        .unwrap()
        .write_raw(&[7; 8])
        .unwrap();
    file.close().unwrap();
    patch(&path, |b| {
        let leaf = |w: &[u8]| w == [b'T', b'R', b'E', b'E', CHUNK_NODE, 0];
        let root = b.windows(6).position(leaf).unwrap();
        b[root + 6..root + 8].fill(0);
    });

    let file = H5File::open_rw(&path).unwrap();
    let e = file.new_dataset::<i32>().shape([2]).create("e").unwrap();
    e.write_raw(&[5, 6]).unwrap();
    file.close().unwrap();
    let read = || {
        let d = H5File::open(&path).unwrap().dataset("d").unwrap();
        d.read_raw::<i32>().unwrap()
    };
    assert_eq!(read(), [0; 8]);
    let file = H5File::open_rw(&path).unwrap();
    let d = file.dataset("d").unwrap();
    d.write_raw(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    file.close().unwrap();
    assert_eq!(read(), [1, 2, 3, 4, 5, 6, 7, 8]);
    cleanup(&path);
}
