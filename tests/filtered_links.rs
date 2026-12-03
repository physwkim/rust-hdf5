//! Groups libhdf5 created with a filter pipeline in their gcpl keep their dense
//! links in a filtered fractal heap (`H5G__dense_create`): direct blocks and
//! huge objects are stored deflated, with their stored sizes and filter masks
//! in the parent block or the heap header (`tests/fixtures/gen_filtered_links.c`).
#![cfg(feature = "deflate")]

mod common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::format::fractal_heap::{FractalHeapHeader, HeapFilters};
use rust_hdf5::format::messages::link::{LinkMessage, LinkTarget};
use rust_hdf5::format::messages::link_info::LinkInfoMessage;
use rust_hdf5::format::messages::{MSG_FILTER_PIPELINE, MSG_LINK, MSG_LINK_INFO};
use rust_hdf5::format::object_header::ObjectHeader;
use rust_hdf5::format::superblock::SuperblockV2V3;
use rust_hdf5::format::{BlockReader, FormatContext, FormatResult};
use rust_hdf5::{H5File, LinkClass};

const FIXTURE: &[u8] = include_bytes!("fixtures/filtered_links.h5");

const TEST_PYTHONS: [&str; 2] = [
    "/Users/stevek/mamba/envs/bs2026.1/bin/python",
    "/home/stevek/micromamba/envs/tomo/bin/python",
];

fn python() -> Option<String> {
    let candidates: Vec<String> = match std::env::var("RUST_HDF5_TEST_PYTHON") {
        Ok(p) => vec![p],
        Err(_) => TEST_PYTHONS.iter().map(|p| p.to_string()).collect(),
    };
    let found = candidates.iter().find(|c| Path::new(c).exists()).cloned();
    if found.is_none() {
        eprintln!("skipping h5py cross-check: none of {candidates:?} present");
    }
    found
}

fn fixture_copy(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_filtered_links_{label}_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("f.h5");
    std::fs::write(&path, FIXTURE).unwrap();
    path
}

fn items(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("item_{i:03}")).collect()
}

fn long_target() -> String {
    format!("/{}", "a".repeat(4999))
}

fn assert_fixture_links(f: &H5File, rows: &[String]) {
    let root = f.root_group();
    assert_eq!(
        root.group("one_block").unwrap().link_names().unwrap(),
        items(9)
    );
    assert_eq!(&root.group("rows").unwrap().link_names().unwrap(), rows);
    for (path, value) in [("one_block/item_004", 4), ("rows/item_039", 39)] {
        assert_eq!(f.dataset(path).unwrap().read_raw::<i32>().unwrap(), [value]);
    }
    let huge = root.group("huge").unwrap();
    assert_eq!(huge.link_names().unwrap().len(), 9);
    assert_eq!(
        huge.link_class("long").unwrap(),
        LinkClass::Soft {
            path: long_target()
        }
    );
}

#[test]
fn links_in_filtered_dense_storage_read() {
    let path = fixture_copy("read");
    assert_fixture_links(&H5File::open(&path).unwrap(), &items(40));
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

fn add_item_040(path: &Path) {
    let f = H5File::open_rw(path).unwrap();
    f.root_group()
        .group("rows")
        .unwrap()
        .new_dataset::<i32>()
        .shape([1])
        .create("item_040")
        .unwrap()
        .write_raw(&[40])
        .unwrap();
    f.close().unwrap();
}

struct Bytes<'a>(&'a [u8]);

impl BlockReader for Bytes<'_> {
    fn read_block(&mut self, offset: u64, len: u64) -> FormatResult<Vec<u8>> {
        let start = (offset as usize).min(self.0.len());
        Ok(self.0[start..(start + len as usize).min(self.0.len())].to_vec())
    }
}

/// The link heap of the group at `/name`, and the group's own filter
/// pipeline message, read straight out of the file's bytes.
fn on_disk_link_heap(bytes: &[u8], name: &str) -> (FractalHeapHeader, Vec<u8>) {
    let sb = SuperblockV2V3::decode(bytes).unwrap();
    let ctx = FormatContext {
        sizeof_addr: sb.sizeof_offsets,
        sizeof_size: sb.sizeof_lengths,
    };
    let root = ObjectHeader::decode(&bytes[sb.root_group_object_header_address as usize..])
        .unwrap()
        .0;
    let addr = root
        .messages
        .iter()
        .filter(|m| m.msg_type == MSG_LINK)
        .filter_map(|m| LinkMessage::decode(&m.data, &ctx).ok())
        .find_map(|(l, _)| match l.target {
            LinkTarget::Hard { address } if l.name == name => Some(address),
            _ => None,
        })
        .unwrap();
    let group = ObjectHeader::decode(&bytes[addr as usize..]).unwrap().0;
    let message = |t| group.messages.iter().find(|m| m.msg_type == t).unwrap();
    let linfo = LinkInfoMessage::decode(&message(MSG_LINK_INFO).data, &ctx)
        .unwrap()
        .0;
    let heap =
        FractalHeapHeader::read(linfo.fractal_heap_address, &ctx, &mut Bytes(bytes)).unwrap();
    (heap, message(MSG_FILTER_PIPELINE).data.clone())
}

#[test]
fn a_read_write_session_keeps_filtered_groups_readable() {
    let path = fixture_copy("rw");
    add_item_040(&path);
    assert_fixture_links(&H5File::open(&path).unwrap(), &items(41));

    if let Some(py) = python() {
        if let Some(h5dump) = common::h5_tool("h5dump") {
            let out = std::process::Command::new(h5dump)
                .args(["-H", path.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let script = format!(
            "import h5py\nf = h5py.File(r'{}', 'r')\n\
             assert sorted(f['rows']) == ['item_%03d' % i for i in range(41)]\n\
             assert f['rows/item_040'][0] == 40\n\
             assert f['huge'].get('long', getlink=True).path == '/' + 'a' * 4999\n",
            path.display()
        );
        let out = std::process::Command::new(&py)
            .args(["-c", &script])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

/// `H5G__dense_create` gives a group's link heap the group's own pipeline,
/// so the heaps a rewrite rebuilds are filtered by it as libhdf5's were,
/// "huge"'s long link included. A link into each group is what rebuilds it.
#[test]
fn a_rewritten_link_heap_is_filtered_by_its_groups_pipeline() {
    let path = fixture_copy("pline");
    let f = H5File::open_rw(&path).unwrap();
    for group in ["one_block", "rows", "huge"] {
        f.root_group()
            .group(group)
            .unwrap()
            .new_dataset::<i32>()
            .shape([1])
            .create("added")
            .unwrap()
            .write_raw(&[1])
            .unwrap();
    }
    f.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    for (name, root_direct) in [("one_block", true), ("rows", false), ("huge", true)] {
        let (heap, pline) = on_disk_link_heap(&bytes, name);
        let mut filters = heap.io_filters.clone().expect(name);
        let root_direct_size = std::mem::take(&mut filters.root_direct_size);
        filters.root_filter_mask = 0;
        assert_eq!(filters, HeapFilters::new(pline).unwrap(), "{name}");
        assert_eq!(heap.curr_root_rows == 0, root_direct, "{name}");
        if root_direct {
            assert!(
                root_direct_size > 0 && root_direct_size < heap.start_block_size,
                "{name}: {root_direct_size}"
            );
        }
    }
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}
