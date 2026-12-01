//! A continuation message names the chunk an object header goes on in, and
//! `H5O__cont_decode` refuses one whose size is 0, whose address is undefined,
//! or whose address plus size overflows; libhdf5 also fails one at address 0,
//! the superblock. Skipping such a message instead opens the object without
//! the messages that chunk held.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::format::checksum::checksum_metadata;
use rust_hdf5::format::messages::MSG_OBJ_HEADER_CONTINUATION;
use rust_hdf5::format::object_header::ObjectHeader;
use rust_hdf5::format::superblock::SuperblockV2V3;
use rust_hdf5::{DatatypeMessage, H5File};

fn tmp(label: &str) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rust_hdf5_continuation_message_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(format!("{label}.h5"))
}

fn cleanup(path: &Path) {
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// A file whose root group carries six 256-byte attributes, more than its
/// header was sized for, so they spill into a continuation chunk.
fn spilled_root(label: &str) -> PathBuf {
    let path = tmp(label);
    let file = H5File::create(&path).unwrap();
    for i in 0..6u8 {
        let mut text = vec![b'x'; 256];
        text[0] = b'0' + i;
        let dt = DatatypeMessage::FixedString {
            size: 256,
            padding: 0,
            charset: 0,
        };
        file.set_attr_typed(&format!("note{i}"), dt, text).unwrap();
    }
    file.close().unwrap();
    path
}

/// Rewrite the root group's one continuation message to `(addr, len)`, and
/// chunk 0's checksum to match, so only the message is wrong.
fn point_continuation(bytes: &mut [u8], addr: u64, len: u64) {
    let superblock = SuperblockV2V3::decode(bytes).unwrap();
    let at = (superblock.base_address + superblock.root_group_object_header_address) as usize;
    let (header, chunk0_len) = ObjectHeader::decode(&bytes[at..]).unwrap();
    let conts: Vec<_> = header
        .messages
        .iter()
        .filter(|m| m.msg_type == MSG_OBJ_HEADER_CONTINUATION)
        .collect();
    assert_eq!(conts.len(), 1, "continuation messages");
    let chunk0 = at..at + chunk0_len;
    let body = bytes[chunk0.clone()]
        .windows(16)
        .position(|w| w == &conts[0].data[..])
        .unwrap()
        + at;
    bytes[body..body + 8].copy_from_slice(&addr.to_le_bytes());
    bytes[body + 8..body + 16].copy_from_slice(&len.to_le_bytes());
    let sum = checksum_metadata(&bytes[at..chunk0.end - 4]);
    bytes[chunk0.end - 4..chunk0.end].copy_from_slice(&sum.to_le_bytes());
}

fn attr_names(path: &Path) -> Result<Vec<String>, String> {
    let file = H5File::open(path).map_err(|e| e.to_string())?;
    let mut names = file.attr_names().map_err(|e| e.to_string())?;
    names.sort();
    Ok(names)
}

/// Rewrite the continuation message to `(addr, len)` and return the error the
/// root group's attributes then fail with.
fn refused(label: &str, addr: u64, len: u64) -> String {
    let path = spilled_root(label);
    let mut bytes = std::fs::read(&path).unwrap();
    point_continuation(&mut bytes, addr, len);
    std::fs::write(&path, &bytes).unwrap();
    let result = attr_names(&path);
    cleanup(&path);
    match result {
        Ok(names) => panic!("({addr:#x}, {len}) listed {names:?}"),
        Err(text) => text,
    }
}

#[test]
fn an_intact_continuation_is_followed() {
    let path = spilled_root("intact");
    assert_eq!(
        attr_names(&path).unwrap(),
        (0..6).map(|i| format!("note{i}")).collect::<Vec<_>>()
    );
    cleanup(&path);
}

#[test]
fn a_continuation_with_an_undefined_address_is_refused() {
    let text = refused("undefined", u64::MAX, 1536);
    assert!(text.contains("continuation chunk address"), "{text}");
}

#[test]
fn a_continuation_at_the_superblock_is_refused() {
    let text = refused("superblock", 0, 1536);
    assert!(text.contains("continuation chunk address"), "{text}");
}

#[test]
fn a_continuation_of_size_zero_is_refused() {
    let text = refused("size_zero", 4096, 0);
    assert!(text.contains("continuation chunk size is 0"), "{text}");
}

#[test]
fn a_continuation_whose_end_overflows_is_refused() {
    let text = refused("overflow", 4096, u64::MAX - 100);
    assert!(text.contains("overflows"), "{text}");
}
