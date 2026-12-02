//! A local heap's free list is checked when the heap is loaded, where
//! `H5HL__hdr_deserialize` and `H5HL__fl_deserialize` check it
//! (H5HLcache.c:189, :232-268), so a group whose heap holds a corrupt list
//! is refused. A cyclic list, on which libhdf5 loops forever, is refused too.

use rust_hdf5::H5File;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/btree_idx_1_6.h5"
);

/// Open the fixture after writing `value` into `field` of the root group's
/// heap: its free-list head, or a field of its first free block.
fn open_err(label: &str, field: Field, value: u64) -> String {
    let mut bytes = std::fs::read(FIXTURE).unwrap();
    assert_eq!((bytes[13], bytes[14]), (8, 8));
    let heap = bytes.windows(4).position(|w| w == b"HEAP").unwrap();
    let le = |b: &[u8], at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap()) as usize;
    let node = le(&bytes, heap + 24) + le(&bytes, heap + 16);
    let at = match field {
        Field::Head => heap + 16,
        Field::Next => node,
        Field::Size => node + 8,
    };
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_local_heap_free_list_{label}_{}.h5",
        std::process::id()
    ));
    std::fs::write(&path, &bytes).unwrap();
    let err = H5File::open(&path)
        .and_then(|f| f.root_group().group_names())
        .err()
        .unwrap()
        .to_string();
    std::fs::remove_file(&path).unwrap();
    err
}

#[derive(Clone, Copy)]
enum Field {
    Head,
    Next,
    Size,
}

#[test]
fn a_corrupt_free_list_refuses_the_group() {
    for (label, field, value, want) in [
        ("head", Field::Head, 256, "bad heap free list"),
        ("size", Field::Size, 256, "bad heap free list"),
        ("next", Field::Next, 0, "free block size is zero?"),
        ("cycle", Field::Next, 32, "bad heap free list: cycle"),
    ] {
        let err = open_err(label, field, value);
        assert!(err.contains(want), "{label}: {err}");
    }
}
