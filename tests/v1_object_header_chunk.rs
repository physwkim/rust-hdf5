//! A version-1 object header chunk is walked with the checks
//! `H5O__chunk_deserialize` makes (H5Ocache.c:1267-1274, :1505-1509) and
//! the message count `H5O__cache_deserialize` checks (H5Ocache.c:305), so a
//! dataset whose header breaks one is refused, as libhdf5 refuses it.

use rust_hdf5::H5File;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/btree_idx_1_6.h5"
);

const DSET: usize = 976;
const DATASPACE: usize = DSET + 56;
const PAD: usize = DSET + 128;

fn open_err(label: &str, at: usize, value: u32, width: usize) -> String {
    let mut bytes = std::fs::read(FIXTURE).unwrap();
    assert_eq!(&bytes[DSET..DSET + 4], &[1, 0, 6, 0]);
    assert_eq!(&bytes[DATASPACE..DATASPACE + 4], &[1, 0, 16, 0]);
    assert_eq!(&bytes[PAD..PAD + 4], &[0, 0, 136, 0]);
    bytes[at..at + width].copy_from_slice(&value.to_le_bytes()[..width]);
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_v1_object_header_chunk_{label}_{}.h5",
        std::process::id()
    ));
    std::fs::write(&path, &bytes).unwrap();
    let err = H5File::open(&path)
        .and_then(|f| f.dataset("dset"))
        .err()
        .unwrap()
        .to_string();
    std::fs::remove_file(&path).unwrap();
    err
}

#[test]
fn a_v1_header_chunk_is_refused_where_libhdf5_refuses_it() {
    for (label, at, value, width, want) in [
        ("unaligned", DATASPACE + 2, 12, 2, "message not aligned"),
        (
            "gap",
            DSET + 8,
            260,
            4,
            "gap found in early version of file format",
        ),
        ("count", DSET + 2, 5, 2, "bad object header message count"),
        (
            "overrun",
            PAD + 2,
            144,
            2,
            "message size exceeds buffer end",
        ),
    ] {
        let err = open_err(label, at, value, width);
        assert!(err.contains(want), "{label}: {err}");
    }
}
