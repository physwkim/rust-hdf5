//! A chunk past 4 GiB is created by neither libhdf5 at a bound 1.14.6 reads:
//! 1.14.6 refuses a chunk dimension of 2^32, a chunk of 2^32 elements
//! (`H5Pset_chunk`, hdf5_1.14.6 H5Pdcpl.c:1933-1941) and one of more than
//! 0xffffffff bytes (`H5D__chunk_set_sizes`, H5Dchunk.c:796-798); 2.0
//! creates one only at the V200 bound, as a version-5 layout message 1.14.6
//! does not open (H5Dchunk.c:915-923 at eeba6ab8). The writer refuses it as
//! 1.14.6 does. Opening one is 2.0's behaviour: `chunk_past_4gib.h5`, made
//! by 2.0, opens.

use rust_hdf5::H5File;

const FIXTURE: &[u8] = include_bytes!("fixtures/chunk_past_4gib.h5");

fn temp(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_chunk_past_4gib_{tag}_{}.h5",
        std::process::id()
    ))
}

fn says(err: impl std::fmt::Display, what: &str) {
    let err = err.to_string();
    assert!(err.contains(what), "{err}");
}

/// Refused before anything is written: the file is byte for byte the one
/// the same writes make without the refused creates.
#[test]
fn a_chunk_past_4_gib_is_not_created() {
    let make = |tag: &str, refuse: bool| {
        let path = temp(tag);
        let f = H5File::create(&path).unwrap();
        if refuse {
            let err = f
                .new_dataset::<u8>()
                .shape([1u64 << 33])
                .chunk(&[1 << 32])
                .resizable()
                .create("dim32")
                .err()
                .unwrap();
            says(err, "all chunk dimensions must be less than 2^32");
            let err = f
                .new_dataset::<u8>()
                .shape([65536u64, 65537])
                .chunk(&[65536, 65537])
                .create("elems32")
                .err()
                .unwrap();
            says(err, "number of elements in chunk must be < 4GB");
            let err = f
                .new_dataset::<u32>()
                .shape([1u64 << 30])
                .chunk(&[1 << 30])
                .resizable()
                .create("bytes4g")
                .err()
                .unwrap();
            says(err, "chunk size must be < 4GB");
        }
        f.new_dataset::<u8>()
            .shape([u32::MAX as u64])
            .chunk(&[u32::MAX as u64])
            .resizable()
            .create("edge")
            .unwrap();
        f.close().unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).ok();
        bytes
    };
    assert_eq!(make("refused", true), make("none", false));
}

#[test]
fn a_chunk_past_4_gib_written_by_2_0_opens() {
    let path = temp("open");
    std::fs::write(&path, FIXTURE).unwrap();
    let check = |f: &H5File| {
        for (name, chunk) in [
            ("dim32", vec![1u64 << 32]),
            ("elems32", vec![65536, 65537]),
            ("bytes4g", vec![1 << 30]),
            ("edge", vec![u32::MAX as u64]),
        ] {
            assert_eq!(f.dataset(name).unwrap().chunk_dims(), Some(chunk), "{name}");
        }
    };
    check(&H5File::open(&path).unwrap());
    let f = H5File::open_rw(&path).unwrap();
    check(&f);
    f.close().unwrap();
    check(&H5File::open(&path).unwrap());
    std::fs::remove_file(&path).ok();
}
