//! libhdf5 1.14.6 and 2.0 ask `H5VM_power2up` for a power of two at or above
//! a dataset's extent, and have none once it reaches 2^63
//! (H5VMprivate.h:424-426 at eeba6ab8): every current dimension as a
//! dataset is created or opened (`H5D__cache_dataspace_info`,
//! H5Dint.c:637-641), and the whole chunks along each dimension as a chunked
//! dataset of rank above one changes its extent (`H5D__set_extent`,
//! H5Dint.c:3117-3135). Each refusal is "unable to get the next power of 2".

use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::{H5File, Selection};

const FIXTURE: &[u8] = include_bytes!("fixtures/extent_power2up.h5");
const T: u64 = 1 << 63;

fn temp(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_extent_power2up_{tag}_{}.h5",
        std::process::id()
    ))
}

fn refused(err: impl std::fmt::Display) {
    let err = err.to_string();
    assert!(err.contains("unable to get the next power of 2"), "{err}");
}

#[test]
fn a_dataset_of_2_pow_63_rows_does_not_open() {
    let path = temp("read");
    std::fs::write(&path, FIXTURE).unwrap();
    let f = H5File::open(&path).unwrap();
    refused(f.dataset("big").err().unwrap());
    let edge = f.dataset("edge").unwrap();
    assert_eq!(edge.shape().unwrap(), [T - 1]);
    assert_eq!(edge.read_slice::<u8>(&[0], &[4]).unwrap(), [1, 2, 3, 4]);
    assert_eq!(f.dataset("n").unwrap().read_raw::<u8>().unwrap(), [5, 6]);
    std::fs::remove_file(&path).ok();
}

/// The rw reopen keeps "big" as it found it and refuses it by name; the rest
/// of the file is written as usual.
#[test]
fn a_reopen_keeps_a_dataset_of_2_pow_63_rows_and_writes_the_rest() {
    let path = temp("rw");
    std::fs::write(&path, FIXTURE).unwrap();
    let f = H5File::open_rw(&path).unwrap();
    refused(f.dataset("big").err().unwrap());
    f.dataset("n").unwrap().write_raw(&[7u8, 8]).unwrap();
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    refused(f.dataset("big").err().unwrap());
    assert_eq!(f.dataset("n").unwrap().read_raw::<u8>().unwrap(), [7, 8]);
    std::fs::remove_file(&path).ok();
}

/// Rank above one: refused when `new / chunk` reaches 2^63 along a
/// dimension, before the extent moves. Rank one is not asked, so it takes
/// the extent and its next open refuses it, as libhdf5's does; so does a
/// rank-2 extent of 2^64 - 1 rows in chunks of 2, which is 2^63 - 1 whole
/// chunks.
#[test]
fn an_extent_of_2_pow_63_chunks_is_refused_at_rank_above_one() {
    let path = temp("extent");
    let f = H5File::create(&path).unwrap();
    let rows = |name: &str, chunk: u64| {
        f.new_dataset::<u8>()
            .shape([0u64, 2])
            .max_shape(&[None, Some(2)])
            .chunk(&[chunk, 2])
            .create(name)
            .unwrap()
    };
    let one = rows("one", 1);
    refused(one.extend(&[T, 2]).unwrap_err());
    refused(one.set_extent(&[T, 2]).unwrap_err());
    assert_eq!(one.shape().unwrap(), [0, 2]);
    one.extend(&[T - 1, 2]).unwrap();
    let two = rows("two", 2);
    two.extend(&[u64::MAX - 1, 2]).unwrap();
    let flat = f
        .new_dataset::<u8>()
        .shape([0u64])
        .chunk(&[1])
        .resizable()
        .create("flat")
        .unwrap();
    flat.extend(&[T]).unwrap();
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    assert_eq!(f.dataset("one").unwrap().shape().unwrap(), [T - 1, 2]);
    refused(f.dataset("two").err().unwrap());
    refused(f.dataset("flat").err().unwrap());
    std::fs::remove_file(&path).ok();
}

#[test]
fn a_streaming_extent_of_2_pow_63_frames_is_refused() {
    let path = temp("swmr");
    let mut w = SwmrFileWriter::create(&path).unwrap();
    let d = w.create_streaming_dataset::<u8>("f", &[2]).unwrap();
    w.start_swmr().unwrap();
    refused(w.set_extent(d, &[T, 2]).unwrap_err());
    w.append_frame(d, &[1, 2]).unwrap();
    w.close().unwrap();

    let f = H5File::open(&path).unwrap();
    let ds = f.dataset("f").unwrap();
    assert_eq!(ds.read_raw::<u8>().unwrap(), [1, 2]);
    std::fs::remove_file(&path).ok();
}

/// Every creator is refused an extent with a dimension of 2^63 or more,
/// none of its elements included, before it writes anything: the file is
/// byte for byte the one the same writes make without the refused creates.
#[test]
fn a_dataset_of_2_pow_63_rows_is_not_created() {
    let make = |tag: &str, refuse: bool| {
        let path = temp(tag);
        let f = H5File::create(&path).unwrap();
        if refuse {
            let u8s = || f.new_dataset::<u8>();
            refused(u8s().shape([T]).create("contiguous").err().unwrap());
            refused(u8s().shape([T, 0]).create("empty").err().unwrap());
            refused(
                u8s()
                    .shape([T])
                    .chunk(&[1 << 20])
                    .create("c")
                    .err()
                    .unwrap(),
            );
            refused(
                u8s()
                    .shape([2, T])
                    .chunk(&[2, 2])
                    .create("c2")
                    .err()
                    .unwrap(),
            );
            let resizable = u8s().shape([T, 0]).chunk(&[1, 1]).resizable();
            refused(resizable.create("r").err().unwrap());
            let early = u8s().shape([T, 0]).chunk(&[1, 1]).early_allocation();
            refused(early.create("i").err().unwrap());
            refused(u8s().shape([T, 0]).compact().create("k").err().unwrap());
            let ext = u8s().shape([T]).external(&[("raw.bin", 0, u64::MAX)]);
            refused(ext.create("e").err().unwrap());
            let vds = u8s().shape([T]).virtual_mapping(
                Selection::All,
                "src.h5",
                "s",
                [T],
                Selection::All,
            );
            refused(vds.create("v").err().unwrap());
            refused(f.write_vlen_strings_nd("s", &[], &[T, 0]).err().unwrap());
            #[cfg(feature = "deflate")]
            refused(
                u8s()
                    .shape([T, 0])
                    .chunk(&[1, 1])
                    .deflate(4)
                    .create("z")
                    .err()
                    .unwrap(),
            );
        }
        f.new_dataset::<u8>().shape([T - 1]).create("edge").unwrap();
        f.new_dataset::<u8>()
            .shape([2])
            .create("n")
            .unwrap()
            .write_raw(&[5u8, 6])
            .unwrap();
        f.close().unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).ok();
        bytes
    };
    assert_eq!(make("create_refused", true), make("create_none", false));
}
