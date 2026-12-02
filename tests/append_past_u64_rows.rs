//! An append whose rows would carry dimension 0 past `hsize_t` is refused
//! before it writes anything, as `H5DOappend` refuses it (H5DO.c:141-144):
//! the writer stays usable and the file closes as it was. libhdf5 1.14.6 and
//! 2.0 both refuse 3 or 5 rows appended to 2^64-3 and keep the extent.

use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::H5File;

const FAR: u64 = u64::MAX - 2;

fn temp(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_append_past_u64_rows_{tag}_{}.h5",
        std::process::id()
    ))
}

fn refused(err: impl std::fmt::Display) {
    let err = err.to_string();
    assert!(err.contains("overflows its size"), "{err}");
}

#[test]
fn an_append_past_u64_rows_is_refused_and_the_writer_goes_on() {
    let path = temp("append");
    let f = H5File::create(&path).unwrap();
    let ds = f
        .new_dataset::<u8>()
        .shape([0u64])
        .chunk(&[4])
        .resizable()
        .create("x")
        .unwrap();
    ds.extend(&[FAR]).unwrap();
    refused(ds.append(&[1u8, 2, 3, 4, 5]).unwrap_err());
    refused(ds.append(&[1u8, 2, 3]).unwrap_err());
    assert_eq!(ds.shape().unwrap(), [FAR]);
    f.close().unwrap();

    // Rank one is not asked for a power of 2 as its extent changes, only as
    // it opens, so the extent stays and the next open refuses it, as
    // libhdf5's does (H5Dint.c:637-641).
    let f = H5File::open(&path).unwrap();
    let err = f.dataset("x").err().unwrap().to_string();
    assert!(err.contains("unable to get the next power of 2"), "{err}");
    std::fs::remove_file(&path).ok();
}

/// Refused before the strings go to the global heap, so the file is byte for
/// byte the one the same writes make without the append.
#[test]
fn a_vlen_string_append_past_u64_rows_is_refused_before_the_heap() {
    let make = |tag: &str, append: bool| {
        let path = temp(tag);
        let f = H5File::create(&path).unwrap();
        f.create_appendable_vlen_dataset("s", 4, None).unwrap();
        f.dataset("s").unwrap().extend(&[FAR]).unwrap();
        if append {
            refused(
                f.append_vlen_strings("s", &["a", "b", "c", "d", "e"])
                    .unwrap_err(),
            );
            assert_eq!(f.dataset("s").unwrap().shape().unwrap(), [FAR]);
        }
        f.close().unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).ok();
        bytes
    };
    assert_eq!(make("vlen_refused", true), make("vlen_none", false));
}

/// A tiled streaming frame's chunks are numbered `frame * tiles ..`: at
/// 2^63 - 1 rows, the most a one-row chunk lets `H5Dset_extent` give
/// (H5Dint.c:3134), three tiles a frame pass a 64-bit chunk index, and the
/// append is refused before its chunks are written.
#[test]
fn a_tiled_streaming_append_past_a_u64_chunk_index_is_refused() {
    const ROWS: u64 = (1 << 63) - 1;
    let path = temp("tiled");
    let mut w = SwmrFileWriter::create(&path).unwrap();
    let d = w
        .create_streaming_dataset_tiled::<u8>("f", &[3], &[1])
        .unwrap();
    w.start_swmr().unwrap();
    w.set_extent(d, &[ROWS, 3]).unwrap();
    let err = w.append_frame(d, &[1, 2, 3]).unwrap_err().to_string();
    assert!(err.contains("run past a 64-bit chunk index"), "{err}");
    w.close().unwrap();

    let f = H5File::open(&path).unwrap();
    assert_eq!(f.dataset("f").unwrap().shape().unwrap(), [ROWS, 3]);
    std::fs::remove_file(&path).ok();
}
