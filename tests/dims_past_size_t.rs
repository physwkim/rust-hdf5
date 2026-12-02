//! Rows and chunk sizes past a 32-bit `size_t` that index no memory are kept
//! as the file's u64 counts, so an append or create lands where it does on a
//! 64-bit target instead of at its rows modulo 2^32, or failing after writing.

use rust_hdf5::{FilterPipeline, H5File};

const FAR: u64 = (1 << 32) + 2;

fn temp(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_dims_past_size_t_{tag}_{}.h5",
        std::process::id()
    ))
}

#[test]
fn an_append_past_four_gib_rows_lands_at_its_rows() {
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
    ds.append(&[1u8, 2, 3, 4, 5]).unwrap();
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    let ds = f.dataset("x").unwrap();
    assert_eq!(ds.shape().unwrap(), [FAR + 5]);
    assert_eq!(ds.read_slice::<u8>(&[FAR], &[5]).unwrap(), [1, 2, 3, 4, 5]);
    assert_eq!(ds.read_slice::<u8>(&[0], &[8]).unwrap(), [0; 8]);
    std::fs::remove_file(&path).ok();
}

#[test]
fn a_vlen_string_append_past_four_gib_rows_lands_at_its_rows() {
    let path = temp("vlen_append");
    let f = H5File::create(&path).unwrap();
    f.create_appendable_vlen_dataset("s", 4, None).unwrap();
    f.dataset("s").unwrap().extend(&[FAR]).unwrap();
    f.append_vlen_strings("s", &["a", "b", "c", "d", "e"])
        .unwrap();
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    let ds = f.dataset("s").unwrap();
    assert_eq!(ds.shape().unwrap(), [FAR + 5]);
    assert!(ds.read_chunk_raw_at(&[0]).is_err());
    // A vlen reference starts with its string's length: "a" and "b" are the
    // last two rows of the chunk FAR falls in, after two never written.
    let (raw, _) = ds.read_chunk_raw_at(&[FAR / 4]).unwrap();
    let lens: Vec<u32> = raw
        .chunks(16)
        .map(|r| u32::from_le_bytes(r[..4].try_into().unwrap()))
        .collect();
    assert_eq!(lens, [0, 0, 1, 1]);
    std::fs::remove_file(&path).ok();
}

/// A chunk of 2^28 vlen references is 4 GiB, which 1.14.6 refuses to create
/// (`H5D__chunk_set_sizes`) and 2.0 creates only as a version-5 layout
/// message 1.14.6 cannot open; the file closes without it.
#[test]
fn an_empty_vlen_string_dataset_with_a_four_gib_chunk_is_refused() {
    let path = temp("vlen_chunk");
    let f = H5File::create(&path).unwrap();
    let err = f
        .write_vlen_strings_compressed("v", &[], 1 << 28, FilterPipeline::deflate(1))
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("chunk size must be < 4GB"), "{err}");
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    assert!(f.dataset("v").is_err());
    std::fs::remove_file(&path).ok();
}

/// A band chunk of 2^32 rows is refused as it is created, as 1.14.6's
/// `H5Pset_chunk` refuses it, so no chunk the writer makes is past a 32-bit
/// `size_t`.
#[test]
fn a_band_chunk_of_2_pow_32_rows_is_refused_at_create() {
    let path = temp("band");
    let mut w = rust_hdf5::swmr::SwmrFileWriter::create(&path).unwrap();
    let err = w
        .create_streaming_dataset_chunked::<u8>("c", &[1], &[1 << 32, 1])
        .unwrap_err()
        .to_string();
    assert!(err.contains("less than 2^32"), "{err}");
    w.close().unwrap();
    std::fs::remove_file(&path).ok();
}
