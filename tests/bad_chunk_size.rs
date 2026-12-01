//! A chunked layout whose trailing element-size dimension disagrees with the
//! datatype is refused as the dataset opens, as libhdf5 2.0 refuses it
//! ("stored datatype size in chunk layout does not match datatype
//! description"), and a read-write open keeps it by its bytes.

use std::path::{Path, PathBuf};

use rust_hdf5::{H5File, LibverBound};

const CHUNK: u32 = 0x00AB_CDEF;

fn path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_bad_chunk_size_{tag}_{}.h5",
        std::process::id()
    ))
}

/// An `i32` dataset whose version-3 layout says its chunk elements are 8
/// bytes.
fn write_mismatched(p: &Path) {
    let f = H5File::options()
        .libver(LibverBound::Earliest)
        .create(p)
        .unwrap();
    f.new_dataset::<i32>()
        .shape([CHUNK as usize])
        .chunk(&[CHUNK as usize])
        .create("dset")
        .unwrap();
    f.close().unwrap();

    let mut bytes = std::fs::read(p).unwrap();
    let mut dims = CHUNK.to_le_bytes().to_vec();
    dims.extend_from_slice(&4u32.to_le_bytes());
    let at: Vec<usize> = bytes
        .windows(dims.len())
        .enumerate()
        .filter(|(_, w)| *w == dims.as_slice())
        .map(|(i, _)| i)
        .collect();
    assert_eq!(at.len(), 1, "chunk dimensions found at {at:?}");
    bytes[at[0] + 4] = 8;
    std::fs::write(p, bytes).unwrap();
}

fn refusal(f: &H5File) -> String {
    match f.dataset("dset") {
        Ok(_) => panic!("a dataset whose chunk element size disagrees opened"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn a_chunk_element_size_other_than_the_datatype_is_refused_at_open() {
    let p = path("read");
    write_mismatched(&p);
    let f = H5File::open(&p).unwrap();
    let err = refusal(&f);
    assert!(err.contains("element-size dimension is 8"), "{err}");
    drop(f);
    std::fs::remove_file(&p).ok();
}

#[test]
fn a_chunk_element_size_other_than_the_datatype_survives_a_read_write_reopen() {
    let p = path("reopen");
    write_mismatched(&p);
    let f = H5File::open_rw(&p).unwrap();
    let err = f.dataset_writer("dset").err().unwrap().to_string();
    assert!(
        err.contains("kept exactly as it found it") && err.contains("element-size dimension"),
        "{err}"
    );
    f.close().unwrap();

    let f = H5File::open(&p).unwrap();
    assert!(refusal(&f).contains("element-size dimension is 8"));
    drop(f);
    std::fs::remove_file(&p).ok();
}
