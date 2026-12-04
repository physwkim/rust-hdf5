//! A panic in the caller's own code before an operation reaches the writer
//! leaves the writer whole: a user `H5Type` whose datatype panics is asked for
//! before the file's state is entered, so the file still takes operations and
//! closes finalized. Only a panic inside an operation fails a writer; the
//! unit tests beside `borrow_inner` and `SwmrFileWriter::op_mut` reach one.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;

use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::{DatatypeMessage, H5File, H5Type};

#[derive(Clone, Copy)]
struct NoType;

unsafe impl H5Type for NoType {
    fn hdf5_type() -> DatatypeMessage {
        panic!("NoType has no datatype")
    }
    fn element_size() -> usize {
        0
    }
}

fn temp(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_poisoned_writer_{tag}_{}.h5",
        std::process::id()
    ))
}

#[test]
fn a_type_that_panics_before_the_file_is_entered_fails_nothing() {
    let path = temp("file");
    let f = H5File::create(&path).unwrap();
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = f.write_vlen_numeric::<NoType>("v", &[&[NoType]]);
    }));
    assert!(panicked.is_err());
    let g = f.create_group("g").unwrap();
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = g.write_vlen_numeric::<NoType>("v", &[&[NoType]]);
    }));
    assert!(panicked.is_err());
    f.set_attr_numeric("a", &1i32).unwrap();
    f.close().unwrap();
    let f = H5File::open(&path).unwrap();
    assert_eq!(f.attr("a").unwrap().read_numeric::<i32>().unwrap(), 1);
    std::fs::remove_file(&path).ok();
}

#[test]
fn a_type_that_panics_before_the_stream_is_entered_fails_nothing() {
    let path = temp("stream");
    let mut w = SwmrFileWriter::create(&path).unwrap();
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = w.create_streaming_dataset_chunked::<NoType>("n", &[2], &[2, 2]);
    }));
    assert!(panicked.is_err());
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = w.create_streaming_dataset_tiled::<NoType>("n", &[2], &[2]);
    }));
    assert!(panicked.is_err());
    let d = w.create_streaming_dataset::<i32>("d", &[2]).unwrap();
    w.append_frame(d, &[1, 0, 0, 0, 2, 0, 0, 0]).unwrap();
    w.close().unwrap();
    let f = H5File::open(&path).unwrap();
    assert_eq!(f.dataset("d").unwrap().read_raw::<i32>().unwrap(), [1, 2]);
    std::fs::remove_file(&path).ok();
}
