//! A SWMR flush writes a dataset header back over the chunk 0 a reader
//! found, and what no longer fits it into a continuation block written
//! before the chunk naming it, as `H5O__alloc_chunk` (H5Oalloc.c:845 at
//! 1.14.6) grows a header under SWMR: a first hard link made while
//! streaming adds a reference-count message, and a header libhdf5 spread
//! over four blocks is rewritten into two. A live h5py reader and one after
//! close read both. Fixture from `fixtures/gen_swmr_header_blocks.py`.

pub mod common;

use std::path::{Path, PathBuf};

use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::FileLocking;

/// Checks `argv[1]`'s dataset `argv[2]`: `argv[3]` rows of four bytes, row
/// `i` all `i + 1`, a reference count of `argv[4]` and `argv[5]` attributes,
/// through a live SWMR handle when `argv[6]` is `1`.
const CHECK: &str = r#"
import sys, h5py, numpy as np
path, name, rows, rc, nattrs, live = sys.argv[1:7]
want = np.repeat(np.arange(1, int(rows) + 1, dtype='u1'), 4).reshape(-1, 4)
with h5py.File(path, 'r', swmr=live == '1') as f:
    d = f[name]
    assert d.shape == want.shape, d.shape
    assert np.array_equal(d[...], want), d[...]
    assert h5py.h5o.get_info(d.id).rc == int(rc), h5py.h5o.get_info(d.id).rc
    assert len(d.attrs) == int(nattrs), list(d.attrs)
"#;

fn tmp(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_swmr_header_rewrite_{label}_{}.h5",
        std::process::id()
    ))
}

fn check(path: &Path, name: &str, rows: u8, rc: u32, nattrs: usize, live: bool) {
    for py in common::pythons("the h5py checks") {
        common::run_python(&py, |c| {
            c.arg("-c")
                .arg(CHECK)
                .arg(path)
                .arg(name)
                .args([rows.to_string(), rc.to_string(), nattrs.to_string()])
                .arg(if live { "1" } else { "0" })
        });
    }
}

#[test]
fn a_first_hard_link_made_while_streaming_reaches_the_header() {
    let path = tmp("link");
    let mut w = SwmrFileWriter::create_with_locking(&path, FileLocking::Disabled).unwrap();
    let frames = w.create_streaming_dataset::<u8>("frames", &[4]).unwrap();
    w.start_swmr().unwrap();
    w.append_frame(frames, &[1; 4]).unwrap();
    w.flush().unwrap();
    w.create_hard_link("/", "alias", "frames").unwrap();
    w.append_frame(frames, &[2; 4]).unwrap();
    w.flush().unwrap();
    check(&path, "frames", 2, 2, 0, true);
    w.append_frame(frames, &[3; 4]).unwrap();
    w.flush().unwrap();
    check(&path, "frames", 3, 2, 0, true);
    w.close().unwrap();
    check(&path, "alias", 3, 2, 0, false);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_header_libhdf5_spread_over_four_blocks_takes_appends() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/swmr_header_blocks.h5");
    let path = tmp("blocks");
    std::fs::copy(fixture, &path).unwrap();
    let mut w = SwmrFileWriter::open_append_with_locking(&path, FileLocking::Disabled).unwrap();
    let data = w.dataset_index("data").unwrap().unwrap();
    w.start_swmr().unwrap();
    w.append_frame(data, &[1; 4]).unwrap();
    w.flush().unwrap();
    check(&path, "data", 1, 1, 6, true);
    w.append_frame(data, &[2; 4]).unwrap();
    w.flush().unwrap();
    check(&path, "data", 2, 1, 6, true);
    w.close().unwrap();
    check(&path, "data", 2, 1, 6, false);
    std::fs::remove_file(&path).unwrap();
}
