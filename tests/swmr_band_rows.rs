//! Multi-frame chunks streamed under SWMR with a flush after every frame. An
//! unfiltered band's chunks are stored once and gain each later frame in
//! place; a live h5py reader sees every frame the extent counts, and the
//! closed file holds the last band zero-padded, as before.

pub mod common;

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::{FileLocking, FilterPipeline, H5File, H5Type};

/// Frames per chunk.
const BAND: u64 = 5;
/// Frames streamed: two whole bands and three frames of the third.
const N: u64 = 13;

/// Checks through a live SWMR handle that `argv[1]` holds frames 0 to
/// `argv[2]`.
const LIVE: &str = r#"
import sys, h5py, numpy as np
path, i = sys.argv[1], int(sys.argv[2])
want = np.arange((i + 1) * 24, dtype='<u2').reshape(i + 1, 4, 6)
with h5py.File(path, 'r', swmr=True) as f:
    d = f['frames']
    assert d.shape == want.shape, d.shape
    got = d[...]
    assert np.array_equal(got, want), np.flatnonzero((got != want).any(axis=(1, 2)))
"#;

/// Checks the closed `argv[1]` of `argv[2]` frames; with `argv[3]` set, the
/// last band's chunks hold its frames and zeros after them.
const CLOSED: &str = r#"
import sys, h5py, numpy as np
path, n, raw = sys.argv[1], int(sys.argv[2]), sys.argv[3] == '1'
want = np.arange(n * 24, dtype='<u2').reshape(n, 4, 6)
with h5py.File(path, 'r') as f:
    d = f['frames']
    assert d.shape == want.shape, d.shape
    assert np.array_equal(d[...], want)
    if raw:
        band = (n - 1) // 5
        for r in range(2):
            for c in range(2):
                chunk = np.zeros((5, 2, 3), '<u2')
                rows = want[band * 5:, r * 2:r * 2 + 2, c * 3:c * 3 + 3]
                chunk[:len(rows)] = rows
                got = d.id.read_direct_chunk((band * 5, r * 2, c * 3))
                assert got == (0, chunk.tobytes()), (r, c, got)
"#;

fn frame(i: u64) -> Vec<u8> {
    (0..24u64)
        .flat_map(|j| ((i * 24 + j) as u16).to_le_bytes())
        .collect()
}

fn tmp(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rust_hdf5_swmr_band_rows_{label}_{}_{n}.h5",
        std::process::id()
    ))
}

fn run_python(script: &str, args: &[String]) {
    for py in common::pythons("the h5py checks") {
        common::run_python(&py, |c| c.arg("-c").arg(script).args(args));
    }
}

fn stream_reads_back(label: &str, max_frames: Option<u64>, pipeline: Option<FilterPipeline>) {
    let path = tmp(label);
    let p = path.display().to_string();
    let raw = pipeline.is_none();
    let mut w = SwmrFileWriter::create_with_locking(&path, FileLocking::Disabled).unwrap();
    let ds = w
        .create_streaming_dataset_with_max_frames(
            "frames",
            u16::hdf5_type(),
            &[4, 6],
            &[BAND, 2, 3],
            max_frames,
            pipeline,
        )
        .unwrap();
    w.start_swmr().unwrap();
    for i in 0..N {
        w.append_frame(ds, &frame(i)).unwrap();
        w.flush().unwrap();
        if [0, 2, 4, 7, N - 1].contains(&i) {
            run_python(LIVE, &[p.clone(), i.to_string()]);
        }
    }
    w.close().unwrap();

    let all = H5File::open(&path)
        .unwrap()
        .dataset("frames")
        .unwrap()
        .read_raw::<u16>()
        .unwrap();
    let want: Vec<u16> = (0..N * 24).map(|v| v as u16).collect();
    assert_eq!(all, want);
    run_python(CLOSED, &[p, N.to_string(), u8::from(raw).to_string()]);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn an_unlimited_band_gains_frames_in_place() {
    stream_reads_back("unlimited", None, None);
}

#[test]
fn a_bounded_band_gains_frames_in_place() {
    stream_reads_back("bounded", Some(100), None);
}

#[test]
fn a_filtered_band_is_written_whole() {
    stream_reads_back("filtered", None, Some(FilterPipeline::shuffle()));
}
