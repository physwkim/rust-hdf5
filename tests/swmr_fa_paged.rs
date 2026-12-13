//! A bounded SWMR stream, whose frame axis a paged fixed array indexes. The
//! writer puts down only the pages a frame lands in, and the prefix when one
//! is new, so a live h5py reader follows the prefix to each newest frame and
//! never to a page not written yet; the stream resumes after close into its
//! last page and the rest.

pub mod common;

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::swmr::{SwmrFileReader, SwmrFileWriter};
use rust_hdf5::{FileLocking, FilterPipeline, H5File, H5Type};

/// The frame axis' bound: five 1024-entry pages, the last one short.
const MAX: u64 = 5000;
/// Frames streamed before the close: into the fifth page.
const FIRST: u64 = 4100;

/// Reads frame `argv[2]` of `argv[1]` through a live SWMR handle: the extent
/// ends at it and the chunk is stored under mask `argv[3]`.
const LIVE: &str = r#"
import sys, h5py, numpy as np
path, i, mask = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
want = np.array([i], dtype='<u8').tobytes()
with h5py.File(path, 'r', swmr=True) as f:
    d = f['frames']
    assert d.shape == (i + 1, 8), d.shape
    assert d.maxshape == (5000, 8), d.maxshape
    assert d[i].tobytes() == want, d[i]
    assert d.id.read_direct_chunk((i, 0)) == (mask, want)
"#;

/// Checks the closed stream `argv[1]` of `argv[2]` frames, each chunk stored
/// under mask `argv[3]`.
const CLOSED: &str = r#"
import sys, h5py, numpy as np
path, n, mask = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
want = np.arange(n, dtype='<u8').view('u1').reshape(n, 8)
with h5py.File(path, 'r') as f:
    d = f['frames']
    assert d.shape == (n, 8), d.shape
    got = d[...]
    wrong = np.flatnonzero((got != want).any(axis=1))
    assert wrong.size == 0, f'frames {wrong[:8]}'
    found = []
    d.id.chunk_iter(lambda c: found.append((c.chunk_offset[0], c.filter_mask)))
    assert sorted(found) == [(i, mask) for i in range(n)], found[:8]
"#;

fn frame(i: u64) -> Vec<u8> {
    i.to_le_bytes().to_vec()
}

fn tmp(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rust_hdf5_swmr_fa_paged_{label}_{}_{n}.h5",
        std::process::id()
    ))
}

fn run_python(script: &str, args: &[String]) {
    for py in common::pythons("the h5py checks") {
        common::run_python(&py, |c| c.arg("-c").arg(script).args(args));
    }
}

fn stream_reads_back(
    label: &str,
    pipeline: Option<FilterPipeline>,
    append: impl Fn(&mut SwmrFileWriter, usize, &[u8]),
    mask: u32,
) {
    let path = tmp(label);
    let p = path.display().to_string();
    let mut w = SwmrFileWriter::create_with_locking(&path, FileLocking::Disabled).unwrap();
    let ds = w
        .create_streaming_dataset_with_max_frames(
            "frames",
            u8::hdf5_type(),
            &[8],
            &[1, 8],
            Some(MAX),
            pipeline,
        )
        .unwrap();
    w.start_swmr().unwrap();
    let mut r = SwmrFileReader::open_with_locking(&path, FileLocking::Disabled).unwrap();
    let stored = |r: &mut SwmrFileReader, i: u64| r.read_chunk_raw("frames", &[i, 0]).unwrap();

    let checks = [
        0,
        1,
        1023,
        1024,
        1025,
        2047,
        2048,
        3071,
        4095,
        4096,
        FIRST - 1,
    ];
    let live = [1024, FIRST - 1];
    for i in 0..FIRST {
        append(&mut w, ds, &frame(i));
        if checks.contains(&i) {
            w.flush().unwrap();
            r.refresh().unwrap();
            assert_eq!(stored(&mut r, i), Some((frame(i), mask)), "frame {i}");
            assert_eq!(stored(&mut r, i + 1), None, "frame {} ahead", i + 1);
            if live.contains(&i) {
                run_python(LIVE, &[p.clone(), i.to_string(), mask.to_string()]);
            }
        }
    }
    w.close().unwrap();
    drop(r);
    run_python(CLOSED, &[p.clone(), FIRST.to_string(), mask.to_string()]);

    let mut w = SwmrFileWriter::open_append_with_locking(&path, FileLocking::Disabled).unwrap();
    let ds = w.dataset_index("frames").unwrap().unwrap();
    w.start_swmr().unwrap();
    for i in FIRST..MAX {
        append(&mut w, ds, &frame(i));
    }
    w.flush().unwrap();
    run_python(LIVE, &[p.clone(), (MAX - 1).to_string(), mask.to_string()]);
    w.close().unwrap();

    let all = H5File::open(&path)
        .unwrap()
        .dataset("frames")
        .unwrap()
        .read_raw::<u8>()
        .unwrap();
    let want: Vec<u8> = (0..MAX).flat_map(frame).collect();
    assert_eq!(all.iter().zip(&want).position(|(a, b)| a != b), None);
    assert_eq!(all.len(), want.len());
    run_python(CLOSED, &[p, MAX.to_string(), mask.to_string()]);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn an_unfiltered_bounded_stream_reads_back_live_across_pages() {
    stream_reads_back(
        "unfiltered",
        None,
        |w, ds, f| w.append_frame(ds, f).unwrap(),
        0,
    );
}

/// Filtered entries carry a stored size and mask, so the pages are wider.
/// Frames go in verbatim under mask 1, as a raw `H5Dwrite_chunk` with the
/// filter skipped stores them.
#[test]
fn a_filtered_bounded_stream_reads_back_live_across_pages() {
    stream_reads_back(
        "filtered",
        Some(FilterPipeline::shuffle()),
        |w, ds, f| w.append_frame_raw(ds, f, 1).unwrap(),
        1,
    );
}
