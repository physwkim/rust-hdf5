//! A column one element wide reads by gathering its elements out of whole
//! chunks and sieve windows, as libhdf5 does (H5Dchunk.c:2891, H5Dcontig.c:1034
//! at eeba6ab8), not by a read or a call per element. Each column read is
//! timed against reading the whole dataset and picking the column out of it,
//! which moves the same stored bytes and copies the same elements; a read per
//! element, or a call per element and a chunk materialized whole before its
//! elements are picked, makes the column read five to over a hundred times
//! slower than that (`fixtures/gen_strided_column_reads.py`).

use rust_hdf5::H5File;
use std::time::Instant;

const FIXTURE: &str = "tests/fixtures/strided_column_reads.h5";

/// The best of 15 alternating runs of `column` and of `whole`, in seconds.
fn best_pair<A, B>(mut column: impl FnMut() -> A, mut whole: impl FnMut() -> B) -> (f64, f64) {
    let (mut c, mut w) = (f64::MAX, f64::MAX);
    for _ in 0..15 {
        let at = Instant::now();
        std::hint::black_box(column());
        c = c.min(at.elapsed().as_secs_f64());
        let at = Instant::now();
        std::hint::black_box(whole());
        w = w.min(at.elapsed().as_secs_f64());
    }
    (c, w)
}

fn assert_like_whole(what: &str, (column, whole): (f64, f64)) {
    assert!(
        column <= 2.0 * whole,
        "{what}: {:.3} ms, the whole read and pick {:.3} ms",
        column * 1e3,
        whole * 1e3
    );
}

#[test]
fn a_column_reads_like_the_whole_dataset_picked() {
    let f = H5File::open(FIXTURE).unwrap();
    for name in ["xyz", "xyz_contig"] {
        let ds = f.dataset(name).unwrap();
        let column = || ds.read_slice::<f64>(&[0, 1], &[6144, 1]).unwrap();
        let picked = || {
            let whole = ds.read_raw::<f64>().unwrap();
            whole.into_iter().skip(1).step_by(3).collect::<Vec<_>>()
        };
        let want: Vec<f64> = (0..6144).map(|i| (3 * i + 1) as f64).collect();
        assert_eq!(column(), want, "{name}");
        assert_eq!(picked(), want, "{name}");
        assert_like_whole(&format!("{name} [:, 1:2]"), best_pair(column, picked));
    }

    let ds = f.dataset("rgb").unwrap();
    let channel = || ds.read_slice::<u8>(&[0, 0, 1], &[128, 128, 1]).unwrap();
    let picked = || {
        let whole = ds.read_raw::<u8>().unwrap();
        whole.into_iter().skip(1).step_by(3).collect::<Vec<_>>()
    };
    let want: Vec<u8> = (0..128 * 128).map(|i| ((3 * i + 1) % 251) as u8).collect();
    assert_eq!(channel(), want);
    assert_eq!(picked(), want);
    assert_like_whole("rgb [:, :, 1:2]", best_pair(channel, picked));
}
