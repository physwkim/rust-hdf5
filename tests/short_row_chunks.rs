//! A chunk whose innermost rows are short copies to and from a buffer in
//! runs that take in every trailing dimension whole on both sides, as
//! `H5S__hyper_iter_init` flattens them (H5Shyper.c:609-618 at eeba6ab8),
//! not one short row at a time. Each dataset is timed against a twin holding
//! the same bytes in rows as wide as its chunk rows, which copies as the same
//! runs (`fixtures/gen_short_row_chunks.py`); a copy per short row makes the
//! short one some hundred times slower than its twin.

use rust_hdf5::H5File;
use std::time::Instant;

const FIXTURE: &str = "tests/fixtures/short_row_chunks.h5";

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The best of 15 alternating runs of `short` and of `twin`, in seconds.
fn best_pair<A, B>(mut short: impl FnMut() -> A, mut twin: impl FnMut() -> B) -> (f64, f64) {
    let (mut s, mut t) = (f64::MAX, f64::MAX);
    for _ in 0..15 {
        let at = Instant::now();
        std::hint::black_box(short());
        s = s.min(at.elapsed().as_secs_f64());
        let at = Instant::now();
        std::hint::black_box(twin());
        t = t.min(at.elapsed().as_secs_f64());
    }
    (s, t)
}

fn assert_like_twin(what: &str, (short, twin): (f64, f64)) {
    assert!(
        short <= 2.0 * twin,
        "{what}: {:.3} ms, its twin {:.3} ms",
        short * 1e3,
        twin * 1e3
    );
}

#[test]
fn short_rows_copy_like_wide_rows() {
    let f = H5File::open(FIXTURE).unwrap();
    for (short, twin) in [("rgb", "rgb_twin"), ("xyz", "xyz_twin")] {
        let (s, t) = (f.dataset(short).unwrap(), f.dataset(twin).unwrap());
        assert_eq!(s.read_raw_bytes().unwrap(), t.read_raw_bytes().unwrap());
        assert_like_twin(
            &format!("read {short}"),
            best_pair(
                || s.read_raw_bytes().unwrap(),
                || t.read_raw_bytes().unwrap(),
            ),
        );
    }

    // Rows 10..110, columns 20..220 of rgb are columns 60..660 of its twin.
    let (s, t) = (f.dataset("rgb").unwrap(), f.dataset("rgb_twin").unwrap());
    let slice = || s.read_slice::<u8>(&[10, 20, 0], &[100, 200, 3]).unwrap();
    let twin_slice = || t.read_slice::<u8>(&[10, 60], &[100, 600]).unwrap();
    assert_eq!(slice(), twin_slice());
    assert_like_twin("read_slice rgb", best_pair(slice, twin_slice));

    let bytes = s.read_raw_bytes().unwrap();
    drop(f);
    let path = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_short_row_chunks_{}.h5",
        std::process::id()
    )));
    let f = H5File::create(&path.0).unwrap();
    let create = |name: &str, shape: &[u64], chunk: &[u64]| {
        f.new_dataset::<u8>()
            .shape(shape)
            .chunk(chunk)
            .create(name)
            .unwrap()
    };
    let (s, t) = (
        create("rgb", &[128, 256, 3], &[64, 64, 3]),
        create("rgb_twin", &[128, 768], &[64, 192]),
    );
    assert_like_twin(
        "write rgb",
        best_pair(
            || s.write_raw(&bytes).unwrap(),
            || t.write_raw(&bytes).unwrap(),
        ),
    );
    f.close().unwrap();
    let back = H5File::open(&path.0).unwrap();
    assert_eq!(
        back.dataset("rgb").unwrap().read_raw_bytes().unwrap(),
        bytes
    );
}
