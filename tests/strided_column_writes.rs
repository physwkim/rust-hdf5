//! A column one element wide writes through sieve windows of contiguous
//! storage and is patched into whole chunks, as libhdf5 does
//! (H5Dcontig.c:1293, H5Dchunk.c:3234 at eeba6ab8), not by a write or a call
//! per element. Each column write is timed against reading the whole
//! dataset, putting the column in and writing it all back, which moves the
//! same stored bytes and copies the same elements; a write per element makes
//! the contiguous column writes nine to twelve times slower than that
//! (`fixtures/gen_strided_column_writes.py` times libhdf5's). Every file is
//! read back by libhdf5 1.14.6 and 2.0 where they are installed.

use std::path::{Path, PathBuf};
use std::time::Instant;

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/strided_column_reads.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];

/// Temporary files, removed when it drops, a failed run's too.
struct Scratch(Vec<PathBuf>);

impl Scratch {
    fn path(&mut self, label: &str, ext: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_strided_column_writes_{label}_{}.{ext}",
            std::process::id()
        ));
        self.0.push(path.clone());
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// The best of 15 alternating runs of `column` and of `whole`, in seconds.
fn best_pair(mut column: impl FnMut(), mut whole: impl FnMut()) -> (f64, f64) {
    let (mut c, mut w) = (f64::MAX, f64::MAX);
    for _ in 0..15 {
        let at = Instant::now();
        column();
        c = c.min(at.elapsed().as_secs_f64());
        let at = Instant::now();
        whole();
        w = w.min(at.elapsed().as_secs_f64());
    }
    (c, w)
}

fn assert_like_whole(what: &str, (column, whole): (f64, f64)) {
    assert!(
        column <= 3.0 * whole,
        "{what}: {:.3} ms, the whole read, patch and write {:.3} ms",
        column * 1e3,
        whole * 1e3
    );
}

/// Each dataset's sum and the sum of its column or channel 1, as libhdf5
/// reads them, one line per installed libhdf5.
fn libhdf5_sums(path: &Path) -> Vec<String> {
    const SCRIPT: &str = "import h5py, sys\n\
        with h5py.File(sys.argv[1], 'r') as f:\n\
        \x20   print(';'.join(f'{k}={float(f[k][...].sum())},{float(f[k][..., 1].sum())}' for k in sorted(f)))\n";
    PYTHONS
        .iter()
        .filter(|py| Path::new(py).exists())
        .map(|py| {
            let out = std::process::Command::new("timeout")
                .args(["15", py, "-I", "-c", SCRIPT, path.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{py}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8(out.stdout).unwrap().trim().to_string()
        })
        .collect()
}

/// `whole` with every third element from the second on replaced by `column`.
fn with_column<T: Copy>(whole: &[T], column: &[T]) -> Vec<T> {
    let mut out = whole.to_vec();
    for (i, &v) in column.iter().enumerate() {
        out[3 * i + 1] = v;
    }
    out
}

#[test]
fn a_column_writes_like_the_whole_dataset() {
    let mut scratch = Scratch(Vec::new());
    let path = scratch.path("file", "h5");
    std::fs::copy(FIXTURE, &path).unwrap();
    let raw = scratch.path("external", "raw");
    let f = H5File::open_rw(&path).unwrap();
    let whole: Vec<f64> = (0..6144 * 3).map(|i| i as f64).collect();
    let column: Vec<f64> = (0..6144).map(|i| -(i as f64)).collect();
    let rgb: Vec<u8> = (0..128 * 128 * 3).map(|i| (i % 251) as u8).collect();
    let channel: Vec<u8> = (0..128 * 128).map(|i| (i % 7) as u8).collect();
    f.new_dataset::<u8>()
        .shape([128u64, 128, 3])
        .create("rgb_contig")
        .unwrap()
        .write_raw(&rgb)
        .unwrap();
    f.new_dataset::<f64>()
        .shape([512u64, 3])
        .compact()
        .create("xyz_compact")
        .unwrap()
        .write_raw(&whole[..512 * 3])
        .unwrap();
    f.new_dataset::<f64>()
        .shape([6144u64, 3])
        .external(&[(raw.to_str().unwrap(), 0, 6144 * 3 * 8)])
        .create("xyz_external")
        .unwrap()
        .write_raw(&whole)
        .unwrap();

    for name in ["xyz", "xyz_contig", "xyz_external"] {
        let ds = f.dataset(name).unwrap();
        let write_column = || ds.write_slice::<f64>(&[0, 1], &[6144, 1], &column).unwrap();
        let patch_whole = || {
            let stored = ds.read_raw::<f64>().unwrap();
            ds.write_raw(&with_column(&stored, &column)).unwrap()
        };
        ds.write_raw(&whole).unwrap();
        if name != "xyz_external" {
            assert_like_whole(
                &format!("{name} [:, 1:2]"),
                best_pair(write_column, patch_whole),
            );
        }
        ds.write_raw(&whole).unwrap();
        write_column();
        assert_eq!(
            ds.read_raw::<f64>().unwrap(),
            with_column(&whole, &column),
            "{name}"
        );
    }
    let ds = f.dataset("xyz_compact").unwrap();
    ds.write_slice::<f64>(&[0, 1], &[512, 1], &column[..512])
        .unwrap();
    assert_eq!(
        ds.read_raw::<f64>().unwrap(),
        with_column(&whole[..512 * 3], &column[..512]),
        "xyz_compact"
    );
    for name in ["rgb", "rgb_contig"] {
        let ds = f.dataset(name).unwrap();
        let write_channel = || {
            ds.write_slice::<u8>(&[0, 0, 1], &[128, 128, 1], &channel)
                .unwrap()
        };
        let patch_whole = || {
            let stored = ds.read_raw::<u8>().unwrap();
            ds.write_raw(&with_column(&stored, &channel)).unwrap()
        };
        assert_like_whole(
            &format!("{name} [:, :, 1:2]"),
            best_pair(write_channel, patch_whole),
        );
        ds.write_raw(&rgb).unwrap();
        write_channel();
        assert_eq!(
            ds.read_raw::<u8>().unwrap(),
            with_column(&rgb, &channel),
            "{name}"
        );
    }
    f.close().unwrap();

    let column_sum: f64 = column.iter().sum();
    let channel_sum: u64 = channel.iter().map(|&v| u64::from(v)).sum();
    let xyz_sum =
        whole.iter().sum::<f64>() - (0..6144).map(|i| (3 * i + 1) as f64).sum::<f64>() + column_sum;
    let rgb_sum = with_column(&rgb, &channel)
        .iter()
        .map(|&v| u64::from(v))
        .sum::<u64>();
    let xyz = format!("{xyz_sum:?},{column_sum:?}");
    let compact_column: f64 = column[..512].iter().sum();
    let compact = format!(
        "{:?},{compact_column:?}",
        with_column(&whole[..512 * 3], &column[..512])
            .iter()
            .sum::<f64>()
    );
    let rgb = format!("{:?},{:?}", rgb_sum as f64, channel_sum as f64);
    let want = format!("rgb={rgb};rgb_contig={rgb};xyz={xyz};xyz_compact={compact};xyz_contig={xyz};xyz_external={xyz}");
    for got in libhdf5_sums(&path) {
        assert_eq!(got, want);
    }
}

#[test]
fn a_column_write_into_a_virtual_dataset_is_refused_as_any_write() {
    let mut scratch = Scratch(Vec::new());
    let path = scratch.path("virtual", "h5");
    let f = H5File::create(&path).unwrap();
    let v = f
        .new_dataset::<i32>()
        .shape([4u64, 3])
        .virtual_mapping(
            rust_hdf5::Selection::All,
            "src.h5",
            "s",
            [4u64, 3],
            rust_hdf5::Selection::All,
        )
        .create("v")
        .unwrap();
    for (starts, counts) in [([0u64, 0], [4u64, 3]), ([0, 1], [4, 1])] {
        let n = (counts[0] * counts[1]) as usize;
        let err = v
            .write_slice::<i32>(&starts, &counts, &vec![7; n])
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("cannot write into a virtual dataset"),
            "{counts:?}: {err}"
        );
    }
}
