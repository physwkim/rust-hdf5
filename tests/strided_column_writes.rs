//! A column one element wide written into every layout lands where writing
//! the whole dataset with the column put in would put it, and libhdf5 1.14.6
//! and 2.0 read every file back where they are installed. That the write
//! does no per-element work is counted by
//! `a_column_writes_without_per_element_work` in `src/io/writer.rs`.

pub mod common;

use std::path::{Path, PathBuf};

use rust_hdf5::H5File;

const FIXTURE: &str = "tests/fixtures/strided_column_reads.h5";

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

/// Each dataset's sum and the sum of its column or channel 1, as libhdf5
/// reads them, one line per installed libhdf5.
fn libhdf5_sums(path: &Path) -> Vec<String> {
    const SCRIPT: &str = "import h5py, sys\n\
        with h5py.File(sys.argv[1], 'r') as f:\n\
        \x20   print(';'.join(f'{k}={float(f[k][...].sum())},{float(f[k][..., 1].sum())}' for k in sorted(f)))\n";
    common::pythons("the libhdf5 read-back")
        .iter()
        .map(|py| {
            common::run_python(py, |c| c.args(["-c", SCRIPT, path.to_str().unwrap()]))
                .trim()
                .to_string()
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
fn a_column_writes_into_every_layout() {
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
        ds.write_raw(&whole).unwrap();
        ds.write_slice::<f64>(&[0, 1], &[6144, 1], &column).unwrap();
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
        ds.write_raw(&rgb).unwrap();
        ds.write_slice::<u8>(&[0, 0, 1], &[128, 128, 1], &channel)
            .unwrap();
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
