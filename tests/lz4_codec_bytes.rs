//! The crate compresses each dataset of `fixtures/lz4_codec_bytes.h5`
//! (`fixtures/gen_lz4_codec_bytes.py`) through the LZ4 or bitshuffle
//! filter with the options hdf5plugin's was given, and stores every chunk
//! with the bytes and mask lz4 1.10.0 gave it; libhdf5 1.14.6 and 2.0 read
//! the crate's values back through hdf5plugin's filters.
#![cfg(feature = "lz4")]

use rust_hdf5::{Filter, FilterPipeline, H5File, LibverBound};

const FIXTURE: &str = "tests/fixtures/lz4_codec_bytes.h5";
const PYTHONS: [&str; 2] = [
    "/home/stevek/micromamba/envs/tomo/bin/python",
    "/home/stevek/micromamba/envs/h5py316/bin/python",
];
const PLUGINS: &str =
    "/home/stevek/micromamba/envs/tomo/lib/python3.12/site-packages/hdf5plugin/plugins";

/// Each dataset of the crate's file against the fixture's, by value.
const CHECK: &str = r#"
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "tests/fixtures")
import h5py
import plugin_filters
plugin_filters.register()
with h5py.File(sys.argv[1], "r") as ours, h5py.File(sys.argv[2], "r") as theirs:
    for name in sys.argv[3:]:
        print(name, ours[name][()].tobytes() == theirs[name][()].tobytes())
"#;

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The filter as hdf5plugin appended it, before bitshuffle's `set_local`
/// put its version and element size in front.
fn pipeline(stored: &Filter) -> FilterPipeline {
    let cd_values = match stored.id {
        32008 => stored.cd_values[3..].to_vec(),
        _ => stored.cd_values.clone(),
    };
    FilterPipeline {
        filters: vec![Filter {
            id: stored.id,
            flags: stored.flags,
            cd_values,
            name: None,
        }],
    }
}

fn chunk_coords(shape: &[u64], chunk: &[u64]) -> Vec<Vec<u64>> {
    let mut all = vec![vec![]];
    for (&n, &c) in shape.iter().zip(chunk) {
        all = all
            .into_iter()
            .flat_map(|o: Vec<u64>| (0..n.div_ceil(c)).map(move |i| [&o[..], &[i]].concat()))
            .collect();
    }
    all
}

#[test]
fn lz4_and_bitshuffle_compress_as_lz4_1_10_0() {
    let ours = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_lz4_codec_bytes_{}.h5",
        std::process::id()
    )));
    let fixture = H5File::open(FIXTURE).unwrap();
    let names = fixture.root_group().dataset_names().unwrap();
    assert_eq!(names.len(), 12);
    let file = H5File::options()
        .libver(LibverBound::V114)
        .create(&ours.0)
        .unwrap();
    for name in &names {
        let theirs = fixture.dataset(name).unwrap();
        file.new_dataset::<u8>()
            .datatype(theirs.datatype().unwrap())
            .shape(theirs.shape().unwrap())
            .chunk(&theirs.chunk_dims().unwrap())
            .filter_pipeline(pipeline(&theirs.filters().unwrap()[0]))
            .create(name)
            .unwrap()
            .write_raw_bytes(&theirs.read_raw_bytes().unwrap())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    file.close().unwrap();

    let ours_file = H5File::open(&ours.0).unwrap();
    for name in &names {
        let (d, theirs) = (
            ours_file.dataset(name).unwrap(),
            fixture.dataset(name).unwrap(),
        );
        assert_eq!(d.filters().unwrap(), theirs.filters().unwrap(), "{name}");
        let chunk = theirs.chunk_dims().unwrap();
        for at in chunk_coords(&theirs.shape().unwrap(), &chunk) {
            let (x, mx) = d.read_chunk_raw_at(&at).unwrap();
            let (y, my) = theirs.read_chunk_raw_at(&at).unwrap();
            assert_eq!(mx, my, "{name} {at:?}");
            assert!(x == y, "{name} {at:?}: {} bytes, C {}", x.len(), y.len());
        }
    }
    drop(ours_file);

    for py in PYTHONS {
        if !std::path::Path::new(py).exists() {
            eprintln!("skipping {py}: not present");
            continue;
        }
        let out = std::process::Command::new(py)
            .args(["-I", "-c", CHECK, ours.0.to_str().unwrap(), FIXTURE])
            .args(&names)
            .env("HDF5PLUGIN_PLUGINS", PLUGINS)
            .output()
            .expect("failed to spawn python");
        assert!(
            out.status.success(),
            "{py}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let out = String::from_utf8(out.stdout).unwrap();
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), names.len(), "{py}");
        for (line, name) in lines.iter().zip(&names) {
            assert_eq!(*line, format!("{name} True"), "{py}");
        }
    }
}
