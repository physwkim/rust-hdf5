//! The crate compresses each dataset of `fixtures/blosc2_codec_bytes.h5`
//! (`fixtures/gen_blosc2_codec_bytes.py`) with the options hdf5plugin's
//! Blosc2 filter was given, and stores every chunk with the bytes and mask
//! c-blosc2 2.21.2 gave it; libhdf5 1.14.6 and 2.0 read the crate's values
//! back through hdf5plugin's filter.
#![cfg(all(feature = "blosc", feature = "deflate", feature = "zstd"))]

use rust_hdf5::{Blosc2Compressor, Blosc2Filter, FilterPipeline, H5File, LibverBound};

const FIXTURE: &str = "tests/fixtures/blosc2_codec_bytes.h5";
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

fn compressor(code: u32) -> Blosc2Compressor {
    [
        Blosc2Compressor::BloscLz,
        Blosc2Compressor::Lz4,
        Blosc2Compressor::Lz4Hc,
        Blosc2Compressor::Zlib,
        Blosc2Compressor::Zstd,
    ]
    .into_iter()
    .find(|&c| c as u32 == code)
    .unwrap()
}

fn filter(code: u32) -> Blosc2Filter {
    [
        Blosc2Filter::None,
        Blosc2Filter::Shuffle,
        Blosc2Filter::BitShuffle,
        Blosc2Filter::Delta,
    ][code as usize]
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
fn blosc2_compresses_as_c_blosc2() {
    let ours = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_blosc2_codec_bytes_{}.h5",
        std::process::id()
    )));
    let fixture = H5File::open(FIXTURE).unwrap();
    let names = fixture.root_group().dataset_names().unwrap();
    assert_eq!(names.len(), 152);
    let file = H5File::options()
        .libver(LibverBound::V114)
        .create(&ours.0)
        .unwrap();
    for name in &names {
        let theirs = fixture.dataset(name).unwrap();
        let cd = theirs.filters().unwrap()[0].cd_values.clone();
        let p = FilterPipeline::blosc2(compressor(cd[6]), cd[4], filter(cd[5])).unwrap();
        file.new_dataset::<u8>()
            .datatype(theirs.datatype().unwrap())
            .shape(theirs.shape().unwrap())
            .chunk(&theirs.chunk_dims().unwrap())
            .filter_pipeline(p)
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
