//! The crate compresses each dataset of `fixtures/blosc_codec_bytes.h5`
//! (`fixtures/gen_blosc_codec_bytes.py`), one chunk each, with the options
//! hdf5plugin's blosc filter was given. BloscLZ and LZ4HC chunks are stored with the
//! bytes and mask c-blosc 1.21.6 gave them; zstd chunks, whose streams
//! come from the zstd crate's library, with the same frame header. libhdf5
//! 1.14.6 and 2.0 read the crate's values back through hdf5plugin's filter.
#![cfg(all(feature = "blosc", feature = "deflate", feature = "zstd"))]

use rust_hdf5::{BloscCompressor, BloscShuffle, FilterPipeline, H5File, LibverBound};

const FIXTURE: &str = "tests/fixtures/blosc_codec_bytes.h5";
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

/// The frame's flags byte bit set when its blocks are stored raw.
const MEMCPYED: u8 = 0x02;

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn compressor(code: u32) -> BloscCompressor {
    [
        BloscCompressor::BloscLz,
        BloscCompressor::Lz4,
        BloscCompressor::Lz4Hc,
        BloscCompressor::Snappy,
        BloscCompressor::Zlib,
        BloscCompressor::Zstd,
    ]
    .into_iter()
    .find(|&c| c as u32 == code)
    .unwrap()
}

fn shuffle(code: u32) -> BloscShuffle {
    [BloscShuffle::None, BloscShuffle::Byte, BloscShuffle::Bit][code as usize]
}

/// Version, versionlz, flags but MEMCPYED, typesize, nbytes and blocksize.
fn framing(frame: &[u8]) -> Vec<u8> {
    let mut head = frame[..12].to_vec();
    head[2] &= !MEMCPYED;
    head
}

#[test]
fn blosc_compresses_as_c_blosc_1_21_6() {
    let ours = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_blosc_codec_bytes_{}.h5",
        std::process::id()
    )));
    let fixture = H5File::open(FIXTURE).unwrap();
    let names = fixture.root_group().dataset_names().unwrap();
    assert_eq!(names.len(), 62);
    let file = H5File::options()
        .libver(LibverBound::V114)
        .create(&ours.0)
        .unwrap();
    for name in &names {
        let theirs = fixture.dataset(name).unwrap();
        let cd = theirs.filters().unwrap()[0].cd_values.clone();
        let p = FilterPipeline::blosc(compressor(cd[6]), cd[4], shuffle(cd[5])).unwrap();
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
        let zstd = theirs.filters().unwrap()[0].cd_values[6] == BloscCompressor::Zstd as u32;
        let at = vec![0; theirs.shape().unwrap().len()];
        let (x, mx) = d.read_chunk_raw_at(&at).unwrap();
        let (y, my) = theirs.read_chunk_raw_at(&at).unwrap();
        assert_eq!(mx, my, "{name}");
        if zstd && mx == 0 {
            assert_eq!(framing(&x), framing(&y), "{name}");
        } else {
            assert!(x == y, "{name}: {} bytes, C {}", x.len(), y.len());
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
