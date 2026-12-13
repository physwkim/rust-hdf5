//! A mandatory blosc filter stores every chunk: noise, a chunk under 128
//! bytes and clevel 0 come out as c-blosc's MEMCPYED frame, which
//! `blosc_compress_ctx` writes into its `nbytes + 16` room, where
//! blosc_filter.c, offering only the chunk's size, fails the write.
//! rust-hdf5 and libhdf5 with hdf5plugin read each back.
#![cfg(feature = "blosc")]

pub mod common;

use rust_hdf5::format::messages::filter::FLAG_MANDATORY;
use rust_hdf5::{BloscCompressor, BloscShuffle, FilterPipeline, H5Dataset, H5File, H5Type};

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn noise(n: usize, mut x: u32) -> Vec<u8> {
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as u8
        })
        .collect()
}

/// A 1-D dataset of `data`, an unsigned integer per `typesize` bytes, in
/// chunks of `chunk` bytes.
fn write(
    file: &H5File,
    name: &str,
    typesize: usize,
    data: &[u8],
    chunk: usize,
    pipeline: Option<FilterPipeline>,
) -> H5Dataset {
    fn create<T: H5Type>(
        file: &H5File,
        name: &str,
        n: usize,
        chunk: usize,
        pipeline: Option<FilterPipeline>,
    ) -> H5Dataset {
        let b = file.new_dataset::<T>().shape([n as u64]);
        match pipeline {
            Some(p) => b.chunk(&[chunk as u64]).filter_pipeline(p),
            None => b,
        }
        .create(name)
        .unwrap()
    }
    let (n, chunk) = (data.len() / typesize, chunk / typesize);
    let ds = match typesize {
        1 => create::<u8>(file, name, n, chunk, pipeline),
        2 => create::<u16>(file, name, n, chunk, pipeline),
        4 => create::<u32>(file, name, n, chunk, pipeline),
        8 => create::<u64>(file, name, n, chunk, pipeline),
        _ => unreachable!(),
    };
    ds.write_raw_bytes(data).unwrap();
    ds
}

#[test]
fn a_mandatory_blosc_filter_stores_every_chunk() {
    const MEMCPYED: u8 = 0x02;
    // Elements 0, 1, 2, ... of `typesize` bytes each, little-endian.
    let ramp = |n: usize, typesize: usize| -> Vec<u8> {
        (0..n / typesize)
            .flat_map(|i| (i as u64).to_le_bytes()[..typesize].to_vec())
            .collect()
    };
    let mut compressors = vec![
        ("blosclz", BloscCompressor::BloscLz),
        ("lz4", BloscCompressor::Lz4),
        ("lz4hc", BloscCompressor::Lz4Hc),
        ("snappy", BloscCompressor::Snappy),
    ];
    if cfg!(feature = "deflate") {
        compressors.push(("zlib", BloscCompressor::Zlib));
    }
    if cfg!(feature = "zstd") {
        compressors.push(("zstd", BloscCompressor::Zstd));
    }
    let shuffles = [
        ("none", BloscShuffle::None),
        ("byte", BloscShuffle::Byte),
        ("bit", BloscShuffle::Bit),
    ];
    // Name, clevel, chunk bytes, the data: two whole chunks and a part.
    let cases = |typesize: usize| {
        [
            ("noise", 5, 4096, noise(2 * 4096 + 1000, 0x9E37_79B9)),
            ("tiny", 5, 120, ramp(2 * 120 + 56, typesize)),
            ("clevel0", 0, 4096, ramp(2 * 4096 + 1000, typesize)),
        ]
    };
    let path = Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_blosc_mandatory_incompressible_{}.h5",
        std::process::id()
    )));
    let file = H5File::create(&path.0).unwrap();
    let mut written = Vec::new();
    for typesize in [1, 2, 4, 8] {
        for (case, clevel, chunk, data) in cases(typesize) {
            for &(cname, compressor) in &compressors {
                for &(sname, shuffle) in &shuffles {
                    let name = format!("{case}_{cname}_{sname}_t{typesize}");
                    let mut p = FilterPipeline::blosc(compressor, clevel, shuffle).unwrap();
                    p.filters[0].flags = FLAG_MANDATORY;
                    write(&file, &format!("f_{name}"), typesize, &data, chunk, Some(p));
                    write(&file, &format!("p_{name}"), typesize, &data, chunk, None);
                    written.push((name, chunk, data.clone()));
                }
            }
        }
    }
    file.close().unwrap();

    let file = H5File::open(&path.0).unwrap();
    for (name, chunk, data) in &written {
        let ds = file.dataset(&format!("f_{name}")).unwrap();
        assert!(ds.read_raw_bytes().unwrap() == *data, "{name}");
        for c in 0..3u64 {
            let (frame, mask) = ds.read_chunk_raw_at(&[c]).unwrap();
            assert_eq!(mask, 0, "{name} chunk {c}");
            assert_eq!(
                frame[4..8],
                (*chunk as u32).to_le_bytes(),
                "{name} chunk {c}"
            );
            assert!(frame.len() <= chunk + 16, "{name} chunk {c}");
            // The part chunk's fill shrinks under clevel 5 past 128 bytes.
            if c < 2 || !name.starts_with("noise") {
                assert_eq!(frame[2] & MEMCPYED, MEMCPYED, "{name} chunk {c}");
                assert_eq!(frame.len(), chunk + 16, "{name} chunk {c}");
            }
        }
    }
    drop(file);
    // libhdf5 reads every `f_<name>` as its unfiltered copy `p_<name>`.
    for (py, plugins) in common::hdf5plugin_pythons("libhdf5 reading mandatory blosc") {
        let out = common::run_python(&py, |c| {
            c.args([
                "-c",
                "import sys\n\
                 sys.dont_write_bytecode = True\n\
                 sys.path.insert(0, 'tests/fixtures')\n\
                 import h5py, plugin_filters\n\
                 plugin_filters.register()\n\
                 f = h5py.File(sys.argv[1], 'r')\n\
                 names = [n[2:] for n in f if n.startswith('f_')]\n\
                 bad = [n for n in names\n\
                        if f['f_' + n][()].tobytes() != f['p_' + n][()].tobytes()]\n\
                 print(len(names), bad)",
                path.0.to_str().unwrap(),
            ])
            .env("HDF5PLUGIN_PLUGINS", &plugins)
        });
        let (count, bad) = out.trim().split_once(' ').unwrap();
        assert_eq!(count, written.len().to_string(), "{}", py.display());
        assert_eq!(bad, "[]", "{}", py.display());
    }
}
