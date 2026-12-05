//! A forced blosc block size is the one c-blosc 1.21.6's
//! `blosc_compress_ctx` records for it: clamped, split-enlarged, cut to the
//! buffer and rounded as `compute_blocksize` does. The headers and frames
//! here are what C wrote for the same input; 0 leaves the frame as
//! `blosc_compress_ctx` lays it out.
#![cfg(all(feature = "blosc", feature = "zstd"))]

pub mod common;

use rust_hdf5::{
    blosc_compress_ctx, blosc_decompress_ctx, BloscCompressCtx, BloscCompressor, BloscShuffle,
    FilterPipeline, H5File,
};

/// A walk with runs of noise, as the C side generated it.
fn input(n: usize) -> Vec<u8> {
    let mut x = 12345u32;
    (0..n)
        .map(|i| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if x >> 29 == 0 {
                (x >> 24) as u8
            } else {
                ((i / 7) ^ (i >> 11)) as u8
            }
        })
        .collect()
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
    })
}

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    Scratch(std::env::temp_dir().join(format!(
        "rust_hdf5_blosc_forced_blocksize_{tag}_{}",
        std::process::id()
    )))
}

#[test]
fn a_forced_block_size_is_recorded_as_c_blosc_1_21_6_records_it() {
    use BloscCompressor::{BloscLz, Lz4, Zstd};
    // Compressor, clevel, typesize, nbytes, forced, C's header up to
    // ntbytes, C's frame length and FNV-1a for the codecs C pins.
    type Case = (
        BloscCompressor,
        u32,
        usize,
        usize,
        usize,
        [u8; 12],
        Option<(usize, u64)>,
    );
    #[rustfmt::skip]
    let cases: [Case; 11] = [
        (Zstd, 5, 2, 1 << 20, 0, [2, 1, 0x91, 2, 0, 0, 0x10, 0, 0, 0, 4, 0], None),
        (Zstd, 5, 2, 1 << 20, 1, [2, 1, 0x91, 2, 0, 0, 0x10, 0, 0x80, 0, 0, 0], None),
        (Zstd, 5, 2, 1 << 20, 65536, [2, 1, 0x91, 2, 0, 0, 0x10, 0, 0, 0, 1, 0], None),
        (Zstd, 5, 2, 1 << 20, 100000, [2, 1, 0x91, 2, 0, 0, 0x10, 0, 0xa0, 0x86, 1, 0], None),
        (Zstd, 5, 2, 1 << 20, 1 << 22, [2, 1, 0x91, 2, 0, 0, 0x10, 0, 0, 0, 0x10, 0], None),
        (Zstd, 5, 16, 1000, 1000, [2, 1, 0x91, 0x10, 0xe8, 3, 0, 0, 0xe0, 3, 0, 0], None),
        (Lz4, 5, 2, 1 << 20, 0, [2, 1, 0x21, 2, 0, 0, 0x10, 0, 0, 0, 4, 0], Some((858785, 0x3ed9bf30956c2330))),
        (Lz4, 5, 2, 1 << 20, 4096, [2, 1, 0x21, 2, 0, 0, 0x10, 0, 0, 0, 1, 0], Some((868068, 0xd1982441271bb8a6))),
        (Lz4, 5, 32, 1 << 20, 4096, [2, 1, 0x31, 0x20, 0, 0, 0x10, 0, 0, 0x10, 0, 0], Some((1040583, 0x43e6589b522777b8))),
        (BloscLz, 5, 4, 65539, 129, [2, 1, 0x13, 4, 3, 0, 1, 0, 0x80, 0, 0, 0], Some((65555, 0xfad1a17906d42bf6))),
        (BloscLz, 5, 4, 65539, 800_000_000, [2, 1, 0x03, 4, 3, 0, 1, 0, 0, 0, 1, 0], Some((65555, 0x6cdd6803d32e510d))),
    ];
    let src = input(1 << 20);
    for (compressor, clevel, typesize, nbytes, blocksize, head, frame) in cases {
        let ctx = format!(
            "{compressor:?} clevel {clevel} typesize {typesize} {nbytes} B forced {blocksize}"
        );
        let src = &src[..nbytes];
        let ours = BloscCompressCtx {
            clevel,
            shuffle: BloscShuffle::Byte,
            typesize,
            compressor,
            blocksize,
            numinternalthreads: 1,
        }
        .compress(src, nbytes + 16)
        .unwrap();
        assert_eq!(ours[..12], head, "{ctx}");
        if let Some((len, hash)) = frame {
            assert_eq!((ours.len(), fnv(&ours)), (len, hash), "{ctx}");
        }
        let mut back = vec![0; nbytes];
        assert_eq!(
            blosc_decompress_ctx(&ours, &mut back, 1).unwrap(),
            nbytes,
            "{ctx}"
        );
        assert!(back == src, "{ctx}");
        if blocksize == 0 {
            let plain = blosc_compress_ctx(
                clevel,
                BloscShuffle::Byte,
                typesize,
                src,
                nbytes + 16,
                compressor,
                1,
            )
            .unwrap();
            assert!(plain == ours, "{ctx}");
        }
    }
}

#[test]
fn the_blosc_filter_stores_chunks_with_the_forced_block_size() {
    assert_eq!(
        FilterPipeline::blosc_with_blocksize(BloscCompressor::Zstd, 5, BloscShuffle::Byte, 0),
        FilterPipeline::blosc(BloscCompressor::Zstd, 5, BloscShuffle::Byte),
    );
    let raw = input(1 << 20);
    let values: Vec<u16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| u16::from_le_bytes(b))
        .collect();
    let path = scratch("filter.h5");
    let file = H5File::create(&path.0).unwrap();
    for (name, blocksize) in [("auto", 0), ("forced", 65536)] {
        let p = FilterPipeline::blosc_with_blocksize(
            BloscCompressor::Zstd,
            5,
            BloscShuffle::Byte,
            blocksize,
        )
        .unwrap();
        file.new_dataset::<u16>()
            .shape([values.len() as u64])
            .chunk(&[values.len() as u64])
            .filter_pipeline(p)
            .create(name)
            .unwrap()
            .write_raw(&values)
            .unwrap();
    }
    file.close().unwrap();

    let file = H5File::open(&path.0).unwrap();
    for (name, recorded) in [("auto", 1 << 18), ("forced", 65536u32)] {
        let ds = file.dataset(name).unwrap();
        let (chunk, mask) = ds.read_chunk_raw_at(&[0]).unwrap();
        assert_eq!(mask, 0, "{name}");
        assert_eq!(chunk[8..12], recorded.to_le_bytes(), "{name}");
        assert!(ds.read_raw::<u16>().unwrap() == values, "{name}");
    }
    drop(file);

    let expect = scratch("filter.raw");
    std::fs::write(&expect.0, &raw).unwrap();
    for (py, plugins) in common::hdf5plugin_pythons("the libhdf5 read of a forced block size") {
        let out = common::run_python(&py, |c| {
            c.args([
                "-c",
                "import sys\n\
                 sys.dont_write_bytecode = True\n\
                 sys.path.insert(0, 'tests/fixtures')\n\
                 import h5py, plugin_filters\n\
                 plugin_filters.register()\n\
                 f = h5py.File(sys.argv[1], 'r')\n\
                 raw = open(sys.argv[2], 'rb').read()\n\
                 print(all(f[n][()].tobytes() == raw for n in ('auto', 'forced')))",
                path.0.to_str().unwrap(),
                expect.0.to_str().unwrap(),
            ])
            .env("HDF5PLUGIN_PLUGINS", &plugins)
        });
        assert_eq!(out.trim(), "True", "{}", py.display());
    }
}
