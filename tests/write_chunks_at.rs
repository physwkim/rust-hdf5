//! A batch of chunks, filtered in parallel, is stored as the same chunks
//! written one by one: `write_chunks_at` leaves the file `write_chunk_at`
//! leaves, whatever the chunk index, and `append_frame` stores each tile of
//! a frame as the pipeline encodes that tile.

#![cfg(feature = "deflate")]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use rust_hdf5::format::messages::filter::apply_filters_masked;
use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::{ChunkIndex, FileLocking, FilterPipeline, H5File, LibverBound};

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        Scratch(std::env::temp_dir().join(format!(
            "rust_hdf5_write_chunks_at_{tag}_{}_{n}.h5",
            std::process::id()
        )))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// `n` u16 values that compress to a length of their own per `seed`.
fn values(seed: u64, n: usize) -> Vec<u8> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ seed;
    (0..n)
        .flat_map(|i| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let noise = if (x >> 60) < seed % 7 { x >> 48 } else { 0 };
            ((i as u64 / (1 + seed % 5) + noise) as u16).to_le_bytes()
        })
        .collect()
}

struct Case {
    name: &'static str,
    libver: Option<LibverBound>,
    shape: &'static [u64],
    max_shape: Option<&'static [Option<u64>]>,
    chunk: &'static [u64],
    index: ChunkIndex,
    coords: &'static [&'static [u64]],
}

fn write(path: &PathBuf, case: &Case, chunks: &[Vec<u8>], batch: bool) {
    let file = match case.libver {
        Some(l) => H5File::options().libver(l).create(path),
        None => H5File::create(path),
    }
    .unwrap();
    let mut builder = file
        .new_dataset::<u16>()
        .shape(case.shape)
        .chunk(case.chunk)
        .shuffle_deflate(6);
    if let Some(max) = case.max_shape {
        builder = builder.max_shape(max);
    }
    let ds = builder.create("data").unwrap();
    assert_eq!(ds.chunk_index().unwrap(), Some(case.index), "{}", case.name);
    let pairs: Vec<(&[u64], &[u8])> = case
        .coords
        .iter()
        .zip(chunks)
        .map(|(&c, d)| (c, d.as_slice()))
        .collect();
    if batch {
        ds.write_chunks_at(&pairs).unwrap();
    } else {
        for (c, d) in pairs {
            ds.write_chunk_at(c, d).unwrap();
        }
    }
    file.close().unwrap();
}

#[test]
fn a_batch_leaves_the_file_its_chunks_written_one_by_one_leave() {
    let cases = [
        Case {
            name: "extensible array",
            libver: None,
            shape: &[0, 64],
            max_shape: Some(&[None, Some(64)]),
            chunk: &[4, 32],
            index: ChunkIndex::ExtensibleArray,
            coords: &[&[3, 1], &[0, 0], &[0, 1], &[2, 0], &[1, 1], &[5, 0]],
        },
        Case {
            name: "fixed array",
            libver: None,
            shape: &[24, 64],
            max_shape: None,
            chunk: &[4, 32],
            index: ChunkIndex::FixedArray,
            coords: &[&[5, 1], &[0, 0], &[0, 1], &[2, 0], &[1, 1], &[3, 0]],
        },
        Case {
            name: "v2 B-tree",
            libver: None,
            shape: &[0, 0],
            max_shape: Some(&[None, None]),
            chunk: &[4, 32],
            index: ChunkIndex::BtreeV2,
            coords: &[&[3, 2], &[0, 0], &[0, 1], &[2, 0], &[1, 1], &[4, 4]],
        },
        Case {
            name: "v1 B-tree",
            libver: Some(LibverBound::Earliest),
            shape: &[24, 64],
            max_shape: None,
            chunk: &[4, 32],
            index: ChunkIndex::BtreeV1,
            coords: &[&[5, 1], &[0, 0], &[0, 1], &[2, 0], &[1, 1], &[3, 0]],
        },
        Case {
            name: "single chunk",
            libver: None,
            shape: &[4, 32],
            max_shape: None,
            chunk: &[4, 32],
            index: ChunkIndex::SingleChunk,
            coords: &[&[0, 0]],
        },
    ];
    for case in &cases {
        let chunks: Vec<Vec<u8>> = (0..case.coords.len() as u64)
            .map(|seed| values(seed, 4 * 32))
            .collect();
        let (one_by_one, batched) = (Scratch::new("loop"), Scratch::new("batch"));
        write(&one_by_one.0, case, &chunks, false);
        write(&batched.0, case, &chunks, true);
        assert!(
            std::fs::read(&one_by_one.0).unwrap() == std::fs::read(&batched.0).unwrap(),
            "{}",
            case.name
        );
        let file = H5File::open(&batched.0).unwrap();
        let ds = file.dataset("data").unwrap();
        let pipeline = FilterPipeline {
            filters: ds.filters().unwrap(),
        };
        for (&c, d) in case.coords.iter().zip(&chunks) {
            let stored = ds.read_chunk_raw_at(c).unwrap();
            let encoded = apply_filters_masked(&pipeline, d).unwrap();
            assert_eq!(stored, encoded, "{}", case.name);
        }
    }
}

#[test]
fn a_swmr_batch_leaves_the_file_its_chunks_written_one_by_one_leave() {
    let coords: [&[u64]; 6] = [
        &[1, 1, 1],
        &[0, 0, 0],
        &[0, 0, 1],
        &[2, 1, 0],
        &[3, 0, 1],
        &[0, 1, 0],
    ];
    let chunks: Vec<Vec<u8>> = (0..6).map(|seed| values(seed, 8 * 8)).collect();
    let write = |path: &PathBuf, batch: bool| {
        let mut w = SwmrFileWriter::create_with_locking(path, FileLocking::Disabled).unwrap();
        let ds = w
            .create_grid_dataset_compressed::<u16>(
                "grid",
                &[4, 16, 16],
                &[1, 8, 8],
                FilterPipeline::shuffle_deflate(6),
            )
            .unwrap();
        let pairs: Vec<(&[u64], &[u8])> = coords
            .iter()
            .zip(&chunks)
            .map(|(&c, d)| (c, d.as_slice()))
            .collect();
        if batch {
            w.write_chunks_at(ds, &pairs).unwrap();
        } else {
            for (c, d) in pairs {
                w.write_chunk_at(ds, c, d).unwrap();
            }
        }
        w.close().unwrap();
    };
    let (one_by_one, batched) = (Scratch::new("swmr_loop"), Scratch::new("swmr_batch"));
    write(&one_by_one.0, false);
    write(&batched.0, true);
    assert!(std::fs::read(&one_by_one.0).unwrap() == std::fs::read(&batched.0).unwrap());
}

#[test]
fn append_frame_stores_each_tile_as_the_pipeline_encodes_it() {
    let path = Scratch::new("tiles");
    let frames: Vec<Vec<u8>> = (0..3).map(|seed| values(seed, 24 * 40)).collect();
    {
        let mut w = SwmrFileWriter::create_with_locking(&path.0, FileLocking::Disabled).unwrap();
        let ds = w
            .create_streaming_dataset_tiled_compressed::<u16>(
                "frames",
                &[24, 40],
                &[8, 16],
                FilterPipeline::shuffle_deflate(6),
            )
            .unwrap();
        w.start_swmr().unwrap();
        for f in &frames {
            w.append_frame(ds, f).unwrap();
        }
        w.close().unwrap();
    }
    let file = H5File::open(&path.0).unwrap();
    let ds = file.dataset("frames").unwrap();
    let pipeline = FilterPipeline {
        filters: ds.filters().unwrap(),
    };
    for (n, frame) in frames.iter().enumerate() {
        // 3 x 3 tiles of 8 x 16, the last column padded past 40 with zeros.
        for (ty, tx) in (0..3).flat_map(|y| (0..3).map(move |x| (y, x))) {
            let mut tile = vec![0u8; 8 * 16 * 2];
            for row in 0..8 {
                let (y, x0) = (ty * 8 + row, tx * 16);
                let width = 16.min(40 - x0);
                let from = (y * 40 + x0) * 2;
                tile[row * 32..row * 32 + width * 2]
                    .copy_from_slice(&frame[from..from + width * 2]);
            }
            let (stored, mask) = ds
                .read_chunk_raw_at(&[n as u64, ty as u64, tx as u64])
                .unwrap();
            assert_eq!(
                (stored, mask),
                apply_filters_masked(&pipeline, &tile).unwrap(),
                "frame {n} tile {ty},{tx}"
            );
        }
    }
    let expect: Vec<u8> = frames.concat();
    assert!(ds
        .read_raw::<u16>()
        .unwrap()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .eq(expect));
}
