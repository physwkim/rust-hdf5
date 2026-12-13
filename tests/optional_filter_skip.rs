//! A chunk write skips an optional filter that fails and records the skip in
//! the chunk's filter mask, as `H5Z_pipeline` (H5Z.c) does; a mandatory one
//! that fails fails the write. Filter 32013 is registered nowhere, so it
//! fails on every chunk; fletcher32 after it still runs. A mandatory 32013
//! is refused at create, as `H5Z_can_apply` refuses it.

use rust_hdf5::format::messages::filter::{
    Filter, FilterPipeline, ScaleType, FILTER_BLOSC, FILTER_FLETCHER32, FILTER_LZF, FILTER_SZIP,
    FLAG_MANDATORY, FLAG_OPTIONAL,
};
use rust_hdf5::{ChunkIndex, H5File, LibverBound};

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_optional_filter_{}_{}.h5",
        name,
        std::process::id()
    ))
}

fn pipeline(unknown_flags: u16) -> FilterPipeline {
    FilterPipeline {
        filters: vec![
            Filter {
                id: 32013,
                flags: unknown_flags,
                cd_values: vec![],
                name: None,
            },
            Filter {
                id: FILTER_FLETCHER32,
                flags: FLAG_MANDATORY,
                cd_values: vec![],
                name: None,
            },
        ],
    }
}

struct Case {
    name: &'static str,
    kind: ChunkIndex,
    libver: LibverBound,
    shape: &'static [u64],
    chunk: &'static [u64],
    max: &'static [Option<u64>],
    grid: &'static [&'static [u64]],
}

const CASES: [Case; 5] = [
    Case {
        name: "ea",
        kind: ChunkIndex::ExtensibleArray,
        libver: LibverBound::V114,
        shape: &[16],
        chunk: &[8],
        max: &[None],
        grid: &[&[0], &[1]],
    },
    Case {
        name: "fa",
        kind: ChunkIndex::FixedArray,
        libver: LibverBound::V114,
        shape: &[16],
        chunk: &[8],
        max: &[Some(16)],
        grid: &[&[0], &[1]],
    },
    Case {
        name: "bt2",
        kind: ChunkIndex::BtreeV2,
        libver: LibverBound::V114,
        shape: &[4, 4],
        chunk: &[2, 4],
        max: &[None, None],
        grid: &[&[0, 0], &[1, 0]],
    },
    Case {
        name: "v1",
        kind: ChunkIndex::BtreeV1,
        libver: LibverBound::V18,
        shape: &[16],
        chunk: &[8],
        max: &[Some(16)],
        grid: &[&[0], &[1]],
    },
    Case {
        name: "single",
        kind: ChunkIndex::SingleChunk,
        libver: LibverBound::V114,
        shape: &[16],
        chunk: &[16],
        max: &[Some(16)],
        grid: &[&[0]],
    },
];

#[test]
fn a_failing_optional_filter_is_skipped_on_every_chunk_index() {
    for case in &CASES {
        let path = tmp(case.name);
        let mut values: Vec<i32> = (0..16).collect();
        {
            let file = H5File::options().libver(case.libver).create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape(case.shape)
                .chunk(case.chunk)
                .max_shape(case.max)
                .filter_pipeline(pipeline(FLAG_OPTIONAL))
                .create("d")
                .unwrap();
            assert_eq!(ds.chunk_index().unwrap(), Some(case.kind), "{}", case.name);
            ds.write_raw(&values).unwrap();
            let start = vec![0; case.shape.len()];
            let mut count = vec![1; case.shape.len()];
            count[case.shape.len() - 1] = 2;
            ds.write_slice(&start, &count, &[-1i32, -2]).unwrap();
            file.close().unwrap();
        }
        values[..2].copy_from_slice(&[-1, -2]);
        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("d").unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), values, "{}", case.name);
        let chunk_bytes = 4 * case.chunk.iter().product::<u64>();
        for coords in case.grid {
            let (raw, mask) = ds.read_chunk_raw_at(coords).unwrap();
            assert_eq!(mask, 1, "{} chunk {coords:?}", case.name);
            assert_eq!(
                raw.len() as u64,
                chunk_bytes + 4,
                "{} chunk {coords:?}",
                case.name
            );
        }
        drop(file);
        std::fs::remove_file(&path).ok();
    }
}

/// The fill chunks early allocation stores go through the same pipeline.
#[test]
fn early_allocated_chunks_record_the_skipped_filter() {
    let path = tmp("early");
    {
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([16])
            .chunk(&[8])
            .filter_pipeline(pipeline(FLAG_OPTIONAL))
            .early_allocation()
            .create("d")
            .unwrap();
        file.close().unwrap();
    }
    let file = H5File::open(&path).unwrap();
    let ds = file.dataset("d").unwrap();
    assert_eq!(ds.read_raw::<i32>().unwrap(), [0; 16]);
    for c in 0..2 {
        assert_eq!(ds.read_chunk_raw_at(&[c]).unwrap().1, 1, "chunk {c}");
    }
    drop(file);
    std::fs::remove_file(&path).ok();
}

/// libhdf5 1.14.6 and 2.0 fail the create: "required filter 32013 is not
/// registered" (`H5Z_find`, H5Z.c:1339 at eeba6ab8).
#[test]
fn a_mandatory_unregistered_filter_is_refused_at_create() {
    let path = tmp("mandatory");
    let file = H5File::create(&path).unwrap();
    let err = file
        .new_dataset::<i32>()
        .shape([16])
        .chunk(&[8])
        .filter_pipeline(pipeline(FLAG_MANDATORY))
        .create("d")
        .err()
        .unwrap();
    assert!(
        err.to_string()
            .contains("required filter 32013 is not registered"),
        "{err}"
    );
    assert!(file.dataset("d").is_err());
    file.close().unwrap();
    std::fs::remove_file(&path).ok();
}

/// Scale-offset refuses E-scale on every chunk (H5Zscaleoffset.c:1178-1179
/// at eeba6ab8). The written chunks wait in the chunk cache, so the filter
/// fails when the cache stores them, as `H5D__chunk_flush_entry` fails in
/// `H5Dflush` on libhdf5 1.14.6 and 2.0.
#[test]
fn a_failing_mandatory_filter_fails_the_flush() {
    let path = tmp("escale");
    let mut escale = FilterPipeline::scaleoffset(ScaleType::FloatEScale, 2).unwrap();
    escale.filters[0].flags = FLAG_MANDATORY;
    let file = H5File::create(&path).unwrap();
    let ds = file
        .new_dataset::<f32>()
        .shape([16])
        .chunk(&[8])
        .filter_pipeline(escale)
        .create("d")
        .unwrap();
    ds.write_raw(&[1.5f32; 16]).unwrap();
    assert!(ds.flush().is_err());
    assert!(file.close().is_err());
    drop(ds);
    std::fs::remove_file(&path).ok();
}

/// The lzf, szip and blosc filters offer their compressor only the chunk's
/// own size, so a chunk that does not shrink fails them; libhdf5 with
/// hdf5plugin stores it raw under an optional one. A mandatory blosc, whose
/// write libhdf5 fails, stores the MEMCPYED copy.
#[test]
fn an_optional_compressor_skips_a_chunk_it_cannot_shrink() {
    let mut x = 0x9E37_79B9u32;
    let noise: Vec<i32> = (0..2048)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as i32
        })
        .collect();
    let mut compressors = vec![
        ("lzf", FILTER_LZF, vec![4, 261, 4096], false),
        ("szip", FILTER_SZIP, vec![169, 8, 32, 1024], false),
    ];
    if cfg!(feature = "blosc") {
        compressors.push(("blosc", FILTER_BLOSC, vec![2, 2, 4, 4096, 5, 1, 0], true));
    }
    for (name, id, cd_values, mandatory_grows) in compressors {
        let pipeline = |flags| FilterPipeline {
            filters: vec![Filter {
                id,
                flags,
                cd_values: cd_values.clone(),
                name: None,
            }],
        };
        for (data, mask) in [(&noise, 1), (&vec![0; 2048], 0)] {
            let path = tmp(name);
            let write = |flags| {
                let file = H5File::create(&path).unwrap();
                let ds = file
                    .new_dataset::<i32>()
                    .shape([2048])
                    .chunk(&[1024])
                    .filter_pipeline(pipeline(flags))
                    .create("d")?;
                ds.write_raw(data)?;
                file.close()
            };
            assert_eq!(
                write(FLAG_MANDATORY).is_ok(),
                mask == 0 || mandatory_grows,
                "{name} mandatory"
            );
            write(FLAG_OPTIONAL).unwrap();
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("d").unwrap();
            assert_eq!(&ds.read_raw::<i32>().unwrap(), data, "{name}");
            for c in 0..2 {
                let (raw, got) = ds.read_chunk_raw_at(&[c]).unwrap();
                assert_eq!(got, mask, "{name} chunk {c}");
                assert_eq!(raw.len() < 4096, mask == 0, "{name} chunk {c}");
            }
            drop(file);
            std::fs::remove_file(&path).ok();
        }
    }
}
