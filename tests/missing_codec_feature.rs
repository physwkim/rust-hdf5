//! A dataset created with a filter whose codec this build leaves out is
//! refused, by an error that names the cargo feature building it. libhdf5
//! 1.14.6 and 2.0 refuse a filter they do not have at H5Dcreate when it is
//! mandatory, and create an optional one, writing its chunks unfiltered
//! (`tests/fixtures/gen_missing_codec_feature.py unavailable`). A dataset
//! that already has such a filter keeps taking writes that way, as the
//! datasets of `missing_codec_feature.h5` do.

#![cfg(not(all(
    feature = "deflate",
    feature = "lz4",
    feature = "zstd",
    feature = "bzip2",
    feature = "blosc"
)))]

use rust_hdf5::format::messages::filter::{FilterPipeline, FLAG_OPTIONAL};
use rust_hdf5::H5File;

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_missing_codec_{name}_{}.h5",
        std::process::id()
    ))
}

#[cfg(any(not(feature = "deflate"), not(feature = "bzip2")))]
fn single(id: u16, flags: u16, cd_values: Vec<u32>) -> FilterPipeline {
    FilterPipeline {
        filters: vec![rust_hdf5::format::messages::filter::Filter {
            id,
            flags,
            cd_values,
            name: None,
        }],
    }
}

#[cfg(any(
    not(feature = "deflate"),
    not(feature = "zstd"),
    not(feature = "blosc")
))]
fn blosc(compressor: rust_hdf5::format::messages::filter::BloscCompressor) -> FilterPipeline {
    use rust_hdf5::format::messages::filter::BloscShuffle;
    FilterPipeline::blosc(compressor, 5, BloscShuffle::Byte).unwrap()
}

#[cfg(any(
    not(feature = "deflate"),
    not(feature = "zstd"),
    not(feature = "blosc")
))]
fn blosc2(compressor: rust_hdf5::format::messages::filter::Blosc2Compressor) -> FilterPipeline {
    use rust_hdf5::format::messages::filter::Blosc2Filter;
    FilterPipeline::blosc2(compressor, 5, Blosc2Filter::Shuffle).unwrap()
}

/// Each pipeline is refused at create by an error naming `feature`, and
/// leaves no dataset; a scalar dataset, which sets every optional filter
/// aside (`H5Z_ignore_filters`, H5Z.c:1109 at eeba6ab8), is created.
fn refused(feature: &str, pipelines: &[FilterPipeline]) {
    let path = tmp(feature);
    let file = H5File::create(&path).unwrap();
    for (i, pipeline) in pipelines.iter().enumerate() {
        let err = file
            .new_dataset::<i32>()
            .shape([16])
            .chunk(&[8])
            .filter_pipeline(pipeline.clone())
            .create("d")
            .err()
            .unwrap_or_else(|| panic!("{feature} pipeline {i} was created"));
        assert!(
            err.to_string().contains(&format!("'{feature}'")),
            "{feature} pipeline {i}: {err}"
        );
        assert!(file.dataset("d").is_err(), "{feature} pipeline {i}");
        if pipeline
            .filters
            .iter()
            .all(|f| f.flags & FLAG_OPTIONAL != 0)
        {
            let name = format!("scalar{i}");
            file.new_dataset::<i32>()
                .scalar()
                .filter_pipeline(pipeline.clone())
                .create(&name)
                .unwrap();
        }
    }
    file.close().unwrap();
    std::fs::remove_file(&path).ok();
}

/// A write to each dataset of the fixture stores its first chunk unfiltered,
/// with the filter's mask bit set.
fn written_raw(feature: &str, names: &[&str]) {
    let path = tmp(&format!("{feature}_fixture"));
    std::fs::copy(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/missing_codec_feature.h5"
        ),
        &path,
    )
    .unwrap();
    let values: Vec<i32> = (0..8).map(|i| -7 * i - 2).collect();
    let file = H5File::open_rw(&path).unwrap();
    for name in names {
        let ds = file.dataset(name).unwrap();
        ds.write_slice(&[0], &[8], &values).unwrap();
    }
    file.close().unwrap();
    let file = H5File::open(&path).unwrap();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    for name in names {
        let ds = file.dataset(name).unwrap();
        assert_eq!(
            ds.read_chunk_raw_at(&[0]).unwrap(),
            (bytes.clone(), 1),
            "{name}"
        );
    }
    drop(file);
    std::fs::remove_file(&path).ok();
}

#[cfg(not(feature = "deflate"))]
#[test]
fn without_deflate() {
    use rust_hdf5::format::messages::filter::{
        Blosc2Compressor, BloscCompressor, FILTER_DEFLATE, FLAG_MANDATORY,
    };
    let mut pipelines = vec![
        FilterPipeline::deflate(6),
        FilterPipeline::shuffle_deflate(6),
        single(FILTER_DEFLATE, FLAG_MANDATORY, vec![6]),
    ];
    let mut names = vec!["deflate"];
    if cfg!(feature = "blosc") {
        pipelines.extend([blosc(BloscCompressor::Zlib), blosc2(Blosc2Compressor::Zlib)]);
        names.extend(["blosc_zlib", "blosc2_zlib"]);
    }
    refused("deflate", &pipelines);
    let path = tmp("deflate_builder");
    let file = H5File::create(&path).unwrap();
    let err = file
        .new_dataset::<i32>()
        .shape([16])
        .chunk(&[8])
        .deflate(6)
        .create("d")
        .err()
        .unwrap();
    assert!(err.to_string().contains("'deflate'"), "{err}");
    drop(file);
    std::fs::remove_file(&path).ok();
    written_raw("deflate", &names);
}

#[cfg(not(feature = "lz4"))]
#[test]
fn without_lz4() {
    refused("lz4", &[FilterPipeline::lz4(), FilterPipeline::bshuf_lz4()]);
    written_raw("lz4", &["lz4", "bshuf_lz4"]);
}

#[cfg(not(feature = "zstd"))]
#[test]
fn without_zstd() {
    use rust_hdf5::format::messages::filter::{Blosc2Compressor, BloscCompressor};
    let mut pipelines = vec![
        FilterPipeline::zstd(3),
        FilterPipeline::bshuf_zstd(3).unwrap(),
    ];
    let mut names = vec!["zstd", "bshuf_zstd"];
    if cfg!(feature = "blosc") {
        pipelines.extend([blosc(BloscCompressor::Zstd), blosc2(Blosc2Compressor::Zstd)]);
        names.extend(["blosc_zstd", "blosc2_zstd"]);
    }
    refused("zstd", &pipelines);
    written_raw("zstd", &names);
}

#[cfg(not(feature = "bzip2"))]
#[test]
fn without_bzip2() {
    use rust_hdf5::format::messages::filter::FILTER_BZIP2;
    refused("bzip2", &[single(FILTER_BZIP2, FLAG_OPTIONAL, vec![9])]);
    written_raw("bzip2", &["bzip2"]);
}

#[cfg(not(feature = "blosc"))]
#[test]
fn without_blosc() {
    use rust_hdf5::format::messages::filter::{Blosc2Compressor, BloscCompressor};
    refused(
        "blosc",
        &[
            blosc(BloscCompressor::BloscLz),
            blosc(BloscCompressor::Zstd),
            blosc2(Blosc2Compressor::BloscLz),
        ],
    );
    written_raw(
        "blosc",
        &[
            "blosc",
            "blosc_zlib",
            "blosc_zstd",
            "blosc2",
            "blosc2_zlib",
            "blosc2_zstd",
        ],
    );
}
