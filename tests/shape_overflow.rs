//! A caller's shape whose element count does not fit is refused, not wrapped
//! into a count the values happen to match.

use std::path::PathBuf;

use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::types::H5Type;
use rust_hdf5::{H5File, Result};

const H: usize = 1 << 32;
const HU: u64 = 1 << 32;

fn path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_shape_overflow_{tag}_{}.h5",
        std::process::id()
    ))
}

fn assert_refused(tag: &str, r: Result<()>) {
    let err = r.unwrap_err().to_string();
    assert!(
        err.contains("[4294967296, 4294967296]")
            && (err.contains("more elements than") || err.contains("overflows u64")),
        "{tag}: {err}"
    );
}

#[test]
fn an_h5file_shape_past_usize_is_refused() {
    let p = path("h5file");
    let f = H5File::create(&p).unwrap();
    let g = f.create_group("g").unwrap();
    let ds = f.new_dataset::<u8>().shape([1u64]).create("d").unwrap();
    let cases: Vec<(&str, Result<()>)> = vec![
        (
            "file numeric",
            f.set_attr_array_numeric_nd::<u8>("a", &[], &[H as u64, H as u64]),
        ),
        (
            "file string",
            f.set_attr_string_array_nd("b", &[], &[H as u64, H as u64]),
        ),
        (
            "group numeric",
            g.set_attr_array_numeric_nd::<u8>("a", &[], &[H as u64, H as u64]),
        ),
        (
            "group string",
            g.set_attr_string_array_nd("b", &[], &[H as u64, H as u64]),
        ),
        (
            "attr array",
            ds.new_attr::<u8>()
                .shape([H as u64, H as u64])
                .create("a")
                .and_then(|a| a.write_array::<u8>(&[])),
        ),
        (
            "attr strings",
            ds.new_attr::<u8>()
                .shape([H as u64, H as u64])
                .create("b")
                .and_then(|a| a.write_string_array(&[])),
        ),
        (
            "attr references",
            ds.new_attr::<u64>()
                .shape([H as u64, H as u64])
                .create("c")
                .and_then(|a| a.write_object_references(&[])),
        ),
        (
            "file vlen strings",
            f.write_vlen_strings_nd("s", &[], &[H as u64, H as u64])
                .map(|_| ()),
        ),
        (
            "group vlen strings",
            g.write_vlen_strings_nd("s", &[], &[H as u64, H as u64])
                .map(|_| ()),
        ),
    ];
    for (tag, r) in cases {
        assert_refused(tag, r);
    }
    drop(ds);
    drop(g);
    f.close().unwrap();

    let f = H5File::open(&p).unwrap();
    assert!(f.attr_names().unwrap().is_empty());
    assert!(f
        .root_group()
        .group("g")
        .unwrap()
        .attr_names()
        .unwrap()
        .is_empty());
    assert!(f.dataset("s").is_err() && f.dataset("g/s").is_err());
    drop(f);
    std::fs::remove_file(&p).ok();
}

#[test]
fn a_swmr_shape_past_usize_is_refused() {
    let p = path("swmr");
    let mut w = SwmrFileWriter::create(&p).unwrap();
    let ds = w.create_streaming_dataset::<u8>("d", &[1]).unwrap();
    let r = w.set_group_attr_array::<u8>("/", "a", &[HU, HU], &[]);
    assert_refused("group attr", r);
    let r = w.set_dataset_attr_array::<u8>(ds, "a", &[HU, HU], &[]);
    assert_refused("dataset attr", r);
    let r = w.write_dataset::<u8>("w", &[HU, HU], &[]).map(|_| ());
    assert_refused("write_dataset", r);
    let r = w
        .write_dataset_typed("t", u8::hdf5_type(), &[HU, HU], &[])
        .map(|_| ());
    assert_refused("write_dataset_typed", r);
    let tiled = w
        .create_streaming_dataset_tiled::<u8>("tiled", &[HU, HU], &[1, 1])
        .unwrap();
    let banded = w
        .create_streaming_dataset_chunked::<u8>("banded", &[HU, HU], &[2, 1, 1])
        .unwrap();
    w.start_swmr().unwrap();
    assert_refused("tiled frame", w.append_frame(tiled, &[]));
    assert_refused("banded frame", w.append_frame(banded, &[]));
    w.close().unwrap();

    let f = H5File::open(&p).unwrap();
    assert!(f.attr_names().unwrap().is_empty());
    assert!(f.dataset("w").is_err() && f.dataset("t").is_err());
    for name in ["tiled", "banded"] {
        assert_eq!(f.dataset(name).unwrap().shape(), [0, HU, HU]);
    }
    drop(f);
    std::fs::remove_file(&p).ok();
}
