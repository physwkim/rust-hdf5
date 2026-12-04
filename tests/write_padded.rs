//! A typed write of `#[repr(C)]` structs reads only the bytes their datatype
//! describes and stores zeros where it describes none, through every write
//! that takes a `&[T]`; libhdf5's h5dump reads the values back. Run under
//! Miri with `MIRIFLAGS="-Zmiri-recursive-validation -Zmiri-disable-isolation"
//! cargo miri test --test write_padded`.

pub mod common;

use std::path::{Path, PathBuf};

use rust_hdf5::format::messages::datatype::CompoundMember;
use rust_hdf5::swmr::SwmrFileWriter;
use rust_hdf5::{DatatypeMessage, H5File, H5Type};

/// Padding at 4..8.
#[derive(Clone, Copy)]
#[repr(C)]
struct Xy {
    x: i32,
    y: f64,
}

/// Padding at 4..8, 20..24 and 34..40.
#[derive(Clone, Copy)]
#[repr(C)]
struct Pair {
    xy: [Xy; 2],
    z: u16,
}

fn member(name: &str, offset: u32, datatype: DatatypeMessage) -> CompoundMember {
    CompoundMember {
        name: name.into(),
        offset,
        datatype,
    }
}

unsafe impl H5Type for Xy {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::Compound {
            size: 16,
            members: vec![
                member("x", 0, DatatypeMessage::i32_type()),
                member("y", 8, DatatypeMessage::f64_type()),
            ],
        }
    }
    fn element_size() -> usize {
        16
    }
}

unsafe impl H5Type for Pair {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::Compound {
            size: 40,
            members: vec![
                member(
                    "xy",
                    0,
                    DatatypeMessage::Array {
                        dims: vec![2],
                        base: Box::new(Xy::hdf5_type()),
                    },
                ),
                member("z", 32, DatatypeMessage::u16_type()),
            ],
        }
    }
    fn element_size() -> usize {
        40
    }
}

const VALUES: [Pair; 2] = [
    Pair {
        xy: [Xy { x: -3, y: 0.5 }, Xy { x: 7, y: 1.25 }],
        z: 11,
    },
    Pair {
        xy: [Xy { x: 100, y: -2.0 }, Xy { x: 0, y: 8.0 }],
        z: 65535,
    },
];

/// The stored image of `values`: each member's bytes, zeros between.
fn image(values: &[Pair]) -> Vec<u8> {
    let mut out = Vec::new();
    for pair in values {
        for xy in pair.xy {
            out.extend(xy.x.to_le_bytes());
            out.extend([0; 4]);
            out.extend(xy.y.to_le_bytes());
        }
        out.extend(pair.z.to_le_bytes());
        out.extend([0; 6]);
    }
    out
}

/// `pair` as h5dump prints it, whitespace collapsed.
fn element(pair: &Pair) -> String {
    let xy = |xy: &Xy| format!("{{ {}, {} }}", xy.x, xy.y);
    format!(
        "{{ [ {}, {} ], {} }}",
        xy(&pair.xy[0]),
        xy(&pair.xy[1]),
        pair.z
    )
}

/// `values` as h5dump prints them, whitespace collapsed.
fn dumped(values: &[Pair]) -> String {
    let all: Vec<String> = values
        .iter()
        .enumerate()
        .map(|(i, p)| format!("({i}): {}", element(p)))
        .collect();
    all.join(", ")
}

fn temp(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_write_padded_{tag}_{}.h5",
        std::process::id()
    ))
}

/// What h5dump prints for each `(option, object)` it is given, as `want`.
fn libhdf5_reads(path: &Path, objects: &[(&str, &str, String)]) {
    if cfg!(miri) {
        return;
    }
    let Some(h5dump) = common::h5_tool("h5dump") else {
        return;
    };
    for (option, object, want) in objects {
        let out = std::process::Command::new(&h5dump)
            .args([option, object])
            .arg(path)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            out.status.success() && flat.contains(want.as_str()),
            "{object}: {text}"
        );
    }
}

#[test]
fn h5file_writes_store_zeros_in_padding() {
    let path = temp("file");
    let f = H5File::create(&path).unwrap();
    let ds = f.new_dataset::<Pair>().shape([2]).create("d").unwrap();
    ds.write_raw(&VALUES).unwrap();
    let attr = ds.new_attr::<Pair>().shape([2]).create("w").unwrap();
    attr.write_array(&VALUES).unwrap();
    f.set_attr_numeric("a", &VALUES[0]).unwrap();
    f.set_attr_array_numeric("aa", &VALUES).unwrap();
    let g = f.create_group("g").unwrap();
    g.set_attr_numeric("a", &VALUES[1]).unwrap();
    g.set_attr_array_numeric("aa", &VALUES).unwrap();
    f.write_vlen_numeric("v", &[&VALUES[..1], &VALUES]).unwrap();
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    let ds = f.dataset("d").unwrap();
    assert_eq!(ds.read_raw_bytes().unwrap(), image(&VALUES), "d");
    assert_eq!(ds.attr("w").unwrap().read_raw().unwrap(), image(&VALUES));
    assert_eq!(
        f.attr("a").unwrap().read_raw().unwrap(),
        image(&VALUES[..1])
    );
    assert_eq!(f.attr("aa").unwrap().read_raw().unwrap(), image(&VALUES));
    let g = f.root_group().group("g").unwrap();
    assert_eq!(
        g.attr("a").unwrap().read_raw().unwrap(),
        image(&VALUES[1..])
    );
    assert_eq!(g.attr("aa").unwrap().read_raw().unwrap(), image(&VALUES));
    assert_eq!(
        f.dataset("v").unwrap().read_vlen_bytes().unwrap(),
        [image(&VALUES[..1]), image(&VALUES)]
    );
    drop(f);
    libhdf5_reads(
        &path,
        &[
            ("-d", "/d", dumped(&VALUES)),
            ("-a", "/d/w", dumped(&VALUES)),
            ("-a", "/a", dumped(&VALUES[..1])),
            ("-a", "/aa", dumped(&VALUES)),
            ("-a", "/g/a", dumped(&VALUES[1..])),
            ("-a", "/g/aa", dumped(&VALUES)),
            (
                "-d",
                "/v",
                format!(
                    "(0): ({}), (1): ({}, {})",
                    element(&VALUES[0]),
                    element(&VALUES[0]),
                    element(&VALUES[1])
                ),
            ),
        ],
    );
    std::fs::remove_file(&path).ok();
}

#[test]
fn swmr_writes_store_zeros_in_padding() {
    let path = temp("swmr");
    let mut w = SwmrFileWriter::create(&path).unwrap();
    let ds = w.write_dataset("d", &[2], &VALUES).unwrap();
    w.set_dataset_attr_numeric(ds, "a", &VALUES[0]).unwrap();
    w.set_group_attr_array("/", "aa", &[2], &VALUES).unwrap();
    w.close().unwrap();

    let f = H5File::open(&path).unwrap();
    let ds = f.dataset("d").unwrap();
    assert_eq!(ds.read_raw_bytes().unwrap(), image(&VALUES), "d");
    assert_eq!(
        ds.attr("a").unwrap().read_raw().unwrap(),
        image(&VALUES[..1])
    );
    assert_eq!(f.attr("aa").unwrap().read_raw().unwrap(), image(&VALUES));
    drop(f);
    libhdf5_reads(
        &path,
        &[
            ("-d", "/d", dumped(&VALUES)),
            ("-a", "/d/a", dumped(&VALUES[..1])),
            ("-a", "/aa", dumped(&VALUES)),
        ],
    );
    std::fs::remove_file(&path).ok();
}
