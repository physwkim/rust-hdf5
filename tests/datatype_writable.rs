//! A datatype the reader refuses, or that libhdf5 refuses to create, is
//! refused when a dataset, attribute or committed datatype is created with
//! it, so the writer cannot produce a file that does not open.

use std::path::PathBuf;

use rust_hdf5::format::messages::datatype::{CompoundMember, EnumMember};
use rust_hdf5::{BitPad, ByteOrder, DatatypeMessage, H5File};

fn path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_datatype_writable_{tag}_{}.h5",
        std::process::id()
    ))
}

fn zero_precision_u32() -> DatatypeMessage {
    DatatypeMessage::FixedPoint {
        size: 4,
        byte_order: ByteOrder::LittleEndian,
        signed: false,
        bit_offset: 0,
        bit_precision: 0,
        lsb_pad: BitPad::Zero,
        msb_pad: BitPad::Zero,
    }
}

fn empty_enum() -> DatatypeMessage {
    DatatypeMessage::enumeration(DatatypeMessage::u8_type(), Vec::<EnumMember>::new())
}

#[test]
fn a_dataset_of_a_refused_type_is_refused_and_leaves_its_name_free() {
    let p = path("dataset");
    let f = H5File::create(&p).unwrap();
    let f32_at = |name: &str, offset| CompoundMember {
        name: name.to_string(),
        offset,
        datatype: DatatypeMessage::f32_type(),
    };
    let overlapping = DatatypeMessage::compound(8, vec![f32_at("x", 0), f32_at("y", 2)]);
    let lossy_tag = DatatypeMessage::Opaque {
        size: 1,
        tag: "a\0b".to_string(),
    };
    assert!(f
        .new_dataset::<u32>()
        .shape([2])
        .datatype(zero_precision_u32())
        .create("x")
        .is_err());
    assert!(f
        .new_dataset::<u64>()
        .shape([2])
        .datatype(overlapping)
        .create("x")
        .is_err());
    assert!(f
        .new_dataset::<u8>()
        .shape([2])
        .datatype(empty_enum())
        .create("x")
        .is_err());
    assert!(f
        .new_dataset::<u8>()
        .shape([2])
        .datatype(lossy_tag)
        .create("x")
        .is_err());
    f.new_dataset::<u32>()
        .shape([2])
        .create("x")
        .unwrap()
        .write_raw(&[1u32, 2])
        .unwrap();
    f.close().unwrap();

    let f = H5File::open(&p).unwrap();
    assert_eq!(f.dataset("x").unwrap().read_raw::<u32>().unwrap(), [1, 2]);
    drop(f);
    std::fs::remove_file(&p).ok();
}

#[test]
fn an_attribute_of_a_refused_type_is_refused_and_keeps_the_value_it_would_replace() {
    let p = path("attribute");
    let f = H5File::create(&p).unwrap();
    f.set_attr_typed(
        "a",
        DatatypeMessage::u32_type(),
        7u32.to_le_bytes().to_vec(),
    )
    .unwrap();
    assert!(f
        .set_attr_typed("a", zero_precision_u32(), 8u32.to_le_bytes().to_vec())
        .is_err());
    f.close().unwrap();

    let f = H5File::open(&p).unwrap();
    assert_eq!(
        f.root_group().attr("a").unwrap().read_raw().unwrap(),
        7u32.to_le_bytes()
    );
    drop(f);
    std::fs::remove_file(&p).ok();
}

#[test]
fn a_committed_type_libhdf5_refuses_is_refused_and_leaves_its_name_free() {
    let p = path("committed");
    let f = H5File::create(&p).unwrap();
    assert!(f.commit_datatype("t", empty_enum()).is_err());
    f.commit_datatype("t", DatatypeMessage::f64_type()).unwrap();
    f.close().unwrap();

    assert!(H5File::open(&p).is_ok());
    std::fs::remove_file(&p).ok();
}
