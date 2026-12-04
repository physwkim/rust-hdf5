//! An `H5Type` impl whose `element_size()` or datatype is wrong, but any of
//! whose bytes form a value, is sound to write: every typed read and write
//! sizes its view of a `[T]` by `size_of::<T>()` and refuses what does not
//! fit, touching nothing. Run under Miri with
//! `MIRIFLAGS="-Zmiri-recursive-validation -Zmiri-disable-isolation"
//! cargo miri test --test h5type_wrong_impl`.

use rust_hdf5::format::messages::datatype::CompoundMember;
use rust_hdf5::swmr::{SwmrFileReader, SwmrFileWriter};
use rust_hdf5::{Complex64, DatatypeMessage, H5File, H5Type, Hdf5Error};

/// Eight bytes that claim sixteen.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
struct Short([u8; 8]);

unsafe impl H5Type for Short {
    fn hdf5_type() -> DatatypeMessage {
        DatatypeMessage::Opaque {
            size: 16,
            tag: String::new(),
        }
    }
    fn element_size() -> usize {
        16
    }
}

/// Eight bytes whose datatype's one member lies at 4..12.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct Past([u8; 8]);

unsafe impl H5Type for Past {
    fn hdf5_type() -> DatatypeMessage {
        compound(8, 4)
    }
    fn element_size() -> usize {
        8
    }
}

/// Eight bytes whose datatype is sixteen.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct Wide([u8; 8]);

unsafe impl H5Type for Wide {
    fn hdf5_type() -> DatatypeMessage {
        compound(16, 0)
    }
    fn element_size() -> usize {
        8
    }
}

/// A compound of `size` bytes with one `u64` member at `offset`.
fn compound(size: u32, offset: u32) -> DatatypeMessage {
    DatatypeMessage::Compound {
        size,
        members: vec![CompoundMember {
            name: "x".into(),
            offset,
            datatype: DatatypeMessage::u64_type(),
        }],
    }
}

const UNTOUCHED: Short = Short([0x5a; 8]);

fn temp(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rust_hdf5_h5type_wrong_impl_{tag}_{}.h5",
        std::process::id()
    ))
}

/// `result` is the refusal of `Short`'s claim.
#[track_caller]
fn refused<T>(result: rust_hdf5::Result<T>) {
    refused_for(result, "claims 16-byte elements but is 8");
}

#[track_caller]
fn refused_for<T>(result: rust_hdf5::Result<T>, why: &str) {
    match result {
        Err(Hdf5Error::TypeMismatch(e)) => assert!(e.contains(why), "{e}"),
        Err(e) => panic!("refused for another reason: {e}"),
        Ok(_) => panic!("not refused"),
    }
}

/// Every typed write of `values` refuses them for `why` before it changes
/// the file.
fn writes_refuse<T: H5Type>(tag: &str, values: [T; 2], why: &str) {
    let path = temp(tag);
    let f = H5File::create(&path).unwrap();
    refused_for(f.set_attr_numeric("a", &values[0]), why);
    let ds = f
        .new_dataset::<T>()
        .datatype(DatatypeMessage::u64_type())
        .shape([2])
        .create("d")
        .unwrap();
    refused_for(ds.write_raw(&values), why);
    let attr = ds.new_attr::<u64>().shape([2]).create("w").unwrap();
    refused_for(attr.write_array(&values), why);
    refused_for(f.set_attr_array_numeric("aa", &values), why);
    let g = f.create_group("g").unwrap();
    refused_for(g.set_attr_numeric("a", &values[0]), why);
    refused_for(g.set_attr_array_numeric("aa", &values), why);
    refused_for(f.write_vlen_numeric("v", &[&values]), why);
    f.close().unwrap();
    let f = H5File::open(&path).unwrap();
    assert!(f.attr("a").is_err() && f.attr("aa").is_err());
    drop(f);
    std::fs::remove_file(&path).ok();

    let mut w = SwmrFileWriter::create(&path).unwrap();
    refused_for(w.write_dataset("s", &[2], &values), why);
    let ds = w.write_dataset("u", &[1], &[0u64]).unwrap();
    refused_for(w.set_dataset_attr_numeric(ds, "a", &values[0]), why);
    refused_for(w.set_group_attr_array("/", "aa", &[2], &values), why);
    w.close().unwrap();
    let f = H5File::open(&path).unwrap();
    assert!(f.dataset("s").is_err() && f.attr("aa").is_err());
    drop(f);
    std::fs::remove_file(&path).ok();
}

#[test]
fn a_write_refuses_an_element_size_that_is_not_the_types() {
    writes_refuse(
        "short",
        [Short([1; 8]); 2],
        "claims 16-byte elements but is 8",
    );
}

#[test]
fn a_write_refuses_a_datatype_that_does_not_fit_the_type() {
    writes_refuse("past", [Past([2; 8]); 2], "does not fit");
    writes_refuse("wide", [Wide([3; 8]); 2], "does not fit");
}

#[test]
fn a_read_refuses_an_element_size_that_is_not_the_types() {
    let path = temp("read");
    let f = H5File::create(&path).unwrap();
    let values = [1.0, 2.0, 3.0].map(|re| Complex64 { re, im: -re });
    let ds = f.new_dataset::<Complex64>().shape([3]).create("d").unwrap();
    ds.write_raw(&values).unwrap();
    f.set_attr_typed("a", Short::hdf5_type(), vec![7; 16])
        .unwrap();
    f.close().unwrap();

    let f = H5File::open(&path).unwrap();
    let ds = f.dataset("d").unwrap();
    let mut out = [UNTOUCHED; 3];
    refused(ds.read_raw_into(&mut out));
    refused(ds.read_slice_into(&mut out[..1], &[1], &[1]));
    assert_eq!(out, [UNTOUCHED; 3]);
    refused(ds.read_raw::<Short>());
    refused(ds.read_slice::<Short>(&[0], &[2]));
    refused(ds.read_hyperslab::<Short>(&[0], &[2], &[2], &[1]));
    refused(ds.read_points::<Short>(&[vec![2]]));
    refused(f.attr("a").unwrap().read_numeric::<Short>());
    #[cfg(feature = "mmap")]
    refused(ds.read_mapped::<Short>());
    drop(f);

    let mut r = SwmrFileReader::open(&path).unwrap();
    refused(r.read_dataset::<Short>("d"));
    refused(r.read_slice::<Short>("d", &[0], &[1]));
    drop(r);
    std::fs::remove_file(&path).ok();
}
