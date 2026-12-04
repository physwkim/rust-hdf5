//! An `H5Type` impl whose `element_size()` is wrong, but any of whose bytes
//! form a value, is sound to write: every typed read sizes its view of a
//! `[T]` by `size_of::<T>()` and refuses the claim, touching nothing. Run
//! under Miri with `MIRIFLAGS="-Zmiri-recursive-validation
//! -Zmiri-disable-isolation" cargo miri test --test h5type_wrong_impl`.

use rust_hdf5::swmr::SwmrFileReader;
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
    match result {
        Err(Hdf5Error::TypeMismatch(e)) => {
            assert!(e.contains("claims 16-byte elements but is 8"), "{e}")
        }
        Err(e) => panic!("refused for another reason: {e}"),
        Ok(_) => panic!("not refused"),
    }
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
