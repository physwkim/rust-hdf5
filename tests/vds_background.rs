//! A virtual dataset read into the caller's buffer keeps the caller's bytes
//! where a source's compound has no member of the virtual one, as libhdf5
//! 1.14.6 and 2.0 keep them, whole or by selection, directly or through a
//! virtual source; an unmapped element is the fill value whole
//! (`tests/fixtures/gen_vds_background.py`).

use rust_hdf5::format::messages::datatype::CompoundMember;
use rust_hdf5::{DatatypeMessage, H5File, H5Type};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/vds_background.h5"
);

/// Each virtual dataset read, with the hyperslab its `slice_` reads.
const READS: [(&str, &[u64], &[u64]); 4] = [
    ("whole", &[1], &[2]),
    ("part", &[0], &[3]),
    ("block", &[0, 0], &[4, 3]),
    ("nested", &[3], &[3]),
];

#[derive(Clone, Copy)]
#[repr(transparent)]
struct Xyz([u8; 24]);

unsafe impl H5Type for Xyz {
    fn hdf5_type() -> DatatypeMessage {
        let member = |name: &str, offset, datatype| CompoundMember {
            name: name.into(),
            offset,
            datatype,
        };
        DatatypeMessage::Compound {
            size: 24,
            members: vec![
                member("x", 0, DatatypeMessage::i32_type()),
                member("y", 8, DatatypeMessage::f64_type()),
                member("z", 16, DatatypeMessage::i16_type()),
            ],
        }
    }
    fn element_size() -> usize {
        24
    }
}

fn image(elements: &[Xyz]) -> Vec<u8> {
    elements.iter().flat_map(|e| e.0).collect()
}

fn want(f: &H5File, name: &str) -> Vec<u8> {
    f.dataset(name).unwrap().read_raw::<u8>().unwrap()
}

#[test]
fn a_virtual_read_into_the_callers_buffer_keeps_its_bytes_as_libhdf5_does() {
    let f = H5File::open(FIXTURE).unwrap();
    for (name, starts, counts) in READS {
        let ds = f.dataset(name).unwrap();
        let n = ds.shape().unwrap().iter().product::<u64>() as usize;
        let mut out = vec![Xyz([0x77; 24]); n];
        ds.read_raw_into(&mut out).unwrap();
        assert_eq!(image(&out), want(&f, &format!("caller_{name}")), "{name}");

        let mut out = vec![Xyz([0x77; 24]); counts.iter().product::<u64>() as usize];
        ds.read_slice_into(&mut out, starts, counts).unwrap();
        assert_eq!(
            image(&out),
            want(&f, &format!("slice_{name}")),
            "{name} slice"
        );
    }
}

/// A read into a buffer of its own defines every byte: where no source
/// member lands, it holds what libhdf5 leaves in a zeroed buffer.
#[test]
fn a_virtual_read_into_its_own_buffer_zeroes_what_no_member_writes() {
    let f = H5File::open(FIXTURE).unwrap();
    for (name, starts, counts) in READS {
        let ds = f.dataset(name).unwrap();
        assert_eq!(
            ds.read_raw_bytes().unwrap(),
            want(&f, &format!("zeroed_{name}")),
            "{name}"
        );
        let slice = ds.read_slice::<Xyz>(starts, counts).unwrap();
        assert_eq!(
            image(&slice),
            want(&f, &format!("zslice_{name}")),
            "{name} slice"
        );
    }
}
