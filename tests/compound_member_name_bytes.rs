//! Compound member names compare as stored, by the `strcmp` of
//! `H5O__dtype_decode_helper` (H5Odtype.c:403 at eeba6ab8): b"\xff" and
//! b"\xfe" name two members though both read back as U+FFFD, and only a
//! name stored twice is refused.

use std::path::Path;

use rust_hdf5::{DatatypeMessage, H5File};

#[test]
fn member_names_that_differ_only_as_bytes_are_two_members() {
    for stem in ["v1", "v2"] {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "tests/fixtures/compound_member_name_bytes_{stem}.h5"
        ));
        let f = H5File::open(&fixture).unwrap();
        let d = f.dataset("distinct").unwrap();
        match d.datatype().unwrap() {
            DatatypeMessage::Compound { size, members } => {
                assert_eq!(size, 8, "{stem}");
                let offsets: Vec<u32> = members.iter().map(|m| m.offset).collect();
                assert_eq!(offsets, [0, 4], "{stem}");
            }
            other => panic!("{stem}: {other:?}"),
        }
        let bytes = d.read_raw_bytes().unwrap();
        let values: Vec<i32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| i32::from_le_bytes(*v))
            .collect();
        assert_eq!(values, [1, 2, 3, 4], "{stem}");

        let same = f.dataset("same").map(|_| ()).unwrap_err().to_string();
        assert!(same.contains("appears twice"), "{stem}: {same}");
    }
}
