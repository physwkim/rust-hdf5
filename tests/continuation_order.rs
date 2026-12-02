//! libhdf5 loads continuation chunks in the order their messages are found,
//! first found first (H5Oint.c:1040 at eeba6ab8), and that is the header order
//! an attribute lookup decodes in. Chunk 0 here holds two continuation
//! messages; one of the attributes they lead to does not decode.

use std::path::Path;

use rust_hdf5::{H5File, Hdf5Error};

fn reached(stem: &str, attr: &str) -> bool {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("tests/fixtures/continuation_order_{stem}.h5"));
    let f = H5File::open(path).unwrap();
    match f.dataset("d").unwrap().attr(attr) {
        Ok(_) => true,
        Err(Hdf5Error::NotFound(e)) => panic!("{stem} {attr}: {e}"),
        Err(e) => {
            assert!(e.to_string().contains("version: 9"), "{stem} {attr}: {e}");
            false
        }
    }
}

#[test]
fn a_lookup_decodes_continuation_chunks_first_found_first() {
    for v in ["v1", "v2"] {
        for attr in ["big0", "big1", "big2", "late"] {
            assert!(!reached(&format!("{v}_first_bad"), attr), "{v} {attr}");
            assert_eq!(
                reached(&format!("{v}_second_bad"), attr),
                attr != "late",
                "{v} {attr}"
            );
        }
    }
}
