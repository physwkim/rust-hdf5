//! A whole-file listing fails over a group whose links do not read, or one
//! holding a link with no info, as `H5Ovisit` fails over such a file; a
//! lookup fails where it reaches either, as `H5Oexists_by_name` does, and
//! answers absent only where the name is not there. Fixtures from
//! `fixtures/gen_unread_links.py`, `gen_external_link_query.py`,
//! `gen_snod_entries.py`, `gen_dense_heap_block.py` and
//! `gen_user_defined_link.py`.

use rust_hdf5::swmr::{SwmrFileReader, SwmrFileWriter};
use rust_hdf5::{H5File, Hdf5Error};

const STAB: &str = "tests/fixtures/unread_links_stab.h5";
const COMPACT: &str = "tests/fixtures/unread_links_compact.h5";
const ROOT: &str = "tests/fixtures/unread_links_root.h5";
const EXT: &str = "tests/fixtures/unread_links_ext.h5";
const QUERY: &str = "tests/fixtures/external_link_query.h5";
const SNOD: &str = "tests/fixtures/snod_entries.h5";
const DENSE: &str = "tests/fixtures/dense_heap_block.h5";
const UD: &str = "tests/fixtures/user_defined_link.h5";

/// Files `H5Ovisit` fails over, in both libhdf5 versions.
const UNVISITABLE: [&str; 6] = [STAB, COMPACT, ROOT, QUERY, SNOD, DENSE];

fn unsupported<T: std::fmt::Debug>(what: &str, got: rust_hdf5::Result<T>) {
    assert!(
        matches!(got, Err(Hdf5Error::Unsupported(_))),
        "{what}: {got:?}"
    );
}

fn copy(src: &str, tag: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_visit_listing_{tag}_{}.h5",
        std::process::id()
    ));
    std::fs::copy(src, &path).unwrap();
    path
}

#[test]
fn a_file_listing_fails_where_h5ovisit_fails() {
    for path in UNVISITABLE {
        let file = H5File::open(path).unwrap();
        unsupported(path, file.dataset_names());
        unsupported(path, file.named_datatype_names());
        let swmr = SwmrFileReader::open(path).unwrap();
        unsupported(path, swmr.dataset_names());
        unsupported(path, swmr.group_paths());
    }
    // H5Ovisit follows hard links only, and an unregistered class has no
    // info to fail.
    let file = H5File::open(EXT).unwrap();
    assert!(file.dataset_names().unwrap().is_empty());
    let file = H5File::open(UD).unwrap();
    assert_eq!(file.dataset_names().unwrap(), ["d", "g/in"]);
    assert!(file.named_datatype_names().unwrap().is_empty());
    assert_eq!(
        SwmrFileReader::open(UD).unwrap().group_paths().unwrap(),
        ["g"]
    );
}

#[test]
fn a_file_listing_fails_in_write_mode_too() {
    for (src, tag) in [(STAB, "stab"), (COMPACT, "compact"), (QUERY, "query")] {
        let path = copy(src, tag);
        let file = H5File::open_rw(&path).unwrap();
        unsupported(src, file.dataset_names());
        unsupported(src, file.named_datatype_names());
        drop(file);
        let _ = std::fs::remove_file(&path);
    }
    let path = copy(UD, "ud");
    let file = H5File::open_rw(&path).unwrap();
    assert_eq!(file.dataset_names().unwrap(), ["d", "g/in"]);
    drop(file);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_lookup_fails_only_where_it_reaches_what_did_not_read() {
    let mut stab = SwmrFileReader::open(STAB).unwrap();
    assert!(stab.has_group("good").unwrap());
    assert!(!stab.has_group("good/zz").unwrap());
    // The second symbol-table node holds n04..n07: n075 is past it.
    assert!(!stab.has_group("snod/n075").unwrap());
    unsupported("heap/in0", stab.has_group("heap/in0"));
    unsupported("snod/n04", stab.has_group("snod/n04"));
    for name in ["heap/in0", "snod/n04"] {
        unsupported(name, stab.dataset_shape(name));
        unsupported(name, stab.dataset_filters(name));
        unsupported(name, stab.dataset_element_size(name));
        unsupported(name, stab.dataset_attr_names(name));
        unsupported(name, stab.dataset_attr_string(name, "a"));
    }
    assert_eq!(stab.dataset_shape("good/in1").unwrap(), [2]);
    for got in [
        stab.dataset_shape("good/zz").map(|_| ()),
        stab.dataset_element_size("good/zz").map(|_| ()),
    ] {
        assert!(matches!(got, Err(Hdf5Error::NotFound(_))), "{got:?}");
    }
    let ud = SwmrFileReader::open(UD).unwrap();
    unsupported("ud/x", ud.has_group("ud/x"));
}

#[test]
fn a_dataset_index_fails_where_its_lookup_fails() {
    let path = copy(COMPACT, "index");
    let w = SwmrFileWriter::open_append(&path).unwrap();
    assert!(w.dataset_index("good/in0").unwrap().is_some());
    assert_eq!(w.dataset_index("good/zz").unwrap(), None);
    unsupported("compact/in0", w.dataset_index("compact/in0"));
    unsupported("dense/in0", w.dataset_index("dense/in0"));
    drop(w);
    let _ = std::fs::remove_file(&path);
    let path = copy(UD, "index_ud");
    let w = SwmrFileWriter::open_append(&path).unwrap();
    unsupported("ud/x", w.dataset_index("ud/x"));
    assert!(w.dataset_index("g/in").unwrap().is_some());
    drop(w);
    let _ = std::fs::remove_file(&path);
}
