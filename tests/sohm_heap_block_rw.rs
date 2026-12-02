//! A file whose shared-message heap has a block that does not read opens for
//! writing, as libhdf5 1.14.6 and 2.0 open it: the reopen leaves the table
//! and heap as found, and only the attributes in that block fail when read.
//! A session that changes no shared message leaves the file as it found it.
//! Fixture from `fixtures/gen_sohm_heap_block.py`.

use rust_hdf5::{H5File, Hdf5Error};

#[test]
fn a_shared_message_heap_with_a_block_that_does_not_read_opens_for_writing() {
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_sohm_heap_block_rw_{}.h5",
        std::process::id()
    ));
    std::fs::copy("tests/fixtures/sohm_heap_block.h5", &path).unwrap();
    let file = H5File::open_rw(&path).unwrap();
    for i in 0..30 {
        let group = file.root_group().group(&format!("g{i:02}")).unwrap();
        let read = group.attr("a").map(|a| a.read_numeric_as::<i64>().unwrap());
        match read {
            Err(Hdf5Error::Unsupported(_)) if (4..=8).contains(&i) => {}
            Ok(v) if !(4..=8).contains(&i) => {
                assert_eq!(v, (0..16).map(|k| k + 1000 * i).collect::<Vec<i64>>())
            }
            other => panic!("g{i:02}: {other:?}"),
        }
    }
    file.close().unwrap();
    assert!(
        std::fs::read(&path).unwrap()
            == std::fs::read("tests/fixtures/sohm_heap_block.h5").unwrap(),
        "the session changed the file"
    );
    std::fs::remove_file(&path).ok();
}
