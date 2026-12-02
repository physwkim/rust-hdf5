//! A dense group whose link name index has a leaf that does not read:
//! `H5G__dense_lookup` finds a name with `H5B2_find`, which reads only the
//! nodes on the way to it, so a lookup fails only where its search descends
//! into that leaf; any other name is found, or absent, and the listing
//! fails. Measured under libhdf5 1.14.6 and 2.0.0 over the names of
//! `fixtures/gen_dense_link_index_node.py`, whose `.txt` carries each answer.

use rust_hdf5::{H5File, Hdf5Error, LinkClass};

#[test]
fn a_name_index_leaf_that_does_not_read_fails_only_the_lookups_under_it() {
    let file = H5File::open("tests/fixtures/dense_link_index_node.h5").unwrap();
    let plan = std::fs::read_to_string("tests/fixtures/dense_link_index_node.txt").unwrap();
    let group = file.root_group().group("g").unwrap();
    let listing = group.link_names();
    assert!(
        matches!(listing, Err(Hdf5Error::Unsupported(_))),
        "{listing:?}"
    );
    let mut found = 0;
    for line in plan.lines() {
        let (name, want) = line.split_once(' ').unwrap();
        match (want, group.link_class(name)) {
            ("found", Ok(LinkClass::Soft { .. })) => found += 1,
            ("absent", Err(Hdf5Error::NotFound(_))) => {}
            ("fails", Err(Hdf5Error::Unsupported(why))) => {
                assert!(why.contains("cannot be read whole"), "{why}")
            }
            (_, got) => panic!("{name}: want {want}, got {got:?}"),
        }
    }
    assert_eq!(found, 376);
}

/// A SWMR reader reads a name-index leaf whose checksum fails again, as it
/// does any metadata load, since it may be a writer's half-written image:
/// here the fixture's broken leaf, restored while a refresh retries.
#[test]
fn a_swmr_reader_reads_a_link_name_index_leaf_again_until_it_checks() {
    use rust_hdf5::swmr::SwmrFileReader;
    use rust_hdf5::FileLocking;
    use std::io::{Read, Seek, SeekFrom, Write};

    let bytes = std::fs::read("tests/fixtures/dense_link_index_node.h5").unwrap();
    // The generator's flipped byte: the first record of the third leaf.
    let torn = bytes
        .windows(4)
        .enumerate()
        .filter(|(_, w)| *w == b"BTLF")
        .nth(2)
        .unwrap()
        .0 as u64
        + 6;
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_dense_link_index_node_swmr_{}.h5",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();

    let mut r = SwmrFileReader::open_with_locking(&path, FileLocking::Disabled).unwrap();
    let unread = |r: &mut SwmrFileReader| match r.read_dataset_raw("g/l020") {
        Err(Hdf5Error::Unsupported(why)) => why.contains("cannot be read whole"),
        _ => false,
    };
    assert!(unread(&mut r));
    r.set_metadata_read_attempts(std::num::NonZeroU32::new(10_000).unwrap());
    let fixer = {
        let path = path.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(30));
            let mut f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap();
            let mut b = [0u8];
            f.seek(SeekFrom::Start(torn)).unwrap();
            f.read_exact(&mut b).unwrap();
            f.seek(SeekFrom::Start(torn)).unwrap();
            f.write_all(&[!b[0]]).unwrap();
        })
    };
    r.refresh().unwrap();
    fixer.join().unwrap();
    // Read whole, the soft link names nothing.
    let read = r.read_dataset_raw("g/l020");
    assert!(matches!(read, Err(Hdf5Error::NotFound(_))), "{read:?}");
    drop(r);
    std::fs::remove_file(&path).ok();
}
