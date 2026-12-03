//! An object whose dense attribute storage has a part that does not read
//! still counts its attributes, from the name index's header alone
//! (`H5A__get_ainfo`), and fails a lookup only where libhdf5's reaches that
//! part: a heap header that does not read fails every name, a heap block only
//! the names whose attribute it holds (`H5A__dense_btree2_name_compare` reads
//! the heap object of a record only on a hash match). Any listing fails.
//! Measured under libhdf5 1.14.6 and 2.0.0. Fixture from
//! `fixtures/gen_dense_attr_heap_block.py`.

use rust_hdf5::swmr::SwmrFileReader;
use rust_hdf5::{FileLocking, H5File, H5Group, Hdf5Error};

const FILE: &str = "tests/fixtures/dense_attr_heap_block.h5";

fn counted(file: &H5File, name: &str, count: u64) -> H5Group {
    let group = file.root_group().group(name).unwrap();
    assert_eq!(group.header_attr_count().unwrap(), count, "{name}");
    let listing = group.attr_names();
    assert!(
        matches!(listing, Err(Hdf5Error::Unsupported(_))),
        "{name}: {listing:?}"
    );
    group
}

fn assert_unread(group: &H5Group, attr: &str) {
    match group.attr(attr) {
        Err(Hdf5Error::Unsupported(why)) => assert!(why.contains("cannot be read whole"), "{why}"),
        other => panic!("{attr}: {:?}", other.map(|a| a.name().to_string())),
    }
    assert!(
        group.attr_unreadable_reason(attr).unwrap().is_some(),
        "{attr}"
    );
}

/// `unread`: the attributes whose lookup fails; the rest read back as
/// written. `zz` is absent unless `absent_fails`.
fn assert_attrs(group: &H5Group, unread: std::ops::Range<usize>, absent_fails: bool) {
    for i in 0..24 {
        let attr = format!("a{i:02}");
        if unread.contains(&i) {
            assert_unread(group, &attr);
            continue;
        }
        let want: Vec<i64> = (0..8).map(|v| v + 100 * i as i64).collect();
        let read = group.attr(&attr).unwrap().read_numeric_as::<i64>().unwrap();
        assert_eq!(read, want, "{attr}");
        assert_eq!(group.attr_unreadable_reason(&attr).unwrap(), None);
    }
    if absent_fails {
        assert_unread(group, "zz");
    } else {
        let absent = group.attr("zz").map(|a| a.name().to_string());
        assert!(matches!(absent, Err(Hdf5Error::NotFound(_))), "{absent:?}");
    }
}

#[test]
fn a_dense_attribute_heap_fails_only_the_lookups_that_reach_its_bad_part() {
    let file = H5File::open(FILE).unwrap();
    assert_attrs(&counted(&file, "header", 24), 0..24, true);
    assert_attrs(&counted(&file, "block", 24), 9..18, false);
}

/// A name-index leaf that does not read fails the lookups whose search
/// descends into it, `zz` among them, and no other.
#[test]
fn a_name_index_leaf_that_does_not_read_fails_only_the_names_under_it() {
    let file = H5File::open(FILE).unwrap();
    let group = counted(&file, "index", 40);
    let under = [0, 1, 2, 6, 10, 11, 12, 17, 18, 20, 23, 24, 25, 26, 30, 31];
    for i in 0..40 {
        let attr = format!("a{i:02}");
        if under.contains(&i) {
            assert_unread(&group, &attr);
            continue;
        }
        let want: Vec<i64> = (0..8).map(|v| v + 100 * i as i64).collect();
        let read = group.attr(&attr).unwrap().read_numeric_as::<i64>().unwrap();
        assert_eq!(read, want, "{attr}");
    }
    assert_unread(&group, "zz");
}

/// Open `bytes` as a SWMR reader whose listing of `group` fails while byte
/// `torn` is flipped, restore it while a refresh retries, and list again.
fn lists_whole_once_restored(bytes: Vec<u8>, group: &str, torn: u64) -> usize {
    use std::io::{Read, Seek, SeekFrom, Write};
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_dense_attr_heap_block_swmr_{group}_{}.h5",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    let mut r = SwmrFileReader::open_with_locking(&path, FileLocking::Disabled).unwrap();
    assert!(r.group_attr_names(group).is_err());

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
    let listed = r.group_attr_names(group).unwrap().len();
    drop(r);
    std::fs::remove_file(&path).ok();
    listed
}

/// A SWMR reader reads a part of the store whose checksum fails again, as it
/// does any metadata load, since it may be a writer's half-written image:
/// here the "header" heap header, and a direct block of the "block" heap with
/// its signature mended and its checksum broken instead (the heap header
/// mended too, or every refresh would retry it to the end).
#[test]
fn a_swmr_reader_reads_a_dense_attribute_heap_again_until_it_checks() {
    // The generator's flipped byte, the last of the 146 of the heap header
    // at 0x479; and the direct block whose signature it broke.
    const HEADER_TORN: u64 = 0x479 + 142;
    const BLOCK: usize = 0x3206;
    let bytes = std::fs::read(FILE).unwrap();
    assert_eq!(&bytes[0x479..0x47d], b"FRHP");
    assert_eq!(&bytes[BLOCK..BLOCK + 4], b"FHDX");
    assert_eq!(
        lists_whole_once_restored(bytes.clone(), "header", HEADER_TORN),
        24
    );

    let mut mended = bytes;
    mended[HEADER_TORN as usize] ^= 0xFF;
    mended[BLOCK + 3] = b'B';
    mended[BLOCK + 100] ^= 0xFF;
    assert_eq!(
        lists_whole_once_restored(mended, "block", BLOCK as u64 + 100),
        24
    );
}
