//! Attributes kept in the shared-message heap beside a heap block that does
//! not read: `H5O__shared_read` reads each through only the blocks above it
//! and the one holding it (`H5HF_read`), so only those in that block fail.
//! Measured under libhdf5 1.14.6 and 2.0.0. Fixture from
//! `fixtures/gen_sohm_heap_block.py`.

use rust_hdf5::{H5File, Hdf5Error};

#[test]
fn a_shared_message_fails_only_when_its_own_heap_block_does_not_read() {
    let file = H5File::open("tests/fixtures/sohm_heap_block.h5").unwrap();
    for i in 0..30 {
        let group = file.root_group().group(&format!("g{i:02}")).unwrap();
        assert_eq!(group.header_attr_count().unwrap(), 1);
        let read = group.attr("a").map(|a| a.read_numeric_as::<i64>().unwrap());
        match read {
            Err(Hdf5Error::Unsupported(_)) if (4..=8).contains(&i) => {}
            Ok(v) if !(4..=8).contains(&i) => {
                assert_eq!(v, (0..16).map(|k| k + 1000 * i).collect::<Vec<i64>>())
            }
            other => panic!("g{i:02}: {other:?}"),
        }
    }
}

/// A SWMR reader reads a shared-message heap block whose checksum fails
/// again, as it does any metadata load, since it may be a writer's
/// half-written image: here the bad block with its signature mended and its
/// checksum broken instead, restored while a refresh retries.
#[test]
fn a_swmr_reader_reads_a_shared_message_heap_block_again_until_it_checks() {
    use rust_hdf5::swmr::SwmrFileReader;
    use rust_hdf5::FileLocking;
    use std::io::{Read, Seek, SeekFrom, Write};

    // The generator's broken block (the heap's second by offset).
    const BLOCK: usize = 0x3005;
    let mut bytes = std::fs::read("tests/fixtures/sohm_heap_block.h5").unwrap();
    assert_eq!(&bytes[BLOCK..BLOCK + 4], b"FHDX");
    bytes[BLOCK + 3] = b'B';
    let torn = BLOCK as u64 + 100;
    bytes[torn as usize] ^= 0xFF;
    let path = std::env::temp_dir().join(format!(
        "rust_hdf5_sohm_heap_block_swmr_{}.h5",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();

    let mut r = SwmrFileReader::open_with_locking(&path, FileLocking::Disabled).unwrap();
    assert!(r.group_attr_names("g05").is_err());
    assert_eq!(r.group_attr_names("g10").unwrap(), ["a"]);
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
    assert_eq!(r.group_attr_names("g05").unwrap(), ["a"]);
    drop(r);
    std::fs::remove_file(&path).ok();
}
