//! The length of the file against the end its superblock states: libhdf5 asks
//! for the one, then reads the other, and refuses a file shorter than that.

use super::rewrites::{create, define, put, C};
use super::*;
use crate::format::superblock::SuperblockV2V3;
use crate::io::file_handle::FileHandle;

/// What a session of `chunks` more chunks, flushed after every hundred, does to
/// the file, and what is left.
fn session(chunks: u64) -> (Vec<Did>, Vec<u8>) {
    unlimited();
    let dir = TmpDir::new(&format!("length-{chunks}"));
    let w = create("ea", &dir.file());
    define(&w, "ea", C * (1 + chunks)).unwrap();
    put(&w, "ea", 0, &noise(1, C as usize)).unwrap();
    w.close().unwrap();
    let had = std::fs::metadata(dir.file()).unwrap().len();
    let w = Hdf5Writer::open_append(&dir.file()).unwrap();
    write_uncached();
    remember();
    for c in 1..=chunks {
        put(&w, "ea", c, &noise(5 * c + 4, C as usize)).unwrap();
        if c % 100 == 0 {
            w.flush_dataset(at(&w, "d")).unwrap();
        }
    }
    w.close().unwrap();
    let did = DID.take().unwrap();
    unlimited();
    let did = std::iter::once(Did::Cut(had)).chain(did).collect();
    (did, std::fs::read(dir.file()).unwrap())
}

fn end(superblock: &[u8]) -> u64 {
    let sb = SuperblockV2V3::decode(superblock).unwrap();
    sb.end_of_file_address
}

/// The ends stated in `did`: the place there, the end, and the bytes written
/// since the file was that long.
fn stated(did: &[Did]) -> Vec<(usize, u64, u64)> {
    let (mut long, mut written) = (0, 0);
    let mut lens = Vec::new();
    let mut ends = Vec::new();
    for (i, did) in did.iter().enumerate() {
        match did {
            Did::Wrote(0, bytes) => {
                let end = end(bytes);
                let since = lens.iter().rev().take_while(|(len, _)| *len >= end).last();
                ends.push((i, end, since.map_or(0, |(_, then)| written - then)));
            }
            Did::Wrote(at, bytes) => {
                long = long.max(at + bytes.len() as u64);
                written += bytes.len() as u64;
            }
            Did::Cut(len) => long = *len,
            Did::Synced => {}
        }
        lens.push((long, written));
    }
    ends
}

#[test]
fn a_session_makes_the_file_longer_well_before_it_says_so() {
    let (did, left) = session(4000);
    let stated = stated(&did);
    let raised: Vec<_> = (stated.windows(2).filter(|w| w[0].1 < w[1].1)).collect();
    assert!(raised.len() > 3, "{stated:?}");
    for w in raised {
        let (i, end, since) = w[1];
        assert!(since >= 200 << 10, "write {i} states {end}: {stated:?}");
    }
    assert_eq!(end(&left), left.len() as u64);
}

/// It has no end to lower that a reader could have read just before the file
/// is cut there, and each is on the disk before it is stated.
#[test]
fn a_short_session_states_no_end_but_the_last() {
    let (did, left) = session(6);
    assert_eq!(end(&left), left.len() as u64);
    for (i, stated, _) in stated(&did) {
        assert!(stated <= left.len() as u64, "{stated} of {}", left.len());
        let synced = did[..i].iter().rposition(|did| matches!(did, Did::Synced));
        let long = did[..synced.unwrap_or(0)].iter().any(|did| match did {
            Did::Wrote(at, bytes) => at + bytes.len() as u64 >= stated,
            Did::Cut(len) => *len >= stated,
            Did::Synced => false,
        });
        assert!(long, "write {i} states {stated} before a sync");
    }
}

/// What its readers follow lies in the file, in that order: the blocks, then
/// one superblock a flush, and nothing for blocks to come.
#[test]
fn a_swmr_session_states_an_end_once_a_flush() {
    let dir = TmpDir::new("length-swmr");
    let mut w = SwmrWriter::create(&dir.file()).unwrap();
    let u8_type = DatatypeMessage::u8_type();
    let i = w
        .create_streaming_dataset("frames", u8_type, &[4096])
        .unwrap();
    w.start_swmr().unwrap();
    remember();
    for frame in 0..200 {
        w.append_frame(i, &noise(frame, 4096)).unwrap();
        if frame % 10 == 9 {
            w.flush().unwrap();
        }
    }
    let did = DID.take().unwrap();
    let mut long = 0;
    let mut ends = 0;
    for did in did {
        match did {
            Did::Wrote(0, superblock) => {
                assert!(end(&superblock) <= long, "{ends}");
                ends += 1;
            }
            Did::Wrote(at, bytes) => long = long.max(at + bytes.len() as u64),
            Did::Cut(len) => panic!("made {len} long"),
            Did::Synced => panic!("synced"),
        }
    }
    assert_eq!(ends, 20);
    w.close().unwrap();
}

/// Blocks `write` puts past the end of the file, by threads of their own,
/// while `meanwhile` is done over and over with the number of those begun.
pub(super) fn written_meanwhile(
    block: usize,
    blocks: u64,
    write: impl Fn(&FileHandle, &std::fs::File, u64, &[u8]) + Sync,
    meanwhile: impl Fn(&FileHandle, u64),
) {
    use std::sync::atomic::{AtomicU64, Ordering};
    let dir = TmpDir::new("length-threads");
    let h = FileHandle::create(&dir.file()).unwrap();
    let file = std::fs::OpenOptions::new().write(true).open(dir.file());
    let (file, next) = (file.unwrap(), AtomicU64::new(0));
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| loop {
                let n = next.fetch_add(1, Ordering::Relaxed);
                if n >= blocks {
                    break;
                }
                write(&h, &file, n * block as u64, &vec![n as u8 | 1; block]);
            });
        }
        while next.load(Ordering::Relaxed) < blocks {
            meanwhile(&h, next.load(Ordering::Relaxed));
        }
    });
    h.flush().unwrap();
    let left = std::fs::read(dir.file()).unwrap();
    let left = left.chunks_exact(block).take(blocks as usize);
    assert_eq!(left.len() as u64, blocks);
    for (n, left) in left.enumerate() {
        assert!(left.iter().all(|&b| b == n as u8 | 1), "block {n}");
    }
}

#[test]
fn a_file_made_longer_loses_no_block_written_meanwhile() {
    const BLOCK: usize = 70_000;
    let write =
        |h: &FileHandle, _: &std::fs::File, at, block: &[u8]| h.write_at(at, block).unwrap();
    written_meanwhile(BLOCK, 4000, write, |h, n| {
        h.extend_to(n * BLOCK as u64).unwrap();
    });
}
