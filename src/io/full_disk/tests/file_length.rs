//! The length of the file against the end its superblock states: libhdf5 asks
//! for the one, then reads the other, and refuses a file shorter than that.

use super::rewrites::{create, define, put, C};
use super::*;
use crate::format::superblock::{detect_superblock_version, SuperblockV0V1, SuperblockV2V3};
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

pub(super) fn end(superblock: &[u8]) -> u64 {
    match detect_superblock_version(superblock).unwrap() {
        0 | 1 => (SuperblockV0V1::decode(superblock).unwrap()).end_of_file_address,
        _ => (SuperblockV2V3::decode(superblock).unwrap()).end_of_file_address,
    }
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
            Did::Synced | Did::Kept(_) => {}
        }
        lens.push((long, written));
    }
    ends
}

/// How long the disk has the file after `did`.
fn on_disk(did: &[Did]) -> u64 {
    let (mut long, mut synced) = (0, 0);
    for did in did {
        match did {
            Did::Wrote(at, bytes) => long = long.max(at + bytes.len() as u64),
            Did::Cut(len) => long = *len,
            Did::Synced => synced = long,
            Did::Kept(len) => {
                long = long.max(*len);
                synced = synced.max(*len);
            }
        }
    }
    synced
}

/// But for the first few ends, before which only the disk has the length first.
#[test]
fn a_session_makes_the_file_longer_well_before_it_says_so() {
    let (did, left) = session(4000);
    let stated = stated(&did);
    let raised: Vec<_> = (stated.windows(2).filter(|w| w[0].1 < w[1].1)).collect();
    assert!(raised.len() > 4, "{stated:?}");
    for w in &raised[3..] {
        let (i, end, since) = w[1];
        assert!(since >= 200 << 10, "write {i} states {end}: {stated:?}");
    }
    for w in &raised[..3] {
        let (i, end, _) = w[1];
        assert!(on_disk(&did[..i]) >= end, "write {i} states {end}");
    }
    assert_eq!(end(&left), left.len() as u64);
}

/// A file cut shorter is one xfs writes out when it is closed.
#[test]
fn a_session_that_appends_leaves_the_file_no_longer_than_its_blocks() {
    for kind in ["fixed", "ea", "bt1"] {
        let dir = TmpDir::new("length-append");
        let w = create(kind, &dir.file());
        define(&w, kind, C * 3000).unwrap();
        (0..30).for_each(|c| put(&w, kind, c, &noise(c, C as usize)).unwrap());
        w.close().unwrap();
        let mut w = Hdf5Writer::open_append(&dir.file()).unwrap();
        remember();
        (30..3000).for_each(|c| put(&w, kind, c, &noise(c, C as usize)).unwrap());
        w.try_close(false).unwrap();
        let did = DID.take().unwrap();
        let mut long = 0;
        for did in did {
            match did {
                Did::Wrote(at, bytes) => long = long.max(at + bytes.len() as u64),
                Did::Cut(len) => assert!(len >= long, "{kind}: {long} cut to {len}"),
                Did::Kept(_) | Did::Synced => {}
            }
        }
        let left = std::fs::read(dir.file()).unwrap();
        let end = SuperblockV2V3::decode(&left).map(|sb| sb.end_of_file_address);
        assert!(
            end.map_or(kind == "bt1", |end| end == left.len() as u64),
            "{kind}"
        );
    }
}

/// Each once, before anything in the file names a block past the last one, and
/// when the file is that long and no longer.
#[test]
fn a_swmr_session_states_an_end_before_it_names_a_block_past_the_last() {
    const N: u64 = 40;
    let dir = TmpDir::new("length-swmr");
    let mut w = SwmrWriter::create(&dir.file()).unwrap();
    let u8_type = || DatatypeMessage::u8_type();
    let hole = w
        .create_grid_dataset("hole", u8_type(), &[1, 60000], &[1, 60000])
        .unwrap();
    let deflate = || FilterPipeline::deflate(1);
    let grid = w
        .create_grid_dataset_compressed("grid", u8_type(), &[N, C], &[1, C], deflate())
        .unwrap();
    let frames = w
        .create_streaming_dataset("frames", u8_type(), &[4096])
        .unwrap();
    w.write_chunk_at(hole, &[0, 0], &noise(0, 60000)).unwrap();
    // Room below the end the superblock states.
    w.writer_mut().delete_dataset("hole").unwrap();
    w.start_swmr().unwrap();
    let mut file = std::fs::read(dir.file()).unwrap();
    let chunk = |c: u64, turn: u64| {
        let mut chunk = noise(turn * N + c, C as usize);
        chunk[(C / 2 + turn * 20) as usize..].fill(7);
        chunk
    };
    let read = |bytes: &[u8], when: &str| {
        std::fs::write(dir.0.join("then.h5"), bytes).unwrap();
        let r = Hdf5Reader::open(&dir.0.join("then.h5"));
        r.unwrap_or_else(|e| panic!("{when}: {e}"))
    };
    for turn in 1..=10 {
        remember();
        for c in 0..N {
            w.write_chunk_at(grid, &[c, 0], &chunk(c, turn)).unwrap();
        }
        w.append_frame(frames, &noise(turn, 4096)).unwrap();
        w.flush().unwrap();
        let mut stated = end(&file);
        for (i, did) in DID.take().unwrap().into_iter().enumerate() {
            let when = format!("turn {turn}, write {i}");
            match did {
                Did::Wrote(at, bytes) => {
                    if at == 0 {
                        assert!(end(&bytes) > stated, "{when}: {stated} again");
                        stated = end(&bytes);
                    }
                    let to = at as usize + bytes.len();
                    file.resize(file.len().max(to), 0);
                    file[at as usize..to].copy_from_slice(&bytes);
                }
                Did::Cut(len) => file.resize(len as usize, 0),
                Did::Kept(_) | Did::Synced => panic!("{when}: synced"),
            }
            assert!(stated <= file.len() as u64, "{when}: {stated}");
            let r = read(&file, &when);
            for c in 0..N {
                let got = r.read_slice("grid", &[c, 0], &[1, C]);
                let got: Vec<u8> = got.unwrap_or_else(|e| panic!("{when}, chunk {c}: {e}"));
                let had = [chunk(c, turn - 1), chunk(c, turn)];
                assert!(turn == 1 || had.contains(&got), "{when}, chunk {c}");
            }
        }
        assert_eq!(stated, file.len() as u64, "turn {turn}");
        assert_eq!(file, std::fs::read(dir.file()).unwrap(), "turn {turn}");
    }
    w.close().unwrap();
}

/// It has no end to lower that a reader could have read just before the file
/// is cut there, and each is on the disk before it is stated.
#[test]
fn a_short_session_states_no_end_but_the_last() {
    let (did, left) = session(6);
    assert_eq!(end(&left), left.len() as u64);
    for (i, stated, _) in stated(&did) {
        assert!(stated <= left.len() as u64, "{stated} of {}", left.len());
        let long = on_disk(&did[..i]);
        assert!(long >= stated, "write {i} states {stated} before a sync");
    }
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
