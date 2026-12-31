//! The byte that takes the length of the file to the disk.

use super::rewrites::{create, define, put, rank, C, KINDS};
use super::*;
use crate::io::file_handle::FileHandle;

const N: u64 = 40;

/// Chunk `c` as session `s` writes it, longer each time.
fn chunk(c: u64, s: u64) -> Vec<u8> {
    let mut bytes = noise(5 * c + 4, C as usize);
    bytes[(200 + 300 * s) as usize..].fill(0);
    bytes
}

/// `N` chunks, and room for as many.
fn made(kind: &str, path: &Path) {
    let w = create(kind, path);
    define(&w, kind, C * 2 * N).unwrap();
    (0..N).for_each(|c| put(&w, kind, c, &chunk(c, 0)).unwrap());
    w.close().unwrap();
}

/// What a session does: write a chunk as session `s` would.
type Puts<'a> = &'a [(std::ops::Range<u64>, u64)];
const REWRITE: Puts = &[(0..N, 1), (0..N, 2)];
const APPEND: Puts = &[(N..2 * N, 2)];

/// Whether every write and the close went through. A refused close is done
/// again with room for it.
fn session(kind: &str, path: &Path, puts: Puts) -> bool {
    let mut w = Hdf5Writer::open_append(path).unwrap();
    let mut puts = puts
        .iter()
        .flat_map(|(cs, s)| cs.clone().map(move |c| (c, *s)));
    let put = puts.try_for_each(|(c, s)| put(&w, kind, c, &chunk(c, s)));
    let closed = w.try_close(true);
    if closed.is_err() {
        DISK.set(None);
        w.try_close(true).unwrap();
    }
    put.is_ok() && closed.is_ok()
}

/// Every chunk as one of `of` left it, or none where that is none.
fn check(kind: &str, path: &Path, of: &[Puts], when: &str) {
    let r = Hdf5Reader::open(path).unwrap_or_else(|e| panic!("{when}: {e}"));
    for c in 0..2 * N {
        let (from, count) = ([c * C, 0], [C, 1]);
        let got = r.read_slice("d", &from[..rank(kind)], &count[..rank(kind)]);
        let got = got.unwrap_or_else(|e| panic!("{when}: chunk {c}: {e}"));
        let left = |puts: &Puts| {
            let of = puts.iter().rfind(|(cs, _)| cs.contains(&c));
            match of {
                Some((_, s)) => got == chunk(c, *s),
                None if c < N => got == chunk(c, 0),
                None => got.iter().all(|&b| b == 0),
            }
        };
        assert!(of.iter().any(left), "{when}: chunk {c}");
    }
}

fn kept(did: &[Did]) -> usize {
    did.iter().filter(|d| matches!(d, Did::Kept(_))).count()
}

fn synced(did: &[Did]) -> usize {
    did.iter().filter(|d| matches!(d, Did::Synced)).count()
}

#[test]
fn it_goes_after_a_block_that_ends_where_the_file_does() {
    let dir = TmpDir::new("synced-end");
    let h = FileHandle::create(&dir.file()).unwrap();
    for len in [1, 63, 64, 4096, 65536, 65537] {
        let block = vec![7; len as usize];
        h.write_at(0, &block).unwrap();
        h.flush().unwrap();
        h.set_eof(len).unwrap();
        h.sync_len(len).unwrap();
        let left = std::fs::read(dir.file()).unwrap();
        assert!(left[..len as usize] == block[..], "{len}");
        assert!(left.len() as u64 == len + u64::from(SYNCS_A_BYTE));
    }
}

/// Written past the handle, so that only the append keeps them apart. Where
/// there is none, `sync_len` relies on the handle holding every write.
#[cfg(target_os = "linux")]
#[test]
fn it_goes_over_no_block_written_meanwhile() {
    use super::file_length::written_meanwhile;
    use std::os::unix::fs::FileExt;
    let write = |_: &FileHandle, file: &std::fs::File, at, block: &[u8]| {
        file.write_all_at(block, at).unwrap();
    };
    written_meanwhile(100, 40_000, write, |h, _| h.sync_len(0).unwrap());
}

/// Whichever of them is refused, in the session or its close: the file is
/// synced as a whole, and no other such byte is tried.
#[test]
fn refused_it_is_not_missed() {
    let full = ErrorKind::StorageFull;
    for (&kind, puts) in KINDS[1..].iter().flat_map(|k| [(k, REWRITE), (k, APPEND)]) {
        let dir = TmpDir::new("synced-end");
        let path = dir.file();
        let base = dir.0.join("made.h5");
        made(kind, &base);
        for (why, stays) in [(ErrorKind::Unsupported, false), (full, false), (full, true)] {
            let mut refused = 0;
            loop {
                unlimited();
                std::fs::copy(&base, &path).unwrap();
                NO_SYNCED_BYTE.set(Some((refused, why, stays)));
                remember();
                let done = session(kind, &path, puts);
                let did = DID.take().unwrap();
                let tried = NO_SYNCED_BYTE.take().is_none();
                unlimited();
                let when = format!("{kind}, {puts:?}, {why:?}, stays {stays}, byte {refused}");
                assert!(done || stays, "{when}");
                // Refused half way, some are as they were before.
                let left = [&[], &puts[..1], puts];
                check(kind, &path, if done { &left[2..] } else { &left }, &when);
                if !tried {
                    break;
                }
                assert_eq!(kept(&did), refused, "{when}");
                assert!(synced(&did) > 0, "{when}");
                refused += 1;
            }
            // One put is all written by the close.
            match puts.len() {
                1 => assert_eq!(refused, 0, "{kind}"),
                _ if SYNCS_A_BYTE => assert!(refused > 1, "{kind}: {refused}"),
                _ => assert_eq!(refused, 1, "{kind}"),
            }
        }
    }
}

/// While the file cannot be opened once more it is synced as a whole. The
/// next byte tries again, unless there is no `/proc`.
#[cfg(target_os = "linux")]
#[test]
fn a_second_opening_refused_is_tried_again() {
    for (errno, passes) in [
        (libc::EMFILE, true),
        (libc::EACCES, true),
        (libc::ENOENT, false),
    ] {
        for ordered in [false, true] {
            let dir = TmpDir::new("synced-end");
            let mut h = FileHandle::create(&dir.file()).unwrap();
            h.write_at(0, &[7; 100]).unwrap();
            if ordered {
                h.order_writes().unwrap();
            }
            let step = |len| {
                let before = OPENINGS.get();
                remember();
                h.sync_len(len).unwrap();
                let did = DID.take().unwrap();
                (kept(&did), synced(&did), OPENINGS.get() - before)
            };
            let when = format!("errno {errno}, ordered {ordered}");
            NO_OPENING.set(Some(errno));
            assert_eq!(step(1000), (0, 1, 1), "{when}");
            assert_eq!(step(2000), (0, 1, usize::from(passes)), "{when}");
            unlimited();
            let (byte, whole) = if passes { (1, 0) } else { (0, 1) };
            assert_eq!(step(3000), (byte, whole, byte), "{when}");
            assert_eq!(step(4000), (byte, whole, 0), "{when}");
        }
    }
}

#[test]
fn a_session_syncs_once_a_step_and_only_for_what_it_rewrites() {
    let count = |of: &dyn Fn(&Hdf5Writer)| {
        let dir = TmpDir::new("synced-end");
        let w = create("ea", &dir.file());
        define(&w, "ea", C * 8000).unwrap();
        (0..4000).for_each(|c| put(&w, "ea", c, &chunk(c, 0)).unwrap());
        w.close().unwrap();
        let had = std::fs::metadata(dir.file()).unwrap().len();
        let w = Hdf5Writer::open_append(&dir.file()).unwrap();
        remember();
        of(&w);
        let did = DID.take().unwrap();
        let ends = did.iter().filter_map(|did| match did {
            Did::Wrote(at, bytes) if bytes.len() > 1 => Some(at + bytes.len() as u64),
            _ => None,
        });
        let grown = ends.max().unwrap().saturating_sub(had);
        w.close().unwrap();
        (kept(&did), synced(&did), grown)
    };
    // With no such byte the file is synced as often instead.
    let of = |bytes, whole| match SYNCS_A_BYTE {
        true => (bytes, whole),
        false => (0, bytes + whole),
    };
    let more = |w: &Hdf5Writer| (4000..8000).for_each(|c| put(w, "ea", c, &chunk(c, 2)).unwrap());
    let (kept, synced, grown) = count(&more);
    assert_eq!((kept, synced), (0, 0));
    assert!(grown > 3 << 20, "{grown}");
    let again = |w: &Hdf5Writer| (0..4000).for_each(|c| put(w, "ea", c, &chunk(c, 2)).unwrap());
    let (kept, synced, grown) = count(&again);
    assert_eq!((kept, synced), of(6, 0), "{grown} bytes");
    let flushed = |w: &Hdf5Writer| {
        for c in 4000..4020 {
            put(w, "ea", c, &chunk(c, 2)).unwrap();
            w.flush_dataset(at(w, "d")).unwrap();
        }
    };
    let (kept, synced, _) = count(&flushed);
    assert_eq!((kept, synced), of(5, 20));
}

/// A synced close syncs the file instead: the byte, cut off again, would cost
/// the next session a new extent on xfs.
#[test]
fn a_close_gets_none() {
    for &kind in &KINDS[1..] {
        let dir = TmpDir::new("synced-end");
        let base = dir.0.join("made.h5");
        made(kind, &base);
        let run = |sync: bool, fails: usize| {
            unlimited();
            std::fs::copy(&base, dir.file()).unwrap();
            let mut w = Hdf5Writer::open_append(&dir.file()).unwrap();
            for c in N..2 * N {
                put(&w, kind, c, &chunk(c, 2)).unwrap();
            }
            remember();
            fail_sync_after(fails);
            let closed = w.try_close(sync);
            drop(w);
            let did = DID.take().unwrap();
            unlimited();
            (closed.is_ok(), did)
        };
        let (done, did) = run(true, usize::MAX);
        assert!(done && kept(&did) == 0, "{kind}");
        check(kind, &dir.file(), &[APPEND], kind);
        for fails in 0..synced(&did) {
            let when = format!("{kind}, sync {fails}");
            assert!(!run(true, fails).0, "{when}");
            check(kind, &dir.file(), &[&[], APPEND], &when);
        }
        let (done, did) = run(false, 0);
        assert!(done && kept(&did) + synced(&did) == 0, "{kind}");
        check(kind, &dir.file(), &[APPEND], kind);
    }
}
