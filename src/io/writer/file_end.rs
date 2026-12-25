//! The end the superblock in the file states. libhdf5 follows no address past
//! it, and opens no file that is shorter. So before anything in the file names
//! a block past it, the file is made longer and the superblock says so: where
//! the disk writes the superblock over by taking a new block, a later write of
//! it may be refused.
//!
//! libhdf5 asks for the length first and reads the superblock after it, so a
//! file that takes both between the two is refused as truncated. The file is
//! therefore made longer well before the superblock says so, but only in a
//! session that states one end after the other: it is cut at the close, and
//! xfs writes a file cut shorter out as soon as it is closed. A power cut can
//! leave the superblock without the length, so that is on the disk first, but
//! for a close that does not sync.

use super::*;

/// How far the blocks written go between two times the file is made longer: as
/// far as the file has come, within these.
const STEP: std::ops::RangeInclusive<u64> = 256 << 10..=16 << 20;

/// The ends a session states before it makes the file longer for the next: for
/// a few chunks rewritten the cut at the close would cost more.
const FEW: u32 = 3;

pub(super) struct FileEnd {
    /// What the superblock states, zero while the file has none.
    stated: Counter,
    /// The highest end one that may still reach the disk states: the file is
    /// not cut below.
    kept: Counter,
    /// The file is made longer before a block that ends past this is written.
    due: Counter,
    ahead: Lock<Ahead>,
}

/// How long the file was made for blocks to come.
struct Ahead {
    now: u64,
    /// The length it had until then, for a step at least.
    before: u64,
    /// How long the disk has it at least.
    synced: u64,
    /// The ends stated so far, up to `FEW`.
    raised: u32,
    session: Session,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Session {
    Open,
    /// No blocks come but those of the close: no end is stated that it has to
    /// lower again, for a reader to see just before the file is cut there.
    Closing {
        sync: bool,
    },
    /// Its readers follow addresses past the end, so only what they are to
    /// find is written, in the order issued: `write_superblock` states it.
    Swmr,
}

impl FileEnd {
    pub(super) fn at(stated: u64) -> Self {
        FileEnd {
            stated: Counter::at(stated),
            kept: Counter::at(stated),
            due: Counter::at(u64::MAX),
            ahead: Lock::new(Ahead {
                now: stated,
                before: stated,
                synced: 0,
                raised: 0,
                session: Session::Open,
            }),
        }
    }

    pub(super) fn stated(&self) -> u64 {
        self.stated.get()
    }

    pub(super) fn kept(&self) -> u64 {
        self.kept.get()
    }

    /// The superblock in the file states `end` by now.
    pub(super) fn set(&self, end: u64) {
        self.kept.raise(end);
        self.stated.set(end);
    }

    /// A new block that ends at `end` is about to be written.
    pub(super) fn make_room(&self, handle: &FileHandle, end: u64) {
        if self.stated() > 0 && end > self.due.get() {
            let mut ahead = self.ahead.lock();
            if end > self.due.get() {
                self.lengthen(handle, &mut ahead, end);
            }
        }
    }

    /// Refused, the file is made as long as it must be when that is stated.
    fn lengthen(&self, handle: &FileHandle, ahead: &mut Ahead, end: u64) {
        let step = end.clamp(*STEP.start(), *STEP.end());
        let now = end.saturating_add(2 * step);
        if handle.extend_to(now).is_ok() {
            ahead.before = std::mem::replace(&mut ahead.now, now);
        }
        self.due.set(end.saturating_add(step));
    }

    /// Have the superblock, if the file has one, state `end` or more.
    pub(super) fn cover(&self, handle: &FileHandle, end: u64) -> IoResult<()> {
        if self.stated() == 0 || end <= self.stated() {
            return Ok(());
        }
        let mut ahead = self.ahead.lock();
        if end <= self.stated() {
            return Ok(());
        }
        match ahead.session {
            Session::Open => {}
            Session::Closing { sync } => {
                // It writes all of it out in any case, and a byte past the end
                // would have to be cut off: on xfs the blocks of the next
                // session then lie apart from those of this one.
                if sync && end > ahead.synced {
                    handle.extend_to(end)?;
                    handle.sync_data()?;
                    ahead.synced = end;
                }
                return self.raise(handle, end);
            }
            Session::Swmr => {
                self.kept.raise(end);
                return Ok(());
            }
        }
        // Before the file is made longer too: xfs writes out all there is past
        // the length the disk has.
        if end > ahead.synced {
            Self::sync(handle, &mut ahead, end)?;
        }
        if ahead.raised < FEW {
            ahead.raised += 1;
        } else if end > ahead.now {
            self.lengthen(handle, &mut ahead, end);
            if ahead.now > ahead.synced {
                Self::sync(handle, &mut ahead, end)?;
            }
        }
        let long = [ahead.before, ahead.synced].into_iter().find(|&l| end <= l);
        self.raise(handle, long.unwrap_or(end))
            .or_else(|_| self.raise(handle, end))
    }

    pub(super) fn enter(&self, session: Session) {
        let mut ahead = self.ahead.lock();
        ahead.session = session;
        self.due.set(match session {
            Session::Open if ahead.raised == FEW => ahead.now,
            _ => u64::MAX,
        });
    }

    /// Have the disk keep the file as long as it was made.
    fn sync(handle: &FileHandle, ahead: &mut Ahead, end: u64) -> IoResult<()> {
        let long = end.max(ahead.now);
        handle.sync_len(long)?;
        ahead.synced = long;
        Ok(())
    }

    fn raise(&self, handle: &FileHandle, to: u64) -> IoResult<()> {
        let kept = self.kept();
        self.kept.raise(to);
        if let Err(refused) = handle.extend_to(to) {
            self.kept.set(kept);
            return Err(refused.into());
        }
        // Refused, it may still have reached the file in part.
        write_end(handle, to, false)?;
        self.stated.raise(to);
        Ok(())
    }

    /// Have the superblock state `end`, which the file reaches. `closed` says
    /// that no writer has it open.
    pub(super) fn lower(&self, handle: &FileHandle, end: u64, closed: bool) -> IoResult<()> {
        write_end(handle, end, closed)?;
        self.set(end);
        Ok(())
    }

    /// End the file where its superblock says, as `H5F__dest` does on every
    /// close. That one is on the disk by now, if the caller wants it there at
    /// all: a power cut may leave the file longer, not shorter.
    pub(super) fn cut(&self, handle: &FileHandle) -> IoResult<()> {
        let mut ahead = self.ahead.lock();
        handle.set_eof(self.stated())?;
        self.kept.set(self.stated());
        self.ends_at(&mut ahead, self.stated());
        Ok(())
    }

    /// End the file past what it needs, which `needed` is asked for with no
    /// write under way.
    pub(super) fn cut_past(&self, handle: &FileHandle, needed: impl Fn() -> u64) {
        let mut ahead = self.ahead.lock();
        // The caller has the error that matters; the close cuts again.
        if let Ok(end) = handle.cut_past(|| needed().max(self.kept())) {
            self.ends_at(&mut ahead, end);
        }
    }

    fn ends_at(&self, ahead: &mut Ahead, end: u64) {
        (ahead.now, ahead.before) = (end, end);
        ahead.synced = ahead.synced.min(end);
        if self.due.get() < u64::MAX {
            self.due.set(end);
        }
    }
}

/// Write `end` into the superblock the file has, whatever is held back to go
/// over it.
fn write_end(handle: &FileHandle, end: u64, closed: bool) -> IoResult<()> {
    let end = end + handle.base();
    let buf = handle.read_under_held(0, 256)?;
    let image = if detect_superblock_version(&buf)? < SUPERBLOCK_V2 {
        let mut sb = SuperblockV0V1::decode(&buf)?;
        sb.end_of_file_address = end;
        if closed {
            sb.file_consistency_flags = 0;
        }
        sb.encode()
    } else {
        let mut sb = SuperblockV2V3::decode(&buf)?;
        sb.end_of_file_address = end;
        if closed {
            sb.file_consistency_flags = 0;
        }
        sb.encode()
    };
    if !buf.starts_with(&image) {
        handle.write_under_held(0, &image)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// While a close holds back its superblock, the one in the file takes the
    /// new end alone.
    #[test]
    fn the_end_is_raised_under_a_superblock_held_back() {
        let name = format!("hdf5_file_end_{}.h5", std::process::id());
        let path = std::env::temp_dir().join(name);
        Hdf5Writer::create(&path).unwrap().close().unwrap();
        let mut w = Hdf5Writer::open_append(&path).unwrap();
        let in_file = || SuperblockV2V3::decode(&std::fs::read(&path).unwrap()).unwrap();
        let mut had = in_file();
        w.handle.hold(std::iter::empty());
        w.put_superblock(FLAG_WRITE_ACCESS, 1).unwrap();
        for ahead in [0, 0, 0, 2 * STEP.start()] {
            let end = had.end_of_file_address + 1;
            w.file_end.cover(&w.handle, end).unwrap();
            had.end_of_file_address = end + ahead;
            assert_eq!(in_file().encode(), had.encode());
        }
        w.handle.drop_held();
        drop(w);
        std::fs::remove_file(&path).ok();
    }
}
