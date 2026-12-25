//! The end the superblock in the file states. libhdf5 follows no address past
//! it, and opens no file that is shorter. So before anything in the file names
//! a block past it, the file is made longer and the superblock says so: where
//! the disk writes the superblock over by taking a new block, a later write of
//! it may be refused.

use super::*;

/// How far past what is needed the end is stated, for the blocks to come. The
/// close states where the file ends.
const AHEAD: u64 = 256 << 10;

pub(super) struct FileEnd {
    /// What the superblock states, zero while the file has none.
    stated: Counter,
    /// The highest end one that may still reach the disk states: the file is
    /// not cut below.
    kept: Counter,
    stating: Lock<()>,
}

impl FileEnd {
    pub(super) fn at(stated: u64) -> Self {
        FileEnd {
            stated: Counter::at(stated),
            kept: Counter::at(stated),
            stating: Lock::new(()),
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

    /// Have the superblock, if the file has one, state `end` or more.
    pub(super) fn cover(&self, handle: &FileHandle, end: u64) -> IoResult<()> {
        if self.stated() == 0 || end <= self.stated() {
            return Ok(());
        }
        let _stating = self.stating.lock();
        if end <= self.stated() {
            return Ok(());
        }
        let raise = |to: u64| {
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
        };
        raise(end.saturating_add(AHEAD)).or_else(|_: crate::io::IoError| raise(end))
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
        handle.set_eof(self.stated())?;
        self.kept.set(self.stated());
        Ok(())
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
        w.file_end
            .cover(&w.handle, had.end_of_file_address + 1)
            .unwrap();
        had.end_of_file_address += 1 + AHEAD;
        assert_eq!(in_file().encode(), had.encode());
        w.handle.drop_held();
        drop(w);
        std::fs::remove_file(&path).ok();
    }
}
