//! A contiguous dataset's selected runs, moved through spans of its storage
//! as libhdf5's sieve buffer moves them (`H5D__contig_writevv_sieve_cb` and
//! `H5D__contig_readvv_sieve_cb`, H5Dcontig.c:1293 and :1034 at eeba6ab8), by
//! the reader's join rule ([`Spans`]): a write of a span of several runs reads
//! it, patches it and writes it back whole.

use super::{ContiguousTarget, DatasetInfo, Hdf5Writer};
use crate::format::alloc::zeroed;
use crate::format::bytes::to_usize;
use crate::format::defined::Byte;
use crate::io::file_handle::ReadDst;
use crate::io::hyperslab::{copy_row, for_each_contiguous_row, RunRow};
use crate::io::reader::{Sieve, SpanIo, Spans};
use crate::io::IoResult;
use std::mem::MaybeUninit;

/// Writes the runs of a selection, whose bytes `data` holds at each run's
/// `dst`, to the stored bytes of contiguous dataset `index` at its `src`.
struct SpanWrite<'w> {
    writer: &'w Hdf5Writer,
    index: usize,
    target: &'w ContiguousTarget,
    data: &'w [u8],
    /// Whether object references are queued for the dataset's elements.
    queued: bool,
    buf: Vec<u8>,
}

impl SpanWrite<'_> {
    fn drop_queued_references(&self, row: &RunRow) {
        if self.queued {
            for k in 0..row.n {
                let at = row.run(k).1;
                self.writer
                    .drop_queued_references(self.index, at, row.len as u64);
            }
        }
    }
}

impl SpanIo for SpanWrite<'_> {
    fn run(&mut self, run: &RunRow) -> IoResult<()> {
        self.drop_queued_references(run);
        let at = to_usize(run.dst)?;
        self.writer.store_contiguous_bytes(
            self.index,
            self.target,
            run.src,
            &self.data[at..at + run.len],
        )
    }

    fn span(&mut self, start: u64, end: u64, rows: &[RunRow]) -> IoResult<()> {
        let len = to_usize(end - start)?;
        if self.buf.len() < len {
            self.buf = zeroed(len)?;
        }
        for row in rows {
            self.drop_queued_references(row);
        }
        let buf = &mut self.buf[..len];
        let ds = self.writer.ds(self.index);
        self.writer
            .read_contiguous_bytes(self.index, &ds.lock(), start, buf)?;
        for row in rows {
            let into_span = RunRow {
                dst: row.src - start,
                src: row.dst,
                dst_step: row.src_step,
                src_step: row.dst_step,
                ..*row
            };
            copy_row(buf, self.data, &into_span)?;
        }
        self.writer
            .store_contiguous_bytes(self.index, self.target, start, buf)
    }
}

/// Only a block of the file or a compact image is moved a span at a time.
/// An external file list moves each run on its own, as `H5D__efl_writevv`
/// and `H5D__efl_readvv` do (H5Defl.c:608, :533 at eeba6ab8), and a virtual
/// or unallocated target answers each run as it does a whole write.
fn sieves(target: &ContiguousTarget) -> bool {
    matches!(
        target,
        ContiguousTarget::Local(_) | ContiguousTarget::Compact
    )
}

impl Hdf5Writer {
    /// Write `data`, the elements `starts`/`counts` selects of contiguous
    /// dataset `index`, to `target`, and drop the object references queued
    /// for the selected elements.
    pub(super) fn write_contiguous_selection(
        &self,
        index: usize,
        target: &ContiguousTarget,
        starts: &[u64],
        counts: &[u64],
        element_size: u64,
        data: &[u8],
    ) -> IoResult<()> {
        let dims = self.ds(index).lock().dataspace.dims.clone();
        let queued = self.pending_object_references.lock().contains_key(&index);
        let mut io = SpanWrite {
            writer: self,
            index,
            target,
            data,
            queued,
            buf: Vec::new(),
        };
        let sieved = sieves(target);
        let mut spans = Spans::default();
        for_each_contiguous_row(&dims, starts, counts, element_size, |row| {
            if sieved {
                return spans.push(row, &mut io);
            }
            (0..row.n).try_for_each(|k| io.run(&row.sub(k, 1)))
        })?;
        spans.flush(&mut io)
    }

    /// Read the elements `starts`/`counts` selects of contiguous dataset
    /// `index`, `m`, into `out`.
    pub(super) fn read_contiguous_selection(
        &self,
        index: usize,
        m: &DatasetInfo,
        starts: &[u64],
        counts: &[u64],
        element_size: u64,
        out: &mut [u8],
    ) -> IoResult<()> {
        let dims = &m.dataspace.dims;
        let read = |at: u64, into: &mut [MaybeUninit<u8>], _: ReadDst| {
            self.read_contiguous_bytes(index, m, at, into)
        };
        // SAFETY: a read stores only bytes.
        let out = unsafe { Byte::as_uninit(out) };
        if !m.contiguous_target().as_ref().is_some_and(sieves) {
            return for_each_contiguous_row(dims, starts, counts, element_size, |row| {
                (0..row.n).try_for_each(|k| {
                    let run = row.sub(k, 1);
                    let at = to_usize(run.dst)?;
                    read(run.src, &mut out[at..at + run.len], ReadDst::Reused)
                })
            });
        }
        let mut sieve = Sieve::new(read, None, out, ReadDst::Reused);
        for_each_contiguous_row(dims, starts, counts, element_size, |row| sieve.push(row))?;
        sieve.flush()
    }
}
