//! Hyperslab (strideless) selection geometry shared by the reader and writer.
//!
//! Every N-dimensional hyperslab transfer — reading a slice out of a
//! contiguous/chunked dataset, writing a slice into a contiguous dataset, and
//! scattering a slice across a chunked dataset's chunk buffers — decomposes
//! the selection into the same set of maximal contiguous byte-runs.
//! [`for_each_dual_row`] is the single owner of that geometry, so the "one
//! transfer per last-axis row" defect cannot reappear in one path while
//! another is fixed; [`for_each_dual_run`] hands its runs over one at a time.
//! [`for_each_contiguous_run`] is the special case where the second array *is*
//! the selection.

use crate::format::defined::Byte;
use crate::format::messages::dataspace::MAX_RANK;
use crate::io::IoResult;

#[cfg(test)]
thread_local! {
    static CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static RUNS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The calls the walks of this module have made into their closures on this
/// thread.
#[cfg(test)]
pub(crate) fn walk_calls() -> u64 {
    CALLS.with(std::cell::Cell::get)
}

/// The runs the walks of this module have handed out on this thread, a row
/// counting each of its runs.
#[cfg(test)]
pub(crate) fn walk_runs() -> u64 {
    RUNS.with(std::cell::Cell::get)
}

fn count_call(runs: u64) {
    #[cfg(test)]
    {
        CALLS.with(|c| c.set(c.get() + 1));
        RUNS.with(|c| c.set(c.get() + runs));
    }
    let _ = runs;
}

/// The row-major byte strides of an array of shape `dims`, into `strides`,
/// which is as long as `dims`.
pub(crate) fn fill_strides(strides: &mut [u64], dims: &[u64], element_size: u64) {
    let mut stride = element_size;
    for (s, &n) in strides.iter_mut().zip(dims).rev() {
        *s = stride;
        stride *= n;
    }
}

/// Zeroed words for the rank-long arrays of one walk, on the stack for up to
/// three of them at any dataspace's rank.
struct Scratch {
    stack: [u64; 3 * MAX_RANK],
    heap: Vec<u64>,
}

impl Scratch {
    fn new() -> Self {
        Self {
            stack: [0; 3 * MAX_RANK],
            heap: Vec::new(),
        }
    }

    fn words(&mut self, n: usize) -> &mut [u64] {
        match self.stack.get_mut(..n) {
            Some(words) => words,
            None => {
                self.heap.resize(n, 0);
                &mut self.heap
            }
        }
    }
}

/// Visit the maximal contiguous byte-runs of a strideless hyperslab.
///
/// For a row-major dataset of shape `dims`, the selection `[starts, counts)`
/// is laid out on disk as a set of contiguous runs. A trailing dimension that
/// is *fully* selected (`counts[d] == dims[d]`) coalesces with the dimension
/// above it into one run, because advancing the outer coordinate by one lands
/// exactly on the next run with no gap. This finds the largest such run and
/// calls `f(src_off, out_off, len)` once per run:
///
/// - `src_off` — byte offset of the run within the full row-major dataset
///   (for a contiguous read, add the dataset's base address; for an in-memory
///   full-dataset buffer, index directly; for a contiguous write, it is the
///   destination file offset relative to the base address),
/// - `out_off` — byte offset of the run within the row-major buffer shaped
///   like `counts` (the slice output when reading, or the caller's source
///   data when writing),
/// - `len` — run length in bytes.
///
/// Runs are visited in output order, so `out_off` advances by `len` each call.
pub(crate) fn for_each_contiguous_run(
    dims: &[u64],
    starts: &[u64],
    counts: &[u64],
    element_size: u64,
    mut f: impl FnMut(u64, usize, usize) -> IoResult<()>,
) -> IoResult<()> {
    // The selection buffer is exactly `counts`-shaped and read from its
    // origin, which is what makes this the degenerate case of the dual walk.
    let mut scratch = Scratch::new();
    for_each_dual_run(
        dims,
        starts,
        counts,
        scratch.words(counts.len()),
        counts,
        element_size,
        |dst_off, src_off, len| f(dst_off, crate::format::bytes::to_usize(src_off)?, len),
    )
}

/// [`for_each_contiguous_run`]'s runs a [`RunRow`] at a time, `dst` the
/// offset in the `counts`-shaped selection and `src` the offset in the
/// dataset.
pub(crate) fn for_each_contiguous_row(
    dims: &[u64],
    starts: &[u64],
    counts: &[u64],
    element_size: u64,
    f: impl FnMut(RunRow) -> IoResult<()>,
) -> IoResult<()> {
    let mut scratch = Scratch::new();
    let origin = scratch.words(counts.len());
    for_each_dual_row(counts, origin, dims, starts, counts, element_size, f)
}

/// Visit the maximal contiguous byte-runs shared by the *same* logical region
/// as it sits in two differently-shaped row-major arrays.
///
/// The region is `counts` elements wide, located at `dst_starts` within an
/// array of shape `dst_dims` and at `src_starts` within an array of shape
/// `src_dims`. `f(dst_off, src_off, len)` is called once per run with the byte
/// offsets of that run in each array.
///
/// A run may only coalesce across a dimension that is fully selected in
/// **both** arrays: a trailing dimension that is full on one side but partial
/// on the other is contiguous there and strided here, so the shorter run wins.
/// This is what lets one walker serve a whole-dataset transfer (where the
/// second array is the selection itself, see [`for_each_contiguous_run`]) and a
/// chunk scatter (where the second array is one chunk of the grid) without
/// either path re-deriving stride arithmetic.
pub(crate) fn for_each_dual_run(
    dst_dims: &[u64],
    dst_starts: &[u64],
    src_dims: &[u64],
    src_starts: &[u64],
    counts: &[u64],
    element_size: u64,
    mut f: impl FnMut(u64, u64, usize) -> IoResult<()>,
) -> IoResult<()> {
    for_each_dual_row(
        dst_dims,
        dst_starts,
        src_dims,
        src_starts,
        counts,
        element_size,
        |row| {
            for k in 0..row.n {
                let (dst, src) = row.run(k);
                count_call(0);
                f(dst, src, row.len)?;
            }
            Ok(())
        },
    )
}

/// `n` runs of `len` bytes each, the `k`-th at `dst + k * dst_step` in one
/// array and at `src + k * src_step` in the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RunRow {
    pub(crate) dst: u64,
    pub(crate) src: u64,
    pub(crate) len: usize,
    pub(crate) n: u64,
    pub(crate) dst_step: u64,
    pub(crate) src_step: u64,
}

impl RunRow {
    /// A row of the one run `[dst, dst + len)` / `[src, src + len)`.
    pub(crate) fn single(dst: u64, src: u64, len: usize) -> Self {
        Self {
            dst,
            src,
            len,
            n: 1,
            dst_step: 0,
            src_step: 0,
        }
    }

    /// The `k`-th run's offsets, as `(dst, src)`.
    pub(crate) fn run(&self, k: u64) -> (u64, u64) {
        (self.dst + k * self.dst_step, self.src + k * self.src_step)
    }

    /// The runs `k..k + n` of this row, as a row of their own.
    pub(crate) fn sub(&self, k: u64, n: u64) -> Self {
        let (dst, src) = self.run(k);
        Self {
            dst,
            src,
            n,
            ..*self
        }
    }

    /// One past the last byte the row's runs take in the second array.
    pub(crate) fn src_end(&self) -> u64 {
        Self::end(self.src, self.n, self.src_step, self.len)
    }

    /// One past the last byte the row's runs take in the first array.
    pub(crate) fn dst_end(&self) -> u64 {
        Self::end(self.dst, self.n, self.dst_step, self.len)
    }

    fn end(at: u64, n: u64, step: u64, len: usize) -> u64 {
        (n - 1)
            .saturating_mul(step)
            .saturating_add(at)
            .saturating_add(len as u64)
    }
}

/// [`for_each_dual_run`]'s runs, handed over a row at a time: the innermost
/// dimension the runs do not take in whole and that holds more than one of
/// them is walked by stride, as `H5VM_stride_copy` walks it (H5VM.c:618 at
/// eeba6ab8), so a selection one element wide costs a row per outer
/// coordinate, not a call per element. Rows come in the order their runs do.
pub(crate) fn for_each_dual_row(
    dst_dims: &[u64],
    dst_starts: &[u64],
    src_dims: &[u64],
    src_starts: &[u64],
    counts: &[u64],
    element_size: u64,
    mut f: impl FnMut(RunRow) -> IoResult<()>,
) -> IoResult<()> {
    let ndims = counts.len();
    debug_assert_eq!(dst_dims.len(), ndims);
    debug_assert_eq!(dst_starts.len(), ndims);
    debug_assert_eq!(src_dims.len(), ndims);
    debug_assert_eq!(src_starts.len(), ndims);
    if counts.contains(&0) {
        return Ok(());
    }
    if ndims == 0 {
        // A rank-0 box is a scalar's one element.
        count_call(1);
        return f(RunRow::single(
            0,
            0,
            crate::format::bytes::to_usize(element_size)?,
        ));
    }
    let mut scratch = Scratch::new();
    let (dst_strides, rest) = scratch.words(3 * ndims).split_at_mut(ndims);
    let (src_strides, coords) = rest.split_at_mut(ndims);
    fill_strides(dst_strides, dst_dims, element_size);
    fill_strides(src_strides, src_dims, element_size);
    // Largest fully-selected trailing block: walk inward while the dimension
    // just inside the run boundary is fully selected on both sides. `m` ends as
    // the outermost dimension folded into a single run; dims `(m, ndims)` are
    // full in both arrays, dim `m` may be partial and forms the run's outer
    // stride.
    let mut m = ndims - 1;
    while m > 0 && counts[m] == dst_dims[m] && counts[m] == src_dims[m] {
        m -= 1;
    }
    let run_elems: u64 = counts[m..].iter().product();
    let run_bytes = crate::format::bytes::to_usize(run_elems * element_size)?;
    // The row walks dimension `r`; the dimensions between it and the run
    // hold one coordinate each and only shift the base.
    let r = (0..m).rev().find(|&d| counts[d] > 1).unwrap_or(m);
    let dst_base: u64 = (0..ndims).map(|d| dst_starts[d] * dst_strides[d]).sum();
    let src_base: u64 = (0..ndims).map(|d| src_starts[d] * src_strides[d]).sum();
    let (n, dst_step, src_step) = match r < m {
        true => (counts[r], dst_strides[r], src_strides[r]),
        false => (1, 0, 0),
    };
    let n_outer: u64 = counts[..r].iter().product(); // empty product == 1
    for _ in 0..n_outer {
        let mut dst = dst_base;
        let mut src = src_base;
        for d in 0..r {
            dst += coords[d] * dst_strides[d];
            src += coords[d] * src_strides[d];
        }
        count_call(n);
        f(RunRow {
            dst,
            src,
            len: run_bytes,
            n,
            dst_step,
            src_step,
        })?;
        for d in (0..r).rev() {
            coords[d] += 1;
            if coords[d] < counts[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok(())
}

/// Copy every run of `row` from `src` into `dst`, or nothing when one of them
/// reaches past either.
pub(crate) fn copy_row<B: Byte>(dst: &mut [B], src: &[u8], row: &RunRow) -> IoResult<()> {
    if row.dst_end() > dst.len() as u64 || row.src_end() > src.len() as u64 {
        return Err(crate::io::IoError::InvalidState(format!(
            "{} runs of {} bytes reach past a copy of {} bytes into {}",
            row.n,
            row.len,
            src.len(),
            dst.len()
        )));
    }
    // In bounds, every offset below fits a usize.
    let at = (row.dst as usize, row.src as usize);
    let step = (row.dst_step as usize, row.src_step as usize);
    match row.len {
        1 => copy_runs::<1, B>(dst, src, at, step, row.n),
        2 => copy_runs::<2, B>(dst, src, at, step, row.n),
        4 => copy_runs::<4, B>(dst, src, at, step, row.n),
        8 => copy_runs::<8, B>(dst, src, at, step, row.n),
        16 => copy_runs::<16, B>(dst, src, at, step, row.n),
        len => {
            let (mut d, mut s) = at;
            for _ in 0..row.n {
                B::copy_in(&mut dst[d..d + len], &src[s..s + len]);
                d += step.0;
                s += step.1;
            }
        }
    }
    Ok(())
}

/// [`copy_row`]'s loop for a run length known at compile time, which copies a
/// run as one move instead of a call.
fn copy_runs<const N: usize, B: Byte>(
    dst: &mut [B],
    src: &[u8],
    (mut d, mut s): (usize, usize),
    (dst_step, src_step): (usize, usize),
    n: u64,
) {
    for _ in 0..n {
        B::copy_in(&mut dst[d..d + N], &src[s..s + N]);
        d += dst_step;
        s += src_step;
    }
}

/// Visit the boxes that tile the stretch of elements `[first, first + len)`
/// of a row-major array of shape `dims`, in order: at most two per
/// dimension, each one a stretch of the array itself. `f(start, count)`.
pub(crate) fn for_each_stretch_box(
    dims: &[u64],
    first: u64,
    len: u64,
    mut f: impl FnMut(&[u64], &[u64]) -> IoResult<()>,
) -> IoResult<()> {
    let rank = dims.len();
    if len == 0 || dims.contains(&0) {
        return Ok(());
    }
    if rank == 0 {
        return f(&[], &[]);
    }
    let mut scratch = Scratch::new();
    let (strides, rest) = scratch.words(3 * rank).split_at_mut(rank);
    let (start, count) = rest.split_at_mut(rank);
    fill_strides(strides, dims, 1);
    let strides = &*strides;
    let total = strides[0] * dims[0];
    let end = first + len;
    let mut emit = |k: usize, lo: u64, hi: u64| {
        let mut rem = lo;
        for d in 0..rank {
            start[d] = rem / strides[d];
            rem %= strides[d];
            count[d] = match d.cmp(&k) {
                std::cmp::Ordering::Less => 1,
                std::cmp::Ordering::Equal => (hi - lo) / strides[k],
                std::cmp::Ordering::Greater => dims[d],
            };
        }
        f(start, count)
    };
    let mut lo = first;
    for k in (0..rank).rev() {
        let next = if k == 0 {
            total
        } else {
            lo.next_multiple_of(strides[k - 1])
        };
        let stop = next.min(end - end % strides[k]);
        if stop > lo {
            emit(k, lo, stop)?;
            lo = stop;
        }
        if lo < next {
            break;
        }
    }
    for (k, &stride) in strides.iter().enumerate() {
        let stop = end - end % stride;
        if stop > lo {
            emit(k, lo, stop)?;
            lo = stop;
        }
    }
    Ok(())
}

/// The inclusive bounding box `lo..=hi` of the non-empty stretch of
/// elements `[first, first + len)` of a row-major array of shape `dims`,
/// written to `lo` and `hi`, each as long as `dims`.
pub(crate) fn stretch_bounds(dims: &[u64], first: u64, len: u64, lo: &mut [u64], hi: &mut [u64]) {
    let unravel = |mut at: u64, coords: &mut [u64]| {
        for d in (1..dims.len()).rev() {
            coords[d] = at % dims[d];
            at /= dims[d];
        }
        if let Some(c) = coords.first_mut() {
            *c = at;
        }
    };
    unravel(first, lo);
    unravel(first + len - 1, hi);
    if let Some(j) = (0..dims.len()).find(|&d| lo[d] != hi[d]) {
        for d in j + 1..dims.len() {
            lo[d] = 0;
            hi[d] = dims[d] - 1;
        }
    }
}

/// One chunk a hyperslab touches, and the part of the selection inside it.
pub(crate) struct ChunkPart {
    /// The chunk's coordinates in the chunk grid.
    pub(crate) coords: Vec<u64>,
    /// The part's origin inside the chunk.
    pub(crate) in_chunk: Vec<u64>,
    /// The part's origin inside the `counts`-shaped selection buffer.
    pub(crate) in_data: Vec<u64>,
    /// The part's size.
    pub(crate) extent: Vec<u64>,
}

/// Call `f` once per chunk of the grid `chunk_dims` spans that the selection
/// `starts`/`counts` touches, in row-major grid order. Nothing is called for
/// an empty selection; `chunk_dims` has the selection's rank and no zero.
pub(crate) fn for_each_touched_chunk(
    chunk_dims: &[u64],
    starts: &[u64],
    counts: &[u64],
    mut f: impl FnMut(&ChunkPart) -> IoResult<()>,
) -> IoResult<()> {
    let ndims = counts.len();
    if counts.contains(&0) {
        return Ok(());
    }
    // Grid range the selection touches, inclusive on both ends.
    let first: Vec<u64> = (0..ndims).map(|d| starts[d] / chunk_dims[d]).collect();
    let last: Vec<u64> = (0..ndims)
        .map(|d| (starts[d] + counts[d] - 1) / chunk_dims[d])
        .collect();
    let mut part = ChunkPart {
        coords: first.clone(),
        in_chunk: vec![0; ndims],
        in_data: vec![0; ndims],
        extent: vec![0; ndims],
    };
    loop {
        for d in 0..ndims {
            let chunk_origin = part.coords[d] * chunk_dims[d];
            let lo = starts[d].max(chunk_origin);
            let hi = (starts[d] + counts[d]).min(chunk_origin + chunk_dims[d]);
            part.in_chunk[d] = lo - chunk_origin;
            part.in_data[d] = lo - starts[d];
            part.extent[d] = hi - lo;
        }
        f(&part)?;
        let mut d = ndims;
        loop {
            if d == 0 {
                return Ok(());
            }
            d -= 1;
            if part.coords[d] < last[d] {
                part.coords[d] += 1;
                break;
            }
            part.coords[d] = first[d];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stretch_boxes(dims: &[u64], first: u64, len: u64) -> Vec<(Vec<u64>, Vec<u64>)> {
        let mut boxes = Vec::new();
        for_each_stretch_box(dims, first, len, |s, c| {
            boxes.push((s.to_vec(), c.to_vec()));
            Ok(())
        })
        .unwrap();
        boxes
    }

    #[test]
    fn stretch_boxes_tile_every_stretch_in_order() {
        for dims in [vec![7u64], vec![3, 4], vec![2, 3, 4], vec![3, 1, 2, 3]] {
            let total: u64 = dims.iter().product();
            let mut strides = vec![0; dims.len()];
            fill_strides(&mut strides, &dims, 1);
            for first in 0..total {
                for len in 1..=total - first {
                    let mut next = first;
                    for (start, count) in stretch_boxes(&dims, first, len) {
                        let mut at = vec![0u64; dims.len()];
                        let mut lo = u64::MAX;
                        let mut hi = 0;
                        loop {
                            let e: u64 = (0..dims.len())
                                .map(|d| (start[d] + at[d]) * strides[d])
                                .sum();
                            assert_eq!(e, next, "{dims:?} [{first}, +{len})");
                            next += 1;
                            lo = lo.min(e);
                            hi = hi.max(e);
                            let Some(d) = (0..dims.len()).rev().find(|&d| at[d] + 1 < count[d])
                            else {
                                break;
                            };
                            at[d] += 1;
                            at[d + 1..].fill(0);
                        }
                        assert!(lo <= hi);
                    }
                    assert_eq!(next, first + len, "{dims:?} [{first}, +{len})");
                    let (mut lo, mut hi) = (vec![0; dims.len()], vec![0; dims.len()]);
                    stretch_bounds(&dims, first, len, &mut lo, &mut hi);
                    let coords = |e: u64| -> Vec<u64> {
                        strides
                            .iter()
                            .zip(&dims)
                            .map(|(&s, &n)| e / s % n)
                            .collect()
                    };
                    let (mut want_lo, mut want_hi) = (coords(first), coords(first));
                    for e in first..first + len {
                        for (d, c) in coords(e).into_iter().enumerate() {
                            want_lo[d] = want_lo[d].min(c);
                            want_hi[d] = want_hi[d].max(c);
                        }
                    }
                    assert_eq!((lo, hi), (want_lo, want_hi), "{dims:?} [{first}, +{len})");
                }
            }
        }
    }

    #[test]
    fn a_stretch_box_count_is_at_most_two_per_dimension() {
        assert_eq!(
            stretch_boxes(&[3, 4], 5, 6),
            [(vec![1, 1], vec![1, 3]), (vec![2, 0], vec![1, 3])]
        );
        assert_eq!(
            stretch_boxes(&[2, 3, 4], 0, 24),
            [(vec![0, 0, 0], vec![2, 3, 4])]
        );
        assert_eq!(
            stretch_boxes(&[4, 2, 2], 3, 10),
            [
                (vec![0, 1, 1], vec![1, 1, 1]),
                (vec![1, 0, 0], vec![2, 2, 2]),
                (vec![3, 0, 0], vec![1, 1, 1]),
            ]
        );
    }

    /// Collect `(dst_off, src_off, len)` for every run of a dual walk.
    fn dual(
        dst_dims: &[u64],
        dst_starts: &[u64],
        src_dims: &[u64],
        src_starts: &[u64],
        counts: &[u64],
        es: u64,
    ) -> Vec<(u64, u64, usize)> {
        let mut runs = Vec::new();
        for_each_dual_run(
            dst_dims,
            dst_starts,
            src_dims,
            src_starts,
            counts,
            es,
            |d, s, l| {
                runs.push((d, s, l));
                Ok(())
            },
        )
        .unwrap();
        runs
    }

    #[test]
    fn dual_run_coalesces_when_trailing_dim_is_full_on_both_sides() {
        // A 2x6 region occupying whole rows of both a 4x6 array and a 2x6 one:
        // both sides are contiguous end to end, so it is a single run.
        let runs = dual(&[4, 6], &[2, 0], &[2, 6], &[0, 0], &[2, 6], 4);
        assert_eq!(runs, vec![(48, 0, 48)]);
    }

    #[test]
    fn dual_run_splits_when_trailing_dim_is_partial_on_the_source() {
        // Trailing dim is full in the destination (6 of 6) but only part of the
        // 12-wide source, so the source stride breaks the run.
        let runs = dual(&[4, 6], &[1, 0], &[4, 12], &[1, 3], &[2, 6], 4);
        assert_eq!(runs, vec![(24, 60, 24), (48, 108, 24)]);
    }

    #[test]
    fn dual_run_splits_when_trailing_dim_is_partial_on_the_destination() {
        // Mirror of the previous case: full on the source side, partial on the
        // destination side. The run must still break.
        let runs = dual(&[4, 12], &[1, 3], &[4, 6], &[1, 0], &[2, 6], 4);
        assert_eq!(runs, vec![(60, 24, 24), (108, 48, 24)]);
    }

    #[test]
    fn dual_run_walks_three_dimensions() {
        // 3-D selection whose innermost dim is full on both sides but whose
        // middle dim is not: one run per (outer, middle) pair.
        let runs = dual(
            &[2, 4, 3],
            &[0, 1, 0],
            &[2, 2, 3],
            &[0, 0, 0],
            &[2, 2, 3],
            2,
        );
        assert_eq!(runs, vec![(6, 0, 12), (30, 12, 12)]);
    }

    #[test]
    fn empty_selection_visits_no_runs() {
        assert!(dual(&[4, 6], &[0, 0], &[4, 6], &[0, 0], &[0, 6], 4).is_empty());
        assert!(dual(&[4, 6], &[0, 0], &[4, 6], &[0, 0], &[2, 0], 4).is_empty());
    }

    #[test]
    fn a_rank_0_box_is_one_element() {
        assert_eq!(dual(&[], &[], &[], &[], &[], 4), vec![(0, 0, 4)]);
    }

    #[test]
    fn contiguous_run_is_the_dual_walk_against_the_selection_itself() {
        // The wrapper must agree with the general walker for every case the
        // old single-array implementation covered.
        for (dims, starts, counts) in [
            (vec![4u64, 6], vec![1u64, 2], vec![2u64, 3]),
            (vec![4, 6], vec![2, 0], vec![2, 6]),
            (vec![5, 3, 2], vec![1, 0, 0], vec![3, 3, 2]),
            (vec![7], vec![2], vec![4]),
        ] {
            let mut got = Vec::new();
            for_each_contiguous_run(&dims, &starts, &counts, 4, |dst, src, len| {
                got.push((dst, src as u64, len));
                Ok(())
            })
            .unwrap();
            let zeros = vec![0u64; counts.len()];
            assert_eq!(got, dual(&dims, &starts, &counts, &zeros, &counts, 4));
            // The selection buffer is filled exactly once, front to back.
            let total: usize = got.iter().map(|r| r.2).sum();
            assert_eq!(total as u64, counts.iter().product::<u64>() * 4);
        }
    }

    /// `dst` with each run of the old per-run walk copied in from `src`:
    /// a run's first offset is in `dst`, or in `src` when `from_first`.
    fn by_runs(
        mut dst: Vec<u8>,
        src: &[u8],
        dims: (&[u64], &[u64], &[u64], &[u64]),
        counts: &[u64],
        es: u64,
        from_first: bool,
    ) -> Vec<u8> {
        for_each_dual_run(dims.0, dims.1, dims.2, dims.3, counts, es, |a, b, len| {
            let (d, s) = match from_first {
                false => (a as usize, b as usize),
                true => (b as usize, a as usize),
            };
            dst[d..d + len].copy_from_slice(&src[s..s + len]);
            Ok(())
        })
        .unwrap();
        dst
    }

    /// `dst` with each row copied in from `src`.
    fn by_rows(
        mut dst: Vec<u8>,
        src: &[u8],
        dims: (&[u64], &[u64], &[u64], &[u64]),
        counts: &[u64],
        es: u64,
    ) -> Vec<u8> {
        for_each_dual_row(dims.0, dims.1, dims.2, dims.3, counts, es, |row| {
            copy_row(&mut dst, src, &row)
        })
        .unwrap();
        dst
    }

    /// The chunked copies that moved from runs to rows, each with its own
    /// arguments, give what the runs gave over random selections: a write's
    /// part patched into its chunk, a read's part copied out of it (the
    /// arrays swapped), and a whole chunk or SWMR tile gathered from the
    /// dataset or frame it lies in.
    #[test]
    fn rows_copy_what_runs_copied_at_every_chunked_site() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let bytes = |n: u64, next: &mut dyn FnMut(u64) -> u64| -> Vec<u8> {
            (0..n).map(|_| next(256) as u8).collect()
        };
        for _ in 0..3000 {
            let rank = 1 + next(4) as usize;
            let es = [1u64, 2, 3, 4, 8, 12, 16, 24][next(8) as usize];
            let dims: Vec<u64> = (0..rank).map(|_| 1 + next(9)).collect();
            let chunk: Vec<u64> = dims.iter().map(|&d| 1 + next(d + 2)).collect();
            let starts: Vec<u64> = dims.iter().map(|&d| next(d)).collect();
            let counts: Vec<u64> = (dims.iter().zip(&starts))
                .map(|(&d, &s)| 1 + next(d - s))
                .collect();
            let chunk_bytes = chunk.iter().product::<u64>() * es;
            let data = bytes(counts.iter().product::<u64>() * es, &mut next);
            for_each_touched_chunk(&chunk, &starts, &counts, |part| {
                let (in_chunk, in_data, extent) = (&part.in_chunk, &part.in_data, &part.extent);
                let held = bytes(chunk_bytes, &mut next);
                let write = (&chunk[..], &in_chunk[..], &counts[..], &in_data[..]);
                assert_eq!(
                    by_rows(held.clone(), &data, write, extent, es),
                    by_runs(held.clone(), &data, write, extent, es, false),
                    "write {dims:?} {chunk:?} {starts:?} {counts:?} {es}"
                );
                let out = bytes(data.len() as u64, &mut next);
                let read = (&counts[..], &in_data[..], &chunk[..], &in_chunk[..]);
                assert_eq!(
                    by_rows(out.clone(), &held, read, extent, es),
                    by_runs(out, &held, write, extent, es, true),
                    "read {dims:?} {chunk:?} {starts:?} {counts:?} {es}"
                );
                Ok(())
            })
            .unwrap();
            let whole = bytes(dims.iter().product::<u64>() * es, &mut next);
            let zeros = vec![0; rank];
            for_each_touched_chunk(&chunk, &zeros, &dims, |part| {
                let origin: Vec<u64> = (part.coords.iter().zip(&chunk))
                    .map(|(c, k)| c * k)
                    .collect();
                let extent: Vec<u64> = (0..rank)
                    .map(|d| chunk[d].min(dims[d] - origin[d]))
                    .collect();
                let gather = (&chunk[..], &zeros[..], &dims[..], &origin[..]);
                let tile = vec![0; chunk_bytes as usize];
                assert_eq!(
                    by_rows(tile.clone(), &whole, gather, &extent, es),
                    by_runs(tile, &whole, gather, &extent, es, false),
                    "gather {dims:?} {chunk:?} {:?} {es}",
                    part.coords
                );
                Ok(())
            })
            .unwrap();
        }
    }

    /// A chunk whose innermost rows are short copies in runs that take every
    /// trailing dimension whole on both sides, as `H5S__hyper_iter_init`
    /// flattens them (H5Shyper.c:609-618 at eeba6ab8): in no more runs and
    /// walk calls than its twin, which holds the same bytes in rows as wide
    /// as its chunk rows (`tests/fixtures/gen_short_row_chunks.py`).
    #[test]
    fn short_rows_copy_in_as_few_runs_as_wide_rows() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/short_row_chunks.h5");
        fn calls<T>(op: impl FnOnce() -> T) -> (T, [u64; 2]) {
            let before = [walk_calls(), walk_runs()];
            let out = op();
            (out, [walk_calls() - before[0], walk_runs() - before[1]])
        }
        let like_twin = |what: &str, [calls, runs]: [u64; 2], [twin_calls, twin_runs]: [u64; 2]| {
            assert!(
                (1..=twin_calls).contains(&calls) && runs <= twin_runs,
                "{what}: {calls} walk calls and {runs} runs, its twin {twin_calls} and {twin_runs}"
            )
        };
        let f = crate::H5File::open(&fixture).unwrap();
        for (short, twin) in [("rgb", "rgb_twin"), ("xyz", "xyz_twin")] {
            let (s, t) = (f.dataset(short).unwrap(), f.dataset(twin).unwrap());
            let (a, x) = calls(|| s.read_raw_bytes().unwrap());
            let (b, y) = calls(|| t.read_raw_bytes().unwrap());
            assert_eq!(a, b);
            like_twin(&format!("read {short}"), x, y);
        }
        let (s, t) = (f.dataset("rgb").unwrap(), f.dataset("rgb_twin").unwrap());
        let (a, x) = calls(|| s.read_slice::<u8>(&[10, 20, 0], &[100, 200, 3]).unwrap());
        let (b, y) = calls(|| t.read_slice::<u8>(&[10, 60], &[100, 600]).unwrap());
        assert_eq!(a, b);
        like_twin("read_slice rgb", x, y);

        let bytes = s.read_raw_bytes().unwrap();
        drop(f);
        let path = std::env::temp_dir().join(format!(
            "rust_hdf5_short_row_chunks_{}.h5",
            std::process::id()
        ));
        let f = crate::H5File::create(&path).unwrap();
        let create = |name: &str, shape: &[u64], chunk: &[u64]| {
            f.new_dataset::<u8>()
                .shape(shape)
                .chunk(chunk)
                .create(name)
                .unwrap()
        };
        let (s, t) = (
            create("rgb", &[128, 256, 3], &[64, 64, 3]),
            create("rgb_twin", &[128, 768], &[64, 192]),
        );
        let ((), x) = calls(|| s.write_raw(&bytes).unwrap());
        let ((), y) = calls(|| t.write_raw(&bytes).unwrap());
        like_twin("write rgb", x, y);
        f.close().unwrap();
        let back = crate::H5File::open(&path).unwrap();
        assert_eq!(
            back.dataset("rgb").unwrap().read_raw_bytes().unwrap(),
            bytes
        );
        drop(back);
        let _ = std::fs::remove_file(&path);
    }
}
