//! The extent a header may give a chunked dataset at the last close: rows the
//! file did not take read as fill, so no header counts them beyond the extent
//! the file has already.

use super::*;
use crate::io::chunk_lookup::{self, BlockCache, ChunkIndexView};

/// A box of elements, `from` up to but not including `to`.
struct Region {
    from: Vec<u64>,
    to: Vec<u64>,
}

impl Region {
    fn chunk(coords: &[u64], chunk_dims: &[u64]) -> Self {
        let edge = |past: u64| {
            let at = coords.iter().zip(chunk_dims);
            at.map(|(&c, &size)| c.saturating_add(past).saturating_mul(size))
                .collect()
        };
        Region {
            from: edge(0),
            to: edge(1),
        }
    }

    fn rows(from: u64, dims: &[u64]) -> Self {
        let mut start = vec![0; dims.len()];
        start[0] = from;
        Region {
            from: start,
            to: dims.to_vec(),
        }
    }
}

pub(super) fn clip(dims: &mut [u64], to: &[u64]) {
    for (dim, &to) in dims.iter_mut().zip(to) {
        *dim = to.min(*dim);
    }
}

fn within(to: &[u64], dims: &[u64]) -> bool {
    to.iter().zip(dims).all(|(to, dim)| to <= dim)
}

/// The largest extent, cut from `whole` along one dimension, that shows
/// nothing of `lost` but what lies within `kept`, which the file showed before
/// and which is not cut.
fn extent_without(whole: &[u64], kept: &[u64], lost: &[Region]) -> Vec<u64> {
    let shown = |r: &Region| {
        let mut to = r.to.clone();
        clip(&mut to, whole);
        r.from.iter().zip(whole).all(|(from, dim)| from < dim) && !within(&to, kept)
    };
    let lost: Vec<&Region> = lost.iter().filter(|r| shown(r)).collect();
    if lost.is_empty() {
        return whole.to_vec();
    }
    let cut_at = |axis: usize| {
        let ends = lost.iter().map(|r| {
            let known = (0..whole.len())
                .filter(|&d| d != axis)
                .all(|d| r.to[d].min(whole[d]) <= kept[d]);
            match known {
                true => r.from[axis].max(kept[axis]),
                false => r.from[axis],
            }
        });
        let end = ends.min().unwrap_or(u64::MAX).min(whole[axis]);
        (end >= kept[axis]).then(|| {
            let mut dims = whole.to_vec();
            dims[axis] = end;
            dims
        })
    };
    let elements = |dims: &Vec<u64>| {
        dims.iter()
            .fold(1u128, |n, &d| n.saturating_mul(u128::from(d)))
    };
    (0..whole.len())
        .filter_map(cut_at)
        .rev()
        .max_by_key(elements)
        .unwrap_or_else(|| kept.to_vec())
}

impl Hdf5Writer {
    /// Whether the file has every chunk of dataset `index` that was written.
    pub(crate) fn chunks_stored(&self, index: usize) -> bool {
        self.ds(index).cache().all_stored()
    }

    /// The last `count` rows the extent of dataset `index` counts are lost.
    pub(crate) fn refuse_last_rows(&self, index: usize, count: usize) {
        let ds = self.ds(index);
        let rows = ds.lock().dataspace.dims[0];
        *ds.refused_rows.lock() = Some(rows.saturating_sub(count as u64));
    }

    /// Before the last headers are laid out, take from dataset `index` the
    /// extent the file has nothing for: chunks and rows it refused, and all
    /// an index it refused would have named. The extent the header in the file
    /// gives it stays, but for what it was cut to since. Returns the end of the
    /// space in which the index in the file lies with what it names, or 0 where
    /// the one in memory is in the file, or comes with the header.
    pub(super) fn settle_extent(&self, index: usize) -> IoResult<u64> {
        let ds = self.ds(index);
        let m = ds.lock();
        let Some(chunk_dims) = m.chunk_dims().map(<[u64]>::to_vec) else {
            return Ok(0);
        };
        if m.life.freed() {
            return Ok(0);
        }
        let whole = m.dataspace.dims.clone();
        let mut lost: Vec<Region> = (ds.cache().unstored().iter())
            .map(|coords| Region::chunk(coords, &chunk_dims))
            .collect();
        for change in ds.unfinished.lock().iter() {
            if let Begun::Grow(grow) = change {
                let flips = grow.flips.iter();
                lost.extend(flips.map(|flip| Region::chunk(&flip.coords, &chunk_dims)));
            }
        }
        let buffered = m.append.as_ref().filter(|rows| rows.frames > 0);
        let rows = [buffered.map(|rows| rows.base), *ds.refused_rows.lock()];
        lost.extend(
            rows.into_iter()
                .flatten()
                .map(|at| Region::rows(at, &whole)),
        );
        let refused = m.index_unflushed() == Some(true);
        if lost.is_empty() && !refused {
            return Ok(0);
        }
        drop(m);
        let kept = self.extent_in_file(index)?;
        let mut m = ds.lock();
        let mut still = kept.clone();
        clip(&mut still, &whole);
        if let Some(cut) = &*ds.cut_to.lock() {
            clip(&mut still, cut);
        }
        let unfiltered_edges = m.dont_filter_partial_bound_chunks;
        let fit = |whole: &[u64], kept: &[u64], lost: &[Region]| {
            let mut dims = extent_without(whole, kept, lost);
            if unfiltered_edges {
                // A chunk the cut goes through would be read in another form.
                for (d, dim) in dims.iter_mut().enumerate() {
                    if *dim != whole[d] && *dim != kept[d] {
                        *dim = (*dim - *dim % chunk_dims[d]).max(kept[d]);
                    }
                }
            }
            dims
        };
        let dims = fit(&whole, &still, &lost);
        // An index held for the headers has each chunk in the form `whole`
        // gives it. The extent left has to give it the same, and to show no
        // chunk the file has in another.
        let in_form = dims
            .iter()
            .zip(&whole)
            .zip(&chunk_dims)
            .all(|((dim, whole), size)| dim == whole || dim % size == 0)
            && lost.iter().all(|r| {
                within(&r.to, &still) || r.from.iter().zip(&dims).any(|(from, dim)| from >= dim)
            });
        let (dims, named_end) = if !refused && (ds.index_waits().is_none() || in_form) {
            (dims, 0)
        } else {
            let held = ds.index_wait.lock().take();
            let named_end = held.unwrap_or(u64::MAX);
            *ds.apart.lock() = Default::default();
            if m.single_chunk.is_some() {
                self.take_layout_record(&mut m)?;
            }
            drop(m);
            // Of what is held too, before the file is read without it.
            let chunks = self.indexed_chunks(index);
            self.handle.drop_held_for(index);
            m = ds.lock();
            if named_end == 0 {
                m.unallocate_index();
            }
            let whole = ds.index_dims.lock().clone();
            let view = ChunkIndexView::new(
                &m.layout_message(),
                &whole,
                m.dataspace.max_dims.as_deref(),
                m.datatype.element_size() as u64,
                &self.stab_meta(),
                self.handle.file_size()?,
            )?;
            drop(m);
            lost.extend(self.not_in_file(chunks, &whole, &chunk_dims, view));
            m = ds.lock();
            // Under a held index a shrink took nothing from the file yet.
            let mut kept = if held.is_some() { kept } else { still };
            clip(&mut kept, &whole);
            (fit(&whole, &kept, &lost), named_end)
        };
        if dims != m.dataspace.dims {
            let before = std::mem::replace(&mut m.dataspace.dims, dims);
            m.dataspace.max_dims.get_or_insert(before);
            self.dirty_header(m.obj_header_addr);
        }
        Ok(named_end)
    }

    /// Those of `chunks`, what the index in memory names, inside `dims` that
    /// `view`, the one in the file, leads to other blocks or to none.
    fn not_in_file(
        &self,
        chunks: IoResult<Vec<(Vec<u64>, ChunkRecord)>>,
        dims: &[u64],
        chunk_dims: &[u64],
        view: Option<ChunkIndexView>,
    ) -> Vec<Region> {
        let Ok(chunks) = chunks else {
            // Of a damaged index only what the header shows is known.
            return vec![Region::rows(0, dims)];
        };
        let mut blocks = BlockCache::default();
        let mut lost = Vec::new();
        for (coords, record) in chunks {
            let region = Region::chunk(&coords, chunk_dims);
            if region.from.iter().zip(dims).any(|(at, dim)| at >= dim) {
                continue;
            }
            // An index that does not decode leads a reader to nothing.
            let mut find = |view| chunk_lookup::find(&self.handle, view, &mut blocks, &coords);
            let found = view.as_ref().and_then(|view| find(view).ok().flatten());
            if found != Some(record) {
                lost.push(region);
            }
        }
        lost
    }

    /// The extent the header the file has of dataset `index` gives it, which
    /// is empty where there is none.
    fn extent_in_file(&self, index: usize) -> IoResult<Vec<u64>> {
        let ds = self.ds(index);
        let (addr, rank) = {
            let m = ds.lock();
            (m.obj_header_addr, m.dataspace.dims.len())
        };
        if self.header_on_disk(addr).is_none() {
            return Ok(vec![0; rank]);
        }
        let (header, _) = crate::io::object_header_io::read_object_header_with_blocks(
            &self.handle,
            &self.stab_meta(),
            addr,
        )?;
        let mut messages = header.messages.iter();
        let Some(space) = messages.find(|m| m.msg_type == MSG_DATASPACE) else {
            return Ok(vec![0; rank]);
        };
        Ok(DataspaceMessage::decode(&space.data, &self.ctx)?.0.dims)
    }
}
