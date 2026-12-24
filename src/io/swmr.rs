//! SWMR (single-writer / multi-reader) protocol.
//!
//! Implements ordered flush semantics, each write in the file before the
//! next is issued:
//! 1. Write chunk data
//! 2. Update the chunk index (new chunk address)
//! 3. Update dataset object header (new dataspace dims)
//! 4. Update superblock (new EOF)
//!
//! As libhdf5's `H5Dflush`, a flush does not sync: a reader on the same host
//! sees the writes in this order, and the close makes them durable.

use std::collections::HashMap;
use std::path::Path;

use crate::format::alloc::{copied, reserve, try_collected, with_room, zeroed};
use crate::format::messages::datatype::DatatypeMessage;
use crate::format::superblock::{FLAG_SWMR_WRITE, FLAG_WRITE_ACCESS};

use crate::io::hyperslab::{copy_row, for_each_dual_row};
use crate::io::writer::{ChunkBytes, ChunkCreateProps, Entered, Hdf5Writer};
use crate::io::IoResult;

/// Per-dataset accumulation state for a streaming dataset whose chunks span
/// more than one frame (`chunk[0] > 1`, i.e. NDFileHDF5 `nFramesChunks`).
/// `append_frame` buffers whole frames here until a chunk band is full.
struct BandBuffer {
    /// Frames per chunk along the frame axis, `chunk[0]`.
    frames_per_chunk: u64,
    /// Per-frame (spatial) dimensions.
    frame_dims: Vec<u64>,
    /// Per-frame tile dimensions, `chunk[1..]`.
    tile_dims: Vec<u64>,
    /// Element size in bytes.
    elem_size: usize,
    partial: Partial,
    /// Whole frames the extent already counts that are not on disk yet,
    /// oldest first: zero or more complete bands' worth, the last band
    /// possibly still filling. They start on a band boundary unless the
    /// band they start in was stored with the frames before them
    /// ([`Partial::InPlace`]).
    frames: Vec<Vec<u8>>,
}

/// How a band still filling reaches the file, and when its frames leave the
/// buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Partial {
    /// Unfiltered: the band's chunks are stored once, zero-padded past the
    /// frames buffered, and each later frame is written into them in place,
    /// so a frame leaves the buffer once it is on disk.
    InPlace,
    /// Filtered: the chunks are encoded whole, so every write of the band
    /// encodes all its frames again, and they stay buffered until it
    /// completes.
    Whole,
}

/// What a band write does with the band still filling.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Tail {
    /// Leave it buffered: an append publishes only the bands that
    /// completed.
    Leave,
    /// Write it too, zero-padded, so a reader sees every frame the extent
    /// counts: a flush, `start_swmr`, and the last write at close.
    Write,
}

/// What the file refused of a pass that tries each of several datasets
/// whatever the others did.
#[derive(Default)]
struct Refused {
    datasets: Vec<usize>,
    first: Option<crate::io::IoError>,
}

impl Refused {
    /// Keep the failure of one step if it is the first; true if there is
    /// none.
    fn keep(&mut self, step: IoResult<()>) -> bool {
        match step {
            Ok(()) => true,
            Err(e) => {
                self.first.get_or_insert(e);
                false
            }
        }
    }

    /// [`keep`](Self::keep) of a step of dataset `index`.
    fn note(&mut self, index: usize, step: IoResult<()>) {
        if !self.keep(step) {
            self.datasets.push(index);
        }
    }

    fn into_result(self) -> IoResult<()> {
        self.first.map_or(Ok(()), Err)
    }
}

/// SWMR writer wrapping an Hdf5Writer.
///
/// After calling `start_swmr()`, each `append_frame()` writes a chunk and
/// updates the index structures with ordered flushes.
pub struct SwmrWriter {
    writer: Hdf5Writer,
    swmr_active: bool,
    /// Band buffers keyed by dataset index, for streaming datasets created
    /// with `chunk[0] > 1`.
    band_buffers: HashMap<usize, BandBuffer>,
    /// The datasets a step of [`flush`](Self::flush) visits, kept from one
    /// flush to the next for its allocation.
    visit: Vec<usize>,
}

impl SwmrWriter {
    /// Create a new HDF5 file configured for SWMR using the env-var-derived
    /// locking policy.
    pub fn create(path: &Path) -> IoResult<Self> {
        let writer = Hdf5Writer::create(path)?;
        Ok(Self {
            writer,
            swmr_active: false,
            band_buffers: HashMap::new(),
            visit: Vec::new(),
        })
    }

    /// Create a new HDF5 file configured for SWMR with an explicit locking
    /// policy. The writer takes an exclusive lock initially; once
    /// [`Self::start_swmr`] is called, the lock is released so concurrent
    /// SWMR readers can attach.
    pub fn create_with_locking(
        path: &Path,
        locking: crate::io::locking::FileLocking,
    ) -> IoResult<Self> {
        let writer = Hdf5Writer::create_with_locking(path, locking)?;
        Ok(Self {
            writer,
            swmr_active: false,
            band_buffers: HashMap::new(),
            visit: Vec::new(),
        })
    }

    /// Reopen a cleanly-closed HDF5 file to resume SWMR streaming.
    ///
    /// Existing datasets are reconstructed so `append_frame` can continue
    /// extending them after a fresh `start_swmr`. Multi-frame-chunk datasets
    /// (`chunk[0] > 1`) are reopened read-as-is; appending to one is rejected
    /// because its final partial band was already zero-padded at the original
    /// close.
    pub fn open_append(path: &Path) -> IoResult<Self> {
        let writer = Hdf5Writer::open_append(path)?;
        Ok(Self {
            writer,
            swmr_active: false,
            band_buffers: HashMap::new(),
            visit: Vec::new(),
        })
    }

    /// Reopen a cleanly-closed HDF5 file to resume SWMR streaming with an
    /// explicit locking policy. See [`Self::open_append`].
    pub fn open_append_with_locking(
        path: &Path,
        locking: crate::io::locking::FileLocking,
    ) -> IoResult<Self> {
        let writer = Hdf5Writer::open_append_with_locking(path, locking)?;
        Ok(Self {
            writer,
            swmr_active: false,
            band_buffers: HashMap::new(),
            visit: Vec::new(),
        })
    }

    /// Return the index of a dataset by name, or `None` if absent. Used to
    /// locate datasets reconstructed by [`Self::open_append`] for
    /// [`append_frame`](Self::append_frame).
    pub fn dataset_index(&self, name: &str) -> IoResult<Option<usize>> {
        let index = self.writer.dataset_index(name)?;
        if let Some(i) = index {
            self.writer.record_dataset_open(i);
            self.writer.check_dataset_open(i)?;
        }
        Ok(index)
    }

    /// Create a streaming dataset (chunked, unlimited first dim).
    ///
    /// `frame_dims` are the spatial dimensions per frame (e.g., [H, W]).
    /// The dataset will have shape [0, H, W] initially, with chunk = [1, H, W].
    pub fn create_streaming_dataset(
        &mut self,
        name: &str,
        datatype: DatatypeMessage,
        frame_dims: &[u64],
    ) -> IoResult<usize> {
        // Dataset shape: [0, dim1, dim2, ...]
        let mut dims = vec![0u64];
        dims.extend_from_slice(frame_dims);

        // Max dims: [unlimited, dim1, dim2, ...]
        let mut max_dims = vec![u64::MAX];
        max_dims.extend_from_slice(frame_dims);

        // Chunk dims: [1, dim1, dim2, ...]
        let mut chunk_dims = vec![1u64];
        chunk_dims.extend_from_slice(frame_dims);

        self.writer.construct_chunked_dataset(
            name,
            datatype,
            &dims,
            &max_dims,
            &chunk_dims,
            ChunkCreateProps::default(),
        )
    }

    /// Create a streaming dataset whose frames are split into fixed-size
    /// chunk tiles.
    ///
    /// `frame_dims` is the per-frame shape (e.g. `[1024, 1024]`);
    /// `frame_chunk` is the tile shape within a frame (e.g. `[256, 256]`),
    /// of the same rank. The dataset chunk shape becomes
    /// `[1, frame_chunk...]`. This is the equivalent of an area-detector
    /// writer's tiling controls (NDFileHDF5 `nRowChunks` / `nColChunks`):
    /// it changes the partial-read granularity and compression unit, not
    /// the stored data.
    pub fn create_streaming_dataset_tiled(
        &mut self,
        name: &str,
        datatype: DatatypeMessage,
        frame_dims: &[u64],
        frame_chunk: &[u64],
    ) -> IoResult<usize> {
        validate_frame_chunk(frame_dims, frame_chunk)?;
        let mut dims = vec![0u64];
        dims.extend_from_slice(frame_dims);
        let mut max_dims = vec![u64::MAX];
        max_dims.extend_from_slice(frame_dims);
        let mut chunk_dims = vec![1u64];
        chunk_dims.extend_from_slice(frame_chunk);

        self.writer.construct_chunked_dataset(
            name,
            datatype,
            &dims,
            &max_dims,
            &chunk_dims,
            ChunkCreateProps::default(),
        )
    }

    /// Create a streaming dataset whose frames are compressed with the given
    /// filter pipeline.
    pub fn create_streaming_dataset_compressed(
        &mut self,
        name: &str,
        datatype: DatatypeMessage,
        frame_dims: &[u64],
        pipeline: crate::format::messages::filter::FilterPipeline,
    ) -> IoResult<usize> {
        let mut dims = vec![0u64];
        dims.extend_from_slice(frame_dims);
        let mut max_dims = vec![u64::MAX];
        max_dims.extend_from_slice(frame_dims);
        let mut chunk_dims = vec![1u64];
        chunk_dims.extend_from_slice(frame_dims);

        self.writer.construct_chunked_dataset(
            name,
            datatype,
            &dims,
            &max_dims,
            &chunk_dims,
            ChunkCreateProps {
                pipeline: Some(pipeline),
                ..ChunkCreateProps::default()
            },
        )
    }

    /// Create a compressed streaming dataset whose frames are split into
    /// fixed-size chunk tiles. See [`create_streaming_dataset_tiled`] for
    /// the meaning of `frame_chunk`; each tile is the compression unit.
    ///
    /// [`create_streaming_dataset_tiled`]: Self::create_streaming_dataset_tiled
    pub fn create_streaming_dataset_tiled_compressed(
        &mut self,
        name: &str,
        datatype: DatatypeMessage,
        frame_dims: &[u64],
        frame_chunk: &[u64],
        pipeline: crate::format::messages::filter::FilterPipeline,
    ) -> IoResult<usize> {
        validate_frame_chunk(frame_dims, frame_chunk)?;
        let mut dims = vec![0u64];
        dims.extend_from_slice(frame_dims);
        let mut max_dims = vec![u64::MAX];
        max_dims.extend_from_slice(frame_dims);
        let mut chunk_dims = vec![1u64];
        chunk_dims.extend_from_slice(frame_chunk);

        self.writer.construct_chunked_dataset(
            name,
            datatype,
            &dims,
            &max_dims,
            &chunk_dims,
            ChunkCreateProps {
                pipeline: Some(pipeline),
                ..ChunkCreateProps::default()
            },
        )
    }

    /// Create a streaming dataset with full control over the chunk shape,
    /// including the frame axis.
    ///
    /// `chunk` is the complete per-chunk shape, of rank
    /// `frame_dims.len() + 1`: `chunk[0]` is the number of frames per chunk
    /// (the NDFileHDF5 `nFramesChunks` control) and `chunk[1..]` is the
    /// per-frame tile shape (`nRowChunks` / `nColChunks`). When
    /// `chunk[0] > 1`, [`append_frame`](Self::append_frame) buffers whole
    /// frames until a chunk band fills; the final partial band is written
    /// (zero-padded) at [`close`](Self::close). The dataset's logical frame
    /// count always tracks the exact number of frames appended, so a
    /// partial last chunk does not over-extend it.
    pub fn create_streaming_dataset_chunked(
        &mut self,
        name: &str,
        datatype: DatatypeMessage,
        frame_dims: &[u64],
        chunk: &[u64],
    ) -> IoResult<usize> {
        self.create_streaming_dataset_chunked_inner(name, datatype, frame_dims, chunk, None, None)
    }

    /// Compressed variant of [`create_streaming_dataset_chunked`]; each
    /// chunk is filtered independently through `pipeline`.
    ///
    /// [`create_streaming_dataset_chunked`]: Self::create_streaming_dataset_chunked
    pub fn create_streaming_dataset_chunked_compressed(
        &mut self,
        name: &str,
        datatype: DatatypeMessage,
        frame_dims: &[u64],
        chunk: &[u64],
        pipeline: crate::format::messages::filter::FilterPipeline,
    ) -> IoResult<usize> {
        self.create_streaming_dataset_chunked_inner(
            name,
            datatype,
            frame_dims,
            chunk,
            None,
            Some(pipeline),
        )
    }

    /// [`create_streaming_dataset_chunked`] with a frame axis that holds at
    /// most `max_frames` frames (`None`: unlimited), filtered through
    /// `pipeline` when one is given.
    ///
    /// A bounded frame axis leaves no unlimited dimension, so the dataset is
    /// indexed by a fixed array sized for `max_frames`: the index libhdf5
    /// picks for that maximum, and the only one it reads without an
    /// unlimited dimension. An append past the maximum is refused.
    ///
    /// [`create_streaming_dataset_chunked`]: Self::create_streaming_dataset_chunked
    pub fn create_streaming_dataset_with_max_frames(
        &mut self,
        name: &str,
        datatype: DatatypeMessage,
        frame_dims: &[u64],
        chunk: &[u64],
        max_frames: Option<u64>,
        pipeline: Option<crate::format::messages::filter::FilterPipeline>,
    ) -> IoResult<usize> {
        self.create_streaming_dataset_chunked_inner(
            name, datatype, frame_dims, chunk, max_frames, pipeline,
        )
    }

    fn create_streaming_dataset_chunked_inner(
        &mut self,
        name: &str,
        datatype: DatatypeMessage,
        frame_dims: &[u64],
        chunk: &[u64],
        max_frames: Option<u64>,
        pipeline: Option<crate::format::messages::filter::FilterPipeline>,
    ) -> IoResult<usize> {
        validate_streaming_chunk(frame_dims, chunk)?;
        if max_frames == Some(0) {
            return Err(crate::io::IoError::InvalidState(
                "max_frames must be at least 1 (None is unlimited)".into(),
            ));
        }
        let elem_size = datatype.element_size() as usize;
        let mut dims = vec![0u64];
        dims.extend_from_slice(frame_dims);
        let mut max_dims = vec![max_frames.unwrap_or(u64::MAX)];
        max_dims.extend_from_slice(frame_dims);

        let idx = self.writer.construct_chunked_dataset(
            name,
            datatype,
            &dims,
            &max_dims,
            chunk,
            ChunkCreateProps {
                pipeline,
                ..ChunkCreateProps::default()
            },
        )?;

        // A chunk that spans more than one frame needs frame buffering in
        // `append_frame`; a single-frame chunk is written immediately.
        if chunk[0] > 1 {
            let partial = if self.writer.ds(idx).lock().filter_pipeline.is_some() {
                Partial::Whole
            } else {
                Partial::InPlace
            };
            self.band_buffers.insert(
                idx,
                BandBuffer {
                    frames_per_chunk: chunk[0],
                    frame_dims: frame_dims.to_vec(),
                    tile_dims: chunk[1..].to_vec(),
                    elem_size,
                    partial,
                    frames: Vec::new(),
                },
            );
        }
        Ok(idx)
    }

    /// Create a fixed-shape multi-dimensional grid dataset addressed by
    /// chunk coordinates.
    ///
    /// Unlike [`create_streaming_dataset`](Self::create_streaming_dataset),
    /// which grows a single unlimited leading axis via `append_frame`, this
    /// creates a dataset of the full bounded shape `dims` (no unlimited axis)
    /// whose chunks are placed at explicit positions with
    /// [`write_chunk_at`](Self::write_chunk_at). `dims` is also the maximum
    /// shape; [`set_extent`](Self::set_extent) moves the extent within it.
    /// `chunk` is the per-chunk shape of the same rank. The chunk index is
    /// the one libhdf5 gives a dataset with no unlimited dimension: a single
    /// chunk when `chunk == dims`, else a fixed array. Returns the dataset
    /// index.
    pub fn create_grid_dataset(
        &mut self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        chunk: &[u64],
    ) -> IoResult<usize> {
        self.create_grid_dataset_with_max(name, datatype, dims, dims, chunk, None)
    }

    /// Compressed variant of [`create_grid_dataset`](Self::create_grid_dataset);
    /// each chunk is filtered independently through `pipeline`.
    pub fn create_grid_dataset_compressed(
        &mut self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        chunk: &[u64],
        pipeline: crate::format::messages::filter::FilterPipeline,
    ) -> IoResult<usize> {
        self.create_grid_dataset_with_max(name, datatype, dims, dims, chunk, Some(pipeline))
    }

    /// [`create_grid_dataset`](Self::create_grid_dataset) at extent `dims`
    /// within `max_dims` (`u64::MAX`: unlimited), filtered through
    /// `pipeline` when one is given, on the chunk index
    /// [`Hdf5Writer::construct_chunked_dataset`] chooses.
    pub fn create_grid_dataset_with_max(
        &mut self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        max_dims: &[u64],
        chunk: &[u64],
        pipeline: Option<crate::format::messages::filter::FilterPipeline>,
    ) -> IoResult<usize> {
        if dims.is_empty() {
            return Err(crate::io::IoError::InvalidState(
                "create_grid_dataset requires at least one dimension".into(),
            ));
        }
        if max_dims.len() != dims.len() || max_dims.contains(&0) {
            return Err(crate::io::IoError::InvalidState(
                "grid dataset max dims must be non-zero, one per dimension".into(),
            ));
        }
        // Rank, chunk and dims-within-max validation happen inside.
        self.writer.construct_chunked_dataset(
            name,
            datatype,
            dims,
            max_dims,
            chunk,
            ChunkCreateProps {
                pipeline,
                ..ChunkCreateProps::default()
            },
        )
    }

    /// Set the SWMR flag in the superblock.
    ///
    /// This performs a full finalize: writes all dataset object headers, the
    /// root group, and the superblock with SWMR flags. After this call,
    /// readers can open the file in SWMR mode. Subsequent data writes use
    /// in-place header updates via `flush()`.
    ///
    /// The headers published here count every frame a multi-frame-chunk
    /// dataset has buffered, so the bands those frames sit in are written
    /// first, zero-padded, as `flush` writes them.
    pub fn start_swmr(&mut self) -> IoResult<()> {
        // One that failed on the headers has written the bands.
        if self.writer.is_open() {
            self.write_band_buffers(Tail::Write).into_result()?;
        }
        // Releases the writer's lock too, so nothing keeps a second writer
        // out from here on: the SWMR protocol assumes a single writer.
        self.writer.finalize_for_swmr()?;
        self.swmr_active = true;
        Ok(())
    }

    /// Append a frame of data to a streaming dataset.
    ///
    /// This writes the chunk data, updates the chunk index, and extends the
    /// dataset dimensions. For a tiled streaming dataset
    /// (created via [`create_streaming_dataset_tiled`]) the frame buffer is
    /// split into its chunk tiles, each written as a separate chunk; for a
    /// one-chunk-per-frame dataset the frame is written as a single chunk.
    /// For a dataset created with `chunk[0] > 1` (via
    /// [`create_streaming_dataset_chunked`]) the frame is buffered until a
    /// chunk band fills.
    ///
    /// [`create_streaming_dataset_tiled`]: Self::create_streaming_dataset_tiled
    /// [`create_streaming_dataset_chunked`]: Self::create_streaming_dataset_chunked
    pub fn append_frame(&mut self, ds_index: usize, data: &[u8]) -> IoResult<()> {
        // Multi-frame-chunk datasets buffer whole frames per chunk band.
        if self.band_buffers.contains_key(&ds_index) {
            return self.append_frame_banded(ds_index, data);
        }

        // A chunked dataset has a frame axis (`validate_chunk_geometry`); a
        // contiguous one may be scalar, so it is refused before dim 0 is read.
        let chunk_dims = self
            .writer
            .dataset_chunk_dims(ds_index)
            .ok_or_else(|| {
                crate::io::IoError::InvalidState("append_frame requires a chunked dataset".into())
            })?
            .to_vec();
        let dims = self.writer.dataset_dims(ds_index);
        // Current frame count (dim 0).
        let frame_idx = dims[0];
        let frames = crate::io::writer::appended_dim0(frame_idx, 1)?;

        // A multi-frame chunk (`chunk[0] > 1`) not tracked in `band_buffers`
        // can only be a dataset reopened via `open_append`: its final partial
        // band was already zero-padded and written at the original close, so
        // frame-aligned appending cannot resume. (Datasets created in this
        // session with `chunk[0] > 1` are routed through `band_buffers` above
        // and never reach here.)
        if chunk_dims[0] > 1 {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset {ds_index} uses multi-frame chunks (chunk[0] = {}); \
                 appending to it after open_append is not supported",
                chunk_dims[0]
            )));
        }

        // `data` must hold exactly one frame.
        let elem_size = self.writer.ds(ds_index).lock().datatype.element_size() as usize;
        let expected = crate::io::writer::byte_len(&dims[1..], elem_size as u64, "frame")?;
        if data.len() as u64 != expected {
            return Err(crate::io::IoError::InvalidState(format!(
                "append_frame: data is {} bytes, expected {expected} for one frame",
                data.len()
            )));
        }

        // 1. Write the chunk data. The fast path (one chunk == one whole
        // frame) is taken only when the chunk shape exactly equals the
        // frame shape; otherwise the frame is split into chunk tiles,
        // including the case of a chunk larger than the frame, which still
        // produces one zero-padded tile of the full chunk size.
        if chunk_dims[1..] == dims[1..] {
            Self::write_stream_chunk(&self.writer, ds_index, frame_idx, data, None)?;
        } else {
            // Sub-frame tiling: split the row-major frame buffer into its
            // chunk tiles and write each as a separate chunk. The linear
            // chunk index is row-major over the whole chunk grid, so the
            // tiles of frame `f` occupy `f * tiles.len() ..`.
            let tiles = split_frame_into_tiles(data, &dims[1..], &chunk_dims[1..], elem_size)?;
            let n = tiles.len() as u64;
            let base = frame_idx
                .checked_mul(n)
                .filter(|b| b.checked_add(n.saturating_sub(1)).is_some())
                .ok_or_else(|| {
                    crate::io::IoError::InvalidState(format!(
                        "the {n} chunk tiles of frame {frame_idx} run past a 64-bit chunk index"
                    ))
                })?;
            Self::write_stream_tiles(&self.writer, ds_index, base, &tiles)?;
        }

        // 2. Extend dimensions.
        let mut new_dims = self.writer.ds(ds_index).lock().dataspace.dims.clone();
        new_dims[0] = frames;
        self.writer.extend_dataset(ds_index, &new_dims)?;

        Ok(())
    }

    /// Append one frame whose bytes are already filtered, storing them
    /// verbatim under `filter_mask` — the streaming form of HDF5's direct
    /// chunk write (`H5Dwrite_chunk`).
    ///
    /// The dataset must be filtered and store one frame per chunk: a
    /// compressed frame cannot be split into tiles or buffered into a
    /// multi-frame band.
    pub fn append_frame_raw(
        &mut self,
        ds_index: usize,
        data: &[u8],
        filter_mask: u32,
    ) -> IoResult<()> {
        let chunk_dims = self.writer.dataset_chunk_dims(ds_index).ok_or_else(|| {
            crate::io::IoError::InvalidState("append_frame_raw requires a chunked dataset".into())
        })?;
        let dims = self.writer.dataset_dims(ds_index);
        let frame_idx = dims[0];
        let frames = crate::io::writer::appended_dim0(frame_idx, 1)?;
        if chunk_dims[0] != 1 || chunk_dims[1..] != dims[1..] {
            return Err(crate::io::IoError::InvalidState(format!(
                "append_frame_raw: dataset {ds_index} does not store one whole frame per chunk"
            )));
        }
        Self::write_stream_chunk(&self.writer, ds_index, frame_idx, data, Some(filter_mask))?;
        let mut new_dims = self.writer.ds(ds_index).lock().dataspace.dims.clone();
        new_dims[0] = frames;
        self.writer.extend_dataset(ds_index, &new_dims)
    }

    /// Write one already-filtered chunk verbatim at explicit chunk-grid
    /// coordinates of a filtered grid dataset, recording `filter_mask` — the
    /// direct-chunk-write counterpart of [`write_chunk_at`](Self::write_chunk_at).
    pub fn write_chunk_raw_at(
        &mut self,
        ds_index: usize,
        chunk_coords: &[u64],
        data: &[u8],
        filter_mask: u32,
    ) -> IoResult<()> {
        self.write_chunk_at_coords(
            ds_index,
            chunk_coords,
            ChunkBytes::Prefiltered { data, filter_mask },
        )
    }

    /// Write one chunk at explicit chunk-grid coordinates of a grid dataset
    /// (see [`create_grid_dataset_with_max`](Self::create_grid_dataset_with_max)).
    ///
    /// `chunk_coords` are in units of chunks; `data` must be exactly one full
    /// chunk (`product(chunk) * element_size` bytes — edge chunks are
    /// zero-padded by the caller). Positions may be written in any order,
    /// beyond the extent too while inside the maximum shape, and unwritten
    /// positions read back as fill; the extent moves only with
    /// [`set_extent`](Self::set_extent). Make writes visible to SWMR readers
    /// with [`flush`](Self::flush).
    pub fn write_chunk_at(
        &mut self,
        ds_index: usize,
        chunk_coords: &[u64],
        data: &[u8],
    ) -> IoResult<()> {
        self.write_chunk_at_coords(ds_index, chunk_coords, ChunkBytes::Unfiltered(data))
    }

    /// [`write_chunk_at`](Self::write_chunk_at) of several chunks: each
    /// chunk stored as `write_chunk_at` stores it, the batch filtered first,
    /// in parallel on the crate's pool, and then recorded in order.
    pub fn write_chunks_at(&mut self, ds_index: usize, chunks: &[(&[u64], &[u8])]) -> IoResult<()> {
        self.refuse_banded(ds_index)?;
        let ds = self.writer.ds(ds_index);
        let _op = self
            .writer
            .write_op(&ds, crate::io::writer::Writes::Elements)?;
        self.writer.write_chunks_at_coords_inner(ds_index, chunks)
    }

    fn refuse_banded(&self, ds_index: usize) -> IoResult<()> {
        if self.band_buffers.contains_key(&ds_index) {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset {ds_index} buffers multi-frame chunk bands, which own its chunks"
            )));
        }
        Ok(())
    }

    /// A multi-frame-chunk stream is refused: its band buffer owns the
    /// chunks of its frame axis.
    fn write_chunk_at_coords(
        &mut self,
        ds_index: usize,
        chunk_coords: &[u64],
        bytes: ChunkBytes<'_>,
    ) -> IoResult<()> {
        self.refuse_banded(ds_index)?;
        let ds = self.writer.ds(ds_index);
        let _op = self.writer.write_op(&ds, bytes.writes(false))?;
        self.writer
            .write_chunk_at_coords_inner(ds_index, chunk_coords, bytes)
    }

    /// Write a hyperslab of a chunked dataset inside its extent, patching
    /// the chunks it shares with earlier writes, as libhdf5's `H5Dwrite` of
    /// a hyperslab does under SWMR. A multi-frame-chunk stream is refused:
    /// its band buffer owns the chunks of its frame axis.
    pub fn write_slice(
        &mut self,
        ds_index: usize,
        starts: &[u64],
        counts: &[u64],
        data: &[u8],
    ) -> IoResult<()> {
        if self.band_buffers.contains_key(&ds_index) {
            return Err(crate::io::IoError::InvalidState(format!(
                "dataset {ds_index} buffers multi-frame chunk bands, which own its chunks"
            )));
        }
        self.writer.write_slice(ds_index, starts, counts, data)
    }

    /// Set a dataset's logical extent, growing or shrinking it within its
    /// maximum shape: libhdf5's `H5Dset_extent`, as
    /// [`Hdf5Writer::set_dataset_extent`] does it.
    ///
    /// A multi-frame-chunk stream is refused: its extent counts the frames
    /// its band buffer holds, and the buffered band's position is read back
    /// from that extent.
    pub fn set_extent(&mut self, ds_index: usize, dims: &[u64]) -> IoResult<()> {
        if self.band_buffers.contains_key(&ds_index) {
            return Err(crate::io::IoError::InvalidState(format!(
                "set_extent: dataset {ds_index} buffers multi-frame chunk bands, \
                 whose position its extent fixes"
            )));
        }
        self.writer.set_dataset_extent(ds_index, dims)
    }

    /// Record one chunk of a streaming dataset at its row-major position
    /// `linear` in the chunk grid, through whichever index the dataset has:
    /// the extensible array of an unlimited frame axis, or the fixed array
    /// of a bounded one. Both number chunks row-major with the frame axis
    /// slowest, so one position addresses either. `raw_mask` stores `data`
    /// verbatim as already filtered under that mask; `None` runs the
    /// dataset's pipeline.
    fn write_stream_chunk(
        writer: &Hdf5Writer,
        ds_index: usize,
        linear: u64,
        data: &[u8],
        raw_mask: Option<u32>,
    ) -> IoResult<()> {
        let Some(mask) = raw_mask else {
            return Self::write_stream_tiles(writer, ds_index, linear, &[data]);
        };
        let ds = writer.ds(ds_index);
        let _op = writer.write_op(&ds, crate::io::writer::Writes::Extent)?;
        match Self::fixed_array_grid(writer, ds_index)? {
            None => writer.write_compressed_chunk_inner(ds_index, linear, data, mask),
            Some(grid) => writer.write_compressed_chunk_fixed_array_inner(
                ds_index,
                &grid_coords(&grid, linear),
                data,
                mask,
            ),
        }
    }

    /// [`write_stream_chunk`](Self::write_stream_chunk) of unfiltered
    /// `tiles` at the row-major positions from `first` on, filtered as one
    /// batch: in parallel on the crate's pool, then recorded in order.
    fn write_stream_tiles<T: AsRef<[u8]>>(
        writer: &Hdf5Writer,
        ds_index: usize,
        first: u64,
        tiles: &[T],
    ) -> IoResult<()> {
        let ds = writer.ds(ds_index);
        let _op = writer.write_op(&ds, crate::io::writer::Writes::Elements)?;
        let positions = (0..tiles.len() as u64).map(|i| first + i);
        match Self::fixed_array_grid(writer, ds_index)? {
            None => {
                let plans = positions
                    .zip(tiles)
                    .map(|(linear, tile)| writer.plan_ea_chunk(ds_index, linear, tile.as_ref()))
                    .collect::<IoResult<Vec<_>>>()?;
                writer.store_planned(ds_index, &plans)
            }
            Some(grid) => {
                let coords: Vec<Vec<u64>> = positions.map(|l| grid_coords(&grid, l)).collect();
                let plans = coords
                    .iter()
                    .zip(tiles)
                    .map(|(c, tile)| writer.plan_fixed_array_chunk(ds_index, c, tile.as_ref()))
                    .collect::<IoResult<Vec<_>>>()?;
                writer.store_planned(ds_index, &plans)
            }
        }
    }

    /// The index grid of a stream recorded in a fixed array, or `None` for
    /// one in an extensible array.
    fn fixed_array_grid(writer: &Hdf5Writer, ds_index: usize) -> IoResult<Option<Vec<u64>>> {
        let ds = writer.ds(ds_index);
        let m = ds.lock();
        m.fixed_array
            .as_ref()
            .map(|fa| {
                crate::io::chunk_grid::index_grid(
                    &m.dataspace.dims,
                    m.dataspace.max_dims.as_deref(),
                    fa.chunk_dims(),
                )
            })
            .transpose()
    }

    /// `append_frame` for a dataset whose chunk spans `chunk[0] > 1` frames:
    /// buffer the frame, grow the logical extent by exactly one, and write
    /// the band's chunks once `frames_per_chunk` frames have accumulated.
    fn append_frame_banded(&mut self, ds_index: usize, data: &[u8]) -> IoResult<()> {
        let (frame_bytes, frames_per_chunk) = {
            let bb = &self.band_buffers[&ds_index];
            let bytes = crate::io::writer::byte_len(&bb.frame_dims, bb.elem_size as u64, "frame")?;
            (bytes, bb.frames_per_chunk)
        };
        if data.len() as u64 != frame_bytes {
            return Err(crate::io::IoError::InvalidState(format!(
                "append_frame: data is {} bytes, expected {frame_bytes} for one frame",
                data.len()
            )));
        }

        // The extent counts every buffered frame, so it grows before the
        // frame is buffered: an extent that cannot grow leaves the buffer as
        // it was. What can be refused after it had grown is claimed first.
        let frame = copied(data)?;
        let bb = self
            .band_buffers
            .get_mut(&ds_index)
            .expect("band buffer present");
        reserve(&mut bb.frames, 1)?;
        let mut new_dims = self.writer.ds(ds_index).lock().dataspace.dims.clone();
        new_dims[0] = crate::io::writer::appended_dim0(new_dims[0], 1)?;
        self.writer.extend_dataset(ds_index, &new_dims)?;
        bb.frames.push(frame);

        // A band that completed is written now: one ends past the first
        // buffered frame. Not only at this frame: a write that failed left
        // its band in the buffer, and the next append retries it along with
        // whatever completed since.
        let start = new_dims[0] - bb.frames.len() as u64;
        if start / frames_per_chunk < new_dims[0] / frames_per_chunk {
            self.write_band(ds_index, Tail::Leave)?;
        }
        Ok(())
    }

    /// Write the frames a multi-frame-chunk dataset's buffer holds, band by
    /// band: each complete band, and the one still filling when `tail` says
    /// so. A band's first write stores its chunks whole, zero-padded past
    /// its frames; a later one, of an [`Partial::InPlace`] band, writes only
    /// the frames added since into them. The dataset's logical extent is not
    /// changed.
    ///
    /// Frames leave the buffer once every chunk of the write is down, all of
    /// them for [`Partial::InPlace`], the complete bands' for
    /// [`Partial::Whole`]. A write that fails leaves the buffer as it was,
    /// so the next write, from an append, a flush or close, puts the same
    /// bytes down again: a frame's position is the extent's, not the
    /// buffer's, and the rewrite is idempotent.
    ///
    /// A chunk that is refused does not keep the others from the file.
    fn write_band(&mut self, ds_index: usize, tail: Tail) -> IoResult<()> {
        let bb = self
            .band_buffers
            .get_mut(&ds_index)
            .expect("band buffer present");
        if bb.frames.is_empty() {
            return Ok(());
        }
        let n = crate::format::bytes::to_usize(bb.frames_per_chunk)?;
        let count = bb.frames.len();
        // The extent counts every buffered frame, so the buffer starts at
        // `dim0 - count`.
        let dim0 = self.writer.ds(ds_index).lock().dataspace.dims[0];
        let start = dim0 - count as u64;

        let k = bb.frame_dims.len();
        let mut grid = vec![0u64];
        grid.extend((0..k).map(|d| bb.frame_dims[d].div_ceil(bb.tile_dims[d])));
        let cells = crate::format::bytes::to_usize(grid[1..].iter().product::<u64>())?;
        let tile_bytes =
            crate::format::bytes::to_usize(bb.tile_dims.iter().product::<u64>())? * bb.elem_size;

        let mut written = Ok(());
        let mut done = 0;
        while done < count {
            let at = start + done as u64;
            let band = at / bb.frames_per_chunk;
            let slot = crate::format::bytes::to_usize(at % bb.frames_per_chunk)?;
            let take = (n - slot).min(count - done);
            if slot + take < n && tail == Tail::Leave {
                break;
            }
            // Each frame's tiles, in row-major cell order.
            let tiles = try_collected(
                take,
                bb.frames[done..done + take].iter().map(|f| {
                    split_frame_into_tiles(f, &bb.frame_dims, &bb.tile_dims, bb.elem_size)
                }),
            );
            done += take;
            let tiles = match tiles {
                Ok(tiles) => tiles,
                Err(e) => {
                    written = written.and(Err(e));
                    continue;
                }
            };
            let write_cell = |cell: usize| -> IoResult<()> {
                let linear = band * cells as u64 + cell as u64;
                if slot == 0 {
                    let mut chunk = zeroed(n * tile_bytes)?;
                    for (s, frame_tiles) in tiles.iter().enumerate() {
                        chunk[s * tile_bytes..(s + 1) * tile_bytes]
                            .copy_from_slice(&frame_tiles[cell]);
                    }
                    return Self::write_stream_chunk(&self.writer, ds_index, linear, &chunk, None);
                }
                let mut rows = with_room(take * tile_bytes)?;
                for frame_tiles in &tiles {
                    rows.extend_from_slice(&frame_tiles[cell]);
                }
                let ds = self.writer.ds(ds_index);
                let _op = self
                    .writer
                    .write_op(&ds, crate::io::writer::Writes::Elements)?;
                self.writer.write_into_stored_chunk(
                    ds_index,
                    &grid_coords(&grid, linear),
                    (slot * tile_bytes) as u64,
                    &rows,
                )
            };
            for cell in 0..cells {
                written = written.and(write_cell(cell));
            }
        }
        written?;
        let leaving = match bb.partial {
            Partial::InPlace => done,
            Partial::Whole => done - done % n,
        };
        bb.frames.drain(..leaving);
        Ok(())
    }

    /// [`write_band`](Self::write_band) for every multi-frame-chunk dataset,
    /// each whatever the others did.
    ///
    /// A deleted dataset is skipped, the rule `flush` applies to its header
    /// and index, and its buffer goes with it: the frames have nowhere to go,
    /// and a buffer left behind would fail every later write here.
    fn write_band_buffers(&mut self, tail: Tail) -> Refused {
        let mut refused = Refused::default();
        let mut indices: Vec<usize> = self.band_buffers.keys().copied().collect();
        indices.sort_unstable();
        for ds_index in indices {
            if self.writer.ds(ds_index).lock().life.freed() {
                self.band_buffers.remove(&ds_index);
                continue;
            }
            refused.note(ds_index, self.write_band(ds_index, tail));
        }
        refused
    }

    /// Flush with ordered semantics for SWMR safety, in this order:
    /// 1. Flush the chunk cache, then the chunk index structures, of each
    ///    dataset a change reached since a flush last wrote them back
    /// 2. Re-write in place each dataset object header a change reached
    ///    since its last write (updated dataspace)
    /// 3. Re-write superblock (updated EOF)
    ///
    /// A dataset nothing reached costs no step, as `H5Fflush` writes back
    /// only dirty cache entries.
    ///
    /// Nothing is synced: like `H5Dflush`, the flush makes the writes
    /// visible to a reader on this host, in order, and leaves durability to
    /// [`close`](Self::close).
    ///
    /// A deleted dataset is skipped by both loops, the rule both finalize
    /// paths already follow: `release_dataset_storage` returned that dataset's
    /// header block and index blocks to the allocator, so writing either back
    /// puts an object header over whatever now owns the block.
    ///
    /// The frames a multi-frame-chunk dataset buffers are written first, so
    /// a reader sees the frames the extent already counts (see
    /// `write_band`): an unfiltered band's new frames go into its stored
    /// chunks in place, and a filtered band still filling is encoded again
    /// whole. A rewrite whose compressed size changed takes a new block and
    /// keeps the old one for a reader that may still hold its address (the
    /// `H5D__chunk_file_alloc` rule under SWMR), so every flush of a partial
    /// filtered band costs that band's chunks in file space for the rest of
    /// the session.
    ///
    /// A dataset whose frames or index the file refuses does not keep the
    /// others from it. Its header is left as it is, since the extent there
    /// would count what the file does not hold, and the next flush tries it
    /// again; the first failure is returned.
    pub fn flush(&mut self) -> IoResult<()> {
        // Step 0: The extent already counts every frame a band buffer holds,
        // and the headers written below publish that extent; a band still
        // filling is written zero-padded first, and kept, so the frames a
        // reader is told about are frames it can read.
        let mut refused = self.write_band_buffers(Tail::Write);
        self.writer.close_ended_opens();
        self.writer.datasets_not_written_back(&mut self.visit);
        // A chunk that does not store leaves the metadata to be written,
        // as `H5F__flush_phase1` goes on past it (H5Fint.c:2305-2307).
        // Its header then counts it as little as one refused below.
        let cached = self.writer.store_chunk_caches(self.visit.iter().copied());
        let all_stored = refused.keep(cached);
        if !all_stored {
            let waits = |&&i: &&usize| !self.writer.chunks_stored(i);
            refused.datasets.extend(self.visit.iter().filter(waits));
        }

        // Step 1: Flush the chunk index structures of each changed chunked
        // dataset — extensible array (streaming), fixed array (fixed grid),
        // and v2 B-tree alike, matching finalize_for_swmr.
        for &i in &self.visit {
            let is_indexed = {
                let ds = self.writer.ds(i);
                let m = ds.lock();
                !m.life.freed()
                    && (m.chunked.is_some() || m.fixed_array.is_some() || m.btree_v2.is_some())
            };
            if is_indexed {
                refused.note(i, self.writer.flush_dataset_no_sync(i));
            }
        }
        // Before `start_swmr` the handle accumulates writes; from it on every
        // write is in the file before the next is issued, the order a reader
        // on this host sees.
        if refused.keep(self.writer.handle().flush().map_err(Into::into)) && all_stored {
            self.visit.retain(|i| !refused.datasets.contains(i));
            self.writer.mark_written_back(&self.visit);
        }

        if self.swmr_active {
            // Step 2: Re-write changed dataset object headers in place.
            self.writer.dirty_dataset_headers(&mut self.visit);
            for &i in &self.visit {
                if !refused.datasets.contains(&i) && !self.writer.ds(i).lock().life.freed() {
                    refused.keep(self.writer.write_dataset_header_inplace(i));
                }
            }

            // Step 3: Re-write superblock with updated EOF.
            refused.keep(
                self.writer
                    .write_superblock(FLAG_WRITE_ACCESS | FLAG_SWMR_WRITE),
            );
        }

        refused.into_result()
    }

    /// Provide access to the underlying writer for creating non-streaming datasets.
    pub fn writer_mut(&mut self) -> &mut Hdf5Writer {
        &mut self.writer
    }

    /// [`Hdf5Writer::enter`]: the band buffers fail with the writer, being
    /// half of the state an operation on it changes.
    #[track_caller]
    pub(crate) fn enter(&self) -> IoResult<Entered> {
        self.writer.enter()
    }

    /// [`Hdf5Writer::enter_close`].
    #[track_caller]
    pub(crate) fn enter_close(&self) -> IoResult<Entered> {
        self.writer.enter_close()
    }

    /// [`close`](Self::close) that can be called again after it failed:
    /// [`Hdf5Writer::try_close`]. A band the file refuses stays buffered.
    #[track_caller]
    pub(crate) fn try_close(&mut self) -> IoResult<()> {
        let _op = self.writer.enter_close()?;
        if self.writer.is_open() {
            self.write_band_buffers(Tail::Write).into_result()?;
        }
        self.writer.try_close(true)
    }

    /// Close and finalize the file.
    ///
    /// Any partially filled multi-frame chunk band is written (zero-padded)
    /// before the file is finalized.
    #[track_caller]
    pub fn close(self) -> IoResult<()> {
        self.close_with(true)
    }

    /// [`close`](Self::close) without the final `fsync`, as
    /// [`H5File::close_no_sync`](crate::H5File::close_no_sync) closes.
    #[track_caller]
    pub fn close_no_sync(self) -> IoResult<()> {
        self.close_with(false)
    }

    #[track_caller]
    fn close_with(mut self, sync: bool) -> IoResult<()> {
        let _op = self.writer.enter_close()?;
        let drained = self.drain_bands();
        // The file is finalized whatever the drain did, and marked closed by
        // it, so that `Drop` does not finalize it a second time and print
        // over the error returned here.
        let closed = self.writer.close_in_place(sync);
        match (drained, closed) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(e), Ok(())) | (Ok(()), Err(e)) => Err(e),
            (Err(crate::io::IoError::Io(drain)), Err(close)) => {
                let both = format!("{drain}; finalizing the file then failed too: {close}");
                Err(std::io::Error::new(drain.kind(), both).into())
            }
            (Err(drain), Err(close)) => Err(crate::io::IoError::InvalidState(format!(
                "{drain}; finalizing the file then failed too: {close}"
            ))),
        }
    }
}

impl SwmrWriter {
    /// Write the bands ahead of the last close, and have the headers it
    /// writes count nothing from the first frame of a refused one on.
    fn drain_bands(&mut self) -> IoResult<()> {
        if !self.writer.is_open() {
            return Ok(());
        }
        let refused = self.write_band_buffers(Tail::Write);
        for index in &refused.datasets {
            self.writer
                .refuse_last_rows(*index, self.band_buffers[index].frames.len());
        }
        self.band_buffers.clear();
        refused.into_result()
    }
}

impl Drop for SwmrWriter {
    fn drop(&mut self) {
        // The band buffers are this type's, not the writer's, so the writer's
        // own finalizer cannot see them. Drain them here, ahead of the field
        // drop that finalizes the file; after `close` they are empty.
        let Ok(_op) = self.writer.enter() else {
            return;
        };
        if let Err(e) = self.drain_bands() {
            eprintln!(
                "rust-hdf5: failed to write the buffered frames of a multi-frame-chunk \
                 dataset on drop: {e}. Those frames are lost; call \
                 SwmrWriter::close() to handle this error explicitly."
            );
        }
    }
}

/// Reject a streaming chunk shape that does not have rank
/// `frame_dims.len() + 1`, or that (with `frame_dims`) has a zero dimension.
fn validate_streaming_chunk(frame_dims: &[u64], chunk: &[u64]) -> IoResult<()> {
    if chunk.len() != frame_dims.len() + 1 {
        return Err(crate::io::IoError::InvalidState(format!(
            "chunk rank {} must be the frame rank + 1 ({})",
            chunk.len(),
            frame_dims.len() + 1
        )));
    }
    if chunk.contains(&0) {
        return Err(crate::io::IoError::InvalidState(
            "chunk dimensions must be non-zero".into(),
        ));
    }
    if frame_dims.contains(&0) {
        return Err(crate::io::IoError::InvalidState(
            "frame_dims dimensions must be non-zero".into(),
        ));
    }
    Ok(())
}

/// Reject a `frame_chunk` whose rank does not match `frame_dims`, or that
/// has a zero dimension.
fn validate_frame_chunk(frame_dims: &[u64], frame_chunk: &[u64]) -> IoResult<()> {
    if frame_chunk.len() != frame_dims.len() {
        return Err(crate::io::IoError::InvalidState(format!(
            "frame_chunk rank {} does not match frame_dims rank {}",
            frame_chunk.len(),
            frame_dims.len()
        )));
    }
    if frame_chunk.contains(&0) {
        return Err(crate::io::IoError::InvalidState(
            "frame_chunk dimensions must be non-zero".into(),
        ));
    }
    if frame_dims.contains(&0) {
        return Err(crate::io::IoError::InvalidState(
            "frame_dims dimensions must be non-zero".into(),
        ));
    }
    Ok(())
}

/// The grid coordinates of the chunk at row-major position `linear` in
/// `grid`, the frame axis slowest.
fn grid_coords(grid: &[u64], mut linear: u64) -> Vec<u64> {
    let mut coords = vec![0u64; grid.len()];
    for d in (1..grid.len()).rev() {
        coords[d] = linear % grid[d];
        linear /= grid[d];
    }
    coords[0] = linear;
    coords
}

/// Split a row-major frame buffer into its chunk tiles, in row-major chunk
/// grid order. A frame dimension that is not a whole multiple of the tile
/// dimension produces partial edge tiles, which are zero-padded to a full
/// tile (HDF5 chunks are fixed-size; the dataset extent clips them on read).
fn split_frame_into_tiles(
    frame: &[u8],
    frame_dims: &[u64],
    tile_dims: &[u64],
    elem_size: usize,
) -> IoResult<Vec<Vec<u8>>> {
    use crate::format::bytes::to_usize;
    let k = frame_dims.len();
    if k == 0 {
        return Ok(vec![copied(frame)?]);
    }
    let grid: Vec<u64> = (0..k)
        .map(|d| frame_dims[d].div_ceil(tile_dims[d].max(1)))
        .collect();
    let n_tiles = crate::io::chunk_grid::chunk_count(&grid)?;
    let tile_elems: u64 = tile_dims.iter().product();
    let zeros = vec![0u64; k];
    let mut tiles = with_room(to_usize(n_tiles)?)?;
    for t in 0..n_tiles {
        // Where tile `t` starts in the frame, and how much of the frame it holds.
        let mut origin = vec![0u64; k];
        let mut rem = t;
        for d in (0..k).rev() {
            origin[d] = rem % grid[d] * tile_dims[d];
            rem /= grid[d];
        }
        let extent: Vec<u64> = (0..k)
            .map(|d| tile_dims[d].min(frame_dims[d] - origin[d]))
            .collect();
        let mut tile = zeroed(to_usize(tile_elems)? * elem_size)?;
        for_each_dual_row(
            tile_dims,
            &zeros,
            frame_dims,
            &origin,
            &extent,
            elem_size as u64,
            |row| copy_row(&mut tile, frame, &row),
        )?;
        tiles.push(tile);
    }
    Ok(tiles)
}

#[cfg(test)]
mod swmr_hardlink_tests {
    use super::*;
    use crate::format::messages::datatype::DatatypeMessage;
    use crate::io::reader::Hdf5Reader;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Unique temp directory, removed on drop, so parallel runs cannot collide.
    struct TmpDir(std::path::PathBuf);

    impl TmpDir {
        fn new(label: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rh5_swmr_hl_{}_{}_{}",
                label,
                std::process::id(),
                n
            ));
            std::fs::create_dir_all(&dir).unwrap();
            TmpDir(dir)
        }

        fn file(&self) -> std::path::PathBuf {
            self.0.join("stream.h5")
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A hard link created BEFORE `start_swmr` is committed by `start_swmr`
    /// and is visible to readers for the whole SWMR window and after close.
    #[test]
    fn hardlink_before_start_swmr_visible() {
        let dir = TmpDir::new("before");
        let path = dir.file();
        {
            let mut w = SwmrWriter::create(&path).unwrap();
            let idx = w
                .create_streaming_dataset("frames", DatatypeMessage::u8_type(), &[2, 2])
                .unwrap();
            w.writer_mut()
                .create_hard_link("/", "alias", "frames")
                .unwrap();
            w.start_swmr().unwrap();
            w.append_frame(idx, &[1u8, 2, 3, 4]).unwrap();
            w.close().unwrap();
        }
        let r = Hdf5Reader::open(&path).unwrap();
        let names = r.dataset_names();
        assert!(
            names.iter().any(|n| n == "alias"),
            "hard link 'alias' missing from final file: {names:?}"
        );
        assert_eq!(r.read_dataset_raw("frames").unwrap(), vec![1u8, 2, 3, 4]);
        assert_eq!(r.read_dataset_raw("alias").unwrap(), vec![1u8, 2, 3, 4]);
    }

    /// A buffer holding more than a band, which is what a band write that
    /// failed leaves behind: the next write puts down every complete band
    /// whole and, from a flush, the band still filling padded, and the
    /// buffer empties; the frames that complete that band go into it in
    /// place.
    #[test]
    fn a_buffer_holding_more_than_a_band_writes_every_band() {
        let dir = TmpDir::new("bands");
        let path = dir.file();
        let frame = |f: u8| vec![4 * f + 1, 4 * f + 2, 4 * f + 3, 4 * f + 4];
        let frames = |n: u8| -> Vec<u8> { (0..n).flat_map(frame).collect() };
        {
            let mut w = SwmrWriter::create(&path).unwrap();
            let idx = w
                .create_streaming_dataset_chunked(
                    "frames",
                    DatatypeMessage::u8_type(),
                    &[2, 2],
                    &[3, 2, 2],
                )
                .unwrap();
            w.start_swmr().unwrap();
            w.append_frame(idx, &frame(0)).unwrap();
            w.append_frame(idx, &frame(1)).unwrap();
            // The state a failed completing write leaves: frames 2 and 3
            // counted into the extent and buffered, nothing written.
            for f in 2..4 {
                let mut dims = w.writer.ds(idx).lock().dataspace.dims.clone();
                dims[0] += 1;
                w.writer.extend_dataset(idx, &dims).unwrap();
                w.band_buffers.get_mut(&idx).unwrap().frames.push(frame(f));
            }
            assert_eq!(w.band_buffers[&idx].frames.len(), 4);

            w.flush().unwrap();
            assert!(w.band_buffers[&idx].frames.is_empty());
            let r = Hdf5Reader::open_swmr_with_locking(
                &path,
                crate::io::locking::FileLocking::Disabled,
            )
            .unwrap();
            assert_eq!(r.read_dataset_raw("frames").unwrap(), frames(4));

            // Completing the second band writes it whole and empties the
            // buffer.
            w.append_frame(idx, &frame(4)).unwrap();
            w.append_frame(idx, &frame(5)).unwrap();
            assert!(w.band_buffers[&idx].frames.is_empty());
            w.close().unwrap();
        }
        let r = Hdf5Reader::open(&path).unwrap();
        assert_eq!(r.read_dataset_raw("frames").unwrap(), frames(6));
    }

    /// A flush puts down the frames an unfiltered band gained since the last
    /// one, not the band: its cost does not grow as the band fills, and the
    /// frame that completes the band goes into it in place too.
    #[test]
    fn a_flush_writes_the_frames_a_band_gained() {
        let dir = TmpDir::new("band_rows");
        let mut w = SwmrWriter::create(&dir.file()).unwrap();
        let n = 256u64;
        let plain = w
            .create_streaming_dataset_chunked("plain", DatatypeMessage::f64_type(), &[64], &[n, 64])
            .unwrap();
        w.start_swmr().unwrap();
        let frame = |i: u64| -> Vec<u8> {
            (0..64)
                .flat_map(|j| ((i * 64 + j) as f64).to_le_bytes())
                .collect()
        };
        let total = n + n / 2;
        let mut flushed = Vec::new();
        for i in 0..total {
            w.append_frame(plain, &frame(i)).unwrap();
            let before = w.writer.handle().written();
            w.flush().unwrap();
            flushed.push(w.writer.handle().written() - before);
        }
        let chunk = n * 64 * 8;
        for i in [0, n] {
            assert!(
                flushed[i as usize] >= chunk,
                "band {} is stored whole first",
                i / n
            );
        }
        for i in [1, n - 2, n - 1, n + 1, total - 1] {
            let wrote = flushed[i as usize];
            assert!(
                wrote < chunk / 16,
                "the flush of frame {i} wrote {wrote} bytes"
            );
        }
        w.close().unwrap();

        let r = Hdf5Reader::open(&dir.file()).unwrap();
        let want: Vec<u8> = (0..total).flat_map(frame).collect();
        assert_eq!(r.read_dataset_raw("plain").unwrap(), want);
    }

    /// A flush syncs nothing, as `H5Dflush`; the close syncs, and
    /// `close_no_sync` does not.
    #[test]
    fn only_the_close_syncs() {
        use crate::io::file_handle::SYNCS;
        let syncs = || SYNCS.with(|n| n.get());
        for durable in [true, false] {
            let dir = TmpDir::new("syncs");
            let mut w = SwmrWriter::create(&dir.file()).unwrap();
            let frames = w
                .create_streaming_dataset("frames", DatatypeMessage::u8_type(), &[4])
                .unwrap();
            let banded = w
                .create_streaming_dataset_chunked("banded", DatatypeMessage::u8_type(), &[], &[4])
                .unwrap();
            w.start_swmr().unwrap();
            let before = syncs();
            for i in 0..6u8 {
                w.append_frame(frames, &[i; 4]).unwrap();
                w.append_frame(banded, &[i]).unwrap();
                w.flush().unwrap();
            }
            assert_eq!(syncs(), before, "six flushes synced");
            if durable {
                w.close().unwrap();
                assert!(syncs() > before, "the close did not sync");
            } else {
                w.close_no_sync().unwrap();
                assert_eq!(syncs(), before, "close_no_sync synced");
            }
            let r = Hdf5Reader::open(&dir.file()).unwrap();
            let want: Vec<u8> = (0..6u8).flat_map(|i| [i; 4]).collect();
            assert_eq!(r.read_dataset_raw("frames").unwrap(), want);
            assert_eq!(
                r.read_dataset_raw("banded").unwrap(),
                (0..6u8).collect::<Vec<_>>()
            );
        }
    }

    /// A flush writes back only the headers a change reached, as `H5Fflush`
    /// writes only dirty cache entries: the header of a dataset nothing was
    /// appended to keeps its bytes, modification time included.
    #[test]
    fn a_flush_leaves_an_unchanged_header_alone() {
        let dir = TmpDir::new("unchanged_header");
        let path = dir.file();
        let mut w = SwmrWriter::create(&path).unwrap();
        w.writer_mut().set_track_times(true);
        let written = w
            .create_streaming_dataset("written", DatatypeMessage::u8_type(), &[4])
            .unwrap();
        let idle = w
            .create_streaming_dataset("idle", DatatypeMessage::u8_type(), &[4])
            .unwrap();
        w.start_swmr().unwrap();
        let chunk0 = |w: &SwmrWriter, i: usize| {
            let (addr, size) = w
                .writer
                .held_header_blocks(w.writer.ds(i).lock().obj_header_addr)
                .unwrap()[0];
            std::fs::read(&path).unwrap()[addr as usize..(addr + size) as usize].to_vec()
        };
        let (written_before, idle_before) = (chunk0(&w, written), chunk0(&w, idle));
        let secs = || {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs()
        };
        let start = secs();
        while secs() == start {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        w.append_frame(written, &[1; 4]).unwrap();
        w.flush().unwrap();
        assert_ne!(chunk0(&w, written), written_before);
        assert_eq!(
            chunk0(&w, idle),
            idle_before,
            "the flush rewrote the header of a dataset nothing changed"
        );
        w.close().unwrap();
    }

    /// A dataset a flush found with nothing to write, written after it,
    /// reaches a reader at the next flush.
    #[test]
    fn a_write_after_an_idle_flush_reaches_the_reader() {
        let dir = TmpDir::new("idle_then_written");
        let path = dir.file();
        let mut w = SwmrWriter::create(&path).unwrap();
        let first = w
            .create_streaming_dataset("first", DatatypeMessage::u8_type(), &[4])
            .unwrap();
        let later = w
            .create_streaming_dataset("later", DatatypeMessage::u8_type(), &[4])
            .unwrap();
        w.start_swmr().unwrap();
        for i in 0..2u8 {
            w.append_frame(first, &[i; 4]).unwrap();
            w.flush().unwrap();
        }
        w.append_frame(later, &[7; 4]).unwrap();
        w.flush().unwrap();
        let r =
            Hdf5Reader::open_swmr_with_locking(&path, crate::io::locking::FileLocking::Disabled)
                .unwrap();
        assert_eq!(r.dataset_shape("later").unwrap(), vec![1, 4]);
        assert_eq!(r.read_dataset_raw("later").unwrap(), vec![7; 4]);
        assert_eq!(r.dataset_shape("first").unwrap(), vec![2, 4]);
        w.close().unwrap();
    }

    /// A hard link made to a dataset nothing else changed reaches its
    /// header's link count at the next flush. The dataset has a second name
    /// before `start_swmr`, so its header already holds a count and the
    /// third name changes it in place.
    #[test]
    fn a_flush_writes_a_link_count_change() {
        let dir = TmpDir::new("link_count");
        let path = dir.file();
        let mut w = SwmrWriter::create(&path).unwrap();
        let written = w
            .create_streaming_dataset("written", DatatypeMessage::u8_type(), &[4])
            .unwrap();
        let linked = w
            .create_streaming_dataset("linked", DatatypeMessage::u8_type(), &[4])
            .unwrap();
        w.writer_mut()
            .create_hard_link("/", "second", "linked")
            .unwrap();
        w.start_swmr().unwrap();
        w.append_frame(written, &[1; 4]).unwrap();
        w.flush().unwrap();
        let chunk0 = |w: &SwmrWriter| {
            let (addr, size) = w
                .writer
                .held_header_blocks(w.writer.ds(linked).lock().obj_header_addr)
                .unwrap()[0];
            std::fs::read(&path).unwrap()[addr as usize..(addr + size) as usize].to_vec()
        };
        let before = chunk0(&w);
        w.writer_mut()
            .create_hard_link("/", "third", "linked")
            .unwrap();
        w.flush().unwrap();
        assert_ne!(chunk0(&w), before, "the flush left the new link count out");
        w.close().unwrap();
    }

    /// A first link made while streaming adds a reference-count message
    /// chunk 0 has no room for: chunk 0 stays where a reader found it, the
    /// message goes to a continuation block, and later rewrites go back over
    /// the same two blocks rather than taking a new one per flush.
    #[test]
    fn a_header_that_outgrows_chunk_0_keeps_one_continuation_block() {
        let dir = TmpDir::new("spill");
        let path = dir.file();
        let mut w = SwmrWriter::create(&path).unwrap();
        let frames = w
            .create_streaming_dataset("frames", DatatypeMessage::u8_type(), &[4])
            .unwrap();
        w.start_swmr().unwrap();
        w.append_frame(frames, &[1; 4]).unwrap();
        w.flush().unwrap();
        let addr = w.writer.ds(frames).lock().obj_header_addr;
        let blocks = |w: &SwmrWriter| w.writer.held_header_blocks(addr).unwrap().to_vec();
        let published = blocks(&w);
        w.writer_mut()
            .create_hard_link("/", "alias", "frames")
            .unwrap();
        w.append_frame(frames, &[2; 4]).unwrap();
        w.flush().unwrap();
        let spilled = blocks(&w);
        assert_eq!(spilled.len(), 2, "{spilled:?}");
        assert_eq!(spilled[0], published[0]);
        let cont = spilled[1].0 as usize;
        assert_eq!(&std::fs::read(&path).unwrap()[cont..cont + 4], b"OCHK");
        for row in 3..6 {
            w.append_frame(frames, &[row; 4]).unwrap();
            w.flush().unwrap();
            assert_eq!(blocks(&w), spilled);
        }
        w.close().unwrap();
    }

    /// Rank-0 frames, one scalar per append, on the band path (`chunk[0] >
    /// 1`) and the one-frame-per-chunk path, through a flush with a band
    /// still filling and a close with another.
    #[test]
    fn rank0_frames_append_and_read_back() {
        let dir = TmpDir::new("rank0");
        let path = dir.file();
        let values = [1.5f64, 2.5, 3.5, 4.5, 5.5];
        let bytes =
            |n: usize| -> Vec<u8> { values[..n].iter().flat_map(|v| v.to_le_bytes()).collect() };
        {
            let mut w = SwmrWriter::create(&path).unwrap();
            let banded = w
                .create_streaming_dataset_chunked("banded", DatatypeMessage::f64_type(), &[], &[2])
                .unwrap();
            let single = w
                .create_streaming_dataset_chunked("single", DatatypeMessage::f64_type(), &[], &[1])
                .unwrap();
            w.start_swmr().unwrap();
            for v in &values[..3] {
                w.append_frame(banded, &v.to_le_bytes()).unwrap();
                w.append_frame(single, &v.to_le_bytes()).unwrap();
            }
            w.flush().unwrap();
            let r = Hdf5Reader::open_swmr_with_locking(
                &path,
                crate::io::locking::FileLocking::Disabled,
            )
            .unwrap();
            assert_eq!(r.dataset_shape("banded").unwrap(), vec![3]);
            assert_eq!(r.read_dataset_raw("banded").unwrap(), bytes(3));
            assert_eq!(r.read_dataset_raw("single").unwrap(), bytes(3));

            for v in &values[3..] {
                w.append_frame(banded, &v.to_le_bytes()).unwrap();
                w.append_frame(single, &v.to_le_bytes()).unwrap();
            }
            w.close().unwrap();
        }
        let r = Hdf5Reader::open(&path).unwrap();
        for name in ["banded", "single"] {
            assert_eq!(r.dataset_shape(name).unwrap(), vec![5]);
            assert_eq!(r.read_dataset_raw(name).unwrap(), bytes(5));
        }
    }

    /// `append_frame` on a contiguous scalar dataset is refused, not a
    /// panic on its missing frame axis.
    #[test]
    fn append_frame_refuses_a_contiguous_scalar_dataset() {
        let dir = TmpDir::new("scalar");
        let mut w = SwmrWriter::create(&dir.file()).unwrap();
        let idx = w
            .writer_mut()
            .create_dataset("s", DatatypeMessage::u8_type(), &[])
            .unwrap();
        let err = w.append_frame(idx, &[1u8]).unwrap_err();
        assert!(
            err.to_string()
                .contains("append_frame requires a chunked dataset"),
            "unexpected error: {err}"
        );
        w.close().unwrap();
    }

    /// A dataset deleted with frames buffered takes its band buffer with it:
    /// the frames have nowhere to go, and a buffer left behind would fail
    /// every later band write with the dataset's missing chunk index.
    #[test]
    fn a_deleted_dataset_takes_its_band_buffer_with_it() {
        let dir = TmpDir::new("deleted_band");
        let path = dir.file();
        let mut w = SwmrWriter::create(&path).unwrap();
        let idx = w
            .create_streaming_dataset_chunked(
                "frames",
                DatatypeMessage::u8_type(),
                &[2, 2],
                &[3, 2, 2],
            )
            .unwrap();
        w.append_frame(idx, &[1u8, 2, 3, 4]).unwrap();
        w.append_frame(idx, &[5u8, 6, 7, 8]).unwrap();
        w.writer_mut().delete_dataset("frames").unwrap();
        w.start_swmr().unwrap();
        assert!(!w.band_buffers.contains_key(&idx));
        w.flush().unwrap();
        w.close().unwrap();
        let r = Hdf5Reader::open(&path).unwrap();
        assert!(r.dataset_names().is_empty());
    }

    /// Regression: a hard link created AFTER `start_swmr` is a structural
    /// change made during the SWMR window. `close` must commit it via a full
    /// re-finalize (rebuilding group/root headers and the grown target
    /// header), not reject it with an in-place-rewrite error.
    #[test]
    fn hardlink_after_start_swmr_committed_at_close() {
        let dir = TmpDir::new("after");
        let path = dir.file();
        {
            let mut w = SwmrWriter::create(&path).unwrap();
            let idx = w
                .create_streaming_dataset("frames", DatatypeMessage::u8_type(), &[2, 2])
                .unwrap();
            w.start_swmr().unwrap();
            w.append_frame(idx, &[1u8, 2, 3, 4]).unwrap();
            w.append_frame(idx, &[5u8, 6, 7, 8]).unwrap();
            // Structural change during the SWMR window.
            w.writer_mut()
                .create_hard_link("/", "alias", "frames")
                .unwrap();
            // Before the fix this returned Err("dataset header grew ...
            // cannot rewrite in place") and left the file SWMR-dirty.
            w.close().unwrap();
        }
        let r = Hdf5Reader::open(&path).unwrap();
        let names = r.dataset_names();
        assert!(
            names.iter().any(|n| n == "alias"),
            "hard link created after start_swmr missing from final file: {names:?}"
        );
        // The streaming data must survive the full re-finalize intact.
        let expect = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(r.read_dataset_raw("frames").unwrap(), expect);
        assert_eq!(r.read_dataset_raw("alias").unwrap(), expect);
        assert_eq!(r.dataset_shape("frames").unwrap(), vec![2, 2, 2]);
    }

    /// Regression: `flush` must leave a deleted dataset alone. Both finalize
    /// paths skip one, because `release_dataset_storage` has already returned
    /// its header block to the allocator — a flush that rewrote the header
    /// would stamp an object header over whatever now owns that block.
    ///
    /// The deleted state is set directly rather than through
    /// `delete_dataset`, which refuses while SWMR streaming is active and
    /// clears the header address on the way out: what is under test is the
    /// flush loop's own rule, not the delete path that currently keeps it
    /// from being exercised.
    #[test]
    fn flush_leaves_a_deleted_datasets_header_alone() {
        let dir = TmpDir::new("deleted");
        let path = dir.file();

        let mut w = SwmrWriter::create(&path).unwrap();
        let keep = w
            .create_streaming_dataset("frames", DatatypeMessage::u8_type(), &[2, 2])
            .unwrap();
        let gone = w
            .create_streaming_dataset("scratch", DatatypeMessage::u8_type(), &[2, 2])
            .unwrap();
        w.start_swmr().unwrap();
        w.append_frame(keep, &[1u8, 2, 3, 4]).unwrap();
        w.append_frame(gone, &[9u8, 9, 9, 9]).unwrap();

        // Stand in for the block having been reused: the header address holds
        // bytes that are no longer this dataset's header.
        let (addr, size) = {
            let header = w.writer_mut().ds(gone).lock().obj_header_addr;
            let blocks = w.writer_mut().held_header_blocks(header);
            let &(addr, size) = blocks
                .as_ref()
                .and_then(|b| b.first())
                .expect("header written");
            (addr, size as usize)
        };
        let sentinel = vec![0xABu8; size];
        w.writer_mut().handle().write_at(addr, &sentinel).unwrap();
        w.writer_mut().ds(gone).lock().life = crate::io::writer::Life::Freed;
        // The root loses the link, as the delete this stands in for takes it.
        w.writer_mut().relink(crate::io::writer::LinkScope::Root);

        w.flush().unwrap();

        let after = w.writer_mut().handle().read_at(addr, size as u64).unwrap();
        assert_eq!(
            after, sentinel,
            "flush rewrote the object header of a deleted dataset at {addr:#x}"
        );

        w.close().unwrap();
        let r = Hdf5Reader::open(&path).unwrap();
        let names = r.dataset_names();
        assert_eq!(names, vec!["frames".to_string()]);
        assert_eq!(r.read_dataset_raw("frames").unwrap(), vec![1u8, 2, 3, 4]);
    }

    /// A reader attached during the SWMR window must still resolve the file
    /// after `close`, even though the full re-finalize relocates every object
    /// header. `refresh` re-reads the superblock and follows the new root
    /// address, so the relocation is transparent.
    #[test]
    fn reader_refresh_after_close_follows_relocated_headers() {
        use crate::io::locking::FileLocking;

        let dir = TmpDir::new("refresh");
        let path = dir.file();

        let mut w = SwmrWriter::create_with_locking(&path, FileLocking::Disabled).unwrap();
        let idx = w
            .create_streaming_dataset("frames", DatatypeMessage::u8_type(), &[2, 2])
            .unwrap();
        w.start_swmr().unwrap();
        w.append_frame(idx, &[1u8, 2, 3, 4]).unwrap();
        w.flush().unwrap();

        // Reader attaches mid-stream and sees the first frame.
        let mut r = Hdf5Reader::open_swmr_with_locking(&path, FileLocking::Disabled).unwrap();
        assert_eq!(r.dataset_shape("frames").unwrap(), vec![1, 2, 2]);

        // A second frame plus a structural change, then close: the full
        // re-finalize writes every header at a fresh address.
        w.append_frame(idx, &[5u8, 6, 7, 8]).unwrap();
        w.writer_mut()
            .create_hard_link("/", "alias", "frames")
            .unwrap();
        w.close().unwrap();

        // The already-attached reader follows the relocated headers via the
        // superblock and sees the final state, including the new hard link.
        r.refresh().unwrap();
        assert_eq!(r.dataset_shape("frames").unwrap(), vec![2, 2, 2]);
        assert_eq!(
            r.read_dataset_raw("frames").unwrap(),
            vec![1u8, 2, 3, 4, 5, 6, 7, 8]
        );
        let names = r.dataset_names();
        assert!(
            names.iter().any(|n| n == "alias"),
            "refreshed reader missing hard link: {names:?}"
        );
    }

    /// A read decodes the dataset's chunk index and the reader keeps it, so
    /// `refresh` has to leave nothing of it behind: the frames appended after
    /// that read live in chunks the decoded index has no entry for, and after
    /// the re-finalize at an address nothing in it points at.
    #[test]
    fn a_refresh_drops_the_chunk_index_the_last_read_decoded() {
        use crate::io::locking::FileLocking;

        let dir = TmpDir::new("refresh_index");
        let path = dir.file();

        let mut w = SwmrWriter::create_with_locking(&path, FileLocking::Disabled).unwrap();
        let idx = w
            .create_streaming_dataset("frames", DatatypeMessage::u8_type(), &[2, 2])
            .unwrap();
        w.start_swmr().unwrap();
        w.append_frame(idx, &[1u8, 2, 3, 4]).unwrap();
        w.flush().unwrap();

        let mut r = Hdf5Reader::open_swmr_with_locking(&path, FileLocking::Disabled).unwrap();
        assert_eq!(r.read_dataset_raw("frames").unwrap(), vec![1u8, 2, 3, 4]);

        w.append_frame(idx, &[5u8, 6, 7, 8]).unwrap();
        w.close().unwrap();

        r.refresh().unwrap();
        assert_eq!(
            r.read_dataset_raw("frames").unwrap(),
            vec![1u8, 2, 3, 4, 5, 6, 7, 8]
        );
    }

    /// A group created after `start_swmr` is a structural change; the full
    /// re-finalize at close rebuilds every group/root header, so the group
    /// reaches the final file.
    #[test]
    fn group_created_after_start_swmr_committed_at_close() {
        let dir = TmpDir::new("group_after");
        let path = dir.file();
        {
            let mut w = SwmrWriter::create(&path).unwrap();
            let idx = w
                .create_streaming_dataset("frames", DatatypeMessage::u8_type(), &[2, 2])
                .unwrap();
            w.start_swmr().unwrap();
            w.append_frame(idx, &[1u8, 2, 3, 4]).unwrap();
            w.writer_mut().create_group("/", "entry").unwrap();
            w.close().unwrap();
        }
        let r = Hdf5Reader::open(&path).unwrap();
        assert!(
            r.has_group("entry").unwrap(),
            "group created after start_swmr missing: {:?}",
            r.visit_groups()
        );
    }

    /// `start_swmr` stamps the references written before it, so a read in
    /// the SWMR window resolves them.
    #[test]
    fn references_written_before_start_swmr_read_during_it() {
        use crate::format::selection::Selection;
        let dir = TmpDir::new("refs");
        let path = dir.file();
        let mut w = SwmrWriter::create(&path).unwrap();
        w.create_streaming_dataset("frames", DatatypeMessage::u8_type(), &[2, 2])
            .unwrap();
        let writer = w.writer_mut();
        let ctx = *writer.ctx();
        let refs = writer
            .create_dataset("refs", DatatypeMessage::object_reference(&ctx), &[1])
            .unwrap();
        writer
            .write_object_references(refs, 0, &["/frames"])
            .unwrap();
        let regions = writer
            .create_dataset("regions", DatatypeMessage::region_reference(&ctx), &[1])
            .unwrap();
        writer
            .write_region_references(regions, 0, &[("/frames", Selection::All)])
            .unwrap();
        w.start_swmr().unwrap();
        for index in [refs, regions] {
            let read = w
                .writer_mut()
                .read_live(index, |r, n| r.read_references(n))
                .unwrap();
            assert_eq!(read[0].path(), Some("/frames"));
        }
        w.close().unwrap();
    }
}
