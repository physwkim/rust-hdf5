//! Single Writer / Multiple Reader (SWMR) API.
//!
//! Provides a high-level wrapper around the SWMR protocol for streaming
//! frame-based data (e.g., area detector images).

use std::num::NonZeroU32;
use std::path::Path;

use crate::format::alloc::owned;
use crate::format::messages::attribute::AttributeMessage;
use crate::format::messages::datatype::DatatypeMessage;
use crate::format::messages::filter::Filter;
use crate::io::locking::FileLocking;
use crate::io::reader::DatasetReadInfo;
use crate::io::writer::Entered;
use crate::io::Hdf5Reader;
use crate::io::SwmrWriter as IoSwmrWriter;

use crate::error::{Hdf5Error, Result};
use crate::types::{described_image, H5Type};

/// SWMR writer for streaming frame-based data to an HDF5 file.
///
/// Usage:
/// ```no_run
/// use rust_hdf5::swmr::SwmrFileWriter;
///
/// let mut writer = SwmrFileWriter::create("stream.h5").unwrap();
/// let ds = writer.create_streaming_dataset::<f32>("frames", &[256, 256]).unwrap();
/// writer.start_swmr().unwrap();
///
/// // Write frames
/// let frame_data = vec![0.0f32; 256 * 256];
/// let raw: Vec<u8> = frame_data.iter()
///     .flat_map(|v| v.to_le_bytes())
///     .collect();
/// writer.append_frame(ds, &raw).unwrap();
/// writer.flush().unwrap();
///
/// writer.close().unwrap();
/// ```
pub struct SwmrFileWriter {
    inner: IoSwmrWriter,
}

/// The streaming writer held for one operation. Only [`SwmrFileWriter::op`]
/// and [`SwmrFileWriter::op_mut`] make one, and only once the operation has
/// entered the writer, so a writer a panic failed is refused before anything
/// reaches it, and a panic while this is held fails the writer.
struct Op<R> {
    writer: R,
    _op: Entered,
}

impl<R: std::ops::Deref<Target = IoSwmrWriter>> std::ops::Deref for Op<R> {
    type Target = IoSwmrWriter;
    fn deref(&self) -> &IoSwmrWriter {
        &self.writer
    }
}

impl<R: std::ops::DerefMut<Target = IoSwmrWriter>> std::ops::DerefMut for Op<R> {
    fn deref_mut(&mut self) -> &mut IoSwmrWriter {
        &mut self.writer
    }
}

impl SwmrFileWriter {
    #[track_caller]
    fn op(&self) -> Result<Op<&IoSwmrWriter>> {
        Ok(Op {
            _op: self.inner.enter()?,
            writer: &self.inner,
        })
    }

    #[track_caller]
    fn op_mut(&mut self) -> Result<Op<&mut IoSwmrWriter>> {
        let op = self.inner.enter()?;
        Ok(Op {
            writer: &mut self.inner,
            _op: op,
        })
    }

    pub(crate) fn from_writer(writer: crate::io::writer::Hdf5Writer) -> Self {
        Self {
            inner: IoSwmrWriter::from_writer(writer),
        }
    }

    /// Create a new HDF5 file for SWMR streaming using the env-var-derived
    /// locking policy.
    pub fn create<P: AsRef<Path>>(path: P) -> Result<Self> {
        let inner = IoSwmrWriter::create(path.as_ref())?;
        Ok(Self { inner })
    }

    /// Create a new HDF5 file for SWMR streaming with an explicit locking
    /// policy. The writer holds an exclusive lock until [`Self::start_swmr`]
    /// is called, at which point the lock is released so concurrent SWMR
    /// readers can attach.
    pub fn create_with_locking<P: AsRef<Path>>(path: P, locking: FileLocking) -> Result<Self> {
        let inner = IoSwmrWriter::create_with_locking(path.as_ref(), locking)?;
        Ok(Self { inner })
    }

    /// Reopen a cleanly-closed HDF5 file to resume SWMR streaming.
    ///
    /// Existing datasets are reconstructed; locate them with
    /// [`dataset_index`](Self::dataset_index), call [`start_swmr`](Self::start_swmr)
    /// to re-enter SWMR mode, then continue with [`append_frame`](Self::append_frame).
    /// Appending to a multi-frame-chunk dataset (`chunk[0] > 1`) after reopen
    /// is rejected — its final partial band was zero-padded at the original
    /// close. Recovering a crashed (never cleanly closed) file is not supported.
    pub fn open_append<P: AsRef<Path>>(path: P) -> Result<Self> {
        let inner = IoSwmrWriter::open_append(path.as_ref())?;
        Ok(Self { inner })
    }

    /// Reopen a cleanly-closed HDF5 file to resume SWMR streaming with an
    /// explicit locking policy. See [`Self::open_append`].
    pub fn open_append_with_locking<P: AsRef<Path>>(path: P, locking: FileLocking) -> Result<Self> {
        let inner = IoSwmrWriter::open_append_with_locking(path.as_ref(), locking)?;
        Ok(Self { inner })
    }

    /// Return the index of a dataset by name, or `None` if absent.
    ///
    /// Mainly used after [`open_append`](Self::open_append) to recover the
    /// index of a reconstructed dataset for [`append_frame`](Self::append_frame).
    ///
    /// # Errors
    ///
    /// When the lookup reaches links that do not read, a link it cannot
    /// follow, or an object the reopen kept without modelling it.
    pub fn dataset_index(&self, name: &str) -> Result<Option<usize>> {
        Ok(self.op()?.dataset_index(name)?)
    }

    /// Create a streaming dataset.
    ///
    /// The dataset will have shape `[0, frame_dims...]` initially, with
    /// chunk dimensions `[1, frame_dims...]` and unlimited first dimension.
    ///
    /// Returns the dataset index for use with `append_frame`.
    pub fn create_streaming_dataset<T: H5Type>(
        &mut self,
        name: &str,
        frame_dims: &[u64],
    ) -> Result<usize> {
        self.create_streaming_dataset_with_datatype(name, T::hdf5_type(), frame_dims)
    }

    /// [`Self::create_streaming_dataset`] with an explicit stored datatype instead of a
    /// carrier `T`, for a type no `T` describes (e.g. a reduced-precision
    /// type for [`FilterPipeline::nbit`](crate::FilterPipeline::nbit)); an
    /// element is `datatype.element_size()` bytes.
    pub fn create_streaming_dataset_with_datatype(
        &mut self,
        name: &str,
        datatype: crate::DatatypeMessage,
        frame_dims: &[u64],
    ) -> Result<usize> {
        let idx = self
            .inner
            .create_streaming_dataset(name, datatype, frame_dims)?;
        Ok(idx)
    }

    /// Create a streaming dataset whose frames are compressed.
    ///
    /// Like [`create_streaming_dataset`](Self::create_streaming_dataset) but
    /// each appended frame is run through `pipeline` (e.g.
    /// `FilterPipeline::deflate(4)`). SWMR appends and in-place header
    /// updates work the same as for uncompressed streaming datasets.
    pub fn create_streaming_dataset_compressed<T: H5Type>(
        &mut self,
        name: &str,
        frame_dims: &[u64],
        pipeline: crate::format::messages::filter::FilterPipeline,
    ) -> Result<usize> {
        self.create_streaming_dataset_compressed_with_datatype(
            name,
            T::hdf5_type(),
            frame_dims,
            pipeline,
        )
    }

    /// [`Self::create_streaming_dataset_compressed`] with an explicit stored datatype instead of a
    /// carrier `T`, for a type no `T` describes (e.g. a reduced-precision
    /// type for [`FilterPipeline::nbit`](crate::FilterPipeline::nbit)); an
    /// element is `datatype.element_size()` bytes.
    pub fn create_streaming_dataset_compressed_with_datatype(
        &mut self,
        name: &str,
        datatype: crate::DatatypeMessage,
        frame_dims: &[u64],
        pipeline: crate::format::messages::filter::FilterPipeline,
    ) -> Result<usize> {
        let idx = self
            .inner
            .create_streaming_dataset_compressed(name, datatype, frame_dims, pipeline)?;
        Ok(idx)
    }

    /// Create a streaming dataset whose frames are split into fixed-size
    /// chunk tiles.
    ///
    /// `frame_dims` is the per-frame shape (e.g. `[1024, 1024]`);
    /// `frame_chunk` is the tile shape within a frame (e.g. `[256, 256]`),
    /// of the same rank. The on-disk chunk shape becomes
    /// `[1, frame_chunk...]`, so each frame is stored as
    /// `product(frame_dims / frame_chunk)` chunks instead of one. This
    /// mirrors area-detector tiling controls such as NDFileHDF5's
    /// `nRowChunks` / `nColChunks`: it changes only the partial-read
    /// granularity and compression unit, not the stored data.
    /// [`append_frame`](Self::append_frame) accepts a whole frame and
    /// splits it into tiles automatically.
    pub fn create_streaming_dataset_tiled<T: H5Type>(
        &mut self,
        name: &str,
        frame_dims: &[u64],
        frame_chunk: &[u64],
    ) -> Result<usize> {
        let datatype = T::hdf5_type();
        let idx = self.op_mut()?.create_streaming_dataset_tiled(
            name,
            datatype,
            frame_dims,
            frame_chunk,
        )?;
        Ok(idx)
    }

    /// Create a compressed streaming dataset whose frames are split into
    /// fixed-size chunk tiles. See
    /// [`create_streaming_dataset_tiled`](Self::create_streaming_dataset_tiled)
    /// for the meaning of `frame_chunk`; each tile is the compression unit.
    pub fn create_streaming_dataset_tiled_compressed<T: H5Type>(
        &mut self,
        name: &str,
        frame_dims: &[u64],
        frame_chunk: &[u64],
        pipeline: crate::format::messages::filter::FilterPipeline,
    ) -> Result<usize> {
        self.create_streaming_dataset_tiled_compressed_with_datatype(
            name,
            T::hdf5_type(),
            frame_dims,
            frame_chunk,
            pipeline,
        )
    }

    /// [`Self::create_streaming_dataset_tiled_compressed`] with an explicit stored datatype instead of a
    /// carrier `T`, for a type no `T` describes (e.g. a reduced-precision
    /// type for [`FilterPipeline::nbit`](crate::FilterPipeline::nbit)); an
    /// element is `datatype.element_size()` bytes.
    pub fn create_streaming_dataset_tiled_compressed_with_datatype(
        &mut self,
        name: &str,
        datatype: crate::DatatypeMessage,
        frame_dims: &[u64],
        frame_chunk: &[u64],
        pipeline: crate::format::messages::filter::FilterPipeline,
    ) -> Result<usize> {
        let idx = self.op_mut()?.create_streaming_dataset_tiled_compressed(
            name,
            datatype,
            frame_dims,
            frame_chunk,
            pipeline,
        )?;
        Ok(idx)
    }

    /// Create a streaming dataset with full control over the chunk shape,
    /// including the frame axis.
    ///
    /// `chunk` is the complete per-chunk shape, of rank
    /// `frame_dims.len() + 1`: `chunk[0]` frames per chunk (the NDFileHDF5
    /// `nFramesChunks` control) and `chunk[1..]` the per-frame tile shape
    /// (`nRowChunks` / `nColChunks`). When `chunk[0] > 1`,
    /// [`append_frame`](Self::append_frame) buffers whole frames until a
    /// chunk band fills; the final partial band is written (zero-padded) at
    /// [`close`](Self::close), and the dataset's logical frame count always
    /// equals the exact number of frames appended.
    pub fn create_streaming_dataset_chunked<T: H5Type>(
        &mut self,
        name: &str,
        frame_dims: &[u64],
        chunk: &[u64],
    ) -> Result<usize> {
        let datatype = T::hdf5_type();
        let idx = self
            .op_mut()?
            .create_streaming_dataset_chunked(name, datatype, frame_dims, chunk)?;
        Ok(idx)
    }

    /// Compressed variant of
    /// [`create_streaming_dataset_chunked`](Self::create_streaming_dataset_chunked);
    /// each chunk is filtered independently through `pipeline`.
    pub fn create_streaming_dataset_chunked_compressed<T: H5Type>(
        &mut self,
        name: &str,
        frame_dims: &[u64],
        chunk: &[u64],
        pipeline: crate::format::messages::filter::FilterPipeline,
    ) -> Result<usize> {
        self.create_streaming_dataset_chunked_compressed_with_datatype(
            name,
            T::hdf5_type(),
            frame_dims,
            chunk,
            pipeline,
        )
    }

    /// [`Self::create_streaming_dataset_chunked_compressed`] with an explicit stored datatype instead of a
    /// carrier `T`, for a type no `T` describes (e.g. a reduced-precision
    /// type for [`FilterPipeline::nbit`](crate::FilterPipeline::nbit)); an
    /// element is `datatype.element_size()` bytes.
    pub fn create_streaming_dataset_chunked_compressed_with_datatype(
        &mut self,
        name: &str,
        datatype: crate::DatatypeMessage,
        frame_dims: &[u64],
        chunk: &[u64],
        pipeline: crate::format::messages::filter::FilterPipeline,
    ) -> Result<usize> {
        let idx = self.op_mut()?.create_streaming_dataset_chunked_compressed(
            name, datatype, frame_dims, chunk, pipeline,
        )?;
        Ok(idx)
    }

    /// [`Self::create_streaming_dataset_chunked`] with a frame axis that holds
    /// at most `max_frames` frames (`None`: unlimited) and an explicit stored
    /// datatype, filtered through `pipeline` when one is given: NDFileHDF5's
    /// maxdims\[0\] = NumCapture. A bounded frame axis is indexed by a fixed
    /// array, the index libhdf5 picks for it, and an append past
    /// `max_frames` is refused.
    pub fn create_streaming_dataset_with_max_frames(
        &mut self,
        name: &str,
        datatype: crate::DatatypeMessage,
        frame_dims: &[u64],
        chunk: &[u64],
        max_frames: Option<u64>,
        pipeline: Option<crate::format::messages::filter::FilterPipeline>,
    ) -> Result<usize> {
        let idx = self.op_mut()?.create_streaming_dataset_with_max_frames(
            name, datatype, frame_dims, chunk, max_frames, pipeline,
        )?;
        Ok(idx)
    }

    /// Create a fixed-shape multi-dimensional grid dataset that fills at
    /// explicit positions as frames arrive.
    ///
    /// Unlike [`create_streaming_dataset`](Self::create_streaming_dataset),
    /// which appends frames along a single unlimited leading axis, this
    /// creates a dataset of the full bounded shape `dims` (no unlimited axis)
    /// and lets you place each frame at an arbitrary chunk position with
    /// [`write_chunk_at`](Self::write_chunk_at). This mirrors AreaDetector's
    /// "extra dimensions" layout, where a scan of known size (e.g.
    /// `[Na, Nb, H, W]`) is filled in odometer order. `chunk` is the per-chunk
    /// shape of the same rank (typically `[1, …, 1, H, W]`). `dims` is also
    /// the maximum shape; [`set_extent`](Self::set_extent) moves the extent
    /// within it. Returns the dataset index.
    pub fn create_grid_dataset<T: H5Type>(
        &mut self,
        name: &str,
        dims: &[u64],
        chunk: &[u64],
    ) -> Result<usize> {
        self.create_grid_dataset_with_datatype(name, T::hdf5_type(), dims, chunk)
    }

    /// [`Self::create_grid_dataset`] with an explicit stored datatype instead of a
    /// carrier `T`, for a type no `T` describes (e.g. a reduced-precision
    /// type for [`FilterPipeline::nbit`](crate::FilterPipeline::nbit)); an
    /// element is `datatype.element_size()` bytes.
    pub fn create_grid_dataset_with_datatype(
        &mut self,
        name: &str,
        datatype: crate::DatatypeMessage,
        dims: &[u64],
        chunk: &[u64],
    ) -> Result<usize> {
        let idx = self
            .inner
            .create_grid_dataset(name, datatype, dims, chunk)?;
        Ok(idx)
    }

    /// Compressed variant of [`create_grid_dataset`](Self::create_grid_dataset);
    /// each chunk is filtered independently through `pipeline`, and
    /// [`write_chunk_raw_at`](Self::write_chunk_raw_at) can place chunks a
    /// codec already compressed.
    pub fn create_grid_dataset_compressed<T: H5Type>(
        &mut self,
        name: &str,
        dims: &[u64],
        chunk: &[u64],
        pipeline: crate::format::messages::filter::FilterPipeline,
    ) -> Result<usize> {
        self.create_grid_dataset_compressed_with_datatype(
            name,
            T::hdf5_type(),
            dims,
            chunk,
            pipeline,
        )
    }

    /// [`Self::create_grid_dataset_compressed`] with an explicit stored
    /// datatype instead of a carrier `T`, for a type no `T` describes (e.g. a
    /// reduced-precision type for
    /// [`FilterPipeline::nbit`](crate::FilterPipeline::nbit)); an element is
    /// `datatype.element_size()` bytes.
    pub fn create_grid_dataset_compressed_with_datatype(
        &mut self,
        name: &str,
        datatype: crate::DatatypeMessage,
        dims: &[u64],
        chunk: &[u64],
        pipeline: crate::format::messages::filter::FilterPipeline,
    ) -> Result<usize> {
        let idx = self
            .inner
            .create_grid_dataset_compressed(name, datatype, dims, chunk, pipeline)?;
        Ok(idx)
    }

    /// [`Self::create_grid_dataset_with_datatype`] at extent `dims` within
    /// `max_dims` (`None`: unlimited), filtered through `pipeline` when one
    /// is given. One unlimited dimension takes an extensible-array chunk
    /// index and more take a v2 B-tree, as libhdf5 picks them; positions are
    /// written with [`write_chunk_at`](Self::write_chunk_at) as on a fixed
    /// grid, and [`set_extent`](Self::set_extent) moves the extent.
    pub fn create_grid_dataset_with_max(
        &mut self,
        name: &str,
        datatype: crate::DatatypeMessage,
        dims: &[u64],
        max_dims: &[Option<u64>],
        chunk: &[u64],
        pipeline: Option<crate::format::messages::filter::FilterPipeline>,
    ) -> Result<usize> {
        let max: Vec<u64> = max_dims.iter().map(|m| m.unwrap_or(u64::MAX)).collect();
        let idx = self
            .inner
            .create_grid_dataset_with_max(name, datatype, dims, &max, chunk, pipeline)?;
        Ok(idx)
    }

    /// Create a hard link: an additional name for a dataset or group that
    /// already exists in the file.
    ///
    /// No data is copied — the link and its target share one object header,
    /// exactly as `h5py` / libhdf5 hard links do. This is the NeXus-style way
    /// to expose a streaming dataset at an aliased path.
    ///
    /// * `parent_group_path` — full path of the group that will hold the
    ///   link (`"/"` for the root group).
    /// * `link_name` — the new link's name, walked from that group as any
    ///   path is.
    /// * `target_path` — full path of an existing dataset, group or committed
    ///   datatype.
    ///
    /// # Visibility relative to SWMR mode
    ///
    /// A link created **before** [`start_swmr`](Self::start_swmr) is committed
    /// by `start_swmr` and is visible to SWMR readers for the whole streaming
    /// window. A link created **after** `start_swmr` is committed only by
    /// [`close`](Self::close); it does not appear to readers that attach
    /// during the live SWMR window. Create layout links before `start_swmr`
    /// when readers must resolve them while streaming.
    pub fn create_hard_link(
        &mut self,
        parent_group_path: &str,
        link_name: &str,
        target_path: &str,
    ) -> Result<()> {
        crate::path::require_name(parent_group_path)?;
        self.op_mut()?
            .writer_mut()
            .create_hard_link(parent_group_path, link_name, target_path)?;
        Ok(())
    }

    /// Create a group in the file hierarchy.
    ///
    /// * `parent_group_path` — full path of the parent group (`"/"` for the
    ///   root group).
    /// * `name` — leaf name of the new group.
    ///
    /// A nested NeXus layout is built one level at a time, parent first:
    ///
    /// ```no_run
    /// # use rust_hdf5::swmr::SwmrFileWriter;
    /// # let mut writer = SwmrFileWriter::create("stream.h5").unwrap();
    /// writer.create_group("/", "entry").unwrap();
    /// writer.create_group("/entry", "data").unwrap();
    /// ```
    ///
    /// Like [`create_hard_link`](Self::create_hard_link), a group created
    /// before [`start_swmr`](Self::start_swmr) is visible to SWMR readers for
    /// the whole streaming window; one created after is committed only by
    /// [`close`](Self::close).
    pub fn create_group(&mut self, parent_group_path: &str, name: &str) -> Result<()> {
        self.op_mut()?
            .writer_mut()
            .create_group(parent_group_path, name)?;
        Ok(())
    }

    /// Set a string attribute on a group, or on the root group when
    /// `group_path` is `"/"`.
    ///
    /// This is the NeXus way to tag a group with its class — for example
    /// `set_group_attr_string("/entry", "NX_class", "NXentry")`. An existing
    /// attribute of the same name is replaced.
    ///
    /// After [`start_swmr`](Self::start_swmr) a set or replace is committed
    /// at close, as libhdf5 1.14 commits it under SWMR; until then readers
    /// see the attributes as published. This holds for every attribute
    /// setter.
    pub fn set_group_attr_string(
        &mut self,
        group_path: &str,
        name: &str,
        value: &str,
    ) -> Result<()> {
        self.op_mut()?.writer_mut().set_vlen_string_attribute(
            group_attr_target(group_path)?,
            name,
            value,
        )?;
        Ok(())
    }

    /// Set a numeric scalar attribute on a group, or on the root group when
    /// `group_path` is `"/"`. An existing attribute of the same name is
    /// replaced. After [`start_swmr`](Self::start_swmr) it is committed at
    /// close — see [`set_group_attr_string`](Self::set_group_attr_string).
    pub fn set_group_attr_numeric<T: H5Type>(
        &mut self,
        group_path: &str,
        name: &str,
        value: &T,
    ) -> Result<()> {
        let attr = AttributeMessage::scalar_numeric(
            name,
            T::hdf5_type(),
            described_image(std::slice::from_ref(value))?.into_owned(),
        );
        self.op_mut()?
            .writer_mut()
            .set_attribute(group_attr_target(group_path)?, attr)?;
        Ok(())
    }

    /// Set a numeric array attribute on a group, or on the root group when
    /// `group_path` is `"/"` — the group form of
    /// [`set_dataset_attr_array`](Self::set_dataset_attr_array), with the
    /// same shape rule. After [`start_swmr`](Self::start_swmr) it is
    /// committed at close — see
    /// [`set_group_attr_string`](Self::set_group_attr_string).
    pub fn set_group_attr_array<T: H5Type>(
        &mut self,
        group_path: &str,
        name: &str,
        dims: &[u64],
        values: &[T],
    ) -> Result<()> {
        let attr = array_attr(name, dims, values)?;
        self.op_mut()?
            .writer_mut()
            .set_attribute(group_attr_target(group_path)?, attr)?;
        Ok(())
    }

    /// Set a scalar attribute of a caller-supplied datatype on a group, or on
    /// the root group when `group_path` is `"/"` — the SWMR form of
    /// [`H5Group::set_attr_typed`](crate::H5Group::set_attr_typed). After
    /// [`start_swmr`](Self::start_swmr) it is committed at close — see
    /// [`set_group_attr_string`](Self::set_group_attr_string).
    pub fn set_group_attr_typed(
        &mut self,
        group_path: &str,
        name: &str,
        datatype: DatatypeMessage,
        value: Vec<u8>,
    ) -> Result<()> {
        let attr = crate::attribute::typed_scalar_attr(name, datatype, value)?;
        self.op_mut()?
            .writer_mut()
            .set_attribute(group_attr_target(group_path)?, attr)?;
        Ok(())
    }

    /// Create a fixed-shape (non-streaming) dataset and write all its data in
    /// one call. Returns the dataset index.
    ///
    /// This is for the NeXus metadata that surrounds the image stream —
    /// coordinate axes, detector geometry, and (with `dims = &[]`) scalar
    /// values such as `/entry/instrument/detector/distance`. Unlike a
    /// streaming dataset, it is written once and not appended to.
    pub fn write_dataset<T: H5Type>(
        &mut self,
        name: &str,
        dims: &[u64],
        data: &[T],
    ) -> Result<usize> {
        let expected = crate::dataset::element_count(dims, "shape")?;
        if data.len() != expected {
            return Err(crate::error::Hdf5Error::InvalidState(format!(
                "write_dataset: data has {} elements but shape {dims:?} needs {expected}",
                data.len()
            )));
        }
        let image = described_image(data)?;
        let idx = self
            .inner
            .writer_mut()
            .create_dataset(name, T::hdf5_type(), dims)?;
        self.op_mut()?.writer_mut().write_dataset_raw(idx, &image)?;
        Ok(idx)
    }

    /// [`write_dataset`](Self::write_dataset) with a caller-supplied datatype
    /// and the raw element bytes, `dims` product times the type's size — for
    /// NDFileHDF5's NUL-terminated fixed-length string constants, where
    /// [`write_string_dataset`](Self::write_string_dataset) writes a
    /// variable-length one. A byte count that does not match is refused
    /// before the dataset is created.
    pub fn write_dataset_typed(
        &mut self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
        data: &[u8],
    ) -> Result<usize> {
        let n = crate::dataset::element_count(dims, "shape")?;
        let size = datatype.element_size() as usize;
        if n.checked_mul(size) != Some(data.len()) {
            return Err(Hdf5Error::InvalidState(format!(
                "write_dataset_typed: data has {} bytes but shape {dims:?} needs {n} elements \
                 of {size} bytes",
                data.len()
            )));
        }
        let idx = self
            .inner
            .writer_mut()
            .create_dataset(name, datatype, dims)?;
        self.op_mut()?.writer_mut().write_dataset_raw(idx, data)?;
        Ok(idx)
    }

    /// Create a contiguous dataset of `datatype` and shape `dims` (`&[]`:
    /// scalar) whose bytes [`write_dataset_raw`](Self::write_dataset_raw)
    /// supplies later, after [`start_swmr`](Self::start_swmr) too, as
    /// libhdf5's `H5Dwrite` does under SWMR; until then it reads its fill
    /// value. Create it before `start_swmr`.
    pub fn create_dataset_typed(
        &mut self,
        name: &str,
        datatype: DatatypeMessage,
        dims: &[u64],
    ) -> Result<usize> {
        let idx = self
            .inner
            .writer_mut()
            .create_dataset(name, datatype, dims)?;
        Ok(idx)
    }

    /// Overwrite every byte of a contiguous dataset made by
    /// [`create_dataset_typed`](Self::create_dataset_typed), before or after
    /// [`start_swmr`](Self::start_swmr): raw data only, so SWMR readers see
    /// it after the next [`flush`](Self::flush).
    pub fn write_dataset_raw(&mut self, ds_index: usize, data: &[u8]) -> Result<()> {
        self.op_mut()?
            .writer_mut()
            .write_dataset_raw(ds_index, data)?;
        Ok(())
    }

    /// Create a variable-length string dataset (one element per string).
    /// Returns the dataset index. Useful for NeXus metadata such as
    /// `/entry/start_time` or per-frame timestamp arrays.
    ///
    /// The datatype declares UTF-8;
    /// [`write_string_dataset_ascii`](Self::write_string_dataset_ascii)
    /// declares ASCII instead.
    pub fn write_string_dataset(&mut self, name: &str, strings: &[&str]) -> Result<usize> {
        let idx = self.op_mut()?.writer_mut().create_vlen_string_dataset(
            name,
            strings,
            &[strings.len() as u64],
            1,
        )?;
        Ok(idx)
    }

    /// [`write_string_dataset`](Self::write_string_dataset) under an **ASCII**
    /// datatype, the one h5py's `string_dtype("ascii")` produces. A string
    /// that is not 7-bit is rejected rather than mislabelled.
    pub fn write_string_dataset_ascii(&mut self, name: &str, strings: &[&str]) -> Result<usize> {
        let idx = self.op_mut()?.writer_mut().create_vlen_string_dataset(
            name,
            strings,
            &[strings.len() as u64],
            0,
        )?;
        Ok(idx)
    }

    /// Set a string attribute on a dataset, addressed by its index. The
    /// NeXus way to record `units`, `long_name`, `signal`, etc. An existing
    /// attribute of the same name is replaced. After
    /// [`start_swmr`](Self::start_swmr) it is committed at close — see
    /// [`set_group_attr_string`](Self::set_group_attr_string).
    pub fn set_dataset_attr_string(
        &mut self,
        ds_index: usize,
        name: &str,
        value: &str,
    ) -> Result<()> {
        self.op_mut()?.writer_mut().set_vlen_string_attribute(
            crate::io::writer::AttrTarget::Dataset(ds_index),
            name,
            value,
        )?;
        Ok(())
    }

    /// Set a numeric scalar attribute on a dataset, addressed by its index.
    /// An existing attribute of the same name is replaced. After
    /// [`start_swmr`](Self::start_swmr) it is committed at close — see
    /// [`set_group_attr_string`](Self::set_group_attr_string).
    pub fn set_dataset_attr_numeric<T: H5Type>(
        &mut self,
        ds_index: usize,
        name: &str,
        value: &T,
    ) -> Result<()> {
        let attr = AttributeMessage::scalar_numeric(
            name,
            T::hdf5_type(),
            described_image(std::slice::from_ref(value))?.into_owned(),
        );
        self.op_mut()?
            .writer_mut()
            .add_dataset_attribute(ds_index, attr)?;
        Ok(())
    }

    /// Set a scalar attribute of a caller-supplied datatype on a dataset,
    /// addressed by its index — the SWMR form of
    /// [`H5Dataset::set_attr_typed`](crate::H5Dataset::set_attr_typed).
    /// After [`start_swmr`](Self::start_swmr) it is committed at close — see
    /// [`set_group_attr_string`](Self::set_group_attr_string).
    pub fn set_dataset_attr_typed(
        &mut self,
        ds_index: usize,
        name: &str,
        datatype: DatatypeMessage,
        value: Vec<u8>,
    ) -> Result<()> {
        let attr = crate::attribute::typed_scalar_attr(name, datatype, value)?;
        self.op_mut()?
            .writer_mut()
            .add_dataset_attribute(ds_index, attr)?;
        Ok(())
    }

    /// Set a numeric array attribute on a dataset, addressed by its index.
    ///
    /// `dims` are the dimension sizes (e.g. `&[3]` for a 1-D array) and the
    /// number of `values` must equal their product. This is the SWMR
    /// counterpart of [`H5Attribute::write_array`](crate::H5Attribute::write_array),
    /// for the length-ndims `int32` array attributes AreaDetector writes
    /// (`NDArrayDimOffset`, `NDArrayDimBinning`, `NDArrayDimReverse`). An
    /// existing attribute of the same name is replaced.
    ///
    /// After [`start_swmr`](Self::start_swmr) it is committed at close — see
    /// [`set_group_attr_string`](Self::set_group_attr_string). Resolve a
    /// dataset path to its index with [`dataset_index`](Self::dataset_index).
    pub fn set_dataset_attr_array<T: H5Type>(
        &mut self,
        ds_index: usize,
        name: &str,
        dims: &[u64],
        values: &[T],
    ) -> Result<()> {
        let attr = array_attr(name, dims, values)?;
        self.op_mut()?
            .writer_mut()
            .add_dataset_attribute(ds_index, attr)?;
        Ok(())
    }

    /// Set the fill value of a streaming dataset, addressed by its index.
    ///
    /// It determines the value of chunk regions that are never written (a
    /// partial final band, or unwritten tiles). Like `H5Pset_fill_value` it
    /// belongs to the dataset's creation: it is refused once the dataset's
    /// storage holds elements, or for a dataset [`open_append`](Self::open_append)
    /// found.
    ///
    /// `value` is converted into the dataset's datatype as libhdf5 converts a
    /// fill value (`H5O_fill_convert`), refusing a datatype it has no
    /// conversion to.
    pub fn set_dataset_fill_value<T: H5Type>(&mut self, ds_index: usize, value: &T) -> Result<()> {
        self.store_dataset_fill_value(ds_index, |datatype| {
            let width = datatype.element_size() as usize;
            let image =
                crate::dataset::stored_image(std::slice::from_ref(value), datatype, || {
                    Ok(vec![0; width])
                })?;
            Ok(image.into_owned())
        })
    }

    /// [`set_dataset_fill_value`](Self::set_dataset_fill_value) from one
    /// element encoded in the dataset's stored datatype — for a type no `T`
    /// carries, such as one made with a `_with_datatype` constructor.
    /// `bytes` is the element's host-order image, `datatype.element_size()`
    /// bytes long; it is put in the order the datatype declares.
    pub fn set_dataset_fill_value_bytes(&mut self, ds_index: usize, bytes: &[u8]) -> Result<()> {
        self.store_dataset_fill_value(ds_index, |datatype| {
            let width = datatype.element_size() as usize;
            if bytes.len() != width {
                return Err(Hdf5Error::TypeMismatch(format!(
                    "fill value is {} bytes but datatype {datatype} stores {width}",
                    bytes.len()
                )));
            }
            Ok(crate::dataset::to_stored_byte_order(bytes, datatype, width)?.into_owned())
        })
    }

    /// Store as the fill value of dataset `ds_index` the element `image`
    /// makes in its datatype.
    fn store_dataset_fill_value(
        &mut self,
        ds_index: usize,
        image: impl FnOnce(&DatatypeMessage) -> Result<Vec<u8>>,
    ) -> Result<()> {
        let mut op = self.op_mut()?;
        let writer = op.writer_mut();
        if ds_index >= writer.dataset_count() {
            return Err(Hdf5Error::InvalidState(format!(
                "dataset index {ds_index} out of range"
            )));
        }
        let datatype = writer.ds(ds_index).lock().datatype.clone();
        writer.set_dataset_fill_value(ds_index, image(&datatype)?)?;
        Ok(())
    }

    /// Place an existing dataset inside a group.
    ///
    /// By default a dataset created through this writer lives at the root
    /// level; this moves its link record into `group_path` (which must
    /// already exist). The group must be created before `start_swmr` for the
    /// placement to be visible to readers during streaming.
    pub fn assign_dataset_to_group(&mut self, group_path: &str, ds_index: usize) -> Result<()> {
        self.op_mut()?
            .writer_mut()
            .assign_dataset_to_group(group_path, ds_index)?;
        Ok(())
    }

    /// Signal the start of SWMR mode.
    ///
    /// If the disk is too full for it, it can be called again once there is
    /// room.
    pub fn start_swmr(&mut self) -> Result<()> {
        let _op = self.inner.enter_close()?;
        self.inner.start_swmr()?;
        Ok(())
    }

    /// Append a frame of raw data to a streaming dataset.
    ///
    /// The data size must match one frame (product of frame_dims * element_size).
    pub fn append_frame(&mut self, ds_index: usize, data: &[u8]) -> Result<()> {
        self.op_mut()?.append_frame(ds_index, data)?;
        Ok(())
    }

    /// Append a frame that is already filtered (e.g. compressed by a codec
    /// plugin upstream), storing its bytes verbatim — HDF5's direct chunk
    /// write (`H5Dwrite_chunk`) for a streaming dataset.
    ///
    /// `data` is the stored (compressed) image of one frame; the dataset's
    /// filter pipeline, recorded when it was created with a `_compressed`
    /// constructor, is what readers run to decode it. `filter_mask` bit *i*
    /// set means filter *i* was not applied to this frame; pass 0 when the
    /// whole pipeline was. The dataset must store one whole frame per chunk
    /// ([`create_streaming_dataset_compressed`](Self::create_streaming_dataset_compressed),
    /// or a `_chunked_compressed` or filtered `_with_max_frames` chunk of
    /// `[1, frame_dims...]`).
    pub fn append_frame_raw(
        &mut self,
        ds_index: usize,
        data: &[u8],
        filter_mask: u32,
    ) -> Result<()> {
        self.op_mut()?
            .append_frame_raw(ds_index, data, filter_mask)?;
        Ok(())
    }

    /// Write one already-filtered chunk verbatim at an explicit chunk
    /// position of a filtered grid dataset made by
    /// [`create_grid_dataset_compressed`](Self::create_grid_dataset_compressed)
    /// or [`create_grid_dataset_with_max`](Self::create_grid_dataset_with_max)
    /// — HDF5's direct chunk write (`H5Dwrite_chunk`) at a chunk offset.
    /// `filter_mask` bit *i* set means filter *i* was not applied to this
    /// chunk; pass 0 when the whole pipeline was.
    pub fn write_chunk_raw_at(
        &mut self,
        ds_index: usize,
        chunk_coords: &[u64],
        data: &[u8],
        filter_mask: u32,
    ) -> Result<()> {
        self.op_mut()?
            .write_chunk_raw_at(ds_index, chunk_coords, data, filter_mask)?;
        Ok(())
    }

    /// Write one frame at an explicit chunk position of a grid dataset
    /// created with [`create_grid_dataset`](Self::create_grid_dataset) or
    /// [`create_grid_dataset_with_max`](Self::create_grid_dataset_with_max).
    ///
    /// `chunk_coords` are in units of chunks (row-major over the chunk grid)
    /// and `data` must be exactly one full chunk (`product(chunk) *
    /// element_size` bytes; edge chunks are zero-padded by the caller).
    /// Positions may be written in any order, beyond the extent too while
    /// inside the maximum shape, and unwritten positions read back as fill.
    /// As with the streaming path, call [`flush`](Self::flush) to make writes
    /// visible to SWMR readers and set dataset attributes before
    /// [`start_swmr`](Self::start_swmr).
    pub fn write_chunk_at(
        &mut self,
        ds_index: usize,
        chunk_coords: &[u64],
        data: &[u8],
    ) -> Result<()> {
        self.op_mut()?
            .write_chunk_at(ds_index, chunk_coords, data)?;
        Ok(())
    }

    /// [`write_chunk_at`](Self::write_chunk_at) of several chunks, each a
    /// `(chunk_coords, data)` pair stored as `write_chunk_at` stores it. The
    /// filter pipeline runs over the whole batch first, in parallel on the
    /// crate's pool, and then the chunks are stored in order; a chunk whose
    /// filter fails stores none of them.
    pub fn write_chunks_at(&mut self, ds_index: usize, chunks: &[(&[u64], &[u8])]) -> Result<()> {
        self.op_mut()?.write_chunks_at(ds_index, chunks)?;
        Ok(())
    }

    /// Write a hyperslab (`starts`, `counts`, in elements) of a grid dataset
    /// inside its extent. A chunk the selection covers only in part keeps
    /// its other elements, or their fill if it was never written, so frames
    /// sharing a chunk may arrive in any order. `data` is `product(counts) *
    /// element_size` bytes. Call [`flush`](Self::flush) to make it visible.
    pub fn write_slice(
        &mut self,
        ds_index: usize,
        starts: &[u64],
        counts: &[u64],
        data: &[u8],
    ) -> Result<()> {
        self.op_mut()?.write_slice(ds_index, starts, counts, data)?;
        Ok(())
    }

    /// Set a dataset's logical extent within its maximum shape, growing or
    /// shrinking it — libhdf5's `H5Dset_extent`, e.g. a grid's extent
    /// following the positions written so far. A multi-frame-chunk stream,
    /// whose extent counts the frames it buffers, is refused.
    pub fn set_extent(&mut self, ds_index: usize, dims: &[u64]) -> Result<()> {
        self.op_mut()?.set_extent(ds_index, dims)?;
        Ok(())
    }

    /// Write every changed dataset's index and header, then the superblock,
    /// with SWMR ordering, so a reader sees the frames written so far. As
    /// `H5Dflush`, without an `fsync`: [`close`](Self::close) makes the file
    /// durable.
    pub fn flush(&mut self) -> Result<()> {
        self.op_mut()?.flush()?;
        Ok(())
    }

    /// Close and finalize the file.
    pub fn close(self) -> Result<()> {
        self.inner.close()?;
        Ok(())
    }

    /// [`close`](Self::close) that can be called again after it failed, as
    /// [`H5File::try_close`](crate::H5File::try_close): dropping the writer
    /// tries once more, and a failed `fsync` closes the file for good. Once it
    /// succeeds, the writer refuses every operation.
    pub fn try_close(&mut self) -> Result<()> {
        self.inner.try_close()?;
        Ok(())
    }

    /// Close and finalize the file without the final `fsync`, as
    /// [`H5File::close_no_sync`](crate::H5File::close_no_sync) does: on
    /// return the file is complete and readable, but not durable against
    /// power loss or an OS crash until the OS writes its page cache back.
    /// Dropping the writer finalizes durably.
    pub fn close_no_sync(self) -> Result<()> {
        self.inner.close_no_sync()?;
        Ok(())
    }
}

/// SWMR reader for monitoring a streaming HDF5 file.
///
/// Opens a file being written by a concurrent [`SwmrFileWriter`] and
/// periodically calls [`refresh`](Self::refresh) to pick up new data.
///
/// ```no_run
/// use rust_hdf5::swmr::SwmrFileReader;
///
/// let mut reader = SwmrFileReader::open("stream.h5").unwrap();
///
/// loop {
///     reader.refresh().unwrap();
///     let names = reader.dataset_names().unwrap();
///     if let Some(shape) = reader.dataset_shape("frames").ok() {
///         println!("frames shape: {:?}", shape);
///         if shape[0] > 0 {
///             let data = reader.read_dataset_raw("frames").unwrap();
///             println!("got {} bytes", data.len());
///             break;
///         }
///     }
///     std::thread::sleep(std::time::Duration::from_millis(100));
/// }
/// ```
pub struct SwmrFileReader {
    reader: Hdf5Reader,
}

impl SwmrFileReader {
    /// Open an HDF5 file for SWMR reading using the env-var-derived
    /// locking policy. Takes a shared lock, which coexists with other
    /// concurrent SWMR readers; [`SwmrFileWriter`] holds none after
    /// `start_swmr`.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let reader = Hdf5Reader::open_swmr(path.as_ref())?;
        Ok(Self { reader })
    }

    /// Open an HDF5 file for SWMR reading with an explicit locking policy.
    pub fn open_with_locking<P: AsRef<Path>>(path: P, locking: FileLocking) -> Result<Self> {
        let reader = Hdf5Reader::open_swmr_with_locking(path.as_ref(), locking)?;
        Ok(Self { reader })
    }

    /// Re-read the superblock and dataset metadata from disk.
    ///
    /// Call this periodically to pick up new data written by the concurrent
    /// SWMR writer.
    pub fn refresh(&mut self) -> Result<()> {
        self.reader.refresh()?;
        Ok(())
    }

    /// How many times a metadata read whose checksum fails is attempted
    /// before [`refresh`](Self::refresh) or a read fails. 100 unless set, the
    /// default libhdf5 gives a SWMR reader.
    pub fn metadata_read_attempts(&self) -> NonZeroU32 {
        self.reader.metadata_read_attempts()
    }

    /// Set how many times a metadata read whose checksum fails is attempted
    /// (`H5Pset_metadata_read_attempts`).
    ///
    /// The writer rewrites metadata in place, so a read can catch an image it
    /// is part way through; the checksum fails, and reading again after a
    /// short sleep gets the finished image. Each sleep doubles from 1 ns up
    /// to about 1 ms. A checksum that still fails on the last attempt is
    /// returned as the error.
    pub fn set_metadata_read_attempts(&mut self, attempts: NonZeroU32) {
        self.reader.set_metadata_read_attempts(attempts);
    }

    /// The path of every dataset, each once, as
    /// [`H5File::dataset_names`](crate::H5File::dataset_names) lists them.
    ///
    /// # Errors
    ///
    /// As [`H5File::dataset_names`](crate::H5File::dataset_names).
    pub fn dataset_names(&self) -> Result<Vec<String>> {
        self.reader.require_visit()?;
        Ok(self.reader.dataset_names())
    }

    /// Return the current shape of a dataset.
    pub fn dataset_shape(&mut self, name: &str) -> Result<Vec<u64>> {
        Ok(self.reader.dataset_shape(name)?)
    }

    /// Read the raw bytes of a dataset.
    pub fn read_dataset_raw(&mut self, name: &str) -> Result<Vec<u8>> {
        Ok(self.reader.read_dataset_raw(name)?)
    }

    /// Read a dataset as a typed vector.
    ///
    /// `T` must have the dataset's exact element width — the same
    /// width-checked byte reinterpretation as
    /// [`H5Dataset::read_raw`](crate::dataset::H5Dataset::read_raw), with no
    /// datatype conversion. Use
    /// [`dataset_element_size`](Self::dataset_element_size) to size-check a
    /// type at runtime.
    pub fn read_dataset<T: H5Type>(&mut self, name: &str) -> Result<Vec<T>> {
        let found = self.reader.locate(name)?;
        let info = found.opened_info()?;
        let es = check_element_width::<T>(info)?;
        let view = found.read_view()?;
        let total = crate::format::bytes::to_usize(Hdf5Reader::raw_size_of(info, view.dims(info)))?;
        if es == 0 || !total.is_multiple_of(es) {
            return Err(crate::error::Hdf5Error::TypeMismatch(format!(
                "raw data size {total} is not a multiple of element size {es}"
            )));
        }
        // As the non-SWMR full read: the image lands in the vector this
        // returns rather than in a byte buffer copied into it afterwards.
        crate::io::reader::read_image_into_new(total / es, |image| {
            crate::dataset::read_host_image(
                image,
                &info.datatype,
                es,
                crate::io::file_handle::ReadDst::Fresh,
                |buf, dst| Ok(found.read_raw_into(&view, buf, dst)?),
            )
        })
    }

    /// Read a slice (hyperslab) of a dataset as raw bytes.
    ///
    /// `starts[d]` is the first index along dimension `d`, `counts[d]` is how
    /// many. For a streaming dataset this reads only the chunks the slice
    /// overlaps — the efficient way for a live viewer to fetch the latest
    /// frame without re-reading the whole stream.
    pub fn read_slice_raw(
        &mut self,
        name: &str,
        starts: &[u64],
        counts: &[u64],
    ) -> Result<Vec<u8>> {
        Ok(self.reader.read_slice(name, starts, counts)?)
    }

    /// Read one chunk's stored bytes and filter mask, with no filter undone
    /// — `H5Dread_chunk` (h5py: `Dataset.id.read_direct_chunk`).
    ///
    /// `chunk_coords` counts chunks, not elements, one per dimension. The
    /// lookup decodes only the index blocks on the way to that chunk, so the
    /// cost does not grow with the number of chunks written.
    ///
    /// `Ok(None)` when the writer has not put a chunk there as of the last
    /// [`refresh`](Self::refresh): none is indexed at those coordinates, or
    /// they lie beyond the extent read then but inside the maximum shape.
    /// `Err` when the dataset is not chunked or `chunk_coords` has the wrong
    /// rank or lies outside the maximum shape's chunk grid.
    pub fn read_chunk_raw(
        &mut self,
        name: &str,
        chunk_coords: &[u64],
    ) -> Result<Option<(Vec<u8>, u32)>> {
        Ok(self.reader.read_chunk_raw(name, chunk_coords)?)
    }

    /// A dataset's filter pipeline in application order, as
    /// [`H5Dataset::filters`](crate::dataset::H5Dataset::filters) reports
    /// it: what undoes the bytes [`read_chunk_raw`](Self::read_chunk_raw)
    /// returns, under its filter mask. Empty for an unfiltered dataset.
    pub fn dataset_filters(&mut self, name: &str) -> Result<Vec<Filter>> {
        Ok(self
            .reader
            .locate(name)?
            .opened_info()?
            .filter_pipeline
            .as_ref()
            .map(|fp| fp.filters.clone())
            .unwrap_or_default())
    }

    /// Read a slice (hyperslab) of a dataset as a typed vector.
    /// See [`read_slice_raw`](Self::read_slice_raw); `T`'s width is checked
    /// like [`read_dataset`](Self::read_dataset).
    pub fn read_slice<T: H5Type>(
        &mut self,
        name: &str,
        starts: &[u64],
        counts: &[u64],
    ) -> Result<Vec<T>> {
        let found = self.reader.locate(name)?;
        let info = found.opened_info()?;
        check_element_width::<T>(info)?;
        let view = found.read_view()?;
        bytes_to_typed(found.read_slice(&view, starts, counts)?, &info.datatype)
    }

    /// Read a variable-length string dataset.
    pub fn read_vlen_strings(&mut self, name: &str) -> Result<Vec<String>> {
        Ok(self.reader.read_vlen_strings(name)?)
    }

    /// Element size of a dataset's datatype, in bytes — enough to size a
    /// read buffer without knowing the concrete element type at compile time.
    pub fn dataset_element_size(&mut self, name: &str) -> Result<usize> {
        Ok(self
            .reader
            .locate(name)?
            .opened_info()?
            .datatype
            .element_size() as usize)
    }

    /// The path of every group below the root, each once, as
    /// [`H5File::dataset_names`](crate::H5File::dataset_names) lists
    /// datasets.
    ///
    /// # Errors
    ///
    /// As [`H5File::dataset_names`](crate::H5File::dataset_names).
    pub fn group_paths(&self) -> Result<Vec<String>> {
        self.reader.require_visit()?;
        Ok(self.reader.visit_groups())
    }

    /// Whether a group exists. A leading `/` is tolerated.
    ///
    /// # Errors
    ///
    /// When the lookup reaches links that do not read or a link it cannot
    /// follow, rather than answering `false`, and for an empty path, which
    /// names no group (`H5Lexists` refuses it).
    pub fn has_group(&self, group_path: &str) -> Result<bool> {
        crate::path::require_name(group_path)?;
        Ok(self.reader.has_group(group_path.trim_start_matches('/'))?)
    }

    /// Names of the attributes on a dataset.
    pub fn dataset_attr_names(&mut self, name: &str) -> Result<Vec<String>> {
        Ok(self.reader.dataset_attr_names(name)?)
    }

    /// Read a dataset's attribute as a string (e.g. `units`, `NX_class`).
    pub fn dataset_attr_string(&mut self, dataset: &str, attr: &str) -> Result<String> {
        Ok(self.reader.dataset_attr(dataset, attr)?.string_value()?)
    }

    /// Names of the attributes on a group, the root group's when
    /// `group_path` reaches it. A leading `/` is tolerated.
    pub fn group_attr_names(&mut self, group_path: &str) -> Result<Vec<String>> {
        crate::path::require_name(group_path)?;
        Ok(self.reader.group_attr_names(group_path)?)
    }

    /// Read a group's attribute as a string (the NeXus `NX_class` etc.),
    /// the root group's when `group_path` reaches it. A leading `/` is
    /// tolerated.
    pub fn group_attr_string(&mut self, group_path: &str, attr: &str) -> Result<String> {
        crate::path::require_name(group_path)?;
        Ok(self.reader.group_attr(group_path, attr)?.string_value()?)
    }
}

/// The writer-side attribute list a group path names; the writer resolves
/// it to the group it reaches, the root group's file-level list included.
fn group_attr_target(group_path: &str) -> crate::io::IoResult<crate::io::writer::AttrTarget<'_>> {
    crate::path::require_name(group_path)?;
    Ok(crate::io::writer::AttrTarget::Group(group_path))
}

/// The width gate for the typed reads: without it, reinterpreting the raw
/// bytes splits or merges elements — an f64 dataset read as `i32` passed the
/// divisibility check and silently returned twice as many garbage values.
fn check_element_width<T: H5Type>(info: &DatasetReadInfo) -> Result<usize> {
    let width = crate::types::element_width::<T>()?;
    let stored = info.datatype.element_size() as usize;
    if width != stored {
        return Err(crate::error::Hdf5Error::TypeMismatch(format!(
            "read type has element size {width} but dataset has element size {stored}",
        )));
    }
    Ok(width)
}

/// Reinterpret a raw byte buffer as a typed vector. The buffer length must
/// be a whole multiple of `T`'s element size, and the stored image is
/// converted to the host's first ([`read_host_image`](crate::dataset::read_host_image))
/// — reinterpretation is only the stored value when the two agree.
fn bytes_to_typed<T: H5Type>(raw: Vec<u8>, datatype: &DatatypeMessage) -> Result<Vec<T>> {
    let es = crate::types::element_width::<T>()?;
    if es == 0 || !raw.len().is_multiple_of(es) {
        return Err(crate::error::Hdf5Error::TypeMismatch(format!(
            "raw data size {} is not a multiple of element size {es}",
            raw.len()
        )));
    }
    crate::io::reader::read_image_into_new(raw.len() / es, |image| {
        crate::dataset::read_host_image(
            image,
            datatype,
            es,
            crate::io::file_handle::ReadDst::Fresh,
            |buf, _| {
                crate::format::defined::Byte::copy_in(buf, &raw);
                Ok(())
            },
        )
    })
}

/// The array attribute message for `values` of shape `dims`, whose product
/// must be the value count (an empty shape is a scalar, one value).
fn array_attr<T: H5Type>(name: &str, dims: &[u64], values: &[T]) -> Result<AttributeMessage> {
    let expected = crate::dataset::element_count(dims, "shape")?;
    if values.len() != expected {
        return Err(crate::error::Hdf5Error::InvalidState(format!(
            "attribute '{name}': {} values but shape {dims:?} needs {expected}",
            values.len()
        )));
    }
    Ok(AttributeMessage::array_numeric(
        name,
        T::hdf5_type(),
        dims,
        owned(described_image(values)?)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A panic inside a streaming operation fails the writer: later
    /// operations and `close` return its error, and the drop writes neither
    /// the band a multi-frame chunk still buffers nor anything else.
    #[test]
    fn a_panic_in_a_streaming_operation_fails_the_writer_and_drains_nothing() {
        let path =
            std::env::temp_dir().join(format!("rust_hdf5_swmr_op_panic_{}.h5", std::process::id()));
        let mut w = SwmrFileWriter::create_with_locking(&path, FileLocking::Disabled).unwrap();
        let d = w
            .create_streaming_dataset_chunked::<i32>("d", &[2], &[4, 2])
            .unwrap();
        w.append_frame(d, &[1, 0, 0, 0, 2, 0, 0, 0]).unwrap();
        let on_disk = std::fs::read(&path).unwrap();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _op = w.op_mut().unwrap();
            panic!("a streaming operation panics part way");
        }));
        assert!(panicked.is_err());
        let failed = |r: Result<()>| match r {
            Err(Hdf5Error::InvalidState(why)) => {
                assert!(
                    why.contains("panicked") && why.contains(concat!(file!(), ":")),
                    "{why}"
                )
            }
            other => panic!("{other:?}"),
        };
        failed(w.append_frame(d, &[3, 0, 0, 0, 4, 0, 0, 0]));
        failed(w.flush());
        failed(w.dataset_index("d").map(drop));
        failed(w.close());
        assert_eq!(std::fs::read(&path).unwrap(), on_disk);
        std::fs::remove_file(&path).ok();
    }
}
