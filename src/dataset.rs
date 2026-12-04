//! Dataset creation and I/O.
//!
//! Datasets are created via the fluent [`DatasetBuilder`] API obtained from
//! [`H5File::new_dataset`](crate::file::H5File::new_dataset). Once created,
//! the [`H5Dataset`] handle can read or write raw typed data.

use std::borrow::Cow;
use std::mem::MaybeUninit;

use crate::attribute::AttrBuilder;
use crate::error::{Hdf5Error, Result};
use crate::file::{
    borrow_inner, clone_inner, land_parent, route, same_inner, H5FileInner, SharedInner,
};
use crate::format::defined::Byte;
use crate::format::messages::dataspace::DataspaceMessage;
use crate::format::messages::datatype::{ByteOrder, DatatypeMessage};
use crate::format::messages::fill_value::{negative_size, FillState};
use crate::format::messages::filter::Filter;
use crate::format::messages::virtual_mapping::VirtualMapping;
use crate::format::nbit_scaleoffset::Conversion;
use crate::format::reference::{Reference, ReferenceTarget};
use crate::format::selection::check_hyperslab;
use crate::format::selection::Selection;
use crate::format::storage_kind::AttributeStorage;
use crate::io::file_handle::ReadDst;
use crate::io::reader::{
    check_hyperslab_read, read_image_into_new, DatasetReadInfo, ExternalFileSegment, Hdf5Reader,
};
use crate::io::writer::{ChunkBytes, ChunkCreateProps, ChunkIndexKind, Hdf5Writer, Writes};
use crate::types::{element_width, H5Type};

// ---------------------------------------------------------------------------
// DatasetBuilder
// ---------------------------------------------------------------------------

/// A fluent builder for creating datasets.
///
/// Obtained from [`H5File::new_dataset::<T>()`](crate::file::H5File::new_dataset).
///
/// ```no_run
/// # use rust_hdf5::H5File;
/// let file = H5File::create("builder.h5").unwrap();
/// let ds = file.new_dataset::<f32>()
///     .shape(&[10, 20])
///     .create("temperatures")
///     .unwrap();
/// ```
pub struct DatasetBuilder<T: H5Type> {
    file_inner: SharedInner,
    shape: Option<Vec<u64>>,
    is_null: bool,
    chunk_dims: Option<Vec<u64>>,
    max_shape: Option<Vec<Option<u64>>>,
    is_compact: bool,
    early_allocation: bool,
    dont_filter_partial_chunks: bool,
    deflate_level: Option<u32>,
    shuffle: bool,
    custom_pipeline: Option<crate::format::messages::filter::FilterPipeline>,
    group_path: Option<String>,
    /// The `H5Iget_name` of the group handle this builds through, where
    /// `group_path` is where that group is.
    group_name: String,
    fill_value: Option<FillSource<T>>,
    fill_time: Option<FillTime>,
    datatype_override: Option<crate::format::messages::datatype::DatatypeMessage>,
    committed_type: Option<String>,
    references: Option<ReferenceElement>,
    external: Option<Vec<(String, u64, u64)>>,
    efile_prefix: Option<String>,
    /// Each mapping, with the extent of the source dataspace its source
    /// selection was made in.
    virtual_mappings: Vec<(VirtualMapping, Vec<u64>)>,
    _marker: std::marker::PhantomData<T>,
}

/// Which reference a `*_references()` builder call asked the elements to be.
///
/// One field rather than a flag per kind: an element is a whole-object
/// reference or a region reference, never both, and the width of each is only
/// known once the file's address size is (see
/// [`DatatypeMessage::object_reference`] and
/// [`DatatypeMessage::region_reference`]).
///
/// [`DatatypeMessage::object_reference`]: crate::format::messages::datatype::DatatypeMessage::object_reference
/// [`DatatypeMessage::region_reference`]: crate::format::messages::datatype::DatatypeMessage::region_reference
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReferenceElement {
    /// `H5T_STD_REF_OBJ`.
    Object,
    /// `H5T_STD_REF_DSETREG`.
    Region,
    /// `H5T_STD_REF`, the 1.12 form. One datatype for all three 1.12 kinds:
    /// the element leads with the kind it holds, so `H5T__ref_disk_getsize`
    /// sizes every element for the widest of them and a dataset of this type
    /// may hold objects, regions and attributes alike.
    Revised,
}

impl ReferenceElement {
    /// The stored datatype for this kind in a file with `ctx`'s address size.
    fn datatype(
        self,
        ctx: &crate::format::FormatContext,
    ) -> crate::format::messages::datatype::DatatypeMessage {
        use crate::format::messages::datatype::DatatypeMessage;
        match self {
            Self::Object => DatatypeMessage::object_reference(ctx),
            Self::Region => DatatypeMessage::region_reference(ctx),
            Self::Revised => DatatypeMessage::std_object_reference(ctx),
        }
    }
}

impl<T: H5Type> DatasetBuilder<T> {
    pub(crate) fn new(file_inner: SharedInner) -> Self {
        Self {
            file_inner,
            shape: None,
            is_null: false,
            chunk_dims: None,
            max_shape: None,
            is_compact: false,
            early_allocation: false,
            dont_filter_partial_chunks: false,
            deflate_level: None,
            shuffle: false,
            custom_pipeline: None,
            group_path: None,
            group_name: "/".to_string(),
            fill_value: None,
            fill_time: None,
            datatype_override: None,
            committed_type: None,
            references: None,
            external: None,
            efile_prefix: None,
            virtual_mappings: Vec::new(),
            _marker: std::marker::PhantomData,
        }
    }

    pub(crate) fn new_in_group(
        file_inner: SharedInner,
        group_path: String,
        group_name: String,
    ) -> Self {
        Self {
            file_inner,
            shape: None,
            is_null: false,
            chunk_dims: None,
            max_shape: None,
            is_compact: false,
            early_allocation: false,
            dont_filter_partial_chunks: false,
            deflate_level: None,
            shuffle: false,
            custom_pipeline: None,
            group_path: Some(group_path),
            group_name,
            fill_value: None,
            fill_time: None,
            datatype_override: None,
            committed_type: None,
            references: None,
            external: None,
            efile_prefix: None,
            virtual_mappings: Vec::new(),
            _marker: std::marker::PhantomData,
        }
    }

    /// Set the dataset dimensions.
    ///
    /// This is required before calling [`create`](Self::create), unless
    /// [`null`](Self::null) was called instead.
    /// Use an empty slice `&[]` for a scalar (0-dimensional) dataset.
    #[must_use]
    pub fn shape<S: AsRef<[u64]>>(mut self, dims: S) -> Self {
        self.shape = Some(dims.as_ref().to_vec());
        self
    }

    /// Create a scalar (0-dimensional) dataset holding a single value.
    #[must_use]
    pub fn scalar(mut self) -> Self {
        self.shape = Some(vec![]);
        self
    }

    /// Create a dataset with the NULL dataspace: no elements at all.
    ///
    /// Distinct from [`scalar`](Self::scalar), which holds exactly one
    /// element. A NULL dataset holds zero bytes of data and cannot be
    /// written to — [`write_raw`](H5Dataset::write_raw) and
    /// [`write_raw_bytes`](H5Dataset::write_raw_bytes) return an error. It
    /// takes any storage but chunked, and an optional filter on it is set
    /// aside, as libhdf5 sets it aside; h5py reads it as `h5py.Empty`.
    #[must_use]
    pub fn null(mut self) -> Self {
        self.is_null = true;
        self
    }

    /// Set chunk dimensions for chunked storage.
    ///
    /// When set, the dataset uses chunked storage with the extensible array
    /// index. You should also call [`max_shape`](Self::max_shape) or
    /// [`resizable`](Self::resizable) to allow extending.
    #[must_use]
    pub fn chunk(mut self, chunk_dims: &[u64]) -> Self {
        self.chunk_dims = Some(chunk_dims.to_vec());
        self
    }

    /// Make all dimensions unlimited (resizable).
    ///
    /// This sets max_dims to u64::MAX for all dimensions.
    #[must_use]
    pub fn resizable(mut self) -> Self {
        self.max_shape = Some(vec![None; self.shape.as_ref().map_or(0, |s| s.len())]);
        self
    }

    /// Set maximum dimensions. `None` means unlimited for that dimension.
    #[must_use]
    pub fn max_shape(mut self, max: &[Option<u64>]) -> Self {
        self.max_shape = Some(max.to_vec());
        self
    }

    /// Store the raw data inside the dataset's object header —
    /// `H5Pset_layout(dcpl, H5D_COMPACT)`.
    ///
    /// A compact dataset costs no data block and no second seek to read, which
    /// suits the small per-run constants an analysis file is full of. It is
    /// bounded by what one object header message can hold
    /// ([`MAX_COMPACT_DATA`](crate::MAX_COMPACT_DATA) bytes) and it
    /// is fixed in size: [`chunk`](Self::chunk), a filter, and an unlimited
    /// [`max_shape`](Self::max_shape) are all rejected at
    /// [`create`](Self::create), as libhdf5 rejects them.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::create("compact.h5").unwrap();
    /// let ds = file.new_dataset::<i32>()
    ///     .shape([16])
    ///     .compact()
    ///     .create("data")
    ///     .unwrap();
    /// ds.write_raw(&(0..16i32).collect::<Vec<_>>()).unwrap();
    /// ```
    #[must_use]
    pub fn compact(mut self) -> Self {
        self.is_compact = true;
        self
    }

    /// Allocate the whole of a dataset's storage at create —
    /// `H5Pset_alloc_time(dcpl, H5D_ALLOC_TIME_EARLY)`, h5py's
    /// `alloc_time=h5d.ALLOC_TIME_EARLY`.
    ///
    /// Every chunk exists, holding the fill value, before anything is
    /// written, and so does each chunk a later extent change adds, so an
    /// unwritten chunk costs a read of fill bytes rather than a miss. On a
    /// fixed-shape unfiltered dataset that is also what lets libhdf5 pick
    /// its cheapest chunk index — the *implicit* index, which is no index at
    /// all: the chunks are one contiguous run in grid order and a chunk's
    /// address is arithmetic. This builder makes the same choice under the
    /// same conditions, so such a dataset is written with no index structure
    /// in the file.
    ///
    /// A contiguous dataset's block is likewise placed and filled at create
    /// rather than at its first write. Compact storage is always allocated
    /// at create, and a NULL dataspace or a virtual dataset has nothing to
    /// allocate: either only records the allocation time, as libhdf5 does.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::create("implicit.h5").unwrap();
    /// let ds = file.new_dataset::<i32>()
    ///     .shape([16])
    ///     .chunk(&[4])
    ///     .early_allocation()
    ///     .create("data")
    ///     .unwrap();
    /// ds.write_raw(&(0..16i32).collect::<Vec<_>>()).unwrap();
    /// ```
    #[must_use]
    pub fn early_allocation(mut self) -> Self {
        self.early_allocation = true;
        self
    }

    /// Store partial edge chunks unfiltered (`H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS`).
    #[must_use]
    pub fn dont_filter_partial_chunks(mut self) -> Self {
        self.dont_filter_partial_chunks = true;
        self
    }

    /// Enable deflate (gzip) compression with the given level (0-9).
    ///
    /// Requires chunked storage (call `.chunk()` before `.create()`).
    /// Level 0 = no compression, 9 = maximum compression. Default is 6.
    #[must_use]
    pub fn deflate(mut self, level: u32) -> Self {
        self.deflate_level = Some(level);
        self
    }

    /// Enable the shuffle filter — `H5Pset_shuffle(dcpl)`, h5py's
    /// `shuffle=True`.
    ///
    /// Shuffle reorders a chunk's bytes by their position within an element,
    /// which typically improves how well a compressor behind it does on
    /// numeric data. It is a permutation, not a compressor: on its own it
    /// leaves the chunk exactly as large as it was, which is what
    /// `H5Pset_shuffle` without a compressor writes. Combine it with
    /// [`deflate`](Self::deflate) to compress the shuffled stream. Requires
    /// chunked storage.
    ///
    /// The element width the filter records is the dataset's, so a
    /// [`datatype`](Self::datatype) override is what it follows when the
    /// stored element is not `T` itself.
    #[must_use]
    pub fn shuffle(mut self) -> Self {
        self.shuffle = true;
        self
    }

    /// Enable shuffle + deflate compression — the same pipeline as
    /// `.shuffle().deflate(level)`.
    ///
    /// Shuffle reorders bytes by position within elements before compression,
    /// which typically improves compression ratios for numeric data.
    /// Requires chunked storage.
    #[must_use]
    pub fn shuffle_deflate(mut self, level: u32) -> Self {
        self.shuffle = true;
        self.deflate_level = Some(level);
        self
    }

    /// Enable Zstandard compression with the given level (1-22, default 3).
    ///
    /// Requires chunked storage (call `.chunk()` before `.create()`).
    #[must_use]
    pub fn zstd(mut self, level: u32) -> Self {
        self.custom_pipeline = Some(crate::format::messages::filter::FilterPipeline::zstd(level));
        self
    }

    /// Set a custom filter pipeline for compression.
    ///
    /// This takes precedence over [`deflate`](Self::deflate) and
    /// [`shuffle_deflate`](Self::shuffle_deflate). Requires chunked storage.
    #[must_use]
    pub fn filter_pipeline(
        mut self,
        pipeline: crate::format::messages::filter::FilterPipeline,
    ) -> Self {
        self.custom_pipeline = Some(pipeline);
        self
    }

    /// Override the stored element datatype.
    ///
    /// By default the dataset is created with the datatype derived from the
    /// Rust type parameter `T` ([`H5Type::hdf5_type`]). Use this to store a
    /// different on-disk datatype than the in-memory element type — for
    /// example a reduced-precision fixed-point type that matches an N-bit
    /// filter (see [`FilterPipeline::nbit`]). Typed writes and the
    /// [`fill_value`](Self::fill_value) convert each `T` into it as
    /// `H5Dwrite` converts the memory type into the file type, and are
    /// refused where libhdf5 has no conversion.
    ///
    /// [`H5Type::hdf5_type`]: crate::H5Type::hdf5_type
    /// [`FilterPipeline::nbit`]: crate::FilterPipeline::nbit
    #[must_use]
    pub fn datatype(mut self, dt: crate::format::messages::datatype::DatatypeMessage) -> Self {
        self.datatype_override = Some(dt);
        self
    }

    /// Build the dataset on the committed (named) datatype at `path` —
    /// h5py's `dtype=f["name"]`, `H5Dcreate2` with a committed type id.
    ///
    /// The dataset does not describe its type: its header stores a pointer to
    /// that object, so the type is defined once and every dataset sharing it
    /// is guaranteed to agree. The type comes from the committed object, so
    /// this supersedes both `T` and [`datatype`](Self::datatype).
    ///
    /// The path is resolved at [`create`](Self::create), which fails when no
    /// committed datatype is there — commit it with
    /// [`H5File::commit_datatype`](crate::file::H5File::commit_datatype)
    /// first. As in `H5Topen2`, it starts at the group the builder came from
    /// unless it begins with `/`.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// # use rust_hdf5::format::messages::datatype::DatatypeMessage;
    /// let file = H5File::create("committed.h5").unwrap();
    /// file.commit_datatype("temperature", DatatypeMessage::f64_type()).unwrap();
    /// file.new_dataset::<f64>()
    ///     .committed_type("temperature")
    ///     .shape([4])
    ///     .create("readings")
    ///     .unwrap();
    /// ```
    #[must_use]
    pub fn committed_type(mut self, path: &str) -> Self {
        self.committed_type = Some(path.to_string());
        self
    }

    /// Store object references — h5py's `h5py.ref_dtype`.
    ///
    /// The elements are written with
    /// [`write_object_references`](H5Dataset::write_object_references) and
    /// name objects by path. The element width is the file's address size, so
    /// the datatype is resolved at [`create`](Self::create) rather than here;
    /// it overrides both `T` and any [`datatype`](Self::datatype) call.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::create("refs.h5").unwrap();
    /// file.new_dataset::<i32>().shape([4]).create("target").unwrap();
    /// let refs = file.new_dataset::<u64>()
    ///     .object_references()
    ///     .shape([1])
    ///     .create("refs")
    ///     .unwrap();
    /// refs.write_object_references(&["/target"]).unwrap();
    /// file.close().unwrap();
    /// ```
    #[must_use]
    pub fn object_references(mut self) -> Self {
        self.references = Some(ReferenceElement::Object);
        self
    }

    /// Store revised object references — the 1.12 `H5T_STD_REF`.
    ///
    /// Same paths and same [`write_object_references`](H5Dataset::write_object_references)
    /// call as [`object_references`](Self::object_references); only the stored
    /// element differs, carrying the reference's kind alongside the address so
    /// one datatype can hold every reference kind. h5py cannot read it, so
    /// prefer the pre-1.12 form for files h5py will open.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::create("stdrefs.h5").unwrap();
    /// file.new_dataset::<i32>().shape([4]).create("target").unwrap();
    /// let refs = file.new_dataset::<u64>()
    ///     .std_object_references()
    ///     .shape([1])
    ///     .create("refs")
    ///     .unwrap();
    /// refs.write_object_references(&["/target"]).unwrap();
    /// file.close().unwrap();
    /// ```
    #[must_use]
    pub fn std_object_references(mut self) -> Self {
        self.references = Some(ReferenceElement::Revised);
        self
    }

    /// Store revised region references — `H5R_DATASET_REGION2`, written into
    /// the same `H5T_STD_REF` datatype
    /// [`std_object_references`](Self::std_object_references) makes.
    ///
    /// The elements are written with
    /// [`write_std_region_references`](H5Dataset::write_std_region_references).
    /// What distinguishes them from the pre-1.12
    /// [`region_references`](Self::region_references) is the element, not the
    /// datatype: a 1.12 element names its own kind, so one dataset of this type
    /// may hold object, region and attribute references together. h5py 3.15
    /// cannot read any of them, so prefer the pre-1.12 form for files h5py will
    /// open.
    ///
    /// ```no_run
    /// # use rust_hdf5::{H5File, Hyperslab, HyperslabBlock, LibverBound, Selection};
    /// let file = H5File::options().libver(LibverBound::V112).create("stdregions.h5").unwrap();
    /// file.new_dataset::<i32>().shape([8]).create("target").unwrap();
    /// let refs = file.new_dataset::<u64>()
    ///     .std_region_references()
    ///     .shape([1])
    ///     .create("refs")
    ///     .unwrap();
    /// let rows = Selection::Hyperslab {
    ///     rank: 1,
    ///     form: Hyperslab::Blocks(vec![HyperslabBlock { start: vec![0], end: vec![2] }]),
    /// };
    /// refs.write_std_region_references(&[("/target", rows)]).unwrap();
    /// file.close().unwrap();
    /// ```
    #[must_use]
    pub fn std_region_references(self) -> Self {
        self.std_object_references()
    }

    /// Store attribute references — `H5R_ATTR`, the one reference kind with no
    /// pre-1.12 form, in the same `H5T_STD_REF` datatype
    /// [`std_object_references`](Self::std_object_references) makes.
    ///
    /// The elements are written with
    /// [`write_attribute_references`](H5Dataset::write_attribute_references) and
    /// name an object and one of its attributes. h5py 3.15 cannot read them.
    ///
    /// ```no_run
    /// # use rust_hdf5::{H5File, LibverBound};
    /// let file = H5File::options().libver(LibverBound::V112).create("attrrefs.h5").unwrap();
    /// let target = file.new_dataset::<i32>().shape([4]).create("target").unwrap();
    /// target.new_attr::<i32>().shape([3]).create("note").unwrap()
    ///     .write_array(&[7i32, 8, 9]).unwrap();
    /// let refs = file.new_dataset::<u64>()
    ///     .attribute_references()
    ///     .shape([1])
    ///     .create("refs")
    ///     .unwrap();
    /// refs.write_attribute_references(&[("/target", "note")]).unwrap();
    /// file.close().unwrap();
    /// ```
    #[must_use]
    pub fn attribute_references(self) -> Self {
        self.std_object_references()
    }

    /// Store dataset region references — h5py's `h5py.regionref_dtype`.
    ///
    /// The elements are written with
    /// [`write_region_references`](H5Dataset::write_region_references) and name
    /// a dataset plus a selection over it. The element is a global-heap id, so
    /// its width follows the file's address size and the datatype is resolved
    /// at [`create`](Self::create) rather than here; it overrides both `T` and
    /// any [`datatype`](Self::datatype) call.
    ///
    /// ```no_run
    /// # use rust_hdf5::{H5File, Hyperslab, HyperslabBlock, Selection};
    /// let file = H5File::create("regions.h5").unwrap();
    /// file.new_dataset::<i32>().shape([8]).create("target").unwrap();
    /// let refs = file.new_dataset::<u64>()
    ///     .region_references()
    ///     .shape([1])
    ///     .create("refs")
    ///     .unwrap();
    /// let rows = Selection::Hyperslab {
    ///     rank: 1,
    ///     form: Hyperslab::Blocks(vec![HyperslabBlock { start: vec![0], end: vec![2] }]),
    /// };
    /// refs.write_region_references(&[("/target", rows)]).unwrap();
    /// file.close().unwrap();
    /// ```
    #[must_use]
    pub fn region_references(mut self) -> Self {
        self.references = Some(ReferenceElement::Region);
        self
    }

    /// Keep the raw data in files outside this one — `H5Pset_external`,
    /// h5py's `external=[(name, offset, size)]`.
    ///
    /// Each entry is a file name, the byte offset in it where that entry's
    /// region starts, and how many bytes of the dataset it holds; the entries
    /// concatenate, in order, into the dataset's bytes and together must cover
    /// them. A relative name is resolved against `HDF5_EXTFILE_PREFIX` the way
    /// libhdf5 resolves it, so the same name reads back through this crate and
    /// through h5py. The storage is contiguous by definition, which rules out
    /// [`chunk`](Self::chunk), a filter, [`compact`](Self::compact),
    /// [`null`](Self::null) and either reference kind.
    ///
    /// The named files are created on first write and never truncated, so
    /// several datasets may own disjoint ranges of one file.
    ///
    /// The last entry may take the unlimited size
    /// [`external_file_list::UNLIMITED`](crate::format::messages::external_file_list::UNLIMITED)
    /// (`H5O_EFL_UNLIMITED`), which makes it absorb the whole rest of the
    /// dataset however far it grows. A dataset whose
    /// [`max_shape`](Self::max_shape) is unlimited must have one, since no
    /// finite reservation could cover it, and only the first dimension may be
    /// extendible — both `H5D__efl_construct`'s rules.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::create("ext.h5").unwrap();
    /// let ds = file.new_dataset::<i32>()
    ///     .shape([16])
    ///     .external(&[("ext.raw", 0, 64)])
    ///     .create("data")
    ///     .unwrap();
    /// ds.write_raw(&(0..16i32).collect::<Vec<_>>()).unwrap();
    /// ```
    #[must_use]
    pub fn external(mut self, files: &[(&str, u64, u64)]) -> Self {
        self.external = Some(
            files
                .iter()
                .map(|&(name, offset, size)| (name.to_string(), offset, size))
                .collect(),
        );
        self
    }

    /// `H5Pset_efile_prefix` on the dapl `H5Dcreate2` takes — the directory
    /// the raw data files named by [`external`](Self::external) are created
    /// under, and looked for under on every later write through this handle.
    ///
    /// `H5D__create` builds `dset->shared->extfile_prefix` from the dapl
    /// (H5Dint.c:1318) and `H5D__efl_write` joins each slot name against it
    /// with the same single-path `H5_combine_path` the read side uses
    /// (H5Defl.c:429-431) — so this decides where the bytes land, and the
    /// prefix a later reader names must agree for it to find them.
    ///
    /// Measured under libhdf5 1.14.6 and 2.0.0: writing through a dapl that
    /// names a directory creates the raw data file there and nowhere else,
    /// and a directory that does not exist fails the write outright rather
    /// than being created.
    ///
    /// It shares [`DatasetAccess::efile_prefix`]'s rules, both being
    /// `H5D__build_file_prefix`: `HDF5_EXTFILE_PREFIX` shadows this outright
    /// (H5Dint.c:1084-1090), a leading `${ORIGIN}` stands for the directory
    /// holding the HDF5 file (:1105-1113), and `"."` or `""` means no prefix
    /// (:1098-1102), which leaves a stored name to resolve against the
    /// process's current directory.
    ///
    /// Ignored by a dataset that names no external files, which has no slot
    /// name to join.
    #[must_use]
    pub fn efile_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.efile_prefix = Some(prefix.into());
        self
    }

    /// Map part of this dataset onto part of a dataset in another file, making
    /// it virtual — `H5Pset_virtual`, one `VirtualLayout[...] =
    /// VirtualSource(...)` assignment in h5py.
    ///
    /// The arguments are `H5Pset_virtual`'s, in its order: which elements of
    /// *this* dataset the mapping fills, the file and dataset the data comes
    /// from, and the source dataspace — the source dataset's shape (`[]` for
    /// a scalar) and which of its elements the data comes from. Call it once
    /// per mapping; they apply in the order given, which is the order libhdf5
    /// resolves overlapping ones in.
    ///
    /// The source file is named exactly as stored — resolved against
    /// `HDF5_VDS_PREFIX`, or the virtual dataset's own directory, when the
    /// file is read — and `"."` means this file. Nothing is opened here: a
    /// source that does not exist yet is legal, and reads of the unmapped or
    /// unresolvable parts return the [`fill_value`](Self::fill_value).
    ///
    /// [`create`](Self::create) refuses a mapping libhdf5 refuses: a point
    /// selection; two bounded selections, the virtual one over this
    /// dataset's shape and the source one over `source_shape`, of different
    /// element counts; a bounded virtual selection over an unlimited source
    /// one; and a virtual selection reaching past this dataset's shape in a
    /// bounded dimension. The source's maximum shape is not asked for: libhdf5
    /// never consults it.
    ///
    /// A virtual dataset stores nothing of its own, which rules out
    /// [`chunk`](Self::chunk), a filter, [`compact`](Self::compact),
    /// [`null`](Self::null), [`external`](Self::external) and either reference
    /// kind — and makes writing to it an error, since its elements belong to
    /// the source datasets.
    ///
    /// An unlimited (`H5S_UNLIMITED`) selection is written as one: such a
    /// mapping grows with its source, and the dataset's extent in that
    /// dimension is whatever the sources reachable when it is opened supply
    /// (`H5D__virtual_set_extent_unlim`). Two unlimited selections must hold
    /// as many elements in their other dimensions.
    ///
    /// A source name may carry libhdf5's `printf`-style substitutions: `%b`
    /// is the block index and `%%` an escaped literal `%`. One such mapping
    /// stands for the family of source datasets that fill the successive
    /// blocks of an unlimited virtual selection, so it is legal only with an
    /// unlimited virtual selection over a limited source selection holding
    /// as many elements as one block, and the dataset's extent stops at the
    /// first block whose source is missing.
    ///
    /// ```no_run
    /// # use rust_hdf5::{H5File, Selection};
    /// let file = H5File::create("vds.h5").unwrap();
    /// let ds = file.new_dataset::<i32>()
    ///     .shape([16])
    ///     .virtual_mapping(Selection::All, "src.h5", "src", [16], Selection::All)
    ///     .create("vds")
    ///     .unwrap();
    /// ```
    #[must_use]
    pub fn virtual_mapping<S: AsRef<[u64]>>(
        mut self,
        virtual_selection: Selection,
        source_file: &str,
        source_dataset: &str,
        source_shape: S,
        source_selection: Selection,
    ) -> Self {
        self.virtual_mappings.push((
            VirtualMapping {
                source_file_name: source_file.to_string(),
                source_dset_name: source_dataset.to_string(),
                source_selection,
                virtual_selection,
            },
            source_shape.as_ref().to_vec(),
        ));
        self
    }

    /// Set a user-defined fill value for unwritten elements.
    ///
    /// Without this, datasets use the HDF5 default zero-fill. When set,
    /// the value is written into the dataset's fill-value message
    /// (`fill_defined = 2`), so HDF5 readers treat unallocated chunks and
    /// unwritten regions as this value rather than zero.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::create("fv.h5").unwrap();
    /// let ds = file.new_dataset::<f32>()
    ///     .shape(&[100])
    ///     .fill_value(f32::NAN)
    ///     .create("data")
    ///     .unwrap();
    /// ```
    ///
    /// [`create`](Self::create) converts `value` into the dataset's datatype
    /// as libhdf5 converts a fill value (`H5O_fill_convert`), refusing a
    /// datatype it has no conversion to.
    #[must_use]
    pub fn fill_value(mut self, value: T) -> Self {
        self.fill_value = Some(FillSource::Value(value));
        self
    }

    /// Set the fill value from one element already encoded in the dataset's
    /// stored datatype — for a stored type no `T` carries, such as an N-bit
    /// [`datatype`](Self::datatype) override or a runtime compound.
    ///
    /// `bytes` is the element's host-order image; [`create`](Self::create)
    /// checks its length against the stored datatype's element size and puts
    /// it in the declared byte order.
    #[must_use]
    pub fn fill_value_bytes(mut self, bytes: &[u8]) -> Self {
        self.fill_value = Some(FillSource::Stored(bytes.to_vec()));
        self
    }

    /// Set when the fill value is written into allocated storage —
    /// `H5Pset_fill_time`.
    ///
    /// Without this, a dataset gets [`FillTime::IfSet`]
    /// (`H5D_CRT_FILL_TIME_DEF`), the default every dataset creation
    /// property list carries. [`FillTime::Never`] applies to a dataset with
    /// no fill value too: it only stops this writer's own eager tiling of
    /// the value into newly allocated storage, not the default zero-fill
    /// that storage already has, so its only observable effect is on a
    /// dataset that also calls [`fill_value`](Self::fill_value). A datatype
    /// holding a variable-length type refuses [`FillTime::Never`], as
    /// libhdf5 does.
    ///
    /// ```no_run
    /// # use rust_hdf5::{FillTime, H5File};
    /// let file = H5File::create("fv.h5").unwrap();
    /// let ds = file.new_dataset::<f32>()
    ///     .shape(&[100])
    ///     .fill_value(f32::NAN)
    ///     .fill_time(FillTime::Never)
    ///     .create("data")
    ///     .unwrap();
    /// ```
    #[must_use]
    pub fn fill_time(mut self, time: FillTime) -> Self {
        self.fill_time = Some(time);
        self
    }

    /// Finalize and create the dataset with the given `name`.
    ///
    /// The name is the link name within the root group (e.g. `"data"` or
    /// `"group1/data"` once nested groups are supported).
    pub fn create(mut self, name: &str) -> Result<H5Dataset> {
        // A committed type is resolved before the dataset exists and recorded
        // after, here rather than in each storage path: every path reaches
        // this one return, so a dataset can never be built on a committed
        // type and then fail to say so — which would silently write the type
        // out in full instead of pointing at the object.
        let committed = self.resolve_committed_type()?;
        let landing = land_parent(&self.file_inner, &self.full_name(name)?)?;
        let opened_by = landing.name_from(&self.group_name, name);
        let (file_inner, landed) = (landing.cell, landing.path);
        let name = if same_inner(&file_inner, &self.file_inner) {
            name.to_string()
        } else {
            self.file_inner = clone_inner(&file_inner);
            self.group_path = None;
            landed
        };
        let ds = self.create_object(
            &name,
            committed.as_ref().map(|(_, _, dt)| dt.clone()),
            opened_by,
        )?;
        // A type committed in another file is copied, not shared, as libhdf5
        // does for a dataset an external link puts in another file.
        if let (Some((type_file, share, _)), DatasetInfo::Writer { index, .. }) =
            (committed, &ds.info)
        {
            if same_inner(&type_file, &file_inner) {
                let inner = borrow_inner(&file_inner)?;
                if let H5FileInner::Writer(writer) = &*inner {
                    writer.share_committed_type(*index, share);
                }
            }
        }
        Ok(ds)
    }

    fn full_name(&self, name: &str) -> Result<String> {
        Ok(crate::path::join(
            self.group_path.as_deref().unwrap_or(""),
            name,
        )?)
    }

    /// The committed datatype this dataset is built on — the file holding
    /// it, its index there and the type it holds; `None` when
    /// [`committed_type`](Self::committed_type) was not called.
    fn resolve_committed_type(&self) -> Result<Option<(SharedInner, usize, DatatypeMessage)>> {
        let Some(path) = self.committed_type.as_deref() else {
            return Ok(None);
        };
        if self.references.is_some() {
            // Both name the stored type and they cannot both be it: the
            // pointer would say the elements are the committed type while the
            // reference writers write addresses. True of either reference
            // kind — an object reference is an address, a region reference is
            // a global-heap address plus a serialized selection.
            return Err(Hdf5Error::InvalidState(
                "a dataset cannot be built on a committed datatype and hold references".into(),
            ));
        }
        let (file, path) = route(&self.file_inner, &self.full_name(path)?)?;
        let inner = borrow_inner(&file)?;
        let (share, datatype) = match &*inner {
            H5FileInner::Writer(writer) => writer.committed_datatype_for_share(&path)?,
            H5FileInner::Reader(_) => {
                return Err(Hdf5Error::InvalidState(
                    "cannot create a dataset in read mode".into(),
                ))
            }
            H5FileInner::Closed => return Err(Hdf5Error::InvalidState("file is closed".into())),
        };
        drop(inner);
        Ok(Some((file, share, datatype)))
    }

    /// Everything [`create`](Self::create) does apart from recording the
    /// committed-type share; `committed` is the type that object holds.
    fn create_object(
        self,
        name: &str,
        committed: Option<DatatypeMessage>,
        opened_by: String,
    ) -> Result<H5Dataset> {
        let full_name = self.full_name(name)?;

        let datatype = if let Some(kind) = self.references {
            // The element is measured in file addresses, and only the writer
            // knows how wide one is for this file.
            let inner = borrow_inner(&self.file_inner)?;
            match &*inner {
                H5FileInner::Writer(writer) => kind.datatype(writer.ctx()),
                H5FileInner::Reader(_) => {
                    return Err(Hdf5Error::InvalidState(
                        "cannot create a dataset in read mode".into(),
                    ))
                }
                H5FileInner::Closed => {
                    return Err(Hdf5Error::InvalidState("file is closed".into()))
                }
            }
        } else if let Some(dt) = committed {
            // The object header holds the type; the dataset stores a pointer
            // to it, but every size and payload check still needs the type
            // itself.
            dt
        } else {
            self.datatype_override.clone().unwrap_or_else(T::hdf5_type)
        };
        // Size one element from the on-disk datatype, not the carrier `T`. For
        // the default path this is `T::hdf5_type()`'s size; when a `datatype()`
        // override is set (N-bit, or a runtime `CompoundType`), the stored type
        // — not `T` — defines the element width, so the dataspace, the raw
        // allocation, and the `write_raw` length check all agree with the bytes
        // libhdf5/h5py will read.
        let element_size = datatype.element_size() as usize;
        // The fill-value message holds one element in the dataset's own
        // datatype, known only once the override is resolved, and the
        // builder's calls can arrive in either order.
        let fill_value = match &self.fill_value {
            Some(FillSource::Value(value)) => Some(
                stored_image(std::slice::from_ref(value), &datatype, || {
                    Ok(vec![0; element_size])
                })?
                .into_owned(),
            ),
            Some(FillSource::Stored(bytes)) if bytes.len() != element_size => {
                return Err(Hdf5Error::TypeMismatch(format!(
                    "fill value is {} bytes but datatype {datatype} stores {element_size}",
                    bytes.len()
                )))
            }
            Some(FillSource::Stored(bytes)) => {
                Some(to_stored_byte_order(bytes, &datatype, element_size)?.into_owned())
            }
            None => None,
        };
        // Refused before the dataset exists, as H5Dcreate refuses it.
        if let Some(time) = self.fill_time {
            crate::io::writer::check_fill_time(&datatype, time.wire_byte())?;
        }

        // The requested filter pipeline, if any. Every index builds it from
        // the same options, so one owner resolves it: a second construction
        // site is what let a request naming no compressor — shuffle on its
        // own — fall through to unfiltered storage.
        let explicit_pipeline = || {
            use crate::format::messages::filter::FilterPipeline;
            if let Some(p) = self.custom_pipeline.clone() {
                return p;
            }
            match (self.shuffle, self.deflate_level) {
                (true, Some(level)) => FilterPipeline::shuffle_deflate(level),
                (true, None) => FilterPipeline::shuffle(),
                // deflate_level (checked by wants_filter).
                (false, level) => FilterPipeline::deflate(level.unwrap()),
            }
        };
        // `H5D__create` asks whether the pipeline holds a filter
        // (H5Dint.c:1309 at eeba6ab8), not whether one was configured.
        let wants_filter = self
            .custom_pipeline
            .as_ref()
            .map_or(self.shuffle || self.deflate_level.is_some(), |p| {
                !p.filters.is_empty()
            });
        // Filters that `H5Z_ignore_filters` sets aside (H5Dint.c:1269 at
        // eeba6ab8) are exempt from the chunked-layout check and stored with
        // no layout but a chunked one.
        let space = {
            use crate::format::messages::dataspace::DataspaceClass;
            match self.shape.as_deref() {
                _ if self.is_null => DataspaceClass::Null,
                Some([]) => DataspaceClass::Scalar,
                _ => DataspaceClass::Simple,
            }
        };
        let ignored = match wants_filter {
            true => crate::io::writer::filters_ignored(&explicit_pipeline(), space, &datatype),
            false => Ok(false),
        };
        let filtered = wants_filter && matches!(ignored, Ok(false));

        // A filter pipeline requires chunked storage. When a filter is
        // requested without explicit chunk dimensions on a dataset that no
        // other storage class claims, store the whole dataset as a single
        // chunk. (This is one whole-dataset chunk, not h5py's ~1 MiB
        // chunk-size heuristic; pass explicit chunk dimensions for large
        // datasets.)
        let auto_chunk: Option<Vec<u64>> = match self.shape.as_deref() {
            Some(shape)
                if self.chunk_dims.is_none()
                    && wants_filter
                    && !shape.is_empty()
                    && !self.is_null
                    && !self.is_compact
                    && self.external.is_none()
                    && self.virtual_mappings.is_empty() =>
            {
                Some(shape.iter().map(|&d| d.max(1)).collect())
            }
            _ => None,
        };

        // `H5Pset_chunk_opts` refuses a layout that is not chunked
        // (H5Pdcpl.c:2635 at eeba6ab8).
        if self.dont_filter_partial_chunks && self.chunk_dims.is_none() && auto_chunk.is_none() {
            return Err(Hdf5Error::InvalidState(
                "dont_filter_partial_chunks needs a chunked layout: name chunk dimensions \
                 of a dataset with at least one dimension"
                    .into(),
            ));
        }

        // External storage *is* contiguous storage: the layout message says
        // contiguous with an undefined address, and the External File List
        // beside it says where the bytes really are. Every other storage class
        // names bytes of its own, so none of them can also name these.
        if self.external.is_some() {
            if self.chunk_dims.is_some() || filtered || self.is_compact {
                return Err(Hdf5Error::InvalidState(
                    "a dataset whose raw data lives in external files is contiguous, so it \
                     cannot also be chunked, filtered or compact"
                        .into(),
                ));
            }
            if self.references.is_some() {
                return Err(Hdf5Error::InvalidState(
                    "object and region references are stamped into the dataset's own \
                     contiguous block, which a dataset stored in external files has none of"
                        .into(),
                ));
            }
        }

        // A virtual dataset stores nothing of its own — its elements are read
        // out of the datasets its mappings name — so it can be none of the
        // storage classes that do, and there is no block for a reference
        // writer to stamp into either.
        if !self.virtual_mappings.is_empty() {
            if self.chunk_dims.is_some() || filtered || self.is_compact || self.external.is_some() {
                return Err(Hdf5Error::InvalidState(
                    "a virtual dataset's elements live in the datasets its mappings name, \
                     so it cannot also be chunked, filtered, compact or stored in external \
                     files"
                        .into(),
                ));
            }
            if self.references.is_some() {
                return Err(Hdf5Error::InvalidState(
                    "object and region references are stamped into the dataset's own \
                     contiguous block, which a virtual dataset has none of"
                        .into(),
                ));
            }
        }

        // A NULL dataspace holds no elements at all, so no chunk grid to
        // scatter into (H5Dchunk.c:897-898 at eeba6ab8).
        if self.is_null && self.chunk_dims.is_some() {
            return Err(Hdf5Error::InvalidState(
                "a NULL dataspace dataset cannot be chunked".into(),
            ));
        }

        let shape = match self.shape {
            _ if self.is_null => Vec::new(),
            Some(shape) => shape,
            None => {
                return Err(Hdf5Error::InvalidState(
                    "shape must be set before calling create()".into(),
                ))
            }
        };
        let dims_u64: Vec<u64> = shape.to_vec();
        // The extent every creator but the chunked ones is handed.
        let max_extent: Option<Vec<u64>> = self
            .max_shape
            .as_ref()
            .map(|max| max.iter().map(|m| m.unwrap_or(u64::MAX)).collect());
        let extent = |max: Option<&[u64]>| -> Result<DataspaceMessage> {
            if self.is_null {
                return Ok(DataspaceMessage::null());
            }
            Ok(DataspaceMessage::extent(&dims_u64, max)?)
        };

        // A filter `H5Z_ignore_filters` refuses is refused after the create
        // gate's name, datatype and extent checks (H5Dint.c:1269 at eeba6ab8).
        if let Err(refused) = ignored {
            match &*borrow_inner(&self.file_inner)? {
                H5FileInner::Writer(writer) => {
                    let space = extent(max_extent.as_deref())?;
                    writer.begin_create(&full_name, &datatype, Some(&space))?;
                }
                H5FileInner::Reader(_) => {
                    return Err(Hdf5Error::InvalidState(
                        "cannot create a dataset in read mode".into(),
                    ));
                }
                H5FileInner::Closed => {
                    return Err(Hdf5Error::InvalidState("file is closed".into()));
                }
            }
            return Err(refused.into());
        }

        if self.is_compact {
            // The raw data is the layout message, so there is no chunk grid to
            // filter and no room to grow into: `H5D__compact_construct` refuses
            // a max dimension above the current one, and `H5Pset_layout` and
            // `H5Pset_chunk` overwrite each other rather than combining.
            if self.chunk_dims.is_some() || filtered {
                return Err(Hdf5Error::InvalidState(
                    "a compact dataset stores its data in the object header, so it \
                     cannot be chunked or filtered"
                        .into(),
                ));
            }
            let space = extent(max_extent.as_deref())?;
            if space
                .max_dims
                .as_ref()
                .is_some_and(|max| max.iter().zip(&space.dims).any(|(m, d)| m > d))
            {
                return Err(Hdf5Error::InvalidState(
                    "a compact dataset cannot be extendible: its maximum shape must \
                     equal its shape"
                        .into(),
                ));
            }

            let (index, parts) = {
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        let idx = writer.create_compact_dataset(&full_name, datatype, space)?;
                        // Set before the fill value: NEVER must be in place
                        // before that call decides whether to eager-tile it.
                        if let Some(time) = self.fill_time {
                            writer.set_dataset_fill_time(idx, time.wire_byte())?;
                        }
                        if let Some(ref fv) = fill_value {
                            writer.set_dataset_fill_value(idx, fv.clone())?;
                        }
                        (
                            idx,
                            writer.dataset_handle_parts(idx, &DatasetAccess::new())?,
                        )
                    }
                    H5FileInner::Reader(_) => {
                        return Err(Hdf5Error::InvalidState(
                            "cannot create a dataset in read mode".into(),
                        ));
                    }
                    H5FileInner::Closed => {
                        return Err(Hdf5Error::InvalidState("file is closed".into()));
                    }
                }
            };

            return Ok(H5Dataset::new_writer(
                clone_inner(&self.file_inner),
                index,
                parts,
                opened_by,
            ));
        }

        if !self.virtual_mappings.is_empty() {
            let (index, parts) = {
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        let idx = writer.create_virtual_dataset(
                            &full_name,
                            datatype,
                            extent(max_extent.as_deref())?,
                            &self.virtual_mappings,
                        )?;
                        // The fill value is what a read of an unmapped — or
                        // unresolvable — element returns, so it is the one
                        // dataset property a virtual dataset carries about its
                        // own elements. Nothing is tiled into storage: it has
                        // none.
                        // Set before the fill value: NEVER must be in place
                        // before that call decides whether to eager-tile it.
                        if let Some(time) = self.fill_time {
                            writer.set_dataset_fill_time(idx, time.wire_byte())?;
                        }
                        if let Some(ref fv) = fill_value {
                            writer.set_dataset_fill_value(idx, fv.clone())?;
                        }
                        // Records the time only: no storage of its own (H5Dint.c:2399).
                        if self.early_allocation {
                            writer.allocate_dataset_early(idx)?;
                        }
                        (
                            idx,
                            writer.dataset_handle_parts(idx, &DatasetAccess::new())?,
                        )
                    }
                    H5FileInner::Reader(_) => {
                        return Err(Hdf5Error::InvalidState(
                            "cannot create a dataset in read mode".into(),
                        ));
                    }
                    H5FileInner::Closed => {
                        return Err(Hdf5Error::InvalidState("file is closed".into()));
                    }
                }
            };

            return Ok(H5Dataset::new_writer(
                clone_inner(&self.file_inner),
                index,
                parts,
                opened_by,
            ));
        }

        if let Some(chunk_dims) = self.chunk_dims.as_ref().or(auto_chunk.as_ref()) {
            // Chunked dataset
            let chunk_u64: Vec<u64> = chunk_dims.clone();
            let max_u64: Vec<u64> = if let Some(ref max) = self.max_shape {
                max.iter().map(|m| m.unwrap_or(u64::MAX)).collect()
            } else {
                // Default: max = current
                dims_u64.clone()
            };

            let (index, parts) = {
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        let idx = writer.construct_chunked_dataset(
                            &full_name,
                            datatype,
                            &dims_u64,
                            &max_u64,
                            &chunk_u64,
                            ChunkCreateProps {
                                pipeline: wants_filter.then(explicit_pipeline),
                                early_allocation: self.early_allocation,
                                chunk_opts: self.dont_filter_partial_chunks,
                            },
                        )?;
                        if self.dont_filter_partial_chunks {
                            writer.set_dont_filter_partial_chunks(idx);
                        }
                        // Set before the fill value: NEVER must be in place
                        // before that call decides whether to eager-tile it.
                        if let Some(time) = self.fill_time {
                            writer.set_dataset_fill_time(idx, time.wire_byte())?;
                        }
                        if let Some(ref fv) = fill_value {
                            writer.set_dataset_fill_value(idx, fv.clone())?;
                        }
                        if self.early_allocation {
                            writer.allocate_dataset_early(idx)?;
                        }
                        (
                            idx,
                            writer.dataset_handle_parts(idx, &DatasetAccess::new())?,
                        )
                    }
                    H5FileInner::Reader(_) => {
                        return Err(Hdf5Error::InvalidState(
                            "cannot create a dataset in read mode".into(),
                        ));
                    }
                    H5FileInner::Closed => {
                        return Err(Hdf5Error::InvalidState("file is closed".into()));
                    }
                }
            };

            Ok(H5Dataset::new_writer(
                clone_inner(&self.file_inner),
                index,
                parts,
                opened_by,
            ))
        } else {
            // Contiguous dataset (original path)
            // `H5D__contig_construct` refuses room to grow (H5Dcontig.c:455-457
            // at eeba6ab8); external storage is checked by its own creator.
            let space = extent(max_extent.as_deref())?;
            if self.external.is_none()
                && space
                    .max_dims
                    .as_ref()
                    .is_some_and(|max| max.iter().zip(&space.dims).any(|(m, d)| m > d))
            {
                return Err(Hdf5Error::InvalidState(
                    "a contiguous dataset cannot be extendible: its maximum shape must \
                     equal its shape; chunk it to let it grow"
                        .into(),
                ));
            }
            let efile_access = match self.efile_prefix.as_deref() {
                Some(p) => DatasetAccess::new().efile_prefix(p),
                None => DatasetAccess::new(),
            };
            let (index, parts) = {
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        let idx = match self.external.as_deref() {
                            Some(files) => {
                                let slots: Vec<(&str, u64, u64)> = files
                                    .iter()
                                    .map(|(name, offset, size)| (name.as_str(), *offset, *size))
                                    .collect();
                                writer
                                    .create_external_dataset(&full_name, datatype, space, &slots)?
                            }
                            None if self.is_null => {
                                writer.create_null_dataset(&full_name, datatype)?
                            }
                            None => writer.create_dataset(&full_name, datatype, &dims_u64)?,
                        };
                        // Before anything that can write raw bytes: the
                        // prefix an external dataset's slot names are joined
                        // against is settled by the create, as
                        // `H5D__build_file_prefix` settles it for
                        // `H5D__create` (H5Dint.c:1318).
                        let parts = writer.dataset_handle_parts(idx, &efile_access)?;
                        // Set before the fill value: NEVER must be in place
                        // before that call decides whether to eager-tile it.
                        if let Some(time) = self.fill_time {
                            writer.set_dataset_fill_time(idx, time.wire_byte())?;
                        }
                        if let Some(ref fv) = fill_value {
                            writer.set_dataset_fill_value(idx, fv.clone())?;
                        }
                        if self.early_allocation {
                            writer.allocate_dataset_early(idx)?;
                        }
                        (idx, parts)
                    }
                    H5FileInner::Reader(_) => {
                        return Err(Hdf5Error::InvalidState(
                            "cannot create a dataset in read mode".into(),
                        ));
                    }
                    H5FileInner::Closed => {
                        return Err(Hdf5Error::InvalidState("file is closed".into()));
                    }
                }
            };

            Ok(H5Dataset::new_writer(
                clone_inner(&self.file_inner),
                index,
                parts,
                opened_by,
            ))
        }
    }
}

// ---------------------------------------------------------------------------
// DatasetInfo
// ---------------------------------------------------------------------------

/// Internal metadata about a dataset handle.
enum DatasetInfo {
    /// A dataset created via `new_dataset().create()` in write mode.
    Writer {
        /// Index into the writer's dataset list.
        index: usize,
        /// Size of one element in bytes.
        element_size: usize,
        /// Which chunk index this dataset uses, `None` when its storage is
        /// not chunked. One field rather than a flag per index: a dataset
        /// has exactly one chunk index, and the flags could spell
        /// combinations ("not chunked, but indexed by a v2 B-tree") that no
        /// dataset has — which is what a write path reading only some of
        /// them turns into a write to the wrong index.
        chunk_index: Option<ChunkIndexKind>,
        /// Whether this is a NULL dataspace (no elements at all — distinct
        /// from a scalar, which holds exactly one). Always `false` when
        /// `chunk_index` is `Some`: a NULL dataspace can never be chunked.
        is_null: bool,
    },
    /// A dataset opened by name in read mode.
    Reader {
        /// The link name of the dataset.
        name: String,
        shape: ReaderShape,
        /// Size of one element in bytes.
        element_size: usize,
    },
}

/// The extent a read-mode handle reports.
enum ReaderShape {
    /// The one its header stores.
    Stored(Vec<u64>),
    /// A virtual dataset's, resolved from its sources at every call as
    /// `H5Dget_space` resolves it; the stored one when that fails.
    Virtual(Vec<u64>),
}

// ---------------------------------------------------------------------------
// H5Dataset
// ---------------------------------------------------------------------------

/// A handle to an HDF5 dataset, supporting typed read and write operations.
///
/// The dataset holds a shared reference to the file's I/O backend, so it
/// remains valid even if the originating [`H5File`](crate::file::H5File) is
/// moved or dropped (they share ownership via `Rc`).
pub struct H5Dataset {
    file_inner: SharedInner,
    info: DatasetInfo,
    /// The path this handle was opened by, from the root, as `H5Iget_name`
    /// gives it.
    name: String,
    /// Keeps this dataset's *open* alive for as long as the handle is, so
    /// the reader or the writer can tell whether a later open of the same
    /// name joins this one or starts fresh — libhdf5's `H5FO_opened`
    /// shared-info count (H5Dint.c:1496-1500). `None` only for a read-mode
    /// name no dataset in the file answers to.
    ///
    /// Held, and read only by the drop: its whole job is to keep the `Weak`
    /// on it upgradable until this handle goes away.
    _open: Option<crate::io::reader::DatasetOpenToken>,
}

impl Drop for H5Dataset {
    /// The last handle on a dataset closes it, and its chunk cache with it
    /// (`H5D_close`, H5Dint.c:2045 at eeba6ab8). A drop cannot wait, so a
    /// close an operation on the file or the dataset holds up is the file's
    /// next flush's or close's.
    fn drop(&mut self) {
        let DatasetInfo::Writer { .. } = &self.info else {
            return;
        };
        if self
            ._open
            .take()
            .and_then(std::sync::Arc::into_inner)
            .is_none()
        {
            return;
        }
        let Some(inner) = crate::file::try_borrow_inner(&self.file_inner) else {
            return;
        };
        if let H5FileInner::Writer(writer) = &*inner {
            writer.close_ended_opens();
        }
    }
}

/// `names` as a reference written through dataset `index` resolves them:
/// from the dataset, as `H5Rcreate_object` and its siblings resolve a name
/// from their `loc_id` (H5R.c:133 at eeba6ab8). A dataset holds no links, so
/// an absolute name stays as it is, `.` is the dataset itself, and no other
/// relative name names anything.
pub(crate) fn names_at_dataset<'a>(
    writer: &crate::io::writer::Hdf5Writer,
    index: usize,
    names: impl IntoIterator<Item = &'a str>,
) -> crate::io::IoResult<Vec<String>> {
    let base = writer.ds(index).lock().name.clone();
    names
        .into_iter()
        .map(|name| crate::path::join(&base, name))
        .collect()
}

/// Why a write session refuses a write through `path`, a path it holds no
/// dataset for, when what the path reaches is an object the reopen kept by
/// its bytes.
pub(crate) fn kept_refusal(
    writer: &crate::io::writer::Hdf5Writer,
    path: &str,
) -> Option<Hdf5Error> {
    writer
        .resolve_path(path)
        .and_then(|path| writer.reject_preserved_object(&path))
        .err()
        .map(Into::into)
}

/// The byte order this build reads and writes natively.
pub(crate) const HOST_BYTE_ORDER: ByteOrder = if cfg!(target_endian = "big") {
    ByteOrder::BigEndian
} else {
    ByteOrder::LittleEndian
};

/// The byte order this build does not read or write natively.
pub(crate) const FOREIGN_BYTE_ORDER: ByteOrder = if matches!(HOST_BYTE_ORDER, ByteOrder::BigEndian)
{
    ByteOrder::LittleEndian
} else {
    ByteOrder::BigEndian
};

/// What a typed access has to do with an element image of a given datatype.
#[derive(Clone, PartialEq, Debug)]
enum ByteOrderAction {
    /// Stored order is the host's: the image is already the typed value.
    Keep,
    /// The whole element is one scalar in the foreign order: reverse it.
    SwapElements,
    /// The whole element is a float in a layout no Rust float has (VAX, a
    /// stored leading bit, other fields), whose value no reordering of its
    /// bytes gives: a read refuses it, a write converts to it.
    SoftFloat,
    /// A composite storing members in the foreign order: this, the same
    /// datatype with them in the host's, is the datatype of its host image,
    /// to and from which each element converts member by member.
    Members(DatatypeMessage),
    /// A composite storing something in an order it has no host image in.
    Refuse(ByteOrder),
}

/// Classify a datatype for a typed access of element width `width`.
///
/// The single owner of the rule; both directions ask it, so a type a read
/// converts is exactly a type a write converts.
fn byte_order_action(datatype: &DatatypeMessage, width: usize) -> ByteOrderAction {
    if matches!(datatype, DatatypeMessage::FloatingPoint { .. }) && datatype.ieee_format().is_none()
    {
        return ByteOrderAction::SoftFloat;
    }
    match datatype.scalar_byte_order() {
        Some(order) if order == FOREIGN_BYTE_ORDER && width > 1 => ByteOrderAction::SwapElements,
        Some(_) => ByteOrderAction::Keep,
        None if ![FOREIGN_BYTE_ORDER, ByteOrder::Vax]
            .into_iter()
            .any(|order| datatype.contains_byte_order(order)) =>
        {
            ByteOrderAction::Keep
        }
        None => {
            let mut host = datatype.clone();
            match put_in_host_order(&mut host) {
                Ok(()) => ByteOrderAction::Members(host),
                Err(order) => ByteOrderAction::Refuse(order),
            }
        }
    }
}

/// Put each scalar `datatype` holds in the host byte order, an enum's values
/// with its base; `Err` names the order of one that has no host image: a VAX
/// float, or a scalar in the foreign order inside a variable-length
/// sequence, whose element is a heap reference rather than its values.
fn put_in_host_order(datatype: &mut DatatypeMessage) -> std::result::Result<(), ByteOrder> {
    use DatatypeMessage as D;
    match datatype {
        D::FixedPoint { byte_order, .. }
        | D::FloatingPoint { byte_order, .. }
        | D::BitField { byte_order, .. } => {
            if *byte_order == ByteOrder::Vax {
                return Err(ByteOrder::Vax);
            }
            *byte_order = HOST_BYTE_ORDER;
        }
        D::Enum { base, members } => {
            if base.scalar_byte_order() == Some(FOREIGN_BYTE_ORDER) {
                members.iter_mut().for_each(|m| m.value.reverse());
            }
            put_in_host_order(base)?;
        }
        D::Array { base, .. } => put_in_host_order(base)?,
        D::Compound { members, .. } => {
            for m in members {
                put_in_host_order(&mut m.datatype)?;
            }
        }
        D::VarLenSequence { base } => {
            if let Some(order) = [FOREIGN_BYTE_ORDER, ByteOrder::Vax]
                .into_iter()
                .find(|&order| base.contains_byte_order(order))
            {
                return Err(order);
            }
        }
        D::Opaque { .. } | D::FixedString { .. } | D::VarLenString { .. } | D::Reference { .. } => {
        }
    }
    Ok(())
}

/// Why the stored image of an element is not already the host image of a
/// value of width `width` — `None` when it is, and a copying read would only
/// be memcpy-ing bytes it does not touch.
///
/// The two ways a stored element can need work before it is a value are the
/// two conversions a copying read performs: a byte-order swap or member
/// conversion ([`read_host_image`]) and the n-bit/scale-offset unpacking
/// (`Hdf5Reader::apply_post_filter_conversion`). Asking one question of both
/// is what lets a zero-copy view refuse exactly the datatypes a copying read
/// would have had to rewrite.
#[cfg(feature = "mmap")]
pub(crate) fn stored_image_mismatch(
    datatype: &DatatypeMessage,
    width: usize,
) -> Option<&'static str> {
    match byte_order_action(datatype, width) {
        ByteOrderAction::SwapElements => return Some("they are stored in the foreign byte order"),
        ByteOrderAction::SoftFloat => return Some("they are floats in a layout no Rust float has"),
        ByteOrderAction::Members(_) | ByteOrderAction::Refuse(_) => {
            return Some("it is a composite storing members in another byte order")
        }
        ByteOrderAction::Keep => {}
    }
    if crate::format::nbit_scaleoffset::datatype_needs_bit_conversion(datatype) {
        return Some("the significant bits do not fill the stored element");
    }
    None
}

/// Read with `read`, which fills a buffer with the stored image of a typed
/// read's elements, their host image into `out`: the image a `T` holding
/// each stored value has, which a typed read reinterprets.
///
/// Every path that reinterprets the stored image as `T` — `read_raw`,
/// `read_slice`, `read_hyperslab`, `read_points`, `read_raw_into`,
/// `read_slice_into` and their SWMR counterparts — reads through here.
///
/// A composite storing members in the foreign order converts to its
/// host-order twin as `H5Dread` converts it with that twin as the memory
/// type, over the bytes `out` holds when the caller gave it and over zeros
/// when it is this read's own (H5Tconv_compound.c:924-928, H5Dscatgath.c:
/// 551-553 at eeba6ab8).
///
/// A refused datatype is one no reinterpretation can decode;
/// [`H5Dataset::read_raw_bytes`] hands over the image for the caller to
/// decode member by member.
///
/// `width` is the element size, already checked equal to `size_of::<T>()`.
pub(crate) fn read_host_image(
    out: &mut [MaybeUninit<u8>],
    datatype: &DatatypeMessage,
    width: usize,
    dst: ReadDst,
    read: impl FnOnce(&mut [MaybeUninit<u8>], ReadDst) -> Result<()>,
) -> Result<()> {
    match byte_order_action(datatype, width) {
        ByteOrderAction::Keep => read(out, dst),
        ByteOrderAction::SwapElements => {
            read(out, dst.defined())?;
            // SAFETY: the read defined every byte of `out`.
            for elem in unsafe { Byte::written_mut(out) }.chunks_exact_mut(width) {
                elem.reverse();
            }
            Ok(())
        }
        ByteOrderAction::Members(host) => {
            let stored =
                read_image_into_new::<u8, _, _>(out.len(), |buf| read(buf, ReadDst::Fresh))?;
            let Some(conversion) = Conversion::between(datatype, &host)? else {
                Byte::copy_in(out, &stored);
                return Ok(());
            };
            Ok(conversion.apply(&stored, dst.background(out))?)
        }
        ByteOrderAction::SoftFloat => Err(Hdf5Error::TypeMismatch(format!(
            "dataset datatype {datatype} stores floats in a layout no Rust float has, which a \
             typed read cannot reinterpret; read_numeric_as() converts them"
        ))),
        ByteOrderAction::Refuse(order) => Err(Hdf5Error::TypeMismatch(format!(
            "dataset datatype {datatype} stores {order:?} values, which a typed read cannot \
             reinterpret element by element; read_raw_bytes() returns the image to decode \
             member by member"
        ))),
    }
}

/// The stored byte image of each variable-length sequence in a batch.
///
/// The vlen writers take `&[&[T]]` and store one global-heap object per
/// sequence, so each sequence needs the same host-image-to-stored-image step
/// [`to_stored_byte_order`] performs for a fixed-shape write — a `T` is
/// written from its host bytes, and `T::hdf5_type()` declares little-endian.
/// Borrows on a little-endian host, which is every machine that does not have
/// to swap.
pub(crate) fn vlen_sequence_images<'a, T: H5Type>(
    items: &'a [&'a [T]],
) -> Result<Vec<std::borrow::Cow<'a, [u8]>>> {
    let base = T::hdf5_type();
    let width = element_width::<T>()?;
    items
        .iter()
        .map(|item| {
            through(crate::types::described_image(item)?, |host| {
                to_stored_byte_order(host, &base, width)
            })
        })
        .collect()
}

/// `step` of a host image, which keeps its own bytes where `step` returns
/// them unchanged.
fn through<'a>(
    host: Cow<'a, [u8]>,
    step: impl for<'b> FnOnce(&'b [u8]) -> Result<Cow<'b, [u8]>>,
) -> Result<Cow<'a, [u8]>> {
    match host {
        Cow::Borrowed(host) => step(host),
        Cow::Owned(host) => {
            let changed = match step(&host)? {
                Cow::Owned(changed) => Some(changed),
                Cow::Borrowed(_) => None,
            };
            Ok(Cow::Owned(changed.unwrap_or(host)))
        }
    }
}

/// What a [`DatasetBuilder`]'s fill value was given as.
enum FillSource<T> {
    /// A `T`, converted into the dataset's datatype at create.
    Value(T),
    /// One element of the dataset's datatype, in host byte order.
    Stored(Vec<u8>),
}

/// The stored image of `values` in the dataset datatype `stored`, as
/// `H5Dwrite` makes it from a buffer of `T`'s own datatype: the described
/// bytes of `values`, zero where `T` is padding, when the two are one
/// datatype, each element converted on the path `H5T_path_find` takes between
/// them otherwise, with its rounding, clamping and refusals (H5Dio.c:1078-1096
/// at eeba6ab8).
///
/// The one place every typed write — `write_raw`, `write_slice`, `append`,
/// the builder's [`fill_value`](DatasetBuilder::fill_value) and
/// [`SwmrFileWriter::set_dataset_fill_value`](crate::swmr::SwmrFileWriter::set_dataset_fill_value)
/// — turns a `&[T]` into stored bytes, through [`converted_image`].
///
/// `background` gives the stored image the elements replace, which a
/// compound conversion keeps where the destination has a member `T` lacks:
/// `H5Dwrite` reads it from the file (H5Dscatgath.c:752-756), and a fill
/// value converts over zeros (H5Ofill.c:986-988). It is asked for only when
/// the conversion leaves some byte of an element unwritten.
pub(crate) fn stored_image<'a, T: H5Type>(
    values: &'a [T],
    stored: &DatatypeMessage,
    background: impl FnOnce() -> Result<Vec<u8>>,
) -> Result<Cow<'a, [u8]>> {
    let mem = T::hdf5_type();
    through(crate::types::described_image(values)?, |host| {
        converted_image(&mem, host, values.len(), stored, background)
    })
    .map_err(|e| match e {
        Hdf5Error::TypeMismatch(e) => {
            Hdf5Error::TypeMismatch(format!("{e}; write_raw_bytes() takes the stored image"))
        }
        e => e,
    })
}

/// The stored image of `count` elements of `mem`, `host`, written into
/// `stored`: [`stored_image`] for a memory type no Rust type names.
pub(crate) fn converted_image<'a>(
    mem: &DatatypeMessage,
    host: &'a [u8],
    count: usize,
    stored: &DatatypeMessage,
    background: impl FnOnce() -> Result<Vec<u8>>,
) -> Result<Cow<'a, [u8]>> {
    let conversion =
        Conversion::between(mem, stored).map_err(|e| Hdf5Error::TypeMismatch(e.to_string()))?;
    let Some(conversion) = conversion else {
        return Ok(Cow::Borrowed(host));
    };
    let len = count * stored.element_size() as usize;
    let mut image = if conversion.writes_whole() {
        vec![0; len]
    } else {
        background()?
    };
    if image.len() != len {
        return Err(Hdf5Error::InvalidState(format!(
            "the {} bytes a typed write replaces are not its {len}",
            image.len()
        )));
    }
    conversion.apply(host, &mut image)?;
    Ok(Cow::Owned(image))
}

/// Put a host-order image of the datatype's own elements into the order the
/// datatype declares: the stored image of the bytes a
/// [`fill_value_bytes`](DatasetBuilder::fill_value_bytes) gives, or of a
/// variable-length sequence of `T`.
///
/// A VAX float has no host image, so each element's is taken as the IEEE
/// float of its width, an `f32` or an `f64`, and converted to the words
/// libhdf5 1.14.6 stores for it (H5Tconv_float.c:580-594 at hdf5_1.14.6).
/// A composite storing members in the foreign order converts from its
/// host-order twin member by member over zeros, as `H5O_fill_convert`
/// converts a fill value (H5Ofill.c:986-988 at eeba6ab8).
///
/// `width` is the element size.
pub(crate) fn to_stored_byte_order<'a>(
    bytes: &'a [u8],
    datatype: &DatatypeMessage,
    width: usize,
) -> Result<std::borrow::Cow<'a, [u8]>> {
    match byte_order_action(datatype, width) {
        ByteOrderAction::Keep => Ok(std::borrow::Cow::Borrowed(bytes)),
        ByteOrderAction::SwapElements => {
            let mut owned = bytes.to_vec();
            for elem in owned.chunks_exact_mut(width) {
                elem.reverse();
            }
            Ok(std::borrow::Cow::Owned(owned))
        }
        ByteOrderAction::SoftFloat => {
            use crate::format::float_conv::{self, FloatFields};
            let unconvertible = || {
                Hdf5Error::TypeMismatch(format!(
                    "dataset datatype {datatype} stores {width}-byte floats in a layout no f32 \
                     or f64 converts to; write_raw_bytes() takes the stored image"
                ))
            };
            let source = match width {
                4 => FloatFields::BINARY32,
                8 => FloatFields::BINARY64,
                _ => return Err(unconvertible()),
            };
            let (Some(target), Some(order)) =
                (FloatFields::of(datatype), datatype.scalar_byte_order())
            else {
                return Err(unconvertible());
            };
            let mut owned = vec![0; bytes.len()];
            for (e, host) in owned.chunks_exact_mut(width).zip(bytes.chunks_exact(width)) {
                let mut image = [0; 8];
                image[..width].copy_from_slice(host);
                let bits = if width == 4 {
                    u64::from(u32::from_ne_bytes([image[0], image[1], image[2], image[3]]))
                } else {
                    u64::from_ne_bytes(image)
                };
                let stored =
                    float_conv::convert(bits, &source, &target).ok_or_else(unconvertible)?;
                float_conv::store(stored, order, e);
            }
            Ok(std::borrow::Cow::Owned(owned))
        }
        ByteOrderAction::Members(host) => {
            let mut stored = vec![0; bytes.len()];
            match Conversion::between(&host, datatype)? {
                Some(conversion) => conversion.apply(bytes, &mut stored)?,
                None => stored.copy_from_slice(bytes),
            }
            Ok(std::borrow::Cow::Owned(stored))
        }
        ByteOrderAction::Refuse(order) => Err(Hdf5Error::TypeMismatch(format!(
            "dataset datatype {datatype} stores {order:?} values, which a typed write cannot \
             lay out element by element; write_raw_bytes() takes the image the caller \
             encodes member by member"
        ))),
    }
}

/// Strip a fixed-string element's padding, leaving the bytes that carry the
/// value.
///
/// The rule itself lives with the datatype message
/// ([`fixed_string_content`](crate::format::messages::datatype::fixed_string_content)); this adds the element index a reserved padding
/// rule needs to be reported against.
fn trim_fixed_string(elem: &[u8], padding: u8, index: usize) -> Result<&[u8]> {
    crate::format::messages::datatype::fixed_string_content(elem, padding).ok_or_else(|| {
        Hdf5Error::InvalidState(format!(
            "string {index} uses padding rule {padding}, which the format reserves"
        ))
    })
}

/// The single owner of string decoding for both string datatypes, for
/// datasets and attributes alike (`what`): `vlen` gives a variable-length
/// string's element bytes and `fixed` a fixed-length one's image, while the
/// padding and character-set rules that turn them into a `String` are the
/// same.
pub(crate) fn decode_strings(
    datatype: &DatatypeMessage,
    lossy: bool,
    what: &str,
    vlen: impl FnOnce() -> Result<Vec<Vec<u8>>>,
    fixed: impl FnOnce() -> Result<Vec<u8>>,
) -> Result<Vec<String>> {
    match *datatype {
        DatatypeMessage::VarLenString { charset, .. } => vlen()?
            .iter()
            .enumerate()
            .map(|(i, bytes)| decode_string(bytes, charset, lossy, i))
            .collect(),
        DatatypeMessage::FixedString {
            size,
            padding,
            charset,
        } => {
            let width = size as usize;
            if width == 0 {
                // A corrupt file can declare it; `chunks_exact(0)` panics.
                return Err(Hdf5Error::InvalidState(
                    "fixed-string datatype has zero width".into(),
                ));
            }
            // A dataset's image is `product(dims) * width` bytes, and an
            // attribute's value as many, so `chunks_exact` leaves no remainder.
            fixed()?
                .chunks_exact(width)
                .enumerate()
                .map(|(i, elem)| {
                    decode_string(trim_fixed_string(elem, padding, i)?, charset, lossy, i)
                })
                .collect()
        }
        ref other => Err(Hdf5Error::InvalidState(format!(
            "read_strings is only for string {what}, this one is {other:?}"
        ))),
    }
}

/// Decode one string element's bytes under the datatype's character set.
///
/// `lossy` replaces what it cannot decode with U+FFFD instead of failing;
/// `index` names the element in the error otherwise.
fn decode_string(bytes: &[u8], charset: u8, lossy: bool, index: usize) -> Result<String> {
    if lossy {
        return Ok(String::from_utf8_lossy(bytes).into_owned());
    }
    match charset {
        // ASCII. Bytes are 7-bit, which makes them UTF-8 as well.
        0 => match bytes.iter().position(|&b| b >= 0x80) {
            None => Ok(String::from_utf8_lossy(bytes).into_owned()),
            Some(at) => Err(Hdf5Error::InvalidState(format!(
                "string {index} declares the ASCII character set but byte {at} is {:#04x}",
                bytes[at]
            ))),
        },
        1 => String::from_utf8(bytes.to_vec()).map_err(|e| {
            Hdf5Error::InvalidState(format!(
                "string {index} declares UTF-8 but is not valid UTF-8: {e}"
            ))
        }),
        other => Err(Hdf5Error::InvalidState(format!(
            "string {index} uses character set {other}, which the format reserves"
        ))),
    }
}

/// A dataset's storage layout class — `H5Pget_layout`'s
/// four values.
///
/// Distinct from [`ChunkIndex`], which names the structure a `Chunked`
/// layout's index uses; this only says which of the four storage classes
/// the dataset was created with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageLayout {
    /// Raw data stored inline in the object header.
    Compact,
    /// Raw data in a single contiguous block — or, when the dataset also
    /// carries an external file list, in one or more blocks of an outside
    /// file instead ([`H5Dataset::external_files`]); the layout itself
    /// still reports `Contiguous` either way.
    Contiguous,
    /// Raw data split into fixed-size chunks, each independently
    /// allocated. [`H5Dataset::chunk_dims`] gives the chunk shape,
    /// [`H5Dataset::chunk_index`] the index structure.
    Chunked,
    /// No raw data of its own: every element comes from another dataset,
    /// possibly in another file ([`H5Dataset::virtual_mappings`]).
    Virtual,
}

/// The chunk index structure a chunked dataset uses on disk — which of
/// libhdf5's chunk-lookup structures the layout message names.
///
/// `BtreeV1` belongs to the version-3 chunked layout message (the only
/// index a file whose superblock predates version 2 can carry); the other
/// five are what a version-4 message's index-type byte selects, per
/// `H5D__layout_set_latest_indexing` (H5Dlayout.c).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkIndex {
    /// Version-1 B-tree — the classic chunk index, and the only one a
    /// version-3 chunked layout message can carry.
    BtreeV1,
    /// Version-2 B-tree — two or more unlimited dimensions.
    BtreeV2,
    /// A single index entry for a dataset whose one chunk covers the whole
    /// dataspace (`dims == max_dims == chunk_dims`).
    SingleChunk,
    /// No index structure at all: chunk addresses are computed
    /// arithmetically over a contiguous run (no filter, early allocation).
    Implicit,
    /// Fixed-size array — a fixed shape needing per-chunk bookkeeping.
    FixedArray,
    /// Extensible array — exactly one unlimited dimension.
    ExtensibleArray,
}

/// A dataset's fill-value state — `H5Pfill_value_defined`'s
/// tri-state (`H5D_fill_value_t`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FillValue {
    /// No fill value has ever been set: unwritten elements read back
    /// zero-filled, and no fill-value message named an explicit value.
    Default,
    /// The fill value was explicitly disabled: unallocated storage is never
    /// fill-initialized.
    Undefined,
    /// An explicit fill value, one element wide.
    UserDefined(Vec<u8>),
}

/// When a dataset's fill value is written into allocated storage —
/// `H5Pset_fill_time`/`H5Pget_fill_time`'s `H5D_fill_time_t`.
///
/// Distinct from [`FillValue`], which says *what* the fill value is; this
/// says *when* it is written. The two agree everywhere except a dataset with
/// no fill value of its own: there, `Alloc` writes the default fill (zeros)
/// at allocation and `IfSet` writes nothing into space that already reads as
/// zeros — indistinguishable on disk in the value itself, only in this byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillTime {
    /// Fill at allocation regardless of whether a fill value was ever set.
    Alloc,
    /// Never write the fill value into allocated storage.
    Never,
    /// Fill at allocation only when a fill value was set — the default
    /// every dataset gets unless [`fill_time`](DatasetBuilder::fill_time)
    /// says otherwise.
    IfSet,
}

impl FillTime {
    /// The on-disk `H5D_fill_time_t` byte this variant is — what the writer
    /// stores and the fill-value message's write-time field carries.
    fn wire_byte(self) -> u8 {
        match self {
            Self::Alloc => 0,
            Self::Never => 1,
            Self::IfSet => 2,
        }
    }
}

/// When a dataset's raw-data storage is allocated —
/// `H5Pset_alloc_time`/`H5Pget_alloc_time`'s `H5D_alloc_time_t`, read back
/// from the same fill-value message [`FillTime`] is.
///
/// `H5P__set_layout` (H5Pdcpl.c) picks this from the dataset's storage
/// class (`H5D_ALLOC_TIME_DEFAULT` per layout — compact is `Early`,
/// chunked and virtual are `Incr`, contiguous is `Late`). The one override
/// this crate's builder offers is [`DatasetBuilder::early_allocation`],
/// which a chunked dataset reads back as `Early`.
/// [`H5Dataset::alloc_time`] reads back what the writer declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocTime {
    /// Space is allocated as soon as the dataset is created.
    Early,
    /// Space is allocated when data is first written.
    Late,
    /// Space is allocated incrementally, as chunks (or virtual source
    /// datasets) are written.
    Incr,
}

/// Which mapped data an unlimited virtual dataset's extent covers —
/// libhdf5's `H5D_vds_view_t`, set with `H5Pset_virtual_view` and read back
/// with `H5Pget_virtual_view` (H5Pdapl.c:1067, :1102).
///
/// A *dataset access* property: it is never stored in the file, so it says
/// how *this* open reads a virtual dataset, not what its writer intended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VirtualView {
    /// `H5D_VDS_LAST_AVAILABLE` — the extent reaches the end of the last
    /// mapped block that has a source, so a gap before it reads as the fill
    /// value. libhdf5's default (`H5D_ACS_VDS_VIEW_DEF`, H5Pdapl.c:62).
    #[default]
    LastAvailable,
    /// `H5D_VDS_FIRST_MISSING` — the extent stops where the first missing
    /// mapped block begins, so no unmapped block is inside it.
    ///
    /// Under this view libhdf5 ignores
    /// [`virtual_printf_gap`](DatasetAccess::virtual_printf_gap) entirely:
    /// `H5D__virtual_init` reads the gap property only for
    /// [`LastAvailable`](Self::LastAvailable) and forces it to 0 otherwise
    /// (H5Dvirtual.c:2182-2188).
    FirstMissing,
}

/// The dataset *access* properties this crate models — libhdf5's
/// `H5P_DATASET_ACCESS` property list, as much of it as affects reading.
///
/// [`virtual_view`](Self::virtual_view) and
/// [`virtual_printf_gap`](Self::virtual_printf_gap) govern how a virtual
/// dataset's extent is resolved (`H5D__virtual_set_extent_unlim`,
/// H5Dvirtual.c:1386);
/// [`virtual_prefix`](Self::virtual_prefix) and
/// [`efile_prefix`](Self::efile_prefix) say where the *other files* a
/// dataset's data lives in are looked for. None of them is stored in the
/// file: opening a dataset without naming them reads it exactly as
/// libhdf5's default dapl does.
///
/// Pass one to [`H5File::dataset_with`](crate::H5File::dataset_with).
///
/// ```no_run
/// use rust_hdf5::{DatasetAccess, H5File, VirtualView};
///
/// let file = H5File::open("vds.h5").unwrap();
/// let access = DatasetAccess::new()
///     .virtual_view(VirtualView::LastAvailable)
///     .virtual_printf_gap(2);
/// let ds = file.dataset_with("vds", access).unwrap();
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DatasetAccess {
    view: VirtualView,
    printf_gap: u64,
    virtual_prefix: Option<String>,
    efile_prefix: Option<String>,
}

impl DatasetAccess {
    /// A property list holding libhdf5's defaults —
    /// [`VirtualView::LastAvailable`] and a printf gap of 0, the values
    /// `H5D_ACS_VDS_VIEW_DEF` and `H5D_ACS_VDS_PRINTF_GAP_DEF` register
    /// (H5Pdapl.c:62, :67).
    pub fn new() -> Self {
        Self::default()
    }

    /// `H5Pset_virtual_view` (H5Pdapl.c:1067). The two legal values are the
    /// two [`VirtualView`] variants, so the "not a valid bounds option"
    /// argument check that call makes has nothing to reject here.
    pub fn virtual_view(mut self, view: VirtualView) -> Self {
        self.view = view;
        self
    }

    /// `H5Pset_virtual_printf_gap` (H5Pdapl.c:1207): how many consecutive
    /// missing printf-named source datasets the extent resolution looks past
    /// before it stops. 0 — the default — stops at the first one missing.
    ///
    /// `u64::MAX` is libhdf5's `HSIZE_UNDEF`, which that call rejects as "not
    /// a valid printf gap size"; here the rejection surfaces from the open
    /// that uses the property, since a builder method has no way to report
    /// it.
    pub fn virtual_printf_gap(mut self, gap: u64) -> Self {
        self.printf_gap = gap;
        self
    }

    /// `H5Pget_virtual_view` (H5Pdapl.c:1102).
    pub fn view(&self) -> VirtualView {
        self.view
    }

    /// `H5Pset_virtual_prefix` (H5Pdapl.c:1478): a directory a virtual
    /// dataset's *source file names* are looked for under, before the
    /// virtual file's own directory and after `HDF5_VDS_PREFIX`.
    ///
    /// It is the third step of `H5F_prefix_open_file`'s search order
    /// (H5Fint.c:938-950), and it is reached only when `HDF5_VDS_PREFIX` is
    /// unset or empty: `H5D__build_file_prefix` reads the environment first
    /// and falls back to this property (H5Dint.c:1077-1082), so an
    /// environment prefix shadows this one outright rather than being tried
    /// alongside it.
    ///
    /// A leading `${ORIGIN}` stands for the directory holding the virtual
    /// dataset's own file (H5Dint.c:1105-1113), and `"."` or `""` means "no
    /// prefix" (:1096-1100), both exactly as for the environment variable.
    ///
    /// Like the other two, this is a *dataset access* property that is never
    /// stored in the file, and the first open of a virtual dataset fixes it
    /// for every open that overlaps it.
    pub fn virtual_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.virtual_prefix = Some(prefix.into());
        self
    }

    /// `H5Pset_efile_prefix` (H5Pdapl.c:1392): a directory the *raw data
    /// files* of a dataset stored through an external file list are looked
    /// for under.
    ///
    /// This one takes no search at all, unlike the other two prefixes:
    /// `H5D__efl_read` joins the prefix to the stored name with
    /// `H5_combine_path` and opens exactly that one path (H5Defl.c:315-317).
    /// With no prefix in force the stored name is used as written, so a
    /// relative one resolves against the *process's current directory* and
    /// not against the directory holding the HDF5 file — measured under
    /// libhdf5 1.14.6 and 2.0.0: a raw data file next to the HDF5 file is
    /// not found, while the same name under the current directory is.
    ///
    /// It shares [`virtual_prefix`](Self::virtual_prefix)'s expansion rules,
    /// because both are built by `H5D__build_file_prefix`: `HDF5_EXTFILE_PREFIX`
    /// shadows this property outright rather than merely preceding it
    /// (H5Dint.c:1084-1090), a leading `${ORIGIN}` stands for the directory
    /// holding the HDF5 file (:1105-1113), and `"."` or `""` means no prefix
    /// (:1098-1102).
    ///
    /// # A second open must name the same one
    ///
    /// Where a mismatched [`virtual_prefix`](Self::virtual_prefix) is
    /// silently ignored by the second open, a mismatched external file prefix
    /// is an *error*: `H5D_open` compares the expanded prefix against the one
    /// the already-open dataset resolved under and refuses the open when they
    /// differ (H5Dint.c:1533-1545). Expanded, so two opens that differ only
    /// in a property the environment shadows still agree. Closing every
    /// handle releases the answer, and the next open sets its own.
    pub fn efile_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.efile_prefix = Some(prefix.into());
        self
    }

    /// `H5Pget_virtual_printf_gap` (H5Pdapl.c:1243) — the value set, not the
    /// one the extent resolution ends up using; see
    /// [`VirtualView::FirstMissing`].
    pub fn printf_gap(&self) -> u64 {
        self.printf_gap
    }

    /// `H5Pget_virtual_prefix` (H5Pdapl.c:1510) — the property as set, before
    /// `HDF5_VDS_PREFIX` gets to shadow it and before `${ORIGIN}` is
    /// expanded. `None` is `H5D_ACS_VDS_PREFIX_DEF`, a null prefix
    /// (H5Pdapl.c:72).
    pub fn virtual_prefix_value(&self) -> Option<&str> {
        self.virtual_prefix.as_deref()
    }

    /// `H5Pget_efile_prefix` (H5Pdapl.c:1422) — the property as set, before
    /// `HDF5_EXTFILE_PREFIX` gets to shadow it and before `${ORIGIN}` is
    /// expanded. `None` is `H5D_ACS_EFILE_PREFIX_DEF`, a null prefix
    /// (H5Pdapl.c:90).
    pub fn efile_prefix_value(&self) -> Option<&str> {
        self.efile_prefix.as_deref()
    }

    /// The properties a virtual dataset opens its sources with: its own
    /// view and printf gap, which `source_dapl` copies (H5Dvirtual.c:2225),
    /// but neither file prefix, which reach a dataset only from the context
    /// of the `H5Dopen` that opened it (H5Dint.c:1080, :1088).
    pub(crate) fn for_source(&self) -> Self {
        Self {
            view: self.view,
            printf_gap: self.printf_gap,
            virtual_prefix: None,
            efile_prefix: None,
        }
    }

    /// The printf gap `H5D__virtual_set_extent_unlim` actually scans with:
    /// the property under [`VirtualView::LastAvailable`], and 0 under
    /// [`VirtualView::FirstMissing`], because `H5D__virtual_init` only reads
    /// the property in the first case (H5Dvirtual.c:2182-2188).
    ///
    /// The single owner of that rule — the resolution never reads
    /// [`printf_gap`](Self::printf_gap) directly.
    pub(crate) fn effective_printf_gap(&self) -> u64 {
        match self.view {
            VirtualView::LastAvailable => self.printf_gap,
            VirtualView::FirstMissing => 0,
        }
    }

    /// Reject what `H5Pset_virtual_printf_gap` rejects, at the open that uses
    /// the property.
    pub(crate) fn validate(&self) -> Result<()> {
        if self.printf_gap == u64::MAX {
            return Err(Hdf5Error::InvalidState(
                "virtual_printf_gap(u64::MAX) is libhdf5's HSIZE_UNDEF, which \
                 H5Pset_virtual_printf_gap refuses as \"not a valid printf gap size\""
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Elements a `what` of `dims` holds, refusing a count past `usize` rather
/// than wrapping it into a small one.
pub(crate) fn element_count<D>(dims: &[D], what: &str) -> Result<usize>
where
    D: Copy + TryInto<u64> + std::fmt::Debug,
{
    crate::format::messages::dataspace::element_count(dims)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            Hdf5Error::InvalidState(format!("a {what} of {dims:?} has more elements than usize"))
        })
}

impl H5Dataset {
    /// Create a reader-mode dataset handle (called internally by `H5File::dataset`).
    pub(crate) fn new_reader(
        file_inner: SharedInner,
        name: String,
        info: &DatasetReadInfo,
        open: Option<crate::io::reader::DatasetOpenToken>,
        opened_by: String,
    ) -> Self {
        let stored = info.dataspace.dims.clone();
        let shape = if info.virtual_mappings.is_some() {
            ReaderShape::Virtual(stored)
        } else {
            ReaderShape::Stored(stored)
        };
        Self {
            file_inner,
            info: DatasetInfo::Reader {
                name,
                shape,
                element_size: info.datatype.element_size() as usize,
            },
            name: opened_by,
            _open: open,
        }
    }

    /// Create a writer-mode dataset handle for an already-created dataset
    /// (called internally by [`H5File::dataset_writer`](crate::file::H5File::dataset_writer)).
    ///
    /// Reconstructs the same handle `new_dataset().create()` returns, so the
    /// reopened dataset supports attribute writes and chunk appends.
    pub(crate) fn new_writer(
        file_inner: SharedInner,
        index: usize,
        parts: crate::io::writer::DatasetHandleParts,
        opened_by: String,
    ) -> Self {
        Self {
            file_inner,
            info: DatasetInfo::Writer {
                index,
                element_size: parts.element_size,
                chunk_index: parts.chunk_index,
                is_null: parts.is_null,
            },
            name: opened_by,
            _open: Some(parts.open),
        }
    }

    /// The path this dataset was opened or created by, from the root, as
    /// `H5Iget_name` gives it: one reached through a soft link or another
    /// hard link is named by that path, not by where it leads, and one
    /// reached through an external link by its path in the file it is in.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The file this dataset is in, as `H5Iget_file_id` gives it: for one
    /// reached through an external link, the file that link leads to.
    ///
    /// The handle shares that file with every other handle on it. Dropping
    /// it leaves the file open, but [`H5File::close`](crate::H5File::close)
    /// on it closes the file for all of them, where `H5Fclose` of the id
    /// `H5Iget_file_id` gives leaves the file open while other ids are.
    pub fn file(&self) -> crate::H5File {
        crate::H5File {
            inner: clone_inner(&self.file_inner),
        }
    }

    /// The refusal of a write through a handle opened to read. In a write
    /// session such a handle names an object the reopen kept by its bytes,
    /// and the refusal says why it was kept.
    fn refuse_write(&self, what: impl Into<String>) -> Hdf5Error {
        let inner = match borrow_inner(&self.file_inner) {
            Ok(inner) => inner,
            Err(e) => return e,
        };
        if let (DatasetInfo::Reader { name, .. }, H5FileInner::Writer(writer)) =
            (&self.info, &*inner)
        {
            if let Some(e) = kept_refusal(writer, name) {
                return e;
            }
        }
        Hdf5Error::InvalidState(what.into())
    }

    /// `read` runs under the file borrow and, in write mode, the dataset's
    /// op lock: it must not call back into a handle of the same file.
    fn read_with<R>(&self, mut read: impl FnMut(&Hdf5Reader, &str) -> Result<R>) -> Result<R> {
        let inner = borrow_inner(&self.file_inner)?;
        match (&*inner, &self.info) {
            (H5FileInner::Reader(reader), DatasetInfo::Reader { name, .. }) => read(reader, name),
            (H5FileInner::Writer(writer), DatasetInfo::Writer { index, .. }) => {
                writer.read_live(*index, read)
            }
            (H5FileInner::Writer(writer), DatasetInfo::Reader { name, .. }) => {
                writer.read_kept(name, read)
            }
            _ => Err(Hdf5Error::InvalidState("file is closed".into())),
        }
    }

    fn read_info<R>(&self, mut f: impl FnMut(&DatasetReadInfo) -> R) -> Result<R> {
        self.read_with(|reader, name| Ok(f(reader.dataset_info(name)?)))
    }

    /// Return the dataset dimensions. In write mode they are the live
    /// extent, which a file whose writer has failed refuses to give.
    pub fn shape(&self) -> Result<Vec<u64>> {
        match &self.info {
            DatasetInfo::Writer { index, .. } => match &*borrow_inner(&self.file_inner)? {
                H5FileInner::Writer(writer) => Ok(writer.dataset_space_dims(*index)),
                _ => Err(Hdf5Error::InvalidState("file is closed".into())),
            },
            DatasetInfo::Reader {
                shape: ReaderShape::Stored(shape),
                ..
            } => Ok(shape.clone()),
            DatasetInfo::Reader {
                shape: ReaderShape::Virtual(stored),
                ..
            } => Ok(self
                .read_with(|reader, name| Ok(reader.dataset_shape(name)?))
                .unwrap_or_else(|_| stored.clone())),
        }
    }

    /// Return the number of dimensions (rank) of the dataset.
    pub fn ndims(&self) -> Result<usize> {
        Ok(self.shape()?.len())
    }

    /// Return the total number of elements in the dataset.
    ///
    /// 0 for a NULL dataspace ([`is_null`](Self::is_null)) — unlike a scalar,
    /// whose `shape()` is the same empty `Vec` but which holds exactly one
    /// element, so `shape().iter().product()` cannot be used here.
    /// `u64::MAX` for an extent whose count does not fit `u64`.
    pub fn total_elements(&self) -> Result<u64> {
        if self.is_null() {
            return Ok(0);
        }
        Ok(crate::format::messages::dataspace::element_count(&self.shape()?).unwrap_or(u64::MAX))
    }

    /// Return the size of one element in bytes.
    pub fn element_size(&self) -> usize {
        match &self.info {
            DatasetInfo::Writer { element_size, .. } => *element_size,
            DatasetInfo::Reader { element_size, .. } => *element_size,
        }
    }

    /// Return whether this dataset has the NULL dataspace: no elements at
    /// all, distinct from a scalar dataset (rank 0, exactly one element) —
    /// both report the same empty [`shape`](Self::shape). See
    /// [`DatasetBuilder::null`].
    pub fn is_null(&self) -> bool {
        match &self.info {
            DatasetInfo::Writer { is_null, .. } => *is_null,
            DatasetInfo::Reader { .. } => self
                .read_info(|info| info.dataspace.is_null())
                .unwrap_or(false),
        }
    }

    /// Return the element datatype as parsed from the file.
    ///
    /// Unlike [`element_size`](Self::element_size), which reports only the
    /// byte width, this exposes the full datatype: its class (integer vs
    /// floating-point vs string vs compound …), signedness, byte order and
    /// bit precision. Callers that must reconstruct the exact stored type —
    /// for example to map it to a NumPy / Arrow dtype — should use this
    /// instead of inferring a type from the byte width, which cannot
    /// distinguish `u8` from `i8` (both 1 byte) or `i32` from `f32` (both 4
    /// bytes).
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset can no longer be found.
    ///
    /// ```no_run
    /// # use rust_hdf5::{H5File, DatatypeMessage};
    /// let file = H5File::open("data.h5").unwrap();
    /// let ds = file.dataset("image").unwrap();
    /// match ds.datatype().unwrap() {
    ///     DatatypeMessage::FixedPoint { size, signed, .. } => {
    ///         println!("integer: {} bytes, signed={}", size, signed);
    ///     }
    ///     DatatypeMessage::FloatingPoint { size, .. } => {
    ///         println!("float: {} bytes", size);
    ///     }
    ///     other => println!("other type: {other}"),
    /// }
    /// ```
    pub fn datatype(&self) -> Result<DatatypeMessage> {
        self.read_info(|info| info.datatype.located().into_owned())
    }

    /// Return the chunk dimensions, if this is a chunked dataset.
    pub fn chunk_dims(&self) -> Option<Vec<u64>> {
        use crate::format::messages::data_layout::DataLayoutMessage;
        self.read_info(|info| match &info.layout {
            DataLayoutMessage::ChunkedV4 { chunk_dims, .. }
            | DataLayoutMessage::ChunkedV3 { chunk_dims, .. } => Some(
                // Strip trailing element-size dimension
                chunk_dims[..chunk_dims.len() - 1].to_vec(),
            ),
            _ => None,
        })
        .ok()
        .flatten()
    }

    /// Return whether this is a chunked dataset.
    pub fn is_chunked(&self) -> bool {
        match &self.info {
            DatasetInfo::Writer { chunk_index, .. } => chunk_index.is_some(),
            DatasetInfo::Reader { .. } => {
                use crate::format::messages::data_layout::DataLayoutMessage;
                self.read_info(|info| {
                    matches!(
                        info.layout,
                        DataLayoutMessage::ChunkedV4 { .. } | DataLayoutMessage::ChunkedV3 { .. }
                    )
                })
                .unwrap_or(false)
            }
        }
    }

    /// Return the dataset's storage layout class.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset can no longer be found.
    pub fn storage_layout(&self) -> Result<StorageLayout> {
        use crate::format::messages::data_layout::DataLayoutMessage;
        self.read_info(|info| match &info.layout {
            DataLayoutMessage::Compact { .. } => StorageLayout::Compact,
            DataLayoutMessage::Contiguous { .. } => StorageLayout::Contiguous,
            DataLayoutMessage::ChunkedV3 { .. } | DataLayoutMessage::ChunkedV4 { .. } => {
                StorageLayout::Chunked
            }
            DataLayoutMessage::Virtual { .. } => StorageLayout::Virtual,
        })
    }

    /// Return the chunk index structure this dataset's layout uses, or
    /// `None` for a dataset that is not chunked.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset can no longer be found.
    pub fn chunk_index(&self) -> Result<Option<ChunkIndex>> {
        use crate::format::messages::data_layout::{ChunkIndexType, DataLayoutMessage};
        self.read_info(|info| match &info.layout {
            DataLayoutMessage::ChunkedV3 { .. } => Some(ChunkIndex::BtreeV1),
            DataLayoutMessage::ChunkedV4 { index_type, .. } => Some(match index_type {
                ChunkIndexType::SingleChunk => ChunkIndex::SingleChunk,
                ChunkIndexType::Implicit => ChunkIndex::Implicit,
                ChunkIndexType::FixedArray => ChunkIndex::FixedArray,
                ChunkIndexType::ExtensibleArray => ChunkIndex::ExtensibleArray,
                ChunkIndexType::BTreeV2 => ChunkIndex::BtreeV2,
            }),
            _ => None,
        })
    }

    /// Return this dataset's filter pipeline, in
    /// application order. Empty when the dataset has no filter pipeline
    /// message at all — an unfiltered dataset, not an error.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset can no longer be found.
    pub fn filters(&self) -> Result<Vec<Filter>> {
        self.read_info(|info| {
            info.filter_pipeline
                .as_ref()
                .map(|fp| fp.filters.clone())
                .unwrap_or_default()
        })
    }

    /// Return this dataset's fill-value state.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset can no longer be found, or if its
    /// fill-value message gives the value a negative size.
    pub fn fill_value(&self) -> Result<FillValue> {
        self.read_info(|info| match &info.fill {
            FillState::Undefined => Ok(FillValue::Undefined),
            FillState::Default => Ok(FillValue::Default),
            FillState::User(value) => Ok(FillValue::UserDefined(value.clone())),
            FillState::Invalid(size) => Err(negative_size(*size).into()),
        })?
    }

    /// Return when this dataset's fill value is written into allocated
    /// storage — `H5Pget_fill_time`.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset can no longer be found.
    pub fn fill_time(&self) -> Result<FillTime> {
        self.read_info(|info| match info.fill_write_time {
            0 => FillTime::Alloc,
            1 => FillTime::Never,
            _ => FillTime::IfSet,
        })
    }

    /// Return when this dataset's raw-data storage is allocated —
    /// `H5Pget_alloc_time`.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset can no longer be found.
    pub fn alloc_time(&self) -> Result<AllocTime> {
        self.read_info(|info| match info.alloc_time {
            1 => AllocTime::Early,
            3 => AllocTime::Incr,
            _ => AllocTime::Late,
        })
    }

    /// Return this dataset's external raw-data file segments, in the order
    /// the dataset's logical byte range concatenates them. Empty for a
    /// dataset whose data lives in this file.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset can no longer be found, or if a
    /// file's name is not UTF-8: the file stores it as bytes, which reads and
    /// writes open it by, and a `String` cannot hold them.
    pub fn external_files(&self) -> Result<Vec<ExternalFileSegment>> {
        Ok(self.read_info(|info| {
            info.external_files
                .iter()
                .map(ExternalFileSegment::try_from)
                .collect::<crate::io::IoResult<Vec<_>>>()
        })??)
    }

    /// Return this dataset's maximum dimension sizes:
    /// `None` in a dimension marks that axis unlimited. A dataset with no
    /// maximum-dimensions message reports its current shape (max == current
    /// — the upstream convention for a fixed-extent dataset).
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset can no longer be found.
    pub fn max_shape(&self) -> Result<Vec<Option<u64>>> {
        self.read_info(|info| match &info.dataspace.max_dims {
            Some(max_dims) => max_dims
                .iter()
                .map(|&d| (d != u64::MAX).then_some(d))
                .collect(),
            None => info.dataspace.dims.iter().map(|&d| Some(d)).collect(),
        })
    }

    /// Return this dataset's virtual-dataset source/virtual mappings (read
    /// mode only), in on-disk order. Empty for any dataset whose layout is
    /// not virtual, and for a virtual dataset that has no mappings yet.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset can no longer be found.
    pub fn virtual_mappings(&self) -> Result<Vec<VirtualMapping>> {
        self.read_info(|info| {
            info.virtual_mappings
                .as_ref()
                .map(|vml| vml.mappings.clone())
                .unwrap_or_default()
        })
    }

    /// Return the names of all attributes on this dataset.
    pub fn attr_names(&self) -> Result<Vec<String>> {
        self.read_with(|reader, name| Ok(reader.dataset_attr_names(name)?))
    }

    /// Why the attribute `attr_name` on this dataset cannot be read, or `None`
    /// when it can be.
    ///
    /// An attribute whose message this crate cannot decode is still listed by
    /// [`attr_names`](Self::attr_names) — the object header carries it — and
    /// this says what stands in the way. Opening it through
    /// [`attr`](Self::attr) fails with the same text.
    pub fn attr_unreadable_reason(&self, attr_name: &str) -> Result<Option<String>> {
        crate::path::require_name(attr_name)?;
        self.read_with(|reader, name| {
            Ok(reader
                .dataset_attr_unreadable_reason(name, attr_name)
                .map(str::to_string))
        })
    }

    /// Why this dataset's attribute *set* cannot be listed, or `None` when it
    /// can be.
    ///
    /// The object-scope counterpart of
    /// [`attr_unreadable_reason`](Self::attr_unreadable_reason). A dense
    /// attribute set is indexed by name hash, so a heap or index that will not
    /// read yields no names to hang a per-attribute reason on;
    /// [`attr_names`](Self::attr_names) then returns the failure rather than a
    /// short list, and this reports it without an attribute name.
    pub fn attrs_unreadable_reason(&self) -> Result<Option<String>> {
        self.read_with(|reader, name| {
            Ok(reader
                .dataset_attrs_unreadable_reason(name)
                .map(str::to_string))
        })
    }

    /// This dataset's own compact-vs-dense attribute storage — the
    /// equivalent of `h5py.h5o.get_info(did.id).meta_size.attr.index_size`
    /// being nonzero.
    pub fn attr_storage(&self) -> Result<AttributeStorage> {
        self.read_with(|reader, name| Ok(reader.dataset_attr_storage(name)?))
    }

    /// This dataset's own object-header attribute count — the equivalent of
    /// `h5py.h5o.get_info(did.id).num_attrs`.
    pub fn header_attr_count(&self) -> Result<u64> {
        self.read_with(|reader, name| Ok(reader.dataset_header_attr_count(name)?))
    }

    /// Open an attribute by name.
    pub fn attr(&self, attr_name: &str) -> Result<crate::attribute::H5Attribute> {
        let msg = self.read_with(|reader, name| {
            Ok(reader.dataset_attr(name, attr_name)?.message().clone())
        })?;
        let file_inner = clone_inner(&self.file_inner);
        Ok(match &self.info {
            DatasetInfo::Writer { index, .. } => {
                crate::attribute::H5Attribute::new_live(file_inner, *index, msg)
            }
            DatasetInfo::Reader { name, .. } => {
                crate::attribute::H5Attribute::new_reader(file_inner, name.clone(), msg)
            }
        })
    }

    /// Start building a new attribute on this dataset.
    ///
    /// Returns a fluent builder. Call `.shape(())` for a scalar attribute
    /// and `.create("name")` to finalize.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// # use rust_hdf5::types::VarLenUnicode;
    /// let file = H5File::create("attr.h5").unwrap();
    /// let ds = file.new_dataset::<f32>().shape(&[10]).create("data").unwrap();
    /// let attr = ds.new_attr::<VarLenUnicode>().shape(()).create("units").unwrap();
    /// attr.write_scalar(&VarLenUnicode("meters".to_string())).unwrap();
    /// ```
    pub fn new_attr<T: 'static>(&self) -> AttrBuilder<'_, T> {
        let owner = match &self.info {
            DatasetInfo::Writer { index, .. } => crate::attribute::Owner::Dataset(*index),
            DatasetInfo::Reader { name, .. } => crate::attribute::Owner::Unmodelled(name.clone()),
        };
        AttrBuilder::new(&self.file_inner, owner)
    }

    /// Add a scalar attribute to this dataset whose datatype and raw value the
    /// caller supplies — the dataset form of
    /// [`H5File::set_attr_typed`](crate::H5File::set_attr_typed), for a type
    /// [`new_attr`](Self::new_attr) has no Rust carrier for, such as a
    /// fixed-length string sized by `H5Tset_size`.
    pub fn set_attr_typed(
        &self,
        name: &str,
        datatype: DatatypeMessage,
        value: Vec<u8>,
    ) -> Result<()> {
        let attr = crate::attribute::typed_scalar_attr(name, datatype, value)?;
        let target = match &self.info {
            DatasetInfo::Writer { index, .. } => crate::io::writer::AttrTarget::Dataset(*index),
            DatasetInfo::Reader { name, .. } => crate::io::writer::AttrTarget::Kept(name),
        };
        match &*borrow_inner(&self.file_inner)? {
            H5FileInner::Writer(writer) => {
                writer.set_attribute(target, attr)?;
                Ok(())
            }
            H5FileInner::Reader(_) => Err(Hdf5Error::InvalidState(
                "cannot write attributes in read mode".into(),
            )),
            H5FileInner::Closed => Err(Hdf5Error::InvalidState("file is closed".into())),
        }
    }

    /// Write a typed slice holding the dataset's whole image.
    ///
    /// The slice length must match the total number of elements declared by
    /// the dataset shape. Each `T` is converted into the dataset's datatype as
    /// `H5Dwrite` converts the memory type into the file type, with libhdf5's
    /// rounding, clamping and refusals, and the image is written to the file:
    /// to the contiguous data block, or — for a chunked dataset — scattered
    /// across its chunk grid, through the filter pipeline if one is set. To
    /// write only part of a dataset, use [`write_slice`](Self::write_slice).
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The file is in read mode.
    /// - The data length does not match the declared shape.
    /// - libhdf5 has no conversion from `T` to the dataset's datatype.
    pub fn write_raw<T: H5Type>(&self, data: &[T]) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer {
                index,
                element_size,
                chunk_index,
                is_null,
                ..
            } => {
                if *is_null {
                    return Err(Hdf5Error::InvalidState(
                        "cannot write to a NULL dataspace dataset".into(),
                    ));
                }
                let total_elements = element_count(&self.shape()?, "dataset")?;
                if data.len() != total_elements {
                    return Err(Hdf5Error::InvalidState(format!(
                        "data length {} does not match dataset size {}",
                        data.len(),
                        total_elements,
                    )));
                }

                let datatype = {
                    let inner = borrow_inner(&self.file_inner)?;
                    match &*inner {
                        H5FileInner::Writer(writer) => writer.dataset_datatype(*index),
                        _ => {
                            return Err(Hdf5Error::InvalidState(
                                "file is no longer in write mode".into(),
                            ))
                        }
                    }
                };
                let stored = stored_image(data, &datatype, || self.read_raw_bytes())?;

                if let Some(kind) = *chunk_index {
                    // A chunked dataset has no contiguous data block; scatter
                    // the full row-major image into its chunk grid and write
                    // each chunk through the dataset's filter pipeline.
                    return self.write_full_image_chunked(*index, kind, &stored, *element_size);
                }

                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        writer.write_dataset_raw(*index, &stored)?;
                        Ok(())
                    }
                    _ => Err(Hdf5Error::InvalidState(
                        "file is no longer in write mode".into(),
                    )),
                }
            }
            DatasetInfo::Reader { .. } => {
                Err(self.refuse_write("cannot write to a dataset opened in read mode"))
            }
        }
    }

    /// Write the raw byte image of the whole dataset directly.
    ///
    /// Takes the same layouts as [`write_raw`](Self::write_raw): a contiguous
    /// data block, or a chunk grid the image is scattered across.
    ///
    /// Unlike [`write_raw`](Self::write_raw), this is not generic over an
    /// `H5Type` carrier, so it works for element types that have no matching
    /// Rust primitive — in particular a runtime
    /// [`CompoundType`](crate::types::CompoundType) of arbitrary size set via
    /// [`DatasetBuilder::datatype`]. `bytes.len()` must equal
    /// `product(shape) * element_size`, where `element_size` is taken from the
    /// dataset's on-disk datatype.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// # use rust_hdf5::types::{CompoundType, H5Type};
    /// let file = H5File::create("c.h5").unwrap();
    /// let ct = CompoundType {
    ///     members: vec![
    ///         ("id".to_string(), i32::hdf5_type(), 0),
    ///         ("val".to_string(), f64::hdf5_type(), 4),
    ///     ],
    ///     total_size: 12,
    /// };
    /// let ds = file
    ///     .new_dataset::<u8>()
    ///     .datatype(ct.to_datatype())
    ///     .shape(&[2])
    ///     .create("records")
    ///     .unwrap();
    /// let mut bytes = Vec::new();
    /// bytes.extend_from_slice(&1i32.to_le_bytes());
    /// bytes.extend_from_slice(&2.5f64.to_le_bytes());
    /// bytes.extend_from_slice(&2i32.to_le_bytes());
    /// bytes.extend_from_slice(&3.5f64.to_le_bytes());
    /// ds.write_raw_bytes(&bytes).unwrap();
    /// ```
    pub fn write_raw_bytes(&self, bytes: &[u8]) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer {
                index,
                element_size,
                chunk_index,
                is_null,
                ..
            } => {
                if *is_null {
                    return Err(Hdf5Error::InvalidState(
                        "cannot write to a NULL dataspace dataset".into(),
                    ));
                }
                let expected = element_count(&self.shape()?, "dataset")?.checked_mul(*element_size);
                if Some(bytes.len()) != expected {
                    return Err(Hdf5Error::InvalidState(format!(
                        "raw byte length {} does not match dataset size {:?} \
                         (product(shape) * element_size {})",
                        bytes.len(),
                        expected,
                        element_size,
                    )));
                }
                if let Some(kind) = *chunk_index {
                    // Scatter the full row-major image into the chunk grid
                    // (same path as write_raw, carrier-agnostic bytes).
                    return self.write_full_image_chunked(*index, kind, bytes, *element_size);
                }
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        writer.write_dataset_raw(*index, bytes)?;
                        Ok(())
                    }
                    _ => Err(Hdf5Error::InvalidState(
                        "file is no longer in write mode".into(),
                    )),
                }
            }
            DatasetInfo::Reader { .. } => {
                Err(self.refuse_write("cannot write to a dataset opened in read mode"))
            }
        }
    }

    /// Scatter a full row-major dataset image into its chunk grid, writing
    /// every chunk through the dataset's filter pipeline.
    ///
    /// This is the chunked counterpart of a single contiguous `write_dataset_raw`
    /// — it is how [`write_raw`](Self::write_raw) and
    /// [`write_raw_bytes`](Self::write_raw_bytes) populate a chunked dataset
    /// (including the single auto-chunk created when a filter is set without
    /// explicit chunk dimensions). Chunks that fit the dataset's chunk cache
    /// go through it, as libhdf5's `H5Dwrite` of the whole extent locks each
    /// (H5Dchunk.c:3360-3404 at eeba6ab8); larger ones are stored at once,
    /// edge chunks zero-padded to the full chunk footprint.
    fn write_full_image_chunked(
        &self,
        index: usize,
        kind: ChunkIndexKind,
        bytes: &[u8],
        element_size: usize,
    ) -> Result<()> {
        let inner = borrow_inner(&self.file_inner)?;
        let writer = match &*inner {
            H5FileInner::Writer(w) => w,
            _ => {
                return Err(Hdf5Error::InvalidState(
                    "file is no longer in write mode".into(),
                ))
            }
        };
        // Whole-operation guard: the flush, the grid snapshot and the chunk
        // writes below must not interleave with a concurrent same-dataset
        // operation.
        let cell = writer.ds(index);
        let _op = cell.write_op(crate::io::writer::Writes::Elements)?;
        // A buffered append tail would flush over the image at close; hand
        // it to the chunks first, the image below overwrites everything.
        writer.flush_append_buffer(index)?;
        if writer.chunks_enter_cache(index) {
            let dims = writer.dataset_dims(index).to_vec();
            return Ok(writer.write_slice_inner(index, &vec![0; dims.len()], &dims, bytes)?);
        }
        let chunk_dims = writer
            .dataset_chunk_dims(index)
            .ok_or_else(|| Hdf5Error::InvalidState("dataset has no chunk info".into()))?
            .to_vec();
        let dims = writer.dataset_dims(index).to_vec();
        let rank = dims.len();

        // Chunk grid: number of chunks along each dimension (row-major).
        let mut grid = vec![0u64; rank];
        for d in 0..rank {
            grid[d] = if chunk_dims[d] > 0 {
                dims[d].div_ceil(chunk_dims[d])
            } else {
                0
            };
        }
        let total_chunks = element_count(&grid, "chunk grid")? as u64;
        let chunk_bytes = element_count(&chunk_dims, "chunk")?
            .checked_mul(element_size)
            .ok_or_else(|| {
                Hdf5Error::InvalidState(format!(
                    "a chunk of {chunk_dims:?} has more bytes than usize"
                ))
            })?;

        // Decode the iteration counter into row-major coordinates over the
        // *current* image's chunk grid. This is only an odometer over the
        // chunks the image spans — the slot a chunk is recorded under comes
        // from the index grid (`Hdf5Writer::chunk_slot`), which the maximum
        // extent decides.
        let coords_of = |linear: u64| -> Vec<u64> {
            let mut rem = linear;
            let mut coords = vec![0u64; rank];
            for d in (0..rank).rev() {
                coords[d] = rem % grid[d];
                rem /= grid[d];
            }
            coords
        };

        // The batch entry points exist for one reason: to run the filter
        // pipeline over a window of chunks in parallel. An unfiltered dataset
        // has no pipeline to run, so it takes the plain per-chunk owner
        // whatever its index is, and only a filtered extensible or fixed array
        // — the two indexes with a batch entry point — takes the window below.
        let batched = writer.dataset_is_filtered(index)
            && matches!(
                kind,
                ChunkIndexKind::ExtensibleArray | ChunkIndexKind::FixedArray
            );
        if !batched {
            // One staging buffer for the whole image, reused chunk after
            // chunk: a chunk that already sits as one complete run of `bytes`
            // needs no staging at all and goes to the file straight out of the
            // caller's slice, so only an n-D interleave or a short edge pays
            // for a gather.
            let mut staging = Vec::new();
            for linear in 0..total_chunks {
                let coords = coords_of(linear);
                let chunk =
                    match Self::contiguous_chunk_span(&dims, &chunk_dims, &coords, element_size) {
                        Some(span) => &bytes[span],
                        None => {
                            Self::gather_chunk_into(
                                &mut staging,
                                bytes,
                                &dims,
                                &chunk_dims,
                                &coords,
                                element_size,
                                chunk_bytes,
                            )?;
                            &staging[..]
                        }
                    };
                writer.write_chunk_at_coords(index, &coords, chunk)?;
            }
        } else {
            // Hand the pipeline a window of chunks so it compresses them in
            // parallel (with the `parallel` feature). A fixed-size window
            // bounds peak memory instead of materializing every chunk at once;
            // 256 keeps every rayon worker fed while capping the transient
            // buffers to window * chunk bytes. The compressors read the window
            // concurrently, so a gathered chunk here cannot share one reused
            // buffer the way the sequential path above does — but a chunk that
            // is already a complete run of `bytes` is borrowed, not copied.
            // The two indexes differ only in how a chunk is addressed: EA by
            // its linear grid index, FA by grid coordinates.
            const BATCH_WINDOW: u64 = 256;
            let mut start = 0u64;
            while start < total_chunks {
                let end = (start + BATCH_WINDOW).min(total_chunks);
                let items: Vec<(Vec<u64>, Cow<'_, [u8]>)> = (start..end)
                    .map(|counter| {
                        let coords = coords_of(counter);
                        let data = match Self::contiguous_chunk_span(
                            &dims,
                            &chunk_dims,
                            &coords,
                            element_size,
                        ) {
                            Some(span) => Cow::Borrowed(&bytes[span]),
                            None => {
                                let mut buf = Vec::new();
                                Self::gather_chunk_into(
                                    &mut buf,
                                    bytes,
                                    &dims,
                                    &chunk_dims,
                                    &coords,
                                    element_size,
                                    chunk_bytes,
                                )?;
                                Cow::Owned(buf)
                            }
                        };
                        Ok((coords, data))
                    })
                    .collect::<Result<_>>()?;
                if kind == ChunkIndexKind::FixedArray {
                    let pairs: Vec<(&[u64], &[u8])> = items
                        .iter()
                        .map(|(c, d)| (c.as_slice(), d.as_ref()))
                        .collect();
                    writer.write_chunks_fixed_array_batch_inner(index, &pairs)?;
                } else {
                    let mut pairs: Vec<(u64, &[u8])> = Vec::with_capacity(items.len());
                    for (c, d) in &items {
                        pairs.push((writer.chunk_slot(index, c)?, d.as_ref()));
                    }
                    writer.write_chunks_batch_inner(index, &pairs)?;
                }
                start = end;
            }
        }
        Ok(())
    }

    /// The byte range one chunk occupies in a row-major full-dataset image,
    /// for a chunk that needs no gather at all: its elements are one
    /// contiguous run of `source` *and* they fill the chunk shape exactly, so
    /// the bytes that go to the file are already sitting in the caller's
    /// buffer.
    ///
    /// Both halves hold when every dimension after the first spans the whole
    /// dataset (`chunk_dims[d] == dims[d]`, leaving nothing interleaved and no
    /// padding along those axes) and the chunk does not hang off the far edge
    /// of the first — which is every full chunk of a 1-D dataset. `None` means
    /// the chunk has to be gathered.
    fn contiguous_chunk_span(
        dims: &[u64],
        chunk_dims: &[u64],
        coords: &[u64],
        element_size: usize,
    ) -> Option<std::ops::Range<usize>> {
        let rank = dims.len();
        if rank == 0 || chunk_dims[1..] != dims[1..] {
            return None;
        }
        if (coords[0] + 1) * chunk_dims[0] > dims[0] {
            return None;
        }
        let plane: u64 = dims[1..].iter().product::<u64>() * element_size as u64;
        let start = usize::try_from(coords[0] * chunk_dims[0] * plane).ok()?;
        let len = usize::try_from(chunk_dims[0] * plane).ok()?;
        Some(start..start.checked_add(len)?)
    }

    /// Gather one chunk's bytes from a row-major full-dataset image into
    /// `out`, replacing whatever it held.
    ///
    /// `coords` are the chunk's grid coordinates. `out` is left exactly
    /// `product(chunk_dims) * element_size` bytes long, holding the chunk's
    /// elements and zero where the chunk extends past the dataset edge — so a
    /// caller may hand the same buffer to one chunk after another.
    fn gather_chunk_into(
        out: &mut Vec<u8>,
        source: &[u8],
        dims: &[u64],
        chunk_dims: &[u64],
        coords: &[u64],
        element_size: usize,
        chunk_bytes: usize,
    ) -> Result<()> {
        let rank = dims.len();
        if rank == 0 {
            // Scalar dataset: a single element, no chunking dimension.
            out.clear();
            out.resize(chunk_bytes, 0);
            if source.len() >= element_size {
                out[..element_size].copy_from_slice(&source[..element_size]);
            }
            return Ok(());
        }

        // Actual extent of this chunk along each dimension (edge chunks are
        // smaller than the nominal chunk shape).
        let mut extent = vec![0u64; rank];
        for d in 0..rank {
            let start = coords[d] * chunk_dims[d];
            let end = ((coords[d] + 1) * chunk_dims[d]).min(dims[d]);
            extent[d] = end.saturating_sub(start);
        }
        // Size the buffer, then zero it only when this chunk leaves part of
        // its shape uncovered: a full chunk has every byte overwritten below,
        // while an edge chunk's padding must read as zero even though a
        // reused buffer still holds the previous chunk's bytes.
        if out.len() != chunk_bytes {
            out.clear();
            out.resize(chunk_bytes, 0);
        } else if extent != chunk_dims {
            out.fill(0);
        }
        if extent.contains(&0) {
            return Ok(()); // nothing of the dataset falls in this chunk
        }

        let origin: Vec<u64> = coords.iter().zip(chunk_dims).map(|(c, k)| c * k).collect();
        crate::io::hyperslab::for_each_dual_row(
            chunk_dims,
            &vec![0; rank],
            dims,
            &origin,
            &extent,
            element_size as u64,
            |row| crate::io::hyperslab::copy_row(out, source, &row),
        )?;
        Ok(())
    }

    /// Write a single chunk to a chunked dataset.
    ///
    /// `chunk_idx` is the linear chunk index (typically the frame number for
    /// streaming datasets). `data` is the raw byte data for one chunk.
    ///
    /// For datasets with two or more unlimited dimensions (v2 B-tree index),
    /// use [`write_chunk_at`](Self::write_chunk_at) instead.
    pub fn write_chunk(&self, chunk_idx: u64, data: &[u8]) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer {
                index, chunk_index, ..
            } => {
                let Some(kind) = *chunk_index else {
                    return Err(Hdf5Error::InvalidState(
                        "write_chunk is only for chunked datasets".into(),
                    ));
                };
                if kind == ChunkIndexKind::BtreeV2 {
                    return Err(Hdf5Error::InvalidState(
                        "this dataset uses a v2 B-tree chunk index; use write_chunk_at \
                         with the chunk's grid coordinates"
                            .into(),
                    ));
                }

                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        // One op: the slot decode and the write see the same
                        // extents.
                        let cell = writer.ds(*index);
                        let _op = cell.write_op(crate::io::writer::Writes::Elements)?;
                        writer.flush_append_buffer(*index)?;
                        match kind {
                            // All four address a chunk by its grid
                            // coordinates, so the linear slot is decoded back
                            // into them.
                            ChunkIndexKind::FixedArray
                            | ChunkIndexKind::Implicit
                            | ChunkIndexKind::SingleChunk
                            | ChunkIndexKind::BtreeV1 => {
                                let coords = writer.chunk_coords_from_slot(*index, chunk_idx)?;
                                writer.write_chunk_at_coords(*index, &coords, data)?;
                            }
                            _ => writer.write_chunk_inner(*index, chunk_idx, data)?,
                        }
                        Ok(())
                    }
                    _ => Err(Hdf5Error::InvalidState(
                        "file is no longer in write mode".into(),
                    )),
                }
            }
            DatasetInfo::Reader { .. } => Err(self.refuse_write("cannot write in read mode")),
        }
    }

    /// Write an already-filtered (pre-compressed) chunk **verbatim**, recording
    /// the caller-supplied `filter_mask`. The bytes are stored as-is without
    /// running the dataset's filter pipeline — the HDF5 "direct chunk write"
    /// (`H5Dwrite_chunk`, formerly `H5DOwrite_chunk`) operation.
    ///
    /// `chunk_idx` is the linear chunk index (the frame number for streaming
    /// datasets), exactly as for [`write_chunk`](Self::write_chunk). `data` is
    /// the already-filtered bytes of one chunk — its length is the *stored*
    /// (compressed) size, not the uncompressed chunk size.
    ///
    /// `filter_mask` is a bitfield: bit *i* set means filter *i* of the
    /// dataset's pipeline was **not** applied to this chunk and must be skipped
    /// on read. Pass 0 when the full pipeline was already applied upstream (the
    /// common case: a codec plugin handed you compressed frames).
    ///
    /// The dataset must be chunked **and** filtered; an unfiltered chunk index
    /// has no slot to record a stored size or mask. A v2-B-tree-indexed dataset
    /// (two or more unlimited dimensions) has no fixed chunk grid to linearize
    /// against, so address its chunks with
    /// [`write_chunk_raw_at`](Self::write_chunk_raw_at) instead.
    ///
    /// # Reading back
    ///
    /// Both this crate's reader and libhdf5/h5py honor the per-chunk
    /// `filter_mask`: a chunk written with any mask round-trips correctly, with
    /// the reader skipping exactly the filters the mask marks as not applied.
    pub fn write_chunk_raw(&self, chunk_idx: u64, data: &[u8], filter_mask: u32) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer {
                index, chunk_index, ..
            } => {
                let Some(kind) = *chunk_index else {
                    return Err(Hdf5Error::InvalidState(
                        "write_chunk_raw is only for chunked datasets".into(),
                    ));
                };
                if kind == ChunkIndexKind::BtreeV2 {
                    return Err(Hdf5Error::InvalidState(
                        "this dataset uses a v2 B-tree chunk index; use \
                         write_chunk_raw_at with the chunk's grid coordinates"
                            .into(),
                    ));
                }
                if kind == ChunkIndexKind::Implicit {
                    return Err(Hdf5Error::InvalidState(
                        "this dataset uses the implicit chunk index, which stores \
                         every chunk at its full unfiltered size and has nowhere to \
                         record a stored size or a filter mask"
                            .into(),
                    ));
                }

                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        // One op: the slot decode and the write see the same
                        // extents.
                        let cell = writer.ds(*index);
                        let _op = cell.write_op(crate::io::writer::Writes::Stored)?;
                        writer.flush_append_buffer(*index)?;
                        if kind == ChunkIndexKind::FixedArray {
                            // Fixed-array dataset: decode the index-grid slot
                            // into row-major grid coordinates.
                            let coords = writer.chunk_coords_from_slot(*index, chunk_idx)?;
                            writer.write_compressed_chunk_fixed_array_inner(
                                *index,
                                &coords,
                                data,
                                filter_mask,
                            )?;
                        } else if kind == ChunkIndexKind::BtreeV1 {
                            // Same for the classic index, whose key carries a
                            // stored size and a filter mask of its own.
                            let coords = writer.chunk_coords_from_slot(*index, chunk_idx)?;
                            writer.write_compressed_chunk_btree_v1_inner(
                                *index,
                                &coords,
                                data,
                                filter_mask,
                            )?;
                        } else if kind == ChunkIndexKind::SingleChunk {
                            // Same again for the single-chunk index, whose
                            // layout message carries the stored size and mask
                            // inline.
                            let coords = writer.chunk_coords_from_slot(*index, chunk_idx)?;
                            writer.write_compressed_chunk_single_chunk_inner(
                                *index,
                                &coords,
                                data,
                                filter_mask,
                            )?;
                        } else {
                            writer.write_compressed_chunk_inner(
                                *index,
                                chunk_idx,
                                data,
                                filter_mask,
                            )?;
                        }
                        Ok(())
                    }
                    _ => Err(Hdf5Error::InvalidState(
                        "file is no longer in write mode".into(),
                    )),
                }
            }
            DatasetInfo::Reader { .. } => Err(self.refuse_write("cannot write in read mode")),
        }
    }

    /// Write a single chunk to a v2-B-tree-indexed dataset, addressed by its
    /// chunk-grid coordinates (one per dimension).
    ///
    /// This is the entry point for datasets with two or more unlimited
    /// dimensions. The dataset's logical dimensions are extended to cover
    /// the written chunk. `data` is the raw bytes of one full chunk.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::create("bt2.h5").unwrap();
    /// let ds = file.new_dataset::<i32>()
    ///     .shape(&[0, 0])
    ///     .chunk(&[2, 2])
    ///     .max_shape(&[None, None])
    ///     .create("grid")
    ///     .unwrap();
    /// let chunk = [0i32, 1, 2, 3];
    /// let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
    /// ds.write_chunk_at(&[0, 0], &bytes).unwrap();
    /// ```
    pub fn write_chunk_at(&self, chunk_coords: &[u64], data: &[u8]) -> Result<()> {
        self.write_chunk_at_inner(chunk_coords, ChunkBytes::Unfiltered(data), "write_chunk_at")
    }

    /// [`write_chunk_at`](Self::write_chunk_at) of several chunks, each a
    /// `(chunk_coords, data)` pair stored as `write_chunk_at` stores it. The
    /// filter pipeline runs over the whole batch first, in parallel on the
    /// crate's pool, and then the chunks are stored in order; a chunk whose
    /// filter fails stores none of them. The dataspace grows once, to cover
    /// every chunk.
    pub fn write_chunks_at(&self, chunks: &[(&[u64], &[u8])]) -> Result<()> {
        let coords: Vec<&[u64]> = chunks.iter().map(|&(c, _)| c).collect();
        self.write_chunks_at_inner(
            &coords,
            |_| Writes::Elements,
            "write_chunks_at",
            |writer, index| writer.write_chunks_at_coords_inner(index, chunks),
        )
    }

    /// Write an already-filtered chunk **verbatim** to a chunked dataset,
    /// addressed by its chunk-grid coordinates.
    ///
    /// The coordinate-addressed twin of
    /// [`write_chunk_raw`](Self::write_chunk_raw), and the form a
    /// v2-B-tree-indexed dataset needs: with two or more unlimited dimensions
    /// there is no fixed chunk grid for a linear index to mean anything against.
    /// As with `write_chunk_at`, the dataset's logical dimensions are extended
    /// to cover the written chunk.
    ///
    /// `data` is the already-filtered bytes of one chunk — its length is the
    /// *stored* size — and `filter_mask` bit *i* set means filter *i* of the
    /// pipeline was **not** applied and must be skipped on read. Pass 0 when the
    /// full pipeline already ran upstream.
    ///
    /// The dataset must be chunked **and** filtered; an unfiltered chunk index
    /// has no slot to record a stored size or mask.
    pub fn write_chunk_raw_at(
        &self,
        chunk_coords: &[u64],
        data: &[u8],
        filter_mask: u32,
    ) -> Result<()> {
        self.write_chunk_at_inner(
            chunk_coords,
            ChunkBytes::Prefiltered { data, filter_mask },
            "write_chunk_raw_at",
        )
    }

    /// Coordinate-addressed chunk write: grows the dataspace to cover the
    /// chunk and hands the bytes to `Hdf5Writer::write_chunk_at_coords_inner`,
    /// the one dispatch over chunk indexes that the SWMR writer shares.
    /// Whether the filter pipeline runs there or already ran upstream is
    /// carried by `bytes`.
    fn write_chunk_at_inner(
        &self,
        chunk_coords: &[u64],
        bytes: ChunkBytes<'_>,
        what: &str,
    ) -> Result<()> {
        self.write_chunks_at_inner(
            &[chunk_coords],
            |extends| bytes.writes(extends),
            what,
            |writer, index| writer.write_chunk_at_coords_inner(index, chunk_coords, bytes),
        )
    }

    /// The extent half of a coordinate-addressed write of the chunks at
    /// `chunk_coords`, which `store` writes: `writes` says what storing
    /// them puts in storage, given whether they grow the extent.
    fn write_chunks_at_inner(
        &self,
        chunk_coords: &[&[u64]],
        writes: impl Fn(bool) -> Writes,
        what: &str,
        store: impl FnOnce(&Hdf5Writer, usize) -> crate::io::IoResult<()>,
    ) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer {
                index, chunk_index, ..
            } => {
                let Some(kind) = *chunk_index else {
                    return Err(Hdf5Error::InvalidState(format!(
                        "{what} is only for chunked datasets"
                    )));
                };
                let inner = borrow_inner(&self.file_inner)?;
                let writer = match &*inner {
                    H5FileInner::Writer(w) => w,
                    _ => {
                        return Err(Hdf5Error::InvalidState(
                            "file is no longer in write mode".into(),
                        ))
                    }
                };
                // Whole-operation guard: the dims snapshot, the chunk write
                // and the extend below must not interleave with a concurrent
                // same-dataset operation.
                let cell = writer.ds(*index);
                let op = cell.write_op(writes(false))?;
                let dims = writer.dataset_dims(*index).to_vec();
                // Only the indexes that can grow (v2 B-tree, v1 B-tree,
                // extensible array) move the extent with the chunks: compute
                // the grown dimensions up-front, before any chunk is written,
                // so an overflowing coordinate cannot leave an orphaned chunk
                // in the file. The writer refuses a coordinate list of the
                // wrong rank before it writes anything.
                //
                // The last chunk of a dimension usually hangs past the extent
                // — a length of 10 in chunks of 4 ends at 12 — so the growth
                // is capped at the declared maximum, which is what the chunk
                // still covers. Without the cap a legal edge chunk would be
                // written and then rejected by the extend below.
                let mut new_dims = dims.clone();
                if kind.grows_with_chunks() {
                    let chunk_dims = writer.dataset_chunk_dims(*index).ok_or_else(|| {
                        Hdf5Error::InvalidState("dataset has no chunk info".into())
                    })?;
                    let max_dims = writer.dataset_max_dims(*index);
                    for coords in chunk_coords {
                        for (d, new) in new_dims.iter_mut().enumerate() {
                            let (Some(&c), Some(&cd), Some(&max)) =
                                (coords.get(d), chunk_dims.get(d), max_dims.get(d))
                            else {
                                break;
                            };
                            let needed = c
                                .checked_add(1)
                                .and_then(|c| c.checked_mul(cd))
                                .ok_or_else(|| {
                                    Hdf5Error::InvalidState(format!(
                                        "chunk coordinate {c} in dimension {d} is too large"
                                    ))
                                })?
                                .min(max);
                            *new = (*new).max(needed);
                        }
                    }
                }
                // Refused before the chunks are stored, not by the extend after.
                op.writes(writes(new_dims != dims))?;
                store(writer, *index)?;
                if new_dims != dims {
                    writer.extend_dataset_inner(&op, &new_dims)?;
                }
                Ok(())
            }
            DatasetInfo::Reader { .. } => Err(self.refuse_write("cannot write in read mode")),
        }
    }

    /// Write multiple chunks in a batch, optionally compressing in parallel.
    ///
    /// `chunks` is a slice of `(chunk_index, raw_data)` pairs. When a filter
    /// pipeline is configured and the `parallel` feature is enabled, all
    /// chunks are compressed concurrently via rayon.
    pub fn write_chunks_batch(&self, chunks: &[(u64, &[u8])]) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer {
                index, chunk_index, ..
            } => {
                if chunk_index.is_none() {
                    return Err(Hdf5Error::InvalidState(
                        "write_chunks_batch is only for chunked datasets".into(),
                    ));
                }
                let pairs: Vec<(u64, &[u8])> =
                    chunks.iter().map(|(idx, data)| ((*idx), *data)).collect();
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        writer.write_chunks_batch(*index, &pairs)?;
                        Ok(())
                    }
                    _ => Err(Hdf5Error::InvalidState(
                        "file is no longer in write mode".into(),
                    )),
                }
            }
            DatasetInfo::Reader { .. } => Err(self.refuse_write("cannot write in read mode")),
        }
    }

    /// Append data along the first dimension of a chunked dataset.
    ///
    /// `data` must contain a whole number of "frames" — slices along
    /// dimension 0. For example, if the dataset has shape `[N, H, W]`
    /// and `chunk_dims = [1, H, W]`, then `data.len()` must be a
    /// multiple of `H * W`.
    ///
    /// This method writes the necessary chunks and extends the dataset
    /// shape automatically. Each `T` is converted into the dataset's datatype
    /// as [`write_raw`](Self::write_raw) converts it.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::create("append.h5").unwrap();
    /// let ds = file.new_dataset::<f64>()
    ///     .shape(&[0, 3])
    ///     .chunk(&[1, 3])
    ///     .max_shape(&[None, Some(3)])
    ///     .create("data")
    ///     .unwrap();
    /// ds.append(&[1.0, 2.0, 3.0]).unwrap();       // shape becomes [1, 3]
    /// ds.append(&[4.0, 5.0, 6.0, 7.0, 8.0, 9.0]).unwrap(); // shape becomes [3, 3]
    /// ```
    pub fn append<T: H5Type>(&self, data: &[T]) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer {
                index,
                element_size,
                chunk_index,
                ..
            } => {
                if chunk_index.is_none() {
                    return Err(Hdf5Error::InvalidState(
                        "append is only for chunked datasets".into(),
                    ));
                }

                let ds_index = *index;
                let es = *element_size;

                let inner = borrow_inner(&self.file_inner)?;
                let writer = match &*inner {
                    H5FileInner::Writer(w) => w,
                    _ => {
                        return Err(Hdf5Error::InvalidState(
                            "file is no longer in write mode".into(),
                        ))
                    }
                };

                // Whole-operation guard: the buffer take, the frame writes,
                // the re-buffer and the extend below are separate slot
                // acquisitions that a concurrent same-dataset append must not
                // interleave with.
                let cell = writer.ds(ds_index);
                let op = cell.write_op(crate::io::writer::Writes::Elements)?;

                let chunk_dims = writer
                    .dataset_chunk_dims(ds_index)
                    .ok_or_else(|| Hdf5Error::InvalidState("dataset has no chunk info".into()))?
                    .to_vec();
                let dims = writer.dataset_dims(ds_index).to_vec();

                // Frame size = product of dims[1..]
                let frame_elems = if dims.len() > 1 {
                    element_count(&dims[1..], "frame")?
                } else {
                    1
                };

                if frame_elems == 0 {
                    return Err(Hdf5Error::InvalidState(
                        "cannot append to dataset with zero-size trailing dimensions".into(),
                    ));
                }

                if !data.len().is_multiple_of(frame_elems) {
                    return Err(Hdf5Error::InvalidState(format!(
                        "data length {} is not a multiple of frame size {}",
                        data.len(),
                        frame_elems,
                    )));
                }

                let n_new_frames = data.len() / frame_elems;
                let current_dim0 = dims[0];
                let logical_dim0 =
                    crate::io::writer::appended_dim0(current_dim0, n_new_frames as u64)?;

                // Chunk size along first dimension
                let chunk_dim0 = chunk_dims[0];
                let frame_bytes = frame_elems.checked_mul(es).ok_or_else(|| {
                    Hdf5Error::InvalidState(format!(
                        "a frame of {:?} elements of {es} bytes has more bytes than usize",
                        &dims[1..]
                    ))
                })?;

                let datatype = writer.dataset_datatype(ds_index);
                // The new frames lie past the extent, where the file holds
                // the fill value.
                let raw = stored_image(data, &datatype, || {
                    let fill = writer
                        .ds(ds_index)
                        .lock()
                        .fill
                        .element()
                        .map(<[u8]>::to_vec);
                    Ok(fill.map_or_else(|| vec![0; data.len() * es], |e| e.repeat(data.len())))
                })?;

                // Merge the buffer with the new frames when it is the
                // dataset's tail; a buffer left mid-extent (the extent moved
                // past it) keeps its recorded place — flush it and start
                // fresh at the current end.
                let taken = { writer.ds(ds_index).lock().append.take() };
                let (base_dim0, buffered_frames, mut combined) = match taken {
                    Some(b) if b.base + b.frames == current_dim0 => {
                        (b.base, crate::format::bytes::to_usize(b.frames)?, b.bytes)
                    }
                    Some(b) => {
                        writer.write_append_frames(ds_index, b.base, b.frames, &b.bytes)?;
                        (current_dim0, 0, Vec::new())
                    }
                    None => (current_dim0, 0, Vec::new()),
                };
                combined.extend_from_slice(&raw);

                let total_frames = buffered_frames + n_new_frames;

                // Rows up to the last chunk boundary are written now; the
                // tail that does not complete a chunk goes back in the
                // buffer for the next append (or the flush at close). The
                // boundary can precede `base_dim0` — a reopened file's
                // flushed partial chunk leaves the base mid-chunk — in
                // which case everything is tail.
                let tail_frames = usize::try_from(logical_dim0 % chunk_dim0)
                    .map_or(total_frames, |r| r.min(total_frames));
                let write_frames = total_frames - tail_frames;
                if write_frames > 0 {
                    writer.write_append_frames(
                        ds_index,
                        base_dim0,
                        write_frames as u64,
                        &combined[..write_frames * frame_bytes],
                    )?;
                }
                if tail_frames > 0 {
                    let ds = writer.ds(ds_index);
                    let mut m = ds.lock();
                    m.append = Some(crate::io::writer::AppendBuffer {
                        base: base_dim0 + write_frames as u64,
                        frames: tail_frames as u64,
                        bytes: combined[write_frames * frame_bytes..].to_vec(),
                    });
                }

                // Extend dims to include all frames (buffered + new)
                let mut new_dims: Vec<u64> = dims;
                new_dims[0] = logical_dim0;
                writer.extend_dataset_inner(&op, &new_dims)?;

                Ok(())
            }
            DatasetInfo::Reader { .. } => Err(self.refuse_write("cannot append in read mode")),
        }
    }

    /// Raise each dimension to the larger of its current size and
    /// `new_dims`, as `H5Dextend` does: a dimension asked to shrink keeps its
    /// size. The layouts and limits are [`set_extent`](Self::set_extent)'s.
    pub fn extend(&self, new_dims: &[u64]) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer { index, .. } => {
                let dims_u64: Vec<u64> = new_dims.to_vec();
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        writer.extend_dataset(*index, &dims_u64)?;
                        Ok(())
                    }
                    _ => Err(Hdf5Error::InvalidState(
                        "file is no longer in write mode".into(),
                    )),
                }
            }
            DatasetInfo::Reader { .. } => Err(self.refuse_write("cannot extend in read mode")),
        }
    }

    /// Set the logical extent of a chunked, external or virtual dataset,
    /// growing **or shrinking** any dimension; compact and contiguous
    /// storage are refused, as libhdf5 refuses them. A virtual dataset
    /// cannot shrink below the extent its mappings' bounded dimensions
    /// reach.
    ///
    /// Unlike [`extend`](Self::extend), which only grows, this can reduce a
    /// dimension — for example to correct an over-extended frame count
    /// after writing a partial multi-frame chunk. Shrinking prunes the
    /// stored chunks the way libhdf5's `H5Dset_extent` does: a chunk
    /// entirely beyond the new extent is removed from the chunk index and
    /// its storage freed for reuse, and a chunk the new extent cuts
    /// through has its out-of-extent region overwritten with the fill
    /// value — so growing the extent back exposes fill values, not the
    /// old data. The new extent must not exceed the dataset's maximum
    /// dimensions.
    pub fn set_extent(&self, new_dims: &[u64]) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer { index, .. } => {
                let dims_u64: Vec<u64> = new_dims.to_vec();
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        writer.set_dataset_extent(*index, &dims_u64)?;
                        Ok(())
                    }
                    _ => Err(Hdf5Error::InvalidState(
                        "file is no longer in write mode".into(),
                    )),
                }
            }
            DatasetInfo::Reader { .. } => Err(self.refuse_write("cannot set extent in read mode")),
        }
    }

    /// Flush a chunked dataset's index structures to disk.
    pub fn flush(&self) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer { index, .. } => {
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        writer.flush_dataset(*index)?;
                        Ok(())
                    }
                    _ => Ok(()),
                }
            }
            DatasetInfo::Reader { .. } => Ok(()),
        }
    }

    /// Read a slice (hyperslab) of the dataset as a typed vector.
    ///
    /// `starts` and `counts` define the N-dimensional selection:
    /// `starts[d]` = first index along dim d, `counts[d]` = how many elements.
    pub fn read_slice<T: H5Type>(&self, starts: &[u64], counts: &[u64]) -> Result<Vec<T>> {
        let width = element_width::<T>()?;
        let element_size = self.element_size();
        if width != element_size {
            return Err(Hdf5Error::TypeMismatch(format!(
                "read type has element size {width} but dataset has element size {element_size}",
            )));
        }
        let starts_u64: Vec<u64> = starts.to_vec();
        let counts_u64: Vec<u64> = counts.to_vec();
        self.read_with(|reader, name| {
            let found = reader.locate(name)?;
            let info = found.info();
            let view = found.read_view()?;
            // Bounds before sizing: the destination is allocated here,
            // ahead of the reader's own check, so a selection the extent
            // does not admit must be refused before its size is computed.
            check_hyperslab(view.dims(info), &starts_u64, &counts_u64)?;
            let count = element_count(&counts_u64, "selection")?;
            // The selection lands in the vector this returns, so its bytes
            // are touched once instead of being read into a byte buffer and
            // copied into a second one of the same size.
            read_image_into_new(count, |image| {
                read_host_image(image, &info.datatype, width, ReadDst::Fresh, |buf, dst| {
                    Ok(found.read_slice_into(&view, &starts_u64, &counts_u64, buf, dst)?)
                })
            })
        })
    }

    /// Read a strided hyperslab as a typed vector — h5py's stepped slicing
    /// (`ds[a:b:s]`) or the general `start`/`stride`/`count`/`block` form of
    /// `H5Sselect_hyperslab`.
    ///
    /// One entry per dimension: `start[d]` is the first index, `stride[d]`
    /// the spacing between selected blocks (all-`1` is the same selection
    /// [`read_slice`](Self::read_slice) reads), `count[d]` how many blocks,
    /// and `block[d]` how many contiguous elements each block covers. The
    /// returned vector is row-major over `count[d] * block[d]` per
    /// dimension — exactly the shape h5py's stepped slicing produces.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open("data.h5").unwrap();
    /// let ds = file.dataset("series").unwrap(); // shape [100]
    /// // Python: ds[0:100:2] — every other element.
    /// let evens: Vec<f64> = ds.read_hyperslab(&[0], &[2], &[50], &[1]).unwrap();
    /// ```
    pub fn read_hyperslab<T: H5Type>(
        &self,
        start: &[u64],
        stride: &[u64],
        count: &[u64],
        block: &[u64],
    ) -> Result<Vec<T>> {
        let width = element_width::<T>()?;
        let element_size = self.element_size();
        if width != element_size {
            return Err(Hdf5Error::TypeMismatch(format!(
                "read type has element size {width} but dataset has element size {element_size}",
            )));
        }
        let hyperslab = crate::RegularHyperslab {
            start: start.to_vec(),
            stride: stride.to_vec(),
            count: count.to_vec(),
            block: block.to_vec(),
        };

        self.read_with(|reader, name| {
            let found = reader.locate(name)?;
            let view = found.read_view()?;
            check_hyperslab_read(view.dims(found.info()), &hyperslab)?;
            let selected: Vec<u64> = hyperslab
                .count
                .iter()
                .zip(&hyperslab.block)
                .map(|(&c, &b)| c.saturating_mul(b))
                .collect();
            let n = element_count(&selected, "selection")?;
            read_image_into_new(n, |image| {
                read_host_image(
                    image,
                    &found.info().datatype,
                    width,
                    ReadDst::Fresh,
                    |buf, _| Ok(found.read_hyperslab_into(&view, &hyperslab, buf)?),
                )
            })
        })
    }

    /// Read a list of coordinates in one call, as a typed vector — h5py
    /// fancy indexing with a coordinate list.
    ///
    /// `points[i]` is a coordinate with one entry per dimension. The
    /// returned vector holds one element per point, in the same order as
    /// `points`, regardless of the dataset's rank.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open("data.h5").unwrap();
    /// let ds = file.dataset("grid").unwrap(); // shape [10, 10]
    /// // Python: ds[np.array([[0, 0], [3, 4], [9, 9]])]
    /// let picked: Vec<f64> = ds.read_points(&[vec![0, 0], vec![3, 4], vec![9, 9]]).unwrap();
    /// ```
    pub fn read_points<T: H5Type>(&self, points: &[Vec<u64>]) -> Result<Vec<T>> {
        let width = element_width::<T>()?;
        let element_size = self.element_size();
        if width != element_size {
            return Err(Hdf5Error::TypeMismatch(format!(
                "read type has element size {width} but dataset has element size {element_size}",
            )));
        }
        let points_u64: Vec<Vec<u64>> = points.iter().map(|p| p.to_vec()).collect();
        self.read_with(|reader, name| {
            let found = reader.locate(name)?;
            let view = found.read_view()?;
            read_image_into_new(points_u64.len(), |image| {
                read_host_image(
                    image,
                    &found.info().datatype,
                    width,
                    ReadDst::Fresh,
                    |buf, dst| Ok(found.read_points_into(&view, &points_u64, buf, dst)?),
                )
            })
        })
    }

    /// Read one chunk's raw (still-filtered) bytes and its filter mask,
    /// addressed by chunk-grid coordinates — the read half of
    /// [`write_chunk_raw_at`](Self::write_chunk_raw_at) and the HDF5 "direct
    /// chunk read" (`H5Dread_chunk`, formerly `H5DOread_chunk`; h5py's
    /// `Dataset.id.read_direct_chunk`).
    ///
    /// The bytes are exactly what is stored on disk: filtered/compressed if
    /// the dataset has a filter pipeline, with no decompression applied. The
    /// returned `u32` is the chunk's filter mask: bit *i* set means filter
    /// *i* of the pipeline was **not** applied to this particular chunk and
    /// must be skipped when reversing it.
    ///
    /// `Err` if the dataset is not chunked, `chunk_coords` has the wrong
    /// rank, or the chunk at those coordinates has never been written.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open("data.h5").unwrap();
    /// let ds = file.dataset("frames").unwrap();
    /// let (raw, filter_mask) = ds.read_chunk_raw_at(&[0, 0]).unwrap();
    /// ```
    pub fn read_chunk_raw_at(&self, chunk_coords: &[u64]) -> Result<(Vec<u8>, u32)> {
        let coords_u64: Vec<u64> = chunk_coords.to_vec();
        if let DatasetInfo::Writer { index, .. } = &self.info {
            if let H5FileInner::Writer(writer) = &*borrow_inner(&self.file_inner)? {
                writer.evict_cached_chunk(*index, &coords_u64)?;
            }
        }
        self.read_with(|reader, name| Ok(reader.read_chunk_raw_at(name, &coords_u64)?))
    }

    /// Write a typed slice to a sub-region of the dataset.
    ///
    /// `starts` and `counts` define the N-dimensional selection, which must lie
    /// inside the dataset's current extent.
    ///
    /// Works for both contiguous and chunked datasets. For a chunked dataset
    /// only the chunks the selection touches are rewritten — a partially
    /// covered chunk is read back once and patched in the dataset's chunk
    /// cache, as libhdf5's is, so updating one row of an appendable dataset
    /// costs the chunks that row crosses rather than the whole dataset. The
    /// cache writes a chunk when it needs the room, when the last handle on
    /// the dataset is dropped, and when the file or dataset is flushed or
    /// closed; an error encoding the chunk is reported there. Elements of a
    /// touched chunk that the selection
    /// does not cover keep their stored value, or the dataset's fill value if
    /// the chunk did not exist yet. Each `T` is converted into the dataset's
    /// datatype as [`write_raw`](Self::write_raw) converts it.
    pub fn write_slice<T: H5Type>(&self, starts: &[u64], counts: &[u64], data: &[T]) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer { index, .. } => {
                let starts_u64: Vec<u64> = starts.to_vec();
                let counts_u64: Vec<u64> = counts.to_vec();

                let inner = borrow_inner(&self.file_inner)?;
                let H5FileInner::Writer(writer) = &*inner else {
                    return Err(Hdf5Error::InvalidState(
                        "file is no longer in write mode".into(),
                    ));
                };

                // Bounds before sizing, against the extent the writer holds
                // now (an extend since this handle was taken counts): a
                // selection the extent does not admit is refused for that
                // reason, not for the size it would have had.
                check_hyperslab(&writer.dataset_dims(*index), &starts_u64, &counts_u64)?;
                let expected = element_count(&counts_u64, "selection")?;
                if data.len() != expected {
                    return Err(Hdf5Error::InvalidState(format!(
                        "data length {} does not match slice size {}",
                        data.len(),
                        expected,
                    )));
                }

                let datatype = writer.dataset_datatype(*index);
                let stored = stored_image(data, &datatype, || {
                    writer.read_live(*index, |reader, name| {
                        Ok(reader.read_slice(name, &starts_u64, &counts_u64)?)
                    })
                })?;
                writer.write_slice(*index, &starts_u64, &counts_u64, &stored)?;
                Ok(())
            }
            DatasetInfo::Reader { .. } => Err(self.refuse_write("cannot write in read mode")),
        }
    }

    /// Replace elements `start .. start + strings.len()` of a 1-D
    /// variable-length string dataset.
    ///
    /// The extent and every element outside the range are left alone, and the
    /// cost is the new strings plus the chunks holding their references — not
    /// the column. The dataset's character set is enforced: a non-ASCII
    /// replacement in a dataset that declares ASCII is rejected rather than
    /// stored under a datatype that misdescribes it.
    ///
    /// The global heap objects the replaced references pointed at are freed —
    /// the same reclaim libhdf5 performs on an overwrite — so updating one
    /// element repeatedly reuses space rather than growing the file. A
    /// collection emptied by the update returns its block to the allocator.
    /// Under SWMR nothing is freed, because a reader may still be following
    /// those references.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open_rw("meta.h5").unwrap();
    /// let ds = file.dataset_writer("notes").unwrap();
    /// ds.write_vlen_strings_slice(42, &["replacement"]).unwrap();
    /// file.close().unwrap();
    /// ```
    pub fn write_vlen_strings_slice(&self, start: u64, strings: &[&str]) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer { index, .. } => {
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        writer.write_vlen_strings_slice(*index, start, strings)?;
                        Ok(())
                    }
                    _ => Err(Hdf5Error::InvalidState(
                        "file is no longer in write mode".into(),
                    )),
                }
            }
            DatasetInfo::Reader { .. } => Err(self.refuse_write("cannot write in read mode")),
        }
    }

    /// [`write_vlen_strings_slice`](Self::write_vlen_strings_slice) of a
    /// dataset of any rank: replace the elements the hyperslab
    /// `starts`/`counts` selects with `strings`, in row-major order — h5py's
    /// `ds[a:b, c:d] = values`.
    ///
    /// The selection must lie inside the current extent, so a growing
    /// dataset is [`extend`](Self::extend)ed first and its new slab written
    /// after. The heap objects of the replaced elements are freed as
    /// [`write_vlen_strings_slice`](Self::write_vlen_strings_slice) frees
    /// them, and only the chunks the selection touches are rewritten.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open_rw("labels.h5").unwrap();
    /// let ds = file.dataset_writer("grid").unwrap(); // shape [4, 6]
    /// // Python: ds[1:3, 3:5] = [["a", "b"], ["c", "d"]]
    /// ds.write_vlen_strings_slice_nd(&[1, 3], &[2, 2], &["a", "b", "c", "d"]).unwrap();
    /// file.close().unwrap();
    /// ```
    pub fn write_vlen_strings_slice_nd(
        &self,
        starts: &[u64],
        counts: &[u64],
        strings: &[&str],
    ) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer { index, .. } => {
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        writer.write_vlen_strings_slice_nd(*index, starts, counts, strings)?;
                        Ok(())
                    }
                    _ => Err(Hdf5Error::InvalidState(
                        "file is no longer in write mode".into(),
                    )),
                }
            }
            DatasetInfo::Reader { .. } => Err(self.refuse_write("cannot write in read mode")),
        }
    }

    /// Read variable-length strings from a dataset.
    ///
    /// This handles h5py-style vlen string datasets that store strings
    /// as global heap references. Returns one String per element.
    pub fn read_vlen_strings(&self) -> Result<Vec<String>> {
        self.read_with(|reader, name| Ok(reader.read_vlen_strings(name)?))
    }

    /// Read variable-length byte arrays from a dataset.
    ///
    /// This handles vlen byte-array datasets (a vlen sequence of `u8`, e.g.
    /// those written by [`write_vlen_bytes`](crate::H5File::write_vlen_bytes))
    /// that store each element as a global heap reference. Returns one
    /// `Vec<u8>` per element.
    pub fn read_vlen_bytes(&self) -> Result<Vec<Vec<u8>>> {
        self.read_with(|reader, name| Ok(reader.read_vlen_bytes(name)?))
    }

    /// Write object references naming `paths` into elements `0..paths.len()`
    /// — h5py's `refs[i] = f['/target'].ref`.
    ///
    /// The dataset must have been created with
    /// [`object_references`](DatasetBuilder::object_references). A path names
    /// a dataset, a group (`/` is the root group) or a committed datatype
    /// and must already exist; it starts at this dataset unless it begins
    /// with `/`, as `H5Rcreate_object` starts at its `loc_id`, so `.` is this
    /// dataset and no other relative path names anything. What reaches the
    /// file is the target's object header address, which is assigned when
    /// the file is finalized. Elements left unwritten read back as null
    /// references.
    pub fn write_object_references(&self, paths: &[&str]) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer { index, .. } => {
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        let paths = names_at_dataset(writer, *index, paths.iter().copied())?;
                        let paths: Vec<&str> = paths.iter().map(String::as_str).collect();
                        writer.write_object_references(*index, 0, &paths)?;
                        Ok(())
                    }
                    _ => Err(Hdf5Error::InvalidState(
                        "file is no longer in write mode".into(),
                    )),
                }
            }
            DatasetInfo::Reader { .. } => Err(self.refuse_write("cannot write in read mode")),
        }
    }

    /// Mark this dataset as a dimension scale — `H5DSset_scale`, h5py's
    /// `ds.make_scale(name)`.
    ///
    /// Writes the `CLASS` attribute as the fixed-length null-terminated
    /// string `DIMENSION_SCALE` (16 bytes, the width `H5DSis_scale` checks
    /// for) and, when `name` is given, `NAME` the same way. A dataset that
    /// has scales attached to it cannot become one. Write mode only.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::create("scales.h5").unwrap();
    /// let x = file.new_dataset::<f64>().shape([4]).create("x").unwrap();
    /// x.write_raw(&[0.0, 0.5, 1.0, 1.5]).unwrap();
    /// x.set_scale(Some("x")).unwrap();
    /// ```
    pub fn set_scale(&self, name: Option<&str>) -> Result<()> {
        let index = self.writer_index("set_scale")?;
        let inner = borrow_inner(&self.file_inner)?;
        match &*inner {
            H5FileInner::Writer(writer) => Ok(writer.set_dimension_scale(index, name)?),
            _ => Err(Hdf5Error::InvalidState(
                "file is no longer in write mode".into(),
            )),
        }
    }

    /// Attach `scale` as a dimension scale of this dataset's `axis` —
    /// `H5DSattach_scale`, h5py's `ds.dims[axis].attach_scale(scale)`.
    ///
    /// Records the attachment in this dataset's `DIMENSION_LIST` and the
    /// scale's `REFERENCE_LIST`, and marks `scale` as a dimension scale if it
    /// is not one yet. An axis may carry several scales: each attach appends.
    /// Attaching a scale already on that axis changes nothing. Both datasets
    /// must belong to this file, in write mode; a scale cannot have scales of
    /// its own, a dataset that is a scale cannot have scales attached, and
    /// `axis` must be below the rank (a scalar dataset counts as rank 1).
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::create("scales.h5").unwrap();
    /// let data = file.new_dataset::<i32>().shape([2, 3]).create("data").unwrap();
    /// let x = file.new_dataset::<f64>().shape([3]).create("x").unwrap();
    /// x.set_scale(Some("x")).unwrap();
    /// data.attach_scale(1, &x).unwrap();
    /// ```
    pub fn attach_scale(&self, axis: usize, scale: &H5Dataset) -> Result<()> {
        let did = self.writer_index("attach_scale")?;
        let dsid = scale.writer_index("attach_scale")?;
        if !same_inner(&self.file_inner, &scale.file_inner) {
            return Err(Hdf5Error::InvalidState(
                "the dimension scale belongs to another file".into(),
            ));
        }
        let inner = borrow_inner(&self.file_inner)?;
        match &*inner {
            H5FileInner::Writer(writer) => Ok(writer.attach_dimension_scale(did, dsid, axis)?),
            _ => Err(Hdf5Error::InvalidState(
                "file is no longer in write mode".into(),
            )),
        }
    }

    /// This dataset's index in the writer's registry, or the error a
    /// write-only operation `what` reports on a read-mode handle.
    fn writer_index(&self, what: &str) -> Result<usize> {
        match &self.info {
            DatasetInfo::Writer { index, .. } => Ok(*index),
            DatasetInfo::Reader { .. } => {
                Err(self.refuse_write(format!("{what} is only available in write mode")))
            }
        }
    }

    /// Write region references over `targets` into elements
    /// `0..targets.len()` — h5py's `refs[i] = f['/target'].regionref[0:3]`.
    ///
    /// The dataset must have been created with
    /// [`region_references`](DatasetBuilder::region_references). Each target is
    /// the path of an existing *dataset*, starting at this one as in
    /// [`write_object_references`](Self::write_object_references), and a
    /// [`Selection`] over it, which
    /// must fit that dataset's extent — the rule `H5Rcreate` applies. What
    /// reaches the file is a global-heap object holding the target's object
    /// header address (assigned when the file is finalized) and the serialized
    /// selection. Elements left unwritten read back as null references.
    ///
    /// ```no_run
    /// # use rust_hdf5::{H5File, PointSelection, Selection};
    /// let file = H5File::create("regions.h5").unwrap();
    /// file.new_dataset::<i32>().shape([4, 6]).create("m").unwrap();
    /// let refs = file.new_dataset::<u64>()
    ///     .region_references()
    ///     .shape([1])
    ///     .create("refs")
    ///     .unwrap();
    /// let points = Selection::Points(PointSelection {
    ///     rank: 2,
    ///     points: vec![vec![0, 1], vec![3, 5]],
    /// });
    /// refs.write_region_references(&[("/m", points)]).unwrap();
    /// file.close().unwrap();
    /// ```
    pub fn write_region_references(&self, targets: &[(&str, Selection)]) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer { index, .. } => {
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        let paths = names_at_dataset(writer, *index, targets.iter().map(|t| t.0))?;
                        let targets: Vec<(&str, Selection)> = paths
                            .iter()
                            .zip(targets)
                            .map(|(path, (_, selection))| (path.as_str(), selection.clone()))
                            .collect();
                        writer.write_region_references(*index, 0, &targets)?;
                        Ok(())
                    }
                    _ => Err(Hdf5Error::InvalidState(
                        "file is no longer in write mode".into(),
                    )),
                }
            }
            DatasetInfo::Reader { .. } => Err(self.refuse_write("cannot write in read mode")),
        }
    }

    /// Write revised region references over `targets` into elements
    /// `0..targets.len()` — `H5Rcreate_region` plus `H5Dwrite` of an
    /// `H5T_STD_REF` dataset.
    ///
    /// The dataset must have been created with
    /// [`std_region_references`](DatasetBuilder::std_region_references) or one
    /// of its two siblings, which make the same datatype. Each target is the
    /// path of an existing *dataset*, starting at this one as in
    /// [`write_object_references`](Self::write_object_references), and a
    /// [`Selection`] over it, which must
    /// fit that dataset's extent. What reaches the file is a global-heap blob
    /// holding the target's object header address (assigned when the file is
    /// finalized) and the serialized selection, and an element carrying the
    /// blob's id and its byte count. Elements left unwritten read back as null
    /// references.
    pub fn write_std_region_references(&self, targets: &[(&str, Selection)]) -> Result<()> {
        let targets: Vec<(&str, ReferenceTarget)> = targets
            .iter()
            .map(|(path, selection)| (*path, ReferenceTarget::Region(selection.clone())))
            .collect();
        self.write_revised_references(&targets)
    }

    /// Write attribute references naming `targets` into elements
    /// `0..targets.len()` — `H5Rcreate_attr` plus `H5Dwrite` of an
    /// `H5T_STD_REF` dataset.
    ///
    /// Each target is the path of an existing object, starting at this
    /// dataset as in [`write_object_references`](Self::write_object_references)
    /// — a dataset, a group, or
    /// `/` for the root group — and the name of an attribute it already
    /// carries. There is no pre-1.12 form of this reference kind, so the
    /// dataset must have been created with
    /// [`attribute_references`](DatasetBuilder::attribute_references) or one of
    /// its two siblings. Elements left unwritten read back as null references.
    pub fn write_attribute_references(&self, targets: &[(&str, &str)]) -> Result<()> {
        let targets: Vec<(&str, ReferenceTarget)> = targets
            .iter()
            .map(|(path, name)| (*path, ReferenceTarget::Attribute((*name).to_string())))
            .collect();
        self.write_revised_references(&targets)
    }

    /// Store `targets` as 1.12 reference elements, whatever mix of kinds they
    /// are: the one path both revised-reference writers take. Each path
    /// starts at this dataset ([`names_at_dataset`]).
    fn write_revised_references(&self, targets: &[(&str, ReferenceTarget)]) -> Result<()> {
        match &self.info {
            DatasetInfo::Writer { index, .. } => {
                let inner = borrow_inner(&self.file_inner)?;
                match &*inner {
                    H5FileInner::Writer(writer) => {
                        let paths = names_at_dataset(writer, *index, targets.iter().map(|t| t.0))?;
                        let targets: Vec<(&str, ReferenceTarget)> = paths
                            .iter()
                            .zip(targets)
                            .map(|(path, (_, target))| (path.as_str(), target.clone()))
                            .collect();
                        writer.write_revised_references(*index, 0, &targets)?;
                        Ok(())
                    }
                    _ => Err(Hdf5Error::InvalidState(
                        "file is no longer in write mode".into(),
                    )),
                }
            }
            DatasetInfo::Reader { .. } => Err(self.refuse_write("cannot write in read mode")),
        }
    }

    /// Read a reference dataset's elements, each resolved to the object it
    /// names.
    ///
    /// Every reference kind is read: the pre-1.12 pair h5py writes —
    /// `Reference` (an object header address) and `RegionReference` (a heap id
    /// whose heap object holds the target plus a serialized selection) — and
    /// the 1.12 `H5T_STD_REF` trio, `H5R_OBJECT2`, `H5R_DATASET_REGION2` and
    /// `H5R_ATTR`. An object reference comes back as [`Reference::Object`]
    /// carrying the target's path, a region reference as
    /// [`Reference::Region`], whose [`bounds`](Reference::bounds) is the
    /// selection's bounding box — libhdf5's `H5Sget_select_bounds` — and an
    /// attribute reference as [`Reference::Attr`], which adds the attribute's
    /// name.
    ///
    /// A 1.12 reference written into a file other than its target's carries
    /// that file's name, and [`Reference::file`] reports it; the path is then
    /// a path inside that file, resolved by opening it under the name the
    /// reference carries, and `None` when nothing is there.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open("refs.h5").unwrap();
    /// for r in file.dataset("refs").unwrap().read_references().unwrap() {
    ///     println!("{:?} {:?}", r.path(), r.bounds());
    /// }
    /// ```
    pub fn read_references(&self) -> Result<Vec<Reference>> {
        self.read_with(|reader, name| Ok(reader.read_references(name)?))
    }

    /// Read a string dataset, fixed-width or variable-length, as one `String`
    /// per element.
    ///
    /// The width of a `FixedString` dataset is whatever the file says, so a
    /// 24-byte label column and a 100-byte one are read by the same call. The
    /// padding rule the datatype declares decides where each element ends —
    /// null-terminated (0), null-padded (1) or space-padded (2) — and its
    /// character set decides how the remaining bytes are decoded: ASCII (0)
    /// requires 7-bit bytes, UTF-8 (1) requires valid UTF-8. An element that
    /// violates either is an error naming the element, not a silent
    /// substitution; [`read_strings_lossy`](Self::read_strings_lossy) is the
    /// call that accepts such a file, replacing what it cannot decode.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open("labels.h5").unwrap();
    /// let labels = file.dataset("names").unwrap().read_strings().unwrap();
    /// ```
    pub fn read_strings(&self) -> Result<Vec<String>> {
        self.read_strings_inner(false, None)
    }

    /// [`read_strings`](Self::read_strings) of the elements a hyperslab
    /// selects, in row-major order — h5py's `ds.asstr()[a:b, c:d]`.
    ///
    /// `starts[d]` is the first index along dimension `d` and `counts[d]`
    /// how many, as in [`read_slice`](Self::read_slice); only the chunks and
    /// global heap objects the selection reaches are read.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open("labels.h5").unwrap();
    /// // Python: ds.asstr()[1:3, 2:5]
    /// let block = file.dataset("grid").unwrap().read_strings_slice(&[1, 2], &[2, 3]).unwrap();
    /// ```
    pub fn read_strings_slice(&self, starts: &[u64], counts: &[u64]) -> Result<Vec<String>> {
        self.read_strings_inner(false, Some((starts, counts)))
    }

    /// [`read_strings`](Self::read_strings), but bytes that do not decode
    /// under the dataset's character set become U+FFFD instead of an error.
    ///
    /// Producers do mislabel the character set — a file that declares ASCII
    /// while storing Latin-1 or UTF-8 bytes reads here and not there.
    pub fn read_strings_lossy(&self) -> Result<Vec<String>> {
        self.read_strings_inner(true, None)
    }

    fn read_strings_inner(
        &self,
        lossy: bool,
        slab: Option<(&[u64], &[u64])>,
    ) -> Result<Vec<String>> {
        self.read_with(|reader, name| {
            let found = reader.locate(name)?;
            let view = found.read_view()?;
            if let Some((starts, counts)) = slab {
                check_hyperslab(view.dims(found.info()), starts, counts)?;
            }
            decode_strings(
                &found.info().datatype,
                lossy,
                "datasets",
                || {
                    Ok(match slab {
                        None => found.read_vlen_objects(&view)?,
                        Some((starts, counts)) => {
                            found.read_vlen_objects_slice(&view, starts, counts)?
                        }
                    })
                },
                || {
                    Ok(match slab {
                        None => found.read_raw(&view)?,
                        Some((starts, counts)) => found.read_slice(&view, starts, counts)?,
                    })
                },
            )
        })
    }

    /// Read the entire dataset as a typed vector.
    ///
    /// The raw bytes are read from the file and reinterpreted as `T`. The
    /// caller must ensure that `T` matches the datatype used when the dataset
    /// was written.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `T::element_size()` is not `size_of::<T>()`, or that is not the
    ///   dataset's element size.
    /// - The raw data size is not a multiple of `size_of::<T>()`.
    pub fn read_raw<T: H5Type>(&self) -> Result<Vec<T>> {
        let width = element_width::<T>()?;
        let element_size = self.element_size();
        if width != element_size {
            return Err(Hdf5Error::TypeMismatch(format!(
                "read type has element size {width} but dataset has element size {element_size}",
            )));
        }
        self.read_with(|reader, name| {
            let found = reader.locate(name)?;
            let info = found.info();
            let datatype = &info.datatype;
            let view = found.read_view()?;
            let total =
                crate::format::bytes::to_usize(Hdf5Reader::raw_size_of(info, view.dims(info)))?;
            if !total.is_multiple_of(width) {
                return Err(Hdf5Error::TypeMismatch(format!(
                    "raw data size {total} is not a multiple of element size {}",
                    width,
                )));
            }

            // The image is read into the vector this returns, so the
            // bytes are touched once rather than being zeroed, read, and
            // then copied into a second buffer of the same size.
            read_image_into_new(total / width, |image| {
                read_host_image(image, datatype, width, ReadDst::Fresh, |buf, dst| {
                    Ok(found.read_raw_into(&view, buf, dst)?)
                })
            })
        })
    }

    /// View the entire dataset as `&[T]` pointing straight into the file's
    /// memory map — no read, no copy, no allocation.
    ///
    /// The returned [`MappedView<T>`](crate::MappedView) dereferences to
    /// `&[T]` holding exactly what [`read_raw`](Self::read_raw) would have
    /// returned, bit for bit.
    ///
    /// # When it works
    ///
    /// The file must be open read-only and mapped (which a read-only open
    /// does whenever the OS allows), the dataset's raw data must be one
    /// contiguous stretch of that file, and its stored elements must already
    /// be the host image of a `T` — same width, host byte order, significant
    /// bits filling the element. That is the ordinary case for an
    /// uncompressed, non-chunked numeric dataset written by either this crate
    /// or libhdf5.
    ///
    /// # When it refuses
    ///
    /// Zero-copy is a contract, not an optimization: when the bytes cannot be
    /// handed over as they lie, this returns
    /// [`Hdf5Error::NotViewable`] naming the
    /// reason and never quietly falls back to copying. Every
    /// [`ViewRefusal`](crate::ViewRefusal) is a case where
    /// [`read_raw`](Self::read_raw) still works: the file is not mapped (an
    /// open that holds no shared lock never maps), the layout is chunked,
    /// compact, virtual, or external, no storage is
    /// allocated (the dataset reads as its fill value), `T` is the wrong
    /// width, the stored elements need a byte-order swap or bit unpacking,
    /// or the data lands at an offset `T`'s alignment does not permit. An
    /// image past the end of allocation is an error here as it is for
    /// `read_raw`.
    ///
    /// # Snapshot semantics
    ///
    /// The view owns a share of the map rather than borrowing the file
    /// handle, so it stays readable after the dataset and the file are
    /// dropped, and after a SWMR refresh has retaken the map — a live view
    /// keeps showing the file as it was when *its* map was taken, while the
    /// refreshed handle reads the new one. Nothing about a view is
    /// invalidated by anything this process does. The share carries the
    /// shared file lock the map was taken under, so for as long as any view
    /// is alive a writer that honours locks cannot open the file, whether or
    /// not the reader that took the map is still open.
    ///
    /// # Truncation
    ///
    /// The pages are the file's own. Another process writing the file in
    /// place is seen through the view, and one *truncating* it under the map
    /// faults with `SIGBUS` on the pages that went away. The shared lock the
    /// view keeps is what stands between the map and such a writer; one that
    /// waives locks ([`FileLocking::Disabled`](crate::FileLocking::Disabled),
    /// or a filesystem without them) is outside what any guard inside this
    /// process can see.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open("data.h5")?;
    /// let ds = file.dataset("matrix")?;
    /// let view = ds.read_mapped::<f64>()?;
    /// let total: f64 = view.iter().sum();
    /// # Ok::<(), rust_hdf5::Hdf5Error>(())
    /// ```
    #[cfg(feature = "mmap")]
    pub fn read_mapped<T: H5Type>(&self) -> Result<crate::mapped::MappedView<T>> {
        self.mapped_view(crate::mapped::ViewRange::Whole)
    }

    /// View a contiguous sub-range of the dataset as `&[T]` pointing straight
    /// into the file's memory map.
    ///
    /// `starts` and `counts` name the same N-dimensional selection
    /// [`read_slice`](Self::read_slice) takes, and the view holds exactly what
    /// that call would have returned — but only when the selection is one
    /// contiguous run of the stored image: a trailing group of dimensions
    /// taken whole, the dimension before it taken as one span, and a single
    /// index along every dimension before that. Anything else steps over
    /// elements a single slice cannot skip, and is refused with
    /// [`ViewRefusal::Range`](crate::ViewRefusal::Range) rather than gathered
    /// into a copy.
    ///
    /// Everything [`read_mapped`](Self::read_mapped) documents about when a
    /// dataset can be viewed, snapshot semantics, and truncation applies here
    /// unchanged.
    #[cfg(feature = "mmap")]
    pub fn read_mapped_slice<T: H5Type>(
        &self,
        starts: &[u64],
        counts: &[u64],
    ) -> Result<crate::mapped::MappedView<T>> {
        self.mapped_view(crate::mapped::ViewRange::Slab { starts, counts })
    }

    /// The one route from a dataset handle to the file's map: ask the reader
    /// that owns the dataset for the facts, and hand them to
    /// [`crate::mapped::view`], which is the only thing that can turn them
    /// into a view.
    #[cfg(feature = "mmap")]
    fn mapped_view<T: H5Type>(
        &self,
        range: crate::mapped::ViewRange<'_>,
    ) -> Result<crate::mapped::MappedView<T>> {
        self.read_with(|reader, name| {
            let src = reader.dataset_view_source(name)?;
            crate::mapped::view::<T>(&src, range)
        })
    }

    /// Read the raw byte image of a dataset without an `H5Type` carrier.
    ///
    /// The counterpart to [`write_raw_bytes`](Self::write_raw_bytes): returns
    /// the element bytes verbatim regardless of the on-disk element type, so a
    /// runtime [`CompoundType`](crate::types::CompoundType) whose records have
    /// no matching Rust primitive can be read back and decoded by the caller.
    pub fn read_raw_bytes(&self) -> Result<Vec<u8>> {
        self.read_with(|reader, name| Ok(reader.read_dataset_raw(name)?))
    }

    /// Read a numeric dataset as `T`, converting each element from the
    /// on-disk datatype.
    ///
    /// Unlike [`read_raw`](Self::read_raw), which requires `T`'s size to match
    /// the stored element size exactly, this inspects the dataset's datatype
    /// message — class, signedness, byte order, width — and converts per
    /// element:
    ///
    /// - integer → integer: checked; a stored value that does not fit in `T`
    ///   is an error naming the element index and value, never a silent wrap.
    /// - `f32` source → `f64`: exact widening.
    /// - `f64` source → `f32`, float → integer, and integer → float are
    ///   rejected as [`TypeMismatch`](Hdf5Error::TypeMismatch).
    ///
    /// Big-endian sources are decoded according to the datatype's byte order,
    /// which [`read_raw`](Self::read_raw)'s size-only check would misread.
    ///
    /// A virtual dataset read as a `T` that holds every value of its datatype
    /// converts each source straight to `T`, as `H5Dread` does, so a source
    /// value its datatype cannot hold reads whole.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open("data.h5").unwrap();
    /// let ds = file.dataset("counts").unwrap(); // stored as e.g. i16
    /// let counts = ds.read_numeric_as::<i64>().unwrap();
    /// ```
    pub fn read_numeric_as<T: ReadNumeric>(&self) -> Result<Vec<T>> {
        self.read_with(|reader, name| {
            let found = reader.locate(name)?;
            let info = found.info();
            let kind = numeric::classify(&info.datatype)?;
            let view = found.read_view()?;
            let dims = view.dims(info);
            if let Some((kind, mem)) = numeric::memory_type::<T>(info, kind) {
                let bytes =
                    crate::format::bytes::to_usize(Hdf5Reader::raw_size_as(info, dims, &mem))?;
                return numeric::read(kind, bytes, |image| {
                    Ok(found.read_raw_into_as(&view, &mem, image)?)
                });
            }
            let bytes = crate::format::bytes::to_usize(Hdf5Reader::raw_size_of(info, dims))?;
            numeric::read(kind, bytes, |image| {
                Ok(found.read_raw_into(&view, image, ReadDst::Fresh)?)
            })
        })
    }

    /// Read a slice (hyperslab) of a numeric dataset as `T`, with the same
    /// per-element datatype conversion as
    /// [`read_numeric_as`](Self::read_numeric_as).
    ///
    /// `starts` and `counts` define the N-dimensional selection exactly as in
    /// [`read_slice`](Self::read_slice).
    pub fn read_numeric_slice_as<T: ReadNumeric>(
        &self,
        starts: &[u64],
        counts: &[u64],
    ) -> Result<Vec<T>> {
        let starts_u64: Vec<u64> = starts.to_vec();
        let counts_u64: Vec<u64> = counts.to_vec();
        self.read_with(|reader, name| {
            let found = reader.locate(name)?;
            let info = found.info();
            let kind = numeric::classify(&info.datatype)?;
            let view = found.read_view()?;
            // bounds before sizing, as in `read_slice`
            check_hyperslab(view.dims(info), &starts_u64, &counts_u64)?;
            let mem = numeric::memory_type::<T>(info, kind);
            let kind = mem.as_ref().map_or(kind, |&(kind, _)| kind);
            let bytes = element_count(&counts_u64, "selection")?
                .checked_mul(kind.element_size())
                .ok_or_else(|| {
                    Hdf5Error::InvalidState(format!(
                        "selection {counts_u64:?} has more bytes than usize"
                    ))
                })?;
            numeric::read(kind, bytes, |image| {
                match &mem {
                    Some((_, mem)) => {
                        found.read_slice_into_as(&view, &starts_u64, &counts_u64, mem, image)?
                    }
                    None => found.read_slice_into(
                        &view,
                        &starts_u64,
                        &counts_u64,
                        image,
                        ReadDst::Fresh,
                    )?,
                }
                Ok(())
            })
        })
    }

    /// Read the whole dataset into a caller-provided buffer, with no allocation.
    ///
    /// `out` must have exactly `product(dims)` elements (the dataset's element
    /// count) and `size_of::<T>()`, which `T::element_size()` must equal, must
    /// match the dataset's on-disk element size, otherwise an error is returned
    /// and `out` is left unspecified. The zero-copy counterpart of
    /// [`read_raw`](Self::read_raw): the bytes are read
    /// straight into `out` rather than into a fresh `Vec`, so a pinned /
    /// page-locked host buffer can be filled in one pass and DMA'd to a GPU
    /// without the extra staging copy a `read_raw` + copy-into-pinned would
    /// incur. Works for every layout (contiguous, compact, and chunked under
    /// any index); for chunked data each decoded chunk is scattered directly
    /// into `out`.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open("data.h5").unwrap();
    /// let ds = file.dataset("frames").unwrap();
    /// let n = usize::try_from(ds.shape().unwrap().iter().product::<u64>()).unwrap();
    /// let mut buf = vec![0u16; n];           // or a pinned host allocation
    /// ds.read_raw_into(&mut buf).unwrap();
    /// ```
    pub fn read_raw_into<T: H5Type>(&self, out: &mut [T]) -> Result<()> {
        let width = element_width::<T>()?;
        let element_size = self.element_size();
        if width != element_size {
            return Err(Hdf5Error::TypeMismatch(format!(
                "read type has element size {width} but dataset has element size {element_size}",
            )));
        }
        // Safety: any `size_of::<T>()` bytes are a valid `T` (`H5Type`'s
        // contract), so whatever the read stores leaves `out` valid. The
        // view is `out`'s own extent and borrows it exclusively for this call.
        let byte_len = size_of_val(out);
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut MaybeUninit<u8>, byte_len)
        };
        self.read_with(|reader, name| {
            let found = reader.locate(name)?;
            let view = found.read_view()?;
            read_host_image(
                bytes,
                &found.info().datatype,
                width,
                ReadDst::Reused,
                |buf, dst| Ok(found.read_raw_into(&view, buf, dst)?),
            )
        })
    }

    /// Read a hyperslab into a caller-provided buffer, with no allocation.
    ///
    /// `out` must have exactly `product(counts)` elements and
    /// `size_of::<T>()`, which `T::element_size()` must equal, must match the
    /// dataset's element size. The zero-copy counterpart of
    /// [`read_slice`](Self::read_slice) and the slice analogue of
    /// [`read_raw_into`](Self::read_raw_into): only chunks overlapping the
    /// selection are read, and the selected bytes land directly in `out` — the
    /// entry point for reading one frame / block straight into a pinned host
    /// buffer for an H2D transfer.
    ///
    /// ```no_run
    /// # use rust_hdf5::H5File;
    /// let file = H5File::open("vol.h5").unwrap();
    /// let ds = file.dataset("vol").unwrap();   // shape [nz, ny, nx]
    /// let shape = ds.shape().unwrap();
    /// let (ny, nx) = (shape[1], shape[2]);
    /// let mut frame = vec![0f32; usize::try_from(ny * nx).unwrap()]; // or a pinned host allocation
    /// ds.read_slice_into(&mut frame, &[5, 0, 0], &[1, ny, nx]).unwrap();
    /// ```
    pub fn read_slice_into<T: H5Type>(
        &self,
        out: &mut [T],
        starts: &[u64],
        counts: &[u64],
    ) -> Result<()> {
        let width = element_width::<T>()?;
        let element_size = self.element_size();
        if width != element_size {
            return Err(Hdf5Error::TypeMismatch(format!(
                "read type has element size {width} but dataset has element size {element_size}",
            )));
        }
        let starts_u64: Vec<u64> = starts.to_vec();
        let counts_u64: Vec<u64> = counts.to_vec();
        // Safety: as `read_raw_into`'s.
        let byte_len = size_of_val(out);
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut MaybeUninit<u8>, byte_len)
        };
        self.read_with(|reader, name| {
            let found = reader.locate(name)?;
            let view = found.read_view()?;
            read_host_image(
                bytes,
                &found.info().datatype,
                width,
                ReadDst::Reused,
                |buf, dst| Ok(found.read_slice_into(&view, &starts_u64, &counts_u64, buf, dst)?),
            )
        })
    }
}

// ---------------------------------------------------------------------------
// Datatype-aware numeric conversion (read_numeric_as)
// ---------------------------------------------------------------------------

/// Marker trait for the Rust types [`H5Dataset::read_numeric_as`] can convert
/// into: the integer primitives (checked, never wrapping) plus `f32`/`f64`
/// (widening only).
///
/// Sealed — the conversion policy is part of the library contract, so the
/// trait cannot be implemented outside this crate.
pub trait ReadNumeric: numeric::Sealed {}
impl<T: numeric::Sealed> ReadNumeric for T {}

pub(crate) mod numeric {
    //! Per-element decode + checked conversion for `read_numeric_as` (and the
    //! attribute counterpart `H5Attribute::read_numeric_as`).

    use crate::error::{Hdf5Error, Result};
    use crate::format::float_conv::{self, FloatFields};
    use crate::format::messages::datatype::{BitPad, ByteOrder, DatatypeMessage, IeeeFormat};
    use crate::format::nbit_scaleoffset::{
        byte_swapped, native_float, native_float_type, Conversion, IntLayout,
    };
    use crate::io::reader::{read_image_into_new, read_image_into_new_unchecked};
    use std::mem::MaybeUninit;

    /// The on-disk element shape `classify` accepted.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum SourceKind {
        Int {
            size: usize,
            signed: bool,
            byte_order: ByteOrder,
        },
        /// The native float of its size (little-endian), which libhdf5
        /// converts to another by a hard cast, or one differing from it in
        /// byte order alone (big-endian), which libhdf5 swaps into the
        /// native float of its size (`H5T__conv_order`) and converts to
        /// another by `H5T__conv_f_f`.
        F16(ByteOrder),
        F32(ByteOrder),
        F64(ByteOrder),
        /// Any other float of at most 8 bytes (a VAX one of 4 or 8),
        /// converted as `H5T__conv_f_f` converts it.
        Soft(FloatFields, ByteOrder),
    }

    impl SourceKind {
        pub fn element_size(self) -> usize {
            match self {
                SourceKind::Int { size, .. } => size,
                SourceKind::F16(_) => 2,
                SourceKind::F32(_) => 4,
                SourceKind::F64(_) => 8,
                SourceKind::Soft(fields, _) => fields.size as usize,
            }
        }
    }

    /// Widen an IEEE 754 binary16 bit pattern to `f32`, which represents every
    /// half — including subnormals, infinities and NaN payloads — exactly.
    ///
    /// Rust has no stable `f16` to convert through.
    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits >> 15);
        let exponent = u32::from((bits >> 10) & 0x1f);
        let mantissa = u32::from(bits & 0x03ff);
        if exponent == 0 {
            // Zero and subnormals: the value is mantissa * 2^-24, which is a
            // normal f32 for every mantissa, so the multiply is exact. Going
            // through the sign separately keeps -0.0.
            let magnitude = mantissa as f32 * (1.0 / 16_777_216.0);
            return if sign == 1 { -magnitude } else { magnitude };
        }
        let out = if exponent == 0x1f {
            // Infinity and NaN; shifting the mantissa maps the quiet bit onto
            // f32's quiet bit and preserves the rest of the payload, and a
            // NaN is made quiet, as libhdf5's hard cast makes it.
            let quiet = if mantissa == 0 { 0 } else { 0x0040_0000 };
            (sign << 31) | 0x7f80_0000 | quiet | (mantissa << 13)
        } else {
            // Normal: rebias the exponent (127 - 15) and left-align the
            // mantissa.
            (sign << 31) | ((exponent + 112) << 23) | (mantissa << 13)
        };
        f32::from_bits(out)
    }

    /// Map a datatype message to a supported numeric source shape.
    ///
    /// The shape is that of an element after the post-filter conversion
    /// ([`apply_datatype_conversion`]), which leaves every integer — a
    /// fixed-point integer, a bit field or an enum over either, whatever its
    /// precision and bit offset — as the full-width value of its stored size. Accepts such
    /// integers of 1/2/4/8 bytes and IEEE binary32/binary64 floats;
    /// everything else is a `TypeMismatch` naming what was found.
    ///
    /// [`apply_datatype_conversion`]: crate::format::nbit_scaleoffset::apply_datatype_conversion
    pub fn classify(dt: &DatatypeMessage) -> Result<SourceKind> {
        if let Some(IntLayout {
            size,
            byte_order,
            signed,
            ..
        }) = IntLayout::of(dt)
        {
            if !matches!(size, 1 | 2 | 4 | 8) {
                return Err(Hdf5Error::TypeMismatch(format!(
                    "integer datatype '{dt}' of {size} bytes is not a standard width",
                )));
            }
            return Ok(SourceKind::Int {
                size,
                signed,
                byte_order,
            });
        }
        let native_or_swapped = dt.ieee_format().filter(|&format| {
            native_float(dt).is_some() || byte_swapped(dt, &native_float_type(format)).is_some()
        });
        match *dt {
            DatatypeMessage::FloatingPoint {
                size,
                byte_order,
                exponent_size,
                mantissa_size,
                ..
            } => match (native_or_swapped, FloatFields::of(dt)) {
                (Some(IeeeFormat::Binary16), _) => Ok(SourceKind::F16(byte_order)),
                (Some(IeeeFormat::Binary32), _) => Ok(SourceKind::F32(byte_order)),
                (Some(IeeeFormat::Binary64), _) => Ok(SourceKind::F64(byte_order)),
                (None, Some(_)) if byte_order == ByteOrder::Vax && !matches!(size, 4 | 8) => {
                    Err(Hdf5Error::TypeMismatch(format!(
                        "VAX floating-point datatype of {size} bytes is not a width this crate \
                         reads",
                    )))
                }
                (None, Some(fields)) => Ok(SourceKind::Soft(fields, byte_order)),
                (None, None) => Err(Hdf5Error::TypeMismatch(format!(
                    "floating-point datatype (size {size}, exponent {exponent_size} bits, \
                     mantissa {mantissa_size} bits) is wider than the 8 bytes this crate converts",
                ))),
            },
            ref other => Err(Hdf5Error::TypeMismatch(format!(
                "dataset datatype '{other}' is not numeric",
            ))),
        }
    }

    /// Decode and convert every element of `raw` into `T`.
    ///
    /// One loop per source width and lane type, so an element is a
    /// fixed-size load, a sign extension and a range check, and the
    /// `TypeMismatch` for an element that does not fit is built only when
    /// one is found. An empty input converts to an empty vector whatever
    /// the classes.
    pub fn convert<T: Sealed>(kind: SourceKind, raw: &[u8]) -> Result<Vec<T>> {
        let mut out = vec![T::default(); elements(kind, raw.len())?];
        match kind {
            SourceKind::Int {
                size,
                signed,
                byte_order,
            } => {
                let le = byte_order == ByteOrder::LittleEndian;
                match (size, signed) {
                    (1, true) => ints::<1, i64, T>(raw, le, &mut out),
                    (1, false) => ints::<1, u64, T>(raw, le, &mut out),
                    (2, true) => ints::<2, i64, T>(raw, le, &mut out),
                    (2, false) => ints::<2, u64, T>(raw, le, &mut out),
                    (4, true) => ints::<4, i64, T>(raw, le, &mut out),
                    (4, false) => ints::<4, u64, T>(raw, le, &mut out),
                    (8, true) => ints::<8, i64, T>(raw, le, &mut out),
                    (8, false) => ints::<8, u64, T>(raw, le, &mut out),
                    _ => unreachable!("classify admits 1-, 2-, 4- and 8-byte integers only"),
                }
            }
            SourceKind::F16(ByteOrder::LittleEndian) => {
                floats::<2, T>(raw, ByteOrder::LittleEndian, &mut out, |b| {
                    T::from_f32(f16_bits_to_f32(u16::from_le_bytes(b)))
                })
            }
            SourceKind::F32(order)
                if order == ByteOrder::LittleEndian
                    || T::NATIVE == Some(SourceKind::F32(ByteOrder::LittleEndian)) =>
            {
                floats::<4, T>(raw, order, &mut out, |b| T::from_f32(f32::from_le_bytes(b)))
            }
            SourceKind::F64(order)
                if order == ByteOrder::LittleEndian
                    || T::NATIVE == Some(SourceKind::F64(ByteOrder::LittleEndian)) =>
            {
                floats::<8, T>(raw, order, &mut out, |b| T::from_f64(f64::from_le_bytes(b)))
            }
            SourceKind::F16(order) => soft(raw, &FloatFields::BINARY16, order, &mut out),
            SourceKind::F32(order) => soft(raw, &FloatFields::BINARY32, order, &mut out),
            SourceKind::F64(order) => soft(raw, &FloatFields::BINARY64, order, &mut out),
            SourceKind::Soft(fields, order) => soft(raw, &fields, order, &mut out),
        }?;
        Ok(out)
    }

    /// The float elements of `raw`, of layout `fields`, converted to `T` as
    /// `H5T__conv_f_f` converts them.
    fn soft<T: Sealed>(
        raw: &[u8],
        fields: &FloatFields,
        order: ByteOrder,
        out: &mut [T],
    ) -> Result<()> {
        let chunks = raw.chunks_exact(fields.size as usize);
        for (index, (o, e)) in out.iter_mut().zip(chunks).enumerate() {
            *o = T::from_float_bits(float_conv::load(e, order), fields, index)?;
        }
        Ok(())
    }

    /// The integer elements of `raw`, `N` bytes each, through lane `L`.
    fn ints<const N: usize, L: IntLane, T: Sealed>(
        raw: &[u8],
        le: bool,
        out: &mut [T],
    ) -> Result<()> {
        let (chunks, _) = raw.as_chunks::<N>();
        for (index, (o, &chunk)) in out.iter_mut().zip(chunks).enumerate() {
            let mut bytes = chunk;
            if !le {
                bytes.reverse();
            }
            *o = L::load(bytes).into_target(index)?;
        }
        Ok(())
    }

    /// The float elements of `raw`, `N` bytes each, `decode` taking each
    /// one's little-endian bytes.
    fn floats<const N: usize, T: Sealed>(
        raw: &[u8],
        order: ByteOrder,
        out: &mut [T],
        decode: impl Fn([u8; N]) -> Result<T>,
    ) -> Result<()> {
        let (chunks, _) = raw.as_chunks::<N>();
        for (o, &chunk) in out.iter_mut().zip(chunks) {
            let mut bytes = chunk;
            if order == ByteOrder::BigEndian {
                bytes.reverse();
            }
            *o = decode(bytes)?;
        }
        Ok(())
    }

    /// The lane an integer source decodes to: `i64` for a signed source,
    /// `u64` for an unsigned one, so every standard width — u64::MAX
    /// included — is held without loss.
    pub trait IntLane: Copy {
        /// The value of an element's little-endian `bytes`, `N` in 1..=8.
        fn load<const N: usize>(bytes: [u8; N]) -> Self;
        fn into_target<T: Sealed>(self, index: usize) -> Result<T>;
    }

    impl IntLane for u64 {
        fn load<const N: usize>(bytes: [u8; N]) -> Self {
            let mut padded = [0u8; 8];
            padded[..N].copy_from_slice(&bytes);
            u64::from_le_bytes(padded)
        }
        fn into_target<T: Sealed>(self, index: usize) -> Result<T> {
            T::from_u64(self, index)
        }
    }

    impl IntLane for i64 {
        fn load<const N: usize>(bytes: [u8; N]) -> Self {
            // Arithmetic right shift sign-extends the low `N` bytes.
            let shift = 64 - 8 * N as u32;
            ((u64::load(bytes) << shift) as i64) >> shift
        }
        fn into_target<T: Sealed>(self, index: usize) -> Result<T> {
            T::from_i64(self, index)
        }
    }

    /// The memory type a typed read of the virtual dataset `info`, of
    /// element shape `kind`, reads in as `T`: `T`'s own, so that each source
    /// converts once, straight to it, as `H5D__virtual_read_one_src` converts
    /// it (H5Dvirtual.c:3298 at eeba6ab8), where `T` takes every value of
    /// `kind` unchecked and libhdf5 converts the virtual datatype to it.
    /// Otherwise (`None`) the read converts the virtual datatype's values,
    /// checked one by one; a dataset of any other layout converts its one
    /// stored image so.
    pub fn memory_type<T: Sealed>(
        info: &crate::io::reader::DatasetReadInfo,
        kind: SourceKind,
    ) -> Option<(SourceKind, DatatypeMessage)> {
        use crate::format::messages::data_layout::DataLayoutMessage;
        if !matches!(info.layout, DataLayoutMessage::Virtual { .. }) {
            return None;
        }
        let unchecked = match kind {
            SourceKind::Int {
                size, signed: true, ..
            } => {
                let max = i64::MAX >> (64 - 8 * size);
                T::from_i64(-max - 1, 0).is_ok() && T::from_i64(max, 0).is_ok()
            }
            SourceKind::Int {
                size,
                signed: false,
                ..
            } => T::from_u64(u64::MAX >> (64 - 8 * size), 0).is_ok(),
            SourceKind::F16(_) | SourceKind::F32(_) => T::from_f32(0.0).is_ok(),
            SourceKind::F64(_) => T::from_f64(0.0).is_ok(),
            SourceKind::Soft(fields, _) => T::from_float_bits(0, &fields, 0).is_ok(),
        };
        let native = T::NATIVE.filter(|_| unchecked)?;
        let mem = match native {
            SourceKind::Int { size, signed, .. } => DatatypeMessage::FixedPoint {
                size: size as u32,
                byte_order: ByteOrder::LittleEndian,
                signed,
                bit_offset: 0,
                bit_precision: 8 * size as u16,
                lsb_pad: BitPad::Zero,
                msb_pad: BitPad::Zero,
            },
            SourceKind::F32(_) => DatatypeMessage::f32_type(),
            SourceKind::F64(_) => DatatypeMessage::f64_type(),
            SourceKind::F16(_) | SourceKind::Soft(..) => return None,
        };
        Conversion::between(&info.datatype, &mem)
            .is_ok()
            .then_some((native, mem))
    }

    /// Read a `kind` image of `bytes` bytes through `define`, which must
    /// define every byte of the buffer it is handed, as `T`. A source stored
    /// as `T` itself is read straight into the result, unconverted.
    pub fn read<T, F>(kind: SourceKind, bytes: usize, define: F) -> Result<Vec<T>>
    where
        T: Sealed,
        F: FnOnce(&mut [MaybeUninit<u8>]) -> Result<()>,
    {
        let count = elements(kind, bytes)?;
        if T::NATIVE == Some(kind) {
            // Safety: `NATIVE` names a source only for the primitive integers
            // and floats, every bit pattern of which is a value.
            return unsafe { read_image_into_new_unchecked(count, define) };
        }
        convert(kind, &read_image_into_new::<u8, _, _>(bytes, define)?)
    }

    fn elements(kind: SourceKind, bytes: usize) -> Result<usize> {
        let size = kind.element_size();
        if !bytes.is_multiple_of(size) {
            return Err(Hdf5Error::TypeMismatch(format!(
                "raw data size {bytes} is not a multiple of element size {size}",
            )));
        }
        Ok(bytes / size)
    }

    /// The sealed half of `ReadNumeric`: how one source element becomes a
    /// `Self`, or a `TypeMismatch` explaining why it cannot. `index` is the
    /// element's position, for the message.
    pub trait Sealed: Copy + Default {
        /// The source whose elements are this type's own host bytes (the
        /// crate builds for little-endian hosts only), if any; `read` fills
        /// the result with such a source's bytes as they are.
        const NATIVE: Option<SourceKind>;
        fn from_i64(v: i64, index: usize) -> Result<Self>;
        fn from_u64(v: u64, index: usize) -> Result<Self>;
        fn from_f32(v: f32) -> Result<Self>;
        fn from_f64(v: f64) -> Result<Self>;
        /// A float of layout `fields` no Rust float shares, its `bits` taken
        /// little-endian, converted to `Self` as `H5T__conv_f_f` does.
        fn from_float_bits(bits: u64, fields: &FloatFields, index: usize) -> Result<Self>;
    }

    macro_rules! int_targets {
        ($($t:ty),* $(,)?) => {$(
            impl Sealed for $t {
                const NATIVE: Option<SourceKind> = Some(SourceKind::Int {
                    size: size_of::<$t>(),
                    signed: <$t>::MIN != 0,
                    byte_order: ByteOrder::LittleEndian,
                });
                fn from_i64(v: i64, index: usize) -> Result<Self> {
                    <$t>::try_from(v).map_err(|_| int_overflow::<$t>(v, index))
                }
                fn from_u64(v: u64, index: usize) -> Result<Self> {
                    <$t>::try_from(v).map_err(|_| int_overflow::<$t>(v, index))
                }
                fn from_f32(_: f32) -> Result<Self> {
                    Err(float_as_int::<$t>())
                }
                fn from_f64(_: f64) -> Result<Self> {
                    Err(float_as_int::<$t>())
                }
                fn from_float_bits(_: u64, _: &FloatFields, _: usize) -> Result<Self> {
                    Err(float_as_int::<$t>())
                }
            }
        )*};
    }
    int_targets!(i8, i16, i32, i64, u8, u16, u32, u64);

    // Not in the macro: `i128::try_from` and `u128::try_from(u64)` are
    // infallible, which trips clippy::unnecessary_fallible_conversions.
    impl Sealed for i128 {
        // `classify` admits no 16-byte integer
        const NATIVE: Option<SourceKind> = None;
        fn from_i64(v: i64, _index: usize) -> Result<Self> {
            Ok(Self::from(v))
        }
        fn from_u64(v: u64, _index: usize) -> Result<Self> {
            Ok(Self::from(v))
        }
        fn from_f32(_: f32) -> Result<Self> {
            Err(float_as_int::<i128>())
        }
        fn from_f64(_: f64) -> Result<Self> {
            Err(float_as_int::<i128>())
        }
        fn from_float_bits(_: u64, _: &FloatFields, _: usize) -> Result<Self> {
            Err(float_as_int::<i128>())
        }
    }

    impl Sealed for u128 {
        // `classify` admits no 16-byte integer
        const NATIVE: Option<SourceKind> = None;
        fn from_i64(v: i64, index: usize) -> Result<Self> {
            Self::try_from(v).map_err(|_| int_overflow::<u128>(v, index))
        }
        fn from_u64(v: u64, _index: usize) -> Result<Self> {
            Ok(Self::from(v))
        }
        fn from_f32(_: f32) -> Result<Self> {
            Err(float_as_int::<u128>())
        }
        fn from_f64(_: f64) -> Result<Self> {
            Err(float_as_int::<u128>())
        }
        fn from_float_bits(_: u64, _: &FloatFields, _: usize) -> Result<Self> {
            Err(float_as_int::<u128>())
        }
    }

    fn int_overflow<T>(v: impl std::fmt::Display, index: usize) -> Hdf5Error {
        Hdf5Error::TypeMismatch(format!(
            "value {v} at element {index} does not fit in {}",
            std::any::type_name::<T>()
        ))
    }

    fn float_as_int<T>() -> Hdf5Error {
        Hdf5Error::TypeMismatch(format!(
            "cannot read a floating-point dataset as {}; read as f64 and convert explicitly",
            std::any::type_name::<T>()
        ))
    }

    impl Sealed for f32 {
        const NATIVE: Option<SourceKind> = Some(SourceKind::F32(ByteOrder::LittleEndian));
        fn from_i64(_: i64, _index: usize) -> Result<Self> {
            Err(int_as_f32())
        }
        fn from_u64(_: u64, _index: usize) -> Result<Self> {
            Err(int_as_f32())
        }
        fn from_f32(v: f32) -> Result<Self> {
            Ok(v)
        }
        fn from_f64(_: f64) -> Result<Self> {
            Err(narrowing())
        }
        fn from_float_bits(bits: u64, fields: &FloatFields, index: usize) -> Result<Self> {
            if fields.size > 4 {
                return Err(narrowing());
            }
            let binary32 = float_conv::convert(bits, fields, &FloatFields::BINARY32)
                .ok_or_else(|| msb_set(index))?;
            Ok(f32::from_bits(binary32 as u32))
        }
    }

    /// libhdf5's refusal of a normalized `H5T_NORM_MSBSET` value
    /// (H5Tconv_float.c:376-378 at eeba6ab8).
    fn msb_set(index: usize) -> Hdf5Error {
        Hdf5Error::TypeMismatch(format!(
            "element {index}: a float whose mantissa sets its leading bit \
             (H5T_NORM_MSBSET) converts only zeros, subnormals, infinities and NaNs, as \
             libhdf5 does: normalization method not implemented yet"
        ))
    }

    fn narrowing() -> Hdf5Error {
        Hdf5Error::TypeMismatch(
            "narrowing an f64 dataset to f32 loses precision; read as f64".into(),
        )
    }

    fn int_as_f32() -> Hdf5Error {
        Hdf5Error::TypeMismatch(
            "cannot read an integer dataset as f32; read as an integer type and convert \
             explicitly"
                .into(),
        )
    }

    impl Sealed for f64 {
        const NATIVE: Option<SourceKind> = Some(SourceKind::F64(ByteOrder::LittleEndian));
        fn from_i64(_: i64, _index: usize) -> Result<Self> {
            Err(int_as_f64())
        }
        fn from_u64(_: u64, _index: usize) -> Result<Self> {
            Err(int_as_f64())
        }
        // Every f32 is exactly representable as f64.
        fn from_f32(v: f32) -> Result<Self> {
            Ok(f64::from(v))
        }
        fn from_f64(v: f64) -> Result<Self> {
            Ok(v)
        }
        fn from_float_bits(bits: u64, fields: &FloatFields, index: usize) -> Result<Self> {
            float_conv::convert(bits, fields, &FloatFields::BINARY64)
                .map(f64::from_bits)
                .ok_or_else(|| msb_set(index))
        }
    }

    fn int_as_f64() -> Hdf5Error {
        Hdf5Error::TypeMismatch(
            "cannot read an integer dataset as f64; integers above 2^53 lose precision — \
             read as an integer type and convert explicitly"
                .into(),
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Every binary16 bit pattern class widens to the f32 with the same
        /// value: zeros keep their sign, subnormals stay exact, infinities and
        /// NaN payloads survive.
        #[test]
        fn f16_widening_is_exact() {
            let cases: [(u16, f32); 10] = [
                (0x0000, 0.0),
                (0x3c00, 1.0),
                (0xc000, -2.0),
                (0x3555, 0.333_251_95),   // nearest half to 1/3
                (0x0001, 5.960_464_5e-8), // smallest subnormal, 2^-24
                (0x03ff, 6.097_555e-5),   // largest subnormal
                (0x0400, 6.103_515_6e-5), // smallest normal
                (0x7bff, 65504.0),        // largest finite
                (0x7c00, f32::INFINITY),
                (0xfc00, f32::NEG_INFINITY),
            ];
            for (bits, expected) in cases {
                let got = f16_bits_to_f32(bits);
                assert_eq!(got, expected, "0x{bits:04x} widened to {got}");
            }

            let neg_zero = f16_bits_to_f32(0x8000);
            assert_eq!(neg_zero, 0.0);
            assert!(neg_zero.is_sign_negative(), "-0.0 lost its sign");

            let nan = f16_bits_to_f32(0x7e01);
            assert!(nan.is_nan());
            // The quiet bit and the payload land in f32's mantissa.
            assert_eq!(nan.to_bits(), 0x7fc0_2000);
        }

        #[test]
        fn f16_source_converts_and_honors_byte_order() {
            let kind = classify(&DatatypeMessage::f16_type()).unwrap();
            // 1.0, -2.0, 0.333..., 65504
            let raw = [0x00, 0x3c, 0x00, 0xc0, 0x55, 0x35, 0xff, 0x7b];
            assert_eq!(
                convert::<f32>(kind, &raw).unwrap(),
                vec![1.0, -2.0, 0.333_251_95, 65504.0]
            );
            assert_eq!(
                convert::<f64>(kind, &raw).unwrap(),
                vec![1.0, -2.0, 0.333_251_953_125, 65504.0]
            );

            let DatatypeMessage::FloatingPoint { .. } = DatatypeMessage::f16_type() else {
                unreachable!()
            };
            let mut be = DatatypeMessage::f16_type();
            if let DatatypeMessage::FloatingPoint { byte_order, .. } = &mut be {
                *byte_order = ByteOrder::BigEndian;
            }
            let be_kind = classify(&be).unwrap();
            assert_eq!(convert::<f32>(be_kind, &[0x3c, 0x00]).unwrap(), vec![1.0]);
        }

        /// A float whose layout is not an interchange format is converted as
        /// `H5T__conv_f_f` converts it, not reinterpreted.
        #[test]
        fn non_ieee_float_is_converted() {
            let mut odd = DatatypeMessage::f32_type();
            if let DatatypeMessage::FloatingPoint { exponent_bias, .. } = &mut odd {
                *exponent_bias = 63;
            }
            assert!(odd.ieee_format().is_none());
            let kind = classify(&odd).unwrap();
            // Exponent 63 is 2^0 in this layout, and 127 is 2^64.
            let raw = [0x1F80_0000u32, 0x3F80_0000].map(u32::to_le_bytes).concat();
            assert_eq!(
                convert::<f64>(kind, &raw).unwrap(),
                vec![1.0, 2f64.powi(64)]
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::H5File;
    use std::path::PathBuf;

    fn temp_path(name: &str) -> PathBuf {
        // Include PID + a per-call atomic counter so that concurrent
        // cargo invocations and any kernel-level "lock not yet
        // released" races between sequential opens cannot collide.
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "hdf5_dataset_test_{}_{}_{}.h5",
            name,
            std::process::id(),
            n
        ))
    }

    #[test]
    fn runtime_compound_via_datatype_override_and_raw_bytes() {
        use crate::format::messages::datatype::DatatypeMessage;
        use crate::types::{CompoundType, H5Type};

        let path = temp_path("compound_raw");
        // A 12-byte packed compound with NO matching Rust primitive carrier,
        // so it can only be written through the datatype() override +
        // write_raw_bytes path (the runtime-CompoundType use case).
        let ct = CompoundType {
            members: vec![
                ("id".to_string(), i32::hdf5_type(), 0),
                ("val".to_string(), f64::hdf5_type(), 4),
            ],
            total_size: 12,
        };
        let recs: [(i32, f64); 3] = [(1, 2.5), (2, 3.5), (3, -4.0)];
        let mut bytes = Vec::new();
        for (id, val) in recs {
            bytes.extend_from_slice(&id.to_le_bytes());
            bytes.extend_from_slice(&val.to_le_bytes());
        }

        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<u8>()
                .datatype(ct.to_datatype())
                .shape([recs.len() as u64])
                .create("records")
                .unwrap();
            ds.write_raw_bytes(&bytes).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("records").unwrap();
            // The on-disk element type is the compound we specified (size 12),
            // not the u8 carrier.
            match ds.datatype().unwrap() {
                DatatypeMessage::Compound { size, members } => {
                    assert_eq!(size, 12);
                    assert_eq!(members.len(), 2);
                    assert_eq!(members[0].name, "id");
                    assert_eq!(members[0].offset, 0);
                    assert_eq!(members[1].name, "val");
                    assert_eq!(members[1].offset, 4);
                }
                other => panic!("expected compound datatype, got {other:?}"),
            }
            assert_eq!(ds.read_raw_bytes().unwrap(), bytes);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn builder_requires_shape() {
        let path = temp_path("no_shape");
        let file = H5File::create(&path).unwrap();
        let result = file.new_dataset::<u8>().create("data");
        assert!(result.is_err());
        std::fs::remove_file(&path).ok();
    }

    // The last chunk along a *fixed* dimension covers more elements than the
    // extent has, so growing the dataspace to the chunk's far edge asks for
    // more than the declared maximum. Before the clamp the chunk was written
    // and then the call failed on that extend, leaving the bytes in the file
    // and the caller an error.
    #[test]
    fn a_partial_edge_chunk_does_not_grow_past_the_declared_maximum() {
        let path = temp_path("edge_chunk_extent");
        // Extensible array: dimension 1 is unlimited, dimension 0 is fixed at
        // 10 and not a multiple of the chunk's 4.
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([10u64, 4])
            .max_shape(&[Some(10), None])
            .chunk(&[4, 4])
            .create("grid")
            .unwrap();
        let chunk: Vec<u8> = (0i32..16).flat_map(|v| v.to_le_bytes()).collect();
        // Chunk row 2 spans elements 8..12 of a dimension that stops at 10.
        ds.write_chunk_at(&[2, 0], &chunk).unwrap();
        assert_eq!(ds.shape().unwrap(), vec![10, 4]);
        file.close().unwrap();

        let file = H5File::open(&path).unwrap();
        let back = file.dataset("grid").unwrap().read_raw::<i32>().unwrap();
        assert_eq!(back.len(), 40);
        assert_eq!(&back[32..40], &[0, 1, 2, 3, 4, 5, 6, 7]);
        drop(file);
        std::fs::remove_file(&path).ok();
    }

    // The cap is in `write_chunk_at_inner`, so it belongs to every chunk index
    // whose write reaches the extend below it — the v2 B-tree as much as the
    // extensible array. A rank-3 dataset with two unlimited dimensions gets
    // that index, and its third, fixed dimension is where the last chunk
    // overhangs. (The fixed array and the implicit index return before the
    // extend: their shape cannot grow at all. The version-1 B-tree does reach
    // it — `tests/legacy_append.rs` carries that case, which needs a classic
    // file.)
    #[test]
    fn the_edge_write_cap_holds_for_the_v2_btree_index() {
        let path = temp_path("edge_chunk_bt2");
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([10u64, 4, 4])
            .max_shape(&[Some(10), None, None])
            .chunk(&[4, 4, 4])
            .create("cube")
            .unwrap();
        let chunk: Vec<u8> = (0i32..64).flat_map(|v| v.to_le_bytes()).collect();
        // Chunk plane 2 spans elements 8..12 of a dimension that stops at 10.
        ds.write_chunk_at(&[2, 0, 0], &chunk).unwrap();
        assert_eq!(ds.shape().unwrap(), vec![10, 4, 4]);
        file.close().unwrap();

        let file = H5File::open(&path).unwrap();
        let back = file.dataset("cube").unwrap().read_raw::<i32>().unwrap();
        assert_eq!(back.len(), 160);
        // Rows 8 and 9 of the written plane, 16 elements each.
        assert_eq!(&back[128..160], &(0i32..32).collect::<Vec<_>>()[..]);
        drop(file);
        std::fs::remove_file(&path).ok();
    }

    // The cap guards a chunk-coordinate write, and neither an externally
    // stored nor a virtual dataset has chunk coordinates to guard: both are
    // contiguous storage classes, refused at build together with chunked
    // storage, and `write_chunk_at` refuses what is not chunked. So the path
    // the case above exercises cannot be entered for either — asserted here
    // rather than left to inspection, since both classes route their raw bytes
    // through the same writer as the chunk grid does.
    #[test]
    fn an_external_or_virtual_dataset_never_reaches_the_edge_write_cap() {
        use crate::Selection;
        let dir = std::env::temp_dir().join(format!(
            "rust_hdf5_edge_cap_{}_{}",
            std::process::id(),
            temp_path("x").file_name().unwrap().to_string_lossy()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("edge_cap.h5");
        let file = H5File::create(&path).unwrap();
        let payload = dir.join("payload.raw");

        // Chunked storage and these two are mutually exclusive at build.
        for (which, res) in [
            (
                "external",
                file.new_dataset::<i32>()
                    .shape([10u64])
                    .external(&[(payload.to_str().unwrap(), 0, 40)])
                    .chunk(&[4])
                    .create("a"),
            ),
            (
                "virtual",
                file.new_dataset::<i32>()
                    .shape([10u64])
                    .virtual_mapping(Selection::All, "src.h5", "src", [10u64], Selection::All)
                    .chunk(&[4])
                    .create("b"),
            ),
        ] {
            match res {
                Ok(_) => panic!("a {which} dataset cannot also be chunked"),
                Err(e) => assert!(e.to_string().contains("chunked"), "{which}: {e}"),
            }
        }

        // And the coordinate write itself is refused on both, with the extent
        // left exactly where it was.
        let ext = file
            .new_dataset::<i32>()
            .shape([10u64])
            .external(&[(payload.to_str().unwrap(), 0, 40)])
            .create("outside")
            .unwrap();
        let vds = file
            .new_dataset::<i32>()
            .shape([10u64])
            .virtual_mapping(Selection::All, "src.h5", "src", [10u64], Selection::All)
            .create("elsewhere")
            .unwrap();
        let chunk: Vec<u8> = (0i32..4).flat_map(|v| v.to_le_bytes()).collect();
        for (which, ds) in [("external", &ext), ("virtual", &vds)] {
            let err = ds.write_chunk_at(&[2], &chunk).unwrap_err().to_string();
            assert!(err.contains("only for chunked datasets"), "{which}: {err}");
            let err = ds
                .write_chunk_raw_at(&[2], &chunk, 0)
                .unwrap_err()
                .to_string();
            assert!(err.contains("only for chunked datasets"), "{which}: {err}");
            assert_eq!(ds.shape().unwrap(), vec![10], "{which}");
        }
        file.close().unwrap();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn write_raw_size_mismatch() {
        let path = temp_path("size_mismatch");
        let file = H5File::create(&path).unwrap();
        let ds = file.new_dataset::<u8>().shape([4]).create("data").unwrap();
        // Provide 3 elements instead of 4
        let result = ds.write_raw(&[1u8, 2, 3]);
        assert!(result.is_err());
        std::fs::remove_file(&path).ok();
    }

    // A: a filter set without explicit chunk dimensions must auto-chunk (whole
    // dataset = one chunk) rather than silently drop the filter on the
    // contiguous path. write_raw then populates that single chunk.
    #[cfg(feature = "deflate")]
    #[test]
    fn filter_without_chunk_autochunks_and_roundtrips() {
        let path = temp_path("autochunk_filter");
        let data: Vec<i32> = (0..8).collect();
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .deflate(6)
                .shape([8])
                .create("seq")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("seq").unwrap();
            // The filter forced chunked storage: a single whole-dataset chunk.
            assert!(
                ds.is_chunked(),
                "auto-chunk did not produce chunked storage"
            );
            assert_eq!(ds.chunk_dims(), Some(vec![8]));
            assert_eq!(ds.read_raw::<i32>().unwrap(), data);
        }
        std::fs::remove_file(&path).ok();
    }

    // B: write_raw on an explicitly chunked + compressed dataset scatters the
    // full row-major image across a multi-chunk grid, including edge chunks
    // (7/3 -> 3,3,1 along dim0; 5/2 -> 2,2,1 along dim1).
    #[cfg(feature = "deflate")]
    #[test]
    fn an_edge_chunk_pads_with_zero_not_the_chunk_written_before_it() {
        // 4x5 over a 2x3 chunk: the second chunk of each row covers only two
        // of its three columns, so a third of it is padding. The image write
        // stages every chunk of a shape like this through one reused buffer,
        // and the padding has to reach the file as zero rather than as
        // whatever the chunk before it left in that buffer.
        let path = temp_path("edge_chunk_padding");
        let data: Vec<i32> = (1..=20).collect(); // no zeros of its own
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([4, 5])
                .chunk(&[2, 3])
                .create("grid")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("grid").unwrap();
            let as_i32 = |bytes: Vec<u8>| -> Vec<i32> {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| i32::from_le_bytes(*b))
                    .collect()
            };
            // The chunk that precedes each edge chunk is full, so a leak would
            // show as its 3rd and 6th elements (3 and 8, then 13 and 18).
            assert_eq!(
                as_i32(ds.read_chunk_raw_at(&[0, 0]).unwrap().0),
                [1, 2, 3, 6, 7, 8]
            );
            assert_eq!(
                as_i32(ds.read_chunk_raw_at(&[0, 1]).unwrap().0),
                [4, 5, 0, 9, 10, 0]
            );
            assert_eq!(
                as_i32(ds.read_chunk_raw_at(&[1, 1]).unwrap().0),
                [14, 15, 0, 19, 20, 0]
            );
            assert_eq!(ds.read_raw::<i32>().unwrap(), data);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    #[cfg(feature = "deflate")]
    fn write_raw_multichunk_edge_roundtrips() {
        let path = temp_path("multichunk_edge");
        let data: Vec<i32> = (0..35).collect(); // 7 x 5 row-major
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([7, 5])
                .chunk(&[3, 2])
                .deflate(4)
                .create("grid")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("grid").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![7, 5]);
            assert_eq!(ds.chunk_dims(), Some(vec![3, 2]));
            assert_eq!(ds.read_raw::<i32>().unwrap(), data);
        }
        std::fs::remove_file(&path).ok();
    }

    // B: write_raw on an unfiltered chunked dataset (previously rejected with
    // "use write_chunk for chunked datasets") now gathers and round-trips.
    #[test]
    fn write_raw_unfiltered_chunked_roundtrips() {
        let path = temp_path("chunked_unfiltered");
        let data: Vec<f64> = (0..12).map(|i| i as f64 * 1.5).collect(); // 4 x 3
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<f64>()
                .shape([4, 3])
                .chunk(&[2, 2])
                .create("m")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("m").unwrap();
            assert_eq!(ds.chunk_dims(), Some(vec![2, 2]));
            assert_eq!(ds.read_raw::<f64>().unwrap(), data);
        }
        std::fs::remove_file(&path).ok();
    }

    // write_raw on an extensible-array (unlimited first dim) compressed dataset
    // drives write_full_image_chunked's EA branch, which gathers chunks and
    // compresses them through the windowed batch path. Round-trips the full
    // image, including a partial edge chunk along the unlimited dimension.
    #[cfg(feature = "deflate")]
    #[test]
    fn write_raw_ea_compressed_roundtrips() {
        let path = temp_path("write_raw_ea_deflate");
        let data: Vec<i32> = (0..20).collect(); // 5 x 4 row-major
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([5, 4])
                .chunk(&[2, 4])
                .max_shape(&[None, Some(4)]) // unlimited dim 0 -> extensible array
                .deflate(5)
                .create("stream")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("stream").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![5, 4]);
            assert_eq!(ds.read_raw::<i32>().unwrap(), data);
        }
        std::fs::remove_file(&path).ok();
    }

    // 3D chunked Full read with partial-edge chunks in every dimension. This
    // drives copy_chunk_to_output's multi-dim run-memcpy path with two outer
    // dimensions, exercising the nested outer-coordinate carry and the
    // last-axis edge clamp (chunks hang off the high edge in all three axes).
    #[cfg(feature = "deflate")]
    #[test]
    fn read_full_3d_chunked_edge_roundtrips() {
        let path = temp_path("full_3d_chunked_edge");
        // shape 5x4x3, chunk 2x3x2 -> ceil gives 3x2x2 chunks; the last chunk
        // along each axis is partial (1, 1, and 1 element respectively).
        let total: usize = 5 * 4 * 3;
        let data: Vec<i32> = (0..total as i32).collect();
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([5, 4, 3])
                .chunk(&[2, 3, 2])
                .deflate(4)
                .create("vol")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("vol").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![5, 4, 3]);
            assert_eq!(ds.chunk_dims(), Some(vec![2, 3, 2]));
            assert_eq!(ds.read_raw::<i32>().unwrap(), data);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn roundtrip_u8_1d() {
        let path = temp_path("rt_u8_1d");
        let data: Vec<u8> = (0..10).collect();

        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<u8>().shape([10]).create("seq").unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }

        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("seq").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![10]);
            let readback = ds.read_raw::<u8>().unwrap();
            assert_eq!(readback, data);
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn roundtrip_i32_2d() {
        let path = temp_path("rt_i32_2d");
        let data: Vec<i32> = vec![-1, 0, 1, 2, 3, 4];

        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([2, 3])
                .create("matrix")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }

        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("matrix").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![2, 3]);
            let readback = ds.read_raw::<i32>().unwrap();
            assert_eq!(readback, data);
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn roundtrip_f64_3d() {
        let path = temp_path("rt_f64_3d");
        let data: Vec<f64> = (0..24).map(|i| i as f64 * 0.5).collect();

        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<f64>()
                .shape([2, 3, 4])
                .create("cube")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }

        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("cube").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![2, 3, 4]);
            let readback = ds.read_raw::<f64>().unwrap();
            assert_eq!(readback, data);
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn reads_in_write_mode_see_the_written_data() {
        let path = temp_path("no_read_write");
        let file = H5File::create(&path).unwrap();
        let ds = file.new_dataset::<u8>().shape([4]).create("x").unwrap();
        ds.write_raw(&[1u8, 2, 3, 4]).unwrap();
        assert_eq!(ds.read_raw::<u8>().unwrap(), [1, 2, 3, 4]);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn cannot_write_in_read_mode() {
        let path = temp_path("no_write_read");

        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<u8>().shape([4]).create("x").unwrap();
            ds.write_raw(&[1u8, 2, 3, 4]).unwrap();
            file.close().unwrap();
        }

        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("x").unwrap();
            let result = ds.write_raw(&[5u8, 6, 7, 8]);
            assert!(result.is_err());
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn numeric_attr_roundtrip() {
        let path = temp_path("num_attr");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<f32>().shape([4]).create("data").unwrap();
            ds.write_raw(&[1.0f32; 4]).unwrap();

            let a1 = ds.new_attr::<f64>().shape(()).create("scale").unwrap();
            a1.write_numeric(&1.2345f64).unwrap();

            let a2 = ds.new_attr::<i32>().shape(()).create("count").unwrap();
            a2.write_numeric(&42i32).unwrap();

            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("data").unwrap();

            let scale = ds.attr("scale").unwrap();
            let val: f64 = scale.read_numeric().unwrap();
            assert!((val - 1.2345).abs() < 1e-10);

            let count = ds.attr("count").unwrap();
            let val: i32 = count.read_numeric().unwrap();
            assert_eq!(val, 42);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn array_attr_roundtrip() {
        let path = temp_path("array_attr");
        let offsets = [10i32, -20, 30];
        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<f32>().shape([4]).create("data").unwrap();
            ds.write_raw(&[1.0f32; 4]).unwrap();

            // 1-D int32 array attribute (NDArrayDimOffset-style).
            let a = ds
                .new_attr::<i32>()
                .shape([3])
                .create("dim_offset")
                .unwrap();
            a.write_array(&offsets).unwrap();

            // Wrong element count is rejected.
            let bad = ds.new_attr::<i32>().shape([3]).create("bad").unwrap();
            assert!(bad.write_array(&[1i32, 2]).is_err());

            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("data").unwrap();
            let a = ds.attr("dim_offset").unwrap();
            let raw = a.read_raw().unwrap();
            assert_eq!(raw.len(), 3 * 4);
            let got: Vec<i32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect();
            assert_eq!(got, offsets);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn attr_datatype_exposes_class_and_sign() {
        // H5Attribute::datatype() must report the stored datatype class and
        // signedness so a generic attr->metadata mapper need not infer it from
        // the byte width (the HDF5-L1 adapter blocker this accessor unblocks).
        use crate::format::messages::datatype::DatatypeMessage;

        let path = temp_path("attr_datatype");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<f32>().shape([4]).create("data").unwrap();
            ds.new_attr::<f64>()
                .shape(())
                .create("scale")
                .unwrap()
                .write_numeric(&1.5f64)
                .unwrap();
            ds.new_attr::<i32>()
                .shape(())
                .create("count")
                .unwrap()
                .write_numeric(&7i32)
                .unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("data").unwrap();

            match ds.attr("scale").unwrap().datatype().unwrap() {
                DatatypeMessage::FloatingPoint { size, .. } => assert_eq!(size, 8),
                other => panic!("expected FloatingPoint for f64 attr, got {other:?}"),
            }

            match ds.attr("count").unwrap().datatype().unwrap() {
                DatatypeMessage::FixedPoint { size, signed, .. } => {
                    assert_eq!(size, 4);
                    assert!(signed, "i32 attr must be signed");
                }
                other => panic!("expected FixedPoint for i32 attr, got {other:?}"),
            }
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn attr_datatype_in_write_mode_errors() {
        let path = temp_path("attr_datatype_write_mode");
        let file = H5File::create(&path).unwrap();
        let ds = file.new_dataset::<f32>().shape([4]).create("data").unwrap();
        let attr = ds.new_attr::<f64>().shape(()).create("scale").unwrap();
        assert!(attr.datatype().is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn cannot_create_dataset_in_read_mode() {
        let path = temp_path("no_create_read");

        {
            let _file = H5File::create(&path).unwrap();
        }

        {
            let file = H5File::open(&path).unwrap();
            let result = file.new_dataset::<u8>().shape([4]).create("x");
            assert!(result.is_err());
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn shape_accessor() {
        let path = temp_path("shape_acc");

        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<f32>()
            .shape([5, 10, 3])
            .create("tensor")
            .unwrap();
        assert_eq!(ds.shape().unwrap(), vec![5, 10, 3]);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn slice_roundtrip_2d() {
        let path = temp_path("slice_2d");

        // Create a 4x5 dataset, write full, then read a slice
        let data: Vec<i32> = (0..20).collect();
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([4, 5])
                .create("mat")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("mat").unwrap();
            // Read rows 1..3, cols 2..4 (2x2 slice)
            let slice = ds.read_slice::<i32>(&[1, 2], &[2, 2]).unwrap();
            // Row 1: [5,6,7,8,9] -> cols 2..4 = [7,8]
            // Row 2: [10,11,12,13,14] -> cols 2..4 = [12,13]
            assert_eq!(slice, vec![7, 8, 12, 13]);
        }

        std::fs::remove_file(&path).ok();
    }

    // H2D zero-alloc reads. `read_raw_into` / `read_slice_into` fill a
    // caller-provided buffer and MUST produce byte-for-byte the same data as
    // their Vec-returning counterparts (`read_raw` / `read_slice`) on every
    // creatable layout, since both now share one buffer-filling core.
    fn assert_into_matches<T>(ds: &super::H5Dataset, starts: &[u64], counts: &[u64])
    where
        T: crate::types::H5Type + Copy + std::fmt::Debug + PartialEq + Default,
    {
        let n = usize::try_from(ds.shape().unwrap().iter().product::<u64>()).unwrap();
        let want_full = ds.read_raw::<T>().unwrap();
        let mut got_full = vec![T::default(); n];
        ds.read_raw_into::<T>(&mut got_full).unwrap();
        assert_eq!(got_full, want_full, "read_raw_into != read_raw");

        let want_slice = ds.read_slice::<T>(starts, counts).unwrap();
        let sn = usize::try_from(counts.iter().product::<u64>()).unwrap();
        let mut got_slice = vec![T::default(); sn];
        ds.read_slice_into::<T>(&mut got_slice, starts, counts)
            .unwrap();
        assert_eq!(got_slice, want_slice, "read_slice_into != read_slice");
    }

    #[test]
    fn read_into_matches_vec_contiguous() {
        let path = temp_path("into_contig");
        let data: Vec<i32> = (0..20).collect(); // 4 x 5 contiguous
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([4, 5])
                .create("mat")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("mat").unwrap();
            assert_eq!(ds.chunk_dims(), None);
            assert_into_matches::<i32>(&ds, &[1, 2], &[2, 2]);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn read_into_matches_vec_chunked_unfiltered() {
        let path = temp_path("into_chunk");
        let data: Vec<f64> = (0..35).map(|i| i as f64 * 1.5).collect(); // 7 x 5
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<f64>()
                .shape([7, 5])
                .chunk(&[3, 2]) // multi-chunk grid with edge chunks
                .create("grid")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("grid").unwrap();
            assert_eq!(ds.chunk_dims(), Some(vec![3, 2]));
            // Slice spans multiple chunks (rows 2..5, cols 1..4).
            assert_into_matches::<f64>(&ds, &[2, 1], &[3, 3]);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn read_into_matches_vec_single_chunk() {
        let path = temp_path("into_single_chunk");
        let data: Vec<i32> = (0..12).collect(); // 3 x 4, one chunk covers all
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([3, 4])
                .chunk(&[3, 4]) // chunk == shape -> SingleChunk index
                .create("g")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("g").unwrap();
            assert_eq!(ds.chunk_dims(), Some(vec![3, 4]));
            assert_into_matches::<i32>(&ds, &[1, 1], &[2, 2]);
        }
        std::fs::remove_file(&path).ok();
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn read_into_matches_vec_chunked_deflate() {
        let path = temp_path("into_chunk_deflate");
        let data: Vec<i32> = (0..35).collect(); // 7 x 5
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([7, 5])
                .chunk(&[3, 2])
                .deflate(4)
                .create("grid")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("grid").unwrap();
            assert_eq!(ds.chunk_dims(), Some(vec![3, 2]));
            assert_into_matches::<i32>(&ds, &[2, 1], &[3, 3]);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn read_into_wrong_buffer_size_rejected() {
        let path = temp_path("into_badlen");
        let data: Vec<i32> = (0..20).collect(); // 4 x 5
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([4, 5])
                .create("mat")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("mat").unwrap();

            // Too small / too large full-read buffers are both rejected.
            let mut small = vec![0i32; 19];
            assert!(ds.read_raw_into::<i32>(&mut small).is_err());
            let mut large = vec![0i32; 21];
            assert!(ds.read_raw_into::<i32>(&mut large).is_err());

            // Slice buffer must be exactly product(counts) = 4.
            let mut bad_slice = vec![0i32; 3];
            assert!(ds
                .read_slice_into::<i32>(&mut bad_slice, &[1, 2], &[2, 2])
                .is_err());
            // The correctly sized slice buffer succeeds.
            let mut ok_slice = vec![0i32; 4];
            assert!(ds
                .read_slice_into::<i32>(&mut ok_slice, &[1, 2], &[2, 2])
                .is_ok());
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn read_into_wrong_element_size_rejected() {
        let path = temp_path("into_badtype");
        let data: Vec<i32> = (0..20).collect(); // element size 4
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([4, 5])
                .create("mat")
                .unwrap();
            ds.write_raw(&data).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("mat").unwrap();
            // u8 (size 1) and i64 (size 8) mismatch the dataset's 4-byte
            // element size -> TypeMismatch, even with a "correctly sized" Vec.
            let mut as_u8 = vec![0u8; 20];
            assert!(matches!(
                ds.read_raw_into::<u8>(&mut as_u8),
                Err(crate::Hdf5Error::TypeMismatch(_))
            ));
            let mut as_i64 = vec![0i64; 20];
            assert!(matches!(
                ds.read_slice_into::<i64>(&mut as_i64, &[0, 0], &[4, 5]),
                Err(crate::Hdf5Error::TypeMismatch(_))
            ));
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn write_slice_2d() {
        let path = temp_path("write_slice_2d");

        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<f32>()
                .shape([3, 4])
                .create("data")
                .unwrap();
            ds.write_raw(&[0.0f32; 12]).unwrap();
            // Overwrite a 2x2 sub-region
            ds.write_slice(&[1, 1], &[2, 2], &[10.0f32, 20.0, 30.0, 40.0])
                .unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("data").unwrap();
            let full = ds.read_raw::<f32>().unwrap();
            // Row 0: [0,0,0,0]
            // Row 1: [0,10,20,0]
            // Row 2: [0,30,40,0]
            assert_eq!(
                full,
                vec![0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 20.0, 0.0, 0.0, 30.0, 40.0, 0.0,]
            );
        }

        std::fs::remove_file(&path).ok();
    }

    /// One 2x4 i32 chunk whose every element is `v`.
    fn chunk_of(v: i32) -> Vec<u8> {
        (0..8).flat_map(|_| v.to_le_bytes()).collect()
    }

    /// Write chunk (0,0) `rewrites` times — each time with a different value,
    /// so no write can be skipped — and return the closed file's size along
    /// with what the chunk reads back as.
    fn rewrite_chunk(
        tag: &str,
        rewrites: i32,
        build: impl Fn(&H5File) -> crate::H5Dataset,
    ) -> (u64, i32) {
        let path = temp_path(tag);
        {
            let file = H5File::create(&path).unwrap();
            let ds = build(&file);
            for v in 1..=rewrites {
                ds.write_chunk_at(&[0, 0], &chunk_of(v)).unwrap();
            }
            file.close().unwrap();
        }
        let size = std::fs::metadata(&path).unwrap().len();
        let first = {
            let file = H5File::open(&path).unwrap();
            file.dataset("d").unwrap().read_raw::<i32>().unwrap()[0]
        };
        std::fs::remove_file(&path).ok();
        (size, first)
    }

    // An unfiltered chunk's stored size is fixed by the chunk shape, so
    // rewriting it must overwrite the block it already occupies rather than
    // abandoning it and appending a new one (libhdf5 H5D__chunk_flush_entry
    // leaves must_alloc false for exactly this case). The file must therefore
    // be byte-identical in size no matter how many times the chunk is written.
    #[test]
    fn rewriting_an_unfiltered_extensible_array_chunk_stays_in_place() {
        let build = |f: &H5File| {
            f.new_dataset::<i32>()
                .shape([2, 4])
                .chunk(&[2, 4])
                .max_shape(&[None, Some(4)])
                .create("d")
                .unwrap()
        };
        let (once, _) = rewrite_chunk("rewrite_ea_1", 1, build);
        let (many, last) = rewrite_chunk("rewrite_ea_8", 8, build);
        assert_eq!(many, once, "8 rewrites grew the file past a single write");
        assert_eq!(last, 8, "the last write must be the one that survives");
    }

    #[test]
    fn rewriting_an_unfiltered_fixed_array_chunk_stays_in_place() {
        let build = |f: &H5File| {
            f.new_dataset::<i32>()
                .shape([2, 4])
                .chunk(&[2, 4])
                .create("d")
                .unwrap()
        };
        let (once, _) = rewrite_chunk("rewrite_fa_1", 1, build);
        let (many, last) = rewrite_chunk("rewrite_fa_8", 8, build);
        assert_eq!(many, once, "8 rewrites grew the file past a single write");
        assert_eq!(last, 8);
    }

    #[test]
    fn rewriting_an_unfiltered_btree_v2_chunk_stays_in_place() {
        let build = |f: &H5File| {
            f.new_dataset::<i32>()
                .shape([2, 4])
                .chunk(&[2, 4])
                .max_shape(&[None, None])
                .create("d")
                .unwrap()
        };
        let (once, _) = rewrite_chunk("rewrite_bt2_1", 1, build);
        let (many, last) = rewrite_chunk("rewrite_bt2_8", 8, build);
        assert_eq!(many, once, "8 rewrites grew the file past a single write");
        assert_eq!(last, 8);
    }

    // A flush re-serializes the whole v2 B-tree over the dataset's node-block
    // pool. Every node is the same size, so the blocks already on disk are
    // reused and repeated flushes cost nothing; sizing the root to its record
    // count instead would relocate it each time and orphan the block it left.
    #[test]
    fn repeated_flushes_do_not_grow_a_btree_v2_index() {
        let flush_n = |label: &str, flushes: usize| -> u64 {
            let path = temp_path(label);
            {
                let file = H5File::create(&path).unwrap();
                let ds = file
                    .new_dataset::<i32>()
                    .shape([2, 4])
                    .chunk(&[2, 4])
                    .max_shape(&[None, None])
                    .create("d")
                    .unwrap();
                let bytes: Vec<u8> = (0..8i32).flat_map(|v| v.to_le_bytes()).collect();
                ds.write_chunk_at(&[0, 0], &bytes).unwrap();
                for _ in 0..flushes {
                    ds.flush().unwrap();
                }
                file.close().unwrap();
            }
            let size = std::fs::metadata(&path).unwrap().len();
            // The data must survive every rewrite of the index.
            {
                let file = H5File::open(&path).unwrap();
                let ds = file.dataset("d").unwrap();
                assert_eq!(ds.read_raw::<i32>().unwrap(), (0..8).collect::<Vec<i32>>());
            }
            std::fs::remove_file(&path).ok();
            size
        };
        assert_eq!(
            flush_n("bt2_flush_8", 8),
            flush_n("bt2_flush_1", 1),
            "8 index flushes grew the file past a single one"
        );
    }

    // A filtered chunk whose compressed size changes cannot stay put, so it
    // moves and releases its old block (libhdf5 H5D__chunk_file_alloc calls
    // H5MF_xfree). Alternating between two payloads of different compressed
    // size must therefore keep reusing the same two blocks instead of
    // appending a fresh one each time.
    #[cfg(feature = "deflate")]
    #[test]
    fn rewriting_a_filtered_chunk_recycles_the_released_block() {
        // All-equal elements deflate to far fewer bytes than a varied payload,
        // so the two writes below land at different stored sizes.
        let flat: Vec<u8> = (0..8).flat_map(|_| 7i32.to_le_bytes()).collect();
        let varied: Vec<u8> = (0..8i32)
            .flat_map(|i| i.wrapping_mul(0x5bd1_e995).to_le_bytes())
            .collect();

        let sizes: Vec<u64> = [1usize, 8]
            .iter()
            .map(|&rounds| {
                let path = temp_path(&format!("rewrite_filtered_{rounds}"));
                {
                    let file = H5File::create(&path).unwrap();
                    let ds = file
                        .new_dataset::<i32>()
                        .shape([2, 4])
                        .chunk(&[2, 4])
                        .max_shape(&[None, Some(4)])
                        .deflate(6)
                        .create("d")
                        .unwrap();
                    for _ in 0..rounds {
                        ds.write_chunk_at(&[0, 0], &flat).unwrap();
                        ds.write_chunk_at(&[0, 0], &varied).unwrap();
                    }
                    file.close().unwrap();
                }
                let size = std::fs::metadata(&path).unwrap().len();
                {
                    let file = H5File::open(&path).unwrap();
                    let got = file.dataset("d").unwrap().read_raw::<i32>().unwrap();
                    let want: Vec<i32> = (0..8i32).map(|i| i.wrapping_mul(0x5bd1_e995)).collect();
                    assert_eq!(got, want, "the last write must survive the round trip");
                }
                std::fs::remove_file(&path).ok();
                size
            })
            .collect();

        assert_eq!(
            sizes[1], sizes[0],
            "8 alternating rewrites grew the file past a single pair"
        );
    }

    #[test]
    fn write_slice_out_of_bounds_rejected() {
        let path = temp_path("write_slice_oob");
        let file = H5File::create(&path).unwrap();
        let ds = file.new_dataset::<i32>().shape([4]).create("d").unwrap();
        ds.write_raw(&[0i32; 4]).unwrap();
        // start 2 + count 6 = 8 > extent 4 -> must error, not corrupt.
        assert!(ds.write_slice(&[2], &[6], &[9i32; 6]).is_err());
        // An in-bounds slice still works.
        assert!(ds.write_slice(&[1], &[2], &[7i32, 8]).is_ok());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn duplicate_dataset_name_rejected() {
        let path = temp_path("dup_name");
        let file = H5File::create(&path).unwrap();
        let _ = file.new_dataset::<i32>().shape([2]).create("d").unwrap();
        assert!(file.new_dataset::<i32>().shape([2]).create("d").is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn extend_keeps_a_dimension_asked_to_shrink() {
        let path = temp_path("extend_shrink");
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([0])
            .chunk(&[2])
            .max_shape(&[None])
            .create("d")
            .unwrap();
        ds.append(&[1i32, 2, 3, 4]).unwrap();
        ds.extend(&[2]).unwrap();
        assert_eq!(ds.shape().unwrap(), [4]);
        assert_eq!(ds.read_raw::<i32>().unwrap(), [1, 2, 3, 4]);
        ds.extend(&[6]).unwrap();
        assert_eq!(ds.shape().unwrap(), [6]);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn attr_read_roundtrip() {
        use crate::types::VarLenUnicode;
        let path = temp_path("attr_read");

        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<u8>().shape([4]).create("data").unwrap();
            ds.write_raw(&[1u8, 2, 3, 4]).unwrap();
            let a1 = ds
                .new_attr::<VarLenUnicode>()
                .shape(())
                .create("units")
                .unwrap();
            a1.write_string("meters").unwrap();
            let a2 = ds
                .new_attr::<VarLenUnicode>()
                .shape(())
                .create("desc")
                .unwrap();
            a2.write_string("test data").unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("data").unwrap();

            let names = ds.attr_names().unwrap();
            assert!(names.contains(&"units".to_string()));
            assert!(names.contains(&"desc".to_string()));

            let units = ds.attr("units").unwrap();
            assert_eq!(units.read_string().unwrap(), "meters");

            let desc = ds.attr("desc").unwrap();
            assert_eq!(desc.read_string().unwrap(), "test data");
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn type_mismatch_element_size() {
        let path = temp_path("type_mismatch");

        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<f64>().shape([4]).create("data").unwrap();
            ds.write_raw(&[1.0f64, 2.0, 3.0, 4.0]).unwrap();
            file.close().unwrap();
        }

        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("data").unwrap();
            // Try to read as u8 (element_size = 1) from a f64 dataset (element_size = 8)
            let result = ds.read_raw::<u8>();
            assert!(result.is_err());
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn dataset_survives_file_move() {
        let path = temp_path("ds_survives");

        let ds = {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<u8>().shape([4]).create("x").unwrap()
        };
        // file is dropped here, but ds still holds Rc to the inner state
        ds.write_raw(&[1u8, 2, 3, 4]).unwrap();
        // The writer will finalize on drop of the last Rc

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn new_attr_scalar_string() {
        use crate::types::VarLenUnicode;

        let path = temp_path("attr_scalar_string");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<u8>().shape([4]).create("data").unwrap();
            ds.write_raw(&[1u8, 2, 3, 4]).unwrap();

            let attr = ds
                .new_attr::<VarLenUnicode>()
                .shape(())
                .create("name")
                .unwrap();
            attr.write_scalar(&VarLenUnicode("test_value".to_string()))
                .unwrap();

            file.close().unwrap();
        }

        // Verify the file is still valid and readable
        {
            use crate::format::messages::datatype::DatatypeMessage;
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("data").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![4]);
            let readback = ds.read_raw::<u8>().unwrap();
            assert_eq!(readback, vec![1u8, 2, 3, 4]);

            // The string attribute is stored as a true variable-length string
            // (not fixed-length) and round-trips its value.
            let attr = ds.attr("name").unwrap();
            assert!(
                matches!(
                    attr.datatype().unwrap(),
                    DatatypeMessage::VarLenString { .. }
                ),
                "string attribute should have a variable-length string datatype"
            );
            assert_eq!(attr.read_string().unwrap(), "test_value");
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn all_numeric_types_roundtrip() {
        let path = temp_path("all_types");

        {
            let file = H5File::create(&path).unwrap();

            let ds = file.new_dataset::<u8>().shape([2]).create("u8").unwrap();
            ds.write_raw(&[1u8, 2]).unwrap();

            let ds = file.new_dataset::<i8>().shape([2]).create("i8").unwrap();
            ds.write_raw(&[-1i8, 1]).unwrap();

            let ds = file.new_dataset::<u16>().shape([2]).create("u16").unwrap();
            ds.write_raw(&[100u16, 200]).unwrap();

            let ds = file.new_dataset::<i16>().shape([2]).create("i16").unwrap();
            ds.write_raw(&[-100i16, 100]).unwrap();

            let ds = file.new_dataset::<u32>().shape([2]).create("u32").unwrap();
            ds.write_raw(&[1000u32, 2000]).unwrap();

            let ds = file.new_dataset::<i32>().shape([2]).create("i32").unwrap();
            ds.write_raw(&[-1000i32, 1000]).unwrap();

            let ds = file.new_dataset::<u64>().shape([2]).create("u64").unwrap();
            ds.write_raw(&[10000u64, 20000]).unwrap();

            let ds = file.new_dataset::<i64>().shape([2]).create("i64").unwrap();
            ds.write_raw(&[-10000i64, 10000]).unwrap();

            let ds = file.new_dataset::<f32>().shape([2]).create("f32").unwrap();
            ds.write_raw(&[1.5f32, 2.5]).unwrap();

            let ds = file.new_dataset::<f64>().shape([2]).create("f64").unwrap();
            ds.write_raw(&[1.23456f64, 7.89012]).unwrap();

            file.close().unwrap();
        }

        {
            let file = H5File::open(&path).unwrap();

            assert_eq!(
                file.dataset("u8").unwrap().read_raw::<u8>().unwrap(),
                vec![1u8, 2]
            );
            assert_eq!(
                file.dataset("i8").unwrap().read_raw::<i8>().unwrap(),
                vec![-1i8, 1]
            );
            assert_eq!(
                file.dataset("u16").unwrap().read_raw::<u16>().unwrap(),
                vec![100u16, 200]
            );
            assert_eq!(
                file.dataset("i16").unwrap().read_raw::<i16>().unwrap(),
                vec![-100i16, 100]
            );
            assert_eq!(
                file.dataset("u32").unwrap().read_raw::<u32>().unwrap(),
                vec![1000u32, 2000]
            );
            assert_eq!(
                file.dataset("i32").unwrap().read_raw::<i32>().unwrap(),
                vec![-1000i32, 1000]
            );
            assert_eq!(
                file.dataset("u64").unwrap().read_raw::<u64>().unwrap(),
                vec![10000u64, 20000]
            );
            assert_eq!(
                file.dataset("i64").unwrap().read_raw::<i64>().unwrap(),
                vec![-10000i64, 10000]
            );
            assert_eq!(
                file.dataset("f32").unwrap().read_raw::<f32>().unwrap(),
                vec![1.5f32, 2.5]
            );
            assert_eq!(
                file.dataset("f64").unwrap().read_raw::<f64>().unwrap(),
                vec![1.23456f64, 7.89012]
            );
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn append_chunked_roundtrip() {
        let path = temp_path("append_chunked");

        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<f64>()
                .shape([0, 3])
                .chunk(&[1, 3])
                .max_shape(&[None, Some(3)])
                .create("data")
                .unwrap();

            // Append one frame
            ds.append(&[1.0f64, 2.0, 3.0]).unwrap();
            // Append two frames at once
            ds.append(&[4.0f64, 5.0, 6.0, 7.0, 8.0, 9.0]).unwrap();

            file.close().unwrap();
        }

        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("data").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![3, 3]);
            let all = ds.read_raw::<f64>().unwrap();
            assert_eq!(all, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn append_1d_chunked() {
        let path = temp_path("append_1d");

        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0])
                .chunk(&[4])
                .max_shape(&[None])
                .create("values")
                .unwrap();

            ds.append(&[10i32, 20, 30]).unwrap(); // partial chunk
            ds.append(&[40i32]).unwrap(); // fills chunk boundary
            ds.append(&[50i32, 60, 70, 80]).unwrap(); // full chunk

            file.close().unwrap();
        }

        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("values").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![8]);
            let all = ds.read_raw::<i32>().unwrap();
            assert_eq!(all, vec![10, 20, 30, 40, 50, 60, 70, 80]);
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn append_partial_chunk_flushed_on_close() {
        let path = temp_path("append_partial_close");

        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<f64>()
                .shape([0])
                .chunk(&[4])
                .max_shape(&[None])
                .create("vals")
                .unwrap();

            // Append 5 elements: chunk 0 = full [1,2,3,4], chunk 1 = partial [5,0,0,0]
            ds.append(&[1.0f64, 2.0, 3.0, 4.0, 5.0]).unwrap();
            file.close().unwrap();
        }

        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("vals").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![5]);
            let all = ds.read_raw::<f64>().unwrap();
            // The full dataset is 2 chunks * 4 = 8 elements; shape says 5
            // read_raw reads total shape elements
            assert_eq!(all.len(), 5);
            assert_eq!(all, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        }

        std::fs::remove_file(&path).ok();
    }

    /// An append that leaves its chunk partial is buffered until close, and
    /// the flush has to keep the frames that chunk already holds. It built a
    /// fresh fill-value chunk around the buffered frame instead, so reopening
    /// a file and appending one row erased every earlier row of that chunk
    /// (issue #3). Four sessions: the second lands beside an existing row, the
    /// third closes chunk 0 and opens chunk 1, the fourth lands beside the row
    /// the third left in chunk 1.
    #[test]
    fn append_after_reopen_keeps_the_partial_chunk_it_lands_in() {
        let path = temp_path("append_reopen_partial");

        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0, 3])
                .chunk(&[4, 3])
                .max_shape(&[None, Some(3)])
                .create("values")
                .unwrap();
            ds.append(&[1, 2, 3]).unwrap();
            file.close().unwrap();
        }
        for rows in [
            vec![4, 5, 6],
            vec![7, 8, 9, 10, 11, 12, 13, 14, 15],
            vec![16, 17, 18],
        ] {
            let file = H5File::open_rw(&path).unwrap();
            file.dataset_writer("values")
                .unwrap()
                .append(&rows)
                .unwrap();
            file.close().unwrap();
        }

        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("values").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![6, 3]);
        assert_eq!(
            ds.read_raw::<i32>().unwrap(),
            (1..=18).collect::<Vec<i32>>()
        );
        std::fs::remove_file(&path).ok();
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn vlen_append_after_reopen_filtered() {
        // Reopen + append into a partially-written *compressed* vlen chunk
        // (index-block chunk). Exercises filtered-index-block reconstruction
        // in open_append plus filtered read-modify-write.
        let path = temp_path("vlen_reopen_filtered");
        {
            let file = H5File::create(&path).unwrap();
            file.create_appendable_vlen_dataset(
                "strs",
                4,
                Some(crate::format::messages::filter::FilterPipeline::deflate(6)),
            )
            .unwrap();
            file.append_vlen_strings("strs", &["alpha", "beta", "gamma"])
                .unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open_rw(&path).unwrap();
            file.append_vlen_strings("strs", &["delta"]).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let got = file.dataset("strs").unwrap().read_vlen_strings().unwrap();
            assert_eq!(
                got.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                vec!["alpha", "beta", "gamma", "delta"]
            );
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn vlen_append_after_reopen_data_block() {
        // Reopen + append into a partial chunk that lives in an extensible-
        // array *data block* (chunk index >= idx_blk_elmts). Exercises
        // data-block resolution in read_chunk_if_present and write_chunk.
        let path = temp_path("vlen_reopen_datablk");
        let labels: Vec<String> = (0..9).map(|i| format!("s{i}")).collect();
        {
            let file = H5File::create(&path).unwrap();
            file.create_appendable_vlen_dataset("strs", 2, None)
                .unwrap();
            let refs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();
            file.append_vlen_strings("strs", &refs).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open_rw(&path).unwrap();
            file.append_vlen_strings("strs", &["s9"]).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let got = file.dataset("strs").unwrap().read_vlen_strings().unwrap();
            let want: Vec<String> = (0..10).map(|i| format!("s{i}")).collect();
            assert_eq!(got, want);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn vlen_append_after_reopen_super_block() {
        // Reopen + append into a partial chunk whose index falls in an
        // extensible-array *super block* (chunk index 244 with the default
        // EA geometry: idx_blk_elmts=4, data_blk_min_elmts=16,
        // sup_blk_min_data_ptrs=4 -> chunks 0..=243 are reached via the
        // index block or its direct data blocks, so chunk 244 is reached
        // via a super block read from disk). Exercises the ViaSblk branch
        // of read_chunk_if_present.
        let path = temp_path("vlen_reopen_super");
        // 489 strings, chunk size 2 -> chunk 244 holds one string only
        // (partially filled) and is flushed to disk on close.
        let labels: Vec<String> = (0..489).map(|i| format!("v{i}")).collect();
        {
            let file = H5File::create(&path).unwrap();
            file.create_appendable_vlen_dataset("strs", 2, None)
                .unwrap();
            let refs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();
            file.append_vlen_strings("strs", &refs).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open_rw(&path).unwrap();
            file.append_vlen_strings("strs", &["v489"]).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let got = file.dataset("strs").unwrap().read_vlen_strings().unwrap();
            let want: Vec<String> = (0..490).map(|i| format!("v{i}")).collect();
            assert_eq!(got, want);
        }
        std::fs::remove_file(&path).ok();
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn vlen_append_after_reopen_filtered_data_block() {
        // The hardest path: compressed + chunk in a data block + partial
        // read-modify-write across a reopen.
        let path = temp_path("vlen_reopen_filt_datablk");
        let labels: Vec<String> = (0..9).map(|i| format!("item{i:02}")).collect();
        {
            let file = H5File::create(&path).unwrap();
            file.create_appendable_vlen_dataset(
                "strs",
                2,
                Some(crate::format::messages::filter::FilterPipeline::deflate(6)),
            )
            .unwrap();
            let refs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();
            file.append_vlen_strings("strs", &refs).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open_rw(&path).unwrap();
            file.append_vlen_strings("strs", &["item09"]).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let got = file.dataset("strs").unwrap().read_vlen_strings().unwrap();
            let want: Vec<String> = (0..10).map(|i| format!("item{i:02}")).collect();
            assert_eq!(got, want);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn group_nx_class_attribute_roundtrip() {
        // Non-root groups carry attributes (NeXus `NX_class`) in their
        // own object header, and the reader reads them back by path.
        let path = temp_path("group_nx_class");
        {
            let file = H5File::create(&path).unwrap();
            let entry = file.create_group("entry").unwrap();
            entry.set_attr_string("NX_class", "NXentry").unwrap();
            let det = entry.create_group("detector").unwrap();
            det.set_attr_string("NX_class", "NXdetector").unwrap();
            det.set_attr_numeric("frame_count", &7i32).unwrap();
            det.new_dataset::<f32>()
                .shape([4])
                .create("data")
                .unwrap()
                .write_raw(&[1.0f32; 4])
                .unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let entry = file.root_group().group("entry").unwrap();
            assert_eq!(entry.attr_string("NX_class").unwrap(), "NXentry");
            let det = entry.group("detector").unwrap();
            assert_eq!(det.attr_string("NX_class").unwrap(), "NXdetector");
            let names = det.attr_names().unwrap();
            assert!(names.contains(&"NX_class".to_string()));
            assert!(names.contains(&"frame_count".to_string()));
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn group_and_file_attr_read_numeric_roundtrip() {
        // Issue #28: a u32 attribute written on a group or on the file
        // reads back through `attr(name)` as the dataset one does, not
        // only as a string.
        let path = temp_path("group_file_attr_numeric");
        {
            let file = H5File::create(&path).unwrap();
            file.set_attr_numeric("version", &3u32).unwrap();
            file.set_attr_array_numeric("shape", &[640u32, 480])
                .unwrap();
            let grp = file.create_group("lamino_pal").unwrap();
            grp.set_attr_numeric("binning", &2u32).unwrap();
            grp.set_attr_numeric("frames_per_angle", &5u32).unwrap();
            grp.set_attr_array_numeric("roi", &[1.5f64, -2.0]).unwrap();
            grp.set_attr_string("NX_class", "NXentry").unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            assert_eq!(
                file.attr("version").unwrap().read_numeric::<u32>().unwrap(),
                3
            );
            assert_eq!(
                file.attr("shape")
                    .unwrap()
                    .read_numeric_as::<u32>()
                    .unwrap(),
                vec![640, 480]
            );
            let root = file.root_group();
            assert_eq!(
                root.attr("version").unwrap().read_numeric::<u32>().unwrap(),
                3
            );
            let grp = root.group("lamino_pal").unwrap();
            assert_eq!(
                grp.attr("binning").unwrap().read_numeric::<u32>().unwrap(),
                2
            );
            assert_eq!(
                grp.attr("frames_per_angle")
                    .unwrap()
                    .read_numeric::<u32>()
                    .unwrap(),
                5
            );
            assert_eq!(
                grp.attr("roi").unwrap().read_numeric_as::<f64>().unwrap(),
                vec![1.5, -2.0]
            );
            assert_eq!(
                grp.attr("NX_class").unwrap().read_string().unwrap(),
                "NXentry"
            );
            assert!(grp.attr("binning").unwrap().read_numeric::<i32>().is_err());
            assert!(grp.attr("missing").is_err());
        }
        {
            let file = H5File::create(&path).unwrap();
            let grp = file.create_group("g").unwrap();
            grp.set_attr_numeric("n", &1u32).unwrap();
            assert_eq!(grp.attr("n").unwrap().read_numeric::<u32>().unwrap(), 1);
            assert!(file.attr("n").is_err());
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn ea_super_block_roundtrip() {
        // 2000 chunks span several extensible-array super blocks. Before
        // super-block support the writer errored at chunk index 228.
        let path = temp_path("ea_super_rt");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0])
                .chunk(&[1])
                .max_shape(&[None])
                .create("v")
                .unwrap();
            ds.append(&(0..2000).collect::<Vec<i32>>()).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let v = file.dataset("v").unwrap().read_raw::<i32>().unwrap();
            assert_eq!(v.len(), 2000);
            assert!(v.iter().enumerate().all(|(i, &x)| x == i as i32));
        }
        std::fs::remove_file(&path).ok();
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn ea_filtered_super_block_roundtrip() {
        // Compressed chunks across super blocks.
        let path = temp_path("ea_filt_super");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0])
                .chunk(&[1])
                .max_shape(&[None])
                .deflate(4)
                .create("v")
                .unwrap();
            ds.append(&(0..600).collect::<Vec<i32>>()).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let v = file.dataset("v").unwrap().read_raw::<i32>().unwrap();
            assert_eq!(v, (0..600).collect::<Vec<i32>>());
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn ea_super_block_open_append() {
        // Reopen a dataset and append chunks that fall in super blocks.
        let path = temp_path("ea_super_append");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0])
                .chunk(&[1])
                .max_shape(&[None])
                .create("v")
                .unwrap();
            ds.append(&(0..300).collect::<Vec<i32>>()).unwrap();
            file.close().unwrap();
        }
        {
            let w = crate::io::writer::Hdf5Writer::open_append(&path).unwrap();
            let idx = w.dataset_index("v").unwrap().unwrap();
            for c in 300..900u64 {
                w.write_chunk(idx, c, &(c as i32).to_le_bytes()).unwrap();
            }
            w.extend_dataset(idx, &[900]).unwrap();
            w.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let v = file.dataset("v").unwrap().read_raw::<i32>().unwrap();
            assert_eq!(v.len(), 900);
            assert!(v.iter().enumerate().all(|(i, &x)| x == i as i32));
        }
        std::fs::remove_file(&path).ok();
    }

    // Two or more unlimited dimensions select the v2 B-tree index; with a
    // filter its records become type 11, carrying each chunk's stored size and
    // mask. The payload is highly compressible, so the chunks really are
    // stored smaller than the extent — the file would be at least
    // 6*8*4 = 192 bytes of raw chunk data otherwise.
    #[cfg(feature = "deflate")]
    #[test]
    fn compressed_multi_unlimited_dataset_roundtrips() {
        let path = temp_path("bt2_filtered");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([6, 8])
                .chunk(&[2, 4])
                .max_shape(&[None, None])
                .deflate(6)
                .create("d")
                .unwrap();
            ds.write_slice(&[0, 0], &[6, 8], &[7i32; 48]).unwrap();
            // A partial write forces a decompress-patch-recompress of one
            // chunk, whose new compressed size may not fit its old block.
            ds.write_slice(&[1, 1], &[2, 2], &[1i32, 2, 3, 4]).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("d").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![6, 8]);
            let mut want = vec![7i32; 48];
            want[9] = 1;
            want[10] = 2;
            want[17] = 3;
            want[18] = 4;
            assert_eq!(ds.read_raw::<i32>().unwrap(), want);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn btree_v2_multi_unlimited_roundtrip() {
        // A dataset with two unlimited dimensions uses the v2 B-tree chunk
        // index; chunks are written by grid coordinates with write_chunk_at.
        let path = temp_path("bt2_multi");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0, 0])
                .chunk(&[2, 2])
                .max_shape(&[None, None])
                .create("grid")
                .unwrap();
            assert!(ds.is_chunked());
            // 4x4 logical grid, value[r][c] = r*4 + c, in 2x2 chunks.
            for cr in 0..2usize {
                for cc in 0..2usize {
                    let mut bytes = Vec::new();
                    for i in 0..2usize {
                        for j in 0..2usize {
                            let v = ((cr * 2 + i) * 4 + (cc * 2 + j)) as i32;
                            bytes.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    ds.write_chunk_at(&[cr as u64, cc as u64], &bytes).unwrap();
                }
            }
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("grid").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![4, 4]);
            assert_eq!(ds.read_raw::<i32>().unwrap(), (0..16).collect::<Vec<i32>>());
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn subframe_chunking_roundtrip() {
        // A chunk smaller than a frame: shape [N,8,8], chunk [1,4,4], so each
        // frame is tiled into a 2x2 grid of 4x4 chunks. write_chunk_at takes
        // the chunk-grid coordinates.
        let path = temp_path("subframe");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0, 8, 8])
                .chunk(&[1, 4, 4])
                .max_shape(&[None, Some(8), Some(8)])
                .create("v")
                .unwrap();
            for f in 0..3usize {
                for cr in 0..2usize {
                    for cc in 0..2usize {
                        let mut bytes = Vec::new();
                        for i in 0..4usize {
                            for j in 0..4usize {
                                let v = (f * 64 + (cr * 4 + i) * 8 + (cc * 4 + j)) as i32;
                                bytes.extend_from_slice(&v.to_le_bytes());
                            }
                        }
                        ds.write_chunk_at(&[f as u64, cr as u64, cc as u64], &bytes)
                            .unwrap();
                    }
                }
            }
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("v").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![3, 8, 8]);
            assert_eq!(
                ds.read_raw::<i32>().unwrap(),
                (0..192).collect::<Vec<i32>>()
            );
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn fill_value_contiguous_roundtrip() {
        let path = temp_path("fill_value_contig");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<f32>()
                .shape([4])
                .fill_value(2.5f32)
                .create("data")
                .unwrap();
            ds.write_raw(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
            file.close().unwrap();
        }
        // open_append decodes the fill-value message back from the header.
        {
            let writer = crate::io::writer::Hdf5Writer::open_append(&path).unwrap();
            let idx = writer.dataset_index("data").unwrap().unwrap();
            assert_eq!(
                writer.ds(idx).lock().fill,
                crate::format::messages::fill_value::Fill::User(2.5f32.to_le_bytes().to_vec())
            );
        }
        // Data still reads back correctly.
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("data").unwrap();
            assert_eq!(ds.read_raw::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        }
        std::fs::remove_file(&path).ok();
    }

    /// Early allocation on a fixed unfiltered shape selects the implicit
    /// index, and "implicit" is literal: the file holds no index structure
    /// at all, only a version-4 layout message of index type 2 pointing at
    /// the run of chunk space the create allocated.
    #[test]
    fn early_allocation_writes_the_implicit_index() {
        let path = temp_path("implicit_index");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([16])
                .chunk(&[4])
                .early_allocation()
                .create("data")
                .unwrap();
            ds.write_raw(&(0..16i32).collect::<Vec<_>>()).unwrap();
            file.close().unwrap();
        }
        let bytes = std::fs::read(&path).unwrap();
        for magic in [b"EAHD", b"EAIB", b"FAHD", b"FADB", b"BTHD", b"TREE"] {
            assert!(
                !bytes.windows(4).any(|w| w == magic),
                "{} appears in a file whose chunk index is supposed to be no \
                 structure at all",
                String::from_utf8_lossy(magic)
            );
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("data").unwrap();
            assert_eq!(
                ds.read_raw::<i32>().unwrap(),
                (0..16i32).collect::<Vec<_>>()
            );
        }
        std::fs::remove_file(&path).ok();
    }

    /// Two of the conditions are conditions: an unlimited dimension or a
    /// filter each send the dataset to the index libhdf5 would pick
    /// instead, early allocation or not. (The third — one whole-dataset
    /// chunk — sends it to the single-chunk index instead of Fixed Array;
    /// see `one_whole_dataset_chunk_writes_the_single_chunk_index`.)
    #[test]
    #[cfg(feature = "deflate")]
    fn early_allocation_only_picks_implicit_where_libhdf5_does() {
        // Every case writes and reads back its data, so a mis-selected index
        // shows up as wrong bytes and not just as a different structure.
        for (which, magic) in [("unlimited", b"EAHD"), ("filtered", b"FAHD")] {
            let path = temp_path("implicit_not");
            {
                let file = H5File::create(&path).unwrap();
                let builder = file.new_dataset::<i32>().shape([16]);
                let builder = match which {
                    "unlimited" => builder.chunk(&[4]).max_shape(&[None]),
                    _ => builder.chunk(&[4]).deflate(6),
                };
                let ds = builder.early_allocation().create("data").unwrap();
                ds.write_raw(&(0..16i32).collect::<Vec<_>>()).unwrap();
                file.close().unwrap();
            }
            let bytes = std::fs::read(&path).unwrap();
            assert!(
                bytes.windows(4).any(|w| w == magic),
                "{which}: expected a {} index",
                String::from_utf8_lossy(magic)
            );
            let file = H5File::open(&path).unwrap();
            assert_eq!(
                file.dataset("data").unwrap().read_raw::<i32>().unwrap(),
                (0..16i32).collect::<Vec<_>>(),
                "{which}"
            );
            std::fs::remove_file(&path).ok();
        }
    }

    /// One whole-dataset chunk always selects the single-chunk index —
    /// ahead of Fixed Array, and ahead of Implicit too, whether or not early
    /// allocation was requested (`H5D__layout_set_latest_indexing` checks it
    /// unconditionally). Like Implicit, "single chunk" is literal: no index
    /// structure at all, just the one chunk's address — and, unfiltered and
    /// early-allocated, that address exists before anything is written — in
    /// the layout message directly.
    #[test]
    fn one_whole_dataset_chunk_writes_the_single_chunk_index() {
        for early in [false, true] {
            let path = temp_path("single_chunk_index");
            {
                let file = H5File::create(&path).unwrap();
                let builder = file.new_dataset::<i32>().shape([16]).chunk(&[16]);
                let builder = if early {
                    builder.early_allocation()
                } else {
                    builder
                };
                let ds = builder.create("data").unwrap();
                ds.write_raw(&(0..16i32).collect::<Vec<_>>()).unwrap();
                file.close().unwrap();
            }
            let bytes = std::fs::read(&path).unwrap();
            for magic in [b"EAHD", b"EAIB", b"FAHD", b"FADB", b"BTHD", b"TREE"] {
                assert!(
                    !bytes.windows(4).any(|w| w == magic),
                    "early={early}: {} appears in a file whose chunk index is \
                     supposed to be no structure at all",
                    String::from_utf8_lossy(magic)
                );
            }
            let file = H5File::open(&path).unwrap();
            assert_eq!(
                file.dataset("data").unwrap().read_raw::<i32>().unwrap(),
                (0..16i32).collect::<Vec<_>>(),
                "early={early}"
            );
            std::fs::remove_file(&path).ok();
        }
    }

    /// An implicitly indexed dataset's chunks all exist from create, so an
    /// unwritten one reads back as the fill value — and the fill value is
    /// tiled over the whole run at create, not per chunk on demand.
    #[test]
    fn implicit_index_fills_every_chunk_at_create() {
        let path = temp_path("implicit_fill");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([8])
                .chunk(&[4])
                .early_allocation()
                .fill_value(-3i32)
                .create("data")
                .unwrap();
            // Only chunk 0.
            let chunk: Vec<u8> = [1i32, 2, 3, 4]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            ds.write_chunk(0, &chunk).unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("data").unwrap();
        assert_eq!(
            ds.read_raw::<i32>().unwrap(),
            vec![1, 2, 3, 4, -3, -3, -3, -3]
        );
        std::fs::remove_file(&path).ok();
    }

    /// A reopen has to reconstruct the run's address *and* its length from
    /// the layout message alone — there is no index structure to read it
    /// back from — or the close would rewrite the dataset as unallocated
    /// contiguous storage and drop every byte.
    #[test]
    fn implicit_index_survives_a_reopen() {
        let path = temp_path("implicit_reopen");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([8])
                .chunk(&[4])
                .early_allocation()
                .create("data")
                .unwrap()
                .write_raw(&[0i32, 1, 2, 3, 4, 5, 6, 7])
                .unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open_rw(&path).unwrap();
            let ds = file.dataset_writer("data").unwrap();
            let chunk: Vec<u8> = [10i32, 11, 12, 13]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            ds.write_chunk(1, &chunk).unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("data").unwrap().read_raw::<i32>().unwrap(),
            vec![0, 1, 2, 3, 10, 11, 12, 13]
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn fill_value_chunked_roundtrip() {
        let path = temp_path("fill_value_chunked");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0])
                .chunk(&[4])
                .max_shape(&[None])
                .fill_value(-7i32)
                .create("vals")
                .unwrap();
            ds.append(&[1i32, 2, 3, 4]).unwrap();
            file.close().unwrap();
        }
        {
            let writer = crate::io::writer::Hdf5Writer::open_append(&path).unwrap();
            let idx = writer.dataset_index("vals").unwrap().unwrap();
            assert_eq!(
                writer.ds(idx).lock().fill,
                crate::format::messages::fill_value::Fill::User((-7i32).to_le_bytes().to_vec())
            );
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn fill_value_bytes_takes_the_stored_type_in_its_declared_order() {
        use crate::format::messages::datatype::{BitPad, ByteOrder, DatatypeMessage};
        let be12 = DatatypeMessage::FixedPoint {
            size: 2,
            byte_order: ByteOrder::BigEndian,
            signed: false,
            bit_offset: 0,
            bit_precision: 12,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
        };
        let path = temp_path("fill_value_bytes");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<u16>()
                .shape([0])
                .chunk(&[4])
                .max_shape(&[None])
                .datatype(be12.clone())
                .fill_value_bytes(&0x0abcu16.to_ne_bytes())
                .create("vals")
                .unwrap();
            let err = file
                .new_dataset::<u16>()
                .shape([4])
                .datatype(be12)
                .fill_value_bytes(&[1, 2, 3])
                .create("short");
            assert!(matches!(err, Err(crate::Hdf5Error::TypeMismatch(_))));
            file.close().unwrap();
        }
        {
            let writer = crate::io::writer::Hdf5Writer::open_append(&path).unwrap();
            let idx = writer.dataset_index("vals").unwrap().unwrap();
            assert_eq!(
                writer.ds(idx).lock().fill,
                crate::format::messages::fill_value::Fill::User(vec![0x0a, 0xbc])
            );
            assert!(writer.dataset_index("short").unwrap().is_none());
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn fill_value_read_missing_chunks() {
        // A chunked dataset with chunk 1 left unwritten must read that
        // gap back as the user-defined fill value, not zero.
        fn i32_bytes(vals: &[i32]) -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        }
        let path = temp_path("fill_value_read_missing");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0])
                .chunk(&[2])
                .max_shape(&[None])
                .fill_value(-1i32)
                .create("vals")
                .unwrap();
            // chunk 0 = [10,20]; chunk 1 unwritten; chunk 2 = [50,60].
            ds.write_chunk(0, &i32_bytes(&[10, 20])).unwrap();
            ds.write_chunk(2, &i32_bytes(&[50, 60])).unwrap();
            ds.extend(&[6]).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("vals").unwrap();
            let all = ds.read_raw::<i32>().unwrap();
            assert_eq!(all, vec![10, 20, -1, -1, 50, 60]);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn fill_value_partial_chunk_padded_with_fill() {
        // A partial trailing chunk flushed at close must pad its unwritten
        // tail with the fill value. That pad sits beyond the logical shape,
        // so it is verified by scanning the on-disk chunk bytes directly.
        let path = temp_path("fill_value_partial_pad");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0])
                .chunk(&[4])
                .max_shape(&[None])
                .fill_value(-9i32)
                .create("vals")
                .unwrap();
            // 3 of 4 frames -> flushed as a partial chunk on close.
            ds.append(&[1i32, 2, 3]).unwrap();
            file.close().unwrap();
        }
        let bytes = std::fs::read(&path).unwrap();
        // Locate the chunk: i32 LE of [1, 2, 3] written contiguously.
        let needle: Vec<u8> = [1i32, 2, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
        let pos = bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("chunk data [1,2,3] not found in file");
        let pad = &bytes[pos + needle.len()..pos + needle.len() + 4];
        assert_eq!(
            pad,
            &(-9i32).to_le_bytes(),
            "partial chunk tail must be padded with fill value -9, got {:?}",
            pad
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn vlen_append_after_reopen_preserves_existing() {
        // Reopening and appending into a partially-written vlen chunk must
        // read-modify-write: the strings already on disk must survive.
        let path = temp_path("vlen_append_reopen");
        {
            let file = H5File::create(&path).unwrap();
            file.create_appendable_vlen_dataset("strs", 4, None)
                .unwrap();
            // 3 of 4 frames -> flushed as a partial chunk on close.
            file.append_vlen_strings("strs", &["a", "b", "c"]).unwrap();
            file.close().unwrap();
        }
        {
            // Append a 4th string -> partial-chunk write into chunk 0.
            let file = H5File::open_rw(&path).unwrap();
            file.append_vlen_strings("strs", &["d"]).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("strs").unwrap();
            let got = ds.read_vlen_strings().unwrap();
            assert_eq!(
                got.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                vec!["a", "b", "c", "d"]
            );
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn fill_value_size_mismatch_errors() {
        let path = temp_path("fill_value_mismatch");
        let writer = crate::io::writer::Hdf5Writer::create(&path).unwrap();
        let dt = <f64 as crate::types::H5Type>::hdf5_type();
        let idx = writer.create_dataset("d", dt, &[4u64]).unwrap();
        // f64 element size is 8; a 4-byte fill value must be rejected.
        assert!(writer.set_dataset_fill_value(idx, vec![0u8; 4]).is_err());
        // The correct width succeeds.
        writer.set_dataset_fill_value(idx, vec![0u8; 8]).unwrap();
        writer.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn datatype_exposes_class_sign_and_byteorder() {
        // The byte width alone cannot tell u8 from i8 (both 1 byte) or i32
        // from f32 (both 4 bytes). datatype() must report the real class and
        // signedness so a reader does not have to guess from element_size.
        use crate::format::messages::datatype::{ByteOrder, DatatypeMessage};

        let path = temp_path("datatype_accessor");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<u8>().shape([3]).create("u8d").unwrap();
            file.new_dataset::<i8>().shape([3]).create("i8d").unwrap();
            file.new_dataset::<i32>().shape([3]).create("i32d").unwrap();
            file.new_dataset::<f32>().shape([3]).create("f32d").unwrap();
            file.close().unwrap();
        }

        let file = H5File::open(&path).unwrap();

        match file.dataset("u8d").unwrap().datatype().unwrap() {
            DatatypeMessage::FixedPoint {
                size,
                signed,
                byte_order,
                ..
            } => {
                assert_eq!(size, 1);
                assert!(!signed, "u8 must be unsigned");
                assert_eq!(byte_order, ByteOrder::LittleEndian);
            }
            other => panic!("expected FixedPoint for u8, got {other:?}"),
        }

        match file.dataset("i8d").unwrap().datatype().unwrap() {
            DatatypeMessage::FixedPoint { size, signed, .. } => {
                assert_eq!(size, 1);
                assert!(signed, "i8 must be signed");
            }
            other => panic!("expected FixedPoint for i8, got {other:?}"),
        }

        match file.dataset("i32d").unwrap().datatype().unwrap() {
            DatatypeMessage::FixedPoint { size, signed, .. } => {
                assert_eq!(size, 4);
                assert!(signed, "i32 must be signed");
            }
            other => panic!("expected FixedPoint for i32, got {other:?}"),
        }

        match file.dataset("f32d").unwrap().datatype().unwrap() {
            DatatypeMessage::FloatingPoint { size, .. } => assert_eq!(size, 4),
            other => panic!("expected FloatingPoint for f32, got {other:?}"),
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn datatype_in_write_mode() {
        let path = temp_path("datatype_write_mode");
        let file = H5File::create(&path).unwrap();
        let ds = file.new_dataset::<f32>().shape([4]).create("d").unwrap();
        assert_eq!(
            ds.datatype().unwrap(),
            <f32 as crate::types::H5Type>::hdf5_type()
        );
        std::fs::remove_file(&path).ok();
    }

    // --- write_chunk_raw (HDF5 direct chunk write) ---------------------------

    /// Extensible-array path: pre-compress with the dataset's pipeline, write
    /// the bytes verbatim via write_chunk_raw (filter_mask = 0), and confirm
    /// the data round-trips through the reader unchanged.
    #[cfg(feature = "deflate")]
    #[test]
    fn write_chunk_raw_ea_roundtrip_mask0() {
        use crate::format::messages::filter::{apply_filters, FilterPipeline};
        let path = temp_path("wcr_ea_mask0");
        let original: Vec<i32> = (0..12).collect();
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0])
                .chunk(&[4])
                .max_shape(&[None])
                .deflate(4)
                .create("v")
                .unwrap();
            assert!(ds.is_chunked());
            let pipeline = FilterPipeline::deflate(4);
            for c in 0..3usize {
                let raw: Vec<u8> = original[c * 4..c * 4 + 4]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let compressed = apply_filters(&pipeline, &raw).unwrap();
                ds.write_chunk_raw(c as u64, &compressed, 0).unwrap();
            }
            ds.set_extent(&[12]).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let v = file.dataset("v").unwrap().read_raw::<i32>().unwrap();
            assert_eq!(v, original);
        }
        std::fs::remove_file(&path).ok();
    }

    /// Fixed-array path (all dimensions bounded): same verbatim write through
    /// the linear-index dispatch, round-tripped through the reader.
    #[cfg(feature = "deflate")]
    #[test]
    fn write_chunk_raw_fixed_array_roundtrip_mask0() {
        use crate::format::messages::filter::{apply_filters, FilterPipeline};
        let path = temp_path("wcr_fa_mask0");
        let original: Vec<i32> = (0..12).collect();
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([12])
                .chunk(&[4])
                .deflate(4)
                .create("v")
                .unwrap();
            assert!(ds.is_chunked());
            let pipeline = FilterPipeline::deflate(4);
            for c in 0..3usize {
                let raw: Vec<u8> = original[c * 4..c * 4 + 4]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let compressed = apply_filters(&pipeline, &raw).unwrap();
                ds.write_chunk_raw(c as u64, &compressed, 0).unwrap();
            }
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let v = file.dataset("v").unwrap().read_raw::<i32>().unwrap();
            assert_eq!(v, original);
        }
        std::fs::remove_file(&path).ok();
    }

    /// The caller-supplied filter_mask must reach the on-disk filtered index
    /// entry (not be hardcoded to 0). Store one chunk uncompressed in a
    /// filtered dataset with mask = 1 (deflate skipped), then reopen and decode
    /// the extensible-array filtered entry to read the mask back at the format
    /// level (independent of the data reader's mask handling).
    #[cfg(feature = "deflate")]
    #[test]
    fn write_chunk_raw_records_filter_mask() {
        let path = temp_path("wcr_records_mask");
        let raw: Vec<u8> = [10i32, 20, 30, 40]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(raw.len(), 16);
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0])
                .chunk(&[4])
                .max_shape(&[None])
                .deflate(4)
                .create("v")
                .unwrap();
            // mask = 1: bit 0 set => filter 0 (deflate) was skipped, so the
            // chunk is stored uncompressed (its raw bytes).
            ds.write_chunk_raw(0, &raw, 1).unwrap();
            ds.set_extent(&[4]).unwrap();
            file.close().unwrap();
        }
        // Reopen the writer; open_append decodes the filtered index block from
        // disk, so the entry reflects exactly what was committed.
        {
            let w = crate::io::writer::Hdf5Writer::open_append(&path).unwrap();
            let idx = w.dataset_index("v").unwrap().unwrap();
            let ds = w.ds(idx);
            let m = ds.lock();
            let entry = &m
                .chunked
                .as_ref()
                .and_then(crate::io::writer::IndexState::allocated)
                .unwrap()
                .filt_iblk
                .as_ref()
                .unwrap()
                .elements[0];
            assert_eq!(entry.filter_mask, 1, "filter_mask must round-trip to disk");
            assert_eq!(entry.nbytes, 16, "uncompressed chunk stored verbatim");
        }
        std::fs::remove_file(&path).ok();
    }

    /// Reader honors a per-chunk filter_mask (EA): one chunk is stored
    /// compressed (mask 0), the next stored raw with deflate skipped (mask 1),
    /// in the same dataset. A correct reader skips deflate for chunk 1 only;
    /// ignoring the mask would feed raw bytes through inflate and corrupt them.
    /// A chunk whose stored stream decodes to less than its image fails a
    /// read that reaches it, whether the read laid the fill down first (a plan
    /// that leaves output uncovered — here the unallocated middle chunk) or
    /// decodes into the output itself; libhdf5 keeps what it decoded.
    #[cfg(feature = "deflate")]
    #[test]
    fn a_chunk_that_decodes_short_of_its_image_is_refused() {
        use crate::format::messages::filter::{apply_filters, FilterPipeline};
        let path = temp_path("short_chunk_image_refused");
        let pipeline = FilterPipeline::deflate(4);
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0])
                .chunk(&[4])
                .max_shape(&[None])
                .fill_value(-1i32)
                .deflate(4)
                .create("v")
                .unwrap();
            // Chunk 0 carries two elements where its image wants four.
            let short: Vec<u8> = [7i32, 8].iter().flat_map(|v| v.to_le_bytes()).collect();
            ds.write_chunk_raw(0, &apply_filters(&pipeline, &short).unwrap(), 0)
                .unwrap();
            // Chunk 1 is never written; chunk 2 is whole.
            let whole: Vec<u8> = [9i32, 10, 11, 12]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            ds.write_chunk_raw(2, &apply_filters(&pipeline, &whole).unwrap(), 0)
                .unwrap();
            ds.set_extent(&[12]).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("v").unwrap();
            assert!(ds.read_raw::<i32>().is_err());
            // The same verdict when the plan covers every output byte, so no
            // fill goes down first: chunks 0 and 2 alone.
            assert!(ds.read_slice::<i32>(&[0], &[4]).is_err());
            assert_eq!(
                ds.read_slice::<i32>(&[8], &[4]).unwrap(),
                vec![9, 10, 11, 12]
            );
        }
        std::fs::remove_file(&path).ok();
    }

    /// The staged spelling of the case above: a selection that takes only part
    /// of the short chunk decodes it into a buffer sized from the layout, and
    /// fails there too, inside the decoded bytes as past them.
    #[cfg(feature = "deflate")]
    #[test]
    fn a_staged_chunk_that_decodes_short_is_refused() {
        use crate::format::messages::filter::{apply_filters, FilterPipeline};
        let path = temp_path("short_chunk_image_staged");
        let pipeline = FilterPipeline::deflate(4);
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0])
                .chunk(&[4])
                .max_shape(&[None])
                .fill_value(-1i32)
                .deflate(4)
                .create("v")
                .unwrap();
            let short: Vec<u8> = [7i32, 8].iter().flat_map(|v| v.to_le_bytes()).collect();
            ds.write_chunk_raw(0, &apply_filters(&pipeline, &short).unwrap(), 0)
                .unwrap();
            ds.set_extent(&[4]).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("v").unwrap();
            assert!(ds.read_slice::<i32>(&[0], &[2]).is_err());
            assert!(ds.read_slice::<i32>(&[1], &[2]).is_err());
        }
        std::fs::remove_file(&path).ok();
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn write_chunk_raw_ea_per_chunk_mask_roundtrip() {
        use crate::format::messages::filter::{apply_filters, FilterPipeline};
        let path = temp_path("wcr_ea_per_chunk_mask");
        let original: Vec<i32> = (0..8).collect();
        let pipeline = FilterPipeline::deflate(4);
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0])
                .chunk(&[4])
                .max_shape(&[None])
                .deflate(4)
                .create("v")
                .unwrap();
            let raw0: Vec<u8> = original[0..4]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            // chunk 0: compressed through the pipeline, mask 0.
            ds.write_chunk_raw(0, &apply_filters(&pipeline, &raw0).unwrap(), 0)
                .unwrap();
            let raw1: Vec<u8> = original[4..8]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            // chunk 1: stored uncompressed, mask 1 (deflate skipped).
            ds.write_chunk_raw(1, &raw1, 1).unwrap();
            ds.set_extent(&[8]).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let v = file.dataset("v").unwrap().read_raw::<i32>().unwrap();
            assert_eq!(v, original);
        }
        std::fs::remove_file(&path).ok();
    }

    /// Reader honors a per-chunk filter_mask (fixed array): same mixed
    /// compressed/raw chunks as the EA case, through the fixed-array index.
    #[cfg(feature = "deflate")]
    #[test]
    fn write_chunk_raw_fixed_array_per_chunk_mask_roundtrip() {
        use crate::format::messages::filter::{apply_filters, FilterPipeline};
        let path = temp_path("wcr_fa_per_chunk_mask");
        let original: Vec<i32> = (0..8).collect();
        let pipeline = FilterPipeline::deflate(4);
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([8])
                .chunk(&[4])
                .deflate(4)
                .create("v")
                .unwrap();
            let raw0: Vec<u8> = original[0..4]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            ds.write_chunk_raw(0, &apply_filters(&pipeline, &raw0).unwrap(), 0)
                .unwrap();
            let raw1: Vec<u8> = original[4..8]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            ds.write_chunk_raw(1, &raw1, 1).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let v = file.dataset("v").unwrap().read_raw::<i32>().unwrap();
            assert_eq!(v, original);
        }
        std::fs::remove_file(&path).ok();
    }

    /// An unfiltered chunk index has no slot for a stored size or mask, so a
    /// direct chunk write must be rejected rather than silently dropping them.
    #[test]
    fn write_chunk_raw_rejects_unfiltered() {
        let path = temp_path("wcr_unfiltered");
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([0])
            .chunk(&[4])
            .max_shape(&[None])
            .create("v")
            .unwrap();
        let err = ds.write_chunk_raw(0, &[0u8; 16], 0).unwrap_err();
        assert!(
            err.to_string().contains("filtered dataset"),
            "expected a filtered-dataset error, got: {err}"
        );
        std::fs::remove_file(&path).ok();
    }

    /// Two or more unlimited dimensions leave no fixed chunk grid for a linear
    /// index to mean anything against, so the linear entry point points the
    /// caller at the coordinate-addressed one rather than guessing a grid.
    #[test]
    fn write_chunk_raw_sends_btree_v2_to_the_coordinate_form() {
        let path = temp_path("wcr_btree2");
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([0, 0])
            .chunk(&[2, 2])
            .max_shape(&[None, None])
            .create("grid")
            .unwrap();
        let err = ds.write_chunk_raw(0, &[0u8; 16], 0).unwrap_err();
        assert!(
            err.to_string().contains("write_chunk_raw_at"),
            "expected a pointer to the coordinate form, got: {err}"
        );
        std::fs::remove_file(&path).ok();
    }

    /// Direct chunk writes on a v2-B-tree index: the bytes are stored verbatim
    /// and the type-11 record carries their size and the caller's mask, so a
    /// chunk written with the pipeline skipped (mask 1) reads back as the raw
    /// bytes while one written compressed (mask 0) is decompressed.
    #[cfg(feature = "deflate")]
    #[test]
    fn write_chunk_raw_at_round_trips_on_btree_v2() {
        use crate::format::messages::filter::{apply_filters, FilterPipeline};

        let path = temp_path("wcr_at_btree2");
        let raw0: Vec<u8> = (0..4i32).flat_map(|v| v.to_le_bytes()).collect();
        let raw1: Vec<u8> = (100..104i32).flat_map(|v| v.to_le_bytes()).collect();
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0, 0])
                .chunk(&[2, 2])
                .max_shape(&[None, None])
                .deflate(6)
                .create("grid")
                .unwrap();
            let pipeline = FilterPipeline::deflate(6);
            // Chunk (0,0): pipeline already applied upstream, mask 0.
            ds.write_chunk_raw_at(&[0, 0], &apply_filters(&pipeline, &raw0).unwrap(), 0)
                .unwrap();
            // Chunk (1,1): stored uncompressed, mask 1 says filter 0 was skipped.
            ds.write_chunk_raw_at(&[1, 1], &raw1, 1).unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("grid").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![4, 4]);
        let all = ds.read_raw::<i32>().unwrap();
        // Chunk (0,0) occupies rows 0..2, columns 0..2.
        assert_eq!([all[0], all[1], all[4], all[5]], [0, 1, 2, 3]);
        // Chunk (1,1) occupies rows 2..4, columns 2..4.
        assert_eq!([all[10], all[11], all[14], all[15]], [100, 101, 102, 103]);
        drop(file);
        std::fs::remove_file(&path).ok();
    }

    /// The coordinate form is not BT2-only: it addresses an extensible- or
    /// fixed-array dataset's grid just as well, and records the same mask.
    #[cfg(feature = "deflate")]
    #[test]
    fn write_chunk_raw_at_round_trips_on_the_array_indexes() {
        for (label, max_shape) in [
            ("wcr_at_ea", Some(vec![None, Some(4u64)])),
            ("wcr_at_fa", None),
        ] {
            let path = temp_path(label);
            let raw: Vec<u8> = (0..8i32).flat_map(|v| v.to_le_bytes()).collect();
            {
                let file = H5File::create(&path).unwrap();
                let mut b = file
                    .new_dataset::<i32>()
                    .shape([4u64, 4])
                    .chunk(&[2, 4])
                    .deflate(6);
                if let Some(ref ms) = max_shape {
                    b = b.max_shape(ms);
                }
                let ds = b.create("grid").unwrap();
                // Row-of-chunks 1, stored uncompressed with filter 0 skipped.
                ds.write_chunk_raw_at(&[1, 0], &raw, 1).unwrap();
                file.close().unwrap();
            }
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("grid").unwrap();
            let all = ds.read_raw::<i32>().unwrap();
            assert_eq!(&all[8..16], &(0..8).collect::<Vec<i32>>()[..], "{label}");
            drop(file);
            std::fs::remove_file(&path).ok();
        }
    }

    /// A direct write hands over caller-supplied bytes, so the v2 B-tree's
    /// chunk-size field can overflow just as the array indexes' can. A 4-byte
    /// chunk gives chunk_size_len = 2 (max 65535).
    #[cfg(feature = "deflate")]
    #[test]
    fn write_chunk_raw_at_rejects_an_oversized_btree_v2_chunk() {
        let path = temp_path("wcr_at_oversized");
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([0, 0])
            .chunk(&[1, 1])
            .max_shape(&[None, None])
            .deflate(4)
            .create("grid")
            .unwrap();
        let err = ds
            .write_chunk_raw_at(&[0, 0], &vec![0u8; 70000], 0)
            .unwrap_err();
        assert!(
            err.to_string().contains("does not fit"),
            "expected a chunk-size-field overflow error, got: {err}"
        );
        std::fs::remove_file(&path).ok();
    }

    /// An unfiltered v2 B-tree record has no slot for a stored size or mask,
    /// the same reason the array indexes reject a direct write.
    #[test]
    fn write_chunk_raw_at_rejects_an_unfiltered_btree_v2() {
        let path = temp_path("wcr_at_unfiltered");
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([0, 0])
            .chunk(&[2, 2])
            .max_shape(&[None, None])
            .create("grid")
            .unwrap();
        let err = ds.write_chunk_raw_at(&[0, 0], &[0u8; 16], 0).unwrap_err();
        assert!(
            err.to_string().contains("filtered dataset"),
            "expected a filtered-dataset error, got: {err}"
        );
        std::fs::remove_file(&path).ok();
    }

    /// A stored size that does not fit the index's chunk-size field must error
    /// (libhdf5 H5D_CHUNK_ENCODE_SIZE_CHECK) instead of truncating silently.
    /// A 4-byte chunk (chunk[1] of i32) has chunk_size_len = 2 (max 65535), so
    /// a 70000-byte stored chunk overflows it.
    #[cfg(feature = "deflate")]
    #[test]
    fn write_chunk_raw_rejects_oversized_chunk() {
        let path = temp_path("wcr_oversized");
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([0])
            .chunk(&[1])
            .max_shape(&[None])
            .deflate(4)
            .create("v")
            .unwrap();
        let err = ds.write_chunk_raw(0, &vec![0u8; 70000], 0).unwrap_err();
        assert!(
            err.to_string().contains("does not fit"),
            "expected a chunk-size-field overflow error, got: {err}"
        );
        std::fs::remove_file(&path).ok();
    }

    // ---- issue #5: runtime-width fixed-string reading ----------------------

    use crate::format::messages::datatype::{
        BitPad, CompoundMember, DatatypeMessage, FloatNormalization,
    };

    /// Build a 1-D fixed-string dataset of `width` bytes per element from raw
    /// element images, optionally chunked and deflated.
    fn write_fixed_string_dataset(
        path: &std::path::Path,
        dt: DatatypeMessage,
        width: usize,
        elems: &[&[u8]],
        compressed: bool,
    ) {
        let mut raw = Vec::with_capacity(elems.len() * width);
        for e in elems {
            assert!(e.len() <= width);
            raw.extend_from_slice(e);
            raw.resize(raw.len() + (width - e.len()), 0);
        }
        let file = H5File::create(path).unwrap();
        let mut b = file
            .new_dataset::<u8>()
            .datatype(dt)
            .shape([elems.len() as u64]);
        if compressed {
            b = b.chunk(&[2]).deflate(6);
        }
        let ds = b.create("labels").unwrap();
        ds.write_raw_bytes(&raw).unwrap();
        file.close().unwrap();
    }

    /// The width is whatever the file says, so one call reads a 24-byte label
    /// column and a 100-byte one. Producers like VASP pick it per dataset.
    #[test]
    fn read_strings_handles_any_fixed_width() {
        for width in [4usize, 24, 100] {
            let path = temp_path(&format!("fixed_str_{width}"));
            write_fixed_string_dataset(
                &path,
                DatatypeMessage::fixed_string(width as u32),
                width,
                &[b"ab", b"cde", b""],
                false,
            );
            let file = H5File::open(&path).unwrap();
            let got = file.dataset("labels").unwrap().read_strings().unwrap();
            assert_eq!(got, vec!["ab", "cde", ""], "width {width}");
            std::fs::remove_file(&path).ok();
        }
    }

    /// Each padding rule decides where the value ends. Null-terminated and
    /// null-padded both stop at the first NUL and ignore the bytes after it;
    /// space-padded strips only a tail of spaces, so an embedded NUL is
    /// content there.
    ///
    /// Checked against libhdf5 1.14.6: reading this same `"ab\0X\0\0"`
    /// null-padded element into a wider null-terminated destination gives
    /// `"ab"`, and reading a space-padded `"a\0b     "` gives `"a\0b"` —
    /// `H5T__conv_s_s` runs the same `!s[nchars]` loop for both null rules.
    #[test]
    fn read_strings_honors_every_padding_rule() {
        // "ab" then a NUL then trailing junk that both null rules must drop.
        let elem: &[u8] = b"ab\0X\0\0";
        for (padding, want) in [(0u8, "ab"), (1, "ab")] {
            let path = temp_path(&format!("fixed_pad_{padding}"));
            write_fixed_string_dataset(
                &path,
                DatatypeMessage::FixedString {
                    size: 6,
                    padding,
                    charset: 0,
                },
                6,
                &[elem],
                false,
            );
            let file = H5File::open(&path).unwrap();
            let got = file.dataset("labels").unwrap().read_strings().unwrap();
            assert_eq!(got, vec![want.to_string()], "padding {padding}");
            std::fs::remove_file(&path).ok();
        }
        // Space-padded keeps interior spaces and strips only the tail.
        let path = temp_path("fixed_pad_2");
        write_fixed_string_dataset(
            &path,
            DatatypeMessage::FixedString {
                size: 8,
                padding: 2,
                charset: 0,
            },
            8,
            &[b"a b     "],
            false,
        );
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("labels").unwrap().read_strings().unwrap(),
            vec!["a b".to_string()]
        );
        std::fs::remove_file(&path).ok();

        // ... and an embedded NUL, which no space rule marks as an end.
        let path = temp_path("fixed_pad_2_nul");
        write_fixed_string_dataset(
            &path,
            DatatypeMessage::FixedString {
                size: 8,
                padding: 2,
                charset: 0,
            },
            8,
            &[b"a\0b     "],
            false,
        );
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("labels").unwrap().read_strings().unwrap(),
            vec!["a\0b".to_string()]
        );
        std::fs::remove_file(&path).ok();
    }

    /// A reserved padding or character-set code is an error naming the element,
    /// not a guess.
    #[test]
    fn read_strings_rejects_reserved_datatype_codes() {
        for (padding, charset, want) in [(3u8, 0u8, "padding rule 3"), (0, 7, "character set 7")] {
            let path = temp_path(&format!("fixed_reserved_{padding}_{charset}"));
            write_fixed_string_dataset(
                &path,
                DatatypeMessage::FixedString {
                    size: 4,
                    padding,
                    charset,
                },
                4,
                &[b"ab"],
                false,
            );
            let file = H5File::open(&path).unwrap();
            let err = file
                .dataset("labels")
                .unwrap()
                .read_strings()
                .unwrap_err()
                .to_string();
            assert!(err.contains(want), "got: {err}");
            std::fs::remove_file(&path).ok();
        }
    }

    /// A compound of one 4-byte member `x` stored in `order` at offset 0,
    /// and one byte of padding.
    fn padded_compound(order: crate::format::messages::datatype::ByteOrder) -> DatatypeMessage {
        DatatypeMessage::Compound {
            size: 5,
            members: vec![CompoundMember {
                name: "x".into(),
                offset: 0,
                datatype: uint(order, 4),
            }],
        }
    }

    fn uint(order: crate::format::messages::datatype::ByteOrder, size: u32) -> DatatypeMessage {
        DatatypeMessage::FixedPoint {
            size,
            byte_order: order,
            signed: false,
            bit_offset: 0,
            bit_precision: (size * 8) as u16,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
        }
    }

    /// A compound holding a VAX float, which has no host image.
    fn vax_compound() -> DatatypeMessage {
        let mut vax = DatatypeMessage::f32_type();
        if let DatatypeMessage::FloatingPoint { byte_order, .. } = &mut vax {
            *byte_order = crate::format::messages::datatype::ByteOrder::Vax;
        }
        DatatypeMessage::Compound {
            size: 4,
            members: vec![CompoundMember {
                name: "v".into(),
                offset: 0,
                datatype: vax,
            }],
        }
    }

    /// The typed read paths reinterpret the element image, so it has to be
    /// the host's first. A scalar is swapped; a composite converts member by
    /// member, over the bytes a caller's buffer holds and over zeros in the
    /// read's own.
    #[test]
    fn read_host_image_converts_scalars_and_composites() {
        use crate::dataset::{read_host_image, FOREIGN_BYTE_ORDER, HOST_BYTE_ORDER};
        use crate::format::defined::Byte;
        use crate::io::file_handle::ReadDst;

        let foreign = FOREIGN_BYTE_ORDER;
        let host = |stored: &[u8], dt: &DatatypeMessage, width, out: &mut [u8], dst| {
            // SAFETY: the read stores only bytes.
            let out = unsafe { Byte::as_uninit(out) };
            read_host_image(out, dt, width, dst, |buf, _| {
                Byte::copy_in(buf, stored);
                Ok(())
            })
        };
        let fresh = |stored: &[u8], dt: &DatatypeMessage, width| {
            let mut out = vec![0xee; stored.len()];
            host(stored, dt, width, &mut out, ReadDst::Fresh).map(|()| out)
        };

        // Foreign order: each element is reversed, elementwise.
        let got = fresh(&[1, 2, 3, 4, 5, 6, 7, 8], &uint(foreign, 4), 4).unwrap();
        assert_eq!(got, [4, 3, 2, 1, 8, 7, 6, 5]);

        // Host order: untouched.
        let got = fresh(&[1, 2, 3, 4], &uint(HOST_BYTE_ORDER, 4), 4).unwrap();
        assert_eq!(got, [1, 2, 3, 4]);

        // One byte wide: no order to convert.
        let got = fresh(&[1, 2, 3, 4], &uint(foreign, 1), 1).unwrap();
        assert_eq!(got, [1, 2, 3, 4]);

        // An enum stores its values in its base type's order.
        let enumeration = DatatypeMessage::Enum {
            base: Box::new(uint(foreign, 2)),
            members: Vec::new(),
        };
        assert_eq!(fresh(&[1, 2], &enumeration, 2).unwrap(), [2, 1]);

        // A string has no byte order at all.
        let got = fresh(b"abcd", &DatatypeMessage::fixed_string(4), 4).unwrap();
        assert_eq!(got, b"abcd");

        // A compound whose members are all host-order is the image itself,
        // its padding included.
        let image = [1u8, 2, 3, 4, 9];
        let got = fresh(&image, &padded_compound(HOST_BYTE_ORDER), 5).unwrap();
        assert_eq!(got, image);

        // One that is not converts its members, its padding the
        // destination's: zero in the read's own buffer, kept in the caller's.
        let got = fresh(&image, &padded_compound(foreign), 5).unwrap();
        assert_eq!(got, [4, 3, 2, 1, 0]);
        let mut out = [0x77; 5];
        host(
            &image,
            &padded_compound(foreign),
            5,
            &mut out,
            ReadDst::Reused,
        )
        .unwrap();
        assert_eq!(out, [4, 3, 2, 1, 0x77]);

        // A VAX member has no host image and is refused.
        let err = fresh(&[1, 2, 3, 4], &vax_compound(), 4)
            .expect_err("a VAX compound was reinterpreted")
            .to_string();
        assert!(err.contains("read_raw_bytes"), "got: {err}");
    }

    /// The write direction answers for exactly the types the read direction
    /// does — same classifier — and borrows the caller's bytes whenever the
    /// declared order is already the host's.
    #[test]
    fn to_stored_byte_order_converts_scalars_and_composites() {
        use crate::dataset::{to_stored_byte_order, FOREIGN_BYTE_ORDER, HOST_BYTE_ORDER};
        use std::borrow::Cow;

        // Declared foreign: each element is reversed on the way out.
        let host = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let stored = to_stored_byte_order(&host, &uint(FOREIGN_BYTE_ORDER, 4), 4).unwrap();
        assert_eq!(&*stored, &[4, 3, 2, 1, 8, 7, 6, 5]);
        assert!(matches!(stored, Cow::Owned(_)), "a swap needs its own copy");

        // Declared host order: handed through without a copy.
        let stored = to_stored_byte_order(&host, &uint(HOST_BYTE_ORDER, 4), 4).unwrap();
        assert!(matches!(stored, Cow::Borrowed(_)), "no copy without a swap");
        assert_eq!(&*stored, &host);

        // One byte wide: no order to lay out.
        let stored = to_stored_byte_order(&host, &uint(FOREIGN_BYTE_ORDER, 1), 1).unwrap();
        assert_eq!(&*stored, &host);

        // An enum stores its values in its base type's order.
        let enumeration = DatatypeMessage::Enum {
            base: Box::new(uint(FOREIGN_BYTE_ORDER, 2)),
            members: Vec::new(),
        };
        let stored = to_stored_byte_order(&[1u8, 2], &enumeration, 2).unwrap();
        assert_eq!(&*stored, &[2, 1]);

        // A compound of host-order members is its image; one declaring the
        // foreign order for a member converts it over zeros, as a fill value
        // converts.
        let image = [1u8, 2, 3, 4, 9];
        let stored = to_stored_byte_order(&image, &padded_compound(HOST_BYTE_ORDER), 5).unwrap();
        assert_eq!(&*stored, &image);
        let stored = to_stored_byte_order(&image, &padded_compound(FOREIGN_BYTE_ORDER), 5).unwrap();
        assert_eq!(&*stored, &[4, 3, 2, 1, 0]);

        // A VAX member has no host image to convert from.
        let err = to_stored_byte_order(&[1u8, 2, 3, 4], &vax_compound(), 4)
            .expect_err("a VAX compound was written from host bytes")
            .to_string();
        assert!(err.contains("write_raw_bytes"), "got: {err}");
    }

    /// The declared character set is enforced: a byte that cannot be decoded is
    /// an error naming the element, and the lossy call is what accepts the file
    /// instead of a silent substitution here.
    #[test]
    fn read_strings_enforces_the_character_set_and_lossy_does_not() {
        // Latin-1 "é" (0xE9) in a dataset that declares ASCII, and a lone 0xFF
        // in one that declares UTF-8.
        for (charset, bytes, want) in [
            (0u8, b"caf\xe9".as_slice(), "ASCII character set"),
            (1, b"a\xff".as_slice(), "not valid UTF-8"),
        ] {
            let path = temp_path(&format!("fixed_charset_{charset}"));
            write_fixed_string_dataset(
                &path,
                DatatypeMessage::FixedString {
                    size: 6,
                    padding: 1,
                    charset,
                },
                6,
                &[b"ok", bytes],
                false,
            );
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("labels").unwrap();
            let err = ds.read_strings().unwrap_err().to_string();
            assert!(err.contains(want) && err.contains("string 1"), "got: {err}");
            let lossy = ds.read_strings_lossy().unwrap();
            assert_eq!(lossy[0], "ok");
            assert_eq!(
                lossy[1].chars().next().unwrap(),
                if charset == 0 { 'c' } else { 'a' }
            );
            std::fs::remove_file(&path).ok();
        }
    }

    /// Valid multi-byte UTF-8 survives, and the trailing NUL padding does not
    /// split a character.
    #[test]
    fn read_strings_reads_utf8_fixed_strings() {
        let path = temp_path("fixed_utf8");
        write_fixed_string_dataset(
            &path,
            DatatypeMessage::fixed_string_utf8(12),
            12,
            &["héllo".as_bytes(), "안녕".as_bytes()],
            false,
        );
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("labels").unwrap().read_strings().unwrap(),
            vec!["héllo".to_string(), "안녕".to_string()]
        );
        std::fs::remove_file(&path).ok();
    }

    /// The decode sits on the decoded raw-data path, so a chunked and deflated
    /// dataset reads the same as a contiguous one.
    #[cfg(feature = "deflate")]
    #[test]
    fn read_strings_reads_a_compressed_fixed_string_dataset() {
        let path = temp_path("fixed_str_deflate");
        write_fixed_string_dataset(
            &path,
            DatatypeMessage::fixed_string(16),
            16,
            &[b"alpha", b"beta", b"gamma", b"delta", b"epsilon"],
            true,
        );
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("labels").unwrap().read_strings().unwrap(),
            vec!["alpha", "beta", "gamma", "delta", "epsilon"]
        );
        std::fs::remove_file(&path).ok();
    }

    /// One call covers both string datatypes, so a caller need not branch on
    /// which one the file used.
    #[test]
    fn read_strings_also_reads_variable_length_strings() {
        let path = temp_path("read_strings_vlen");
        {
            let file = H5File::create(&path).unwrap();
            file.write_vlen_strings("names", &["alpha", "", "안녕"])
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("names").unwrap().read_strings().unwrap(),
            vec!["alpha".to_string(), String::new(), "안녕".to_string()]
        );
        std::fs::remove_file(&path).ok();
    }

    /// A file declaring a zero-width fixed string does not open, as libhdf5
    /// refuses a zero-sized datatype. Nothing in this crate writes one, so the
    /// test patches the width in the encoded datatype message down to zero and
    /// re-stamps the object header's checksum over the result.
    #[test]
    fn a_zero_width_fixed_string_dataset_does_not_open() {
        use crate::format::checksum::checksum_metadata;
        use crate::format::object_header::OHDR_SIGNATURE;

        let path = temp_path("fixed_str_zero_width");
        write_fixed_string_dataset(
            &path,
            DatatypeMessage::fixed_string(37),
            37,
            &[b"ab", b"cd"],
            false,
        );

        // Version 1 string datatype: class|version, padding|charset, two
        // reserved bytes, then the width as a little-endian u32. The width is
        // 37 so the eight bytes occur once in the file.
        let mut bytes = std::fs::read(&path).unwrap();
        let needle = [0x13u8, 0, 0, 0, 37, 0, 0, 0];
        let at = bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("encoded fixed-string datatype message");
        assert!(
            !bytes[at + 1..].windows(needle.len()).any(|w| w == needle),
            "the datatype message pattern is not unique in the file"
        );

        // The enclosing v2 object header ends in a checksum over everything
        // from its signature onwards; find the offset where the stored value
        // still agrees, so the patched header can be re-stamped there.
        let ohdr = bytes[..at]
            .windows(4)
            .rposition(|w| w == OHDR_SIGNATURE)
            .expect("enclosing object header");
        let cksum_at = (at + needle.len()..bytes.len() - 4)
            .find(|&e| {
                u32::from_le_bytes(bytes[e..e + 4].try_into().unwrap())
                    == checksum_metadata(&bytes[ohdr..e])
            })
            .expect("object header checksum");

        bytes[at + 4..at + 8].copy_from_slice(&0u32.to_le_bytes());
        let fixed = checksum_metadata(&bytes[ohdr..cksum_at]);
        bytes[cksum_at..cksum_at + 4].copy_from_slice(&fixed.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();

        let file = H5File::open(&path).unwrap();
        let err = file
            .dataset("labels")
            .err()
            .expect("a zero-sized datatype opened")
            .to_string();
        assert!(err.contains("datatype size is zero"), "got: {err}");
        std::fs::remove_file(&path).ok();
    }

    /// A non-string dataset is an error, not an attempt to reinterpret bytes.
    #[test]
    fn read_strings_rejects_a_non_string_dataset() {
        let path = temp_path("read_strings_numeric");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<i32>().shape([3]).create("nums").unwrap();
            ds.write_raw(&[1i32, 2, 3]).unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        let err = file
            .dataset("nums")
            .unwrap()
            .read_strings()
            .unwrap_err()
            .to_string();
        assert!(err.contains("only for string datasets"), "got: {err}");
        std::fs::remove_file(&path).ok();
    }

    // ---- issue #6: random updates to vlen string datasets ------------------

    /// One element changes; the extent and every other element stay as they
    /// were, on a contiguous vlen dataset.
    #[test]
    fn write_vlen_strings_slice_replaces_one_element() {
        let path = temp_path("vlen_slice_contig");
        {
            let file = H5File::create(&path).unwrap();
            file.write_vlen_strings("notes", &["a", "b", "c", "d"])
                .unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open_rw(&path).unwrap();
            file.dataset_writer("notes")
                .unwrap()
                .write_vlen_strings_slice(1, &["replacement"])
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("notes").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![4]);
        assert_eq!(
            ds.read_vlen_strings().unwrap(),
            vec!["a", "replacement", "c", "d"]
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn write_vlen_strings_slice_into_a_compact_dataset() {
        let path = temp_path("vlen_slice_compact");
        {
            let writer = crate::io::Hdf5Writer::create(&path).unwrap();
            writer
                .create_compact_dataset(
                    "s",
                    crate::format::messages::datatype::DatatypeMessage::vlen_string_utf8(),
                    crate::format::messages::dataspace::DataspaceMessage::simple(&[3]),
                )
                .unwrap();
            writer.close().unwrap();
        }
        {
            let file = H5File::open_rw(&path).unwrap();
            let ds = file.dataset("s").unwrap();
            ds.write_vlen_strings_slice(0, &["a", "b", "c"]).unwrap();
            ds.write_vlen_strings_slice(1, &["bb"]).unwrap();
            assert_eq!(ds.read_vlen_strings().unwrap(), ["a", "bb", "c"]);
            drop(ds);
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("s").unwrap().read_vlen_strings().unwrap(),
            ["a", "bb", "c"]
        );
        std::fs::remove_file(&path).ok();
    }

    /// The same on an appendable chunked dataset, across a reopen, over a range
    /// that spans a chunk boundary.
    #[test]
    fn write_vlen_strings_slice_spans_chunks_after_reopen() {
        let path = temp_path("vlen_slice_chunked");
        {
            let file = H5File::create(&path).unwrap();
            file.create_appendable_vlen_dataset("notes", 2, None)
                .unwrap();
            let all: Vec<String> = (0..6).map(|i| format!("v{i}")).collect();
            let refs: Vec<&str> = all.iter().map(|s| s.as_str()).collect();
            file.append_vlen_strings("notes", &refs).unwrap();
            file.close().unwrap();
        }
        {
            // Elements 1..4 cross the 2-element chunk boundary twice.
            let file = H5File::open_rw(&path).unwrap();
            file.dataset_writer("notes")
                .unwrap()
                .write_vlen_strings_slice(1, &["x", "y", "z"])
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("notes").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![6]);
        assert_eq!(
            ds.read_vlen_strings().unwrap(),
            vec!["v0", "x", "y", "z", "v4", "v5"]
        );
        std::fs::remove_file(&path).ok();
    }

    /// Elements the append buffer still holds are not on disk yet; the
    /// update flushes them to their chunks first, so the flush at close has
    /// nothing left to write the pre-update reference over.
    #[test]
    fn write_vlen_strings_slice_updates_buffered_elements() {
        let path = temp_path("vlen_slice_buffered");
        {
            let file = H5File::create(&path).unwrap();
            file.create_appendable_vlen_dataset("notes", 4, None)
                .unwrap();
            // 3 of a 4-element chunk: all three stay in the append buffer.
            file.append_vlen_strings("notes", &["a", "b", "c"]).unwrap();
            file.dataset_writer("notes")
                .unwrap()
                .write_vlen_strings_slice(1, &["patched"])
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("notes").unwrap().read_vlen_strings().unwrap(),
            vec!["a", "patched", "c"]
        );
        std::fs::remove_file(&path).ok();
    }

    /// A range past the end is rejected before anything is written, and an
    /// empty batch costs the file nothing — without the early return it would
    /// still allocate and write an empty global-heap collection.
    #[test]
    fn write_vlen_strings_slice_checks_its_range() {
        let build = |name: &str, empty_call: bool| {
            let path = temp_path(name);
            let file = H5File::create(&path).unwrap();
            file.write_vlen_strings("notes", &["a", "b"]).unwrap();
            let ds = file.dataset_writer("notes").unwrap();
            let err = ds
                .write_vlen_strings_slice(1, &["x", "y"])
                .unwrap_err()
                .to_string();
            assert!(err.contains("exceeds extent 2"), "got: {err}");
            if empty_call {
                ds.write_vlen_strings_slice(0, &[]).unwrap();
            }
            file.close().unwrap();
            path
        };

        let with_empty = build("vlen_slice_range", true);
        let control = build("vlen_slice_range_control", false);
        assert_eq!(
            std::fs::metadata(&with_empty).unwrap().len(),
            std::fs::metadata(&control).unwrap().len(),
            "the rejected and empty calls must leave the file untouched"
        );

        let file = H5File::open(&with_empty).unwrap();
        assert_eq!(
            file.dataset("notes").unwrap().read_vlen_strings().unwrap(),
            vec!["a", "b"]
        );
        std::fs::remove_file(&with_empty).ok();
        std::fs::remove_file(&control).ok();
    }

    /// The element offset is one-dimensional, so a multi-dimensional dataset is
    /// rejected rather than silently indexed along the first axis.
    #[test]
    fn write_vlen_strings_slice_rejects_a_multidimensional_dataset() {
        let path = temp_path("vlen_slice_2d");
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<u8>()
            .datatype(DatatypeMessage::vlen_string_utf8())
            .shape([2, 3])
            .create("grid")
            .unwrap();
        let err = ds
            .write_vlen_strings_slice(0, &["x"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("1-dimension datasets"), "got: {err}");
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// A `&str` is UTF-8, so writing a non-ASCII one into a dataset that
    /// declares the ASCII character set would mislabel the bytes.
    #[test]
    fn write_vlen_strings_slice_enforces_the_ascii_character_set() {
        let path = temp_path("vlen_slice_ascii");
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<u8>()
            .datatype(DatatypeMessage::vlen_string_ascii())
            .shape([3])
            .create("notes")
            .unwrap();
        let err = ds
            .write_vlen_strings_slice(0, &["ok", "안녕"])
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("string 1") && err.contains("is not ASCII"),
            "got: {err}"
        );
        ds.write_vlen_strings_slice(0, &["ok", "fine"]).unwrap();
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// A numeric dataset is rejected: its elements are not vlen references and
    /// writing one would corrupt the column.
    #[test]
    fn write_vlen_strings_slice_rejects_a_non_vlen_dataset() {
        let path = temp_path("vlen_slice_numeric");
        let file = H5File::create(&path).unwrap();
        let ds = file.new_dataset::<i32>().shape([3]).create("nums").unwrap();
        ds.write_raw(&[1i32, 2, 3]).unwrap();
        let err = ds
            .write_vlen_strings_slice(0, &["x"])
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("only for variable-length string datasets"),
            "got: {err}"
        );
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    // ---- superseded global heap objects (libhdf5 H5HG_remove parity) -------

    /// Repeatedly replacing the same element must not grow the file per
    /// update: the collection each update supersedes is freed and the next
    /// update's collection lands in that block. Without the release every
    /// update costs another `H5HG_MINALLOC` (4096) bytes.
    #[test]
    fn write_vlen_strings_slice_reuses_the_freed_heap_block() {
        let size_after = |updates: usize| {
            let path = temp_path(&format!("vlen_slice_heap_reuse_{updates}"));
            let file = H5File::create(&path).unwrap();
            file.write_vlen_strings("notes", &["a", "b"]).unwrap();
            let ds = file.dataset_writer("notes").unwrap();
            for i in 0..updates {
                ds.write_vlen_strings_slice(0, &[&format!("update {i}")])
                    .unwrap();
            }
            file.close().unwrap();
            let n = std::fs::metadata(&path).unwrap().len();
            let read = H5File::open(&path).unwrap();
            assert_eq!(
                read.dataset("notes").unwrap().read_vlen_strings().unwrap(),
                vec![format!("update {}", updates - 1), "b".to_string()]
            );
            drop(read);
            std::fs::remove_file(&path).ok();
            n
        };

        // The allocator settles once a freed block is available to reuse, so
        // every count past that produces the same file.
        let settled = size_after(3);
        assert_eq!(size_after(20), settled, "20 updates against 3");
        assert_eq!(size_after(50), settled, "50 updates against 3");
    }

    /// An empty string is stored as a real heap object under a reference whose
    /// sequence length is zero, so the release must go by the address, not the
    /// length — a length test strands the object and its collection forever.
    #[test]
    fn write_vlen_strings_slice_frees_an_empty_strings_object() {
        let size_after = |updates: usize| {
            let path = temp_path(&format!("vlen_slice_empty_reuse_{updates}"));
            let file = H5File::create(&path).unwrap();
            file.write_vlen_strings("notes", &["", "b"]).unwrap();
            let ds = file.dataset_writer("notes").unwrap();
            for _ in 0..updates {
                ds.write_vlen_strings_slice(0, &[""]).unwrap();
            }
            file.close().unwrap();
            let n = std::fs::metadata(&path).unwrap().len();
            let read = H5File::open(&path).unwrap();
            assert_eq!(
                read.dataset("notes").unwrap().read_vlen_strings().unwrap(),
                vec!["".to_string(), "b".to_string()]
            );
            drop(read);
            std::fs::remove_file(&path).ok();
            n
        };

        let settled = size_after(3);
        assert_eq!(size_after(20), settled, "20 empty updates against 3");
        assert_eq!(size_after(50), settled, "50 empty updates against 3");
    }

    /// The elements the update does not name keep their strings, so freeing
    /// the superseded objects must not disturb the collection's survivors.
    #[test]
    fn write_vlen_strings_slice_keeps_the_untouched_strings_readable() {
        let path = temp_path("vlen_slice_heap_survivors");
        {
            let file = H5File::create(&path).unwrap();
            file.write_vlen_strings("notes", &["a", "b", "c", "d"])
                .unwrap();
            let ds = file.dataset_writer("notes").unwrap();
            // Two updates inside the one collection the create wrote, so the
            // second reads a collection the first already rewrote.
            ds.write_vlen_strings_slice(1, &["B"]).unwrap();
            ds.write_vlen_strings_slice(3, &["D"]).unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("notes").unwrap().read_vlen_strings().unwrap(),
            vec!["a", "B", "c", "D"]
        );
        std::fs::remove_file(&path).ok();
    }

    /// Replacing every element of a chunked dataset empties the collection the
    /// append wrote, and the file must still read back correctly after its
    /// block goes to the allocator.
    #[test]
    fn write_vlen_strings_slice_frees_an_emptied_collection() {
        let path = temp_path("vlen_slice_heap_emptied");
        {
            let file = H5File::create(&path).unwrap();
            file.create_appendable_vlen_dataset("notes", 2, None)
                .unwrap();
            file.append_vlen_strings("notes", &["p", "q", "r", "s"])
                .unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open_rw(&path).unwrap();
            file.dataset_writer("notes")
                .unwrap()
                .write_vlen_strings_slice(0, &["w", "x", "y", "z"])
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("notes").unwrap().read_vlen_strings().unwrap(),
            vec!["w", "x", "y", "z"]
        );
        std::fs::remove_file(&path).ok();
    }

    /// A collection larger than the 4096-byte minimum must keep its size when
    /// an object leaves it. Re-encoding at the natural size instead shrinks
    /// what the header declares, so the block's tail stops being part of the
    /// collection and the eventual free returns less than was allocated —
    /// stranding the difference on every cycle.
    #[test]
    fn write_vlen_strings_slice_keeps_an_oversized_collections_block_whole() {
        let big = |tag: char| std::iter::repeat_n(tag, 2000).collect::<String>();
        let size_after = |cycles: usize| {
            let path = temp_path(&format!("vlen_slice_heap_big_{cycles}"));
            let file = H5File::create(&path).unwrap();
            let seed: Vec<String> = "abcd".chars().map(big).collect();
            let refs: Vec<&str> = seed.iter().map(|s| s.as_str()).collect();
            // Four 2000-byte strings do not fit the 4096-byte minimum, so this
            // is one collection well above it.
            file.write_vlen_strings("notes", &refs).unwrap();
            let ds = file.dataset_writer("notes").unwrap();
            for _ in 0..cycles {
                // Partially empty the collection, then finish it off: the
                // block is freed only after it has been rewritten once.
                let head = big('x');
                ds.write_vlen_strings_slice(0, &[&head]).unwrap();
                let tail: Vec<String> = "yzw".chars().map(big).collect();
                let tail_refs: Vec<&str> = tail.iter().map(|s| s.as_str()).collect();
                ds.write_vlen_strings_slice(1, &tail_refs).unwrap();
            }
            file.close().unwrap();
            let n = std::fs::metadata(&path).unwrap().len();
            let read = H5File::open(&path).unwrap();
            assert_eq!(
                read.dataset("notes").unwrap().read_vlen_strings().unwrap(),
                vec![big('x'), big('y'), big('z'), big('w')]
            );
            drop(read);
            std::fs::remove_file(&path).ok();
            n
        };

        let settled = size_after(4);
        assert_eq!(size_after(30), settled, "30 cycles against 4");
    }

    /// An element still in the append buffer has never been on disk, so its
    /// superseded object has to be found in the buffer or it is stranded.
    #[test]
    fn write_vlen_strings_slice_releases_a_buffered_elements_object() {
        let path = temp_path("vlen_slice_heap_buffered");
        let file = H5File::create(&path).unwrap();
        file.create_appendable_vlen_dataset("notes", 4, None)
            .unwrap();
        file.append_vlen_strings("notes", &["a", "b", "c"]).unwrap();
        let ds = file.dataset_writer("notes").unwrap();
        for i in 0..20 {
            ds.write_vlen_strings_slice(1, &[&format!("patch {i}")])
                .unwrap();
        }
        file.close().unwrap();

        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("notes").unwrap().read_vlen_strings().unwrap(),
            vec!["a", "patch 19", "c"]
        );
        let size = std::fs::metadata(&path).unwrap().len();
        std::fs::remove_file(&path).ok();
        assert!(
            size < 20 * 4096,
            "20 buffered updates left {size} bytes, one collection per update"
        );
    }

    /// Regression: a typed `write_slice` into rows the append buffer still
    /// held wrote the chunks, and the flush at close wrote the stale buffered
    /// rows back over it — write 99, read 50. The slice now flushes the
    /// buffer first, making the chunks the single authority for those rows.
    #[test]
    fn write_slice_into_the_buffered_tail_survives_close() {
        let path = temp_path("slice_into_buffered_tail");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0])
                .chunk(&[4])
                .max_shape(&[None])
                .create("d")
                .unwrap();
            // 6 rows: 4 land in chunk 0, rows 4 and 5 stay buffered.
            ds.append(&[10, 11, 12, 13, 50, 51]).unwrap();
            ds.write_slice(&[4], &[1], &[99]).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("d").unwrap();
            assert_eq!(ds.read_raw::<i32>().unwrap(), vec![10, 11, 12, 13, 99, 51]);
        }
        std::fs::remove_file(&path).ok();
    }

    /// Extending a dataset while appends sit in the buffer must not move
    /// them: the buffer records the absolute row its frames belong to, so
    /// the flush at close lands them there, and the grown region reads as
    /// fill.
    #[test]
    fn extend_does_not_move_buffered_appends() {
        let path = temp_path("extend_keeps_buffered_rows");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0])
                .chunk(&[4])
                .max_shape(&[None])
                .create("d")
                .unwrap();
            ds.append(&[10, 11, 12, 13, 50, 51]).unwrap(); // rows 4, 5 buffered
            ds.extend(&[10]).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("d").unwrap();
            assert_eq!(
                ds.read_raw::<i32>().unwrap(),
                vec![10, 11, 12, 13, 50, 51, 0, 0, 0, 0]
            );
        }
        std::fs::remove_file(&path).ok();
    }

    /// Regression: appends to a v2 B-tree indexed dataset (two unlimited
    /// dimensions) buffered fine but close() failed "not a chunked dataset"
    /// and lost the buffered rows — the append's chunk writes required the
    /// extensible-array index. They now go through the index-generic
    /// hyperslab engine.
    #[test]
    fn append_to_a_btree_v2_dataset_survives_close() {
        let path = temp_path("append_bt2_close");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0, 3])
                .chunk(&[4, 3])
                .max_shape(&[None, None])
                .create("d")
                .unwrap();
            // One buffered row, then a batch that crosses the chunk
            // boundary: 4 rows fill chunk band 0, one row stays buffered
            // for the flush at close.
            ds.append(&[1, 2, 3]).unwrap();
            ds.append(&(4..=15).collect::<Vec<i32>>()).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("d").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![5, 3]);
            assert_eq!(
                ds.read_raw::<i32>().unwrap(),
                (1..=15).collect::<Vec<i32>>()
            );
        }
        std::fs::remove_file(&path).ok();
    }

    /// A chunk row narrower than the frame row is legal geometry (libhdf5
    /// creates it); appended frames must be scattered across the row's
    /// tiles at the chunk stride, not packed at the frame stride.
    #[test]
    fn append_scatters_frames_across_narrow_chunk_tiles() {
        let path = temp_path("append_narrow_chunks");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([0, 8])
                .chunk(&[2, 4])
                .max_shape(&[None, Some(8)])
                .create("d")
                .unwrap();
            // 3 rows of 8: rows 0..2 complete chunk band 0 (two tiles),
            // row 2 is flushed partial at close.
            ds.append(&(0..24).collect::<Vec<i32>>()).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("d").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![3, 8]);
            assert_eq!(ds.read_raw::<i32>().unwrap(), (0..24).collect::<Vec<i32>>());
        }
        std::fs::remove_file(&path).ok();
    }

    /// A fixed-array dataset has no room to grow: appending must surface an
    /// error naming the chunk grid, not lose rows silently. (Before the
    /// index-generic append it failed as "not a chunked dataset".)
    #[test]
    fn append_to_a_full_fixed_array_dataset_errors() {
        let path = temp_path("append_fa_errors");
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([4, 3])
            .chunk(&[2, 3])
            .create("d")
            .unwrap();
        let err = ds.append(&(0..6).collect::<Vec<i32>>()).unwrap_err();
        assert!(
            err.to_string().contains("chunk grid"),
            "unexpected error: {err}"
        );
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// A finite max_shape above the current shape used to be dropped on the
    /// fixed-array path: the array was sized from the current dims and the
    /// stored dataspace had no maximum, so growth failed. The array is now
    /// sized from the maximum's chunk grid (libhdf5 `max_nchunks`), so a
    /// fixed-max dataset appends up to its maximum and roundtrips.
    #[test]
    fn fixed_array_with_a_larger_max_shape_grows_and_survives_close() {
        let path = temp_path("fa_growable_dim0");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([4, 3])
                .chunk(&[2, 3])
                .max_shape(&[Some(10), Some(3)])
                .create("d")
                .unwrap();
            ds.write_raw(&(0..12).collect::<Vec<i32>>()).unwrap();
            ds.append(&(12..18).collect::<Vec<i32>>()).unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("d").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![6, 3]);
            assert_eq!(ds.read_raw::<i32>().unwrap(), (0..18).collect::<Vec<i32>>());
        }
        std::fs::remove_file(&path).ok();
    }

    /// The multiplier-dimension boundary: growing a dimension other than 0
    /// changes the current chunk grid but not the index grid. Chunk slots
    /// must come from the maximum's grid (libhdf5 `max_down_chunks`), or the
    /// chunks written before the extend are looked up under different
    /// indices after it.
    #[test]
    fn fixed_array_growable_inner_dimension_keeps_chunk_slots() {
        let path = temp_path("fa_growable_dim1");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file
                .new_dataset::<i32>()
                .shape([4, 3])
                .chunk(&[2, 3])
                .max_shape(&[Some(4), Some(9)])
                .create("d")
                .unwrap();
            ds.write_raw(&(0..12).collect::<Vec<i32>>()).unwrap();
            ds.extend(&[4, 6]).unwrap();
            ds.write_slice(&[0, 3], &[4, 3], &(12..24).collect::<Vec<i32>>())
                .unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open(&path).unwrap();
            let ds = file.dataset("d").unwrap();
            assert_eq!(ds.shape().unwrap(), vec![4, 6]);
            // Row-major [4,6]: row r is [r*3 .. r*3+3) from the first write
            // then [12 + r*3 ..) from the second.
            let mut expect = Vec::new();
            for r in 0i32..4 {
                expect.extend((r * 3)..(r * 3 + 3));
                expect.extend((12 + r * 3)..(12 + r * 3 + 3));
            }
            assert_eq!(ds.read_raw::<i32>().unwrap(), expect);
        }
        std::fs::remove_file(&path).ok();
    }

    /// Growth boundaries: past the stored maximum is rejected, and a dataset
    /// without a stored maximum is fixed at its extent (libhdf5 defaults
    /// maxdims to dims at creation).
    #[test]
    fn extend_beyond_the_maximum_is_rejected() {
        let path = temp_path("extend_beyond_max");
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([4, 3])
            .chunk(&[2, 3])
            .max_shape(&[Some(6), Some(3)])
            .create("d")
            .unwrap();
        ds.extend(&[6, 3]).unwrap();
        let err = ds.extend(&[8, 3]).unwrap_err();
        assert!(
            err.to_string().contains("exceeds the maximum"),
            "unexpected error: {err}"
        );
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// An unlimited dimension other than 0 has no fixed linear slot without
    /// libhdf5's extensible-array swizzling; `chunk_grid::linear_index` now
    /// implements that swizzle for any dimension, so this creates cleanly
    /// and every extend keeps writing new chunks to new slots, never
    /// re-addressing one already on disk.
    #[test]
    fn builder_accepts_an_unlimited_inner_dimension() {
        let path = temp_path("unlimited_inner_dim");
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([4, 0])
            .chunk(&[2, 2])
            .max_shape(&[Some(4), None])
            .create("d")
            .unwrap();
        assert_eq!(ds.shape().unwrap(), vec![4, 0]);

        // Write, then extend and write again: if the linear index were
        // recomputed from the *current* extent instead of the maximum one,
        // the second extend would shift every slot number and the first
        // write's chunks would decode under the wrong coordinates below.
        ds.extend(&[4, 2]).unwrap();
        ds.write_slice(&[0, 0], &[4, 2], &[1, 2, 3, 4, 5, 6, 7, 8])
            .unwrap();
        ds.extend(&[4, 4]).unwrap();
        ds.write_slice(&[0, 2], &[4, 2], &[9, 10, 11, 12, 13, 14, 15, 16])
            .unwrap();

        file.close().unwrap();
        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("d").unwrap();
        assert_eq!(
            ds.read_slice::<i32>(&[0, 0], &[4, 4]).unwrap(),
            vec![1, 2, 9, 10, 3, 4, 11, 12, 5, 6, 13, 14, 7, 8, 15, 16]
        );
        std::fs::remove_file(&path).ok();
    }

    /// Regression: a chunk wider than a fixed max dimension used to be
    /// accepted, and appends then packed rows at the chunk stride — writing
    /// [1, 2, 3, 4] and reading back [1, 2, 0, 0]. libhdf5 rejects the
    /// geometry at create (`H5D__chunk_construct`); so do we now.
    #[test]
    fn builder_rejects_a_chunk_wider_than_a_fixed_max_dimension() {
        let path = temp_path("builder_chunk_wider_than_max");
        let file = H5File::create(&path).unwrap();
        let err = match file
            .new_dataset::<i32>()
            .shape([0, 2])
            .chunk(&[2, 4])
            .max_shape(&[None, Some(2)])
            .create("v5")
        {
            Ok(_) => panic!("create accepted a chunk wider than the fixed max dimension"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("maximum dimension size"),
            "unexpected error: {err}"
        );
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// Boundary: `fits in T` vs `does not fit in T`, for both the too-large
    /// (u64::MAX → i64) and the negative-to-unsigned (−1 → u32) directions.
    #[test]
    fn numeric_int_checked_conversion_boundaries() {
        let path = temp_path("numeric_int_bounds");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<u64>().shape([2]).create("u").unwrap();
            ds.write_raw(&[1u64, u64::MAX]).unwrap();
            let ds = file.new_dataset::<i32>().shape([2]).create("i").unwrap();
            ds.write_raw(&[-1i32, 5]).unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();

        let u = file.dataset("u").unwrap();
        assert_eq!(u.read_numeric_as::<u64>().unwrap(), vec![1, u64::MAX]);
        assert_eq!(
            u.read_numeric_as::<i128>().unwrap(),
            vec![1, i128::from(u64::MAX)]
        );
        let err = u.read_numeric_as::<i64>().unwrap_err();
        assert!(
            err.to_string()
                .contains("value 18446744073709551615 at element 1 does not fit in i64"),
            "unexpected error: {err}"
        );

        let i = file.dataset("i").unwrap();
        assert_eq!(i.read_numeric_as::<i64>().unwrap(), vec![-1, 5]);
        let err = i.read_numeric_as::<u32>().unwrap_err();
        assert!(
            err.to_string()
                .contains("value -1 at element 0 does not fit in u32"),
            "unexpected error: {err}"
        );
        std::fs::remove_file(&path).ok();
    }

    /// Boundary: f32 → f64 is exact widening; f64 → f32 is rejected.
    #[test]
    fn numeric_float_widening_only() {
        let path = temp_path("numeric_float");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<f32>().shape([2]).create("f4").unwrap();
            ds.write_raw(&[1.5f32, -2.25]).unwrap();
            let ds = file.new_dataset::<f64>().shape([1]).create("f8").unwrap();
            ds.write_raw(&[3.75f64]).unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();

        let f4 = file.dataset("f4").unwrap();
        assert_eq!(f4.read_numeric_as::<f32>().unwrap(), vec![1.5, -2.25]);
        assert_eq!(f4.read_numeric_as::<f64>().unwrap(), vec![1.5, -2.25]);

        let f8 = file.dataset("f8").unwrap();
        assert_eq!(f8.read_numeric_as::<f64>().unwrap(), vec![3.75]);
        let err = f8.read_numeric_as::<f32>().unwrap_err();
        assert!(
            err.to_string().contains("narrowing"),
            "unexpected error: {err}"
        );
        std::fs::remove_file(&path).ok();
    }

    /// Boundary: cross-class conversions (float ↔ integer) are rejected in
    /// both directions, and a non-numeric datatype is rejected at classify.
    #[test]
    fn numeric_cross_class_and_non_numeric_rejected() {
        let path = temp_path("numeric_cross_class");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<f64>().shape([1]).create("f8").unwrap();
            ds.write_raw(&[1.0f64]).unwrap();
            let ds = file.new_dataset::<i32>().shape([1]).create("i4").unwrap();
            ds.write_raw(&[7i32]).unwrap();
            file.write_vlen_strings("s", &["a", "b"]).unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();

        let err = file
            .dataset("f8")
            .unwrap()
            .read_numeric_as::<i64>()
            .unwrap_err();
        assert!(
            err.to_string().contains("floating-point dataset as i64"),
            "unexpected error: {err}"
        );
        let err = file
            .dataset("i4")
            .unwrap()
            .read_numeric_as::<f64>()
            .unwrap_err();
        assert!(
            err.to_string().contains("integer dataset as f64"),
            "unexpected error: {err}"
        );
        let err = file
            .dataset("s")
            .unwrap()
            .read_numeric_as::<i64>()
            .unwrap_err();
        assert!(
            err.to_string().contains("is not numeric"),
            "unexpected error: {err}"
        );
        std::fs::remove_file(&path).ok();
    }

    /// Boundary: big-endian sources decode per the datatype's byte order.
    /// Unit-level (the writer only emits little-endian): feed `convert` a
    /// big-endian datatype plus big-endian bytes directly.
    #[test]
    fn numeric_big_endian_decode() {
        use super::numeric;
        use crate::format::messages::datatype::{ByteOrder, DatatypeMessage};

        let dt = DatatypeMessage::FixedPoint {
            size: 4,
            byte_order: ByteOrder::BigEndian,
            signed: true,
            bit_offset: 0,
            bit_precision: 32,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
        };
        let mut raw = Vec::new();
        raw.extend_from_slice(&(-2i32).to_be_bytes());
        raw.extend_from_slice(&(100_000i32).to_be_bytes());
        let kind = numeric::classify(&dt).unwrap();
        assert_eq!(
            numeric::convert::<i64>(kind, &raw).unwrap(),
            vec![-2, 100_000]
        );

        let dt = DatatypeMessage::FloatingPoint {
            size: 8,
            byte_order: ByteOrder::BigEndian,
            sign_location: 63,
            bit_offset: 0,
            bit_precision: 64,
            exponent_location: 52,
            exponent_size: 11,
            mantissa_location: 0,
            mantissa_size: 52,
            exponent_bias: 1023,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
            internal_pad: BitPad::Zero,
            normalization: FloatNormalization::Implied,
        };
        let raw = (-2.25f64).to_be_bytes();
        let kind = numeric::classify(&dt).unwrap();
        assert_eq!(numeric::convert::<f64>(kind, &raw).unwrap(), vec![-2.25]);
    }

    /// Boundary: a source stored as the target type reads bit for bit,
    /// unconverted; one differing from it in signedness, byte order or width
    /// still converts per element.
    #[test]
    fn numeric_native_source_reads_unconverted() {
        use super::numeric;
        use crate::format::messages::datatype::{ByteOrder, DatatypeMessage};

        fn read<T: numeric::Sealed>(
            kind: numeric::SourceKind,
            raw: &[u8],
        ) -> crate::error::Result<Vec<T>> {
            numeric::read(kind, raw.len(), |image| {
                crate::format::defined::Byte::copy_in(image, raw);
                Ok(())
            })
        }

        let int = |size: u32, signed, byte_order| {
            let dt = DatatypeMessage::FixedPoint {
                size,
                byte_order,
                signed,
                bit_offset: 0,
                bit_precision: 8 * size as u16,
                lsb_pad: BitPad::Zero,
                msb_pad: BitPad::Zero,
            };
            numeric::classify(&dt).unwrap()
        };
        let le = ByteOrder::LittleEndian;
        let bytes = |v: &[u16]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();

        let u16s = [0, 1, 0x8000, u16::MAX];
        let raw = bytes(&u16s);
        assert_eq!(read::<u16>(int(2, false, le), &raw).unwrap(), u16s);
        let raw: Vec<u8> = [i64::MIN, -1, i64::MAX]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            read::<i64>(int(8, true, le), &raw).unwrap(),
            [i64::MIN, -1, i64::MAX]
        );
        let raw = [0x80u8, 0x7f];
        assert_eq!(read::<i8>(int(1, true, le), &raw).unwrap(), [-128, 127]);

        assert!(read::<u16>(int(2, false, le), &[1, 2, 3]).is_err());

        // a signalling NaN's payload and -0.0 survive
        let f32s = [f32::from_bits(0x7fa0_0001), -0.0, f32::INFINITY, 1.5];
        let raw: Vec<u8> = f32s.iter().flat_map(|v| v.to_le_bytes()).collect();
        let kind = numeric::classify(&DatatypeMessage::f32_type()).unwrap();
        let got = read::<f32>(kind, &raw).unwrap();
        assert!(got.iter().map(|v| v.to_bits()).eq(f32s.map(f32::to_bits)));
        let raw = (-2.25f64).to_le_bytes();
        let kind = numeric::classify(&DatatypeMessage::f64_type()).unwrap();
        assert_eq!(read::<f64>(kind, &raw).unwrap(), [-2.25]);

        // signedness: unsigned 0xffff is no i16, signed -1 no u16
        let raw = bytes(&[u16::MAX]);
        assert!(read::<i16>(int(2, false, le), &raw).is_err());
        assert!(read::<u16>(int(2, true, le), &raw).is_err());
        // byte order: big-endian 0x0102 reads as 0x0102
        let raw = 0x0102u16.to_be_bytes();
        assert_eq!(
            read::<u16>(int(2, false, ByteOrder::BigEndian), &raw).unwrap(),
            [0x0102]
        );
        // width: u16 widens to u32
        let raw = bytes(&[1, u16::MAX]);
        assert_eq!(read::<u32>(int(2, false, le), &raw).unwrap(), [1, 65535]);
    }

    /// `H5Attribute::read_numeric` validates the stored datatype before
    /// reinterpreting bytes: cross-width, cross-class, and non-numeric
    /// attributes error instead of returning bit-garbage, while the exact
    /// type and the HBool / complex-compound paths keep working.
    #[test]
    fn attr_read_numeric_validates_datatype() {
        use crate::types::{Complex64, HBool, VarLenUnicode};
        let path = temp_path("attr_read_numeric_validate");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<f32>().shape([2]).create("d").unwrap();
            ds.write_raw(&[1.0f32; 2]).unwrap();
            let a = ds.new_attr::<f64>().shape(()).create("f8").unwrap();
            a.write_numeric(&1.5f64).unwrap();
            let a = ds.new_attr::<i32>().shape(()).create("i4").unwrap();
            a.write_numeric(&-7i32).unwrap();
            let a = ds.new_attr::<HBool>().shape(()).create("b").unwrap();
            a.write_numeric(&HBool::from(true)).unwrap();
            let a = ds.new_attr::<Complex64>().shape(()).create("z").unwrap();
            a.write_numeric(&Complex64 { re: 1.0, im: -2.0 }).unwrap();
            let a = ds
                .new_attr::<VarLenUnicode>()
                .shape(())
                .create("s")
                .unwrap();
            a.write_scalar(&VarLenUnicode("text".into())).unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("d").unwrap();

        let f8 = ds.attr("f8").unwrap();
        assert_eq!(f8.read_numeric::<f64>().unwrap(), 1.5);
        // Previously returned the low half of the f64 image as an f32.
        let err = f8.read_numeric::<f32>().unwrap_err();
        assert!(
            err.to_string().contains("read_numeric_as"),
            "unexpected error: {err}"
        );
        assert!(f8.read_numeric::<i64>().is_err());

        let i4 = ds.attr("i4").unwrap();
        assert_eq!(i4.read_numeric::<i32>().unwrap(), -7);
        assert!(i4.read_numeric::<u32>().is_err());

        assert!(bool::from(
            ds.attr("b").unwrap().read_numeric::<HBool>().unwrap()
        ));
        let z = ds.attr("z").unwrap().read_numeric::<Complex64>().unwrap();
        assert_eq!((z.re, z.im), (1.0, -2.0));

        // A vlen string attribute: read_numeric used to transmute the heap
        // reference bytes into the requested type.
        let s = ds.attr("s").unwrap();
        assert!(s.read_numeric::<f64>().is_err());
        assert!(s.read_numeric_as::<f64>().is_err());
        std::fs::remove_file(&path).ok();
    }

    /// The attribute conversion read applies the dataset rules: checked
    /// int → int naming index and value on overflow, widening-only floats,
    /// cross-class rejected; an array attribute converts every element.
    #[test]
    fn attr_read_numeric_as_converts() {
        let path = temp_path("attr_read_numeric_as");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<f32>().shape([2]).create("d").unwrap();
            ds.write_raw(&[1.0f32; 2]).unwrap();
            let a = ds.new_attr::<i32>().shape(()).create("i4").unwrap();
            a.write_numeric(&-7i32).unwrap();
            let a = ds.new_attr::<u64>().shape(()).create("u8max").unwrap();
            a.write_numeric(&u64::MAX).unwrap();
            let a = ds.new_attr::<i16>().shape([3]).create("arr").unwrap();
            a.write_array(&[1i16, -2, 3]).unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("d").unwrap();
        assert_eq!(
            ds.attr("i4").unwrap().read_numeric_as::<i64>().unwrap(),
            vec![-7]
        );
        let err = ds
            .attr("u8max")
            .unwrap()
            .read_numeric_as::<i64>()
            .unwrap_err();
        assert!(
            err.to_string().contains("does not fit in i64"),
            "unexpected error: {err}"
        );
        assert_eq!(
            ds.attr("arr").unwrap().read_numeric_as::<i32>().unwrap(),
            vec![1, -2, 3]
        );
        assert!(ds.attr("i4").unwrap().read_numeric_as::<f64>().is_err());
        std::fs::remove_file(&path).ok();
    }

    /// The hyperslab variant applies the same conversion to a sub-selection.
    #[test]
    fn numeric_slice_conversion() {
        let path = temp_path("numeric_slice");
        {
            let file = H5File::create(&path).unwrap();
            let ds = file.new_dataset::<i16>().shape([2, 3]).create("m").unwrap();
            ds.write_raw(&[1i16, 2, 3, 4, 5, 6]).unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        let m = file.dataset("m").unwrap();
        assert_eq!(
            m.read_numeric_slice_as::<i32>(&[0, 1], &[2, 2]).unwrap(),
            vec![2, 3, 5, 6]
        );
        std::fs::remove_file(&path).ok();
    }

    /// A NULL dataspace round-trips through the public API as `is_null() ==
    /// true`, `shape() == []`, and `read_raw_bytes()` empty — and stays
    /// distinguishable from a scalar dataset, which shares the same empty
    /// `shape()` but holds exactly one element.
    #[test]
    fn null_dataspace_distinct_from_scalar() {
        let path = temp_path("null_vs_scalar");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>().null().create("empty").unwrap();
            let scalar = file.new_dataset::<i32>().scalar().create("scalar").unwrap();
            scalar.write_raw(&[42i32]).unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();

        let empty = file.dataset("empty").unwrap();
        assert!(empty.is_null());
        assert_eq!(empty.shape().unwrap(), Vec::<u64>::new());
        assert_eq!(empty.total_elements().unwrap(), 0);
        assert_eq!(empty.read_raw_bytes().unwrap(), Vec::<u8>::new());

        let scalar = file.dataset("scalar").unwrap();
        assert!(!scalar.is_null());
        assert_eq!(scalar.shape().unwrap(), Vec::<u64>::new());
        assert_eq!(scalar.total_elements().unwrap(), 1);
        assert_eq!(scalar.read_raw::<i32>().unwrap(), vec![42]);

        std::fs::remove_file(&path).ok();
    }

    /// A NULL dataspace dataset rejects writes outright — there is nothing
    /// to write into — rather than silently accepting a scalar-shaped
    /// write against unallocated storage.
    #[test]
    fn null_dataspace_rejects_writes() {
        let path = temp_path("null_write_rejected");
        let file = H5File::create(&path).unwrap();
        let ds = file.new_dataset::<i32>().null().create("empty").unwrap();
        assert!(ds.write_raw(&[1i32]).is_err());
        assert!(ds.write_raw_bytes(&[0u8; 4]).is_err());
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// `.null()` combined with `.chunk()` is rejected at `create()` rather
    /// than silently dropping the conflicting option.
    #[test]
    fn null_dataspace_rejects_chunking() {
        let path = temp_path("null_chunk_rejected");
        let file = H5File::create(&path).unwrap();
        assert!(file
            .new_dataset::<i32>()
            .null()
            .chunk(&[4])
            .create("a")
            .is_err());
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// A committed type is resolved before the dataset is created, so a name
    /// that is not one — or one paired with object references, which would
    /// make the stored type disagree with the payload — leaves no dataset
    /// behind.
    #[test]
    fn a_committed_type_that_cannot_be_shared_creates_no_dataset() {
        use crate::format::messages::datatype::DatatypeMessage;

        let path = temp_path("committed_refused");
        let file = H5File::create(&path).unwrap();
        file.commit_datatype("t", DatatypeMessage::i32_type())
            .unwrap();

        assert!(file
            .new_dataset::<i32>()
            .committed_type("absent")
            .shape([2u64])
            .create("a")
            .is_err());
        assert!(file
            .new_dataset::<u64>()
            .committed_type("t")
            .object_references()
            .shape([2u64])
            .create("b")
            .is_err());
        // A dataset already exists under that name, so the type cannot take
        // it either.
        file.new_dataset::<i32>()
            .shape([2u64])
            .create("taken")
            .unwrap();
        assert!(file
            .commit_datatype("taken", DatatypeMessage::i32_type())
            .is_err());
        assert!(file
            .commit_datatype("t", DatatypeMessage::f64_type())
            .is_err());

        assert_eq!(file.dataset_names().unwrap(), vec!["taken".to_string()]);
        assert_eq!(file.named_datatype_names().unwrap(), vec!["t".to_string()]);
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// Deleting the group that named a committed datatype takes the name with
    /// it: nothing in the file reaches the type, so it is not written, the
    /// name is free again, and it can no longer be shared by that name.
    #[test]
    fn deleting_a_group_takes_the_committed_datatypes_it_named() {
        use crate::format::messages::datatype::DatatypeMessage;

        let path = temp_path("committed_group_deleted");
        {
            let file = H5File::create(&path).unwrap();
            let types = file.create_group("types").unwrap();
            types
                .commit_datatype("t", DatatypeMessage::i32_type())
                .unwrap();
            assert_eq!(
                file.named_datatype_names().unwrap(),
                vec!["types/t".to_string()]
            );

            file.delete_group("types").unwrap();
            assert!(file.named_datatype_names().unwrap().is_empty());
            assert!(file
                .new_dataset::<i32>()
                .committed_type("types/t")
                .shape([2u64])
                .create("d")
                .is_err());

            // The name is free, so a new group may take it back.
            let types = file.create_group("types").unwrap();
            types
                .commit_datatype("t", DatatypeMessage::f64_type())
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.named_datatype_names().unwrap(),
            vec!["types/t".to_string()]
        );
        assert_eq!(
            file.named_datatype("types/t").unwrap().datatype().unwrap(),
            crate::format::messages::datatype::DatatypeMessage::f64_type()
        );
        drop(file);
        std::fs::remove_file(&path).ok();
    }

    /// The layout class the reader sees for `name`, plus the image a compact
    /// layout carries — what distinguishes compact storage from contiguous
    /// storage that happens to hold the same bytes.
    fn compact_image(path: &std::path::Path, name: &str) -> Option<Vec<u8>> {
        use crate::format::messages::data_layout::DataLayoutMessage;
        let reader = crate::io::reader::Hdf5Reader::open(path).unwrap();
        match &reader.dataset_info(name).unwrap().layout {
            DataLayoutMessage::Compact { data, .. } => Some(data.clone()),
            other => panic!("{name}: expected a compact layout, got {other:?}"),
        }
    }

    /// `.compact()` puts the raw data inside the data layout message: the
    /// dataset has no data block of its own, and the image the layout carries
    /// is what a read returns.
    #[test]
    fn a_compact_dataset_stores_its_data_in_the_layout_message() {
        let path = temp_path("compact_roundtrip");
        let values: Vec<i32> = (0..16).collect();
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([16u64])
                .compact()
                .create("d")
                .unwrap()
                .write_raw(&values)
                .unwrap();
            file.close().unwrap();
        }

        let image = compact_image(&path, "d").unwrap();
        assert_eq!(
            image,
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );

        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("d").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![16]);
        assert_eq!(ds.read_raw::<i32>().unwrap(), values);
        std::fs::remove_file(&path).ok();
    }

    /// A compact dataset created inside a group is linked from that group,
    /// not from the root: its create path goes through the same parent
    /// resolution every other layout uses.
    #[test]
    fn a_compact_dataset_lands_in_its_group() {
        let path = temp_path("compact_in_group");
        {
            let file = H5File::create(&path).unwrap();
            let g = file.root_group().create_group("g").unwrap();
            g.new_dataset::<u8>()
                .shape([4u64])
                .compact()
                .create("d")
                .unwrap()
                .write_raw(&[1u8, 2, 3, 4])
                .unwrap();
            file.close().unwrap();
        }
        assert_eq!(compact_image(&path, "/g/d").unwrap(), vec![1u8, 2, 3, 4]);

        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("/g/d").unwrap().read_raw::<u8>().unwrap(),
            vec![1u8, 2, 3, 4]
        );
        std::fs::remove_file(&path).ok();
    }

    /// A compact dataset's storage is the image itself, so the fill value has
    /// to be tiled into it at create — `H5D__compact_fill`'s job. An unwritten
    /// element must read back as the fill value, not as zero.
    #[test]
    fn an_unwritten_compact_dataset_reads_back_as_its_fill_value() {
        let path = temp_path("compact_fill");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([4u64])
                .compact()
                .fill_value(-7i32)
                .create("d")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("d").unwrap().read_raw::<i32>().unwrap(),
            vec![-7i32; 4]
        );
        std::fs::remove_file(&path).ok();
    }

    /// The image is the layout message, so anything that rewrites the header
    /// rewrites the data with it. Reopening and attaching an attribute makes
    /// the header stale; the rebuilt one must still carry the image rather
    /// than fall back to an unallocated contiguous layout.
    #[test]
    fn a_reopened_compact_dataset_keeps_its_image() {
        let path = temp_path("compact_reopen");
        let values: Vec<i32> = (100..108).collect();
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([8u64])
                .compact()
                .create("d")
                .unwrap()
                .write_raw(&values)
                .unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::open_rw(&path).unwrap();
            file.dataset_writer("d")
                .unwrap()
                .new_attr::<i32>()
                .shape(())
                .create("note")
                .unwrap()
                .write_numeric(&1i32)
                .unwrap();
            file.close().unwrap();
        }
        assert_eq!(
            compact_image(&path, "d").unwrap(),
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );

        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("d").unwrap().read_raw::<i32>().unwrap(),
            values
        );
        std::fs::remove_file(&path).ok();
    }

    /// The ceiling is what a data layout message can hold, so it is checked
    /// in bytes and names them: the largest image that fits is accepted and
    /// one element more is refused.
    #[test]
    fn the_compact_ceiling_is_checked_in_bytes() {
        let path = temp_path("compact_ceiling");
        let file = H5File::create(&path).unwrap();

        let fits = crate::MAX_COMPACT_DATA / 4;
        file.new_dataset::<i32>()
            .shape([fits as u64])
            .compact()
            .create("fits")
            .unwrap();

        let over = fits + 1;
        let err = match file
            .new_dataset::<i32>()
            .shape([over as u64])
            .compact()
            .create("over")
        {
            Err(e) => e.to_string(),
            Ok(_) => panic!("an image {} bytes wide must be refused", over * 4),
        };
        assert!(
            err.contains(&(over * 4).to_string())
                && err.contains(&crate::MAX_COMPACT_DATA.to_string()),
            "the error must name both sizes: {err}"
        );

        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// Compact storage has no chunk grid to filter and no room to grow, so
    /// each conflicting option is refused at `create()` rather than silently
    /// overriding the layout the way `H5Pset_chunk` does.
    #[test]
    fn compact_rejects_chunking_filters_and_growth() {
        let path = temp_path("compact_rejects");
        let file = H5File::create(&path).unwrap();
        assert!(file
            .new_dataset::<i32>()
            .shape([4u64])
            .compact()
            .chunk(&[4])
            .create("a")
            .is_err());
        assert!(file
            .new_dataset::<i32>()
            .shape([4u64])
            .compact()
            .deflate(4)
            .create("b")
            .is_err());
        assert!(file
            .new_dataset::<i32>()
            .shape([4u64])
            .compact()
            .max_shape(&[None])
            .create("c")
            .is_err());
        assert!(file
            .new_dataset::<i32>()
            .shape([4u64])
            .compact()
            .max_shape(&[Some(8)])
            .create("d")
            .is_err());
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// The filter pipeline the reader decodes from `name`'s header.
    fn stored_pipeline(
        path: &std::path::Path,
        name: &str,
    ) -> crate::format::messages::filter::FilterPipeline {
        let reader = crate::io::reader::Hdf5Reader::open(path).unwrap();
        reader
            .dataset_info(name)
            .unwrap()
            .filter_pipeline
            .clone()
            .unwrap_or_else(|| panic!("{name}: no filter pipeline"))
    }

    /// Shuffle is a permutation, not a compressor, so it is a pipeline on its
    /// own — `H5Pset_shuffle` with nothing behind it. Its stage must reach the
    /// header, and the reader must unpermute what it wrote.
    #[test]
    fn shuffle_alone_is_a_filter_pipeline() {
        use crate::format::messages::filter::{FilterPipeline, FILTER_SHUFFLE};
        let path = temp_path("shuffle_alone");
        let values: Vec<i32> = (0..64).collect();
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([64u64])
                .chunk(&[16])
                .shuffle()
                .create("d")
                .unwrap()
                .write_raw(&values)
                .unwrap();
            file.close().unwrap();
        }
        let pipeline = stored_pipeline(&path, "d");
        let mut want = FilterPipeline::shuffle();
        want.filters[0].cd_values = vec![4];
        assert_eq!(pipeline, want);
        assert_eq!(pipeline.filters[0].id, FILTER_SHUFFLE);

        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("d").unwrap().read_raw::<i32>().unwrap(),
            values
        );
        std::fs::remove_file(&path).ok();
    }

    /// `.shuffle()` and `.deflate()` are separate stages that compose, and
    /// `.shuffle_deflate()` is the shorthand for both — one pipeline, built
    /// once, whichever way it was asked for.
    #[cfg(feature = "deflate")]
    #[test]
    fn shuffle_composes_with_deflate() {
        let path = temp_path("shuffle_then_deflate");
        let values: Vec<i32> = (0..64).collect();
        {
            let file = H5File::create(&path).unwrap();
            for (name, ds) in [
                ("split", file.new_dataset::<i32>().shuffle().deflate(6)),
                ("combined", file.new_dataset::<i32>().shuffle_deflate(6)),
            ] {
                ds.shape([64u64])
                    .chunk(&[16])
                    .create(name)
                    .unwrap()
                    .write_raw(&values)
                    .unwrap();
            }
            file.close().unwrap();
        }
        let mut want = crate::format::messages::filter::FilterPipeline::shuffle_deflate(6);
        want.filters[0].cd_values = vec![4];
        assert_eq!(stored_pipeline(&path, "split"), want);
        assert_eq!(
            stored_pipeline(&path, "split"),
            stored_pipeline(&path, "combined")
        );

        let file = H5File::open(&path).unwrap();
        for name in ["split", "combined"] {
            assert_eq!(
                file.dataset(name).unwrap().read_raw::<i32>().unwrap(),
                values,
                "{name}"
            );
        }
        std::fs::remove_file(&path).ok();
    }

    /// The width shuffle permutes by is the stored element's, which a
    /// `datatype` override moves away from the carrier type `T`: recording
    /// `T`'s width would permute a 4-byte element as four 1-byte ones and
    /// hand libhdf5 a chunk it unshuffles into different bytes.
    #[test]
    fn shuffle_records_the_stored_element_width() {
        use crate::format::messages::datatype::DatatypeMessage;
        use crate::format::messages::filter::FilterPipeline;
        let path = temp_path("shuffle_override_width");
        let bytes: Vec<u8> = (0..16u8).collect();
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<u8>()
                .datatype(DatatypeMessage::i32_type())
                .shape([4u64])
                .chunk(&[4])
                .shuffle()
                .create("d")
                .unwrap()
                .write_raw_bytes(&bytes)
                .unwrap();
            file.close().unwrap();
        }
        let mut want = FilterPipeline::shuffle();
        want.filters[0].cd_values = vec![4];
        assert_eq!(stored_pipeline(&path, "d"), want);

        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("d").unwrap().read_raw::<i32>().unwrap(),
            bytes
                .chunks(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>()
        );
        std::fs::remove_file(&path).ok();
    }

    /// A write into a virtual dataset is refused by name rather than landing
    /// somewhere no reader would look: libhdf5 pushes such a write through
    /// the mapping into the source dataset (`H5D__virtual_write`), which this
    /// writer does not do.
    #[test]
    fn a_virtual_dataset_refuses_every_write() {
        use crate::Selection;
        let path = temp_path("vds_write_refused");
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([16u64])
            .virtual_mapping(Selection::All, "src.h5", "src", [16u64], Selection::All)
            .create("vds")
            .unwrap();
        for err in [
            ds.write_raw(&(0..16i32).collect::<Vec<_>>()).unwrap_err(),
            ds.write_slice(&[0], &[2], &[1i32, 2]).unwrap_err(),
        ] {
            let msg = err.to_string();
            assert!(msg.contains("virtual dataset"), "{msg}");
        }
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// A `%b` substitution only means something when the virtual selection is
    /// unlimited and the source selection is not: that is the shape where
    /// each block draws from a different source dataset. On any other mapping
    /// there is only one block, so `H5D_virtual_check_mapping_post` refuses
    /// the specifier — and an illegal conversion is refused wherever it
    /// appears.
    #[test]
    fn a_printf_source_name_needs_the_mapping_shape_that_uses_it() {
        use crate::Selection;
        let path = temp_path("vds_printf");
        let file = H5File::create(&path).unwrap();
        for (f, d) in [("src_%b.h5", "src"), ("src.h5", "block_%b")] {
            let err = match file
                .new_dataset::<i32>()
                .shape([16u64])
                .virtual_mapping(Selection::All, f, d, [16u64], Selection::All)
                .create("vds")
            {
                Ok(_) => panic!("a bounded mapping has one block, so %b names nothing"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains("printf specifier"), "{err}");
        }
        // `%z` is not a conversion libhdf5 has, in any mapping shape.
        let err = match file
            .new_dataset::<i32>()
            .shape([1u64, 2])
            .max_shape(&[None, Some(2)])
            .virtual_mapping(unlimited_rows(), "src_%z.h5", "src", [2u64], Selection::All)
            .create("vds_bad")
        {
            Ok(_) => panic!("%z is not a legal conversion"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("invalid format specifier"), "{err}");
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// A printf mapping stitches one source dataset per block of its
    /// unlimited virtual selection, and the extent stops at the first block
    /// with no source (`H5D__virtual_set_extent_unlim`'s printf arm, at the
    /// default `H5D_VDS_LAST_AVAILABLE` view and `printf_gap` 0).
    #[test]
    fn a_printf_mapping_stitches_one_source_per_block() {
        use crate::Selection;
        let path = temp_path("vds_printf_blocks");
        {
            let file = H5File::create(&path).unwrap();
            for (b, base) in [(0, 0i32), (1, 100), (3, 300)] {
                file.new_dataset::<i32>()
                    .shape([2u64])
                    .create(&format!("block{b}"))
                    .unwrap()
                    .write_raw(&[base, base + 1])
                    .unwrap();
            }
            file.new_dataset::<i32>()
                .shape([1u64, 2])
                .max_shape(&[None, Some(2)])
                .virtual_mapping(unlimited_rows(), ".", "block%b", [2u64], Selection::All)
                .create("vds")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("vds").unwrap();
        // `block2` is missing, so `block3` is never reached: two rows.
        assert_eq!(ds.shape().unwrap(), vec![2, 2]);
        assert_eq!(ds.read_raw::<i32>().unwrap(), vec![0, 1, 100, 101]);
        drop(file);
        std::fs::remove_file(&path).ok();
    }

    /// A mapping whose source cannot be opened reads back as the fill value,
    /// not as an error: `H5D__virtual_open_source_dset` accepts a null source
    /// file and clears the error stack for a missing source dataset
    /// (H5Dvirtual.c:877-909), so `H5D__virtual_read_one` finds no projected
    /// memory space and reads nothing for it (H5Dvirtual.c:2661-2665).
    #[test]
    fn a_source_that_cannot_be_opened_reads_as_the_fill_value() {
        use crate::{Hyperslab, HyperslabBlock, Selection};
        let block = |start: u64, end: u64| Selection::Hyperslab {
            rank: 1,
            form: Hyperslab::Blocks(vec![HyperslabBlock {
                start: vec![start],
                end: vec![end],
            }]),
        };
        let path = temp_path("vds_absent_source");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([4u64])
                .create("here")
                .unwrap()
                .write_raw(&[1i32, 2, 3, 4])
                .unwrap();
            file.new_dataset::<i32>()
                .shape([12u64])
                .fill_value(-3i32)
                .virtual_mapping(block(0, 3), ".", "here", [4u64], block(0, 3))
                // A dataset that is not in this file.
                .virtual_mapping(block(4, 7), ".", "absent", [4u64], block(0, 3))
                // A file that does not exist beside this one.
                .virtual_mapping(
                    block(8, 11),
                    "no_such_vds_source.h5",
                    "src",
                    [4u64],
                    block(0, 3),
                )
                .create("vds")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("vds").unwrap();
        assert_eq!(
            ds.read_raw::<i32>().unwrap(),
            vec![1, 2, 3, 4, -3, -3, -3, -3, -3, -3, -3, -3]
        );
        // The same rule on the slice path, which stitches the whole image
        // before extracting the region.
        assert_eq!(
            ds.read_slice::<i32>(&[2], &[6]).unwrap(),
            vec![3, 4, -3, -3, -3, -3]
        );
        drop(file);
        std::fs::remove_file(&path).ok();
    }

    /// `%%` is an escaped literal `%`, not a substitution: the mapping is an
    /// ordinary bounded one, and the source it resolves against is the name
    /// with a single `%` in it.
    #[test]
    fn an_escaped_percent_is_a_literal_in_a_source_name() {
        use crate::Selection;
        let path = temp_path("vds_escaped_pct");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([4u64])
                .create("od%d")
                .unwrap()
                .write_raw(&[5i32, 6, 7, 8])
                .unwrap();
            file.new_dataset::<i32>()
                .shape([4u64])
                .virtual_mapping(Selection::All, ".", "od%%d", [4u64], Selection::All)
                .create("vds")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("vds").unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), vec![5, 6, 7, 8]);
        // The stored name keeps its escape; only the resolution unescapes.
        assert_eq!(ds.virtual_mappings().unwrap()[0].source_dset_name, "od%%d");
        drop(file);
        std::fs::remove_file(&path).ok();
    }

    /// An unlimited mapping takes its extent from the source it names, so a
    /// virtual dataset written with one reports the source's rows, not the
    /// seed extent its dataspace message stores
    /// (`H5D__virtual_set_extent_unlim`). Same file, so the resolution runs
    /// without opening another one.
    #[test]
    fn an_unlimited_mapping_takes_its_extent_from_its_source() {
        let path = temp_path("vds_unlimited");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([5u64, 2])
                .chunk(&[5, 2])
                .max_shape(&[None, Some(2)])
                .create("src")
                .unwrap()
                .write_raw(&(0..10i32).collect::<Vec<_>>())
                .unwrap();
            file.new_dataset::<i32>()
                .shape([1u64, 2])
                .max_shape(&[None, Some(2)])
                .virtual_mapping(unlimited_rows(), ".", "src", [5u64, 2], unlimited_rows())
                .create("vds")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("vds").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![5, 2]);
        assert_eq!(ds.read_raw::<i32>().unwrap(), (0..10).collect::<Vec<i32>>());
        drop(file);
        std::fs::remove_file(&path).ok();
    }

    /// `v` over `m` over `s`, all unlimited, with `s` grown from 5 to 7
    /// after `m` and `v` were written. An extent is resolved one level deep,
    /// from what each source's open holds (`H5D__virtual_set_extent_unlim`
    /// reads `source_dset.dset->shared->space`), so `v` keeps `m`'s stored 5
    /// until `m` is asked for its own, and a read keeps the extent the last
    /// space query gave; a write session writes what it resolved back to the
    /// header. Measured against libhdf5 1.14.6 and 2.0.0: 5, 7, a read of 5,
    /// 7, and `v` reopened alone gives 5 after a read-only session and 7
    /// after a read-write one.
    #[test]
    fn a_virtual_extent_resolves_one_level_deep_and_a_write_session_keeps_it() {
        use crate::format::selection::UNLIMITED;
        use crate::{Hyperslab, RegularHyperslab, Selection};
        let unlimited = || Selection::Hyperslab {
            rank: 1,
            form: Hyperslab::Regular(RegularHyperslab {
                start: vec![0],
                stride: vec![1],
                count: vec![UNLIMITED],
                block: vec![1],
            }),
        };
        let build = |file: &H5File| {
            let s = file
                .new_dataset::<i32>()
                .shape([5u64])
                .chunk(&[2])
                .max_shape(&[None])
                .create("s")
                .unwrap();
            s.write_raw(&[0, 1, 2, 3, 4]).unwrap();
            for (name, source) in [("m", "s"), ("v", "m")] {
                file.new_dataset::<i32>()
                    .shape([5u64])
                    .max_shape(&[None])
                    .fill_value(-3i32)
                    .virtual_mapping(unlimited(), ".", source, [5u64], unlimited())
                    .create(name)
                    .unwrap();
            }
            s.set_extent(&[7]).unwrap();
            s.write_slice(&[5], &[2], &[5, 6]).unwrap();
        };
        let query = |file: &H5File| {
            let v = file.dataset("v").unwrap();
            assert_eq!(v.shape().unwrap(), vec![5]);
            assert_eq!(v.read_raw::<i32>().unwrap(), vec![0, 1, 2, 3, 4]);
            let m = file.dataset("m").unwrap();
            assert_eq!(m.shape().unwrap(), vec![7]);
            assert_eq!(v.read_raw::<i32>().unwrap(), vec![0, 1, 2, 3, 4]);
            assert_eq!(v.shape().unwrap(), vec![7]);
            assert_eq!(v.read_raw::<i32>().unwrap(), (0..7).collect::<Vec<i32>>());
        };
        for (in_session, reopened) in [(false, 5u64), (true, 7)] {
            let path = temp_path(&format!("vds_one_level_{in_session}"));
            let file = H5File::create(&path).unwrap();
            build(&file);
            if in_session {
                query(&file);
                file.close().unwrap();
            } else {
                file.close().unwrap();
                query(&H5File::open(&path).unwrap());
            }
            let file = H5File::open(&path).unwrap();
            let v = file.dataset("v").unwrap();
            assert_eq!(
                v.shape().unwrap(),
                vec![reopened],
                "queried in session: {in_session}"
            );
            drop((v, file));
            std::fs::remove_file(&path).ok();
        }
    }

    /// The blocks-0/1/3 printf file every dataset-access test below reads,
    /// laid out exactly like `a_printf_mapping_stitches_one_source_per_block`
    /// so the gap is the only thing that changes.
    fn printf_gap_file(tag: &str) -> std::path::PathBuf {
        use crate::Selection;
        let path = temp_path(tag);
        let file = H5File::create(&path).unwrap();
        for (b, base) in [(0, 0i32), (1, 100), (3, 300)] {
            file.new_dataset::<i32>()
                .shape([2u64])
                .create(&format!("block{b}"))
                .unwrap()
                .write_raw(&[base, base + 1])
                .unwrap();
        }
        file.new_dataset::<i32>()
            .shape([1u64, 2])
            .max_shape(&[None, Some(2)])
            .fill_value(-7i32)
            .virtual_mapping(unlimited_rows(), ".", "block%b", [2u64], Selection::All)
            .create("vds")
            .unwrap();
        file.close().unwrap();
        path
    }

    /// `H5Pset_virtual_printf_gap` lets the block scan look past a missing
    /// source, and the blocks it looked past stay inside the extent reading
    /// as the fill value (H5Dvirtual.c:1519-1614, :2661-2665). Measured
    /// against libhdf5 1.14.6 through h5py's `h5p.PropDAID`: gap 0 gives
    /// two rows, gap 1 and gap 2 both give four with row 2 filled.
    #[test]
    fn a_printf_gap_looks_past_the_missing_block() {
        use crate::DatasetAccess;
        let path = printf_gap_file("vds_printf_gap");
        let file = H5File::open(&path).unwrap();
        for (gap, shape, data) in [
            (0u64, vec![2u64, 2], vec![0i32, 1, 100, 101]),
            (1, vec![4, 2], vec![0, 1, 100, 101, -7, -7, 300, 301]),
            (2, vec![4, 2], vec![0, 1, 100, 101, -7, -7, 300, 301]),
        ] {
            let ds = file
                .dataset_with("vds", DatasetAccess::new().virtual_printf_gap(gap))
                .unwrap();
            assert_eq!(ds.shape().unwrap(), shape, "gap {gap}");
            assert_eq!(ds.read_raw::<i32>().unwrap(), data, "gap {gap}");
        }
        // Back to the default: the extent follows the properties the open
        // names, in both directions.
        let ds = file.dataset("vds").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![2, 2]);
        assert_eq!(ds.read_raw::<i32>().unwrap(), vec![0, 1, 100, 101]);
        drop(file);
        std::fs::remove_file(&path).ok();
    }

    /// A relatively-named source is found next to the virtual dataset even
    /// when the process is somewhere else entirely: `H5F_prefix_open_file`
    /// tries the primary file's `H5F_EXTPATH` — the directory it was opened
    /// from — before the bare relative name against the working directory
    /// (H5Fint.c:952-977). Measured against libhdf5 1.14.6 through h5py: a
    /// `VirtualSource("src.h5", ...)` beside its VDS reads its data with
    /// `HDF5_VDS_PREFIX` unset and the working directory elsewhere; before
    /// the reader took that step it read back all fill value.
    #[test]
    fn a_relative_source_resolves_next_to_the_virtual_dataset() {
        use crate::Selection;
        let dir = std::env::temp_dir().join(format!(
            "rust_hdf5_vds_beside_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        {
            let file = H5File::create(dir.join("src.h5")).unwrap();
            file.new_dataset::<i32>()
                .shape([2u64, 4])
                .create("data")
                .unwrap()
                .write_raw(&(0..8i32).collect::<Vec<_>>())
                .unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::create(dir.join("v.h5")).unwrap();
            file.new_dataset::<i32>()
                .shape([2u64, 4])
                .fill_value(-9i32)
                // Named relatively, as h5py's `VirtualSource("src.h5", ...)`
                // stores it — nothing in the file says where it lives.
                .virtual_mapping(Selection::All, "src.h5", "data", [2u64, 4], Selection::All)
                .create("v")
                .unwrap();
            file.close().unwrap();
        }
        // The working directory is the crate root under `cargo test`, not
        // `dir`, so only the extpath step can find `src.h5`.
        assert_ne!(std::env::current_dir().unwrap(), dir);
        let file = H5File::open(dir.join("v.h5")).unwrap();
        let ds = file.dataset("v").unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), (0..8i32).collect::<Vec<_>>());
        drop(file);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `H5D__virtual_open_source_dset` opens a source with `H5D__open_name`,
    /// which follows the external links on its path the way `H5Dopen` does.
    /// Measured through h5py against libhdf5 1.14.6, 2.0.0 and 2.2.0: both
    /// halves below read `0..8`.
    #[test]
    fn a_source_named_through_an_external_link_reads_its_target() {
        use crate::Selection;
        let dir = std::env::temp_dir().join(format!(
            "rust_hdf5_vds_elink_source_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let data: Vec<i32> = (0..8).collect();
        {
            let file = H5File::create(dir.join("third.h5")).unwrap();
            file.new_dataset::<i32>()
                .shape([8u64])
                .create("payload")
                .unwrap()
                .write_raw(&data)
                .unwrap();
            file.close().unwrap();
        }
        {
            let file = H5File::create(dir.join("src.h5")).unwrap();
            file.create_external_link("data", "third.h5", "/payload")
                .unwrap();
            file.create_soft_link("soft", "/data").unwrap();
            file.close().unwrap();
        }
        let half = |at: u64| Selection::Hyperslab {
            rank: 1,
            form: crate::Hyperslab::Regular(crate::RegularHyperslab {
                start: vec![at],
                stride: vec![1],
                count: vec![1],
                block: vec![8],
            }),
        };
        {
            let file = H5File::create(dir.join("v.h5")).unwrap();
            file.new_dataset::<i32>()
                .shape([16u64])
                .fill_value(-1i32)
                .virtual_mapping(half(0), "src.h5", "data", [8u64], Selection::All)
                .virtual_mapping(half(8), "src.h5", "soft", [8u64], Selection::All)
                .create("v")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(dir.join("v.h5")).unwrap();
        let ds = file.dataset("v").unwrap();
        assert_eq!(
            ds.read_raw::<i32>().unwrap(),
            [&data[..], &data[..]].concat()
        );
        assert_eq!(
            ds.read_slice::<i32>(&[3], &[7]).unwrap(),
            [3, 4, 5, 6, 7, 0, 1]
        );
        drop(file);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_source_rewritten_in_another_shape_reads_in_its_new_shape() {
        use crate::Selection;
        let dir = std::env::temp_dir().join(format!(
            "rust_hdf5_vds_reshaped_source_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let write_source = |shape: [u64; 2], first: i32| {
            let file = H5File::create(dir.join("src.h5")).unwrap();
            file.new_dataset::<i32>()
                .shape(shape)
                .create("s")
                .unwrap()
                .write_raw(&(first..first + 8).collect::<Vec<_>>())
                .unwrap();
            file.close().unwrap();
        };
        write_source([2, 4], 0);
        {
            let file = H5File::create(dir.join("v.h5")).unwrap();
            file.new_dataset::<i32>()
                .shape([8u64])
                .virtual_mapping(Selection::All, "src.h5", "s", [2u64, 4], Selection::All)
                .create("v")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(dir.join("v.h5")).unwrap();
        let ds = file.dataset("v").unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), (0..8).collect::<Vec<_>>());
        drop(ds);
        write_source([4, 2], 10);
        let ds = file.dataset("v").unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), (10..18).collect::<Vec<_>>());
        drop((ds, file));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The first open of a virtual dataset fixes its access properties for
    /// every open that overlaps it: only the open that finds no shared info
    /// in `H5FO_opened` runs `H5D__open_oid(dataset, dapl_id)`, and a later
    /// one just points at that shared info without ever reading its own dapl
    /// (H5Dint.c:1496-1500, :1523-1528) — the view and the gap live in the
    /// shared layout storage `H5D__virtual_init` filled from that first dapl
    /// (H5Dvirtual.c:2178-2188). Measured against libhdf5 1.14.6 and 2.0.0
    /// through `h5d.open(..., dapl=...)` on the printf-gap VDS below: opening
    /// gap 0 then gap 1 gives both handles two rows; with every handle closed,
    /// opening gap 1 then gap 0 gives both four rows and the gap row reads as
    /// fill; with every handle closed again, gap 0 alone is back to two rows.
    #[test]
    fn the_first_open_of_a_virtual_dataset_fixes_the_properties_for_later_opens() {
        use crate::DatasetAccess;
        let path = printf_gap_file("vds_printf_first_open");
        let file = H5File::open(&path).unwrap();
        let gap = |g: u64| DatasetAccess::new().virtual_printf_gap(g);
        {
            let a = file.dataset_with("vds", gap(0)).unwrap();
            let b = file.dataset_with("vds", gap(1)).unwrap();
            assert_eq!(a.shape().unwrap(), vec![2, 2]);
            assert_eq!(b.shape().unwrap(), vec![2, 2]);
            assert_eq!(b.read_raw::<i32>().unwrap(), vec![0, 1, 100, 101]);
        }
        {
            let c = file.dataset_with("vds", gap(1)).unwrap();
            let d = file.dataset_with("vds", gap(0)).unwrap();
            assert_eq!(c.shape().unwrap(), vec![4, 2]);
            assert_eq!(d.shape().unwrap(), vec![4, 2]);
            assert_eq!(
                d.read_raw::<i32>().unwrap(),
                vec![0, 1, 100, 101, -7, -7, 300, 301]
            );
        }
        let e = file.dataset_with("vds", gap(0)).unwrap();
        assert_eq!(e.shape().unwrap(), vec![2, 2]);
        assert_eq!(e.read_raw::<i32>().unwrap(), vec![0, 1, 100, 101]);
        drop(e);
        drop(file);
        std::fs::remove_file(&path).ok();
    }

    /// An extent belongs to the open that resolved it and goes with its last
    /// handle (H5Dvirtual.c:709-710), so the next open scans the printf
    /// sources afresh. Measured against libhdf5 1.14.6 and 2.0.0 on a
    /// rank-1 printf mapping of two-element blocks: two sources give four
    /// elements, and a third added before a reopen gives six.
    #[test]
    fn a_reopened_printf_virtual_dataset_finds_a_source_added_while_it_was_closed() {
        use crate::Selection;
        let dir = temp_path("vds_printf_reopen").with_extension("d");
        std::fs::create_dir_all(&dir).unwrap();
        let source = |k: i32| {
            let file = H5File::create(dir.join(format!("src_{k}.h5"))).unwrap();
            file.new_dataset::<i32>()
                .shape([2u64])
                .create("data")
                .unwrap()
                .write_raw(&[k; 2])
                .unwrap();
            file.close().unwrap();
        };
        source(0);
        source(1);
        let path = dir.join("vds.h5");
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([1u64, 2])
            .max_shape(&[None, Some(2)])
            .fill_value(-7i32)
            .virtual_mapping(
                unlimited_rows(),
                "src_%b.h5",
                "data",
                [2u64],
                Selection::All,
            )
            .create("vds")
            .unwrap();
        file.close().unwrap();

        let file = H5File::open(&path).unwrap();
        assert_eq!(file.dataset("vds").unwrap().shape().unwrap(), vec![2, 2]);
        source(2);
        let ds = file.dataset("vds").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![3, 2]);
        assert_eq!(ds.read_raw::<i32>().unwrap(), vec![0, 0, 1, 1, 2, 2]);
        drop((ds, file));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// An open keeps the printf sources it found (`dset_exists`,
    /// H5Dvirtual.c:1559-1560) and still probes past them, so a source added
    /// while it is held is found by its next space query. Measured against
    /// libhdf5 1.14.6 and 2.0.0: (2, 2), then (3, 2) reading 0 0 1 1 2 2.
    #[test]
    fn a_held_printf_virtual_dataset_finds_a_source_added_while_it_is_open() {
        use crate::Selection;
        let dir = temp_path("vds_printf_held").with_extension("d");
        std::fs::create_dir_all(&dir).unwrap();
        let source = |k: i32| {
            let file = H5File::create(dir.join(format!("src_{k}.h5"))).unwrap();
            file.new_dataset::<i32>()
                .shape([2u64])
                .create("data")
                .unwrap()
                .write_raw(&[k; 2])
                .unwrap();
            file.close().unwrap();
        };
        source(0);
        source(1);
        let path = dir.join("vds.h5");
        let file = H5File::create(&path).unwrap();
        file.new_dataset::<i32>()
            .shape([1u64, 2])
            .max_shape(&[None, Some(2)])
            .fill_value(-7i32)
            .virtual_mapping(
                unlimited_rows(),
                "src_%b.h5",
                "data",
                [2u64],
                Selection::All,
            )
            .create("vds")
            .unwrap();
        file.close().unwrap();

        let file = H5File::open(&path).unwrap();
        let ds = file.dataset("vds").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![2, 2]);
        source(2);
        assert_eq!(ds.shape().unwrap(), vec![3, 2]);
        assert_eq!(ds.read_raw::<i32>().unwrap(), vec![0, 0, 1, 1, 2, 2]);
        drop((ds, file));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `H5D_VDS_FIRST_MISSING` ignores the printf gap: `H5D__virtual_init`
    /// reads the gap property only under `H5D_VDS_LAST_AVAILABLE` and forces
    /// it to 0 otherwise (H5Dvirtual.c:2182-2188). Measured against libhdf5
    /// 1.14.6: gap 2 under this view still gives two rows.
    #[test]
    fn the_first_missing_view_ignores_the_printf_gap() {
        use crate::{DatasetAccess, VirtualView};
        let path = printf_gap_file("vds_printf_first_missing");
        let file = H5File::open(&path).unwrap();
        for gap in [0u64, 2] {
            let ds = file
                .dataset_with(
                    "vds",
                    DatasetAccess::new()
                        .virtual_view(VirtualView::FirstMissing)
                        .virtual_printf_gap(gap),
                )
                .unwrap();
            assert_eq!(ds.shape().unwrap(), vec![2, 2], "gap {gap}");
            assert_eq!(
                ds.read_raw::<i32>().unwrap(),
                vec![0, 1, 100, 101],
                "gap {gap}"
            );
        }
        drop(file);
        std::fs::remove_file(&path).ok();
    }

    /// On a mapping unlimited on both sides the view is
    /// `H5S_hyper_get_clip_extent_match`'s `incl_trail`
    /// (H5Dvirtual.c:1447-1451): with a stride wider than its block, the
    /// extent under `H5D_VDS_LAST_AVAILABLE` ends at the last mapped row,
    /// and under `H5D_VDS_FIRST_MISSING` it runs on to where the next block
    /// would start. Measured against libhdf5 1.14.6 over a three-row source
    /// with stride 3 and block 2: two rows and three rows.
    #[test]
    fn the_view_decides_whether_a_trailing_gap_is_inside_the_extent() {
        use crate::format::selection::UNLIMITED;
        use crate::{DatasetAccess, Hyperslab, RegularHyperslab, Selection, VirtualView};
        let strided = || Selection::Hyperslab {
            rank: 2,
            form: Hyperslab::Regular(RegularHyperslab {
                start: vec![0, 0],
                stride: vec![3, 1],
                count: vec![UNLIMITED, 1],
                block: vec![2, 2],
            }),
        };
        let path = temp_path("vds_view_trail");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([3u64, 2])
                .max_shape(&[None, Some(2)])
                .chunk(&[1, 2])
                .create("src")
                .unwrap()
                .write_raw(&(0..6i32).collect::<Vec<_>>())
                .unwrap();
            file.new_dataset::<i32>()
                .shape([1u64, 2])
                .max_shape(&[None, Some(2)])
                .fill_value(-9i32)
                .virtual_mapping(strided(), ".", "src", [3u64, 2], strided())
                .create("vds")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        {
            let last = file.dataset("vds").unwrap();
            assert_eq!(last.shape().unwrap(), vec![2, 2]);
            assert_eq!(last.read_raw::<i32>().unwrap(), vec![0, 1, 2, 3]);
        }
        // The handle above is gone, so this open is the one that resolves.
        let first = file
            .dataset_with(
                "vds",
                DatasetAccess::new().virtual_view(VirtualView::FirstMissing),
            )
            .unwrap();
        assert_eq!(first.shape().unwrap(), vec![3, 2]);
        assert_eq!(first.read_raw::<i32>().unwrap(), vec![0, 1, 2, 3, -9, -9]);
        drop(file);
        std::fs::remove_file(&path).ok();
    }

    /// The property list reads back what was set (`H5Pget_virtual_view`,
    /// `H5Pget_virtual_printf_gap`), and the gap `HSIZE_UNDEF` that
    /// `H5Pset_virtual_printf_gap` refuses is refused by the open that would
    /// have used it.
    #[test]
    fn the_access_property_list_reads_back_and_refuses_hsize_undef() {
        use crate::{DatasetAccess, VirtualView};
        let plist = DatasetAccess::new();
        assert_eq!(plist.view(), VirtualView::LastAvailable);
        assert_eq!(plist.printf_gap(), 0);
        let set = plist
            .virtual_view(VirtualView::FirstMissing)
            .virtual_printf_gap(4);
        assert_eq!(set.view(), VirtualView::FirstMissing);
        // The *property* keeps what was set even though the resolution under
        // this view scans with 0.
        assert_eq!(set.printf_gap(), 4);

        let path = printf_gap_file("vds_printf_gap_undef");
        let file = H5File::open(&path).unwrap();
        let err = match file.dataset_with("vds", DatasetAccess::new().virtual_printf_gap(u64::MAX))
        {
            Ok(_) => panic!("HSIZE_UNDEF is not a valid printf gap size"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("HSIZE_UNDEF"), "{err}");
        drop(file);
        std::fs::remove_file(&path).ok();
    }

    /// The rank-2 `count = (H5S_UNLIMITED, 1)`, `block = (1, 2)` selection
    /// both sides of an unlimited row-wise mapping use.
    fn unlimited_rows() -> crate::Selection {
        use crate::format::selection::UNLIMITED;
        use crate::{Hyperslab, RegularHyperslab, Selection};
        Selection::Hyperslab {
            rank: 2,
            form: Hyperslab::Regular(RegularHyperslab {
                start: vec![0, 0],
                stride: vec![1, 1],
                count: vec![UNLIMITED, 1],
                block: vec![1, 2],
            }),
        }
    }

    /// An unlimited virtual selection over a *limited* source selection is
    /// the printf shape, and without a `%b` in a source name there is no
    /// second dataset to fill the second block —
    /// `H5D_virtual_check_mapping_post` refuses it, and so does this.
    #[test]
    fn an_unlimited_virtual_selection_over_a_limited_source_is_refused() {
        use crate::Selection;
        let path = temp_path("vds_unlim_limited_src");
        let file = H5File::create(&path).unwrap();
        let err = match file
            .new_dataset::<i32>()
            .shape([1u64, 2])
            .max_shape(&[None, Some(2)])
            .virtual_mapping(unlimited_rows(), "src.h5", "src", [2u64], Selection::All)
            .create("vds")
        {
            Ok(_) => panic!("no printf substitution names the mapping's later blocks"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("printf"), "{err}");
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// A virtual dataset stores nothing of its own, so it cannot also be one
    /// of the storage classes that do.
    #[test]
    fn a_virtual_dataset_cannot_also_be_chunked_or_external() {
        use crate::Selection;
        let path = temp_path("vds_exclusive");
        let file = H5File::create(&path).unwrap();
        let builder = || {
            file.new_dataset::<i32>().shape([16u64]).virtual_mapping(
                Selection::All,
                "src.h5",
                "src",
                [16u64],
                Selection::All,
            )
        };
        for (which, res) in [
            ("chunked", builder().chunk(&[4]).create("a")),
            ("compact", builder().compact().create("b")),
            (
                "external",
                builder().external(&[("x.raw", 0, 64)]).create("c"),
            ),
            ("references", builder().object_references().create("d")),
        ] {
            match res {
                Ok(_) => panic!("a virtual dataset cannot also be {which}"),
                Err(e) => assert!(e.to_string().contains("virtual dataset"), "{which}: {e}"),
            }
        }
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
    }

    /// Deleting a virtual dataset frees the global heap object its mapping
    /// list lived in — `H5D__virtual_delete` reaches `H5HG_remove` — so the
    /// next dataset's own heap object reuses that space instead of the file
    /// growing by a whole collection per deleted virtual dataset.
    #[test]
    fn deleting_a_virtual_dataset_frees_its_mapping_list() {
        use crate::Selection;
        let path = temp_path("vds_delete");
        let baseline = {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([16u64])
                .virtual_mapping(Selection::All, "src.h5", "src", [16u64], Selection::All)
                .create("vds")
                .unwrap();
            file.delete_dataset("vds").unwrap();
            file.close().unwrap();
            std::fs::metadata(&path).unwrap().len()
        };
        std::fs::remove_file(&path).ok();

        // Ten more create-then-delete rounds must land on the same file size:
        // each round's heap object is removed, its collection becomes empty
        // and returns to the allocator, and the next round takes it back.
        let file = H5File::create(&path).unwrap();
        for i in 0..10 {
            let name = format!("vds{i}");
            file.new_dataset::<i32>()
                .shape([16u64])
                .virtual_mapping(Selection::All, "src.h5", "src", [16u64], Selection::All)
                .create(&name)
                .unwrap();
            file.delete_dataset(&name).unwrap();
        }
        file.close().unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), baseline);
        std::fs::remove_file(&path).ok();
    }

    /// [`H5Dataset::storage_layout`] tells the four classes apart — the
    /// negative case for any one class is simply that it is not another.
    #[test]
    fn storage_layout_reports_each_class() {
        use crate::StorageLayout;
        let path = temp_path("storage_layout");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([4u64])
                .create("contig")
                .unwrap();
            file.new_dataset::<i32>()
                .shape([4u64])
                .compact()
                .create("compact")
                .unwrap();
            file.new_dataset::<i32>()
                .shape([8u64])
                .chunk(&[4])
                .create("chunked")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("contig").unwrap().storage_layout().unwrap(),
            StorageLayout::Contiguous
        );
        assert_eq!(
            file.dataset("compact").unwrap().storage_layout().unwrap(),
            StorageLayout::Compact
        );
        assert_eq!(
            file.dataset("chunked").unwrap().storage_layout().unwrap(),
            StorageLayout::Chunked
        );
    }

    #[test]
    fn storage_layout_in_write_mode() {
        let path = temp_path("storage_layout_write_mode");
        let file = H5File::create(&path).unwrap();
        let ds = file
            .new_dataset::<i32>()
            .shape([4u64])
            .create("data")
            .unwrap();
        assert_eq!(
            ds.storage_layout().unwrap(),
            crate::StorageLayout::Contiguous
        );
        file.close().unwrap();
    }

    /// [`H5Dataset::chunk_index`] reports the real on-disk index kind
    /// (extensible array for one unlimited dimension, version-1 B-tree
    /// under a legacy libver bound) and `None` for an unchunked dataset —
    /// the negative case.
    #[test]
    fn chunk_index_reports_the_stored_kind() {
        use crate::ChunkIndex;
        let path = temp_path("chunk_index");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([4u64])
                .create("contig")
                .unwrap();
            file.new_dataset::<i32>()
                .shape([16u64])
                .chunk(&[4])
                .max_shape(&[None])
                .create("earray")
                .unwrap();
            file.set_libver_latest(false).unwrap();
            file.new_dataset::<i32>()
                .shape([8u64])
                .chunk(&[4])
                .max_shape(&[None])
                .create("btree1")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(file.dataset("contig").unwrap().chunk_index().unwrap(), None);
        assert_eq!(
            file.dataset("earray").unwrap().chunk_index().unwrap(),
            Some(ChunkIndex::ExtensibleArray)
        );
        assert_eq!(
            file.dataset("btree1").unwrap().chunk_index().unwrap(),
            Some(ChunkIndex::BtreeV1)
        );
    }

    /// [`H5Dataset::filters`] reports the stored pipeline in order — and
    /// the negative case: an unfiltered dataset reports an empty pipeline,
    /// not an error.
    #[cfg(feature = "deflate")]
    #[test]
    fn filters_reports_the_stored_pipeline() {
        use crate::format::messages::filter::{FILTER_DEFLATE, FILTER_SHUFFLE, FLAG_OPTIONAL};
        let path = temp_path("filters");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([16u64])
                .create("unfiltered")
                .unwrap();
            file.new_dataset::<i32>()
                .shape([16u64])
                .chunk(&[4])
                .shuffle()
                .deflate(6)
                .create("filtered")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("unfiltered").unwrap().filters().unwrap(),
            Vec::new()
        );
        let filters = file.dataset("filtered").unwrap().filters().unwrap();
        assert_eq!(filters.len(), 2);
        assert_eq!(filters[0].id, FILTER_SHUFFLE);
        assert_eq!(filters[0].flags, FLAG_OPTIONAL);
        assert_eq!(filters[1].id, FILTER_DEFLATE);
        assert_eq!(filters[1].cd_values, vec![6]);
    }

    /// [`H5Dataset::fill_value`] reports the explicit bytes for a dataset
    /// created with `.fill_value(...)`, and the negative case: a dataset
    /// with no fill value set reports [`FillValue::Default`], not an error.
    /// `FillValue::Undefined` has no constructor on either this crate's
    /// writer or h5py's public API, so it is not exercised here.
    #[test]
    fn fill_value_reports_the_stored_value() {
        use crate::FillValue;
        let path = temp_path("fill_value");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([4u64])
                .create("unset")
                .unwrap();
            file.new_dataset::<i32>()
                .shape([4u64])
                .fill_value(-7i32)
                .create("set")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("unset").unwrap().fill_value().unwrap(),
            FillValue::Default
        );
        assert_eq!(
            file.dataset("set").unwrap().fill_value().unwrap(),
            FillValue::UserDefined((-7i32).to_le_bytes().to_vec())
        );
    }

    /// The three `H5D__efl_construct` / `H5Pset_external` rules an
    /// `H5O_EFL_UNLIMITED` slot lives inside: it may only be the last slot,
    /// an unlimited dataspace must have one, and only the first dimension
    /// may be extendible.
    #[test]
    fn the_unlimited_external_slot_keeps_its_three_rules() {
        use crate::format::messages::external_file_list::UNLIMITED;
        let path = temp_path("efl_unlim_rules");
        let file = H5File::create(&path).unwrap();

        // "previous file size is unlimited": nothing behind an unlimited slot
        // could ever be reached.
        let err = match file
            .new_dataset::<i32>()
            .shape([8u64])
            .external(&[("a.raw", 0, UNLIMITED), ("b.raw", 0, 32)])
            .create("mid")
        {
            Ok(_) => panic!("an unlimited slot absorbs everything behind it"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("previous file size is unlimited"), "{err}");

        // "unlimited dataspace but finite storage".
        let err = match file
            .new_dataset::<i32>()
            .shape([8u64])
            .max_shape(&[None])
            .external(&[("a.raw", 0, 32)])
            .create("finite")
        {
            Ok(_) => panic!("no finite reservation covers an unlimited extent"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("unlimited dataspace"), "{err}");

        // "only the first dimension can be extendible".
        let err = match file
            .new_dataset::<i32>()
            .shape([2u64, 4])
            .max_shape(&[Some(2), None])
            .external(&[("a.raw", 0, UNLIMITED)])
            .create("dim1")
        {
            Ok(_) => panic!("only the slowest-varying dimension may be extendible"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("only the first dimension"), "{err}");

        // And the legal shape: an unlimited last slot under an unlimited
        // first dimension.
        file.new_dataset::<i32>()
            .shape([8u64])
            .max_shape(&[None])
            .external(&[("a.raw", 0, 16), ("b.raw", 0, UNLIMITED)])
            .create("ok")
            .unwrap()
            .write_raw(&(0..8i32).collect::<Vec<_>>())
            .unwrap();
        file.close().unwrap();
        std::fs::remove_file(&path).ok();
        for raw in ["a.raw", "b.raw"] {
            std::fs::remove_file(raw).ok();
        }
    }

    /// An unlimited slot reserves nothing, so a read of it is bounded by the
    /// dataset's extent and by what the file physically holds: the tail past
    /// the end of a short raw file reads back as zero, exactly as
    /// `H5D__efl_read` fills it.
    #[test]
    fn an_unlimited_external_slot_reads_zero_past_the_end_of_its_file() {
        use crate::format::messages::external_file_list::UNLIMITED;
        let dir = std::env::temp_dir().join(format!("rh5_efl_short_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("f.h5");
        let raw = dir.join("short.raw");
        // Four elements' worth of bytes for an eight-element dataset.
        std::fs::write(&raw, [0u8; 16]).unwrap();
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([8u64])
                .max_shape(&[None])
                .external(&[(raw.to_str().unwrap(), 0, UNLIMITED)])
                .create("data")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("data").unwrap().read_raw::<i32>().unwrap(),
            vec![0i32; 8]
        );
        drop(file);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// [`H5Dataset::external_files`] reports the stored segment list in
    /// order, and the negative case: a dataset whose data lives in this
    /// file reports an empty list, not an error.
    #[test]
    fn external_files_reports_the_stored_segments() {
        let path = temp_path("external_files");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([4u64])
                .create("contig")
                .unwrap();
            file.new_dataset::<i32>()
                .shape([16u64])
                .external(&[("a.raw", 0, 32), ("b.raw", 8, 32)])
                .create("external")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("contig").unwrap().external_files().unwrap(),
            Vec::new()
        );
        let segments = file.dataset("external").unwrap().external_files().unwrap();
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].name, "a.raw");
        assert_eq!(segments[0].offset, 0);
        assert_eq!(segments[0].size, 32);
        assert_eq!(segments[1].name, "b.raw");
        assert_eq!(segments[1].offset, 8);
        assert_eq!(segments[1].size, 32);
    }

    /// [`H5Dataset::max_shape`] reports an unlimited axis as `None` and a
    /// fixed one as its current size — and the negative case: a dataset
    /// with no maximum-dimensions message reports max == current, not an
    /// error.
    #[test]
    fn max_shape_reports_unlimited_and_fixed_axes() {
        let path = temp_path("max_shape");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([4u64, 8])
                .create("fixed")
                .unwrap();
            file.new_dataset::<i32>()
                .shape([4u64, 8])
                .chunk(&[2, 8])
                .max_shape(&[None, Some(8)])
                .create("unlimited")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("fixed").unwrap().max_shape().unwrap(),
            vec![Some(4), Some(8)]
        );
        assert_eq!(
            file.dataset("unlimited").unwrap().max_shape().unwrap(),
            vec![None, Some(8)]
        );
    }

    /// [`H5Dataset::virtual_mappings`] reports the stored source/virtual
    /// mapping list in order, and the negative case: a dataset with no
    /// virtual layout reports an empty list, not an error.
    #[test]
    fn virtual_mappings_reports_the_stored_mappings() {
        use crate::Selection;
        let path = temp_path("virtual_mappings");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([4u64])
                .create("plain")
                .unwrap();
            file.new_dataset::<i32>()
                .shape([16u64])
                .virtual_mapping(Selection::All, "src.h5", "src", [16u64], Selection::All)
                .create("vds")
                .unwrap();
            file.close().unwrap();
        }
        let file = H5File::open(&path).unwrap();
        assert_eq!(
            file.dataset("plain").unwrap().virtual_mappings().unwrap(),
            Vec::new()
        );
        let mappings = file.dataset("vds").unwrap().virtual_mappings().unwrap();
        assert_eq!(mappings.len(), 1);
        assert_eq!(mappings[0].source_file_name, "src.h5");
        assert_eq!(mappings[0].source_dset_name, "src");
        assert_eq!(mappings[0].source_selection, Selection::All);
        assert_eq!(mappings[0].virtual_selection, Selection::All);
    }
}

/// Reads take the file's lock shared.
#[cfg(all(test, feature = "threadsafe"))]
mod shared_read {
    use crate::{H5File, Selection};

    /// A read runs to completion while another thread holds the file's lock
    /// shared, where a read that needed it exclusively would wait for that
    /// thread. Covers a chunked read, a slice, and a virtual dataset's first
    /// read, which opens its source file.
    #[test]
    fn a_read_runs_while_another_thread_holds_the_file_shared() {
        let dir =
            std::env::temp_dir().join(format!("hdf5_dataset_shared_read_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let data: Vec<i32> = (0..64).collect();
        {
            let file = H5File::create(dir.join("src.h5")).unwrap();
            file.new_dataset::<i32>()
                .shape([64u64])
                .create("data")
                .unwrap()
                .write_raw(&data)
                .unwrap();
            file.close().unwrap();
        }
        let path = dir.join("main.h5");
        {
            let file = H5File::create(&path).unwrap();
            file.new_dataset::<i32>()
                .shape([64u64])
                .chunk(&[8])
                .create("c")
                .unwrap()
                .write_raw(&data)
                .unwrap();
            file.new_dataset::<i32>()
                .shape([64u64])
                .virtual_mapping(Selection::All, "src.h5", "data", [64u64], Selection::All)
                .create("v")
                .unwrap();
            file.close().unwrap();
        }

        let file = H5File::open(&path).unwrap();
        let c = file.dataset("c").unwrap();
        let v = file.dataset("v").unwrap();
        let held = crate::file::borrow_inner(&file.inner).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            let got = (|| {
                Ok::<_, crate::Hdf5Error>((
                    c.read_raw::<i32>()?,
                    c.read_slice::<i32>(&[10], &[4])?,
                    v.read_raw::<i32>()?,
                ))
            })();
            tx.send(got).unwrap();
            // Dropping `c` and `v` takes the lock exclusively, after `held`.
        });
        let got = rx.recv_timeout(std::time::Duration::from_secs(60));
        drop(held);
        reader.join().unwrap();
        let (whole, slice, virt) = got
            .expect("the read waited on a lock another thread held shared")
            .unwrap();
        assert_eq!(whole, data);
        assert_eq!(slice, vec![10, 11, 12, 13]);
        assert_eq!(virt, data);
        drop(file);
        std::fs::remove_dir_all(&dir).ok();
    }
}
