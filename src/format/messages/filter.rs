//! Filter pipeline message (type 0x0B).
//!
//! Describes a pipeline of data filters (compression, checksumming, etc.)
//! applied to chunk data.
//!
//! Version 2 binary layout:
//! ```text
//! Byte 0: version = 2
//! Byte 1: number of filters
//! For each filter:
//!   filter_id:     u16 LE
//!   [if filter_id >= 256: name_length: u16 LE, name: NUL-padded string]
//!   flags:         u16 LE
//!   num_cd_values: u16 LE
//!   cd_values:     num_cd_values * u32 LE
//! ```
//!
//! Version 1 binary layout (written by libhdf5 / h5py with the default
//! `libver` bounds):
//! ```text
//! Byte 0: version = 1
//! Byte 1: number of filters
//! Bytes 2..8: 6 reserved bytes
//! For each filter:
//!   filter_id:     u16 LE
//!   name_length:   u16 LE        (always present, name padded to a
//!                                 multiple of 8 bytes)
//!   flags:         u16 LE
//!   num_cd_values: u16 LE
//!   name:          name_length bytes (NUL-padded to a multiple of 8)
//!   cd_values:     num_cd_values * u32 LE
//!   [if num_cd_values is odd: 4 bytes padding]
//! ```

use crate::format::alloc::{append, copied, with_room};
use crate::format::defined::{append_defined, Byte};
use crate::format::messages::datatype::DatatypeMessage;
use crate::format::shuffle::{
    bitshuffle_block_into, bitunshuffle_block_into, trans_byte_elem, untrans_byte_elem,
    BitshuffleScratch,
};
use crate::format::{FormatError, FormatResult};

/// Well-known filter IDs.
pub const FILTER_DEFLATE: u16 = 1;
pub const FILTER_SHUFFLE: u16 = 2;
pub const FILTER_FLETCHER32: u16 = 3;
pub const FILTER_SZIP: u16 = 4;
pub const FILTER_NBIT: u16 = 5;
pub const FILTER_SCALEOFFSET: u16 = 6;
pub const FILTER_BZIP2: u16 = 307;
pub const FILTER_LZF: u16 = 32000;
pub const FILTER_BLOSC: u16 = 32001;
pub const FILTER_LZ4: u16 = 32004;
pub const FILTER_BSHUF: u16 = 32008;
/// Bitshuffle compression sub-option (`cd_values[4]`): apply LZ4 after the
/// bit transpose. Matches `BSHUF_H5_COMPRESS_LZ4` in the canonical filter.
pub const BSHUF_COMPRESS_LZ4: u32 = 2;
/// `BSHUF_H5_COMPRESS_ZSTD` (lib/bitshuffle/src/bshuf_h5filter.h:47,
/// hdf5plugin v6.0.0).
const BSHUF_COMPRESS_ZSTD: u32 = 3;
pub const FILTER_ZFP: u16 = 32013;
pub const FILTER_ZSTD: u16 = 32015;
pub const FILTER_JPEG: u16 = 32019;
pub const FILTER_BITGROOM: u16 = 32022;
pub const FILTER_BITROUND: u16 = 32023;
pub const FILTER_BLOSC2: u16 = 32026;

/// Filter flags (`H5Zpublic.h`). A mandatory filter must run; if it can't
/// (e.g. a compressor whose output would be larger than its input), the
/// write fails. An optional filter is silently skipped for that chunk
/// instead, with the skip recorded in the chunk's filter mask.
///
/// Every builtin and registered filter libhdf5 sets through its own
/// `H5Pset_*` convenience call (`H5Pset_deflate`, `H5Pset_shuffle`,
/// `H5Pset_szip`, `H5Pset_nbit`, `H5Pset_scaleoffset`) or through
/// `H5Pset_filter` for a dynamically loaded one (h5py's `filters.py`
/// `fill_dcpl`) uses `H5Z_FLAG_OPTIONAL`. `H5Pset_fletcher32` is the sole
/// exception: a checksum is meaningless if it can be skipped, so it is
/// `H5Z_FLAG_MANDATORY` (H5Pocpl.c).
pub const FLAG_OPTIONAL: u16 = 1;
/// See [`FLAG_OPTIONAL`]. Matches `H5Z_FLAG_MANDATORY`; used only by
/// `H5Pset_fletcher32`.
pub const FLAG_MANDATORY: u16 = 0;

/// The name a filter is registered under: libhdf5's own (the `H5Z_class2_t`
/// name of `H5Z_DEFLATE`, `H5Z_SHUFFLE`, `H5Z_FLETCHER32`, `H5Z_SZIP`,
/// `H5Z_NBIT` and `H5Z_SCALEOFFSET`), h5py 3.15.1's LZF (lzf/lzf_filter.c:75),
/// and each plugin hdf5plugin 6.0.0 registers (lib/bitshuffle/src/
/// bshuf_h5filter.c:243, lib/hdf5-blosc/src/blosc_filter.c:50,
/// lib/HDF5-Blosc2/src/blosc2_filter.c:73, lib/H5Zbzip2_plugin.c:20,
/// lib/LZ4/H5Zlz4.c:48, lib/HDF5Plugin-Zstandard/zstd_h5plugin.c:68,
/// lib/H5Z-ZFP/src/H5Zzfp.c:106-108, lib/SZ/hdf5-filter/H5Z-SZ/src/H5Z_SZ.c:30,
/// lib/SZ3/tools/H5Z-SZ3/src/H5Z_SZ3.cpp:34, lib/H5Z-SPERR/src/h5z-sperr.c:568,
/// lib/fcidecomp/src/fcidecomp/fcicomp-H5Zjpegls/src/H5Zjpegls.c:41).
/// `H5O__pline_encode` writes it when the message carries no name of its own
/// (H5Opline.c:310-315 at eeba6ab8); `None`, a zero name length, is what it
/// writes when `H5Z_find` resolves nothing.
fn registered_name(id: u16) -> Option<&'static str> {
    match id {
        FILTER_DEFLATE => Some("deflate"),
        FILTER_SHUFFLE => Some("shuffle"),
        FILTER_FLETCHER32 => Some("fletcher32"),
        FILTER_SZIP => Some("szip"),
        FILTER_NBIT => Some("nbit"),
        FILTER_SCALEOFFSET => Some("scaleoffset"),
        FILTER_BZIP2 => Some("bzip2"),
        FILTER_LZF => Some("lzf"),
        FILTER_BLOSC => Some("blosc"),
        FILTER_LZ4 => {
            Some("HDF5 lz4 filter; see http://www.hdfgroup.org/services/contributions.html")
        }
        FILTER_BSHUF => Some("bitshuffle; see https://github.com/kiyo-masui/bitshuffle"),
        FILTER_ZFP => Some("H5Z-ZFP-1.1.1 (ZFP-1.0.1)"),
        FILTER_ZSTD => Some("Zstandard compression: http://www.zstd.net"),
        32017 => Some("SZ compressor/decompressor for floating-point data."),
        32018 => Some("HDF5 JPEG-LS filter"),
        32024 => Some("SZ3 compressor/decompressor for floating-point data."),
        FILTER_BLOSC2 => Some("blosc2"),
        32028 => Some("H5Z-SPERR"),
        _ => None,
    }
}

/// The compressor of [`FilterPipeline::blosc`] — hdf5plugin's `Blosc`
/// `cname` (src/hdf5plugin/_filters.py:188-195, hdf5plugin v6.0.0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BloscCompressor {
    BloscLz = 0,
    Lz4 = 1,
    Lz4Hc = 2,
    Snappy = 3,
    Zlib = 4,
    Zstd = 5,
}

/// The shuffle of [`FilterPipeline::blosc`] — hdf5plugin's `Blosc`
/// `shuffle` (src/hdf5plugin/_filters.py:176-182, hdf5plugin v6.0.0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BloscShuffle {
    None = 0,
    Byte = 1,
    Bit = 2,
}

/// The compressor of [`FilterPipeline::blosc2`] — hdf5plugin's `Blosc2`
/// `cname` (src/hdf5plugin/_filters.py:251-257, hdf5plugin v6.0.0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Blosc2Compressor {
    BloscLz = 0,
    Lz4 = 1,
    Lz4Hc = 2,
    Zlib = 4,
    Zstd = 5,
}

/// The pre-compression filter of [`FilterPipeline::blosc2`] — hdf5plugin's
/// `Blosc2` `filters` (src/hdf5plugin/_filters.py:233-246, hdf5plugin
/// v6.0.0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Blosc2Filter {
    None = 0,
    /// Byte shuffle.
    Shuffle = 1,
    /// Bit shuffle.
    BitShuffle = 2,
    /// Each block XORed with the chunk's first.
    Delta = 3,
    /// Mantissa truncation with c-blosc2's precision 0, which it refuses:
    /// every chunk is then stored unfiltered, as the filter is optional.
    TruncPrec = 4,
}

/// The scale type of [`FilterPipeline::scaleoffset`] —
/// `H5Z_SO_scale_type_t` (H5Zpublic.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleType {
    /// `H5Z_SO_FLOAT_DSCALE`: a float, keeping `scale_factor` decimal digits.
    FloatDScale = 0,
    /// `H5Z_SO_FLOAT_ESCALE`: a float scaled by exponent, which the filter
    /// refuses to run (H5Zscaleoffset.c:1178-1179), so an optional one is
    /// skipped on every chunk.
    FloatEScale = 1,
    /// `H5Z_SO_INT`: an integer, packed to `scale_factor` bits (0: as few
    /// as each chunk needs).
    Int = 2,
}

/// A single filter in the pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Filter {
    /// Filter identifier (1 = deflate, 2 = shuffle, etc.).
    pub id: u16,
    /// Filter flags. Bit 0: filter is optional (0 = mandatory).
    pub flags: u16,
    /// Client data values (filter-specific parameters).
    pub cd_values: Vec<u32>,
    /// The filter's name as `H5Pget_filter2` reports it (H5Pocpl.c:1150-1167
    /// at eeba6ab8): the one its pipeline message stores, read up to the NUL
    /// as `H5O__pline_decode` reads it (H5Opline.c:190-210), else the one the
    /// filter registers under; `None` for an unregistered filter that stores
    /// none. A filter built in code may leave it `None`: a message is written
    /// with this name or, without one, the registered one, as
    /// `H5O__pline_encode` writes it (H5Opline.c:305-317).
    pub name: Option<String>,
}

/// A pipeline of data filters applied to chunk data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterPipeline {
    /// Ordered list of filters in the pipeline.
    pub filters: Vec<Filter>,
}

impl Filter {
    /// A filter of `id` named as it registers, as `H5Pget_filter2` names one
    /// a `H5Pset_*` call appended.
    fn registered(id: u16, flags: u16, cd_values: Vec<u32>) -> Self {
        Self {
            id,
            flags,
            cd_values,
            name: registered_name(id).map(String::from),
        }
    }

    /// The name a pipeline message gives the filter: its own, else the one it
    /// registers under, as `H5O__pline_encode` picks it (H5Opline.c:305-317
    /// at eeba6ab8), up to the NUL `strlen` stops at.
    fn stored_name(&self) -> Option<&str> {
        let name = self.name.as_deref().or_else(|| registered_name(self.id))?;
        name.split('\0').next()
    }

    /// What this build lacks to compress through the filter, with the
    /// parameters set_local leaves it.
    pub(crate) fn missing_encoder(&self) -> Option<MissingEncoder> {
        const DEFLATE: (&str, bool) = ("deflate", cfg!(feature = "deflate"));
        const LZ4: (&str, bool) = ("lz4", cfg!(feature = "lz4"));
        const ZSTD: (&str, bool) = ("zstd", cfg!(feature = "zstd"));
        const BZIP2: (&str, bool) = ("bzip2", cfg!(feature = "bzip2"));
        const BLOSC: (&str, bool) = ("blosc", cfg!(feature = "blosc"));
        let (feature, built) = match self.id {
            FILTER_DEFLATE => DEFLATE,
            FILTER_LZ4 => LZ4,
            FILTER_ZSTD => ZSTD,
            FILTER_BZIP2 => BZIP2,
            FILTER_BLOSC | FILTER_BLOSC2 if !BLOSC.1 => BLOSC,
            FILTER_BLOSC | FILTER_BLOSC2 => match self.cd_values.get(6) {
                Some(&c) if c == BloscCompressor::Zlib as u32 => DEFLATE,
                Some(&c) if c == BloscCompressor::Zstd as u32 => ZSTD,
                _ => return None,
            },
            FILTER_BSHUF => match BshufCodec::of(self) {
                BshufCodec::Plain => return None,
                BshufCodec::Lz4 => LZ4,
                BshufCodec::Zstd(_) => ZSTD,
            },
            FILTER_SHUFFLE | FILTER_FLETCHER32 | FILTER_SZIP | FILTER_NBIT | FILTER_SCALEOFFSET
            | FILTER_LZF | FILTER_BITGROOM | FILTER_BITROUND => return None,
            _ => return Some(MissingEncoder::Unregistered),
        };
        (!built).then_some(MissingEncoder::Feature(feature))
    }
}

/// What a build lacks to compress through a filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MissingEncoder {
    /// The cargo feature building its codec.
    Feature(&'static str),
    /// No build has it: libhdf5 without its plugin finds it unregistered.
    Unregistered,
}

impl FilterPipeline {
    /// Create a pipeline with a single deflate (gzip) filter.
    ///
    /// `level` is the compression level (0-9). A level of 0 means no
    /// compression, 9 is maximum compression. The HDF5 default is 6.
    pub fn deflate(level: u32) -> Self {
        Self {
            filters: vec![Filter::registered(
                FILTER_DEFLATE,
                FLAG_OPTIONAL, // H5Pset_deflate (H5Pocpl.c)
                vec![level],
            )],
        }
    }

    /// Create a pipeline with a single shuffle filter — `H5Pset_shuffle`.
    ///
    /// Shuffle reorders a chunk's bytes by their position within an element,
    /// gathering each element's first bytes together, then each element's
    /// second bytes, and so on. It compresses nothing by itself — its output
    /// is a permutation of its input, exactly as long — so it is normally the
    /// first stage before a compressor. `H5Pset_shuffle` sets it alone all the
    /// same, and libhdf5 stores the permuted bytes with no filter behind it.
    ///
    /// The filter takes no value here: the element size it carries is the
    /// dataset's, filled in when the dataset is created.
    pub fn shuffle() -> Self {
        Self {
            filters: vec![Filter::registered(
                FILTER_SHUFFLE,
                FLAG_OPTIONAL, // H5Pset_shuffle (H5Pdcpl.c)
                Vec::new(),
            )],
        }
    }

    /// Create a pipeline with shuffle + deflate for better compression.
    ///
    /// Shuffle reorders bytes by position within elements, then deflate
    /// compresses the shuffled stream at `level`.
    pub fn shuffle_deflate(level: u32) -> Self {
        let mut pipeline = Self::shuffle();
        pipeline.filters.extend(Self::deflate(level).filters);
        pipeline
    }

    /// Create a pipeline with a single LZ4 filter (registered filter 32004).
    pub fn lz4() -> Self {
        Self {
            filters: vec![Filter::registered(
                FILTER_LZ4,
                FLAG_OPTIONAL, // dynamically registered filter (H5Pset_filter)
                vec![],
            )],
        }
    }

    /// Create a pipeline with a single Zstandard filter.
    ///
    /// `level` is the compression level (1-22, default 3).
    pub fn zstd(level: u32) -> Self {
        Self {
            filters: vec![Filter::registered(
                FILTER_ZSTD,
                FLAG_OPTIONAL, // dynamically registered filter (H5Pset_filter)
                vec![level],
            )],
        }
    }

    /// Create a pipeline with a single blosc filter (registered filter 32001):
    /// what `hdf5plugin.Blosc(cname, clevel, shuffle)` appends through h5py
    /// (src/hdf5plugin/_filters.py:197-204, hdf5plugin v6.0.0; h5py 3.15.1
    /// _hl/filters.py:299). The filter and format versions, the type size
    /// and the chunk's bytes are filled in when the dataset is created.
    /// `None` for a `level` past 9, which `Blosc` refuses.
    pub fn blosc(compressor: BloscCompressor, level: u32, shuffle: BloscShuffle) -> Option<Self> {
        (level <= 9).then(|| Self {
            filters: vec![Filter::registered(
                FILTER_BLOSC,
                FLAG_OPTIONAL,
                vec![0, 0, 0, 0, level, shuffle as u32, compressor as u32],
            )],
        })
    }

    /// [`blosc`](Self::blosc) compressing each chunk with c-blosc's forced
    /// `blocksize`, as `BloscCompressCtx::blocksize` does; 0 is
    /// [`blosc`](Self::blosc) itself. The size goes in cd slot 7, which
    /// hdf5plugin's filter neither sets nor reads (blosc_filter.c:163-181):
    /// it only steers this crate's writes, and every frame records the block
    /// size it was written with.
    pub fn blosc_with_blocksize(
        compressor: BloscCompressor,
        level: u32,
        shuffle: BloscShuffle,
        blocksize: u32,
    ) -> Option<Self> {
        let mut pipeline = Self::blosc(compressor, level, shuffle)?;
        if blocksize != 0 {
            pipeline.filters[0].cd_values.push(blocksize);
        }
        Some(pipeline)
    }

    /// Create a pipeline with a single Blosc2 filter (registered filter
    /// 32026): what `hdf5plugin.Blosc2(cname, clevel, filters)` appends
    /// (src/hdf5plugin/_filters.py:259-272, hdf5plugin v6.0.0). The type
    /// size, the chunk's bytes and an N-D chunk's shape are filled in when
    /// the dataset is created. `None` for a `level` past 9, which `Blosc2`
    /// refuses.
    pub fn blosc2(compressor: Blosc2Compressor, level: u32, filter: Blosc2Filter) -> Option<Self> {
        (level <= 9).then(|| Self {
            filters: vec![Filter::registered(
                FILTER_BLOSC2,
                FLAG_OPTIONAL,
                vec![0, 0, 0, 0, level, filter as u32, compressor as u32],
            )],
        })
    }

    /// Create a pipeline with a single bitshuffle filter (registered filter
    /// 32008), bit transpose only (no secondary compression): what
    /// `hdf5plugin.Bitshuffle(cname="none")` appends. The filter's version
    /// and the element size are filled in when the dataset is created.
    pub fn bshuf() -> Self {
        Self {
            filters: vec![Filter::registered(
                FILTER_BSHUF,
                FLAG_OPTIONAL, // dynamically registered filter (H5Pset_filter)
                // [block_size, compression]
                vec![0, 0],
            )],
        }
    }

    /// Create a pipeline with a single bitshuffle filter that applies LZ4
    /// after the bit transpose (the "BSLZ4" encoding): what
    /// `hdf5plugin.Bitshuffle()` appends. The filter's version and the
    /// element size are filled in when the dataset is created.
    pub fn bshuf_lz4() -> Self {
        Self {
            filters: vec![Filter::registered(
                FILTER_BSHUF,
                FLAG_OPTIONAL, // dynamically registered filter (H5Pset_filter)
                vec![0, BSHUF_COMPRESS_LZ4],
            )],
        }
    }

    /// Create a pipeline with a single bitshuffle filter that applies
    /// Zstandard at `level` after the bit transpose: what
    /// `hdf5plugin.Bitshuffle(cname="zstd", clevel=level)` appends
    /// (src/hdf5plugin/_filters.py:119-146, hdf5plugin v6.0.0). The filter's
    /// version and the element size are filled in when the dataset is
    /// created. `None` for a `level` past 22, which `Bitshuffle` refuses.
    pub fn bshuf_zstd(level: u32) -> Option<Self> {
        (level <= 22).then(|| Self {
            filters: vec![Filter::registered(
                FILTER_BSHUF,
                FLAG_OPTIONAL,
                vec![0, BSHUF_COMPRESS_ZSTD, level],
            )],
        })
    }

    /// Create a pipeline with a single N-bit filter (`H5Z_FILTER_NBIT`, id 5)
    /// — `H5Pset_nbit`.
    ///
    /// The filter takes no value here: its whole parameter tree — the
    /// elements of a chunk and the size, order, precision and offset of every
    /// integer and float in the dataset's type — is filled in when the
    /// dataset is created. Pair this with
    /// [`DatasetBuilder::datatype`](crate::dataset::DatasetBuilder::datatype)
    /// for a reduced-precision type, which is what the filter packs.
    pub fn nbit() -> Self {
        Self {
            filters: vec![Filter::registered(
                FILTER_NBIT,
                FLAG_OPTIONAL, // H5Pset_nbit (H5Pdcpl.c)
                Vec::new(),
            )],
        }
    }

    /// Create a pipeline with a single scale-offset filter
    /// (`H5Z_FILTER_SCALEOFFSET`, id 6) — `H5Pset_scaleoffset`.
    ///
    /// For [`ScaleType::Int`] `scale_factor` is the minimum number of bits
    /// to store each offset (0 lets the filter work it out per chunk); for
    /// [`ScaleType::FloatDScale`] it is the number of decimal digits to keep.
    /// The rest of the parameters — the elements of a chunk, the dataset
    /// type's class, size, sign and order, and its fill value — are filled
    /// in when the dataset is created, which refuses a type other than an
    /// integer or a float. A negative `scale_factor` returns `None`, as
    /// `H5Pset_scaleoffset` refuses it.
    pub fn scaleoffset(scale_type: ScaleType, scale_factor: i32) -> Option<Self> {
        let scale_factor = u32::try_from(scale_factor).ok()?;
        Some(Self {
            filters: vec![Filter::registered(
                FILTER_SCALEOFFSET,
                FLAG_OPTIONAL, // H5Pset_scaleoffset (H5Pdcpl.c)
                vec![scale_type as u32, scale_factor],
            )],
        })
    }

    /// `H5Z_set_local` (H5Z.c:993 at eeba6ab8) for a dataset of `datatype`
    /// chunked as `chunk_dims` with fill `fill`: each filter with a
    /// set_local callback — shuffle, nbit, scaleoffset, szip, and the
    /// bitshuffle, blosc, blosc2 and LZF plugins — gets the parameters it
    /// derives from these after the ones its `H5Pset_*` call took. The
    /// callback runs once for each filter in the pipeline (H5Z.c:785) and
    /// changes the first filter of its id, as `H5Z_modify` does
    /// (H5Z.c:1136). The callbacks see `datatype` as `H5D__init_type`
    /// located it first (H5Dint.c:584).
    pub(crate) fn set_local(
        &mut self,
        datatype: &DatatypeMessage,
        chunk_dims: &[u64],
        fill: &crate::format::messages::fill_value::Fill,
    ) -> FormatResult<()> {
        use crate::format::nbit_scaleoffset::{nbit_set_local, scaleoffset_set_local};
        let datatype = &*datatype.located();
        let npoints = || {
            let n = chunk_dims.iter().product::<u64>();
            u32::try_from(n).map_err(|_| {
                FormatError::InvalidData(format!("a chunk of {n} elements overflows a parameter"))
            })
        };
        for u in 0..self.filters.len() {
            let id = self.filters[u].id;
            let Some(filter) = self.filters.iter_mut().find(|f| f.id == id) else {
                continue;
            };
            filter.cd_values = match id {
                // `H5Z__set_local_shuffle` (H5Zshuffle.c:55-90).
                FILTER_SHUFFLE => vec![datatype.element_size()],
                FILTER_NBIT => nbit_set_local(datatype, npoints()?)?,
                FILTER_SCALEOFFSET => {
                    scaleoffset_set_local(&filter.cd_values, datatype, npoints()?, fill)?
                }
                FILTER_SZIP => {
                    crate::format::szip::set_local(&filter.cd_values, datatype, chunk_dims)
                        .map_err(|e| FormatError::InvalidData(format!("SZIP: {e}")))?
                }
                FILTER_BSHUF => bshuf_set_local(&filter.cd_values, datatype)?,
                FILTER_BLOSC => blosc_set_local(&filter.cd_values, datatype, chunk_dims)?,
                FILTER_BLOSC2 => blosc2_set_local(&filter.cd_values, datatype, chunk_dims)?,
                FILTER_LZF => lzf_set_local(&filter.cd_values, datatype, chunk_dims)?,
                _ => continue,
            };
        }
        Ok(())
    }

    /// Create an empty pipeline (no filters).
    pub fn none() -> Self {
        Self {
            filters: Vec::new(),
        }
    }

    /// Encode at the version `format` calls for (`H5O_pline_ver_bounds`,
    /// H5Opline.c:85): version 1 in a classic file, version 2 otherwise.
    pub fn encode_for(&self, format: crate::format::ObjectFormat) -> Vec<u8> {
        match format.filter_pipeline_version() {
            1 => self.encode_v1(),
            _ => self.encode(),
        }
    }

    /// Encode as a version-1 filter pipeline message, the one libhdf5 writes
    /// at `H5F_LIBVER_EARLIEST`.
    ///
    /// Version 1 differs from version 2 in three ways, all of them alignment
    /// (`H5O__pline_encode`, H5Opline.c:280-350): six reserved bytes follow
    /// the filter count, every filter carries a name length whether or not it
    /// is one of libhdf5's own, and both the name and the client-data array
    /// are padded — the name to a multiple of 8 bytes, the array to an even
    /// number of values.
    ///
    /// The name written is the filter's own [`Filter::name`], else the one it
    /// registers under. A filter with neither gets a zero name length, which
    /// is what libhdf5 writes when `H5Z_find` does not resolve the id either.
    pub fn encode_v1(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(64);

        buf.push(1);
        buf.push(self.filters.len() as u8);
        buf.extend_from_slice(&[0u8; 6]);

        for f in &self.filters {
            buf.extend_from_slice(&f.id.to_le_bytes());

            // The stored length counts the NUL terminator and is rounded up
            // to the 8-byte multiple the name is padded to (`H5O_ALIGN_OLD`,
            // H5Opkg.h:57).
            let name = f.stored_name();
            let name_len = name.map_or(0, |n| n.len() + 1);
            let padded_len = name_len.div_ceil(8) * 8;
            buf.extend_from_slice(&(padded_len as u16).to_le_bytes());

            buf.extend_from_slice(&f.flags.to_le_bytes());
            buf.extend_from_slice(&(f.cd_values.len() as u16).to_le_bytes());

            if let Some(name) = name {
                buf.extend_from_slice(name.as_bytes());
                buf.resize(buf.len() + (padded_len - name.len()), 0);
            }

            for &cd in &f.cd_values {
                buf.extend_from_slice(&cd.to_le_bytes());
            }
            if !f.cd_values.len().is_multiple_of(2) {
                buf.extend_from_slice(&0u32.to_le_bytes());
            }
        }

        buf
    }

    /// Encode as a version-2 filter pipeline message.
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(64);

        // Version
        buf.push(2);
        // Number of filters
        buf.push(self.filters.len() as u8);

        for f in &self.filters {
            // Filter ID
            buf.extend_from_slice(&f.id.to_le_bytes());

            // Only a filter at or above `H5Z_FILTER_RESERVED` has a name
            // length and name (H5Opline.c:300 at eeba6ab8), unpadded.
            let name = f.stored_name().filter(|_| f.id >= 256);
            if f.id >= 256 {
                let name_len = name.map_or(0, |n| n.len() + 1);
                buf.extend_from_slice(&(name_len as u16).to_le_bytes());
            }

            // Flags
            buf.extend_from_slice(&f.flags.to_le_bytes());

            // Number of client data values
            buf.extend_from_slice(&(f.cd_values.len() as u16).to_le_bytes());

            if let Some(name) = name {
                buf.extend_from_slice(name.as_bytes());
                buf.push(0);
            }

            // Client data values
            for &cd in &f.cd_values {
                buf.extend_from_slice(&cd.to_le_bytes());
            }
        }

        buf
    }

    /// Decode a filter pipeline message (version 1 or version 2).
    ///
    /// Version 1 is what libhdf5 / h5py writes with the default `libver`
    /// bounds; version 2 is written for `libver` >= V18.
    pub fn decode(buf: &[u8]) -> FormatResult<(Self, usize)> {
        if buf.len() < 2 {
            return Err(FormatError::BufferTooShort {
                needed: 2,
                available: buf.len(),
            });
        }

        let version = buf[0];
        if version != 1 && version != 2 {
            return Err(FormatError::InvalidVersion(version));
        }

        let nfilters = buf[1] as usize;
        // libhdf5 caps a pipeline at H5Z_MAX_NFILTERS (32).
        if nfilters > 32 {
            return Err(FormatError::InvalidData(format!(
                "filter pipeline declares {nfilters} filters (max 32)"
            )));
        }
        let mut pos = 2;

        // Version 1 carries 6 reserved bytes after the filter count.
        if version == 1 {
            if buf.len() < pos + 6 {
                return Err(FormatError::BufferTooShort {
                    needed: pos + 6,
                    available: buf.len(),
                });
            }
            pos += 6;
        }

        let mut filters = Vec::with_capacity(nfilters);

        for _ in 0..nfilters {
            // filter_id
            if buf.len() < pos + 2 {
                return Err(FormatError::BufferTooShort {
                    needed: pos + 2,
                    available: buf.len(),
                });
            }
            let id = u16::from_le_bytes([buf[pos], buf[pos + 1]]);
            pos += 2;

            // The name length field is always present in version 1; in
            // version 2 it is present only for user-defined filters
            // (id >= 256, i.e. >= H5Z_FILTER_RESERVED).
            let name_len = if version == 1 || id >= 256 {
                if buf.len() < pos + 2 {
                    return Err(FormatError::BufferTooShort {
                        needed: pos + 2,
                        available: buf.len(),
                    });
                }
                let n = u16::from_le_bytes([buf[pos], buf[pos + 1]]) as usize;
                pos += 2;
                // libhdf5 (H5Opline.c) requires a version-1 filter name
                // length to be a multiple of 8.
                if version == 1 && !n.is_multiple_of(8) {
                    return Err(FormatError::InvalidData(format!(
                        "version-1 filter name length {n} is not a multiple of 8"
                    )));
                }
                n
            } else {
                0
            };

            // flags + num_cd_values
            if buf.len() < pos + 4 {
                return Err(FormatError::BufferTooShort {
                    needed: pos + 4,
                    available: buf.len(),
                });
            }
            let flags = u16::from_le_bytes([buf[pos], buf[pos + 1]]);
            pos += 2;
            let num_cd = u16::from_le_bytes([buf[pos], buf[pos + 1]]) as usize;
            pos += 2;

            // Filter name. Version 1 always pads the name to a multiple
            // of 8 bytes; version 2 stores it unpadded. The name runs to the
            // first NUL in the rest of the message, wherever the length ends.
            let mut name = None;
            if name_len > 0 {
                let rest = buf.get(pos..).unwrap_or_default();
                let Some(end) = rest.iter().position(|&b| b == 0) else {
                    return Err(FormatError::InvalidData(
                        "filter name not null terminated".into(),
                    ));
                };
                name = Some(String::from_utf8_lossy(&rest[..end]).into_owned());
                let stored_len = if version == 1 {
                    (name_len + 7) & !7
                } else {
                    name_len
                };
                if buf.len() < pos + stored_len {
                    return Err(FormatError::BufferTooShort {
                        needed: pos + stored_len,
                        available: buf.len(),
                    });
                }
                pos += stored_len;
            }

            // cd_values
            if buf.len() < pos + num_cd * 4 {
                return Err(FormatError::BufferTooShort {
                    needed: pos + num_cd * 4,
                    available: buf.len(),
                });
            }
            let mut cd_values = Vec::with_capacity(num_cd);
            for _ in 0..num_cd {
                let v = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
                pos += 4;
                cd_values.push(v);
            }

            // Version 1 pads the client-data array to an even count.
            if version == 1 && num_cd % 2 == 1 {
                if buf.len() < pos + 4 {
                    return Err(FormatError::BufferTooShort {
                        needed: pos + 4,
                        available: buf.len(),
                    });
                }
                pos += 4;
            }

            filters.push(Filter {
                id,
                flags,
                cd_values,
                name: name.or_else(|| registered_name(id).map(String::from)),
            });
        }

        Ok((Self { filters }, pos))
    }
}

/// What a plugin's set_local reads of the pipeline: its `H5Pget_filter_by_id2`
/// copies at most `room` values into a C array, and more than that hands
/// `H5Pmodify_filter` values past the array's end.
fn plugin_options(name: &str, user: &[u32], room: usize) -> FormatResult<Vec<u32>> {
    if user.len() > room {
        return Err(plugin_overflow(name, user.len(), room));
    }
    Ok(user.to_vec())
}

fn plugin_overflow(name: &str, n: usize, room: usize) -> FormatError {
    FormatError::InvalidData(format!(
        "{name}: {n} parameters, its set_local holds {room}"
    ))
}

/// The plugins' `H5Tget_size(type)`, refused when zero.
fn plugin_type_size(name: &str, datatype: &DatatypeMessage) -> FormatResult<u32> {
    match datatype.element_size() {
        0 => Err(FormatError::InvalidData(format!(
            "{name}: invalid element size"
        ))),
        size => Ok(size),
    }
}

/// `H5Tget_size` of an array's base type, of any other type itself
/// (blosc_filter.c:110-119, blosc2_filter.c:136-145).
fn plugin_base_size(datatype: &DatatypeMessage) -> u32 {
    match datatype {
        DatatypeMessage::Array { base, .. } => base.element_size(),
        other => other.element_size(),
    }
}

/// The bytes of a chunk, in the `unsigned int` the plugins compute it in,
/// which keeps the low 32 bits.
fn plugin_chunk_bytes(type_size: u32, chunk_dims: &[u64]) -> u32 {
    let wide = chunk_dims
        .iter()
        .fold(u64::from(type_size), |b, &d| b.wrapping_mul(d));
    wide as u32
}

/// `bshuf_h5_set_local` (bshuf_h5filter.c:29-95, hdf5plugin v6.0.0): the
/// version and the element size, then the block size and compression the
/// caller gave. A compression other than none, LZ4 or Zstandard is
/// reported there but not refused.
fn bshuf_set_local(user: &[u32], datatype: &DatatypeMessage) -> FormatResult<Vec<u32>> {
    // BSHUF_VERSION_MAJOR, BSHUF_VERSION_MINOR (bitshuffle_core.h:50-51).
    const VERSION: [u32; 2] = [0, 4];
    let user = plugin_options("bitshuffle", user, 8)?;
    let elem_size = plugin_type_size("bitshuffle", datatype)?;
    if let Some(&block_size) = user.first() {
        if block_size % 8 != 0 {
            return Err(FormatError::InvalidData(format!(
                "bitshuffle: invalid block size {block_size}"
            )));
        }
    }
    Ok(VERSION.into_iter().chain([elem_size]).chain(user).collect())
}

/// `blosc_set_local` (blosc_filter.c:76-142, hdf5plugin v6.0.0): the filter
/// and blosc format versions, the type size blosc shuffles by, and the
/// bytes of a chunk, before the caller's compression options.
fn blosc_set_local(
    user: &[u32],
    datatype: &DatatypeMessage,
    chunk_dims: &[u64],
) -> FormatResult<Vec<u32>> {
    // FILTER_BLOSC_VERSION (blosc_filter.h:12), BLOSC_VERSION_FORMAT
    // (c-blosc blosc.h:29), BLOSC_MAX_TYPESIZE (blosc.h:43).
    const VERSION: [u32; 2] = [2, 2];
    const MAX_TYPESIZE: u32 = 255;
    let mut values = plugin_options("blosc", user, 8)?;
    values.resize(values.len().max(4), 0);
    let type_size = plugin_type_size("blosc", datatype)?;
    let base_size = match plugin_base_size(datatype) {
        size if size > MAX_TYPESIZE => 1,
        size => size,
    };
    values[..4].copy_from_slice(&[
        VERSION[0],
        VERSION[1],
        base_size,
        plugin_chunk_bytes(type_size, chunk_dims),
    ]);
    Ok(values)
}

/// `blosc2_set_local` (blosc2_filter.c:100-183, hdf5plugin v6.0.0): as
/// blosc, but keeping the caller's slot 1 and a base type size over 255; a
/// chunk of 2 to `BLOSC2_MAX_DIM` dimensions also gets the default
/// compression options it lacks and its shape.
fn blosc2_set_local(
    user: &[u32],
    datatype: &DatatypeMessage,
    chunk_dims: &[u64],
) -> FormatResult<Vec<u32>> {
    // FILTER_BLOSC2_VERSION (blosc2_filter.h:11), BLOSC2_MAX_DIM (blosc2.h:93),
    // DEFAULT_CLEVEL, DEFAULT_SHUFFLE, DEFAULT_COMPCODE (blosc2_filter.c:50-54).
    const VERSION: u32 = 1;
    const MAX_DIM: usize = 8;
    const DEFAULTS: [u32; 3] = [5, 1, 0];
    let room = 8 + MAX_DIM;
    let mut values = user[..user.len().min(room)].to_vec();
    values.resize(room, 0);
    let mut nelements = user.len().max(4);
    let type_size = plugin_type_size("blosc2", datatype)?;
    values[0] = VERSION;
    values[2] = plugin_base_size(datatype);
    values[3] = plugin_chunk_bytes(type_size, chunk_dims);
    let ndim = chunk_dims.len();
    if 1 < ndim && ndim <= MAX_DIM {
        for (slot, default) in (4..7).zip(DEFAULTS) {
            if nelements <= slot {
                values[slot] = default;
            }
        }
        values[7] = ndim as u32;
        for (slot, &d) in values[8..].iter_mut().zip(chunk_dims) {
            *slot = d as u32; // (unsigned int)chunkshape[i]
        }
        nelements = 8 + ndim;
    }
    if nelements > room {
        return Err(plugin_overflow("blosc2", nelements, room));
    }
    values.truncate(nelements);
    Ok(values)
}

/// `lzf_set_local` (lzf_filter.c:122-170, h5py 3.15.1; hdf5plugin v6.0.0
/// vendors the same callback): the filter and LZF versions where the
/// caller left them zero, and the bytes of a chunk.
fn lzf_set_local(
    user: &[u32],
    datatype: &DatatypeMessage,
    chunk_dims: &[u64],
) -> FormatResult<Vec<u32>> {
    // H5PY_FILTER_LZF_VERSION (lzf_filter.h:22), LZF_VERSION (lzf.h:49).
    const VERSION: [u32; 2] = [4, 0x0105];
    let mut values = plugin_options("LZF", user, 8)?;
    values.resize(values.len().max(3), 0);
    for (slot, version) in values.iter_mut().zip(VERSION) {
        if *slot == 0 {
            *slot = version;
        }
    }
    values[2] = plugin_chunk_bytes(plugin_type_size("LZF", datatype)?, chunk_dims);
    Ok(values)
}

/// Apply filter pipeline to compress raw chunk data.
///
/// Returns the compressed data. If no filters are configured, returns the
/// input unchanged.
pub fn apply_filters(pipeline: &FilterPipeline, data: &[u8]) -> FormatResult<Vec<u8>> {
    let mut buf: Option<Vec<u8>> = None;
    for filter in &pipeline.filters {
        buf = Some(apply_single_filter(
            filter,
            buf.as_deref().unwrap_or(data),
            Pass::Forward,
        )?);
    }
    // Only an empty pipeline leaves `buf` unset, and only then is a copy of
    // the input the answer; every stage already produces a fresh buffer.
    match buf {
        Some(out) => Ok(out),
        None => Ok(copied(data)?),
    }
}

/// [`apply_filters`] as `H5Z_pipeline` runs it: an optional filter that
/// fails is skipped, and its bit set in the returned filter mask.
pub fn apply_filters_masked(
    pipeline: &FilterPipeline,
    data: &[u8],
) -> FormatResult<(Vec<u8>, u32)> {
    let mut buf: Option<Vec<u8>> = None;
    let mut mask = 0u32;
    for (i, filter) in pipeline.filters.iter().enumerate() {
        match apply_single_filter(filter, buf.as_deref().unwrap_or(data), Pass::Forward) {
            Ok(out) => buf = Some(out),
            Err(_) if filter.flags & FLAG_OPTIONAL != 0 && i < 32 => mask |= 1 << i,
            Err(e) => return Err(e),
        }
    }
    let out = match buf {
        Some(out) => out,
        None => copied(data)?,
    };
    Ok((out, mask))
}

/// Apply the filter pipeline straight into `out`, returning the length
/// written — [`apply_filters`] with the last stage writing where the caller
/// wants the chunk. Output that does not fit `out` is
/// [`FormatError::BufferTooShort`], as `blosc_compress_ctx` refuses a short
/// `destsize`; an optional blosc's frame past `data.len()` fails as in
/// [`apply_filters`].
pub fn apply_filters_into(
    pipeline: &FilterPipeline,
    data: &[u8],
    out: &mut [u8],
) -> FormatResult<usize> {
    let Some((last, rest)) = pipeline.filters.split_last() else {
        return copy_output_into(data, out);
    };
    let mut buf: Option<Vec<u8>> = None;
    for filter in rest {
        buf = Some(apply_single_filter(
            filter,
            buf.as_deref().unwrap_or(data),
            Pass::Forward,
        )?);
    }
    let data = buf.as_deref().unwrap_or(data);
    #[cfg(feature = "blosc")]
    if last.id == FILTER_BLOSC {
        return blosc_filter_compress_into(data, last, out);
    }
    copy_output_into(&apply_single_filter(last, data, Pass::Forward)?, out)
}

/// Output of a compressor whose C filter offers it only the chunk's own size,
/// as H5Zszip.c does: a chunk that does not shrink fails.
fn within_chunk(name: &str, out: Vec<u8>, nbytes: usize) -> FormatResult<Vec<u8>> {
    if out.len() > nbytes {
        return Err(FormatError::InvalidData(format!(
            "{name}: {} bytes do not fit the chunk's {nbytes}",
            out.len()
        )));
    }
    Ok(out)
}

/// Copy a stage's whole output into `out`, which must hold it.
fn copy_output_into(output: &[u8], out: &mut [u8]) -> FormatResult<usize> {
    let available = out.len();
    out.get_mut(..output.len())
        .ok_or(FormatError::BufferTooShort {
            needed: output.len(),
            available,
        })?
        .copy_from_slice(output);
    Ok(output.len())
}

/// Reverse the filter pipeline, skipping any filter whose bit is set in
/// `filter_mask`.
///
/// Filters run in reverse pipeline order. A set bit *i* means filter *i*
/// (counted in forward pipeline order) was **not** applied to this chunk on
/// write — e.g. an HDF5 direct chunk write (`H5Dwrite_chunk`) that handed in
/// already-filtered bytes, or an incompressible chunk libhdf5 chose to store
/// raw — so its reverse must be skipped here too. The mask addresses only the
/// first 32 filters (the HDF5 limit); a position beyond that cannot be marked
/// skipped and is always applied.
///
/// Nothing bounds what the stages decode to but the streams themselves; a
/// caller that knows the image's size passes it to
/// [`reverse_filters_masked_bounded`] or [`reverse_filters_masked_into`].
pub fn reverse_filters_masked(
    pipeline: &FilterPipeline,
    data: &[u8],
    filter_mask: u32,
) -> FormatResult<Vec<u8>> {
    reverse_filters_masked_bounded(pipeline, data, filter_mask, usize::MAX)
}

/// [`reverse_filters_masked`] for an image of at most `image_limit` bytes.
///
/// Every stage decodes under a bound: the image's for the last, and for the
/// one above it the most the forward stage below could have written from
/// that, and so on up. A stream that decodes past its
/// stage's bound fails before more than about the bound is allocated.
pub fn reverse_filters_masked_bounded(
    pipeline: &FilterPipeline,
    data: &[u8],
    filter_mask: u32,
    image_limit: usize,
) -> FormatResult<Vec<u8>> {
    let mut buf: Option<Vec<u8>> = None;
    for (i, filter) in pipeline.filters.iter().enumerate().rev() {
        if is_masked(filter_mask, i) {
            continue;
        }
        buf = Some(reverse_single_filter(
            filter,
            buf.as_deref().unwrap_or(data),
            stage_limit(pipeline, filter_mask, i, image_limit),
        )?);
    }
    match buf {
        Some(image) => Ok(image),
        // Every filter was masked off (or the pipeline is empty): the stored
        // bytes are already the chunk's data.
        None if data.len() > image_limit => Err(past_limit("stored chunk", image_limit)),
        None => Ok(copied(data)?),
    }
}

/// Reverse filter pipeline to decompress raw chunk data (the full pipeline,
/// no per-chunk mask). Equivalent to [`reverse_filters_masked`] with mask 0.
pub fn reverse_filters(pipeline: &FilterPipeline, data: &[u8]) -> FormatResult<Vec<u8>> {
    reverse_filters_masked(pipeline, data, 0)
}

/// Reverse the filter pipeline straight into `out`, which is the chunk's
/// image: a stored chunk that decodes to any other length than `out.len()`
/// is an error, and `Ok` carries `out.len()`.
///
/// A chunk's decoded image is frequently one contiguous stretch of the read's
/// output — for a whole chunk of a full read it always is — and then the image
/// *is* those output bytes: the last reverse stage writes them where they
/// belong and no staging buffer is allocated, filled and copied out. Stages
/// before the last still materialize their own buffer; only the last one has a
/// destination the caller can name.
///
/// The stages decode under the bounds of [`reverse_filters_masked_bounded`]
/// with `out.len()` as the image's, so a stage that decodes past it fails
/// there, and a chunk that decodes short fails once its last stage ends.
/// With every filter masked off the stored bytes are the image, and must be
/// its length. libhdf5 instead drops a long chunk's surplus and keeps what a
/// short one decoded. After an error `out` holds whatever the stages wrote.
pub fn reverse_filters_masked_into(
    pipeline: &FilterPipeline,
    data: &[u8],
    filter_mask: u32,
    out: &mut [u8],
) -> FormatResult<usize> {
    reverse_filters_masked_into_room(pipeline, data, filter_mask, out)
}

/// [`reverse_filters_masked_into`] into room a fresh buffer offers, every
/// byte of which an `Ok` has stored to.
pub(crate) fn reverse_filters_masked_into_room<B: Byte>(
    pipeline: &FilterPipeline,
    data: &[u8],
    filter_mask: u32,
    out: &mut [B],
) -> FormatResult<usize> {
    // The last stage to run is the lowest-numbered filter still in play; it is
    // the one whose output is the image, so it is the one that writes to `out`.
    let produced = match (0..pipeline.filters.len()).find(|i| !is_masked(filter_mask, *i)) {
        // Every filter masked off (or an empty pipeline): the stored bytes are
        // already the chunk's image.
        None => copy_image_into(data, out),
        Some(last) => {
            let mut buf: Option<Vec<u8>> = None;
            for (i, filter) in pipeline.filters.iter().enumerate().rev() {
                if is_masked(filter_mask, i) || i == last {
                    continue;
                }
                buf = Some(reverse_single_filter(
                    filter,
                    buf.as_deref().unwrap_or(data),
                    stage_limit(pipeline, filter_mask, i, out.len()),
                )?);
            }
            reverse_single_filter_into(
                &pipeline.filters[last],
                buf.as_deref().unwrap_or(data),
                out,
            )?
        }
    };
    if produced != out.len() {
        return Err(FormatError::InvalidData(format!(
            "chunk decodes to {produced} bytes, its image is {}",
            out.len()
        )));
    }
    Ok(produced)
}

/// Whether bit `i` of a chunk's filter mask skips filter `i`.
fn is_masked(filter_mask: u32, i: usize) -> bool {
    i < 32 && filter_mask & (1u32 << i) != 0
}

/// The most bytes the reverse of filter `i` may produce when the image is
/// at most `image_limit`: what the unmasked filters below it write from the
/// image, each bound taken from the one before.
fn stage_limit(pipeline: &FilterPipeline, filter_mask: u32, i: usize, image_limit: usize) -> usize {
    (0..i)
        .filter(|j| !is_masked(filter_mask, *j))
        .fold(image_limit, |n, j| encoded_bound(&pipeline.filters[j], n))
}

/// The most bytes `filter` writes forward from an `n`-byte input.
///
/// A compressor's bound covers every encoder the filter's format names:
/// LZ4 framing with 1-byte blocks stores each byte behind a 4-byte length,
/// five bytes per byte, and the largest fixed overhead is bzip2's 600.
fn encoded_bound(filter: &Filter, n: usize) -> usize {
    match filter.id {
        FILTER_SHUFFLE | FILTER_BITGROOM | FILTER_BITROUND => n,
        FILTER_FLETCHER32 => n.saturating_add(4),
        // libhdf5 reports the packed bytes plus one.
        FILTER_NBIT => n.saturating_add(1),
        // The 21-byte parameter header, then the packed bytes plus one.
        FILTER_SCALEOFFSET => n.saturating_add(22),
        _ => n.saturating_mul(5).saturating_add(1024),
    }
}

/// The error of a stage whose output would pass its bound.
fn past_limit(what: &str, limit: usize) -> FormatError {
    FormatError::InvalidData(format!(
        "{what}: decodes past the {limit} bytes it may produce"
    ))
}

/// Reverse one filter, refusing output past `limit`.
fn reverse_single_filter(filter: &Filter, data: &[u8], limit: usize) -> FormatResult<Vec<u8>> {
    let out = apply_single_filter(filter, data, Pass::Reverse { limit })?;
    if out.is_empty() {
        return Err(FormatError::InvalidData(format!(
            "filter {} decodes to no bytes",
            filter.id
        )));
    }
    if out.len() > limit {
        return Err(past_limit(&format!("filter {}", filter.id), limit));
    }
    Ok(out)
}

/// Copy an already-decoded image into a caller's destination, returning the
/// image's own length so a short image is visible to the caller as one.
fn copy_image_into<B: Byte>(image: &[u8], out: &mut [B]) -> usize {
    let n = image.len().min(out.len());
    B::copy_in(&mut out[..n], &image[..n]);
    image.len()
}

/// Reverse one filter into `out`, returning the length of the image it
/// produced, which `out` holds.
///
/// Only inflate, zstd, blosc and blosc2 have decoders that can be pointed at
/// a caller's buffer; every other filter builds its image and copies it,
/// which is what the caller would have done with it anyway.
fn reverse_single_filter_into<B: Byte>(
    filter: &Filter,
    data: &[u8],
    out: &mut [B],
) -> FormatResult<usize> {
    #[cfg(feature = "deflate")]
    if filter.id == FILTER_DEFLATE {
        return inflate_zlib_into(&mut zlib_rs::Inflate::new(true, 15), data, out);
    }
    #[cfg(feature = "blosc")]
    if filter.id == FILTER_BLOSC {
        return blosc_decompress_into(data, &filter.cd_values, out, BloscThreads::Pool);
    }
    #[cfg(feature = "blosc")]
    if filter.id == FILTER_BLOSC2 {
        return blosc2::decompress_into(data, &filter.cd_values, out);
    }
    #[cfg(feature = "zstd")]
    if filter.id == FILTER_ZSTD {
        return zstd_decompress_into(&mut rust_zstd::Decompressor::new(), data, B::init(out));
    }
    Ok(copy_image_into(
        &reverse_single_filter(filter, data, out.len())?,
        out,
    ))
}

/// Apply the shuffle filter (byte transposition).
///
/// For elements of size `bytesoftype`, the shuffle gathers all first bytes,
/// then all second bytes, etc. This improves subsequent compression ratios
/// because bytes at the same position within elements tend to be correlated.
fn shuffle(data: &[u8], bytesoftype: usize) -> FormatResult<Vec<u8>> {
    if bytesoftype <= 1 || data.len() <= bytesoftype {
        return Ok(copied(data)?);
    }
    let numofelements = data.len() / bytesoftype;
    let total = numofelements * bytesoftype;
    let mut dest = Vec::new();
    // SAFETY: the transpose writes the first `total` bytes, the copy the rest.
    unsafe {
        append_defined(&mut dest, data.len(), |w| {
            trans_byte_elem(data, w, numofelements, bytesoftype);
            // Copy any leftover bytes unchanged
            Byte::copy_in(&mut w[total..], &data[total..]);
            Ok::<_, FormatError>(data.len())
        })
    }?;
    Ok(dest)
}

/// Reverse the shuffle filter (byte de-transposition).
fn unshuffle(data: &[u8], bytesoftype: usize) -> FormatResult<Vec<u8>> {
    if bytesoftype <= 1 || data.len() <= bytesoftype {
        return Ok(copied(data)?);
    }
    let numofelements = data.len() / bytesoftype;
    let total = numofelements * bytesoftype;
    let mut dest = Vec::new();
    // SAFETY: the transpose writes the first `total` bytes, the copy the rest.
    unsafe {
        append_defined(&mut dest, data.len(), |w| {
            untrans_byte_elem(data, w, numofelements, bytesoftype);
            Byte::copy_in(&mut w[total..], &data[total..]);
            Ok::<_, FormatError>(data.len())
        })
    }?;
    Ok(dest)
}

/// Run a streaming decoder into a buffer that grows by doubling from `start`
/// up to one byte past `limit`: that byte filled means the stream decodes
/// past its limit, which fails before anything larger is allocated.
///
/// `step` decodes into the window it is handed, returning the bytes it wrote
/// and whether the stream ended; it fails a stream that stops short.
#[cfg(any(feature = "deflate", feature = "zstd", feature = "bzip2"))]
fn decode_growing(
    what: &str,
    start: usize,
    limit: usize,
    mut step: impl FnMut(&mut [std::mem::MaybeUninit<u8>]) -> FormatResult<(usize, bool)>,
) -> FormatResult<Vec<u8>> {
    let room = limit.saturating_add(1);
    let mut size = start.clamp(1, room);
    let mut out = Vec::new();
    loop {
        if out.len() == size {
            if size == room {
                return Err(past_limit(what, limit));
            }
            size = size.saturating_mul(2).min(room);
        }
        let mut ended = false;
        let window = size - out.len();
        // SAFETY: each step returns the bytes its decoder stored at the front
        // of the window, as zlib-rs, rust-zstd and bzip2 count them.
        unsafe {
            append_defined(&mut out, window, |window| {
                let (made, end) = step(window)?;
                ended = end;
                Ok::<_, FormatError>(made)
            })
        }?;
        if ended {
            break;
        }
    }
    if out.len() > limit {
        return Err(past_limit(what, limit));
    }
    Ok(out)
}

/// Inflate one zlib stream of at most `limit` bytes, growing a single output
/// buffer.
///
/// The engine is zlib-rs rather than the miniz_oxide behind `flate2`: on the
/// same level-6 streams it inflates 1.2x faster on incompressible chunks and
/// 1.7x faster on text-like ones. Compression stays on miniz_oxide
/// ([`apply_single_filter`]) because zlib-rs's deflate below level 9 gives up
/// a large part of the ratio on periodic data.
///
/// `Read::read_to_end` was the obvious spelling but the wrong one for chunk
/// data: it grows the buffer up from nothing and re-enters the decoder once
/// per growth step, which on a 2 MiB chunk that compresses well costs about
/// as much as the inflate itself.
///
/// HDF5 keeps the uncompressed chunk size nowhere the filter can see, so the
/// buffer starts at the next power of two above the compressed length and
/// doubles. Chunk sizes are themselves powers of two often enough that this
/// usually lands on the exact size in two or three steps; doubling from the
/// compressed length instead overshoots by up to 2x and cost more than
/// `read_to_end` did.
#[cfg(feature = "deflate")]
fn inflate_zlib(data: &[u8], limit: usize) -> FormatResult<Vec<u8>> {
    use zlib_rs::{Inflate, InflateFlush, Status};

    let err = |what: &str| FormatError::InvalidData(format!("deflate decompress error: {what}"));
    // 15 is the largest LZ77 window; a stream that declares a smaller one in
    // its zlib header still inflates against it.
    let mut inflate = Inflate::new(true, 15);
    let start = data.len().max(4096).next_power_of_two();
    decode_growing("deflate", start, limit, |window| {
        let consumed = inflate.total_in() as usize;
        let before = inflate.total_out();
        let status = inflate
            .decompress_uninit(&data[consumed..], window, InflateFlush::NoFlush)
            .map_err(|e| err(e.as_str()))?;
        let made = (inflate.total_out() - before) as usize;
        let ended = status == Status::StreamEnd;
        // Neither side moved with output still to spare: the stored bytes end
        // before the stream does.
        if !ended && made == 0 && inflate.total_in() as usize == consumed {
            return Err(err("truncated stream"));
        }
        Ok((made, ended))
    })
}

/// Inflate one zlib stream straight into `out`, returning its decompressed
/// length; a stream longer than `out` fails.
///
/// The destination is fixed, so nothing is allocated, grown or copied: the
/// [`inflate_zlib`] growth loop exists only because that spelling has no
/// destination to write to. Once `out` is full the stream gets one byte more
/// to write into, enough for its trailer to end it and too little for
/// anything past `out` to pass unseen.
///
/// `out` past the returned length is left unspecified: the decoder copies
/// output in blocks and the block that finishes the stream may reach past the
/// stream's last byte, into slack the caller offered.
///
/// `inflate` is reset first, so one decoder serves stream after stream.
#[cfg(feature = "deflate")]
fn inflate_zlib_into<B: Byte>(
    inflate: &mut zlib_rs::Inflate,
    data: &[u8],
    out: &mut [B],
) -> FormatResult<usize> {
    use zlib_rs::{InflateFlush, Status};

    let err = |what: &str| FormatError::InvalidData(format!("deflate decompress error: {what}"));
    // SAFETY: zlib-rs stores only decoded bytes, as its own `decompress`
    // relies on in passing an initialized slice the same way.
    let out = unsafe { B::as_uninit(out) };
    inflate.reset(true);
    let mut probe = [std::mem::MaybeUninit::uninit(); 1];
    let mut filled = 0usize;
    loop {
        let consumed = inflate.total_in() as usize;
        let before = inflate.total_out();
        let window = if filled < out.len() {
            &mut out[filled..]
        } else {
            &mut probe[..]
        };
        let status = inflate
            .decompress_uninit(&data[consumed..], window, InflateFlush::NoFlush)
            .map_err(|e| err(e.as_str()))?;
        let made = (inflate.total_out() - before) as usize;
        filled += made;
        if filled > out.len() {
            return Err(past_limit("deflate", out.len()));
        }
        if status == Status::StreamEnd {
            return Ok(filled);
        }
        // Neither side moved with output still to spare: the stored bytes end
        // before the stream does.
        if inflate.total_in() as usize == consumed && made == 0 {
            return Err(err("truncated stream"));
        }
    }
}

/// Decode the zstd frames of `data`, at most `limit` bytes of them.
///
/// `rust_zstd::decompress` sizes its output by the Frame_Content_Size a frame
/// claims, or by what its blocks expand to; the streaming decoder writes into
/// a buffer of ours instead, and takes no more memory than the content it has
/// decoded, up to the frame's window.
#[cfg(feature = "zstd")]
fn zstd_decompress(data: &[u8], limit: usize) -> FormatResult<Vec<u8>> {
    let err = |e: String| FormatError::InvalidData(format!("zstd decompress: {e}"));
    let mut zstd = rust_zstd::Decompressor::new();
    let mut ip = 0;
    let start = data.len().max(4096).next_power_of_two();
    decode_growing("zstd", start, limit, |window| {
        let window = Byte::init(window);
        let mut op = 0;
        let hint = zstd
            .decompress_stream(data, &mut ip, window, &mut op)
            .map_err(err)?;
        // 0 with input left: another frame follows. Not 0 with the window
        // full: the frame has more content than the window took.
        if hint == 0 && ip < data.len() || hint != 0 && op == window.len() {
            return Ok((op, false));
        }
        // The input has run out: between frames, or short of a frame's end.
        zstd.finish().map_err(err)?;
        Ok((op, true))
    })
}

/// Decode the zstd frames of `src` straight into `dst`, returning their
/// length: a frame whose content size is more than `dst` has left fails at
/// its header, and one that declares none where it runs past `dst`. Bytes
/// of `dst` past the content may be written.
#[cfg(feature = "zstd")]
fn zstd_decompress_into(
    zstd: &mut rust_zstd::Decompressor,
    src: &[u8],
    dst: &mut [u8],
) -> FormatResult<usize> {
    // A frame that declares no content size, which H5Z zstd cannot size, is
    // refused when its window is larger than `dst`.
    let room = dst.len().max(1).next_power_of_two().trailing_zeros();
    zstd.set_window_log_max(room.clamp(10, if usize::BITS == 32 { 30 } else { 31 }));
    zstd.decompress_to_slice(src, dst)
        .map_err(|e| FormatError::InvalidData(format!("zstd decompress: {e}")))
}

/// Decode one bzip2 stream of at most `limit` bytes, as `H5Z_filter_bzip2`
/// decodes one and ignores what follows it.
#[cfg(feature = "bzip2")]
fn bzip2_decompress(data: &[u8], limit: usize) -> FormatResult<Vec<u8>> {
    let err =
        |e: &dyn std::fmt::Display| FormatError::InvalidData(format!("bzip2 decompress: {e}"));
    let mut bz = bzip2::Decompress::new(false);
    let start = data.len().saturating_mul(3).max(4096);
    decode_growing("bzip2", start, limit, |window| {
        let consumed = bz.total_in() as usize;
        let before = bz.total_out();
        let status = bz
            .decompress_uninit(&data[consumed..], window)
            .map_err(|e| err(&e))?;
        let made = (bz.total_out() - before) as usize;
        let ended = status == bzip2::Status::StreamEnd;
        if !ended && made == 0 && bz.total_in() as usize == consumed {
            return Err(err(&"truncated stream"));
        }
        Ok((made, ended))
    })
}

/// Where a streaming encoder's output grows, with an error for room the
/// allocator refuses.
#[cfg(any(feature = "deflate", feature = "bzip2"))]
struct Growing(Vec<u8>);

#[cfg(any(feature = "deflate", feature = "bzip2"))]
impl std::io::Write for Growing {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        append(&mut self.0, buf)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(feature = "zstd")]
fn zstd_compressor(level: i32) -> rust_zstd::Compressor {
    rust_zstd::Compressor::new(rust_zstd::CompressOptions {
        level,
        ..Default::default()
    })
}

/// Append one zstd frame holding `src` to `out`, whose room for the worst
/// case (`ZSTD_compressBound`) is claimed here: the encoder's own growth
/// aborts the process where the allocator refuses it.
#[cfg(feature = "zstd")]
fn zstd_compress(
    zstd: &mut rust_zstd::Compressor,
    src: &[u8],
    out: &mut Vec<u8>,
) -> FormatResult<()> {
    crate::format::alloc::reserve(out, src.len() + src.len() / 256 + 64)?;
    zstd.compress(src, out);
    Ok(())
}

/// Which way a filter runs: forward on write, or in reverse on read under
/// the most bytes the reverse may produce.
#[derive(Clone, Copy)]
enum Pass {
    Forward,
    Reverse { limit: usize },
}

fn apply_single_filter(filter: &Filter, data: &[u8], pass: Pass) -> FormatResult<Vec<u8>> {
    match filter.id {
        #[cfg(feature = "deflate")]
        FILTER_DEFLATE => match pass {
            Pass::Forward => {
                use flate2::write::ZlibEncoder;
                use flate2::Compression;
                use std::io::Write;

                let level = filter.cd_values.first().copied().unwrap_or(6);
                let mut encoder = ZlibEncoder::new(Growing(Vec::new()), Compression::new(level));
                encoder.write_all(data).map_err(|e| {
                    FormatError::InvalidData(format!("deflate compress error: {}", e))
                })?;
                let out = encoder.finish().map_err(|e| {
                    FormatError::InvalidData(format!("deflate finish error: {}", e))
                })?;
                Ok(out.0)
            }
            Pass::Reverse { limit } => inflate_zlib(data, limit),
        },
        #[cfg(not(feature = "deflate"))]
        FILTER_DEFLATE => Err(FormatError::UnsupportedFeature(
            "deflate filter requires the 'deflate' feature".into(),
        )),
        FILTER_SHUFFLE => {
            // `H5Z__filter_shuffle` takes exactly the element size
            // (H5Zshuffle.c:126-127 at eeba6ab8); a set-aside shuffle has none.
            let bytesoftype = match filter.cd_values.as_slice() {
                &[size] if size > 0 => size as usize,
                cd => {
                    return Err(FormatError::InvalidData(format!(
                        "invalid shuffle parameters {cd:?}"
                    )))
                }
            };
            match pass {
                Pass::Forward => shuffle(data, bytesoftype),
                Pass::Reverse { .. } => unshuffle(data, bytesoftype),
            }
        }
        FILTER_FLETCHER32 => match pass {
            Pass::Forward => {
                // Fletcher-32 appends a 4-byte checksum trailer. libhdf5
                // (H5Zfletcher32.c) writes it with `UINT32ENCODE`, which is
                // little-endian, over the single u32 returned by
                // H5_checksum_fletcher32 — i.e. `cksum.to_le_bytes()`.
                let cksum = fletcher32(data);
                let mut out = with_room(data.len() + 4)?;
                out.extend_from_slice(data);
                out.extend_from_slice(&cksum.to_le_bytes());
                Ok(out)
            }
            Pass::Reverse { .. } => {
                let Some(body) = data.len().checked_sub(4) else {
                    return Err(FormatError::InvalidData(
                        "fletcher32: data too short for checksum".into(),
                    ));
                };
                let (body, trailer) = data.split_at(body);
                let stored = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
                let sum = fletcher32(body);
                // Releases before 1.6.3 stored each half of the sum byte-swapped.
                let swapped = ((sum & 0x00ff_00ff) << 8) | ((sum >> 8) & 0x00ff_00ff);
                if stored != sum && stored != swapped {
                    return Err(FormatError::InvalidData(
                        "data error detected by Fletcher32 checksum".into(),
                    ));
                }
                Ok(copied(body)?)
            }
        },
        FILTER_SZIP => {
            // cd_values layout per H5Zpublic.h: index 0 = options_mask,
            // 1 = pixels_per_block, 2 = bits_per_pixel, 3 = pixels_per_scanline.
            // libhdf5's H5Zszip.c stores exactly 4 cd_values. On the wire it
            // prepends a 4-byte little-endian header holding the uncompressed
            // length (UINT32ENCODE) ahead of the raw AEC bitstream, and reads
            // it back with UINT32DECODE on decompress.
            let options_mask = filter.cd_values.first().copied().unwrap_or(0);
            let pixels_per_block = filter.cd_values.get(1).copied().unwrap_or(32);
            let bits_per_pixel = filter.cd_values.get(2).copied().unwrap_or(8);
            let pixels_per_scanline = filter.cd_values.get(3).copied().unwrap_or(256);
            match pass {
                Pass::Forward => {
                    let compressed = crate::format::szip::compress(
                        data,
                        bits_per_pixel,
                        pixels_per_block,
                        pixels_per_scanline,
                        options_mask,
                    )
                    .map_err(|e| FormatError::InvalidData(format!("SZIP compress: {}", e)))?;
                    let compressed = within_chunk("SZIP", compressed, data.len())?;
                    // Prepend the 4-byte LE uncompressed-length header.
                    let mut out = with_room(compressed.len() + 4)?;
                    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
                    out.extend_from_slice(&compressed);
                    Ok(out)
                }
                Pass::Reverse { limit } => {
                    if data.len() < 4 {
                        return Err(FormatError::InvalidData(
                            "SZIP: data too short for length header".into(),
                        ));
                    }
                    // Read the 4-byte LE uncompressed-length header.
                    let out_size =
                        u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
                    if out_size > limit {
                        return Err(past_limit("SZIP", limit));
                    }
                    crate::format::szip::decompress(
                        &data[4..],
                        out_size,
                        bits_per_pixel,
                        pixels_per_block,
                        pixels_per_scanline,
                        options_mask,
                    )
                    .map_err(|e| FormatError::InvalidData(format!("SZIP decompress: {}", e)))
                }
            }
        }
        // =====================================================================
        // N-bit (5) — strips unused leading/trailing bits per the datatype's
        // precision/offset (H5Znbit.c). cd_values is the datatype parameter
        // tree; both directions are byte-exact with libhdf5.
        // =====================================================================
        FILTER_NBIT => {
            use crate::format::nbit_scaleoffset::{apply_nbit, nbit_decoded_len};
            match pass {
                Pass::Forward => apply_nbit(data, &filter.cd_values, true),
                Pass::Reverse { limit } => {
                    if nbit_decoded_len(&filter.cd_values).is_some_and(|n| n > limit as u64) {
                        return Err(past_limit("nbit", limit));
                    }
                    apply_nbit(data, &filter.cd_values, false)
                }
            }
        }

        // =====================================================================
        // Scale-offset (6) — stores values as small integers relative to a
        // per-chunk minimum (H5Zscaleoffset.c). Both directions are byte-exact
        // with libhdf5.
        // =====================================================================
        FILTER_SCALEOFFSET => match pass {
            Pass::Forward => {
                crate::format::nbit_scaleoffset::forward_scaleoffset(data, &filter.cd_values)
            }
            Pass::Reverse { limit } => {
                use crate::format::nbit_scaleoffset::{
                    reverse_scaleoffset, scaleoffset_decoded_len,
                };
                if scaleoffset_decoded_len(&filter.cd_values).is_some_and(|n| n > limit as u64) {
                    return Err(past_limit("scaleoffset", limit));
                }
                reverse_scaleoffset(data, &filter.cd_values)
            }
        },
        // =====================================================================
        // LZ4 (32004) — C-compatible block framing: 8-byte BE orig_size +
        // 4-byte BE block_size, then per-block: 4-byte BE compressed_size + data
        // =====================================================================
        #[cfg(feature = "lz4")]
        FILTER_LZ4 => {
            match pass {
                Pass::Forward => {
                    let orig_size = data.len() as u64;
                    let block_size = filter.cd_values.first().copied().unwrap_or(1 << 30) as usize;
                    let block_size = std::cmp::min(block_size, data.len());
                    let block_size = if block_size == 0 {
                        data.len()
                    } else {
                        block_size
                    };

                    // maxDestSize (H5Zlz4.c:154), taken once and never zeroed.
                    let nblocks = data.len().div_ceil(block_size.max(1));
                    let mut out = with_room(12 + nblocks * (4 + lz4::bound(block_size)))?;
                    out.extend_from_slice(&orig_size.to_be_bytes());
                    out.extend_from_slice(&(block_size as u32).to_be_bytes());

                    let mut pos = 0;
                    while pos < data.len() {
                        let end = std::cmp::min(pos + block_size, data.len());
                        let block = &data[pos..end];
                        let at = out.len() + 4;
                        out.extend_from_slice(&[0; 4]);
                        let mut n = lz4::compress_to(1, block, &mut out)?;
                        if n == 0 {
                            return Err(FormatError::InvalidData(format!(
                                "LZ4: a block of {} bytes is past LZ4_MAX_INPUT_SIZE",
                                block.len()
                            )));
                        }
                        if n >= block.len() {
                            // Incompressible block: store uncompressed
                            n = block.len();
                            out.truncate(at);
                            out.extend_from_slice(block);
                        }
                        out[at - 4..at].copy_from_slice(&(n as u32).to_be_bytes());
                        pos = end;
                    }
                    Ok(out)
                }
                Pass::Reverse { limit } => {
                    if data.len() < 12 {
                        return Err(FormatError::InvalidData("LZ4: header too short".into()));
                    }
                    let orig_size = u64::from_be_bytes([
                        data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
                    ]);
                    let orig_size = usize::try_from(orig_size)
                        .ok()
                        .filter(|n| *n <= limit)
                        .ok_or_else(|| past_limit("LZ4", limit))?;
                    let mut block_size =
                        u32::from_be_bytes([data[8], data[9], data[10], data[11]]) as usize;
                    if block_size > orig_size {
                        block_size = orig_size;
                    }

                    let mut output = with_room(orig_size)?;
                    let mut rpos = 12;
                    while output.len() < orig_size {
                        if rpos + 4 > data.len() {
                            break;
                        }
                        let comp_size = u32::from_be_bytes([
                            data[rpos],
                            data[rpos + 1],
                            data[rpos + 2],
                            data[rpos + 3],
                        ]) as usize;
                        rpos += 4;
                        let Ok(block) = crate::format::bytes::bytes_at(data, rpos, comp_size)
                        else {
                            break;
                        };

                        let remaining = orig_size - output.len();
                        let cur_block = std::cmp::min(block_size, remaining);

                        if comp_size == cur_block {
                            // Uncompressed block
                            output.extend_from_slice(block);
                        } else {
                            // SAFETY: `decompress_safe` stores every byte it counts.
                            let n = unsafe {
                                append_defined(&mut output, cur_block, |w| {
                                    lz4::decompress_safe(block, w).map_err(|at| {
                                        FormatError::InvalidData(format!(
                                            "LZ4: corrupt block at its byte {at}"
                                        ))
                                    })
                                })
                            }?;
                            if n != cur_block {
                                return Err(FormatError::InvalidData(format!(
                                    "LZ4: a block decoded to {n} bytes, expected {cur_block}"
                                )));
                            }
                        }
                        rpos += comp_size;
                    }
                    Ok(output)
                }
            }
        }
        #[cfg(not(feature = "lz4"))]
        FILTER_LZ4 => Err(FormatError::UnsupportedFeature(
            "LZ4 filter requires the 'lz4' feature".into(),
        )),

        // =====================================================================
        // ZSTD (32015) — Zstandard compression via pure Rust rust-zstd crate
        // =====================================================================
        #[cfg(feature = "zstd")]
        FILTER_ZSTD => match pass {
            Pass::Forward => {
                let level = filter.cd_values.first().copied().unwrap_or(3) as i32;
                let mut out = Vec::new();
                zstd_compress(&mut zstd_compressor(level), data, &mut out)?;
                Ok(out)
            }
            Pass::Reverse { limit } => zstd_decompress(data, limit),
        },
        #[cfg(not(feature = "zstd"))]
        FILTER_ZSTD => Err(FormatError::UnsupportedFeature(
            "ZSTD filter requires the 'zstd' feature".into(),
        )),

        // =====================================================================
        // BZIP2 (307) — raw bzip2 stream
        // =====================================================================
        #[cfg(feature = "bzip2")]
        FILTER_BZIP2 => match pass {
            Pass::Forward => {
                use bzip2::write::BzEncoder;
                use bzip2::Compression;
                use std::io::Write;
                let level = filter.cd_values.first().copied().unwrap_or(9);
                let mut enc = BzEncoder::new(Growing(Vec::new()), Compression::new(level));
                enc.write_all(data)
                    .map_err(|e| FormatError::InvalidData(format!("bzip2 compress: {}", e)))?;
                let out = enc
                    .finish()
                    .map_err(|e| FormatError::InvalidData(format!("bzip2 finish: {}", e)))?;
                Ok(out.0)
            }
            Pass::Reverse { limit } => bzip2_decompress(data, limit),
        },
        #[cfg(not(feature = "bzip2"))]
        FILTER_BZIP2 => Err(FormatError::UnsupportedFeature(
            "BZIP2 requires the 'bzip2' feature".into(),
        )),

        // =====================================================================
        // LZF (32000) — raw lzf stream, no framing. Pure Rust implementation.
        // =====================================================================
        FILTER_LZF => {
            let chunk_size = filter.cd_values.get(2).copied().unwrap_or(0) as usize;
            match pass {
                Pass::Forward => within_chunk("LZF", lzf_compress(data)?, data.len()),
                Pass::Reverse { limit } => {
                    let out_size = if chunk_size > 0 {
                        chunk_size
                    } else {
                        data.len() * 4
                    };
                    lzf_decompress(data, out_size, limit)
                }
            }
        }

        // =====================================================================
        // Bitshuffle (32008) — bit-level transpose + optional LZ4/ZSTD
        // =====================================================================
        FILTER_BSHUF => {
            let elem_size = filter.cd_values.get(2).copied().unwrap_or(1) as usize;
            let block_size = filter.cd_values.get(3).copied().unwrap_or(0) as usize;
            let codec = BshufCodec::of(filter);
            match pass {
                Pass::Forward => bitshuffle_compress(data, elem_size, block_size, codec),
                Pass::Reverse { limit } => {
                    bitshuffle_decompress(data, elem_size, block_size, codec, limit)
                }
            }
        }

        // =====================================================================
        // BitGroom (32022) — lossy float quantization (alternating shave/set)
        // =====================================================================
        FILTER_BITGROOM => match pass {
            Pass::Forward => bitgroom_quantize(data, filter),
            Pass::Reverse { .. } => Ok(copied(data)?), // no-op on decompress
        },

        // =====================================================================
        // Granular BitRound (32023) — lossy float quantization (round-then-shave)
        // =====================================================================
        FILTER_BITROUND => match pass {
            Pass::Forward => bitround_quantize(data, filter),
            Pass::Reverse { .. } => Ok(copied(data)?), // no-op on decompress
        },

        // =====================================================================
        // BLOSC (32001) — c-blosc 1.x frames
        // =====================================================================
        #[cfg(feature = "blosc")]
        FILTER_BLOSC => match pass {
            Pass::Forward => blosc_compress(data, filter),
            Pass::Reverse { limit } => blosc_decompress(data, &filter.cd_values, limit),
        },
        #[cfg(not(feature = "blosc"))]
        FILTER_BLOSC => Err(FormatError::UnsupportedFeature(
            "BLOSC requires 'blosc' feature".into(),
        )),

        // =====================================================================
        // BLOSC2 (32026) — c-blosc2 frames
        // =====================================================================
        #[cfg(feature = "blosc")]
        FILTER_BLOSC2 => match pass {
            Pass::Forward => blosc2::compress(data, &filter.cd_values),
            Pass::Reverse { limit } => blosc2::decompress(data, &filter.cd_values, limit),
        },
        #[cfg(not(feature = "blosc"))]
        FILTER_BLOSC2 => Err(FormatError::UnsupportedFeature(
            "BLOSC2 requires 'blosc' feature".into(),
        )),

        other => Err(FormatError::UnsupportedFeature(format!(
            "filter id {}",
            other
        ))),
    }
}

/// Compute the Fletcher-32 checksum over a byte buffer, byte-exact with
/// libhdf5's `H5_checksum_fletcher32`.
///
/// The accumulators are *not* reduced modulo 65535 per word; instead they
/// are folded with `sum = (sum & 0xffff) + (sum >> 16)` after every group
/// of at most 360 words (the largest run that cannot overflow `u32`) and
/// twice at the end. Per-word `% 65535` is a different function — it maps
/// an exact `0xFFFF` partial sum to `0` where the fold keeps `0xFFFF`.
fn fletcher32(data: &[u8]) -> u32 {
    #[cfg(feature = "simd")]
    let (sum1, sum2, done) =
        fearless_simd::dispatch!(crate::simd::level(), s => fletcher_simd::runs(s, data));
    #[cfg(not(feature = "simd"))]
    let (sum1, sum2, done) = (0, 0, 0);
    fletcher32_from(sum1, sum2, done, data)
}

/// The run loop of [`fletcher32`] from byte `done`, a multiple of 720 (a
/// whole number of 360-word runs), with the accumulators as they stand
/// there.
fn fletcher32_from(mut sum1: u32, mut sum2: u32, done: usize, data: &[u8]) -> u32 {
    let mut words = (data.len() - done) / 2;
    let mut i = done;
    while words > 0 {
        let mut tlen = words.min(360);
        words -= tlen;
        while tlen > 0 {
            let word = ((data[i] as u32) << 8) | (data[i + 1] as u32);
            sum1 = sum1.wrapping_add(word);
            sum2 = sum2.wrapping_add(sum1);
            i += 2;
            tlen -= 1;
        }
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    }

    // Odd trailing byte: contributes only its high byte.
    if data.len() % 2 == 1 {
        sum1 = sum1.wrapping_add((data[i] as u32) << 8);
        sum2 = sum2.wrapping_add(sum1);
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    }

    // Second reduction to fold the sums back into 16 bits.
    sum1 = (sum1 & 0xffff) + (sum1 >> 16);
    sum2 = (sum2 & 0xffff) + (sum2 >> 16);

    (sum2 << 16) | sum1
}

/// The whole 360-word runs of [`fletcher32`] on `fearless_simd` lanes.
///
/// The scalar recurrence is wrapping `u32` arithmetic, a ring, so a run of
/// `m` words `w_0..w_m` starting from `(s1, s2)` has the closed form
/// `s1' = s1 + Σ w_i` and `s2' = s2 + m·s1 + Σ (m - i)·w_i`, and any
/// lane-parallel evaluation of those sums lands on the scalar's exact
/// value. The 360-word fold points are kept as they are.
#[cfg(feature = "simd")]
mod fletcher_simd {
    use fearless_simd::{prelude::*, Simd};
    use fearless_simd_macros::simd;

    const RUN_WORDS: usize = 360;

    #[inline(always)]
    fn hsum<S: Simd>(v: S::u32s) -> u32 {
        v.as_slice().iter().fold(0u32, |s, &x| s.wrapping_add(x))
    }

    /// Fold the whole runs at the front of `data`; returns `(sum1, sum2)`
    /// after them and the bytes they covered, a multiple of 720.
    ///
    /// Within a run the vector chunks of `L` words keep three lane
    /// accumulators: `a`, the chunk sums; `e`, the sum over chunks of the
    /// chunk sums before it; and `b`, the chunk words weighted by their
    /// lane index. With `m = C·L` words covered, `Σ (m - i)·w_i =
    /// L·Σa + L·Σe - Σb`, so the run's state is one scalar combine; the
    /// words a run has past its vector chunks (360 is not a multiple of
    /// every lane count) go through the scalar recurrence.
    #[simd]
    pub(super) fn runs<S: Simd>(simd: S, data: &[u8]) -> (u32, u32, usize) {
        let l = S::u16s::LEN;
        let chunks = RUN_WORDS / l;
        let vec_words = chunks * l;
        let k_lo = S::u32s::from_fn(simd, |k| k as u32);
        let k_hi = S::u32s::from_fn(simd, |k| (k + l / 2) as u32);
        let mut sum1 = 0u32;
        let mut sum2 = 0u32;
        let mut pos = 0;
        while pos + 2 * RUN_WORDS <= data.len() {
            let mut a = S::u32s::splat(simd, 0);
            let mut e = a;
            let mut b = a;
            for c in 0..chunks {
                let off = pos + 2 * c * l;
                let w = S::u16s::from_bytes(S::u8s::from_slice(simd, &data[off..off + 2 * l]));
                // Big-endian words on little-endian lanes.
                let w = (w << 8) | (w >> 8);
                let (lo, hi) = w.widen();
                e += a;
                a = a + lo + hi;
                b = b + lo * k_lo + hi * k_hi;
            }
            let (ha, he, hb) = (hsum::<S>(a), hsum::<S>(e), hsum::<S>(b));
            let l32 = l as u32;
            sum2 = sum2
                .wrapping_add((vec_words as u32).wrapping_mul(sum1))
                .wrapping_add(l32.wrapping_mul(ha))
                .wrapping_add(l32.wrapping_mul(he))
                .wrapping_sub(hb);
            sum1 = sum1.wrapping_add(ha);
            for i in vec_words..RUN_WORDS {
                let at = pos + 2 * i;
                let word = ((data[at] as u32) << 8) | (data[at + 1] as u32);
                sum1 = sum1.wrapping_add(word);
                sum2 = sum2.wrapping_add(sum1);
            }
            sum1 = (sum1 & 0xffff) + (sum1 >> 16);
            sum2 = (sum2 & 0xffff) + (sum2 >> 16);
            pos += 2 * RUN_WORDS;
        }
        (sum1, sum2, pos)
    }
}

/// [`apply_filters_masked`] over several chunks in parallel using rayon,
/// each chunk with its own filter mask. A mandatory filter failing on any
/// chunk fails the whole call.
#[cfg(feature = "parallel")]
pub fn apply_filters_parallel(
    pipeline: &FilterPipeline,
    chunks: &[&[u8]],
) -> FormatResult<Vec<(Vec<u8>, u32)>> {
    use rayon::prelude::*;
    // Run on rust-hdf5's private half-cores pool, not rayon's global pool; fall
    // back to serial if the pool could not be built.
    crate::parallel::install(|| {
        chunks
            .par_iter()
            .map(|chunk| apply_filters_masked(pipeline, chunk))
            .collect()
    })
    .unwrap_or_else(|| {
        chunks
            .iter()
            .map(|chunk| apply_filters_masked(pipeline, chunk))
            .collect()
    })
}

/// Decompress multiple chunks in parallel using rayon.
///
/// Each chunk is independently decompressed through the reversed filter
/// pipeline. A decompression failure on any chunk is propagated (the whole
/// call returns `Err`), never silently substituted with the still-compressed
/// bytes. Serial reads (`reverse_filters`) propagate the same way.
#[cfg(feature = "parallel")]
pub fn reverse_filters_parallel(
    pipeline: &FilterPipeline,
    chunks: &[Vec<u8>],
) -> FormatResult<Vec<Vec<u8>>> {
    use rayon::prelude::*;
    // Run on rust-hdf5's private half-cores pool, not rayon's global pool; fall
    // back to serial if the pool could not be built.
    crate::parallel::install(|| {
        chunks
            .par_iter()
            .map(|chunk| reverse_filters(pipeline, chunk))
            .collect()
    })
    .unwrap_or_else(|| {
        chunks
            .iter()
            .map(|chunk| reverse_filters(pipeline, chunk))
            .collect()
    })
}

// =========================================================================
// LZF — pure Rust implementation of Marc Lehmann's LZF compression
// =========================================================================

fn lzf_compress(input: &[u8]) -> FormatResult<Vec<u8>> {
    // Simple LZF compressor. If compression doesn't help, return input unchanged.
    let len = input.len();
    // A control byte per full run of 32 literals; a shorter run ends the
    // input or at a match, which saves its control byte.
    let mut out = with_room(len + len / 32 + 2)?;
    let mut htab = [0u32; 1 << 14];
    let mut ip = 0usize;
    let mut lit_start = 0usize; // index in `out` of the current literal length byte
    let mut lit = 0usize;
    out.push(0); // placeholder

    while ip < len {
        if len - ip < 3 {
            out.push(input[ip]);
            ip += 1;
            lit += 1;
            if lit == 32 {
                out[lit_start] = (lit - 1) as u8;
                lit = 0;
                lit_start = out.len();
                out.push(0);
            }
            continue;
        }

        let v = ((input[ip] as u32) << 8) | (input[ip + 1] as u32);
        let h = ((v >> 1) ^ (input[ip + 2] as u32)) & 0x3FFF;
        let r = htab[h as usize] as usize;
        htab[h as usize] = ip as u32;

        if r > 0
            && ip - r < (1 << 13)
            && r + 2 < len
            && ip + 2 < len
            && input[r] == input[ip]
            && input[r + 1] == input[ip + 1]
            && input[r + 2] == input[ip + 2]
        {
            if lit > 0 {
                out[lit_start] = (lit - 1) as u8;
                lit = 0;
            } else {
                out.pop();
            }

            let mut ml = 3;
            let max_len = std::cmp::min(len - ip, std::cmp::min(len - r, 264));
            while ml < max_len && input[r + ml] == input[ip + ml] {
                ml += 1;
            }

            let off = ip - r - 1;
            if ml <= 8 {
                out.push(((ml - 2) as u8) << 5 | (off >> 8) as u8);
                out.push((off & 0xFF) as u8);
            } else {
                out.push(7 << 5 | (off >> 8) as u8);
                out.push((ml - 9) as u8);
                out.push((off & 0xFF) as u8);
            }
            ip += ml;
            lit_start = out.len();
            out.push(0);
        } else {
            out.push(input[ip]);
            ip += 1;
            lit += 1;
            if lit == 32 {
                out[lit_start] = (lit - 1) as u8;
                lit = 0;
                lit_start = out.len();
                out.push(0);
            }
        }
    }

    if lit > 0 {
        out[lit_start] = (lit - 1) as u8;
    } else if !out.is_empty() {
        out.pop();
    }

    // Always return valid LZF — even if slightly larger, the format is correct
    Ok(out)
}

/// Decode a raw LZF stream. `max_output` is the size the filter's
/// `cd_values[2]` declares, and like h5py's `lzf_filter.c` (which grows its
/// buffer on `E2BIG`) it is a sizing hint, not a bound on what the stream may
/// expand to; the stream itself bounds that, at 88 bytes of output per byte
/// of input (a 3-byte back-reference of 264 bytes), so a declared size past
/// what the input could produce sizes nothing. Output past `limit` fails.
fn lzf_decompress(input: &[u8], max_output: usize, limit: usize) -> FormatResult<Vec<u8>> {
    const MAX_EXPANSION: usize = 88;
    let reserve = max_output
        .min(input.len().saturating_mul(MAX_EXPANSION))
        .min(limit);
    let mut out = with_room(reserve)?;
    let mut ip = 0;

    while ip < input.len() {
        let ctrl = input[ip] as usize;
        ip += 1;

        if ctrl < 32 {
            // Literal run: ctrl+1 bytes
            let count = ctrl + 1;
            if ip + count > input.len() {
                return Err(FormatError::InvalidData(
                    "LZF: truncated literal run".into(),
                ));
            }
            if out.len() + count > limit {
                return Err(past_limit("LZF", limit));
            }
            append(&mut out, &input[ip..ip + count])?;
            ip += count;
        } else {
            // Back reference
            let len = ctrl >> 5;
            let ml = if len == 7 {
                if ip >= input.len() {
                    return Err(FormatError::InvalidData("LZF: truncated back-ref".into()));
                }
                let extra = input[ip] as usize;
                ip += 1;
                extra + 7 + 2
            } else {
                len + 2
            };

            if ip >= input.len() {
                return Err(FormatError::InvalidData("LZF: truncated offset".into()));
            }
            let off = ((ctrl & 0x1F) << 8) | (input[ip] as usize);
            ip += 1;

            if out.len() < off + 1 {
                return Err(FormatError::InvalidData(
                    "LZF: invalid back-ref offset".into(),
                ));
            }
            if out.len() + ml > limit {
                return Err(past_limit("LZF", limit));
            }
            let ref_start = out.len() - off - 1;
            crate::format::alloc::reserve(&mut out, ml)?;
            for i in 0..ml {
                out.push(out[ref_start + i]);
            }
        }
    }
    Ok(out)
}

// =========================================================================
// Bitshuffle — bit-level transpose
//
// Byte-for-byte compatible with the canonical bitshuffle HDF5 filter
// (32008, kiyo-masui/bitshuffle, as vendored in libhdf5 plugins and
// c-blosc). Two conventions are load-bearing for interop with h5py / C:
//
//   * Bit order is LSB-first in BOTH dimensions. Bit-plane `q` of an
//     element is `byte_within_elem * 8 + bit_within_byte` (LSB = bit 0),
//     and within an output plane the element bits are packed LSB-first.
//     (The earlier implementation used MSB-first, which produced files
//     libhdf5/h5py could not read and could not read theirs back.)
//   * The block transpose operates on whole blocks of `block_size`
//     elements (a multiple of 8). The trailing elements are split into a
//     final transposed block rounded down to a multiple of 8, plus a raw
//     `size % 8` leftover that is copied verbatim — see
//     `bshuf_block_plan` and the (de)compress framing below.
// =========================================================================

/// Canonical default block size in elements for `elem_size`-byte elements.
/// Mirrors `bshuf_default_block_size`: target 8 KiB, rounded down to a
/// multiple of 8, floored at 128.
fn bshuf_default_block_size(elem_size: usize) -> usize {
    let block = (8192 / elem_size / 8) * 8;
    std::cmp::max(block, 128)
}

/// Resolve the effective block size in elements: the user/header value
/// (0 => canonical default), rounded down to a multiple of 8 (block sizes
/// must be a multiple of 8), floored at 8.
fn bshuf_resolve_block_elems(block_size: usize, elem_size: usize) -> usize {
    let mut block = if block_size == 0 {
        bshuf_default_block_size(elem_size)
    } else {
        block_size
    };
    block = (block / 8) * 8;
    if block < 8 {
        block = 8;
    }
    block
}

/// Canonical block layout for `n_elems` elements split into `block_elems`
/// blocks: a sequence of bit-transposed block element-counts (full blocks
/// followed by an optional final block rounded down to a multiple of 8).
/// The elements not covered (`n_elems - sum`, always `n_elems % 8`) form
/// the raw leftover the caller copies verbatim. Mirrors
/// `bshuf_blocked_wrap_fun`.
fn bshuf_block_plan(n_elems: usize, block_elems: usize) -> impl Iterator<Item = usize> {
    let n_full = n_elems / block_elems;
    let tail = n_elems % block_elems;
    let last_block = tail - tail % 8;
    std::iter::repeat_n(block_elems, n_full).chain((last_block > 0).then_some(last_block))
}

/// Append the bit transpose of one planned block (`inverse` for the
/// untranspose) to `out`, in place in its tail.
fn push_bitshuffled(
    out: &mut Vec<u8>,
    block: &[u8],
    scratch: &mut BitshuffleScratch,
    elem_size: usize,
    inverse: bool,
) -> FormatResult<usize> {
    // SAFETY: a planned block is whole octets of elements, every byte of
    // which the transpose writes.
    unsafe {
        append_defined(out, block.len(), |w| {
            if inverse {
                bitunshuffle_block_into(block, scratch, w, elem_size)?;
            } else {
                bitshuffle_block_into(block, scratch, w, elem_size)?;
            }
            Ok(block.len())
        })
    }
}

/// What `bshuf_h5_filter` makes of `cd_values[4]` (lib/bitshuffle/src/
/// bshuf_h5filter.c:134, :178, hdf5plugin v6.0.0): LZ4 and Zstd compress
/// each bit-shuffled block, and every other value, or none, is the plain bit
/// shuffle, which `bshuf_h5_set_local` lets through (:76-89).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BshufCodec {
    Plain,
    Lz4,
    /// At the level `cd_values[5]` holds, as the `int` the filter reads it
    /// as (:117); a pipeline without one takes `Bitshuffle`'s default, 3.
    Zstd(i32),
}

impl BshufCodec {
    fn of(filter: &Filter) -> Self {
        match filter.cd_values.get(4) {
            Some(&BSHUF_COMPRESS_LZ4) => Self::Lz4,
            Some(&BSHUF_COMPRESS_ZSTD) => {
                Self::Zstd(filter.cd_values.get(5).map_or(3, |&level| level as i32))
            }
            _ => Self::Plain,
        }
    }

    /// The refusal of a codec this build leaves out.
    fn unbuilt(self) -> FormatError {
        FormatError::UnsupportedFeature(match self {
            Self::Zstd(_) => "bitshuffle+Zstd requires the 'zstd' feature".into(),
            _ => "bitshuffle+LZ4 requires the 'lz4' feature".into(),
        })
    }
}

/// Appends one bit-shuffled block, compressed: `bshuf_compress_lz4_block`
/// and `bshuf_compress_zstd_block` (bitshuffle.c:36-79, :123-165, hdf5plugin
/// v6.0.0).
#[cfg(any(feature = "lz4", feature = "zstd"))]
type BshufPack = Box<dyn FnMut(&[u8], &mut Vec<u8>) -> FormatResult<()>>;

/// Decodes one block into its room, returning the bytes it decoded to:
/// `bshuf_decompress_lz4_block` and `bshuf_decompress_zstd_block`
/// (bitshuffle.c:83-119, :169-204, hdf5plugin v6.0.0).
#[cfg(any(feature = "lz4", feature = "zstd"))]
type BshufUnpack = Box<dyn FnMut(&[u8], &mut [std::mem::MaybeUninit<u8>]) -> FormatResult<usize>>;

fn bitshuffle_compress(
    data: &[u8],
    elem_size: usize,
    block_size: usize,
    codec: BshufCodec,
) -> FormatResult<Vec<u8>> {
    if elem_size == 0 {
        return Ok(copied(data)?);
    }
    let n_elems = data.len() / elem_size;
    let block_elems = bshuf_resolve_block_elems(block_size, elem_size);
    let blocks = bshuf_block_plan(n_elems, block_elems);
    let mut scratch = BitshuffleScratch::default();

    if codec == BshufCodec::Plain {
        // Bitshuffle only, no compression, no header. Each planned block is
        // bit-transposed; the trailing `n_elems % 8` elements are copied raw.
        let mut out = with_room(data.len())?;
        let mut elem_pos = 0;
        for block in blocks {
            let start = elem_pos * elem_size;
            let end = start + block * elem_size;
            push_bitshuffled(&mut out, &data[start..end], &mut scratch, elem_size, false)?;
            elem_pos += block;
        }
        out.extend_from_slice(&data[elem_pos * elem_size..]);
        return Ok(out);
    }

    #[cfg(not(any(feature = "lz4", feature = "zstd")))]
    {
        Err(codec.unbuilt())
    }

    #[cfg(any(feature = "lz4", feature = "zstd"))]
    {
        let mut pack: BshufPack = match codec {
            #[cfg(feature = "lz4")]
            BshufCodec::Lz4 => Box::new(|block, out| {
                lz4::compress_to(1, block, out)?;
                Ok(())
            }),
            #[cfg(feature = "zstd")]
            BshufCodec::Zstd(level) => {
                let mut zstd = zstd_compressor(level);
                Box::new(move |block, out| zstd_compress(&mut zstd, block, out))
            }
            _ => return Err(codec.unbuilt()),
        };

        // 12-byte header: BE u64 total uncompressed bytes, BE u32 block bytes.
        let mut out = with_room(12 + data.len())?;
        out.extend_from_slice(&(data.len() as u64).to_be_bytes());
        out.extend_from_slice(&((block_elems * elem_size) as u32).to_be_bytes());

        // Each planned block: BE u32 compressed size, then the LZ4 block or
        // zstd frame of the bit-transposed data. Trailing `n_elems % 8`
        // elements are copied raw with no length prefix.
        let mut room = crate::format::defined::Room::default();
        let mut elem_pos = 0;
        for block in blocks {
            let start = elem_pos * elem_size;
            let end = start + block * elem_size;
            let shuffled = room.get(end - start)?;
            bitshuffle_block_into(&data[start..end], &mut scratch, shuffled, elem_size)?;
            // SAFETY: the transpose stores to every byte of its block.
            let shuffled = unsafe { room.written(end - start) };
            let at = out.len();
            append(&mut out, &[0; 4])?;
            pack(shuffled, &mut out)?;
            let packed = (out.len() - at - 4) as u32;
            out[at..at + 4].copy_from_slice(&packed.to_be_bytes());
            elem_pos += block;
        }
        append(&mut out, &data[elem_pos * elem_size..])?;
        Ok(out)
    }
}

fn bitshuffle_decompress(
    data: &[u8],
    elem_size: usize,
    block_size: usize,
    codec: BshufCodec,
    limit: usize,
) -> FormatResult<Vec<u8>> {
    if codec == BshufCodec::Plain {
        // No compression and no header: the stream is the same length as the
        // original, so reconstruct the canonical block plan from its length
        // and the filter's block size, then bitunshuffle each block. The
        // trailing `n_elems % 8` elements are raw.
        if data.len() > limit {
            return Err(past_limit("bitshuffle", limit));
        }
        if elem_size == 0 {
            return Ok(copied(data)?);
        }
        let n_elems = data.len() / elem_size;
        let block_elems = bshuf_resolve_block_elems(block_size, elem_size);
        let blocks = bshuf_block_plan(n_elems, block_elems);
        let mut scratch = BitshuffleScratch::default();
        let mut out = with_room(data.len())?;
        let mut elem_pos = 0;
        for block in blocks {
            let start = elem_pos * elem_size;
            let end = start + block * elem_size;
            push_bitshuffled(&mut out, &data[start..end], &mut scratch, elem_size, true)?;
            elem_pos += block;
        }
        out.extend_from_slice(&data[elem_pos * elem_size..]);
        return Ok(out);
    }

    #[cfg(not(any(feature = "lz4", feature = "zstd")))]
    {
        Err(codec.unbuilt())
    }

    #[cfg(any(feature = "lz4", feature = "zstd"))]
    {
        let mut unpack: BshufUnpack = match codec {
            #[cfg(feature = "lz4")]
            BshufCodec::Lz4 => Box::new(|src, dst| {
                lz4::decompress_safe(src, dst).map_err(|at| {
                    FormatError::InvalidData(format!("bshuf LZ4: corrupt block at its byte {at}"))
                })
            }),
            #[cfg(feature = "zstd")]
            BshufCodec::Zstd(_) => {
                let mut zstd = rust_zstd::Decompressor::new();
                Box::new(move |src, dst| zstd_decompress_into(&mut zstd, src, Byte::init(dst)))
            }
            _ => return Err(codec.unbuilt()),
        };
        if data.len() < 12 {
            return Err(FormatError::InvalidData(
                "bitshuffle: header too short".into(),
            ));
        }
        let orig_size = u64::from_be_bytes([
            data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
        ]);
        let orig_size = usize::try_from(orig_size)
            .ok()
            .filter(|n| *n <= limit)
            .ok_or_else(|| past_limit("bitshuffle", limit))?;
        // Block size is read from the header, overriding the filter value
        // (matching the canonical filter), and must be a multiple of 8.
        let block_bytes = u32::from_be_bytes([data[8], data[9], data[10], data[11]]) as usize;
        if elem_size == 0 {
            return Err(FormatError::InvalidData(
                "bitshuffle: element size is zero".into(),
            ));
        }
        let block_elems = block_bytes / elem_size;
        if block_elems == 0 || !block_elems.is_multiple_of(8) {
            return Err(FormatError::InvalidData(
                "bitshuffle: invalid block size in header".into(),
            ));
        }
        let mut output = with_room(orig_size)?;
        let mut rpos = 12;

        let n_elems = orig_size / elem_size;
        let mut scratch = BitshuffleScratch::default();
        let mut room = crate::format::defined::Room::default();
        // Every block (full or final) is length-prefixed; only the
        // `n_elems % 8` trailing elements are stored raw.
        for block in bshuf_block_plan(n_elems, block_elems) {
            if rpos + 4 > data.len() {
                return Err(FormatError::InvalidData(
                    "bitshuffle: truncated block header".into(),
                ));
            }
            let comp_size =
                u32::from_be_bytes([data[rpos], data[rpos + 1], data[rpos + 2], data[rpos + 3]])
                    as usize;
            rpos += 4;
            let stream = crate::format::bytes::bytes_at(data, rpos, comp_size)
                .map_err(|_| FormatError::InvalidData("bitshuffle: truncated block data".into()))?;
            let exp_size = block * elem_size;
            let got = unpack(stream, room.get(exp_size)?)?;
            if got != exp_size {
                return Err(FormatError::InvalidData(format!(
                    "bitshuffle: block decompressed to {got} bytes, expected {exp_size}"
                )));
            }
            // SAFETY: `unpack` stores to the bytes it reports.
            let decompressed = unsafe { room.written(exp_size) };
            push_bitshuffled(&mut output, decompressed, &mut scratch, elem_size, true)?;
            rpos += comp_size;
        }

        // Trailing raw leftover: `orig_size - output.len()` bytes.
        if output.len() < orig_size {
            let remaining = orig_size - output.len();
            if rpos + remaining > data.len() {
                return Err(FormatError::InvalidData(
                    "bitshuffle: truncated leftover bytes".into(),
                ));
            }
            output.extend_from_slice(&data[rpos..rpos + remaining]);
        }
        Ok(output)
    }
}

// =========================================================================
// BitGroom (32022) — alternating shave/set quantization
// =========================================================================

fn bitgroom_quantize(data: &[u8], filter: &Filter) -> FormatResult<Vec<u8>> {
    let nsd = filter.cd_values.first().copied().unwrap_or(3) as usize;
    let datum_size = filter.cd_values.get(1).copied().unwrap_or(4) as usize;
    let has_mss = filter.cd_values.get(2).copied().unwrap_or(0) != 0;
    let mss_val_u32 = filter.cd_values.get(3).copied().unwrap_or(0);

    let prc_bnr_xct = nsd as f64 * std::f64::consts::LOG2_10;
    let prc_bnr_ceil = prc_bnr_xct.ceil() as usize;
    let prc_bnr_xpl_rqr = prc_bnr_ceil + 1;

    let mut out = copied(data)?;

    if datum_size == 4 {
        let bit_xpl_nbr_sgn: usize = 23;
        if prc_bnr_xpl_rqr >= bit_xpl_nbr_sgn {
            return Ok(out);
        }
        let bit_xpl_nbr_zro = bit_xpl_nbr_sgn - prc_bnr_xpl_rqr;
        let msk_zro: u32 = 0xFFFF_FFFFu32 << bit_xpl_nbr_zro;
        let msk_one: u32 = !msk_zro;

        let n = out.len() / 4;
        for i in 0..n {
            let off = i * 4;
            let mut val = u32::from_le_bytes([out[off], out[off + 1], out[off + 2], out[off + 3]]);
            if has_mss && val == mss_val_u32 {
                continue;
            }
            if val == 0 {
                continue;
            } // skip zero
            if i % 2 == 0 {
                val &= msk_zro; // shave
            } else {
                val |= msk_one; // set
            }
            out[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
    } else if datum_size == 8 {
        let bit_xpl_nbr_sgn: usize = 52;
        if prc_bnr_xpl_rqr >= bit_xpl_nbr_sgn {
            return Ok(out);
        }
        let bit_xpl_nbr_zro = bit_xpl_nbr_sgn - prc_bnr_xpl_rqr;
        let msk_zro: u64 = 0xFFFF_FFFF_FFFF_FFFFu64 << bit_xpl_nbr_zro;
        let msk_one: u64 = !msk_zro;

        let n = out.len() / 8;
        for i in 0..n {
            let off = i * 8;
            let mut val = u64::from_le_bytes([
                out[off],
                out[off + 1],
                out[off + 2],
                out[off + 3],
                out[off + 4],
                out[off + 5],
                out[off + 6],
                out[off + 7],
            ]);
            if val == 0 {
                continue;
            }
            if i % 2 == 0 {
                val &= msk_zro;
            } else {
                val |= msk_one;
            }
            out[off..off + 8].copy_from_slice(&val.to_le_bytes());
        }
    }
    Ok(out)
}

// =========================================================================
// Granular BitRound (32023) — per-element rounding quantization
// =========================================================================

fn bitround_quantize(data: &[u8], filter: &Filter) -> FormatResult<Vec<u8>> {
    let nsd = filter.cd_values.first().copied().unwrap_or(3) as i32;
    let datum_size = filter.cd_values.get(1).copied().unwrap_or(4) as usize;

    let mut out = copied(data)?;

    if datum_size == 4 {
        let n = out.len() / 4;
        for i in 0..n {
            let off = i * 4;
            let val = f32::from_le_bytes([out[off], out[off + 1], out[off + 2], out[off + 3]]);
            if val == 0.0 || val.is_nan() || val.is_infinite() {
                continue;
            }

            let (mnt, xpn) = frexp_f32(val);
            let mnt_log10 = mnt.abs().log10();
            let dgt_nbr =
                ((xpn as f64) * std::f64::consts::LOG10_2 + mnt_log10 as f64).floor() as i32 + 1;
            let qnt_pwr = ((dgt_nbr - nsd) as f64 * std::f64::consts::LOG2_10).floor() as i32;
            let prc_rqr = ((xpn as f64 - (std::f64::consts::LOG2_10 * mnt_log10 as f64)).floor()
                as i32
                - qnt_pwr)
                .unsigned_abs() as usize;
            let prc_rqr = prc_rqr.saturating_sub(1);

            if prc_rqr >= 23 {
                continue;
            }
            let zro_bits = 23 - prc_rqr;
            let msk_zro: u32 = 0xFFFF_FFFFu32 << zro_bits;
            let msk_hshv: u32 = (!msk_zro) & (msk_zro >> 1);

            let mut u = u32::from_le_bytes([out[off], out[off + 1], out[off + 2], out[off + 3]]);
            u = u.wrapping_add(msk_hshv);
            u &= msk_zro;
            out[off..off + 4].copy_from_slice(&u.to_le_bytes());
        }
    } else if datum_size == 8 {
        let n = out.len() / 8;
        for i in 0..n {
            let off = i * 8;
            let val = f64::from_le_bytes([
                out[off],
                out[off + 1],
                out[off + 2],
                out[off + 3],
                out[off + 4],
                out[off + 5],
                out[off + 6],
                out[off + 7],
            ]);
            if val == 0.0 || val.is_nan() || val.is_infinite() {
                continue;
            }

            let (mnt, xpn) = frexp_f64(val);
            let mnt_log10 = mnt.abs().log10();
            let dgt_nbr = ((xpn as f64) * std::f64::consts::LOG10_2 + mnt_log10).floor() as i32 + 1;
            let qnt_pwr = ((dgt_nbr - nsd) as f64 * std::f64::consts::LOG2_10).floor() as i32;
            let prc_rqr = ((xpn as f64 - std::f64::consts::LOG2_10 * mnt_log10).floor() as i32
                - qnt_pwr)
                .unsigned_abs() as usize;
            let prc_rqr = prc_rqr.saturating_sub(1);

            if prc_rqr >= 52 {
                continue;
            }
            let zro_bits = 52 - prc_rqr;
            let msk_zro: u64 = 0xFFFF_FFFF_FFFF_FFFFu64 << zro_bits;
            let msk_hshv: u64 = (!msk_zro) & (msk_zro >> 1);

            let mut u = u64::from_le_bytes([
                out[off],
                out[off + 1],
                out[off + 2],
                out[off + 3],
                out[off + 4],
                out[off + 5],
                out[off + 6],
                out[off + 7],
            ]);
            u = u.wrapping_add(msk_hshv);
            u &= msk_zro;
            out[off..off + 8].copy_from_slice(&u.to_le_bytes());
        }
    }
    Ok(out)
}

/// Pure Rust frexp for f32.
fn frexp_f32(x: f32) -> (f32, i32) {
    if x == 0.0 || x.is_nan() || x.is_infinite() {
        return (x, 0);
    }
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 126;
    let mnt = f32::from_bits((bits & 0x807F_FFFF) | 0x3F00_0000);
    (mnt, exp)
}

/// Pure Rust frexp for f64.
fn frexp_f64(x: f64) -> (f64, i32) {
    if x == 0.0 || x.is_nan() || x.is_infinite() {
        return (x, 0);
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1022;
    let mnt = f64::from_bits((bits & 0x800F_FFFF_FFFF_FFFF) | 0x3FE0_0000_0000_0000);
    (mnt, exp)
}

// =========================================================================
// BLOSC (32001) — the c-blosc 1.x frame (format version 2), written as
// c-blosc 1.21.6 writes it (blosc.c, hdf5plugin 6.0.0)
//
// A frame is a 16-byte header, one u32 offset per block (bstarts), then the
// blocks. A block is shuffled whole, cut into `typesize` streams (every
// codec but zstd) or kept as one, and each stream is stored as a u32
// length followed by the codec's output — or by the raw bytes when that
// length equals the stream's own. A MEMCPYED frame holds the input verbatim
// after the header. The codec of a frame is in its flags, bits 5-7.
// =========================================================================

#[cfg(feature = "blosc")]
mod blosc2;
#[cfg(feature = "blosc")]
mod blosclz;
#[cfg(any(feature = "blosc", feature = "lz4"))]
mod lz4;
#[cfg(feature = "blosc")]
mod lz4hc;

/// Blosc compressor codes (`cd_values[6]`).
#[cfg(feature = "blosc")]
const BLOSC_BLOSCLZ: u32 = 0;
#[cfg(feature = "blosc")]
const BLOSC_LZ4: u32 = 1;
#[cfg(feature = "blosc")]
const BLOSC_LZ4HC: u32 = 2;
#[cfg(feature = "blosc")]
const BLOSC_SNAPPY: u32 = 3;
#[cfg(feature = "blosc")]
const BLOSC_ZLIB: u32 = 4;
#[cfg(feature = "blosc")]
const BLOSC_ZSTD: u32 = 5;

/// Compressor library formats, the header's flags bits 5-7 (LZ4HC writes LZ4).
#[cfg(feature = "blosc")]
const BLOSC_BLOSCLZ_FORMAT: u8 = 0;
#[cfg(feature = "blosc")]
const BLOSC_LZ4_FORMAT: u8 = 1;
#[cfg(feature = "blosc")]
const BLOSC_SNAPPY_FORMAT: u8 = 2;
#[cfg(feature = "blosc")]
const BLOSC_ZLIB_FORMAT: u8 = 3;
#[cfg(feature = "blosc")]
const BLOSC_ZSTD_FORMAT: u8 = 4;

#[cfg(feature = "blosc")]
const BLOSC_VERSION_FORMAT: u8 = 2;
/// Every compressor writes format version 1.
#[cfg(feature = "blosc")]
const BLOSC_CODEC_VERSION_FORMAT: u8 = 1;
#[cfg(feature = "blosc")]
const BLOSC_MAX_OVERHEAD: usize = 16;
#[cfg(feature = "blosc")]
const BLOSC_MAX_BUFFERSIZE: usize = i32::MAX as usize - BLOSC_MAX_OVERHEAD;
#[cfg(feature = "blosc")]
const BLOSC_MAX_TYPESIZE: usize = 255;
#[cfg(feature = "blosc")]
const BLOSC_MIN_BUFFERSIZE: usize = 128;
#[cfg(feature = "blosc")]
const BLOSC_MAX_SPLITS: usize = 16;
#[cfg(feature = "blosc")]
const BLOSC_L1: usize = 32 * 1024;
/// The largest block a forced size is clamped to (blosc.h:47).
#[cfg(feature = "blosc")]
const BLOSC_MAX_BLOCKSIZE: usize = (i32::MAX as usize - BLOSC_MAX_TYPESIZE * 4) / 3;

/// The smallest frames whose blocks the filter gives the pool: below these,
/// entering it cost more than it saved (blosclz/lz4/zstd, 4 and 24 threads).
#[cfg(feature = "blosc")]
const BLOSC_POOL_MIN_ENCODE: usize = 512 * 1024;
#[cfg(feature = "blosc")]
const BLOSC_POOL_MIN_DECODE: usize = 1024 * 1024;

/// Who runs a frame's blocks.
#[cfg(feature = "blosc")]
#[derive(Clone, Copy)]
enum BloscThreads {
    /// The filter's: the crate's pool, for a frame of at least the
    /// `BLOSC_POOL_MIN_*` bytes that pays for entering it.
    Pool,
    /// A `_ctx` call's `numinternalthreads`, at least 1.
    Ctx(usize),
}

#[cfg(feature = "blosc")]
impl BloscThreads {
    fn ctx(numinternalthreads: usize) -> FormatResult<Self> {
        match numinternalthreads {
            0 => Err(FormatError::InvalidData(
                "blosc: numinternalthreads 0".into(),
            )),
            n => Ok(Self::Ctx(n)),
        }
    }

    /// How many pool tasks `frame`'s blocks may run as at once, or `None`
    /// when they run on the calling thread: one block, `Ctx(1)`, or the
    /// filter's frame under `pool_min` bytes.
    fn pool_tasks(self, frame: &BloscFrame, pool_min: usize) -> Option<usize> {
        match self {
            _ if frame.nblocks < 2 => None,
            Self::Pool => (frame.nbytes >= pool_min).then_some(usize::MAX),
            Self::Ctx(n) => (n > 1).then_some(n),
        }
    }
}

#[cfg(feature = "blosc")]
const BLOSC_DOSHUFFLE: u8 = 0x1;
#[cfg(feature = "blosc")]
const BLOSC_MEMCPYED: u8 = 0x2;
#[cfg(feature = "blosc")]
const BLOSC_DOBITSHUFFLE: u8 = 0x4;
#[cfg(feature = "blosc")]
const BLOSC_DONT_SPLIT: u8 = 0x10;

/// The library format a compressor code writes, or why it cannot be used.
#[cfg(feature = "blosc")]
fn blosc_compformat(compcode: u32) -> FormatResult<u8> {
    match compcode {
        BLOSC_BLOSCLZ => Ok(BLOSC_BLOSCLZ_FORMAT),
        BLOSC_LZ4 | BLOSC_LZ4HC => Ok(BLOSC_LZ4_FORMAT),
        BLOSC_SNAPPY => Ok(BLOSC_SNAPPY_FORMAT),
        #[cfg(feature = "deflate")]
        BLOSC_ZLIB => Ok(BLOSC_ZLIB_FORMAT),
        #[cfg(not(feature = "deflate"))]
        BLOSC_ZLIB => Err(FormatError::UnsupportedFeature(
            "blosc zlib sub-codec requires the 'deflate' feature".into(),
        )),
        #[cfg(feature = "zstd")]
        BLOSC_ZSTD => Ok(BLOSC_ZSTD_FORMAT),
        #[cfg(not(feature = "zstd"))]
        BLOSC_ZSTD => Err(FormatError::UnsupportedFeature(
            "blosc zstd sub-codec requires the 'zstd' feature".into(),
        )),
        other => Err(FormatError::UnsupportedFeature(format!(
            "blosc compressor code {}",
            other
        ))),
    }
}

/// `compute_blocksize`, `forced` 0 choosing the size: a forced one is
/// clamped to 128 B..`BLOSC_MAX_BLOCKSIZE` and then split, capped and
/// rounded as a chosen one is.
#[cfg(feature = "blosc")]
fn blosc_blocksize(
    compcode: u32,
    clevel: u32,
    typesize: usize,
    nbytes: usize,
    forced: usize,
) -> usize {
    if nbytes < typesize {
        return 1;
    }
    let mut blocksize = nbytes;
    if forced != 0 {
        blocksize = forced.clamp(BLOSC_MIN_BUFFERSIZE, BLOSC_MAX_BLOCKSIZE);
    } else if nbytes >= BLOSC_L1 {
        // The high-ratio codecs get blocks twice as large, four times at 9.
        let hcr = matches!(compcode, BLOSC_LZ4HC | BLOSC_ZLIB | BLOSC_ZSTD);
        let base = if hcr { 2 * BLOSC_L1 } else { BLOSC_L1 };
        blocksize = match clevel {
            0 => base / 4,
            1 => base / 2,
            2 => base,
            3 => base * 2,
            4 | 5 => base * 4,
            6..=8 => base * 8,
            _ if hcr => base * 16,
            _ => base * 8,
        };
    }
    // A split block holds up to 256 KiB a stream, 64 KiB to 1 MiB in all.
    if clevel > 0 && blosc_split_block(compcode, typesize, blocksize) {
        blocksize = (blocksize.min(1 << 18) * typesize).clamp(1 << 16, 1 << 20);
    }
    blocksize = blocksize.min(nbytes);
    if blocksize > typesize {
        blocksize = blocksize / typesize * typesize;
    }
    blocksize
}

/// `split_block` in its default `BLOSC_FORWARD_COMPAT_SPLIT` mode: whether
/// the compressor cuts each block into `typesize` streams. zstd came with
/// the split flag and is never split.
#[cfg(feature = "blosc")]
fn blosc_split_block(compcode: u32, typesize: usize, blocksize: usize) -> bool {
    compcode != BLOSC_ZSTD
        && typesize <= BLOSC_MAX_SPLITS
        && blocksize / typesize >= BLOSC_MIN_BUFFERSIZE
}

/// One frame's header fields and block geometry.
#[cfg(feature = "blosc")]
#[derive(Clone, Copy)]
struct BloscFrame {
    flags: u8,
    typesize: usize,
    nbytes: usize,
    blocksize: usize,
    nblocks: usize,
}

#[cfg(feature = "blosc")]
impl BloscFrame {
    fn new(flags: u8, typesize: usize, nbytes: usize, blocksize: usize) -> Self {
        Self {
            flags,
            typesize,
            nbytes,
            blocksize,
            nblocks: nbytes.div_ceil(blocksize),
        }
    }

    fn is_leftover(&self, j: usize) -> bool {
        j + 1 == self.nblocks && !self.nbytes.is_multiple_of(self.blocksize)
    }

    /// The most block `j` can take compressed with `compcode`; in a room this
    /// large no stream's maxout is trimmed.
    fn worst_case(&self, compcode: u32, j: usize) -> usize {
        let nsplits = self.nsplits(j);
        nsplits * (4 + blosc_maxout(compcode, self.block_len(j) / nsplits))
    }

    /// Block `j` of the frame's input `data`.
    fn block_of<'a>(&self, data: &'a [u8], j: usize) -> &'a [u8] {
        &data[j * self.blocksize..][..self.block_len(j)]
    }

    fn block_len(&self, j: usize) -> usize {
        if self.is_leftover(j) {
            self.nbytes % self.blocksize
        } else {
            self.blocksize
        }
    }

    /// The streams block `j` is stored as — `blosc_d`'s rule. For a frame
    /// c-blosc wrote it agrees with `blosc_c`'s, which only reads the
    /// DONT_SPLIT flag, because `split_block` set that flag.
    fn nsplits(&self, j: usize) -> usize {
        let split = self.flags & BLOSC_DONT_SPLIT == 0
            && self.typesize <= BLOSC_MAX_SPLITS
            && self.block_len(j) / self.typesize >= BLOSC_MIN_BUFFERSIZE
            && !self.is_leftover(j);
        if split {
            self.typesize
        } else {
            1
        }
    }

    /// Byte shuffle only means something for elements wider than a byte, and
    /// wins over the bit flag (`blosc_c`/`blosc_d` test it first).
    fn byte_shuffled(&self) -> bool {
        self.flags & BLOSC_DOSHUFFLE != 0 && self.typesize > 1
    }

    fn bit_shuffled(&self) -> bool {
        !self.byte_shuffled() && self.flags & BLOSC_DOBITSHUFFLE != 0
    }
}

/// c-blosc `shuffle` (`inverse`: `unshuffle`) of one block: the byte
/// transpose of its whole elements, a ragged tail copied as it is.
#[cfg(feature = "blosc")]
fn blosc_shuffle_block<B: Byte>(typesize: usize, src: &[u8], dst: &mut [B], inverse: bool) {
    let n = src.len() / typesize;
    if inverse {
        untrans_byte_elem(src, dst, n, typesize);
    } else {
        trans_byte_elem(src, dst, n, typesize);
    }
    B::copy_in(&mut dst[n * typesize..], &src[n * typesize..]);
}

/// c-blosc `bitshuffle` (`inverse`: `bitunshuffle`) of one block. A block
/// whose element count is not a multiple of 8 is copied untransposed. C
/// leaves a ragged tail past the last whole element unwritten; it is copied
/// here.
#[cfg(feature = "blosc")]
fn blosc_bitshuffle_block<B: Byte>(
    typesize: usize,
    src: &[u8],
    dst: &mut [B],
    scratch: &mut BitshuffleScratch,
    inverse: bool,
) -> FormatResult<()> {
    let n = src.len() / typesize;
    if !n.is_multiple_of(8) {
        B::copy_in(dst, src);
        return Ok(());
    }
    let whole = n * typesize;
    if inverse {
        bitunshuffle_block_into(&src[..whole], scratch, dst, typesize)?;
    } else {
        bitshuffle_block_into(&src[..whole], scratch, dst, typesize)?;
    }
    B::copy_in(&mut dst[whole..], &src[whole..]);
    Ok(())
}

/// The room a stream of `neblock` bytes may take before the frame's room
/// left trims it.
#[cfg(feature = "blosc")]
fn blosc_maxout(compcode: u32, neblock: usize) -> usize {
    if compcode == BLOSC_SNAPPY {
        snap::raw::max_compress_len(neblock)
    } else {
        neblock
    }
}

/// The largest block whose buffers a thread keeps: the largest
/// [`blosc_blocksize`] makes, clevel 9 of a high-ratio codec. A larger block
/// is a foreign frame's, and keeping its buffers would leave that much
/// resident on every thread it passed through.
#[cfg(feature = "blosc")]
const BLOSC_MAX_KEPT_BLOCK: usize = 16 * 2 * BLOSC_L1;

/// The largest zstd workspace a thread keeps: a 512 KiB level-15 stream's,
/// the largest any clevel under 9 compresses, whatever its size on this
/// target. A context built per stream faults its whole workspace in; on 48
/// threads that made frames of those streams 2.6 times slower, and frames
/// of 1 MiB level-22 streams (18 MB workspaces) a fifth slower, where
/// keeping theirs left 1 GB resident.
#[cfg(all(feature = "blosc", feature = "zstd"))]
fn blosc_max_kept_zstd() -> usize {
    zstd_workspace(15, 512 * 1024)
}

/// The workspace a `rust_zstd::Compressor` sizes its context to for one
/// frame of `len` bytes at `level`: `ZSTD_estimateCCtxSize` of the
/// parameters it picks.
#[cfg(all(feature = "blosc", feature = "zstd"))]
fn zstd_workspace(level: i32, len: usize) -> usize {
    use rust_zstd::compress::{lazy::default_search_method, matchstate::needed_space, CParams};
    let cparams = CParams::for_level(level, len);
    needed_space(&cparams, default_search_method(&cparams), None, len as u64)
}

/// One thread's working memory for blosc blocks, kept from frame to frame:
/// each buffer is sized by the largest block it has served, never by a
/// frame. A pool worker serves every frame's blocks it is given from its
/// own.
#[cfg(feature = "blosc")]
#[derive(Default)]
struct BloscScratch {
    /// A block shuffled before it is compressed, or decoded before it is
    /// unshuffled.
    tmp: crate::format::defined::Room,
    bitshuffle: BitshuffleScratch,
    codecs: BloscCodecs,
    /// The pool's blocks a wave has no room for in the frame.
    #[cfg(feature = "parallel")]
    spill: Vec<u8>,
}

/// Each codec's reusable state.
#[cfg(feature = "blosc")]
#[derive(Default)]
struct BloscCodecs {
    /// zstd writes only into room for its worst case.
    #[cfg(feature = "zstd")]
    staging: Vec<u8>,
    /// BloscLZ's hash table.
    blosclz: Vec<u32>,
    lz4hc: lz4hc::Lz4HcState,
    snappy: Option<snap::raw::Encoder>,
    /// With the clevel it compresses at.
    #[cfg(feature = "deflate")]
    zlib: Option<(u32, flate2::Compress)>,
    #[cfg(feature = "deflate")]
    inflate: Option<zlib_rs::Inflate>,
    /// With the level it compresses at; never past [`blosc_max_kept_zstd`].
    #[cfg(feature = "zstd")]
    zstd: Option<(i32, rust_zstd::Compressor)>,
    #[cfg(feature = "zstd")]
    unzstd: Option<rust_zstd::Decompressor>,
}

#[cfg(feature = "blosc")]
thread_local! {
    static BLOSC_SCRATCH: std::cell::Cell<Option<Box<BloscScratch>>> =
        const { std::cell::Cell::new(None) };
}

/// Run `f` on this thread's [`BloscScratch`] for blocks of up to `block`
/// bytes.
#[cfg(feature = "blosc")]
fn with_blosc_scratch<R>(block: usize, f: impl FnOnce(&mut BloscScratch) -> R) -> R {
    with_blosc_scratch_or(block, &mut BloscScratch::default(), f)
}

/// [`with_blosc_scratch`], with `spare` serving a block larger than a
/// thread keeps, so that a caller reuses it across the chunks of a frame.
#[cfg(feature = "blosc")]
fn with_blosc_scratch_or<R>(
    block: usize,
    spare: &mut BloscScratch,
    f: impl FnOnce(&mut BloscScratch) -> R,
) -> R {
    if block > BLOSC_MAX_KEPT_BLOCK {
        return f(spare);
    }
    let mut scratch = BLOSC_SCRATCH.take().unwrap_or_default();
    let r = f(&mut scratch);
    BLOSC_SCRATCH.set(Some(scratch));
    r
}

/// The library whose codecs compress a frame's streams: their BloscLZ
/// differs, the streams' format does not.
#[cfg(feature = "blosc")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum BloscRelease {
    /// c-blosc 1.21.6, the blosc filter's.
    C1,
    /// c-blosc2 2.21.2, the Blosc2 filter's.
    C2,
}

/// One frame's `blosc_c` parameters.
#[cfg(feature = "blosc")]
#[derive(Clone, Copy)]
struct BloscParams {
    release: BloscRelease,
    frame: BloscFrame,
    clevel: u32,
    compcode: u32,
}

#[cfg(feature = "blosc")]
impl BloscParams {
    fn new(release: BloscRelease, frame: BloscFrame, clevel: u32, compcode: u32) -> Self {
        Self {
            release,
            frame,
            clevel,
            compcode,
        }
    }

    /// The longest frame compressing with these parameters writes: the
    /// MEMCPYED copy, or every block's bstart and streams at their maxout.
    fn max_frame_len(&self) -> usize {
        let f = self.frame;
        BLOSC_MAX_OVERHEAD
            + if f.flags & BLOSC_MEMCPYED != 0 {
                f.nbytes
            } else {
                (0..f.nblocks)
                    .map(|j| 4 + f.worst_case(self.compcode, j))
                    .sum()
            }
    }
}

#[cfg(feature = "blosc")]
impl BloscScratch {
    /// `blosc_c`: shuffle and compress block `j` into `dest`, the frame's
    /// room left, returning the bytes written or 0 when the block does not
    /// fit — the frame is then stored MEMCPYED.
    fn compress_block<B: Byte>(
        &mut self,
        p: &BloscParams,
        j: usize,
        src: &[u8],
        dest: &mut [B],
    ) -> FormatResult<usize> {
        let BloscScratch {
            tmp,
            bitshuffle,
            codecs,
            ..
        } = self;
        let frame = p.frame;
        let bsize = src.len();
        // SAFETY, for each shuffle: it stores to all `bsize` bytes of `tmp`.
        let src = if frame.byte_shuffled() {
            blosc_shuffle_block(frame.typesize, src, tmp.get(bsize)?, false);
            unsafe { tmp.written(bsize) }
        } else if frame.bit_shuffled() {
            blosc_bitshuffle_block(frame.typesize, src, tmp.get(bsize)?, bitshuffle, false)?;
            unsafe { tmp.written(bsize) }
        } else {
            src
        };
        let nsplits = frame.nsplits(j);
        let neblock = bsize / nsplits;
        let mut pos = 0usize;
        for split in src.chunks_exact(neblock).take(nsplits) {
            pos += 4;
            let mut maxout = blosc_maxout(p.compcode, neblock);
            if pos + maxout > dest.len() {
                if pos >= dest.len() {
                    return Ok(0);
                }
                maxout = dest.len() - pos;
            }
            let mut cbytes = codecs.compress(p, split, &mut dest[pos..pos + maxout])?;
            // A stream as long as its input reads back as raw bytes, so one
            // that did not shrink is stored raw.
            if cbytes == 0 || cbytes == neblock {
                if pos + neblock > dest.len() {
                    return Ok(0);
                }
                B::copy_in(&mut dest[pos..pos + neblock], split);
                cbytes = neblock;
            }
            B::copy_in(&mut dest[pos - 4..pos], &(cbytes as u32).to_le_bytes());
            pos += cbytes;
        }
        Ok(pos)
    }

    /// `blosc_d`: decode block `j` of the frame `src` into `dest`, which is
    /// exactly the block's length.
    fn decompress_block<B: Byte>(
        &mut self,
        frame: &BloscFrame,
        j: usize,
        src: &[u8],
        dest: &mut [B],
    ) -> FormatResult<()> {
        let BloscScratch {
            tmp,
            bitshuffle,
            codecs,
            ..
        } = self;
        let bad = |what: &str| FormatError::InvalidData(format!("blosc: block {j} {what}"));
        let bsize = dest.len();
        let nsplits = frame.nsplits(j);
        let neblock = bsize / nsplits;
        if neblock * nsplits != bsize {
            return Err(bad("is not a whole number of streams"));
        }
        let shuffled = frame.byte_shuffled() || frame.bit_shuffled();
        let pos = u32::from_le_bytes(src[16 + 4 * j..20 + 4 * j].try_into().unwrap()) as usize;
        let compformat = frame.flags >> 5;
        if shuffled {
            streams(codecs, compformat, j, src, pos, tmp.get(bsize)?, neblock)?;
        } else {
            streams(codecs, compformat, j, src, pos, dest, neblock)?;
        }
        /// `blosc_d`'s streams of block `j`, from `pos` in the frame `src`,
        /// into `target`, `neblock` bytes each.
        fn streams<B: Byte>(
            codecs: &mut BloscCodecs,
            compformat: u8,
            j: usize,
            src: &[u8],
            mut pos: usize,
            target: &mut [B],
            neblock: usize,
        ) -> FormatResult<()> {
            let bad = |what: &str| FormatError::InvalidData(format!("blosc: block {j} {what}"));
            for part in target.chunks_exact_mut(neblock) {
                let csize = src
                    .get(pos..pos + 4)
                    .ok_or_else(|| bad("runs past the frame"))?;
                let csize = i32::from_le_bytes(csize.try_into().unwrap());
                let csize =
                    usize::try_from(csize).map_err(|_| bad("has a negative stream length"))?;
                pos += 4;
                let stream = src
                    .get(pos..pos + csize)
                    .ok_or_else(|| bad("runs past the frame"))?;
                if csize == neblock {
                    B::copy_in(part, stream);
                } else {
                    codecs.decompress(compformat, stream, part)?;
                }
                pos += csize;
            }
            Ok(())
        }
        // SAFETY: the streams stored to all `bsize` bytes of `tmp`.
        if frame.byte_shuffled() {
            blosc_shuffle_block(frame.typesize, unsafe { tmp.written(bsize) }, dest, true);
        } else if frame.bit_shuffled() {
            let tmp = unsafe { tmp.written(bsize) };
            blosc_bitshuffle_block(frame.typesize, tmp, dest, bitshuffle, true)?;
        }
        Ok(())
    }

    /// Decode the one stream of a frame rust-hdf5 0.7.8 wrote into `dest`,
    /// its nbytes long, unshuffling it as 0.7.8's `unshuffle` did.
    fn decompress_078<B: Byte>(
        &mut self,
        frame: &BloscFrame,
        compformat: u8,
        stream: &[u8],
        dest: &mut [B],
    ) -> FormatResult<()> {
        let BloscScratch { tmp, codecs, .. } = self;
        if !frame.byte_shuffled() {
            return codecs.decompress(compformat, stream, dest);
        }
        let n = dest.len();
        codecs.decompress(compformat, stream, tmp.get(n)?)?;
        // SAFETY: `decompress` fails unless it stored to all `n` bytes.
        blosc_shuffle_block(frame.typesize, unsafe { tmp.written(n) }, dest, true);
        Ok(())
    }
}

#[cfg(feature = "blosc")]
impl BloscCodecs {
    /// Compress one stream into `dst`, returning its length, or 0 when it
    /// does not fit — c-blosc's `*_wrap_compress` with `maxout = dst.len()`.
    fn compress<B: Byte>(
        &mut self,
        p: &BloscParams,
        src: &[u8],
        dst: &mut [B],
    ) -> FormatResult<usize> {
        match p.compcode {
            BLOSC_BLOSCLZ => {
                let version = match p.release {
                    BloscRelease::C1 => blosclz::Version::V251 {
                        split: p.frame.flags & BLOSC_DONT_SPLIT == 0,
                    },
                    BloscRelease::C2 => blosclz::Version::V253,
                };
                Ok(blosclz::compress(
                    version,
                    p.clevel,
                    src,
                    dst,
                    &mut self.blosclz,
                ))
            }
            BLOSC_LZ4HC => Ok(lz4hc::compress(p.clevel, src, dst, &mut self.lz4hc)),
            BLOSC_LZ4 => {
                // get_accel; c-blosc2's lz4_wrap_compress sets it back to 1.
                let accel = match p.release {
                    BloscRelease::C1 => 10 - p.clevel,
                    BloscRelease::C2 => 1,
                };
                Ok(lz4::compress(accel, src, dst))
            }
            // Like snappy-c, refuses a destination short of the worst case.
            BLOSC_SNAPPY => Ok(self
                .snappy
                .get_or_insert_with(snap::raw::Encoder::new)
                .compress(src, B::init(dst))
                .unwrap_or(0)),
            #[cfg(feature = "deflate")]
            BLOSC_ZLIB => {
                use flate2::{Compress, Compression, FlushCompress, Status};
                let z = match &mut self.zlib {
                    Some((clevel, z)) if *clevel == p.clevel => z,
                    slot => {
                        let z = Compress::new(Compression::new(p.clevel), true);
                        &mut slot.insert((p.clevel, z)).1
                    }
                };
                z.reset();
                match z.compress(src, B::init(dst), FlushCompress::Finish) {
                    Ok(Status::StreamEnd) => Ok(z.total_out() as usize),
                    _ => Ok(0),
                }
            }
            #[cfg(feature = "zstd")]
            BLOSC_ZSTD => {
                // zstd_wrap_compress; its level-8 adjustment tests the already
                // mapped (odd) level and never applies.
                let level = if p.clevel < 9 {
                    p.clevel as i32 * 2 - 1
                } else {
                    22
                };
                let opts = rust_zstd::CompressOptions {
                    level,
                    ..Default::default()
                };
                let mut fresh;
                let z = if zstd_workspace(level, src.len()) > blosc_max_kept_zstd() {
                    fresh = rust_zstd::Compressor::new(opts);
                    &mut fresh
                } else {
                    match &mut self.zstd {
                        Some((l, z)) if *l == level => z,
                        slot => &mut slot.insert((level, rust_zstd::Compressor::new(opts))).1,
                    }
                };
                self.staging.clear();
                zstd_compress(z, src, &mut self.staging)?;
                let n = self.staging.len();
                Ok(dst.get_mut(..n).map_or(0, |d| {
                    B::copy_in(d, &self.staging);
                    n
                }))
            }
            other => blosc_compformat(other).map(|_| 0),
        }
    }

    /// Decode one stream into all of `dst` — c-blosc's `*_wrap_decompress`
    /// with `maxout = dst.len()`, which `blosc_d` requires to come out full.
    fn decompress<B: Byte>(
        &mut self,
        compformat: u8,
        src: &[u8],
        dst: &mut [B],
    ) -> FormatResult<()> {
        let bad = |codec: &str, e: &dyn std::fmt::Display| {
            FormatError::InvalidData(format!("blosc {codec} decompress: {e}"))
        };
        let n = match compformat {
            BLOSC_BLOSCLZ_FORMAT => {
                blosclz_decompress(src, dst).ok_or_else(|| bad("blosclz", &"corrupt stream"))?
            }
            BLOSC_LZ4_FORMAT => lz4::decompress_safe(src, dst)
                .map_err(|at| bad("lz4", &format!("corrupt stream at its byte {at}")))?,
            BLOSC_SNAPPY_FORMAT => snap::raw::Decoder::new()
                .decompress(src, B::init(dst))
                .map_err(|e| bad("snappy", &e))?,
            #[cfg(feature = "deflate")]
            BLOSC_ZLIB_FORMAT => {
                let inflate = self
                    .inflate
                    .get_or_insert_with(|| zlib_rs::Inflate::new(true, 15));
                inflate_zlib_into(inflate, src, dst)?
            }
            #[cfg(feature = "zstd")]
            BLOSC_ZSTD_FORMAT => {
                let zstd = self.unzstd.get_or_insert_with(rust_zstd::Decompressor::new);
                zstd_decompress_into(zstd, src, B::init(dst))?
            }
            #[cfg(not(feature = "deflate"))]
            BLOSC_ZLIB_FORMAT => {
                return Err(FormatError::UnsupportedFeature(
                    "blosc zlib sub-codec requires the 'deflate' feature".into(),
                ))
            }
            #[cfg(not(feature = "zstd"))]
            BLOSC_ZSTD_FORMAT => {
                return Err(FormatError::UnsupportedFeature(
                    "blosc zstd sub-codec requires the 'zstd' feature".into(),
                ))
            }
            other => {
                return Err(FormatError::UnsupportedFeature(format!(
                    "blosc compressor format {other}"
                )))
            }
        };
        if n != dst.len() {
            return Err(FormatError::InvalidData(format!(
                "blosc: a stream decoded to {n} bytes, its block holds {}",
                dst.len()
            )));
        }
        Ok(())
    }
}

/// The blosc filter's compress (blosc_filter.c): `blosc_compress_ctx` with
/// room for the chunk's size alone, so a frame that does not shrink the
/// chunk fails it. C fails a mandatory one's write, a defect not copied: it
/// stores the MEMCPYED copy. The room shapes the frame, as Snappy refuses a
/// stream short of its worst case, so it is C's whatever `out` holds: a
/// shorter `out` takes the frame compressed apart.
#[cfg(feature = "blosc")]
fn blosc_filter_compress_into<B: Byte>(
    data: &[u8],
    filter: &Filter,
    out: &mut [B],
) -> FormatResult<usize> {
    let room = data.len();
    if out.len() < room {
        let frame = blosc_compress(data, filter)?;
        let available = out.len();
        let dst = out
            .get_mut(..frame.len())
            .ok_or(FormatError::BufferTooShort {
                needed: frame.len(),
                available,
            })?;
        B::copy_in(dst, &frame);
        return Ok(frame.len());
    }
    let mut p = BloscCompress::of(filter).params(data.len())?;
    match blosc_compress_frame_into(p, BloscThreads::Pool, data, &mut out[..room]) {
        Err(FormatError::BufferTooShort { .. }) if filter.flags & FLAG_OPTIONAL == 0 => {
            p.frame.flags |= BLOSC_MEMCPYED;
            blosc_compress_frame_into(p, BloscThreads::Pool, data, out)
        }
        r => r,
    }
}

#[cfg(feature = "blosc")]
fn blosc_compress(data: &[u8], filter: &Filter) -> FormatResult<Vec<u8>> {
    let mut out = Vec::new();
    // SAFETY: the frame's header, bstarts and streams are stored to up to
    // the length it returns, each stream's by the codec that reports it.
    unsafe {
        append_defined(&mut out, data.len() + BLOSC_MAX_OVERHEAD, |w| {
            blosc_filter_compress_into(data, filter, w)
        })
    }?;
    Ok(out)
}

/// What `blosc_compress_ctx` is given besides its buffers.
#[cfg(feature = "blosc")]
struct BloscCompress {
    clevel: u32,
    doshuffle: u32,
    typesize: usize,
    compcode: u32,
    /// `blocksize`: 0 lets the frame choose it.
    forced_blocksize: usize,
}

#[cfg(feature = "blosc")]
impl BloscCompress {
    /// The blosc filter's: slot 2 is the type size; clevel, shuffle and
    /// compressor are optional, and so is the forced block size in slot 7,
    /// which this crate's [`FilterPipeline::blosc_with_blocksize`] writes
    /// and blosc_filter.c, reading up to slot 6, never sees.
    fn of(filter: &Filter) -> Self {
        let cd = &filter.cd_values;
        Self {
            clevel: cd.get(4).copied().unwrap_or(5),
            doshuffle: cd.get(5).copied().unwrap_or(1),
            typesize: cd.get(2).copied().unwrap_or(1) as usize,
            compcode: cd.get(6).copied().unwrap_or(BLOSC_BLOSCLZ),
            forced_blocksize: cd.get(7).copied().unwrap_or(0) as usize,
        }
    }

    /// The frame `blosc_compress_ctx` lays out for `nbytes` bytes, or why
    /// it refuses these parameters.
    fn params(&self, nbytes: usize) -> FormatResult<BloscParams> {
        let Self {
            clevel,
            doshuffle,
            typesize,
            compcode,
            forced_blocksize,
        } = *self;
        let compformat = blosc_compformat(compcode)?;
        let bad = |what: String| FormatError::InvalidData(format!("blosc compress: {what}"));
        if clevel > 9 {
            return Err(bad(format!("clevel {clevel} is not 0..9")));
        }
        if doshuffle > 2 {
            return Err(bad(format!("shuffle {doshuffle} is not 0, 1 or 2")));
        }
        if typesize == 0 {
            return Err(bad("typesize 0".into()));
        }
        if nbytes > BLOSC_MAX_BUFFERSIZE {
            return Err(bad(format!("{nbytes} bytes exceed BLOSC_MAX_BUFFERSIZE")));
        }
        // A wider type is compressed as a stream of bytes.
        let typesize = if typesize > BLOSC_MAX_TYPESIZE {
            1
        } else {
            typesize
        };
        let blocksize = blosc_blocksize(compcode, clevel, typesize, nbytes, forced_blocksize);
        let mut flags = compformat << 5;
        if clevel == 0 || nbytes < BLOSC_MIN_BUFFERSIZE {
            flags |= BLOSC_MEMCPYED;
        }
        flags |= match doshuffle {
            1 => BLOSC_DOSHUFFLE,
            2 => BLOSC_DOBITSHUFFLE,
            _ => 0,
        };
        if !blosc_split_block(compcode, typesize, blocksize) {
            flags |= BLOSC_DONT_SPLIT;
        }
        let frame = BloscFrame::new(flags, typesize, nbytes, blocksize);
        Ok(BloscParams::new(BloscRelease::C1, frame, clevel, compcode))
    }
}

/// c-blosc 1.x's `blosc_compress_ctx`, the block size computed: `src` as a
/// blosc frame of at most `destsize` bytes, its blocks on the calling thread
/// for one `numinternalthreads` and, under the `parallel` feature, split
/// over at most that many of the crate's pool threads for more. Where C
/// returns 0, the frame fitting nowhere in `destsize`, this is an error, as
/// are bad parameters and 0 threads. The MEMCPYED copy fits `src.len()` + 16.
///
/// The blosc filter offers c-blosc only the chunk's size, so a frame that
/// does not shrink the chunk fails the filter. A caller that gives C its
/// room for the copy, as areaDetector's NDPluginCodec does, calls this.
#[cfg(feature = "blosc")]
pub fn blosc_compress_ctx(
    clevel: u32,
    shuffle: BloscShuffle,
    typesize: usize,
    src: &[u8],
    destsize: usize,
    compressor: BloscCompressor,
    numinternalthreads: usize,
) -> crate::Result<Vec<u8>> {
    BloscCompressCtx {
        clevel,
        shuffle,
        typesize,
        compressor,
        blocksize: 0,
        numinternalthreads,
    }
    .compress(src, destsize)
}

/// The arguments of c-blosc 1.x's `blosc_compress_ctx` besides its buffers,
/// `blocksize` included, which [`blosc_compress_ctx`] leaves 0.
#[cfg(feature = "blosc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BloscCompressCtx {
    pub clevel: u32,
    pub shuffle: BloscShuffle,
    pub typesize: usize,
    pub compressor: BloscCompressor,
    /// 0 chooses the block size as [`blosc_compress_ctx`] does; any other is
    /// clamped to 128 B up to `BLOSC_MAX_BLOCKSIZE`, then enlarged for a
    /// codec that splits its blocks, cut to the buffer and rounded down to
    /// whole elements, as `compute_blocksize` treats a forced size
    /// (blosc.c:978-1059, c-blosc 1.21.6).
    pub blocksize: usize,
    pub numinternalthreads: usize,
}

#[cfg(feature = "blosc")]
impl BloscCompressCtx {
    /// `blosc_compress_ctx`: `src` as a frame of at most `destsize` bytes,
    /// with the errors [`blosc_compress_ctx`] returns.
    pub fn compress(&self, src: &[u8], destsize: usize) -> crate::Result<Vec<u8>> {
        let threads = BloscThreads::ctx(self.numinternalthreads)?;
        let p = BloscCompress {
            clevel: self.clevel,
            doshuffle: self.shuffle as u32,
            typesize: self.typesize,
            compcode: self.compressor as u32,
            forced_blocksize: self.blocksize,
        }
        .params(src.len())?;
        let mut out = Vec::new();
        // SAFETY: the frame's header, bstarts and streams are stored to up to
        // the length it returns, each stream's by the codec that reports it.
        unsafe {
            append_defined(&mut out, destsize.min(p.max_frame_len()), |w| {
                blosc_compress_frame_into(p, threads, src, w)
            })
        }?;
        Ok(out)
    }
}

/// c-blosc 1.x's `blosc_decompress_ctx`, `destsize` being `dest.len()`: the
/// frame `src` decoded into the front of `dest`, its blocks run as
/// [`blosc_compress_ctx`] runs them, returning its nbytes. Where C returns
/// a negative count, a frame it cannot read or nbytes past `destsize`, this
/// is an error, as are 0 threads.
#[cfg(feature = "blosc")]
pub fn blosc_decompress_ctx(
    src: &[u8],
    dest: &mut [u8],
    numinternalthreads: usize,
) -> crate::Result<usize> {
    let threads = BloscThreads::ctx(numinternalthreads)?;
    Ok(blosc_decompress_into(src, &[], dest, threads)?)
}

/// `blosc_compress_ctx` into `out` (its `destsize` is `out.len()`),
/// returning the frame's length. Where C returns 0 — the frame, compressed
/// or MEMCPYED, does not fit — this is an error; `nbytes` + 16 always fits.
#[cfg(all(feature = "blosc", test))]
fn blosc_compress_into<B: Byte>(
    data: &[u8],
    filter: &Filter,
    out: &mut [B],
) -> FormatResult<usize> {
    let p = BloscCompress::of(filter).params(data.len())?;
    blosc_compress_frame_into(p, BloscThreads::Pool, data, out)
}

/// [`blosc_filter_compress_into`] of the frame `p` lays out.
#[cfg(feature = "blosc")]
fn blosc_compress_frame_into<B: Byte>(
    p: BloscParams,
    threads: BloscThreads,
    data: &[u8],
    out: &mut [B],
) -> FormatResult<usize> {
    let frame = p.frame;
    let (nbytes, mut flags) = (frame.nbytes, frame.flags);

    let too_short = FormatError::BufferTooShort {
        needed: nbytes + BLOSC_MAX_OVERHEAD,
        available: out.len(),
    };
    // C writes the header unchecked; a destination short of it is refused.
    if out.len() < BLOSC_MAX_OVERHEAD {
        return Err(too_short);
    }
    let mut ntbytes = 0;
    if flags & BLOSC_MEMCPYED == 0 {
        ntbytes = blosc_compress_blocks(p, threads, data, out)?;
        if ntbytes == 0 {
            flags |= BLOSC_MEMCPYED;
        }
    }
    if flags & BLOSC_MEMCPYED != 0 {
        let body = out
            .get_mut(BLOSC_MAX_OVERHEAD..BLOSC_MAX_OVERHEAD + nbytes)
            .ok_or(too_short)?;
        B::copy_in(body, data);
        ntbytes = BLOSC_MAX_OVERHEAD + nbytes;
    }
    B::copy_in(
        &mut out[..4],
        &[
            BLOSC_VERSION_FORMAT,
            BLOSC_CODEC_VERSION_FORMAT,
            flags,
            frame.typesize as u8,
        ],
    );
    B::copy_in(&mut out[4..8], &(nbytes as u32).to_le_bytes());
    B::copy_in(&mut out[8..12], &(frame.blocksize as u32).to_le_bytes());
    B::copy_in(&mut out[12..16], &(ntbytes as u32).to_le_bytes());
    Ok(ntbytes)
}

/// `serial_blosc` compressing: bstarts and every block into `out`,
/// returning the frame's length, or 0 when it does not fit in `out`.
#[cfg(feature = "blosc")]
fn blosc_compress_blocks<B: Byte>(
    p: BloscParams,
    threads: BloscThreads,
    data: &[u8],
    out: &mut [B],
) -> FormatResult<usize> {
    let frame = p.frame;
    let ntbytes = BLOSC_MAX_OVERHEAD + 4 * frame.nblocks;
    if ntbytes > out.len() {
        return Ok(0);
    }
    let (first, ntbytes) = match threads.pool_tasks(&frame, BLOSC_POOL_MIN_ENCODE) {
        #[cfg(feature = "parallel")]
        Some(tasks) => blosc_compress_pooled(&p, tasks, data, out, ntbytes)?,
        _ => (0, ntbytes),
    };
    blosc_compress_serial(&p, data, out, first, ntbytes)
}

/// The blocks from `first` on, one after another into `out` from `ntbytes`:
/// the frame's length, or 0 when it does not fit.
#[cfg(feature = "blosc")]
fn blosc_compress_serial<B: Byte>(
    p: &BloscParams,
    data: &[u8],
    out: &mut [B],
    first: usize,
    mut ntbytes: usize,
) -> FormatResult<usize> {
    let frame = p.frame;
    with_blosc_scratch(frame.blocksize, |scratch| {
        for j in first..frame.nblocks {
            let at = BLOSC_MAX_OVERHEAD + 4 * j;
            B::copy_in(&mut out[at..at + 4], &(ntbytes as u32).to_le_bytes());
            let block = frame.block_of(data, j);
            let cbytes = scratch.compress_block(p, j, block, &mut out[ntbytes..])?;
            if cbytes == 0 {
                return Ok(0);
            }
            ntbytes += cbytes;
        }
        Ok(ntbytes)
    })
}

/// The most blocks of a wave that compress into a thread's
/// [`BloscScratch::spill`] instead of `out`. The room left falls short of a
/// frame's worst case by its bstarts and stream lengths, about 4 bytes a
/// stream: a block or two for most frames, a few at 64 MiB. Snappy's worst
/// case is a sixth over its input, and the wave after its spill is wide.
#[cfg(all(feature = "blosc", feature = "parallel"))]
const BLOSC_SPILL_BLOCKS: usize = 4;

/// The pool's share of [`blosc_compress_blocks`], in waves: as many blocks
/// as the room left in `out` holds at a full block's worst case, which a
/// leftover block's never exceeds, and up to [`BLOSC_SPILL_BLOCKS`] more in
/// the spill. Each block compresses into its own such room, then the wave
/// slides down to `ntbytes` in block order. A block given its worst case
/// compresses to what the serial loop writes wherever the room left holds
/// that worst case: no block from `out` lands past the room it had, and a
/// spilled block is placed only where it would not be trimmed. A wave runs
/// as at most `tasks` pool tasks. Returns the first block left to the
/// serial loop and where it starts.
#[cfg(all(feature = "blosc", feature = "parallel"))]
fn blosc_compress_pooled<B: Byte>(
    p: &BloscParams,
    tasks: usize,
    data: &[u8],
    out: &mut [B],
    mut ntbytes: usize,
) -> FormatResult<(usize, usize)> {
    use rayon::prelude::*;
    let frame = p.frame;
    let room = frame.worst_case(p.compcode, 0);
    let pooled = crate::parallel::install(|| {
        // A wave that fails drops the spill with it.
        let mut spill = with_blosc_scratch(frame.blocksize, |s| std::mem::take(&mut s.spill));
        let mut j = 0;
        'waves: loop {
            let n = ((out.len() - ntbytes) / room).min(frame.nblocks - j);
            if n == 0 {
                break;
            }
            let spilled = (frame.nblocks - j - n).min(BLOSC_SPILL_BLOCKS);
            if spill.len() < spilled * room {
                crate::format::alloc::resize(&mut spill, spilled * room, 0)?;
            }
            let base = ntbytes;
            let (head, tail) = out.split_at_mut(base);
            // SAFETY: a block's compress stores only initialized bytes.
            let spill_room = unsafe { B::room(&mut spill[..spilled * room]) };
            // Until the slide, a block's bstart holds its length.
            head[BLOSC_MAX_OVERHEAD + 4 * j..][..4 * (n + spilled)]
                .par_chunks_mut(4)
                .zip(
                    tail[..n * room]
                        .par_chunks_mut(room)
                        .chain(spill_room.par_chunks_mut(room)),
                )
                .enumerate()
                .with_min_len((n + spilled).div_ceil(tasks))
                .try_for_each(|(k, (start, dest))| -> FormatResult<()> {
                    let block = frame.block_of(data, j + k);
                    let cbytes = with_blosc_scratch(frame.blocksize, |scratch| {
                        scratch.compress_block(p, j + k, block, dest)
                    })?;
                    B::copy_in(start, &(cbytes as u32).to_le_bytes());
                    Ok(())
                })?;
            for k in 0..n + spilled {
                let at = BLOSC_MAX_OVERHEAD + 4 * (j + k);
                // SAFETY: the wave stored every one of its bstarts.
                let start = unsafe { B::written(&out[at..at + 4]) };
                let cbytes = u32::from_le_bytes(start.try_into().unwrap()) as usize;
                if k < n {
                    let from = base + k * room;
                    out.copy_within(from..from + cbytes, ntbytes);
                } else if ntbytes + room <= out.len() {
                    let from = (k - n) * room;
                    B::copy_in(
                        &mut out[ntbytes..ntbytes + cbytes],
                        &spill[from..from + cbytes],
                    );
                } else {
                    j += k;
                    break 'waves;
                }
                B::copy_in(&mut out[at..at + 4], &(ntbytes as u32).to_le_bytes());
                ntbytes += cbytes;
            }
            j += n + spilled;
        }
        with_blosc_scratch(frame.blocksize, |s| s.spill = spill);
        Ok((j, ntbytes))
    });
    pooled.unwrap_or(Ok((0, ntbytes)))
}

/// A stored blosc chunk, as [`blosc_frame`] reads its header.
#[cfg(feature = "blosc")]
enum BloscStored {
    /// A c-blosc 1.x frame.
    Frame(BloscFrame),
    /// What rust-hdf5 0.7.8 wrote: the header, with `blocksize` == `nbytes`
    /// and no flag but DOSHUFFLE, then one stream over the whole input,
    /// byte-shuffled under that flag, of the codec in `cd_values[6]` (LZ4
    /// when absent) — no bstarts. It is read, never written.
    Legacy078 { frame: BloscFrame, compformat: u8 },
}

#[cfg(feature = "blosc")]
impl BloscStored {
    fn frame(&self) -> &BloscFrame {
        match self {
            BloscStored::Frame(frame) | BloscStored::Legacy078 { frame, .. } => frame,
        }
    }
}

/// The header of the frame `src` (`blosc_cbuffer_sizes`), checked against
/// the bytes it claims: a MEMCPYED body, or the bstarts table. `cd_values`
/// complete the header of a frame rust-hdf5 0.7.8 wrote.
#[cfg(feature = "blosc")]
fn blosc_frame(src: &[u8], cd_values: &[u32]) -> FormatResult<BloscStored> {
    let bad = |what: &str| FormatError::InvalidData(format!("blosc: {what}"));
    if src.len() < BLOSC_MAX_OVERHEAD {
        return Err(bad("header too short"));
    }
    let word = |at: usize| u32::from_le_bytes(src[at..at + 4].try_into().unwrap()) as usize;
    let (flags, typesize, nbytes, blocksize) = (src[2], src[3] as usize, word(4), word(8));
    if nbytes > BLOSC_MAX_BUFFERSIZE {
        return Err(bad("nbytes exceeds BLOSC_MAX_BUFFERSIZE"));
    }
    // A c-blosc frame of one block (blocksize == nbytes) starts it at 20,
    // past the header and its one bstarts entry; a 0.7.8 stream never opens
    // with those four bytes: BloscLZ sets bit 5 of its first, LZ4 would name
    // offset 0, zlib opens 0x78, zstd with its magic, and Snappy only for a
    // 20-byte input opening with two one-byte literals, which snap merges.
    // The empty stream 0.7.8 wrote for a BloscLZ input under 16 bytes
    // decodes short of its nbytes and fails.
    let legacy = src[..2] == [BLOSC_VERSION_FORMAT, BLOSC_CODEC_VERSION_FORMAT]
        && flags & !BLOSC_DOSHUFFLE == 0
        && nbytes > 0
        && blocksize == nbytes
        && word(12) == src.len()
        && (src.len() < BLOSC_MAX_OVERHEAD + 4 || word(16) != BLOSC_MAX_OVERHEAD + 4);
    if legacy {
        // 0.7.8 shuffled by cd_values[2] and kept only its low byte here.
        let typesize = cd_values.get(2).map_or(typesize, |&t| t as usize);
        return Ok(BloscStored::Legacy078 {
            frame: BloscFrame::new(flags, typesize, nbytes, blocksize),
            compformat: blosc_compformat(cd_values.get(6).copied().unwrap_or(BLOSC_LZ4))?,
        });
    }
    if flags & BLOSC_MEMCPYED != 0 || nbytes == 0 {
        if flags & BLOSC_MEMCPYED != 0 && src.len() < BLOSC_MAX_OVERHEAD + nbytes {
            return Err(bad("memcpy frame shorter than its nbytes"));
        }
        // nothing to decode block by block
        return Ok(BloscStored::Frame(BloscFrame {
            flags,
            typesize,
            nbytes,
            blocksize,
            nblocks: 0,
        }));
    }
    if blocksize == 0 || typesize == 0 {
        return Err(bad("zero blocksize or typesize"));
    }
    let frame = BloscFrame::new(flags, typesize, nbytes, blocksize);
    if crate::format::bytes::bytes_at(src, BLOSC_MAX_OVERHEAD, frame.nblocks.saturating_mul(4))
        .is_err()
    {
        return Err(bad("bstarts run past the frame"));
    }
    Ok(BloscStored::Frame(frame))
}

/// `blosc_decompress` straight into `out`, returning the frame's
/// uncompressed length; a frame whose nbytes `out` cannot hold fails, as
/// `blosc_decompress_ctx` refuses a short `destsize`.
#[cfg(feature = "blosc")]
fn blosc_decompress_into<B: Byte>(
    src: &[u8],
    cd_values: &[u32],
    out: &mut [B],
    threads: BloscThreads,
) -> FormatResult<usize> {
    let stored = blosc_frame(src, cd_values)?;
    let frame = stored.frame();
    if frame.nbytes > out.len() {
        return Err(past_limit("blosc", out.len()));
    }
    let out = &mut out[..frame.nbytes];
    if let BloscStored::Legacy078 { frame, compformat } = &stored {
        let stream = &src[BLOSC_MAX_OVERHEAD..];
        with_blosc_scratch(frame.nbytes, |s| {
            s.decompress_078(frame, *compformat, stream, out)
        })?;
        return Ok(frame.nbytes);
    }
    if frame.flags & BLOSC_MEMCPYED != 0 {
        B::copy_in(
            out,
            &src[BLOSC_MAX_OVERHEAD..BLOSC_MAX_OVERHEAD + frame.nbytes],
        );
        return Ok(frame.nbytes);
    }
    let first = match threads.pool_tasks(frame, BLOSC_POOL_MIN_DECODE) {
        #[cfg(feature = "parallel")]
        Some(tasks) => blosc_decompress_pooled(frame, tasks, src, out)?,
        _ => 0,
    };
    // A header's blocksize past nbytes makes one short block.
    with_blosc_scratch(frame.blocksize.min(frame.nbytes), |scratch| {
        for j in first..frame.nblocks {
            let lo = j * frame.blocksize;
            scratch.decompress_block(frame, j, src, &mut out[lo..lo + frame.block_len(j)])?;
        }
        Ok(frame.nbytes)
    })
}

/// The pool's share of [`blosc_decompress_into`]: every block of the frame,
/// `out`, decoded in place, as at most `tasks` pool tasks. Returns the first
/// block left to the serial loop.
#[cfg(all(feature = "blosc", feature = "parallel"))]
fn blosc_decompress_pooled<B: Byte>(
    frame: &BloscFrame,
    tasks: usize,
    src: &[u8],
    out: &mut [B],
) -> FormatResult<usize> {
    use rayon::prelude::*;
    let pooled = crate::parallel::install(|| {
        out.par_chunks_mut(frame.blocksize)
            .enumerate()
            .with_min_len(frame.nblocks.div_ceil(tasks))
            .try_for_each(|(j, dest)| {
                with_blosc_scratch(frame.blocksize, |scratch| {
                    scratch.decompress_block(frame, j, src, dest)
                })
            })
    });
    match pooled {
        Some(decoded) => decoded.map(|()| frame.nblocks),
        None => Ok(0),
    }
}

/// `blosc_decompress` into a buffer of the length the header records, which
/// may be at most `limit`.
#[cfg(feature = "blosc")]
fn blosc_decompress(data: &[u8], cd_values: &[u32], limit: usize) -> FormatResult<Vec<u8>> {
    let nbytes = blosc_frame(data, cd_values)?.frame().nbytes;
    if nbytes > limit {
        return Err(past_limit("blosc", limit));
    }
    let mut out = Vec::new();
    // SAFETY: every block is stored to whole, by a copy or by a decoder
    // whose count must equal the block's length.
    unsafe {
        append_defined(&mut out, nbytes, |w| {
            blosc_decompress_into(data, cd_values, w, BloscThreads::Pool)
        })
    }?;
    Ok(out)
}

// =========================================================================
// BloscLZ decoding (blosclz.c), one stream format for every c-blosc release
// =========================================================================

#[cfg(feature = "blosc")]
const BLOSCLZ_MAX_DISTANCE: usize = 8191;

/// For a period `p` below 16, the largest multiple of it in 16.
#[cfg(feature = "blosc")]
const BLOSCLZ_STEP: [usize; 16] = {
    let mut t = [0; 16];
    let mut p = 1;
    while p < 16 {
        t[p] = 16 - 16 % p;
        p += 1;
    }
    t
};

/// For a period `p` below 16, where in it each of 16 bytes falls.
#[cfg(feature = "blosc")]
const BLOSCLZ_PHASE: [[u8; 16]; 16] = {
    let mut t = [[0; 16]; 16];
    let mut p = 1;
    while p < 16 {
        let mut i = 0;
        while i < 16 {
            t[p][i] = (i % p) as u8;
            i += 1;
        }
        p += 1;
    }
    t
};

/// `s`, 1 to 15 bytes, repeated to fill 16.
#[cfg(feature = "blosc")]
#[inline(always)]
fn said_over(s: &[u8]) -> [u8; 16] {
    let twice = |v: u64| (u128::from(v) * (1 + (1 << 64))).to_ne_bytes();
    match *s {
        [a] => [a; 16],
        [a, b] => twice(u64::from(u16::from_ne_bytes([a, b])) * 0x0001_0001_0001_0001),
        [a, b, c, d] => {
            let x = u64::from(u32::from_ne_bytes([a, b, c, d]));
            twice(x | x << 32)
        }
        [a, b, c, d, e, f, g, h] => twice(u64::from_ne_bytes([a, b, c, d, e, f, g, h])),
        _ => {
            let phase = &BLOSCLZ_PHASE[s.len()];
            std::array::from_fn(|i| s[phase[i] as usize])
        }
    }
}

/// `blosclz_decompress(input, length, output, maxout = output.len())`: the
/// bytes written, or `None` where C returns 0.
#[cfg(feature = "blosc")]
fn blosclz_decompress<B: Byte>(input: &[u8], output: &mut [B]) -> Option<usize> {
    let mut ip = 0usize;
    let mut op = 0usize;
    // the first byte is a literal run, its top bits the BloscLZ marker
    let mut ctrl = (*input.first()? & 31) as usize;
    ip += 1;
    loop {
        if ctrl >= 32 {
            // C reads no byte of a match without another after it
            let mut len = (ctrl >> 5) - 1;
            let ofs = (ctrl & 31) << 8;
            if len == 7 - 1 {
                loop {
                    if ip + 1 >= input.len() {
                        return None;
                    }
                    let code = input[ip] as usize;
                    ip += 1;
                    len = len.saturating_add(code);
                    if code != 255 {
                        break;
                    }
                }
            } else if ip + 1 >= input.len() {
                return None;
            }
            let code = input[ip] as usize;
            ip += 1;
            // distance back to the byte before the match source
            let mut back = ofs + code;
            if code == 255 && ofs == 31 << 8 {
                // match from a 16-bit distance
                if ip + 1 >= input.len() {
                    return None;
                }
                back = ((input[ip] as usize) << 8) + input[ip + 1] as usize + BLOSCLZ_MAX_DISTANCE;
                ip += 2;
            }
            let len = len.saturating_add(3);
            if len > output.len() - op || back + 1 > op {
                return None;
            }
            // C stops before copying a match that ends the stream
            if ip >= input.len() {
                return Some(op);
            }
            let from = op - back - 1;
            let period = back + 1;
            let end = op + len;
            if period >= len && len <= 16 && output.len() - op >= 16 {
                // what follows stores over its bytes past `end`
                output.copy_within(from..from + 16, op);
            } else if period < len && period < 16 && output.len() - end >= 16 {
                // the period repeated to fill 16 bytes, stored `step` apart
                // so that no store reads another; the last passes `end`
                // SAFETY: every byte before `op` has been stored to.
                let pat = said_over(unsafe { B::written(&output[from..op]) });
                let step = BLOSCLZ_STEP[period];
                let mut at = op;
                loop {
                    B::copy_in(&mut output[at..at + 16], &pat);
                    at += step;
                    if at >= end {
                        break;
                    }
                }
            } else if period >= len {
                output.copy_within(from..from + len, op);
            } else {
                // overlapping: the source repeats with `period`; copy whole
                // repeats of what is already written, doubling each time
                let mut done = 0;
                while done < len {
                    let n = (len - done).min(period + done);
                    output.copy_within(from..from + n, op + done);
                    done += n;
                }
            }
            op += len;
        } else {
            let n = ctrl + 1;
            match (output.get_mut(op..op + 32), input.get(ip..ip + 32)) {
                // what follows stores over its bytes past the run
                (Some(to), Some(from)) => B::copy_in(to, from),
                _ => {
                    if op + n > output.len() || ip + n > input.len() {
                        return None;
                    }
                    B::copy_in(&mut output[op..op + n], &input[ip..ip + n]);
                }
            }
            op += n;
            ip += n;
        }
        if ip >= input.len() {
            return Some(op);
        }
        ctrl = input[ip] as usize;
        ip += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::messages::datatype::{BitPad, DatatypeMessage};
    use crate::format::messages::fill_value::Fill;

    /// `pipeline` as a dataset of `dt` chunked as `chunk` stores it.
    fn localized(
        mut pipeline: FilterPipeline,
        dt: &DatatypeMessage,
        chunk: &[u64],
    ) -> FilterPipeline {
        pipeline.set_local(dt, chunk, &Fill::Default).unwrap();
        pipeline
    }

    /// Byte-for-byte against what libhdf5 writes. Each expected slice was
    /// read out of a file h5py created with `libver='earliest'` and a chunked
    /// dataset carrying that pipeline, which is the only authority on the
    /// padding rules — `H5O__pline_encode` states them, but the file is what
    /// a reader parses.
    ///
    /// The pipelines are the ones this crate's own builders produce, so the
    /// flags byte in each expected slice is the flag the builder stored and
    /// not a value written into the test: `H5Z_FLAG_OPTIONAL` for deflate and
    /// shuffle, `H5Z_FLAG_MANDATORY` for fletcher32 ([`FLAG_OPTIONAL`]).
    /// libhdf5 makes the same split, so a hardcoded flags byte on either
    /// side of it would fail here.
    #[test]
    fn version_1_encodes_the_bytes_libhdf5_writes() {
        // gzip level 4: name "deflate\0" is 8 bytes and needs no padding,
        // and the single client-data value is padded out to an even count.
        assert_eq!(
            FilterPipeline::deflate(4).encode_v1(),
            b"\x01\x01\x00\x00\x00\x00\x00\x00\
              \x01\x00\x08\x00\x01\x00\x01\x00\
              deflate\x00\
              \x04\x00\x00\x00\x00\x00\x00\x00"
        );

        // shuffle over 4-byte elements: same shape, and libhdf5 records the
        // element width `H5Z__set_local_shuffle` filled in.
        assert_eq!(
            localized(
                FilterPipeline::shuffle(),
                &DatatypeMessage::i32_type(),
                &[1]
            )
            .encode_v1(),
            b"\x01\x01\x00\x00\x00\x00\x00\x00\
              \x02\x00\x08\x00\x01\x00\x01\x00\
              shuffle\x00\
              \x04\x00\x00\x00\x00\x00\x00\x00"
        );

        // fletcher32: "fletcher32\0" is 11 bytes, so the name is padded to
        // 16 and the declared length is the padded one. No client data, so
        // no client-data padding either. Its flags byte is 0 — `H5Pset_fletcher32`
        // is the one libhdf5 setter that asks for a mandatory filter.
        let fletcher = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_FLETCHER32,
                flags: FLAG_MANDATORY,
                cd_values: vec![],
                name: None,
            }],
        };
        assert_eq!(
            fletcher.encode_v1(),
            b"\x01\x01\x00\x00\x00\x00\x00\x00\
              \x03\x00\x10\x00\x00\x00\x00\x00\
              fletcher32\x00\x00\x00\x00\x00\x00"
        );

        // Two filters in one message: the six reserved bytes are the
        // message's, not each filter's, and shuffle precedes deflate the way
        // libhdf5 applies them.
        assert_eq!(
            localized(
                FilterPipeline::shuffle_deflate(4),
                &DatatypeMessage::i32_type(),
                &[1]
            )
            .encode_v1(),
            b"\x01\x02\x00\x00\x00\x00\x00\x00\
              \x02\x00\x08\x00\x01\x00\x01\x00\
              shuffle\x00\
              \x04\x00\x00\x00\x00\x00\x00\x00\
              \x01\x00\x08\x00\x01\x00\x01\x00\
              deflate\x00\
              \x04\x00\x00\x00\x00\x00\x00\x00"
        );

        // A mandatory filter beside an optional one, `fletcher32=True` with
        // `compression='gzip'`. Each filter carries its own flags byte, so
        // one message holds both values — an encoder emitting a constant
        // cannot produce this.
        let mixed = FilterPipeline {
            filters: vec![
                FilterPipeline::deflate(4).filters[0].clone(),
                fletcher.filters[0].clone(),
            ],
        };
        assert_eq!(
            mixed.encode_v1(),
            b"\x01\x02\x00\x00\x00\x00\x00\x00\
              \x01\x00\x08\x00\x01\x00\x01\x00\
              deflate\x00\
              \x04\x00\x00\x00\x00\x00\x00\x00\
              \x03\x00\x10\x00\x00\x00\x00\x00\
              fletcher32\x00\x00\x00\x00\x00\x00"
        );
    }

    /// A filter this crate has no registered name for gets a zero name
    /// length and no name bytes — what `H5O__pline_encode` writes when
    /// `H5Z_find` resolves nothing — and the client-data padding still
    /// applies.
    #[test]
    fn version_1_names_only_registered_filters() {
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: 40000,
                flags: 0,
                cd_values: vec![3],
                name: None,
            }],
        };
        assert_eq!(
            pipeline.encode_v1(),
            b"\x01\x01\x00\x00\x00\x00\x00\x00\
              \x40\x9c\x00\x00\x00\x00\x01\x00\
              \x03\x00\x00\x00\x00\x00\x00\x00"
        );
        let (decoded, consumed) = FilterPipeline::decode(&pipeline.encode_v1()).unwrap();
        assert_eq!(consumed, pipeline.encode_v1().len());
        assert_eq!(decoded, pipeline);
    }

    /// Every pipeline this crate can build survives its own version-1
    /// encoding, whatever the name length and client-data count do to the
    /// padding. The decoder is the one libhdf5 files are read with, so a
    /// round trip through it is what says the two agree on where each field
    /// ends.
    #[test]
    fn version_1_round_trips_through_the_decoder() {
        let dt = DatatypeMessage::i32_type();
        let single = |id, cd_values| FilterPipeline {
            filters: vec![Filter {
                id,
                flags: 0,
                cd_values,
                name: None,
            }],
        };
        for pipeline in [
            FilterPipeline::none(),
            FilterPipeline::deflate(6),
            FilterPipeline::shuffle(),
            localized(FilterPipeline::shuffle(), &dt, &[16]),
            localized(FilterPipeline::shuffle_deflate(9), &dt, &[16]),
            single(FILTER_FLETCHER32, vec![]),
            single(FILTER_SZIP, vec![4, 32, 32, 256]),
            FilterPipeline::nbit(),
            localized(FilterPipeline::nbit(), &dt, &[16]),
            localized(
                FilterPipeline::scaleoffset(ScaleType::Int, 0).unwrap(),
                &dt,
                &[16],
            ),
            FilterPipeline::zstd(3),
            localized(FilterPipeline::bshuf_lz4(), &dt, &[16]),
        ] {
            let encoded = pipeline.encode_v1();
            assert_eq!(encoded[0], 1, "{pipeline:?}");
            assert_eq!(encoded[1] as usize, pipeline.filters.len(), "{pipeline:?}");
            let (decoded, consumed) = FilterPipeline::decode(&encoded).unwrap();
            assert_eq!(consumed, encoded.len(), "{pipeline:?}");
            assert_eq!(decoded.encode_v1(), encoded, "{pipeline:?}");
            // Version 1 names every filter, by the name it registers under.
            for (d, f) in decoded.filters.iter().zip(&pipeline.filters) {
                assert_eq!((d.id, d.flags, &d.cd_values), (f.id, f.flags, &f.cd_values));
                assert_eq!(d.name.as_deref(), registered_name(f.id), "{pipeline:?}");
            }
        }
    }

    /// What hdf5plugin 6.0.0 stores for `Bitshuffle(cname="none")` and
    /// `Bitshuffle()` on an i32 dataset (fixtures/gen_plugin_set_local.py).
    #[test]
    fn bshuf_pipelines_localize_as_hdf5plugin_stores_them() {
        let dt = DatatypeMessage::i32_type();
        for (pipeline, stored) in [
            (FilterPipeline::bshuf(), [0, 4, 4, 0, 0]),
            (FilterPipeline::bshuf_lz4(), [0, 4, 4, 0, 2]),
        ] {
            assert_eq!(localized(pipeline, &dt, &[16]).filters[0].cd_values, stored);
        }
    }

    /// The version follows the file's format and nothing else.
    #[test]
    fn the_object_format_picks_the_pipeline_version() {
        use crate::format::ObjectFormat;

        let pipeline = FilterPipeline::deflate(6);
        assert_eq!(
            pipeline.encode_for(ObjectFormat::Legacy),
            pipeline.encode_v1()
        );
        assert_eq!(pipeline.encode_for(ObjectFormat::Modern), pipeline.encode());
    }

    #[test]
    fn encode_decode_deflate() {
        let pipeline = FilterPipeline::deflate(6);
        let encoded = pipeline.encode();

        assert_eq!(encoded[0], 2); // version
        assert_eq!(encoded[1], 1); // 1 filter

        let (decoded, consumed) = FilterPipeline::decode(&encoded).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded, pipeline);
        assert_eq!(decoded.filters[0].id, FILTER_DEFLATE);
        assert_eq!(decoded.filters[0].cd_values, vec![6]);
    }

    #[test]
    fn encode_decode_empty() {
        let pipeline = FilterPipeline::none();
        let encoded = pipeline.encode();
        assert_eq!(encoded.len(), 2);
        let (decoded, consumed) = FilterPipeline::decode(&encoded).unwrap();
        assert_eq!(consumed, 2);
        assert_eq!(decoded, pipeline);
    }

    #[test]
    fn encode_decode_multiple_filters() {
        let pipeline = FilterPipeline {
            filters: vec![
                Filter {
                    id: FILTER_SHUFFLE,
                    flags: 0,
                    cd_values: vec![],
                    name: None,
                },
                Filter {
                    id: FILTER_DEFLATE,
                    flags: 0,
                    cd_values: vec![4],
                    name: None,
                },
            ],
        };
        let encoded = pipeline.encode();
        let (decoded, consumed) = FilterPipeline::decode(&encoded).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_eq!(decoded.filters.len(), 2);
        assert_eq!(decoded.filters[0].id, FILTER_SHUFFLE);
        assert_eq!(decoded.filters[1].id, FILTER_DEFLATE);
        assert_eq!(decoded.filters[1].cd_values, vec![4]);
    }

    #[test]
    fn decode_bad_version() {
        let buf = [3u8, 0]; // version 3 is not supported
        let err = FilterPipeline::decode(&buf).unwrap_err();
        assert!(matches!(err, FormatError::InvalidVersion(3)));
    }

    #[test]
    fn decode_version_1_deflate() {
        // Version-1 pipeline with a single deflate filter (id 1), one
        // cd_value (the compression level). h5py default-libver shape.
        let mut buf = vec![1u8, 1]; // version 1, 1 filter
        buf.extend_from_slice(&[0u8; 6]); // 6 reserved bytes
        buf.extend_from_slice(&1u16.to_le_bytes()); // filter id = deflate
        buf.extend_from_slice(&8u16.to_le_bytes()); // name_length (padded)
        buf.extend_from_slice(&0u16.to_le_bytes()); // flags
        buf.extend_from_slice(&1u16.to_le_bytes()); // num_cd_values = 1
        buf.extend_from_slice(b"deflate\0"); // 8-byte padded name
        buf.extend_from_slice(&6u32.to_le_bytes()); // cd_values[0] = level 6
        buf.extend_from_slice(&[0u8; 4]); // odd cd count -> 4-byte padding
        let (pl, consumed) = FilterPipeline::decode(&buf).unwrap();
        assert_eq!(consumed, buf.len());
        assert_eq!(pl.filters.len(), 1);
        assert_eq!(pl.filters[0].id, FILTER_DEFLATE);
        assert_eq!(pl.filters[0].cd_values, vec![6]);
    }

    #[test]
    fn decode_version_1_shuffle_then_deflate() {
        // Two filters, shuffle (id 2, one cd_value -> odd, padded) then
        // deflate (id 1).
        let mut buf = vec![1u8, 2];
        buf.extend_from_slice(&[0u8; 6]);
        // shuffle
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&8u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(b"shuffle\0");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&[0u8; 4]); // odd padding
                                          // deflate
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&8u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(b"deflate\0");
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&[0u8; 4]); // odd padding
        let (pl, consumed) = FilterPipeline::decode(&buf).unwrap();
        assert_eq!(consumed, buf.len());
        assert_eq!(pl.filters.len(), 2);
        assert_eq!(pl.filters[0].id, FILTER_SHUFFLE);
        assert_eq!(pl.filters[1].id, FILTER_DEFLATE);
        assert_eq!(pl.filters[1].cd_values, vec![5]);
    }

    #[test]
    fn decode_buffer_too_short() {
        let buf = [2u8]; // missing nfilters
        let err = FilterPipeline::decode(&buf).unwrap_err();
        assert!(matches!(err, FormatError::BufferTooShort { .. }));
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn deflate_compress_decompress_roundtrip() {
        let pipeline = FilterPipeline::deflate(6);
        let original = vec![42u8; 1024];

        let compressed = apply_filters(&pipeline, &original).unwrap();
        // Compressed should be smaller than original for repeated data.
        assert!(compressed.len() < original.len());

        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, original);
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn reverse_filters_masked_skips_masked_filter() {
        let pipeline = FilterPipeline::deflate(6);
        let original = vec![42u8; 1024];
        let compressed = apply_filters(&pipeline, &original).unwrap();

        // mask 0: the full pipeline reverses (inflate) compressed -> original.
        assert_eq!(
            reverse_filters_masked(&pipeline, &compressed, 0).unwrap(),
            original
        );
        // mask 1: filter 0 (deflate) is marked skipped, so the bytes are taken
        // verbatim — a chunk stored uncompressed by a direct chunk write.
        assert_eq!(
            reverse_filters_masked(&pipeline, &original, 1).unwrap(),
            original
        );
        // Out-of-range bits (>= 32) cannot mark a real filter; the single
        // deflate filter still runs, recovering the original.
        assert_eq!(
            reverse_filters_masked(&pipeline, &compressed, 1u32 << 31).unwrap(),
            original
        );
    }

    /// Boundaries of the growing inflate buffer in [`inflate_zlib`]: output
    /// below the first guess, exactly on a power-of-two step, and several
    /// doublings past it.
    #[cfg(feature = "deflate")]
    #[test]
    fn deflate_output_sizes_around_the_buffer_boundary() {
        let pipeline = FilterPipeline::deflate(6);
        for len in [1usize, 4095, 4096, 4097, 65_536, 1 << 20] {
            let original: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let compressed = apply_filters(&pipeline, &original).unwrap();
            let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
            assert_eq!(decompressed, original, "length {len}");
        }
    }

    /// Decoding into a caller's destination lands the same bytes the
    /// materializing spelling produces, for every pipeline shape: a lone
    /// deflate, a deflate behind another filter, and a pipeline masked down to
    /// nothing.
    #[cfg(feature = "deflate")]
    #[test]
    fn reverse_into_a_destination_matches_reverse_into_a_vec() {
        let original: Vec<u8> = (0..40_000u32).map(|i| (i % 17) as u8).collect();
        let cases = [
            FilterPipeline::deflate(6),
            FilterPipeline {
                filters: vec![
                    Filter {
                        id: FILTER_SHUFFLE,
                        flags: 0,
                        cd_values: vec![8],
                        name: None,
                    },
                    Filter {
                        id: FILTER_DEFLATE,
                        flags: 0,
                        cd_values: vec![6],
                        name: None,
                    },
                ],
            },
            FilterPipeline {
                filters: vec![
                    Filter {
                        id: FILTER_DEFLATE,
                        flags: 0,
                        cd_values: vec![6],
                        name: None,
                    },
                    Filter {
                        id: FILTER_FLETCHER32,
                        flags: 0,
                        cd_values: vec![],
                        name: None,
                    },
                ],
            },
        ];
        for (case, pipeline) in cases.iter().enumerate() {
            let compressed = apply_filters(pipeline, &original).unwrap();
            let want = reverse_filters(pipeline, &compressed).unwrap();
            let mut got = vec![0xAAu8; want.len()];
            assert_eq!(
                reverse_filters_masked_into(pipeline, &compressed, 0, &mut got).unwrap(),
                want.len(),
                "case {case}"
            );
            assert_eq!(got, want, "case {case}");

            // Masked down to nothing: the stored bytes are the image.
            let mask = u32::MAX;
            let mut raw = vec![0u8; compressed.len()];
            assert_eq!(
                reverse_filters_masked_into(pipeline, &compressed, mask, &mut raw).unwrap(),
                compressed.len(),
                "case {case}"
            );
            assert_eq!(
                raw,
                reverse_filters_masked(pipeline, &compressed, mask).unwrap(),
                "case {case}"
            );
        }
    }

    /// The destination is the image: a stored chunk decoding to less than
    /// it fails as one decoding to more does, filtered or masked off.
    #[cfg(feature = "deflate")]
    #[test]
    fn reverse_into_refuses_an_image_of_another_length() {
        let pipeline = FilterPipeline::deflate(6);
        let original: Vec<u8> = (0..40_000u32).map(|i| (i % 251) as u8).collect();
        let compressed = apply_filters(&pipeline, &original).unwrap();
        for (stored, mask) in [(&compressed, 0), (&original, 1)] {
            for len in [original.len() - 1, original.len() + 1] {
                let mut out = vec![0u8; len];
                assert!(
                    reverse_filters_masked_into(&pipeline, stored, mask, &mut out).is_err(),
                    "mask {mask}, {len} bytes"
                );
            }
        }
    }

    /// A stream that is malformed past the destination still fails: the
    /// overflow is inflated through a scratch buffer rather than abandoned at
    /// the destination's end, which is where a growing buffer would have found
    /// the same error.
    #[cfg(feature = "deflate")]
    #[test]
    fn reverse_into_a_short_destination_still_validates_the_rest_of_the_stream() {
        let pipeline = FilterPipeline::deflate(6);
        let original: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        let compressed = apply_filters(&pipeline, &original).unwrap();
        let cut = &compressed[..compressed.len() / 2];
        let mut small = vec![0u8; 4096];
        assert!(reverse_filters_masked_into(&pipeline, cut, 0, &mut small).is_err());
        assert!(reverse_filters(&pipeline, cut).is_err());
    }

    /// A chunk read `at_most` can carry bytes past the end of the stream (the
    /// reader does not always know the exact stored length); inflate stops at
    /// the stream end and ignores them. A stream cut short is an error.
    #[cfg(feature = "deflate")]
    #[test]
    fn deflate_tolerates_trailing_bytes_but_not_a_cut_stream() {
        let pipeline = FilterPipeline::deflate(6);
        let original: Vec<u8> = (0..40_000).map(|i| (i % 13) as u8).collect();
        let compressed = apply_filters(&pipeline, &original).unwrap();

        let mut padded = compressed.clone();
        padded.extend_from_slice(&[0xAB; 64]);
        assert_eq!(reverse_filters(&pipeline, &padded).unwrap(), original);

        let cut = &compressed[..compressed.len() / 2];
        assert!(reverse_filters(&pipeline, cut).is_err());
        assert!(reverse_filters(&pipeline, &[]).is_err());
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn deflate_level_zero() {
        let pipeline = FilterPipeline::deflate(0);
        let original = b"hello world, this is a test of level 0 deflate";

        let compressed = apply_filters(&pipeline, original).unwrap();
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, original);
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn deflate_level_nine() {
        let pipeline = FilterPipeline::deflate(9);
        let original: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();

        let compressed = apply_filters(&pipeline, &original).unwrap();
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, original);
    }

    #[test]
    fn shuffle_unshuffle_roundtrip() {
        // 4-byte elements: [0,1,2,3, 4,5,6,7, 8,9,10,11]
        let data: Vec<u8> = (0..12).collect();
        let shuffled = shuffle(&data, 4).unwrap();
        // After shuffle: [0,4,8, 1,5,9, 2,6,10, 3,7,11]
        assert_eq!(shuffled, vec![0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]);
        let unshuffled = unshuffle(&shuffled, 4).unwrap();
        assert_eq!(unshuffled, data);
    }

    #[test]
    fn shuffle_filter_pipeline_roundtrip() {
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_SHUFFLE,
                flags: 0,
                cd_values: vec![4], // 4-byte elements,
                name: None,
            }],
        };
        let data: Vec<u8> = (0..64).collect();
        let compressed = apply_filters(&pipeline, &data).unwrap();
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn shuffle_deflate_roundtrip() {
        let pipeline = localized(
            FilterPipeline::shuffle_deflate(6),
            &DatatypeMessage::f64_type(),
            &[128],
        );
        // Repeating f64 pattern compresses well with shuffle
        let data: Vec<u8> = (0..1024).map(|i| (i % 256) as u8).collect();
        let compressed = apply_filters(&pipeline, &data).unwrap();
        assert!(compressed.len() < data.len());
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn fletcher32_matches_libhdf5() {
        // Reference values computed from a Python port of libhdf5's
        // H5_checksum_fletcher32 (H5checksum.c).
        assert_eq!(fletcher32(b""), 0x0000_0000);
        assert_eq!(fletcher32(b"hi"), 0x6869_6869);
        assert_eq!(fletcher32(b"hello world"), 0xfc27_91ce);
        assert_eq!(fletcher32(b"abc"), 0x25c5_c462);
        assert_eq!(fletcher32(&[0xFF, 0xFF]), 0xffff_ffff);
        assert_eq!(fletcher32(&[0xFF; 4]), 0xffff_ffff);
        let range256: Vec<u8> = (0..=255u8).collect();
        assert_eq!(fletcher32(&range256), 0x5575_c03f);
        assert_eq!(fletcher32(&[0u8; 1000]), 0x0000_0000);
    }

    /// The lane kernel finished by the scalar loop against the scalar loop
    /// alone, on every level the host offers, over lengths on both sides of
    /// every run boundary and on the all-ones input that drives the
    /// accumulators to their fold ceiling.
    #[cfg(feature = "simd")]
    #[test]
    fn fletcher32_lanes_match_the_scalar_loop_on_every_level() {
        use fearless_simd::Level;
        let top = crate::simd::level();
        let mut levels = vec![top, Level::baseline()];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            levels.extend(top.as_avx2().map(Level::Avx2));
            levels.extend(top.as_sse4_2().map(Level::Sse4_2));
            levels.extend(top.as_sse2().map(Level::Sse2));
        }
        let mut lengths: Vec<usize> = vec![0, 1, 2, 3, 15, 16, 17];
        for run in 1..=4 {
            lengths.extend([720 * run - 1, 720 * run, 720 * run + 1, 720 * run + 2]);
        }
        lengths.extend([8192, 65_536 + 3, 100_001]);
        let mixed: Vec<u8> = (0..100_001)
            .map(|i| ((i as u32).wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        let ones = vec![0xFFu8; 100_001];
        for &level in &levels {
            for &len in &lengths {
                for (name, input) in [("mixed", &mixed[..len]), ("ones", &ones[..len])] {
                    let want = fletcher32_from(0, 0, 0, input);
                    let (s1, s2, done) =
                        fearless_simd::dispatch!(level, s => fletcher_simd::runs(s, input));
                    assert_eq!(done, len / 720 * 720, "{level:?} {name} len={len} done");
                    let got = fletcher32_from(s1, s2, done, input);
                    assert_eq!(got, want, "{level:?} {name} len={len}");
                }
            }
        }
    }

    #[test]
    fn fletcher32_roundtrip() {
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_FLETCHER32,
                flags: 0,
                cd_values: vec![],
                name: None,
            }],
        };
        let data = b"hello world";
        let encoded = apply_filters(&pipeline, data).unwrap();
        assert_eq!(encoded.len(), data.len() + 4);
        let decoded = reverse_filters(&pipeline, &encoded).unwrap();
        assert_eq!(decoded, data);
    }

    #[test]
    fn fletcher32_trailer_byte_order_matches_libhdf5() {
        // libhdf5 writes the trailer with UINT32ENCODE (little-endian) over
        // the u32 checksum, so the on-disk trailer is `cksum.to_le_bytes()`.
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_FLETCHER32,
                flags: 0,
                cd_values: vec![],
                name: None,
            }],
        };
        let data: Vec<u8> = (0..8i32).flat_map(|v| v.to_le_bytes()).collect();
        let encoded = apply_filters(&pipeline, &data).unwrap();
        let trailer = &encoded[encoded.len() - 4..];
        let c = fletcher32(&data);
        assert_eq!(trailer, &c.to_le_bytes());
    }

    #[cfg(all(feature = "deflate", feature = "parallel"))]
    #[test]
    fn parallel_compress_decompress_roundtrip() {
        let pipeline = FilterPipeline::deflate(6);
        let chunks: Vec<Vec<u8>> = (0..8)
            .map(|i| vec![(i as u8).wrapping_mul(42); 1024])
            .collect();

        let borrowed: Vec<&[u8]> = chunks.iter().map(|c| c.as_slice()).collect();
        let (compressed, masks): (Vec<Vec<u8>>, Vec<u32>) =
            apply_filters_parallel(&pipeline, &borrowed)
                .unwrap()
                .into_iter()
                .unzip();
        assert_eq!(masks, [0; 8]);
        // Each compressed chunk should be smaller (repeated data compresses well)
        for c in &compressed {
            assert!(c.len() < 1024);
        }

        let decompressed = reverse_filters_parallel(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed.len(), 8);
        for (original, decoded) in chunks.iter().zip(decompressed.iter()) {
            assert_eq!(original, decoded);
        }
    }

    /// A mandatory filter that fails on any chunk fails the parallel call; an
    /// optional one is skipped and named in each chunk's mask. Scale-offset
    /// with empty `cd_values` cannot describe a datatype, so it fails
    /// deterministically.
    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_compress_fails_mandatory_and_skips_optional_filters() {
        let pipeline = |flags| FilterPipeline {
            filters: vec![Filter {
                id: FILTER_SCALEOFFSET,
                flags,
                cd_values: vec![],
                name: None,
            }],
        };
        let chunks: [&[u8]; 2] = [&[1u8; 64], &[2u8; 64]];
        assert!(apply_filters_parallel(&pipeline(0), &chunks).is_err());
        assert_eq!(
            apply_filters_parallel(&pipeline(FLAG_OPTIONAL), &chunks).unwrap(),
            [(vec![1u8; 64], 1), (vec![2u8; 64], 1)]
        );
    }

    // =================================================================
    // Golden tests — verify against known data patterns
    // =================================================================

    /// Golden test data: 256 f32 values [0.0, 1.0, 2.0, ..., 255.0]
    fn golden_f32_data() -> Vec<u8> {
        (0..256u32).flat_map(|i| (i as f32).to_le_bytes()).collect()
    }

    /// Golden test data: 128 f64 values [0.0, 0.5, 1.0, ..., 63.5]
    fn golden_f64_data() -> Vec<u8> {
        (0..128u32)
            .flat_map(|i| (i as f64 * 0.5).to_le_bytes())
            .collect()
    }

    // --- LZF roundtrip ---
    #[test]
    fn lzf_roundtrip() {
        let data = golden_f32_data();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_LZF,
                flags: 0,
                cd_values: vec![4, 0, data.len() as u32],
                name: None,
            }],
        };
        let compressed = apply_filters(&pipeline, &data).unwrap();
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn lzf_golden_known_pattern() {
        // All-zeros should compress well
        let data = vec![0u8; 1024];
        let compressed = lzf_compress(&data).unwrap();
        assert!(compressed.len() < data.len());
        let decompressed = lzf_decompress(&compressed, data.len(), usize::MAX).unwrap();
        assert_eq!(decompressed, data);
    }

    /// The declared output size is a hint: past what the input could expand
    /// to it sizes nothing, so a crafted `cd_values[2]` neither aborts nor
    /// reserves, and a stream that expands past its declaration still
    /// decodes, as h5py's filter does.
    #[test]
    fn lzf_declared_size_is_a_hint_not_a_reservation() {
        assert_eq!(
            lzf_decompress(&[], usize::MAX, usize::MAX).unwrap(),
            Vec::<u8>::new()
        );
        // One literal byte under a declaration of a sixteenth of the address
        // space.
        let out = lzf_decompress(&[0x00, 0x41], usize::MAX >> 4, usize::MAX).unwrap();
        assert_eq!(out, b"A");
        assert!(out.capacity() <= 88 * 2);

        let data = vec![7u8; 4096];
        let compressed = lzf_compress(&data).unwrap();
        assert_eq!(lzf_decompress(&compressed, 16, usize::MAX).unwrap(), data);
        assert_eq!(lzf_decompress(&compressed, 0, usize::MAX).unwrap(), data);
    }

    #[test]
    fn lzf_incompressible() {
        // Random-like data shouldn't grow
        let data: Vec<u8> = (0..256).map(|i| (i as u8).wrapping_mul(137)).collect();
        let compressed = lzf_compress(&data).unwrap();
        let decompressed = if compressed == data {
            data.clone() // returned unchanged
        } else {
            lzf_decompress(&compressed, data.len(), usize::MAX).unwrap()
        };
        assert_eq!(decompressed, data);
    }

    // --- Bitshuffle roundtrip ---
    #[test]
    fn bitshuffle_no_compression_roundtrip() {
        let data = golden_f32_data();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_BSHUF,
                flags: 0,
                cd_values: vec![0, 0, 4, 0, 0],
                name: None,
            }],
        };
        let compressed = apply_filters(&pipeline, &data).unwrap();
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    #[cfg(feature = "lz4")]
    #[test]
    fn bitshuffle_lz4_roundtrip() {
        let data = golden_f32_data();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_BSHUF,
                flags: 0,
                cd_values: vec![0, 0, 4, 0, 2],
                name: None,
            }],
        };
        let compressed = apply_filters(&pipeline, &data).unwrap();
        // Bitshuffle+LZ4 produces valid output (may not always be smaller)
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    /// A block length past the stream is a truncated stream on every width,
    /// though on 32-bit its end is past `usize` too: LZ4 stops before it and
    /// so decodes nothing, bitshuffle refuses it.
    #[cfg(feature = "lz4")]
    #[test]
    fn a_block_length_past_the_stream_reads_no_further_on_every_width() {
        let stream = |orig: u64, block: u32| {
            [
                &orig.to_be_bytes()[..],
                &block.to_be_bytes(),
                &u32::MAX.to_be_bytes(),
                &[0; 8],
            ]
            .concat()
        };
        assert!(matches!(
            reverse_filters(&FilterPipeline::lz4(), &stream(16, 16)),
            Err(FormatError::InvalidData(_))
        ));
        let bshuf = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_BSHUF,
                flags: 0,
                cd_values: vec![0, 0, 4, 0, 2],
                name: None,
            }],
        };
        match reverse_filters(&bshuf, &stream(32, 32)) {
            Err(FormatError::InvalidData(why)) => assert!(why.contains("truncated block data")),
            other => panic!("{other:?}"),
        }
    }

    /// Byte-for-byte parity of the no-compression bit transpose against the
    /// canonical bitshuffle filter (kiyo-masui/bitshuffle, HDF5 plugin
    /// `bshuf_bitshuffle`). Vectors generated from that C reference; each
    /// tuple is (elem_size, block_size_elems, input, canonical_shuffled).
    /// Covers full blocks, a final block rounded to a multiple of 8, and the
    /// raw `n_elems % 8` leftover. Guards against the historical MSB-first
    /// (non-canonical) bit order and the old raw-tail framing.
    #[test]
    fn bitshuffle_canonical_nocomp_vectors() {
        let cases: &[(usize, usize, &[u8], &[u8])] = &[
            (
                1,
                8,
                &[
                    7, 138, 13, 144, 19, 150, 25, 156, 31, 162, 37, 168, 43, 174, 49, 180, 55, 186,
                    61, 192, 67, 198, 73, 204,
                ],
                &[
                    85, 51, 165, 198, 248, 0, 0, 170, 85, 51, 165, 57, 193, 254, 0, 170, 85, 51,
                    165, 198, 7, 7, 248, 170,
                ],
            ),
            (
                1,
                8,
                &[
                    7, 138, 13, 144, 19, 150, 25, 156, 31, 162, 37, 168, 43, 174, 49, 180, 55, 186,
                    61, 192,
                ],
                &[
                    85, 51, 165, 198, 248, 0, 0, 170, 85, 51, 165, 57, 193, 254, 0, 170, 55, 186,
                    61, 192,
                ],
            ),
            (
                1,
                16,
                &[
                    7, 138, 13, 144, 19, 150, 25, 156, 31, 162, 37, 168, 43, 174, 49, 180, 55, 186,
                    61, 192, 67, 198, 73, 204, 79, 210, 85, 216,
                ],
                &[
                    85, 85, 51, 51, 165, 165, 198, 57, 248, 193, 0, 254, 0, 0, 170, 170, 85, 51,
                    165, 198, 7, 7, 248, 170, 79, 210, 85, 216,
                ],
            ),
            (
                2,
                8,
                &[
                    7, 138, 13, 144, 19, 150, 25, 156, 31, 162, 37, 168, 43, 174, 49, 180, 55, 186,
                    61, 192, 67, 198, 73, 204, 79, 210, 85, 216, 91, 222, 97, 228, 103, 234, 109,
                    240, 115, 246, 121, 252,
                ],
                &[
                    255, 85, 51, 90, 156, 224, 0, 0, 0, 85, 204, 105, 142, 240, 0, 255, 255, 85,
                    51, 90, 99, 131, 252, 0, 0, 85, 204, 105, 113, 129, 254, 255, 103, 234, 109,
                    240, 115, 246, 121, 252,
                ],
            ),
            (
                2,
                16,
                &[
                    7, 138, 13, 144, 19, 150, 25, 156, 31, 162, 37, 168, 43, 174, 49, 180, 55, 186,
                    61, 192, 67, 198, 73, 204, 79, 210, 85, 216, 91, 222, 97, 228, 103, 234, 109,
                    240, 115, 246, 121, 252, 127, 2, 133, 8, 139, 14, 145, 20, 151, 26, 157, 32,
                    163, 38, 169, 44,
                ],
                &[
                    255, 255, 85, 85, 51, 51, 90, 90, 156, 99, 224, 131, 0, 252, 0, 0, 0, 0, 85,
                    85, 204, 204, 105, 105, 142, 113, 240, 129, 0, 254, 255, 255, 255, 85, 51, 90,
                    156, 31, 31, 224, 0, 85, 204, 105, 142, 15, 15, 15, 151, 26, 157, 32, 163, 38,
                    169, 44,
                ],
            ),
            (
                4,
                8,
                &[
                    7, 138, 13, 144, 19, 150, 25, 156, 31, 162, 37, 168, 43, 174, 49, 180, 55, 186,
                    61, 192, 67, 198, 73, 204, 79, 210, 85, 216, 91, 222, 97, 228, 103, 234, 109,
                    240, 115, 246, 121, 252, 127, 2, 133, 8, 139, 14, 145, 20, 151, 26, 157, 32,
                ],
                &[
                    255, 255, 85, 204, 150, 24, 224, 0, 0, 255, 170, 153, 210, 28, 224, 255, 255,
                    0, 85, 51, 90, 156, 224, 0, 0, 0, 170, 102, 75, 140, 240, 255, 103, 234, 109,
                    240, 115, 246, 121, 252, 127, 2, 133, 8, 139, 14, 145, 20, 151, 26, 157, 32,
                ],
            ),
            (
                4,
                0,
                &[
                    7, 138, 13, 144, 19, 150, 25, 156, 31, 162, 37, 168, 43, 174, 49, 180, 55, 186,
                    61, 192, 67, 198, 73, 204, 79, 210, 85, 216, 91, 222, 97, 228, 103, 234, 109,
                    240, 115, 246, 121, 252, 127, 2, 133, 8, 139, 14, 145, 20, 151, 26, 157, 32,
                    163, 38, 169, 44, 175, 50, 181, 56, 187, 62, 193, 68, 199, 74, 205, 80, 211,
                    86, 217, 92, 223, 98, 229, 104, 235, 110, 241, 116, 247, 122, 253, 128, 3, 134,
                    9, 140, 15, 146, 21, 152, 27, 158, 33, 164,
                ],
                &[
                    255, 255, 255, 255, 255, 255, 85, 85, 85, 204, 204, 204, 150, 150, 150, 24,
                    231, 24, 224, 7, 31, 0, 248, 31, 0, 0, 0, 255, 255, 255, 170, 170, 170, 153,
                    153, 153, 210, 210, 210, 28, 227, 28, 224, 3, 31, 255, 3, 224, 255, 255, 255,
                    0, 0, 0, 85, 85, 85, 51, 51, 51, 90, 90, 90, 156, 99, 156, 224, 131, 31, 0,
                    252, 31, 0, 0, 0, 0, 0, 0, 170, 170, 170, 102, 102, 102, 75, 75, 75, 140, 115,
                    140, 240, 131, 15, 255, 3, 240,
                ],
            ),
            (
                1,
                0,
                &[
                    7, 138, 13, 144, 19, 150, 25, 156, 31, 162, 37, 168, 43, 174, 49, 180, 55, 186,
                    61, 192, 67, 198, 73, 204, 79, 210, 85, 216, 91, 222, 97, 228, 103, 234, 109,
                    240, 115, 246, 121, 252,
                ],
                &[
                    85, 85, 85, 85, 85, 51, 51, 51, 51, 51, 165, 165, 165, 165, 165, 198, 57, 198,
                    57, 198, 248, 193, 7, 62, 248, 0, 254, 7, 192, 255, 0, 0, 248, 255, 255, 170,
                    170, 170, 170, 170,
                ],
            ),
        ];
        for (i, &(elem_size, block, input, expected)) in cases.iter().enumerate() {
            let got = bitshuffle_compress(input, elem_size, block, BshufCodec::Plain).unwrap();
            assert_eq!(
                got, expected,
                "shuffle mismatch in case {i} (es={elem_size}, block={block})"
            );
            let back = bitshuffle_decompress(&got, elem_size, block, BshufCodec::Plain, usize::MAX)
                .unwrap();
            assert_eq!(back, input, "roundtrip mismatch in case {i}");
        }
    }

    /// rust-hdf5 must decode BSLZ4 streams produced by the canonical C filter.
    /// Vectors are the full HDF5 filter bytes (12-byte header + body) from
    /// `bshuf_compress_lz4`; each tuple is (elem_size, block_arg, input,
    /// filter_bytes). The block size is read from the header, so block_arg is
    /// passed only to mirror how the dataset would advertise it.
    #[cfg(feature = "lz4")]
    #[test]
    fn bitshuffle_canonical_lz4_decode_vectors() {
        let cases: &[(usize, usize, &[u8], &[u8])] = &[
            (
                1,
                16,
                &[
                    7, 138, 13, 144, 19, 150, 25, 156, 31, 162, 37, 168, 43, 174, 49, 180, 55, 186,
                    61, 192, 67, 198, 73, 204, 79, 210, 85, 216,
                ],
                &[
                    0, 0, 0, 0, 0, 0, 0, 28, 0, 0, 0, 16, 0, 0, 0, 18, 240, 1, 85, 85, 51, 51, 165,
                    165, 198, 57, 248, 193, 0, 254, 0, 0, 170, 170, 0, 0, 0, 9, 128, 85, 51, 165,
                    198, 7, 7, 248, 170, 79, 210, 85, 216,
                ],
            ),
            (
                2,
                16,
                &[
                    7, 138, 13, 144, 19, 150, 25, 156, 31, 162, 37, 168, 43, 174, 49, 180, 55, 186,
                    61, 192, 67, 198, 73, 204, 79, 210, 85, 216, 91, 222, 97, 228, 103, 234, 109,
                    240, 115, 246, 121, 252, 127, 2, 133, 8, 139, 14, 145, 20, 151, 26, 157, 32,
                    163, 38, 169, 44,
                ],
                &[
                    0, 0, 0, 0, 0, 0, 0, 56, 0, 0, 0, 32, 0, 0, 0, 34, 240, 17, 255, 255, 85, 85,
                    51, 51, 90, 90, 156, 99, 224, 131, 0, 252, 0, 0, 0, 0, 85, 85, 204, 204, 105,
                    105, 142, 113, 240, 129, 0, 254, 255, 255, 0, 0, 0, 18, 240, 1, 255, 85, 51,
                    90, 156, 31, 31, 224, 0, 85, 204, 105, 142, 15, 15, 15, 151, 26, 157, 32, 163,
                    38, 169, 44,
                ],
            ),
            (
                4,
                8,
                &[
                    7, 138, 13, 144, 19, 150, 25, 156, 31, 162, 37, 168, 43, 174, 49, 180, 55, 186,
                    61, 192, 67, 198, 73, 204, 79, 210, 85, 216, 91, 222, 97, 228, 103, 234, 109,
                    240, 115, 246, 121, 252, 127, 2, 133, 8, 139, 14, 145, 20, 151, 26, 157, 32,
                    163, 38, 169, 44, 175, 50, 181, 56, 187, 62, 193, 68, 199, 74, 205, 80, 211,
                    86, 217, 92, 223, 98, 229, 104, 235, 110, 241, 116, 247, 122, 253, 128, 3, 134,
                    9, 140, 15, 146, 21, 152, 27, 158, 33, 164, 39, 170, 45, 176, 51, 182, 57, 188,
                    63, 194, 69, 200, 75, 206, 81, 212, 87, 218, 93, 224, 99, 230, 105, 236, 111,
                    242, 117, 248, 123, 254, 129, 4, 135, 10, 141, 16, 147, 22, 153, 28, 159, 34,
                    165, 40, 171, 46, 177, 52, 183, 58, 189, 64, 195, 70, 201, 76, 207, 82, 213,
                    88, 219, 94, 225, 100,
                ],
                &[
                    0, 0, 0, 0, 0, 0, 0, 160, 0, 0, 0, 32, 0, 0, 0, 34, 240, 17, 255, 255, 85, 204,
                    150, 24, 224, 0, 0, 255, 170, 153, 210, 28, 224, 255, 255, 0, 85, 51, 90, 156,
                    224, 0, 0, 0, 170, 102, 75, 140, 240, 255, 0, 0, 0, 34, 240, 17, 255, 255, 85,
                    204, 150, 231, 7, 248, 0, 255, 170, 153, 210, 227, 3, 3, 255, 0, 85, 51, 90,
                    99, 131, 252, 0, 0, 170, 102, 75, 115, 131, 3, 0, 0, 0, 34, 240, 17, 255, 255,
                    85, 204, 150, 24, 31, 31, 0, 255, 170, 153, 210, 28, 31, 224, 255, 0, 85, 51,
                    90, 156, 31, 31, 0, 0, 170, 102, 75, 140, 15, 240, 0, 0, 0, 34, 240, 17, 255,
                    255, 85, 204, 150, 231, 248, 0, 0, 255, 170, 153, 210, 227, 252, 255, 255, 0,
                    85, 51, 90, 99, 124, 128, 0, 0, 170, 102, 75, 115, 124, 127, 0, 0, 0, 34, 240,
                    17, 255, 255, 85, 204, 150, 24, 224, 255, 0, 255, 170, 153, 210, 28, 224, 0,
                    255, 0, 85, 51, 90, 156, 224, 255, 0, 0, 170, 102, 75, 140, 240, 0,
                ],
            ),
            (
                4,
                0,
                &[
                    7, 138, 13, 144, 19, 150, 25, 156, 31, 162, 37, 168, 43, 174, 49, 180, 55, 186,
                    61, 192, 67, 198, 73, 204, 79, 210, 85, 216, 91, 222, 97, 228, 103, 234, 109,
                    240, 115, 246, 121, 252, 127, 2, 133, 8, 139, 14, 145, 20, 151, 26, 157, 32,
                    163, 38, 169, 44, 175, 50, 181, 56, 187, 62, 193, 68, 199, 74, 205, 80, 211,
                    86, 217, 92, 223, 98, 229, 104, 235, 110, 241, 116, 247, 122, 253, 128, 3, 134,
                    9, 140, 15, 146, 21, 152, 27, 158, 33, 164,
                ],
                &[
                    0, 0, 0, 0, 0, 0, 0, 96, 0, 0, 32, 0, 0, 0, 0, 96, 17, 255, 1, 0, 240, 50, 85,
                    85, 85, 204, 204, 204, 150, 150, 150, 24, 231, 24, 224, 7, 31, 0, 248, 31, 0,
                    0, 0, 255, 255, 255, 170, 170, 170, 153, 153, 153, 210, 210, 210, 28, 227, 28,
                    224, 3, 31, 255, 3, 224, 255, 255, 255, 0, 0, 0, 85, 85, 85, 51, 51, 51, 90,
                    90, 90, 156, 99, 156, 224, 131, 31, 0, 252, 48, 0, 240, 6, 0, 0, 0, 170, 170,
                    170, 102, 102, 102, 75, 75, 75, 140, 115, 140, 240, 131, 15, 255, 3, 240,
                ],
            ),
        ];
        for (i, &(elem_size, block, input, filter_bytes)) in cases.iter().enumerate() {
            let back =
                bitshuffle_decompress(filter_bytes, elem_size, block, BshufCodec::Lz4, usize::MAX)
                    .unwrap();
            assert_eq!(back, input, "canonical BSLZ4 decode mismatch in case {i}");
        }
    }

    /// The LZ4 framing (header + per-block length-prefixed blocks + raw
    /// `n_elems % 8` leftover) must round-trip for inputs that exercise full
    /// blocks, a rounded final block, and a raw leftover simultaneously.
    #[cfg(feature = "lz4")]
    #[test]
    fn bitshuffle_lz4_framing_roundtrip() {
        // (elem_size, block_size_elems, n_elems): each yields full + last + leftover.
        for &(elem_size, block, n_elems) in &[
            (1usize, 16usize, 28usize),
            (2, 16, 28),
            (4, 8, 45),
            (2, 8, 100),
        ] {
            let data: Vec<u8> = (0..n_elems * elem_size)
                .map(|i| (i * 131 + 7) as u8)
                .collect();
            let comp = bitshuffle_compress(&data, elem_size, block, BshufCodec::Lz4).unwrap();
            let back = bitshuffle_decompress(&comp, elem_size, block, BshufCodec::Lz4, usize::MAX)
                .unwrap();
            assert_eq!(
                back, data,
                "lz4 framing roundtrip failed for es={elem_size} block={block} n={n_elems}"
            );
        }
    }

    // --- N-bit filter set_local tests ---
    #[test]
    fn nbit_atomic_cd_values_layout() {
        use crate::format::messages::datatype::ByteOrder;
        // 12-bit unsigned packed into a 2-byte fixed-point footprint.
        let dt = DatatypeMessage::FixedPoint {
            size: 2,
            byte_order: ByteOrder::LittleEndian,
            signed: false,
            bit_offset: 0,
            bit_precision: 12,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
        };
        assert!(FilterPipeline::nbit().filters[0].cd_values.is_empty());
        let pipeline = localized(FilterPipeline::nbit(), &dt, &[10, 10]);
        assert_eq!(pipeline.filters.len(), 1);
        let f = &pipeline.filters[0];
        assert_eq!(f.id, FILTER_NBIT);
        // [nparms, need_not_compress, d_nelmts, NBIT_ATOMIC, size, order,
        //  precision, offset]
        assert_eq!(f.cd_values, vec![8, 0, 100, 1, 2, 0, 12, 0]);

        // A full-precision atomic flags need_not_compress = 1 (pass-through).
        let full = DatatypeMessage::FixedPoint {
            size: 2,
            byte_order: ByteOrder::LittleEndian,
            signed: false,
            bit_offset: 0,
            bit_precision: 16,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
        };
        let cd = localized(FilterPipeline::nbit(), &full, &[100]).filters[0]
            .cd_values
            .clone();
        assert_eq!(cd[1], 1);

        // Big-endian maps to order code 1.
        let be = DatatypeMessage::FixedPoint {
            size: 2,
            byte_order: ByteOrder::BigEndian,
            signed: false,
            bit_offset: 0,
            bit_precision: 12,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
        };
        let cd = localized(FilterPipeline::nbit(), &be, &[100]).filters[0]
            .cd_values
            .clone();
        assert_eq!(cd[5], 1);
    }

    #[test]
    fn nbit_atomic_roundtrip_packs_12bit() {
        use crate::format::messages::datatype::ByteOrder;
        let n = 64usize;
        let dt = DatatypeMessage::FixedPoint {
            size: 2,
            byte_order: ByteOrder::LittleEndian,
            signed: false,
            bit_offset: 0,
            bit_precision: 12,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
        };
        let pipeline = localized(FilterPipeline::nbit(), &dt, &[n as u64]);
        // Values within 12-bit range, stored little-endian as u16.
        let mut data = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = ((i * 53 + 1) % 4096) as u16;
            data.extend_from_slice(&v.to_le_bytes());
        }
        let packed = apply_filters(&pipeline, &data).unwrap();
        // 12 of every 16 bits are kept, so the packed stream is shorter.
        assert!(
            packed.len() < data.len(),
            "nbit did not pack: {} >= {}",
            packed.len(),
            data.len()
        );
        let back = reverse_filters(&pipeline, &packed).unwrap();
        assert_eq!(back, data, "nbit 12-bit roundtrip mismatch");
    }

    #[test]
    fn scaleoffset_cd_values_layout() {
        use crate::format::messages::datatype::ByteOrder;
        let int = |sf| FilterPipeline::scaleoffset(ScaleType::Int, sf).unwrap();
        assert_eq!(int(0).filters[0].cd_values, [2, 0]);
        assert!(FilterPipeline::scaleoffset(ScaleType::Int, -1).is_none());
        // int32 LE, library-computed minbits: the layout libhdf5 stores for a
        // dataset created with `H5Pset_scaleoffset(H5Z_SO_INT, 0)`.
        let dt = DatatypeMessage::i32_type();
        let pipeline = localized(int(0), &dt, &[100]);
        let f = &pipeline.filters[0];
        assert_eq!(f.id, FILTER_SCALEOFFSET);
        // [scale_type, scale_factor, d_nelmts, class, size, sign, order,
        //  filavail, fill value ...]
        assert_eq!(
            f.cd_values,
            vec![2, 0, 100, 0, 4, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );

        // Unsigned drops the sign code; big-endian raises the order code.
        let be = DatatypeMessage::FixedPoint {
            size: 2,
            byte_order: ByteOrder::BigEndian,
            signed: false,
            bit_offset: 0,
            bit_precision: 16,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
        };
        let pipeline = localized(int(0), &be, &[8]);
        let f = &pipeline.filters[0];
        assert_eq!((f.cd_values[5], f.cd_values[6]), (0, 1));

        // A float carries the D-scale type and the digit count, and no sign.
        let dscale = FilterPipeline::scaleoffset(ScaleType::FloatDScale, 3).unwrap();
        let pipeline = localized(dscale.clone(), &DatatypeMessage::f64_type(), &[8]);
        assert_eq!(pipeline.filters[0].cd_values[..8], [0, 3, 8, 1, 8, 0, 0, 1]);

        // Classes the filter cannot describe are refused, as
        // H5Z__set_local_scaleoffset does.
        let mut refused = dscale;
        assert!(refused
            .set_local(&DatatypeMessage::fixed_string(4), &[8], &Fill::Default)
            .is_err());
    }

    /// The `d_nelmts` a pipeline is built with is what both directions read
    /// the chunk length from, so a pipeline and its chunk must agree.
    #[test]
    fn scaleoffset_pipeline_roundtrips_its_own_chunk() {
        let n = 40usize;
        let pipeline = localized(
            FilterPipeline::scaleoffset(ScaleType::Int, 0).unwrap(),
            &DatatypeMessage::i32_type(),
            &[n as u64],
        );
        let data: Vec<u8> = (0..n as i32)
            .flat_map(|i| (-40 + i * 3).to_le_bytes())
            .collect();
        let packed = apply_filters(&pipeline, &data).unwrap();
        assert!(
            packed.len() < data.len(),
            "scaleoffset did not pack: {} >= {}",
            packed.len(),
            data.len()
        );
        assert_eq!(reverse_filters(&pipeline, &packed).unwrap(), data);
    }

    // --- BitGroom golden test ---
    #[test]
    fn bitgroom_golden_f32() {
        let data = golden_f32_data();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_BITGROOM,
                flags: 0,
                cd_values: vec![3, 4, 0, 0, 0],
                name: None,
            }],
        };
        let quantized = apply_filters(&pipeline, &data).unwrap();
        assert_eq!(quantized.len(), data.len()); // same size

        // Verify values are close to originals (within NSD=3 precision)
        for i in 0..256 {
            let orig = f32::from_le_bytes([
                data[i * 4],
                data[i * 4 + 1],
                data[i * 4 + 2],
                data[i * 4 + 3],
            ]);
            let quant = f32::from_le_bytes([
                quantized[i * 4],
                quantized[i * 4 + 1],
                quantized[i * 4 + 2],
                quantized[i * 4 + 3],
            ]);
            if orig == 0.0 {
                continue;
            }
            let rel_err = ((quant - orig) / orig).abs();
            assert!(
                rel_err < 0.01,
                "value {} quantized to {}, rel_err={}",
                orig,
                quant,
                rel_err
            );
        }

        // Decompress is no-op
        let decompressed = reverse_filters(&pipeline, &quantized).unwrap();
        assert_eq!(decompressed, quantized);
    }

    // --- BitRound golden test ---
    #[test]
    fn bitround_golden_f64() {
        let data = golden_f64_data();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_BITROUND,
                flags: 0,
                cd_values: vec![4, 8, 0, 0, 0],
                name: None,
            }],
        };
        let quantized = apply_filters(&pipeline, &data).unwrap();
        assert_eq!(quantized.len(), data.len());

        for i in 0..128 {
            let orig = f64::from_le_bytes([
                data[i * 8],
                data[i * 8 + 1],
                data[i * 8 + 2],
                data[i * 8 + 3],
                data[i * 8 + 4],
                data[i * 8 + 5],
                data[i * 8 + 6],
                data[i * 8 + 7],
            ]);
            let quant = f64::from_le_bytes([
                quantized[i * 8],
                quantized[i * 8 + 1],
                quantized[i * 8 + 2],
                quantized[i * 8 + 3],
                quantized[i * 8 + 4],
                quantized[i * 8 + 5],
                quantized[i * 8 + 6],
                quantized[i * 8 + 7],
            ]);
            if orig == 0.0 {
                continue;
            }
            let rel_err = ((quant - orig) / orig).abs();
            assert!(
                rel_err < 0.001,
                "f64 {} quantized to {}, rel_err={}",
                orig,
                quant,
                rel_err
            );
        }
    }

    // --- LZ4 C-compatible framing golden test ---
    #[cfg(feature = "lz4")]
    #[test]
    fn lz4_c_framing_roundtrip() {
        let data = golden_f32_data();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_LZ4,
                flags: 0,
                cd_values: vec![1 << 20],
                name: None,
            }],
        };
        let compressed = apply_filters(&pipeline, &data).unwrap();
        // Verify C-compatible header: 8-byte BE orig_size + 4-byte BE block_size
        assert!(compressed.len() >= 12);
        let orig_from_header = u64::from_be_bytes([
            compressed[0],
            compressed[1],
            compressed[2],
            compressed[3],
            compressed[4],
            compressed[5],
            compressed[6],
            compressed[7],
        ]);
        assert_eq!(orig_from_header, data.len() as u64);

        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    #[cfg(feature = "lz4")]
    #[test]
    fn lz4_multi_block_roundtrip() {
        let data: Vec<u8> = (0..10000).map(|i| (i % 256) as u8).collect();
        // Small block size to force multiple blocks
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_LZ4,
                flags: 0,
                cd_values: vec![1024],
                name: None,
            }],
        };
        let compressed = apply_filters(&pipeline, &data).unwrap();
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    // --- BZIP2 roundtrip ---
    #[cfg(feature = "bzip2")]
    #[test]
    fn bzip2_roundtrip() {
        let data = golden_f32_data();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_BZIP2,
                flags: 0,
                cd_values: vec![9],
                name: None,
            }],
        };
        let compressed = apply_filters(&pipeline, &data).unwrap();
        assert!(compressed.len() < data.len());
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    /// The fixture is `bzip2 -9` 1.0.8 (C) output for `golden_f64_data`, so
    /// the pure-Rust backend writes the bytes a C-filter file holds.
    #[cfg(feature = "bzip2")]
    #[test]
    fn bzip2_matches_c_libbz2_bytes() {
        let c_bytes = include_bytes!("../../../tests/fixtures/golden_f64_bzip2_9.bz2");
        let data = golden_f64_data();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_BZIP2,
                flags: 0,
                cd_values: vec![9],
                name: None,
            }],
        };
        assert_eq!(apply_filters(&pipeline, &data).unwrap(), c_bytes);
        assert_eq!(reverse_filters(&pipeline, c_bytes).unwrap(), data);
    }

    // --- BLOSC roundtrip (LZ4, default) ---
    #[cfg(feature = "blosc")]
    #[test]
    fn blosc_roundtrip() {
        let data = golden_f32_data();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_BLOSC,
                flags: 0,
                cd_values: vec![2, 2, 4, data.len() as u32, 5, 1, BLOSC_LZ4],
                name: None,
            }],
        };
        let compressed = apply_filters(&pipeline, &data).unwrap();
        assert!(compressed.len() >= 16);
        assert_eq!(compressed[0], 2); // format version
        let nbytes =
            u32::from_le_bytes([compressed[4], compressed[5], compressed[6], compressed[7]]);
        assert_eq!(nbytes as usize, data.len());

        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    // --- BLOSC + BloscLZ ---
    #[cfg(feature = "blosc")]
    #[test]
    fn blosc_blosclz_roundtrip() {
        let data = golden_f32_data();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_BLOSC,
                flags: 0,
                cd_values: vec![2, 2, 4, data.len() as u32, 5, 1, BLOSC_BLOSCLZ],
                name: None,
            }],
        };
        let compressed = apply_filters(&pipeline, &data).unwrap();
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    // --- BLOSC + LZ4HC ---
    #[cfg(feature = "blosc")]
    #[test]
    fn blosc_lz4hc_roundtrip() {
        let data = golden_f32_data();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_BLOSC,
                flags: 0,
                cd_values: vec![2, 2, 4, data.len() as u32, 5, 1, BLOSC_LZ4HC],
                name: None,
            }],
        };
        let compressed = apply_filters(&pipeline, &data).unwrap();
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    // --- BLOSC + Snappy ---
    #[cfg(feature = "blosc")]
    #[test]
    fn blosc_snappy_roundtrip() {
        let data = golden_f32_data();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_BLOSC,
                flags: 0,
                cd_values: vec![2, 2, 4, data.len() as u32, 5, 1, BLOSC_SNAPPY],
                name: None,
            }],
        };
        let compressed = apply_filters(&pipeline, &data).unwrap();
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    // --- BLOSC + Zlib (requires deflate feature) ---
    #[cfg(all(feature = "blosc", feature = "deflate"))]
    #[test]
    fn blosc_zlib_roundtrip() {
        let data = golden_f32_data();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_BLOSC,
                flags: 0,
                cd_values: vec![2, 2, 4, data.len() as u32, 5, 1, BLOSC_ZLIB],
                name: None,
            }],
        };
        let compressed = apply_filters(&pipeline, &data).unwrap();
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    // --- BLOSC + Zstd (requires zstd feature) ---
    #[cfg(all(feature = "blosc", feature = "zstd"))]
    #[test]
    fn blosc_zstd_roundtrip() {
        let data = golden_f32_data();
        let pipeline = FilterPipeline {
            filters: vec![Filter {
                id: FILTER_BLOSC,
                flags: 0,
                cd_values: vec![2, 2, 4, data.len() as u32, 5, 1, BLOSC_ZSTD],
                name: None,
            }],
        };
        let compressed = apply_filters(&pipeline, &data).unwrap();
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    /// 2^30 one-byte blocks call for 4 GiB of bstarts, past a 32-bit
    /// `size_t`: the frame is refused on every width.
    #[cfg(feature = "blosc")]
    #[test]
    fn a_bstarts_table_past_size_t_is_refused_on_every_width() {
        let header = [
            &[2u8, 1, 0, 1][..],
            &(1u32 << 30).to_le_bytes(),
            &1u32.to_le_bytes(),
            &16u32.to_le_bytes(),
        ]
        .concat();
        match blosc_frame(&header, &[]) {
            Err(FormatError::InvalidData(why)) => assert!(why.contains("bstarts"), "{why}"),
            _ => panic!("a 4 GiB bstarts table was taken"),
        }
    }

    /// A BloscLZ match whose 255-runs sum past `u32` is longer than any
    /// output on every width.
    #[cfg(feature = "blosc")]
    #[test]
    fn a_blosclz_match_past_u32_is_refused_on_every_width() {
        let mut input = vec![0x00, b'x', 0xE0];
        input.resize(input.len() + u32::MAX as usize / 255 + 1, 255);
        input.extend([0, 0]);
        assert_eq!(blosclz_decompress(&input, &mut [0; 64]), None);
    }

    /// Every match copy decodes as a byte at a time does: periods 1 to 40,
    /// lengths up to 300, with the output ending 1 to 40 bytes past it.
    #[cfg(feature = "blosc")]
    #[test]
    fn blosclz_matches_decode_as_a_byte_at_a_time() {
        fn literals(stream: &mut Vec<u8>, bytes: &[u8]) {
            for run in bytes.chunks(32) {
                stream.push(run.len() as u8 - 1);
                stream.extend(run);
            }
        }
        let lens = (3..=40).chain([100, 300]);
        for period in 1..=40usize {
            for len in lens.clone() {
                for tail in [1usize, 8, 15, 16, 17, 40] {
                    let head: Vec<u8> = (0..period).map(|i| (i * 37 + 11) as u8).collect();
                    let ends: Vec<u8> = (0..tail).map(|i| (i * 53 + 7) as u8).collect();
                    let mut stream = Vec::new();
                    literals(&mut stream, &head);
                    let back = period - 1;
                    if len < 9 {
                        stream.push(((len - 2) << 5 | back >> 8) as u8);
                    } else {
                        stream.push((7 << 5 | back >> 8) as u8);
                        stream.extend(std::iter::repeat_n(255, (len - 9) / 255));
                        stream.push(((len - 9) % 255) as u8);
                    }
                    stream.push(back as u8);
                    literals(&mut stream, &ends);
                    let mut want = head.clone();
                    for _ in 0..len {
                        want.push(want[want.len() - period]);
                    }
                    want.extend(&ends);
                    let n = want.len();
                    let mut got = vec![0xA5; n];
                    assert_eq!(blosclz_decompress(&stream, &mut got), Some(n));
                    assert!(got == want, "period {period} len {len} tail {tail}");
                    let mut fresh = vec![std::mem::MaybeUninit::uninit(); n];
                    assert_eq!(blosclz_decompress(&stream, &mut fresh), Some(n));
                    // SAFETY: the decoder stored every byte it counted.
                    let fresh: Vec<u8> = fresh.iter().map(|b| unsafe { b.assume_init() }).collect();
                    assert!(
                        fresh == want,
                        "fresh: period {period} len {len} tail {tail}"
                    );
                }
            }
        }
    }

    // --- BloscLZ pure roundtrip (no shuffle) ---
    #[cfg(feature = "blosc")]
    #[test]
    fn blosclz_pure_roundtrip() {
        let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        let mut compressed = vec![0u8; data.len()];
        let v = blosclz::Version::V251 { split: true };
        let n = blosclz::compress(v, 5, &data, &mut compressed, &mut Vec::new());
        assert!(n > 0);
        let mut decompressed = vec![0u8; data.len()];
        assert_eq!(
            blosclz_decompress(&compressed[..n], &mut decompressed),
            Some(data.len())
        );
        assert_eq!(decompressed, data);
    }

    // --- BloscLZ with highly compressible data ---
    #[cfg(feature = "blosc")]
    #[test]
    fn blosclz_repeated_data() {
        let data = vec![42u8; 8192];
        let mut compressed = vec![0u8; data.len()];
        let v = blosclz::Version::V251 { split: true };
        let n = blosclz::compress(v, 5, &data, &mut compressed, &mut Vec::new());
        assert!(n > 0 && n < data.len());
        let mut decompressed = vec![0u8; data.len()];
        assert_eq!(
            blosclz_decompress(&compressed[..n], &mut decompressed),
            Some(data.len())
        );
        assert_eq!(decompressed, data);
    }

    // --- BloscLZ golden tests: decompress data produced by C blosclz_compress ---
    #[cfg(feature = "blosc")]
    #[test]
    fn blosclz_golden_decompress_rle() {
        // C blosclz_compress(5, [0x42; 512], ..., 0) -> 12 bytes
        let compressed: &[u8] = &[
            0x23, 0x42, 0x42, 0x42, 0x42, 0xe0, 0xff, 0xf2, 0x03, 0x01, 0x42, 0x42,
        ];
        let expected = vec![0x42u8; 512];
        let mut decompressed = vec![0u8; 512];
        assert_eq!(blosclz_decompress(compressed, &mut decompressed), Some(512));
        assert_eq!(decompressed, expected);
    }

    #[cfg(feature = "blosc")]
    #[test]
    fn blosclz_golden_decompress_pattern16() {
        // C blosclz_compress(9, [i%16; 1024], ..., 0) -> 26 bytes
        let compressed: &[u8] = &[
            0x2f, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c,
            0x0d, 0x0e, 0x0f, 0xe0, 0xff, 0xff, 0xff, 0xe8, 0x0f, 0x01, 0x0e, 0x0f,
        ];
        let expected: Vec<u8> = (0..1024).map(|i| (i % 16) as u8).collect();
        let mut decompressed = vec![0u8; 1024];
        assert_eq!(
            blosclz_decompress(compressed, &mut decompressed),
            Some(1024)
        );
        assert_eq!(decompressed, expected);
    }

    #[cfg(feature = "blosc")]
    #[test]
    fn blosclz_golden_decompress_pattern4() {
        // C blosclz_compress(5, [i%4; 1024], ..., 0) -> 14 bytes
        let compressed: &[u8] = &[
            0x23, 0x00, 0x01, 0x02, 0x03, 0xe0, 0xff, 0xff, 0xff, 0xf4, 0x03, 0x01, 0x02, 0x03,
        ];
        let expected: Vec<u8> = (0..1024).map(|i| (i % 4) as u8).collect();
        let mut decompressed = vec![0u8; 1024];
        assert_eq!(
            blosclz_decompress(compressed, &mut decompressed),
            Some(1024)
        );
        assert_eq!(decompressed, expected);
    }

    #[cfg(feature = "blosc")]
    #[test]
    fn blosclz_golden_decompress_mixed() {
        // C blosclz_compress(5, mixed 2048-byte pattern, ..., 0) -> 40 bytes
        let compressed: &[u8] = &[
            0x23, 0xaa, 0xaa, 0xaa, 0xaa, 0xe0, 0xff, 0xf4, 0x03, 0x07, 0x00, 0x01, 0x02, 0x03,
            0x04, 0x05, 0x06, 0x07, 0xe0, 0xff, 0xf0, 0x07, 0x00, 0xbb, 0xe0, 0xff, 0xf7, 0x00,
            0x03, 0x00, 0x01, 0x02, 0x03, 0xe0, 0xff, 0xf2, 0x03, 0x01, 0x02, 0x03,
        ];
        let mut expected = vec![0u8; 2048];
        expected[..512].fill(0xAA);
        for (i, v) in expected[512..1024].iter_mut().enumerate() {
            *v = ((512 + i) % 8) as u8;
        }
        expected[1024..1536].fill(0xBB);
        for (i, v) in expected[1536..2048].iter_mut().enumerate() {
            *v = ((1536 + i) % 4) as u8;
        }
        let mut decompressed = vec![0u8; 2048];
        assert_eq!(
            blosclz_decompress(compressed, &mut decompressed),
            Some(2048)
        );
        assert_eq!(decompressed, expected);
    }

    // --- c-blosc 1.12.0 frames (tests/fixtures/gen_blosc.py) ---

    /// `make_input` of gen_blosc.py: kind 0 smooth, 1 random, 2 smooth with
    /// a random tail.
    #[cfg(feature = "blosc")]
    fn blosc_fixture_input(kind: u8, nbytes: usize, typesize: usize) -> Vec<u8> {
        let mut x = 0x9E37_79B9 ^ nbytes as u32 ^ ((typesize as u32) << 20) ^ ((kind as u32) << 28);
        let mut step = || {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            x >> 16
        };
        let mut out = vec![0u8; nbytes];
        if kind == 1 {
            out.iter_mut().for_each(|b| *b = step() as u8);
            return out;
        }
        let w = typesize.min(8);
        let n = nbytes / w;
        for i in 0..n {
            let v = ((i / 7) % 50) as u64 * 3 + u64::from((step() & 1023) == 0);
            out[i * w..(i + 1) * w].copy_from_slice(&v.to_le_bytes()[..w]);
        }
        out[n * w..].fill(0xA5);
        if kind == 2 {
            out[nbytes - 1500..]
                .iter_mut()
                .for_each(|b| *b = step() as u8);
        }
        out
    }

    /// The records of a gen_blosc.py container: (cd_values, kind, nbytes,
    /// frame).
    #[cfg(feature = "blosc")]
    fn blosc_fixture_records(blob: &[u8]) -> Vec<(Vec<u32>, u8, usize, &[u8])> {
        assert_eq!(&blob[..8], b"BLOSCFX1");
        let mut pos = 8;
        let mut records = Vec::new();
        while pos < blob.len() {
            let h = &blob[pos..pos + 16];
            let u16_at = |at: usize| u16::from_le_bytes([h[at], h[at + 1]]) as u32;
            let u32_at = |at: usize| u32::from_le_bytes(h[at..at + 4].try_into().unwrap());
            let (compcode, shuffle, typesize, clevel, kind) =
                (h[0] as u32, h[1] as u32, u16_at(2), h[4] as u32, h[5]);
            let (nbytes, len) = (u32_at(8), u32_at(12) as usize);
            let cd = vec![2, 2, typesize, nbytes, clevel, shuffle, compcode];
            records.push((cd, kind, nbytes as usize, &blob[pos + 16..pos + 16 + len]));
            pos += 16 + len;
        }
        records
    }

    /// Every c-blosc 1.12.0 frame decodes, whole and into a short window,
    /// and so does this crate's frame of the same input. A MEMCPYED frame
    /// does not shrink the chunk, so a mandatory filter writes the copy.
    #[cfg(feature = "blosc")]
    #[test]
    fn blosc_frames_from_c_blosc_1_12() {
        let blob = include_bytes!("../../../tests/fixtures/blosc_c1120.bin");
        let mut decoded = [0usize; 6];
        for (cd, kind, nbytes, frame) in blosc_fixture_records(blob) {
            let compcode = cd[6];
            if blosc_compformat(compcode).is_err() {
                continue; // a sub-codec feature is off
            }
            let ctx = format!("cd {cd:?} kind {kind}");
            let input = blosc_fixture_input(kind, nbytes, cd[2] as usize);
            let pipeline = FilterPipeline {
                filters: vec![Filter {
                    id: FILTER_BLOSC,
                    flags: 0,
                    cd_values: cd.clone(),
                    name: None,
                }],
            };
            assert_eq!(reverse_filters(&pipeline, frame).unwrap(), input, "{ctx}");
            let mut out = vec![0u8; nbytes];
            let n = reverse_filters_masked_into(&pipeline, frame, 0, &mut out).unwrap();
            assert_eq!((n, &out), (nbytes, &input), "{ctx} into");
            let mut short = vec![0u8; nbytes / 3];
            assert!(
                reverse_filters_masked_into(&pipeline, frame, 0, &mut short).is_err(),
                "{ctx} short"
            );
            // Only the frame's last stream is past its end.
            assert!(
                reverse_filters(&pipeline, &frame[..frame.len() - 1]).is_err(),
                "{ctx}"
            );

            let mut room = vec![0u8; nbytes + BLOSC_MAX_OVERHEAD];
            let n = blosc_compress_into(&input, &pipeline.filters[0], &mut room).unwrap();
            let ours = &room[..n];
            if frame[2] & BLOSC_MEMCPYED != 0 {
                assert_eq!(
                    apply_filters(&pipeline, &input).unwrap(),
                    ours,
                    "{ctx} filter"
                );
            }
            for f in [frame, ours] {
                assert!(
                    matches!(blosc_frame(f, &cd), Ok(BloscStored::Frame(_))),
                    "{ctx} read as 0.7.8's"
                );
            }
            assert_eq!(
                reverse_filters(&pipeline, ours).unwrap(),
                input,
                "{ctx} ours"
            );
            decoded[compcode as usize] += 1;
        }
        // blosclz, lz4 and lz4hc, snappy; zlib and zstd with their features
        assert_eq!(decoded[..4], [49, 37, 37, 37]);
        #[cfg(feature = "deflate")]
        assert_eq!(decoded[4], 37);
        #[cfg(feature = "zstd")]
        assert_eq!(decoded[5], 37);
    }

    /// With C's `nbytes + 16` room, `blosc_compress_ctx` writes c-blosc
    /// 1.12.0's MEMCPYED frame for an input under 128 bytes, one at clevel 0
    /// and noise, which a mandatory filter writes and an optional one
    /// refuses as not shrinking the chunk; a byte less room is C's 0. The
    /// header may differ in DONT_SPLIT alone: 1.12.0 splits only BloscLZ
    /// and Snappy blocks, 1.21.6, whose rule this crate follows, all but
    /// zstd's, and a MEMCPYED frame's reader ignores it.
    #[cfg(feature = "blosc")]
    #[test]
    fn blosc_compress_ctx_writes_c_blosc_memcpyed_frames() {
        use std::collections::BTreeSet;
        let blob = include_bytes!("../../../tests/fixtures/blosc_c1120.bin");
        let compressors = [
            BloscCompressor::BloscLz,
            BloscCompressor::Lz4,
            BloscCompressor::Lz4Hc,
            BloscCompressor::Snappy,
            BloscCompressor::Zlib,
            BloscCompressor::Zstd,
        ];
        let shuffles = [BloscShuffle::None, BloscShuffle::Byte, BloscShuffle::Bit];
        let header = |frame: &[u8]| {
            let mut h = frame[..BLOSC_MAX_OVERHEAD].to_vec();
            h[2] &= !BLOSC_DONT_SPLIT;
            h
        };
        let mut cases = BTreeSet::new();
        let mut codes = BTreeSet::new();
        for (cd, kind, nbytes, frame) in blosc_fixture_records(blob) {
            if blosc_compformat(cd[6]).is_err() {
                continue;
            }
            codes.insert(cd[6]);
            let case = match (nbytes < BLOSC_MIN_BUFFERSIZE, cd[4], kind) {
                (true, _, _) => "small",
                (_, 0, _) => "clevel 0",
                (_, _, 1) => "noise",
                _ => continue,
            };
            let ctx = format!("cd {cd:?} {case}");
            let input = blosc_fixture_input(kind, nbytes, cd[2] as usize);
            let compress = |destsize| {
                blosc_compress_ctx(
                    cd[4],
                    shuffles[cd[5] as usize],
                    cd[2] as usize,
                    &input,
                    destsize,
                    compressors[cd[6] as usize],
                    1,
                )
            };
            let ours = compress(nbytes + BLOSC_MAX_OVERHEAD).unwrap();
            assert!(frame[2] & BLOSC_MEMCPYED != 0, "{ctx}");
            assert_eq!(ours.len(), nbytes + BLOSC_MAX_OVERHEAD, "{ctx}");
            assert_eq!(header(&ours), header(frame), "{ctx}");
            assert!(
                ours[BLOSC_MAX_OVERHEAD..] == frame[BLOSC_MAX_OVERHEAD..],
                "{ctx}"
            );
            assert!(compress(nbytes + BLOSC_MAX_OVERHEAD - 1).is_err(), "{ctx}");
            let pipeline = |flags| FilterPipeline {
                filters: vec![Filter {
                    id: FILTER_BLOSC,
                    flags,
                    cd_values: cd.clone(),
                    name: None,
                }],
            };
            assert_eq!(
                apply_filters(&pipeline(FLAG_MANDATORY), &input).unwrap(),
                ours,
                "{ctx} mandatory filter"
            );
            assert!(
                apply_filters(&pipeline(FLAG_OPTIONAL), &input).is_err(),
                "{ctx} optional filter"
            );
            cases.insert((cd[6], case));
        }
        let want: BTreeSet<_> = codes
            .iter()
            .flat_map(|&c| ["small", "clevel 0", "noise"].map(|case| (c, case)))
            .collect();
        assert_eq!(cases, want);
    }

    /// A mandatory blosc writes the frame an optional one does, C's, and the
    /// MEMCPYED copy only where that fails. The sweep moves the room left
    /// for Snappy's last stream across its worst case, where `nbytes + 16`
    /// room would compress a stream C stores raw.
    #[cfg(feature = "blosc")]
    #[test]
    fn a_mandatory_blosc_writes_c_frames() {
        let nbytes = 16384;
        let noise = blosc_fixture_input(1, nbytes, 4);
        let smooth = blosc_fixture_input(0, nbytes, 4);
        let filter = |flags| Filter {
            id: FILTER_BLOSC,
            flags,
            cd_values: vec![2, 2, 4, nbytes as u32, 5, 0, BLOSC_SNAPPY],
            name: None,
        };
        let pipeline = |flags| FilterPipeline {
            filters: vec![filter(flags)],
        };
        let (mut kept, mut copied, mut wider) = (0, 0, 0);
        for x in 0..4096 {
            let mut input = noise[..8192].to_vec();
            input.extend_from_slice(&smooth[8192..8192 + x]);
            input.extend_from_slice(&noise[8192 + x..12288]);
            input.extend_from_slice(&smooth[12288..]);
            let got = apply_filters(&pipeline(FLAG_MANDATORY), &input).unwrap();
            let Ok(c) = apply_filters(&pipeline(FLAG_OPTIONAL), &input) else {
                assert_eq!(got.len(), nbytes + BLOSC_MAX_OVERHEAD, "x {x}");
                assert_eq!(got[2] & BLOSC_MEMCPYED, BLOSC_MEMCPYED, "x {x}");
                assert!(got[BLOSC_MAX_OVERHEAD..] == input[..], "x {x}");
                copied += 1;
                continue;
            };
            assert!(got == c, "x {x}");
            kept += 1;
            let mut room = vec![0u8; nbytes + BLOSC_MAX_OVERHEAD];
            let n = blosc_compress_into(&input, &filter(FLAG_MANDATORY), &mut room).unwrap();
            wider += usize::from(room[..n] != c[..]);
        }
        assert!(
            kept > 0 && copied > 0 && wider > 0,
            "{kept} {copied} {wider}"
        );
    }

    /// `numinternalthreads` changes who runs the blocks, never the bytes:
    /// every codec, zstd included, writes one frame on 1, 2, 3 or 8 threads,
    /// and `blosc_decompress_ctx` reads it back, and every c-blosc 1.12.0
    /// frame, on any of them. Zero threads, or a `dest` short of nbytes, is
    /// an error.
    #[cfg(feature = "blosc")]
    #[test]
    fn blosc_ctx_threads_change_no_byte() {
        let compressors = [
            BloscCompressor::BloscLz,
            BloscCompressor::Lz4,
            BloscCompressor::Lz4Hc,
            BloscCompressor::Snappy,
            BloscCompressor::Zlib,
            BloscCompressor::Zstd,
        ];
        let nbytes = 1_050_000;
        let input = blosc_fixture_input(2, nbytes, 4);
        let mut tested = Vec::new();
        for compressor in compressors {
            if blosc_compformat(compressor as u32).is_err() {
                continue;
            }
            let ctx = format!("{compressor:?}");
            let compress = |threads| {
                blosc_compress_ctx(
                    1,
                    BloscShuffle::Byte,
                    4,
                    &input,
                    nbytes + BLOSC_MAX_OVERHEAD,
                    compressor,
                    threads,
                )
            };
            let frame = compress(1).unwrap();
            assert!(frame.len() < nbytes, "{ctx} compresses");
            assert!(
                blosc_frame(&frame, &[]).unwrap().frame().nblocks > 3,
                "{ctx}"
            );
            for threads in [2, 3, 8] {
                assert!(compress(threads).unwrap() == frame, "{ctx} {threads}");
            }
            assert!(compress(0).is_err(), "{ctx}");
            for threads in [1, 2, 8] {
                let mut out = vec![0u8; nbytes + 1];
                assert_eq!(
                    blosc_decompress_ctx(&frame, &mut out, threads).unwrap(),
                    nbytes,
                    "{ctx} {threads}"
                );
                assert!(out[..nbytes] == input[..], "{ctx} {threads}");
            }
            let mut short = vec![0u8; nbytes - 1];
            assert!(
                blosc_decompress_ctx(&frame, &mut short, 1).is_err(),
                "{ctx}"
            );
            let mut out = vec![0u8; nbytes];
            assert!(blosc_decompress_ctx(&frame, &mut out, 0).is_err(), "{ctx}");
            tested.push(compressor);
        }
        #[cfg(feature = "zstd")]
        assert!(tested.contains(&BloscCompressor::Zstd));

        let blob = include_bytes!("../../../tests/fixtures/blosc_c1120.bin");
        for (cd, kind, nbytes, frame) in blosc_fixture_records(blob) {
            if blosc_compformat(cd[6]).is_err() {
                continue;
            }
            let input = blosc_fixture_input(kind, nbytes, cd[2] as usize);
            for threads in [1, 4] {
                let mut out = vec![0u8; nbytes];
                let n = blosc_decompress_ctx(frame, &mut out, threads).unwrap();
                assert_eq!((n, &out), (nbytes, &input), "cd {cd:?} {threads}");
            }
        }
    }

    /// One thread, or one block, runs inline; `n` threads cap the pool's
    /// tasks at `n` whatever the frame's size; the filter keeps its size
    /// threshold and the whole pool.
    #[cfg(feature = "blosc")]
    #[test]
    fn blosc_threads_pick_inline_or_capped_pool() {
        let frame = |nbytes| BloscFrame::new(0, 4, nbytes, 64 * 1024);
        let (small, big) = (frame(256 * 1024), frame(BLOSC_POOL_MIN_ENCODE));
        let ctx = |n| BloscThreads::ctx(n).unwrap();
        assert!(BloscThreads::ctx(0).is_err());
        assert_eq!(ctx(1).pool_tasks(&big, BLOSC_POOL_MIN_ENCODE), None);
        assert_eq!(ctx(3).pool_tasks(&small, BLOSC_POOL_MIN_ENCODE), Some(3));
        assert_eq!(ctx(3).pool_tasks(&frame(1000), BLOSC_POOL_MIN_ENCODE), None);
        let pool = BloscThreads::Pool;
        assert_eq!(pool.pool_tasks(&small, BLOSC_POOL_MIN_ENCODE), None);
        assert_eq!(
            pool.pool_tasks(&big, BLOSC_POOL_MIN_ENCODE),
            Some(usize::MAX)
        );
    }

    /// The pool's waves write the frame the serial loop writes: from
    /// compressible blocks; from blocks stored raw until the room left is
    /// short of a worst case and the serial loop fits the compressible last
    /// one; and from input that ends up MEMCPYED.
    #[cfg(feature = "blosc")]
    #[test]
    fn blosc_pooled_waves_write_the_serial_frame() {
        let nbytes = 1_050_000;
        let mut x = 1u32;
        let random: Vec<u8> = (0..nbytes)
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
                (x >> 16) as u8
            })
            .collect();
        // 32 or 16 whole blocks of noise, the leftover block zeros.
        let mut tail = random.clone();
        tail[nbytes - nbytes % (32 * 1024)..].fill(0);
        let smooth = blosc_fixture_input(0, nbytes, 4);
        let codes = [
            BLOSC_BLOSCLZ,
            BLOSC_LZ4,
            BLOSC_LZ4HC,
            BLOSC_SNAPPY,
            BLOSC_ZLIB,
            BLOSC_ZSTD,
        ];
        for compcode in codes {
            if blosc_compformat(compcode).is_err() {
                continue;
            }
            for (name, input) in [("smooth", &smooth), ("tail", &tail), ("random", &random)] {
                let filter = Filter {
                    id: FILTER_BLOSC,
                    flags: 0,
                    cd_values: vec![2, 2, 4, nbytes as u32, 5, 1, compcode],
                    name: None,
                };
                let mut room = vec![0u8; nbytes + BLOSC_MAX_OVERHEAD];
                let len = blosc_compress_into(input, &filter, &mut room).unwrap();
                let ours = &room[..len];
                let blocksize = u32::from_le_bytes(ours[8..12].try_into().unwrap()) as usize;
                let frame = BloscFrame::new(ours[2] & !BLOSC_MEMCPYED, 4, nbytes, blocksize);
                let mut serial = vec![0u8; nbytes + BLOSC_MAX_OVERHEAD];
                let start = BLOSC_MAX_OVERHEAD + 4 * frame.nblocks;
                let p = BloscParams::new(BloscRelease::C1, frame, 5, compcode);
                let n = blosc_compress_serial(&p, input, &mut serial, 0, start).unwrap();
                let ctx = format!("compcode {compcode} {name}");
                if n == 0 {
                    assert!(ours[2] & BLOSC_MEMCPYED != 0, "{ctx}");
                } else {
                    assert_eq!(ours.len(), n, "{ctx}");
                    assert!(ours[16..] == serial[16..n], "{ctx}");
                }
                // Snappy expands noise: its tail frame overflows too.
                let memcpyed = name == "random" || name == "tail" && compcode == BLOSC_SNAPPY;
                assert_eq!(n == 0, memcpyed, "{ctx}");
            }
        }
    }

    /// `apply_filters_into` writes what `apply_filters` returns into any
    /// destination that holds it, one of its length or with room to spare,
    /// and refuses one a byte short, blosc last or not.
    #[cfg(feature = "blosc")]
    #[test]
    fn apply_filters_into_matches_apply_filters() {
        let blob = include_bytes!("../../../tests/fixtures/blosc_c1120.bin");
        let shuffle = Filter {
            id: FILTER_SHUFFLE,
            flags: 0,
            cd_values: vec![4],
            name: None,
        };
        for (cd, kind, nbytes, _) in blosc_fixture_records(blob) {
            if blosc_compformat(cd[6]).is_err() {
                continue;
            }
            let input = blosc_fixture_input(kind, nbytes, cd[2] as usize);
            let blosc = Filter {
                id: FILTER_BLOSC,
                flags: 0,
                cd_values: cd.clone(),
                name: None,
            };
            for filters in [vec![blosc.clone()], vec![shuffle.clone(), blosc.clone()]] {
                let pipeline = FilterPipeline { filters };
                let mut out = vec![0u8; 2 * nbytes + 16];
                let Ok(want) = apply_filters(&pipeline, &input) else {
                    assert!(
                        apply_filters_into(&pipeline, &input, &mut out).is_err(),
                        "cd {cd:?}"
                    );
                    continue;
                };
                let n = apply_filters_into(&pipeline, &input, &mut out).unwrap();
                assert_eq!(&out[..n], &want[..], "cd {cd:?}");
                let mut exact = vec![0u8; want.len()];
                let n = apply_filters_into(&pipeline, &input, &mut exact).unwrap();
                assert_eq!((n, &exact), (want.len(), &want), "cd {cd:?} exact");
                let mut short = vec![0u8; want.len() - 1];
                assert!(
                    matches!(
                        apply_filters_into(&pipeline, &input, &mut short),
                        Err(FormatError::BufferTooShort { .. })
                    ),
                    "cd {cd:?}"
                );
            }
        }
        // A frame that does not shrink the chunk fails an optional filter
        // and is stored MEMCPYED by a mandatory one, however large `out` is.
        let noise = blosc_fixture_input(1, 4096, 4);
        let mut out = [0u8; 3 * 4096];
        for compcode in 0..6 {
            if blosc_compformat(compcode).is_err() {
                continue;
            }
            for shuffle in 0..3 {
                let pipeline = |flags| FilterPipeline {
                    filters: vec![Filter {
                        id: FILTER_BLOSC,
                        flags,
                        cd_values: vec![2, 2, 4, 4096, 5, shuffle, compcode],
                        name: None,
                    }],
                };
                let ctx = format!("compcode {compcode} shuffle {shuffle}");
                assert!(
                    apply_filters_into(&pipeline(FLAG_OPTIONAL), &noise, &mut out).is_err(),
                    "{ctx}"
                );
                let want = apply_filters(&pipeline(FLAG_MANDATORY), &noise).unwrap();
                let n = apply_filters_into(&pipeline(FLAG_MANDATORY), &noise, &mut out).unwrap();
                assert_eq!(&out[..n], &want[..], "{ctx}");
                assert_eq!(
                    (n, out[2] & BLOSC_MEMCPYED),
                    (4096 + 16, BLOSC_MEMCPYED),
                    "{ctx}"
                );
                assert!(out[16..n] == noise[..], "{ctx}");
            }
        }

        // A last stage without its own encoder-into is copied in whole.
        let pipeline = FilterPipeline {
            filters: vec![shuffle],
        };
        let data = golden_f32_data();
        let mut out = vec![0u8; data.len()];
        let n = apply_filters_into(&pipeline, &data, &mut out).unwrap();
        assert_eq!(out[..n], apply_filters(&pipeline, &data).unwrap()[..]);
        assert!(apply_filters_into(&pipeline, &data, &mut out[1..]).is_err());
        let empty = FilterPipeline { filters: vec![] };
        assert_eq!(
            apply_filters_into(&empty, &data, &mut out).unwrap(),
            data.len()
        );
        assert_eq!(out, data);
    }

    /// Corrupt frames fail without a panic.
    #[cfg(feature = "blosc")]
    #[test]
    fn blosc_corrupt_frames_fail() {
        let blob = include_bytes!("../../../tests/fixtures/blosc_c1120.bin");
        for (cd, _, nbytes, frame) in blosc_fixture_records(blob) {
            if blosc_compformat(cd[6]).is_err() {
                continue;
            }
            let mut out = vec![0u8; nbytes];
            for cut in [0, 15, 16, 17, frame.len() / 2] {
                let cut = cut.min(frame.len() - 1);
                assert!(
                    blosc_decompress_into(&frame[..cut], &cd, &mut out, BloscThreads::Pool)
                        .is_err(),
                    "cut {cut}"
                );
            }
            if nbytes > 100_000 {
                continue; // the flips below are slow on the 1 MB frames
            }
            let mut bad = frame.to_vec();
            for at in 16..bad.len().min(16 + 4 * 8 + 32) {
                bad[at] ^= 0x5A;
                let _ = blosc_decompress_into(&bad, &cd, &mut out, BloscThreads::Pool);
                bad[at] ^= 0x5A;
            }
        }
    }

    // --- Shuffle + BZIP2 combined golden test ---
    #[cfg(feature = "bzip2")]
    #[test]
    fn shuffle_bzip2_combined_roundtrip() {
        let data = golden_f64_data();
        let pipeline = FilterPipeline {
            filters: vec![
                Filter {
                    id: FILTER_SHUFFLE,
                    flags: 0,
                    cd_values: vec![8],
                    name: None,
                },
                Filter {
                    id: FILTER_BZIP2,
                    flags: 0,
                    cd_values: vec![9],
                    name: None,
                },
            ],
        };
        let compressed = apply_filters(&pipeline, &data).unwrap();
        assert!(compressed.len() < data.len());
        let decompressed = reverse_filters(&pipeline, &compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    // --- Filter pipeline encode/decode with new IDs ---
    #[test]
    fn encode_decode_all_filter_ids() {
        for &(id, ref cd) in &[
            (FILTER_LZF, vec![4u32, 0, 1024]),
            (FILTER_BSHUF, vec![0, 0, 4, 128, 0]),
            (FILTER_BITGROOM, vec![3, 4, 0, 0, 0]),
            (FILTER_BITROUND, vec![3, 8, 0, 0, 0]),
            (FILTER_BLOSC, vec![2, 2, 4, 1024, 5, 1, 1]),
            (FILTER_BZIP2, vec![9]),
        ] {
            let pipeline = FilterPipeline {
                filters: vec![Filter {
                    id,
                    flags: 0,
                    cd_values: cd.to_vec(),
                    name: None,
                }],
            };
            let encoded = pipeline.encode();
            let (decoded, _) = FilterPipeline::decode(&encoded).unwrap();
            assert_eq!(decoded.filters[0].id, id);
        }
    }

    #[test]
    fn missing_encoder_calls_unregistered_what_the_encoder_has_no_arm_for() {
        for id in 0..=u16::MAX {
            let filter = Filter {
                id,
                flags: FLAG_MANDATORY,
                cd_values: vec![],
                name: None,
            };
            let no_arm = matches!(
                apply_single_filter(&filter, &[0; 8], Pass::Forward),
                Err(FormatError::UnsupportedFeature(m)) if m == format!("filter id {id}")
            );
            assert_eq!(
                filter.missing_encoder() == Some(MissingEncoder::Unregistered),
                no_arm,
                "filter {id}"
            );
        }
    }
}
