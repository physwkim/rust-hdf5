//! The Blosc2 filter (32026) as hdf5plugin 6.0.0 runs it
//! (`lib/HDF5-Blosc2/src/blosc2_filter.c` over its `lib/c-blosc2`): a chunk
//! is a contiguous frame of a super-chunk, and an N-D chunk a B2ND array
//! whose own chunk holds blocks in C order, each padded to the block shape.

use super::{
    blosc_shuffle_block, past_limit, with_blosc_scratch, with_blosc_scratch_or, BloscScratch,
    BLOSC_DOBITSHUFFLE, BLOSC_DONT_SPLIT, BLOSC_DOSHUFFLE, BLOSC_MEMCPYED, BLOSC_SNAPPY_FORMAT,
};
use crate::format::shuffle::{bitunshuffle_block_into, BitshuffleScratch};
use crate::format::{FormatError, FormatResult};

const MIN_HEADER: usize = 16;
const EXT_HEADER: usize = 32;
const VERSION_FORMAT: u8 = 5;
const VERSION_FORMAT_ALPHA: u8 = 3;
const VERSION_FORMAT_BLOSC1: u8 = 2;
const MAX_BLOCKSIZE: i64 = 536_866_816;
const MAX_TYPESIZE: i64 = MAX_BLOCKSIZE;
/// Past this the chunk machinery treats elements as bytes.
const MAX_SPLIT_TYPESIZE: usize = 255;
const MAX_DIM: usize = 8;
const MAX_METALAYERS: usize = 16;
const MAX_VLMETALAYERS: i16 = 8 * 1024;

const DODELTA: u8 = 0x8;
const UDCODEC_FORMAT: u8 = 6;

const NOFILTER: u8 = 0;
const SHUFFLE: u8 = 1;
const BITSHUFFLE: u8 = 2;
const DELTA: u8 = 3;
const TRUNC_PREC: u8 = 4;

const USEDICT: u8 = 0x1;
const LAZY: u8 = 0x8;
const INSTR_CODEC: u8 = 0x80;

const SPECIAL_ZERO: u8 = 1;
const SPECIAL_NAN: u8 = 2;
const SPECIAL_VALUE: u8 = 3;
const SPECIAL_UNINIT: u8 = 4;

const FRAME_HEADER_MINLEN: usize = 87;
const FRAME_TRAILER_MINLEN: usize = 25;

fn bad(what: impl std::fmt::Display) -> FormatError {
    FormatError::InvalidData(format!("blosc2: {what}"))
}

fn unsupported(what: impl std::fmt::Display) -> FormatError {
    FormatError::UnsupportedFeature(format!("blosc2: {what}"))
}

fn le_i32(b: &[u8], at: usize) -> i32 {
    i32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn be_u16(b: &[u8], at: usize) -> u16 {
    u16::from_be_bytes(b[at..at + 2].try_into().unwrap())
}

fn be_i32(b: &[u8], at: usize) -> i32 {
    i32::from_be_bytes(b[at..at + 4].try_into().unwrap())
}

fn be_i64(b: &[u8], at: usize) -> i64 {
    i64::from_be_bytes(b[at..at + 8].try_into().unwrap())
}

/// The filter's options as `blosc2_filter_function` reads them, both ways.
struct Options {
    typesize: usize,
    /// `cd_values[3]`, the chunk's bytes: the B2ND output buffer's size.
    outbuf_size: usize,
    /// The chunk shape, when `cd_values` carry one.
    chunkshape: Option<Vec<i64>>,
}

impl Options {
    fn new(cd: &[u32]) -> FormatResult<Self> {
        if cd.len() < 4 {
            return Err(bad(format!("{} filter values, fewer than 4", cd.len())));
        }
        let mut chunkshape = None;
        if cd.len() >= 8 {
            let ndim = cd[7] as i32;
            if !(2..=MAX_DIM as i32).contains(&ndim) {
                return Err(bad(format!("chunk rank {ndim} is not 2..8")));
            }
            let ndim = ndim as usize;
            if cd.len() < 8 + ndim {
                return Err(bad(format!(
                    "{} chunk dimensions for rank {ndim}",
                    cd.len() - 8
                )));
            }
            chunkshape = Some(cd[8..8 + ndim].iter().map(|&d| d as i32 as i64).collect());
        }
        Ok(Self {
            typesize: cd[2] as usize,
            outbuf_size: cd[3] as usize,
            chunkshape,
        })
    }
}

/// A chunk's header (`blosc_header`).
#[derive(Clone, Copy)]
struct Header {
    version: u8,
    flags: u8,
    typesize: usize,
    nbytes: usize,
    blocksize: usize,
    cbytes: usize,
    filters: [u8; 6],
    blosc2_flags: u8,
    overhead: usize,
}

impl Header {
    /// `read_chunk_header`; `blosc2_cbuffer_sizes` wants no extended header.
    fn read(src: &[u8], extended: bool) -> FormatResult<Self> {
        if src.len() < MIN_HEADER {
            return Err(bad("chunk shorter than its header"));
        }
        let (version, flags, typesize) = (src[0], src[2], src[3] as usize);
        let (nbytes, blocksize, cbytes) = (le_i32(src, 4), le_i32(src, 8), le_i32(src, 12));
        if version > VERSION_FORMAT {
            return Err(unsupported(format!("chunk format version {version}")));
        }
        if cbytes < MIN_HEADER as i32 {
            return Err(bad("chunk cbytes too small for its header"));
        }
        if blocksize <= 0 || (nbytes > 0 && blocksize > nbytes) {
            return Err(bad("chunk blocksize is zero or past its nbytes"));
        }
        if i64::from(blocksize) > MAX_BLOCKSIZE {
            return Err(bad("chunk blocksize past the maximum"));
        }
        if typesize == 0 {
            return Err(bad("chunk typesize is zero"));
        }
        let nbytes = usize::try_from(nbytes).map_err(|_| bad("chunk nbytes is negative"))?;
        let mut h = Header {
            version,
            flags,
            typesize,
            nbytes,
            blocksize: blocksize as usize,
            cbytes: cbytes as usize,
            filters: [NOFILTER; 6],
            blosc2_flags: 0,
            overhead: MIN_HEADER,
        };
        if extended && flags & BLOSC_DOSHUFFLE != 0 && flags & BLOSC_DOBITSHUFFLE != 0 {
            if h.cbytes < EXT_HEADER || src.len() < EXT_HEADER {
                return Err(bad("chunk shorter than its extended header"));
            }
            h.overhead = EXT_HEADER;
            h.filters.copy_from_slice(&src[16..22]);
            h.blosc2_flags = src[31];
            match h.special() {
                0 => {}
                SPECIAL_VALUE => {
                    let ts = h.cbytes as i64 - EXT_HEADER as i64;
                    if ts <= 0 || ts > MAX_TYPESIZE || ts > nbytes as i64 || nbytes as i64 % ts != 0
                    {
                        return Err(bad("repeated-value chunk of a bad type size"));
                    }
                }
                _ => {
                    if !nbytes.is_multiple_of(typesize) {
                        return Err(bad("special chunk nbytes not a multiple of typesize"));
                    }
                }
            }
            if version == VERSION_FORMAT_ALPHA {
                h.filters[5] = NOFILTER;
            }
        } else {
            // flags_to_filters
            if flags & BLOSC_DOSHUFFLE != 0 {
                h.filters[5] = SHUFFLE;
            }
            if flags & BLOSC_DOBITSHUFFLE != 0 {
                h.filters[5] = BITSHUFFLE;
            }
            if flags & DODELTA != 0 {
                h.filters[4] = DELTA;
            }
        }
        Ok(h)
    }

    fn special(&self) -> u8 {
        (self.blosc2_flags >> 4) & 0x7
    }

    fn nblocks(&self) -> usize {
        self.nbytes.div_ceil(self.blocksize)
    }

    fn block_len(&self, j: usize) -> usize {
        if j + 1 == self.nblocks() && !self.nbytes.is_multiple_of(self.blocksize) {
            self.nbytes % self.blocksize
        } else {
            self.blocksize
        }
    }
}

/// A chunk as `blosc2_decompress_ctx` checks it before it decodes a block.
struct Chunk<'a> {
    src: &'a [u8],
    h: Header,
    /// nbytes 0 and nothing past the header: nothing to decode.
    empty: bool,
    special: u8,
    memcpyed: bool,
    pipeline: Pipeline,
}

impl<'a> Chunk<'a> {
    /// The chunk `src`, its srcsize `src.len()`.
    fn new(src: &'a [u8]) -> FormatResult<Self> {
        let h = Header::read(src, true)?;
        let special = h.special();
        if h.blosc2_flags & LAZY != 0 && special == 0 {
            return Err(unsupported("lazy chunk"));
        }
        if h.cbytes > src.len() {
            return Err(bad("chunk cbytes past its source"));
        }
        if special > SPECIAL_UNINIT {
            return Err(bad(format!("special value id {special}")));
        }
        let memcpyed = h.flags & BLOSC_MEMCPYED != 0;
        if memcpyed && h.cbytes != h.nbytes + h.overhead {
            return Err(bad("memcpyed chunk cbytes other than nbytes + header"));
        }
        let mut chunk = Self {
            src,
            h,
            empty: false,
            special,
            memcpyed,
            pipeline: Pipeline::default(),
        };
        if h.nbytes == 0 && h.cbytes == h.overhead && special == 0 {
            chunk.empty = true;
            return Ok(chunk);
        }
        let bstarts = if special == 0 && !memcpyed {
            h.nblocks().checked_mul(4)
        } else {
            Some(0)
        };
        if bstarts.is_none_or(|b| src.len() - h.overhead < b) {
            return Err(bad("bstarts past the chunk"));
        }
        if h.blosc2_flags & USEDICT != 0 {
            return Err(unsupported("chunk compressed with a dictionary"));
        }
        if h.blosc2_flags & INSTR_CODEC != 0 {
            return Err(unsupported("instrumented chunk"));
        }
        if special == 0 && !memcpyed {
            chunk.pipeline = Pipeline::of(&h)?;
        }
        Ok(chunk)
    }

    /// Block `j` into `out`, its length. `head` is the chunk's decoded
    /// start, which a delta of a later block refers to.
    fn block(
        &self,
        scratch: &mut BloscScratch,
        j: usize,
        out: &mut [u8],
        head: &[u8],
    ) -> FormatResult<()> {
        if self.special == 0 && !self.memcpyed {
            return decode_block(&self.h, &self.pipeline, scratch, self.src, j, out, head);
        }
        self.fill(j, 0, out)
    }

    /// Bytes `from..from + out.len()` of block `j` of a special or memcpyed
    /// chunk, which need no decoding (`set_values`, `set_nans`).
    fn fill(&self, j: usize, from: usize, out: &mut [u8]) -> FormatResult<()> {
        let h = &self.h;
        let (nan32, nan64) = (f32::NAN.to_le_bytes(), f64::NAN.to_le_bytes());
        let unit: &[u8] = match self.special {
            // Uninitialized values read as zeros.
            SPECIAL_ZERO | SPECIAL_UNINIT => {
                out.fill(0);
                return Ok(());
            }
            SPECIAL_VALUE => &self.src[EXT_HEADER..h.cbytes],
            SPECIAL_NAN => match h.typesize {
                4 => &nan32,
                8 => &nan64,
                ts => return Err(bad(format!("NaN chunk of type size {ts}"))),
            },
            _ => {
                let at = h.overhead + j * h.blocksize + from;
                out.copy_from_slice(&self.src[at..at + out.len()]);
                return Ok(());
            }
        };
        if !h.block_len(j).is_multiple_of(unit.len()) {
            return Err(bad("block not a whole number of repeated values"));
        }
        for (i, b) in out.iter_mut().enumerate() {
            *b = unit[(from + i) % unit.len()];
        }
        Ok(())
    }

    /// Every block into `dest`, its `nbytes` bytes, in order: a delta of a
    /// later block refers to block 0 already there.
    fn decompress(&self, scratch: &mut BloscScratch, dest: &mut [u8]) -> FormatResult<()> {
        let h = &self.h;
        for j in 0..h.nblocks() {
            let (head, rest) = dest.split_at_mut(j * h.blocksize);
            self.block(scratch, j, &mut rest[..h.block_len(j)], head)?;
        }
        Ok(())
    }
}

/// `blosc2_decompress_ctx` of the chunk `src`, its srcsize `src.len()`,
/// into `dest`, its destsize `dest.len()`: the bytes it reports written.
fn decompress_chunk(src: &[u8], dest: &mut [u8]) -> FormatResult<usize> {
    let c = Chunk::new(src)?;
    let h = c.h;
    if h.nbytes > dest.len() {
        return Err(bad("chunk nbytes past its destination"));
    }
    if c.empty {
        return Ok(0);
    }
    with_blosc_scratch(h.blocksize, |scratch| {
        c.decompress(scratch, &mut dest[..h.nbytes])
    })?;
    Ok(h.nbytes)
}

/// The buffers decoded blocks go to, kept from chunk to chunk as C keeps
/// its `data` (b2nd.c:836); each only grows.
#[derive(Default)]
struct BlockBufs {
    block: Vec<u8>,
    /// Block 0, which a delta of a later block refers to.
    head: Vec<u8>,
}

/// Where the bytes of a held block come from.
#[derive(Clone, Copy)]
enum Source {
    /// Masked out: its bytes are left as they are.
    Skipped,
    /// The chunk itself, stored or special (`Chunk::fill`).
    Fill,
    Block,
    Head,
}

/// A held block: its bytes `lo..hi` of the chunk.
#[derive(Clone, Copy)]
struct Held {
    j: usize,
    lo: usize,
    hi: usize,
    source: Source,
}

/// A chunk read by byte range, as `_blosc_getitem` reads items: only the
/// blocks a range reaches are decoded, each once while it is held.
struct ChunkReader<'a> {
    chunk: Chunk<'a>,
    bufs: BlockBufs,
    held: Option<Held>,
    /// Whether `bufs.head` holds this chunk's block 0.
    head: bool,
}

impl<'a> ChunkReader<'a> {
    fn new(chunk: Chunk<'a>, bufs: BlockBufs) -> Self {
        Self {
            chunk,
            bufs,
            held: None,
            head: false,
        }
    }

    /// Bytes `at..at + out.len()` of the chunk into `out`. Those in a block
    /// `skip` names, or past the chunk, are left as they are.
    fn read(
        &mut self,
        scratch: &mut BloscScratch,
        at: usize,
        out: &mut [u8],
        skip: impl Fn(usize) -> bool,
    ) -> FormatResult<()> {
        if self.chunk.empty {
            return Ok(());
        }
        let end = at.saturating_add(out.len()).min(self.chunk.h.nbytes);
        let mut pos = at;
        while pos < end {
            let w = match self.held {
                Some(w) if w.lo <= pos && pos < w.hi => w,
                _ => self.hold(scratch, pos / self.chunk.h.blocksize, &skip)?,
            };
            let (from, n) = (pos - w.lo, (w.hi - pos).min(end - pos));
            let dst = &mut out[pos - at..pos - at + n];
            match w.source {
                Source::Skipped => {}
                Source::Fill => self.chunk.fill(w.j, from, dst)?,
                Source::Block => dst.copy_from_slice(&self.bufs.block[from..from + n]),
                Source::Head => dst.copy_from_slice(&self.bufs.head[from..from + n]),
            }
            pos += n;
        }
        Ok(())
    }

    fn hold(
        &mut self,
        scratch: &mut BloscScratch,
        j: usize,
        skip: &impl Fn(usize) -> bool,
    ) -> FormatResult<Held> {
        self.held = None;
        let h = self.chunk.h;
        let delta = self.chunk.pipeline.delta;
        let source = if skip(j) {
            Source::Skipped
        } else if self.chunk.special != 0 || self.chunk.memcpyed {
            Source::Fill
        } else {
            if delta && !self.head {
                let len = h.block_len(0);
                grow(&mut self.bufs.head, len);
                self.chunk
                    .block(scratch, 0, &mut self.bufs.head[..len], &[])?;
                self.head = true;
            }
            if delta && j == 0 {
                Source::Head
            } else {
                let len = h.block_len(j);
                grow(&mut self.bufs.block, len);
                let head = if delta { &self.bufs.head[..] } else { &[] };
                self.chunk
                    .block(scratch, j, &mut self.bufs.block[..len], head)?;
                Source::Block
            }
        };
        let lo = j * h.blocksize;
        let w = Held {
            j,
            lo,
            hi: lo + h.block_len(j),
            source,
        };
        self.held = Some(w);
        Ok(w)
    }
}

fn grow(buf: &mut Vec<u8>, len: usize) {
    if buf.len() < len {
        buf.resize(len, 0);
    }
}

/// The filters `pipeline_backward` undoes, in the order it does (index 5
/// down to 0), and whether a delta is undone last.
#[derive(Default)]
struct Pipeline {
    unshuffles: Vec<u8>,
    delta: bool,
}

impl Pipeline {
    fn of(h: &Header) -> FormatResult<Self> {
        let mut unshuffles = Vec::new();
        let mut delta = false;
        for &f in h.filters.iter().rev() {
            match f {
                NOFILTER | TRUNC_PREC => {}
                SHUFFLE | BITSHUFFLE if !delta => unshuffles.push(f),
                DELTA if !delta => delta = true,
                // pipeline_backward undoes a filter after a delta in a
                // buffer the delta never wrote.
                SHUFFLE | BITSHUFFLE | DELTA => {
                    return Err(unsupported("a filter applied before the delta"))
                }
                f if f > 31 => return Err(unsupported(format!("user-defined filter {f}"))),
                f => return Err(bad(format!("filter {f}"))),
            }
        }
        Ok(Self { unshuffles, delta })
    }
}

/// `blosc_d`: decode block `j` of the chunk `src` into `out`, its
/// length; `head`, the chunk's decoded start, is the reference a delta of a
/// later block undoes against.
fn decode_block(
    h: &Header,
    pipeline: &Pipeline,
    scratch: &mut BloscScratch,
    src: &[u8],
    j: usize,
    out: &mut [u8],
    head: &[u8],
) -> FormatResult<()> {
    let BloscScratch {
        tmp,
        bitshuffle,
        codecs,
        ..
    } = scratch;
    let bsize = h.block_len(j);
    let leftover = j + 1 == h.nblocks() && !h.nbytes.is_multiple_of(h.blocksize);
    let start = le_i32(src, h.overhead + 4 * j);
    if start <= 0 || start as usize >= src.len() {
        return Err(bad(format!("block {j} starts outside the chunk")));
    }
    let (mut pos, mut left) = (start as usize, src.len() - start as usize);
    let nstreams = if h.flags & BLOSC_DONT_SPLIT == 0 && !leftover {
        h.typesize
    } else {
        1
    };
    let neblock = bsize / nstreams;
    if neblock == 0 || neblock * nstreams != bsize {
        return Err(bad(format!("block {j} not a whole number of streams")));
    }
    let direct = pipeline.unshuffles.is_empty();
    if !direct && tmp.len() < 2 * bsize {
        tmp.resize(2 * bsize, 0);
    }
    {
        let target: &mut [u8] = if direct { out } else { &mut tmp[..bsize] };
        for part in target.chunks_exact_mut(neblock) {
            if left < 4 {
                return Err(bad(format!("block {j} runs past the chunk")));
            }
            left -= 4;
            let csize = le_i32(src, pos);
            pos += 4;
            if csize > 0 {
                if left < csize as usize {
                    return Err(bad(format!("block {j} runs past the chunk")));
                }
                left -= csize as usize;
            }
            if csize == 0 {
                part.fill(0);
            } else if csize < 0 {
                if left < 1 {
                    return Err(bad(format!("block {j} runs past the chunk")));
                }
                left -= 1;
                let token = src[pos];
                pos += 1;
                if token & 1 == 0 || csize < -255 {
                    return Err(bad(format!("block {j} holds a bad run")));
                }
                part.fill((-csize) as u8);
            } else {
                let stream = &src[pos..pos + csize as usize];
                if csize as usize == neblock {
                    part.copy_from_slice(stream);
                } else {
                    let compformat = h.flags >> 5;
                    if compformat == BLOSC_SNAPPY_FORMAT || compformat > 4 {
                        return Err(if compformat == UDCODEC_FORMAT {
                            unsupported("user-defined codec")
                        } else {
                            unsupported(format!("compressor format {compformat}"))
                        });
                    }
                    codecs.decompress(compformat, stream, part)?;
                }
                pos += csize as usize;
            }
        }
    }
    let n = pipeline.unshuffles.len();
    for (k, &f) in pipeline.unshuffles.iter().enumerate() {
        let (a, b) = tmp.split_at_mut(bsize);
        let (from, to): (&[u8], &mut [u8]) = if k % 2 == 0 {
            (a, &mut b[..bsize])
        } else {
            (&b[..bsize], a)
        };
        let to = if k + 1 == n { &mut *out } else { to };
        if f == SHUFFLE {
            blosc_shuffle_block(h.typesize, from, to, true);
        } else {
            bitunshuffle(h.typesize, from, to, bitshuffle, h.version);
        }
    }
    if pipeline.delta {
        delta_decode(head, j * h.blocksize, h.typesize, out);
    }
    Ok(())
}

/// c-blosc2 `bitunshuffle`: the whole octets of elements transposed and the
/// rest copied, or, for a chunk of format version 2, a block whose element
/// count is not a multiple of 8 copied whole.
fn bitunshuffle(
    typesize: usize,
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut BitshuffleScratch,
    version: u8,
) {
    let n = src.len() / typesize;
    if version == VERSION_FORMAT_BLOSC1 && !n.is_multiple_of(8) {
        dst.copy_from_slice(src);
        return;
    }
    let whole = (n - n % 8) * typesize;
    scratch.grow(whole);
    bitunshuffle_block_into(&src[..whole], scratch, dst, typesize);
    dst[whole..].copy_from_slice(&src[whole..]);
}

/// The word `delta_encoder`/`delta_decoder` work in for `typesize`.
fn delta_word(typesize: usize) -> usize {
    match typesize {
        1 | 2 | 4 | 8 => typesize,
        t if t % 8 == 0 => 8,
        _ => 1,
    }
}

/// `delta_decoder` in place on `block`, at `offset` in the chunk whose
/// decoded start is `head` (the reference block 0, unless this is it).
/// Bytes past the last whole word are left as decoded.
fn delta_decode(head: &[u8], offset: usize, typesize: usize, block: &mut [u8]) {
    let w = delta_word(typesize);
    let words = block.len() / w * w;
    if offset == 0 {
        for i in w..words {
            block[i] ^= block[i - w];
        }
    } else {
        for (b, r) in block[..words].iter_mut().zip(&head[..words]) {
            *b ^= r;
        }
    }
}

/// A contiguous frame (`frame_from_cframe` and `frame_to_schunk` without a
/// copy): the header's fields, its metalayers, and the chunk offsets.
struct Frame<'a> {
    buf: &'a [u8],
    header_len: usize,
    nbytes: i64,
    cbytes: i64,
    typesize: usize,
    blocksize: i32,
    chunksize: i32,
    nchunks: usize,
    metalayers: Vec<(&'a [u8], &'a [u8])>,
    /// The chunk-offsets index, once a chunk is looked up.
    offsets: Option<ChunkReader<'a>>,
}

impl<'a> Frame<'a> {
    fn parse(buf: &'a [u8]) -> FormatResult<Self> {
        let len = buf.len();
        if len < FRAME_HEADER_MINLEN {
            return Err(bad("frame shorter than its header"));
        }
        if be_i64(buf, 16) as u64 != len as u64 {
            return Err(bad("frame length is not the chunk's"));
        }
        if buf[len - FRAME_TRAILER_MINLEN + 2] != 0xce {
            return Err(bad("frame trailer length marker missing"));
        }
        let trailer_len = u32::from_be_bytes(buf[len - 22..len - 18].try_into().unwrap());
        if &buf[2..10] != b"b2frame\0" {
            return Err(bad("not a Blosc2 frame"));
        }
        // get_header_info
        if buf[26] != 0 {
            return Err(unsupported(format!("frame type {}", buf[26])));
        }
        let header_len = be_i32(buf, 11);
        if header_len < FRAME_HEADER_MINLEN as i32 || header_len as usize > len {
            return Err(bad("frame header length out of the frame"));
        }
        let header_len = header_len as usize;
        let (nbytes, cbytes) = (be_i64(buf, 30), be_i64(buf, 39));
        let typesize = be_i32(buf, 48);
        let (blocksize, chunksize) = (be_i32(buf, 53), be_i32(buf, 58));
        if typesize <= 0 {
            return Err(bad("frame typesize is not positive"));
        }
        if buf[70] as usize > 6 {
            return Err(bad("frame holds more than 6 filters"));
        }
        let mut nchunks = 0;
        if nbytes > 0 && chunksize > 0 {
            let c = i64::from(chunksize);
            let n = nbytes / c + i64::from(nbytes % c > 0);
            if n > i64::from(i32::MAX) || cbytes < 0 {
                return Err(bad("frame chunk count or cbytes out of range"));
            }
            nchunks = n as usize;
        }
        let mut frame = Frame {
            buf,
            header_len,
            nbytes,
            cbytes,
            typesize: typesize as usize,
            blocksize,
            chunksize,
            nchunks,
            metalayers: Vec::new(),
            offsets: None,
        };
        frame.metalayers = frame.read_metalayers()?;
        frame.check_vlmetalayers(trailer_len as usize)?;
        Ok(frame)
    }

    /// `get_meta_from_header`.
    fn read_metalayers(&self) -> FormatResult<Vec<(&'a [u8], &'a [u8])>> {
        let header = &self.buf[..self.header_len];
        let short = || bad("frame metalayers run past the header");
        let mut pos = 89 + 2;
        if header.len() < pos + 1 {
            return Err(short());
        }
        if header[pos] != 0xde {
            return Err(bad("frame metalayer index marker missing"));
        }
        if header.len() < pos + 3 {
            return Err(short());
        }
        let n = be_u16(header, pos + 1) as usize;
        pos += 3;
        if n > MAX_METALAYERS {
            return Err(bad("frame holds more than 16 metalayers"));
        }
        let mut layers = Vec::with_capacity(n);
        for _ in 0..n {
            if header.len() < pos + 1 {
                return Err(short());
            }
            if header[pos] & 0xe0 != 0xa0 {
                return Err(bad("frame metalayer name marker missing"));
            }
            let nslen = (header[pos] & 0x1f) as usize;
            pos += 1;
            let name = header.get(pos..pos + nslen).ok_or_else(short)?;
            pos += nslen;
            if header.len() < pos + 1 {
                return Err(short());
            }
            if header[pos] != 0xd2 {
                return Err(bad("frame metalayer offset marker missing"));
            }
            if header.len() < pos + 5 {
                return Err(short());
            }
            let offset = be_i32(header, pos + 1);
            pos += 5;
            if offset < 0 || offset as usize >= header.len() {
                return Err(bad("frame metalayer offset out of the header"));
            }
            let at = offset as usize;
            if header.len() < at + 5 {
                return Err(short());
            }
            if header[at] != 0xc6 {
                return Err(bad("frame metalayer content marker missing"));
            }
            let clen = be_i32(header, at + 1);
            if clen < 0 {
                return Err(bad("frame metalayer content length negative"));
            }
            let content = header
                .get(at + 5..at + 5 + clen as usize)
                .ok_or_else(short)?;
            layers.push((name, content));
        }
        Ok(layers)
    }

    /// `frame_get_vlmetalayers`: the trailer's index must hold together.
    fn check_vlmetalayers(&self, trailer_len: usize) -> FormatResult<()> {
        let len = self.buf.len();
        let offset = if self.nbytes > 0 {
            len.checked_sub(trailer_len)
        } else {
            Some(self.header_len)
        };
        let trailer = offset
            .filter(|&o| o >= EXT_HEADER && trailer_len <= i32::MAX as usize)
            .and_then(|o| self.buf.get(o..o.checked_add(trailer_len)?))
            .ok_or_else(|| bad("frame trailer out of the frame"))?;
        let short = || bad("frame vlmetalayers run past the trailer");
        if trailer.len() < 7 {
            return Err(short());
        }
        if trailer[6] != 0xde {
            return Err(bad("frame vlmetalayer index marker missing"));
        }
        if trailer.len() < 9 {
            return Err(short());
        }
        let n = be_u16(trailer, 7) as i16;
        if n > MAX_VLMETALAYERS {
            return Err(bad("frame holds too many vlmetalayers"));
        }
        let mut pos = 9;
        for _ in 0..n.max(0) {
            if trailer.len() < pos + 1 {
                return Err(short());
            }
            if trailer[pos] & 0xe0 != 0xa0 {
                return Err(bad("frame vlmetalayer name marker missing"));
            }
            pos += 1 + (trailer[pos] & 0x1f) as usize;
            if trailer.len() < pos + 1 {
                return Err(short());
            }
            if trailer[pos] != 0xd2 {
                return Err(bad("frame vlmetalayer offset marker missing"));
            }
            if trailer.len() < pos + 5 {
                return Err(short());
            }
            let offset = be_i32(trailer, pos + 1);
            pos += 5;
            if offset < 0 || offset as usize >= trailer.len() {
                return Err(bad("frame vlmetalayer offset out of the trailer"));
            }
            let at = offset as usize;
            if trailer.len() < at + 5 {
                return Err(short());
            }
            if trailer[at] != 0xc6 {
                return Err(bad("frame vlmetalayer content marker missing"));
            }
            let clen = be_i32(trailer, at + 1);
            if clen < 0 {
                return Err(bad("frame vlmetalayer content length negative"));
            }
            if trailer.len() < at + 5 + clen as usize {
                return Err(short());
            }
        }
        Ok(())
    }

    fn meta(&self, name: &str) -> Option<&'a [u8]> {
        self.metalayers
            .iter()
            .find(|(n, _)| *n == name.as_bytes())
            .map(|&(_, c)| c)
    }

    /// The offset of chunk `n` from the header's end (`get_coffset`): the
    /// one item read from the offsets chunk after the chunks.
    fn coffset(&mut self, n: usize) -> FormatResult<i64> {
        let len = self.buf.len();
        if self.offsets.is_none() {
            let buf = self.buf;
            let off = usize::try_from(self.cbytes)
                .ok()
                .and_then(|c| c.checked_add(self.header_len))
                .filter(|&p| p.checked_add(EXT_HEADER).is_some_and(|e| e <= len))
                .map(|p| &buf[p..])
                .ok_or_else(|| bad("frame offsets out of the frame"))?;
            let h = Header::read(off, false).map_err(|_| bad("frame offsets chunk header"))?;
            if h.cbytes > off.len() {
                return Err(bad("frame offsets out of the frame"));
            }
            if h.nbytes as u64 != self.nchunks as u64 * 8 {
                return Err(bad("frame offsets of another chunk count"));
            }
            self.offsets = Some(ChunkReader::new(
                Chunk::new(&off[..h.cbytes])?,
                BlockBufs::default(),
            ));
        }
        let offsets = self.offsets.as_mut().unwrap();
        let mut item = [0u8; 8];
        with_blosc_scratch(offsets.chunk.h.blocksize, |scratch| {
            offsets.read(scratch, n * 8, &mut item, |_| false)
        })?;
        let offset = i64::from_le_bytes(item);
        if offset > len as i64 {
            return Err(bad(format!("chunk {n} out of the frame")));
        }
        Ok(offset)
    }

    /// Chunk `n` (`frame_get_lazychunk`): its bytes in the frame, or the
    /// header-only chunk a special offset stands for.
    fn chunk(&mut self, n: usize) -> FormatResult<LazyChunk<'a>> {
        if n >= self.nchunks {
            return Err(bad(format!("chunk {n} past the frame's {}", self.nchunks)));
        }
        let offset = self.coffset(n)?;
        if offset < 0 {
            let chunksize = i64::from(self.chunksize);
            let nbytes = if n + 1 == self.nchunks && self.nbytes % chunksize != 0 {
                self.nbytes % chunksize
            } else {
                chunksize
            };
            let special = if offset & (1 << 56) != 0 {
                SPECIAL_ZERO
            } else if offset & (4 << 56) != 0 {
                SPECIAL_UNINIT
            } else if offset & (2 << 56) != 0 {
                SPECIAL_NAN
            } else {
                return Err(bad(format!("chunk {n} special offset {offset:#x}")));
            };
            return special_chunk(special, nbytes as usize, self.typesize, self.blocksize)
                .map(LazyChunk::Special);
        }
        let at = self.header_len + offset as usize;
        if at + MIN_HEADER > self.buf.len() {
            return Err(bad(format!("chunk {n} out of the frame")));
        }
        let h = Header::read(&self.buf[at..], false)?;
        let chunk = self
            .buf
            .get(at..at + h.cbytes)
            .ok_or_else(|| bad(format!("chunk {n} runs past the frame")))?;
        Ok(LazyChunk::Stored(chunk))
    }
}

enum LazyChunk<'a> {
    Stored(&'a [u8]),
    Special([u8; EXT_HEADER]),
}

impl LazyChunk<'_> {
    fn bytes(&self) -> &[u8] {
        match self {
            LazyChunk::Stored(b) => b,
            LazyChunk::Special(h) => h,
        }
    }
}

/// `blosc2_chunk_zeros`, `_nans` or `_uninit` of `nbytes` with the frame's
/// typesize and blocksize.
fn special_chunk(
    special: u8,
    nbytes: usize,
    typesize: usize,
    blocksize: i32,
) -> FormatResult<[u8; EXT_HEADER]> {
    if (special != SPECIAL_ZERO || nbytes > 0) && !nbytes.is_multiple_of(typesize) {
        return Err(bad("special chunk nbytes not a multiple of typesize"));
    }
    if typesize as i64 > MAX_TYPESIZE {
        return Err(bad("frame typesize past the maximum"));
    }
    let blocksize = stune_blocksize(
        super::BLOSC_BLOSCLZ,
        5,
        typesize,
        nbytes,
        blocksize.max(0) as usize,
        true,
    );
    let mut h = [0u8; EXT_HEADER];
    h[0] = VERSION_FORMAT;
    h[1] = 1;
    h[2] = BLOSC_DOSHUFFLE | BLOSC_DOBITSHUFFLE;
    h[3] = if typesize > MAX_SPLIT_TYPESIZE {
        1
    } else {
        typesize as u8
    };
    h[4..8].copy_from_slice(&(nbytes as i32).to_le_bytes());
    h[8..12].copy_from_slice(&(blocksize as i32).to_le_bytes());
    h[12..16].copy_from_slice(&(EXT_HEADER as i32).to_le_bytes());
    h[31] = special << 4;
    Ok(h)
}

/// `blosc_stune_next_blocksize` (stune.c:46): the block size c-blosc2
/// picks, or `user`'s when not 0. `shuffle` is whether the filters byte
/// shuffle, which `split_block` asks.
fn stune_blocksize(
    compcode: u32,
    clevel: u32,
    typesize: usize,
    nbytes: usize,
    user: usize,
    shuffle: bool,
) -> usize {
    const L1: usize = 32 * 1024;
    if nbytes < typesize {
        return 1;
    }
    let mut blocksize = nbytes;
    if user != 0 {
        blocksize = user;
    } else {
        let hcr = matches!(
            compcode,
            super::BLOSC_LZ4HC | super::BLOSC_ZLIB | super::BLOSC_ZSTD
        );
        if nbytes >= L1 {
            blocksize = if hcr { 2 * L1 } else { L1 };
            blocksize = match clevel {
                0 => blocksize / 4,
                1 => blocksize / 2,
                2 => blocksize,
                3 => blocksize * 2,
                4 | 5 => blocksize * 4,
                6..=8 => blocksize * 8,
                9 => blocksize * if hcr { 16 } else { 8 },
                _ => blocksize,
            };
        }
        if clevel > 0 && split_block(compcode, clevel, shuffle, typesize, nbytes) {
            blocksize = match clevel {
                1..=3 => 32 * 1024,
                4..=6 => 64 * 1024,
                7 => 128 * 1024,
                8 => 256 * 1024,
                _ => 512 * 1024,
            };
            blocksize = (blocksize * typesize).clamp(32 * 1024, 4 * 1024 * 1024);
        }
    }
    blocksize = blocksize.min(nbytes);
    if blocksize > typesize {
        blocksize = blocksize / typesize * typesize;
    }
    blocksize
}

/// `split_block` (stune.c:185) under BLOSC_FORWARD_COMPAT_SPLIT.
fn split_block(
    compcode: u32,
    clevel: u32,
    shuffle: bool,
    typesize: usize,
    blocksize: usize,
) -> bool {
    const MAX_STREAMS: usize = 16;
    const MIN_BUFFERSIZE: usize = 32;
    (compcode == super::BLOSC_BLOSCLZ
        || compcode == super::BLOSC_LZ4
        || (compcode == super::BLOSC_ZSTD && clevel <= 5))
        && shuffle
        && typesize <= MAX_STREAMS
        && blocksize / typesize >= MIN_BUFFERSIZE
}

/// A B2ND metalayer (`b2nd_deserialize_meta`) and the layout it gives.
struct B2nd {
    shape: Vec<usize>,
    chunkshape: Vec<usize>,
    blockshape: Vec<usize>,
}

impl B2nd {
    fn parse(meta: &[u8]) -> FormatResult<Self> {
        let short = || bad("B2ND metalayer too short");
        let ndim = *meta.get(2).ok_or_else(short)? as i8;
        if ndim == 0 {
            return Err(unsupported("0-dimensional B2ND array"));
        }
        if !(1..=MAX_DIM as i8).contains(&ndim) {
            return Err(bad(format!("B2ND rank {ndim}")));
        }
        let ndim = ndim as usize;
        let need = 4 + 9 * ndim + 1 + 5 * ndim + 1 + 5 * ndim;
        if meta.len() < need {
            return Err(short());
        }
        let mut pos = 4;
        let mut dims = |width: usize| -> Vec<i64> {
            let v = (0..ndim)
                .map(|i| {
                    let at = pos + 1 + i * (width + 1);
                    if width == 8 {
                        be_i64(meta, at)
                    } else {
                        i64::from(be_i32(meta, at))
                    }
                })
                .collect();
            pos += ndim * (width + 1) + 1;
            v
        };
        let (shape, chunkshape, blockshape) = (dims(8), dims(4), dims(4));
        let positive = |v: Vec<i64>, what: &str| -> FormatResult<Vec<usize>> {
            v.into_iter()
                .map(|d| {
                    usize::try_from(d)
                        .ok()
                        .filter(|&d| d > 0)
                        .ok_or_else(|| bad(format!("B2ND {what} dimension {d}")))
                })
                .collect()
        };
        Ok(Self {
            shape: positive(shape, "shape")?,
            chunkshape: positive(chunkshape, "chunk")?,
            blockshape: positive(blockshape, "block")?,
        })
    }
}

/// `blosc2_filter_function` decompressing.
pub(super) fn decompress(data: &[u8], cd: &[u32], limit: usize) -> FormatResult<Vec<u8>> {
    let opts = Options::new(cd)?;
    let mut frame = Frame::parse(data)?;
    if let Some(meta) = frame.meta("b2nd").or_else(|| frame.meta("caterva")) {
        return decompress_b2nd(&mut frame, &B2nd::parse(meta)?, &opts, limit);
    }
    let chunk = frame.chunk(0)?;
    let src = chunk.bytes();
    let nbytes = Header::read(src, false)?.nbytes;
    if nbytes > limit {
        return Err(past_limit("blosc2", limit));
    }
    let mut out = vec![0u8; nbytes];
    let n = decompress_chunk(src, &mut out)?;
    if n == 0 {
        return Err(bad("chunk decodes to no bytes"));
    }
    out.truncate(n);
    Ok(out)
}

/// The B2ND branch: `b2nd_get_slice_cbuffer` of the whole array. A chunk
/// that is the whole array, its blocks in C order, decodes straight into it
/// (`nchunk_fastpath`, b2nd.c:698); otherwise each block's part inside the
/// array is copied to its place, chunk by chunk. A block is decoded only
/// when a row of the array lies in it, and the padded chunk C mallocs is
/// never built: what C reads from bytes of it that no block wrote is left
/// zero.
fn decompress_b2nd(
    frame: &mut Frame,
    a: &B2nd,
    opts: &Options,
    limit: usize,
) -> FormatResult<Vec<u8>> {
    let ndim = a.shape.len();
    if let Some(cs) = &opts.chunkshape {
        if cs.len() != ndim {
            return Err(bad(format!("B2ND rank {ndim}, filter rank {}", cs.len())));
        }
        if let Some(i) = (0..ndim).find(|&i| a.shape[i] as i64 != cs[i]) {
            return Err(bad(format!(
                "B2ND shape[{i}] {} is not the chunk's {}",
                a.shape[i], cs[i]
            )));
        }
    }
    let ts = frame.typesize;
    if ts != opts.typesize {
        return Err(bad(format!(
            "B2ND type size {ts}, filter type size {}",
            opts.typesize
        )));
    }
    let too_big = || bad("B2ND array too large");
    let prod = |v: &[usize]| v.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    let size = prod(&a.shape)
        .and_then(|n| n.checked_mul(ts))
        .ok_or_else(too_big)?;
    if size > opts.outbuf_size {
        return Err(bad("B2ND array larger than the chunk"));
    }
    if size > limit {
        return Err(past_limit("blosc2", limit));
    }
    let ext = |n: usize, m: usize| n.div_ceil(m) * m;
    let extchunk: Vec<usize> = (0..ndim)
        .map(|i| ext(a.chunkshape[i], a.blockshape[i]))
        .collect();
    let chunks_in: Vec<usize> = (0..ndim)
        .map(|i| a.shape[i].div_ceil(a.chunkshape[i]))
        .collect();
    let blocks_in: Vec<usize> = (0..ndim).map(|i| extchunk[i] / a.blockshape[i]).collect();
    let block_bytes = prod(&a.blockshape)
        .and_then(|n| n.checked_mul(ts))
        .ok_or_else(too_big)?;
    let data_nbytes = prod(&extchunk)
        .and_then(|n| n.checked_mul(ts))
        .filter(|&n| n <= i32::MAX as usize)
        .ok_or_else(too_big)?;
    let nblocks = prod(&blocks_in).ok_or_else(too_big)?;
    let whole = a.one_chunk_in_c_order();
    let mut out = vec![0u8; size];
    let (mut bufs, mut spare) = (BlockBufs::default(), BloscScratch::default());
    let mut chunk_idx = [0usize; MAX_DIM];
    let (mut start, mut stop, mut live) = ([0usize; MAX_DIM], [0usize; MAX_DIM], [0usize; MAX_DIM]);
    for nchunk in 0..prod(&chunks_in).ok_or_else(too_big)? {
        unravel(nchunk, &chunks_in, &mut chunk_idx[..ndim]);
        for i in 0..ndim {
            start[i] = chunk_idx[i] * a.chunkshape[i];
            stop[i] = start[i].saturating_add(a.chunkshape[i]).min(a.shape[i]);
            // The blocks the maskout lets through: those starting inside
            // the array, and in a chunk inside it its padding blocks too.
            live[i] = if stop[i] == a.shape[i] {
                (stop[i] - start[i]).div_ceil(a.blockshape[i])
            } else {
                blocks_in[i]
            };
        }
        let stored = frame.chunk(nchunk)?;
        let chunk = Chunk::new(stored.bytes())?;
        if chunk.h.nbytes > data_nbytes {
            return Err(bad(format!("chunk {nchunk} larger than its array chunk")));
        }
        if chunk.empty {
            continue;
        }
        if chunk.h.nblocks() != nblocks {
            return Err(bad("block maskout of another block count"));
        }
        if whole {
            let dest = &mut out[..chunk.h.nbytes];
            with_blosc_scratch_or(chunk.h.blocksize, &mut spare, |scratch| {
                chunk.decompress(scratch, dest)
            })?;
            continue;
        }
        let masked = |j: usize| {
            let mut idx = [0usize; MAX_DIM];
            unravel(j, &blocks_in, &mut idx[..ndim]);
            (0..ndim).any(|i| idx[i] >= live[i])
        };
        let mut reader = ChunkReader::new(chunk, std::mem::take(&mut bufs));
        let nlive = prod(&live[..ndim]).ok_or_else(too_big)?;
        let blocksize = reader.chunk.h.blocksize;
        with_blosc_scratch_or(blocksize, &mut spare, |scratch| -> FormatResult<()> {
            let (mut idx, mut bx) = ([0usize; MAX_DIM], [(0usize, 0usize); MAX_DIM]);
            for k in 0..nlive {
                unravel(k, &live[..ndim], &mut idx[..ndim]);
                let mut nblock = 0;
                for i in 0..ndim {
                    nblock = nblock * blocks_in[i] + idx[i];
                    let lo = start[i]
                        .saturating_add(idx[i] * a.blockshape[i])
                        .min(stop[i]);
                    bx[i] = (lo, lo.saturating_add(a.blockshape[i]).min(stop[i]));
                }
                let base = nblock * block_bytes;
                box_rows(&a.blockshape, &bx[..ndim], &a.shape, ts, |s, d, n| {
                    reader.read(scratch, base + s, &mut out[d..d + n], masked)
                })?;
            }
            Ok(())
        })?;
        bufs = reader.bufs;
    }
    Ok(out)
}

impl B2nd {
    /// `nchunk_fastpath` of the whole array: one chunk without padding,
    /// whose blocks are 1 long up to one that divides it, and whole after.
    fn one_chunk_in_c_order(&self) -> bool {
        let mut k = 0;
        for i in 0..self.shape.len() {
            let (c, b) = (self.chunkshape[i], self.blockshape[i]);
            if self.shape[i] != c || !c.is_multiple_of(b) || (i > k && c != b) {
                return false;
            }
            if i == k && b == 1 {
                k += 1;
            }
        }
        true
    }
}

/// The C-order index of item `n` in an array of shape `dims`.
fn unravel(mut n: usize, dims: &[usize], idx: &mut [usize]) {
    for i in (0..dims.len()).rev() {
        idx[i] = n % dims[i];
        n /= dims[i];
    }
}

/// Each row of the box `bx` (per dimension `[lo, hi)` in `shape`) as
/// `f(at in the C-order block of shape pad, where the box starts at the
/// origin; at in the C-order array of shape; bytes)`.
fn box_rows(
    pad: &[usize],
    bx: &[(usize, usize)],
    shape: &[usize],
    ts: usize,
    mut f: impl FnMut(usize, usize, usize) -> FormatResult<()>,
) -> FormatResult<()> {
    let ndim = shape.len();
    let (mut extent, mut sstride, mut dstride) =
        ([0usize; MAX_DIM], [0usize; MAX_DIM], [0usize; MAX_DIM]);
    let (mut s, mut d) = (1, 1);
    for i in (0..ndim).rev() {
        extent[i] = bx[i].1 - bx[i].0;
        (sstride[i], dstride[i]) = (s * ts, d * ts);
        (s, d) = (s * pad[i], d * shape[i]);
    }
    if extent[..ndim].contains(&0) {
        return Ok(());
    }
    // A row runs on through the dimensions the box spans whole in both.
    let (mut row, mut rank) = (extent[ndim - 1] * ts, ndim - 1);
    while rank > 0 && extent[rank] == pad[rank] && extent[rank] == shape[rank] {
        rank -= 1;
        row *= extent[rank];
    }
    let (mut s, mut d) = (0, (0..ndim).map(|i| bx[i].0 * dstride[i]).sum());
    let mut idx = [0usize; MAX_DIM];
    loop {
        f(s, d, row)?;
        let mut i = rank;
        loop {
            if i == 0 {
                return Ok(());
            }
            i -= 1;
            idx[i] += 1;
            if idx[i] < extent[i] {
                (s, d) = (s + sstride[i], d + dstride[i]);
                break;
            }
            idx[i] = 0;
            (s, d) = (
                s - (extent[i] - 1) * sstride[i],
                d - (extent[i] - 1) * dstride[i],
            );
        }
    }
}
