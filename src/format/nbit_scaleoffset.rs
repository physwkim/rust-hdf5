//! Pure-Rust ports of the HDF5 N-bit (filter id 5) and Scale-offset
//! (filter id 6) filters.
//!
//! Both ports are byte-exact with libhdf5's `H5Znbit.c` and
//! `H5Zscaleoffset.c`. The bit-packing helpers mirror the C routines
//! line-for-line so that crate-decoded chunks match libhdf5 element-exact.

use crate::format::{FormatError, FormatResult};

// ===========================================================================
//  N-bit filter (H5Z_FILTER_NBIT, id 5)
// ===========================================================================

// Datatype class codes used in the nbit parameter tree.
pub(crate) const NBIT_ATOMIC: u32 = 1;
const NBIT_ARRAY: u32 = 2;
const NBIT_COMPOUND: u32 = 3;
const NBIT_NOOPTYPE: u32 = 4;
pub(crate) const NBIT_ORDER_LE: u32 = 0;
pub(crate) const NBIT_ORDER_BE: u32 = 1;

/// Parameters describing one atomic element for the nbit packer.
#[derive(Clone, Copy)]
struct NbitAtomic {
    size: u32,
    order: u32,
    precision: u32,
    offset: u32,
}

/// A packed bit stream being written, most significant bit first within
/// each byte, the way `H5Z__nbit_compress_one_byte` and
/// `H5Z__scaleoffset_compress_one_byte` fill it: `j` is the next byte to
/// complete, `acc` holds the `nacc` bits (fewer than 8) that do not yet
/// fill one. The buffer is zero-filled, so a completed byte is stored, not
/// or-ed in.
///
/// A byte past the end of the buffer is dropped and remembered, and
/// [`BitWriter::finish`] reports it: the nbit parameter tree a file stores
/// can describe more packed bits than the elements hold, so the sink is
/// bounded here and the owner learns of the overrun once, at the end.
struct BitWriter<'a> {
    buf: &'a mut [u8],
    j: usize,
    acc: u64,
    nacc: u32,
    overrun: bool,
}

impl<'a> BitWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            j: 0,
            acc: 0,
            nacc: 0,
            overrun: false,
        }
    }

    #[inline]
    fn store(&mut self, b: u8) {
        match self.buf.get_mut(self.j) {
            Some(slot) => *slot = b,
            None => self.overrun = true,
        }
        self.j += 1;
    }

    /// Append the low `n` bits of `v`, most significant first, `n <= 64`.
    #[inline]
    fn put(&mut self, v: u64, n: u32) {
        if n > 32 {
            self.put_half(v >> 32, n - 32);
            self.put_half(v, 32);
        } else {
            self.put_half(v, n);
        }
    }

    /// `put` for `n <= 32`, so `acc` never holds more than 39 bits.
    #[inline]
    fn put_half(&mut self, v: u64, n: u32) {
        self.acc = (self.acc << n) | (v & mask_u64(n as usize));
        self.nacc += n;
        while self.nacc >= 8 {
            self.nacc -= 8;
            self.store((self.acc >> self.nacc) as u8);
        }
    }

    /// Store the hanging bits and return the C cursor's byte index: the
    /// partial byte, or one past the last byte when the final bit filled it.
    /// Fails if any byte fell past the end of the buffer.
    fn finish(mut self) -> FormatResult<usize> {
        if self.nacc > 0 {
            let b = (self.acc << (8 - self.nacc)) as u8;
            match self.buf.get_mut(self.j) {
                Some(slot) => *slot = b,
                None => self.overrun = true,
            }
        }
        if self.overrun {
            return Err(FormatError::InvalidData(
                "packed stream longer than the buffer it was sized for".into(),
            ));
        }
        Ok(self.j)
    }
}

/// A packed bit stream being read, the counterpart of [`BitWriter`]:
/// `acc` holds the `nacc` bits already taken from the buffer and not yet
/// consumed. A byte is loaded only once a value needs it, so the stream
/// runs short exactly where the C's byte cursor did, with `short` as the
/// message.
struct BitReader<'a> {
    buf: &'a [u8],
    j: usize,
    acc: u64,
    nacc: u32,
    short: &'static str,
}

impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8], short: &'static str) -> Self {
        Self {
            buf,
            j: 0,
            acc: 0,
            nacc: 0,
            short,
        }
    }

    /// Take the next `n` bits, most significant first, `n <= 64`.
    #[inline]
    fn get(&mut self, n: u32) -> FormatResult<u64> {
        if n > 32 {
            let hi = self.get_half(n - 32)?;
            let lo = self.get_half(32)?;
            Ok((hi << 32) | lo)
        } else {
            self.get_half(n)
        }
    }

    /// `get` for `n <= 32`, so `acc` never holds more than 39 bits.
    #[inline]
    fn get_half(&mut self, n: u32) -> FormatResult<u64> {
        while self.nacc < n {
            let Some(&b) = self.buf.get(self.j) else {
                return Err(FormatError::InvalidData(self.short.into()));
            };
            self.acc = (self.acc << 8) | u64::from(b);
            self.j += 1;
            self.nacc += 8;
        }
        self.nacc -= n;
        Ok((self.acc >> self.nacc) & mask_u64(n as usize))
    }
}

const NBIT_SHORT: &str = "nbit: buffer too short";

/// The bytes of one atomic element that carry packed bits, in stream
/// order: `(index, bits, shift)` — the byte, how many of its bits the
/// stream holds, and where in the byte they sit. This is the byte walk of
/// `H5Z__nbit_compress_one_atomic`: from the byte holding the field's most
/// significant bit to the one holding its least, each contributing the
/// field bits it covers, so the stream carries the `precision`-bit field
/// most significant bit first.
fn nbit_bytes(p: &NbitAtomic) -> impl Iterator<Item = (usize, u32, u32)> {
    let len = p.size * 8;
    let top = p.precision + p.offset;
    let (begin, end, step): (i64, i64, i64) = if p.order == NBIT_ORDER_LE {
        let begin = if top.is_multiple_of(8) {
            top / 8 - 1
        } else {
            top / 8
        };
        (i64::from(begin), i64::from(p.offset / 8), -1)
    } else {
        let end = if p.offset.is_multiple_of(8) {
            (len - p.offset) / 8 - 1
        } else {
            (len - p.offset) / 8
        };
        (i64::from((len - top) / 8), i64::from(end), 1)
    };
    let p = *p;
    std::iter::successors(Some(begin), move |&k| (k != end).then(|| k + step)).map(move |k| {
        let (bits, shift) = if begin == end {
            (p.precision, p.offset % 8)
        } else if k == begin {
            (8 - (len - top) % 8, 0)
        } else if k == end {
            let bits = 8 - p.offset % 8;
            (bits, 8 - bits)
        } else {
            (8, 0)
        };
        (k as usize, bits, shift)
    })
}

/// An `N`-byte element as one integer, `N <= 8`. The width is a constant
/// so the copy compiles to a load rather than a `memcpy` call per element.
#[inline]
fn load_uint<const N: usize>(bytes: [u8; N], le: bool) -> u64 {
    let mut padded = [0u8; 8];
    if le {
        padded[..N].copy_from_slice(&bytes);
        u64::from_le_bytes(padded)
    } else {
        padded[8 - N..].copy_from_slice(&bytes);
        u64::from_be_bytes(padded)
    }
}

/// The `N`-byte element holding `v`, `N <= 8`.
#[inline]
fn store_uint<const N: usize>(v: u64, le: bool) -> [u8; N] {
    let mut out = [0u8; N];
    if le {
        out.copy_from_slice(&v.to_le_bytes()[..N]);
    } else {
        out.copy_from_slice(&v.to_be_bytes()[8 - N..]);
    }
    out
}

/// Call `$f::<N>($args)` with `N` the element width, one of 1, 2, 4 and
/// 8 — the widths `H5Z__scaleoffset_get_type` admits and the ones an nbit
/// atomic takes the single-load path for.
macro_rules! by_width {
    ($size:expr, $f:ident($($arg:expr),* $(,)?)) => {
        match $size {
            1 => $f::<1>($($arg),*),
            2 => $f::<2>($($arg),*),
            4 => $f::<4>($($arg),*),
            8 => $f::<8>($($arg),*),
            n => unreachable!("element width {n} is not 1, 2, 4 or 8"),
        }
    };
}

/// The packed field of one element, `N` bytes wide.
#[inline]
fn nbit_field<const N: usize>(elem: &[u8], le: bool, offset: u32) -> u64 {
    load_uint::<N>(elem.try_into().expect("elem is N bytes"), le) >> offset
}

/// Store a field read back from the stream into its `N`-byte element.
#[inline]
fn nbit_place<const N: usize>(elem: &mut [u8], le: bool, offset: u32, field: u64) {
    elem.copy_from_slice(&store_uint::<N>(field << offset, le));
}

/// Pack a whole buffer of `N`-byte atomic elements: the top-level atomic
/// case, run as one loop with the width fixed instead of a dispatch per
/// element.
fn nbit_compress_atomics<const N: usize>(data: &[u8], w: &mut BitWriter, p: &NbitAtomic) {
    let le = p.order == NBIT_ORDER_LE;
    let (elems, _) = data.as_chunks::<N>();
    for &e in elems {
        w.put(load_uint(e, le) >> p.offset, p.precision);
    }
}

/// Unpack a whole buffer of `N`-byte atomic elements.
fn nbit_decompress_atomics<const N: usize>(
    out: &mut [u8],
    r: &mut BitReader,
    p: &NbitAtomic,
) -> FormatResult<()> {
    let le = p.order == NBIT_ORDER_LE;
    let (elems, _) = out.as_chunks_mut::<N>();
    for e in elems {
        *e = store_uint(r.get(p.precision)? << p.offset, le);
    }
    Ok(())
}

/// The nbit parameter list, read through a bounded cursor.
///
/// The datatype tree that drives the walk through the parameters is held
/// in those same parameters, so a list that stops short of the type it
/// describes can only be caught at each step, never measured up front —
/// the bound `H5Z_NBIT_PARMS_AVAIL` puts on every read in `H5Znbit.c`.
/// Every read of the list goes through [`Parms::next`], so no walker can
/// index past it.
struct Parms<'a> {
    list: &'a [u32],
    pos: usize,
}

impl<'a> Parms<'a> {
    fn at(list: &'a [u32], pos: usize) -> Self {
        Self { list, pos }
    }

    /// The next parameter, or the truncation error.
    fn next(&mut self) -> FormatResult<u32> {
        let v = *self
            .list
            .get(self.pos)
            .ok_or_else(|| FormatError::InvalidData("nbit: parameter list truncated".into()))?;
        self.pos += 1;
        Ok(v)
    }

    fn position(&self) -> usize {
        self.pos
    }

    /// Rewind to a position taken from [`Parms::position`], so one element
    /// description is walked once per repeat.
    fn seek(&mut self, pos: usize) {
        self.pos = pos;
    }
}

/// The `size` bytes of one element at `offset`, or the error a description
/// that reaches past the buffer earns. The C indexes `data` unchecked here;
/// this port refuses rather than panic.
fn element(data: &[u8], offset: usize, size: u32) -> FormatResult<&[u8]> {
    offset
        .checked_add(size as usize)
        .and_then(|end| data.get(offset..end))
        .ok_or_else(|| FormatError::InvalidData("nbit: element extends past buffer".into()))
}

/// The mutable counterpart of [`element`].
fn element_mut(data: &mut [u8], offset: usize, size: u32) -> FormatResult<&mut [u8]> {
    offset
        .checked_add(size as usize)
        .and_then(|end| data.get_mut(offset..end))
        .ok_or_else(|| FormatError::InvalidData("nbit: element extends past buffer".into()))
}

/// How many `base_size`-byte elements an array of `total_size` bytes holds:
/// the C's `total_size / base_size`, refusing the zero divisor a crafted
/// list can carry.
fn repeat_count(total_size: u32, base_size: u32) -> FormatResult<usize> {
    if base_size == 0 {
        return Err(FormatError::InvalidData(
            "nbit: zero-sized array base type".into(),
        ));
    }
    Ok((total_size / base_size) as usize)
}

/// Decompress one nooptype element, mirroring `H5Z__nbit_decompress_one_nooptype`.
fn nbit_decompress_one_nooptype(
    data: &mut [u8],
    data_offset: usize,
    r: &mut BitReader,
    size: u32,
) -> FormatResult<()> {
    for b in element_mut(data, data_offset, size)? {
        *b = r.get(8)? as u8;
    }
    Ok(())
}

/// Compress one nooptype element, mirroring `H5Z__nbit_compress_one_nooptype`.
fn nbit_compress_one_nooptype(
    data: &[u8],
    data_offset: usize,
    w: &mut BitWriter,
    size: u32,
) -> FormatResult<()> {
    for &b in element(data, data_offset, size)? {
        w.put(u64::from(b), 8);
    }
    Ok(())
}

/// Decompress one atomic element, mirroring `H5Z__nbit_decompress_one_atomic`.
///
/// The bytes outside the field stay zero, as the C leaves them in its
/// zero-filled output.
fn nbit_decompress_one_atomic(
    data: &mut [u8],
    data_offset: usize,
    r: &mut BitReader,
    p: &NbitAtomic,
) -> FormatResult<()> {
    let elem = element_mut(data, data_offset, p.size)?;
    if matches!(p.size, 1 | 2 | 4 | 8) {
        let field = r.get(p.precision)?;
        let le = p.order == NBIT_ORDER_LE;
        by_width!(p.size, nbit_place(elem, le, p.offset, field));
        return Ok(());
    }
    for (k, bits, shift) in nbit_bytes(p) {
        elem[k] = (r.get(bits)? << shift) as u8;
    }
    Ok(())
}

/// Compress one atomic element, mirroring `H5Z__nbit_compress_one_atomic`.
fn nbit_compress_one_atomic(
    data: &[u8],
    data_offset: usize,
    w: &mut BitWriter,
    p: &NbitAtomic,
) -> FormatResult<()> {
    let elem = element(data, data_offset, p.size)?;
    if matches!(p.size, 1 | 2 | 4 | 8) {
        let le = p.order == NBIT_ORDER_LE;
        w.put(
            by_width!(p.size, nbit_field(elem, le, p.offset)),
            p.precision,
        );
        return Ok(());
    }
    for (k, bits, shift) in nbit_bytes(p) {
        w.put(u64::from(elem[k] >> shift), bits);
    }
    Ok(())
}

/// Read an atomic parameter group (after the class code has already been
/// consumed): `size, order, precision, offset`.
fn read_atomic(parms: &mut Parms) -> FormatResult<NbitAtomic> {
    let p = NbitAtomic {
        size: parms.next()?,
        order: parms.next()?,
        precision: parms.next()?,
        offset: parms.next()?,
    };
    // Validate every atomic (top-level, array member, compound member) so
    // the bit math below cannot overflow or panic on a crafted file.
    let bits = p.size.checked_mul(8);
    let span = p.precision.checked_add(p.offset);
    match (bits, span) {
        (Some(bits), Some(span))
            if p.size > 0 && p.precision > 0 && p.precision <= bits && span <= bits => {}
        _ => {
            return Err(FormatError::InvalidData(format!(
                "nbit: invalid atomic datatype (size={}, precision={}, offset={})",
                p.size, p.precision, p.offset
            )));
        }
    }
    Ok(p)
}

/// Decompress one array element, mirroring `H5Z__nbit_decompress_one_array`.
fn nbit_decompress_one_array(
    data: &mut [u8],
    data_offset: usize,
    r: &mut BitReader,
    parms: &mut Parms,
) -> FormatResult<()> {
    let total_size = parms.next()?;
    let base_class = parms.next()?;

    match base_class {
        NBIT_ATOMIC => {
            let p = read_atomic(parms)?;
            let n = repeat_count(total_size, p.size)?;
            for i in 0..n {
                nbit_decompress_one_atomic(data, data_offset + i * p.size as usize, r, &p)?;
            }
        }
        NBIT_ARRAY => {
            let begin = parms.position();
            let base_size = parms.next()?;
            let n = repeat_count(total_size, base_size)?;
            for i in 0..n {
                parms.seek(begin);
                nbit_decompress_one_array(data, data_offset + i * base_size as usize, r, parms)?;
            }
        }
        NBIT_COMPOUND => {
            let begin = parms.position();
            let base_size = parms.next()?;
            let n = repeat_count(total_size, base_size)?;
            for i in 0..n {
                parms.seek(begin);
                nbit_decompress_one_compound(data, data_offset + i * base_size as usize, r, parms)?;
            }
        }
        NBIT_NOOPTYPE => {
            parms.next()?; // skip size of no-op type
            nbit_decompress_one_nooptype(data, data_offset, r, total_size)?;
        }
        _ => {
            return Err(FormatError::InvalidData(format!(
                "nbit: bad base class {}",
                base_class
            )))
        }
    }
    Ok(())
}

/// Decompress one compound element, mirroring `H5Z__nbit_decompress_one_compound`.
fn nbit_decompress_one_compound(
    data: &mut [u8],
    data_offset: usize,
    r: &mut BitReader,
    parms: &mut Parms,
) -> FormatResult<()> {
    parms.next()?; // skip compound size
    let nmembers = parms.next()?;

    for _ in 0..nmembers {
        let member_offset = parms.next()? as usize;
        let member_class = parms.next()?;

        match member_class {
            NBIT_ATOMIC => {
                let p = read_atomic(parms)?;
                nbit_decompress_one_atomic(data, data_offset + member_offset, r, &p)?;
            }
            NBIT_ARRAY => {
                nbit_decompress_one_array(data, data_offset + member_offset, r, parms)?;
            }
            NBIT_COMPOUND => {
                nbit_decompress_one_compound(data, data_offset + member_offset, r, parms)?;
            }
            NBIT_NOOPTYPE => {
                let size = parms.next()?;
                nbit_decompress_one_nooptype(data, data_offset + member_offset, r, size)?;
            }
            _ => {
                return Err(FormatError::InvalidData(format!(
                    "nbit: bad member class {}",
                    member_class
                )))
            }
        }
    }
    Ok(())
}

/// Compress one array element, mirroring `H5Z__nbit_compress_one_array`.
fn nbit_compress_one_array(
    data: &[u8],
    data_offset: usize,
    w: &mut BitWriter,
    parms: &mut Parms,
) -> FormatResult<()> {
    let total_size = parms.next()?;
    let base_class = parms.next()?;

    match base_class {
        NBIT_ATOMIC => {
            let p = read_atomic(parms)?;
            let n = repeat_count(total_size, p.size)?;
            for i in 0..n {
                nbit_compress_one_atomic(data, data_offset + i * p.size as usize, w, &p)?;
            }
        }
        NBIT_ARRAY => {
            let begin = parms.position();
            let base_size = parms.next()?;
            let n = repeat_count(total_size, base_size)?;
            for i in 0..n {
                parms.seek(begin);
                nbit_compress_one_array(data, data_offset + i * base_size as usize, w, parms)?;
            }
        }
        NBIT_COMPOUND => {
            let begin = parms.position();
            let base_size = parms.next()?;
            let n = repeat_count(total_size, base_size)?;
            for i in 0..n {
                parms.seek(begin);
                nbit_compress_one_compound(data, data_offset + i * base_size as usize, w, parms)?;
            }
        }
        NBIT_NOOPTYPE => {
            parms.next()?;
            nbit_compress_one_nooptype(data, data_offset, w, total_size)?;
        }
        _ => {
            return Err(FormatError::InvalidData(format!(
                "nbit: bad base class {}",
                base_class
            )))
        }
    }
    Ok(())
}

/// Compress one compound element, mirroring `H5Z__nbit_compress_one_compound`.
fn nbit_compress_one_compound(
    data: &[u8],
    data_offset: usize,
    w: &mut BitWriter,
    parms: &mut Parms,
) -> FormatResult<()> {
    parms.next()?;
    let nmembers = parms.next()?;

    for _ in 0..nmembers {
        let member_offset = parms.next()? as usize;
        let member_class = parms.next()?;

        match member_class {
            NBIT_ATOMIC => {
                let p = read_atomic(parms)?;
                nbit_compress_one_atomic(data, data_offset + member_offset, w, &p)?;
            }
            NBIT_ARRAY => {
                nbit_compress_one_array(data, data_offset + member_offset, w, parms)?;
            }
            NBIT_COMPOUND => {
                nbit_compress_one_compound(data, data_offset + member_offset, w, parms)?;
            }
            NBIT_NOOPTYPE => {
                let size = parms.next()?;
                nbit_compress_one_nooptype(data, data_offset + member_offset, w, size)?;
            }
            _ => {
                return Err(FormatError::InvalidData(format!(
                    "nbit: bad member class {}",
                    member_class
                )))
            }
        }
    }
    Ok(())
}

/// `H5Z__set_local_nbit` (H5Znbit.c:752-909 at eeba6ab8): the whole
/// parameter tree, from the dataset's type and the `npoints` elements of a
/// chunk, since `H5Pset_nbit` gives the filter no value of its own. A type
/// other than integer, float, array or compound gets the header alone.
pub(crate) fn nbit_set_local(dt: &DatatypeMessage, npoints: u32) -> FormatResult<Vec<u32>> {
    let mut cd = vec![0, 0, npoints];
    let mut need_not_compress = true;
    match dt {
        DatatypeMessage::FixedPoint { .. } | DatatypeMessage::FloatingPoint { .. } => {
            nbit_parms_atomic(dt, &mut cd, &mut need_not_compress)?
        }
        DatatypeMessage::Array { .. } => nbit_parms_array(dt, &mut cd, &mut need_not_compress)?,
        DatatypeMessage::Compound { .. } => {
            nbit_parms_compound(dt, &mut cd, &mut need_not_compress)?
        }
        _ => {}
    }
    if cd.len() > NBIT_MAX_NPARMS {
        return Err(FormatError::InvalidData(
            "datatype needs too many nbit parameters".into(),
        ));
    }
    cd[0] = cd.len() as u32;
    cd[1] = u32::from(need_not_compress);
    Ok(cd)
}

/// `H5Z_NBIT_MAX_NPARMS`.
const NBIT_MAX_NPARMS: usize = 4096;

/// `H5Z__set_parms_atomic` (H5Znbit.c:419-493).
fn nbit_parms_atomic(
    dt: &DatatypeMessage,
    cd: &mut Vec<u32>,
    need_not_compress: &mut bool,
) -> FormatResult<()> {
    let (size, byte_order, offset, precision) = match dt {
        DatatypeMessage::FixedPoint {
            size,
            byte_order,
            bit_offset,
            bit_precision,
            ..
        }
        | DatatypeMessage::FloatingPoint {
            size,
            byte_order,
            bit_offset,
            bit_precision,
            ..
        } => (
            *size,
            *byte_order,
            u32::from(*bit_offset),
            u32::from(*bit_precision),
        ),
        _ => unreachable!("an nbit atomic is an integer or a float"),
    };
    let bits = u64::from(size) * 8;
    if precision == 0 {
        return Err(FormatError::InvalidData("bad datatype precision".into()));
    }
    if u64::from(precision) > bits || u64::from(precision) + u64::from(offset) > bits {
        return Err(FormatError::InvalidData(
            "invalid datatype precision/offset".into(),
        ));
    }
    let order = match byte_order {
        ByteOrder::LittleEndian => NBIT_ORDER_LE,
        ByteOrder::BigEndian => NBIT_ORDER_BE,
        // H5Znbit.c:447-462 at eeba6ab8.
        ByteOrder::Vax => {
            return Err(FormatError::InvalidData(
                "bad datatype endianness order".into(),
            ))
        }
    };
    cd.extend([NBIT_ATOMIC, size, order, precision, offset]);
    if offset != 0 || u64::from(precision) != bits {
        *need_not_compress = false;
    }
    Ok(())
}

/// `H5Z__set_parms_nooptype` (H5Znbit.c:385-405).
fn nbit_parms_nooptype(dt: &DatatypeMessage, cd: &mut Vec<u32>) {
    cd.extend([NBIT_NOOPTYPE, dt.element_size()]);
}

/// `H5Z__set_parms_array` (H5Znbit.c:507-594): a variable-length base,
/// string or sequence, is refused.
fn nbit_parms_array(
    dt: &DatatypeMessage,
    cd: &mut Vec<u32>,
    need_not_compress: &mut bool,
) -> FormatResult<()> {
    let DatatypeMessage::Array { base, .. } = dt else {
        unreachable!("nbit_parms_array takes an array");
    };
    cd.extend([NBIT_ARRAY, dt.element_size()]);
    match base.as_ref() {
        DatatypeMessage::FixedPoint { .. } | DatatypeMessage::FloatingPoint { .. } => {
            nbit_parms_atomic(base, cd, need_not_compress)
        }
        DatatypeMessage::Array { .. } => nbit_parms_array(base, cd, need_not_compress),
        DatatypeMessage::Compound { .. } => nbit_parms_compound(base, cd, need_not_compress),
        DatatypeMessage::VarLenString { .. } | DatatypeMessage::VarLenSequence { .. } => Err(
            FormatError::InvalidData("datatype not supported by nbit".into()),
        ),
        _ => {
            nbit_parms_nooptype(base, cd);
            Ok(())
        }
    }
}

/// `H5Z__set_parms_compound` (H5Znbit.c:608-739): a variable-length member
/// is sized by the distance to the next member's offset, or to the end —
/// the next by offset, since a compound holding one is
/// [`located`](DatatypeMessage::located).
fn nbit_parms_compound(
    dt: &DatatypeMessage,
    cd: &mut Vec<u32>,
    need_not_compress: &mut bool,
) -> FormatResult<()> {
    let DatatypeMessage::Compound { size, members } = dt else {
        unreachable!("nbit_parms_compound takes a compound");
    };
    cd.extend([NBIT_COMPOUND, *size, members.len() as u32]);
    for (u, m) in members.iter().enumerate() {
        cd.push(m.offset);
        match &m.datatype {
            DatatypeMessage::FixedPoint { .. } | DatatypeMessage::FloatingPoint { .. } => {
                nbit_parms_atomic(&m.datatype, cd, need_not_compress)?
            }
            DatatypeMessage::Array { .. } => nbit_parms_array(&m.datatype, cd, need_not_compress)?,
            DatatypeMessage::Compound { .. } => {
                nbit_parms_compound(&m.datatype, cd, need_not_compress)?
            }
            DatatypeMessage::VarLenString { .. } | DatatypeMessage::VarLenSequence { .. } => {
                let next = members.get(u + 1).map_or(*size, |n| n.offset);
                cd.extend([NBIT_NOOPTYPE, next.wrapping_sub(m.offset)]);
            }
            other => nbit_parms_nooptype(other, cd),
        }
    }
    Ok(())
}

/// The parameters the filter header always occupies: count, no-compression
/// flag, element count, datatype class and datatype size.
const NBIT_HEADER_NPARMS: usize = 5;

/// The bytes [`apply_nbit`] decompresses to, or `None` where it passes the
/// buffer through or refuses `cd_values`.
pub(crate) fn nbit_decoded_len(cd_values: &[u32]) -> Option<u64> {
    if cd_values.len() < NBIT_HEADER_NPARMS || cd_values[1] != 0 {
        return None;
    }
    Some(u64::from(cd_values[2]) * u64::from(cd_values[4]))
}

/// Apply the HDF5 N-bit filter.
///
/// `cd_values` follows `H5Znbit.c`'s schema:
/// `[0]` = number of parameters, `[1]` = need-not-compress flag,
/// `[2]` = element count, `[3..]` = the datatype parameter tree.
///
/// On compress, `data` is the raw element buffer; on decompress, `data`
/// is the packed buffer and the result is the unpacked element buffer.
///
/// Both directions read the parameter tree a file stores, so both are
/// bounded against it the way `H5Z__filter_nbit` bounds its read path:
/// the header must be present and the count must match (#6497), and the
/// walkers above refuse a tree that outruns the list or the buffer.
pub fn apply_nbit(data: &[u8], cd_values: &[u32], compress: bool) -> FormatResult<Vec<u8>> {
    let too_short = || FormatError::InvalidData("nbit: cd_values too short".into());
    let &[count, need_not_compress, ..] = cd_values else {
        return Err(too_short());
    };
    if count as usize != cd_values.len() {
        return Err(FormatError::InvalidData(format!(
            "nbit: cd_values[0] names {count} parameters but {} are stored",
            cd_values.len()
        )));
    }
    // A pass-through is decided before the datatype is read: for a class it
    // does not pack (an enum, a bit field, a string) `H5Z__set_local_nbit`
    // stores no datatype parameters at all, only the count, this flag and
    // the element count.
    if need_not_compress != 0 {
        return Ok(data.to_vec());
    }
    if cd_values.len() < NBIT_HEADER_NPARMS {
        return Err(too_short());
    }

    let d_nelmts = cd_values[2] as usize;
    let dtype_size = cd_values[4] as usize;
    if dtype_size == 0 {
        return Err(FormatError::InvalidData("nbit: zero datatype size".into()));
    }
    // `H5Z__filter_nbit`'s `size_out` (H5Znbit.c:949 at eeba6ab8), exact on
    // every width; only allocating it can fail.
    let unpacked_size = u64::from(cd_values[2]) * u64::from(cd_values[4]);

    if compress {
        if data.len() as u64 != unpacked_size {
            return Err(FormatError::InvalidData(format!(
                "nbit: input size {} != expected {}",
                data.len(),
                unpacked_size
            )));
        }
        // Worst case the packed buffer is the same size as the unpacked one.
        let mut buffer = vec![0u8; data.len() + 1];
        let mut w = BitWriter::new(&mut buffer);
        match cd_values[3] {
            NBIT_ATOMIC => {
                let p = read_atomic(&mut Parms::at(cd_values, 4))?;
                if matches!(p.size, 1 | 2 | 4 | 8) {
                    by_width!(p.size, nbit_compress_atomics(data, &mut w, &p));
                } else {
                    for i in 0..d_nelmts {
                        nbit_compress_one_atomic(data, i * p.size as usize, &mut w, &p)?;
                    }
                }
            }
            NBIT_ARRAY => {
                for i in 0..d_nelmts {
                    let mut parms = Parms::at(cd_values, 4);
                    nbit_compress_one_array(data, i * dtype_size, &mut w, &mut parms)?;
                }
            }
            NBIT_COMPOUND => {
                for i in 0..d_nelmts {
                    let mut parms = Parms::at(cd_values, 4);
                    nbit_compress_one_compound(data, i * dtype_size, &mut w, &mut parms)?;
                }
            }
            other => {
                return Err(FormatError::InvalidData(format!(
                    "nbit: unsupported top class {}",
                    other
                )))
            }
        }
        // libhdf5 reports new_size + 1 (any hanging bits round up).
        let j = w.finish()?;
        buffer.truncate(j + 1);
        Ok(buffer)
    } else {
        // A crafted count can name more than any machine holds; fail the
        // way `H5MM_malloc` fails in `H5Z__filter_nbit`, not by aborting.
        let cannot_allocate = || {
            FormatError::InvalidData(format!(
                "nbit: cannot allocate {unpacked_size} bytes for decompression"
            ))
        };
        let unpacked_size = usize::try_from(unpacked_size).map_err(|_| cannot_allocate())?;
        let mut out = Vec::new();
        out.try_reserve_exact(unpacked_size)
            .map_err(|_| cannot_allocate())?;
        out.resize(unpacked_size, 0);
        let mut r = BitReader::new(data, NBIT_SHORT);
        match cd_values[3] {
            NBIT_ATOMIC => {
                let p = read_atomic(&mut Parms::at(cd_values, 4))?;
                if matches!(p.size, 1 | 2 | 4 | 8) {
                    by_width!(p.size, nbit_decompress_atomics(&mut out, &mut r, &p))?;
                } else {
                    for i in 0..d_nelmts {
                        nbit_decompress_one_atomic(&mut out, i * p.size as usize, &mut r, &p)?;
                    }
                }
            }
            NBIT_ARRAY => {
                for i in 0..d_nelmts {
                    let mut parms = Parms::at(cd_values, 4);
                    nbit_decompress_one_array(&mut out, i * dtype_size, &mut r, &mut parms)?;
                }
            }
            NBIT_COMPOUND => {
                for i in 0..d_nelmts {
                    let mut parms = Parms::at(cd_values, 4);
                    nbit_decompress_one_compound(&mut out, i * dtype_size, &mut r, &mut parms)?;
                }
            }
            other => {
                return Err(FormatError::InvalidData(format!(
                    "nbit: unsupported top class {}",
                    other
                )))
            }
        }
        Ok(out)
    }
}

// ===========================================================================
//  Scale-offset filter (H5Z_FILTER_SCALEOFFSET, id 6)
// ===========================================================================

// cd_values index layout (H5Zscaleoffset.c).
const SO_PARM_SCALETYPE: usize = 0;
const SO_PARM_SCALEFACTOR: usize = 1;
const SO_PARM_NELMTS: usize = 2;
const SO_PARM_CLASS: usize = 3;
const SO_PARM_SIZE: usize = 4;
const SO_PARM_SIGN: usize = 5;
const SO_PARM_ORDER: usize = 6;
const SO_PARM_FILAVAIL: usize = 7;
/// First cd_values index holding the (optional) packed fill value.
const SO_PARM_FILVAL: usize = 8;

pub(crate) const SO_CLS_INTEGER: u32 = 0;
pub(crate) const SO_CLS_FLOAT: u32 = 1;
pub(crate) const SO_ORDER_LE: u32 = 0;
const SO_FILL_DEFINED: u32 = 1;
// Float scale type: 0 = variable-minimum-bits (D-scale); 1 = E-scale (unsupported).
pub(crate) const SO_FLOAT_DSCALE: u32 = 0;
/// `H5Z_SCALEOFFSET_SGN_NONE`: an unsigned integer.
pub(crate) const SO_SGN_NONE: u32 = 0;
/// `H5Z_SCALEOFFSET_SGN_2`: a two's-complement signed integer.
pub(crate) const SO_SGN_2: u32 = 1;
/// `H5Z_SCALEOFFSET_ORDER_BE`.
pub(crate) const SO_ORDER_BE: u32 = 1;
/// `H5Z_SCALEOFFSET_TOTAL_NPARMS`: the length of the stored `cd_values`.
pub(crate) const SO_TOTAL_NPARMS: usize = 20;

/// 21-byte parameter header stored in front of every scale-offset chunk.
const SO_BUF_OFFSET: usize = 21;

const SO_SHORT: &str = "scaleoffset: buffer too short";

/// `H5Z__scaleoffset_log2`: the ceiling of log2, with `log2(0) == 1`.
fn so_log2(num: u64) -> u32 {
    let mut v = 0u32;
    let mut lower_bound: u64 = 1;
    let mut val = num;
    while {
        val >>= 1;
        val != 0
    } {
        v += 1;
        lower_bound <<= 1;
    }
    if num == lower_bound {
        v
    } else {
        v + 1
    }
}

/// The filter parameters `cd_values` carries, parsed once for both
/// directions the way `H5Z__filter_scaleoffset` reads them before it splits
/// on `H5Z_FLAG_REVERSE`.
#[derive(Clone, Copy)]
struct SoParams {
    scale_factor: i32,
    d_nelmts: usize,
    dtype_class: u32,
    /// Element size in bytes; 1, 2, 4 or 8 (`H5Z__scaleoffset_get_type`).
    size: usize,
    /// The bytes of `d_nelmts` elements, exact on every width
    /// (H5Zscaleoffset.c:1239 at eeba6ab8); only allocating them can fail.
    nbytes: u64,
    dtype_sign: u32,
    order: u32,
    fill_defined: bool,
    /// The fill value's bit image, masked to `size` bytes.
    filval: u64,
}

impl SoParams {
    fn parse(cd_values: &[u32]) -> FormatResult<Self> {
        if cd_values.len() < 8 {
            return Err(FormatError::InvalidData(
                "scaleoffset: cd_values too short".into(),
            ));
        }
        let scale_type = cd_values[SO_PARM_SCALETYPE];
        let dtype_class = cd_values[SO_PARM_CLASS];
        let size = cd_values[SO_PARM_SIZE] as usize;
        let fill_defined = cd_values[SO_PARM_FILAVAIL] == SO_FILL_DEFINED;

        // `H5Z__scaleoffset_get_type` maps the size to a C integer type and
        // has none for the other widths.
        if !matches!(size, 1 | 2 | 4 | 8) {
            return Err(FormatError::InvalidData(format!(
                "scaleoffset: unsupported datatype size {}",
                size
            )));
        }
        if dtype_class == SO_CLS_FLOAT && scale_type != SO_FLOAT_DSCALE {
            return Err(FormatError::UnsupportedFeature(
                "scaleoffset E-scaling method is not supported".into(),
            ));
        }

        // Reconstruct the packed fill value from cd_values[8..]. libhdf5
        // stores it 4 bytes per cd_value, least-significant cd_value first;
        // each cd_value holds the bytes in the dataset datatype's byte order.
        // We read it as a raw `size`-byte little-endian-composed value
        // (correct for the common little-endian-dataset case h5py emits on
        // x86/ARM).
        let filval: u64 = if fill_defined {
            let mut v: u64 = 0;
            let n_cd = size.div_ceil(4);
            if cd_values.len() < SO_PARM_FILVAL + n_cd {
                return Err(FormatError::InvalidData(
                    "scaleoffset: cd_values missing fill value".into(),
                ));
            }
            for (w, cd) in cd_values[SO_PARM_FILVAL..SO_PARM_FILVAL + n_cd]
                .iter()
                .enumerate()
            {
                v |= (*cd as u64) << (w * 32);
            }
            v & mask_u64(size * 8)
        } else {
            0
        };

        // For integer types, a negative scale factor is reset to 0 by the
        // library, which makes it compute the minimum bit count itself.
        let mut scale_factor = cd_values[SO_PARM_SCALEFACTOR] as i32;
        if dtype_class == SO_CLS_INTEGER && scale_factor < 0 {
            scale_factor = 0;
        }

        let d_nelmts = cd_values[SO_PARM_NELMTS] as usize;
        let nbytes = u64::from(cd_values[SO_PARM_NELMTS]) * size as u64;
        Ok(Self {
            scale_factor,
            d_nelmts,
            dtype_class,
            size,
            nbytes,
            dtype_sign: cd_values[SO_PARM_SIGN],
            order: cd_values[SO_PARM_ORDER],
            fill_defined,
            filval,
        })
    }

    /// True when the filter does nothing at all in either direction: an
    /// integer dataset whose user-set minimum bit count already spans the
    /// datatype (`HGOTO_DONE(nbytes)` in `H5Z__filter_scaleoffset`, reached
    /// before the forward/reverse split, so no header is written either).
    fn is_noop(&self) -> bool {
        self.dtype_class == SO_CLS_INTEGER && self.scale_factor as usize == self.size * 8
    }

    /// The element's precision in bits.
    fn dtype_len(&self) -> u32 {
        (self.size * 8) as u32
    }

    /// The low `size * 8` bits set.
    fn width_mask(&self) -> u64 {
        mask_u64(self.size * 8)
    }
}

/// `~((u64)0 << n)`: the low `n` bits set.
fn mask_u64(n: usize) -> u64 {
    if n >= 64 {
        u64::MAX
    } else {
        !(u64::MAX << n)
    }
}

/// Pack every `N`-byte element of `buf` as its low `minbits` bits.
fn so_pack<const N: usize>(buf: &[u8], le: bool, minbits: u32, w: &mut BitWriter) {
    let (elems, _) = buf.as_chunks::<N>();
    for &elem in elems {
        w.put(load_uint(elem, le), minbits);
    }
}

/// Unpack `minbits` bits into every `N`-byte element of `out`.
fn so_unpack<const N: usize>(
    out: &mut [u8],
    le: bool,
    minbits: u32,
    r: &mut BitReader,
) -> FormatResult<()> {
    let (elems, _) = out.as_chunks_mut::<N>();
    for elem in elems {
        *elem = store_uint(r.get(minbits)?, le);
    }
    Ok(())
}

/// The bytes [`reverse_scaleoffset`] decompresses to, or `None` where it
/// refuses `cd_values`.
pub(crate) fn scaleoffset_decoded_len(cd_values: &[u32]) -> Option<u64> {
    SoParams::parse(cd_values).ok().map(|p| p.nbytes)
}

/// Reverse the HDF5 scale-offset filter (decompress only).
///
/// `cd_values` follows `H5Zscaleoffset.c`'s 20-entry schema. The output is
/// the raw element buffer in the dataset datatype's byte order.
pub fn reverse_scaleoffset(data: &[u8], cd_values: &[u32]) -> FormatResult<Vec<u8>> {
    let p = SoParams::parse(cd_values)?;
    let (size, order) = (p.size, p.order);
    // The elements stored raw at the front of `bytes`; a count past `usize`
    // is past any buffer, so it is short on every width.
    let raw = |bytes: &[u8]| {
        usize::try_from(p.nbytes)
            .ok()
            .and_then(|n| bytes.get(..n))
            .map(<[u8]>::to_vec)
            .ok_or_else(|| FormatError::InvalidData(SO_SHORT.into()))
    };

    if p.is_noop() {
        // A user-set minimum-bit count equal to full precision makes the
        // filter a no-op in both directions (`HGOTO_DONE(nbytes)`, before the
        // forward/reverse split in `H5Z__filter_scaleoffset`): the chunk is
        // the raw element buffer, with no parameter header in front of it.
        return raw(data);
    }

    // Read minbits + minval from the 21-byte header (always little-endian).
    if data.len() < SO_BUF_OFFSET {
        return Err(FormatError::InvalidData(
            "scaleoffset: buffer too short for header".into(),
        ));
    }
    let mut minbits: u32 = 0;
    for (i, &b) in data[..4].iter().enumerate() {
        minbits |= (b as u32) << (i * 8);
    }
    if minbits as usize > size * 8 {
        return Err(FormatError::InvalidData(
            "scaleoffset: minbits exceeds datatype size".into(),
        ));
    }
    let minval_size = std::cmp::min(8usize, data[4] as usize);
    let mut minval: u64 = 0;
    for i in 0..minval_size {
        minval |= (data[5 + i] as u64) << (i * 8);
    }

    // Special case: full precision -> payload copied verbatim.
    if minbits as usize == size * 8 {
        return raw(&data[SO_BUF_OFFSET..]);
    }

    let size_out = usize::try_from(p.nbytes).map_err(|_| {
        FormatError::InvalidData(format!(
            "scaleoffset: cannot allocate {} bytes for decompression",
            p.nbytes
        ))
    })?;
    let mut out = vec![0u8; size_out];

    if minbits != 0 {
        if data.len() < SO_BUF_OFFSET {
            return Err(FormatError::InvalidData(SO_SHORT.into()));
        }
        let mut r = BitReader::new(&data[SO_BUF_OFFSET..], SO_SHORT);
        let le = order == SO_ORDER_LE;
        by_width!(size, so_unpack(&mut out, le, minbits, &mut r))?;
    }
    // minbits == 0: out stays all-zero (all elements identical, no fill value).

    // Postprocess: add back minval (and apply float scaling).
    postdecompress(&mut out, &p, minbits, minval);

    Ok(out)
}

/// `H5Z__set_local_scaleoffset` (H5Zscaleoffset.c:922-1084 at eeba6ab8):
/// after the scale type and factor `H5Pset_scaleoffset` took, the
/// `npoints` elements of a chunk, the dataset type's class, size, sign and
/// order, and its fill value as a native-order number in the four-byte
/// words from index 8, zero-padded.
pub(crate) fn scaleoffset_set_local(
    user: &[u32],
    dt: &DatatypeMessage,
    npoints: u32,
    fill: &crate::format::messages::fill_value::Fill,
) -> FormatResult<Vec<u32>> {
    use crate::format::messages::fill_value::Fill;
    let mut cd = vec![0u32; SO_TOTAL_NPARMS];
    for (c, &u) in cd.iter_mut().zip(user.iter().take(SO_PARM_NELMTS)) {
        *c = u;
    }
    cd[SO_PARM_NELMTS] = npoints;
    let (class, size, byte_order) = match dt {
        DatatypeMessage::FixedPoint {
            size,
            byte_order,
            signed,
            ..
        } => {
            cd[SO_PARM_SIGN] = if *signed { SO_SGN_2 } else { SO_SGN_NONE };
            (SO_CLS_INTEGER, *size, *byte_order)
        }
        DatatypeMessage::FloatingPoint {
            size, byte_order, ..
        } => (SO_CLS_FLOAT, *size, *byte_order),
        _ => {
            return Err(FormatError::InvalidData(
                "datatype class not supported by scaleoffset".into(),
            ))
        }
    };
    cd[SO_PARM_CLASS] = class;
    cd[SO_PARM_SIZE] = size;
    cd[SO_PARM_ORDER] = match byte_order {
        ByteOrder::LittleEndian => SO_ORDER_LE,
        ByteOrder::BigEndian => SO_ORDER_BE,
        // H5Z__can_apply_scaleoffset (H5Zscaleoffset.c:781-783 at eeba6ab8).
        ByteOrder::Vax => {
            return Err(FormatError::InvalidData(
                "bad datatype endianness order".into(),
            ))
        }
    };
    if matches!(fill, Fill::Undefined) {
        return Ok(cd);
    }
    cd[SO_PARM_FILAVAIL] = SO_FILL_DEFINED;
    // `H5Z__scaleoffset_get_type`: the C type the fill is read as.
    let c_type = match class {
        SO_CLS_INTEGER => matches!(size, 1 | 2 | 4 | 8),
        _ => matches!(size, 4 | 8),
    };
    if !c_type {
        return Err(FormatError::InvalidData(
            "cannot use C integer datatype for cast".into(),
        ));
    }
    let mut value = fill
        .element()
        .map_or_else(|| vec![0u8; size as usize], <[u8]>::to_vec);
    if byte_order == ByteOrder::BigEndian {
        value.reverse();
    }
    for (c, word) in cd[SO_PARM_FILVAL..].iter_mut().zip(value.chunks(4)) {
        let mut le = [0u8; 4];
        le[..word.len()].copy_from_slice(word);
        *c = u32::from_le_bytes(le);
    }
    Ok(cd)
}

/// Apply the HDF5 scale-offset filter (compress).
///
/// `data` is the raw element buffer in the dataset datatype's byte order and
/// the result is the stored chunk: a 21-byte parameter header holding the
/// chosen minimum bit count and the chunk minimum, followed by the packed
/// values. Both the header and the compressed length mirror
/// `H5Z__filter_scaleoffset`'s forward branch, including its allocation of
/// one byte more than the packed bits need.
pub fn forward_scaleoffset(data: &[u8], cd_values: &[u32]) -> FormatResult<Vec<u8>> {
    let p = SoParams::parse(cd_values)?;
    let nbytes = data.len();
    if nbytes as u64 != p.nbytes {
        return Err(FormatError::InvalidData(format!(
            "scaleoffset: chunk is {} bytes, but the filter parameters describe {} elements of \
             {} bytes",
            data.len(),
            p.d_nelmts,
            p.size
        )));
    }
    if p.is_noop() {
        return Ok(data.to_vec());
    }
    if p.dtype_class == SO_CLS_INTEGER && p.scale_factor as usize > p.size * 8 {
        return Err(FormatError::InvalidData(
            "scaleoffset: minimum number of bits exceeds the datatype".into(),
        ));
    }

    // Preprocess: rewrite every element as its offset from the chunk minimum
    // (fill values become the all-ones sentinel), and settle the bit count
    // that offset needs.
    let mut buf = data.to_vec();
    let (minbits, minval) = if p.dtype_class == SO_CLS_INTEGER {
        by_width!(p.size, precompress_int(&mut buf, &p))
    } else {
        precompress_float(&mut buf, &p)?
    };
    debug_assert!(minbits <= p.dtype_len());

    // `size_out` is what libhdf5 allocates and reports: one byte more than
    // the packed bits occupy, which is what a reader finds stored.
    let packed = (nbytes as u64 * u64::from(minbits) / (p.size as u64 * 8)) as usize;
    let size_out = SO_BUF_OFFSET + packed + 1;
    let mut out = vec![0u8; size_out];
    out[..4].copy_from_slice(&minbits.to_le_bytes());
    // libhdf5 stores `sizeof(unsigned long long)` here and the reader takes
    // the smaller of that and its own, so the count of minval bytes that
    // follow is fixed at 8.
    out[4] = 8;
    out[5..13].copy_from_slice(&minval.to_le_bytes());

    if minbits as usize == p.size * 8 {
        // Full precision: the offsets need every bit, so they are stored
        // unpacked, and the trailing allocated byte is not part of the chunk.
        out.truncate(SO_BUF_OFFSET + nbytes);
        out[SO_BUF_OFFSET..].copy_from_slice(&buf);
        return Ok(out);
    }
    if minbits != 0 {
        let mut w = BitWriter::new(&mut out[SO_BUF_OFFSET..]);
        let le = p.order == SO_ORDER_LE;
        by_width!(p.size, so_pack(&buf, le, minbits, &mut w));
        w.finish()?;
    }
    // minbits == 0: every element is the chunk minimum, so the payload is
    // the single zero byte the size formula leaves.
    Ok(out)
}

/// Preprocess an integer chunk of `N`-byte elements, mirroring
/// `H5Z__scaleoffset_precompress_i`.
///
/// Returns `(minbits, minval)` and leaves `buf` holding each element's offset
/// from the chunk minimum — or the all-ones sentinel where the element was
/// the fill value.
fn precompress_int<const N: usize>(buf: &mut [u8], p: &SoParams) -> (u32, u64) {
    let signed = p.dtype_sign == SO_SGN_2;
    let le = p.order == SO_ORDER_LE;
    let width_mask = p.width_mask();
    // The comparison key: a signed element orders by its sign-extended
    // value, an unsigned one by its raw bits. `i128` holds both.
    let key = |raw: u64| -> i128 {
        if signed {
            i128::from(sign_extend::<N>(raw))
        } else {
            i128::from(raw)
        }
    };
    let (elems, _) = buf.as_chunks_mut::<N>();

    let mut minbits = p.scale_factor as u32;
    let mut min: i128 = 0;
    let mut max: i128 = 0;

    if p.fill_defined {
        // Fill elements take no part in the range.
        let first = elems.iter().position(|&e| load_uint(e, le) != p.filval);
        if let Some(f) = first {
            min = key(load_uint(elems[f], le));
            max = min;
            for &e in &elems[f..] {
                let raw = load_uint(e, le);
                if raw == p.filval {
                    continue;
                }
                let v = key(raw);
                max = max.max(v);
                min = min.min(v);
            }
        }
        if minbits == 0 {
            let span_minus_1 = (max - min) as u64;
            if span_minus_1 > width_mask - 2 {
                // No sentinel fits above the range; store at full precision.
                // libhdf5 leaves minval at 0 here, which the reader ignores.
                return (p.dtype_len(), 0);
            }
            minbits = so_log2(span_minus_1 + 2);
        }
        if minbits != p.dtype_len() {
            let sentinel = mask_u64(minbits as usize);
            for e in elems.iter_mut() {
                let raw = load_uint(*e, le);
                let v = if raw == p.filval {
                    sentinel
                } else {
                    (key(raw) - min) as u64 & width_mask
                };
                *e = store_uint(v, le);
            }
        }
    } else {
        if let Some(&e0) = elems.first() {
            min = key(load_uint(e0, le));
            max = min;
        }
        for &e in elems.iter() {
            let v = key(load_uint(e, le));
            max = max.max(v);
            min = min.min(v);
        }
        if minbits == 0 {
            let span_minus_1 = (max - min) as u64;
            if span_minus_1 > width_mask - 2 {
                return (p.dtype_len(), 0);
            }
            minbits = so_log2(span_minus_1 + 1);
        }
        if minbits != p.dtype_len() {
            for e in elems.iter_mut() {
                let v = (key(load_uint(*e, le)) - min) as u64 & width_mask;
                *e = store_uint(v, le);
            }
        }
    }

    (
        minbits,
        min as i64 as u64 & if signed { u64::MAX } else { width_mask },
    )
}

/// The float operations `H5Z_scaleoffset_precompress_3` performs, each in the
/// element's own precision: `powf`/`roundf`/`lroundf` for a 4-byte element,
/// `pow`/`round`/`lround` for an 8-byte one. Doing them all in `f64` would
/// pick a different `minbits` at the boundary for `float` data.
trait SoFloat:
    Copy
    + PartialOrd
    + std::ops::Mul<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Add<Output = Self>
{
    const ZERO: Self;
    fn from_stored(v: u64) -> Self;
    fn to_stored(self) -> u64;
    fn widen(self) -> f64;
    /// `(type)v` for a `double`.
    fn narrow(v: f64) -> Self;
    /// `(type)v` for a `long long`.
    fn from_int(v: i64) -> Self;
    /// `pow_fun((type)base, (type)exp)`.
    fn pow(base: f64, exp: f64) -> Self;
    fn abs(self) -> Self;
    /// `round_fun`: to nearest, halfway away from zero.
    fn round(self) -> Self;
    /// `lround_fun` / `llround_fun`.
    fn lround(self) -> i64;
}

impl SoFloat for f32 {
    const ZERO: Self = 0.0;
    fn from_stored(v: u64) -> Self {
        f32::from_bits(v as u32)
    }
    fn to_stored(self) -> u64 {
        self.to_bits() as u64
    }
    fn widen(self) -> f64 {
        self as f64
    }
    fn narrow(v: f64) -> Self {
        v as f32
    }
    fn from_int(v: i64) -> Self {
        v as f32
    }
    fn pow(base: f64, exp: f64) -> Self {
        (base as f32).powf(exp as f32)
    }
    fn abs(self) -> Self {
        f32::abs(self)
    }
    fn round(self) -> Self {
        f32::round(self)
    }
    fn lround(self) -> i64 {
        f32::round(self) as i64
    }
}

impl SoFloat for f64 {
    const ZERO: Self = 0.0;
    fn from_stored(v: u64) -> Self {
        f64::from_bits(v)
    }
    fn to_stored(self) -> u64 {
        self.to_bits()
    }
    fn widen(self) -> f64 {
        self
    }
    fn narrow(v: f64) -> Self {
        v
    }
    fn from_int(v: i64) -> Self {
        v as f64
    }
    fn pow(base: f64, exp: f64) -> Self {
        base.powf(exp)
    }
    fn abs(self) -> Self {
        f64::abs(self)
    }
    fn round(self) -> Self {
        f64::round(self)
    }
    fn lround(self) -> i64 {
        f64::round(self) as i64
    }
}

/// Preprocess a floating-point chunk by the variable-minimum-bits (D-scale)
/// method, mirroring `H5Z__scaleoffset_precompress_fd`.
///
/// Each value becomes the integer `round(v * 10^D - min * 10^D)`, so the
/// scale factor is the number of decimal digits kept. Returns
/// `(minbits, minval)`, where `minval` is the bit image of the chunk minimum
/// as a float — the form [`postdecompress`] reads it back in.
fn precompress_float(buf: &mut [u8], p: &SoParams) -> FormatResult<(u32, u64)> {
    match p.size {
        4 => Ok(precompress_float_typed::<f32, 4>(buf, p)),
        8 => Ok(precompress_float_typed::<f64, 8>(buf, p)),
        n => Err(FormatError::InvalidData(format!(
            "scaleoffset: no floating-point type of {n} bytes"
        ))),
    }
}

fn precompress_float_typed<T: SoFloat, const N: usize>(buf: &mut [u8], p: &SoParams) -> (u32, u64) {
    let d_val = p.scale_factor as f64;
    let pow10 = T::pow(10.0, d_val);
    let filval = T::from_stored(p.filval);
    let le = p.order == SO_ORDER_LE;
    let get = |e: [u8; N]| T::from_stored(load_uint(e, le));
    let (elems, _) = buf.as_chunks_mut::<N>();
    // `H5Z_scaleoffset_max_min_3` widens the difference to `double` and
    // compares against a `double` threshold whatever the element type is,
    // while `H5Z_scaleoffset_modify_1` stays in the element type. For a
    // 4-byte element the two thresholds are not the same number, so the scan
    // and the rewrite each use their own.
    let scan_epsilon = 10f64.powf(-d_val);
    let is_fill_scan = |v: T| (v - filval).widen().abs() < scan_epsilon;
    let modify_epsilon = T::pow(10.0, -d_val);
    let is_fill_modify = |v: T| (v - filval).abs() < modify_epsilon;

    let mut min = T::ZERO;
    let mut max = T::ZERO;
    if p.fill_defined {
        if let Some(f) = elems.iter().position(|&e| !is_fill_scan(get(e))) {
            min = get(elems[f]);
            max = min;
            for &e in &elems[f..] {
                let v = get(e);
                if is_fill_scan(v) {
                    continue;
                }
                if v > max {
                    max = v;
                }
                if v < min {
                    min = v;
                }
            }
        }
    } else if let Some(&e0) = elems.first() {
        min = get(e0);
        max = min;
        for &e in elems.iter() {
            let v = get(e);
            if v > max {
                max = v;
            }
            if v < min {
                min = v;
            }
        }
    }

    // `H5Z_scaleoffset_check_3`: the scaled span has to stay inside the signed
    // integer the values are stored as. When it does not, the library gives up
    // on scaling and stores at full precision, leaving `minval` at 0 (its
    // `goto done` skips `H5Z_scaleoffset_save_min`).
    let dtype_len = p.dtype_len();
    let scaled = max * pow10 - min * pow10;
    if scaled.round() > T::pow(2.0, (dtype_len - 1) as f64) {
        return (dtype_len, 0);
    }
    let span = scaled.lround() as u64 + 1;
    let minbits = if p.fill_defined {
        so_log2(span + 1)
    } else {
        so_log2(span)
    };

    if minbits != dtype_len {
        let sentinel = mask_u64(minbits as usize);
        for e in elems.iter_mut() {
            let v = get(*e);
            let stored = if p.fill_defined && is_fill_modify(v) {
                sentinel
            } else {
                (v * pow10 - min * pow10).lround() as u64 & p.width_mask()
            };
            *e = store_uint(stored, le);
        }
    }

    (minbits, min.to_stored())
}

/// Sign-extend the low `N * 8` bits of `v` to a full `i64`.
#[inline]
fn sign_extend<const N: usize>(v: u64) -> i64 {
    let shift = 64 - 8 * N as u32;
    ((v << shift) as i64) >> shift
}

/// Postprocess decompressed scale-offset data.
///
/// `minbits` and `minval` come from the per-chunk header rather than
/// `p`, so they stay explicit parameters; everything else `postdecompress`
/// needs is exactly what [`SoParams`] already parsed once for both filter
/// directions.
fn postdecompress(out: &mut [u8], p: &SoParams, minbits: u32, minval: u64) {
    // Sentinel: a fully decompressed value equal to (1 << minbits) - 1 is
    // restored to the fill value rather than offset-added.
    let sentinel = mask_u64(minbits as usize);
    if p.dtype_class == SO_CLS_INTEGER {
        by_width!(p.size, postdecompress_int(out, p, sentinel, minval));
    } else {
        // Float D-scale: value = (signed decompressed int) / 10^D + min,
        // where `min` reinterprets `minval`'s low bits as the float type.
        match p.size {
            4 => postdecompress_float::<f32, 4>(out, p, sentinel, minval),
            8 => postdecompress_float::<f64, 8>(out, p, sentinel, minval),
            _ => {}
        }
    }
}

/// `buf[i] = (buf[i] == sentinel) ? filval : buf[i] + minval` over `N`-byte
/// elements.
fn postdecompress_int<const N: usize>(out: &mut [u8], p: &SoParams, sentinel: u64, minval: u64) {
    let le = p.order == SO_ORDER_LE;
    let width_mask = p.width_mask();
    let (elems, _) = out.as_chunks_mut::<N>();
    for e in elems {
        let v = load_uint(*e, le);
        let result = if p.fill_defined && v == sentinel {
            p.filval
        } else {
            v.wrapping_add(minval) & width_mask
        };
        *e = store_uint(result, le);
    }
}

fn postdecompress_float<T: SoFloat, const N: usize>(
    out: &mut [u8],
    p: &SoParams,
    sentinel: u64,
    minval: u64,
) {
    let le = p.order == SO_ORDER_LE;
    let divisor = T::narrow(10f64.powf(p.scale_factor as f64));
    let min = T::from_stored(minval);
    let filval = T::from_stored(p.filval);
    let (elems, _) = out.as_chunks_mut::<N>();
    for e in elems {
        let raw = load_uint(*e, le);
        let val = if p.fill_defined && raw == sentinel {
            filval
        } else {
            T::from_int(sign_extend::<N>(raw)) / divisor + min
        };
        *e = store_uint(val.to_stored(), le);
    }
}

// ===========================================================================
//  Datatype conversion (H5T_convert equivalent)
// ===========================================================================

use crate::format::float_conv::{self, FloatFields};
use crate::format::messages::datatype::{
    fixed_string_content, BitPad, ByteOrder, CompoundMember, DatatypeMessage, EnumMember,
    IeeeFormat,
};

/// The bit layout of an integer-valued atomic datatype: a fixed-point
/// integer or a bit field. libhdf5 converts both to a native type by moving
/// the `precision` significant bits at `offset` down to bit 0, then filling
/// the bits above them — with the sign bit for a signed integer
/// (`H5T__conv_i_i`), with zeros for an unsigned one or a bit field, which
/// has no sign (`H5T__conv_b_b`). An enum's values are its base's, which is
/// how libhdf5 converts one to a number (`H5T__conv_enum_numeric`).
#[derive(Clone, Copy)]
pub(crate) struct IntLayout {
    pub size: usize,
    pub byte_order: ByteOrder,
    pub signed: bool,
    pub offset: usize,
    pub precision: usize,
    pub lsb_pad: BitPad,
    pub msb_pad: BitPad,
}

impl IntLayout {
    /// `dt`'s layout, or `None` when `dt` is not a fixed-point integer, a
    /// bit field or an enum over one, or is one in VAX order, which libhdf5
    /// can neither encode nor decode for these classes.
    pub(crate) fn of(dt: &DatatypeMessage) -> Option<Self> {
        let (size, byte_order, signed, offset, precision, lsb_pad, msb_pad) = match *dt {
            DatatypeMessage::Enum { ref base, .. } => return Self::of(base),
            DatatypeMessage::FixedPoint {
                size,
                byte_order,
                signed,
                bit_offset,
                bit_precision,
                lsb_pad,
                msb_pad,
            } => (
                size,
                byte_order,
                signed,
                bit_offset,
                bit_precision,
                lsb_pad,
                msb_pad,
            ),
            DatatypeMessage::BitField {
                size,
                byte_order,
                bit_offset,
                bit_precision,
                lsb_pad,
                msb_pad,
            } => (
                size,
                byte_order,
                false,
                bit_offset,
                bit_precision,
                lsb_pad,
                msb_pad,
            ),
            _ => return None,
        };
        if byte_order == ByteOrder::Vax {
            return None;
        }
        Some(Self {
            size: size as usize,
            byte_order,
            signed,
            offset: usize::from(offset),
            precision: usize::from(precision),
            lsb_pad,
            msb_pad,
        })
    }

    /// The significant bits fill the element, so it is already its value.
    fn is_whole(self) -> bool {
        self.offset == 0 && self.precision == self.size * 8
    }

    fn whole(self) -> Self {
        Self {
            offset: 0,
            precision: self.size * 8,
            ..self
        }
    }

    /// This layout, if [`decode`](Self::decode) and
    /// [`store`](Self::store) can address it.
    fn checked(self) -> FormatResult<Self> {
        let Self {
            size,
            offset,
            precision,
            ..
        } = self;
        if size == 0 || size > 8 {
            return Err(FormatError::InvalidData(format!(
                "datatype conversion: unsupported integer size {size}"
            )));
        }
        if precision == 0 || offset + precision > size * 8 {
            return Err(FormatError::InvalidData(format!(
                "datatype conversion: invalid bit layout (offset {offset}, \
                 precision {precision}, size {size})"
            )));
        }
        Ok(self)
    }

    fn mask(self) -> u64 {
        u64::MAX >> (64 - self.precision)
    }

    /// The least and greatest value the significant bits hold.
    fn bounds(self) -> (i128, i128) {
        let p = self.precision as u32;
        if self.signed {
            (-(1i128 << (p - 1)), (1i128 << (p - 1)) - 1)
        } else {
            (0, (1i128 << p) - 1)
        }
    }

    /// The bits of the element `e`, numbered from the least significant.
    fn load(self, e: &[u8]) -> u64 {
        let load = |raw: u64, &b: &u8| (raw << 8) | u64::from(b);
        match self.byte_order {
            ByteOrder::LittleEndian => e.iter().rev().fold(0, load),
            ByteOrder::BigEndian => e.iter().fold(0, load),
            ByteOrder::Vax => unreachable!("IntLayout::of lays out no VAX integer"),
        }
    }

    /// The element `e` whose bits are `bits`: the inverse of
    /// [`load`](Self::load).
    fn put(self, bits: u64, e: &mut [u8]) {
        let le = bits.to_le_bytes();
        e.copy_from_slice(&le[..self.size]);
        if self.byte_order == ByteOrder::BigEndian {
            e.reverse();
        }
    }

    /// The value of the element `e`: its significant bits, sign-extended
    /// from the precision when signed.
    fn decode(self, e: &[u8]) -> i128 {
        let bits = (self.load(e) >> self.offset) & self.mask();
        let p = self.precision as u32;
        if self.signed && bits >> (p - 1) == 1 {
            i128::from(bits) - (1i128 << p)
        } else {
            i128::from(bits)
        }
    }

    /// Store the low `precision` bits of `v` as the significant bits of the
    /// element `e`, the bits outside them its padding, as `H5T__conv_i_i` and
    /// `H5T__conv_b_b` set them (H5Tconv_integer.c:461-477,
    /// H5Tconv_bitfield.c:199-231 at eeba6ab8).
    fn store(self, v: i128, e: &mut [u8]) {
        let mut bits = ((v as u64) & self.mask()) << self.offset;
        let ones = u64::MAX >> (64 - self.size * 8);
        if self.lsb_pad == BitPad::One {
            bits |= ones & !(u64::MAX << self.offset);
        }
        if self.msb_pad == BitPad::One {
            bits |= ones
                & u64::MAX
                    .checked_shl((self.offset + self.precision) as u32)
                    .unwrap_or(0);
        }
        self.put(bits, e);
    }

    /// One of the native integers libhdf5 has a hard conversion to and from
    /// each native float for (H5T.c:1711-2028 at eeba6ab8), equal to it in
    /// every field, as `H5T_cmp` compares them.
    fn is_native(self) -> bool {
        self.byte_order == ByteOrder::LittleEndian
            && matches!(self.size, 1 | 2 | 4 | 8)
            && self.is_whole()
            && self.lsb_pad == BitPad::Zero
            && self.msb_pad == BitPad::Zero
    }
}

/// How a numeric datatype lays out an element's value.
#[derive(Clone, Copy)]
pub(crate) enum Element {
    /// A fixed-point integer, or an enum over one.
    Int(IntLayout),
    /// A bit field.
    Bits(IntLayout),
    /// The native float of this format, which libhdf5 converts by a C cast.
    Float(IeeeFormat),
}

/// An element's value between its decode and its encode: an integer of up to
/// 64 bits, or a float, held without loss either way.
#[derive(Clone, Copy)]
enum Value {
    Int(i128),
    Float(f64),
}

impl Element {
    /// `dt`'s layout when it is an integer, an enum over one or a bit field,
    /// `None` otherwise.
    fn of(dt: &DatatypeMessage) -> FormatResult<Option<Self>> {
        let Some(layout) = IntLayout::of(dt) else {
            return Ok(None);
        };
        let layout = layout.checked()?;
        Ok(Some(match dt {
            DatatypeMessage::BitField { .. } => Self::Bits(layout),
            _ => Self::Int(layout),
        }))
    }

    /// This element with its value filling it: what the post-filter
    /// conversion leaves.
    fn whole(self) -> Self {
        match self {
            Self::Int(layout) => Self::Int(layout.whole()),
            Self::Bits(layout) => Self::Bits(layout.whole()),
            float => float,
        }
    }

    fn size(self) -> usize {
        match self {
            Self::Int(layout) | Self::Bits(layout) => layout.size,
            Self::Float(format) => match format {
                IeeeFormat::Binary16 => 2,
                IeeeFormat::Binary32 => 4,
                IeeeFormat::Binary64 => 8,
            },
        }
    }

    fn decode(self, e: &[u8]) -> Value {
        match self {
            Self::Int(layout) | Self::Bits(layout) => Value::Int(layout.decode(e)),
            Self::Float(format) => {
                let mut le = [0u8; 8];
                le[..e.len()].copy_from_slice(e);
                Value::Float(match format {
                    IeeeFormat::Binary16 => f16_to_f64(u16::from_le_bytes([le[0], le[1]])),
                    IeeeFormat::Binary32 => {
                        f64::from(f32::from_le_bytes([le[0], le[1], le[2], le[3]]))
                    }
                    IeeeFormat::Binary64 => f64::from_le_bytes(le),
                })
            }
        }
    }

    /// Store `v` in the element `e`. An integer out of range clamps to it
    /// (`H5T__conv_i_i`); a float becomes an integer truncated toward zero,
    /// clamped, NaN as 0 (`H5T_CONV_Fx`); a bit field keeps the low bits
    /// it has room for (`H5T__conv_b_b`); an integer or a float becomes a
    /// narrower float rounded once, to nearest even, and one beyond the
    /// largest finite value an infinity (`H5T_CONV_Ff`, `H5T_CONV_Xf`,
    /// H5Tconv_macros.h:620-656, 924-955 at eeba6ab8).
    fn encode(self, v: Value, e: &mut [u8]) {
        let int = match v {
            Value::Int(i) => i,
            Value::Float(f) => f as i128,
        };
        match self {
            Self::Int(layout) => {
                let (lo, hi) = layout.bounds();
                layout.store(int.clamp(lo, hi), e);
            }
            Self::Bits(layout) => layout.store(int, e),
            Self::Float(format) => {
                let max = match format {
                    IeeeFormat::Binary16 => 65504.0,
                    IeeeFormat::Binary32 => f64::from(f32::MAX),
                    IeeeFormat::Binary64 => f64::MAX,
                };
                let v = match v {
                    Value::Float(f) if f.abs() > max => Value::Float(f64::INFINITY.copysign(f)),
                    Value::Int(i) if (i as f64).abs() > max => {
                        Value::Float(f64::INFINITY.copysign(i as f64))
                    }
                    v => v,
                };
                let bits = match (v, format) {
                    (Value::Float(f), IeeeFormat::Binary64) => f.to_bits(),
                    (Value::Int(i), IeeeFormat::Binary64) => (i as f64).to_bits(),
                    (Value::Float(f), IeeeFormat::Binary32) => u64::from((f as f32).to_bits()),
                    (Value::Int(i), IeeeFormat::Binary32) => u64::from((i as f32).to_bits()),
                    (Value::Float(f), IeeeFormat::Binary16) => u64::from(f64_to_f16(f)),
                    (Value::Int(i), IeeeFormat::Binary16) => u64::from(f64_to_f16(i as f64)),
                };
                let le = bits.to_le_bytes();
                e.copy_from_slice(&le[..e.len()]);
            }
        }
    }
}

/// The binary16 `h` as a binary64, exactly; a NaN keeps its payload and is
/// made quiet, as a hardware conversion makes it.
fn f16_to_f64(h: u16) -> f64 {
    let sign = u64::from(h >> 15) << 63;
    let (exp, mant) = (i32::from((h >> 10) & 0x1f), u64::from(h & 0x3ff));
    let magnitude = match exp {
        0 => mant as f64 * 2f64.powi(-24),
        0x1f if mant == 0 => f64::INFINITY,
        0x1f => return f64::from_bits(sign | 0x7ff8_0000_0000_0000 | (mant << 42)),
        _ => (1024 + mant) as f64 * 2f64.powi(exp - 25),
    };
    f64::from_bits(sign | magnitude.to_bits())
}

/// The binary64 `f` as a binary16 rounded once, to nearest even, as a C
/// cast rounds it; a NaN keeps the top of its payload and is made quiet.
fn f64_to_f16(f: f64) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    if f.is_nan() {
        return sign | 0x7e00 | ((bits >> 42) & 0x3ff) as u16;
    }
    let e = ((bits >> 52) & 0x7ff) as i32 - 1023;
    if f.is_infinite() || e > 15 {
        return sign | 0x7c00;
    }
    if e < -25 {
        return sign;
    }
    // The significand, 53 bits, keeps 11 at binary16's normal exponents and
    // fewer below them, where its least bit is worth 2^-24.
    let significand = (bits & ((1 << 52) - 1)) | (1 << 52);
    let drop = 42 + (-14 - e).max(0) as u32;
    let (kept, rest, half) = (
        significand >> drop,
        significand & ((1 << drop) - 1),
        1 << (drop - 1),
    );
    let kept = kept + u64::from(rest > half || (rest == half && kept & 1 == 1));
    let magnitude = if e < -14 {
        kept
    } else {
        (((e + 14) as u64) << 10) + kept
    };
    sign | magnitude as u16
}

fn non_ieee_float() -> FormatError {
    FormatError::InvalidData(
        "datatype conversion: a float wider than 8 bytes, or a VAX one of other than 4 or 8, \
         cannot be converted"
            .into(),
    )
}

/// The native float of `format`, little-endian on the little-endian hosts
/// this crate builds for.
pub(crate) fn native_float_type(format: IeeeFormat) -> DatatypeMessage {
    match format {
        IeeeFormat::Binary16 => DatatypeMessage::f16_type(),
        IeeeFormat::Binary32 => DatatypeMessage::f32_type(),
        IeeeFormat::Binary64 => DatatypeMessage::f64_type(),
    }
}

/// `dt`'s format when it is one of the native floats libhdf5 has a hard
/// conversion between (H5T.c:1504-1527 at eeba6ab8), equal to it in every
/// field, as `H5T_cmp` compares them.
pub(crate) fn native_float(dt: &DatatypeMessage) -> Option<IeeeFormat> {
    let format = dt.ieee_format()?;
    (native_float_type(format) == *dt).then_some(format)
}

/// The element size of two integers or two floats that `H5T__conv_order`
/// converts by reversing their bytes (H5Tconv.c:300-347 at eeba6ab8): of one
/// size, at bit offset 0 and in opposite byte orders, floats alike in every
/// other field. Integers may differ in sign and precision, which the swap
/// ignores.
pub(crate) fn byte_swapped(from: &DatatypeMessage, to: &DatatypeMessage) -> Option<usize> {
    let opposite = |a, b| {
        matches!(
            (a, b),
            (ByteOrder::LittleEndian, ByteOrder::BigEndian)
                | (ByteOrder::BigEndian, ByteOrder::LittleEndian)
        )
    };
    if let (
        &DatatypeMessage::FixedPoint {
            size,
            byte_order: a,
            bit_offset: 0,
            ..
        },
        &DatatypeMessage::FixedPoint {
            size: to_size,
            byte_order: b,
            bit_offset: 0,
            ..
        },
    ) = (from, to)
    {
        return (size == to_size && opposite(a, b)).then_some(size as usize);
    }
    let layout = |dt: &DatatypeMessage| match *dt {
        DatatypeMessage::FloatingPoint {
            size,
            byte_order,
            bit_offset: 0,
            sign_location,
            exponent_location,
            exponent_size,
            mantissa_location,
            mantissa_size,
            exponent_bias,
            normalization,
            internal_pad,
            ..
        } => Some((
            byte_order,
            (
                size,
                sign_location,
                exponent_location,
                exponent_size,
                mantissa_location,
                mantissa_size,
                exponent_bias,
                normalization,
                internal_pad,
            ),
        )),
        _ => None,
    };
    let ((a, from), (b, to)) = (layout(from)?, layout(to)?);
    (opposite(a, b) && from == to).then_some(from.0 as usize)
}

/// The layout `H5T__conv_f_f` converts the float `dt` by.
fn float_layout(dt: &DatatypeMessage) -> FormatResult<(FloatFields, ByteOrder)> {
    match *dt {
        DatatypeMessage::FloatingPoint {
            size, byte_order, ..
        } if byte_order != ByteOrder::Vax || matches!(size, 4 | 8) => FloatFields::of(dt)
            .map(|fields| (fields, byte_order))
            .ok_or_else(non_ieee_float),
        _ => Err(non_ieee_float()),
    }
}

/// libhdf5's refusal of a normalized `H5T_NORM_MSBSET` value
/// (H5Tconv_float.c:376-378, 1037-1039 at eeba6ab8).
fn msb_set(index: usize) -> FormatError {
    FormatError::UnsupportedFeature(format!(
        "datatype conversion: element {index}: a float whose mantissa sets its leading bit \
         (H5T_NORM_MSBSET) converts only zeros, subnormals, infinities and NaNs, as libhdf5 \
         does: normalization method not implemented yet"
    ))
}

/// libhdf5's refusal of a nonzero integer into an `H5T_NORM_MSBSET` float
/// (H5Tconv_integer.c:709-712 at eeba6ab8).
fn msb_set_from_int(index: usize) -> FormatError {
    FormatError::UnsupportedFeature(format!(
        "datatype conversion: element {index}: an integer converts to a float whose mantissa \
         sets its leading bit (H5T_NORM_MSBSET) only when zero, as libhdf5 does: \
         normalization method not implemented yet"
    ))
}

/// libhdf5's `H5T_convert` of numeric elements from one datatype's stored
/// image to another's, one element at a time.
///
/// It runs at two points. A read turns the stored image of a dataset's
/// datatype into the values of it ([`unpack`](Self::unpack), the
/// post-filter conversion), and a virtual dataset turns each source's
/// stored image into one of its own datatype ([`between`](Self::between))
/// before the read unpacks it.
#[derive(Clone)]
pub(crate) enum Conversion {
    /// Through each element's value.
    Value { from: Element, to: Element },
    /// A float to a float, bit by bit as `H5T__conv_f_f` converts it.
    Float {
        from: (FloatFields, ByteOrder),
        to: (FloatFields, ByteOrder),
    },
    /// A float to an integer, bit by bit as `H5T__conv_f_i` converts it.
    FloatInt {
        from: (FloatFields, ByteOrder),
        to: IntLayout,
    },
    /// An integer to a float, bit by bit as `H5T__conv_i_f` converts it.
    IntFloat {
        from: IntLayout,
        to: (FloatFields, ByteOrder),
    },
    /// An element of this many bytes to the same in the other byte order,
    /// as `H5T__conv_order` swaps it.
    Swap(usize),
    /// An enum to an enum, as `H5T__conv_enum` converts it: each source
    /// member's value beside the destination value it becomes, ordered by
    /// source value. A value no source member holds becomes all ones.
    Enum {
        from: usize,
        to: usize,
        values: Vec<(Vec<u8>, Vec<u8>)>,
    },
    /// A compound to a compound, as `H5T__conv_struct_opt` converts it: each
    /// source member with a destination member of its name converted into
    /// that member's place, every other destination byte left as it was
    /// (the background). When the members one holds are the other's first
    /// ones, unconverted at the same offsets, it copies the leading `copy`
    /// bytes instead, the padding among them included.
    Struct {
        from: usize,
        to: usize,
        members: Vec<StructMember>,
        copy: Option<usize>,
    },
    /// An array to an array of the same dimensions, as `H5T__conv_array`
    /// converts it: each of its `count` elements of `from` bytes to one of
    /// `to` bytes.
    Array {
        count: usize,
        from: usize,
        to: usize,
        base: Box<Conversion>,
    },
    /// A fixed string of `from.0` bytes padded as `from.1` to one of `to.0`
    /// bytes padded as `to.1`, as `H5T__conv_s_s` converts it: the source's
    /// characters cut to the destination's size, then padded, and the last
    /// byte of a null-terminated destination nulled (H5Tconv_string.c:165-245
    /// at eeba6ab8).
    Text { from: (usize, u8), to: (usize, u8) },
}

/// A source member of a [`Struct`](Conversion::Struct) conversion and the
/// destination member of its name.
#[derive(Clone)]
pub(crate) struct StructMember {
    from: std::ops::Range<usize>,
    to: std::ops::Range<usize>,
    conversion: Option<Conversion>,
}

/// Whether `H5T_path_find` takes its no-op path from `from` to `to`, which
/// it does when `H5T_cmp(from, to, true)` is 0 (H5T.c:5794-5797 at
/// eeba6ab8): an enum matches one with the same base that holds each of its
/// members, by name and value, in any order (H5T.c:5269-5370); a compound
/// one of its size whose members match its own by name, offset and type, in
/// any order (H5T.c:5177-5262); an array one of its dimensions over a base
/// that matches its own (H5T.c:5429-5446); any other datatype matches only
/// itself.
fn same(from: &DatatypeMessage, to: &DatatypeMessage) -> bool {
    match (from, to) {
        (
            DatatypeMessage::Array {
                dims: from_dims,
                base: from_base,
            },
            DatatypeMessage::Array {
                dims: to_dims,
                base: to_base,
            },
        ) => from_dims == to_dims && same(from_base, to_base),
        (
            DatatypeMessage::Compound {
                size: from_size,
                members: from_members,
            },
            DatatypeMessage::Compound {
                size: to_size,
                members: to_members,
            },
        ) => {
            from_size == to_size
                && from_members.len() == to_members.len()
                && from_members.iter().all(|m| {
                    to_members.iter().any(|n| {
                        n.name == m.name && n.offset == m.offset && same(&m.datatype, &n.datatype)
                    })
                })
        }
        (
            DatatypeMessage::Enum {
                base: from_base,
                members: from_members,
            },
            DatatypeMessage::Enum {
                base: to_base,
                members: to_members,
            },
        ) => {
            same(from_base, to_base)
                && from_members.len() <= to_members.len()
                && from_members.iter().all(|m| {
                    to_members
                        .iter()
                        .any(|n| n.name == m.name && n.value == m.value)
                })
        }
        _ => from == to,
    }
}

impl Conversion {
    /// From the stored image of `dt` to its values, or `None` when the
    /// stored image already is the values: an integer's significant bits
    /// move to bit 0 and fill the element ([`IntLayout`]). A float's image
    /// is its value; one in a layout no Rust float has is converted by the
    /// typed read that asks for a value.
    pub(crate) fn unpack(dt: &DatatypeMessage) -> FormatResult<Option<Self>> {
        match dt {
            DatatypeMessage::FloatingPoint { .. } => Ok(None),
            _ if IntLayout::of(dt).is_some_and(|layout| !layout.is_whole()) => Ok(Element::of(dt)?
                .map(|from| Self::Value {
                    from,
                    to: from.whole(),
                })),
            _ => Ok(None),
        }
    }

    /// From the stored image of `from` to that of `to`, or `None` when
    /// libhdf5 takes its no-op path between them ([`same`]). Only the class
    /// pairs libhdf5 registers a conversion for (H5T.c:1459-1482) convert:
    /// an integer, an enum or a float to an integer or a float, a bit field
    /// to a bit field, an enum to an enum, a compound to a compound, an array
    /// to an array of its dimensions, a string to a string of its character
    /// set, ASCII or UTF-8, and padding (H5Tconv_string.c:56-80). An enum
    /// takes its base's path to
    /// a number (`H5T__conv_enum_numeric`). Two integers in opposite byte
    /// orders swap ([`byte_swapped`]), as `H5T__conv_order`, registered
    /// after `H5T__conv_i_i` and so tried first (H5T.c:1459, 1470-1471),
    /// does.
    pub(crate) fn between(
        from: &DatatypeMessage,
        to: &DatatypeMessage,
    ) -> FormatResult<Option<Self>> {
        use DatatypeMessage::{BitField, Enum, FixedPoint, FloatingPoint};
        if same(from, to) {
            return Ok(None);
        }
        match (from, to) {
            (Enum { base, .. }, FixedPoint { .. } | FloatingPoint { .. }) => {
                return Self::between(base, to);
            }
            (
                Enum {
                    base: from_base,
                    members: from_members,
                },
                Enum {
                    base: to_base,
                    members: to_members,
                },
            ) => {
                return Self::enums(
                    (from_base.element_size() as usize, from_members),
                    (to_base.element_size() as usize, to_members),
                )
                .map(Some);
            }
            (
                DatatypeMessage::Compound {
                    size: from_size,
                    members: from_members,
                },
                DatatypeMessage::Compound {
                    size: to_size,
                    members: to_members,
                },
            ) => {
                return Self::structs(
                    (*from_size as usize, from_members),
                    (*to_size as usize, to_members),
                )
                .map(Some);
            }
            (
                DatatypeMessage::Array {
                    dims: from_dims,
                    base: from_base,
                },
                DatatypeMessage::Array {
                    dims: to_dims,
                    base: to_base,
                },
            ) => return Self::arrays((from_dims, from_base), (to_dims, to_base)),
            (
                DatatypeMessage::FixedString {
                    size: from_size,
                    padding: from_pad,
                    charset: from_set,
                },
                DatatypeMessage::FixedString {
                    size: to_size,
                    padding: to_pad,
                    charset: to_set,
                },
            ) if from_set == to_set && *from_set < 2 && *from_pad < 3 && *to_pad < 3 => {
                return Ok(Some(Self::Text {
                    from: (*from_size as usize, *from_pad),
                    to: (*to_size as usize, *to_pad),
                }));
            }
            (FloatingPoint { .. }, FloatingPoint { .. }) => {
                return Self::floats(from, to).map(Some);
            }
            (FixedPoint { .. }, FloatingPoint { .. })
            | (FloatingPoint { .. }, FixedPoint { .. }) => {
                return Self::int_float(from, to).map(Some);
            }
            (FixedPoint { .. }, FixedPoint { .. }) => {
                if let Some(size) = byte_swapped(from, to) {
                    return Ok(Some(Self::Swap(size)));
                }
            }
            _ => {}
        }
        let paired = matches!(
            (from, to),
            (FixedPoint { .. }, FixedPoint { .. }) | (BitField { .. }, BitField { .. })
        );
        let element = |dt: &DatatypeMessage| {
            Element::of(dt)?.filter(|_| paired).ok_or_else(|| {
                FormatError::UnsupportedFeature(format!(
                    "datatype conversion: no conversion from '{from}' to '{to}'"
                ))
            })
        };
        Ok(Some(Self::Value {
            from: element(from)?,
            to: element(to)?,
        }))
    }

    /// `H5T__conv_enum` between enums of these sizes and members. It pairs
    /// the source members with the destination's by their places in name
    /// order, not by name: its map from source to destination is built
    /// against the source's own names (H5Tconv_enum.c:114-144 at eeba6ab8,
    /// alike in 1.14.6 and 2.0), so the `i`th source name in name order
    /// becomes the `i`th destination name. A source with more members than
    /// the destination is refused, where libhdf5 reads past the
    /// destination's values.
    fn enums(
        (from_size, from): (usize, &[EnumMember]),
        (to_size, to): (usize, &[EnumMember]),
    ) -> FormatResult<Self> {
        fn by_name(members: &[EnumMember], size: usize) -> FormatResult<Vec<&EnumMember>> {
            if let Some(m) = members.iter().find(|m| m.value.len() != size) {
                return Err(FormatError::InvalidData(format!(
                    "enum member '{}' holds {} bytes in a {size}-byte enum",
                    m.name,
                    m.value.len()
                )));
            }
            let mut members: Vec<&EnumMember> = members.iter().collect();
            members.sort_by(|a, b| a.name.cmp(&b.name));
            Ok(members)
        }
        let (sources, targets) = (by_name(from, from_size)?, by_name(to, to_size)?);
        if sources.len() > targets.len() {
            return Err(FormatError::UnsupportedFeature(format!(
                "datatype conversion: an enum of {} members to one of {}, which libhdf5 \
                 converts past the destination's members",
                sources.len(),
                targets.len()
            )));
        }
        let mut values: Vec<(Vec<u8>, Vec<u8>)> = sources
            .iter()
            .zip(&targets)
            .map(|(s, t)| (s.value.clone(), t.value.clone()))
            .collect();
        values.sort();
        Ok(Self::Enum {
            from: from_size,
            to: to_size,
            values,
        })
    }

    /// `H5T__conv_struct_opt` between compounds of these sizes and members
    /// (H5Tconv_compound.c:140-362, 686-938 at eeba6ab8). Members pair by
    /// name, each converted on its own path, and libhdf5 refuses the pair
    /// when any of them has none. With members in offset order, a source
    /// whose members are the destination's first ones, or a destination
    /// whose members are the source's first ones, each at the same offset
    /// and with no conversion, copies the bytes up to the end of the shorter
    /// list's last member. A compound of no members is refused, where
    /// libhdf5 reads before its members.
    fn structs(
        (from_size, from): (usize, &[CompoundMember]),
        (to_size, to): (usize, &[CompoundMember]),
    ) -> FormatResult<Self> {
        fn by_offset(
            members: &[CompoundMember],
            size: usize,
        ) -> FormatResult<Vec<(&CompoundMember, std::ops::Range<usize>)>> {
            if members.is_empty() {
                return Err(FormatError::UnsupportedFeature(
                    "datatype conversion: a compound of no members, which libhdf5 converts \
                     from before its members"
                        .into(),
                ));
            }
            let mut members = members
                .iter()
                .map(|m| {
                    let at = m.offset as usize;
                    let range = at..at + m.datatype.element_size() as usize;
                    if range.end > size {
                        return Err(FormatError::InvalidData(format!(
                            "compound member '{}' ends at byte {} of a {size}-byte compound",
                            m.name, range.end
                        )));
                    }
                    Ok((m, range))
                })
                .collect::<FormatResult<Vec<_>>>()?;
            members.sort_by_key(|(_, range)| range.start);
            Ok(members)
        }
        let (sources, targets) = (by_offset(from, from_size)?, by_offset(to, to_size)?);
        let mut members = Vec::new();
        // Per source member: its destination's place and whether the pair
        // needs no conversion.
        let mut paired = Vec::with_capacity(sources.len());
        for (s, from) in &sources {
            let Some(j) = targets.iter().position(|(t, _)| t.name == s.name) else {
                paired.push(None);
                continue;
            };
            let (t, to) = &targets[j];
            let conversion = Self::between(&s.datatype, &t.datatype)?;
            paired.push(Some((j, conversion.is_none())));
            members.push(StructMember {
                from: from.clone(),
                to: to.clone(),
                conversion,
            });
        }
        let prefix = |n: usize| {
            (0..n).all(|i| paired[i] == Some((i, true)) && sources[i].1.start == targets[i].1.start)
        };
        let copy = match sources.len().cmp(&targets.len()) {
            std::cmp::Ordering::Less if prefix(sources.len()) => {
                Some(sources[sources.len() - 1].1.end)
            }
            std::cmp::Ordering::Greater if prefix(targets.len()) => {
                Some(targets[targets.len() - 1].1.end)
            }
            _ => None,
        };
        Ok(Self::Struct {
            from: from_size,
            to: to_size,
            members,
            copy,
        })
    }

    /// `H5T__conv_array` between arrays of these dimensions and bases, which
    /// it refuses unless the dimensions are the same, and converts element by
    /// element on its bases' path (H5Tconv_array.c:82-108 at eeba6ab8).
    fn arrays(
        (from_dims, from_base): (&[u32], &DatatypeMessage),
        (to_dims, to_base): (&[u32], &DatatypeMessage),
    ) -> FormatResult<Option<Self>> {
        if from_dims != to_dims {
            return Err(FormatError::UnsupportedFeature(format!(
                "datatype conversion: an array of dimensions {from_dims:?} to one of \
                 {to_dims:?}, which libhdf5 converts only between the same dimensions"
            )));
        }
        let Some(base) = Self::between(from_base, to_base)? else {
            return Ok(None);
        };
        Ok(Some(Self::Array {
            count: from_dims.iter().map(|&d| d as usize).product(),
            from: from_base.element_size() as usize,
            to: to_base.element_size() as usize,
            base: Box::new(base),
        }))
    }

    /// Whether every conversion into `to` writes all of its bytes: one into
    /// a compound, or an array of one, can leave some unwritten
    /// ([`writes_whole`](Self::writes_whole)).
    pub(crate) fn writes_whole_into(to: &DatatypeMessage) -> bool {
        match to {
            DatatypeMessage::Compound { .. } => false,
            DatatypeMessage::Array { base, .. } => Self::writes_whole_into(base),
            _ => true,
        }
    }

    /// Whether converting an element writes every byte of the destination's,
    /// so that the background it held is lost: false only for a compound
    /// whose members leave some destination byte unwritten, and an array of
    /// one.
    pub(crate) fn writes_whole(&self) -> bool {
        let (to, members, copy) = match self {
            Self::Struct {
                to, members, copy, ..
            } => (to, members, copy),
            Self::Array { base, .. } => return base.writes_whole(),
            _ => return true,
        };
        if let Some(copy) = copy {
            return copy == to;
        }
        let mut spans: Vec<&std::ops::Range<usize>> = members
            .iter()
            .filter(|m| m.conversion.as_ref().is_none_or(Self::writes_whole))
            .map(|m| &m.to)
            .collect();
        spans.sort_by_key(|span| span.start);
        let mut end = 0;
        for span in spans {
            if span.start > end {
                return false;
            }
            end = end.max(span.end);
        }
        end >= *to
    }

    /// The path `H5T_path_find` takes between two floats: the hard function
    /// between two native ones (H5T.c:1504-1527 at eeba6ab8), the byte swap
    /// of `H5T__conv_order` between two that differ in byte order alone
    /// (H5Tconv.c:300-347), registered after `H5T__conv_f_f` and so tried
    /// before it (H5T.c:1463-1473), which takes any other pair.
    fn floats(from: &DatatypeMessage, to: &DatatypeMessage) -> FormatResult<Self> {
        if let (Some(from), Some(to)) = (native_float(from), native_float(to)) {
            return Ok(Self::Value {
                from: Element::Float(from),
                to: Element::Float(to),
            });
        }
        if let Some(size) = byte_swapped(from, to) {
            return Ok(Self::Swap(size));
        }
        Ok(Self::Float {
            from: float_layout(from)?,
            to: float_layout(to)?,
        })
    }

    /// The path `H5T_path_find` takes between an integer and a float: the
    /// hard function between a native one and a native float, binary16
    /// included where libhdf5 is built with `_Float16` (H5T.c:1718-2028),
    /// and `H5T__conv_i_f` or `H5T__conv_f_i` between any other pair
    /// (H5T.c:1460-1464 at eeba6ab8).
    fn int_float(from: &DatatypeMessage, to: &DatatypeMessage) -> FormatResult<Self> {
        let int = |dt: &DatatypeMessage| {
            IntLayout::of(dt)
                .ok_or_else(|| {
                    FormatError::UnsupportedFeature(format!(
                        "datatype conversion: no conversion from '{from}' to '{to}'"
                    ))
                })?
                .checked()
        };
        let native = |int: IntLayout, float: &DatatypeMessage| {
            native_float(float)
                .filter(|_| int.is_native())
                .map(Element::Float)
        };
        Ok(match to {
            DatatypeMessage::FloatingPoint { .. } => {
                let from = int(from)?;
                match native(from, to) {
                    Some(to) => Self::Value {
                        from: Element::Int(from),
                        to,
                    },
                    None => Self::IntFloat {
                        from,
                        to: float_layout(to)?,
                    },
                }
            }
            _ => {
                let to = int(to)?;
                match native(to, from) {
                    Some(from) => Self::Value {
                        from,
                        to: Element::Int(to),
                    },
                    None => Self::FloatInt {
                        from: float_layout(from)?,
                        to,
                    },
                }
            }
        })
    }

    fn sizes(&self) -> (usize, usize) {
        match *self {
            Self::Value { from, to } => (from.size(), to.size()),
            Self::Float { from, to } => (from.0.size as usize, to.0.size as usize),
            Self::FloatInt { from, to } => (from.0.size as usize, to.size),
            Self::IntFloat { from, to } => (from.size, to.0.size as usize),
            Self::Swap(size) => (size, size),
            Self::Enum { from, to, .. } | Self::Struct { from, to, .. } => (from, to),
            Self::Array {
                count, from, to, ..
            } => (count * from, count * to),
            Self::Text { from, to } => (from.0, to.0),
        }
    }

    /// The bits of the float element `e` converted, for a [`Float`](Self::Float)
    /// conversion.
    fn float_bits(
        index: usize,
        e: &[u8],
        (from, from_order): (FloatFields, ByteOrder),
        to: &FloatFields,
    ) -> FormatResult<u64> {
        float_conv::convert(float_conv::load(e, from_order), &from, to)
            .ok_or_else(|| msb_set(index))
    }

    /// Convert the element `s` into `d`.
    fn element(&self, index: usize, s: &[u8], d: &mut [u8]) -> FormatResult<()> {
        match *self {
            Self::Value { from, to } => to.encode(from.decode(s), d),
            Self::Float { from, to } => {
                float_conv::store(Self::float_bits(index, s, from, &to.0)?, to.1, d)
            }
            Self::FloatInt { from, to } => {
                let bits = float_conv::to_int(float_conv::load(s, from.1), &from.0, &to)
                    .ok_or_else(|| msb_set(index))?;
                to.put(bits, d);
            }
            Self::IntFloat { from, to } => {
                let bits = float_conv::from_int(from.load(s), &from, &to.0)
                    .ok_or_else(|| msb_set_from_int(index))?;
                float_conv::store(bits, to.1, d);
            }
            Self::Swap(_) => {
                d.copy_from_slice(s);
                d.reverse();
            }
            Self::Enum { ref values, .. } => {
                match values.binary_search_by(|(value, _)| value.as_slice().cmp(s)) {
                    Ok(i) => d.copy_from_slice(&values[i].1),
                    Err(_) => d.fill(0xff),
                }
            }
            Self::Struct {
                copy: Some(copy), ..
            } => d[..copy].copy_from_slice(&s[..copy]),
            Self::Struct { ref members, .. } => {
                for m in members {
                    let (s, d) = (&s[m.from.clone()], &mut d[m.to.clone()]);
                    match &m.conversion {
                        Some(conversion) => conversion.element(index, s, d)?,
                        None => d.copy_from_slice(s),
                    }
                }
            }
            Self::Array {
                from, to, ref base, ..
            } => {
                for (s, d) in s.chunks_exact(from).zip(d.chunks_exact_mut(to)) {
                    base.element(index, s, d)?;
                }
            }
            Self::Text {
                from: (_, from_pad),
                to: (_, to_pad),
            } => {
                let text = fixed_string_content(s, from_pad).ok_or_else(|| {
                    FormatError::UnsupportedFeature(format!(
                        "datatype conversion: a string of padding {from_pad}"
                    ))
                })?;
                let n = text.len().min(d.len());
                d[..n].copy_from_slice(&text[..n]);
                d[n..].fill(if to_pad == 2 { b' ' } else { 0 });
                if let (0, Some(last)) = (to_pad, d.last_mut()) {
                    *last = 0;
                }
            }
        }
        Ok(())
    }

    /// Convert the elements of `src` into `dst`, which holds as many: the
    /// destination's elements as they are, its background, which a compound
    /// keeps where it writes no member ([`writes_whole`](Self::writes_whole)).
    pub(crate) fn apply(&self, src: &[u8], dst: &mut [u8]) -> FormatResult<()> {
        let (n, m) = self.sizes();
        if !src.len().is_multiple_of(n) || dst.len() != src.len() / n * m {
            return Err(FormatError::InvalidData(format!(
                "datatype conversion: {} bytes of {n}-byte elements do not fill {} bytes \
                 of {m}-byte ones",
                src.len(),
                dst.len()
            )));
        }
        let pairs = src.chunks_exact(n).zip(dst.chunks_exact_mut(m));
        for (index, (s, d)) in pairs.enumerate() {
            self.element(index, s, d)?;
        }
        Ok(())
    }

    /// [`apply`](Self::apply) with `buffer` as both, for a conversion
    /// between elements of one size.
    fn apply_in_place(&self, buffer: &mut [u8]) -> FormatResult<()> {
        let (n, m) = self.sizes();
        if m != n || !buffer.len().is_multiple_of(n) {
            return Err(FormatError::InvalidData(format!(
                "datatype conversion: buffer length {} not a multiple of \
                 element size {n}",
                buffer.len()
            )));
        }
        let mut s = vec![0; n];
        for (index, e) in buffer.chunks_exact_mut(n).enumerate() {
            s.copy_from_slice(e);
            self.element(index, &s, e)?;
        }
        Ok(())
    }
}

/// True if the filter-pipeline / on-disk output for `dt` needs a post-filter
/// datatype conversion before the element values are usable: an integer
/// whose significant bits do not fill its element.
pub fn datatype_needs_bit_conversion(dt: &DatatypeMessage) -> bool {
    !matches!(Conversion::unpack(dt), Ok(None))
}

/// Apply the post-filter datatype conversion in place to a fully-decoded
/// output buffer: libhdf5's `H5T_convert` step that runs after the filter
/// pipeline. Each integer element whose significant bits do not fill it is
/// rewritten, in its own byte order, as their value (shifted down by the bit
/// offset, masked to the precision, sign-extended when signed). It is a
/// strict no-op for full-width integers, floats and any other class.
pub fn apply_datatype_conversion(buffer: &mut [u8], dt: &DatatypeMessage) -> FormatResult<()> {
    match Conversion::unpack(dt)? {
        Some(conversion) => conversion.apply_in_place(buffer),
        None => Ok(()),
    }
}

// ===========================================================================
//  Tests
// ===========================================================================
#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::messages::datatype::FloatNormalization;

    /// Build an nbit cd_values list for an unsigned little-endian atomic int.
    fn nbit_atomic_cd(d_nelmts: u32, size: u32, precision: u32, offset: u32) -> Vec<u32> {
        // [0]=nparms [1]=need_not_compress [2]=d_nelmts [3]=class [4]=size
        // [5]=order [6]=precision [7]=offset
        let need_not_compress = if offset == 0 && precision == size * 8 {
            1
        } else {
            0
        };
        vec![
            8,
            need_not_compress,
            d_nelmts,
            NBIT_ATOMIC,
            size,
            NBIT_ORDER_LE,
            precision,
            offset,
        ]
    }

    #[test]
    fn nbit_roundtrip_u16_precision12() {
        // 16-bit storage, 12-bit precision, offset 0.
        let values: Vec<u16> = (0..40u16).map(|i| (i * 71) & 0x0FFF).collect();
        let mut raw = Vec::new();
        for &v in &values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let cd = nbit_atomic_cd(values.len() as u32, 2, 12, 0);
        let packed = apply_nbit(&raw, &cd, true).unwrap();
        assert!(packed.len() <= raw.len());
        let unpacked = apply_nbit(&packed, &cd, false).unwrap();
        assert_eq!(unpacked, raw);
    }

    #[test]
    fn nbit_roundtrip_u32_precision20_offset4() {
        let values: Vec<u32> = (0..32u32).map(|i| ((i * 9999) & 0xFFFFF) << 4).collect();
        let mut raw = Vec::new();
        for &v in &values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let cd = nbit_atomic_cd(values.len() as u32, 4, 20, 4);
        let packed = apply_nbit(&raw, &cd, true).unwrap();
        let unpacked = apply_nbit(&packed, &cd, false).unwrap();
        assert_eq!(unpacked, raw);
    }

    #[test]
    fn nbit_passthrough_full_precision() {
        let raw: Vec<u8> = (0..64).collect();
        let cd = nbit_atomic_cd(16, 4, 32, 0); // full precision -> need_not_compress
        let packed = apply_nbit(&raw, &cd, true).unwrap();
        assert_eq!(packed, raw);
        let unpacked = apply_nbit(&packed, &cd, false).unwrap();
        assert_eq!(unpacked, raw);
    }

    #[test]
    fn nbit_roundtrip_big_endian() {
        let values: Vec<u16> = (0..24u16).map(|i| (i * 53) & 0x03FF).collect();
        let mut raw = Vec::new();
        for &v in &values {
            raw.extend_from_slice(&v.to_be_bytes());
        }
        let mut cd = nbit_atomic_cd(values.len() as u32, 2, 10, 0);
        cd[5] = NBIT_ORDER_BE;
        let packed = apply_nbit(&raw, &cd, true).unwrap();
        let unpacked = apply_nbit(&packed, &cd, false).unwrap();
        assert_eq!(unpacked, raw);
    }

    // ---------------------------------------------------------------
    //  Crafted parameter trees (HDFGroup/hdf5#6497)
    // ---------------------------------------------------------------
    //
    // Each case is one boundary a file-stored list can cross: the header
    // itself, the list the walk reads, the divisor it computes, the buffer
    // it writes, the buffer it packs into, and the allocation it asks for.
    // Every one is an error, never a panic or an abort.

    fn refusal(data: &[u8], cd: &[u32], compress: bool) -> String {
        match apply_nbit(data, cd, compress) {
            Ok(out) => panic!("accepted {cd:?}: {} bytes out", out.len()),
            Err(e) => e.to_string(),
        }
    }

    /// `H5Z__set_local_nbit`'s list for a top-level enum, bit field or other
    /// class it does not pack: count, pass-through flag, element count.
    #[test]
    fn a_pass_through_list_without_a_datatype_is_the_data() {
        let data = [1u8, 2, 3, 4, 5, 6, 7, 8];
        for compress in [false, true] {
            assert_eq!(apply_nbit(&data, &[3, 1, 4], compress).unwrap(), data);
        }
        assert_eq!(nbit_decoded_len(&[3, 1, 4]), None);
        let err = refusal(&data, &[1], false);
        assert!(err.contains("cd_values too short"), "{err}");
    }

    #[test]
    fn a_list_without_the_datatype_size_is_refused() {
        // Four values: the header is read through index 4.
        let err = refusal(&[0; 8], &[4, 0, 1, NBIT_ATOMIC], false);
        assert!(err.contains("cd_values too short"), "{err}");
    }

    #[test]
    fn a_count_that_disagrees_with_the_list_is_refused() {
        let mut cd = nbit_atomic_cd(1, 2, 12, 0);
        cd[0] = 9;
        let err = refusal(&[0; 2], &cd, false);
        assert!(err.contains("names 9 parameters but 8"), "{err}");
    }

    #[test]
    fn an_array_whose_base_lies_past_the_list_is_refused() {
        // Array of arrays, with the list ending at the inner class code.
        let cd = [6, 0, 1, NBIT_ARRAY, 8, NBIT_ARRAY];
        for compress in [false, true] {
            let err = refusal(&[0; 8], &cd, compress);
            assert!(err.contains("parameter list truncated"), "{err}");
        }
    }

    #[test]
    fn an_array_over_a_zero_sized_base_is_refused() {
        // Array of a compound whose stored size is 0: the C divides by it.
        let cd = [8, 0, 1, NBIT_ARRAY, 8, NBIT_COMPOUND, 0, 0];
        for compress in [false, true] {
            let err = refusal(&[0; 8], &cd, compress);
            assert!(err.contains("zero-sized array base type"), "{err}");
        }
    }

    #[test]
    fn a_member_past_the_element_is_refused() {
        // One 4-byte compound element whose only member sits at offset 8.
        let cd = [12, 0, 1, NBIT_COMPOUND, 4, 1, 8, NBIT_ATOMIC, 4, 0, 32, 0];
        for compress in [false, true] {
            let err = refusal(&[0; 4], &cd, compress);
            assert!(err.contains("element extends past buffer"), "{err}");
        }
    }

    #[test]
    fn a_tree_that_packs_more_bits_than_the_element_holds_is_refused() {
        // Two full-width members at offset 0 of a 4-byte element: 8 bytes of
        // stream into a sink sized for 5.
        let cd = [
            18,
            0,
            1,
            NBIT_COMPOUND,
            4,
            2,
            0,
            NBIT_ATOMIC,
            4,
            0,
            32,
            0,
            0,
            NBIT_ATOMIC,
            4,
            0,
            32,
            0,
        ];
        let err = refusal(&[0xAB; 4], &cd, true);
        assert!(err.contains("packed stream longer"), "{err}");
    }

    fn so_uint_cd(d_nelmts: u32, size: u32) -> Vec<u32> {
        let mut cd = vec![0; SO_TOTAL_NPARMS];
        cd[SO_PARM_SCALETYPE] = crate::format::messages::filter::ScaleType::Int as u32;
        cd[SO_PARM_NELMTS] = d_nelmts;
        cd[SO_PARM_CLASS] = SO_CLS_INTEGER;
        cd[SO_PARM_SIZE] = size;
        cd[SO_PARM_SIGN] = SO_SGN_NONE;
        cd[SO_PARM_ORDER] = SO_ORDER_LE;
        cd
    }

    /// `u32::MAX` one-byte elements at full precision: the stream ends 4 GiB
    /// short on every width, though on 32-bit header plus elements is past
    /// `usize`.
    #[test]
    fn a_full_precision_stream_short_of_its_elements_is_refused() {
        let mut data = vec![0u8; SO_BUF_OFFSET + 4];
        data[0] = 8;
        match reverse_scaleoffset(&data, &so_uint_cd(u32::MAX, 1)) {
            Err(FormatError::InvalidData(why)) => assert_eq!(why, SO_SHORT),
            other => panic!("{other:?}"),
        }
    }

    /// Eight-byte elements at 63 bits whose packed bits pass 2^32: the stored
    /// size is `H5Z__filter_scaleoffset`'s (H5Zscaleoffset.c:1326 at
    /// eeba6ab8) on every width, and the stream reads back.
    #[test]
    fn a_stream_packing_past_2_pow_32_bits_is_sized_as_libhdf5_sizes_it() {
        const N: u32 = 8_521_761;
        let cd = so_uint_cd(N, 8);
        let mut data = vec![0u8; N as usize * 8];
        data[8..16].copy_from_slice(&(1u64 << 62).to_le_bytes());
        let out = forward_scaleoffset(&data, &cd).unwrap();
        assert_eq!(out[..4], 63u32.to_le_bytes());
        let packed = u64::from(N) * 8 * 63 / 64;
        assert_eq!(out.len() as u64, SO_BUF_OFFSET as u64 + packed + 1);
        assert!(reverse_scaleoffset(&out, &cd).unwrap() == data);
    }

    #[test]
    fn an_element_count_no_machine_can_hold_is_refused() {
        let cd = [8, 0, u32::MAX, NBIT_ATOMIC, u32::MAX, NBIT_ORDER_LE, 1, 0];
        let err = refusal(&[0; 8], &cd, false);
        assert!(err.contains("cannot allocate"), "{err}");
        assert_eq!(
            nbit_decoded_len(&cd),
            Some(u64::from(u32::MAX) * u64::from(u32::MAX))
        );
    }

    // ---------------------------------------------------------------
    //  Post-filter datatype conversion
    // ---------------------------------------------------------------

    fn fixed(size: u32, signed: bool, offset: u16, precision: u16) -> DatatypeMessage {
        DatatypeMessage::FixedPoint {
            size,
            byte_order: ByteOrder::LittleEndian,
            signed,
            bit_offset: offset,
            bit_precision: precision,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
        }
    }

    #[test]
    fn conversion_noop_for_full_width_types() {
        // 32-bit unsigned, offset 0, precision 32 -> plain integer, no-op.
        let dt = fixed(4, false, 0, 32);
        assert!(!datatype_needs_bit_conversion(&dt));
        let mut buf = vec![0x78, 0x56, 0x34, 0x12, 0xFF, 0xFF, 0xFF, 0xFF];
        let before = buf.clone();
        apply_datatype_conversion(&mut buf, &dt).unwrap();
        assert_eq!(buf, before);
    }

    #[test]
    fn conversion_noop_for_non_numeric_types() {
        let dt = DatatypeMessage::fixed_string(8);
        assert!(!datatype_needs_bit_conversion(&dt));
        let mut buf = b"hello!!\0".to_vec();
        let before = buf.clone();
        apply_datatype_conversion(&mut buf, &dt).unwrap();
        assert_eq!(buf, before);
    }

    #[test]
    fn conversion_unsigned_offset_shifts_right() {
        // u16, bit_offset 3, precision 10. The value lives in bits [3,13).
        // Raw element layout (LE u16): value 0x2A5 placed at offset 3 ->
        // 0x2A5 << 3 = 0x1528.
        let dt = fixed(2, false, 3, 10);
        assert!(datatype_needs_bit_conversion(&dt));
        let mut buf = (0x1528u16).to_le_bytes().to_vec();
        apply_datatype_conversion(&mut buf, &dt).unwrap();
        assert_eq!(u16::from_le_bytes([buf[0], buf[1]]), 0x2A5);
    }

    #[test]
    fn conversion_signed_negative_sign_extends() {
        // i16, bit_offset 4, precision 8. Store -3 (8-bit two's complement
        // = 0xFD) at offset 4: 0xFD << 4 = 0xFD0.
        let dt = fixed(2, true, 4, 8);
        let mut buf = (0x0FD0u16).to_le_bytes().to_vec();
        apply_datatype_conversion(&mut buf, &dt).unwrap();
        assert_eq!(i16::from_le_bytes([buf[0], buf[1]]), -3);
    }

    #[test]
    fn conversion_signed_positive_stays_positive() {
        // i16, bit_offset 4, precision 8. Store +5 at offset 4 -> 0x050.
        let dt = fixed(2, true, 4, 8);
        let mut buf = (0x0050u16).to_le_bytes().to_vec();
        apply_datatype_conversion(&mut buf, &dt).unwrap();
        assert_eq!(i16::from_le_bytes([buf[0], buf[1]]), 5);
    }

    #[test]
    fn conversion_reduced_precision_offset_zero() {
        // i32, bit_offset 0, precision 20 -> still non-trivial (precision <
        // size*8). Store -1 in 20 bits = 0xFFFFF.
        let dt = fixed(4, true, 0, 20);
        assert!(datatype_needs_bit_conversion(&dt));
        let mut buf = (0x000FFFFFu32).to_le_bytes().to_vec();
        apply_datatype_conversion(&mut buf, &dt).unwrap();
        assert_eq!(i32::from_le_bytes(buf.clone().try_into().unwrap()), -1);
    }

    #[test]
    fn conversion_big_endian_signed() {
        // i16, BE, bit_offset 4, precision 8, value -3.
        let dt = DatatypeMessage::FixedPoint {
            size: 2,
            byte_order: ByteOrder::BigEndian,
            signed: true,
            bit_offset: 4,
            bit_precision: 8,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
        };
        let mut buf = (0x0FD0u16).to_be_bytes().to_vec();
        apply_datatype_conversion(&mut buf, &dt).unwrap();
        assert_eq!(i16::from_be_bytes([buf[0], buf[1]]), -3);
    }

    #[test]
    fn conversion_multiple_elements() {
        // u32, bit_offset 5, precision 16. Three elements.
        let dt = fixed(4, false, 5, 16);
        let vals: [u32; 3] = [0x1234, 0xABCD, 0x0001];
        let mut buf = Vec::new();
        for v in vals {
            buf.extend_from_slice(&(v << 5).to_le_bytes());
        }
        apply_datatype_conversion(&mut buf, &dt).unwrap();
        for (i, v) in vals.iter().enumerate() {
            let e = u32::from_le_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(e, *v);
        }
    }

    fn bits(size: u32, offset: u16, precision: u16) -> DatatypeMessage {
        DatatypeMessage::BitField {
            size,
            byte_order: ByteOrder::LittleEndian,
            bit_offset: offset,
            bit_precision: precision,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
        }
    }

    #[test]
    fn conversion_noop_for_whole_bit_field() {
        assert!(!datatype_needs_bit_conversion(&bits(2, 0, 16)));
    }

    #[test]
    fn conversion_bit_field_shifts_and_zero_extends() {
        // A bit field has no sign: its top significant bit set still fills
        // the bits above with zeros, as `H5T__conv_b_b` does.
        let dt = bits(2, 4, 12);
        assert!(datatype_needs_bit_conversion(&dt));
        let mut buf = (0xFFF0u16).to_le_bytes().to_vec();
        apply_datatype_conversion(&mut buf, &dt).unwrap();
        assert_eq!(u16::from_le_bytes([buf[0], buf[1]]), 0x0FFF);
    }

    #[test]
    fn conversion_leaves_a_non_standard_float_to_the_typed_read() {
        // Its image is its value, which a typed read converts or refuses.
        let dt = DatatypeMessage::FloatingPoint {
            size: 4,
            byte_order: ByteOrder::LittleEndian,
            sign_location: 30,
            bit_offset: 1,
            bit_precision: 31,
            exponent_location: 22,
            exponent_size: 8,
            mantissa_location: 0,
            mantissa_size: 22,
            exponent_bias: 127,
            lsb_pad: BitPad::Zero,
            msb_pad: BitPad::Zero,
            internal_pad: BitPad::Zero,
            normalization: FloatNormalization::Implied,
        };
        assert!(!datatype_needs_bit_conversion(&dt));
        let mut buf = vec![1, 2, 3, 4];
        apply_datatype_conversion(&mut buf, &dt).unwrap();
        assert_eq!(buf, [1, 2, 3, 4]);
    }

    #[test]
    fn conversion_standard_float_is_noop() {
        let dt = DatatypeMessage::f64_type();
        assert!(!datatype_needs_bit_conversion(&dt));
        let mut buf = 12.5f64.to_le_bytes().to_vec();
        let before = buf.clone();
        apply_datatype_conversion(&mut buf, &dt).unwrap();
        assert_eq!(buf, before);
    }

    #[test]
    fn conversion_rejects_bad_buffer_length() {
        let dt = fixed(4, false, 3, 16);
        let mut buf = vec![0u8; 5]; // not a multiple of 4
        assert!(apply_datatype_conversion(&mut buf, &dt).is_err());
    }

    fn big_endian(mut dt: DatatypeMessage) -> DatatypeMessage {
        if let DatatypeMessage::FixedPoint { byte_order, .. }
        | DatatypeMessage::FloatingPoint { byte_order, .. } = &mut dt
        {
            *byte_order = ByteOrder::BigEndian;
        }
        dt
    }

    /// `src`, elements of `from`, converted into elements of `to`.
    fn between(from: &DatatypeMessage, to: &DatatypeMessage, src: &[u8]) -> Vec<u8> {
        let conversion = Conversion::between(from, to).unwrap().unwrap();
        let n = src.len() / from.element_size() as usize;
        let mut dst = vec![0xA5; n * to.element_size() as usize];
        conversion.apply(src, &mut dst).unwrap();
        dst
    }

    /// The stored image of `values`, each element written by `bytes`.
    fn elements<const N: usize, T>(values: &[T], bytes: impl Fn(&T) -> [u8; N]) -> Vec<u8> {
        values.iter().flat_map(bytes).collect()
    }

    // Expected values below are libhdf5's `H5Tconvert` of the same input.

    #[test]
    fn between_clamps_an_integer_into_a_narrower_one() {
        let src = elements(&[-40000i32, -5, 40000], |v| v.to_le_bytes());
        let dst = between(
            &DatatypeMessage::i32_type(),
            &DatatypeMessage::i16_type(),
            &src,
        );
        assert_eq!(dst, elements(&[-32768i16, -5, 32767], |v| v.to_le_bytes()));
        let src = elements(&[300u16, 65535, 5], |v| v.to_le_bytes());
        let dst = between(&DatatypeMessage::u16_type(), &fixed(1, true, 0, 8), &src);
        assert_eq!(dst, [127, 127, 5]);
    }

    #[test]
    fn between_repacks_reduced_precision_across_byte_order_and_sign() {
        // Signed 11 bits at offset 5, big-endian: -1 and 1023.
        let from = big_endian(fixed(2, true, 5, 11));
        let src = [0xFF, 0xE0, 0x7F, 0xE0];
        // Unsigned 12 bits at offset 4: -1 clamps to 0.
        let dst = between(&from, &fixed(2, false, 4, 12), &src);
        assert_eq!(dst, [0x00, 0x00, 0xF0, 0x3F]);
    }

    #[test]
    fn between_keeps_the_low_bits_of_a_bit_field() {
        let src = elements(&[0x1234u16, 0x12], |v| v.to_le_bytes());
        assert_eq!(between(&bits(2, 0, 16), &bits(1, 0, 8), &src), [0x34, 0x12]);
        assert_eq!(
            between(&bits(1, 0, 8), &bits(2, 4, 12), &[0xAB]),
            [0xB0, 0x0A]
        );
    }

    #[test]
    fn between_converts_an_enum_through_its_base() {
        let base = big_endian(fixed(2, true, 3, 12));
        // -2048 and 2047 in 12 bits at offset 3.
        let members = [("lo", [0x40, 0x00]), ("hi", [0x3F, 0xF8])]
            .map(
                |(name, value)| crate::format::messages::datatype::EnumMember {
                    name: name.into(),
                    value: value.to_vec(),
                },
            )
            .to_vec();
        let e = DatatypeMessage::enumeration(base, members);
        let src = [0x40, 0x00, 0x3F, 0xF8];
        let dst = between(&e, &DatatypeMessage::i16_type(), &src);
        assert_eq!(dst, elements(&[-2048i16, 2047], |v| v.to_le_bytes()));
        let dst = between(&e, &DatatypeMessage::f64_type(), &src);
        assert_eq!(dst, elements(&[-2048f64, 2047.0], |v| v.to_le_bytes()));
    }

    #[test]
    fn between_rounds_into_binary32_once() {
        // 3.4028235e38 rounds to f32::MAX, past it to +inf.
        let src = elements(&[3.4028235e38f64, 1e39, 0.1], |v| v.to_be_bytes());
        let dst = between(
            &big_endian(DatatypeMessage::f64_type()),
            &DatatypeMessage::f32_type(),
            &src,
        );
        assert_eq!(
            dst,
            elements(&[f32::MAX, f32::INFINITY, 0.1], |v| v.to_le_bytes())
        );
        let src = elements(&[16_777_217i32, 16_777_219], |v| v.to_le_bytes());
        let dst = between(
            &DatatypeMessage::i32_type(),
            &DatatypeMessage::f32_type(),
            &src,
        );
        assert_eq!(
            dst,
            elements(&[16_777_216f32, 16_777_220.0], |v| v.to_le_bytes())
        );
        // Not via binary64, which would round to 2^60 + 2^36, a tie, then to 2^60.
        let src = ((1i64 << 60) + (1 << 36) + 1).to_le_bytes();
        let dst = between(
            &DatatypeMessage::i64_type(),
            &DatatypeMessage::f32_type(),
            &src,
        );
        assert_eq!(dst, (((1i64 << 60) + (1 << 37)) as f32).to_le_bytes());
    }

    #[test]
    fn between_truncates_a_float_into_an_integer() {
        let src = elements(
            &[f64::NAN, -2.7, 2.7, 1e10, -1e10, f64::INFINITY, -0.0],
            |v| v.to_le_bytes(),
        );
        let dst = between(
            &DatatypeMessage::f64_type(),
            &DatatypeMessage::i16_type(),
            &src,
        );
        assert_eq!(
            dst,
            elements(&[0i16, -2, 2, 32767, -32768, 32767, 0], |v| v.to_le_bytes())
        );
    }

    #[test]
    fn between_the_same_datatype_is_no_conversion() {
        for dt in [
            DatatypeMessage::f16_type(),
            fixed(2, true, 3, 12),
            DatatypeMessage::fixed_string(4),
        ] {
            assert!(Conversion::between(&dt, &dt).unwrap().is_none(), "{dt}");
        }
    }

    #[test]
    fn between_refuses_a_pair_libhdf5_has_no_conversion_for() {
        let member = |value: u8| crate::format::messages::datatype::EnumMember {
            name: "m".into(),
            value: vec![value],
        };
        let e0 = DatatypeMessage::enumeration(DatatypeMessage::u8_type(), vec![member(0)]);
        let i16 = DatatypeMessage::i16_type();
        for (from, to) in [
            (&i16, &bits(2, 0, 16)),
            (&bits(2, 0, 16), &i16),
            (&DatatypeMessage::u8_type(), &e0),
            (&DatatypeMessage::fixed_string(2), &i16),
        ] {
            assert!(
                matches!(
                    Conversion::between(from, to),
                    Err(FormatError::UnsupportedFeature(_))
                ),
                "{from} -> {to}"
            );
        }
    }
}
