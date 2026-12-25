//! LZ4 as lz4 1.10.0's `LZ4_compress_fast` writes a block and
//! `LZ4_decompress_safe` reads one (lz4.c, in c-blosc2 2.21.2's
//! internal-complibs, which hdf5plugin 6.0.0 builds its Blosc, Blosc2,
//! bitshuffle and LZ4 filters with). Each compression starts from a zeroed
//! table with no dictionary, as `LZ4_compress_fast_extState` does, and
//! hashes as a 64-bit build does on every target.

#[cfg(feature = "lz4")]
use crate::format::alloc::{reserve, NoRoom};
use crate::format::defined::Byte;

pub(super) const MINMATCH: usize = 4;
pub(super) const MFLIMIT: usize = 12;
pub(super) const LASTLITERALS: usize = 5;
pub(super) const ML_MASK: usize = 15;
pub(super) const RUN_MASK: usize = 15;
const DISTANCE_MAX: usize = 65535;
/// `LZ4_HASHLOG` at the default `LZ4_MEMORY_USAGE` of 14.
const HASH_LOG: u32 = 12;
const MIN_LENGTH: usize = MFLIMIT + 1;
/// Blocks shorter than this index their table by u16.
const LIMIT_64K: usize = (64 << 10) + MFLIMIT - 1;
const SKIP_TRIGGER: u32 = 6;
const ACCELERATION_MAX: u32 = 65537;
const MAX_INPUT_SIZE: usize = 0x7E00_0000;

pub(super) fn read32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

#[cfg(feature = "blosc")]
pub(super) fn read64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// `LZ4_count`: how many bytes from `a` equal those from `m`, short of
/// `limit`. Two words a step rather than C's one: a long match takes half
/// the loop branches, and the count is the same.
#[inline(always)]
pub(super) fn count(b: &[u8], a: usize, m: usize, limit: usize) -> usize {
    let n = limit.saturating_sub(a);
    let (here, there) = (&b[a..a + n], &b[m..m + n]);
    let word = |w: &[u8]| u64::from_le_bytes(w.try_into().unwrap());
    let mut at = 0;
    for (x, y) in here
        .as_chunks::<16>()
        .0
        .iter()
        .zip(there.as_chunks::<16>().0)
    {
        let lo = word(&x[..8]) ^ word(&y[..8]);
        if lo != 0 {
            return at + lo.trailing_zeros() as usize / 8;
        }
        let hi = word(&x[8..]) ^ word(&y[8..]);
        if hi != 0 {
            return at + 8 + hi.trailing_zeros() as usize / 8;
        }
        at += 16;
    }
    for width in [8, 4, 2, 1] {
        if n - at >= width && here[at..at + width] == there[at..at + width] {
            at += width;
        }
    }
    at
}

/// `LZ4_compressBound`.
pub(super) fn bound(n: usize) -> usize {
    n + n / 255 + 16
}

/// The hash table of one `tableType_t`.
trait Table {
    /// Whether a position can lie past `DISTANCE_MAX` from the block's end.
    const FAR: bool;
    /// How many bytes `hash` takes.
    const WIDTH: usize;
    /// The `WIDTH` bytes of `w` as `hash` takes them; their low four are
    /// `LZ4_read32`'s.
    fn word(w: &[u8]) -> u64;
    #[inline(always)]
    fn read(b: &[u8], p: usize) -> u64 {
        Self::word(&b[p..p + Self::WIDTH])
    }
    /// `LZ4_hashPosition` of the bytes `read` took.
    fn hash(v: u64) -> usize;
    fn get(&self, h: usize) -> usize;
    fn put(&mut self, h: usize, p: usize);
}

/// `byU16`.
impl Table for [u16; 1 << (HASH_LOG + 1)] {
    const FAR: bool = false;
    const WIDTH: usize = 4;

    #[inline(always)]
    fn word(w: &[u8]) -> u64 {
        u64::from(u32::from_le_bytes(w.try_into().unwrap()))
    }

    #[inline(always)]
    fn hash(v: u64) -> usize {
        ((v as u32).wrapping_mul(2_654_435_761) >> (32 - (HASH_LOG + 1))) as usize
    }

    #[inline(always)]
    fn get(&self, h: usize) -> usize {
        self[h] as usize
    }

    #[inline(always)]
    fn put(&mut self, h: usize, p: usize) {
        self[h] = p as u16;
    }
}

/// `byU32`, hashing five bytes.
impl Table for [u32; 1 << HASH_LOG] {
    const FAR: bool = true;
    const WIDTH: usize = 8;

    #[inline(always)]
    fn word(w: &[u8]) -> u64 {
        u64::from_le_bytes(w.try_into().unwrap())
    }

    #[inline(always)]
    fn hash(v: u64) -> usize {
        ((v << 24).wrapping_mul(889_523_592_379) >> (64 - HASH_LOG)) as usize
    }

    #[inline(always)]
    fn get(&self, h: usize) -> usize {
        self[h] as usize
    }

    #[inline(always)]
    fn put(&mut self, h: usize, p: usize) {
        self[h] = p as u32;
    }
}

/// Where a block is written, from C's `op` on; `end` is `olimit`.
pub(super) trait Sink {
    fn pos(&self) -> usize;
    fn end(&self) -> usize;
    fn push(&mut self, v: u8);
    fn extend(&mut self, s: &[u8]);
    /// `LZ4_wildCopy8` of `b[from..from + len]`: a short run is copied as a
    /// whole word, as C copies it, where there is room past it.
    fn literals(&mut self, b: &[u8], from: usize, len: usize);
    /// `*token += v`.
    fn add(&mut self, at: usize, v: u8);
}

/// A destination of fixed room, stored to up to `op`.
#[cfg(feature = "blosc")]
struct SliceSink<'a, B> {
    buf: &'a mut [B],
    op: usize,
}

#[cfg(feature = "blosc")]
impl<B: Byte> Sink for SliceSink<'_, B> {
    #[inline(always)]
    fn pos(&self) -> usize {
        self.op
    }

    #[inline(always)]
    fn end(&self) -> usize {
        self.buf.len()
    }

    #[inline(always)]
    fn push(&mut self, v: u8) {
        self.buf[self.op] = B::of(v);
        self.op += 1;
    }

    #[inline(always)]
    fn extend(&mut self, s: &[u8]) {
        B::copy_in(&mut self.buf[self.op..self.op + s.len()], s);
        self.op += s.len();
    }

    #[inline(always)]
    fn literals(&mut self, b: &[u8], from: usize, len: usize) {
        let op = self.op;
        if len <= 16 && op + 16 <= self.buf.len() && from + 16 <= b.len() {
            B::copy_in(&mut self.buf[op..op + 16], &b[from..from + 16]);
        } else {
            B::copy_in(&mut self.buf[op..op + len], &b[from..from + len]);
        }
        self.op = op + len;
    }

    #[inline(always)]
    fn add(&mut self, at: usize, v: u8) {
        assert!(at < self.op);
        // SAFETY: every byte before `op` is stored to.
        let x = unsafe { B::written(&self.buf[at..=at]) }[0];
        self.buf[at] = B::of(x + v);
    }
}

/// The end of a buffer that grows as it is written, so no byte of its room
/// is set before the block's; its room is the bound.
impl Sink for &mut Vec<u8> {
    #[inline(always)]
    fn pos(&self) -> usize {
        self.len()
    }

    #[inline(always)]
    fn end(&self) -> usize {
        usize::MAX
    }

    #[inline(always)]
    fn push(&mut self, v: u8) {
        Vec::push(*self, v);
    }

    #[inline(always)]
    fn extend(&mut self, s: &[u8]) {
        self.extend_from_slice(s);
    }

    #[inline(always)]
    fn literals(&mut self, b: &[u8], from: usize, len: usize) {
        if len <= 16 && from + 16 <= b.len() {
            let end = self.len() + len;
            self.extend_from_slice(&b[from..from + 16]);
            self.truncate(end);
        } else {
            self.extend_from_slice(&b[from..from + len]);
        }
    }

    #[inline(always)]
    fn add(&mut self, at: usize, v: u8) {
        self[at] += v;
    }
}

/// `LZ4_compress_fast(src, dst, src.len(), dst.len(), accel)`: the block's
/// length, or 0 when it does not fit `output`.
#[cfg(feature = "blosc")]
pub(super) fn compress<B: Byte>(accel: u32, input: &[u8], output: &mut [B]) -> usize {
    // C checks no room it is given past the bound.
    let limited = output.len() < bound(input.len());
    if input.is_empty() && output.is_empty() {
        return 0;
    }
    let out = SliceSink { buf: output, op: 0 };
    fast(accel, input, out, limited)
}

/// `LZ4_compress_fast` with `LZ4_compressBound` of room, appending the
/// block to `out`: its length, or 0 for an input past `LZ4_MAX_INPUT_SIZE`.
#[cfg(feature = "lz4")]
pub(super) fn compress_to(accel: u32, input: &[u8], out: &mut Vec<u8>) -> Result<usize, NoRoom> {
    reserve(out, bound(input.len()))?;
    Ok(fast(accel, input, out, false))
}

fn fast<S: Sink>(accel: u32, input: &[u8], mut out: S, limited: bool) -> usize {
    let n = input.len();
    let accel = accel.clamp(1, ACCELERATION_MAX);
    if n > MAX_INPUT_SIZE {
        0
    } else if n == 0 {
        out.push(0);
        1
    } else if n < LIMIT_64K {
        let t = &mut [0u16; 1 << (HASH_LOG + 1)];
        if limited {
            generic::<_, _, true>(t, accel, input, out)
        } else {
            generic::<_, _, false>(t, accel, input, out)
        }
    } else {
        let t = &mut [0u32; 1 << HASH_LOG];
        if limited {
            generic::<_, _, true>(t, accel, input, out)
        } else {
            generic::<_, _, false>(t, accel, input, out)
        }
    }
}

/// `LZ4_compress_generic_validated` with no dictionary; `LIMITED` is
/// `limitedOutput`, else `notLimited`.
fn generic<T: Table, S: Sink, const LIMITED: bool>(
    t: &mut T,
    accel: u32,
    b: &[u8],
    mut out: S,
) -> usize {
    let n = b.len();
    let start = out.pos();
    let oend = out.end();
    let mut anchor = 0;
    'main: {
        if n < MIN_LENGTH {
            break 'main;
        }
        let mflimit_plus_one = n - MFLIMIT + 1;
        let matchlimit = n - LASTLITERALS;
        // A position's word lies in here exactly when it is not past
        // mflimitPlusOne, so one test both ends the search and bounds it.
        let searchable = &b[..mflimit_plus_one + T::WIDTH];
        t.put(T::hash(T::read(b, 0)), 0);
        let mut ip = 1;
        let mut forward_v = T::read(b, ip);
        let mut forward_h = T::hash(forward_v);
        loop {
            let mut m;
            let mut forward_ip = ip;
            let mut step = 1;
            let mut search = accel << SKIP_TRIGGER;
            loop {
                let (v, h) = (forward_v, forward_h);
                let current = forward_ip;
                m = t.get(h);
                ip = forward_ip;
                forward_ip += step;
                step = (search >> SKIP_TRIGGER) as usize;
                search += 1;
                let Some(w) = searchable.get(forward_ip..forward_ip + T::WIDTH) else {
                    break 'main;
                };
                forward_v = T::word(w);
                forward_h = T::hash(forward_v);
                t.put(h, current);
                if T::FAR && m + DISTANCE_MAX < current {
                    continue;
                }
                if read32(b, m) == v as u32 {
                    break;
                }
            }

            while ip > anchor && m > 0 && b[ip - 1] == b[m - 1] {
                ip -= 1;
                m -= 1;
            }

            let lit = ip - anchor;
            let mut token = out.pos();
            if LIMITED && token + 1 + lit + (2 + 1 + LASTLITERALS) + lit / 255 > oend {
                return 0;
            }
            if lit >= RUN_MASK {
                out.push((RUN_MASK << 4) as u8);
                let mut len = lit - RUN_MASK;
                while len >= 255 {
                    out.push(255);
                    len -= 255;
                }
                out.push(len as u8);
            } else {
                out.push((lit << 4) as u8);
            }
            out.literals(b, anchor, lit);

            // _next_match
            loop {
                out.extend(&((ip - m) as u16).to_le_bytes());
                let mut code = count(b, ip + MINMATCH, m + MINMATCH, matchlimit);
                ip += code + MINMATCH;
                if LIMITED && out.pos() + (1 + LASTLITERALS) + (code + 240) / 255 > oend {
                    return 0;
                }
                if code >= ML_MASK {
                    out.add(token, ML_MASK as u8);
                    code -= ML_MASK;
                    while code >= 255 {
                        out.push(255);
                        code -= 255;
                    }
                    out.push(code as u8);
                } else {
                    out.add(token, code as u8);
                }
                anchor = ip;
                if ip >= mflimit_plus_one {
                    break 'main;
                }
                t.put(T::hash(T::read(b, ip - 2)), ip - 2);
                let v = T::read(b, ip);
                let h = T::hash(v);
                m = t.get(h);
                t.put(h, ip);
                if (T::FAR && m + DISTANCE_MAX < ip) || read32(b, m) != v as u32 {
                    break;
                }
                token = out.pos();
                out.push(0);
            }
            ip += 1;
            forward_v = T::read(b, ip);
            forward_h = T::hash(forward_v);
        }
    }

    let run = n - anchor;
    if LIMITED && out.pos() + run + 1 + (run + 255 - RUN_MASK) / 255 > oend {
        return 0;
    }
    if run >= RUN_MASK {
        out.push((RUN_MASK << 4) as u8);
        let mut acc = run - RUN_MASK;
        while acc >= 255 {
            out.push(255);
            acc -= 255;
        }
        out.push(acc as u8);
    } else {
        out.push((run << 4) as u8);
    }
    out.extend(&b[anchor..]);
    out.pos() - start
}

const ML_BITS: usize = 4;
const WILDCOPYLENGTH: usize = 8;
const MATCH_SAFEGUARD_DISTANCE: usize = 12;
const FASTLOOP_SAFE_DISTANCE: usize = 64;
const INC32: [usize; 8] = [0, 1, 2, 1, 0, 4, 4, 4];
const DEC64: [isize; 8] = [0, 0, 0, -1, -4, 1, 2, 3];

/// `LZ4_decompress_safe`: decode the block `src` into the front of `dst`
/// and return how many bytes it stored, or, where C returns
/// `-(ip - src) - 1`, the input offset `ip - src`. Every byte it counts
/// is stored to; on failure the front of `dst` holds what C leaves there.
pub(super) fn decompress_safe<B: Byte>(src: &[u8], dst: &mut [B]) -> Result<usize, usize> {
    const { assert!(size_of::<B>() == 1) };
    // SAFETY: a `Byte` is one byte, and `decode` stores only bytes.
    unsafe { decode(src, dst.as_mut_ptr().cast(), dst.len()) }
}

/// Where the fast loop hands a sequence to the safe one.
enum Resume {
    Token,
    /// `safe_literal_copy`, the literal length read.
    Literals {
        token: usize,
        length: usize,
    },
    /// `safe_match_copy`, `MINMATCH` added.
    Match {
        offset: usize,
        length: usize,
    },
}

/// The address of C's `end - k`. Below the buffer it compares lower than
/// any address in it, as C's pointer does, whether or not it saturates.
#[inline(always)]
fn limit(end: *const u8, k: usize) -> usize {
    end.addr().saturating_sub(k)
}

/// C's `(uptrval)(p) + length < (uptrval)(p)`.
#[inline(always)]
fn wraps(p: *const u8, length: usize) -> bool {
    p.addr().wrapping_add(length) < p.addr()
}

/// `read_variable_length`, `None` for its `rvl_error`.
///
/// # Safety
///
/// `*ip` is in the input, unless `initial_check` would stop at it.
#[inline(always)]
unsafe fn read_variable_length(
    ip: &mut *const u8,
    ilimit: usize,
    initial_check: bool,
) -> Option<usize> {
    if initial_check && ip.addr() >= ilimit {
        return None;
    }
    let mut length = 0usize;
    loop {
        // SAFETY: the caller's contract, then `*ip <= ilimit`, which lies
        // inside the input.
        let s = unsafe {
            let s = **ip as usize;
            *ip = ip.add(1);
            s
        };
        length += s;
        if ip.addr() > ilimit {
            return None;
        }
        if usize::BITS < 64 && length > usize::MAX / 2 {
            return None;
        }
        if s != 255 {
            return Some(length);
        }
    }
}

#[inline(always)]
unsafe fn copy<const N: usize>(dst: *mut u8, src: *const u8) {
    // SAFETY: the caller's.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, N) }
}

/// `LZ4_wildCopy8`.
#[inline(always)]
unsafe fn wild_copy8(mut d: *mut u8, mut s: *const u8, e: *mut u8) {
    loop {
        // SAFETY: the caller's.
        unsafe {
            copy::<8>(d, s);
            d = d.add(8);
            s = s.add(8);
        }
        if d >= e {
            break;
        }
    }
}

/// [`wild_copy8`] of a match `offset` back, `s` 8 or more bytes behind
/// `d`. At offset 1 every byte it stores is the match's one byte, so its
/// 8-byte steps are filled: copying each 8 from the 8 just stored ran at a
/// tenth of the speed.
#[inline(always)]
unsafe fn match_copy8(d: *mut u8, s: *const u8, e: *mut u8, offset: usize) {
    // SAFETY: the caller's.
    unsafe {
        if offset == 1 {
            let n = e.addr().saturating_sub(d.addr()).max(1).next_multiple_of(8);
            std::ptr::write_bytes(d, *s, n)
        } else {
            wild_copy8(d, s, e)
        }
    }
}

/// `LZ4_wildCopy32`.
#[inline(always)]
unsafe fn wild_copy32(mut d: *mut u8, mut s: *const u8, e: *mut u8) {
    loop {
        // SAFETY: the caller's.
        unsafe {
            copy::<16>(d, s);
            copy::<16>(d.add(16), s.add(16));
            d = d.add(32);
            s = s.add(32);
        }
        if d >= e {
            break;
        }
    }
}

/// The first 8 bytes of a match at an `offset` below 8, leaving `m` 8 or
/// more bytes behind `d + 8`.
#[inline(always)]
unsafe fn match_head(d: *mut u8, m: &mut *const u8, offset: usize) {
    // SAFETY: the caller's.
    unsafe {
        (d as *mut u32).write_unaligned(0);
        *d = **m;
        *d.add(1) = *m.add(1);
        *d.add(2) = *m.add(2);
        *d.add(3) = *m.add(3);
        *m = m.add(INC32[offset]);
        copy::<4>(d.add(4), *m);
        *m = m.offset(-DEC64[offset]);
    }
}

/// `LZ4_memcpy_using_offset`.
#[inline(always)]
unsafe fn memcpy_using_offset(mut d: *mut u8, mut m: *const u8, e: *mut u8, offset: usize) {
    // SAFETY: the caller's.
    unsafe {
        let v = match offset {
            1 => *m as u64 * 0x0101_0101_0101_0101,
            2 => (m as *const u16).read_unaligned() as u64 * 0x0001_0001_0001_0001,
            4 => {
                let x = (m as *const u32).read_unaligned() as u64;
                x | x << 32
            }
            _ => {
                if offset < 8 {
                    match_head(d, &mut m, offset);
                } else {
                    copy::<8>(d, m);
                    m = m.add(8);
                }
                return wild_copy8(d.add(8), m, e);
            }
        };
        loop {
            (d as *mut u64).write_unaligned(v);
            d = d.add(8);
            if d >= e {
                break;
            }
        }
    }
}

#[inline(always)]
unsafe fn read_le16(ip: *const u8) -> usize {
    // SAFETY: the caller's.
    u16::from_le(unsafe { (ip as *const u16).read_unaligned() }) as usize
}

/// `LZ4_decompress_generic` for a full block and no dictionary, with the
/// fast loop x86-64 builds.
///
/// # Safety
///
/// `dst` is valid for writes of `cap` bytes.
unsafe fn decode(src: &[u8], dst: *mut u8, cap: usize) -> Result<usize, usize> {
    let ilen = src.len();
    let istart = src.as_ptr();
    let iend = istart.wrapping_add(ilen);
    let oend = dst.wrapping_add(cap);
    let mut ip = istart;
    let mut op = dst;
    macro_rules! fail {
        () => {
            return Err(ip.addr() - istart.addr())
        };
    }
    if cap == 0 {
        return if ilen == 1 && src[0] == 0 {
            Ok(0)
        } else {
            Err(0)
        };
    }
    if ilen == 0 {
        return Err(0);
    }
    let i_run = limit(iend, RUN_MASK);
    let i_match = limit(iend, LASTLITERALS - 1);

    // SAFETY, in both loops: each access lies within `src` and `dst` by
    // the checks lz4.c makes before it, which these keep in its order.
    let resume = 'fast: {
        if cap < FASTLOOP_SAFE_DISTANCE {
            break 'fast Resume::Token;
        }
        let o_fast = limit(oend, FASTLOOP_SAFE_DISTANCE);
        let o_32 = limit(oend, 32);
        let i_32 = limit(iend, 32);
        let i_17 = limit(iend, 16 + 1);
        loop {
            let token = unsafe { *ip } as usize;
            ip = unsafe { ip.add(1) };
            let mut length = token >> ML_BITS;
            if length == RUN_MASK {
                let Some(addl) = (unsafe { read_variable_length(&mut ip, i_run, true) }) else {
                    fail!()
                };
                length += addl;
                if wraps(op, length) || wraps(ip, length) {
                    fail!()
                }
                if op.addr() + length > o_32 || ip.addr() + length > i_32 {
                    break 'fast Resume::Literals { token, length };
                }
                unsafe {
                    wild_copy32(op, ip, op.add(length));
                    ip = ip.add(length);
                    op = op.add(length);
                }
            } else if ip.addr() <= i_17 {
                unsafe {
                    copy::<16>(op, ip);
                    ip = ip.add(length);
                    op = op.add(length);
                }
            } else {
                break 'fast Resume::Literals { token, length };
            }

            let offset = unsafe { read_le16(ip) };
            ip = unsafe { ip.add(2) };
            let mut length = token & ML_MASK;
            if length == ML_MASK {
                let Some(addl) = (unsafe { read_variable_length(&mut ip, i_match, false) }) else {
                    fail!()
                };
                length += addl + MINMATCH;
                if wraps(op, length) {
                    fail!()
                }
                if op.addr() + length >= o_fast {
                    break 'fast Resume::Match { offset, length };
                }
            } else {
                length += MINMATCH;
                if op.addr() + length >= o_fast {
                    break 'fast Resume::Match { offset, length };
                }
                if offset <= op.addr() - dst.addr() && offset >= 8 {
                    unsafe {
                        let m = op.sub(offset);
                        copy::<8>(op, m);
                        copy::<8>(op.add(8), m.add(8));
                        copy::<2>(op.add(16), m.add(16));
                        op = op.add(length);
                    }
                    continue;
                }
            }
            if offset > op.addr() - dst.addr() {
                fail!()
            }
            unsafe {
                let m = op.sub(offset);
                let cpy = op.add(length);
                if offset < 16 {
                    memcpy_using_offset(op, m, cpy, offset);
                } else {
                    wild_copy32(op, m, cpy);
                }
                op = cpy;
            }
        }
    };

    let short_i = limit(iend, 14 + 2);
    let short_o = limit(oend, 14 + 18);
    let i_lits = limit(iend, 2 + 1 + LASTLITERALS);
    let o_mflimit = limit(oend, MFLIMIT);
    let o_last = limit(oend, LASTLITERALS);
    let o_safeguard = limit(oend, MATCH_SAFEGUARD_DISTANCE);
    let o_copy_limit = limit(oend, WILDCOPYLENGTH - 1);
    let mut resume = resume;
    'safe: loop {
        let (offset, length) = 'safe_match_copy: {
            let (offset, mut length) = 'copy_match: {
                let (token, length) = 'safe_literal_copy: {
                    match std::mem::replace(&mut resume, Resume::Token) {
                        Resume::Match { offset, length } => {
                            break 'safe_match_copy (offset, length)
                        }
                        Resume::Literals { token, length } => {
                            break 'safe_literal_copy (token, length)
                        }
                        Resume::Token => {}
                    }
                    let token = unsafe { *ip } as usize;
                    ip = unsafe { ip.add(1) };
                    let mut length = token >> ML_BITS;
                    if length != RUN_MASK && ip.addr() < short_i && op.addr() <= short_o {
                        let offset;
                        unsafe {
                            copy::<16>(op, ip);
                            op = op.add(length);
                            ip = ip.add(length);
                            offset = read_le16(ip);
                            ip = ip.add(2);
                        }
                        let length = token & ML_MASK;
                        if length != ML_MASK && offset >= 8 && offset <= op.addr() - dst.addr() {
                            unsafe {
                                let m = op.sub(offset);
                                copy::<8>(op, m);
                                copy::<8>(op.add(8), m.add(8));
                                copy::<2>(op.add(16), m.add(16));
                                op = op.add(length + MINMATCH);
                            }
                            continue 'safe;
                        }
                        break 'copy_match (offset, length);
                    }
                    if length == RUN_MASK {
                        let Some(addl) = (unsafe { read_variable_length(&mut ip, i_run, true) })
                        else {
                            fail!()
                        };
                        length += addl;
                        if wraps(op, length) || wraps(ip, length) {
                            fail!()
                        }
                    }
                    (token, length)
                };

                if op.addr() + length > o_mflimit || ip.addr() + length > i_lits {
                    if ip.addr() + length != iend.addr() || op.addr() + length > oend.addr() {
                        fail!()
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(ip, op, length);
                        op = op.add(length);
                    }
                    return Ok(op.addr() - dst.addr());
                }
                let cpy = unsafe { op.add(length) };
                unsafe {
                    wild_copy8(op, ip, cpy);
                    ip = ip.add(length);
                    op = cpy;
                    let offset = read_le16(ip);
                    ip = ip.add(2);
                    (offset, token & ML_MASK)
                }
            };

            if length == ML_MASK {
                let Some(addl) = (unsafe { read_variable_length(&mut ip, i_match, false) }) else {
                    fail!()
                };
                length += addl;
                if wraps(op, length) {
                    fail!()
                }
            }
            (offset, length + MINMATCH)
        };

        if offset > op.addr() - dst.addr() {
            fail!()
        }
        let cpy = op.addr() + length;
        unsafe {
            let mut m = op.sub(offset) as *const u8;
            if offset < 8 {
                match_head(op, &mut m, offset);
            } else {
                copy::<8>(op, m);
                m = m.add(8);
            }
            op = op.add(8);
            if cpy > o_safeguard {
                if cpy > o_last {
                    fail!()
                }
                if op.addr() < o_copy_limit {
                    let n = o_copy_limit - op.addr();
                    match_copy8(op, m, op.add(n), offset);
                    m = m.add(n);
                    op = op.add(n);
                }
                while op.addr() < cpy {
                    *op = *m;
                    op = op.add(1);
                    m = m.add(1);
                }
            } else {
                copy::<8>(op, m);
                if length > 16 {
                    match_copy8(op.add(8), m.add(8), dst.add(cpy - dst.addr()), offset);
                }
            }
        }
        op = unsafe { dst.add(cpy - dst.addr()) };
    }
}

#[cfg(test)]
mod decode_tests {
    use super::decompress_safe;

    fn fnv1a(b: &[u8]) -> u64 {
        b.iter().fold(0xCBF2_9CE4_8422_2325, |h, &x| {
            (h ^ x as u64).wrapping_mul(0x100_0000_01B3)
        })
    }

    /// `fixtures/gen_lz4_decompress_safe.py`: what C returns for each block
    /// and leaves in a buffer of 0xA5 bytes.
    #[test]
    fn blocks_decode_as_lz4_decompress_safe_decodes_them() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/lz4_decompress_safe.bin");
        let f = std::fs::read(path).unwrap();
        assert_eq!(&f[..4], b"LZ4S");
        let word = |at: usize| u32::from_le_bytes(f[at..at + 4].try_into().unwrap());
        let (count, mut at) = (word(4), 8);
        for case in 0..count {
            let (cap, n) = (word(at) as usize, word(at + 4) as usize);
            let src = &f[at + 8..at + 8 + n];
            at += 8 + n;
            let rc = word(at) as i32 as i64;
            let hash = u64::from_le_bytes(f[at + 4..at + 12].try_into().unwrap());
            at += 12;
            let mut out = vec![0xA5; cap];
            let ours = match decompress_safe(src, &mut out) {
                Ok(n) => n as i64,
                Err(pos) => -(pos as i64) - 1,
            };
            assert_eq!((ours, fnv1a(&out)), (rc, hash), "case {case}");
            let mut fresh = Vec::<u8>::with_capacity(cap);
            if let Ok(n) = decompress_safe(src, &mut fresh.spare_capacity_mut()[..cap]) {
                // SAFETY: `decompress_safe` stores every byte it counts.
                unsafe { fresh.set_len(n) };
                assert!(fresh[..] == out[..n], "case {case}");
            }
        }
        assert_eq!(at, f.len());
    }
}

#[cfg(all(test, feature = "blosc"))]
mod tests {
    use super::*;

    #[test]
    fn blocks_decode_to_their_input_and_need_their_room() {
        let mut x = 1u32;
        let mut noise = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let words: Vec<u8> = (0..90_000)
            .map(|_| b"ab cd\0\0\0\0xyxyxy"[noise() as usize % 15])
            .collect();
        let runs: Vec<u8> = (0..300)
            .flat_map(|i| vec![i as u8 % 3; i * 7 % 500])
            .collect();
        let random: Vec<u8> = (0..5000).map(|_| noise() as u8).collect();
        for input in [
            &[][..],
            &words[..1],
            &words[..13],
            &words[..64],
            &words,
            &runs,
            &random,
        ] {
            let n = input.len();
            let mut out = vec![0; bound(n)];
            for accel in [1, 3, 10] {
                let c = compress(accel, input, &mut out);
                let mut back = vec![0; n];
                assert_eq!(decompress_safe(&out[..c], &mut back), Ok(n));
                assert!(back == input, "{n} bytes, accel {accel}");
                let short = compress(accel, input, &mut out[..c - 1]);
                assert_eq!(short, 0, "{n} bytes, accel {accel}");
            }
        }
    }
}
