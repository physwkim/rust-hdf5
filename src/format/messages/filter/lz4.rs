//! LZ4 as lz4 1.10.0's `LZ4_compress_fast` writes a block (lz4.c, in
//! c-blosc2 2.21.2's internal-complibs, which hdf5plugin 6.0.0 builds its
//! Blosc, Blosc2, bitshuffle and LZ4 filters with). Each call starts from a
//! zeroed table with no dictionary, as `LZ4_compress_fast_extState` does,
//! and hashes as a 64-bit build does on every target.

#[cfg(feature = "blosc")]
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
pub(super) fn compress_to(accel: u32, input: &[u8], out: &mut Vec<u8>) -> usize {
    out.reserve(bound(input.len()));
    fast(accel, input, out, false)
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
                let back = lz4_flex::block::decompress(&out[..c], n).unwrap();
                assert!(back == input, "{n} bytes, accel {accel}");
                let short = compress(accel, input, &mut out[..c - 1]);
                assert_eq!(short, 0, "{n} bytes, accel {accel}");
            }
        }
    }
}
