//! LZ4HC as lz4 1.10.0's `LZ4_compress_HC` writes a block at Blosc's
//! clevels 1 to 9 (lz4hc.c, in c-blosc2 2.21.2's internal-complibs, which
//! hdf5plugin 6.0.0 builds both Blosc filters with). Each call starts from
//! a fresh state with no dictionary, so every candidate lies in the block
//! and the external-dictionary paths never run.

const MINMATCH: usize = 4;
const MFLIMIT: usize = 12;
const LASTLITERALS: usize = 5;
const ML_MASK: usize = 15;
const RUN_MASK: usize = 15;
const OPTIMAL_ML: usize = ML_MASK - 1 + MINMATCH;
const DISTANCE_MAX: u32 = 65535;
const HASH_LOG: u32 = 15;
const MID_HASH_LOG: u32 = HASH_LOG - 1;
/// `LZ4HC_init_internal`'s index of the block's first byte.
const START: u32 = 1 << 16;

/// The room of `LZ4HC_CCtx_internal`'s tables, kept between blocks.
#[derive(Default)]
pub(super) struct Lz4HcState {
    hash: Vec<u32>,
    chain: Vec<u16>,
}

/// `LZ4HC_CCtx_internal` for one block; LZ4MID splits `hash` into its
/// 4-byte and 8-byte halves.
struct Ctx<'a> {
    hash: &'a mut [u32; 1 << HASH_LOG],
    chain: &'a mut [u16; 1 << 16],
    next: u32,
    attempts: u32,
}

#[derive(Clone, Copy)]
struct Match {
    len: usize,
    off: u32,
    /// How far the match starts before the position searched.
    back: usize,
}

const NOMATCH: Match = Match {
    len: 0,
    off: 0,
    back: 0,
};

fn read16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(b[at..at + 2].try_into().unwrap())
}

fn read32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn read64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

fn hash_hc(v: u32) -> usize {
    (v.wrapping_mul(2_654_435_761) >> (32 - HASH_LOG)) as usize
}

fn hash_mid4(v: u32) -> usize {
    (v.wrapping_mul(2_654_435_761) >> (32 - MID_HASH_LOG)) as usize
}

fn hash_mid8(v: u64) -> usize {
    ((v << 8).wrapping_mul(58_295_818_150_454_627) >> (64 - MID_HASH_LOG)) as usize
}

/// `LZ4_count`: how many bytes from `a` equal those from `m`, short of
/// `limit`. Two words a step rather than C's one: a long match takes half
/// the loop branches, and the count is the same.
#[inline(always)]
fn count(b: &[u8], a: usize, m: usize, limit: usize) -> usize {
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

/// `LZ4HC_countBack`, as a count: how many bytes before `ip` equal those
/// before `m`, not reaching before `lo` or the block's start. It steps a
/// word of eight where C steps four; the count is the same.
#[inline(always)]
fn count_back(b: &[u8], ip: usize, m: usize, lo: usize) -> usize {
    let max = (ip - lo).min(m);
    let (x, y) = (&b[ip - max..ip], &b[m - max..m]);
    let mut k = max;
    while k > 7 {
        let d = u64::from_le_bytes(x[k - 8..k].try_into().unwrap())
            ^ u64::from_le_bytes(y[k - 8..k].try_into().unwrap());
        if d != 0 {
            return max - k + d.leading_zeros() as usize / 8;
        }
        k -= 8;
    }
    if k > 3 {
        let d = u32::from_le_bytes(x[k - 4..k].try_into().unwrap())
            ^ u32::from_le_bytes(y[k - 4..k].try_into().unwrap());
        if d != 0 {
            return max - k + d.leading_zeros() as usize / 8;
        }
        k -= 4;
    }
    if k > 1 && x[k - 2..k] == y[k - 2..k] {
        k -= 2;
    }
    if k > 0 && x[k - 1] == y[k - 1] {
        k -= 1;
    }
    max - k
}

/// `LZ4HC_countPattern`: how many bytes from `ip`, short of `end`, repeat
/// `pattern`'s four.
fn count_pattern(b: &[u8], mut ip: usize, end: usize, pattern: u32) -> usize {
    let start = ip;
    let wide = u64::from(pattern) | u64::from(pattern) << 32;
    while ip + 8 <= end {
        let x = read64(b, ip) ^ wide;
        if x != 0 {
            return ip - start + x.trailing_zeros() as usize / 8;
        }
        ip += 8;
    }
    for p in wide.to_le_bytes() {
        if ip >= end || b[ip] != p {
            break;
        }
        ip += 1;
    }
    ip - start
}

/// `LZ4HC_reverseCountPattern`: how many bytes before `ip`, from the
/// block's start, repeat `pattern` ending there.
fn reverse_count_pattern(b: &[u8], mut ip: usize, pattern: u32) -> usize {
    let start = ip;
    while ip >= 4 && read32(b, ip - 4) == pattern {
        ip -= 4;
    }
    for p in pattern.to_le_bytes().into_iter().rev() {
        if ip == 0 || b[ip - 1] != p {
            break;
        }
        ip -= 1;
    }
    start - ip
}

/// `LZ4HC_protectDictEnd`.
fn protect_dict_end(index: u32) -> bool {
    (START - 1).wrapping_sub(index) >= 3
}

/// The block being written, checked against its end when `limited`
/// (`limitedOutput`).
struct Out<'a> {
    buf: &'a mut [u8],
    op: usize,
    limited: bool,
}

impl Out<'_> {
    /// `LZ4HC_encodeSequence`: the literals from `anchor` to `ip`, then the
    /// match; false when they would leave too little room.
    fn sequence(
        &mut self,
        b: &[u8],
        ip: &mut usize,
        anchor: &mut usize,
        ml: usize,
        off: u32,
    ) -> bool {
        let out = &mut *self.buf;
        let oend = out.len();
        let token = self.op;
        let mut o = token + 1;
        let length = *ip - *anchor;
        if self.limited && o + length / 255 + length + 2 + 1 + LASTLITERALS > oend {
            return false;
        }
        if length >= RUN_MASK {
            out[token] = (RUN_MASK << 4) as u8;
            let mut len = length - RUN_MASK;
            while len >= 255 {
                out[o] = 255;
                o += 1;
                len -= 255;
            }
            out[o] = len as u8;
            o += 1;
        } else {
            out[token] = (length << 4) as u8;
        }
        out[o..o + length].copy_from_slice(&b[*anchor..*ip]);
        o += length;
        out[o..o + 2].copy_from_slice(&(off as u16).to_le_bytes());
        o += 2;
        let mut length = ml - MINMATCH;
        if self.limited && o + length / 255 + 1 + LASTLITERALS > oend {
            return false;
        }
        if length >= ML_MASK {
            out[token] += ML_MASK as u8;
            length -= ML_MASK;
            while length >= 510 {
                out[o] = 255;
                out[o + 1] = 255;
                o += 2;
                length -= 510;
            }
            if length >= 255 {
                length -= 255;
                out[o] = 255;
                o += 1;
            }
            out[o] = length as u8;
            o += 1;
        } else {
            out[token] += length as u8;
        }
        self.op = o;
        *ip += ml;
        *anchor = *ip;
        true
    }

    /// The last literals, from `anchor`: the block's length, or 0 when they
    /// do not fit.
    fn finish(self, b: &[u8], anchor: usize) -> usize {
        let (out, mut op) = (self.buf, self.op);
        let run = b.len() - anchor;
        let ll_add = (run + 255 - RUN_MASK) / 255;
        if self.limited && op + 1 + ll_add + run > out.len() {
            return 0;
        }
        if run >= RUN_MASK {
            out[op] = (RUN_MASK << 4) as u8;
            op += 1;
            let mut acc = run - RUN_MASK;
            while acc >= 255 {
                out[op] = 255;
                op += 1;
                acc -= 255;
            }
            out[op] = acc as u8;
        } else {
            out[op] = (run << 4) as u8;
        }
        op += 1;
        out[op..op + run].copy_from_slice(&b[anchor..]);
        op + run
    }
}

/// `LZ4_compress_HC(src, dst, src.len(), dst.len(), clevel)`: the block's
/// length, or 0 when it does not fit `output`.
pub(super) fn compress(
    clevel: u32,
    input: &[u8],
    output: &mut [u8],
    state: &mut Lz4HcState,
) -> usize {
    let out = Out {
        // LZ4_compressBound: C checks no room it is given past this.
        limited: output.len() < input.len() + input.len() / 255 + 16,
        buf: output,
        op: 0,
    };
    state.hash.clear();
    state.hash.resize(1 << HASH_LOG, 0);
    state.chain.clear();
    state.chain.resize(1 << 16, 0);
    let mut ctx = Ctx {
        hash: state.hash.as_mut_slice().try_into().unwrap(),
        chain: state.chain.as_mut_slice().try_into().unwrap(),
        next: START,
        attempts: 0,
    };
    // k_clTable; LZ4HC_getCLevelParams reads 0 as 9, and Blosc's clevels
    // stop at 9.
    ctx.attempts = match clevel {
        1 | 2 => return ctx.mid(input, out),
        3..=8 => 4 << (clevel - 3),
        _ => 256,
    };
    if ctx.attempts > 128 {
        ctx.hash_chain::<true>(input, out)
    } else {
        ctx.hash_chain::<false>(input, out)
    }
}

impl Ctx<'_> {
    /// `LZ4HC_Insert`: chain every position from `next` up to `ip`.
    fn insert(&mut self, b: &[u8], ip: usize) {
        let target = ip as u32 + START;
        let mut idx = self.next;
        while idx < target {
            let h = hash_hc(read32(b, (idx - START) as usize));
            let delta = idx.wrapping_sub(self.hash[h]).min(DISTANCE_MAX);
            self.chain[idx as u16 as usize] = delta as u16;
            self.hash[h] = idx;
            idx += 1;
        }
        self.next = target;
    }

    /// `LZ4HC_InsertAndGetWiderMatch` without a dictionary, chain swap or
    /// favouring decompression: a match at `ip` longer than `longest`,
    /// which may start as far back as `low`, or `longest` with no offset.
    /// `PATTERN` is `patternAnalysis`.
    #[inline(always)]
    fn wider_match<const PATTERN: bool>(
        &mut self,
        b: &[u8],
        ip: usize,
        low: usize,
        high: usize,
        mut longest: usize,
    ) -> Match {
        #[derive(PartialEq)]
        enum Repeat {
            Untested,
            Not,
            Confirmed,
        }
        let ip_index = ip as u32 + START;
        let lowest = if START + DISTANCE_MAX + 1 > ip_index {
            START
        } else {
            ip_index - DISTANCE_MAX
        };
        let look_back = ip - low;
        let pattern = read32(b, ip);
        let mut repeat = Repeat::Untested;
        let mut src_pattern_len = 0;
        let (mut offset, mut s_back) = (0, 0);
        let mut attempts = self.attempts;
        self.insert(b, ip);
        let mut mi = self.hash[hash_hc(pattern)];
        let mut tail = read16(b, low + longest - 1);
        while mi >= lowest && attempts > 0 {
            attempts -= 1;
            let mp = (mi - START) as usize;
            if tail == read16(b, mp + longest - 1 - look_back) && read32(b, mp) == pattern {
                let back = if look_back > 0 {
                    count_back(b, ip, mp, low)
                } else {
                    0
                };
                let len = MINMATCH + count(b, ip + MINMATCH, mp + MINMATCH, high) + back;
                if len > longest {
                    longest = len;
                    offset = ip_index - mi;
                    s_back = back;
                    tail = read16(b, low + longest - 1);
                }
            }
            if PATTERN && self.chain[mi as u16 as usize] == 1 {
                let cand = mi.wrapping_sub(1);
                if repeat == Repeat::Untested {
                    repeat = if (pattern & 0xFFFF) == (pattern >> 16)
                        && (pattern & 0xFF) == (pattern >> 24)
                    {
                        src_pattern_len = count_pattern(b, ip + 4, high, pattern) + 4;
                        Repeat::Confirmed
                    } else {
                        Repeat::Not
                    };
                }
                if repeat == Repeat::Confirmed && cand >= lowest && protect_dict_end(cand) {
                    let mp = (cand - START) as usize;
                    if read32(b, mp) == pattern {
                        let forward = count_pattern(b, mp + 4, high, pattern) + 4;
                        let back_len = reverse_count_pattern(b, mp, pattern) as u32;
                        let back_len =
                            cand.wrapping_sub(cand.wrapping_sub(back_len).max(lowest)) as usize;
                        let segment = back_len + forward;
                        if segment >= src_pattern_len && forward <= src_pattern_len {
                            let next = (cand + forward as u32).wrapping_sub(src_pattern_len as u32);
                            mi = if protect_dict_end(next) { next } else { START };
                        } else {
                            let next = cand.wrapping_sub(back_len as u32);
                            if !protect_dict_end(next) {
                                mi = START;
                            } else {
                                mi = next;
                                if look_back == 0 {
                                    let max_ml = segment.min(src_pattern_len);
                                    if longest < max_ml {
                                        if (ip + START as usize).wrapping_sub(mi as usize)
                                            > DISTANCE_MAX as usize
                                        {
                                            break;
                                        }
                                        longest = max_ml;
                                        offset = ip_index.wrapping_sub(mi);
                                        tail = read16(b, low + longest - 1);
                                    }
                                    let d = u32::from(self.chain[mi as u16 as usize]);
                                    if d > mi {
                                        break;
                                    }
                                    mi -= d;
                                }
                            }
                        }
                        continue;
                    }
                }
            }
            mi = mi.wrapping_sub(u32::from(self.chain[mi as u16 as usize]));
        }
        Match {
            len: longest,
            off: offset,
            back: s_back,
        }
    }

    /// `LZ4HC_compress_hashChain`, its gotos as loops: `'search2` is
    /// `_Search2`, the inner loop `_Search3`.
    fn hash_chain<const PATTERN: bool>(&mut self, b: &[u8], mut out: Out) -> usize {
        let n = b.len();
        let (mut ip, mut anchor) = (0usize, 0usize);
        if n > MFLIMIT {
            let mflimit = n - MFLIMIT;
            let high = n - LASTLITERALS;
            while ip <= mflimit {
                let mut m1 = self.wider_match::<PATTERN>(b, ip, ip, high, MINMATCH - 1);
                if m1.len < MINMATCH {
                    ip += 1;
                    continue;
                }
                let (mut start0, mut m0) = (ip, m1);
                'search2: loop {
                    let (mut start2, mut m2) = (0, NOMATCH);
                    if ip + m1.len <= mflimit {
                        start2 = ip + m1.len - 2;
                        m2 = self.wider_match::<PATTERN>(b, start2, ip, high, m1.len);
                        start2 -= m2.back;
                    }
                    if m2.len <= m1.len {
                        if !out.sequence(b, &mut ip, &mut anchor, m1.len, m1.off) {
                            return 0;
                        }
                        break;
                    }
                    if start0 < ip && start2 < ip + m0.len {
                        ip = start0;
                        m1 = m0;
                    }
                    if start2 < ip + 3 {
                        ip = start2;
                        m1 = m2;
                        continue;
                    }
                    loop {
                        if start2 < ip + OPTIMAL_ML {
                            let mut new_ml = m1.len.min(OPTIMAL_ML);
                            if ip + new_ml > start2 + m2.len - MINMATCH {
                                new_ml = start2 - ip + m2.len - MINMATCH;
                            }
                            if new_ml > start2 - ip {
                                let correction = new_ml - (start2 - ip);
                                start2 += correction;
                                m2.len -= correction;
                            }
                        }
                        let (mut start3, mut m3) = (0, NOMATCH);
                        if start2 + m2.len <= mflimit {
                            start3 = start2 + m2.len - 3;
                            m3 = self.wider_match::<PATTERN>(b, start3, start2, high, m2.len);
                            start3 -= m3.back;
                        }
                        if m3.len <= m2.len {
                            if start2 < ip + m1.len {
                                m1.len = start2 - ip;
                            }
                            if !out.sequence(b, &mut ip, &mut anchor, m1.len, m1.off) {
                                return 0;
                            }
                            ip = start2;
                            if !out.sequence(b, &mut ip, &mut anchor, m2.len, m2.off) {
                                return 0;
                            }
                            break 'search2;
                        }
                        if start3 < ip + m1.len + 3 {
                            if start3 >= ip + m1.len {
                                if start2 < ip + m1.len {
                                    let correction = ip + m1.len - start2;
                                    if m2.len < correction + MINMATCH {
                                        start2 = start3;
                                        m2 = m3;
                                    } else {
                                        start2 += correction;
                                        m2.len -= correction;
                                    }
                                }
                                if !out.sequence(b, &mut ip, &mut anchor, m1.len, m1.off) {
                                    return 0;
                                }
                                ip = start3;
                                m1 = m3;
                                start0 = start2;
                                m0 = m2;
                                continue 'search2;
                            }
                            start2 = start3;
                            m2 = m3;
                            continue;
                        }
                        if start2 < ip + m1.len {
                            if start2 < ip + OPTIMAL_ML {
                                m1.len = m1.len.min(OPTIMAL_ML);
                                if ip + m1.len > start2 + m2.len - MINMATCH {
                                    m1.len = start2 - ip + m2.len - MINMATCH;
                                }
                                if m1.len > start2 - ip {
                                    let correction = m1.len - (start2 - ip);
                                    start2 += correction;
                                    m2.len -= correction;
                                }
                            } else {
                                m1.len = start2 - ip;
                            }
                        }
                        if !out.sequence(b, &mut ip, &mut anchor, m1.len, m1.off) {
                            return 0;
                        }
                        ip = start2;
                        m1 = m2;
                        start2 = start3;
                        m2 = m3;
                    }
                }
            }
        }
        out.finish(b, anchor)
    }

    /// `LZ4MID_compress`: one 8-byte and one 4-byte candidate a position.
    fn mid(&mut self, b: &[u8], mut out: Out) -> usize {
        let n = b.len();
        let (hash4, hash8) = self.hash.split_at_mut(1 << MID_HASH_LOG);
        let h8 = |at: usize| hash_mid8(read64(b, at));
        let h4 = |at: usize| hash_mid4(read32(b, at));
        let (mut ip, mut anchor) = (0usize, 0usize);
        if n > MFLIMIT {
            let mflimit = n - MFLIMIT;
            let high = n - LASTLITERALS;
            let ilimit_idx = (n - 8) as u32 + START;
            'main: while ip <= mflimit {
                let ip_index = ip as u32 + START;
                let (mut ml, dist) = 'found: {
                    let h = h8(ip);
                    let pos8 = hash8[h];
                    hash8[h] = ip_index;
                    if ip_index.wrapping_sub(pos8) <= DISTANCE_MAX && pos8 >= START {
                        let len = count(b, ip, (pos8 - START) as usize, high);
                        if len >= MINMATCH {
                            break 'found (len, ip_index - pos8);
                        }
                    }
                    let h = h4(ip);
                    let pos4 = hash4[h];
                    hash4[h] = ip_index;
                    if ip_index.wrapping_sub(pos4) <= DISTANCE_MAX && pos4 >= START {
                        let len = count(b, ip, (pos4 - START) as usize, high);
                        if len >= MINMATCH {
                            let h = h8(ip + 1);
                            let pos8 = hash8[h];
                            let d2 = (ip_index + 1).wrapping_sub(pos8);
                            if d2 <= DISTANCE_MAX && pos8 >= START && ip < mflimit {
                                let ml2 = count(b, ip + 1, (pos8 - START) as usize, high);
                                if ml2 > len {
                                    hash8[h] = ip_index + 1;
                                    ip += 1;
                                    break 'found (ml2, d2);
                                }
                            }
                            break 'found (len, ip_index - pos4);
                        }
                    }
                    ip += 1 + ((ip - anchor) >> 9);
                    continue 'main;
                };
                let d = dist as usize;
                while ip > anchor && ip > d && b[ip - 1] == b[ip - d - 1] {
                    ip -= 1;
                    ml += 1;
                }
                // ipIndex stays the searched position's, as in C.
                hash8[h8(ip + 1)] = ip_index + 1;
                hash8[h8(ip + 2)] = ip_index + 2;
                hash4[h4(ip + 1)] = ip_index + 1;
                if !out.sequence(b, &mut ip, &mut anchor, ml, dist) {
                    return 0;
                }
                let end = ip as u32 + START;
                if end - 2 < ilimit_idx {
                    if ip > 5 {
                        hash8[h8(ip - 5)] = end - 5;
                    }
                    hash8[h8(ip - 3)] = end - 3;
                    hash8[h8(ip - 2)] = end - 2;
                    hash4[h4(ip - 2)] = end - 2;
                    hash4[h4(ip - 1)] = end - 1;
                }
            }
        }
        out.finish(b, anchor)
    }
}

#[cfg(test)]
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
        let mut st = Lz4HcState::default();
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
            let mut out = vec![0; n + n / 255 + 16];
            for clevel in 1..=9 {
                let c = compress(clevel, input, &mut out, &mut st);
                let back = lz4_flex::block::decompress(&out[..c], n).unwrap();
                assert!(back == input, "{n} bytes, clevel {clevel}");
                let short = compress(clevel, input, &mut out[..c - 1], &mut st);
                assert_eq!(short, 0, "{n} bytes, clevel {clevel}");
            }
        }
    }
}
