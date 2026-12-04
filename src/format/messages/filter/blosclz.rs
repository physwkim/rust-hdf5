//! BloscLZ as c-blosc 1.21.6 (2.5.1) and c-blosc2 2.21.2 (2.5.3) compress
//! it (blosc/blosclz.c, hdf5plugin 6.0.0): an LZ77 over 4-byte hashes that
//! first probes the block's tail and gives up on one that would not shrink
//! enough to be worth decoding. Its streams are the format
//! `blosclz_decompress` reads for every c-blosc release.

use crate::format::defined::Byte;

const MAX_COPY: usize = 32;
const MAX_DISTANCE: usize = 8191;
const MAX_FARDISTANCE: usize = 65535 + MAX_DISTANCE - 1;
const HASH_LOG: u32 = 14;

/// The BloscLZ release; they differ in how they probe a block and in the
/// shortest match they encode.
#[derive(Clone, Copy)]
pub(super) enum Version {
    /// 2.5.1, c-blosc 1.21.6's; `split` is the frame's split flag.
    V251 { split: bool },
    /// 2.5.3, c-blosc2 2.21.2's.
    V253,
}

fn read_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn hash(seq: u32, hashlog: u32) -> usize {
    (seq.wrapping_mul(2_654_435_761) >> (32 - hashlog)) as usize
}

/// `get_run`: where the run of `b[ip - 1]` that `b[rf..]` repeats ends, at
/// most `bound`. Like `match_end`, it returns the same position whatever
/// width it compares in.
fn run_end(b: &[u8], ip: usize, bound: usize, rf: usize) -> usize {
    let x = b[ip - 1];
    let wide = u128::from_ne_bytes([x; 16]);
    let n = bound.saturating_sub(ip);
    let (words, tail) = b[rf..rf + n].as_chunks::<16>();
    let mut at = ip;
    for w in words {
        let d = u128::from_le_bytes(*w) ^ wide;
        if d != 0 {
            return at + d.trailing_zeros() as usize / 8;
        }
        at += 16;
    }
    at + tail.iter().take_while(|&&c| c == x).count()
}

/// `get_match`: one past the first byte where `b[ip..]` and `b[rf..]`
/// differ, at most `bound`. A word compare finds the same byte; whichever
/// width C compares in, it returns the same position.
fn match_end(b: &[u8], ip: usize, bound: usize, rf: usize) -> usize {
    let n = bound.saturating_sub(ip);
    let (here, there) = (&b[ip..ip + n], &b[rf..rf + n]);
    let mut at = 0;
    for (x, y) in here
        .as_chunks::<16>()
        .0
        .iter()
        .zip(there.as_chunks::<16>().0)
    {
        let d = u128::from_le_bytes(*x) ^ u128::from_le_bytes(*y);
        if d != 0 {
            return ip + at + d.trailing_zeros() as usize / 8 + 1;
        }
        at += 16;
    }
    match here[at..]
        .iter()
        .zip(&there[at..])
        .position(|(x, y)| x != y)
    {
        Some(p) => ip + at + p + 1,
        None => ip + n,
    }
}

/// `get_run_or_match`.
#[inline(always)]
fn extend(b: &[u8], ip: usize, bound: usize, rf: usize, run: bool) -> usize {
    if run {
        run_end(b, ip, bound, rf)
    } else {
        match_end(b, ip, bound, rf)
    }
}

/// `get_cratio`: the ratio the first `min(b.len(), 2^hashlog)` bytes of
/// `b` would compress to with matches of `shift` bytes or more, counted
/// without being written.
fn cratio(b: &[u8], htab: &mut [u32], hashlog: u32, shift: usize) -> f64 {
    let hashlen = 1usize << hashlog;
    let limit = b.len().min(hashlen);
    let bound = limit.saturating_sub(1);
    htab[..hashlen].fill(0);
    let mut ip = 0usize;
    let mut oc: i64 = 5;
    let mut copy = 4usize;
    // LITERAL2
    let literal = |ip: &mut usize, anchor: usize, oc: &mut i64, copy: &mut usize| {
        *ip = anchor + 1;
        *copy = (*copy + 1) % MAX_COPY;
        *oc += 1 + i64::from(*copy == 0);
    };
    while ip < limit.saturating_sub(12) {
        let anchor = ip;
        let seq = read_u32(b, ip);
        let hval = hash(seq, hashlog);
        let rf = htab[hval] as usize;
        let distance = anchor - rf;
        htab[hval] = anchor as u32;
        if distance == 0 || distance >= MAX_FARDISTANCE || read_u32(b, rf) != read_u32(b, ip) {
            literal(&mut ip, anchor, &mut oc, &mut copy);
            continue;
        }
        let distance = distance - 1;
        ip = extend(b, anchor + 4, bound, rf + 4, distance == 0) - shift;
        let len = ip - anchor;
        if len < shift {
            literal(&mut ip, anchor, &mut oc, &mut copy);
            continue;
        }
        if copy == 0 {
            oc -= 1;
        }
        copy = 0;
        if len >= 7 {
            oc += ((len - 7) / 255) as i64 + 1;
        }
        oc += if distance < MAX_DISTANCE { 2 } else { 4 };
        htab[hash(read_u32(b, ip), hashlog)] = ip as u32;
        ip += 2;
        oc += 1;
    }
    ip as f64 / oc as f64
}

/// `blosclz_compress(clevel, input, length, output, maxout = output.len())`:
/// the stream's length, or 0 when it would not fit or the probe of the
/// input's tail promises too little. `htab` is the hash table's room.
pub(super) fn compress<B: Byte>(
    version: Version,
    clevel: u32,
    input: &[u8],
    output: &mut [B],
    htab: &mut Vec<u32>,
) -> usize {
    const HASHLOG: [u32; 10] = [0, 12, 13, 14, 14, 14, 14, 14, 14, 14];
    const MIN_CRATIO: [f64; 10] = [0.0, 2.0, 1.5, 1.2, 1.2, 1.2, 1.2, 1.15, 1.1, 1.0];
    // blosc_c never compresses at clevel 0: the chunk is stored.
    if clevel == 0 || clevel > 9 {
        return 0;
    }
    let clevel = clevel as usize;
    let hashlog = HASHLOG[clevel];
    htab.resize(1 << HASH_LOG, 0);
    let length = input.len();
    // 2.5.1 probes a quarter in a 4096-entry table, with 3-byte matches.
    let (maxlen, probe_log, probe_shift) = match version {
        Version::V251 { .. } => (length / 4, 12, 3),
        Version::V253 => match clevel {
            1 => (length / 8, hashlog, 4),
            2 | 3 => (length / 4, hashlog, 4),
            4..=6 => (length / 2, hashlog, 4),
            _ => (length, hashlog, 4),
        },
    };
    let ratio = cratio(&input[length - maxlen..], htab, probe_log, probe_shift);
    if ratio < MIN_CRATIO[clevel] {
        return 0;
    }
    let shift = match version {
        Version::V251 { split } if !split || ratio < 4.0 => 3,
        _ => 4,
    };
    let maxout = output.len();
    if length < 16 || maxout < 66 {
        return 0;
    }
    htab[..1 << hashlog].fill(0);
    let ip_bound = length - 1;
    let op_limit = maxout;
    let mut op = 0usize;
    output[0] = B::of((MAX_COPY - 1) as u8);
    B::copy_in(&mut output[1..5], &input[..4]);
    op += 5;
    let mut ip = 4usize;
    let mut copy = 4usize;
    while ip < length - 12 {
        let anchor = ip;
        // `rf < anchor` is C's `distance != 0`, and makes the check on
        // `seen` bound both reads
        let seen = &input[..ip + 4];
        let seq = read_u32(seen, ip);
        let hval = hash(seq, hashlog);
        let rf = htab[hval] as usize;
        htab[hval] = anchor as u32;
        let mut distance = anchor.wrapping_sub(rf);
        let mut matched = rf < anchor && distance < MAX_FARDISTANCE && read_u32(seen, rf) == seq;
        let mut len = 0;
        if matched {
            distance -= 1;
            ip = extend(input, anchor + 4, ip_bound, rf + 4, distance == 0) - shift;
            len = ip - anchor;
            matched = len >= shift && (len > 5 || distance < MAX_DISTANCE);
        }
        if !matched {
            // LITERAL
            if op + 2 > op_limit {
                return 0;
            }
            output[op] = B::of(input[anchor]);
            op += 1;
            ip = anchor + 1;
            copy += 1;
            if copy == MAX_COPY {
                copy = 0;
                output[op] = B::of((MAX_COPY - 1) as u8);
                op += 1;
            }
            continue;
        }
        if copy > 0 {
            output[op - copy - 1] = B::of((copy - 1) as u8);
        } else {
            op -= 1;
        }
        copy = 0;
        let far = distance >= MAX_DISTANCE;
        let distance = if far {
            distance - MAX_DISTANCE
        } else {
            distance
        };
        let code = if far { 31 } else { (distance >> 8) as u8 };
        if len < 7 {
            // MATCH_SHORT, MATCH_SHORT_FAR
            let need = if far { 4 } else { 2 };
            if op + need > op_limit {
                return 0;
            }
            output[op] = B::of(((len << 5) as u8).wrapping_add(code));
            op += 1;
        } else {
            // MATCH_LONG, MATCH_LONG_FAR
            if op + 1 > op_limit {
                return 0;
            }
            output[op] = B::of((7 << 5) + code);
            op += 1;
            len -= 7;
            while len >= 255 {
                if op + 1 > op_limit {
                    return 0;
                }
                output[op] = B::of(255);
                op += 1;
                len -= 255;
            }
            if op + if far { 4 } else { 2 } > op_limit {
                return 0;
            }
            output[op] = B::of(len as u8);
            op += 1;
        }
        if far {
            output[op] = B::of(255);
            output[op + 1] = B::of((distance >> 8) as u8);
            output[op + 2] = B::of(distance as u8);
            op += 3;
        } else {
            output[op] = B::of(distance as u8);
            op += 1;
        }
        // the hash at the match boundary; at clevel 9 the next position's
        // too, of the same word shifted, not the bytes there
        let seq = read_u32(input, ip);
        htab[hash(seq, hashlog)] = ip as u32;
        ip += 1;
        if clevel == 9 {
            htab[hash(seq >> 8, hashlog)] = ip as u32;
        }
        ip += 1;
        if op + 1 > op_limit {
            return 0;
        }
        output[op] = B::of((MAX_COPY - 1) as u8);
        op += 1;
    }
    while ip <= ip_bound {
        if op + 2 > op_limit {
            return 0;
        }
        output[op] = B::of(input[ip]);
        op += 1;
        ip += 1;
        copy += 1;
        if copy == MAX_COPY {
            copy = 0;
            output[op] = B::of((MAX_COPY - 1) as u8);
            op += 1;
        }
    }
    if copy > 0 {
        output[op - copy - 1] = B::of((copy - 1) as u8);
    } else {
        op -= 1;
    }
    // SAFETY: byte 0 is the first stored to.
    let head = unsafe { B::written(&output[..1]) }[0];
    output[0] = B::of(head | 1 << 5);
    op
}
