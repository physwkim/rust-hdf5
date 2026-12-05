#![cfg(feature = "blosc")]

use rust_hdf5::{BloscCompressCtx, BloscCompressor, BloscShuffle};

/// `input` of `fixtures/gen_blosc_lz4hc_noisy.c`.
fn input(typesize: usize, nbytes: usize) -> Vec<u8> {
    let mut x = 0x9E37_79B9u32 ^ typesize as u32;
    let mut out = vec![0; nbytes];
    for (i, element) in out.chunks_exact_mut(typesize).enumerate() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let v = (i * 7 / 10 + 1000) as u64 + u64::from(x % 40);
        for (k, b) in element.iter_mut().enumerate().take(8) {
            *b = (v >> (8 * k)) as u8;
        }
    }
    out
}

/// Every frame of `fixtures/blosc_lz4hc_noisy.bin`
/// (`fixtures/gen_blosc_lz4hc_noisy.c`) is what hdf5plugin's c-blosc
/// 1.21.6, built against lz4 1.10.0, writes for a noisy byte-shuffled input
/// at lz4hc clevels 1 to 9, and the crate writes the same bytes. lz4 1.10.0
/// runs clevels 1 and 2 as LZ4MID (lz4hc.c:92-95), where the lz4 1.9.4
/// c-blosc bundles runs its hash chain (lz4hc.c:817-820), so those frames
/// differ from a c-blosc built on its own.
#[test]
fn lz4hc_compresses_noisy_shuffled_input_as_hdf5plugin_does() {
    let fixture = std::fs::read("tests/fixtures/blosc_lz4hc_noisy.bin").unwrap();
    let mut rest = &fixture[..];
    let mut records = 0;
    while !rest.is_empty() {
        let field = |at: usize| usize::from(u16::from_le_bytes([rest[at], rest[at + 1]]));
        let (clevel, typesize) = (rest[0], usize::from(rest[1]));
        let (blocksize, nbytes, len) = (field(2), field(4), field(6));
        let theirs = &rest[8..8 + len];
        let ours = BloscCompressCtx {
            clevel: clevel.into(),
            shuffle: BloscShuffle::Byte,
            typesize,
            compressor: BloscCompressor::Lz4Hc,
            blocksize,
            numinternalthreads: 1,
        }
        .compress(&input(typesize, nbytes), nbytes + 16)
        .unwrap();
        assert!(
            ours == theirs,
            "clevel {clevel}, typesize {typesize}, blocksize {blocksize}: {} bytes, C {len}",
            ours.len()
        );
        rest = &rest[8 + len..];
        records += 1;
    }
    assert_eq!(records, 63);
}
