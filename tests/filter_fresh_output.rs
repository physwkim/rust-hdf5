//! Filters write their outputs into fresh, unzeroed room and must return
//! only bytes they stored. Run under
//! `MIRIFLAGS=-Zmiri-recursive-validation cargo miri test --test filter_fresh_output`,
//! where a view of an unstored byte as `u8` is undefined behaviour.

use rust_hdf5::format::messages::filter::{
    apply_filters, reverse_filters_masked_bounded, Filter, FilterPipeline,
};

fn pipeline(id: u16, cd: &[u32]) -> FilterPipeline {
    FilterPipeline {
        filters: vec![Filter {
            id,
            flags: 0,
            cd_values: cd.to_vec(),
            name: None,
        }],
    }
}

/// Reads every byte of `b`.
fn touch(b: &[u8]) {
    std::hint::black_box(b.iter().fold(0u8, |a, &x| a ^ x));
}

fn roundtrip(p: &FilterPipeline, d: &[u8]) -> Vec<u8> {
    let c = apply_filters(p, d).unwrap();
    touch(&c);
    let back = reverse_filters_masked_bounded(p, &c, 0, d.len()).unwrap();
    assert_eq!(back, d);
    c
}

#[test]
fn shuffle_returns_stored_bytes() {
    let d: Vec<u8> = (0..70).map(|i| ((i / 7) as u8).wrapping_mul(3)).collect();
    roundtrip(&pipeline(2, &[4]), &d);
}

#[cfg(feature = "blosc")]
#[test]
fn blosc_lz4hc_returns_stored_bytes() {
    let d: Vec<u8> = (0..6000).map(|i| ((i / 7) as u8).wrapping_mul(3)).collect();
    for shuffle in [0, 1, 2] {
        roundtrip(&pipeline(32001, &[2, 2, 4, 6000, 1, shuffle, 2]), &d);
    }
    for filter in [0, 1, 2, 3] {
        roundtrip(&pipeline(32026, &[1, 0, 4, 6000, 1, filter, 2]), &d);
    }
}

// Deflate is left out: zlib-rs 0.6.9 itself views its uninitialized
// window as `&mut [u8]`, which this Miri flag reports inside zlib-rs.
#[cfg(all(
    feature = "blosc",
    feature = "lz4",
    feature = "bzip2",
    feature = "zstd"
))]
#[test]
fn corrupt_streams_return_stored_bytes() {
    let d: Vec<u8> = (0..600usize)
        .map(|i| (i % 50) as u8 ^ if i % 211 == 0 { 0x40 } else { 0 })
        .collect();
    let mut pipelines = vec![
        pipeline(307, &[9]),
        pipeline(32015, &[3]),
        pipeline(32004, &[0]),
        pipeline(32008, &[0, 3, 4, 0, 2]),
        pipeline(32008, &[0, 3, 4, 0, 0]),
    ];
    for codec in [0, 1, 2, 3, 5] {
        pipelines.push(pipeline(32001, &[2, 2, 4, 600, 5, 1, codec]));
    }
    for codec in [0, 1, 2, 5] {
        pipelines.push(pipeline(32026, &[1, 0, 4, 600, 5, 1, codec]));
    }
    let mut x = 0x1234_5678u32;
    for p in &pipelines {
        // Blosc1 BloscLZ does not shrink this input and refuses to grow it.
        let Ok(c) = apply_filters(p, &d) else {
            continue;
        };
        let mut cases: Vec<Vec<u8>> = (0..c.len().min(40)).map(|l| c[..l].to_vec()).collect();
        for l in [c.len() - 1, c.len() / 2, c.len() * 3 / 4] {
            cases.push(c[..l].to_vec());
        }
        for _ in 0..8 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let mut m = c.clone();
            m[x as usize % c.len()] ^= (x >> 24) as u8 | 1;
            cases.push(m);
        }
        for m in &cases {
            if let Ok(b) = reverse_filters_masked_bounded(p, m, 0, d.len()) {
                touch(&b);
            }
        }
    }
}
