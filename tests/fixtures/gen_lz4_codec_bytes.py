#!/usr/bin/env python3
"""Generate `lz4_codec_bytes.h5`: datasets hdf5plugin 6.0.0's LZ4 filter
(`LZ4(nbytes)`) and bitshuffle filter (`Bitshuffle(nelems, cname="lz4")`)
compressed, both with lz4 1.10.0's LZ4_compress_default.

LZ4 blocks are one whole chunk past 64 KiB (lz4's u32 table), 4 KiB blocks
ending short (its u16 table), blocks either side of the 65547-byte switch
between the two, noise stored raw, and a chunk under 13 bytes, which lz4
leaves as literals. Bitshuffle blocks are its default, 16 elements with
the leftover kept raw, a 2-D image, and one block past 64 KiB.

  ~/micromamba/envs/tomo/bin/python -I tests/fixtures/gen_lz4_codec_bytes.py tests/fixtures/lz4_codec_bytes.h5
"""
import sys

import h5py
import hdf5plugin
import numpy as np


def datasets():
    """(name, data, chunks, compression)"""
    rng = np.random.default_rng(20261204)
    words = [b"alpha", b"beta", b"gamma", b"delta", b"pixel", b"frame", b"x"]
    text = np.frombuffer(b" ".join(rng.choice(words, 25000))[:100000], "u1")
    walk = (np.cumsum(rng.choice([-1] + [0] * 30 + [1], 50000)) + 1000).astype("<i4")
    noise = rng.integers(0, 256, 10000, dtype="u1")
    img = rng.poisson(np.add.outer(np.arange(100), np.arange(120)) % 50 + 10).astype("<u2")
    sine = np.sin(np.arange(4000) / 50.0)
    lz4 = hdf5plugin.LZ4
    yield "lz4_text_whole", text, (100000,), lz4()
    yield "lz4_text_4k", text, (100000,), lz4(nbytes=4096)
    yield "lz4_text_65546", text, (100000,), lz4(nbytes=65546)
    yield "lz4_text_65547", text, (100000,), lz4(nbytes=65547)
    yield "lz4_walk", walk, (20000,), lz4()
    yield "lz4_noise_4k", noise, (10000,), lz4(nbytes=4096)
    yield "lz4_tiny", np.arange(10, dtype="u1"), (10,), lz4()
    bs = hdf5plugin.Bitshuffle
    yield "bslz4_walk", walk[:5000], (3000,), bs(cname="lz4")
    yield "bslz4_blocks16", walk[:100], (37,), bs(nelems=16, cname="lz4")
    yield "bslz4_img", img, (50, 120), bs(cname="lz4")
    yield "bslz4_sine", sine, (4000,), bs(cname="lz4")
    yield "bslz4_big_block", text, (100000,), bs(nelems=80000, cname="lz4")


def main(path):
    with h5py.File(path, "w", libver="latest") as f:
        for name, data, chunks, comp in datasets():
            d = f.create_dataset(name, data=data, chunks=chunks, compression=comp)
            assert d[()].tobytes() == data.tobytes(), name


main(sys.argv[1])
