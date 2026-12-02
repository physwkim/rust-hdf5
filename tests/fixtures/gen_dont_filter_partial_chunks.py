#!/usr/bin/env python3
"""Generate the fixture of `tests/dont_filter_partial_chunks.rs`: datasets
created with H5Pset_chunk_opts(H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS), so each
partial edge chunk is stored raw under a recorded mask of 0.

  dont_filter_partial.h5 : int32 arange(70) as 10x7 in 4x3 chunks, shuffle +
                           deflate + fletcher32, layout flags 0x01, under a
                           fixed array ("fa", maxshape (12, 9)), an
                           extensible array ("ea", maxshape (None, 7)) and a
                           v2 B-tree ("bt2", maxshape (None, None)); "single"
                           is 4x3 in one chunk (flags 0x03), never partial;
                           "vlen" is ten strings in chunks of 4 under an
                           extensible array, deflate.

h5py has no set_chunk_opts, so it is called through ctypes on the libhdf5
h5py itself loaded.

Regenerate with:  python3 gen_dont_filter_partial_chunks.py  (from this dir)
"""
import ctypes

import h5py
import numpy as np

H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS = 0x0002


def libhdf5():
    path = next(line.split()[-1] for line in open("/proc/self/maps")
                if "libhdf5" in line and "libhdf5_hl" not in line)
    lib = ctypes.CDLL(path)
    lib.H5Pset_chunk_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
    return lib


def create(f, name, data, maxshape, chunks, tid=h5py.h5t.STD_I32LE, checked=True):
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_chunk(chunks)
    if checked:
        dcpl.set_shuffle()
    dcpl.set_deflate(6)
    if checked:
        dcpl.set_fletcher32()
    assert LIB.H5Pset_chunk_opts(dcpl.id, H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS) >= 0
    space = h5py.h5s.create_simple(data.shape, maxshape)
    dsid = h5py.h5d.create(f.id, name.encode(), tid, space, dcpl=dcpl)
    h5py.Dataset(dsid)[...] = data


LIB = libhdf5()
DATA = np.arange(70, dtype="<i4").reshape(10, 7)
STRINGS = np.array([f"s{i}" for i in range(10)], dtype=object)
U = h5py.h5s.UNLIMITED

with h5py.File("dont_filter_partial.h5", "w") as f:
    create(f, "fa", DATA, (12, 9), (4, 3))
    create(f, "ea", DATA, (U, 7), (4, 3))
    create(f, "bt2", DATA, (U, U), (4, 3))
    create(f, "single", DATA[:4, :3].copy(), (4, 3), (4, 3))
    vlen = h5py.h5t.py_create(h5py.string_dtype(), logical=True)
    create(f, "vlen", STRINGS, (U,), (4,), tid=vlen, checked=False)

# Each edge chunk is stored raw at the chunk's 48 bytes under mask 0; each
# interior chunk is filtered.
with h5py.File("dont_filter_partial.h5", "r") as f:
    for name in ["fa", "ea", "bt2"]:
        ds = f[name]
        assert ds[...].tolist() == DATA.tolist()
        for i in range(ds.id.get_num_chunks()):
            c = ds.id.get_chunk_info(i)
            r, k = c.chunk_offset
            tile = np.zeros((4, 3), "<i4")
            part = DATA[r:r + 4, k:k + 3]
            tile[:part.shape[0], :part.shape[1]] = part
            mask, raw = ds.id.read_direct_chunk(c.chunk_offset)
            assert mask == 0, (name, c)
            assert (raw == tile.tobytes()) == (r + 4 > 10 or k + 3 > 7), (name, c)
    assert f["single"][...].tolist() == DATA[:4, :3].tolist()
    assert [s.decode() for s in f["vlen"][...]] == list(STRINGS)
    sizes = [f["vlen"].id.get_chunk_info(i).size for i in range(3)]
    assert sizes[2] == 64 and sizes[0] != 64, sizes
