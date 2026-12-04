#!/usr/bin/env python3
"""Generate the chunked fixture of `tests/read_into_padded.rs`: a compound
with a gap, of which one chunk of two is written and whose fill time is
never, so that H5Dread leaves the caller's buffer as it was where the
missing chunk lies (H5D__chunk_read, H5Dchunk.c at eeba6ab8).

  read_into_padded.h5 (made by libhdf5):
    sparse         XY[8], chunks of 4, fill time never, elements [0, 4)
                   written: x i32le @0, y f64le @8, size 16, padding 0xaa
    caller_sparse  u8: sparse as libhdf5 reads it in its own datatype into
                   a buffer of 0x77

Every H5Dread and H5Dwrite is called through ctypes, past h5py's compound
proxy, so that every result is libhdf5's.

Regenerate:  python3 gen_read_into_padded.py  (from this dir); check
another libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import ctypes
import re
import struct
import sys

import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t

NAME = "read_into_padded.h5"


def libhdf5():
    """The libhdf5 h5py runs on."""
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps
                    if re.search(r"/libhdf5(-[0-9a-f]+)?\.so", line))
    lib = ctypes.CDLL(path)
    for fn in (lib.H5Dread, lib.H5Dwrite):
        fn.argtypes = [ctypes.c_int64] * 5 + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
    return lib


H5 = libhdf5()


def xy():
    t = h5t.create(h5t.COMPOUND, 16)
    t.insert(b"x", 0, h5t.STD_I32LE)
    t.insert(b"y", 8, h5t.IEEE_F64LE)
    return t


def read(ds, mtype, byte=0x77):
    out = np.full(int(np.prod(ds.shape)) * mtype.get_size(), byte, np.uint8)
    assert H5.H5Dread(ds.id, mtype.id, 0, 0, 0, out.ctypes.data) >= 0
    return out


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_chunk((4,))
        dcpl.set_fill_time(h5d.FILL_TIME_NEVER)
        mtype = xy()
        ds = h5d.create(f.id, b"sparse", mtype, h5s.create_simple((8,)), dcpl=dcpl)
        image = b"".join(struct.pack("<i", 5 - 3 * i) + b"\xaa" * 4
                         + struct.pack("<d", 0.25 * i - 1.5) for i in range(4))
        buf = np.frombuffer(image, np.uint8).copy()
        fspace = ds.get_space()
        fspace.select_hyperslab((0,), (4,))
        mspace = h5s.create_simple((4,))
        assert H5.H5Dwrite(ds.id, mtype.id, mspace.id, fspace.id, 0, buf.ctypes.data) >= 0
        f.flush()
        f.create_dataset("caller_sparse", data=read(ds, mtype))


def check():
    with h5py.File(NAME, "r") as f:
        mtype = xy()
        got = read(h5d.open(f.id, b"sparse"), mtype)
        want = f["caller_sparse"][...]
        assert (got == want).all(), (h5py.version.hdf5_version, got, want)
        assert (want[64:] == 0x77).all(), want


if sys.argv[1:2] != ["check"]:
    build()
check()
