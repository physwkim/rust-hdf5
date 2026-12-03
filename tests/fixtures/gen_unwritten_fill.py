#!/usr/bin/env python3
"""Generate the fixture of `tests/unwritten_fill.rs`: datasets with storage
nothing was written to, read by libhdf5, which writes the fill value there
unless the fill time is H5D_FILL_TIME_NEVER, or H5D_FILL_TIME_IFSET with no
fill value defined; then it leaves the buffer as it held it
(H5Dchunk.c:2927-2930, H5Dio.c:263-268 at eeba6ab8): the caller's bytes, or
zeros in a zeroed buffer.

  unwritten_fill.h5 (made by libhdf5), every dataset i32[6]:
    ch_never        chunks of 2, fill 5, time never; [2, 4) written 1 2
    ch_ifset_undef  chunks of 2, fill undefined, time ifset; the same written
    ch_gzip_never   ch_never deflated
    ch_ifset_user   chunks of 2, fill 5, time ifset; the same written
    single_never    one chunk of 6 (single-chunk index), fill 5, time never,
                    nothing written
    ct_never        contiguous, allocated late, fill 5, time never, nothing
                    written
    implicit_never  chunks of 2 allocated early (implicit index), fill 5,
                    time never; [2, 4) written 1 2
    caller_<D>      u8: the image of <D> as libhdf5 reads all of it into a
                    buffer of 0x77 bytes
    slice_<D>       u8: the same of elements [1, 5)
    zeroed_<D>, zslice_<D>  u8: the same two reads into a zeroed buffer

Every H5Dread is called through ctypes, so that every result is libhdf5's.

Regenerate:  python3 gen_unwritten_fill.py  (from this dir); check another
libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import ctypes
import re
import sys

import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t

NAME = "unwritten_fill.h5"
I32 = h5t.STD_I32LE


def libhdf5():
    """The libhdf5 h5py runs on."""
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps
                    if re.search(r"/libhdf5(-[0-9a-f]+)?\.so", line))
    lib = ctypes.CDLL(path)
    lib.H5Dread.argtypes = [ctypes.c_int64] * 5 + [ctypes.c_void_p]
    lib.H5Dread.restype = ctypes.c_int
    lib.H5Pset_fill_value.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.H5Pset_fill_value.restype = ctypes.c_int
    return lib


H5 = libhdf5()
NEVER, IFSET = h5d.FILL_TIME_NEVER, h5d.FILL_TIME_IFSET
# name: (chunk, fill, fill time, deflate, alloc time, written)
DATASETS = {
    "ch_never": ((2,), 5, NEVER, False, None, True),
    "ch_ifset_undef": ((2,), None, IFSET, False, None, True),
    "ch_gzip_never": ((2,), 5, NEVER, True, None, True),
    "ch_ifset_user": ((2,), 5, IFSET, False, None, True),
    "single_never": ((6,), 5, NEVER, False, None, False),
    "ct_never": (None, 5, NEVER, False, h5d.ALLOC_TIME_LATE, False),
    "implicit_never": ((2,), 5, NEVER, False, h5d.ALLOC_TIME_EARLY, True),
}


def read(ds, starts=None, counts=None, byte=0x77):
    """`ds`, or its hyperslab, as libhdf5 reads it into a buffer of `byte`."""
    if starts is None:
        n = int(np.prod(ds.shape))
        mspace = fspace = 0
    else:
        n = int(np.prod(counts))
        fs = ds.get_space()
        fs.select_hyperslab(starts, counts)
        ms = h5s.create_simple(counts)
        mspace, fspace = ms.id, fs.id
    out = np.full(n * 4, byte, np.uint8)
    assert H5.H5Dread(ds.id, I32.id, mspace, fspace, 0, out.ctypes.data) >= 0
    return out


def reads(ds):
    """The four reads of `ds`, by dataset name prefix."""
    return (("caller_", read(ds)), ("slice_", read(ds, (1,), (4,))),
            ("zeroed_", read(ds, byte=0)), ("zslice_", read(ds, (1,), (4,), byte=0)))


def create(f, name, chunk, fill, time, deflate, alloc, written):
    dcpl = h5p.create(h5p.DATASET_CREATE)
    if chunk is not None:
        dcpl.set_chunk(chunk)
    if deflate:
        dcpl.set_deflate(4)
    if alloc is not None:
        dcpl.set_alloc_time(alloc)
    if fill is None:
        assert H5.H5Pset_fill_value(dcpl.id, I32.id, None) >= 0
    else:
        dcpl.set_fill_value(np.array(fill, "<i4"))
    dcpl.set_fill_time(time)
    ds = h5d.create(f.id, name.encode(), I32, h5s.create_simple((6,)), dcpl=dcpl)
    if written:
        fs = ds.get_space()
        fs.select_hyperslab((2,), (2,))
        ds.write(h5s.create_simple((2,)), fs, np.array([1, 2], "<i4"))


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        for name, spec in DATASETS.items():
            create(f, name, *spec)
        f.flush()
        for name in DATASETS:
            for prefix, got in reads(h5d.open(f.id, name.encode())):
                f.create_dataset(prefix + name, data=got)


def check():
    with h5py.File(NAME, "r") as f:
        for name in DATASETS:
            for prefix, got in reads(h5d.open(f.id, name.encode())):
                want = f[prefix + name][...]
                assert (got == want).all(), (h5py.version.hdf5_version, prefix + name, got, want)


if sys.argv[1:2] != ["check"]:
    build()
check()
