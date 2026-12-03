#!/usr/bin/env python3
"""Generate the fixture of `tests/vds_memory_type.rs`: virtual datasets read
into a memory type other than their own. libhdf5 converts each source
element once, straight to the memory type (H5D__virtual_read_one_src,
H5Dvirtual.c:3298 at eeba6ab8), and the fill value of what no mapping places
from the virtual type to the memory type (H5D__virtual_read).

  vds_memory_type.h5 (made by libhdf5):
    src_f64, src_vaxd, src_i64     sources
    vaxd_as_f32                    IEEE f32 over src_vaxd
    f64_as_vaxf                    VAX F over src_f64
    f64_as_f32                     IEEE f32 over src_f64
    f64_as_f32_as_f64              IEEE f64 over the virtual f64_as_f32
    f64_as_vaxf_fill               VAX F over src_f64 and FILL_MORE elements
                                   of fill value FILL
    i64_as_i32                     i32 over src_i64
    ref_<name>_<mem>               what libhdf5 reads from <name> into <mem>,
                                   one element per H5Dread, so that 1.14.6
                                   carries no state from one element to the
                                   next (H5Tconv_float.c:70 at hdf5_1.14.6)

Regenerate:  python3 gen_vds_memory_type.py  (from this dir); check another
libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import random
import struct
import sys

import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t

NAME = "vds_memory_type.h5"
PRE = h5t.STD_I32LE.encode()[:2]
FILL = 0.1
FILL_MORE = 3


def vax(size, sign, epos, esize, msize, ebias):
    m = bytes([0x11, 0x61, sign, 0, size, 0, 0, 0, 0, 0, size * 8, 0, epos, esize, 0, msize])
    return h5t.decode(PRE + m + ebias.to_bytes(4, "little"))


VAXF = vax(4, 31, 23, 8, 23, 0x81)
VAXD = vax(8, 63, 55, 8, 55, 0x81)
MEM = {"f64": (h5t.NATIVE_DOUBLE, "<f8"), "f32": (h5t.NATIVE_FLOAT, "<f4"),
       "i64": (h5t.NATIVE_INT64, "<i8"), "i32": (h5t.NATIVE_INT32, "<i4")}
READS = {
    "vaxd_as_f32": ["f64", "f32"],
    "f64_as_vaxf": ["f64", "f32"],
    "f64_as_f32": ["f64", "f32"],
    "f64_as_f32_as_f64": ["f64"],
    "f64_as_vaxf_fill": ["f64"],
    "i64_as_i32": ["i64", "i32"],
}


def f64_values():
    rnd = random.Random(64)
    out = [0.0, -0.0, 1.1, 1e300, -1e-310, 5e38, -3.0e-39, float("inf"), float("-inf"),
           1.0 + 2.0 ** -30, 2.0 ** -130]
    while len(out) < 96:
        v = struct.unpack("<d", struct.pack("<Q", rnd.getrandbits(64)))[0]
        if np.isfinite(v):
            out.append(v)
    return np.array(out, "<f8")


def vaxd_words():
    rnd = random.Random(55)
    bits = [0, 1 << 63]
    for e in (1, 2, 64, 128, 129, 200, 254, 255):
        for m in (0, 1, (1 << 55) - 1, rnd.getrandbits(55)):
            for s in (0, 1):
                bits.append((s << 63) | (e << 55) | m)
    while len(bits) < 96:
        bits.append(rnd.getrandbits(64))
    out = b""
    for b in bits:
        le = b.to_bytes(8, "little")
        out += b"".join(reversed([le[i:i + 2] for i in range(0, 8, 2)]))
    return np.frombuffer(out, "<u8")


I64 = np.array([0, 1, -1, 7, -12345, 2 ** 31, -2 ** 31 - 1, 2 ** 40, -2 ** 40,
                2 ** 63 - 1, -2 ** 63, 32767, -32768], "<i8")


def virtual(f, name, vtype, src, n, total=None, fill=None):
    total = n if total is None else total
    dcpl = h5p.create(h5p.DATASET_CREATE)
    vspace = h5s.create_simple((total,))
    vspace.select_hyperslab((0,), (n,))
    dcpl.set_virtual(vspace, b".", src.encode(), h5s.create_simple((n,)))
    if fill is not None:
        dcpl.set_fill_value(np.array([fill], "<f8"))
    h5d.create(f.id, name.encode(), vtype, h5s.create_simple((total,)), dcpl=dcpl)


def elementwise(d, mem):
    mtype, dtype = MEM[mem]
    n = d.get_space().get_simple_extent_npoints()
    out, one = np.zeros(n, dtype), np.zeros(1, dtype)
    mspace = h5s.create_simple((1,))
    for i in range(n):
        fspace = d.get_space()
        fspace.select_hyperslab((i,), (1,))
        d.read(mspace, fspace, one, mtype=mtype)
        out[i] = one[0]
    return out


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        f.create_dataset("src_f64", data=f64_values())
        d = h5d.create(f.id, b"src_vaxd", VAXD, h5s.create_simple((96,)))
        d.write(h5s.ALL, h5s.ALL, vaxd_words(), mtype=VAXD)
        f.create_dataset("src_i64", data=I64)
        virtual(f, "vaxd_as_f32", h5t.IEEE_F32LE, "src_vaxd", 96)
        virtual(f, "f64_as_vaxf", VAXF, "src_f64", 96)
        virtual(f, "f64_as_f32", h5t.IEEE_F32LE, "src_f64", 96)
        virtual(f, "f64_as_f32_as_f64", h5t.IEEE_F64LE, "f64_as_f32", 96)
        virtual(f, "f64_as_vaxf_fill", VAXF, "src_f64", 96, 96 + FILL_MORE, FILL)
        virtual(f, "i64_as_i32", h5t.STD_I32LE, "src_i64", len(I64))
        f.flush()
        for name, mems in READS.items():
            for mem in mems:
                f.create_dataset("ref_%s_%s" % (name, mem),
                                 data=elementwise(h5d.open(f.id, name.encode()), mem))


def check(path):
    with h5py.File(path, "r") as f:
        for name, mems in READS.items():
            for mem in mems:
                got = elementwise(h5d.open(f.id, name.encode()), mem)
                want = f["ref_%s_%s" % (name, mem)][...]
                assert got.tobytes() == want.tobytes(), (h5py.version.hdf5_version, name, mem)


if sys.argv[1:2] != ["check"]:
    build()
check(NAME)
