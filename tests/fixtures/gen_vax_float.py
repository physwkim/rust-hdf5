#!/usr/bin/env python3
"""Generate the fixtures of `tests/vax_float.rs`: H5T_VAX_F32 and
H5T_VAX_F64 data, written as their stored VAX words, in version-1 and
version-2 object headers.

  vax_float_v1.h5 : libver earliest, version-1 headers.
  vax_float_v2.h5 : libver latest, version-2 headers.
    "f4", "f8"            VAX datasets of VALS.
    "host"                int32[2] with VAX attributes "f4", "f8" of VALS.
    "edge4", "edge8"      VAX datasets of the bit patterns EDGE4 / EDGE8
                          (zeros, the reserved exponent, an all-ones
                          exponent, the smallest exponents, carries).
    "edge4_as_f64", "edge4_as_f32", "edge8_as_f64"
                          IEEE datasets holding what libhdf5 reads "edge4"
                          and "edge8" as: its H5T__conv_f_f to the native
                          double and float.

h5py has no VAX type of its own; the types are H5Tdecode'd from the
datatype messages H5T_VAX_F32 and H5T_VAX_F64 encode to.

The check also confirms that H5Dcreate refuses a VAX dataset under nbit,
scaleoffset or szip for its byte order, and with a path
argument after "check" reads a file of VAX datasets "f4" and "f8" of VALS
made elsewhere.

Regenerate with:  python3 gen_vax_float.py  (from this dir);
check another libhdf5 against the files with an argument "check".
Requires h5py (libhdf5).
"""
import struct
import sys

import h5py
import numpy as np

PRE = h5py.h5t.STD_I32LE.encode()[:2]
F4 = bytes([0x31, 0x61, 0x1F, 0x00, 4, 0, 0, 0, 0, 0, 32, 0, 23, 8, 0, 23, 0x81, 0, 0, 0])
F8 = bytes([0x31, 0x61, 0x3F, 0x00, 8, 0, 0, 0, 0, 0, 64, 0, 52, 11, 0, 52, 0x01, 0x04, 0, 0])
VAX = {4: h5py.h5t.decode(PRE + F4), 8: h5py.h5t.decode(PRE + F8)}
NATIVE = {"f64": (h5py.h5t.NATIVE_DOUBLE, "<f8"), "f32": (h5py.h5t.NATIVE_FLOAT, "<f4")}

VALS = [1.0, -2.5, 0.15625, 3.0e30, 0.0, -0.0]
EDGE4 = [0x00000000, 0x80000000, 0x00000001, 0x007FFFFF, 0x00800000, 0x00800001,
         0x00C00000, 0x00FFFFFF, 0x01000000, 0x01000001, 0x017FFFFF, 0x01400001,
         0x40800000, 0xC1200000, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7F800001,
         0xFFFFFFFF, 0x12345678, 0x9ABCDEF0, 0x3F800001]
EDGE8 = [0, 1 << 63, 1, 3, (1 << 52) - 1, 1 << 52, (1 << 52) | 1, (1 << 53) | ((1 << 52) - 1),
         (2 << 52) | 1, (2 << 52) | 3, 0x4010000000000000, 0xC024000000000000,
         0x7FEFFFFFFFFFFFFF, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF0000000000001,
         0xFFFFFFFFFFFFFFFF, 0x123456789ABCDEF0, 0x0010000000000001, 0x0020000000000003]
FILES = {"vax_float_v1.h5": "earliest", "vax_float_v2.h5": "latest"}


def stored(bits, size):
    """The stored VAX words of a value whose fields are laid out as
    little-endian bits: 16-bit words, most significant first."""
    le = bits.to_bytes(size, "little")
    return b"".join(reversed([le[i:i + 2] for i in range(0, size, 2)]))


def value_bits(v, size):
    """A VAX value's fields as little-endian bits: IEEE's, biased two more."""
    pack, unpack, mantissa = ("<f", "<I", 23) if size == 4 else ("<d", "<Q", 52)
    b = struct.unpack(unpack, struct.pack(pack, v))[0]
    return b + (2 << mantissa) if b & ~(1 << (8 * size - 1)) else b


def image(bits, size):
    return np.frombuffer(b"".join(stored(b, size) for b in bits), dtype="u%d" % size)


def read_native(obj, n, mtype, dt, attr=False):
    buf = np.zeros(n, dtype=dt)
    if attr:
        obj.read(buf, mtype=mtype)
    else:
        obj.read(h5py.h5s.ALL, h5py.h5s.ALL, buf, mtype=mtype)
    return buf


def build():
    for out, libver in FILES.items():
        with h5py.File(out, "w", libver=libver) as f:
            host = f.create_dataset("host", data=np.arange(2, dtype="<i4"))
            for n, t in VAX.items():
                vals = image([value_bits(v, n) for v in VALS], n)
                sp = h5py.h5s.create_simple((len(VALS),))
                h5py.h5d.create(f.id, b"f%d" % n, t, sp).write(
                    h5py.h5s.ALL, h5py.h5s.ALL, vals, mtype=t)
                h5py.h5a.create(host.id, b"f%d" % n, t, sp).write(vals, mtype=t)
                edges = EDGE4 if n == 4 else EDGE8
                d = h5py.h5d.create(f.id, b"edge%d" % n, t, h5py.h5s.create_simple((len(edges),)))
                d.write(h5py.h5s.ALL, h5py.h5s.ALL, image(edges, n), mtype=t)
                for name, (mtype, dt) in NATIVE.items():
                    if n == 8 and name == "f32":
                        continue
                    f.create_dataset("edge%d_as_%s" % (n, name),
                                     data=read_native(d, len(edges), mtype, dt))


def refused():
    for n, filters in ((8, "nbit"), (4, "scaleoffset"), (4, "szip")):
        with h5py.File("vax_float_refused.h5", "w", driver="core", backing_store=False) as f:
            dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            dcpl.set_chunk((16,))
            if filters == "nbit":
                # What H5Pset_nbit appends (H5Pdcpl.c:3001); h5py has no set_nbit.
                dcpl.set_filter(h5py.h5z.FILTER_NBIT, h5py.h5z.FLAG_OPTIONAL, ())
            elif filters == "scaleoffset":
                dcpl.set_scaleoffset(h5py.h5z.SO_FLOAT_DSCALE, 2)
            else:
                dcpl.set_szip(h5py.h5z.SZIP_NN_OPTION_MASK, 8)
            try:
                h5py.h5d.create(f.id, b"d", VAX[n], h5py.h5s.create_simple((32,)), dcpl=dcpl)
            except Exception as e:
                assert "datatype endianness order" in str(e), (filters, e)
                continue
            raise SystemExit("%s took a VAX type" % filters)


def check_made(path):
    with h5py.File(path, "r") as f:
        for n in (4, 8):
            d = h5py.h5d.open(f.id, b"f%d" % n)
            assert d.get_type().get_order() == h5py.h5t.ORDER_VAX, (path, n)
            want = np.array(VALS, dtype="<f%d" % n).astype("<f8")
            got = read_native(d, len(VALS), *NATIVE["f64"])
            assert got.tobytes() == want.tobytes(), (h5py.version.hdf5_version, path, n, got)


def check():
    for out in FILES:
        with h5py.File(out, "r") as f:
            for n in (4, 8):
                want = np.array(VALS, dtype="<f%d" % n).astype("<f8")
                d = h5py.h5d.open(f.id, b"f%d" % n)
                a = h5py.h5a.open(f["host"].id, b"f%d" % n)
                for obj, attr in ((d, False), (a, True)):
                    got = read_native(obj, len(VALS), *NATIVE["f64"], attr=attr)
                    assert got.tobytes() == want.tobytes(), (h5py.version.hdf5_version, out, n, got)
                d = h5py.h5d.open(f.id, b"edge%d" % n)
                for name, (mtype, dt) in NATIVE.items():
                    if n == 8 and name == "f32":
                        continue
                    got = read_native(d, d.get_space().get_simple_extent_npoints(), mtype, dt)
                    want = f["edge%d_as_%s" % (n, name)][...]
                    assert got.tobytes() == want.tobytes(), (h5py.version.hdf5_version, out, n, name)


if sys.argv[1:2] != ["check"]:
    build()
check()
refused()
for made in sys.argv[2:]:
    check_made(made)
