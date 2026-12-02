#!/usr/bin/env python3
"""Generate the fixture of `tests/vax_float.rs`'s typed writes: the words
libhdf5 1.14.6 stores when it converts native floats to H5T_VAX_F32 and
H5T_VAX_F64 (H5T__conv_f_f, H5Tconv_float.c:580-594 at hdf5_1.14.6).

  vax_float_write.h5 (libver latest):
    "in4", "in8"        the IEEE inputs IN4 / IN8, little-endian.
    "conv4", "conv8"    VAX datasets H5Dwrite filled from "in4" / "in8"
                        given as H5T_NATIVE_FLOAT / H5T_NATIVE_DOUBLE.
    "fill4", "fill8"    VAX datasets of FILL_N elements, allocated early and
                        never written, whose fill value FILL was set as a
                        native float / double.

libhdf5 2.0 reorders only the first half of each value it converts to VAX
(H5Tconv_float.c:615-631 at eeba6ab8: tsize is half the size), so the
fixture must come from 1.14.x; checked under 2.0, the script asserts that
2.0 stores exactly those words with that half-reorder applied.

h5py has no VAX type of its own; the types are H5Tdecode'd from the
datatype messages H5T_VAX_F32 and H5T_VAX_F64 encode to.

With paths after "check", each file's datasets "conv4", "conv8", "fill4",
"fill8" and "app4" (as "conv4") must read, as stored words, what the
fixture's do.

Regenerate with libhdf5 1.14.x:  python3 gen_vax_float_write.py  (from this
dir); check another libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import sys

import h5py
import numpy as np

NAME = "vax_float_write.h5"
PRE = h5py.h5t.STD_I32LE.encode()[:2]
F4 = bytes([0x31, 0x61, 0x1F, 0x00, 4, 0, 0, 0, 0, 0, 32, 0, 23, 8, 0, 23, 0x81, 0, 0, 0])
F8 = bytes([0x31, 0x61, 0x3F, 0x00, 8, 0, 0, 0, 0, 0, 64, 0, 52, 11, 0, 52, 0x01, 0x04, 0, 0])
VAX = {4: h5py.h5t.decode(PRE + F4), 8: h5py.h5t.decode(PRE + F8)}
NATIVE = {4: (h5py.h5t.NATIVE_FLOAT, "<f4"), 8: (h5py.h5t.NATIVE_DOUBLE, "<f8")}

# Values, zeros, infinities and a NaN; past VAX's largest value and its
# 2^127 / 2^1023 boundary; IEEE's smallest normal and subnormals.
IN4 = [1.0, -2.5, 0.15625, 3.0e30, 0.0, -0.0, np.inf, -np.inf, np.nan,
       3.4028235e38, 1.7014117e38, 1.7014118e38, 1.0e38, -1.0 / 3,
       1.1754944e-38, 2.9e-39, 1.0e-40, 1.0e-45, -1.0e-39]
IN8 = [1.0, -2.5, 0.15625, 3.0e30, 0.0, -0.0, np.inf, -np.inf, np.nan,
       1.7976931348623157e308, 8.98846567431158e307, 4.49423283715579e307,
       -1.0 / 3, 2.2250738585072014e-308, 1.0e-308, 5.0e-324, -1.0e-310]
FILL = 1.5
FILL_N = 4


def written(n, vals):
    """The stored words of vals converted to VAX[n] by this libhdf5."""
    mtype, dt = NATIVE[n]
    with h5py.File("vax_float_write_mem.h5", "w", driver="core", backing_store=False) as f:
        d = h5py.h5d.create(f.id, b"d", VAX[n], h5py.h5s.create_simple((len(vals),)))
        d.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array(vals, dtype=dt), mtype=mtype)
        out = np.zeros(len(vals), dtype="u%d" % n)
        d.read(h5py.h5s.ALL, h5py.h5s.ALL, out, mtype=VAX[n])
        return out.tobytes()


def filled(n, fid):
    """The words of FILL_N fill values FILL converted to VAX[n], in `fid`."""
    mtype, dt = NATIVE[n]
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    dcpl.set_fill_value(np.array(FILL, dtype=dt))
    name = b"fill%d" % n
    h5py.h5d.create(fid, name, VAX[n], h5py.h5s.create_simple((FILL_N,)), dcpl=dcpl)
    return name


def half_reordered(words, n):
    """1.14.6's stored words as 2.0 lays them out: it swaps only the words
    of the first half, which leaves a 4-byte value as the little-endian
    image of its bits."""
    out = bytearray()
    for i in range(0, len(words), n):
        w = [words[i + j:i + j + 2] for j in range(0, n, 2)]
        out += b"".join(reversed(w)) if n == 4 else w[2] + w[3] + w[1] + w[0]
    return bytes(out)


def build():
    with h5py.File(NAME, "w", libver="latest") as f:
        for n, vals in ((4, IN4), (8, IN8)):
            mtype, dt = NATIVE[n]
            f.create_dataset("in%d" % n, data=np.array(vals, dtype=dt))
            d = h5py.h5d.create(f.id, b"conv%d" % n, VAX[n],
                                h5py.h5s.create_simple((len(vals),)))
            d.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array(vals, dtype=dt), mtype=mtype)
            filled(n, f.id)


def stored(f, name, n):
    d = h5py.h5d.open(f.id, name)
    out = np.zeros(d.get_space().get_simple_extent_npoints(), dtype="u%d" % n)
    d.read(h5py.h5s.ALL, h5py.h5s.ALL, out, mtype=d.get_type())
    return out.tobytes()


def check():
    v2 = h5py.version.hdf5_version_tuple[0] >= 2
    with h5py.File(NAME, "r") as f:
        for n in (4, 8):
            want = stored(f, b"conv%d" % n, n)
            got = written(n, f["in%d" % n][...])
            assert got == (half_reordered(want, n) if v2 else want), (h5py.version.hdf5_version, n)
            with h5py.File("vax_float_write_mem.h5", "w", driver="core",
                           backing_store=False) as m:
                name = filled(n, m.id)
                got = stored(m, name, n)
            want = stored(f, b"fill%d" % n, n)
            assert got == (half_reordered(want, n) if v2 else want), (h5py.version.hdf5_version, n)


def check_made(path):
    with h5py.File(NAME, "r") as f, h5py.File(path, "r") as m:
        for name, like, n in (("conv4", "conv4", 4), ("conv8", "conv8", 8),
                              ("fill4", "fill4", 4), ("fill8", "fill8", 8),
                              ("app4", "conv4", 4)):
            got, want = stored(m, name.encode(), n), stored(f, like.encode(), n)
            assert got == want, (h5py.version.hdf5_version, path, name)


if sys.argv[1:2] != ["check"]:
    assert h5py.version.hdf5_version_tuple[:2] == (1, 14), "make the fixture with libhdf5 1.14"
    build()
check()
for made in sys.argv[2:]:
    check_made(made)
