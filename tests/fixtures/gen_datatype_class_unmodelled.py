#!/usr/bin/env python3
"""Generate the fixture of `tests/datatype_class_unmodelled.rs`: int32[4]
datasets (libver latest) each carrying compact attributes "x" then "good" =
int32 7, with the datatype of "x" patched to a time, complex or VAX type.

  datatype_class_unmodelled.h5, dataset = the datatype "x" is given:
    "complex_ok"       version 5, class 11, homogeneous rectangular, base f64.
    "complex_v4"       as complex_ok at version 4.
    "complex_hetero"   as complex_ok, homogeneous bit clear.
    "complex_polar"    as complex_ok, form 1.
    "complex_flagbit"  as complex_ok, flag bit 3 set.
    "complex_badbase"  as complex_ok, base datatype version 9.
    "time_ok"          version 1, class 2, precision 32.
    "time_short"       version 1, class 2, its 8-byte header only: the
                       attribute's datatype size field rewritten to 8 and
                       the rest of the message moved up.
    "vax_ok"           version 3, class 1, VAX order: H5T_VAX_F8.
    "vax_overlap"      as vax_ok, mantissa size 53, overlapping the exponent.
    "nested_ok"        version 3 compound of 8 bytes: "t" time_ok @0, "i"
                       int32 @4.
    "nested_overlap"   as nested_ok with "i" @2, overlapping "t".
  Each patched chunk is resealed.

Regenerate with:  python3 gen_datatype_class_unmodelled.py  (from this dir);
check another libhdf5 against the file with an argument "check".
Requires h5py (libhdf5).
"""
import os
import struct
import sys

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])

OUT = "datatype_class_unmodelled.h5"
F64 = bytes([0x11, 0x20, 0x3F, 0x00, 8, 0, 0, 0, 0, 0, 64, 0, 52, 11, 0, 52, 0xFF, 0x03, 0, 0])
COMPLEX = {
    "complex_ok": bytes([0x5B, 0x01, 0, 0, 16, 0, 0, 0]) + F64,
    "complex_v4": bytes([0x4B, 0x01, 0, 0, 16, 0, 0, 0]) + F64,
    "complex_hetero": bytes([0x5B, 0x00, 0, 0, 16, 0, 0, 0]) + F64,
    "complex_polar": bytes([0x5B, 0x03, 0, 0, 16, 0, 0, 0]) + F64,
    "complex_flagbit": bytes([0x5B, 0x09, 0, 0, 16, 0, 0, 0]) + F64,
    "complex_badbase": bytes([0x5B, 0x01, 0, 0, 16, 0, 0, 0, 0x91]) + F64[1:],
}
TIME_HEADER = bytes([0x12, 0, 0, 0, 4, 0, 0, 0])
INT32 = bytes([0x10, 0x08, 0, 0, 4, 0, 0, 0, 0, 0, 32, 0])
TIME = bytes([0x12, 0, 0, 0, 4, 0, 0, 0, 32, 0])
VAX_F8 = bytes([0x31, 0x61, 0x3F, 0x00, 8, 0, 0, 0, 0, 0, 64, 0, 52, 11, 0, 52, 0x01, 0x04, 0, 0])
OTHER = {
    "time_ok": TIME,
    "vax_ok": VAX_F8,
    "vax_overlap": VAX_F8[:15] + bytes([53]) + VAX_F8[16:],
    "nested_ok": bytes([0x36, 2, 0, 0, 8, 0, 0, 0]) + b"t\0\0" + TIME + b"i\0\4" + INT32,
    "nested_overlap": bytes([0x36, 2, 0, 0, 8, 0, 0, 0]) + b"t\0\0" + TIME + b"i\0\2" + INT32,
}
NAMES = list(COMPLEX) + list(OTHER) + ["time_short"]


def build():
    with h5py.File(OUT, "w", libver="latest") as f:
        for n in NAMES:
            d = f.create_dataset(n, data=np.arange(4, dtype="<i4"))
            if n.startswith(("complex", "nested")):
                d.attrs["x"] = np.zeros((), dtype=[("re", "<f8"), ("im", "<f8")])
            elif n.startswith("vax"):
                d.attrs["x"] = np.float64(0)
            else:
                d.attrs["x"] = np.int32(7)
            d.attrs["good"] = np.int32(7)
        addrs = {n: h5py.h5g.get_objinfo(f.id, n.encode()).objno[0] for n in NAMES}
    b = bytearray(open(OUT, "rb").read())
    for n in NAMES:
        cs, v2 = chunks(b, addrs[n])
        assert v2
        hit = [(c, at, size) for c in cs for at, t, size in messages(b, c, v2)
               if t == 0x0C and b[at + 4 + 9:at + 4 + 11] == b"x\x00"]
        assert len(hit) == 1, (n, hit)
        c, at, size = hit[0]
        body = at + 4
        assert b[body] == 3, (n, b[body])
        name_len, dt_len, ds_len = struct.unpack_from("<HHH", b, body + 2)
        dt = body + 9 + name_len
        if n == "time_short":
            rest = bytes(b[dt + dt_len:body + size])
            struct.pack_into("<H", b, body + 4, len(TIME_HEADER))
            new = TIME_HEADER + rest
            b[dt:body + size] = new + bytes(body + size - dt - len(new))
        else:
            new = COMPLEX.get(n) or OTHER[n]
            assert len(new) <= dt_len, (n, len(new), dt_len)
            b[dt:dt + len(new)] = new
        end = c[0] + c[1] - 4
        b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[c[0]:end])))
    open(OUT, "wb").write(b)


def outcome(fn):
    try:
        return fn()
    except Exception:
        return "error"


def check():
    v2 = h5py.version.hdf5_version_tuple[0] >= 2
    named = {"time_ok", "vax_ok", "nested_ok"} | ({"complex_ok", "complex_v4"} if v2 else set())
    with h5py.File(OUT, "r") as f:
        for n in NAMES:
            a = f[n].attrs
            got = (outcome(lambda: int(a["good"])), outcome(lambda: sorted(a)))
            want = (7, ["good", "x"]) if n in named else ("error", "error")
            assert got == want, (h5py.version.hdf5_version, n, got)


if sys.argv[1:] != ["check"]:
    build()
check()
