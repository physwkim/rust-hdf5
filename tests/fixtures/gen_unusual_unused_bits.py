#!/usr/bin/env python3
"""Generate the fixtures of `tests/unusual_unused_bits.rs`: numeric types
whose precision is patched so fewer than half their bits are in use, in
version-1 headers (no checksum) and version-2 headers.

  unusual_unused_bits_v1.h5 : libver earliest, version-1 headers.
    "p16"       int32, precision 16: half the bits, not fewer.
    "p15"       int32, precision 15.
    "o1_p15"    int32, offset 1, precision 15: 16 bits reach in.
    "float"     float32, precision 15.
    "bitfield"  32-bit bitfield, precision 15.
    "byte"      int8, precision 1: one byte has no unused bits to count.
    "member"    compound {m: int32}, "m" of precision 15.
    "attr"      int32[4] with attributes "a" int32 of precision 15, then
                "b" = int32 8.
    "vax_p31"   as "attr", "a" an H5T_VAX_F8 of precision 31.
    "vax_p32"   as "vax_p31", precision 32: half the bits.
  unusual_unused_bits_mixed.h5 : committed types and their users made under
                                 different libver bounds.
    "t1"        committed int32, version-1 header, precision 15.
    "t2"        committed int32, version-2 header, precision 15.
    "d_t1"      int32[4] of type "t1", version-2 header.
    "d_t2"      int32[4] of type "t2", version-1 header.
    "a_t1"      version-2 int32[4] with attributes "a" = 7 of type "t1",
                then "b" = int32 8.
    "a_t2"      version-1 int32[4] with attributes "a" = 7 of type "t2",
                then "b" = int32 8.
    "p15_v2"    int32, precision 15, version-2 header.
    "attr_v2"   version-2 int32[4] with attributes "a" int32 of precision 15,
                then "b" = int32 8.

Regenerate with:  python3 gen_unusual_unused_bits.py  (from this dir);
check another libhdf5 against the files with an argument "check".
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

V1 = "unusual_unused_bits_v1.h5"
VAX_F8 = bytes([0x31, 0x61, 0x3F, 0x00, 8, 0, 0, 0, 0, 0, 64, 0, 52, 11, 0, 52, 0x01, 0x04, 0, 0])
MIXED = "unusual_unused_bits_mixed.h5"


def find(b, addr, want):
    """The chunk and body of the one message of `addr`'s header `want`
    accepts, and whether the header is version 2."""
    cs, v2 = chunks(b, addr)
    env = 4 if v2 else 8
    hit = [(c, at + env) for c in cs for at, t, _ in messages(b, c, v2) if want(t, at + env)]
    assert len(hit) == 1, (addr, hit)
    return hit[0][0], hit[0][1], v2


def set_bits(b, dt, offset, prec, cls, size):
    assert (b[dt] & 0x0F, struct.unpack_from("<I", b, dt + 4)[0]) == (cls, size), hex(b[dt])
    struct.pack_into("<HH", b, dt + 8, offset, prec)


def patch(b, addr, attr=False, member=False, offset=0, prec=15, cls=0, size=4, vax=False):
    if attr:
        c, body, v2 = find(b, addr, lambda t, p: t == 0x0C and b[p + (9 if b[p] >= 3 else 8):][:2]
                           == b"a\x00")
        dt = body + (11 if b[body] >= 3 else 16)
    else:
        c, body, v2 = find(b, addr, lambda t, p: t == 0x03)
        dt = body
    if member:
        # v1 compound member: name padded to 8, offset, dimensionality, 3
        # reserved, permutation, 4 reserved, 4 dimension sizes.
        assert b[dt] & 0x0F == 6 and b[dt + 8:dt + 10] == b"m\x00"
        dt += 8 + 40
    if vax:
        assert struct.unpack_from("<H", b, body + 4)[0] == len(VAX_F8)
        b[dt:dt + len(VAX_F8)] = VAX_F8
    set_bits(b, dt, offset, prec, cls, size)
    if v2:
        end = c[0] + c[1] - 4
        b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[c[0]:end])))


def addr_of(f, n):
    return h5py.h5g.get_objinfo(f.id, n.encode()).objno[0]


def build_v1():
    with h5py.File(V1, "w", libver="earliest") as f:
        for n in ["p16", "p15", "o1_p15"]:
            f.create_dataset(n, data=np.arange(4, dtype="<i4"))
        f.create_dataset("float", data=np.arange(4, dtype="<f4"))
        h5py.h5d.create(f.id, b"bitfield", h5py.h5t.STD_B32LE, h5py.h5s.create_simple((4,)))
        f.create_dataset("byte", data=np.arange(4, dtype="<i1"))
        f.create_dataset("member", data=np.zeros(4, dtype=[("m", "<i4")]))
        d = f.create_dataset("attr", data=np.arange(4, dtype="<i4"))
        d.attrs["a"] = np.int32(7)
        d.attrs["b"] = np.int32(8)
        for n in ["vax_p31", "vax_p32"]:
            d = f.create_dataset(n, data=np.arange(4, dtype="<i4"))
            d.attrs["a"] = np.float64(0)
            d.attrs["b"] = np.int32(8)
        addrs = {n: addr_of(f, n) for n in f}
    b = bytearray(open(V1, "rb").read())
    patch(b, addrs["p16"], prec=16)
    patch(b, addrs["p15"])
    patch(b, addrs["o1_p15"], offset=1)
    patch(b, addrs["float"], cls=1)
    patch(b, addrs["bitfield"], cls=4)
    patch(b, addrs["byte"], prec=1, size=1)
    patch(b, addrs["member"], member=True)
    patch(b, addrs["attr"], attr=True)
    patch(b, addrs["vax_p31"], attr=True, prec=31, cls=1, size=8, vax=True)
    patch(b, addrs["vax_p32"], attr=True, prec=32, cls=1, size=8, vax=True)
    open(V1, "wb").write(b)


def build_mixed():
    with h5py.File(MIXED, "w", libver="earliest") as f:
        f["t1"] = np.dtype("<i4")
    with h5py.File(MIXED, "r+", libver="latest") as f:
        f["t2"] = np.dtype("<i4")
        f.create_dataset("d_t1", data=np.arange(4, dtype="<i4"), dtype=f["t1"])
        d = f.create_dataset("a_t1", data=np.arange(4, dtype="<i4"))
        d.attrs.create("a", 7, dtype=f["t1"])
        d.attrs["b"] = np.int32(8)
        f.create_dataset("p15_v2", data=np.arange(4, dtype="<i4"))
        d = f.create_dataset("attr_v2", data=np.arange(4, dtype="<i4"))
        d.attrs["a"] = np.int32(7)
        d.attrs["b"] = np.int32(8)
    with h5py.File(MIXED, "r+", libver="earliest") as f:
        f.create_dataset("d_t2", data=np.arange(4, dtype="<i4"), dtype=f["t2"])
        d = f.create_dataset("a_t2", data=np.arange(4, dtype="<i4"))
        d.attrs.create("a", 7, dtype=f["t2"])
        d.attrs["b"] = np.int32(8)
    with h5py.File(MIXED, "r") as f:
        addrs = {n: addr_of(f, n) for n in f}
    b = bytearray(open(MIXED, "rb").read())
    for n, v2 in [("t1", False), ("t2", True), ("d_t1", True), ("d_t2", False),
                  ("a_t1", True), ("a_t2", False), ("p15_v2", True), ("attr_v2", True)]:
        assert chunks(b, addrs[n])[1] == v2, n
    for n in ["t1", "t2", "p15_v2"]:
        patch(b, addrs[n])
    patch(b, addrs["attr_v2"], attr=True)
    open(MIXED, "wb").write(b)


def outcome(fn):
    try:
        return fn()
    except Exception:
        return "error"


def opens(f, n):
    if n in ("t1", "t2"):
        h5py.h5t.open(f.id, n.encode())
    else:
        h5py.h5d.open(f.id, n.encode())
    return "ok"


def attrs(f, n):
    a = f[n].attrs
    got = (outcome(lambda: int(a["a"])), outcome(lambda: int(a["b"])), outcome(lambda: list(a)))
    # h5py has no numpy type for a VAX float, so reading "a" says nothing.
    return got[1:] if n.startswith("vax") else got


OK_ATTRS = (7, 8, ["a", "b"])
BAD_ATTRS = ("error", "error", "error")
WANT = {
    V1: {"p16": "ok", "p15": "error", "o1_p15": "ok", "float": "error", "bitfield": "error",
         "byte": "ok", "member": "error", "attr": BAD_ATTRS, "vax_p31": BAD_ATTRS[1:],
         "vax_p32": OK_ATTRS[1:]},
    MIXED: {"t1": "error", "t2": "ok", "d_t1": "error", "d_t2": "ok", "a_t1": BAD_ATTRS,
            "a_t2": OK_ATTRS, "p15_v2": "ok", "attr_v2": OK_ATTRS},
}


def check():
    for out, want in WANT.items():
        with h5py.File(out, "r") as f:
            for n, w in want.items():
                got = attrs(f, n) if isinstance(w, tuple) else outcome(lambda: opens(f, n))
                assert got == w, (h5py.version.hdf5_version, out, n, got)


if sys.argv[1:] != ["check"]:
    build_v1()
    build_mixed()
check()
