#!/usr/bin/env python3
"""Generate the fixtures of `tests/attribute_payload_malformed.rs`: int32[4]
datasets carrying an int32 attribute "attr_bad" whose message envelope and
name decode but whose payload libhdf5 refuses, beside int32 attributes = 7.

  attribute_payload_malformed_v1.h5 : version-1 headers (libver earliest).
  attribute_payload_malformed_v2.h5 : version-2 headers (libver latest), each
                                      patched block resealed.
    "<what>_bad_first"  compact: "attr_bad" then "good" in header order.
    "<what>_bad_last"   compact: "good" then "attr_bad".
    "<what>_dense"      (v2 only) dense: "attr_bad", "a0".."a8", "good".
  <what> "dtver"    the datatype's version set to 9.
         "dtclass"  the datatype's class set to 15.
         "dsver"    the dataspace's version set to 9.

Regenerate with:  python3 gen_attribute_payload_malformed.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import struct

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_attribute_beside_undecodable.py")).read()
exec(src[:src.index("def poison")])


def dense_root_block(b, addr):
    """The root direct block of the attribute heap that chunk 0's attribute
    info message of the v2 header at `addr` names."""
    fl = b[addr + 5]
    p = addr + 6 + (16 if fl & 0x20 else 0) + (4 if fl & 0x10 else 0)
    w = 1 << (fl & 3)
    end = p + w + int.from_bytes(b[p:p + w], "little")
    p += w
    while p < end:
        t, size = b[p], struct.unpack_from("<H", b, p + 1)[0]
        p += 4 + (2 if fl & 0x04 else 0)
        if t == 0x15:
            heap = struct.unpack_from("<Q", b, p + 2 + (2 if b[p + 1] & 1 else 0))[0]
            assert b[heap:heap + 4] == b"FRHP"
            root = struct.unpack_from("<Q", b, heap + 132)[0]
            assert b[root:root + 4] == b"FHDB"
            return root
        p += size
    raise AssertionError(f"no attribute info message in chunk 0 at {addr}")


def poison(b, addr, msg_version, what, dense):
    name = b.find(b"attr_bad\x00", dense_root_block(b, addr) if dense else addr)
    assert name > 0
    v = name - (9 if msg_version >= 3 else 8)
    name_len, dt_len = struct.unpack_from("<HH", b, v + 2)
    assert (b[v], name_len) == (msg_version, 9)
    pad = (lambda n: 8 * ((n + 7) // 8)) if msg_version == 1 else (lambda n: n)
    dt = name + pad(name_len)
    ds = dt + pad(dt_len)
    if dense:
        blk, cs, size = reseal_fhdb(b, v)
    if what == "dtver":
        b[dt] = (9 << 4) | (b[dt] & 0x0F)
    elif what == "dtclass":
        b[dt] = (b[dt] & 0xF0) | 0x0F
    else:
        b[ds] = 9
    if dense:
        img = bytearray(b[blk:blk + size])
        img[cs - blk:cs - blk + 4] = bytes(4)
        struct.pack_into("<I", b, cs, lookup3(bytes(img)))
    else:
        end = chunk0_end(b, addr)
        assert ds < end
        if msg_version >= 3:
            b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[addr:end])))


ORDERS = {
    "bad_first": ["attr_bad", "good"],
    "bad_last": ["good", "attr_bad"],
    "dense": ["attr_bad"] + [f"a{i}" for i in range(9)] + ["good"],
}
WHAT = ["dtver", "dtclass", "dsver"]


def outcome(fn):
    try:
        return fn()
    except Exception:
        return "error"


for libver, out, orders, msg_version in [
        ("earliest", "attribute_payload_malformed_v1.h5", ["bad_first", "bad_last"], 1),
        ("latest", "attribute_payload_malformed_v2.h5", ["bad_first", "bad_last", "dense"], 3)]:
    with h5py.File(out, "w", libver=libver) as f:
        for what in WHAT:
            for order in orders:
                d = f.create_dataset(f"{what}_{order}", data=np.arange(4, dtype="<i4"))
                for a in ORDERS[order]:
                    d.attrs[a] = np.int32(7)
                dense = h5py.h5o.get_info(d.id).meta_size.attr.index_size > 0
                assert dense == (order == "dense"), (out, what, order)
    with h5py.File(out, "r") as f:
        addrs = {n: h5py.h5g.get_objinfo(f.id, n.encode()).objno[0] for n in f}
    b = bytearray(open(out, "rb").read())
    for n, addr in addrs.items():
        what, order = n.split("_", 1)
        poison(b, addr, msg_version, what, order == "dense")
    open(out, "wb").write(b)

    with h5py.File(out, "r") as f:
        for n in addrs:
            a = f[n].attrs
            order = n.split("_", 1)[1]
            got = (outcome(lambda: int(a["good"])), outcome(lambda: list(a)),
                   outcome(lambda: int(a["attr_bad"])), len(a))
            want = {
                "bad_first": ("error", "error", "error", 2),
                "bad_last": (7, "error", "error", 2),
                "dense": (7, "error", "error", 11),
            }[order]
            assert got == want, (h5py.version.hdf5_version, out, n, got)
            if order == "dense":
                assert outcome(lambda: int(a["a3"])) == 7, (out, n)
