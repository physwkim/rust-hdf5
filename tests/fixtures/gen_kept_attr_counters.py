#!/usr/bin/env python3
"""Generate the fixture of `tests/kept_attr_counters.rs`: objects inside a
group a write session's reopen keeps by its bytes, whose attribute counters
are not what their attribute set alone says.

  kept_attr_counters.h5 (libver latest), datasets int32 0..3:
    k     a group whose attribute "zq_bad" has version 9, so the reopen
          keeps it and all it holds
    k/o   tracks attribute creation order; "a0", "a1", "a2" made, "a1"
          deleted, so the next index is 3 with two attributes
    k/n   attributes "x" (1), "y" (2), its Attribute Info message made a
          null, which H5O__attr_count_real counts as none

Replays the session the test makes and prints what libhdf5 1.14.6 and 2.0
then report: each attribute of k/o by creation order, and k/n's count.

Regenerate with:  python3 gen_kept_attr_counters.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil
import struct
import sys

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])

OUT = "kept_attr_counters.h5"


def reseal(b, chunk):
    end = chunk[0] + chunk[1] - 4
    b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[chunk[0]:end])))


def one(b, addr, mtype, needle=b""):
    cs, v2 = chunks(b, addr)
    assert v2
    hit = [(c, at) for c in cs for at, t, size in messages(b, c, v2)
           if t == mtype and needle in bytes(b[at + 4:at + 4 + size])]
    assert len(hit) == 1, (addr, mtype, hit)
    return hit[0]


def report(path):
    with h5py.File(path, "r") as f:
        o = f["k/o"]
        order = sorted((h5py.h5a.get_info(o.id, n.encode()).corder, n) for n in o.attrs)
        print("k/o", order)
        n = f["k/n"]
        print("k/n", h5py.h5o.get_info(n.id).num_attrs,
              sorted((a, int(n.attrs[a])) for a in n.attrs))


def session(f):
    f["k/o"].attrs.create("new", 7, dtype="<i4")
    f["k/n"].attrs.modify("x", np.int32(5))


def main():
    with h5py.File(OUT, "w", libver="latest") as f:
        k = f.create_group("k")
        k.attrs["zq_bad"] = np.int32(1)
        o = k.create_dataset("o", data=np.arange(4, dtype="<i4"), track_order=True)
        for i in range(3):
            o.attrs[f"a{i}"] = np.int32(i)
        del o.attrs["a1"]
        n = k.create_dataset("n", data=np.arange(4, dtype="<i4"))
        n.attrs["x"] = np.int32(1)
        n.attrs["y"] = np.int32(2)
        addrs = {p: h5py.h5o.get_info(f[p].id).addr for p in ["k", "k/n"]}
    b = bytearray(open(OUT, "rb").read())
    chunk, at = one(b, addrs["k"], 0x0C, b"zq_bad\0")
    b[at + 4] = 9
    reseal(b, chunk)
    chunk, at = one(b, addrs["k/n"], 0x15)
    b[at] = 0
    reseal(b, chunk)
    open(OUT, "wb").write(b)
    shutil.copy(OUT, "tmp.h5")
    with h5py.File("tmp.h5", "r+") as f:
        session(f)
    report("tmp.h5")
    os.remove("tmp.h5")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        main()
