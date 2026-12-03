#!/usr/bin/env python3
"""Generate the fixture of `tests/kept_attr_form.rs`: an object inside a
group a write session's reopen keeps by its bytes, with a full compact
attribute set its header does not count.

  kept_attr_form.h5 (libver latest):
    k      a group whose attribute "zq_bad" has version 9, so the reopen
           keeps it and all it holds
    k/n8   int32 0..3, attributes "a0".."a7" (0..7), its Attribute Info
           message made a null, which H5O__attr_count_real counts as none

libhdf5 1.14.6 and 2.0 start the count of a header with no Attribute Info
at 0 on the next create (H5Oattribute.c:225-236 at eeba6ab8), so "new"
makes it 1, below max_compact, and the set stays compact. Replays the
session the test makes and prints what libhdf5 then reports for k/n8.

Regenerate with:  python3 gen_kept_attr_form.py  (from this dir)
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
OUT = "kept_attr_form.h5"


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
        n = f["k/n8"]
        info = h5py.h5o.get_info(n.id)
        print("k/n8", info.num_attrs,
              "dense" if info.meta_size.attr.index_size else "compact",
              sorted((a, int(n.attrs[a])) for a in n.attrs))


def main():
    with h5py.File(OUT, "w", libver="latest") as f:
        k = f.create_group("k")
        k.attrs["zq_bad"] = np.int32(1)
        n = k.create_dataset("n8", data=np.arange(4, dtype="<i4"))
        for i in range(8):
            n.attrs[f"a{i}"] = np.int32(i)
        addrs = {p: h5py.h5o.get_info(f[p].id).addr for p in ["k", "k/n8"]}
    b = bytearray(open(OUT, "rb").read())
    chunk, at = one(b, addrs["k"], 0x0C, b"zq_bad\0")
    b[at + 4] = 9
    reseal(b, chunk)
    chunk, at = one(b, addrs["k/n8"], 0x15)
    b[at] = 0
    reseal(b, chunk)
    open(OUT, "wb").write(b)
    shutil.copy(OUT, "tmp.h5")
    with h5py.File("tmp.h5", "r+") as f:
        f["k/n8"].attrs.create("new", 9, dtype="<i4")
    report("tmp.h5")
    os.remove("tmp.h5")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        main()
