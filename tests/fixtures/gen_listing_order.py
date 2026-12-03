#!/usr/bin/env python3
"""Generate the fixtures of `tests/listing_order.rs`: groups of every link
storage, with and without creation-order tracking, each holding a dataset
"d" whose layout message is at version 9, so libhdf5 lists it but does not
open it.

Each group holds, in creation order, "ok" int64[2], "d", a soft link "s" to
"/nowhere", a committed datatype "t", a group "c" holding "x", and "b"; a
dense or multi-node group has twelve more datasets "f00".."f11" among them.

  listing_order.h5      : libver latest. "compact", "compact_t" (tracked),
                          "dense", "dense_t" (tracked and indexed) and
                          "dense_tn" (tracked, not indexed).
  listing_order_stab.h5 : libver earliest. "stab", a symbol table over
                          several nodes, and "tracked", which tracks creation
                          order and so has a link info message.

Regenerate with:  python3 gen_listing_order.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import struct
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_chunk_recorded_size import patch  # noqa: E402
from gen_unread_links import v2_messages  # noqa: E402

LATEST = "listing_order.h5"
EARLIEST = "listing_order_stab.h5"
FILLERS = ["f07", "f03", "f11", "f00", "f09", "f05", "f01", "f10", "f02", "f08", "f04", "f06"]


def fill(g, dense):
    extra = iter(FILLERS if dense else [])
    for name in ["ok", "d", "s", "t", "c", "b"]:
        if name == "s":
            g["s"] = h5py.SoftLink("/nowhere")
        elif name == "t":
            g["t"] = np.dtype("<i4")
        elif name == "c":
            g.create_group("c")["x"] = np.arange(1)
        else:
            g[name] = np.arange(2)
        for _ in range(2):
            name = next(extra, None)
            if name:
                g[name] = np.arange(1)


def v1_messages(b, oh):
    """(type, body offset, size) of each message in v1 header chunk 0."""
    assert b[oh] == 1
    size = struct.unpack("<I", b[oh + 8:oh + 12])[0]
    q, end = oh + 16, oh + 16 + size
    while q < end:
        t, sz = struct.unpack("<HH", b[q:q + 4])
        yield t, q + 8, sz
        q += 8 + sz


def break_layout(path, groups, v2):
    with h5py.File(path, "r") as f:
        heads = [h5py.h5o.get_info(f.id, f"{g}/d".encode()).addr for g in groups]
    b = bytearray(open(path, "rb").read())
    for oh in heads:
        msgs = v2_messages(b, oh) if v2 else v1_messages(b, oh)
        at = next(at for t, at, _ in msgs if t == 0x08)
        patch(b, at, b"\x09", b"OHDR" if v2 else None)
    open(path, "wb").write(b)


def main():
    with h5py.File(LATEST, "w", libver="latest") as f:
        fill(f.create_group("compact"), False)
        fill(f.create_group("compact_t", track_order=True), False)
        fill(f.create_group("dense"), True)
        fill(f.create_group("dense_t", track_order=True), True)
        gcpl = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
        gcpl.set_link_creation_order(h5py.h5p.CRT_ORDER_TRACKED)
        h5py.h5g.create(f.id, b"dense_tn", gcpl=gcpl)
        fill(f["dense_tn"], True)
    break_layout(LATEST, ["compact", "compact_t", "dense", "dense_t", "dense_tn"], True)
    with h5py.File(EARLIEST, "w") as f:
        fill(f.create_group("stab"), True)
        fill(f.create_group("tracked", track_order=True), False)
    break_layout(EARLIEST, ["stab", "tracked"], False)


if __name__ == "__main__":
    main()
