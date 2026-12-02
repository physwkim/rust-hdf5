#!/usr/bin/env python3
"""Generate the fixture of `tests/external_link_query.rs`: external links
whose value has a version or flag `H5L__extern_query` refuses, so libhdf5
has no info for the link and no listing of its group.

  external_link_query.h5 : libver latest. "a" int64[2], "z" int64[3] and
                           "bad", an external link to "t.h5:/x" whose value
                           has version 1; group "g" with "in" int64[2] and
                           "badf", the same link with flag bit 1 set; group
                           "k", which a write session keeps by its bytes
                           for its attribute "zq_kbad" of version 9, with
                           "in" int64[2] and "badk", the link of version 1.

Regenerate with:  python3 gen_external_link_query.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_chunk_recorded_size import patch  # noqa: E402
from gen_unread_links import v2_messages  # noqa: E402
from gen_user_defined_link import link_body  # noqa: E402

NAME = "external_link_query.h5"


def main():
    with h5py.File(NAME, "w", libver="latest") as f:
        f["a"] = np.arange(2)
        f["bad"] = h5py.ExternalLink("t.h5", "/x")
        f["z"] = np.arange(3)
        g = f.create_group("g")
        g["in"] = np.arange(2)
        g["badf"] = h5py.ExternalLink("t.h5", "/x")
        k = f.create_group("k")
        k.attrs["zq_kbad"] = np.int32(1)
        k["in"] = np.arange(2)
        k["badk"] = h5py.ExternalLink("t.h5", "/x")
        root = h5py.h5o.get_info(f.id, b"/").addr
        grp = h5py.h5o.get_info(f.id, b"g").addr
        kept = h5py.h5o.get_info(f.id, b"k").addr
    b = bytearray(open(NAME, "rb").read())
    for oh, name, head in ((root, b"bad", 0x10), (grp, b"badf", 0x02), (kept, b"badk", 0x10)):
        at, sig = link_body(b, oh, name)
        value = bytes(b[at:]).index(b"\x00t.h5\x00") + at
        patch(b, value, bytes([head]), sig)
    (at,) = [at for t, at, size in v2_messages(b, kept)
             if t == 0x0C and b"zq_kbad\0" in bytes(b[at:at + size])]
    assert b[at] == 3, b[at]
    patch(b, at, b"\x09", b"OHDR")
    open(NAME, "wb").write(b)


if __name__ == "__main__":
    main()
