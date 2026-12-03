#!/usr/bin/env python3
"""Generate the fixture of `tests/user_defined_link.rs`: links of classes no
handler is registered for, which libhdf5 lists and reports but cannot follow.

  user_defined_link.h5 : libver latest. "d" int64[4] and "g/in" int64[2];
                         "ud" and "g/ud2", external links to "t.h5:/x"
                         retyped to user-defined classes 100 and 65; soft
                         links "s" -> "/ud" and "s2" -> "/ud/x".

Regenerate with:  python3 gen_user_defined_link.py  (from this dir)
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

NAME = "user_defined_link.h5"


def link_name(body):
    """The name of a version-1 link message."""
    flags, p = body[1], 2
    p += (1 if flags & 0x08 else 0) + (8 if flags & 0x04 else 0) + (1 if flags & 0x10 else 0)
    width = 1 << (flags & 3)
    n = int.from_bytes(body[p:p + width], "little")
    return body[p + width:p + width + n]


def messages(b, oh):
    """(type, body offset, size, block signature) of every message in the v2
    header at `oh`, continuation blocks included."""
    flags = b[oh + 5]
    hdr = 4 + (2 if flags & 0x04 else 0)
    chunk0 = list(v2_messages(b, oh))
    for t, at, sz in chunk0:
        yield t, at, sz, b"OHDR"
    for t, at, sz in chunk0:
        if t != 0x10:
            continue
        q, length = struct.unpack("<QQ", b[at:at + 16])
        assert b[q:q + 4] == b"OCHK"
        end, q = q + length - 4, q + 4
        while q + hdr <= end:
            mt, msz = b[q], struct.unpack("<H", b[q + 1:q + 3])[0]
            yield mt, q + hdr, msz, b"OCHK"
            q += hdr + msz


def link_body(b, oh, name):
    """Offset of the external link message `name` in the v2 header at `oh`,
    and the signature of the block holding it; its link type byte follows
    the version and flags bytes."""
    for t, at, sz, sig in messages(b, oh):
        body = bytes(b[at:at + sz])
        if t == 6 and body[1] & 0x08 and body[2] == 64 and link_name(body) == name:
            return at, sig
    raise SystemExit(f"no external link {name!r}")


def main():
    with h5py.File(NAME, "w", libver="latest") as f:
        f["d"] = np.arange(4)
        g = f.create_group("g")
        g["in"] = np.arange(2)
        f["ud"] = h5py.ExternalLink("t.h5", "/x")
        g["ud2"] = h5py.ExternalLink("t.h5", "/x")
        f["s"] = h5py.SoftLink("/ud")
        f["s2"] = h5py.SoftLink("/ud/x")
        root = h5py.h5o.get_info(f.id, b"/").addr
        grp = h5py.h5o.get_info(f.id, b"g").addr
    b = bytearray(open(NAME, "rb").read())
    for oh, name, link_type in ((root, b"ud", 100), (grp, b"ud2", 65)):
        at, sig = link_body(b, oh, name)
        patch(b, at + 2, bytes([link_type]), sig)
    open(NAME, "wb").write(b)


if __name__ == "__main__":
    main()
