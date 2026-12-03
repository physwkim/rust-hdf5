#!/usr/bin/env python3
"""Generate the fixtures of `tests/compound_member_name_bytes.rs`: compound
datasets {a: int32 @0, b: int32 @4} = [(1, 2), (3, 4)] whose member names are
patched to bytes that are not UTF-8.

  compound_member_name_bytes_v1.h5 : compound datatype version 1 (libver
                                     earliest), version-1 headers.
  compound_member_name_bytes_v2.h5 : compound datatype version 4 (libver
                                     latest; 5 under libhdf5 2.0), each
                                     patched chunk resealed.
    "distinct"  names b"\\xff" and b"\\xfe": distinct bytes, both U+FFFD as
                lossy UTF-8.
    "same"      names b"\\xff" and b"\\xff": a duplicated name.

Regenerate with:  python3 gen_compound_member_name_bytes.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import struct

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])

NAMES = {"distinct": (0xFF, 0xFE), "same": (0xFF, 0xFF)}

for libver, out, version in [("earliest", "compound_member_name_bytes_v1.h5", (1,)),
                             ("latest", "compound_member_name_bytes_v2.h5", (4, 5))]:
    with h5py.File(out, "w", libver=libver) as f:
        for k in NAMES:
            f.create_dataset(k, data=np.array([(1, 2), (3, 4)],
                                              dtype=[("a", "<i4"), ("b", "<i4")]))
    with h5py.File(out, "r") as f:
        addrs = {k: h5py.h5g.get_objinfo(f.id, k.encode()).objno[0] for k in NAMES}
    b = bytearray(open(out, "rb").read())
    for k, (first, second) in NAMES.items():
        cs, v2 = chunks(b, addrs[k])
        hit = [(c, at, size) for c in cs for at, t, size in messages(b, c, v2) if t == 0x03]
        assert len(hit) == 1, (out, k, hit)
        c, at, size = hit[0]
        body = at + (4 if v2 else 8)
        assert b[body] & 0x0F == 6 and b[body] >> 4 in version, (out, k, hex(b[body]))
        a = b.find(b"a\x00", body + 8, body + size)
        bb = b.find(b"b\x00", a + 2, body + size)
        assert a == body + 8 and bb > a, (out, k, a, bb)
        b[a], b[bb] = first, second
        if v2:
            end = c[0] + c[1] - 4
            b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[c[0]:end])))
    open(out, "wb").write(b)

    with h5py.File(out, "r") as f:
        t = h5py.h5d.open(f.id, b"distinct").get_type()
        assert [t.get_member_name(i) for i in range(2)] == [b"\xff", b"\xfe"], out
        try:
            h5py.h5d.open(f.id, b"same")
        except Exception as e:
            # h5py cannot decode the message's \xff as UTF-8; the bytes are there.
            msg = e.object if isinstance(e, UnicodeDecodeError) else str(e).encode()
            assert b"duplicated compound field name" in msg, (out, e)
        else:
            raise AssertionError(f"{out}: a duplicated member name opened")
