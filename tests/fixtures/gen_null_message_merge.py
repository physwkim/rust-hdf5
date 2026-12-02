#!/usr/bin/env python3
"""Generate the fixture of `tests/null_message_merge.rs`: version-1 dataset
headers whose chunk holds two adjacent null messages, which libhdf5 merges
into one as it loads the header with the file open for writing.

  null_message_merge.h5 : int32[4] datasets, 0..4, each written with a header
                          of five messages ending in one null, then patched to
                          split that null into two:
    "merged"    the prefix still counts five, so the chunk holds one message
                more than counted until its nulls merge.
    "over"      as "merged", the prefix counting four.
    "shareable" as "merged", the second null flagged shareable (0x40).
    "dontshare" as "merged", the second null flagged shared and don't-share
                (0x06).

Regenerate with:  python3 gen_null_message_merge.py  (from this dir)
Requires h5py (libhdf5). Version 1 headers carry no checksum.
"""
import struct

import h5py
import numpy as np

OUT = "null_message_merge.h5"
SECOND_NULL_FLAGS = {"merged": 0, "over": 0, "shareable": 0x40, "dontshare": 0x06}
PREFIX_COUNT = {"over": 4}

with h5py.File(OUT, "w") as f:
    for name in SECOND_NULL_FLAGS:
        f.create_dataset(name, data=np.arange(4, dtype="<i4"))
with h5py.File(OUT, "r") as f:
    addrs = {name: h5py.h5g.get_objinfo(f.id, name.encode()).objno[0]
             for name in SECOND_NULL_FLAGS}

b = bytearray(open(OUT, "rb").read())
for name, addr in addrs.items():
    version, _, nmesgs, _, size = struct.unpack_from("<BBHII", b, addr)
    assert (version, nmesgs) == (1, 5), (name, version, nmesgs)
    p, end, last = addr + 16, addr + 16 + size, None
    while p < end:
        mtype, msize = struct.unpack_from("<HH", b, p)
        last = (p, mtype, msize)
        p += 8 + msize
    at, mtype, msize = last
    assert mtype == 0 and msize >= 16, (name, last)
    first = 8 * (msize // 16)
    struct.pack_into("<HH", b, at, 0, first)
    struct.pack_into("<HHB3x", b, at + 8 + first, 0, msize - first - 8,
                     SECOND_NULL_FLAGS[name])
    struct.pack_into("<H", b, addr + 2, PREFIX_COUNT.get(name, nmesgs))
open(OUT, "wb").write(b)
