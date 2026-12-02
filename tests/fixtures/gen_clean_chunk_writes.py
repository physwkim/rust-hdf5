#!/usr/bin/env python3
"""Generate the fixture of `tests/clean_chunk_writes.rs`: chunked datasets
whose index the file already holds, each header recording its times.

  clean_chunk_writes.h5 :
    "v1"  int32[16], chunks of 4, made at libver earliest: a version-1
          B-tree, chunks 0 and 1 written.
    "v0"  like "v1", no chunk written: the layout's B-tree address is
          undefined.
    then, reopened at libver latest:
    "ea"  int32[16], maxshape None, chunks of 4: an extensible array,
          chunks 0 and 1 written.
    "fa"  int32[16], chunks of 4: a fixed array, chunks 0 and 1 written.
    "bt"  int32[4,4], maxshape (None, None), chunks 2x2: a version-2
          B-tree, chunk (0,0) written.
    "sc"  int32[4], chunks of 4: a single chunk, written.
    "e0"  like "ea", no chunk written: the index is not yet in the file.
    "sf"  int32[256], one gzip chunk holding zeros: a filtered single chunk.

libhdf5 1.14.6 and 2.0 mark a dataset's header dirty only when its layout
or dataspace message changes (`H5D__mark`, H5Dint.c:3506 at eeba6ab8), so
writing a chunk into an index that exists leaves the header as it is. This
script replays and checks that for chunk 2 of "v1", "ea" and "fa", chunk
(1,1) of "bt", and "sc" written again; and that the header does change
for a first chunk in "v0" and "e0", and "sf" rewritten with data that
compresses to another size.

Regenerate with:  python3 gen_clean_chunk_writes.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])

OUT = "clean_chunk_writes.h5"
NAMES = ["v1", "ea", "fa", "bt", "sc"]
CHANGED = ["v0", "e0", "sf"]


def headers(path):
    with h5py.File(path, "r") as f:
        addrs = {n: h5py.h5g.get_objinfo(f.id, n.encode()).objno[0]
                 for n in NAMES + CHANGED}
    b = open(path, "rb").read()
    out = {}
    for n, a in addrs.items():
        cs, _ = chunks(b, a)
        out[n] = b"".join(b[c[0]:c[0] + c[1]] for c in cs)
    return out


with h5py.File(OUT, "w", libver="earliest") as f:
    d = f.create_dataset("v1", shape=(16,), chunks=(4,), dtype="<i4", track_times=True)
    d[0:8] = 1
    f.create_dataset("v0", shape=(16,), chunks=(4,), dtype="<i4", track_times=True)
with h5py.File(OUT, "r+", libver="latest") as f:
    d = f.create_dataset("ea", shape=(16,), chunks=(4,), maxshape=(None,), dtype="<i4",
                         track_times=True)
    d[0:8] = 1
    d = f.create_dataset("fa", shape=(16,), chunks=(4,), dtype="<i4", track_times=True)
    d[0:8] = 1
    d = f.create_dataset("bt", shape=(4, 4), chunks=(2, 2), maxshape=(None, None),
                         dtype="<i4", track_times=True)
    d[0:2, 0:2] = 1
    d = f.create_dataset("sc", shape=(4,), chunks=(4,), dtype="<i4", track_times=True)
    d[:] = 1
    f.create_dataset("e0", shape=(16,), chunks=(4,), maxshape=(None,), dtype="<i4",
                     track_times=True)
    d = f.create_dataset("sf", shape=(256,), chunks=(256,), compression="gzip",
                         dtype="<i4", track_times=True)
    d[:] = 0

with h5py.File(OUT, "r") as f:
    kinds = {n: f[n].id.get_create_plist().get_layout() for n in NAMES + CHANGED}
    assert all(k == h5py.h5d.CHUNKED for k in kinds.values()), kinds
b = open(OUT, "rb").read()
with h5py.File(OUT, "r") as f:
    index = {}
    for n in NAMES + CHANGED:
        cs, v2 = chunks(b, h5py.h5g.get_objinfo(f.id, n.encode()).objno[0])
        (at, _, _), = [m for c in cs for m in messages(b, c, v2) if m[1] == 0x08]
        body = b[at + (4 if v2 else 8):]
        if body[0] == 3:
            index[n] = "btree1"
        else:
            ndims, width = body[3], body[4]
            index[n] = {1: "single", 2: "implicit", 3: "farray", 4: "earray",
                        5: "btree2"}[body[5 + ndims * width]]
assert index == {"v1": "btree1", "ea": "earray", "fa": "farray", "bt": "btree2",
                 "sc": "single", "v0": "btree1", "e0": "earray",
                 "sf": "single"}, index

shutil.copy(OUT, "tmp.h5")
with h5py.File("tmp.h5", "r+") as f:
    f["v1"][8:12] = 2
    f["ea"][8:12] = 2
    f["fa"][8:12] = 2
    f["bt"][2:4, 2:4] = 2
    f["sc"][:] = 2
    f["v0"][0:4] = 3
    f["e0"][0:4] = 3
    f["sf"][:] = np.arange(256)
before, after = headers(OUT), headers("tmp.h5")
os.remove("tmp.h5")
for n in NAMES:
    assert before[n] == after[n], n
for n in CHANGED:
    assert before[n] != after[n], n

print(f"{h5py.version.hdf5_version}: generated {OUT}")
