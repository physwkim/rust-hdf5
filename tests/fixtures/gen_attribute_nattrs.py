#!/usr/bin/env python3
"""Generate the fixture of `tests/attribute_nattrs.rs`: objects whose
attribute count in libhdf5's sense, the Attribute Info message's `nattrs`,
is not the number of attribute messages their header holds.

  attribute_nattrs.h5 : libver latest.
    "d8"  int32[4] dataset and "g8" group, attributes "a0".."a7", each
          header's attribute info message made a null message, its chunk
          resealed: no Attribute Info, so `H5O__attr_count_real` counts 0.
    "c9"  int32[4] dataset made as "d8", then given "a8" by libhdf5: nine
          compact attributes under an Attribute Info message.
    "s6"  int32[4] dataset, attributes "CLASS" = "DIMENSION_SCALE", "NAME"
          = "s" and "a2".."a8" (dense), then "a6".."a8" deleted: six
          attributes, still dense since six is not below `min_dense`.

libhdf5 1.14.6 and 2.0 keep `nattrs` in memory from the load or the first
attribute created (H5A__get_ainfo, H5O__attr_create), switch a set to dense
only when a create finds `nattrs == max_compact`, and back only when a
delete leaves `nattrs < min_dense` (H5O__attr_remove_update). This script
replays and checks: one attribute created on "d8" leaves it compact,
counting 1 in the session and 9 after reopen; one on "c9" leaves it compact
at 10; nine on "g8" turn it dense at the ninth, counting 9 in the session
and 17 after reopen; `H5DSset_scale` on "s6", which deletes and creates
"CLASS" and "NAME", turns it compact at six.

Regenerate with:  python3 gen_attribute_nattrs.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil
import struct

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])

OUT = "attribute_nattrs.h5"


def state(f, name):
    o = f[name]
    info = h5py.h5o.get_info(o.id)
    form = "dense" if info.meta_size.attr.index_size else "compact"
    return info.num_attrs, form, len(list(o.attrs))


def create(o, name):
    space = h5py.h5s.create(h5py.h5s.SCALAR)
    h5py.h5a.create(o.id, name.encode(), h5py.h5t.STD_I32LE, space).write(
        np.array(9, dtype="<i4"))


with h5py.File(OUT, "w", libver="latest") as f:
    for name in ["d8", "c9"]:
        d = f.create_dataset(name, data=np.arange(4, dtype="<i4"))
        for i in range(8):
            d.attrs["a%d" % i] = np.int32(i)
    g = f.create_group("g8")
    for i in range(8):
        g.attrs["a%d" % i] = np.int32(i)
    s = f.create_dataset("s6", data=np.arange(4, dtype="<i4"))
    s.attrs["CLASS"] = np.bytes_(b"DIMENSION_SCALE")
    s.attrs["NAME"] = np.bytes_(b"s")
    for i in range(2, 9):
        s.attrs["a%d" % i] = np.int32(i)
    for i in range(6, 9):
        del s.attrs["a%d" % i]
with h5py.File(OUT, "r") as f:
    addrs = {n: h5py.h5g.get_objinfo(f.id, n.encode()).objno[0] for n in ["d8", "c9", "g8"]}
b = bytearray(open(OUT, "rb").read())
for name, addr in addrs.items():
    cs, v2 = chunks(b, addr)
    assert v2
    hit = [(c, m) for c in cs for m in messages(b, c, v2) if m[1] == 0x15]
    assert len(hit) == 1, (name, hit)
    chunk, (at, _, _) = hit[0]
    b[at] = 0
    end = chunk[0] + chunk[1] - 4
    b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[chunk[0]:end])))
open(OUT, "wb").write(b)
with h5py.File(OUT, "r+") as f:
    create(f["c9"], "a8")

with h5py.File(OUT, "r") as f:
    assert state(f, "d8") == (0, "compact", 8), state(f, "d8")
    assert state(f, "g8") == (0, "compact", 8), state(f, "g8")
    assert state(f, "c9") == (9, "compact", 9), state(f, "c9")
    assert state(f, "s6") == (6, "dense", 6), state(f, "s6")

shutil.copy(OUT, "tmp.h5")
with h5py.File("tmp.h5", "r+") as f:
    create(f["d8"], "new")
    assert state(f, "d8") == (1, "compact", 9), state(f, "d8")
    create(f["c9"], "new")
    assert state(f, "c9") == (10, "compact", 10), state(f, "c9")
    for k in range(8):
        create(f["g8"], "n%d" % k)
    assert state(f, "g8") == (8, "compact", 16), state(f, "g8")
    create(f["g8"], "n8")
    assert state(f, "g8") == (9, "dense", 17), state(f, "g8")
    h5py.h5ds.set_scale(f["s6"].id, b"t")
    assert state(f, "s6") == (6, "compact", 6), state(f, "s6")
with h5py.File("tmp.h5", "r") as f:
    assert state(f, "d8") == (9, "compact", 9), state(f, "d8")
    assert state(f, "c9") == (10, "compact", 10), state(f, "c9")
    assert state(f, "g8") == (17, "dense", 17), state(f, "g8")
    assert state(f, "s6") == (6, "compact", 6), state(f, "s6")
    assert f["s6"].attrs["NAME"] == b"t"
os.remove("tmp.h5")

print(f"{h5py.version.hdf5_version}: generated {OUT}")
