#!/usr/bin/env python3
"""Generate the fixture of `tests/creation_counters.rs`: groups that track
creation order and lost links and attributes, so the counter each one's Link
Info and Attribute Info message holds is past the largest index left.

  creation_counters.h5 : libver latest.
    "t"  tracks order. groups "a", "b", "c", "d", then "a" and "d" deleted:
         "b" = 1, "c" = 2, next link 4. attributes "x", "y", "z", "w", then
         "x" and "w" deleted: "y" = 1, "z" = 2, next attribute 4.
    "u"  tracks order. groups "k00".."k11" and attributes "a00".."a11" (both
         dense), then "k00", "k11", "a00" and "a11" deleted: 1..10 left,
         next link and attribute 12.

libhdf5 1.14.6 and 2.0 never lower either counter (`H5G_obj_insert`,
`H5O__attr_create`); this script replays and checks that a link and an
attribute made in each group take 4 and 12, and that a rewrite leaves the
indices it finds. A link deleted in the session that made it spent its index
too: a tracked group given "a", "b", "c", then "b" deleted and "d" made, has
"a" = 0, "c" = 2, "d" = 3. Only a delete that empties a group resets its
counter (H5G__obj_remove_update_linfo): "b" and "c" deleted from "t", then
"e" made, gives "e" = 0. A hard link that outlives the name it was made
beside keeps its own index: "h" made to "u/k05", then "k05" deleted, leaves
"h" = 12.

Regenerate with:  python3 gen_creation_counters.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil

import h5py
import numpy as np

NAME = "creation_counters.h5"


def corders(f):
    """{group: (links by name -> corder, attributes by name -> corder)}."""
    out = {}
    for g in ["t", "u"]:
        gid = f[g].id
        links = {}
        gid.links.iterate(lambda n: links.__setitem__(n.decode(), gid.links.get_info(n).corder))
        attrs = {k: h5py.h5a.get_info(gid, k.encode()).corder for k in f[g].attrs}
        out[g] = (links, attrs)
    return out


with h5py.File(NAME, "w", libver="latest") as f:
    t = f.create_group("t", track_order=True)
    for n in "abcd":
        t.create_group(n)
    for n in "xyzw":
        t.attrs[n] = np.int32(1)
    del t["a"], t["d"], t.attrs["x"], t.attrs["w"]
    u = f.create_group("u", track_order=True)
    for i in range(12):
        u.create_group(f"k{i:02}")
        u.attrs[f"a{i:02}"] = np.int32(i)
    del u["k00"], u["k11"], u.attrs["a00"], u.attrs["a11"]

with h5py.File(NAME, "r") as f:
    base = corders(f)
assert base["t"] == ({"b": 1, "c": 2}, {"y": 1, "z": 2}), base["t"]
assert base["u"][0] == {f"k{i:02}": i for i in range(1, 11)}
assert base["u"][1] == {f"a{i:02}": i for i in range(1, 11)}

shutil.copy(NAME, "tmp.h5")
with h5py.File("tmp.h5", "r+") as f:
    for g in ["t", "u"]:
        f[g].create_group("e")
        f[g].attrs["q"] = np.int32(9)
with h5py.File("tmp.h5", "r") as f:
    got = corders(f)
os.remove("tmp.h5")
assert got["t"] == ({"b": 1, "c": 2, "e": 4}, {"y": 1, "z": 2, "q": 4}), got["t"]
assert got["u"][0] == dict(base["u"][0], e=12), got["u"][0]
assert got["u"][1] == dict(base["u"][1], q=12), got["u"][1]

shutil.copy(NAME, "tmp.h5")
with h5py.File("tmp.h5", "r+") as f:
    n = f.create_group("n", track_order=True)
    for c in "abc":
        n.create_group(c)
    del n["b"]
    n.create_group("d")
    nid = n.id
    made = {}
    nid.links.iterate(lambda c: made.__setitem__(c.decode(), nid.links.get_info(c).corder))
os.remove("tmp.h5")
assert made == {"a": 0, "c": 2, "d": 3}, made

shutil.copy(NAME, "tmp.h5")
with h5py.File("tmp.h5", "r+") as f:
    del f["t/b"], f["t/c"]
    f["t"].create_group("e")
    f["u/h"] = f["u/k05"]
    del f["u/k05"]
with h5py.File("tmp.h5", "r") as f:
    got = corders(f)
os.remove("tmp.h5")
assert got["t"][0] == {"e": 0}, got["t"]
assert got["u"][0]["h"] == 12 and "k05" not in got["u"][0], got["u"]

print(f"{h5py.version.hdf5_version}: generated {NAME}")
