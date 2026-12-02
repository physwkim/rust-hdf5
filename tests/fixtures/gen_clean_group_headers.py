#!/usr/bin/env python3
"""Generate the fixtures of `tests/clean_group_headers.rs`: files whose group
headers and symbol tables an r+ session that does not change them must leave
where they are, as libhdf5 flushes only dirty cache entries.

  clean_groups.h5  : libver v108. groups "g" (holding "x") and "h", and "d".
  clean_attrs.h5   : libver v108. root attribute "a"; "d" with attribute "b".
  clean_deleted.h5 : libver v108. "y0".."y5", then "y2" and "y4" deleted.
  clean_ctype.h5   : libver v108. committed type "t"; "d" of that type.
  clean_torder.h5  : libver v108. group "g" tracking creation order, holding
                     "z", "y", "x" and attribute "q".
  stab_kept_child.h5 : libver earliest. "d"; group "k" holding "x", whose
                     attribute message is patched to version 9, so a writer
                     that must decode every attribute keeps "k" by its bytes.

libhdf5 1.14.6 and 2.0 leave each byte for byte as it was after an r+ session
that changes nothing, and agree byte for byte on each change below, which
this script replays and checks:

  stab_groups.h5, dataset "g/e" created : root B-tree 136, heap 680, untouched.
  stab_groups.h5, external link "g/e"   : 5568 bytes; "g" converted to link
                                          messages, the root entry for it still
                                          caching the old table.
  stab_groups.h5, "h" deleted           : 5456 bytes, the size it had.
  stab_kept_child.h5, dataset "e"       : the root entry for "k" still caches
                                          its table (type 1, 1440/4096).

Regenerate with:  python3 gen_clean_group_headers.py  (from this dir)
Requires h5py (libhdf5).
"""
import os
import shutil
import struct

import h5py
import numpy as np

V108 = ("v108", "v108")


def made(name, libver, fill):
    with h5py.File(name, "w", libver=libver) as f:
        fill(f)


def groups(f):
    f.create_group("g").create_dataset("x", data=np.arange(5))
    f.create_group("h")
    f.create_dataset("d", data=np.arange(3))


def attrs(f):
    f.attrs["a"] = 1
    f.create_dataset("d", data=np.arange(3)).attrs["b"] = np.arange(4)


def deleted(f):
    for i in range(6):
        f.create_dataset(f"y{i}", data=np.arange(3))
    del f["y2"]
    del f["y4"]


def ctype(f):
    f["t"] = np.dtype("<i4")
    f.create_dataset("d", data=np.arange(3), dtype=f["t"])


def torder(f):
    g = f.create_group("g", track_order=True)
    for n in "zyx":
        g.create_dataset(n, data=np.arange(2))
    g.attrs["q"] = 1


def kept_child(name):
    with h5py.File(name, "w", libver="earliest") as f:
        f.create_dataset("d", data=np.arange(3, dtype="i4"))
        k = f.create_group("k")
        k.create_dataset("x", data=np.arange(2, dtype="i4"))
        k.attrs["a"] = np.int32(7)
        oh = h5py.h5o.get_info(f.id, b"k").addr
    b = bytearray(open(name, "rb").read())
    chunks = [(oh + 16, int.from_bytes(b[oh + 8:oh + 12], "little"))]
    while chunks:
        p, size = chunks.pop(0)
        end = p + size
        while p < end:
            t, sz = struct.unpack("<HH", b[p:p + 4])
            if t == 0x10:
                chunks.append((int.from_bytes(b[p + 8:p + 16], "little"),
                               int.from_bytes(b[p + 16:p + 24], "little")))
            if t == 0x0C:
                assert b[p + 8] == 1
                b[p + 8] = 9
                open(name, "wb").write(b)
                return
            p += 8 + sz
    raise SystemExit("no attribute message in 'k'")


def root_entries(b):
    """{name: (cache type, cached B-tree, cached heap)} of a one-SNOD root."""
    u = lambda o, n=8: int.from_bytes(b[o:o + n], "little")
    btree, heap = u(80), u(88)
    data = u(heap + 24)
    assert b[btree:btree + 4] == b"TREE" and u(btree + 6, 2) == 1
    snod = u(btree + 24 + 8)
    out = {}
    for i in range(u(snod + 6, 2)):
        e = snod + 8 + 40 * i
        s = b[data + u(e):]
        out[s[:s.index(b"\0")].decode()] = (u(e + 16, 4), u(e + 24), u(e + 32))
    return (btree, heap), out


def replay(src, change):
    shutil.copy(src, "tmp.h5")
    with h5py.File("tmp.h5", "r+") as f:
        change(f)
    b = open("tmp.h5", "rb").read()
    os.remove("tmp.h5")
    return b


made("clean_groups.h5", V108, groups)
made("clean_attrs.h5", V108, attrs)
made("clean_deleted.h5", V108, deleted)
made("clean_ctype.h5", V108, ctype)
made("clean_torder.h5", V108, torder)
kept_child("stab_kept_child.h5")

for name in ["clean_groups.h5", "clean_attrs.h5", "clean_deleted.h5",
             "clean_ctype.h5", "clean_torder.h5", "stab_kept_child.h5",
             "stab_groups.h5", "unread_links_stab.h5"]:
    assert replay(name, lambda f: None) == open(name, "rb").read(), name

b = replay("stab_groups.h5",
           lambda f: f.create_dataset("g/e", data=np.arange(50, dtype="i8")))
assert root_entries(b)[0] == (136, 680)
assert b[136:800] == open("stab_groups.h5", "rb").read()[136:800]

b = replay("stab_groups.h5",
           lambda f: f["g"].__setitem__("e", h5py.ExternalLink("stab_plain.h5", "/d")))
assert len(b) == 5568, len(b)
assert root_entries(b)[1]["g"] == (1, 840, 1384)

b = replay("stab_groups.h5", lambda f: f.__delitem__("h"))
assert len(b) == 5456, len(b)
assert sorted(root_entries(b)[1]) == ["d", "g"]

b = replay("stab_kept_child.h5",
           lambda f: f.create_dataset("e", data=np.arange(50, dtype="i8")))
assert root_entries(b)[1]["k"] == (1, 1440, 4096)

print(f"{h5py.version.hdf5_version}: generated clean_*.h5, stab_kept_child.h5")
