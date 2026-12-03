#!/usr/bin/env python3
"""Generate the fixture of `tests/btree_keys.rs`: symbol-table groups whose
B-tree has a bad key or node, which libhdf5 meets only on the lookups whose
search in the tree compares against that key or descends into that node.

  btree_keys.h5 : libver earliest, so every group is a symbol table.
    "k"      : datasets "n00".."n23" over five nodes, the root's key 2
               ("n07") at an offset past the end of the local heap.
    "w"      : as "k", the root's key 3 ("n11") naming "n05" instead.
    "deep_k" : hard links "n000".."n299" to "/x" under a two-level tree,
               key 14 ("n167") of the root's second child past the heap.
    "deep_n" : as "deep_k", the root's third child not a B-tree node.
  btree_keys_visit.h5 : libver earliest; "w" as above and "x", so the only
                        part a file visit meets that is not found is a name
                        of "w"; the root's attribute "refs" holds object
                        references to w/n05, w/n07, w/n09, w/n15 and x.

Prints, per group, how libhdf5 lists it and answers each name, and the
names libhdf5 gives the references.

Regenerate with:  python3 gen_btree_keys.py  (from this dir)
Requires h5py (libhdf5).
"""
import struct
import sys

import h5py
import numpy as np

NAME = "btree_keys.h5"
VISIT = "btree_keys_visit.h5"
BAD = 0xFFFFFF
REFS = ["w/n05", "w/n07", "w/n09", "w/n15", "x"]


def stab(b, oh):
    """(B-tree, local heap) of the v1 object header at `oh`."""
    p = oh + 16
    while True:
        t, sz = struct.unpack("<HH", b[p:p + 4])
        if t == 0x11:
            return struct.unpack("<QQ", b[p + 8:p + 24])
        p += 8 + sz


def key_at(node, i):
    return node + 24 + 16 * i


def child(b, node, i):
    at = key_at(node, i) + 8
    return struct.unpack("<Q", b[at:at + 8])[0]


def name_offset(b, heap_data, size, name):
    data = bytes(b[heap_data:heap_data + size])
    return data.index(b"\0" + name + b"\0") + 1


def misdirect(b, oh):
    """Make the root key 3 of the group at `oh` name "n05" instead of "n11"."""
    btree, heap = stab(b, oh)
    size = struct.unpack("<Q", b[heap + 8:heap + 16])[0]
    data = struct.unpack("<Q", b[heap + 24:heap + 32])[0]
    assert b[btree + 5] == 0 and struct.unpack("<H", b[btree + 6:btree + 8])[0] == 5
    b[key_at(btree, 3):key_at(btree, 3) + 8] = struct.pack("<Q", name_offset(b, data, size, b"n05"))


def visit_file():
    with h5py.File(VISIT, "w", libver="earliest") as f:
        g = f.create_group("w")
        for i in range(24):
            g[f"n{i:02}"] = np.arange(1)
        f["x"] = np.arange(1)
        f.attrs.create("refs", [f[n].ref for n in REFS], dtype=h5py.ref_dtype)
        oh = h5py.h5o.get_info(f.id, b"w").addr
    b = bytearray(open(VISIT, "rb").read())
    misdirect(b, oh)
    open(VISIT, "wb").write(b)


def main():
    with h5py.File(NAME, "w", libver="earliest") as f:
        for group in ("k", "w"):
            g = f.create_group(group)
            for i in range(24):
                g[f"n{i:02}"] = np.arange(1)
        x = f.create_dataset("x", data=np.arange(1))
        for group in ("deep_k", "deep_n"):
            g = f.create_group(group)
            for i in range(300):
                g[f"n{i:03}"] = x
        oh = {n: h5py.h5o.get_info(f.id, n.encode()).addr for n in ("k", "w", "deep_k", "deep_n")}
    b = bytearray(open(NAME, "rb").read())
    heaps = {}
    for group, addr in oh.items():
        btree, heap = stab(b, addr)
        assert b[btree:btree + 4] == b"TREE" and b[heap:heap + 4] == b"HEAP"
        size = struct.unpack("<Q", b[heap + 8:heap + 16])[0]
        data = struct.unpack("<Q", b[heap + 24:heap + 32])[0]
        heaps[group] = (btree, data, size)

    btree, _, _ = heaps["k"]
    assert b[btree + 5] == 0 and struct.unpack("<H", b[btree + 6:btree + 8])[0] == 5
    b[key_at(btree, 2):key_at(btree, 2) + 8] = struct.pack("<Q", BAD)

    misdirect(b, oh["w"])

    btree, _, _ = heaps["deep_k"]
    assert b[btree + 5] == 1
    second = child(b, btree, 1)
    assert b[second:second + 4] == b"TREE" and b[second + 5] == 0
    b[key_at(second, 14):key_at(second, 14) + 8] = struct.pack("<Q", BAD)

    btree, _, _ = heaps["deep_n"]
    third = child(b, btree, 2)
    assert b[third:third + 4] == b"TREE"
    b[third:third + 4] = b"XXXX"
    open(NAME, "wb").write(b)
    visit_file()
    report(NAME)
    report(VISIT)


def report(path):
    with h5py.File(path, "r") as f:
        print(h5py.version.hdf5_version, path)
        for group in [g for g in ("k", "w", "deep_k", "deep_n") if g in f]:
            g = f[group]
            try:
                listing = len(list(g))
            except Exception as e:
                listing = type(e).__name__
            answers = {}
            for i in range(24 if len(group) == 1 else 300):
                n = f"n{i:02}" if len(group) == 1 else f"n{i:03}"
                try:
                    answers.setdefault(n in g, []).append(n)
                except Exception:
                    answers.setdefault("error", []).append(n)
            spans = {k: (v[0], v[-1], len(v)) for k, v in answers.items()}
            print(group, "listing:", listing, "answers:", spans)
        if "refs" in f.attrs:
            names = []
            for r in f.attrs["refs"]:
                try:
                    names.append(h5py.h5r.get_name(r, f.id).decode())
                except Exception as e:
                    names.append(type(e).__name__)
            print("reference names:", names)
        for op in (h5py.h5o.visit, f.id.links.visit):
            try:
                op(f.id, lambda *a: None) if op is h5py.h5o.visit else op(lambda *a: None)
                print(op.__name__, "ok")
            except Exception as e:
                print(op.__name__, type(e).__name__, str(e)[:80])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        main()
