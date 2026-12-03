#!/usr/bin/env python3
"""Generate the fixtures of `tests/reference_name_search.rs`: files where
libhdf5's search for an object's name by its address (H5Rget_name) meets
something it cannot read, one place it can meet it per file. Each file's root
attribute "refs" holds object references to the objects listed, in order.

  reference_name_search_header.h5 (libver latest, compact root):
    a, g/x, time, bad, b, g : "time" a float32 whose datatype message is
                             retyped as a 32-bit time type; "bad" a dataset
                             whose object header has version 9
  reference_name_search_compact.h5 (libver latest, compact root):
    a, g, g/g1, g/g3, b    : "g" a compact group of g1, g2, g3, its link
                             message for "g2" given version 9
  reference_name_search_dense.h5 (libver latest, compact root):
    a, g, g/d00 .. g/d09, g/<H>, b : "g" a dense group, "<H>" a name of 4200
                             "h", whose link message is a huge heap object,
                             given version 9
  reference_name_search_node.h5 (libver latest, compact root):
    a, g, g/d00 .. g/d19, b : "g" a dense group of d00..d19 and 180 soft
                             links, its name index an internal node over
                             five leaves; the second leaf in index order
                             fails its checksum
  reference_name_search_stab.h5 (libver earliest, symbol tables):
    a, g, g/e00 .. g/e11, b : "g" holds e00..e11 over two symbol table
                             nodes; in the one holding e11, the entry after
                             its first names past the local heap
  reference_name_search_unnamed.h5 (libver latest):
    a, gone                : "gone" unlinked after its reference was taken

Regenerate with:  python3 gen_reference_name_search.py  (from this dir)
Requires h5py (libhdf5).
"""
import struct

import h5py
import numpy as np

M = 0xFFFFFFFF


def rot(x, k):
    return ((x << k) | (x >> (32 - k))) & M


def lookup3(key):
    """Jenkins lookup3 hashlittle, the checksum of v2+ metadata blocks."""
    n = len(key)
    a = b = c = (0xDEADBEEF + n) & M
    i = 0
    while n > 12:
        a = (a + int.from_bytes(key[i:i + 4], "little")) & M
        b = (b + int.from_bytes(key[i + 4:i + 8], "little")) & M
        c = (c + int.from_bytes(key[i + 8:i + 12], "little")) & M
        a = (a - c) & M; a ^= rot(c, 4); c = (c + b) & M
        b = (b - a) & M; b ^= rot(a, 6); a = (a + c) & M
        c = (c - b) & M; c ^= rot(b, 8); b = (b + a) & M
        a = (a - c) & M; a ^= rot(c, 16); c = (c + b) & M
        b = (b - a) & M; b ^= rot(a, 19); a = (a + c) & M
        c = (c - b) & M; c ^= rot(b, 4); b = (b + a) & M
        n -= 12
        i += 12
    if n == 0:
        return c
    tail = bytes(key[i:i + n]) + bytes(12 - n)
    a = (a + int.from_bytes(tail[0:4], "little")) & M
    b = (b + int.from_bytes(tail[4:8], "little")) & M
    c = (c + int.from_bytes(tail[8:12], "little")) & M
    c ^= b; c = (c - rot(b, 14)) & M
    a ^= c; a = (a - rot(c, 11)) & M
    b ^= a; b = (b - rot(a, 25)) & M
    c ^= b; c = (c - rot(b, 16)) & M
    a ^= c; a = (a - rot(c, 4)) & M
    b ^= a; b = (b - rot(a, 14)) & M
    c ^= b; c = (c - rot(b, 24)) & M
    return c


def v2_messages(b, addr):
    """(type, body offset, body size) of each message in chunk 0 of the
    version-2 object header at `addr`."""
    assert b[addr:addr + 4] == b"OHDR" and b[addr + 4] == 2
    flags = b[addr + 5]
    p = addr + 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)
    n = 1 << (flags & 3)
    end = p + n + int.from_bytes(b[p:p + n], "little")
    p += n
    out = []
    while p + 4 <= end:
        t, size = b[p], int.from_bytes(b[p + 1:p + 3], "little")
        p += 4 + (2 if flags & 0x04 else 0)
        out.append((t, p, size))
        p += size
    return out, end


def reseal(b, addr, end):
    b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[addr:end])))


def header_addr(f, name):
    return h5py.h5o.get_info(f[name].id).addr


def only(hits):
    assert len(hits) == 1, hits
    return hits[0]


def refs(f, names):
    f.attrs.create("refs", [f[n].ref for n in names], dtype=h5py.ref_dtype)


def small(f, name):
    f.create_dataset(name, data=np.arange(2, dtype="<i4"))


HUGE = "h" * 4200

with h5py.File("reference_name_search_header.h5", "w", libver="latest") as f:
    small(f, "a")
    small(f.create_group("g"), "x")
    f["time"] = np.arange(4, dtype="<f4")
    small(f, "bad")
    small(f, "b")
    refs(f, ["a", "g/x", "time", "bad", "b", "g"])
    time, bad = header_addr(f, "time"), header_addr(f, "bad")
b = bytearray(open("reference_name_search_header.h5", "rb").read())
msgs, end = v2_messages(b, time)
at = only([at for t, at, _ in msgs if t == 0x03])
assert b[at] == 0x11 and int.from_bytes(b[at + 4:at + 8], "little") == 4
# Version 1 float rewritten as a version-1 time type of 32 bits
# (H5Odtype.c:280-282), the float's other property bytes left unread.
b[at:at + 4] = bytes([0x12, 0, 0, 0])
b[at + 8:at + 10] = bytes([32, 0])
reseal(b, time, end)
b[bad + 4] = 9
open("reference_name_search_header.h5", "wb").write(b)

with h5py.File("reference_name_search_compact.h5", "w", libver="latest") as f:
    small(f, "a")
    g = f.create_group("g")
    for n in ["g1", "g2", "g3"]:
        small(g, n)
    small(f, "b")
    refs(f, ["a", "g", "g/g1", "g/g3", "b"])
    g = header_addr(f, "g")
b = bytearray(open("reference_name_search_compact.h5", "rb").read())
msgs, end = v2_messages(b, g)
at = only([at for t, at, size in msgs if t == 0x06 and b"g2" in bytes(b[at:at + size])])
assert b[at] == 1
b[at] = 9
reseal(b, g, end)
open("reference_name_search_compact.h5", "wb").write(b)

DENSE = [f"d{i:02}" for i in range(10)]
with h5py.File("reference_name_search_dense.h5", "w", libver="latest") as f:
    small(f, "a")
    g = f.create_group("g")
    for n in DENSE + [HUGE]:
        small(g, n)
    small(f, "b")
    refs(f, ["a", "g"] + [f"g/{n}" for n in DENSE] + [f"g/{HUGE}", "b"])
b = bytearray(open("reference_name_search_dense.h5", "rb").read())
name = only([i for i in range(len(b)) if b[i:i + len(HUGE)] == HUGE.encode()])
# Version, flags (a two-byte name length), the length, then the name.
assert b[name - 4] == 1 and b[name - 3] & 3 == 1
b[name - 4] = 9
open("reference_name_search_dense.h5", "wb").write(b)

NODE = [f"d{i:02}" for i in range(20)]
with h5py.File("reference_name_search_node.h5", "w", libver="latest") as f:
    small(f, "a")
    g = f.create_group("g")
    for n in NODE:
        small(g, n)
    for i in range(180):
        g[f"s{i:03}"] = h5py.SoftLink("/a")
    small(f, "b")
    refs(f, ["a", "g"] + [f"g/{n}" for n in NODE] + ["b"])
b = bytearray(open("reference_name_search_node.h5", "rb").read())
# The name index's nodes (record type 5), the leaves in index order by the
# hash their first record starts with.
leaves = [i for i in range(len(b) - 4) if b[i:i + 4] == b"BTLF" and b[i + 5] == 5]
inner = [i for i in range(len(b) - 4) if b[i:i + 4] == b"BTIN" and b[i + 5] == 5]
assert len(leaves) == 5 and len(inner) == 1
leaf = sorted(leaves, key=lambda at: struct.unpack_from("<I", b, at + 6)[0])[1]
b[leaf + 6] ^= 0xFF
open("reference_name_search_node.h5", "wb").write(b)

STAB = [f"e{i:02}" for i in range(12)]
with h5py.File("reference_name_search_stab.h5", "w", libver="earliest") as f:
    small(f, "a")
    g = f.create_group("g")
    for n in STAB:
        small(g, n)
    small(f, "b")
    refs(f, ["a", "g"] + [f"g/{n}" for n in STAB] + ["b"])
b = bytearray(open("reference_name_search_stab.h5", "rb").read())
nodes = [i for i in range(len(b) - 4) if b[i:i + 4] == b"SNOD"]
heaps = [struct.unpack_from("<Q", b, i + 24)[0]
         for i in range(len(b) - 4) if b[i:i + 4] == b"HEAP"]


def entry_name(data, offset):
    end = b.index(b"\0", data + offset)
    return bytes(b[data + offset:end])


# The node whose entries name "e11", in the heap of g: its second entry's
# name offset (the first 8 bytes of a 40-byte entry after the 8-byte prefix).
last = []
for node in nodes:
    count = struct.unpack_from("<H", b, node + 6)[0]
    offsets = [struct.unpack_from("<Q", b, node + 8 + 40 * k)[0] for k in range(count)]
    for data in heaps:
        if b"e11" in [entry_name(data, o) for o in offsets if data + o < len(b)]:
            last.append((node, count))
node, count = only(last)
assert count >= 2
struct.pack_into("<Q", b, node + 8 + 40, 0xFFFFFFFF)
open("reference_name_search_stab.h5", "wb").write(b)

with h5py.File("reference_name_search_unnamed.h5", "w", libver="latest") as f:
    small(f, "a")
    small(f, "gone")
    refs(f, ["a", "gone"])
    del f["gone"]
