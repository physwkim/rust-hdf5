#!/usr/bin/env python3
"""Generate the fixture of `tests/creation_index_bound.rs`: groups whose
attribute and link creation-order counters stand at the attribute bound,
65535 (H5O_MAX_CRT_ORDER_IDX), and libhdf5's answer to the next create.

  creation_index_bound.h5 : libver latest, every group tracking creation
      order. "full": attributes "a" (index 0) and "b" (patched to 65534),
      its attribute info's counter patched to 65535. "edge": the same one
      short, "b" at 65533 and the counter at 65534. "gone": as "full",
      then "b" deleted by libhdf5, which keeps the counter. "gap": "a"
      (0) and "b" (1) with the counter patched to 65535. "dense":
      attributes "a0".."a8" in dense storage, "a8" patched to 65534 in both
      of its v2 B-tree records and the counter to 65535. "links": soft
      links "p" (order 0) and "q" (patched to 65534) to "/x", its link
      info's counter patched to 65535. "eight" and "seven": compact
      attributes "a0".."a7" and "a0".."a6", the counter patched to 65535;
      "eight" fills the set to max_compact. Group "x". Each header is
      resealed.
  creation_index_bound.txt : on a copy opened "r+", each op in OPS, in
      order, and what libhdf5 answers: "ok" or "ERR" for a create or a
      write, the creation index of what a create made, then the attributes
      and the links each group lists, in creation order (each create's
      name sorts before or after the others so that the order shows).

Regenerate with:  python3 gen_creation_index_bound.py  (from this dir)
Requires h5py (libhdf5).
"""
import shutil
import struct
import tempfile

import h5py
import numpy as np

NAME = "creation_index_bound.h5"
PLAN = "creation_index_bound.txt"
M = 0xFFFFFFFF
OPS = [
    ("attr", "full", "c"), ("write", "full", "b"), ("attr", "edge", "0"),
    ("attr", "edge", "d"), ("attr", "gone", "c"), ("attr", "gap", "c"),
    ("attr", "dense", "b"),
    ("write", "dense", "a8"), ("attr", "eight", "z"), ("attr", "seven", "z"),
    ("link", "links", "s"), ("link", "links", "r"),
]
GROUPS = ("full", "edge", "gone", "gap", "dense", "links")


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


def patch(b, at, new, sig):
    """Overwrite b[at:] with `new`, then reseal the checksummed block with
    signature `sig` that holds it (None for an unchecksummed v1 node)."""
    if sig is None:
        b[at:at + len(new)] = new
        return
    start = bytes(b).rfind(sig, 0, at)
    if sig == b"OHDR":
        # The message may sit in one of the header's continuation chunks.
        start = max(start, bytes(b).rfind(b"OCHK", 0, at))
    end = next(e for e in range(at + len(new), start + 65536)
               if struct.unpack("<I", bytes(b[e:e + 4]))[0] == lookup3(bytes(b[start:e])))
    b[at:at + len(new)] = new
    b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[start:end])))


def v2_messages(b, oh):
    """(type, body offset, size) of each message of a v2 header, chunk 0
    then each continuation chunk."""
    assert b[oh:oh + 4] == b"OHDR"
    flags = b[oh + 5]
    q = oh + 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)
    width = 1 << (flags & 3)
    end = q + width + int.from_bytes(b[q:q + width], "little")
    q += width
    hdr = 4 + (2 if flags & 0x04 else 0)
    chunks = [(q, end)]
    while chunks:
        q, end = chunks.pop(0)
        while q + hdr <= end:
            t, sz = b[q], struct.unpack("<H", b[q + 1:q + 3])[0]
            if t == 0x10:
                at, size = struct.unpack("<QQ", b[q + hdr:q + hdr + 16])
                assert b[at:at + 4] == b"OCHK"
                chunks.append((at + 4, at + size - 4))
            yield t, q + hdr, sz
            q += hdr + sz


def header(f, name):
    return h5py.h5o.get_info(f[name].id).addr


def attr_message(b, oh, name):
    for t, body, _ in v2_messages(b, oh):
        size = struct.unpack("<H", b[body + 2:body + 4])[0]
        at = body + (9 if b[body] == 3 else 8)
        if t == 0x0C and b[at:at + size] == name.encode() + b"\0":
            return body
    raise KeyError(name)


def link_message(b, oh, name):
    for t, body, _ in v2_messages(b, oh):
        flags = b[body + 1]
        if t != 0x06 or not flags & 0x04:
            continue
        q = body + 2 + (1 if flags & 0x08 else 0)
        corder = q
        q += 8 + (1 if flags & 0x10 else 0)
        width = 1 << (flags & 3)
        n = int.from_bytes(b[q:q + width], "little")
        if b[q + width:q + width + n] == name.encode():
            return corder
    raise KeyError(name)


def dense_record(b, kind, size, corder):
    """The creation order field of the record holding `corder` in the one
    v2 B-tree leaf of record type `kind` (8: attribute names, 9: attribute
    creation order); a record is a heap ID, flags, then that field."""
    leaf = bytes(b).index(b"BTLF\0" + bytes([kind])) + 6
    for at in range(leaf, leaf + 9 * size, size):
        if struct.unpack("<I", b[at + 9:at + 13])[0] == corder:
            return at + 9
    raise KeyError(corder)


def info_message(b, oh, kind):
    (body,) = [body for t, body, _ in v2_messages(b, oh) if t == kind]
    assert b[body] == 0 and b[body + 1] & 1
    return body + 2


def make():
    with h5py.File(NAME, "w", libver="latest", track_order=True) as f:
        f.create_group("x")
        for name in ("full", "edge", "gone", "gap"):
            g = f.create_group(name, track_order=True)
            g.attrs["a"] = np.int32(1)
            g.attrs["b"] = np.int32(2)
        g = f.create_group("dense", track_order=True)
        for i in range(9):
            g.attrs[f"a{i}"] = np.int32(i)
        for name, count in (("eight", 8), ("seven", 7)):
            g = f.create_group(name, track_order=True)
            for i in range(count):
                g.attrs[f"a{i}"] = np.int32(i)
        g = f.create_group("links", track_order=True)
        g["p"] = h5py.SoftLink("/x")
        g["q"] = h5py.SoftLink("/x")
        ohs = {n: header(f, n) for n in GROUPS + ("eight", "seven")}
    b = bytearray(open(NAME, "rb").read())
    for name, top in (("full", 65535), ("edge", 65534), ("gone", 65535)):
        oh = ohs[name]
        patch(b, attr_message(b, oh, "b") - 2, struct.pack("<H", top - 1), b"OHDR")
        patch(b, info_message(b, oh, 0x15), struct.pack("<H", top), b"OHDR")
    for name in ("gap", "eight", "seven"):
        patch(b, info_message(b, ohs[name], 0x15), struct.pack("<H", 65535), b"OHDR")
    for kind, size in ((8, 17), (9, 13)):
        patch(b, dense_record(b, kind, size, 8), struct.pack("<I", 65534), b"BTLF")
    patch(b, info_message(b, ohs["dense"], 0x15), struct.pack("<H", 65535), b"OHDR")
    oh = ohs["links"]
    patch(b, link_message(b, oh, "q"), struct.pack("<q", 65534), b"OHDR")
    patch(b, info_message(b, oh, 0x02), struct.pack("<q", 65535), b"OHDR")
    open(NAME, "wb").write(b)
    with h5py.File(NAME, "r+") as f:
        del f["gone"].attrs["b"]


def answer(fn):
    try:
        return fn()
    except (AttributeError, NameError, TypeError):
        raise
    except Exception:
        return "ERR"


def ops():
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        copy = shutil.copy(NAME, tmp)
        with h5py.File(copy, "r+") as f:
            for op, group, name in OPS:
                g = f[group]
                run = {
                    "attr": lambda: g.attrs.create(name, np.int32(3)),
                    "write": lambda: g.attrs.modify(name, np.int32(4)),
                    "link": lambda: g.__setitem__(name, h5py.SoftLink("/x")),
                }[op]
                got = answer(run)
                if got != "ERR":
                    got = "ok"
                    if op == "attr":
                        got = str(h5py.h5a.get_info(g.id, name.encode()).corder)
                    if op == "link":
                        got = str(g.id.links.get_info(name.encode()).corder)
                out.append(f"{op} {group} {name} {got}")
        with h5py.File(copy, "r") as f:
            for group in GROUPS:
                g = f[group]
                attrs = ",".join(f"{n}={g.attrs[n]}" for n in g.attrs)
                out.append(f"names {group} {attrs or '-'} {','.join(g) or '-'}")
    return out


def main():
    make()
    open(PLAN, "w").write("\n".join(ops()) + "\n")


if __name__ == "__main__":
    main()
