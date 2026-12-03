#!/usr/bin/env python3
"""Generate the fixtures of `tests/empty_link_name.rs`: links with an empty
name, which libhdf5 refuses where it turns a symbol table entry into a link
(`H5G__ent_to_link`, H5Gent.c:384-385) and where it decodes a link message
(`H5O__link_decode`, H5Olink.c:200-201), and a soft link message with an
empty value, which the latter refuses too (H5Olink.c:226-227).

  empty_link_name.h5        : libver earliest. "e" with "a" and "v", a soft
                              link whose entry names heap offset 0, the empty
                              string, as its value, which libhdf5 takes; "g"
                              with datasets "a", "m" and "z" (int64[2]), the
                              entry of "m" naming offset 0 as its name; "x".
                              The root's attribute "refs" holds object
                              references to e/a, g/a, g/z and x.
  empty_link_name_latest.h5 : libver latest. "c" (compact) as "g", the link
                              message of "m" given name length 0; "cs"
                              (compact) with "a", "z" and "v", a soft link
                              to "/x" given value length 0; "d" with "a",
                              "z", "f00".."f09" and H (4200 "m"s), so dense,
                              the link message of H a huge heap object given
                              name length 0; "x"; "refs" to c/a, cs/a, d/a
                              and x.

Prints how libhdf5 lists each group, answers each name, visits the file
and names each reference.

Regenerate with:  python3 gen_empty_link_name.py  (from this dir)
Requires h5py (libhdf5).
"""
import ctypes
import struct
import subprocess
import sys

import h5py
import numpy as np

NAME = "empty_link_name.h5"
LATEST = "empty_link_name_latest.h5"
H = "m" * 4200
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
    version-2 object header at `addr`, and where its checksum goes."""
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


def only(hits):
    assert len(hits) == 1, hits
    return hits[0]


def link_body(b, addr, name):
    """Offset of the link message named `name` in the header at `addr`, the
    header's checksum offset, and where the name's length byte is."""
    msgs, end = v2_messages(b, addr)
    for t, at, size in msgs:
        if t != 0x06:
            continue
        flags = b[at + 1]
        p = at + 2 + (1 if flags & 0x08 else 0) + (8 if flags & 0x04 else 0) \
            + (1 if flags & 0x10 else 0)
        assert flags & 3 == 0
        if b[p] == len(name) and bytes(b[p + 1:p + 1 + len(name)]) == name:
            return at, end, p
    raise SystemExit(f"no link {name!r}")


def refs(f, names):
    f.attrs.create("refs", [f[n].ref for n in names], dtype=h5py.ref_dtype)


def addr(f, name):
    return h5py.h5o.get_info(f.id, name.encode()).addr


def main():
    with h5py.File(NAME, "w", libver="earliest") as f:
        e = f.create_group("e")
        e["a"] = np.arange(2)
        e["v"] = h5py.SoftLink("/xyzw")
        g = f.create_group("g")
        for n in ("a", "m", "z"):
            g[n] = np.arange(2)
        f["x"] = np.arange(2)
        refs(f, ["e/a", "g/a", "g/z", "x"])
        m = addr(f, "g/m")
    b = bytearray(open(NAME, "rb").read())
    # Each node entry: name offset, header address, cache type, reserved,
    # scratch; 40 bytes after the node's 8-byte prefix.
    entries = []
    for node in [i for i in range(len(b) - 4) if b[i:i + 4] == b"SNOD"]:
        count = struct.unpack_from("<H", b, node + 6)[0]
        entries += [node + 8 + 40 * k for k in range(count)]
    entry = only([e for e in entries if struct.unpack_from("<Q", b, e + 8)[0] == m])
    heaps = [struct.unpack_from("<Q", b, h + 24)[0]
             for h in range(len(b) - 4) if b[h:h + 4] == b"HEAP"]
    off = struct.unpack_from("<Q", b, entry)[0]
    data = only([d for d in heaps if bytes(b[d + off:d + off + 2]) == b"m\0"])
    assert b[data] == 0
    struct.pack_into("<Q", b, entry, 0)
    # The soft link's entry: cache type 2, its value's heap offset first in
    # the scratch pad.
    soft = only([e for e in entries if struct.unpack_from("<I", b, e + 16)[0] == 2])
    value = struct.unpack_from("<I", b, soft + 24)[0]
    assert any(bytes(b[d + value:d + value + 6]) == b"/xyzw\0" for d in heaps)
    struct.pack_into("<I", b, soft + 24, 0)
    open(NAME, "wb").write(b)

    with h5py.File(LATEST, "w", libver="latest") as f:
        c = f.create_group("c")
        for n in ("a", "m", "z"):
            c[n] = np.arange(2)
        cs = f.create_group("cs")
        cs["a"] = np.arange(2)
        cs["z"] = np.arange(2)
        cs["v"] = h5py.SoftLink("/x")
        d = f.create_group("d")
        for n in ["a", "z"] + [f"f{i:02}" for i in range(10)] + [H]:
            d[n] = np.arange(2)
        f["x"] = np.arange(2)
        refs(f, ["c/a", "cs/a", "d/a", "x"])
        oh = {n: addr(f, n) for n in ("c", "cs")}
    b = bytearray(open(LATEST, "rb").read())
    at, end, p = link_body(b, oh["c"], b"m")
    b[p] = 0
    b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[oh["c"]:end])))
    at, end, p = link_body(b, oh["cs"], b"v")
    value = p + 1 + 1
    assert bytes(b[value + 2:value + 4]) == b"/x"
    b[value:value + 2] = b"\0\0"
    b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[oh["cs"]:end])))
    name = only([i for i in range(len(b)) if b[i:i + len(H)] == H.encode()])
    # Version, flags (a two-byte name length), the length, then the name.
    assert b[name - 4] == 1 and b[name - 3] & 3 == 1
    b[name - 2:name] = b"\0\0"
    open(LATEST, "wb").write(b)
    # Each report runs in a fresh process: libhdf5 1.14.6 at times crashes
    # meeting these links (2.0 has not), most often in the process that
    # wrote them; a report that dies is rerun by `gen_empty_link_name.py
    # <file>`.
    for path in (NAME, LATEST):
        done = subprocess.run([sys.executable, "-I", "-B", __file__, path])
        if done.returncode:
            print(f"  report of {path} died: {done.returncode}")


def literate(path, group):
    """What `H5Literate2` by name lists of `group` before it ends, and what
    it returns; h5py's own iteration crashes on the entry libhdf5 refuses."""
    lib = next(line.split()[-1] for line in open("/proc/self/maps")
               if "libhdf5" in line and ".so" in line and "_hl" not in line)
    H = ctypes.CDLL(lib)
    hid = ctypes.c_int64
    H.H5open()
    H.H5Eset_auto2(hid(0), None, None)
    H.H5Fopen.restype = hid
    H.H5Fopen.argtypes = [ctypes.c_char_p, ctypes.c_uint, hid]
    H.H5Gopen2.restype = hid
    H.H5Gopen2.argtypes = [hid, ctypes.c_char_p, hid]
    H.H5Gclose.argtypes = [hid]
    H.H5Fclose.argtypes = [hid]
    CB = ctypes.CFUNCTYPE(ctypes.c_int, hid, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)
    H.H5Literate2.argtypes = [hid, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
                              CB, ctypes.c_void_p]
    seen = []
    cb = CB(lambda g, n, i, d: (seen.append(n[:8].decode()), 0)[1])
    fid = H.H5Fopen(path.encode(), 0, 0)
    gid = H.H5Gopen2(fid, group.encode(), 0)
    ret = H.H5Literate2(gid, 0, 0, ctypes.byref(ctypes.c_uint64(0)), cb, None)
    H.H5Gclose(gid)
    H.H5Fclose(fid)
    return seen, ret


def report(path):
    with h5py.File(path, "r") as f:
        print(h5py.version.hdf5_version, path)
        groups = [n for n in ("e", "g", "c", "cs", "d") if n in f]
        for name in groups:
            g = f[name]
            answers = {}
            for n in [b"a", b"m", b"z", b"v", b"f00", H.encode(), b"zz"]:
                try:
                    answers[n[:8].decode()] = g.id.links.exists(n)
                except Exception as e:
                    answers[n[:8].decode()] = type(e).__name__
            print(" ", name, "H5Literate2", literate(path, name), "exists", answers)
            if name == "e":
                print("   e/v value", repr(g.get("v", getlink=True).path), "follows to", g["v"].name)
        try:
            h5py.h5o.visit(f.id, lambda n: None)
            print("  visit ok")
        except Exception as e:
            print("  visit", type(e).__name__, e)
        names = []
        for r in f.attrs["refs"]:
            try:
                names.append(h5py.h5r.get_name(r, f.id).decode())
            except Exception as e:
                names.append(type(e).__name__)
        print("  refs", names)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        main()
