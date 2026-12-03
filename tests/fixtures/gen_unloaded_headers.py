#!/usr/bin/env python3
"""Generate the fixtures of `tests/unloaded_headers.rs`: objects whose
object header does not load, so `H5Ovisit` fails at them (it loads every
object it reaches for its type) while a listing of names does not.

  unloaded_headers.h5 : libver earliest. "a" int64[2]; group "g" with "in"
                        int64[2] and "hdr_bad" int64[2], whose object
                        header has version 9.
  unloaded_write.h5   : libver earliest. "a" int64[2]; "unknown_w"
                        int64[2], whose attribute message is retyped 0x1f,
                        unknown, and flagged fail-if-unknown-and-open-for-
                        write, so its header loads only for a read-only open.

Prints how libhdf5 visits each file, opened read-only and for writing,
loading each object's basic info only (H5Ovisit3 with H5O_INFO_BASIC).

Regenerate with:  python3 gen_unloaded_headers.py  (from this dir)
Requires h5py (libhdf5).
"""
import ctypes
import shutil
import struct
import sys
import tempfile

import h5py
import numpy as np

HEADERS = "unloaded_headers.h5"
WRITE = "unloaded_write.h5"


def v1_messages(b, oh):
    """(type, message header offset) of each message of the v1 header at
    `oh`, its continuation chunks included."""
    size = int.from_bytes(b[oh + 8:oh + 12], "little")
    chunks, out = [(oh + 16, oh + 16 + size)], []
    while chunks:
        p, end = chunks.pop(0)
        while p + 8 <= end:
            t, sz = struct.unpack("<HH", b[p:p + 4])
            out.append((t, p))
            if t == 0x10:
                ca, cl = struct.unpack("<QQ", b[p + 8:p + 24])
                chunks.append((ca, ca + cl))
            p += 8 + sz
    return out


def main():
    with h5py.File(HEADERS, "w", libver="earliest") as f:
        f["a"] = np.arange(2)
        g = f.create_group("g")
        g["in"] = np.arange(2)
        g["hdr_bad"] = np.arange(2)
        bad = h5py.h5o.get_info(f.id, b"g/hdr_bad").addr
    b = bytearray(open(HEADERS, "rb").read())
    assert b[bad] == 1
    b[bad] = 9
    open(HEADERS, "wb").write(b)

    with h5py.File(WRITE, "w", libver="earliest") as f:
        f["a"] = np.arange(2)
        f["unknown_w"] = np.arange(2)
        f["unknown_w"].attrs["zq_u"] = np.int32(1)
        oh = h5py.h5o.get_info(f.id, b"unknown_w").addr
    b = bytearray(open(WRITE, "rb").read())
    (at,) = [p for t, p in v1_messages(b, oh) if t == 0x0C]
    b[at:at + 2] = struct.pack("<H", 0x1F)
    b[at + 4] |= 0x08
    open(WRITE, "wb").write(b)
    for path in (HEADERS, WRITE):
        report(path)


def report(path):
    lib = next(line.split()[-1] for line in open("/proc/self/maps") if "libhdf5" in line and ".so" in line)
    H = ctypes.CDLL(lib)
    hid = ctypes.c_int64
    H.H5open()
    H.H5Eset_auto2(hid(0), None, None)
    H.H5Fopen.restype = hid
    H.H5Fopen.argtypes = [ctypes.c_char_p, ctypes.c_uint, hid]
    H.H5Fclose.argtypes = [hid]
    CB = ctypes.CFUNCTYPE(ctypes.c_int, hid, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)
    H.H5Ovisit3.argtypes = [hid, ctypes.c_int, ctypes.c_int, CB, ctypes.c_void_p, ctypes.c_uint]
    H.H5Lvisit2.argtypes = [hid, ctypes.c_int, ctypes.c_int, CB, ctypes.c_void_p]
    seen = []
    cb = CB(lambda o, n, i, d: (seen.append(n.decode()), 0)[1])
    with tempfile.TemporaryDirectory() as tmp:
        for mode, flag in (("r", 0), ("r+", 1)):
            at = path if flag == 0 else shutil.copy(path, f"{tmp}/w.h5")
            fid = H.H5Fopen(at.encode(), flag, 0)
            seen.clear()
            ovisit = H.H5Ovisit3(fid, 0, 0, cb, None, 1)
            objects = list(seen)
            lvisit = H.H5Lvisit2(fid, 0, 0, cb, None)
            H.H5Fclose(fid)
            with h5py.File(at, "r") as f:
                names = list(f["g"]) if "g" in f else list(f)
            print(h5py.version.hdf5_version, path, mode, "H5Ovisit3:", ovisit, objects,
                  "H5Lvisit2:", lvisit, "names:", names)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1])
    else:
        main()
