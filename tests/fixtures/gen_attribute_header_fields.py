#!/usr/bin/env python3
"""Generate the fixtures of `tests/attribute_header_fields.rs`: int32[4]
datasets carrying compact attributes "a" = 7 then "b" = 8, with the header
fields of "a"'s message patched.

  attribute_header_fields_v1.h5 : attribute message version 1 (libver
                                  earliest), its name padded to 8 bytes.
    "unused_byte"        byte 1, unused before version 2, set to 0x01.
    "name_len_1"         name length 1: the name "a\\0" stored as before.
    "name_len_0"         name length 0.
    "name_nul"           name length 3: a NUL inside the name's first 2 bytes.
    "name_unterminated"  name length 2, its terminator stored as "x".
  attribute_header_fields_v2.h5 : attribute message version 3 (libver
                                  latest), each patched chunk resealed.
    "unknown_flag"       flag bit 2 set beside the two shared-field bits.
    "unknown_flag_typed" "a" of committed int32 "t", its flags 0x01 made
                         0x05.

Regenerate with:  python3 gen_attribute_header_fields.py  (from this dir);
check another libhdf5 against the files with an argument "check".
Requires h5py (libhdf5).
"""
import os
import struct
import sys

import h5py
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "gen_null_message_write_back.py")).read()
exec(src[:src.index("OPENED = ")])

FILES = {
    "attribute_header_fields_v1.h5": ("earliest", 1, ["unused_byte", "name_len_1", "name_len_0",
                                                     "name_nul", "name_unterminated"]),
    "attribute_header_fields_v2.h5": ("latest", 3, ["unknown_flag", "unknown_flag_typed"]),
}


def patch(b, body, how):
    if how == "unused_byte":
        b[body + 1] = 0x01
    elif how == "unknown_flag":
        b[body + 1] = 0x04
    elif how == "unknown_flag_typed":
        b[body + 1] = 0x05
    elif how == "name_len_1":
        struct.pack_into("<H", b, body + 2, 1)
    elif how == "name_len_0":
        struct.pack_into("<H", b, body + 2, 0)
    elif how == "name_nul":
        struct.pack_into("<H", b, body + 2, 3)
    elif how == "name_unterminated":
        b[body + 9] = ord("x")


def build():
    for out, (libver, version, names) in FILES.items():
        with h5py.File(out, "w", libver=libver) as f:
            if libver == "latest":
                f["t"] = np.dtype("<i4")
            for n in names:
                d = f.create_dataset(n, data=np.arange(4, dtype="<i4"))
                if n == "unknown_flag_typed":
                    d.attrs.create("a", 7, dtype=f["t"])
                else:
                    d.attrs["a"] = np.int32(7)
                d.attrs["b"] = np.int32(8)
            addrs = {n: h5py.h5g.get_objinfo(f.id, n.encode()).objno[0] for n in names}
        b = bytearray(open(out, "rb").read())
        for n in names:
            cs, v2 = chunks(b, addrs[n])
            hdr = 4 if v2 else 8
            name_at = 9 if version >= 3 else 8
            hit = [(c, at + hdr) for c in cs for at, t, size in messages(b, c, v2)
                   if t == 0x0C and b[at + hdr + name_at:at + hdr + name_at + 2] == b"a\x00"]
            assert len(hit) == 1, (out, n, hit)
            c, body = hit[0]
            flags = 1 if n == "unknown_flag_typed" else 0
            assert (b[body], b[body + 1], struct.unpack_from("<H", b, body + 2)[0]) == \
                (version, flags, 2), (out, n)
            patch(b, body, n)
            if v2:
                end = c[0] + c[1] - 4
                b[end:end + 4] = struct.pack("<I", lookup3(bytes(b[c[0]:end])))
        open(out, "wb").write(b)


def outcome(fn):
    try:
        return fn()
    except Exception:
        return "error"


# What each libhdf5 reads: "a", "b" and the listing.
WANT = {
    "unused_byte": (7, 8, ["a", "b"]),
    "name_len_1": ("error", "error", "error"),
    "name_len_0": ("error", "error", "error"),
    "name_nul": ("error", "error", "error"),
    "name_unterminated": (7, 8, ["a", "b"]),
    "unknown_flag": ("error", "error", "error"),
    "unknown_flag_typed": ("error", "error", "error"),
}
WANT_1_14 = {"name_len_1": ("error", 8, ["", "b"])}


def check():
    old = h5py.version.hdf5_version_tuple[0] < 2
    for out, (_, _, names) in FILES.items():
        with h5py.File(out, "r") as f:
            for n in names:
                a = f[n].attrs
                got = (outcome(lambda: int(a["a"])), outcome(lambda: int(a["b"])),
                       outcome(lambda: list(a)))
                want = WANT_1_14.get(n, WANT[n]) if old else WANT[n]
                assert got == want, (h5py.version.hdf5_version, n, got)


if sys.argv[1:] != ["check"]:
    build()
check()
