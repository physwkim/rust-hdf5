#!/usr/bin/env python3
"""Generate the fixtures of `tests/compound_located_order.rs`: compounds
inserted out of offset order, stored by libhdf5 (libver earliest, version-1
headers and datatype messages).

  compound_located_order.h5 :
    datasets "vl" (holds a variable-length sequence), "ref" (holds an
    object reference), "nested_vl" (a compound member holding one) and
    "plain" (neither), of shape (2,); the root attribute "vl" and the
    committed type "ct_vl" of the "vl" type; dataset "ds_ct" of "ct_vl".
    H5T_set_loc sorts the members of each compound holding a
    variable-length or reference type by offset before libhdf5 stores it.

  compound_located_order_unsorted.h5 : the same file with the "vl" type's
    datatype messages (dataset, attribute, committed type) rewritten with
    the members in insertion order, as a writer that does not sort stores
    them.

The script prints the member order h5py reports for each object of both
files; libhdf5 sorts on open as well, so both files report the same order.

Regenerate with:  python3 gen_compound_located_order.py  (from this dir)
"""
import struct

import h5py
import numpy as np

NAME = "compound_located_order.h5"
UNSORTED = "compound_located_order_unsorted.h5"
T = h5py.h5t
VSEQ = T.vlen_create(T.STD_U8LE)


def compound(size, members):
    t = T.create(T.COMPOUND, size)
    for name, offset, mtype in members:
        t.insert(name.encode(), offset, mtype)
    return t


def vl():
    return compound(28, [("v", 8, VSEQ), ("a", 0, T.STD_I32LE), ("b", 24, T.STD_I32LE), ("c", 4, T.STD_I32LE)])


TYPES = {
    "vl": vl(),
    "plain": compound(12, [("b", 8, T.STD_I32LE), ("a", 0, T.STD_I32LE), ("c", 4, T.STD_I16LE)]),
    "ref": compound(16, [("r", 8, T.STD_REF_OBJ), ("a", 0, T.STD_I32LE), ("c", 4, T.STD_I16LE)]),
    "nested_vl": compound(32, [
        ("n", 4, compound(28, [("v", 8, VSEQ), ("a", 0, T.STD_I32LE), ("b", 24, T.STD_I32LE)])),
        ("z", 0, T.STD_I32LE),
    ]),
}
INSERTED = ["v", "a", "b", "c"]


def type_length(buf, at):
    """Bytes of the version-1 datatype message at `at` (the classes above)."""
    cls = buf[at] & 0x0F
    if cls == 0:
        return 12
    if cls == 7:
        return 8
    if cls == 9:
        return 8 + type_length(buf, at + 8)
    if cls == 6:
        n = struct.unpack_from("<H", buf, at + 1)[0]
        p = at + 8
        for _ in range(n):
            p = member_end(buf, p)
        return p - at
    raise SystemExit(f"class {cls} not handled")


def member_end(buf, p):
    name_end = buf.index(b"\0", p)
    p += (name_end - p + 1 + 7) // 8 * 8 + 32
    return p + type_length(buf, p)


def unsorted(message):
    """The "vl" compound message with its members in insertion order."""
    assert message[0] == 0x16, hex(message[0])
    records, p = {}, 8
    while p < len(message):
        end = member_end(message, p)
        records[message[p:message.index(b"\0", p)].decode()] = message[p:end]
        p = end
    assert list(records) == ["a", "c", "v", "b"], list(records)
    return message[:8] + b"".join(records[n] for n in INSERTED)


def report(path):
    with h5py.File(path, "r") as f:
        for name in ["vl", "ref", "nested_vl", "plain", "ds_ct", "ct_vl"]:
            print(path, name, f[name].dtype.names)
        print(path, "attr vl", f.attrs["vl"].dtype.names)


with h5py.File(NAME, "w", libver="earliest") as f:
    space = h5py.h5s.create_simple((2,))
    for name, t in TYPES.items():
        h5py.h5d.create(f.id, name.encode(), t, space)
    rows = np.zeros(2, dtype=f["vl"].dtype)
    for i in range(2):
        rows["a"][i], rows["b"][i], rows["c"][i] = 10 * i + 1, 10 * i + 2, 10 * i + 3
        rows["v"][i] = np.arange(i + 1, dtype="u1")
    f["vl"][...] = rows
    h5py.h5a.create(f.id, b"vl", vl(), h5py.h5s.create(h5py.h5s.SCALAR))
    ct = vl()
    ct.commit(f.id, b"ct_vl")
    h5py.h5d.create(f.id, b"ds_ct", ct, space)

buf = open(NAME, "rb").read()
with h5py.File(NAME, "r") as f:
    addr = h5py.h5o.get_info(f.id, b"ct_vl").addr
sorted_msg = None
p = addr + 16
while sorted_msg is None:
    kind, size = struct.unpack_from("<HH", buf, p)
    if kind == 0x03:
        sorted_msg = buf[p + 8:p + 8 + type_length(buf, p + 8)]
    p += 8 + size
assert buf.count(sorted_msg) == 3, buf.count(sorted_msg)
open(UNSORTED, "wb").write(buf.replace(sorted_msg, unsorted(sorted_msg)))

report(NAME)
report(UNSORTED)
