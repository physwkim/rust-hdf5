#!/usr/bin/env python3
"""Generate the fixtures of `tests/filter_name_report.rs` from
plugin_filter_names_earliest.h5 (gen_plugin_filter_names.py), whose
version-1 object headers carry no checksum, by patching the "bshuf"
dataset's version-1 filter pipeline message:

  filter_name_report_empty.h5 : the stored name is all NULs, an empty name
    of the same length.
  filter_name_report_unterminated.h5 : the name and everything after it to
    the end of the message is "A", so no NUL ends the name; H5O__pline_decode
    refuses it ("filter name not null terminated", H5Opline.c:194-197 at
    eeba6ab8).

Regenerate with:  python3 gen_filter_name_report.py  (from this dir)
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import h5py

from layout_messages import messages

SOURCE = "plugin_filter_names_earliest.h5"
PIPELINE = 0x0B
# version, filter count, 6 reserved; then id, name length, flags, cd count
NAME_AT = 8 + 8

buf = bytearray(open(SOURCE, "rb").read())
with h5py.File(SOURCE, "r") as f:
    addr = h5py.h5o.get_info(f.id, b"bshuf").addr
(body,) = [b for kind, b in messages(bytes(buf), addr) if kind == PIPELINE]
at = buf.find(body)
assert at > 0 and buf.find(body, at + 1) < 0
name_len = int.from_bytes(body[10:12], "little")
assert body[0] == 1 and body[1] == 1 and name_len % 8 == 0, body[:12].hex()

empty = bytearray(buf)
empty[at + NAME_AT:at + NAME_AT + name_len] = bytes(name_len)
open("filter_name_report_empty.h5", "wb").write(empty)

unterminated = bytearray(buf)
unterminated[at + NAME_AT:at + len(body)] = b"A" * (len(body) - NAME_AT)
open("filter_name_report_unterminated.h5", "wb").write(unterminated)

for path in ["filter_name_report_empty.h5", "filter_name_report_unterminated.h5"]:
    with h5py.File(path, "r") as f:
        try:
            print(h5py.version.hdf5_version, path, f["bshuf"].id.get_create_plist().get_filter(0))
        except Exception as e:
            print(h5py.version.hdf5_version, path, "refused:", e)
