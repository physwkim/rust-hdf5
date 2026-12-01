#!/usr/bin/env python3
"""Generate `late_alloc.h5` for `tests/late_alloc.rs`.

Contiguous datasets created and never written, so libhdf5's late allocation
leaves each without storage: "plain" (4,) i4, "filled" (4,) i4 with fill
value 7, "whole" (4,) i4, "refs" (2,) object references and "strings" (3,)
variable-length strings.

Regenerate with:  python3 tests/fixtures/gen_late_alloc.py  (from this dir)
Requires h5py (libhdf5).
"""
import h5py

with h5py.File("late_alloc.h5", "w") as f:
    f.create_dataset("plain", shape=(4,), dtype="i4")
    f.create_dataset("filled", shape=(4,), dtype="i4", fillvalue=7)
    f.create_dataset("whole", shape=(4,), dtype="i4")
    f.create_dataset("refs", shape=(2,), dtype=h5py.ref_dtype)
    f.create_dataset("strings", shape=(3,), dtype=h5py.string_dtype())

with h5py.File("late_alloc.h5") as f:
    for name in ("plain", "filled", "whole", "refs", "strings"):
        assert f[name].id.get_offset() is None, name
print("generated late_alloc.h5")
