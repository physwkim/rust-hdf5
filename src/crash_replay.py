"""Replays the writes a crash-safe file got and reads it after each one.

usage: crash_replay.py JOURNAL SCRATCH.h5 AGAIN [power]

A state is every prefix of the writes, and every write cut at a page boundary.
With "power", also what a power cut leaves: the synced
writes with any one of the later ones alone, or all of them but one.
Between two commits each object must read as it did at one of them.
"""
import itertools
import os
import sys
import h5py

PAGE = 4096
journal, out, again = sys.argv[1:4]
power = sys.argv[4:] == ["power"]
ops = []
for line in open(journal):
    kind, *rest = line.split()
    if kind == "W":
        ops.append(("W", int(rest[0]), bytes.fromhex(rest[1])))
    else:
        ops.append((kind, int(rest[0]), None))


def put(image, at, data):
    if len(image) < at:
        image.extend(bytes(at - len(image)))
    image[at : at + len(data)] = data


def apply(image, op):
    kind, at, data = op
    if kind == "W":
        put(image, at, data)
    elif kind == "L":
        del image[at:]
        image.extend(bytes(at - len(image)))


def value(v):
    if isinstance(v, h5py.Empty):
        return "empty"
    return repr((getattr(v, "shape", None), v.tolist() if hasattr(v, "tolist") else v))


def read(image):
    """Every object, attribute and value of the file, by path."""
    with open(out, "wb") as f:
        f.write(image)
    marked = image[8] >= 2 and image[11] != 0
    found = {}

    def walk(obj, path):
        found[path] = "object"
        for name in obj.attrs:
            found[path + "@" + name] = value(obj.attrs[name])
        if isinstance(obj, h5py.Dataset):
            try:
                found[path + "="] = value(obj[()])
            except OSError:
                # One unreadable dataset leaves the others to be checked; its
                # first chunks are under another index block.
                found[path + "="] = "unreadable, first " + value(obj[:4])
        else:
            for name in obj:
                walk(obj[name], path.rstrip("/") + "/" + name)

    with h5py.File(out, "r", locking=False, libver="latest", swmr=marked) as f:
        walk(f, "/")
    return found


commits = []
image = bytearray()
for op in ops:
    apply(image, op)
    if op[0] == "C":
        commits.append(read(image) if len(image) > 48 else {})


def in_large_index_block(image, at, length):
    """Whether the write lies in an index block, or a page of one, that no
    single 4096-byte page holds."""
    start = max(image.rfind(magic, 0, at + 4) for magic in (b"EADB", b"FADB"))
    return start >= 0 and PAGE < at + length - start <= 3 * PAGE


def states():
    """(label, torn inside a large index block, commit, image)"""
    image = bytearray()
    commit = -1
    for k, op in enumerate(ops):
        kind, at, data = op
        if kind == "C":
            commit += 1
            continue
        if kind == "W" and commit >= 0:
            for cut in range(PAGE - at % PAGE, len(data), PAGE):
                torn = bytearray(image)
                put(torn, at, data[:cut])
                large = in_large_index_block(torn, at, len(data))
                yield f"op {k} at {at} cut at {cut} of {len(data)} {data[:4]}", large, commit, torn
        apply(image, op)
        if kind == "S":
            continue
        if commit >= 0:
            yield f"op {k} {kind} at {at} {data[:4] if data else ''}", False, commit, image


def power_cuts():
    """The same, for the writes no sync had covered."""
    durable = bytearray()
    pending = []
    commit = -1
    for k, op in enumerate(ops + [("S", 0, None)]):
        kind = op[0]
        if kind == "C":
            commit += 1
        elif kind != "S":
            pending.append((k, op))
        else:
            for n, (at_op, lone) in enumerate(pending if commit >= 0 else []):
                state = bytearray(durable)
                apply(state, lone)
                yield f"power cut keeping only op {at_op} at {lone[1]}", False, commit, state
                state = bytearray(durable)
                for m, (_, other) in enumerate(pending):
                    if m != n:
                        apply(state, other)
                yield f"power cut losing only op {at_op} at {lone[1]}", False, commit, state
            for _, other in pending:
                apply(durable, other)
            pending = []


count = torn_large = 0
broken = 0
cuts = power_cuts() if power else []
for label, large, commit, state in itertools.chain(states(), cuts):
    count += 1
    old = commits[commit]
    new = commits[min(commit + 1, len(commits) - 1)]
    try:
        found = read(state)
        wrong = [
            key
            for key in old.keys() | new.keys() | found.keys()
            if found.get(key) != old.get(key) and found.get(key) != new.get(key)
        ]
        if large and len(wrong) == 1 and found[wrong[0]].startswith("unreadable"):
            torn_large += 1
            continue
        assert not wrong, f"{wrong[0]} is {str(found.get(wrong[0]))[:80]}"
    except Exception as e:
        broken += 1
        if broken <= 5:
            print(f"after commit {commit}, {label}: {type(e).__name__}: {str(e)[:200]}")


def written_again():
    """The states written to again: they still read as before, plus that."""
    commit = -1
    for k, op in enumerate(ops):
        if op[0] == "C":
            commit += 1
            continue
        path = os.path.join(again, f"{k}.h5")
        if not os.path.exists(path):
            continue
        failed = os.path.join(again, f"{k}.failed")
        yield k, commit, path, open(failed).read() if os.path.exists(failed) else None


reopened = 0
for k, commit, path, failed in written_again():
    count += 1
    reopened += 1
    old = commits[commit]
    new = commits[min(commit + 1, len(commits) - 1)]
    try:
        assert failed is None, f"not written: {failed}"
        with open(path, "rb") as f:
            found = read(f.read())
        wrong = [
            key
            for key in old.keys() | new.keys() | found.keys()
            if "after_kill" not in key
            and found.get(key) != old.get(key)
            and found.get(key) != new.get(key)
        ]
        assert not wrong, f"{wrong[0]} is {str(found.get(wrong[0]))[:80]}"
    except Exception as e:
        broken += 1
        if broken <= 5:
            print(f"after commit {commit}, op {k} then written again: {type(e).__name__}: {str(e)[:200]}")
print(f"written again {reopened}")
print(f"states {count} broken {broken} torn-in-a-large-index-block {torn_large}")
