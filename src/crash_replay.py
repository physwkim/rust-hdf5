"""Replays the writes a crash-safe file got and reads it after each one.

usage: crash_replay.py JOURNAL SCRATCH.h5 AGAIN [power]

A state is every prefix of the writes, and every write cut at a page boundary.
With "power", also what a power cut leaves: the synced
writes with any one of the later ones alone, or all of them but one.
Between two commits each object must read as it did at one of them.
"""
import faulthandler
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
        ops.append(("W", int(rest[0]), bytes.fromhex("".join(rest[1:]))))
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


def marked(image):
    """Whether a SWMR writer has the file, or was killed with it."""
    return image[8] >= 2 and image[11] != 0


def read(image):
    """Every object, attribute and value of the file, by path."""
    with open(out, "wb") as f:
        f.write(image)
    found = {}
    # libhdf5 can go round for ever in a torn heap collection.
    faulthandler.dump_traceback_later(20, exit=True)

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

    with h5py.File(out, "r", locking=False, libver="latest", swmr=marked(image)) as f:
        walk(f, "/")
    faulthandler.cancel_dump_traceback_later()
    return found


commits = []
image = bytearray()
for op in ops:
    apply(image, op)
    if op[0] == "C":
        commits.append(read(image) if len(image) > 48 else {})


def states():
    """(label, commit, image)"""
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
                yield f"op {k} at {at} cut at {cut} of {len(data)} {data[:4]}", commit, torn
        apply(image, op)
        if kind == "S":
            continue
        if commit >= 0:
            yield f"op {k} {kind} at {at} {data[:4] if data else ''}", commit, image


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
                yield f"power cut keeping only op {at_op} at {lone[1]}", commit, state
                state = bytearray(durable)
                for m, (_, other) in enumerate(pending):
                    if m != n:
                        apply(state, other)
                yield f"power cut losing only op {at_op} at {lone[1]}", commit, state
            for _, other in pending:
                apply(durable, other)
            pending = []


judged = {"whole or cut": 0, "marked": 0, "cleared": 0, "written again": 0, "power cuts": 0}
broken = 0


def judge(kind, label, commit, state, ours=()):
    """Hold `state` to the commits before and after it, but for what the
    sessions after the kill added under a name with `ours` in it."""
    global broken
    old = commits[commit]
    new = commits[min(commit + 1, len(commits) - 1)]
    try:
        found = read(state)
        wrong = [
            key
            for key in old.keys() | new.keys() | found.keys()
            if not any(name in key for name in ours)
            and found.get(key) != old.get(key)
            and found.get(key) != new.get(key)
        ]
        assert not wrong, f"{wrong[0]} is {str(found.get(wrong[0]))[:80]}"
    except Exception as e:
        broken += 1
        if broken <= 5:
            print(f"after commit {commit}, {label}: {type(e).__name__}: {str(e)[:200]}")
    judged[kind] += 1


for label, commit, state in states():
    judged["marked"] += marked(state)
    judge("whole or cut", label, commit, state)
for label, commit, state in power_cuts() if power else []:
    judge("power cuts", label, commit, state)

# What Rust made of the states: a file as `h5clear -s` leaves it, and each
# written to again, which reads as before plus that.
commit = -1
for k, op in enumerate(ops):
    commit += op[0] == "C"
    for kind, ours in [("cleared", ()), ("written again", ["after_kill"])]:
        path = os.path.join(again, f"{k}.{kind}.h5")
        if os.path.exists(path):
            with open(path, "rb") as f:
                judge(kind, f"op {k} {kind}", commit, f.read(), ours)
for failed in os.listdir(again):
    if failed.endswith(".failed"):
        broken += 1
        print(failed, open(os.path.join(again, failed)).read())
print(", ".join(f"{kind} {count}" for kind, count in judged.items()), "broken", broken)
