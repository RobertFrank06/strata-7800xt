"""Ask the system to read the model's files from the drive as soon as the server starts, while Python and the engine still set themselves up.

Only a hint (posix_fadvise WILLNEED): nothing is copied, files already in memory cost a few milliseconds, and the engine's own reads are unchanged.
On with STRATA_EARLY_READ=1 in the config's "env" (Linux; a GGUF with its pack's native_experts.txt).  The order is the engine's: the drafter, what is
not an expert, then the experts layer by layer.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

STEP = 256 << 10                                      # Linux shortens a longer request to the read-ahead size (256 KB here), without saying so


def value_after(args: list, name: str) -> str | None:
    return args[args.index(name) + 1] if name in args[:-1] else None


def expert_ranges(native: Path) -> list[tuple[int, int]]:
    """(offset, bytes) of every layer's gate, up and down tensors in the GGUF; [] when the experts are not all in that one file."""
    out, n_expert = [], 0
    for line in native.read_text().splitlines():
        if line.startswith("#"):
            if "n_expert" in line:
                n_expert = int(line.split("n_expert", 1)[1].split(",")[0])
            continue
        f = line.split()
        if len(f) != 8 or not n_expert:                # another shape of the file, or a layer in a named shard
            return []
        blob, gate, up, down = (int(x) for x in f[4:8])
        each = up - gate                               # gate and up are the same size and follow each other
        out += [(gate, each), (up, each), (down, blob * n_expert - 2 * each)]
    return out if all(n > 0 for _, n in out) else []


def rest_of(size: int, taken: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out, at = [], 0
    for o, n in sorted(taken):
        if o > at:
            out.append((at, o - at))
        at = max(at, o + n)
    return out + ([(at, size - at)] if size > at else [])


def plan(cfg: dict) -> list[tuple[str, list[tuple[int, int]]]]:
    args = [str(x) for x in list(cfg.get("args") or []) + list(cfg.get("draft_args") or [])]
    pack, out, seen = None, [], set()
    for a in args:
        if a.startswith("/") and (Path(a) / "native_experts.txt").is_file():
            pack = Path(a)
    for a in args:
        if a in seen or not a.startswith("/") or not os.path.isfile(a):
            continue
        seen.add(a)
        size = os.path.getsize(a)
        if a.endswith(".pack"):
            out.insert(0, (a, [(0, size)]))
        elif a.endswith(".gguf") and pack is not None:
            head = (pack / "native_experts.txt").read_text()[:400]
            if f"absolute offsets in {Path(a).name}" not in head:
                continue                               # not the file with the experts (the n-gram table is read row by row)
            experts = expert_ranges(pack / "native_experts.txt")
            if experts and max(o + n for o, n in experts) <= size:
                out.append((a, rest_of(size, experts) + experts))
    return out


def read(cfg: dict) -> None:
    t = time.time()
    try:
        total = 0
        for path, ranges in plan(cfg):
            fd = os.open(path, os.O_RDONLY)
            try:
                for o, n in ranges:
                    total += n
                    for at in range(o, o + n, STEP):
                        os.posix_fadvise(fd, at, min(STEP, o + n - at), os.POSIX_FADV_WILLNEED)
            finally:
                os.close(fd)
        print(f"[strata] early read: asked for {total / 2**30:.1f} GiB in {time.time() - t:.2f} s", flush=True)
    except Exception as exc:                           # noqa: BLE001 - only a hint: the engine reads the files itself
        print(f"[strata] early read: skipped ({exc})", flush=True)


def start(cfg: dict) -> threading.Thread | None:
    if str((cfg.get("env") or {}).get("STRATA_EARLY_READ", "0")) != "1" or not hasattr(os, "posix_fadvise"):
        return None
    th = threading.Thread(target=read, args=(cfg,), name="early-read", daemon=True)
    th.start()
    return th


if __name__ == "__main__":                             # python early_read.py CONFIG: after the engine stopped, so that its next start finds the files in memory
    import json
    import sys
    read(json.loads(Path(sys.argv[1]).read_text()))
