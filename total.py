#!/usr/bin/env python3
"""Adds up the results of parallel sprt.py jobs: python total.py DIR (reads every result.txt below DIR)."""
import json, math, pathlib, sys

from sprt import stats

MARK = "pairs 0/0.5/1/1.5/2:"
pairs, used, failed = [0] * 5, 0, 0
for path in sorted(pathlib.Path(sys.argv[1]).rglob("result*.txt")):
    text = path.read_text(encoding="utf-8-sig")
    rows = [x for x in text.splitlines() if x.startswith(MARK)]
    if not rows or "ERROR" in text:
        failed += 1
        print(f"{path}: no usable result")
        continue
    pairs = [a + b for a, b in zip(pairs, json.loads(rows[-1][len(MARK):]))]
    used += 1
if not sum(pairs):
    raise SystemExit("no results")
mean, elo, low, high, llr = stats(pairs, 0, 5)
bound = math.log(0.95 / 0.05)
verdict = "ACCEPTED" if llr >= bound else "REJECTED" if llr <= -bound else "no clear result"
print(f"{used} jobs ({failed} failed), {2 * sum(pairs)} games, {100 * mean:.1f}%, Elo {elo:+.1f} [{low:+.1f}, {high:+.1f}], "
      f"LLR {llr:+.2f} (+-{bound:.2f}): {verdict}")
print("pairs 0/0.5/1/1.5/2:", pairs)
