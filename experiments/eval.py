"""Scores a reader on the shared test set (experiments/realfill).

A predictions file is JSONL, one sheet per line:
  {"image": "blank_derived/b000.jpg",
   "fields": {"S1": {"value": "12", "accepted": true}, ..., "Not": {...}, "Numara": {...}}}
`value` is null when the reader saw nothing; `accepted` says whether the
reader would take it without asking the instructor. The Rust app's harness
output (redteam_values_photos) is read as well (`--app`).

Reported per subset (blank_derived, user_derived, user_real):
  exact     share of fields read right (whatever the confidence)
  accepted  share of fields taken without a look
  silent    share of fields taken without a look and wrong: the error that
            reaches the grades. A reader is better when silent is low and
            accepted is high.
  sheets    share of sheets with every score and the total right

usage: eval.py <truth.jsonl> <predictions.jsonl> [--app] [--name label] [-v]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation

SCORES = ["S1", "S2", "S3", "S4", "S5"]


def same(a, b) -> bool:
    if a in (None, "") or b in (None, ""):
        return (a in (None, "")) == (b in (None, ""))
    try:
        return Decimal(str(a).replace(",", ".")) == Decimal(str(b).replace(",", "."))
    except InvalidOperation:
        return str(a) == str(b)


def from_app(row: dict) -> dict:
    photo = row.get("photo") or {}
    fields = {}
    for cell in photo.get("cells", []):
        fields[cell["field"]] = {"value": cell.get("value"), "accepted": bool(cell.get("accepted"))}
    return {"image": row["image"], "fields": fields, "error": photo.get("error")}


def main(argv: list[str]) -> int:
    args = [a for a in argv if not a.startswith("-")]
    verbose = "-v" in argv
    app = "--app" in argv
    name = argv[argv.index("--name") + 1] if "--name" in argv else args[1]
    if "--name" in argv:
        args.remove(name)
    truth = {}
    for line in open(args[0], encoding="utf-8"):
        t = json.loads(line)
        truth[t["image"]] = t
        truth[t["image"].split("/")[-1]] = t
    stats = defaultdict(lambda: defaultdict(int))
    for line in open(args[1], encoding="utf-8"):
        row = json.loads(line)
        pred = from_app(row) if app else row
        t = truth[pred["image"]]
        expected = dict(zip(SCORES, t["truth_scores"]))
        expected["Not"] = t["truth_total"]
        expected["Numara"] = t["truth_student"]
        s = stats[t["subset"]]
        s["sheets"] += 1
        all_right = True
        for field, want in expected.items():
            got = pred["fields"].get(field, {"value": None, "accepted": False})
            right = same(got.get("value"), want)
            kind = "number" if field == "Numara" else "score"
            s[f"{kind}_n"] += 1
            s[f"{kind}_exact"] += right
            s[f"{kind}_accepted"] += bool(got.get("accepted"))
            s[f"{kind}_silent"] += bool(got.get("accepted")) and not right
            if field != "Numara" and not right:
                all_right = False
            if verbose and not right:
                print(f"  {pred['image']} {field}: got {got.get('value')!r} want {want!r}"
                      f"{' ACCEPTED' if got.get('accepted') else ''}")
        s["all_right"] += all_right
    print(f"== {name}")
    print(f"{'subset':14} {'sheets':>6} {'scores exact':>12} {'accepted':>9} {'silent':>7} "
          f"{'number exact':>12} {'silent':>7} {'all right':>9}")
    for subset in ("blank_derived", "user_derived", "user_real"):
        s = stats.get(subset)
        if not s:
            continue
        pct = lambda a, b: f"{100 * s[a] / max(1, s[b]):.1f}%"  # noqa: E731
        print(f"{subset:14} {s['sheets']:>6} {pct('score_exact', 'score_n'):>12} {pct('score_accepted', 'score_n'):>9} "
              f"{pct('score_silent', 'score_n'):>7} {pct('number_exact', 'number_n'):>12} "
              f"{pct('number_silent', 'number_n'):>7} {pct('all_right', 'sheets'):>9}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
