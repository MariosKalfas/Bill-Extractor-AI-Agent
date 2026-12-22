"""Σύγκριση μοντέλων: ακρίβεια ανά πεδίο, χρόνος, κόστος.

Χρειάζεται ένα αρχείο με τις σωστές τιμές (ground truth), γραμμένες από άνθρωπο,
με την ίδια μορφή με το ground_truth.example.json.

  python -m scripts.evaluate ground_truth.json results/haiku.json results/sonnet.json

Η σύγκριση γίνεται μετά από κανονικοποίηση: χωρίς τόνους, πεζά, ενιαία κενά·
για ΤΚ και αριθμό παροχής μόνο τα ψηφία.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from app.schema import FIELD_LABELS_EL, FORM_FIELDS
from app.validate import normalize_for_compare


def score(truth: dict, results: dict) -> dict:
    per_field = {f: [0, 0] for f in FORM_FIELDS}  # [σωστά, σύνολο]
    perfect_bills = 0
    mistakes = []
    times, costs, failed = [], [], 0
    for rec in results["results"]:
        expected = truth.get(rec["file"])
        if expected is None:
            continue
        if "form" not in rec:
            failed += 1
            for f in FORM_FIELDS:
                per_field[f][1] += 1
            continue
        times.append(rec["response_time_s"])
        costs.append(rec["cost_eur"])
        all_ok = True
        for f in FORM_FIELDS:
            got, want = rec["form"].get(f, ""), expected.get(f, "")
            # Μια σωστή τιμή μπορεί να είναι και λίστα αποδεκτών τιμών (π.χ. πόλη ή δήμος).
            accepted = want if isinstance(want, list) else [want]
            ok = any(normalize_for_compare(f, got) == normalize_for_compare(f, w) for w in accepted)
            want = " ή ".join(accepted)
            per_field[f][0] += ok
            per_field[f][1] += 1
            if not ok:
                all_ok = False
                mistakes.append({"file": rec["file"], "field": f, "got": got, "expected": want})
        perfect_bills += all_ok
    n_bills = len([r for r in results["results"] if r["file"] in truth])
    total_ok = sum(v[0] for v in per_field.values())
    total = sum(v[1] for v in per_field.values())
    return {
        "model": results["settings"]["primary_model"]
        + (f" → {results['settings']['escalation_model']}" if results["settings"].get("escalation_model") else ""),
        "bills": n_bills,
        "failed_calls": failed,
        "field_accuracy": {f: f"{v[0]}/{v[1]}" for f, v in per_field.items()},
        "overall_field_accuracy": round(total_ok / total, 4) if total else None,
        "bills_fully_correct": f"{perfect_bills}/{n_bills}",
        "median_response_time_s": round(statistics.median(times), 3) if times else None,
        "mean_cost_eur": round(statistics.mean(costs), 6) if costs else None,
        "mistakes": mistakes,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ground_truth", type=Path)
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/comparison.json"))
    args = ap.parse_args(argv)

    truth = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    truth.pop("_comment", None)
    scores = [score(truth, json.loads(p.read_text(encoding="utf-8"))) for p in args.results]

    header = ["Μοντέλο", *[FIELD_LABELS_EL[f] for f in FORM_FIELDS], "Σύνολο", "Πλήρως σωστοί",
              "Διάμεσος χρόνος (s)", "Μέσο κόστος (€)"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for s in scores:
        row = [s["model"], *[s["field_accuracy"][f] for f in FORM_FIELDS],
               f"{s['overall_field_accuracy']:.0%}" if s["overall_field_accuracy"] is not None else "-",
               s["bills_fully_correct"], str(s["median_response_time_s"]), f"{s['mean_cost_eur']:.6f}"
               if s["mean_cost_eur"] is not None else "-"]
        print("| " + " | ".join(row) + " |")
    for s in scores:
        for m in s["mistakes"]:
            print(f"  [{s['model']}] {m['file']} / {FIELD_LABELS_EL[m['field']]}: "
                  f"«{m['got']}» αντί για «{m['expected']}»")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
