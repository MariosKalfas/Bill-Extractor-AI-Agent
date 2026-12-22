"""Τρέχει την εξαγωγή σε αρχεία και γράφει τα αποτελέσματα σε JSON.

Για κάθε λογαριασμό: τιμές πεδίων, χρόνος απόκρισης, tokens εισόδου/εξόδου,
κόστος σε $ και € με τον υπολογισμό γραμμένο.

Παραδείγματα:
  # Όπως τρέχει η εφαρμογή (Haiku 5.5, κλιμάκωση σε Sonnet 5.5 όταν χρειάζεται):
  python -m scripts.run_batch samples/*.pdf samples/*.jpg --out results/results.json

  # Ένα μοντέλο, χωρίς κλιμάκωση (για σύγκριση μοντέλων):
  python -m scripts.run_batch samples/* --model claude-sonnet-5-5 --no-escalation \
      --out results/sonnet.json

  # 3 επαναλήψεις ανά αρχείο, για σταθερότερους χρόνους:
  python -m scripts.run_batch samples/* --model claude-haiku-5-5 --no-escalation --repeat 3 \
      --out results/haiku.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from app import config
from app.extractor import ExtractionFailed, make_extractor, run_pipeline
from app.preprocess import FileRejected, prepare
from app.pricing import sum_costs


def process_file(path: Path, extractor, model: str, escalation: str) -> dict:
    record: dict = {"file": path.name}
    try:
        images = prepare(path.read_bytes())
    except FileRejected as exc:
        record["error"] = f"Απορρίφθηκε: {exc}"
        return record
    record["pages_sent"] = len(images)
    record["image_sizes_px"] = [f"{im.width}x{im.height}" for im in images]
    record["estimated_image_tokens"] = sum(im.estimated_tokens for im in images)
    try:
        res = run_pipeline(extractor, images, primary=model, escalation=escalation)
    except ExtractionFailed as exc:
        record["error"] = f"{exc.kind}: {exc}"
        return record

    total = res.total_cost
    record.update({
        "form": {name: f.value for name, f in res.fields.items()},
        "field_status": {name: {"status": f.status, "confidence": f.confidence,
                                "source_label": f.source_label, "messages": f.messages}
                         for name, f in res.fields.items()},
        "provider": res.extraction.provider,
        "is_electricity_bill": res.extraction.is_electricity_bill,
        "mailing_address_if_different": res.extraction.mailing_address_if_different,
        "warnings": res.extraction.warnings,
        "escalated": res.escalated,
        "calls": [c.summary() for c in res.calls],
        "response_time_s": round(res.total_latency_s, 3),
        "tokens": {"input": sum(c.input_tokens for c in res.calls),
                   "output": sum(c.output_tokens for c in res.calls)},
        "cost_usd": total.usd,
        "cost_eur": total.eur,
        "cost_calculation": total.calculation if len(res.calls) == 1 else
        " | ".join(f"[{c.model}] {c.cost.calculation}" for c in res.calls) + f" | σύνολο: {total.calculation}",
        "errors": res.errors,
    })
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--model", default=config.PRIMARY_MODEL)
    ap.add_argument("--escalation-model", default=config.ESCALATION_MODEL)
    ap.add_argument("--no-escalation", action="store_true")
    ap.add_argument("--repeat", type=int, default=1, help="Επαναλήψεις ανά αρχείο (για χρόνους).")
    ap.add_argument("--out", type=Path, default=Path("results/results.json"))
    args = ap.parse_args(argv)

    escalation = "" if args.no_escalation else args.escalation_model
    extractor = make_extractor()
    files = sorted({p for p in args.files if p.is_file() and p.name != ".gitkeep"})
    if not files:
        print("Δεν βρέθηκαν αρχεία.", file=sys.stderr)
        return 1

    bills = []
    for path in files:
        runs = []
        for i in range(args.repeat):
            print(f"→ {path.name} ({i + 1}/{args.repeat})", file=sys.stderr)
            rec = process_file(path, extractor, args.model, escalation)
            if "error" in rec:
                print(f"  ✗ {rec['error']}", file=sys.stderr)
            for err in rec.get("errors", []):
                print(f"  ! {err}", file=sys.stderr)
            runs.append(rec)
        record = runs[0]
        if args.repeat > 1:
            times = [r["response_time_s"] for r in runs if "response_time_s" in r]
            record["repeats"] = {
                "n": args.repeat,
                "response_time_s_all": times,
                "response_time_s_median": round(statistics.median(times), 3) if times else None,
                "forms_identical_across_runs": all(r.get("form") == record.get("form") for r in runs),
            }
        bills.append(record)

    ok = [b for b in bills if "cost_eur" in b]
    summary = {
        "bills": len(bills),
        "succeeded": len(ok),
        "escalated": sum(1 for b in ok if b["escalated"]),
        "total_cost_eur": round(sum(b["cost_eur"] for b in ok), 8),
        "mean_cost_eur": round(sum(b["cost_eur"] for b in ok) / len(ok), 8) if ok else None,
        "mean_response_time_s": round(statistics.mean(b["response_time_s"] for b in ok), 3) if ok else None,
    }
    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "primary_model": args.model,
            "escalation_model": escalation or None,
            "pages_sent_max": config.PAGES_TO_SEND,
            "max_image_tokens": config.MAX_IMAGE_TOKENS,
            "extractor": config.EXTRACTOR,
        },
        "pricing": {
            "source": sorted({config.PRICING_SOURCES[config.provider_of(m)] for m in {args.model, escalation} if m}),
            "usd_per_mtok": {m: config.PRICING_USD_PER_MTOK[m] for m in {args.model, escalation} if m},
            "usd_per_eur": config.USD_PER_EUR,
            "fx_source": config.FX_SOURCE,
            "formula": "κόστος_$ = tokens_εισόδου × τιμή_εισόδου/1.000.000 + tokens_εξόδου × τιμή_εξόδου/1.000.000; "
                       "κόστος_€ = κόστος_$ ÷ USD_ανά_EUR",
        },
        "summary": summary,
        "results": bills,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Γράφτηκε: {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
