"""Web εφαρμογή: ανέβασμα λογαριασμού → προσυμπληρωμένη φόρμα → διόρθωση → υποβολή.

Τρέξιμο:  uvicorn app.main:app --reload
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from . import config
from .extractor import ExtractionFailed, Extractor, make_extractor, run_pipeline
from .preprocess import FileRejected, prepare
from .schema import FIELD_LABELS_EL, FORM_FIELDS
from .validate import normalize_for_compare, validate_submission

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("bill_extractor")

app = FastAPI(title="Συμπλήρωση φόρμας από λογαριασμό ρεύματος")
STATIC = Path(__file__).parent / "static"

_extractor: Extractor | None = None

# Οι τιμές που πρότεινε το μοντέλο, ώστε στην υποβολή να μετρήσουμε τι διόρθωσε ο χρήστης.
# Στη μνήμη και με όριο, μόνο για το demo (σε παραγωγή: βάση δεδομένων, βλ. Μέρος Β).
_RECENT: OrderedDict[str, dict] = OrderedDict()
_RECENT_MAX = 500


def get_extractor() -> Extractor:
    global _extractor
    if _extractor is None:
        _extractor = make_extractor()
    return _extractor


def _remember(extraction_id: str, record: dict) -> None:
    _RECENT[extraction_id] = record
    while len(_RECENT) > _RECENT_MAX:
        _RECENT.popitem(last=False)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
def public_config() -> dict:
    return {
        "fields": [{"name": n, "label": FIELD_LABELS_EL[n]} for n in FORM_FIELDS],
        "max_upload_mb": config.MAX_UPLOAD_MB,
        "primary_model": config.PRIMARY_MODEL,
        "escalation_model": config.ESCALATION_MODEL or None,
    }


@app.post("/api/extract")
async def extract(file: UploadFile = File(...)) -> dict:
    data = await file.read(int(config.MAX_UPLOAD_MB * 1024 * 1024) + 1)
    t0 = time.perf_counter()
    try:
        images = await run_in_threadpool(prepare, data)
    except FileRejected as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    prep_s = time.perf_counter() - t0

    try:
        # Η κλήση στο μοντέλο μπλοκάρει, οπότε τρέχει σε thread για να μην παγώνει ο server.
        result = await run_in_threadpool(run_pipeline, get_extractor(), images)
    except ExtractionFailed as exc:
        # Η φόρμα παραμένει διαθέσιμη για χειροκίνητη συμπλήρωση.
        status = 504 if exc.kind == "timeout" else 502
        raise HTTPException(status_code=status,
                            detail=f"{exc} Συμπλήρωσε τη φόρμα χειροκίνητα ή δοκίμασε ξανά.") from exc

    extraction_id = uuid.uuid4().hex
    body = result.to_dict()
    body.update({
        "extraction_id": extraction_id,
        "pages_sent": len(images),
        "preprocess_s": round(prep_s, 3),
    })
    _remember(extraction_id, {
        "model_values": {k: v.value for k, v in result.fields.items()},
        "status": {k: v.status for k, v in result.fields.items()},
        "models": [c.model for c in result.calls],
        "cost_eur": result.total_cost.eur,
        "latency_s": result.total_latency_s,
    })
    return body


class Submission(BaseModel):
    extraction_id: str | None = None
    fields: dict[str, str]


@app.post("/api/submit")
def submit(sub: Submission) -> dict:
    errors = validate_submission(sub.fields)
    if errors:
        raise HTTPException(status_code=422, detail={"field_errors": errors})

    final = {k: " ".join(sub.fields.get(k, "").split()) for k in FORM_FIELDS}
    meta = _RECENT.pop(sub.extraction_id, None) if sub.extraction_id else None
    corrected = []
    if meta:
        corrected = [k for k in FORM_FIELDS
                     if normalize_for_compare(k, meta["model_values"].get(k, "")) != normalize_for_compare(k, final[k])]

    record = {
        "submission_id": uuid.uuid4().hex,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "extraction_id": sub.extraction_id,
        "fields": final,
        # Αυτό είναι το πιο χρήσιμο σήμα ποιότητας στην παραγωγή: τι άλλαξε ο χρήστης.
        "corrected_fields": corrected if meta else None,
        "field_status_at_extraction": meta["status"] if meta else None,
        "models": meta["models"] if meta else None,
        "cost_eur": meta["cost_eur"] if meta else None,
    }
    config.SUBMISSIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with config.SUBMISSIONS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    # Στο log μόνο μετρικές, όχι προσωπικά στοιχεία.
    log.info("submission id=%s corrected=%s", record["submission_id"], corrected)
    return {"ok": True, "submission_id": record["submission_id"], "corrected_fields": corrected}
