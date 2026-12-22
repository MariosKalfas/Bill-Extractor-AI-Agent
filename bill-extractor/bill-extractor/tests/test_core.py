import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import config, main, preprocess
from app.extractor import CallResult, ExtractionFailed, MockExtractor, run_pipeline
from app.pricing import compute_cost
from app.schema import Extraction
from app.validate import (check_postal_code, check_supply_number, evaluate_field, normalize_for_compare,
                          validate_submission)


# ---------- έλεγχοι πεδίων ----------

@pytest.mark.parametrize("raw,expected,valid", [
    ("176 71", "17671", True),
    ("17671", "17671", True),
    ("1767", "1767", False),
    ("97671", "97671", False),  # δεν υπάρχει ελληνικός ΤΚ που ξεκινά από 9
])
def test_postal_code(raw, expected, valid):
    value, _, ok = check_postal_code(raw)
    assert value == expected and ok is valid


@pytest.mark.parametrize("raw,valid", [
    ("1 23456789-01 2", True),     # 12 ψηφία όπως τυπώνεται
    ("1 23456789-01", True),       # 11 ψηφία
    ("12345678901", True),
    ("123456789", False),          # μόνο τα 9: θέλει έλεγχο
    ("1234567", False),
    ("0 23456789-01 2", False),
])
def test_supply_number(raw, valid):
    _, _, ok = check_supply_number(raw)
    assert ok is valid


def test_field_status():
    assert evaluate_field("postal_code", "176 71", "high").status == "ok"
    assert evaluate_field("postal_code", "176 71", "medium").status == "check"
    assert evaluate_field("postal_code", "", "low").status == "missing"
    assert evaluate_field("postal_code", "1767", "high").status == "invalid"
    assert evaluate_field("street_address", "ΘΕΣΗ ΛΑΚΚΑ", "high").status == "check"


def test_submission_validation():
    good = {"full_name": "Α Β", "street_address": "ΟΔΟΣ 1", "postal_code": "10431",
            "city": "ΑΘΗΝΑ", "supply_number": "1 23456789-01 2"}
    assert validate_submission(good) == {}
    bad = dict(good, postal_code="104", full_name="")
    assert set(validate_submission(bad)) == {"postal_code", "full_name"}


def test_normalize_for_compare():
    assert normalize_for_compare("city", "Καλλιθέα") == normalize_for_compare("city", "ΚΑΛΛΙΘΕΑ")
    assert normalize_for_compare("supply_number", "1 23456789-01 2") == "123456789012"


# ---------- κόστος ----------

def test_cost_haiku(monkeypatch):
    monkeypatch.setattr(config, "USD_PER_EUR", 1.0)
    c = compute_cost("claude-haiku-5-5", 10_000, 300)
    # 10.000 × 0,10/1M + 300 × 0,50/1M = 0,001 + 0,00015
    assert c.usd == pytest.approx(0.00115)
    assert "10000 tokens" in c.calculation


def test_cost_haiku_long_prompt_tier():
    c = compute_cost("claude-haiku-5-5", 200_000, 0)
    assert c.usd == pytest.approx(0.10)  # 200k × 0,50/1M


# ---------- προετοιμασία αρχείων ----------

def _png(w, h) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, format="PNG")
    return buf.getvalue()


def test_rejects_unknown_type():
    with pytest.raises(preprocess.FileRejected):
        preprocess.prepare(b"GIF89a....")


def test_image_fits_token_budget():
    [img] = preprocess.prepare(_png(4000, 3000))
    assert img.estimated_tokens <= config.MAX_IMAGE_TOKENS
    assert max(img.width, img.height) <= config.MAX_LONG_EDGE_PX


def test_small_image_not_upscaled():
    [img] = preprocess.prepare(_png(800, 600))
    assert (img.width, img.height) == (800, 600)


def test_exif_rotation_applied():
    buf = io.BytesIO()
    im = Image.new("RGB", (400, 200), "white")
    exif = im.getexif()
    exif[0x0112] = 6  # «περιστροφή 90°» όπως γράφουν τα κινητά
    im.save(buf, format="JPEG", exif=exif)
    [img] = preprocess.prepare(buf.getvalue())
    assert (img.width, img.height) == (200, 400)


def test_pdf_pages_limited():
    buf = io.BytesIO()
    pages = [Image.new("RGB", (1240, 1754), "white") for _ in range(4)]
    pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:], resolution=150)
    imgs = preprocess.prepare(buf.getvalue())
    assert len(imgs) == config.PAGES_TO_SEND
    assert all(i.estimated_tokens <= config.MAX_IMAGE_TOKENS for i in imgs)


def test_broken_pdf_rejected():
    with pytest.raises(preprocess.FileRejected):
        preprocess.prepare(b"%PDF-1.7 not really a pdf")


# ---------- ροή με κλιμάκωση ----------

class ScriptedExtractor:
    """Επιστρέφει ό,τι του πούμε ανά μοντέλο, για να ελέγξουμε την κλιμάκωση."""

    def __init__(self, by_model):
        self.by_model, self.calls = by_model, []

    def call(self, model, images):
        self.calls.append(model)
        out = self.by_model[model]
        if isinstance(out, Exception):
            raise out
        base = MockExtractor().call(model, images)
        payload = json.loads(base.extraction.model_dump_json())
        for k, v in out.items():
            payload[k] = v
        return CallResult(model, Extraction.model_validate(payload), 0.5, 1000, 100,
                          compute_cost(model, 1000, 100))


IMAGES = preprocess.prepare(_png(800, 600))
LOW = {"supply_number": {"value": "12345", "confidence": "low", "source_label": ""}}


def test_no_escalation_when_clean():
    ex = ScriptedExtractor({"claude-haiku-5-5": {}, "claude-sonnet-5-5": {}})
    res = run_pipeline(ex, IMAGES, "claude-haiku-5-5", "claude-sonnet-5-5")
    assert ex.calls == ["claude-haiku-5-5"] and not res.escalated


def test_escalates_on_invalid_field():
    ex = ScriptedExtractor({"claude-haiku-5-5": LOW, "claude-sonnet-5-5": {}})
    res = run_pipeline(ex, IMAGES, "claude-haiku-5-5", "claude-sonnet-5-5")
    assert ex.calls == ["claude-haiku-5-5", "claude-sonnet-5-5"] and res.escalated
    assert res.fields["supply_number"].status == "ok"
    assert res.total_cost.usd == pytest.approx(sum(c.cost.usd for c in res.calls))


def test_keeps_first_result_if_escalation_fails():
    ex = ScriptedExtractor({"claude-haiku-5-5": LOW, "claude-sonnet-5-5": ExtractionFailed("x", "timeout")})
    res = run_pipeline(ex, IMAGES, "claude-haiku-5-5", "claude-sonnet-5-5")
    assert not res.escalated and res.fields["supply_number"].status == "invalid" and res.errors


def test_fallback_when_primary_down():
    ex = ScriptedExtractor({"claude-haiku-5-5": ExtractionFailed("x", "unavailable"), "claude-sonnet-5-5": {}})
    res = run_pipeline(ex, IMAGES, "claude-haiku-5-5", "claude-sonnet-5-5")
    assert ex.calls == ["claude-haiku-5-5", "claude-sonnet-5-5"] and res.escalated


# ---------- API ----------

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SUBMISSIONS_PATH", tmp_path / "subs.jsonl")
    monkeypatch.setattr(main, "_extractor", MockExtractor())
    return TestClient(main.app)


def test_extract_and_submit_records_corrections(client):
    r = client.post("/api/extract", files={"file": ("bill.png", _png(1000, 1400), "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["fields"]["postal_code"]["value"] == "17671"
    fields = {k: v["value"] for k, v in body["fields"].items()}
    fields["city"] = "ΑΘΗΝΑ"  # ο χρήστης διορθώνει ένα πεδίο
    s = client.post("/api/submit", json={"extraction_id": body["extraction_id"], "fields": fields})
    assert s.status_code == 200 and s.json()["corrected_fields"] == ["city"]
    line = json.loads(config.SUBMISSIONS_PATH.read_text(encoding="utf-8").strip())
    assert line["corrected_fields"] == ["city"]


def test_extract_rejects_text_file(client):
    r = client.post("/api/extract", files={"file": ("x.pdf", b"hello", "application/pdf")})
    assert r.status_code == 400


def test_submit_rejects_bad_postal_code(client):
    r = client.post("/api/submit", json={"fields": {"full_name": "Α", "street_address": "Β 1",
                                                     "postal_code": "12", "city": "Γ",
                                                     "supply_number": "1 23456789-01 2"}})
    assert r.status_code == 422 and "postal_code" in r.json()["detail"]["field_errors"]


# ---------- κλήση στο SDK (με ψεύτικο client, χωρίς δίκτυο) ----------

class _FakeMessages:
    def __init__(self, text, stop="end_turn"):
        self.text, self.stop, self.kwargs = text, stop, None

    def create(self, **kwargs):
        from types import SimpleNamespace as NS
        self.kwargs = kwargs
        return NS(content=[NS(type="text", text=self.text)], stop_reason=self.stop,
                  usage=NS(input_tokens=6200, output_tokens=310), _request_id="req_test")


def test_anthropic_extractor_builds_request_and_parses():
    from types import SimpleNamespace as NS
    from app.extractor import AnthropicExtractor
    payload = MockExtractor().call("claude-haiku-5-5", IMAGES).extraction.model_dump_json()
    fake = _FakeMessages(payload)
    res = AnthropicExtractor(client=NS(messages=fake)).call("claude-haiku-5-5", IMAGES)
    assert fake.kwargs["output_config"]["format"]["type"] == "json_schema"
    assert fake.kwargs["messages"][0]["content"][0]["type"] == "image"
    assert (res.input_tokens, res.output_tokens, res.request_id) == (6200, 310, "req_test")
    assert res.extraction.supply_number.value == "1 23456789-01 2"


def test_anthropic_extractor_rejects_truncated_output():
    from types import SimpleNamespace as NS
    from app.extractor import AnthropicExtractor
    fake = _FakeMessages('{"is_electricity', stop="max_tokens")
    with pytest.raises(ExtractionFailed):
        AnthropicExtractor(client=NS(messages=fake)).call("claude-haiku-5-5", IMAGES)


# ---------- μορφές από τους 3 λογαριασμούς της άσκησης ----------

@pytest.mark.parametrize("raw", ["1 00527419-03 6", "1-07214837-09", "221849307-02 5"])
def test_supply_number_formats_from_samples(raw):
    _, _, ok = check_supply_number(raw)
    assert ok


def test_normalize_abbreviations_and_hyphens():
    assert normalize_for_compare("city", "ΑΓ.ΑΝΑΡΓΥΡΟΙ") == normalize_for_compare("city", "Αγ. Ανάργυροι")
    assert normalize_for_compare("full_name", "ΑΝΔΡΕΑΣ-ΚΩΝΣΤΑΝΤΙΝΟΣ") == normalize_for_compare(
        "full_name", "Ανδρέας Κωνσταντίνος")


def test_evaluate_accepts_alternatives(tmp_path):
    from scripts.evaluate import score
    truth = {"a.pdf": {"full_name": "Α", "street_address": "Β 1", "postal_code": "55134",
                       "city": ["ΘΕΣΣΑΛΟΝΙΚΗ", "ΚΑΛΑΜΑΡΙΑ"], "supply_number": "221849307-02 5"}}
    results = {"settings": {"primary_model": "m"}, "results": [{
        "file": "a.pdf", "response_time_s": 1.0, "cost_eur": 0.001,
        "form": {"full_name": "Α", "street_address": "Β 1", "postal_code": "55134",
                 "city": "Καλαμαριά", "supply_number": "2 21849307-02 5"}}]}
    s = score(truth, results)
    assert s["overall_field_accuracy"] == 1.0 and s["bills_fully_correct"] == "1/1"


# ---------- Gemini (ψεύτικος client, χωρίς δίκτυο) ----------

class _FakeGeminiModels:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def _gemini_response(text, finish="STOP", prompt=9500, cand=280, thoughts=400):
    from types import SimpleNamespace as NS
    return NS(text=text, candidates=[NS(finish_reason=NS(name=finish))], response_id="resp_1",
              usage_metadata=NS(prompt_token_count=prompt, candidates_token_count=cand, thoughts_token_count=thoughts))


def test_gemini_counts_thinking_as_output_and_parses():
    from types import SimpleNamespace as NS
    from app.extractor import GeminiExtractor
    payload = MockExtractor().call("gemini-2.5-flash", IMAGES).extraction.model_dump_json()
    models = _FakeGeminiModels([_gemini_response(payload)])
    res = GeminiExtractor(client=NS(models=models), sleep=lambda s: None).call("gemini-2.5-flash", IMAGES)
    assert (res.input_tokens, res.output_tokens) == (9500, 680)
    # 9.500 × 0,30/1M + 680 × 2,50/1M
    assert res.cost.usd == pytest.approx(0.00285 + 0.0017)
    cfg = models.calls[0]["config"]
    assert cfg.response_mime_type == "application/json" and cfg.response_json_schema["type"] == "object"


def test_gemini_retries_on_rate_limit_then_succeeds():
    from types import SimpleNamespace as NS
    from google.genai import errors
    from app.extractor import GeminiExtractor
    payload = MockExtractor().call("gemini-2.5-flash", IMAGES).extraction.model_dump_json()
    err = errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})
    models = _FakeGeminiModels([err, _gemini_response(payload)])
    waits = []
    res = GeminiExtractor(client=NS(models=models), sleep=waits.append).call("gemini-2.5-flash", IMAGES)
    assert len(models.calls) == 2 and waits == [10] and res.extraction.postal_code.value == "176 71"


def test_gemini_truncated_output_fails():
    from types import SimpleNamespace as NS
    from app.extractor import GeminiExtractor
    models = _FakeGeminiModels([_gemini_response('{"is_', finish="MAX_TOKENS")])
    with pytest.raises(ExtractionFailed):
        GeminiExtractor(client=NS(models=models), sleep=lambda s: None).call("gemini-2.5-flash", IMAGES)


def test_routing_reports_missing_key(monkeypatch):
    from app.extractor import RoutingExtractor
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ExtractionFailed, match="ANTHROPIC_API_KEY"):
        RoutingExtractor().call("claude-haiku-5-5", IMAGES)
    with pytest.raises(ExtractionFailed):
        RoutingExtractor().call("gpt-5", IMAGES)


def test_unknown_model_price_does_not_crash():
    c = compute_cost("gemini-9-ultra", 1000, 100)
    assert c.usd == 0 and "Δεν υπάρχει τιμή" in c.calculation


def test_gemini_35_flash_lite_price(monkeypatch):
    monkeypatch.setattr(config, "USD_PER_EUR", 1.0)
    assert compute_cost("gemini-3.5-flash-lite", 10_000, 1_000).usd == pytest.approx(0.003 + 0.0025)
