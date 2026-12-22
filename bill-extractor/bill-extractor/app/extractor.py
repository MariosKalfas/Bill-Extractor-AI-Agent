"""Κλήση στο μοντέλο και η ροή εξαγωγής (μοντέλο → έλεγχοι → κλιμάκωση)."""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Protocol

from . import config
from .preprocess import PreparedImage
from .pricing import Cost, compute_cost, sum_costs
from .prompt import SYSTEM_PROMPT, USER_INSTRUCTION
from .schema import EXTRACTION_JSON_SCHEMA, Extraction
from .validate import FieldResult, evaluate, needs_escalation

log = logging.getLogger("bill_extractor")


class ExtractionFailed(RuntimeError):
    """Το μοντέλο δεν έδωσε χρήσιμη απάντηση. Ο χρήστης συμπληρώνει χειροκίνητα."""

    def __init__(self, message: str, kind: str = "error"):
        super().__init__(message)
        self.kind = kind  # "timeout" | "unavailable" | "bad_output" | "error"


@dataclass
class CallResult:
    model: str
    extraction: Extraction
    latency_s: float
    input_tokens: int
    output_tokens: int
    cost: Cost
    request_id: str | None = None

    def summary(self) -> dict:
        return {
            "model": self.model,
            "latency_s": round(self.latency_s, 3),
            "tokens": {"input": self.input_tokens, "output": self.output_tokens},
            "cost": self.cost.to_dict(),
            "request_id": self.request_id,
        }


class Extractor(Protocol):
    def call(self, model: str, images: list[PreparedImage]) -> CallResult: ...


class AnthropicExtractor:
    def __init__(self, client=None):
        if client is None:
            import anthropic

            # Το κλειδί διαβάζεται από τη μεταβλητή ANTHROPIC_API_KEY.
            if not os.getenv("ANTHROPIC_API_KEY"):
                raise RuntimeError("Λείπει το ANTHROPIC_API_KEY")
            client = anthropic.Anthropic(timeout=config.API_TIMEOUT_S, max_retries=config.API_MAX_RETRIES)
        self.client = client

    def call(self, model: str, images: list[PreparedImage]) -> CallResult:
        import anthropic

        content: list[dict] = [
            {"type": "image", "source": {"type": "base64", "media_type": im.media_type, "data": im.b64()}}
            for im in images
        ]
        content.append({"type": "text", "text": USER_INSTRUCTION})

        t0 = time.perf_counter()
        try:
            resp = self.client.messages.create(
                model=model,
                max_tokens=config.MAX_OUTPUT_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": content}],
                output_config={"format": {"type": "json_schema", "schema": EXTRACTION_JSON_SCHEMA}},
            )
        except anthropic.APITimeoutError as exc:
            raise ExtractionFailed("Το μοντέλο δεν απάντησε εγκαίρως.", "timeout") from exc
        except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as exc:
            raise ExtractionFailed("Η υπηρεσία του μοντέλου δεν είναι διαθέσιμη.", "unavailable") from exc
        except anthropic.APIStatusError as exc:
            raise ExtractionFailed(f"Σφάλμα API ({exc.status_code}).", "error") from exc
        latency = time.perf_counter() - t0

        usage = resp.usage
        cost = compute_cost(model, usage.input_tokens, usage.output_tokens)
        request_id = getattr(resp, "_request_id", None)
        log.info("model=%s latency=%.2fs in=%d out=%d eur=%.6f stop=%s req=%s",
                 model, latency, usage.input_tokens, usage.output_tokens, cost.eur, resp.stop_reason, request_id)

        if resp.stop_reason in ("refusal", "max_tokens"):
            raise ExtractionFailed(f"Ημιτελής απάντηση ({resp.stop_reason}).", "bad_output")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        try:
            extraction = Extraction.model_validate(json.loads(text))
        except (ValueError, TypeError) as exc:
            raise ExtractionFailed("Η απάντηση δεν είχε τη σωστή μορφή.", "bad_output") from exc

        return CallResult(model, extraction, latency, usage.input_tokens, usage.output_tokens, cost, request_id)


class GeminiExtractor:
    """Ίδιο prompt, ίδιο schema, ίδιες εικόνες, μέσω του Gemini API (google-genai SDK).

    Το κλειδί διαβάζεται από τη μεταβλητή GEMINI_API_KEY (ή GOOGLE_API_KEY).
    Η δωρεάν βαθμίδα έχει χαμηλά όρια ανά λεπτό, γι' αυτό ξαναδοκιμάζουμε σε 429.
    """

    def __init__(self, client=None, sleep=time.sleep):
        if client is None:
            from google import genai
            from google.genai import types

            client = genai.Client(http_options=types.HttpOptions(timeout=int(config.API_TIMEOUT_S * 1000)))
        self.client = client
        self.sleep = sleep

    def _config(self):
        from google.genai import types

        kwargs = dict(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_json_schema=EXTRACTION_JSON_SCHEMA,
            max_output_tokens=config.MAX_OUTPUT_TOKENS * 4,  # περιθώριο για τα tokens σκέψης
        )
        if config.GEMINI_THINKING_LEVEL:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=config.GEMINI_THINKING_LEVEL.upper())
        return types.GenerateContentConfig(**kwargs)

    def call(self, model: str, images: list[PreparedImage]) -> CallResult:
        from google.genai import errors, types

        contents = [types.Part.from_bytes(data=im.data, mime_type=im.media_type) for im in images]
        contents.append(USER_INSTRUCTION)

        attempts = config.API_MAX_RETRIES + 1
        t0 = time.perf_counter()
        for attempt in range(attempts):
            t0 = time.perf_counter()
            try:
                resp = self.client.models.generate_content(model=model, contents=contents, config=self._config())
                break
            except errors.APIError as exc:
                code = getattr(exc, "code", None)
                retryable = code == 429 or (isinstance(code, int) and code >= 500)
                if retryable and attempt < attempts - 1:
                    wait = 10 * (attempt + 1)  # η δωρεάν βαθμίδα μετρά αιτήματα ανά λεπτό
                    log.warning("gemini %s, νέα προσπάθεια σε %ss", code, wait)
                    self.sleep(wait)
                    continue
                if code == 429:
                    raise ExtractionFailed(f"Ξεπεράστηκε το όριο αιτημάτων του Gemini: {getattr(exc, 'message', exc)}",
                                           "unavailable") from exc
                if isinstance(code, int) and code >= 500:
                    raise ExtractionFailed("Η υπηρεσία του Gemini δεν είναι διαθέσιμη.", "unavailable") from exc
                raise ExtractionFailed(f"Σφάλμα Gemini API ({code}): {getattr(exc, 'message', exc)}", "error") from exc
            except Exception as exc:  # noqa: BLE001 - timeout ή δίκτυο από τον HTTP client
                if "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower():
                    raise ExtractionFailed("Το μοντέλο δεν απάντησε εγκαίρως.", "timeout") from exc
                raise ExtractionFailed(f"Σφάλμα σύνδεσης με το Gemini: {type(exc).__name__}", "unavailable") from exc
        latency = time.perf_counter() - t0

        um = resp.usage_metadata
        input_tokens = um.prompt_token_count or 0
        thoughts = um.thoughts_token_count or 0
        # Τα tokens σκέψης χρεώνονται με την τιμή εξόδου, άρα μετρούν ως έξοδος.
        output_tokens = (um.candidates_token_count or 0) + thoughts
        cost = compute_cost(model, input_tokens, output_tokens)
        finish = resp.candidates[0].finish_reason if resp.candidates else None
        finish_name = getattr(finish, "name", str(finish))
        log.info("model=%s latency=%.2fs in=%d out=%d (thinking %d) eur=%.6f finish=%s",
                 model, latency, input_tokens, output_tokens, thoughts, cost.eur, finish_name)

        if finish_name not in ("STOP", "None"):
            raise ExtractionFailed(f"Ημιτελής απάντηση ({finish_name}).", "bad_output")
        try:
            extraction = Extraction.model_validate(json.loads(resp.text or ""))
        except (ValueError, TypeError) as exc:
            raise ExtractionFailed("Η απάντηση δεν είχε τη σωστή μορφή.", "bad_output") from exc
        return CallResult(model, extraction, latency, input_tokens, output_tokens, cost, getattr(resp, "response_id", None))


class RoutingExtractor:
    """Στέλνει κάθε κλήση στον πάροχο του μοντέλου. Οι clients φτιάχνονται όταν χρειαστούν,
    οπότε τρέχει και μόνο με ένα από τα δύο κλειδιά."""

    def __init__(self):
        self._by_provider: dict[str, Extractor] = {}

    def _get(self, provider: str) -> Extractor:
        if provider not in self._by_provider:
            try:
                self._by_provider[provider] = GeminiExtractor() if provider == "gemini" else AnthropicExtractor()
            except Exception as exc:  # noqa: BLE001 - π.χ. λείπει το κλειδί
                var = "GEMINI_API_KEY" if provider == "gemini" else "ANTHROPIC_API_KEY"
                raise ExtractionFailed(f"Δεν ρυθμίστηκε ο πάροχος {provider} (λείπει το {var};).", "error") from exc
        return self._by_provider[provider]

    def call(self, model: str, images: list[PreparedImage]) -> CallResult:
        try:
            provider = config.provider_of(model)
        except ValueError as exc:
            raise ExtractionFailed(str(exc), "error") from exc
        return self._get(provider).call(model, images)


class MockExtractor:
    """Σταθερή απάντηση με πλασματικά στοιχεία, για demo του UI και για tests χωρίς κλειδί."""

    def call(self, model: str, images: list[PreparedImage]) -> CallResult:
        payload = {
            "is_electricity_bill": True,
            "provider": "ΠΑΡΑΔΕΙΓΜΑ ΕΝΕΡΓΕΙΑΚΗ",
            "full_name": {"value": "ΠΑΠΑΔΟΠΟΥΛΟΣ ΓΕΩΡΓΙΟΣ", "confidence": "high", "source_label": "Ονοματεπώνυμο"},
            "street_address": {"value": "ΑΓΙΟΥ ΔΗΜΗΤΡΙΟΥ 25", "confidence": "high",
                               "source_label": "Διεύθυνση Παροχής"},
            "postal_code": {"value": "176 71", "confidence": "high", "source_label": "Διεύθυνση Παροχής"},
            "city": {"value": "ΚΑΛΛΙΘΕΑ", "confidence": "medium", "source_label": "Διεύθυνση Παροχής"},
            "supply_number": {"value": "1 23456789-01 2", "confidence": "high", "source_label": "Αρ. Παροχής"},
            "mailing_address_if_different": "",
            "warnings": [],
        }
        in_tok = sum(im.estimated_tokens for im in images) + 1500
        out_tok = 220
        return CallResult(model, Extraction.model_validate(payload), 0.01, in_tok, out_tok,
                          compute_cost(model, in_tok, out_tok), "mock")


def make_extractor() -> Extractor:
    return MockExtractor() if config.EXTRACTOR == "mock" else RoutingExtractor()


@dataclass
class PipelineResult:
    extraction: Extraction
    fields: dict[str, FieldResult]
    calls: list[CallResult]
    escalated: bool
    errors: list[str] = field(default_factory=list)

    @property
    def total_cost(self) -> Cost:
        return sum_costs([c.cost for c in self.calls])

    @property
    def total_latency_s(self) -> float:
        return sum(c.latency_s for c in self.calls)

    def to_dict(self) -> dict:
        return {
            "is_electricity_bill": self.extraction.is_electricity_bill,
            "provider": self.extraction.provider,
            "fields": {k: v.to_dict() for k, v in self.fields.items()},
            "mailing_address_if_different": self.extraction.mailing_address_if_different,
            "warnings": self.extraction.warnings,
            "escalated": self.escalated,
            "errors": self.errors,
            "calls": [c.summary() for c in self.calls],
            "total_latency_s": round(self.total_latency_s, 3),
            "total_cost": self.total_cost.to_dict(),
        }


def run_pipeline(extractor: Extractor, images: list[PreparedImage],
                 primary: str | None = None, escalation: str | None = None) -> PipelineResult:
    """Πρώτα το φθηνό μοντέλο. Αν κάποιο πεδίο λείπει, είναι άκυρο ή αβέβαιο,
    μία δεύτερη κλήση στο ισχυρότερο μοντέλο. Αν αποτύχει η δεύτερη, κρατάμε την πρώτη."""
    primary = primary or config.PRIMARY_MODEL
    escalation = config.ESCALATION_MODEL if escalation is None else escalation

    errors: list[str] = []
    try:
        first = extractor.call(primary, images)
    except ExtractionFailed as exc:
        if not escalation:
            raise
        errors.append(f"{primary}: {exc}")
        # Το πρώτο μοντέλο απέτυχε εντελώς: δοκιμάζουμε το δεύτερο ως εφεδρικό.
        second = extractor.call(escalation, images)
        return PipelineResult(second.extraction, evaluate(second.extraction), [second], True, errors)

    fields = evaluate(first.extraction)
    if not escalation or escalation == primary or not needs_escalation(fields, first.extraction):
        return PipelineResult(first.extraction, fields, [first], False, errors)

    try:
        second = extractor.call(escalation, images)
    except ExtractionFailed as exc:
        errors.append(f"{escalation}: {exc}")
        return PipelineResult(first.extraction, fields, [first], False, errors)
    return PipelineResult(second.extraction, evaluate(second.extraction), [first, second], True, errors)
