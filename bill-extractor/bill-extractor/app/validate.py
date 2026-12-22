"""Έλεγχοι με κανόνες πάνω στις τιμές του μοντέλου.

Το μοντέλο μπορεί να διαβάσει λάθος ένα ψηφίο ή να πάρει λάθος αριθμό.
Οι κανόνες εδώ πιάνουν ό,τι είναι σίγουρα λάθος (ΤΚ με 4 ψηφία, αριθμός
παροχής με 7 ψηφία) και σημαδεύουν το πεδίο για έλεγχο από τον χρήστη.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field

from .schema import FORM_FIELDS, Extraction

# Κατάσταση πεδίου για το UI:
#   ok       πράσινο: υψηλή βεβαιότητα και περνά τους ελέγχους
#   check    κίτρινο: να το κοιτάξει ο χρήστης
#   invalid  κόκκινο: δεν περνά τον έλεγχο μορφής
#   missing  κόκκινο: δεν βρέθηκε
STATUS_ORDER = {"ok": 0, "check": 1, "invalid": 2, "missing": 2}


@dataclass
class FieldResult:
    value: str
    confidence: str
    source_label: str
    status: str
    messages: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def collapse_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def digits_only(s: str) -> str:
    return re.sub(r"\D", "", s or "")


def check_postal_code(value: str) -> tuple[str, list[str], bool]:
    """Ελληνικός ΤΚ: 5 ψηφία, πρώτο ψηφίο 1-8."""
    d = digits_only(value)
    if len(d) != 5:
        return d or value, [f"Ο ΤΚ πρέπει να έχει 5 ψηφία (βρέθηκαν {len(d)})."], False
    if d[0] not in "12345678":
        return d, ["Οι ελληνικοί ΤΚ ξεκινούν από 1 έως 8."], False
    return d, [], True


def check_supply_number(value: str) -> tuple[str, list[str], bool]:
    """Αριθμός παροχής ΔΕΔΔΗΕ, π.χ. «1 23456789-01 2».

    1 ψηφίο περιοχής + 8 ψηφία + 2 ψηφία διαδοχής (+ 1 ψηφίο ελέγχου) = 9, 11 ή 12 ψηφία.
    Κρατάμε τη μορφή όπως τυπώνεται, γιατί έτσι την ξαναβρίσκει ο χρήστης στον λογαριασμό.
    """
    v = collapse_spaces(value)
    d = digits_only(v)
    if len(d) not in (9, 11, 12):
        return v, [f"Ο αριθμός παροχής έχει συνήθως 11 ψηφία (βρέθηκαν {len(d)})."], False
    if d[0] == "0":
        return v, ["Ο αριθμός παροχής δεν ξεκινά από 0."], False
    msgs = []
    if len(d) == 9:
        msgs.append("Βρέθηκαν μόνο τα 9 πρώτα ψηφία. Λείπουν τα ψηφία διαδοχής (-ΧΧ).")
    return v, msgs, not msgs


def check_street(value: str) -> tuple[str, list[str], bool]:
    v = collapse_spaces(value)
    if not re.search(r"\d", v):
        # Σε χωριά/αγροτεμάχια υπάρχει διεύθυνση χωρίς αριθμό, άρα προειδοποίηση, όχι λάθος.
        return v, ["Η διεύθυνση δεν έχει αριθμό. Έλεγξε αν λείπει."], True
    return v, [], True


def check_text(value: str) -> tuple[str, list[str], bool]:
    v = collapse_spaces(value)
    if v and not any(ch.isalpha() for ch in v):
        return v, ["Περιμέναμε γράμματα, όχι μόνο αριθμούς."], False
    return v, [], True


CHECKS = {
    "full_name": check_text,
    "street_address": check_street,
    "postal_code": check_postal_code,
    "city": check_text,
    "supply_number": check_supply_number,
}


def evaluate_field(name: str, value: str, confidence: str = "high", source_label: str = "") -> FieldResult:
    raw = collapse_spaces(value)
    if not raw:
        return FieldResult("", confidence, source_label, "missing", ["Δεν βρέθηκε στον λογαριασμό."])
    normalized, messages, valid = CHECKS[name](raw)
    if not valid:
        status = "invalid"
    elif messages or confidence != "high":
        status = "check"
    else:
        status = "ok"
    if confidence == "low":
        messages = ["Το μοντέλο δεν είναι σίγουρο γι' αυτή την τιμή.", *messages]
    elif confidence == "medium" and not messages:
        messages = ["Έλεγξέ το: το μοντέλο το βρήκε με μέτρια βεβαιότητα."]
    return FieldResult(normalized, confidence, source_label, status, messages)


def evaluate(extraction: Extraction) -> dict[str, FieldResult]:
    return {
        name: evaluate_field(name, f.value, f.confidence, f.source_label)
        for name in FORM_FIELDS
        for f in [getattr(extraction, name)]
    }


def needs_escalation(results: dict[str, FieldResult], extraction: Extraction) -> bool:
    """Ξανατρέχουμε με ισχυρότερο μοντέλο αν κάτι δεν είναι καθαρό."""
    if not extraction.is_electricity_bill:
        return False  # δεν βοηθά ένα καλύτερο μοντέλο σε λάθος έγγραφο
    return any(r.status in ("invalid", "missing") or r.confidence == "low" for r in results.values())


def validate_submission(fields: dict[str, str]) -> dict[str, list[str]]:
    """Έλεγχος κατά την υποβολή. Επιστρέφει λάθη ανά πεδίο (κενό dict = εντάξει)."""
    errors: dict[str, list[str]] = {}
    for name in FORM_FIELDS:
        value = collapse_spaces(fields.get(name, ""))
        if not value:
            errors[name] = ["Υποχρεωτικό πεδίο."]
            continue
        _, msgs, valid = CHECKS[name](value)
        if not valid:
            errors[name] = msgs
    return errors


def normalize_for_compare(name: str, value: str) -> str:
    """Κανονικοποίηση για σύγκριση με τη σωστή τιμή (αξιολόγηση, διορθώσεις χρήστη)."""
    if name in ("postal_code", "supply_number"):
        return digits_only(value)
    v = unicodedata.normalize("NFD", collapse_spaces(value))
    v = "".join(ch for ch in v if unicodedata.category(ch) != "Mn")  # χωρίς τόνους
    v = v.casefold().replace("ς", "σ")
    # Χωρίς στίξη και κενά: «ΑΓ.ΑΝΑΡΓΥΡΟΙ» = «ΑΓ. ΑΝΑΡΓΥΡΟΙ», «ΑΝΔΡΕΑΣ-ΚΩΝΣΤΑΝΤΙΝΟΣ» = «ΑΝΔΡΕΑΣ ΚΩΝΣΤΑΝΤΙΝΟΣ».
    return re.sub(r"[\s.,\-/]", "", v)
