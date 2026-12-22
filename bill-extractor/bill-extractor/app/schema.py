"""Η μορφή της απάντησης του μοντέλου.

Το JSON Schema στέλνεται στο API (structured outputs), οπότε η απάντηση
είναι εγγυημένα έγκυρο JSON με αυτά ακριβώς τα πεδία. Τιμή που δεν βρέθηκε
= κενή συμβολοσειρά (όχι null), για απλούστερο σχήμα.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

FORM_FIELDS = ["full_name", "street_address", "postal_code", "city", "supply_number"]

FIELD_LABELS_EL = {
    "full_name": "Ονοματεπώνυμο",
    "street_address": "Διεύθυνση",
    "postal_code": "ΤΚ",
    "city": "Πόλη / Περιοχή",
    "supply_number": "Αριθμός παροχής",
}

Confidence = Literal["high", "medium", "low"]


class ExtractedField(BaseModel):
    value: str
    confidence: Confidence
    source_label: str


class Extraction(BaseModel):
    is_electricity_bill: bool
    provider: str
    full_name: ExtractedField
    street_address: ExtractedField
    postal_code: ExtractedField
    city: ExtractedField
    supply_number: ExtractedField
    mailing_address_if_different: str
    warnings: list[str]


_FIELD_SCHEMA = {
    "type": "object",
    "properties": {
        "value": {"type": "string", "description": "Η τιμή όπως είναι τυπωμένη, ή \"\" αν δεν βρέθηκε."},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "source_label": {"type": "string",
                         "description": "Η ετικέτα του λογαριασμού δίπλα στην τιμή, π.χ. \"Διεύθυνση Παροχής\"."},
    },
    "required": ["value", "confidence", "source_label"],
    "additionalProperties": False,
}

EXTRACTION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "is_electricity_bill": {"type": "boolean"},
        "provider": {"type": "string", "description": "Ο πάροχος ρεύματος που εκδίδει τον λογαριασμό."},
        "full_name": _FIELD_SCHEMA,
        "street_address": _FIELD_SCHEMA,
        "postal_code": _FIELD_SCHEMA,
        "city": _FIELD_SCHEMA,
        "supply_number": _FIELD_SCHEMA,
        "mailing_address_if_different": {"type": "string"},
        "warnings": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["is_electricity_bill", "provider", *FORM_FIELDS, "mailing_address_if_different", "warnings"],
    "additionalProperties": False,
}
