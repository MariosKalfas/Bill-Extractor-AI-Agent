"""Ρυθμίσεις εφαρμογής. Όλα έρχονται από μεταβλητές περιβάλλοντος.

Τα κλειδιά API ΔΕΝ διαβάζονται εδώ: κάθε SDK παίρνει το δικό του από το
περιβάλλον (ANTHROPIC_API_KEY για Claude, GEMINI_API_KEY για Gemini).
Ο πάροχος επιλέγεται από το όνομα του μοντέλου («claude-…» ή «gemini-…»).
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


# Μοντέλο πρώτης γραμμής και (προαιρετικά) μοντέλο κλιμάκωσης.
# Αν το πρώτο επιστρέψει πεδίο με χαμηλή βεβαιότητα ή τιμή που δεν περνά
# τον έλεγχο, ξανατρέχουμε μία φορά με το δεύτερο. Κενό = χωρίς κλιμάκωση.
PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "claude-haiku-5-5")
ESCALATION_MODEL = os.getenv("ESCALATION_MODEL", "claude-sonnet-5-5")

# "anthropic" (πραγματικές κλήσεις) ή "mock" (σταθερή απάντηση, για demo/tests χωρίς κλειδί).
EXTRACTOR = os.getenv("EXTRACTOR", "anthropic")

# Χρονικά όρια και επαναλήψεις της κλήσης στο API.
API_TIMEOUT_S = _env_float("API_TIMEOUT_S", 30.0)
API_MAX_RETRIES = _env_int("API_MAX_RETRIES", 2)
MAX_OUTPUT_TOKENS = _env_int("MAX_OUTPUT_TOKENS", 1024)

# Όρια αρχείων εισόδου.
MAX_UPLOAD_MB = _env_float("MAX_UPLOAD_MB", 15.0)
MAX_PDF_PAGES_ACCEPTED = _env_int("MAX_PDF_PAGES_ACCEPTED", 20)  # πάνω από αυτό απορρίπτεται
PAGES_TO_SEND = _env_int("PAGES_TO_SEND", 2)  # πόσες πρώτες σελίδες στέλνουμε στο μοντέλο

# Προετοιμασία εικόνας. Τα μοντέλα Claude 5.x δέχονται έως 2576 px στη μεγάλη
# πλευρά και έως 4784 visual tokens ανά εικόνα (1 token = μπλοκ 28x28 px).
# Μικραίνουμε εμείς την εικόνα ώστε να χωρά, για προβλέψιμο κόστος.
MAX_IMAGE_TOKENS = _env_int("MAX_IMAGE_TOKENS", 4784)
MAX_LONG_EDGE_PX = _env_int("MAX_LONG_EDGE_PX", 2576)
JPEG_QUALITY = _env_int("JPEG_QUALITY", 90)

# Gemini: επίπεδο «σκέψης» (minimal/low/medium/high). Κενό = η προεπιλογή του μοντέλου.
# Τα tokens σκέψης χρεώνονται ως έξοδος και μετρώνται στο κόστος σε κάθε περίπτωση.
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "")

# Τιμοκατάλογος σε USD ανά 1 εκατομμύριο tokens (βασικές τιμές paid tier, χωρίς batch/caching).
# Στη δωρεάν βαθμίδα του Gemini δεν πληρώνεις, αλλά το κόστος υπολογίζεται με τις
# τιμές της πληρωμένης, γιατί αυτό θα κόστιζε η κλήση σε παραγωγή.
PRICING_SOURCES = {
    "claude": "https://platform.claude.com/docs/en/about-claude/pricing (έλεγχος 2026-12-11)",
    "gemini": "https://ai.google.dev/gemini-api/docs/pricing (έλεγχος 2026-12-11, τιμές paid tier)",
}
PRICING_SOURCE = PRICING_SOURCES["claude"]
PRICING_USD_PER_MTOK: dict[str, dict[str, float]] = {
    # Το Haiku 5.5 έχει δύο κλίμακες: έως 100k tokens εισόδου και πάνω από 100k.
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50,
                         "input_over_100k": 0.50, "output_over_100k": 2.50},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00},
    "claude-opus-5-5": {"input": 4.00, "output": 20.00},
    # Gemini: τιμή εισόδου για κείμενο/εικόνα. Η έξοδος περιλαμβάνει τα tokens σκέψης.
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-3-flash-preview": {"input": 0.50, "output": 3.00},
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},
    "gemini-3.5-flash": {"input": 1.50, "output": 9.00},
    # Το 2.5 Flash δεν δίνεται πια σε νέους χρήστες. Η Google προτείνει το 3.5 Flash-Lite.
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
}


def provider_of(model: str) -> str:
    if model.startswith("gemini-"):
        return "gemini"
    if model.startswith("claude-"):
        return "claude"
    raise ValueError(f"Άγνωστος πάροχος για το μοντέλο {model!r}")

# Ισοτιμία για μετατροπή σε €. Επίσημη ισοτιμία αναφοράς ΕΚΤ 10/12/2026: 1 EUR = 1.0855 USD.
USD_PER_EUR = _env_float("USD_PER_EUR", 1.0855)
FX_SOURCE = os.getenv("FX_SOURCE", "ΕΚΤ, ισοτιμία αναφοράς 10/12/2026")

# Πού γράφονται οι υποβολές της φόρμας στο demo (JSON Lines). Τα αρχεία των
# λογαριασμών ΔΕΝ αποθηκεύονται πουθενά: επεξεργάζονται στη μνήμη και πετιούνται.
SUBMISSIONS_PATH = Path(os.getenv("SUBMISSIONS_PATH", str(BASE_DIR / "data" / "submissions.jsonl")))
