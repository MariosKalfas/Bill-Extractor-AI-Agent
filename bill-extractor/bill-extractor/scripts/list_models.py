"""Δείχνει ποια μοντέλα Gemini επιτρέπει το κλειδί σου (η λίστα αλλάζει συχνά).

  python -m scripts.list_models
"""
from __future__ import annotations

from app import config


def main() -> int:
    from google import genai

    client = genai.Client()
    for m in client.models.list():
        name = m.name.removeprefix("models/")
        actions = getattr(m, "supported_actions", None) or []
        if "flash" in name and (not actions or "generateContent" in actions):
            priced = "τιμή στο config" if name in config.PRICING_USD_PER_MTOK else "χωρίς τιμή στο config"
            print(f"{name:40s} {priced}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
