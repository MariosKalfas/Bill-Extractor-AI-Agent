"""Υπολογισμός κόστους κλήσης από τα tokens που επιστρέφει το API."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from . import config


@dataclass
class Cost:
    usd: float
    eur: float
    calculation: str

    def to_dict(self) -> dict:
        return asdict(self)


def price_for(model: str, input_tokens: int) -> tuple[float, float]:
    """Τιμή εισόδου/εξόδου (USD ανά 1M tokens) για το μοντέλο."""
    try:
        p = config.PRICING_USD_PER_MTOK[model]
    except KeyError as exc:
        raise ValueError(f"Δεν υπάρχει τιμή για το μοντέλο {model!r} στο config.PRICING_USD_PER_MTOK") from exc
    if input_tokens > 100_000 and "input_over_100k" in p:
        return p["input_over_100k"], p["output_over_100k"]
    return p["input"], p["output"]


def compute_cost(model: str, input_tokens: int, output_tokens: int) -> Cost:
    try:
        in_price, out_price = price_for(model, input_tokens)
    except ValueError:
        # Η κλήση έγινε κανονικά: δεν τη χάνουμε επειδή λείπει η τιμή, απλώς το λέμε.
        return Cost(usd=0.0, eur=0.0, calculation=(
            f"{input_tokens} tokens εισόδου, {output_tokens} tokens εξόδου. Δεν υπάρχει τιμή για το "
            f"{model} στο config.PRICING_USD_PER_MTOK: πρόσθεσέ τη για να υπολογιστεί το κόστος."))
    usd_in = input_tokens * in_price / 1_000_000
    usd_out = output_tokens * out_price / 1_000_000
    usd = usd_in + usd_out
    eur = usd / config.USD_PER_EUR
    calc = (
        f"{input_tokens} tokens εισόδου × ${in_price:.2f}/1M = ${usd_in:.6f}; "
        f"{output_tokens} tokens εξόδου × ${out_price:.2f}/1M = ${usd_out:.6f}; "
        f"σύνολο ${usd:.6f} ÷ {config.USD_PER_EUR} USD/EUR = €{eur:.6f}"
    )
    return Cost(usd=round(usd, 8), eur=round(eur, 8), calculation=calc)


def sum_costs(costs: list[Cost]) -> Cost:
    usd = sum(c.usd for c in costs)
    eur = sum(c.eur for c in costs)
    calc = " + ".join(f"€{c.eur:.6f}" for c in costs) + f" = €{eur:.6f}" if len(costs) > 1 else (
        costs[0].calculation if costs else "χωρίς κλήση")
    return Cost(usd=round(usd, 8), eur=round(eur, 8), calculation=calc)
