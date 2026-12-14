"""Bridge between the browser demo and the simulator.

The demo (``docs/index.html``) runs this package *inside the browser* with
Pyodide, a build of Python for WebAssembly. The JavaScript side only reads the
form and draws charts. It sends the form values here as a JSON string and gets
JSON back, so every number on the page comes from the same code that
``run_example.py`` and the tests use. There is no second copy of the model to
keep in sync.

To add a feature to the demo, add it here (and a form field in index.html).

The three entry points, each JSON string in, JSON string out:

* :func:`setup` returns the market presets and scenario presets for the form.
* :func:`run` simulates one plan and returns the headline numbers and chart data.
* :func:`grid` returns the success grid over spending levels and stock shares,
  which is slower, so the page asks for it separately.

They also work as plain Python, which is how ``tests/test_web.py`` checks them::

    import json
    from retirement_mc import web

    out = json.loads(web.run(json.dumps({"spending": 40_000})))
    print(out["summary"]["success"])     # 0.894, the README's 4% rule figure
"""

from __future__ import annotations

import json
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .analysis import reorder_demo, sequence_quintiles, success_grid
from .income import Annuity, IncomeStream, price_payout_rate, social_security
from .mortality import GompertzMortality
from .returns import HISTORICAL_US, MUTED_FORWARD, MarketAssumptions, generate_returns
from .simulation import RetirementPlan, SimulationConfig, simulate

MARKETS = {"historical": HISTORICAL_US, "muted": MUTED_FORWARD}

# Annuity pricing, matching run_example.py: Gompertz mortality, a 5% insurer
# load, a 4.5% nominal discount rate for fixed payments and 2% real for
# inflation-adjusted ones.
FIXED_ANNUITY_RATE = 0.045
REAL_ANNUITY_RATE = 0.020
ANNUITY_LOAD = 0.05

# Default inputs. Anything the page leaves out falls back to these.
DEFAULTS = {
    "portfolio": 1_000_000,
    "spending": 40_000,
    "years": 30,
    "retirement_age": 65,
    "stock_share": 0.60,
    "fee": 0.005,
    "rule": "fixed",
    "model": "lognormal",
    "market": "historical",           # "historical", "muted" or a dict of custom assumptions
    "n_paths": 10_000,
    "seed": 3044,
    "antithetic": False,
    "social_security": {"enabled": False, "benefit_at_fra": 30_000, "claim_age": 67},
    "pension": {"enabled": False, "amount": 20_000, "start_age": 65, "inflation_adjusted": False},
    "annuity": {"enabled": False, "premium": 250_000, "inflation_adjusted": True},
}

# Preset scenarios for the "Scenario" menu. Each one only lists what differs
# from DEFAULTS; income sources it doesn't mention are switched off.
SCENARIOS = {
    "classic": {
        "label": "The 4% rule",
        "description": "$1M, $40k a year, 60/40, 30 years and no other income: the textbook benchmark.",
        "inputs": {},
    },
    "social_security": {
        "label": "Typical retiree with Social Security",
        "description": "Retire at 65 with $1M and spend $80k. Social Security of $32k at 67 covers part of it.",
        "inputs": {
            "spending": 80_000,
            "social_security": {"enabled": True, "benefit_at_fra": 32_000, "claim_age": 67},
        },
    },
    "delay_ss": {
        "label": "Delay Social Security to 70",
        "description": "Same retiree, but waiting until 70 for a benefit 24% larger. The portfolio carries more early on.",
        "inputs": {
            "spending": 80_000,
            "social_security": {"enabled": True, "benefit_at_fra": 32_000, "claim_age": 70},
        },
    },
    "early": {
        "label": "Early retirement at 50",
        "description": "$1.5M at 50, spending $60k for 45 years. Social Security doesn't start until 67.",
        "inputs": {
            "portfolio": 1_500_000, "spending": 60_000, "years": 45, "retirement_age": 50,
            "stock_share": 0.70,
            "social_security": {"enabled": True, "benefit_at_fra": 26_000, "claim_age": 67},
        },
    },
    "conservative": {
        "label": "Conservative investor",
        "description": "The same $80k retiree with Social Security at 67, but mostly in bonds (30/70) to avoid volatility.",
        "inputs": {
            "spending": 80_000, "stock_share": 0.30,
            "social_security": {"enabled": True, "benefit_at_fra": 30_000, "claim_age": 67},
        },
    },
    "pension": {
        "label": "Retiring with a pension",
        "description": "Retire at 62 with $500k and spend $60k. A $30k pension with no cost-of-living raises, then Social Security at 67.",
        "inputs": {
            "portfolio": 500_000, "spending": 60_000, "years": 33, "retirement_age": 62,
            "stock_share": 0.50,
            "social_security": {"enabled": True, "benefit_at_fra": 28_000, "claim_age": 67},
            "pension": {"enabled": True, "amount": 30_000, "start_age": 62, "inflation_adjusted": False},
        },
    },
    "annuity": {
        "label": "Social Security plus an annuity",
        "description": "The $80k retiree moves $300k into an inflation-adjusted annuity to raise the income floor.",
        "inputs": {
            "spending": 80_000,
            "social_security": {"enabled": True, "benefit_at_fra": 32_000, "claim_age": 67},
            "annuity": {"enabled": True, "premium": 300_000, "inflation_adjusted": True},
        },
    },
}

MAX_PATHS = 25_000
GRID_PATHS = 10_000          # the grid runs 99 simulations, so it uses fewer paths
GRID_STOCKS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0)


# --------------------------------------------------------------------------
# Reading the inputs
# --------------------------------------------------------------------------

def _inputs(raw: dict) -> dict:
    """Fill in defaults, including inside the nested income settings."""
    out = {**DEFAULTS, **raw}
    for key in ("social_security", "pension", "annuity"):
        out[key] = {**DEFAULTS[key], **(raw.get(key) or {})}
    return out


def _market(value) -> MarketAssumptions:
    if isinstance(value, str):
        if value not in MARKETS:
            raise ValueError(f"unknown market preset {value!r}")
        return MARKETS[value]
    return MarketAssumptions(**{**_market_dict(HISTORICAL_US), **value, "label": "Custom"})


def _market_dict(m: MarketAssumptions) -> dict:
    return {
        "stock_mean": m.stock_mean, "stock_sd": m.stock_sd,
        "bond_mean": m.bond_mean, "bond_sd": m.bond_sd,
        "correlation": m.correlation, "inflation": m.inflation,
    }


def annuity_payout_rate(age: float, inflation_adjusted: bool) -> float:
    """Payout per $1 of premium for an immediate lifetime annuity bought at ``age``."""
    rate = REAL_ANNUITY_RATE if inflation_adjusted else FIXED_ANNUITY_RATE
    return price_payout_rate(age, GompertzMortality(), discount_rate=rate, load=ANNUITY_LOAD)


def build(raw: dict) -> tuple[RetirementPlan, SimulationConfig, dict]:
    """Turn the page's inputs into a plan and a config. Raises ValueError on bad inputs."""
    c = _inputs(raw)
    age = int(c["retirement_age"])
    income: list[IncomeStream] = []
    notes = {}

    ss = c["social_security"]
    if ss["enabled"]:
        stream = social_security(float(ss["benefit_at_fra"]), float(ss["claim_age"]), age)
        income.append(replace(stream, name="Social Security"))
        notes["social_security_amount"] = stream.amount

    pension = c["pension"]
    if pension["enabled"]:
        income.append(IncomeStream(
            name="Pension",
            amount=float(pension["amount"]),
            start_year=max(0, int(pension["start_age"]) - age),
            inflation_adjusted=bool(pension["inflation_adjusted"]),
        ))

    annuities = []
    ann = c["annuity"]
    if ann["enabled"]:
        rate = annuity_payout_rate(age, bool(ann["inflation_adjusted"]))
        annuities.append(Annuity(
            premium=float(ann["premium"]), payout_rate=rate,
            inflation_adjusted=bool(ann["inflation_adjusted"]), name="Annuity",
        ))
        notes["annuity_payout_rate"] = rate
        notes["annuity_payment"] = annuities[0].annual_payment

    n_paths = int(min(max(int(c["n_paths"]), 100), MAX_PATHS))
    antithetic = bool(c["antithetic"]) and c["model"] != "bootstrap"
    if antithetic and n_paths % 2:
        n_paths += 1
    config = SimulationConfig(
        n_paths=n_paths, seed=int(c["seed"]), model=c["model"],
        antithetic=antithetic, market=_market(c["market"]),
    )
    plan = RetirementPlan(
        initial_portfolio=float(c["portfolio"]),
        annual_spending=float(c["spending"]),
        stock_share=float(c["stock_share"]),
        fee=float(c["fee"]),
        horizon_years=int(c["years"]),
        rule=c["rule"],
        income=tuple(income),
        annuities=tuple(annuities),
        retirement_age=age,
    )
    return plan, config, notes


# --------------------------------------------------------------------------
# Return paths are cached: moving the spending or stock slider re-uses the
# same market paths instead of drawing new ones (and keeps results comparable).
# --------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _returns(market: MarketAssumptions, n_paths: int, n_years: int, model: str,
             antithetic: bool, seed: int, block_size: int):
    stock, bond = generate_returns(market, n_paths, n_years, model=model,
                                   antithetic=antithetic, seed=seed, block_size=block_size)
    stock.setflags(write=False)
    bond.setflags(write=False)
    return stock, bond


def _draws(plan: RetirementPlan, config: SimulationConfig):
    return _returns(config.market, config.n_paths, plan.n_years, config.model,
                    config.antithetic, config.seed, config.block_size)


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------

def _rounded(x, digits: int = 6):
    """Lists of plain floats for JSON (NumPy arrays aren't JSON-serializable)."""
    return np.round(np.asarray(x, dtype=float), digits).tolist()


def _respond(fn, payload: str) -> str:
    try:
        return json.dumps({"ok": True, **fn(json.loads(payload or "{}"))})
    except (ValueError, TypeError, KeyError) as e:
        return json.dumps({"ok": False, "error": str(e)})


def setup(_payload: str = "{}") -> str:
    """Presets for the form: market assumptions and scenarios."""
    return json.dumps({
        "ok": True,
        "defaults": DEFAULTS,
        "markets": {k: _market_dict(m) | {"label": m.label} for k, m in MARKETS.items()},
        "scenarios": SCENARIOS,
    })


def run(payload: str) -> str:
    """Simulate one plan. See :func:`_run` for what comes back."""
    return _respond(_run, payload)


def grid(payload: str) -> str:
    """Success grid over spending levels and stock shares. See :func:`_grid`."""
    return _respond(_grid, payload)


def _run(raw: dict) -> dict:
    plan, config, notes = build(raw)
    result = simulate(plan, config, returns=_draws(plan, config))
    n, T = config.n_paths, plan.n_years
    summary = result.summary()
    est = result.success_probability()

    # Share of paths that have not yet run short, at the start and after each year.
    fail = result.fail_year
    first_short = np.bincount(fail[fail > 0], minlength=T + 1)[1:] / n
    still_funded = np.concatenate([[1.0], 1.0 - np.cumsum(first_short)])

    low = result.lowest_spending
    seq = sequence_quintiles(result)
    demo = reorder_demo(result)

    # Year-by-year guaranteed income by source, in today's dollars.
    streams = [{"name": s.name, "inflation_adjusted": s.inflation_adjusted,
                "values": _rounded(s.real_schedule(T, config.market.inflation), 2)}
               for s in plan.all_income()]

    out = {
        "n_paths": n,
        "years": T,
        "retirement_age": plan.retirement_age,
        "spending": plan.annual_spending,
        "invested": plan.invested_portfolio,
        "summary": {
            **summary,
            "se_plain": est.se_plain,
            "p_short": float((fail > 0).mean()),
            "p10_lowest_spending": float(np.percentile(low, 10)),
        },
        "percentiles": _rounded(result.percentiles((10, 25, 50, 75, 90)), 0),
        "still_funded": _rounded(still_funded),
        "first_short": _rounded(first_short),
        "income": {"streams": streams, "total": _rounded(result.income, 2)},
        "sequence": seq,
        "reorder": {
            "annualized_return": demo["annualized_return"],
            "balances": {k: _rounded(v, 0) for k, v in demo["balances"].items()},
            "fail_year": demo["fail_year"],
        },
        "notes": notes,
        "alt": None,
    }

    # The same plan under the other set of market assumptions, to show how much
    # the assumptions matter compared with sampling error. (The bootstrap uses
    # history directly, so there is nothing to swap.)
    if config.model != "bootstrap":
        market = raw.get("market", "historical")
        other = "historical" if market == "muted" else "muted"
        alt_config = replace(config, market=MARKETS[other])
        alt = simulate(plan, alt_config, returns=_draws(plan, alt_config))
        out["alt"] = {"market": other, "label": MARKETS[other].label, "success": float(alt.success.mean())}
    return out


def grid_rates(spending: float, portfolio: float) -> list[float]:
    """Nine spending levels, as a share of the starting portfolio, centred on the current plan."""
    current = spending / portfolio if portfolio > 0 else 0.04
    centre = max(0.025, round(current * 200) / 200)      # nearest 0.5%
    return [round(centre + k * 0.005, 4) for k in range(-4, 5) if centre + k * 0.005 > 0.004]


def _grid(raw: dict) -> dict:
    plan, config, _ = build(raw)
    config = replace(config, n_paths=min(config.n_paths, GRID_PATHS))
    rates = grid_rates(plan.annual_spending, plan.initial_portfolio)
    values = success_grid(plan, config, withdrawal_rates=rates, stock_shares=GRID_STOCKS)
    return {"rates": rates, "stocks": list(GRID_STOCKS), "values": _rounded(values, 4),
            "n_paths": config.n_paths}
