"""Tests for the browser bridge (retirement_mc/web.py) and the demo bundle.

The demo runs this exact code in Pyodide, so these tests also cover what the
page shows.
"""

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from retirement_mc import RetirementPlan, SimulationConfig, simulate, social_security, web

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_demo  # noqa: E402


def run(inputs: dict) -> dict:
    out = json.loads(web.run(json.dumps(inputs)))
    assert out["ok"], out.get("error")
    return out


def test_default_run_matches_the_package_directly():
    """The page's headline number is the package's number, not a re-implementation."""
    out = run({})
    direct = simulate(RetirementPlan(), SimulationConfig(n_paths=10_000, seed=3044))
    assert out["summary"]["success"] == pytest.approx(direct.success.mean())
    assert out["summary"]["success"] == pytest.approx(0.894, abs=0.0005)   # the README's 4% rule figure


def test_income_matches_the_package_directly():
    out = run({"spending": 80_000, "social_security": {"enabled": True, "benefit_at_fra": 32_000, "claim_age": 67}})
    plan = RetirementPlan(annual_spending=80_000, income=(social_security(32_000, 67, 65),))
    direct = simulate(plan, SimulationConfig(n_paths=10_000, seed=3044))
    assert out["summary"]["success"] == pytest.approx(direct.success.mean())


@pytest.mark.parametrize("name", list(web.SCENARIOS))
def test_every_scenario_runs(name):
    out = run(web.SCENARIOS[name]["inputs"])
    assert 0.0 <= out["summary"]["success"] <= 1.0
    assert len(out["percentiles"]) == 5 and len(out["percentiles"][0]) == out["years"] + 1


def test_social_security_starts_at_claim_age_with_the_right_factor():
    out = run({"retirement_age": 65, "social_security": {"enabled": True, "benefit_at_fra": 30_000, "claim_age": 70}})
    ss = out["income"]["streams"][0]["values"]
    assert ss[:5] == [0.0] * 5                         # ages 65-69: nothing yet
    assert ss[5] == pytest.approx(30_000 * 1.24)       # 8% a year of delayed credits


def test_fixed_pension_loses_value_to_inflation():
    out = run({"pension": {"enabled": True, "amount": 20_000, "start_age": 65, "inflation_adjusted": False}})
    p = np.array(out["income"]["streams"][0]["values"])
    assert p[0] == pytest.approx(20_000)
    assert np.all(np.diff(p) < 0)


def test_annuity_premium_comes_out_of_the_portfolio():
    out = run({"annuity": {"enabled": True, "premium": 300_000, "inflation_adjusted": True}})
    assert out["invested"] == 700_000
    assert out["percentiles"][2][0] == 700_000         # every path starts from what's left
    assert out["notes"]["annuity_payment"] == pytest.approx(300_000 * out["notes"]["annuity_payout_rate"])


def test_still_funded_curve_agrees_with_the_shortfall_rate():
    out = run({"spending": 55_000})
    assert out["still_funded"][0] == 1.0
    assert np.all(np.diff(out["still_funded"]) <= 1e-12)
    assert 1 - out["still_funded"][-1] == pytest.approx(out["summary"]["p_short"], abs=1e-6)


def test_bad_inputs_return_an_error_instead_of_crashing():
    out = json.loads(web.run(json.dumps({"annuity": {"enabled": True, "premium": 2_000_000}})))
    assert out == {"ok": False, "error": "annuity premiums exceed the starting portfolio"}


def test_grid_is_centred_on_the_plan_and_monotone():
    out = json.loads(web.grid(json.dumps({"spending": 40_000})))
    assert out["ok"] and 0.04 in out["rates"]
    vals = np.array(out["values"])
    assert vals.shape == (11, 9)
    assert np.all(np.diff(vals, axis=1) <= 1e-12)      # spending more never helps (fixed rule, CRN)


def test_setup_lists_presets():
    out = json.loads(web.setup())
    assert set(out["markets"]) == {"historical", "muted"}
    assert "classic" in out["scenarios"]


def test_demo_bundle_is_up_to_date():
    """docs/retirement_mc.zip must hold the current package. Fix: python tools/build_demo.py"""
    with zipfile.ZipFile(io.BytesIO(build_demo.OUTPUT.read_bytes())) as zf:
        bundled = {name: zf.read(name) for name in zf.namelist()}
    current = {k: v.replace(b"\r\n", b"\n") for k, v in build_demo.package_files().items()}
    assert bundled == current, "the demo bundle is stale: run  python tools/build_demo.py"
