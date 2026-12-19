"""Tests for the state dropdown, climate-by-state, explanation and the Streamlit page.

All network calls are mocked, so these run offline.
Run:  python -m pytest tests/test_app_features.py
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import climate  # noqa: E402
import explain  # noqa: E402

MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC", "ANN"]


def fake_response(payload, status=200):
    r = MagicMock()
    r.status_code = status
    r.json.return_value = payload
    return r


def power_payload(t=25.0, rh=70.0, pr=5.0):
    return {"properties": {"parameter": {
        "T2M": {m: t for m in MONTHS}, "RH2M": {m: rh for m in MONTHS}, "PRECTOTCORR": {m: pr for m in MONTHS},
    }}}


def geo_payload(*places):
    return {"results": [
        {"name": n, "admin1": a, "country": "India", "country_code": "IN", "latitude": la, "longitude": lo}
        for n, a, la, lo in places
    ]}


# ------------------------------------------------------------------ states table
def test_all_36_states_and_uts_have_valid_coordinates():
    assert len(climate.STATES) == 36
    for name, (capital, lat, lon) in climate.STATES.items():
        assert capital
        assert 6 <= lat <= 38 and 68 <= lon <= 98, name  # inside India's bounding box


def test_canonical_state_handles_alternative_spellings():
    assert climate.canonical_state("Orissa") == "Odisha"
    assert climate.canonical_state("NCT") == "Delhi"
    assert climate.canonical_state("uttar pradesh") == "Uttar Pradesh"
    assert climate.canonical_state("Atlantis") is None


# ------------------------------------------------------------------ climate for a state
def test_state_without_city_uses_capital_and_marks_basis():
    with patch("climate.requests.get", return_value=fake_response(power_payload())) as get:
        data = climate.climate_for_state("Punjab", [6, 7, 8, 9, 10])
    assert data["basis"] == "capital"
    assert "Punjab" in data["place"]
    assert data["temperature"] == pytest.approx(25.0)
    assert get.call_count == 1  # only NASA POWER, no geocoding needed


def test_city_must_lie_inside_the_chosen_state():
    geo = geo_payload(("Ludhiana", "Punjab", 30.9, 75.85), ("Ludhiana", "Himachal Pradesh", 31.5, 76.5))

    def fake_get(url, params=None, timeout=None):
        return fake_response(geo if "geocoding" in url else power_payload())

    with patch("climate.requests.get", side_effect=fake_get):
        data = climate.climate_for_state("Punjab", [6], city="Ludhiana")
    assert data["basis"] == "city"
    assert data["latitude"] == pytest.approx(30.9)


def test_city_in_a_different_state_gives_a_clear_error():
    geo = geo_payload(("Aurangabad", "Maharashtra", 19.9, 75.3), ("Aurangabad", "Bihar", 24.7, 84.4))
    with patch("climate.requests.get", return_value=fake_response(geo)):
        with pytest.raises(climate.ClimateError) as err:
            climate.climate_for_state("Punjab", [6], city="Aurangabad")
    assert "not in Punjab" in str(err.value)


def test_unknown_city_gives_a_clear_error():
    with patch("climate.requests.get", return_value=fake_response({"results": []})):
        with pytest.raises(climate.ClimateError):
            climate.climate_for_state("Punjab", [6], city="Nowhereville")


def test_unknown_state_is_rejected():
    with pytest.raises(climate.ClimateError):
        climate.climate_for_state("Atlantis", [6])


def test_old_city_lookup_still_works():
    geo = geo_payload(("Lucknow", "Uttar Pradesh", 26.85, 80.95))

    def fake_get(url, params=None, timeout=None):
        return fake_response(geo if "geocoding" in url else power_payload())

    with patch("climate.requests.get", side_effect=fake_get):
        data = climate.climate_for_city("Lucknow,IN", [6, 7])
    assert "Lucknow" in data["place"]


# ------------------------------------------------------------------ explanation
def test_explain_flags_values_outside_the_typical_range():
    ranges = explain.typical_ranges()
    inputs = dict(N=90, P=42, K=43, temperature=24, humidity=80, ph=6.5, rainfall=200)
    rows, inside = explain.explain(inputs, "rice", ranges)
    assert len(rows) == 7 and 0 <= inside <= 7
    inputs["rainfall"] = 20
    rows2, inside2 = explain.explain(inputs, "rice", ranges)
    rain = [r for r in rows2 if r["Input"].startswith("Rainfall")][0]
    assert rain["Status"] == "Below range"


# ------------------------------------------------------------------ the Streamlit page
@pytest.fixture
def app():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    st.cache_data.clear()
    return AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()


def click(at, label):
    return [b for b in at.button if b.label == label][0].click().run()


def test_page_loads_with_three_tabs_and_no_error(app):
    assert not app.exception
    assert len(app.tabs) == 3


def test_choosing_no_state_shows_an_error(app):
    click(app, "Get seasonal climate")
    assert any("choose a state" in e.value for e in app.error)


def test_state_fills_the_sliders_and_shows_found_place(app):
    app.selectbox(key="state").select("Punjab").run()
    with patch("climate.requests.get", return_value=fake_response(power_payload(t=28.0, rh=65.0, pr=6.0))):
        click(app, "Get seasonal climate")
    assert not app.exception
    assert app.slider(key="temperature").value == pytest.approx(28.0)
    assert app.slider(key="humidity").value == pytest.approx(65.0)
    assert any("Found:" in s.value for s in app.success)
    assert any("state capital" in i.value for i in app.info)


def test_out_of_range_climate_is_clamped_with_a_notice(app):
    app.selectbox(key="state").select("Rajasthan").run()
    with patch("climate.requests.get", return_value=fake_response(power_payload(t=60.0, rh=65.0, pr=6.0))):
        click(app, "Get seasonal climate")
    assert app.slider(key="temperature").value == pytest.approx(45.0)
    assert any("outside the range" in w.value for w in app.warning)


def test_recommendation_shows_crop_chart_and_explanation(app):
    click(app, "Get recommendation")
    assert not app.exception
    assert any("Recommended crop" in s.value for s in app.success)
    assert len(app.expander) >= 1
    assert any("inputs are inside the typical range" in m.value for m in app.markdown)
