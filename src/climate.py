"""Seasonal climate lookup for Agrisense. No API keys needed.
 
  1. Turn a city name into coordinates (Open-Meteo geocoding).
  2. Fetch long-term monthly climate for those coordinates (NASA POWER climatology).
  3. Average the months of a growing season into the three weather inputs the model uses.
 
Assumption: the training dataset's `rainfall` column is treated as AVERAGE MONTHLY
rainfall in mm. The dataset does not document its period, so this is an interpretation.
NASA POWER reports rainfall in mm/day, so each month is multiplied by its number of days.
 
CLI:
    python src/climate.py "Lucknow,IN" kharif
"""
import sys
 
import requests
 
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
POWER_URL = "https://power.larc.nasa.gov/api/temporal/climatology/point"
 
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_KEYS = [m.upper() for m in MONTH_NAMES]
DAYS_IN_MONTH = [31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
 
# Approximate Indian cropping seasons (month numbers, in season order).
SEASONS = {
    "Kharif (Jun-Oct)": [6, 7, 8, 9, 10],
    "Rabi (Nov-Mar)": [11, 12, 1, 2, 3],
    "Zaid (Mar-Jun)": [3, 4, 5, 6],
    "Whole year": list(range(1, 13)),
}
 
MISSING_THRESHOLD = -990  # NASA POWER marks missing values as -999
 
 
class ClimateError(Exception):
    """Raised with a user-friendly message when climate data can't be fetched."""
 
 
def _get(url, params, timeout, what):
    try:
        return requests.get(url, params=params, timeout=timeout)
    except requests.RequestException as exc:
        raise ClimateError(f"Could not reach {what}: {exc}") from exc
 
 
def geocode(place, timeout=10):
    """City name -> coordinates. Accepts 'City' or 'City,CountryCode' (e.g. 'Lucknow,IN')."""
    parts = [p.strip() for p in (place or "").split(",") if p.strip()]
    if not parts:
        raise ClimateError("Please enter a city name.")
    name = parts[0]
    hint = parts[1].lower() if len(parts) > 1 else None
 
    resp = _get(
        GEOCODE_URL,
        {"name": name, "count": 10, "language": "en", "format": "json"},
        timeout,
        "the geocoding service",
    )
    if resp.status_code != 200:
        raise ClimateError(f"Geocoding service returned an error (HTTP {resp.status_code}).")
 
    results = resp.json().get("results") or []
    if hint:
        results = [
            r for r in results
            if hint in {
                str(r.get("country_code", "")).lower(),
                str(r.get("country", "")).lower(),
                str(r.get("admin1", "")).lower(),
            }
        ]
    if not results:
        raise ClimateError(
            f"Could not find '{place}'. Try a nearby larger city, or use "
            "'City,CountryCode' such as 'Lucknow,IN'."
        )
    top = results[0]
    return {
        "name": top.get("name", name),
        "admin1": top.get("admin1", ""),
        "country": top.get("country", ""),
        "latitude": float(top["latitude"]),
        "longitude": float(top["longitude"]),
    }
 
 
def get_seasonal_climate(latitude, longitude, months, timeout=30):
    """Average temperature (C), humidity (%) and rainfall (mm per month) over `months`."""
    months = list(dict.fromkeys(months))  # de-duplicate, keep order
    if not months:
        raise ClimateError("Pick at least one month.")
    if any((not isinstance(m, int)) or not 1 <= m <= 12 for m in months):
        raise ClimateError("Months must be numbers from 1 to 12.")
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ClimateError("Invalid coordinates.")
 
    resp = _get(
        POWER_URL,
        {
            "parameters": "T2M,RH2M,PRECTOTCORR",
            "community": "AG",
            "latitude": round(latitude, 4),
            "longitude": round(longitude, 4),
            "format": "JSON",
        },
        timeout,
        "NASA POWER",
    )
    if resp.status_code != 200:
        raise ClimateError(
            f"NASA POWER returned an error (HTTP {resp.status_code}). "
            "Check the location and try again."
        )
 
    try:
        params = resp.json()["properties"]["parameter"]
        t2m, rh2m, prec = params["T2M"], params["RH2M"], params["PRECTOTCORR"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ClimateError("NASA POWER returned data in an unexpected format.") from exc
 
    monthly = []
    for m in months:
        key = MONTH_KEYS[m - 1]
        try:
            t, h, p = float(t2m[key]), float(rh2m[key]), float(prec[key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ClimateError(f"NASA POWER data is missing for {MONTH_NAMES[m - 1]}.") from exc
        if min(t, h, p) <= MISSING_THRESHOLD:
            raise ClimateError(
                "NASA POWER has no data for this location and month (for example over open ocean)."
            )
        monthly.append({
            "Month": MONTH_NAMES[m - 1],
            "Temperature (°C)": round(t, 1),
            "Humidity (%)": round(h, 1),
            "Rainfall (mm)": round(p * DAYS_IN_MONTH[m - 1], 1),
        })
 
    n = len(monthly)
    return {
        "temperature": sum(r["Temperature (°C)"] for r in monthly) / n,
        "humidity": sum(r["Humidity (%)"] for r in monthly) / n,
        "rainfall": sum(r["Rainfall (mm)"] for r in monthly) / n,
        "monthly": monthly,
    }
 
 
def climate_for_city(place, months):
    """City name + months -> season-average climate, plus the resolved place name."""
    loc = geocode(place)
    data = get_seasonal_climate(loc["latitude"], loc["longitude"], months)
    data["place"] = ", ".join(x for x in (loc["name"], loc["admin1"], loc["country"]) if x)
    data["latitude"], data["longitude"] = loc["latitude"], loc["longitude"]
    return data
 
 
# ---------------------------------------------------------------------------
# India: state / union territory support
# ---------------------------------------------------------------------------
# Capital city and approximate coordinates for every state and union territory.
# Used when the user picks a state and does not type a city: the capital is a
# representative point only, so the app tells the user to enter a city or district
# for better local accuracy. (NASA POWER's grid is about 50 km wide.)
STATES = {
    "Andhra Pradesh": ("Amaravati", 16.51, 80.52),
    "Arunachal Pradesh": ("Itanagar", 27.08, 93.61),
    "Assam": ("Dispur", 26.14, 91.79),
    "Bihar": ("Patna", 25.59, 85.14),
    "Chhattisgarh": ("Raipur", 21.25, 81.63),
    "Goa": ("Panaji", 15.50, 73.83),
    "Gujarat": ("Gandhinagar", 23.22, 72.65),
    "Haryana": ("Chandigarh", 30.73, 76.78),
    "Himachal Pradesh": ("Shimla", 31.10, 77.17),
    "Jharkhand": ("Ranchi", 23.34, 85.31),
    "Karnataka": ("Bengaluru", 12.97, 77.59),
    "Kerala": ("Thiruvananthapuram", 8.52, 76.94),
    "Madhya Pradesh": ("Bhopal", 23.26, 77.41),
    "Maharashtra": ("Mumbai", 19.08, 72.88),
    "Manipur": ("Imphal", 24.82, 93.94),
    "Meghalaya": ("Shillong", 25.57, 91.88),
    "Mizoram": ("Aizawl", 23.73, 92.72),
    "Nagaland": ("Kohima", 25.67, 94.11),
    "Odisha": ("Bhubaneswar", 20.30, 85.82),
    "Punjab": ("Chandigarh", 30.73, 76.78),
    "Rajasthan": ("Jaipur", 26.91, 75.79),
    "Sikkim": ("Gangtok", 27.33, 88.61),
    "Tamil Nadu": ("Chennai", 13.08, 80.27),
    "Telangana": ("Hyderabad", 17.39, 78.49),
    "Tripura": ("Agartala", 23.83, 91.28),
    "Uttar Pradesh": ("Lucknow", 26.85, 80.95),
    "Uttarakhand": ("Dehradun", 30.32, 78.03),
    "West Bengal": ("Kolkata", 22.57, 88.36),
    "Andaman and Nicobar Islands": ("Port Blair", 11.62, 92.73),
    "Chandigarh": ("Chandigarh", 30.73, 76.78),
    "Dadra and Nagar Haveli and Daman and Diu": ("Daman", 20.40, 72.83),
    "Delhi": ("New Delhi", 28.61, 77.21),
    "Jammu and Kashmir": ("Srinagar", 34.08, 74.80),
    "Ladakh": ("Leh", 34.15, 77.58),
    "Lakshadweep": ("Kavaratti", 10.57, 72.64),
    "Puducherry": ("Puducherry", 11.93, 79.83),
}
STATE_NAMES = list(STATES)


def _norm(text):
    return "".join(ch for ch in str(text).lower() if ch.isalnum())


# Other spellings the geocoding service may use for a state's `admin1` field.
_ALIASES = {
    "orissa": "Odisha", "uttaranchal": "Uttarakhand", "pondicherry": "Puducherry",
    "nct": "Delhi", "nctofdelhi": "Delhi", "nationalcapitalterritoryofdelhi": "Delhi",
    "andamanandnicobar": "Andaman and Nicobar Islands",
    "andamannicobarislands": "Andaman and Nicobar Islands",
    "jammuandkashmir": "Jammu and Kashmir", "jammukashmir": "Jammu and Kashmir",
    "dadraandnagarhaveli": "Dadra and Nagar Haveli and Daman and Diu",
    "damananddiu": "Dadra and Nagar Haveli and Daman and Diu",
}
_CANON = {_norm(name): name for name in STATES}


def canonical_state(name):
    """Map a state name or common alternative spelling to the name used in STATES."""
    key = _norm(name)
    return _CANON.get(key) or _ALIASES.get(key)


def geocode_in_state(city, state, timeout=10):
    """City name + Indian state -> coordinates of the match that lies inside that state."""
    city = (city or "").strip()
    if not city:
        raise ClimateError("Please enter a city or district name.")
    if state not in STATES:
        raise ClimateError(f"'{state}' is not a known Indian state or union territory.")

    resp = _get(
        GEOCODE_URL,
        {"name": city, "count": 50, "language": "en", "format": "json", "countryCode": "IN"},
        timeout,
        "the geocoding service",
    )
    if resp.status_code != 200:
        raise ClimateError(f"Geocoding service returned an error (HTTP {resp.status_code}).")

    indian = [r for r in (resp.json().get("results") or [])
              if str(r.get("country_code", "")).upper() == "IN"]
    inside = [r for r in indian if canonical_state(r.get("admin1", "")) == state]
    if not inside:
        where = sorted({r.get("admin1") for r in indian if r.get("admin1")})
        if where:
            raise ClimateError(
                f"'{city}' was found in {', '.join(where)}, but not in {state}. "
                "Check the state, or leave the city empty to use the state capital."
            )
        raise ClimateError(
            f"Could not find '{city}' in {state}. Try the nearest larger town, "
            "or leave the city empty to use the state capital."
        )
    top = inside[0]
    return {
        "name": top.get("name", city),
        "admin1": top.get("admin1", state),
        "country": top.get("country", "India"),
        "latitude": float(top["latitude"]),
        "longitude": float(top["longitude"]),
    }


def climate_for_state(state, months, city=None):
    """Season-average climate for an Indian state.

    With a city, the city is looked up inside the state. Without one, the state
    capital is used as a representative point (`basis` = "capital").
    """
    if state not in STATES:
        raise ClimateError(f"'{state}' is not a known Indian state or union territory.")
    if (city or "").strip():
        loc = geocode_in_state(city, state)
        basis = "city"
        place = ", ".join(x for x in (loc["name"], state, "India") if x)
        lat, lon = loc["latitude"], loc["longitude"]
    else:
        capital, lat, lon = STATES[state]
        basis = "capital"
        place = f"{capital}, {state}, India"
    data = get_seasonal_climate(lat, lon, months)
    data.update(place=place, latitude=lat, longitude=lon, basis=basis)
    return data


if __name__ == "__main__":
    city = sys.argv[1] if len(sys.argv) > 1 else "Lucknow,IN"
    wanted = sys.argv[2].lower() if len(sys.argv) > 2 else "kharif"
    season = next((k for k in SEASONS if k.lower().startswith(wanted)), "Kharif (Jun-Oct)")
    try:
        result = climate_for_city(city, SEASONS[season])
    except ClimateError as err:
        sys.exit(str(err))
    print(f"{result['place']}  |  {season}")
    print(f"  temperature: {result['temperature']:.1f} C")
    print(f"  humidity:    {result['humidity']:.0f} %")
    print(f"  rainfall:    {result['rainfall']:.0f} mm/month")
