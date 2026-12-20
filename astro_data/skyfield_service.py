from __future__ import annotations

import threading
import time
from typing import Any

from skyfield.api import Star, load, wgs84
from skyfield.data import hipparcos

_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()
_TTL_SECONDS = 300.0

_LOAD_LOCK = threading.Lock()
_TS = None
_EPH = None
_DF_STARS = None

PLANET_KEYS = {
    "Mercury": "mercury",
    "Venus": "venus",
    "Mars": "mars barycenter",
    "Jupiter": "jupiter barycenter",
    "Saturn": "saturn barycenter",
    "Uranus": "uranus barycenter",
    "Neptune": "neptune barycenter",
}

BRIGHT_STARS = [
    (32349, "Sirius"),
    (30438, "Canopus"),
    (69673, "Arcturus"),
    (91262, "Vega"),
    (24436, "Rigel"),
    (37279, "Procyon"),
    (27989, "Betelgeuse"),
    (102098, "Deneb"),
    (7588, "Achernar"),
    (61084, "Acrux"),
    (97649, "Altair"),
    (113368, "Fomalhaut"),
    (21421, "Aldebaran"),
    (49669, "Regulus"),
]


def _ensure_assets():
  global _TS, _EPH, _DF_STARS
  with _LOAD_LOCK:
    if _TS is None:
      _TS = load.timescale()
    if _EPH is None:
      _EPH = load("de421.bsp")  # ~17 MB cached locally after first download
    if _DF_STARS is None:
      with load.open(hipparcos.URL) as f:
        df = hipparcos.load_dataframe(f)
      _DF_STARS = df[df["magnitude"] <= 2.0]


def get_sky_objects(
    lat: float = 18.5204,
    lon: float = 73.8567,
    elevation_m: float = 560.0,
) -> dict[str, Any]:
  cache_key = f"{lat:.3f}:{lon:.3f}:{elevation_m:.0f}"
  now = time.monotonic()

  with _CACHE_LOCK:
    cached = _CACHE.get(cache_key)
    if cached and (now - cached[0]) < _TTL_SECONDS:
      return cached[1]

  _ensure_assets()
  t = _TS.now()
  earth = _EPH["earth"]
  observer = earth + wgs84.latlon(
      latitude_degrees=lat, longitude_degrees=lon, elevation_m=elevation_m
  )

  # Moon + illumination
  moon = _EPH["moon"]
  sun = _EPH["sun"]
  moon_app = observer.at(t).observe(moon).apparent()
  moon_alt, moon_az, moon_dist = moon_app.altaz()
  moon_illum = float(moon_app.fraction_illuminated(sun) * 100.0)

  planets_out = []
  for label, key in PLANET_KEYS.items():
    body = _EPH[key]
    app = observer.at(t).observe(body).apparent()
    alt, az, _ = app.altaz()
    planets_out.append({
        "name": label,
        "alt_deg": round(alt.degrees, 1),
        "az_deg": round(az.degrees, 1),
        "above_horizon": alt.degrees > 0,
    })

  stars_out = []
  for hip_id, name in BRIGHT_STARS:
    if hip_id not in _DF_STARS.index:
      continue
    star = Star.from_dataframe(_DF_STARS.loc[hip_id])
    app = observer.at(t).observe(star).apparent()
    alt, az, _ = app.altaz()
    if alt.degrees > 0:
      stars_out.append({
          "name": name,
          "alt_deg": round(alt.degrees, 1),
          "az_deg": round(az.degrees, 1),
      })

  stars_out.sort(key=lambda s: s["alt_deg"], reverse=True)

  result = {
      "utc": t.utc_strftime("%Y-%m-%d %H:%M UTC"),
      "moon": {
          "alt_deg": round(moon_alt.degrees, 1),
          "az_deg": round(moon_az.degrees, 1),
          "distance_km": round(moon_dist.km),
          "illumination_pct": round(moon_illum, 1),
      },
      "planets": planets_out,
      "visible_bright_stars": stars_out[:8],
  }

  with _CACHE_LOCK:
    _CACHE[cache_key] = (now, result)
  return result