from __future__ import annotations

import threading
import time
from typing import Any

import requests
from skyfield.api import EarthSatellite, load, wgs84

CELESTRAK_STATIONS_URL = (
    "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle"
)
_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()
_TTL_SECONDS = 1800.0  # 30 min TLE cache

_TS = load.timescale()


def _parse_tle_for_object(tle_text: str, target_name: str = "ISS") -> tuple[str, str, str] | None:
  lines = [ln.strip() for ln in tle_text.splitlines() if ln.strip()]
  for i in range(0, len(lines) - 2, 3):
    name, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
    if target_name.upper() in name.upper() and l1.startswith("1 ") and l2.startswith("2 "):
      return name, l1, l2
  return None


def get_satellite_passes(
    lat: float = 18.5204,
    lon: float = 73.8567,
    elevation_m: float = 560.0,
    target_name: str = "ISS (ZARYA)",
    hours_window: int = 24,
    min_alt_deg: float = 20.0,
) -> dict[str, Any]:
  cache_key = f"{target_name}:{lat:.3f}:{lon:.3f}:{hours_window}:{min_alt_deg}"
  now = time.monotonic()

  with _CACHE_LOCK:
    cached = _CACHE.get(cache_key)
    if cached and (now - cached[0]) < _TTL_SECONDS:
      return cached[1]

  resp = requests.get(CELESTRAK_STATIONS_URL, timeout=8.0)
  resp.raise_for_status()

  parsed = _parse_tle_for_object(resp.text, target_name) or _parse_tle_for_object(
      resp.text, "ISS"
  )
  if not parsed:
    raise RuntimeError("Could not find ISS TLE in CelesTrak stations response.")

  sat_name, line1, line2 = parsed
  sat = EarthSatellite(line1, line2, sat_name, _TS)
  observer = wgs84.latlon(
      latitude_degrees=lat, longitude_degrees=lon, elevation_m=elevation_m
  )

  t0 = _TS.now()
  t1 = _TS.from_datetime(t0.utc_datetime() + __import__("datetime").timedelta(hours=hours_window))

  times, events = sat.find_events(observer, t0, t1, altitude_degrees=min_alt_deg)

  passes: list[dict[str, Any]] = []
  current: dict[str, Any] = {}
  for ti, event in zip(times, events):
    stamp = ti.utc_strftime("%Y-%m-%d %H:%M UTC")
    if event == 0:
      current = {"rise_utc": stamp}
    elif event == 1:
      alt, _, _ = (sat - observer).at(ti).altaz()
      current["culmination_utc"] = stamp
      current["max_alt_deg"] = round(alt.degrees, 1)
    elif event == 2:
      current["set_utc"] = stamp
      passes.append(current)
      current = {}

  result = {
      "satellite": sat_name,
      "window_hours": hours_window,
      "passes": passes[:5],
  }

  with _CACHE_LOCK:
    _CACHE[cache_key] = (now, result)
  return result