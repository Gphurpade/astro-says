from __future__ import annotations

import threading
import time
from typing import Any

import requests

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()
_TTL_SECONDS = 600.0


def get_cloud_cover(
    lat: float = 18.5204,
    lon: float = 73.8567,
    hours_ahead: int = 6,
) -> dict[str, Any]:
  cache_key = f"{lat:.3f}:{lon:.3f}:{hours_ahead}"
  now = time.monotonic()

  with _CACHE_LOCK:
    cached = _CACHE.get(cache_key)
    if cached and (now - cached[0]) < _TTL_SECONDS:
      return cached[1]

  resp = requests.get(
      OPEN_METEO_URL,
      params={
          "latitude": lat,
          "longitude": lon,
          "current": "cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high",
          "hourly": "cloud_cover",
          "forecast_days": 2,
          "timezone": "UTC",
      },
      timeout=6.0,
  )
  resp.raise_for_status()
  payload = resp.json()

  current = payload.get("current", {})
  hourly = payload.get("hourly", {})
  times = hourly.get("time", [])
  covers = hourly.get("cloud_cover", [])

  upcoming = [
      {"time_utc": ts, "cloud_cover_pct": cc}
      for ts, cc in zip(times[:hours_ahead], covers[:hours_ahead])
  ]

  result = {
      "current_cloud_cover_pct": current.get("cloud_cover"),
      "low_pct": current.get("cloud_cover_low"),
      "mid_pct": current.get("cloud_cover_mid"),
      "high_pct": current.get("cloud_cover_high"),
      "upcoming_hourly": upcoming,
  }

  with _CACHE_LOCK:
    _CACHE[cache_key] = (now, result)
  return result