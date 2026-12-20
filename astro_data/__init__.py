from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from astro_data.satellite_service import get_satellite_passes
from astro_data.skyfield_service import get_sky_objects
from astro_data.weather_service import get_cloud_cover


def should_fetch_live_astro(prompt: str) -> bool:
  q = prompt.lower()
  triggers = (
      "planet",
      "moon",
      "star",
      "sky",
      "tonight",
      "right now",
      "cloud",
      "weather",
      "seeing",
      "iss",
      "satellite",
      "pass",
      "transit",
      "observable",
      "visible",
  )
  return any(word in q for word in triggers)


def fetch_all_astro_data(
    lat: float = 18.5204,
    lon: float = 73.8567,
    elevation_m: float = 560.0,
) -> dict[str, Any]:
  results: dict[str, Any] = {}
  tasks = {
      "skyfield": lambda: get_sky_objects(lat, lon, elevation_m),
      "weather": lambda: get_cloud_cover(lat, lon),
      "satellites": lambda: get_satellite_passes(lat, lon, elevation_m),
  }

  with ThreadPoolExecutor(max_workers=3) as pool:
    future_map = {pool.submit(fn): name for name, fn in tasks.items()}
    for future in as_completed(future_map):
      name = future_map[future]
      try:
        results[name] = {"ok": True, "data": future.result()}
      except Exception as exc:
        results[name] = {"ok": False, "error": str(exc)}

  return results


def format_astro_context(bundle: dict[str, Any]) -> str:
  sections: list[str] = []

  sky = bundle.get("skyfield", {})
  if sky.get("ok"):
    d = sky["data"]
    moon = d["moon"]
    visible_planets = [
        f"{p['name']} (alt {p['alt_deg']}°, az {p['az_deg']}°)"
        for p in d["planets"]
        if p["above_horizon"]
    ]
    stars = [f"{s['name']} ({s['alt_deg']}°)" for s in d["visible_bright_stars"]]
    sections.append(
        f"[Skyfield @ {d['utc']}]\n"
        f"- Moon: alt {moon['alt_deg']}°, az {moon['az_deg']}°, illum {moon['illumination_pct']}%\n"
        f"- Planets above horizon: {', '.join(visible_planets) or 'None'}\n"
        f"- Bright stars above horizon: {', '.join(stars) or 'None'}"
    )
  else:
    sections.append(f"[Skyfield unavailable: {sky.get('error')}]")

  weather = bundle.get("weather", {})
  if weather.get("ok"):
    d = weather["data"]
    sections.append(
        f"[Open-Meteo Cloud Cover]\n"
        f"- Current: {d['current_cloud_cover_pct']}% "
        f"(low {d['low_pct']}%, mid {d['mid_pct']}%, high {d['high_pct']}%)"
    )
  else:
    sections.append(f"[Open-Meteo unavailable: {weather.get('error')}]")

  sat = bundle.get("satellites", {})
  if sat.get("ok"):
    d = sat["data"]
    if d["passes"]:
      pass_lines = "; ".join(
          f"rise {p.get('rise_utc', '?')} -> max {p.get('max_alt_deg', '?')}° "
          f"@ {p.get('culmination_utc', '?')} -> set {p.get('set_utc', '?')}"
          for p in d["passes"]
      )
    else:
      pass_lines = "No passes above threshold in next 24h"
    sections.append(f"[CelesTrak {d['satellite']}]\n- {pass_lines}")
  else:
    sections.append(f"[CelesTrak unavailable: {sat.get('error')}]")

  return "\n\n".join(sections)