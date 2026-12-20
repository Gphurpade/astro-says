from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import requests

UAT_LIST_URL = (
    "https://raw.githubusercontent.com/astrothesaurus/UAT/master/UAT_list.json"
)
UAT_CSV_URL = (
    "https://raw.githubusercontent.com/astrothesaurus/UAT/master/UAT.csv"
)
CACHE_PATH = Path(".cache/uat_list.json")
HEADERS = {"User-Agent": "AstroSaysSLM/1.0"}

_LOCK = threading.Lock()
_TERMS: set[str] | None = None
_SINGLE_TOKENS: set[str] | None = None
_PHRASE_RE: re.Pattern[str] | None = None


def _extract_terms_from_json(payload) -> set[str]:
  terms: set[str] = set()

  def add_term(val: str) -> None:
    cleaned = re.sub(r"\s+", " ", val.strip().lower())
    if len(cleaned) >= 3:
      terms.add(cleaned)

  if isinstance(payload, dict):
    for key, entry in payload.items():
      if isinstance(entry, dict):
        if entry.get("deprecated") is True:
          continue
        for field in ("prefLabel", "label", "title", "name"):
          if isinstance(entry.get(field), str):
            add_term(entry[field])
        for alt_field in ("altLabel", "altLabels", "synonyms"):
          alts = entry.get(alt_field)
          if isinstance(alts, list):
            for a in alts:
              if isinstance(a, str):
                add_term(a)
          elif isinstance(alts, str):
            add_term(alts)
      elif isinstance(entry, str):
        add_term(entry)
      if isinstance(key, str) and not key.startswith("http"):
        add_term(key)
  elif isinstance(payload, list):
    for entry in payload:
      if isinstance(entry, dict) and not entry.get("deprecated"):
        for field in ("prefLabel", "label", "name"):
          if isinstance(entry.get(field), str):
            add_term(entry[field])

  return terms


def _load_uat_terms() -> tuple[set[str], set[str], re.Pattern[str] | None]:
  global _TERMS, _SINGLE_TOKENS, _PHRASE_RE
  with _LOCK:
    if _TERMS is not None and _SINGLE_TOKENS is not None:
      return _TERMS, _SINGLE_TOKENS, _PHRASE_RE

    raw_text: str | None = None
    try:
      resp = requests.get(UAT_LIST_URL, headers=HEADERS, timeout=12.0)
      resp.raise_for_status()
      raw_text = resp.text
      CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
      CACHE_PATH.write_text(raw_text, encoding="utf-8")
    except Exception:
      if CACHE_PATH.exists():
        raw_text = CACHE_PATH.read_text(encoding="utf-8")

    terms: set[str] = set()
    if raw_text:
      try:
        terms = _extract_terms_from_json(json.loads(raw_text))
      except Exception:
        terms = set()

    # Fallback to CSV if JSON schema differs in a release
    if not terms:
      try:
        resp = requests.get(UAT_CSV_URL, headers=HEADERS, timeout=12.0)
        resp.raise_for_status()
        for line in resp.text.splitlines()[1:]:
          col = line.split(",")[0].strip().strip('"').lower()
          if len(col) >= 3:
            terms.add(col)
      except Exception:
        terms = set()

    single_tokens = {t for t in terms if " " not in t and len(t) >= 4}
    phrases = sorted(
        (t for t in terms if " " in t), key=len, reverse=True
    )[:1500]  # Cap regex alternation for fast matching
    phrase_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(p) for p in phrases) + r")\b")
        if phrases
        else None
    )

    _TERMS = terms
    _SINGLE_TOKENS = single_tokens
    _PHRASE_RE = phrase_re
    return terms, single_tokens, phrase_re


def matches_uat_term(query: str) -> bool:
  terms, single_tokens, phrase_re = _load_uat_terms()
  if not terms:
    return False

  lower = re.sub(r"\s+", " ", query.lower().strip())
  if phrase_re and phrase_re.search(lower):
    return True

  words = set(re.findall(r"[a-z0-9\-]+", lower))
  return bool(words & single_tokens)