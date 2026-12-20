import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from datasets import Dataset, load_dataset
from transformers import AutoTokenizer

MAX_HISTORY_MESSAGES = 12
TELEMETRY_PREFIX = (
    "Use this live telemetry when answering; note any source marked unavailable:\n"
)


def extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(p.strip() for p in parts if p and str(p).strip()).strip()
    if isinstance(content, dict):
        return str(content.get("text", "")).strip()
    return "" if content is None else str(content).strip()


def load_raw_dataset(input_path: str) -> Dataset:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".json"}:
        return load_dataset("json", data_files=str(path), split="train")
    if suffix == ".csv":
        return load_dataset("csv", data_files=str(path), split="train")
    if suffix == ".parquet":
        return load_dataset("parquet", data_files=str(path), split="train")
    raise ValueError(f"Unsupported input format: {suffix}")


def maybe_hydrate_telemetry(row: Dict[str, Any], hydrate_live: bool) -> Optional[str]:
    # Prefer pre-captured context so training examples stay reproducible.
    for key in ("telemetry_context", "context_block", "astro_context"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            block = val.strip()
            return block if block.startswith(TELEMETRY_PREFIX) else f"{TELEMETRY_PREFIX}{block}"

    if not hydrate_live:
        return None

    try:
        from astro_data import (
            fetch_all_astro_data,
            format_astro_context,
            should_fetch_live_astro,
        )
    except ImportError as exc:
        raise RuntimeError("Could not import astro_data for --hydrate-live.") from exc

    question = extract_text(row.get("question") or row.get("prompt") or row.get("user") or "")
    if not question or not should_fetch_live_astro(question):
        return None

    lat = float(row.get("lat", 18.5204))
    lon = float(row.get("lon", 73.8567))
    elev = float(row.get("elevation_m", 560))
    bundle = fetch_all_astro_data(lat, lon, elev)
    return f"{TELEMETRY_PREFIX}{format_astro_context(bundle)}"


def to_astro_messages(row: Dict[str, Any], hydrate_live: bool) -> Optional[List[Dict[str, str]]]:
    msgs: List[Dict[str, str]] = []

    # 1. Existing messages list (matches normalize_history)
    raw_messages = row.get("messages")
    if isinstance(raw_messages, list) and raw_messages:
        for turn in raw_messages:
            if isinstance(turn, dict):
                role = turn.get("role")
                text = extract_text(turn.get("content", ""))
                if role in {"system", "user", "assistant"} and text:
                    msgs.append({"role": role, "content": text})
            elif isinstance(turn, (list, tuple)) and len(turn) == 2:
                u, a = extract_text(turn[0]), extract_text(turn[1])
                if u:
                    msgs.append({"role": "user", "content": u})
                if a:
                    msgs.append({"role": "assistant", "content": a})

    # 2. Single-turn fallback: question/prompt + answer/response
    if not msgs:
        user_text = extract_text(
            row.get("user") or row.get("question") or row.get("prompt") or row.get("instruction")
        )
        assistant_text = extract_text(
            row.get("assistant") or row.get("answer") or row.get("response") or row.get("output")
        )
        if user_text and assistant_text:
            msgs.append({"role": "user", "content": user_text})
            msgs.append({"role": "assistant", "content": assistant_text})

    if not msgs or not any(m["role"] == "assistant" for m in msgs):
        return None

    # Inject telemetry system message right before the final user turn (matching chat_with_astro)
    telemetry_msg = maybe_hydrate_telemetry(row, hydrate_live=hydrate_live)
    if telemetry_msg:
        last_user_idx = max(i for i, m in enumerate(msgs) if m["role"] == "user")
        already_present = any(
            m["role"] == "system" and m["content"].startswith(TELEMETRY_PREFIX) for m in msgs
        )
        if not already_present:
            msgs.insert(last_user_idx, {"role": "system", "content": telemetry_msg})

    # Match normalize_history truncation, while keeping a trailing telemetry system turn if sliced
    if len(msgs) > MAX_HISTORY_MESSAGES:
        msgs = msgs[-MAX_HISTORY_MESSAGES:]

    return msgs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Format AstroSays SLM dataset with chat template and split train/val."
    )
    parser.add_argument("--input", required=True, help="Raw .jsonl/.json/.csv/.parquet path")
    parser.add_argument("--model", required=True, help="HF model ID or local tokenizer path")
    parser.add_argument("--output-dir", default="data/astro_sft", help="Output folder")
    parser.add_argument("--val-size", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Split seed")
    parser.add_argument(
        "--hydrate-live",
        action="store_true",
        help="Call astro_data.fetch_all_astro_data() when telemetry_context is absent",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tokenizer.chat_template is None:
        raise ValueError(f"Tokenizer '{args.model}' has no chat_template configured.")

    raw_ds = load_raw_dataset(args.input)

    formatted: List[Dict[str, Any]] = []
    skipped = 0
    for row in raw_ds:
        messages = to_astro_messages(row, hydrate_live=args.hydrate_live)
        if not messages:
            skipped += 1
            continue
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        formatted.append(
            {
                "messages": messages,
                "text": rendered,
                "has_telemetry": any(
                    m["role"] == "system" and m["content"].startswith(TELEMETRY_PREFIX)
                    for m in messages
                ),
            }
        )

    if not formatted:
        raise RuntimeError("No valid AstroSays rows remained after formatting.")

    ds = Dataset.from_list(formatted)
    split = ds.train_test_split(test_size=args.val_size, seed=args.seed, shuffle=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "validation.jsonl"

    split["train"].to_json(str(train_path), orient="records", lines=True, force_ascii=False)
    split["test"].to_json(str(val_path), orient="records", lines=True, force_ascii=False)

    print(f"Raw rows:        {len(raw_ds)}")
    print(f"Skipped rows:    {skipped}")
    print(f"Train rows:      {len(split['train'])} -> {train_path}")
    print(f"Validation rows: {len(split['test'])} -> {val_path}")
    print("\n--- Sample rendered prompt ---")
    sample = json.loads(train_path.read_text(encoding="utf-8").splitlines()[0])
    print(sample["text"][:1000])


if __name__ == "__main__":
    main()