import os
import gradio as gr
import ollama

from astro_data import (
    fetch_all_astro_data,
    format_astro_context,
    should_fetch_live_astro,
)

MODEL_NAME = os.getenv("ASTRO_MODEL", "astro-slm")
MAX_HISTORY_MESSAGES = 12
KEEP_ALIVE = "30m"

client = ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))


def extract_text(content) -> str:
  if isinstance(content, str):
    return content
  if isinstance(content, list):
    parts = []
    for item in content:
      if isinstance(item, dict) and "text" in item:
        parts.append(str(item["text"]))
      elif isinstance(item, str):
        parts.append(item)
    return " ".join(p for p in parts if p).strip()
  if isinstance(content, dict):
    return str(content.get("text", "")).strip()
  return "" if content is None else str(content).strip()


def normalize_history(history) -> list[dict]:
  normalized = []
  if not history:
    return normalized
  for turn in history:
    if isinstance(turn, dict):
      role = turn.get("role")
      text = extract_text(turn.get("content", ""))
      if role in {"user", "assistant", "system"} and text:
        normalized.append({"role": role, "content": text})
    elif isinstance(turn, (list, tuple)) and len(turn) == 2:
      u, a = extract_text(turn[0]), extract_text(turn[1])
      if u:
        normalized.append({"role": "user", "content": u})
      if a:
        normalized.append({"role": "assistant", "content": a})
  return normalized[-MAX_HISTORY_MESSAGES:]


def chat_with_astro(message, history, lat, lon, elevation_m):
  user_text = extract_text(message)
  if not user_text:
    yield "Please enter an astronomy question."
    return

  messages = normalize_history(history)

  if should_fetch_live_astro(user_text):
    yield "Fetching live Skyfield, Open-Meteo, and CelesTrak telemetry..."
    bundle = fetch_all_astro_data(float(lat), float(lon), float(elevation_m))
    context_block = format_astro_context(bundle)
    messages.append({
        "role": "system",
        "content": (
            "Use this live telemetry when answering; note any source marked unavailable:\n"
            f"{context_block}"
        ),
    })

  messages.append({"role": "user", "content": user_text})

  partial = ""
  try:
    stream = client.chat(
        model=MODEL_NAME,
        messages=messages,
        stream=True,
        keep_alive=KEEP_ALIVE,
        options={"num_ctx": 4096, "temperature": 0.4},
    )
    for chunk in stream:
      delta = chunk.get("message", {}).get("content", "")
      if delta:
        partial += delta
        yield partial
  except ollama.ResponseError as exc:
    yield f"Ollama error ({exc.status_code}): {exc.error}"
  except Exception as exc:
    yield f"Generation error: {exc}"


with gr.Blocks(title="AstroSays SLM") as demo:
  gr.Markdown("# AstroSays SLM\nLive sky, cloud cover, and satellite telemetry + Ollama streaming.")
  with gr.Row():
    lat_input = gr.Number(label="Latitude", value=18.5204)
    lon_input = gr.Number(label="Longitude", value=73.8567)
    elev_input = gr.Number(label="Elevation (m)", value=560)

  gr.ChatInterface(
      fn=chat_with_astro,
      additional_inputs=[lat_input, lon_input, elev_input],
  )

demo.queue(default_concurrency_limit=2, max_size=32)

if __name__ == "__main__":
  demo.launch(share=True)