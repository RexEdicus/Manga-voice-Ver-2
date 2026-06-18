"""
step5b_zoom.py — Generate per-panel zoom instructions for MangaVoice.

Sits between Step 4 (TTS) and Step 5 (video assembly).
Reads the OCR manifest (bubble coordinates) and timing JSON (sacred panel durations),
then produces zoom_instructions.json consumed by Step 5's FFmpeg filter builder.

PANEL TYPES
───────────
Dialogue panel  (has bubble_coords):
  LLM receives bubble coords + narration text → decides which region to zoom
  per narration line, slicing the panel duration across targets.

Action panel    (bubble_coords is empty):
  qwen2.5vl:7b vision model receives the panel image + narration text
  → returns focal point coordinates → converted to zoom target.

Fallback        (qwen2.5vl:7b unavailable / call fails):
  Centre-zoom at 1.3× for the full panel duration. Safe, never crashes.

TIMING CONTRACT
───────────────
Panel durations are taken directly from the timing JSON, which is the ground
truth produced by Step 4.  Zoom target durations within each panel MUST sum
to exactly that panel's duration.  This module never changes when a panel
starts or ends — it only controls where the camera points within that window.

OUTPUT FORMAT
─────────────
zoom_instructions.json:
{
  "chapter": "EP01",
  "panels": [
    {
      "panel_id":    "panel_0001",
      "filename":    "001.jpg",
      "panel_type":  "dialogue" | "action" | "fallback",
      "panel_w":     800,
      "panel_h":     1200,
      "duration_ms": 4800,          ← sacred, copied from timing JSON
      "targets": [
        {
          "x":          120,        ← top-left x in original image pixels
          "y":          80,         ← top-left y in original image pixels
          "w":          200,        ← region width
          "h":          150,        ← region height
          "zoom":       1.6,        ← zoom factor (1.0 = no zoom)
          "duration_ms": 2400,      ← how long to hold this target
          "movement":   "zoom_in"   ← zoom_in | zoom_out | pan | hold
        }
      ]
    }
  ]
}

Run:
    python step5b_zoom.py --manifest ".temp\\ocr\\EP01_manifest.json" ^
                          --timing  "output\\EP01_timing.json" ^
                          --panels  "input\\EP01" ^
                          --name    EP01

    # Skip vision model (faster, uses centre-zoom for action panels):
    python step5b_zoom.py ... --no-vision
"""

import os
import sys
import json
import argparse
import base64
import re
from pathlib import Path

GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def ok(msg):    print(f"  {GREEN}✓{RESET}  {msg}")
def warn(msg):  print(f"  {YELLOW}⚠{RESET}  {msg}")
def err(msg):   print(f"  {RED}✗{RESET}  {msg}")
def info(msg):  print(f"  {CYAN}→{RESET}  {msg}")

try:
    from config import (LLM_MODEL, LLM_HOST, LLM_TIMEOUT, TEMP_DIR, OUTPUT_DIR,
                        SUPPORTED_IMAGE_FORMATS, VISION_MODEL)
except ImportError:
    err("config.py not found. Run from C:\\Manga Voice\\")
    sys.exit(1)

ZOOM_TEMP_DIR = os.path.join(TEMP_DIR, "zoom")
os.makedirs(ZOOM_TEMP_DIR, exist_ok=True)

# ── Zoom constants ────────────────────────────────────────────────────────────
# Target viewport within the panel that we aim to show after zooming.
# Chosen to match a comfortable reading area on 1080p output.
TARGET_VIEWPORT_W = 860   # pixels (in original panel space)
TARGET_VIEWPORT_H = 600

MIN_ZOOM = 1.1            # never zoom less than this — always some movement
MAX_ZOOM = 2.2            # cap so we don't get blurry extreme crops
FALLBACK_ZOOM = 1.3       # used when no coord data is available

# Minimum duration for any single zoom target (ms).
# Prevents sub-100ms flickers that FFmpeg zoompan can't handle cleanly.
MIN_TARGET_MS = 400

# ── Ollama client ─────────────────────────────────────────────────────────────
def get_ollama_client():
    try:
        import ollama
        client = ollama.Client(host=LLM_HOST)
        # Ping to verify connection before we start processing
        client.list()
        ok("Ollama connected")
        return client
    except ImportError:
        err("ollama package not installed. Run: pip install ollama")
        sys.exit(1)
    except Exception as e:
        err(f"Cannot connect to Ollama at {LLM_HOST}: {e}")
        info("Make sure Ollama is running in the background.")
        sys.exit(1)

# ── File loaders ──────────────────────────────────────────────────────────────
def load_ocr_manifest(manifest_path):
    p = Path(manifest_path)
    if not p.exists():
        err(f"OCR manifest not found: {manifest_path}")
        sys.exit(1)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def load_timing(timing_path):
    p = Path(timing_path)
    if not p.exists():
        err(f"Timing JSON not found: {timing_path}")
        sys.exit(1)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def find_panel_image(panels_dir, filename):
    """Find a panel image file by filename in the panels directory."""
    p = Path(panels_dir) / filename
    if p.exists():
        return p
    # Try case-insensitive search (some OS/filesystems differ)
    for fmt in SUPPORTED_IMAGE_FORMATS:
        for candidate in Path(panels_dir).glob(f"*{fmt}"):
            if candidate.name.lower() == filename.lower():
                return candidate
    return None

# ── Sacred timing: compute panel durations from timing JSON ──────────────────
def compute_panel_durations(timing_data):
    """
    Reproduce the same panel-bounds logic as step5_video.py so our durations
    exactly match what step5 will use for video assembly.

    Returns dict: {panel_filename → duration_ms (int)}

    Uses the same algorithm as step5._compute_from_panel_ids:
      - For each panel, collect min_start and max_end across all its lines
      - Extend each panel's end to the next panel's start (absorbs silence gaps)
      - Last panel absorbs everything to total_duration
    """
    lines     = timing_data.get("lines", [])
    total_dur = timing_data.get("total_duration", 0.0)

    if not lines:
        return {}

    # Build per-panel bounds
    panel_bounds = {}   # filename → [min_start, max_end]

    for entry in lines:
        fname = entry.get("panel_filename", "")
        if not fname:
            continue
        s = entry["start"]
        e = entry["end"]
        if fname not in panel_bounds:
            panel_bounds[fname] = [s, e]
        else:
            panel_bounds[fname][0] = min(panel_bounds[fname][0], s)
            panel_bounds[fname][1] = max(panel_bounds[fname][1], e)

    if not panel_bounds:
        return {}

    # Sort panels by their start time (same order step5 sees them)
    sorted_fnames = sorted(panel_bounds.keys(), key=lambda f: panel_bounds[f][0])

    # Extend each panel's end to the next panel's start (absorbs SENTENCE_SILENCE gaps)
    for i, fname in enumerate(sorted_fnames):
        if i + 1 < len(sorted_fnames):
            next_start = panel_bounds[sorted_fnames[i + 1]][0]
            panel_bounds[fname][1] = next_start
        else:
            if total_dur > panel_bounds[fname][1]:
                panel_bounds[fname][1] = total_dur

    # Convert to integer milliseconds — zoompan needs integer frame counts
    # and we later divide durations across targets, so ms avoids float drift.
    result = {}
    for fname, (s, e) in panel_bounds.items():
        dur_s  = max(0.1, e - s)
        dur_ms = max(100, round(dur_s * 1000))
        result[fname] = dur_ms

    return result

# ── Adaptive zoom level calculation ──────────────────────────────────────────
def adaptive_zoom(region_w, region_h, panel_w, panel_h):
    """
    Calculate zoom factor so the target region fills ~TARGET_VIEWPORT size.

    Logic:
      zoom = panel_w / region_w  would make region exactly fill panel width.
      We clamp to [MIN_ZOOM, MAX_ZOOM] and cross-check height doesn't overflow.

    Returns float zoom factor.
    """
    if region_w <= 0 or region_h <= 0:
        return FALLBACK_ZOOM

    # Zoom so region width matches viewport width
    zoom_by_w = TARGET_VIEWPORT_W / max(region_w, 1)
    # Zoom so region height matches viewport height
    zoom_by_h = TARGET_VIEWPORT_H / max(region_h, 1)

    # Take the smaller — ensures the region fits in both dimensions
    zoom = min(zoom_by_w, zoom_by_h)

    # Clamp
    zoom = max(MIN_ZOOM, min(MAX_ZOOM, zoom))

    return round(zoom, 3)

# ── Clamp region coords to panel bounds ──────────────────────────────────────
def clamp_region(x, y, w, h, panel_w, panel_h):
    """Ensure a region stays within panel bounds. Returns (x, y, w, h)."""
    x = max(0, min(x, panel_w - 1))
    y = max(0, min(y, panel_h - 1))
    w = max(10, min(w, panel_w - x))
    h = max(10, min(h, panel_h - y))
    return x, y, w, h

# ── Distribute duration across N targets ─────────────────────────────────────
def distribute_duration(total_ms, n_targets, narration_durations_ms=None):
    """
    Split total_ms across n_targets proportionally (or equally if no weights).

    narration_durations_ms: list of durations (one per target) used as weights.
    Enforces MIN_TARGET_MS on each slot; any remainder goes to the last target.

    Returns list of int millisecond durations that sum to exactly total_ms.
    """
    if n_targets <= 0:
        return []
    if n_targets == 1:
        return [total_ms]

    if narration_durations_ms and len(narration_durations_ms) == n_targets:
        total_weight = sum(narration_durations_ms) or 1
        raw = [max(MIN_TARGET_MS, round(total_ms * w / total_weight))
               for w in narration_durations_ms]
    else:
        base = total_ms // n_targets
        raw  = [max(MIN_TARGET_MS, base)] * n_targets

    # Clamp so we never exceed total_ms — trim from the last target
    # Forward pass: make sure no prefix sum overshoots total_ms
    for i in range(len(raw) - 1):
        remaining = total_ms - sum(raw[:i])
        raw[i] = min(raw[i], remaining - MIN_TARGET_MS * (n_targets - i - 1))
        raw[i] = max(MIN_TARGET_MS, raw[i])

    # Last target absorbs any remainder so sum == total_ms exactly
    raw[-1] = max(MIN_TARGET_MS, total_ms - sum(raw[:-1]))

    return raw

# ── Centre-zoom fallback target ───────────────────────────────────────────────
def centre_zoom_target(panel_w, panel_h, duration_ms):
    """Single centred zoom-in target covering the full panel duration."""
    cx = panel_w // 4
    cy = panel_h // 4
    rw = panel_w // 2
    rh = panel_h // 2
    return {
        "x":          cx,
        "y":          cy,
        "w":          rw,
        "h":          rh,
        "zoom":       FALLBACK_ZOOM,
        "duration_ms": duration_ms,
        "movement":   "zoom_in"
    }

# ── Vision model: focal point for action panels ───────────────────────────────────────────
def get_action_focal_point(client, image_path, narration_text, panel_w, panel_h):
    """
    Ask the vision model where the visual focus is on an action panel.

    Retries up to 3 times on JSON parse failure before giving up.
    Returns (x, y, w, h) in original image coordinates, or None on failure.
    """
    # Read image once — reused across retries
    with open(image_path, "rb") as f:
        img_bytes = f.read()
    img_b64 = base64.b64encode(img_bytes).decode("utf-8")

    prompt = (
        f"This is an action panel from a manga/manhwa. "
        f"The narration for this panel is: \"{narration_text}\"\n\n"
        f"The image is {panel_w} pixels wide and {panel_h} pixels tall.\n\n"
        f"Find the main visual focal point that best matches the narration. "
        f"This could be a character, an impact, an effect, or any key visual element.\n\n"
        f"Reply ONLY with a JSON object — no explanation, no markdown:\n"
        '{"x": <int>, "y": <int>, "w": <int>, "h": <int>}\n\n'
        f"x,y = top-left corner of the focal region in pixels. "
        f"w,h = width and height. Must stay within {panel_w}x{panel_h}."
    )

    for attempt in range(3):
        try:
            response = client.chat(
                model=VISION_MODEL,
                messages=[{
                    "role": "user",
                    "content": prompt,
                    "images": [img_b64]
                }],
                options={
                    "temperature": 0.1,
                    "num_gpu":     99,    # force GPU inference
                    "num_ctx":     8192,  # image tokens need headroom
                }
            )

            raw = response["message"]["content"].strip()

            # Strip markdown fences
            raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()

            # Extract first JSON object — handles models that wrap response in prose
            match = re.search(r'\{[^{}]*\}', raw)
            if match:
                raw = match.group(0)

            data = json.loads(raw)
            x = int(data["x"])
            y = int(data["y"])
            w = int(data["w"])
            h = int(data["h"])

            # Validate and clamp to panel bounds
            x, y, w, h = clamp_region(x, y, w, h, panel_w, panel_h)
            return x, y, w, h

        except json.JSONDecodeError as e:
            if attempt < 2:
                warn(f"Vision non-JSON attempt {attempt+1}/3 for {image_path.name} — retrying")
                continue
            warn(f"qwen2.5vl:7b returned non-JSON for {image_path.name}: {e}")
            return None
        except Exception as e:
            warn(f"Vision call failed for {image_path.name}: {e}")
            return None

    return None


# ── LLM: zoom targets for dialogue panels ─────────────────────────────────────
def get_dialogue_zoom_targets(client, bubble_coords, panel_w, panel_h,
                               narration_lines, total_duration_ms):
    """
    Ask the LLM to map narration lines to bubble regions and assign zoom targets.

    bubble_coords: list of {x, y, w, h} dicts (from OCR manifest)
    narration_lines: list of narration strings for this panel
    total_duration_ms: sacred panel duration — targets must sum to this exactly

    Returns list of target dicts, or None on failure.
    """
    if not bubble_coords:
        return None

    try:
        bubbles_str = json.dumps(bubble_coords, indent=2)
        lines_str   = "\n".join(f"{i+1}. {l}" for i, l in enumerate(narration_lines))

        prompt = (
            f"You are a video editor for a manga narration video.\n\n"
            f"Panel size: {panel_w}x{panel_h} pixels.\n"
            f"Total panel duration: {total_duration_ms} milliseconds.\n\n"
            f"Speech bubble regions (x, y, w, h in pixels from top-left):\n"
            f"{bubbles_str}\n\n"
            f"Narration lines for this panel:\n{lines_str}\n\n"
            f"Task:\n"
            f"1. Match each narration line to the most relevant bubble region.\n"
            f"2. Assign a zoom target per narration line (or group similar lines).\n"
            f"3. Duration of all targets must sum to EXACTLY {total_duration_ms} ms.\n"
            f"4. movement must be one of: zoom_in, zoom_out, pan, hold.\n\n"
            f"Reply ONLY with a JSON array of target objects and nothing else:\n"
            f"[{{\"x\": int, \"y\": int, \"w\": int, \"h\": int, "
            f"\"zoom\": float, \"duration_ms\": int, \"movement\": string}}, ...]\n\n"
            f"Rules:\n"
            f"- x, y, w, h must be within {panel_w}x{panel_h}\n"
            f"- zoom between 1.1 and 2.2\n"
            f"- Each duration_ms must be at least 400\n"
            f"- All duration_ms values must sum to exactly {total_duration_ms}\n"
            f"- Output only the JSON array. No explanation. No markdown."
        )

        response = client.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={
                "temperature": 0.1,
                "num_gpu":     99,      # force GPU inference
                "num_ctx":     8192,    # large enough for 6-target JSON output
            }
        )

        raw = response["message"]["content"].strip()
        raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()

        # Extract first JSON array — handles models that wrap response in prose
        match = re.search(r'\[.*\]', raw, re.DOTALL)
        if match:
            raw = match.group(0)

        # JSON repair: if output was truncated mid-array, try to salvage
        # completed targets before the cut-off point.
        # Strategy: find the last complete target object (ends with "}") and
        # close the array there. Beats throwing away all targets on a cut.
        if raw and not raw.endswith("]"):
            last_close = raw.rfind("}")
            if last_close != -1:
                raw = raw[:last_close + 1] + "]"
                warn("Dialogue JSON was truncated — salvaged partial response")

        targets = json.loads(raw)

        if not isinstance(targets, list) or len(targets) == 0:
            warn("LLM returned empty target list")
            return None

        # Validate and clamp all targets
        validated = []
        for t in targets:
            x, y, w, h = clamp_region(
                int(t["x"]), int(t["y"]), int(t["w"]), int(t["h"]),
                panel_w, panel_h
            )
            movement = t.get("movement", "zoom_in")
            if movement not in ("zoom_in", "zoom_out", "pan", "hold"):
                movement = "zoom_in"
            zoom = float(t.get("zoom", FALLBACK_ZOOM))
            zoom = max(MIN_ZOOM, min(MAX_ZOOM, zoom))
            dur  = max(MIN_TARGET_MS, int(t.get("duration_ms", 400)))
            validated.append({
                "x": x, "y": y, "w": w, "h": h,
                "zoom":        zoom,
                "duration_ms": dur,
                "movement":    movement
            })

        if not validated:
            return None

        # CRITICAL: enforce exact duration sum regardless of what LLM output
        # The LLM may not sum perfectly — fix it here, never trust the LLM alone.
        _enforce_duration_sum(validated, total_duration_ms)

        return validated

    except json.JSONDecodeError as e:
        warn(f"LLM returned non-JSON for dialogue targets: {e}")
        return None
    except Exception as e:
        warn(f"LLM dialogue zoom call failed: {e}")
        return None

def _enforce_duration_sum(targets, total_ms):
    """
    Mutate targets in-place so their duration_ms values sum to exactly total_ms.
    Adjusts the last target to absorb any difference.
    Called after LLM output is validated — never trust the LLM to sum correctly.
    """
    current_sum = sum(t["duration_ms"] for t in targets)
    if current_sum == total_ms:
        return

    diff = total_ms - current_sum
    # Apply the diff to the last target
    targets[-1]["duration_ms"] = max(MIN_TARGET_MS, targets[-1]["duration_ms"] + diff)

    # Re-check: if clamping MIN_TARGET_MS caused it to still be wrong,
    # redistribute from the start
    final_sum = sum(t["duration_ms"] for t in targets)
    if final_sum != total_ms:
        remainder = total_ms - sum(t["duration_ms"] for t in targets[:-1])
        targets[-1]["duration_ms"] = max(MIN_TARGET_MS, remainder)

# ── Per-panel processor ───────────────────────────────────────────────────────
def process_panel(client, panel_data, duration_ms, narration_lines,
                  panels_dir, use_vision):
    """
    Produce the zoom targets list for one panel.

    Returns (panel_type_str, targets_list).
    panel_type is 'dialogue', 'action', or 'fallback'.
    """
    filename   = panel_data.get("filename", "")
    panel_w    = panel_data.get("panel_size", {}).get("w", 0)
    panel_h    = panel_data.get("panel_size", {}).get("h", 0)
    has_text   = panel_data.get("has_text", False)
    bubble_coords = panel_data.get("bubble_coords", [])

    # Safety: if panel_size is missing or zero, we can't do anything useful
    if panel_w <= 0 or panel_h <= 0:
        warn(f"Missing panel_size for {filename} — using fallback zoom")
        return "fallback", [centre_zoom_target(1920, 1080, duration_ms)]

    # ── Dialogue panel ────────────────────────────────────────────────────────
    if has_text and bubble_coords:
        targets = get_dialogue_zoom_targets(
            client, bubble_coords, panel_w, panel_h,
            narration_lines, duration_ms
        )
        if targets:
            return "dialogue", targets
        # LLM failed — fall through to fallback below

    # ── Action panel (or dialogue fallback) ──────────────────────────────────
    if use_vision and narration_lines:
        image_path = find_panel_image(panels_dir, filename)
        if image_path:
            narration_text = " ".join(narration_lines)
            focal = get_action_focal_point(
                client, image_path, narration_text, panel_w, panel_h
            )
            if focal:
                x, y, w, h = focal
                zoom = adaptive_zoom(w, h, panel_w, panel_h)
                targets = [{
                    "x": x, "y": y, "w": w, "h": h,
                    "zoom":        zoom,
                    "duration_ms": duration_ms,
                    "movement":    "zoom_in"
                }]
                return "action", targets

    # ── Fallback: centre zoom ─────────────────────────────────────────────────
    return "fallback", [centre_zoom_target(panel_w, panel_h, duration_ms)]

# ── Narration lookup: build panel → lines map from timing JSON ────────────────
def build_narration_map(timing_data):
    """
    Build {panel_filename → [narration_line, ...]} from timing JSON.
    Preserves order. A panel may have multiple lines or none (action panel).
    """
    result = {}
    for entry in timing_data.get("lines", []):
        fname = entry.get("panel_filename", "")
        line  = entry.get("line", "").strip()
        if not fname:
            continue
        if fname not in result:
            result[fname] = []
        if line:   # skip empty lines (action panel silence entries)
            result[fname].append(line)
    return result

# ── Main ──────────────────────────────────────────────────────────────────────
def generate_zoom_instructions(manifest_path, timing_path, panels_dir,
                                output_name=None, use_vision=True):

    print(f"\n{BOLD}MangaVoice — Step 5b: Zoom Instruction Generator{RESET}\n")

    # ── Load inputs ──────────────────────────────────────────────────────────
    ocr_manifest = load_ocr_manifest(manifest_path)
    timing_data  = load_timing(timing_path)
    chapter_name = output_name or ocr_manifest.get("chapter", "chapter")

    info(f"Chapter:        {chapter_name}")
    info(f"Total panels:   {ocr_manifest.get('total_panels', '?')}")
    info(f"Vision model:   {'qwen2.5vl:7b (local)' if use_vision else 'disabled (--no-vision)'}")
    info(f"LLM model:      {LLM_MODEL}")

    # ── Connect to Ollama ─────────────────────────────────────────────────────
    client = get_ollama_client()

    # Check vision model is available if needed
    if use_vision:
        try:
            models_resp = client.list()
            # Ollama list returns {"models": [{"name": "...", ...}]}
            available = [m["name"] for m in models_resp.get("models", [])]
            # Check if any available model starts with VISION_MODEL
            vision_available = any(
                m.startswith(VISION_MODEL) for m in available
            )
            if vision_available:
                ok(f"Vision model ready: {VISION_MODEL}")
            else:
                warn(f"{VISION_MODEL} not found in Ollama. Action panels will use fallback zoom.")
                warn(f"Pull it with: ollama pull {VISION_MODEL}")
                use_vision = False
        except Exception as e:
            warn(f"Could not check Ollama model list: {e}")
            warn("Proceeding — vision calls will fail gracefully if model is missing.")

    # ── Compute sacred panel durations from timing JSON ───────────────────────
    panel_durations = compute_panel_durations(timing_data)
    ok(f"Panel durations computed: {len(panel_durations)} panels with timing")

    # ── Build narration lookup ────────────────────────────────────────────────
    narration_map = build_narration_map(timing_data)

    # ── Process each panel ────────────────────────────────────────────────────
    panels_data   = ocr_manifest.get("panels", [])
    instructions  = []

    counts = {"dialogue": 0, "action": 0, "fallback": 0}

    print(f"\n{BOLD}Processing {len(panels_data)} panels...{RESET}\n")

    for idx, panel_data in enumerate(panels_data):
        filename = panel_data.get("filename", f"panel_{idx+1:04d}")
        panel_id = panel_data.get("panel_id", f"panel_{idx+1:04d}")
        panel_w  = panel_data.get("panel_size", {}).get("w", 0)
        panel_h  = panel_data.get("panel_size", {}).get("h", 0)

        # Get sacred duration — use fallback if panel not in timing
        duration_ms = panel_durations.get(filename)
        if duration_ms is None:
            # Panel has no timing entry (unnarrated panel not in timing JSON)
            # Use a safe default matching step5's PANEL_DISPLAY_DURATION
            try:
                from config import PANEL_DISPLAY_DURATION
                duration_ms = round(PANEL_DISPLAY_DURATION * 1000)
            except Exception:
                duration_ms = 4000
            warn(f"No timing for {filename} — using default {duration_ms}ms")

        narration_lines = narration_map.get(filename, [])

        print(f"  {CYAN}[{idx+1:03d}/{len(panels_data)}]{RESET} "
              f"{filename:<22s}  {duration_ms}ms  "
              f"{'text' if panel_data.get('has_text') else 'action':6s}  ",
              end="", flush=True)

        panel_type, targets = process_panel(
            client          = client,
            panel_data      = panel_data,
            duration_ms     = duration_ms,
            narration_lines = narration_lines,
            panels_dir      = panels_dir,
            use_vision      = use_vision
        )

        # Final safety check: targets must sum to duration_ms exactly
        if targets:
            _enforce_duration_sum(targets, duration_ms)

        counts[panel_type] += 1
        type_color = {
            "dialogue": GREEN, "action": CYAN, "fallback": YELLOW
        }.get(panel_type, RESET)
        print(f"{type_color}{panel_type}{RESET} ({len(targets)} target{'s' if len(targets)!=1 else ''})")

        instructions.append({
            "panel_id":    panel_id,
            "filename":    filename,
            "panel_type":  panel_type,
            "panel_w":     panel_w,
            "panel_h":     panel_h,
            "duration_ms": duration_ms,
            "targets":     targets
        })

    # ── Save output ───────────────────────────────────────────────────────────
    output = {
        "chapter": chapter_name,
        "panels":  instructions
    }

    out_path = Path(OUTPUT_DIR) / f"{chapter_name}_zoom_instructions.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print()
    ok(f"Dialogue panels: {counts['dialogue']}")
    ok(f"Action panels:   {counts['action']}")
    if counts['fallback']:
        warn(f"Fallback panels: {counts['fallback']} (centre-zoom used)")
    ok(f"Saved: {out_path}")
    print()
    print(f"  {BOLD}Step 5b complete. Proceed to Step 5 (video assembly).{RESET}")
    print(f"  Pass zoom instructions to step5_video.py via --zoom flag.")
    print()

    return str(out_path)

# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MangaVoice Step 5b — Zoom instruction generator"
    )
    parser.add_argument("--manifest",   "-j", required=True,
        help="Path to OCR manifest JSON from Step 2 (e.g. .temp/ocr/EP01_manifest.json)")
    parser.add_argument("--timing",     "-t", required=True,
        help="Path to timing JSON from Step 4 (e.g. output/EP01_timing.json)")
    parser.add_argument("--panels",     "-p", required=True,
        help="Path to folder containing panel images")
    parser.add_argument("--name",       "-n", default=None,
        help="Chapter/episode name (e.g. EP01)")
    parser.add_argument("--no-vision",  action="store_true",
        help="Skip qwen2.5vl:7b vision calls — use centre-zoom for action panels (faster)")
    args = parser.parse_args()

    generate_zoom_instructions(
        manifest_path = args.manifest,
        timing_path   = args.timing,
        panels_dir    = args.panels,
        output_name   = args.name,
        use_vision    = not args.no_vision
    )
