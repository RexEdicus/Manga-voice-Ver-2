"""
step4_tts.py — Convert narration script to voiceover audio using Piper TTS.

Outputs:
  - <chapter>_audio.wav  — full narration audio
  - <chapter>_timing.json — per-line timestamps for Step 5 sync

Run:
    python step4_tts.py --input "C:\Manga Voice\output\chapter_01_script.txt"
"""

import os
import sys
import argparse
import wave
import struct
import json
import subprocess
import time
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
    from config import TEMP_DIR, OUTPUT_DIR
except ImportError:
    err("config.py not found. Run from C:\\Manga Voice\\")
    sys.exit(1)

PIPER_MODELS_DIR = r"C:\Piper\Models"
AUDIO_TEMP_DIR   = os.path.join(TEMP_DIR, "audio")
os.makedirs(AUDIO_TEMP_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

LENGTH_SCALE     = 0.9
NOISE_SCALE      = 0.667
NOISE_W_SCALE    = 0.8
SENTENCE_SILENCE = 0.25    # gap between narration lines (seconds); 0.25 s sounds natural

# ── Model discovery ───────────────────────────────────────────────────────────
def discover_models():
    models_path = Path(PIPER_MODELS_DIR)
    if not models_path.exists():
        err(f"Models folder not found: {PIPER_MODELS_DIR}")
        sys.exit(1)

    valid_models = []
    for onnx in sorted(models_path.glob("*.onnx")):
        base = onnx.stem.replace(" (1)", "").replace("(1)", "")
        candidates = [
            Path(str(onnx) + ".json"),
            models_path / f"{base}.onnx.json",
        ] + list(models_path.glob(f"{base}*.json"))
        found_json = next((j for j in candidates if j.exists()), None)
        if found_json:
            valid_models.append((base, str(onnx), str(found_json)))
        else:
            warn(f"No .json for {onnx.name} — skipping")
    return valid_models

# ── Voice selector ────────────────────────────────────────────────────────────
def show_voice_selector(models):
    print(f"\n{BOLD}Available Voices:{RESET}")
    print("  " + "─" * 55)

    us_voices = [(i, m) for i, m in enumerate(models) if "en_US" in m[0]]
    gb_voices = [(i, m) for i, m in enumerate(models) if "en_GB" in m[0]]
    other     = [(i, m) for i, m in enumerate(models)
                 if "en_US" not in m[0] and "en_GB" not in m[0]]

    def print_group(label, group):
        if not group: return
        print(f"\n  {CYAN}{label}{RESET}")
        for _, (i, m) in enumerate(group):
            q = (f" {GREEN}[HIGH]{RESET}"   if "high"   in m[0] else
                 f" {YELLOW}[MED]{RESET}"   if "medium" in m[0] else
                 f" {RED}[LOW]{RESET}"      if "low"    in m[0] else "")
            print(f"    {BOLD}{i+1:2}.{RESET} {m[0]}{q}")

    print_group("US English", us_voices)
    print_group("GB English", gb_voices)
    print_group("Other", other)
    print(f"\n  {'─'*55}")

    while True:
        try:
            choice = input(f"\n  {BOLD}Select voice number: {RESET}").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(models):
                ok(f"Selected: {models[idx][0]}")
                return models[idx]
            warn(f"Enter a number between 1 and {len(models)}")
        except ValueError:
            warn("Please enter a number.")
        except KeyboardInterrupt:
            print(); sys.exit(0)

# ── Script manifest helpers ───────────────────────────────────────────────────
def _load_script_manifest(chapter_name):
    """
    Try to load the script manifest JSON produced by Step 3.
    It lives at .temp/scripts/<chapter>_manifest.json.
    Returns the parsed dict, or None if not found.
    """
    manifest_path = os.path.join(TEMP_DIR, "scripts", f"{chapter_name}_manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def _build_line_to_panel_map(manifest):
    """
    Build a lookup: narration_line_text → (panel_id, panel_filename).
    Used to tag each timing entry with the panel it came from.

    Keys on (line_text, occurrence_index) internally, but exposed as a list
    so callers can pop entries in order. This prevents duplicate narration lines
    (e.g. two action panels both generating 'He had nothing left to lose.')
    from colliding and pointing to the wrong panel in the timing JSON.
    """
    # Build an ordered list of (line_text, panel_id, filename) rather than a dict.
    # step4's generate_audio iterates lines in order and pops the first match,
    # so duplicate lines are resolved positionally, not by last-write-wins.
    entries = []
    for panel in manifest.get("panels", []):
        for line in panel.get("narration_lines", []):
            entries.append((line, panel["panel_id"], panel["filename"]))
    return entries


def _pop_panel_for_line(line_to_panel_list, line_text):
    """
    Find and remove the first entry matching line_text.
    Returns (panel_id, panel_filename) or ('', '') if not found.
    This correctly handles duplicate narration lines across panels.
    """
    for i, (text, pid, fname) in enumerate(line_to_panel_list):
        if text == line_text:
            line_to_panel_list.pop(i)
            return pid, fname
    return "", ""

# ── Script loading ────────────────────────────────────────────────────────────
def load_script(script_path):
    p = Path(script_path)
    if not p.exists():
        err(f"Script not found: {script_path}")
        sys.exit(1)

    with open(p, "r", encoding="utf-8") as f:
        raw = f.read()

    lines = []
    for line in raw.split("\n"):
        line = line.strip()
        if not line: continue
        if line.startswith("#"): continue
        if line in ("---", "==="): continue
        if all(c in '.-_=*"\'`' for c in line): continue
        lines.append(line)

    ok(f"Script loaded: {len(lines)} lines")
    return lines

# ── WAV helpers ───────────────────────────────────────────────────────────────
def make_silence(seconds, sample_rate):
    n_samples = int(sample_rate * seconds)
    return bytes(n_samples * 2)   # 16-bit mono PCM silence — 2 bytes per sample, all zeros

def get_pcm_duration(pcm_bytes, sample_rate):
    """Return duration in seconds of raw 16-bit mono PCM bytes."""
    return len(pcm_bytes) / 2 / sample_rate

# ── Audio loudness normalization ──────────────────────────────────────────────
def normalize_loudness(wav_path: str) -> None:
    """
    Apply EBU R128 loudness normalization (-14 LUFS, -1.5 dBTP) in-place.

    YouTube normalises all uploads to -14 LUFS.  Pre-normalising here means
    the audio arrives at exactly the right level and YouTube's compressor has
    nothing to change, preserving the clearest possible TTS quality.

    Uses FFmpeg's two-pass loudnorm filter:
      Pass 1 — measure actual loudness / peak
      Pass 2 — apply gain with the measured values for accurate normalisation
    Falls back silently if FFmpeg is not found.
    """
    tmp = wav_path + ".norm_tmp.wav"

    # ── Pass 1: measure ──────────────────────────────────────────────────────
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-i", wav_path,
                "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
                "-f", "null", "-"
            ],
            capture_output=True, text=True
        )
    except FileNotFoundError:
        warn("FFmpeg not found — skipping loudness normalisation")
        return

    # loudnorm stats come out on stderr — extract the last JSON object.
    # rfind is safer than a regex for this since the JSON is flat but
    # stderr may contain other braces (e.g. filter-graph descriptions).
    start = result.stderr.rfind('{')
    end   = result.stderr.rfind('}')
    if start == -1 or end == -1 or end <= start:
        warn("Loudness measurement failed — skipping normalisation")
        return
    try:
        stats = json.loads(result.stderr[start:end + 1])
        il    = stats["input_i"]
        lra   = stats["input_lra"]
        tp    = stats["input_tp"]
        thresh = stats["input_thresh"]
        offset = stats["target_offset"]
    except (KeyError, ValueError):
        warn("Could not parse loudnorm stats — skipping normalisation")
        return

    # ── Pass 2: apply ────────────────────────────────────────────────────────
    af = (
        f"loudnorm=I=-14:TP=-1.5:LRA=11:linear=true:"
        f"measured_I={il}:measured_LRA={lra}:measured_TP={tp}:"
        f"measured_thresh={thresh}:offset={offset}:print_format=summary,"
        f"aformat=channel_layouts=stereo"
    )
    result2 = subprocess.run(
        ["ffmpeg", "-y", "-i", wav_path, "-af", af, "-c:a", "pcm_s16le", tmp],
        capture_output=True, text=True
    )
    if result2.returncode == 0 and Path(tmp).exists():
        Path(tmp).replace(Path(wav_path))
        ok("Loudness normalised to -14 LUFS (YouTube standard)")
    else:
        warn("Loudness normalisation pass 2 failed — keeping original audio")
        if Path(tmp).exists():
            Path(tmp).unlink()

# ── WAV duration (needed after loudnorm rewrites the file) ───────────────────
def get_audio_duration(wav_path: str) -> float:
    """
    Return audio duration in seconds.
    Falls back to ffprobe for non-PCM WAV (e.g. stereo float32 from loudnorm).
    """
    try:
        with wave.open(str(wav_path), 'rb') as w:
            return w.getnframes() / w.getframerate()
    except wave.Error:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(wav_path)
            ],
            capture_output=True, text=True
        )
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
        raise RuntimeError(f"Cannot read audio duration from {wav_path}")

# ── Main pipeline ─────────────────────────────────────────────────────────────
def generate_audio(script_path, voice_name=None, output_name=None):
    print(f"\n{BOLD}MangaVoice — Step 4: TTS Voice Generation{RESET}\n")

    try:
        from piper.voice import PiperVoice
        from piper.config import SynthesisConfig
        ok("Piper API loaded")
    except ImportError:
        err("piper-tts not installed.")
        info("Run: python -m pip install piper-tts")
        sys.exit(1)

    # CUDA check via onnxruntime
    use_cuda = False
    try:
        import onnxruntime as ort
        if "CUDAExecutionProvider" in ort.get_available_providers():
            use_cuda = True
            ok("GPU: CUDA active via onnxruntime")
        else:
            warn("GPU not available — running on CPU")
    except:
        warn("onnxruntime check failed — CPU mode")

    models = discover_models()
    if not models:
        err("No models found in C:\\Piper\\Models\\")
        sys.exit(1)
    ok(f"Found {len(models)} voice models")

    selected = None
    if voice_name:
        match = [m for m in models if voice_name.lower() in m[0].lower()]
        if match:
            selected = match[0]
            ok(f"Using voice: {selected[0]}")
        else:
            warn(f"'{voice_name}' not found — showing selector")
    if not selected:
        selected = show_voice_selector(models)

    voice_display, onnx_path, json_path = selected

    print(f"\n{BOLD}Loading voice model into memory...{RESET}")
    try:
        voice = PiperVoice.load(onnx_path, config_path=json_path, use_cuda=use_cuda)
        ok(f"Voice ready: {voice_display}")
    except Exception as e:
        err(f"Failed to load voice: {e}")
        sys.exit(1)

    syn_config  = SynthesisConfig(
        length_scale=LENGTH_SCALE,
        noise_scale=NOISE_SCALE,
        noise_w_scale=NOISE_W_SCALE,
    )
    sample_rate = voice.config.sample_rate
    silence_pcm = make_silence(SENTENCE_SILENCE, sample_rate)
    silence_dur = SENTENCE_SILENCE

    lines        = load_script(script_path)
    chapter_name = output_name or Path(script_path).stem.replace("_script", "")

    # Load script manifest for panel provenance (produced by Step 3).
    # IMPORTANT: The manifest is used ONLY to tag each timing entry with its
    # panel filename. It does NOT drive synthesis — synthesis is always driven
    # by the flat script lines. This prevents stale/multi-chapter manifests
    # from causing wildly wrong audio lengths.
    script_manifest = _load_script_manifest(chapter_name)
    line_to_panel   = []
    if script_manifest:
        line_to_panel = _build_line_to_panel_map(script_manifest)
        ok(f"Script manifest loaded ({len(script_manifest.get('panels', []))} panels)")

        # Sanity check: if manifest panel count >> script line count something is wrong
        manifest_panels = script_manifest.get("panels", [])
        manifest_lines  = sum(len(p.get("narration_lines", [])) for p in manifest_panels)
        if manifest_lines > len(lines) * 3:
            warn(f"Manifest has {manifest_lines} lines but script has {len(lines)} — "
                 f"manifest may be stale or multi-chapter. Ignoring manifest.")
            script_manifest = None
            line_to_panel   = []
    else:
        info("No script manifest found — timing will not include panel info")

    # ── Action panel silence injection ───────────────────────────────────────
    # Build an ordered list of (type, payload) work items:
    #   ('line',    narration_line_string)  → speak it
    #   ('silence', panel_filename)         → write ACTION_PANEL_SILENCE of silence
    #
    # We interleave silence blocks for unnarrated panels by walking the manifest
    # in order and inserting silence wherever a panel has no narration_lines.
    # If no manifest, just speak lines with no silence blocks.

    ACTION_PANEL_SILENCE = SENTENCE_SILENCE * 5   # 1.25s — a natural action beat

    work_items = []
    if script_manifest and line_to_panel:
        for panel in script_manifest.get("panels", []):
            narr = panel.get("narration_lines", [])
            if narr:
                for ln in narr:
                    work_items.append(('line', ln, panel.get("filename", "")))
            else:
                work_items.append(('silence', panel.get("filename", ""), panel.get("panel_id", "")))
    else:
        for ln in lines:
            work_items.append(('line', ln, ""))

    print(f"\n{BOLD}Generating audio ({len(lines)} narration lines)...{RESET}")
    print(f"  Voice:       {CYAN}{voice_display}{RESET}")
    print(f"  Speed:       {LENGTH_SCALE}x")
    print(f"  Silence gap: {SENTENCE_SILENCE}s")
    print(f"  GPU:         {'Yes ✓' if use_cuda else 'No (CPU)'}\n")

    output_wav   = os.path.join(OUTPUT_DIR, f"{chapter_name}_audio.wav")
    output_json  = os.path.join(OUTPUT_DIR, f"{chapter_name}_timing.json")

    timing_data  = []
    failed       = 0
    current_time = 0.0
    line_counter = 0

    with wave.open(output_wav, 'wb') as wav_out:
        wav_out.setnchannels(1)
        wav_out.setsampwidth(2)
        wav_out.setframerate(sample_rate)

        for item_idx, item in enumerate(work_items):
            kind = item[0]

            if kind == 'line':
                _, line_text, panel_fname = item
                line_counter += 1
                try:
                    line_pcm = b""
                    for audio_chunk in voice.synthesize(line_text, syn_config=syn_config):
                        line_pcm += audio_chunk.audio_int16_bytes

                    if line_pcm:
                        line_dur = get_pcm_duration(line_pcm, sample_rate)
                        timing_data.append({
                            "index":          line_counter,
                            "panel_filename": panel_fname,
                            "line":           line_text,
                            "start":          round(current_time, 4),
                            "end":            round(current_time + line_dur, 4),
                            "duration":       round(line_dur, 4)
                        })
                        wav_out.writeframes(line_pcm)
                        wav_out.writeframes(silence_pcm)
                        current_time += line_dur + silence_dur
                    else:
                        failed += 1
                except Exception as e:
                    warn(f"\nLine failed ({panel_fname}): {e}")
                    failed += 1

            else:  # 'silence' — action panel
                _, panel_fname, panel_id = item
                action_pcm = make_silence(ACTION_PANEL_SILENCE, sample_rate)
                timing_data.append({
                    "index":           line_counter,
                    "panel_filename":  panel_fname,
                    "line":            "",
                    "start":           round(current_time, 4),
                    "end":             round(current_time + ACTION_PANEL_SILENCE, 4),
                    "duration":        round(ACTION_PANEL_SILENCE, 4),
                    "is_action_panel": True
                })
                wav_out.writeframes(action_pcm)
                current_time += ACTION_PANEL_SILENCE

            # Progress (keyed to narration lines, not total work items)
            progress = line_counter / max(len(lines), 1)
            bar_len  = 35
            filled   = int(bar_len * progress)
            bar      = "█" * filled + "░" * (bar_len - filled)
            print(f"\r  [{bar}] {int(100*progress)}% ({line_counter}/{len(lines)} lines)",
                  end="", flush=True)

    print()

    # Loudness normalisation — YouTube standard (-14 LUFS)
    print(f"\n{BOLD}Normalising audio loudness...{RESET}")
    normalize_loudness(output_wav)

    # Re-measure WAV duration after loudness normalization.
    # normalize_loudness() rewrites the file in-place and may shift the sample
    # count slightly (FFmpeg lookahead flush, aformat resampling rounding).
    # Using current_time here would cause a mismatch between the timing JSON
    # and the actual WAV — step5 reads the WAV directly and would see a longer
    # file, leaving a dead zone at the end of the video with no panels.
    try:
        actual_duration = get_audio_duration(output_wav)
    except Exception as _dur_err:
        warn(f"Could not re-measure WAV duration after loudnorm: {_dur_err}")
        warn("Falling back to synthesis timer — timing may be slightly off")
        actual_duration = current_time

    # Save timing JSON
    timing_output = {
        "chapter":     chapter_name,
        "voice":       voice_display,
        "sample_rate": sample_rate,
        "total_lines": len(lines),
        "total_duration": round(actual_duration, 4),
        "length_scale": LENGTH_SCALE,
        "silence_gap":  SENTENCE_SILENCE,
        "lines": timing_data
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(timing_output, f, indent=2, ensure_ascii=False)

    size_mb = Path(output_wav).stat().st_size / (1024 * 1024)
    print()
    ok(f"Lines spoken:    {len(lines) - failed}/{len(lines)}")
    if failed: warn(f"Lines failed:    {failed}")
    ok(f"Total duration:  {int(current_time//60)}m {int(current_time%60)}s")
    ok(f"File size:       {size_mb:.1f} MB")
    ok(f"Audio:           {output_wav}")
    ok(f"Timing JSON:     {output_json}")
    print()
    print(f"  {BOLD}Step 4 complete.{RESET}")
    print(f"  When ready: proceed to {BOLD}Step 5 (Video Assembly){RESET}")
    print()

    return output_wav, output_json

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MangaVoice Step 4 — TTS with timing output"
    )
    parser.add_argument("--input",  "-i", required=True)
    parser.add_argument("--voice",  "-v", default=None)
    parser.add_argument("--name",   "-n", default=None)
    args = parser.parse_args()
    generate_audio(args.input, args.voice, args.name)
