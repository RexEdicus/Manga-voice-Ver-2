"""
step5_video.py — Assemble panels + audio into a static video.

FAST MODE (default):
  Builds the entire video in a SINGLE FFmpeg call using the complex filter graph.
  No temp clips. No sequential encoding loop. 100 panels = 1 pass.
  Typical speedup: 5-10x over the old per-clip approach.

SAFE MODE (--safe flag or fallback):
  Falls back to the original per-clip encode + concat approach if the
  single-pass filter graph fails (very long chapters, low RAM, etc.)

Outputs:
  - <chapter>_final.mp4
  - <chapter>.fcpxml          (imports into Premiere Pro and DaVinci Resolve)
  - <chapter>_audio_stem.wav  (clean audio copy for NLE use)

Run:
    python step5_video.py --panels "C:\\Manga Voice\\input\\chapter_01" ^
                          --audio  "C:\\Manga Voice\\output\\chapter_01_audio.wav" ^
                          --timing "C:\\Manga Voice\\output\\chapter_01_timing.json" ^
                          --name   "chapter_01"

Skip MP4, FCPXML only (fastest — use this if you edit in DaVinci/Premiere):
    python step5_video.py --panels ... --audio ... --timing ... --name ... --fcpxml-only

With intelligent zoom (run step5b_zoom.py first):
    python step5_video.py --panels ... --audio ... --timing ... --name ... ^
                          --zoom "output\\EP01_zoom_instructions.json"

Without --zoom: falls back to original Ken Burns (subtle uniform zoom).
"""

import os
import sys
import argparse
import json
import wave
import subprocess
import shutil
from math import gcd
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
    from config import (
        SUPPORTED_IMAGE_FORMATS, OUTPUT_DIR, TEMP_DIR,
        VIDEO_FPS, VIDEO_RESOLUTION, PANEL_DISPLAY_DURATION
    )
except ImportError:
    err("config.py not found.")
    sys.exit(1)

FPS  = VIDEO_FPS
W, H = VIDEO_RESOLUTION

# Max panels for single-pass filter graph before auto-switching to safe mode.
# Each input adds ~2MB to FFmpeg's filter graph RAM. 300 is conservative.
SINGLE_PASS_PANEL_LIMIT = 300

# ── Ken Burns / Zoom constants ───────────────────────────────────────────────
# Proven technique (Bannerbear reference):
#   scale W:-2 → crop W:H → scale 8000:-1 → zoompan
# The 8000px upscale is hardcoded in the filter string (not a variable)
# because zoompan's scale=8000:-1 is part of its documented working command.
KB_ZOOM_FACTOR  = 1.30    # max zoom level (30%) — matches pro manga recap channels
ZOOM_INCREMENT  = 0.002   # per-frame zoom increment — 0.002 reaches 1.3x in ~150 frames

# ── Helpers ───────────────────────────────────────────────────────────────────
def check_ffmpeg():
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True)
        # Check for NVENC (NVIDIA GPU encoding) support
        enc_check = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True, text=True
        )
        has_nvenc = "h264_nvenc" in enc_check.stdout
        if has_nvenc:
            ok("FFmpeg found — NVENC (GPU encoding) available ✓")
        else:
            ok("FFmpeg found — CPU encoding (NVENC not available)")
        return has_nvenc
    except FileNotFoundError:
        err("FFmpeg not found. Run: winget install ffmpeg")
        sys.exit(1)

def get_audio_duration(wav_path):
    """Return audio duration in seconds. Falls back to ffprobe for non-PCM WAV."""
    try:
        with wave.open(str(wav_path), 'rb') as w:
            return w.getnframes() / w.getframerate()
    except wave.Error:
        # wave module only handles PCM (format 1). Use ffprobe for float/extensible WAV.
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
        err(f"Cannot read audio duration from {wav_path}")
        sys.exit(1)

def get_images(panels_path):
    p = Path(panels_path)
    images = []
    for fmt in SUPPORTED_IMAGE_FORMATS:
        images.extend(p.glob(f"*{fmt}"))
        images.extend(p.glob(f"*{fmt.upper()}"))

    def sort_key(x):
        digits = ''.join(filter(str.isdigit, x.stem))
        return int(digits) if digits else x.stem

    images = sorted(set(images), key=sort_key)
    if not images:
        err(f"No images in {panels_path}")
        sys.exit(1)
    ok(f"Found {len(images)} panels")
    return images

# ── Timing ────────────────────────────────────────────────────────────────────
def load_timing(timing_path):
    with open(timing_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def compute_panel_timings(images, timing_data):
    lines = timing_data.get('lines', [])
    has_panel_info = bool(lines and lines[0].get('panel_filename'))
    if has_panel_info:
        return _compute_from_panel_ids(images, timing_data)
    else:
        return _compute_even_distribution(images, timing_data)

def _compute_from_panel_ids(images, timing_data):
    lines     = timing_data['lines']
    total_dur = timing_data.get('total_duration', 0)
    fps       = FPS

    # Build per-panel bounds: min_start and max_end for each panel filename.
    panel_bounds    = {}
    panel_min_start = {}   # separate dict so we can sort panels by position

    for entry in lines:
        fname = entry.get('panel_filename', '')
        if not fname:
            continue
        if fname not in panel_bounds:
            panel_bounds[fname]    = [entry['start'], entry['end']]
            panel_min_start[fname] = entry['start']
        else:
            panel_bounds[fname][0] = min(panel_bounds[fname][0], entry['start'])
            panel_bounds[fname][1] = max(panel_bounds[fname][1], entry['end'])

    # Fix: extend each panel's end boundary to the NEXT panel's start time.
    # The SENTENCE_SILENCE gap after each panel's last spoken line belongs to
    # that panel's display window — without this, 150 panels × 0.25s = 37.5s
    # of audio time has no video, causing progressive drift at the end.
    # We do this by sorting panels by their start time and using the next
    # panel's min_start as the current panel's effective end.
    # The last panel absorbs everything up to total_dur.
    sorted_fnames = sorted(panel_bounds.keys(), key=lambda f: panel_bounds[f][0])
    for i, fname in enumerate(sorted_fnames):
        if i + 1 < len(sorted_fnames):
            next_fname = sorted_fnames[i + 1]
            next_start = panel_bounds[next_fname][0]
            # Extend end to next panel's start — absorbs trailing silence
            panel_bounds[fname][1] = next_start
        else:
            # Last panel: extend to total_dur
            if total_dur > panel_bounds[fname][1]:
                panel_bounds[fname][1] = total_dur

    # Build result list — anchor each panel to its actual WAV timestamp.
    # KEY FIX: use min_s directly as the panel start, NOT a sequential
    # accumulator. The old accumulator caused panels to appear BEFORE their
    # audio because accumulated durations diverge from the WAV clock over time
    # (SENTENCE_SILENCE gaps, action panel silences, rounding all compound).
    result = []

    # Pre-compute fallback duration for panels with no timing entry
    narrated_dur     = sum(
        max(0.1, panel_bounds[img.name][1] - panel_bounds[img.name][0])
        for img in images if img.name in panel_bounds
    )
    unnarrated_count = sum(1 for img in images if img.name not in panel_bounds)
    if unnarrated_count > 0 and total_dur > 0:
        fallback_dur = max(0.5, (total_dur - narrated_dur) / unnarrated_count)
    else:
        fallback_dur = PANEL_DISPLAY_DURATION

    cursor = 0.0  # tracks position for unnarrated panels placed between narrated ones

    for img in images:
        if img.name in panel_bounds:
            min_s, max_e = panel_bounds[img.name]
            raw_dur = max(0.1, max_e - min_s)
            raw_dur = min(raw_dur, 28.0)
            start_s = min_s
            cursor  = min_s + raw_dur
        else:
            # Unnarrated panel: place at cursor, advance cursor
            raw_dur = min(fallback_dur, 28.0)
            start_s = cursor
            cursor += raw_dur

        # Snap to whole frames for clean NLE cuts
        start_frames = round(start_s * fps)
        dur_frames   = max(1, round(raw_dur * fps))
        result.append({
            'image':    img,
            'start':    start_frames / fps,
            'end':      (start_frames + dur_frames) / fps,
            'duration': dur_frames / fps,
        })

    # Orphaned-tail absorber: extend last panel to cover any remaining audio
    # (e.g. loudnorm adding a few frames after synthesis clock ended).
    if result and total_dur > 0:
        last = result[-1]
        if total_dur > last['end'] + 0.01:
            extra_frames   = max(0, round((total_dur - last['end']) * fps))
            new_dur_frames = min(round(last['duration'] * fps) + extra_frames, 28 * fps)
            last['duration'] = new_dur_frames / fps
            last['end']      = last['start'] + last['duration']

    return result

def _compute_even_distribution(images, timing_data):
    lines     = timing_data['lines']
    n_panels  = len(images)
    n_lines   = len(lines)
    total_dur = timing_data['total_duration']

    if n_panels == 0 or n_lines == 0:
        err("No panels or no timing lines.")
        sys.exit(1)

    # Distribute time evenly across panels using audio duration.
    # Accumulate in whole frames to prevent sub-frame offset drift
    # (which NLEs flag as "missing media" between clips).
    fps            = FPS
    base_frames    = max(1, round((total_dur / n_panels) * fps))

    panel_timings  = []
    current_frames = 0
    for i, img in enumerate(images):
        # Give the last panel exactly the remaining frames to avoid any drift
        if i == n_panels - 1:
            target_total = max(1, round(total_dur * fps))
            dur_frames   = max(1, target_total - current_frames)
        else:
            dur_frames = base_frames

        # Hard cap: DaVinci Resolve cannot handle still-image assets longer
        # than ~30 s in an FCPXML. Cap at 28s worth of frames.
        dur_frames = min(dur_frames, 28 * fps)
        dur_frames = max(dur_frames, 1)

        duration = dur_frames / fps

        panel_timings.append({
            'image':    img,
            'start':    current_frames / fps,
            'end':      (current_frames + dur_frames) / fps,
            'duration': duration
        })
        current_frames += dur_frames

    return panel_timings

# ── Ken Burns per-panel filter ────────────────────────────────────────────────
def _ken_burns_filter(panel_index: int, duration: float, fps: int) -> str:
    """
    Return an FFmpeg filter chain applying Ken Burns zoom to one panel.

    Exact technique from Bannerbear (proven working with -loop 1 still images):
      Step 1: scale=W:-2         → scale to output width, maintain aspect ratio
      Step 2: crop=W:H           → crop to exact output dimensions
      Step 3: scale=8000:-1      → upscale for smooth zoompan (key step)
      Step 4: zoompan            → zoom with output s=WxH and fps= param

    Uses `zoom` (not `pzoom`) — this is the variable that works in practice.
    Duration is controlled by -t on the input so no trim needed inside filter.

    Even panels: zoom in  (1.0 → KB_ZOOM_FACTOR)
    Odd  panels: zoom out (KB_ZOOM_FACTOR → 1.0)
    """
    frames = max(2, round(duration * fps))

    if panel_index % 2 == 0:
        zoom_expr = f"'min(zoom+{ZOOM_INCREMENT:.4f},{KB_ZOOM_FACTOR:.4f})'"
    else:
        zoom_expr = f"'max(1.001,{KB_ZOOM_FACTOR:.4f}-on*{ZOOM_INCREMENT:.4f})'"

    return (
        f"scale={W}:-2,"
        f"crop={W}:{H},"
        f"scale=8000:-1,"
        f"zoompan=z={zoom_expr}"
        f":x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        f":d={frames}:s={W}x{H}:fps={fps},"
        f"setsar=1"
    )

# ── FAST: single-pass filter graph ───────────────────────────────────────────
# ── Zoom instructions loader ──────────────────────────────────────────────────
def load_zoom_instructions(zoom_path):
    """
    Load zoom_instructions.json produced by step5b_zoom.py.
    Returns dict keyed by panel filename -> panel zoom data dict.
    Returns empty dict if path is None or file does not exist.
    """
    if not zoom_path:
        return {}
    p = Path(zoom_path)
    if not p.exists():
        warn(f"Zoom instructions not found: {zoom_path} — using Ken Burns fallback")
        return {}
    with open(p, 'r', encoding='utf-8') as f:
        data = json.load(f)
    result = {}
    for panel in data.get('panels', []):
        fname = panel.get('filename', '')
        if fname and panel.get('targets'):
            result[fname] = panel
    ok(f"Zoom instructions loaded: {len(result)} panels")
    return result


# ── Intelligent zoom filter ───────────────────────────────────────────────────
def _zoom_filter(panel_index, duration, fps, zoom_data):
    """
    Build FFmpeg filter parts for one panel using zoom_instructions data.

    Strategy:
      BG path: scale to COVER W x H → blur → blurred panel fills frame
      FG path: scale W:-2 → crop W:H → scale 8000:-1 → zoompan per segment
      Overlay: FG centred on BG

    Uses `zoom` variable (not `pzoom`) — consistent with proven Bannerbear technique.
    FG segments use trim+setpts to slice the pre-scaled FG into per-target clips.
    Zoompan fps= parameter controls output rate per segment.

    Returns (filter_parts_list, out_label) or (None, None) to fall back to Ken Burns.
    Caller prepends [{i}:v] to filter_parts[0].
    """
    if not zoom_data or not zoom_data.get('targets'):
        return None, None

    targets = zoom_data['targets']
    if not targets:
        return None, None

    panel_w = zoom_data.get('panel_w', W) or W
    panel_h = zoom_data.get('panel_h', H) or H

    total_frames = max(2, round(duration * fps))

    # Convert each target duration_ms to frame count; fix rounding drift on last
    target_frames = [max(1, round(t['duration_ms'] / 1000.0 * fps)) for t in targets]
    drift = total_frames - sum(target_frames)
    target_frames[-1] = max(1, target_frames[-1] + drift)

    if any(f <= 0 for f in target_frames) or sum(target_frames) != total_frames:
        return None, None

    n_segs = len(targets)
    lp     = f"p{panel_index}"   # unique label prefix — avoids filter_complex collisions

    # fit_scale: how much the FG scale step magnifies original panel pixels.
    # FG uses scale W:-2 → crop W:H → scale 8000:-1
    # After scale W:-2: scaled_w=W, scaled_h=W*panel_h/panel_w
    # After scale 8000:-1: final_w=8000, scale_factor=8000/W
    # So fit_scale for coord conversion = (8000/W) * (W/panel_w) = 8000/panel_w
    # But we need to account for the crop step too:
    # After crop W:H from scaled_w=W, scaled_h may be > H (portrait panel),
    # so the crop cuts the top/bottom. Coords from OCR map to the cropped region.
    # To stay safe: use the simpler fit_scale = W/panel_w (pre-8000 space),
    # then multiply by 8000/W to get into 8000px space.
    fit_w_scale  = W / max(panel_w, 1)           # scale W:-2 step
    fit_big_scale = 8000.0 / W                   # scale 8000:-1 step
    fit_scale    = fit_w_scale * fit_big_scale    # combined: 8000/panel_w

    filter_parts = []

    # ── Step 1: split input into BG and FG ───────────────────────────────────
    filter_parts.append(f"split=2[{lp}_bg_in][{lp}_fg_in]")

    # ── Step 2: BG — scale to COVER W x H, then blur ─────────────────────────
    # force_original_aspect_ratio=increase + crop = cover (fills frame, crops overflow)
    # No flags= option here — that's not valid syntax with force_original_aspect_ratio
    filter_parts.append(
        f"[{lp}_bg_in]"
        f"scale={W}:{H}:force_original_aspect_ratio=increase,"
        f"crop={W}:{H},"
        f"boxblur=luma_radius=20:luma_power=2"
        f"[{lp}_bg]"
    )

    # ── Step 3: FG — Bannerbear scale chain for smooth zoompan ───────────────
    # scale W:-2 → crop W:H → scale 8000:-1
    # This is exactly the proven technique from the reference research.
    filter_parts.append(
        f"[{lp}_fg_in]"
        f"scale={W}:-2,"
        f"crop={W}:{H},"
        f"scale=8000:-1"
        f"[{lp}_fg]"
    )

    # ── Step 4: split FG into N segment copies ────────────────────────────────
    if n_segs == 1:
        fg_copies = [f"{lp}_fg"]
    else:
        fg_copy_labels = [f"{lp}_fgc{j}" for j in range(n_segs)]
        filter_parts.append(
            f"[{lp}_fg]split={n_segs}" +
            "".join(f"[{lbl}]" for lbl in fg_copy_labels)
        )
        fg_copies = fg_copy_labels

    # ── Step 5: per-segment zoompan ───────────────────────────────────────────
    # Coords are in 8000px space. fit_scale converts original panel pixels → 8000px space.
    # zoompan x/y refer to the viewport top-left in the 8000px source image.
    # zoompan output s= is W x H (1920x1080). fps= controls output framerate.
    # Use `zoom` variable (not `pzoom`) — consistent with proven working technique.
    seg_out_labels = []

    for seg_idx, (t, n_frames) in enumerate(zip(targets, target_frames)):
        rx       = float(t.get('x', 0))
        ry       = float(t.get('y', 0))
        rw       = float(t.get('w', panel_w))
        rh       = float(t.get('h', panel_h))
        zoom_val = max(1.001, float(t.get('zoom', 1.3)))
        movement = t.get('movement', 'zoom_in')

        # Region centre in 8000px FG coordinate space
        cx = (rx + rw / 2.0) * fit_scale
        cy = (ry + rh / 2.0) * fit_scale

        # Viewport top-left at this zoom (viewport = 8000/zoom wide)
        vp_w  = 8000.0 / zoom_val
        vp_h  = (8000.0 * H / W) / zoom_val   # maintain output aspect ratio
        tx    = cx - vp_w / 2.0
        ty    = cy - vp_h / 2.0

        # Clamp to image bounds
        src_h = 8000.0 * panel_h / panel_w    # actual height of 8000px-scaled image
        max_x = max(0.0, 8000.0 - vp_w)
        max_y = max(0.0, src_h   - vp_h)
        tx_c  = max(0.0, min(tx, max_x))
        ty_c  = max(0.0, min(ty, max_y))

        # Zoom expressions using `zoom` variable (proven working)
        if movement == 'zoom_in':
            zoom_expr = f"'min(zoom+{ZOOM_INCREMENT:.4f},{zoom_val:.4f})'"
        elif movement == 'zoom_out':
            zoom_expr = f"'max(1.001,{zoom_val:.4f}-on*{ZOOM_INCREMENT:.4f})'"
        else:
            zoom_expr = f"'{zoom_val:.4f}'"

        if movement == 'pan':
            pan_end_x = min(tx_c + vp_w * 0.08, max_x)
            last      = max(1, n_frames - 1)
            x_expr    = f"'{tx_c:.2f}+({pan_end_x:.2f}-{tx_c:.2f})*on/{last}'"
        else:
            x_expr = f"'{tx_c:.2f}'"

        y_expr  = f"'{ty_c:.2f}'"
        seg_out = f"{lp}_seg{seg_idx}"
        seg_out_labels.append(f"[{seg_out}]")

        # trim+setpts carves exactly n_frames from the 8000px FG stream per segment.
        # zoompan fps= controls output rate. setsar=1 fixes any SAR mismatch.
        filter_parts.append(
            f"[{fg_copies[seg_idx]}]"
            f"trim=0:{n_frames / fps:.6f},setpts=PTS-STARTPTS,"
            f"zoompan=z={zoom_expr}:x={x_expr}:y={y_expr}"
            f":d={n_frames}:s={W}x{H}:fps={fps},"
            f"setsar=1"
            f"[{seg_out}]"
        )

    # ── Step 6: concat FG segments ────────────────────────────────────────────
    fg_zoomed = f"{lp}_fgz"
    filter_parts.append(
        f"{''.join(seg_out_labels)}concat=n={n_segs}:v=1:a=0[{fg_zoomed}]"
    )

    # ── Step 7: overlay FG on BG ─────────────────────────────────────────────
    out_label = f"vz{panel_index}"    # vz prefix avoids collision with Ken Burns v{i} labels
    filter_parts.append(
        f"[{lp}_bg][{fg_zoomed}]overlay=(W-w)/2:(H-h)/2[{out_label}]"
    )

    return filter_parts, out_label


def build_video_fast(panel_timings, audio_path, output_path, chapter_name,
                     use_nvenc=False, zoom_map=None):
    """
    Build the final MP4 in a SINGLE FFmpeg invocation.

    Strategy:
    - Feed every panel image as a separate -loop 1 input
    - Use a filter_complex chain to trim each to its exact duration,
      scale/pad to 1920x1080, then concat all video streams
    - Mux with audio in the same call
    - No temp files, no intermediate clips

    With NVENC: GPU encodes each trimmed stream — very fast on RTX cards.
    Without:    libx264 with ultrafast preset — still much faster than
                the old per-clip loop because FFmpeg pipelines internally.
    """
    n = len(panel_timings)
    print(f"\n{BOLD}Fast video assembly ({n} panels, single FFmpeg pass)...{RESET}")

    # Build the command
    cmd = ["ffmpeg", "-y"]

    # Add all panel inputs
    for pt in panel_timings:
        cmd += ["-loop", "1", "-t", str(pt['duration']), "-i", str(pt['image'])]

    # Add audio input (index = n)
    cmd += ["-i", str(audio_path)]

    # Build filter_complex:
    # Each image input [i] → scale/pad → trimmed video stream [vi]
    # Then concat all [v0][v1]...[vN-1] → [vout]
    filter_parts = []
    stream_labels = []

    for i, pt in enumerate(panel_timings):
        img_name = pt['image'].name
        zoom_data = (zoom_map or {}).get(img_name)
        zoom_parts, zoom_out = _zoom_filter(i, pt['duration'], FPS, zoom_data)

        if zoom_parts is not None:
            # Intelligent zoom: prepend input label to first filter part
            zoom_parts[0] = f"[{i}:v]" + zoom_parts[0]
            filter_parts.extend(zoom_parts)
            stream_labels.append(f"[{zoom_out}]")
        else:
            # Ken Burns fallback
            label = f"v{i}"
            kb_filter = _ken_burns_filter(i, pt['duration'], FPS)
            filter_parts.append(f"[{i}:v]{kb_filter}[{label}]")
            stream_labels.append(f"[{label}]")

    concat_inputs = "".join(stream_labels)
    filter_parts.append(
        f"{concat_inputs}concat=n={n}:v=1:a=0[vout]"
    )

    filter_complex = ";".join(filter_parts)

    # Windows CreateProcess has a ~32 767-char command line limit.
    # With 200+ panels the inline filter_complex string blows past it.
    # Write it to a temp file and use -filter_complex_script instead —
    # FFmpeg reads the file directly so the argument stays tiny.
    filter_script = Path(TEMP_DIR) / "filter_complex.txt"
    filter_script.parent.mkdir(parents=True, exist_ok=True)
    filter_script.write_text(filter_complex, encoding="utf-8")

    cmd += ["-threads", "0"]   # use all CPU cores for filter processing
    cmd += ["-filter_complex_script", str(filter_script)]
    cmd += ["-map", "[vout]"]
    cmd += ["-map", f"{n}:a"]

    # Encoder settings
    if use_nvenc:
        cmd += [
            "-c:v", "h264_nvenc",
            "-preset", "p4",          # balanced speed/quality for NVENC
            "-cq", "20",              # constant quality mode
            "-b:v", "0",
        ]
    else:
        cmd += [
            "-c:v", "libx264",
            "-preset", "medium",   # proper YouTube upload quality
            "-crf", "18",
        ]

    cmd += [
        "-c:a", "aac",
        "-ac", "2",            # force stereo — prevents left-only mono in DaVinci
        "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        "-r", str(FPS),
        "-movflags", "+faststart",
        str(output_path)
    ]

    info(f"Encoder: {'h264_nvenc (GPU)' if use_nvenc else 'libx264 ultrafast (CPU)'}")
    info("Running FFmpeg... (progress shown below)")
    print()

    # Run with live stderr so user sees FFmpeg progress
    process = subprocess.Popen(
        cmd, stderr=subprocess.PIPE, text=True, bufsize=1
    )

    # Stream FFmpeg's progress lines (frame=, fps=, time=)
    for line in process.stderr:
        line = line.rstrip()
        if any(k in line for k in ("frame=", "fps=", "time=", "speed=")):
            print(f"\r  {CYAN}{line}{RESET}", end="", flush=True)
        elif "error" in line.lower() or "invalid" in line.lower():
            print(f"\n  {RED}{line}{RESET}")

    process.wait()
    print()

    if process.returncode != 0:
        err("Fast assembly failed.")
        return False

    ok(f"Video ready: {output_path.name}")
    return True

# ── SAFE: original per-clip loop (fallback) ───────────────────────────────────
def build_video_safe(panel_timings, audio_path, output_path, chapter_name,
                     use_nvenc=False, zoom_map=None):
    """
    Original approach: encode each panel as a temp clip, concatenate, mux audio.
    Slower but handles arbitrarily large chapter sizes without RAM issues.
    Now uses ultrafast/NVENC and parallel-friendly settings.
    """
    print(f"\n{BOLD}Safe video assembly ({len(panel_timings)} panels, per-clip)...{RESET}")
    warn("Using safe (per-clip) mode — this is slower. Use fast mode for < 300 panels.")

    temp_clips = []
    temp_dir   = Path(TEMP_DIR) / "clips"
    temp_dir.mkdir(parents=True, exist_ok=True)

    for i, pt in enumerate(panel_timings):
        img      = pt['image']
        duration = pt['duration']
        clip_path = str(temp_dir / f"clip_{i:04d}.mp4")

        img_name  = pt['image'].name
        zoom_data = (zoom_map or {}).get(img_name)
        zoom_parts, _ = _zoom_filter(i, duration, FPS, zoom_data)

        if zoom_parts is not None:
            # Intelligent zoom: BG/FG overlay requires filter_complex, not -vf.
            # Write to a temp script file to avoid command line length limits.
            # _zoom_filter outputs [vz{i}] — use that as the map target.
            zoom_parts[0] = "[0:v]" + zoom_parts[0]
            vf_str = ";".join(zoom_parts)
            use_filter_complex = True
            out_stream = f"[vz{i}]"
        else:
            vf_str = _ken_burns_filter(i, duration, FPS)
            use_filter_complex = False
            out_stream = ""

        if use_nvenc:
            enc_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-b:v", "0"]
        else:
            enc_args = ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]

        if use_filter_complex:
            # Zoom mode: BG/FG overlay requires filter_complex, not -vf
            # Write to a temp script file to avoid command line length limits
            fc_script = Path(TEMP_DIR) / f"fc_{i:04d}.txt"
            fc_script.write_text(vf_str, encoding="utf-8")
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-loop", "1", "-t", str(duration), "-i", str(img),
                "-filter_complex_script", str(fc_script),
                "-map", out_stream,
                "-t", str(duration),
                *enc_args,
                "-r", str(FPS),
                "-pix_fmt", "yuv420p",
                clip_path
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-loop", "1", "-t", str(duration), "-i", str(img),
                "-vf", vf_str,
                "-t", str(duration),
                *enc_args,
                "-r", str(FPS),
                "-pix_fmt", "yuv420p",
                clip_path
            ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            temp_clips.append(clip_path)
        else:
            warn(f"Panel {i+1} encode failed — skipping")

        bar_len = 35
        filled  = int(bar_len * (i + 1) / len(panel_timings))
        bar     = "█" * filled + "░" * (bar_len - filled)
        print(f"\r  [{bar}] {i+1}/{len(panel_timings)} panels", end="", flush=True)

    print()
    if not temp_clips:
        err("No clips generated.")
        sys.exit(1)

    # Concat
    info(f"Concatenating {len(temp_clips)} clips...")
    concat_file  = Path(TEMP_DIR) / f"{chapter_name}_concat.txt"
    concat_video = str(Path(TEMP_DIR) / f"{chapter_name}_video_only.mp4")

    with open(concat_file, 'w') as f:
        for clip in temp_clips:
            f.write(f"file '{clip.replace(chr(92), '/')}'\n")

    result = subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_file),
        "-c", "copy",
        concat_video
    ], capture_output=True, text=True)

    if result.returncode != 0:
        err("Concat failed:"); print(result.stderr[-500:]); sys.exit(1)
    ok("Clips concatenated")

    # Mux audio
    info("Muxing audio...")
    result = subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", concat_video,
        "-i", str(audio_path),
        "-c:v", "copy", "-c:a", "aac", "-ac", "2", "-b:a", "192k",
        "-movflags", "+faststart",
        str(output_path)
    ], capture_output=True, text=True)

    if result.returncode != 0:
        err("Audio mux failed:"); print(result.stderr[-500:]); sys.exit(1)
    ok(f"Video ready: {output_path.name}")

    # Cleanup
    for clip in temp_clips:
        try: Path(clip).unlink()
        except OSError: pass
    for p in [concat_file, Path(concat_video)]:
        try: p.unlink()
        except OSError: pass
    # Clean up per-clip zoom filter scripts written in safe+zoom mode
    for i in range(len(panel_timings)):
        fc_script = Path(TEMP_DIR) / f"fc_{i:04d}.txt"
        try: fc_script.unlink()
        except OSError: pass

    return True

# ── FCPXML export ─────────────────────────────────────────────────────────────
def export_fcpxml(panel_timings, audio_path, output_path, chapter_name):
    """
    Generates a DaVinci Resolve + Premiere Pro compatible FCPXML 1.9 timeline.

    Key fixes vs original:
    1. PATH ENCODING: Uses pathlib.Path.as_uri() which handles Windows drive
       letters, spaces, and special characters correctly every time.
       e.g. C:\\Manga Voice\\input\\ch01\\001.jpg
            → file:///C:/Manga%20Voice/input/ch01/001.jpg  ✓

    2. IMAGE ASSETS: Each still image gets its own <media> wrapper with an
       explicit <clip> inside. This is what DaVinci requires to treat images
       as editable, recolourable clips rather than locked foreign assets.
       Without this DaVinci shows them as red "Media Offline" or uneditable.

    3. AUDIO ASSET: WAV declared with correct hasAudio flags and no hasVideo,
       preventing DaVinci from trying to decode it as a video track.

    4. SEQUENCE FRAME RATE: frameDuration set from VIDEO_FPS so DaVinci opens
       the timeline at the correct frame rate without prompting to conform.
    """
    from urllib.parse import quote

    try:
        with wave.open(str(audio_path), 'rb') as wf:
            audio_sample_rate  = wf.getframerate()
            audio_total_frames = wf.getnframes()
        audio_duration_s = audio_total_frames / audio_sample_rate
    except wave.Error:
        # Fallback for non-PCM WAV (e.g. 32-bit float from some encoders)
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=sample_rate,nb_frames",
                "-of", "default=noprint_wrappers=1",
                str(audio_path)
            ],
            capture_output=True, text=True
        )
        dur_result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(audio_path)
            ],
            capture_output=True, text=True
        )
        if dur_result.returncode == 0 and dur_result.stdout.strip():
            audio_duration_s = float(dur_result.stdout.strip())
        else:
            err(f"Cannot read audio info from {audio_path}"); sys.exit(1)
        # Parse sample rate from stream info
        audio_sample_rate = 44100
        for line in result.stdout.splitlines():
            if line.startswith("sample_rate="):
                try:
                    audio_sample_rate = int(line.split("=", 1)[1])
                except ValueError:
                    pass
                break

    fps = FPS

    def to_url(path):
        """
        DaVinci Resolve on Windows does NOT decode percent-encoded spaces
        in file:// URLs. So Path.as_uri() which produces Manga%20Voice
        causes Media Offline. Use raw unencoded paths instead.
        Raw spaces in file:// URLs are accepted by both DaVinci and Premiere.
        Only encode chars that break XML parsing: # ? & = < > "
        """
        p = str(Path(path).resolve()).replace('\\', '/')
        url = f"file:///{p}" if len(p) >= 2 and p[1] == ':' else f"file://{p}"
        url = url.replace('&', '%26').replace('#', '%23').replace('?', '%3F')
        url = url.replace('<', '%3C').replace('>', '%3E').replace('"', '%22')
        return url

    def to_fcptime(seconds):
        frames = round(seconds * fps)
        if frames == 0:
            return "0s"
        g = gcd(frames, fps)
        return f"{frames // g}/{fps // g}s"

    def xml_escape(s):
        return (s.replace('&', '&amp;')
                 .replace('<', '&lt;')
                 .replace('>', '&gt;')
                 .replace('"', '&quot;'))

    def img_media_type(img_path):
        """Return the MIME type string for common image formats."""
        ext = Path(img_path).suffix.lower()
        return {
            '.jpg':  'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png':  'image/png',
            '.webp': 'image/webp',
            '.bmp':  'image/bmp',
        }.get(ext, 'image/jpeg')

    total_video_dur = sum(pt['duration'] for pt in panel_timings)
    # Sequence duration = video length only. The audio asset may be slightly
    # longer than the video track due to TTS padding — letting the sequence
    # run to audio length leaves a dead zone with no video that some NLEs
    # export as silence. Cap everything to the video timeline.
    sequence_dur    = to_fcptime(total_video_dur)
    format_id       = "r1"

    # ── Resources section ─────────────────────────────────────────────────────
    res_lines = []

    # Video format (sequence settings)
    res_lines.append(
        f'  <format id="{format_id}" name="FFVideoFormat1080p{fps}" '
        f'frameDuration="1/{fps}s" width="{W}" height="{H}" '
        f'colorSpace="1-1-1 (Rec. 709)"/>'
    )

    # Audio asset — WAV stem
    audio_asset_id  = "r_audio"
    audio_dur_tc    = to_fcptime(audio_duration_s)
    res_lines.append(
        f'  <asset id="{audio_asset_id}" '
        f'name="{xml_escape(audio_path.stem)}" '
        f'start="0s" duration="{audio_dur_tc}" '
        f'hasAudio="1" hasVideo="0" '
        f'audioSources="1" audioChannels="2" '
        f'audioRate="{audio_sample_rate}">\n'
        f'    <media-rep kind="original-media" '
        f'mediaType="audio/x-wav" '
        f'src="{to_url(audio_path)}"/>\n'
        f'  </asset>'
    )

    # Image assets — each image wrapped in <asset> + <media-rep>
    # DaVinci needs the image declared as a still (no frameDuration on asset).
    # duration="0s" = infinite still source — DaVinci and Premiere both accept
    # this. Setting it to the panel display duration caused DaVinci to treat the
    # source as a short clip and cut panels off early or show Media Offline.
    for i, pt in enumerate(panel_timings):
        img      = pt['image']
        mtype    = img_media_type(img)
        res_lines.append(
            f'  <asset id="r_img_{i}" '
            f'name="{xml_escape(img.stem)}" '
            f'start="0s" duration="0s" '
            f'hasVideo="1" hasAudio="0" '
            f'format="{format_id}">\n'
            f'    <media-rep kind="original-media" '
            f'mediaType="{mtype}" '
            f'src="{to_url(img)}"/>\n'
            f'  </asset>'
        )

    # ── Spine (timeline clips) ────────────────────────────────────────────────
    spine_lines = []

    for i, pt in enumerate(panel_timings):
        img      = pt['image']
        off_tc   = to_fcptime(pt['start'])
        dur_tc   = to_fcptime(pt['duration'])
        spine_lines.append(
            f'        <video ref="r_img_{i}" '
            f'offset="{off_tc}" '
            f'name="{xml_escape(img.name)}" '
            f'duration="{dur_tc}" '
            f'start="0s"/>'
        )

    # Audio on lane -1 (below video.
    # Cap to total_video_dur: if the WAV is longer than the video track,
    # the excess would create a silent dead zone in the NLE timeline.
    audio_spine_dur_tc = to_fcptime(min(audio_duration_s, total_video_dur))
    spine_lines.append(
        f'        <audio ref="{audio_asset_id}" '
        f'offset="0s" '
        f'name="{xml_escape(audio_path.name)}" '
        f'duration="{audio_spine_dur_tc}" '
        f'start="0s" lane="-1" role="dialogue"/>'
    )

    # ── Assemble XML ──────────────────────────────────────────────────────────
    chapter_esc = xml_escape(chapter_name)
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE fcpxml>\n'
        '<fcpxml version="1.9">\n'
        '  <resources>\n'
        + '\n'.join(res_lines) + '\n'
        + '  </resources>\n'
          '  <library>\n'
        f'    <event name="{chapter_esc}">\n'
        f'      <project name="{chapter_esc}">\n'
        f'        <sequence duration="{sequence_dur}" '
        f'format="{format_id}" '
        f'tcStart="0s" tcFormat="NDF" '
        f'audioLayout="stereo" '
        f'audioRate="{audio_sample_rate}">\n'
          '          <spine>\n'
        + '\n'.join(spine_lines) + '\n'
        + '          </spine>\n'
          '        </sequence>\n'
          '      </project>\n'
          '    </event>\n'
          '  </library>\n'
          '</fcpxml>\n'
    )

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(xml)
    ok(f"FCPXML:  {output_path.name}")

    # Print the first image URL so user can verify paths look right
    if panel_timings:
        first_url = to_url(panel_timings[0]['image'])
        info(f"Sample path: {first_url}")

# ── Main ──────────────────────────────────────────────────────────────────────
def assemble_video(panels_path, audio_path, timing_path=None, output_name=None,
                   force_safe=False, fcpxml_only=False, zoom_path=None):

    print(f"\n{BOLD}MangaVoice — Step 5: Video Assembly{RESET}\n")

    has_nvenc = check_ffmpeg()

    # Load zoom instructions (optional — falls back to Ken Burns if not provided)
    zoom_map = load_zoom_instructions(zoom_path)

    audio_path = Path(audio_path)
    if not audio_path.exists():
        err(f"Audio not found: {audio_path}"); sys.exit(1)
    ok(f"Audio: {audio_path.name}")

    images       = get_images(panels_path)
    chapter_name = output_name or Path(panels_path).name
    audio_dur    = get_audio_duration(audio_path)
    ok(f"Audio duration: {int(audio_dur//60)}m {int(audio_dur%60)}s")

    # Load timing
    if timing_path and Path(timing_path).exists():
        timing_data   = load_timing(timing_path)
        # Ground truth: use whichever is larger — JSON value or actual WAV.
        timing_data['total_duration'] = max(
            timing_data.get('total_duration', 0),
            audio_dur
        )
        panel_timings = compute_panel_timings(images, timing_data)
        lines         = timing_data.get('lines', [])
        has_panel     = bool(lines and lines[0].get('panel_filename'))
        if has_panel:
            ok(f"Timing: per-panel sync ({len(lines)} narration lines)")
        else:
            ok(f"Timing: synced to {len(lines)} lines (even distribution)")
    else:
        warn("No timing file — using equal distribution")
        panel_dur     = audio_dur / len(images)
        panel_timings = [
            {
                'image':    img,
                'start':    i * panel_dur,
                'end':      (i + 1) * panel_dur,
                'duration': panel_dur
            }
            for i, img in enumerate(images)
        ]

    out_mp4    = Path(OUTPUT_DIR) / f"{chapter_name}_final.mp4"
    out_fcpxml = Path(OUTPUT_DIR) / f"{chapter_name}.fcpxml"

    # FCPXML — always fast, always export first
    print(f"\n{BOLD}Exporting FCPXML timeline...{RESET}")
    export_fcpxml(panel_timings, audio_path, out_fcpxml, chapter_name)

    # Audio stem
    audio_stem = Path(OUTPUT_DIR) / f"{chapter_name}_audio_stem.wav"
    shutil.copy2(audio_path, audio_stem)
    ok(f"Audio stem:  {audio_stem.name}")

    if fcpxml_only:
        print()
        print(f"  {'─'*55}")
        print(f"  {BOLD}FCPXML-only mode — skipping MP4 render{RESET}")
        print()
        print(f"  🗂   {out_fcpxml.name}  ← Premiere Pro / DaVinci Resolve")
        print(f"  🔊  {audio_stem.name}")
        print(f"  {'─'*55}")
        print()
        info("Import the FCPXML into your NLE — no MP4 needed for editing.")
        print()
        return str(out_fcpxml)

    # MP4 build — choose fast vs safe mode
    n_panels    = len(panel_timings)
    use_fast    = (not force_safe) and (n_panels <= SINGLE_PASS_PANEL_LIMIT)

    if use_fast:
        info(f"Mode: FAST (single-pass filter graph, {n_panels} panels)")
        success = build_video_fast(
            panel_timings, audio_path, out_mp4, chapter_name, has_nvenc,
            zoom_map=zoom_map
        )
        if not success:
            warn("Fast mode failed — retrying in safe mode...")
            success = build_video_safe(
                panel_timings, audio_path, out_mp4, chapter_name, has_nvenc,
                zoom_map=zoom_map
            )
    else:
        if force_safe:
            info(f"Mode: SAFE (forced via --safe flag)")
        else:
            info(f"Mode: SAFE ({n_panels} panels exceeds {SINGLE_PASS_PANEL_LIMIT} limit)")
        success = build_video_safe(
            panel_timings, audio_path, out_mp4, chapter_name, has_nvenc,
            zoom_map=zoom_map
        )

    if not success:
        err("Video assembly failed."); sys.exit(1)

    mp4_size = out_mp4.stat().st_size / (1024 * 1024)
    print()
    print(f"  {'─'*55}")
    print(f"  {BOLD}All files saved to:{RESET} {CYAN}{OUTPUT_DIR}{RESET}")
    print()
    print(f"  📹  {out_mp4.name}  ({mp4_size:.1f} MB)")
    print(f"  🎬  {out_fcpxml.name}  — Premiere Pro / DaVinci Resolve")
    print(f"  🔊  {audio_stem.name}")
    print(f"  {'─'*55}")
    print()
    print(f"  Premiere: File → Import → {out_fcpxml.name}")
    print(f"  DaVinci:  File → Import Timeline → {out_fcpxml.name}")
    print()
    print(f"  {BOLD}Pipeline complete! 🎉{RESET}")
    print()

    return str(out_mp4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MangaVoice Step 5 — Fast video assembly + FCPXML export"
    )
    parser.add_argument("--panels",      "-p", required=True)
    parser.add_argument("--audio",       "-a", required=True)
    parser.add_argument("--timing",      "-t", default=None)
    parser.add_argument("--name",        "-n", default=None)
    parser.add_argument("--safe",        action="store_true",
        help="Force safe (per-clip) mode instead of fast single-pass")
    parser.add_argument("--fcpxml-only", action="store_true",
        help="Skip MP4 render entirely — export FCPXML + audio stem only (fastest)")
    parser.add_argument("--zoom", "-z", default=None,
        help="Path to zoom_instructions.json from step5b_zoom.py (optional)")
    args = parser.parse_args()

    assemble_video(
        panels_path  = args.panels,
        audio_path   = args.audio,
        timing_path  = args.timing,
        output_name  = args.name,
        force_safe   = args.safe,
        fcpxml_only  = getattr(args, 'fcpxml_only', False),
        zoom_path    = args.zoom,
    )
