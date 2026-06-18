r"""
pipeline.py — Full MangaVoice pipeline in one command.

Usage:
    python pipeline.py --input "C:\Manga Voice\input\chapter_01" --name "EP01"

    Pass --voice to skip the selector entirely:
    python pipeline.py --input ... --name EP01 --voice "en_US-lessac-medium"

What it does:
    0. Voice selector  — pick your voice FIRST, then walk away
    1. OCR             — extracts text from all panels + saves bubble coordinates
    2. Script          — generates cinematic narration via local LLM
    3. TTS             — converts script to voiceover audio
    4. Zoom            — generates per-panel zoom instructions (llava:7b + LLM)
    5. Video           — assembles final MP4 with intelligent zoom + FCPXML timeline
    6. Subtitles       — generates SRT, ASS, FCPXML subtitle track

    Skip zoom:  python pipeline.py ... --no-zoom
    Jump to step: python pipeline.py ... --skip-to 5
"""

import os
import sys
import argparse
from pathlib import Path

GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RED    = "\033[91m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def ok(msg):    print(f"  \033[92m✓\033[0m  {msg}")
def warn(msg):  print(f"  \033[93m⚠\033[0m  {msg}")
def err(msg):   print(f"  \033[91m✗\033[0m  {msg}")
def info(msg):  print(f"  \033[96m→\033[0m  {msg}")
def header(n, msg):
    print(f"\n{BOLD}{'─'*55}{RESET}\n{BOLD}STEP {n}: {msg}{RESET}\n{BOLD}{'─'*55}{RESET}")

# ── Upfront voice selector ─────────────────────────────────────────────────────
def select_voice_upfront(voice_arg):
    """
    Resolve the voice model before any processing starts.

    If --voice was passed on the CLI and matches a model, use it directly.
    Otherwise show the interactive selector NOW so the user can pick and walk away.

    Returns the voice name string that step4_tts.generate_audio() expects.
    """
    try:
        from step4_tts import discover_models, show_voice_selector
    except ImportError:
        err("step4_tts.py not found — cannot load voice selector.")
        sys.exit(1)

    models = discover_models()
    if not models:
        err("No Piper voice models found in C:\\Piper\\Models\\")
        err("Run setup.py or download a model before starting the pipeline.")
        sys.exit(1)

    # If a --voice string was given, try to match it
    if voice_arg:
        match = [m for m in models if voice_arg.lower() in m[0].lower()]
        if match:
            ok(f"Voice: {match[0][0]}")
            return match[0][0]
        else:
            warn(f"'{voice_arg}' not found in available models — showing selector.")

    # Interactive selector — only blocking moment in the entire pipeline
    print(f"\n{BOLD}{'═'*55}{RESET}")
    print(f"{BOLD}  Select your voice now — pipeline runs unattended after this{RESET}")
    print(f"{BOLD}{'═'*55}{RESET}")
    selected = show_voice_selector(models)
    return selected[0]   # voice name string

# ── Pipeline ──────────────────────────────────────────────────────────────────
def run_pipeline(input_path, name, voice_arg=None, skip_to=1,
                 burn_subs=False, fcpxml_only=False, no_zoom=False):

    # ── Step 0: Voice selection (BEFORE anything else) ────────────────────────
    # Skip voice selection if we're jumping straight to video/subtitles
    # (TTS already done, no voice needed)
    resolved_voice = None
    if skip_to <= 4:
        header(0, "Voice — Select before pipeline starts")
        resolved_voice = select_voice_upfront(voice_arg)
        print(f"\n  {GREEN}Voice locked in:{RESET} {BOLD}{resolved_voice}{RESET}")
        print(f"  {CYAN}Pipeline will now run unattended. Go grab a coffee ☕{RESET}\n")
    else:
        info("Skipping voice selection (TTS step will be skipped)")

    # ── Banner ────────────────────────────────────────────────────────────────
    print(f"\n{BOLD}{'═'*55}{RESET}")
    print(f"{BOLD}  MangaVoice — Full Pipeline{RESET}")
    print(f"{BOLD}{'═'*55}{RESET}")
    print(f"  Input:  {input_path}")
    print(f"  Name:   {name}")
    print(f"  Voice:  {resolved_voice or '(skipped)'}")
    if fcpxml_only:
        print(f"  Mode:   FCPXML only (no MP4 render)")
    if burn_subs:
        print(f"  Subs:   burned MP4 copy enabled")
    print(f"  Zoom:   {'disabled (--no-zoom)' if no_zoom else 'enabled (llava:7b + LLM)'}")
    print(f"{BOLD}{'═'*55}{RESET}\n")

    from config import TEMP_DIR, OUTPUT_DIR, ZOOM_ENABLED

    ocr_file    = None
    manifest_file = None
    script_file = None
    audio_file  = None
    timing_file = None
    zoom_file   = None
    video_file  = None

    # ── Step 2: OCR ───────────────────────────────────────────────────────────
    if skip_to <= 2:
        header(2, "OCR — Extracting panel text + bubble coordinates")
        from step2_ocr import ocr_chapter
        ocr_file = ocr_chapter(input_path, name)
        # Manifest JSON (with bubble coords) is written alongside the OCR text file
        manifest_file = os.path.join(TEMP_DIR, "ocr", f"{name}_manifest.json")
    else:
        ocr_file      = os.path.join(TEMP_DIR, "ocr", f"{name}.txt")
        manifest_file = os.path.join(TEMP_DIR, "ocr", f"{name}_manifest.json")
        info(f"Skipping OCR — using: {ocr_file}")

    # ── Step 3: Script ────────────────────────────────────────────────────────
    if skip_to <= 3:
        header(3, "Script — Generating narration")
        from step3_script import generate_script
        script_file, _ = generate_script(ocr_file, name)
    else:
        script_file = os.path.join(OUTPUT_DIR, f"{name}_script.txt")
        info(f"Skipping script — using: {script_file}")

    # ── Step 4: TTS ───────────────────────────────────────────────────────────
    if skip_to <= 4:
        header(4, "TTS — Generating voiceover")
        from step4_tts import generate_audio
        # Pass the already-resolved voice name — no interactive prompt in step4
        audio_file, timing_file = generate_audio(script_file, resolved_voice, name)
    else:
        audio_file  = os.path.join(OUTPUT_DIR, f"{name}_audio.wav")
        timing_file = os.path.join(OUTPUT_DIR, f"{name}_timing.json")
        info(f"Skipping TTS — using: {audio_file}")

    # ── Step 4b: Zoom instructions ────────────────────────────────────────────
    # Runs between TTS and video assembly.
    # Skipped if: --no-zoom passed, ZOOM_ENABLED=False in config, or skip_to > 4.
    # When skipped: step5_video falls back to Ken Burns automatically.
    run_zoom = ZOOM_ENABLED and not no_zoom and skip_to <= 4
    if run_zoom:
        header("4b", "Zoom — Generating per-panel zoom instructions")
        try:
            from step5b_zoom import generate_zoom_instructions
            zoom_file = generate_zoom_instructions(
                manifest_path = manifest_file,
                timing_path   = timing_file,
                panels_dir    = input_path,
                output_name   = name,
                use_vision    = True,
            )
            ok(f"Zoom instructions: {zoom_file}")
        except Exception as e:
            warn(f"Step 5b zoom failed: {e}")
            warn("Continuing without zoom — Ken Burns fallback will be used.")
            zoom_file = None
    elif skip_to == 5 and not no_zoom:
        # User jumped to step 5 directly — check if zoom file already exists
        zoom_candidate = os.path.join(OUTPUT_DIR, f"{name}_zoom_instructions.json")
        if os.path.exists(zoom_candidate):
            zoom_file = zoom_candidate
            ok(f"Found existing zoom instructions: {zoom_file}")
        else:
            info("No zoom instructions found — using Ken Burns fallback")
            zoom_file = None
    else:
        info("Zoom step skipped")
        zoom_file = None

    # ── Step 5: Video ─────────────────────────────────────────────────────────
    if skip_to <= 5:
        header(5, "Video — Assembling final output")
        from step5_video import assemble_video
        video_file = assemble_video(
            input_path, audio_file, timing_file, name,
            fcpxml_only = fcpxml_only,
            zoom_path   = zoom_file,
        )
    else:
        video_file = os.path.join(OUTPUT_DIR, f"{name}_final.mp4")
        info(f"Skipping video assembly — using: {video_file}")

    # ── Step 6: Subtitles ─────────────────────────────────────────────────────
    header(6, "Subtitles — SRT + ASS + FCPXML inject")
    from step6_subtitles import generate_subtitles
    generate_subtitles(
        timing_path = timing_file,
        video_path  = video_file if burn_subs else None,
        burn        = burn_subs,
        output_name = name,
    )

    # ── Done ──────────────────────────────────────────────────────────────────
    print(f"\n{BOLD}{'═'*55}{RESET}")
    print(f"{BOLD}  PIPELINE COMPLETE{RESET}")
    print(f"{BOLD}{'═'*55}{RESET}")
    print(f"\n  Output folder: {CYAN}{OUTPUT_DIR}{RESET}")
    print()
    print(f"  Files produced:")
    if not fcpxml_only:
        print(f"    📹  {name}_final.mp4")
    print(f"    🗂   {name}_subtitled.fcpxml   ← use this in DaVinci / Premiere")
    print(f"    📝  {name}_subtitles.srt")
    print(f"    🎨  {name}_subtitles.ass")
    if burn_subs:
        print(f"    🔥  {name}_burned.mp4         ← standalone with burned subtitles")
    print(f"    🔊  {name}_audio_stem.wav")
    if zoom_file:
        print(f"    🔍  {name}_zoom_instructions.json")
    print()

# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MangaVoice — Full pipeline: panels → YouTube video"
    )
    parser.add_argument("--input",   "-i", required=True,
        help="Path to folder of manga panel images")
    parser.add_argument("--name",    "-n", required=True,
        help="Episode name e.g. EP01")
    parser.add_argument("--voice",   "-v", default=None,
        help="Voice model name — skip selector entirely e.g. 'en_US-lessac-medium'")
    parser.add_argument("--skip-to", "-s", type=int, default=1,
        choices=[1,2,3,4,5,6],
        help=(
            "Skip to step: 2=OCR  3=Script  4=TTS  5=Video  6=Subtitles only  "
            "(default: 1 = full run). "
            "Step 4b (zoom) runs automatically between 4 and 5."
        ))
    parser.add_argument("--burn-subs", action="store_true",
        help="Also produce a burned-in subtitle MP4 copy (slow, optional)")
    parser.add_argument("--fcpxml-only", action="store_true",
        help="Skip MP4 render — export FCPXML + audio stem only (much faster)")
    parser.add_argument("--no-zoom", action="store_true",
        help="Skip step 4b zoom instructions — use Ken Burns fallback in video (faster)")
    args = parser.parse_args()

    run_pipeline(
        input_path   = args.input,
        name         = args.name,
        voice_arg    = args.voice,
        skip_to      = args.skip_to,
        burn_subs    = args.burn_subs,
        fcpxml_only  = getattr(args, 'fcpxml_only', False),
        no_zoom      = getattr(args, 'no_zoom', False),
    )
