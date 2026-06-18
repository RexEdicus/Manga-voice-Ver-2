"""
step6_subtitles.py — Generate subtitles from timing JSON.

Outputs (all in output/ folder):
  - <chapter>_subtitles.srt   — standard SRT, imports into any NLE or player
  - <chapter>_subtitles.ass   — styled ASS subtitles (bold, bottom-center, YouTube style)
  - <chapter>_burned.mp4      — optional: MP4 with subtitles burned in via FFmpeg
  - FCPXML is auto-updated:   — if the original FCPXML exists, a new *_subtitled.fcpxml
                                 is written with a title/text track on lane 1

Run (just SRT + ASS):
    python step6_subtitles.py --timing "C:\\Manga Voice\\output\\chapter_01_timing.json"

Run (also burn into existing MP4):
    python step6_subtitles.py --timing  "C:\\Manga Voice\\output\\chapter_01_timing.json" ^
                               --video  "C:\\Manga Voice\\output\\chapter_01_final.mp4" ^
                               --burn

Run (also update FCPXML with text track):
    python step6_subtitles.py --timing  "C:\\Manga Voice\\output\\chapter_01_timing.json" ^
                               --fcpxml "C:\\Manga Voice\\output\\chapter_01.fcpxml"
"""

import os
import sys
import json
import argparse
import subprocess
from pathlib import Path
from math import gcd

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
    from config import OUTPUT_DIR, VIDEO_FPS
except ImportError:
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    VIDEO_FPS  = 24
    warn("config.py not found — using defaults (output/, 24fps)")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Time formatters ────────────────────────────────────────────────────────────
def secs_to_srt(t: float) -> str:
    """Convert seconds to SRT timestamp: HH:MM:SS,mmm"""
    h   = int(t // 3600)
    m   = int((t % 3600) // 60)
    s   = int(t % 60)
    ms  = int(round((t - int(t)) * 1000))
    if ms >= 1000:          # rounding edge case
        ms = 999
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def secs_to_ass(t: float) -> str:
    """Convert seconds to ASS timestamp: H:MM:SS.cc"""
    h   = int(t // 3600)
    m   = int((t % 3600) // 60)
    s   = int(t % 60)
    cs  = int(round((t - int(t)) * 100))   # centiseconds
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

def to_fcptime(seconds: float, fps: int) -> str:
    """Convert seconds to FCPXML rational time string."""
    frames = round(seconds * fps)
    if frames == 0:
        return "0s"
    g = gcd(frames, fps)
    return f"{frames // g}/{fps // g}s"

# ── Load timing JSON ───────────────────────────────────────────────────────────
def load_timing(timing_path: str) -> dict:
    p = Path(timing_path)
    if not p.exists():
        err(f"Timing file not found: {timing_path}")
        info("Run step4_tts.py first to generate the timing JSON.")
        sys.exit(1)
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    ok(f"Loaded timing: {len(data['lines'])} lines, {data['total_duration']:.1f}s total")
    return data

# ── SRT export ─────────────────────────────────────────────────────────────────
def export_srt(timing_data: dict, output_path: Path):
    """
    Generate a standard .srt subtitle file.

    Each narration line becomes one subtitle entry.
    A small end-gap (0.05s) is subtracted so subtitles don't bleed into
    the next line's start.
    """
    lines   = timing_data["lines"]
    entries = []

    for i, entry in enumerate(lines, 1):
        start = entry["start"]
        end   = entry["end"] - 0.05   # slight trim to avoid overlap
        end   = max(end, start + 0.1)  # always at least 0.1s visible
        text  = entry["line"].strip()
        if not text:
            continue

        entries.append(
            f"{i}\n"
            f"{secs_to_srt(start)} --> {secs_to_srt(end)}\n"
            f"{text}\n"
        )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(entries))

    ok(f"SRT:  {output_path.name}  ({len(entries)} entries)")
    return output_path

# ── ASS export ────────────────────────────────────────────────────────────────
ASS_HEADER = """\
[Script Info]
Title: MangaVoice Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,72,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,60,60,60,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

def export_ass(timing_data: dict, output_path: Path):
    """
    Generate a styled .ass subtitle file.

    Style: white Arial 72pt, bold, black outline, semi-transparent shadow,
    bottom-center aligned — matches the typical YouTube manga recap look.
    """
    lines   = timing_data["lines"]
    entries = [ASS_HEADER.rstrip()]

    for entry in lines:
        start = entry["start"]
        end   = entry["end"] - 0.05
        end   = max(end, start + 0.1)
        text  = entry["line"].strip().replace("\n", "\\N")
        if not text:
            continue
        entries.append(
            f"Dialogue: 0,{secs_to_ass(start)},{secs_to_ass(end)},"
            f"Default,,0,0,0,,{text}"
        )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(entries) + "\n")

    ok(f"ASS:  {output_path.name}  (styled, 1920×1080, bottom-center)")
    return output_path

# ── Burn subtitles into MP4 ───────────────────────────────────────────────────
def burn_subtitles(video_path: Path, ass_path: Path, output_path: Path):
    """
    Use FFmpeg to hard-burn ASS subtitles into a copy of the MP4.

    The burned MP4 is a separate file — the original is untouched.
    Use this if you want a standalone video with no separate subtitle file.
    For NLE editing keep the original + SRT instead.
    """
    print(f"\n{BOLD}Burning subtitles into video...{RESET}")

    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        err("FFmpeg not found. Run: winget install ffmpeg")
        sys.exit(1)

    # FFmpeg needs forward slashes and escaped colons on Windows for ass filter
    ass_str = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:")

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vf", f"ass='{ass_str}'",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(output_path)
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        err("FFmpeg subtitle burn failed:")
        print(result.stderr[-800:])
        sys.exit(1)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    ok(f"Burned MP4: {output_path.name}  ({size_mb:.1f} MB)")
    return output_path

# ── FCPXML subtitle track ──────────────────────────────────────────────────────
def inject_subtitles_fcpxml(fcpxml_path: Path, timing_data: dict,
                             output_path: Path, fps: int = VIDEO_FPS):
    """
    Read the existing FCPXML and inject a title/text track (lane 1) for each
    subtitle line. Each title clip uses the built-in 'Basic Title' generator
    so it opens in the inspector in both Premiere and DaVinci.

    The resulting file is written to output_path (original is never modified).
    """
    print(f"\n{BOLD}Injecting subtitle track into FCPXML...{RESET}")

    with open(fcpxml_path, "r", encoding="utf-8") as f:
        original = f.read()

    lines = timing_data["lines"]

    def xml_escape(s: str) -> str:
        return (s.replace("&", "&amp;")
                 .replace("<", "&lt;")
                 .replace(">", "&gt;")
                 .replace('"', "&quot;"))

    # Build one <title> clip per subtitle line, all on lane="1"
    title_clips = []
    for entry in lines:
        start = entry["start"]
        end   = entry["end"] - 0.05
        end   = max(end, start + 0.1)
        dur   = end - start
        text  = entry["line"].strip()
        if not text:
            continue

        offset_tc  = to_fcptime(start, fps)
        dur_tc     = to_fcptime(dur,   fps)
        text_esc   = xml_escape(text)

        title_clips.append(
            f'        <title lane="1" offset="{offset_tc}" '
            f'name="{text_esc}" duration="{dur_tc}" start="0s">\n'
            f'          <param name="Text" key="9999/999166631/999166633/2/354/999169573" '
            f'value="{text_esc}"/>\n'
            f'        </title>'
        )

    subtitle_block = "\n".join(title_clips)

    # Insert before closing </spine>
    if "</spine>" not in original:
        err("Could not find </spine> in FCPXML — file may be malformed.")
        sys.exit(1)

    # NOTE: The replacement must use the same indentation as the existing
    # spine content. Using a fixed "          </spine>" caused a double-close
    # tag in some pipeline versions. We match the indentation of the original.
    updated = original.replace("</spine>", subtitle_block + "\n        </spine>", 1)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(updated)

    ok(f"FCPXML+subs: {output_path.name}  ({len(title_clips)} title clips on lane 1)")
    info("In DaVinci: File → Import Timeline → select the _subtitled.fcpxml")
    info("In Premiere: File → Import → select the _subtitled.fcpxml")
    return output_path

# ── Main ──────────────────────────────────────────────────────────────────────
def generate_subtitles(timing_path, video_path=None, fcpxml_path=None,
                       burn=False, output_name=None):

    print(f"\n{BOLD}MangaVoice — Step 6: Subtitles{RESET}\n")

    timing_data  = load_timing(timing_path)
    chapter_name = output_name or timing_data.get("chapter", Path(timing_path).stem)

    out_srt    = Path(OUTPUT_DIR) / f"{chapter_name}_subtitles.srt"
    out_ass    = Path(OUTPUT_DIR) / f"{chapter_name}_subtitles.ass"

    # Always produce SRT + ASS
    export_srt(timing_data, out_srt)
    export_ass(timing_data, out_ass)

    burned_mp4 = None
    if burn:
        if not video_path:
            # Try to auto-find the MP4
            auto = Path(OUTPUT_DIR) / f"{chapter_name}_final.mp4"
            if auto.exists():
                video_path = auto
                info(f"Auto-detected video: {auto.name}")
            else:
                err("--burn requires --video (or a matching _final.mp4 in output/)")
                sys.exit(1)
        out_burned = Path(OUTPUT_DIR) / f"{chapter_name}_burned.mp4"
        burned_mp4 = burn_subtitles(Path(video_path), out_ass, out_burned)

    updated_fcpxml = None
    if fcpxml_path:
        out_fcpxml_sub = Path(OUTPUT_DIR) / f"{chapter_name}_subtitled.fcpxml"
        updated_fcpxml = inject_subtitles_fcpxml(
            Path(fcpxml_path), timing_data, out_fcpxml_sub
        )
    else:
        # Auto-detect FCPXML in output dir
        auto_fcp = Path(OUTPUT_DIR) / f"{chapter_name}.fcpxml"
        if auto_fcp.exists():
            out_fcpxml_sub = Path(OUTPUT_DIR) / f"{chapter_name}_subtitled.fcpxml"
            info(f"Auto-detected FCPXML: {auto_fcp.name}")
            updated_fcpxml = inject_subtitles_fcpxml(
                auto_fcp, timing_data, out_fcpxml_sub
            )

    # Summary
    print()
    print(f"  {'─'*55}")
    print(f"  {BOLD}Subtitle files saved to:{RESET} {CYAN}{OUTPUT_DIR}{RESET}")
    print()
    print(f"  📝  {out_srt.name}    ← import into any NLE / video player")
    print(f"  🎨  {out_ass.name}    ← styled, ready for burn-in or Premiere")
    if burned_mp4:
        size_mb = burned_mp4.stat().st_size / (1024 * 1024)
        print(f"  🎬  {burned_mp4.name}  ({size_mb:.1f} MB)  ← standalone burned video")
    if updated_fcpxml:
        print(f"  🗂   {updated_fcpxml.name}  ← FCPXML with subtitle text track")
    print(f"  {'─'*55}")
    print()
    print(f"  {BOLD}Usage guide:{RESET}")
    print(f"  • DaVinci Resolve:  File → Import Timeline → _subtitled.fcpxml")
    print(f"  • Premiere Pro:     File → Import → _subtitled.fcpxml")
    print(f"  • Standalone SRT:   drag .srt onto your timeline's subtitle track")
    print(f"  • Burned copy:      use --burn flag to get a self-contained MP4")
    print()
    print(f"  {BOLD}Step 6 complete! 🎉{RESET}")
    print()

    return {
        "srt":    str(out_srt),
        "ass":    str(out_ass),
        "burned": str(burned_mp4)       if burned_mp4     else None,
        "fcpxml": str(updated_fcpxml)   if updated_fcpxml else None,
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MangaVoice Step 6 — Subtitle generation (SRT, ASS, FCPXML inject, burn-in)"
    )
    parser.add_argument("--timing",  "-t", required=True,
        help="Path to timing JSON from Step 4")
    parser.add_argument("--video",   "-v", default=None,
        help="Path to MP4 from Step 5 (needed only with --burn)")
    parser.add_argument("--fcpxml",  "-f", default=None,
        help="Path to FCPXML from Step 5 (auto-detected if omitted)")
    parser.add_argument("--burn",    "-b", action="store_true",
        help="Hard-burn subtitles into a new MP4 copy")
    parser.add_argument("--name",    "-n", default=None,
        help="Output name override")
    args = parser.parse_args()

    generate_subtitles(
        timing_path  = args.timing,
        video_path   = args.video,
        fcpxml_path  = args.fcpxml,
        burn         = args.burn,
        output_name  = args.name,
    )
