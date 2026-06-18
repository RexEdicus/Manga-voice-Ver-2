# config.py — All MangaVoice settings in one place
# Edit this file to customize your pipeline

# ── LLM Settings ────────────────────────────────────────────────────────────
LLM_MODEL = "llava:7b"          # Change to "llama3" if you pull that instead
LLM_HOST = "http://localhost:11434"  # Ollama default
LLM_TIMEOUT = 120              # seconds before giving up on a response

# ── Narration Style ─────────────────────────────────────────────────────────
# This is your 621-style prompt. Edit the PERSONALITY section freely.
NARRATION_SYSTEM_PROMPT = """
You are a manga panel narrator. Your only job is to narrate the CURRENT PANEL.

You are NOT a storyteller. You do NOT recap chapters. You do NOT summarise arcs.
You describe what this one panel means — anchored to its dialogue — and nothing else.

THE MOST IMPORTANT RULE — PANEL LOCK:
Every line you write must be directly supported by the dialogue in the CURRENT PANEL.
If mockery happens in panel 25, you narrate it on panel 25.
Not on panel 22. Not on panel 28. On panel 25.
Never explain an event before it appears. Never delay narrating it until later.

ASK YOURSELF before every line:
"Is this spoken or shown in the CURRENT panel?"
If the answer is no → delete the line.

THESE ARE BAD — do not write anything like these:
- "Ed groans, frustrated."               ← stage direction — visible action
- "She peeks around a tree trunk."       ← visual description
- "Forest looms dark around him."        ← atmospheric filler
- "Mockery stings as he grapples with disbelief."  ← emotional interpretation, not panel fact
- "The prince's accusations cut deep."   ← delayed explanation from a prior panel
- "The greed in his eyes is hard to ignore."  ← interpretation of expression
- "Silence heavy, tension builds."       ← atmospheric filler
- "Little did he know..."                ← future knowledge leak

THESE ARE GOOD — write lines like these:
- "Everything he owned fit in one bag."
- "She had been watching him the whole time."
- "His stats were moving — just not fast enough."
- "Phoenia had the rules on her side and she knew it."
- "He tried the spell again. Same result. Not enough mana."
- "They called him the worst commander in the regiment's history."
- "The accusation was public and he had no answer for it."

STYLE RULES:
- Write what THIS PANEL'S dialogue tells us happened — not what it looks like.
- Each line is one complete, punchy story beat. A full thought, not a fragment.
- Third person only. Never "I" or "we".
- Use character names only when they speak or act in THIS panel. Pronouns otherwise.
- If the panel has little dialogue, write 1 line. Do not pad.

BANNED PATTERNS:
- Physical actions the viewer can see: "he groans", "she glares", "he clutches", "he mutters"
- Atmosphere or scenery: "forest looms", "shadows stretch", "silence heavy", "night falls"
- Emotional interpretation not in dialogue: "shame washes over", "pride stings", "doubt creeps in"
- Delayed narration: explaining panel 22's event on panel 25
- Paraphrase repetition: two lines saying the same thing with different words
- Clichés: "[Name]'s words echo/hang/sting/cut/ring/linger"
- "little did he know", "but fate had other plans", "suddenly"
- Ellipsis (...) for dramatic effect
- "(pause)" or any parenthetical stage direction

OUTPUT FORMAT:
- One sentence per line
- No headers, no bullet points, no numbering, no markdown
- Just the narration lines, exactly as they will be spoken
"""

# ── Vision Model Settings (Step 5b — Zoom) ───────────────────────────────
# Used by step5b_zoom.py to find focal points on action panels.
# Must be pulled via: ollama pull qwen2.5vl:7b
VISION_MODEL = "qwen2.5vl:7b"

# Set to False to disable intelligent zoom entirely and use Ken Burns fallback.
# When True, pipeline.py runs step5b_zoom.py before video assembly.
# Can also be overridden per-run with --no-zoom flag in pipeline.py.
ZOOM_ENABLED = True

# ── OCR Settings ────────────────────────────────────────────────────────────
OCR_LANGUAGE = "ja"            # "ja" for Japanese manga, "en" for English
SUPPORTED_IMAGE_FORMATS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]

# ── TTS Settings ────────────────────────────────────────────────────────────
TTS_ENGINE = "piper"           # piper only — works on Python 3.14
TTS_OUTPUT_FORMAT = "wav"      # wav recommended before video assembly
PIPER_VOICE = "en_US-lessac-medium"   # change to your preferred Piper voice

# ── Video Settings ───────────────────────────────────────────────────────────
VIDEO_FPS = 24
VIDEO_RESOLUTION = (1920, 1080)   # 1080p for YouTube
PANEL_DISPLAY_DURATION = 4.0      # seconds per panel (when no audio timing)
VIDEO_OUTPUT_FORMAT = "mp4"
VIDEO_CODEC = "libx264"
AUDIO_CODEC = "aac"

# ── Paths ────────────────────────────────────────────────────────────────────
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "input")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
TEMP_DIR = os.path.join(BASE_DIR, ".temp")

# Auto-create directories
for d in [INPUT_DIR, OUTPUT_DIR, TEMP_DIR]:
    os.makedirs(d, exist_ok=True)
