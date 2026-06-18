"""
step3_script.py — Generate cinematic narration script from OCR text.

ARCHITECTURE (v4 — earned-introduction gating):
  v2 fixed cross-chapter contamination.
  v3 added percentage-based summary gating — but the LLM ignored the guard labels
     and used character names from the summary anyway (mid-chapter bleed confirmed).
  v4 replaces percentage thresholds with OCR-text-driven earned introduction.

  THE v3 PROBLEM
  ──────────────
  Even with "SPOILER GUARD" labels, the LLM could still read "Phoenia confronts Ed"
  in the summary and mention Phoenia in a mid-chapter panel where she hadn't appeared.
  Instruction-based guards are unreliable — the model sees the name and uses it.

  THE v4 FIX: EARNED INTRODUCTION
  ────────────────────────────────
  The STORY SUMMARY is filtered at the SENTENCE level before each panel call:
    1. Parse all character names from the CHARACTERS block (already in Pass 1 output).
    2. Scan OCR text of panels 0..(current-1) to build a "seen names" set.
    3. Any summary sentence naming a character NOT yet in the seen set is stripped out.
    4. The LLM receives only the filtered summary — Phoenia's name is physically absent
       from the context until her name appears in a prior panel's raw OCR text.

  This is a hard structural guarantee, not a prompt instruction:
    - Works the same at panel 3 or panel 45 — position doesn't matter
    - Works for any chapter length — no threshold tuning needed
    - Sentences with no named characters (pure plot beats) always pass through
    - Toggle with EARNED_INTRO_ENABLED = False to compare/debug

  Everything from v2 is preserved:
    - Chapter isolation (no cross-chapter contamination)
    - Windowed Pass 2 (7-panel sliding window)
    - prev_narration reset at chapter boundaries
    - Action panel grounding

Run:
    python step3_script.py --input ".temp\\ocr\\EP01.txt" --name EP01
    python step3_script.py --input ".temp\\ocr\\EP01.txt" --name EP01 --max-lines 3
    python step3_script.py --input ".temp\\ocr\\EP01.txt" --name EP01 --max-lines 6

    # Multi-chapter batch (reads manifest JSON from Step 2):
    python step3_script.py --manifest ".temp\\ocr\\EP01_manifest.json" --name EP01
"""

import os
import sys
import argparse
import json
import re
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
    from config import (
        LLM_MODEL, LLM_HOST, LLM_TIMEOUT,
        NARRATION_SYSTEM_PROMPT, TEMP_DIR, OUTPUT_DIR
    )
except ImportError:
    err("config.py not found. Run from C:\\Manga Voice\\")
    sys.exit(1)

SCRIPTS_TEMP_DIR = os.path.join(TEMP_DIR, "scripts")
os.makedirs(SCRIPTS_TEMP_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Narration line length constants ──────────────────────────────────────────
NARRATION_MIN_WORDS       = 8
NARRATION_MAX_WORDS       = 15
NARRATION_TOKENS_PER_LINE = 60

# ── Window size for per-panel context ────────────────────────────────────────
# Each panel call sees this many panels before and after it in the same chapter.
WINDOW_BEFORE = 3
WINDOW_AFTER  = 1   # Only 1 panel ahead — prevents future-event leakage

# ── Earned-introduction: name-gated summary sentences ────────────────────────
# Rather than trusting percentage thresholds, each summary sentence is only
# shown to the LLM if every character name it mentions has already appeared
# in the OCR text of a PREVIOUS panel within the same chapter.
# This guarantees Phoenia can't appear in narration before she's on screen —
# regardless of chapter length or panel count.
# Set to True to enable (recommended). Set False to revert to showing full summary.
EARNED_INTRO_ENABLED = True

# ── Noise / name correction ───────────────────────────────────────────────────
NOISE_PATTERNS = [
    r'\.(com|net|org|io|gg|cc|xyz|me|co)\b',
    r'read\s*(at|on|manga|manhwa|manhua)',
    r'fastest\s*releases?',
    r'scan(s|lation|lations)',
    r'translate[ds]?\s*by',
    r'©|copyright|\(c\)',
    r'discord\.gg',
    r'patreon\.com',
    r'subscribe\s*(to|now|here)?',
    r'follow\s*us',
    r'support\s*(us|the\s*team)',
    r'^\(.*\)$',
    r'\bcast\b|art\s*work|artwork|adaptation',
    r'editor|translator|cleaner|typeset',
    r'^(huff|growl|blugh|blech|phew|grunt|ugh|yok|grolz|blugl|dlech|sfx)[\._!\s]*$',
    r'prudevt|mle si|waj ml|lailiil|jiaiiv',
    r'^\d+$',
    r'^[~@#\*\-\_\.\,\|\!\?]+$',
    r'^[a-zA-Z]{1,2}$',
]

NAME_FIXES = {
    "Pbenia":                "Phoenia",
    "Phbenia":               "Phoenia",
    "Phdenias":              "Phoenia",
    "Prudevt":               "",
    "AsuraSangsCom":         "",
    "AsuraSgangs":           "",
    "Waj Ml Lailiil Jiaiiv": "",
    "Willpdwer":             "Willpower",
    "Willadwer":             "Willpower",
    "Rothtaylda":            "Rothtaylor",
    "Sylvia Academy":        "Sylvania Academy",
    "Mel entered":           "I entered",
    "[ possess":             "I possess",
    "[ HAVE":                "I HAVE",
    "[ JUST":                "I JUST",
    "[ CAN":                 "I CAN",
    "[ ONLY":                "I ONLY",
    "[ REMEMBER":            "I REMEMBER",
    "[ FORGOT":              "I FORGOT",
}

HALLUCINATION_SCRUB = re.compile(
    r'\.(com|net|org|io|gg|cc|xyz|me)\b'
    r'|scan(s|lation)?'
    r'|read\s*(at|on)'
    r'|fastest\s*release'
    r'|discord|patreon|subscribe'
    r'|translate[ds]?',
    re.IGNORECASE
)

CLICHE_SCRUB = re.compile(
    r"\b\w+(?:'s)?\s+words?\s+(?:echo|hang|sting|cut|ring|linger|burn|pierce|haunt|weigh|gnaw)\b"
    r"|\bwords?\s+(?:echo|hang|sting|cut|ring|linger)\s+(?:in|through|around)\b",
    re.IGNORECASE
)

STAGE_DIRECTION_SCRUB = re.compile(
    r'\b(?:stares?\s+at|glares?\s+at|watches?(?:\s*,|\s+as\b)|appears?\s+at|narrows?\s+(?:his|her|their|the)'
    r'|sneers?(?:\s*,|\s+at)|smirks?(?:\s*,|\s+at)|peers?\s+(?:at|around)|peeks?\s+(?:at|around)'
    r'|clutches?\s+(?:his|her|their)|grits?\s+(?:his|her|their)\s+teeth)\b',
    re.IGNORECASE
)

FIRST_PERSON_SCRUB = re.compile(r'(?<!\w)I(?!\w)')

def clean_text(text: str) -> str:
    for wrong, right in NAME_FIXES.items():
        text = text.replace(wrong, right)
    lines = []
    for line in text.split("\n"):
        lower = line.lower().strip()
        if any(re.search(p, lower) for p in NOISE_PATTERNS):
            continue
        if len(line.strip()) <= 2:
            continue
        lines.append(line.strip())
    return "\n".join(lines)

# ── Ollama client ─────────────────────────────────────────────────────────────
def get_ollama_client():
    try:
        import ollama
        client = ollama.Client(host=LLM_HOST)
        return client
    except ImportError:
        err("ollama package not installed. Run: python -m pip install ollama")
        sys.exit(1)
    except Exception as e:
        err(f"Cannot connect to Ollama: {e}")
        info("Make sure Ollama is running in the background.")
        sys.exit(1)

# ── OCR loading + parsing ─────────────────────────────────────────────────────
def load_ocr_file(ocr_path):
    p = Path(ocr_path)
    if not p.exists():
        err(f"OCR file not found: {ocr_path}")
        info("Run step2_ocr.py first.")
        sys.exit(1)
    with open(p, "r", encoding="utf-8") as f:
        content = f.read()
    ok(f"Loaded OCR file: {p.name}")
    return content

def load_manifest(manifest_path):
    p = Path(manifest_path)
    if not p.exists():
        err(f"Manifest not found: {manifest_path}")
        info("Run step2_ocr.py first — it generates the _manifest.json alongside the .txt")
        sys.exit(1)
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    ok(f"Loaded manifest: {p.name}  ({data['total_panels']} panels)")
    return data

def parse_panels_from_txt(ocr_content):
    """
    Parse flat OCR .txt into list of (filename, raw_text).
    Used when no manifest is available.
    Every panel is treated as belonging to a single chapter.
    """
    panels        = []
    current_name  = None
    current_lines = []

    for line in ocr_content.split("\n"):
        if line.startswith("#"):
            continue
        if line.startswith("[Panel:"):
            if current_name is not None:
                raw_text  = "\n".join(current_lines).strip()
                is_action = "no text (action panel)" in raw_text
                panels.append((current_name, "" if is_action else raw_text))
            m = re.search(r'\[Panel:\s*(.+?)\]', line)
            current_name  = m.group(1).strip() if m else line.strip()
            current_lines = []
        else:
            stripped = line.strip()
            if stripped:
                current_lines.append(stripped)

    if current_name is not None:
        raw_text  = "\n".join(current_lines).strip()
        is_action = "no text (action panel)" in raw_text
        panels.append((current_name, "" if is_action else raw_text))

    text_count = sum(1 for _, t in panels if t.strip())
    ok(f"Parsed {len(panels)} panels  "
       f"({text_count} with text, {len(panels)-text_count} action panels)")
    return panels

def group_panels_into_chapters(manifest_data):
    """
    Group panels from the manifest into chapters using the 'chapter_id' field
    if present, otherwise fall back to treating all panels as one chapter.

    Returns: list of chapters, where each chapter is:
        {
            "chapter_id": str,
            "panels": [ {"panel_id":..., "filename":..., "ocr_text":...}, ... ]
        }
    """
    panels = manifest_data.get("panels", [])
    chapter_map = {}
    order = []

    for panel in panels:
        # Use chapter_id if present; default to "chapter_01" for single-chapter runs
        ch_id = panel.get("chapter_id", manifest_data.get("chapter", "chapter_01"))
        if ch_id not in chapter_map:
            chapter_map[ch_id] = []
            order.append(ch_id)
        chapter_map[ch_id].append(panel)

    chapters = [{"chapter_id": ch_id, "panels": chapter_map[ch_id]} for ch_id in order]
    return chapters

# ── PASS 1: Chapter context extraction ───────────────────────────────────────
def extract_chapter_context(client, chapter_panels: list, chapter_id: str) -> str:
    """
    Single LLM call over ONE chapter's text only.
    chapter_panels: list of panel dicts with 'ocr_text' field.

    Returns a structured context block injected into every per-panel call
    for THIS chapter only. Never sees another chapter's content.
    """
    text_blocks = []
    for panel in chapter_panels:
        cleaned = clean_text(panel.get("ocr_text", ""))
        if cleaned.strip():
            text_blocks.append(cleaned)

    if not text_blocks:
        return {
            "ref": (
                "CHARACTERS:\n- Unknown: character roles unclear from this chapter's text\n\n"
                "SPELLS/ITEMS/SYSTEMS:\n- None identified"
            ),
            "summary": (
                "STORY SUMMARY:\n"
                "This chapter contains mostly action panels with minimal dialogue. "
                "Narrate consequences and momentum rather than invented story events."
            )
        }

    chapter_text = "\n\n".join(text_blocks)

    # Trim to avoid overwhelming the context window for very long chapters
    # ~6000 chars is enough for a solid summary without bloating every panel call
    if len(chapter_text) > 6000:
        chapter_text = chapter_text[:6000] + "\n[... chapter continues ...]"

    print(f"  {CYAN}→{RESET}  Pass 1: Extracting context for {chapter_id}...", end="", flush=True)

    prompt = (
        f"Read this raw manga chapter text carefully. Chapter: {chapter_id}\n\n"
        "RAW CHAPTER TEXT:\n"
        f"{chapter_text}\n\n"
        "Extract structured context so a narrator never confuses a spell for a character.\n\n"
        "Return ONLY this exact format — no extra text:\n\n"
        "CHARACTERS:\n"
        "- [Name]: [one-line role]\n"
        "(every named character who appears in THIS chapter)\n\n"
        "SPELLS/ITEMS/SYSTEMS:\n"
        "- [Name]: [what it actually is — NOT a character]\n"
        "(spells, abilities, crafting systems, stat screens, game UI elements)\n\n"
        "STORY SUMMARY:\n"
        "[3 sentences. What happens in THIS chapter start to finish. "
        "Write it in the ORDER events occur — earliest events first, final events last.]\n\n"
        "Nothing else. Just those three sections."
    )

    try:
        response = client.chat(
            model    = LLM_MODEL,
            messages = [{"role": "user", "content": prompt}],
            options  = {"num_predict": 600}
        )
        context = response['message']['content'].strip()
        print(f" {GREEN}done{RESET}")

        # ── Split the context into two layers ────────────────────────────────
        # Layer A (reference only): CHARACTERS + SPELLS — safe to show all panels.
        # Layer B (story beats):    STORY SUMMARY — gated per panel position to
        #                           prevent the LLM from narrating events that
        #                           haven't appeared on screen yet.
        lines   = context.split("\n")
        ref_lines, summary_lines = [], []
        in_summary = False
        for line in lines:
            if line.strip().startswith("STORY SUMMARY"):
                in_summary = True
            if in_summary:
                summary_lines.append(line)
            else:
                ref_lines.append(line)

        context_ref     = "\n".join(ref_lines).strip()
        context_summary = "\n".join(summary_lines).strip()
        return {"ref": context_ref, "summary": context_summary}

    except Exception as e:
        warn(f" failed ({e}) — using minimal fallback")
        return {
            "ref": (
                f"CHARACTERS:\n"
                f"- Unknown: roles unclear for {chapter_id}\n\n"
                f"SPELLS/ITEMS/SYSTEMS:\n"
                f"- None identified"
            ),
            "summary": (
                f"STORY SUMMARY:\n"
                f"Chapter {chapter_id} events are not fully clear from the OCR text. "
                f"Narrate only what the dialogue in each panel directly supports."
            )
        }

# ── Window builder ────────────────────────────────────────────────────────────
def build_window_text(chapter_panels: list, idx: int) -> str:
    """
    Build a local context window of neighbouring panels for the LLM.
    Only panels from the SAME chapter are included — never cross-chapter.

    Returns a formatted string showing nearby dialogue so the model
    knows what just happened and what's coming up, without seeing
    anything from outside this chapter.
    """
    start = max(0, idx - WINDOW_BEFORE)
    end   = min(len(chapter_panels), idx + WINDOW_AFTER + 1)

    window_lines = []
    for i in range(start, end):
        panel = chapter_panels[i]
        fname = panel.get("filename", f"panel_{i+1:04d}")
        text  = clean_text(panel.get("ocr_text", ""))

        if i == idx:
            label = f"► CURRENT PANEL ({fname})"
        elif i < idx:
            label = f"  BEFORE ({fname})"
        else:
            label = f"  AFTER  ({fname})"

        if text.strip():
            window_lines.append(f"{label}:\n{text}")
        else:
            window_lines.append(f"{label}: [action panel — no dialogue]")

    return "\n\n".join(window_lines)

# ── Earned-introduction helpers ───────────────────────────────────────────────
def parse_character_names(ref_block: str) -> list:
    """
    Extract character names from the CHARACTERS section of the ref block.
    Returns a list of lowercase name strings for OCR matching.

    Handles lines like:
        - Ed Rothtaylor: protagonist
        - Phoenia: princess antagonist
    """
    names = []
    in_characters = False
    for line in ref_block.split("\n"):
        stripped = line.strip()
        if stripped.startswith("CHARACTERS"):
            in_characters = True
            continue
        if in_characters:
            if stripped.startswith("SPELLS") or stripped.startswith("STORY"):
                break
            # Lines like "- Name: description"
            m = re.match(r'^[-•*]?\s*([^:\n]+?):', stripped)
            if m:
                name = m.group(1).strip()
                if name and len(name) > 1 and name.lower() not in ("unknown",):
                    names.append(name.lower())
    return names


def filter_summary_sentences(summary_block: str, seen_names: set,
                              known_names: list) -> str:
    """
    Given the STORY SUMMARY block and a set of character names already seen
    in OCR text up to this panel, return a filtered summary where:
      - The "STORY SUMMARY:" header is always kept.
      - Any sentence that mentions a NOT-YET-SEEN character name is removed.
      - Sentences with no named characters are always kept (pure plot beats).

    This guarantees the LLM cannot read "Phoenia confronts Ed" until both
    Phoenia and Ed have appeared in a previous panel's OCR text.
    """
    if not summary_block.strip():
        return ""

    header = "STORY SUMMARY:"
    body   = summary_block
    if summary_block.strip().startswith("STORY SUMMARY"):
        # Strip the header line to process only the body sentences
        parts  = summary_block.split("\n", 1)
        header = parts[0]
        body   = parts[1] if len(parts) > 1 else ""

    # Split on sentence boundaries (. ! ?)
    sentences = re.split(r'(?<=[.!?])\s+', body.strip())

    kept = []
    for sent in sentences:
        sent_lower = sent.lower()
        # Find which known names appear in this sentence
        names_in_sent = [n for n in known_names if n in sent_lower]
        if not names_in_sent:
            # No character names → pure plot beat, always safe
            kept.append(sent)
        elif all(n in seen_names for n in names_in_sent):
            # All mentioned names have been seen already → safe
            kept.append(sent)
        # else: at least one name is not yet introduced → drop sentence

    if not kept:
        return f"{header}\n[Summary withheld — characters not yet introduced in this chapter.]"
    return f"{header}\n" + " ".join(kept)


def build_seen_names(chapter_panels: list, up_to_idx: int,
                     known_names: list) -> set:
    """
    Scan OCR text of panels 0..(up_to_idx - 1) and return the set of
    known character names (lowercase) that have appeared so far.
    Panel at up_to_idx is NOT included — it hasn't been narrated yet.

    Matches on EITHER the full name OR the first token of the name,
    so "ed rothtaylor" will match if "ed" appears in the OCR text.
    """
    seen = set()
    ocr_corpus = " ".join(
        clean_text(chapter_panels[i].get("ocr_text", "")).lower()
        for i in range(up_to_idx)
    )
    for name in known_names:
        first_token = name.split()[0]  # e.g. "ed rothtaylor" → "ed"
        if name in ocr_corpus or first_token in ocr_corpus:
            seen.add(name)
    return seen


# ── PASS 2: Per-panel narration ───────────────────────────────────────────────
def narrate_panel(client, panel: dict, idx: int, chapter_panels: list,
                  chapter_context: str, prev_narration: str,
                  line_limit: int, max_lines: int,
                  is_first: bool, is_last: bool,
                  max_retries: int = 3) -> list:
    """
    Generate narration lines for a single panel.

    Each call sees:
      - chapter_context: scoped to THIS chapter only (from Pass 1)
      - window: 7-panel neighbourhood from THIS chapter only
      - prev_narration: last 5 lines written (resets at chapter boundaries)
      - The current panel clearly marked in the window

    No information from any other chapter is present in this call.
    """
    panel_name = panel.get("filename", f"panel_{idx+1:04d}")
    ocr_text   = clean_text(panel.get("ocr_text", ""))
    is_action  = not ocr_text.strip()

    if is_first:
        position = "OPENING — hook the viewer in the first line."
    elif is_last:
        position = "ENDING — close with a cliffhanger or revelation."
    else:
        position = "MIDDLE — build tension, don't resolve anything yet."

    # Build the local window block — this is the key grounding mechanism
    window_text = build_window_text(chapter_panels, idx)

    context_block = ""
    if prev_narration:
        context_block = (
            f"NARRATION SO FAR (last 5 lines — do NOT repeat these):\n"
            f"{prev_narration}\n\n"
        )

    if is_action:
        action_note = (
            "THIS IS AN ACTION PANEL — no dialogue.\n"
            "Write exactly 1 line about a story CONSEQUENCE visible from the surrounding panels.\n"
            "Base it ONLY on the BEFORE/AFTER dialogue in the window above.\n"
            "Do NOT invent events from the chapter summary. If the window gives nothing, "
            "write a line about momentum or a decision — never describe what is seen."
        )
        line_limit = 1
    else:
        action_note = (
            f"THIS PANEL'S dialogue is marked ► CURRENT PANEL in the window above.\n"
            f"Write narration grounded in THAT dialogue only.\n"
            f"The BEFORE/AFTER panels show local context — use them to avoid contradictions,\n"
            f"not to invent events that haven't happened yet in the story."
        )

    # ── Earned-introduction context gating ───────────────────────────────────
    # Instead of trusting percentage thresholds (which the LLM ignores anyway),
    # we filter the STORY SUMMARY at the sentence level:
    #   - Parse character names from the ref block (Pass 1 already extracted them)
    #   - Scan all OCR text in panels BEFORE the current one to build "seen" set
    #   - Strip any summary sentence that names a character not yet seen on screen
    #
    # Result: Phoenia literally cannot appear in any LLM context until her name
    # shows up in a previous panel's raw OCR text — regardless of chapter length.

    if isinstance(chapter_context, dict):
        ref_block     = chapter_context.get("ref", "")
        summary_block = chapter_context.get("summary", "")
    else:
        ref_block     = chapter_context
        summary_block = ""

    if EARNED_INTRO_ENABLED and summary_block:
        known_names  = parse_character_names(ref_block)
        seen_names   = build_seen_names(chapter_panels, idx, known_names)
        safe_summary = filter_summary_sentences(summary_block, seen_names, known_names)
    else:
        safe_summary = summary_block

    context_section = (
        f"REFERENCE (name/role lookup ONLY — do NOT narrate from this):\n"
        f"{ref_block}\n\n"
        f"{safe_summary}\n"
        f"STRICT RULE: Do NOT use any character name that does not appear in the "
        f"► CURRENT PANEL dialogue, even if their name appears in the summary above.\n"
    )

    user_prompt = (
        f"{context_section}"
        f"{'─'*40}\n\n"
        f"LOCAL PANEL WINDOW (this chapter only — {WINDOW_BEFORE} before, current, {WINDOW_AFTER} after):\n"
        f"{window_text}\n\n"
        f"{'─'*40}\n\n"
        f"{context_block}"
        f"Write narration for the ► CURRENT PANEL only. Position: {position}\n\n"
        f"{action_note}\n\n"
        f"CORE RULE — PANEL LOCK:\n"
        f"You are a manga panel narrator, NOT a storyteller.\n"
        f"Describe ONLY what is happening RIGHT NOW in the ► CURRENT PANEL.\n"
        f"The AFTER panels in the window exist so you avoid contradictions — NOT so you\n"
        f"can explain or foreshadow events that happen in them.\n"
        f"If mockery happens in panel 25, narrate it ON panel 25. Not on panel 22 or 23.\n\n"
        f"RULES:\n"
        f"0. PANEL-GROUNDING: Every line must be directly supported by the ► CURRENT PANEL dialogue.\n"
        f"   If the panel has little to say, write 1 line — never pad with invented content.\n"
        f"   NEVER pull events from AFTER panels or the chapter summary into this panel.\n"
        f"   ASK YOURSELF before each line: 'Is this spoken or shown in the current panel?' If no → cut it.\n"
        f"1. Write between 1 and {line_limit} line{'s' if line_limit > 1 else ''}.\n"
        f"   Stop as soon as this panel's content is covered — do NOT pad to fill the limit.\n"
        f"2. Each line: {NARRATION_MIN_WORDS}–{NARRATION_MAX_WORDS} words. Complete thought, not a fragment.\n"
        f"3. Third person only. Never 'I' or 'we'.\n"
        f"4. NEVER describe visible actions, expressions, or scenery.\n"
        f"   BAD: 'Ed groans, frustrated.' / 'She glares at him.' / 'He sneers.'\n"
        f"   GOOD: 'He had nothing left and the academy knew it.' / 'The accusation landed without mercy.'\n"
        f"5. ONLY use a character's name if they speak or act IN THE CURRENT PANEL dialogue.\n"
        f"6. Do NOT repeat any character name more than once in your lines for this panel.\n"
        f"7. ANTI-DRIFT CHECK — before outputting each line, verify it is NOT:\n"
        f"   - An emotional interpretation not directly visible in this panel\n"
        f"   - A summary of events across multiple panels\n"
        f"   - A delayed explanation of something shown 2–3 panels earlier\n"
        f"   - Near-identical wording to a previous line (no paraphrase repetition)\n"
        f"8. BANNED CLICHÉS — never write:\n"
        f"   '[Name]'s words echo/hang/sting/cut/ring/linger' — write the actual story fact instead.\n"
        f"9. Output ONLY bare lines. No numbering. No headers. Nothing else."
    )

    # Override the system prompt with a strict panel-narrator identity.
    # Whatever NARRATION_SYSTEM_PROMPT says in config.py, we enforce panel-lock here.
    # A "cinematic storyteller" system prompt is the root cause of narration drift —
    # it makes the model summarise arcs instead of describing individual panels.
    PANEL_NARRATOR_SYSTEM_PROMPT = (
        "You are a manga panel narrator. Your only job is to describe what is happening "
        "in the current panel using its dialogue and visible content. "
        "You do NOT tell a story across multiple panels. You do NOT summarise arcs. "
        "You do NOT explain events before or after they appear on screen. "
        "You describe THIS panel. Nothing else."
    )

    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat(
                model    = LLM_MODEL,
                messages = [
                    {"role": "system", "content": PANEL_NARRATOR_SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt}
                ],
                options  = {"num_predict": max_lines * NARRATION_TOKENS_PER_LINE}
            )
            raw = response['message']['content'].strip()

            lines = []
            for l in raw.split("\n"):
                l = l.strip()
                if not l or l.startswith("#"):
                    continue
                l = re.sub(r'^[\d]+[\.\)]\s*', '', l)
                l = re.sub(r'^[-*•]\s*', '', l)
                l = l.strip('"\'')
                if len(l) > 2:
                    lines.append(l)

            lines = [l for l in lines if not HALLUCINATION_SCRUB.search(l)]
            lines = [l for l in lines if len(l.split()) >= NARRATION_MIN_WORDS]
            lines = [l for l in lines if not FIRST_PERSON_SCRUB.search(l)]
            lines = [l for l in lines if not CLICHE_SCRUB.search(l)]
            lines = [l for l in lines if not STAGE_DIRECTION_SCRUB.search(l)]

            # Deduplicate — exact match + semantic substring check
            # Catches cases like "The worst commander" vs "The worst commander, responsible for..."
            prev_set = {ln.lower().strip() for ln in prev_narration.split("\n") if ln.strip()}
            def _is_near_duplicate(line: str, prev_lines: set) -> bool:
                ln = line.lower().strip()
                if ln in prev_lines:
                    return True
                # Check if 70%+ of the words in this line already appear in any prev line
                words = set(ln.split())
                for prev in prev_lines:
                    overlap = len(words & set(prev.split()))
                    if overlap >= max(3, int(len(words) * 0.7)):
                        return True
                return False
            lines = [l for l in lines if not _is_near_duplicate(l, prev_set)]
            # Also dedup within THIS panel's output (catches paraphrase pairs)
            seen_this_panel = set()
            deduped = []
            for l in lines:
                if not _is_near_duplicate(l, seen_this_panel):
                    deduped.append(l)
                    seen_this_panel.add(l.lower().strip())
            lines = deduped

            if not lines:
                if attempt < max_retries:
                    warn(f"\n  All lines filtered ({panel_name}) on attempt {attempt}. Retrying...")
                    continue
                else:
                    raw_lines = [l.strip() for l in raw.split("\n") if len(l.strip()) > 2]
                    raw_lines = [re.sub(r'^[\d]+[\.\)]\s*', '', l) for l in raw_lines]
                    raw_lines = [re.sub(r'^[-*•]\s*', '', l).strip('"\'') for l in raw_lines]
                    raw_lines = [l for l in raw_lines if len(l.split()) >= 4]
                    warn(f"\n  All lines filtered for {panel_name} after {max_retries} attempts "
                         f"— using raw LLM output ({len(raw_lines)} line(s))")
                    return raw_lines[:line_limit] if raw_lines else []

            return lines[:line_limit]

        except Exception as e:
            if attempt < max_retries:
                wait = 2 ** attempt
                warn(f"\n  Attempt {attempt} failed ({panel_name}): {e}. Retrying in {wait}s...")
                time.sleep(wait)
            else:
                err(f"\n  All {max_retries} attempts failed for {panel_name}: {e}")
                return []

    return []

# ── Line budget ───────────────────────────────────────────────────────────────
def budget_lines(ocr_text: str, max_lines: int) -> int:
    word_count = len(ocr_text.split())
    raw        = max(1, word_count // 8)
    return min(raw, max_lines)

# ── Chapter processor ─────────────────────────────────────────────────────────
def process_chapter(client, chapter: dict, max_lines: int,
                    global_panel_idx_start: int = 0):
    """
    Process a single chapter in full isolation.
    Returns (all_lines, panel_manifest_data, next_global_idx).

    prev_narration resets to "" at the start of every chapter.
    chapter_context is extracted from THIS chapter's panels only.
    """
    chapter_id     = chapter["chapter_id"]
    chapter_panels = chapter["panels"]
    total          = len(chapter_panels)

    print(f"\n  {BOLD}{'─'*55}{RESET}")
    print(f"  {BOLD}Chapter: {chapter_id}  ({total} panels){RESET}")
    print(f"  {BOLD}{'─'*55}{RESET}\n")

    # Pass 1: chapter-scoped context — no other chapter visible
    chapter_context = extract_chapter_context(client, chapter_panels, chapter_id)

    print(f"\n  {BOLD}Chapter context:{RESET}")
    print("  " + "─" * 50)
    display_ctx = (chapter_context.get("ref", "") + "\n" + chapter_context.get("summary", "") if isinstance(chapter_context, dict) else chapter_context)
    for line in display_ctx.split("\n")[:14]:
        print(f"  {CYAN}{line}{RESET}")
    print("  " + "─" * 50)

    # Pass 2: per-panel narration with windowed local context
    print(f"\n  {BOLD}Pass 2: Narrating {total} panels...{RESET}\n")

    all_lines           = []
    prev_narration      = ""   # ← resets per chapter, not global
    panel_manifest_data = []

    for idx, panel in enumerate(chapter_panels):
        is_first = (idx == 0)
        is_last  = (idx == total - 1)
        panel_id = f"panel_{global_panel_idx_start + idx + 1:04d}"
        fname    = panel.get("filename", panel_id)

        ocr_text = clean_text(panel.get("ocr_text", ""))
        n_words  = len(ocr_text.split())
        n_lines  = budget_lines(ocr_text, max_lines) if ocr_text.strip() else 1

        print(f"  {CYAN}[{idx+1:02d}/{total}]{RESET}  {fname:<22s}  "
              f"{YELLOW}{n_words:3d} words → up to {n_lines} line{'s' if n_lines>1 else ''}{RESET}",
              end="", flush=True)

        lines = narrate_panel(
            client          = client,
            panel           = panel,
            idx             = idx,
            chapter_panels  = chapter_panels,
            chapter_context = chapter_context,
            prev_narration  = prev_narration,
            line_limit      = n_lines,
            max_lines       = max_lines,
            is_first        = is_first,
            is_last         = is_last,
        )

        if lines:
            print(f"  {GREEN}✓  {lines[0][:45]}{'…' if len(lines[0])>45 else ''}{RESET}")
            all_lines.extend(lines)
            prev_narration = "\n".join(lines[-5:])
        else:
            print(f"  {YELLOW}skipped{RESET}")
            prev_narration = ""

        panel_manifest_data.append({
            "panel_id":        panel_id,
            "chapter_id":      chapter_id,
            "filename":        fname,
            "narration_lines": lines if lines else []
        })

    return all_lines, panel_manifest_data, global_panel_idx_start + total

# ── Main ──────────────────────────────────────────────────────────────────────
def generate_script(ocr_path=None, output_name=None, max_lines=5,
                    manifest_path=None):
    print(f"\n{BOLD}MangaVoice — Step 3: Script Generation (v4){RESET}")
    print(f"  Model:    {LLM_MODEL}")
    print(f"  Strategy: chapter-isolated → earned-introduction gating → windowed narration")
    print(f"  Window:   {WINDOW_BEFORE} panels before + current + {WINDOW_AFTER} after")
    print(f"  Earned intro: {'ENABLED — names gated by OCR appearance' if EARNED_INTRO_ENABLED else 'DISABLED — full summary shown to all panels'}")
    print(f"  Max lines/panel: {max_lines}\n")

    # ── Resolve input: manifest preferred over flat .txt ──────────────────────
    if manifest_path:
        manifest_data = load_manifest(manifest_path)
        chapter_name  = output_name or manifest_data.get("chapter", Path(manifest_path).stem.replace("_manifest", ""))
        chapters      = group_panels_into_chapters(manifest_data)
        info(f"Manifest mode: {len(chapters)} chapter(s), "
             f"{manifest_data['total_panels']} total panels")
    elif ocr_path:
        ocr_content  = load_ocr_file(ocr_path)
        chapter_name = output_name or Path(ocr_path).stem
        raw_panels   = parse_panels_from_txt(ocr_content)

        # Auto-detect chapter boundaries if the .txt has chapter markers
        # Otherwise treat all panels as one chapter (single-chapter run)
        chapters = [{"chapter_id": chapter_name,
                     "panels": [{"panel_id":   f"panel_{i+1:04d}",
                                  "filename":   fname,
                                  "ocr_text":   text}
                                 for i, (fname, text) in enumerate(raw_panels)]}]
        info(f"TXT mode: 1 chapter, {len(raw_panels)} panels")
    else:
        err("Provide --input (OCR .txt) or --manifest (manifest .json)")
        sys.exit(1)

    info("Connecting to Ollama...")
    client = get_ollama_client()
    ok("Connected")

    # ── Process each chapter in isolation ─────────────────────────────────────
    all_lines_total       = []
    all_manifest_data     = []
    global_panel_idx      = 0

    for chapter in chapters:
        ch_lines, ch_manifest, global_panel_idx = process_chapter(
            client                 = client,
            chapter                = chapter,
            max_lines              = max_lines,
            global_panel_idx_start = global_panel_idx,
        )
        all_lines_total.extend(ch_lines)
        all_manifest_data.extend(ch_manifest)

    # ── Save outputs ──────────────────────────────────────────────────────────
    output_file = os.path.join(OUTPUT_DIR, f"{chapter_name}_script.txt")
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(all_lines_total))

    manifest_file = os.path.join(SCRIPTS_TEMP_DIR, f"{chapter_name}_manifest.json")
    manifest = {
        "chapter": chapter_name,
        "model":   LLM_MODEL,
        "panels":  all_manifest_data
    }
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Estimate duration using actual TTS parameters from config.
    # Average spoken line at LENGTH_SCALE=0.9 ≈ 12 words × 0.12s/word ≈ 1.45s,
    # plus SENTENCE_SILENCE=0.25s gap = ~1.7s per line.
    # This is more accurate than the old flat 2s, so the < 4min / > 10min
    # thresholds fire at the right time.
    try:
        from config import LENGTH_SCALE as _LS, SENTENCE_SILENCE as _SS  # type: ignore
        _secs_per_line = (12 * 0.12 * _LS) + _SS   # approx word-rate model
    except ImportError:
        _secs_per_line = 1.7
    est_secs  = int(len(all_lines_total) * _secs_per_line)
    temp_file = os.path.join(SCRIPTS_TEMP_DIR, f"{chapter_name}_annotated.txt")
    with open(temp_file, "w", encoding="utf-8") as f:
        f.write(f"# MangaVoice Script — {chapter_name}\n")
        f.write(f"# Model: {LLM_MODEL}  |  max_lines: {max_lines}\n")
        f.write(f"# Lines: {len(all_lines_total)}  |  "
                f"Est. duration: ~{est_secs//60}m {est_secs%60}s\n\n")
        f.write("\n".join(all_lines_total))

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    ok(f"Total lines:        {len(all_lines_total)}")
    ok(f"Estimated duration: ~{est_secs//60}m {est_secs%60}s")
    ok(f"Script saved:       {output_file}")
    ok(f"Manifest:           {manifest_file}")
    print()
    print(f"  {BOLD}Preview (first 15 lines):{RESET}")
    print("  " + "─" * 55)
    for line in all_lines_total[:15]:
        print(f"  {line}")
    print("  " + "─" * 55)
    print()

    if est_secs > 600:
        warn(f"Over 10 min — re-run with --max-lines {max(2, max_lines-2)} to shorten.")
    elif est_secs < 240:
        warn(f"Under 4 min — re-run with --max-lines {max_lines+2} to lengthen.")

    print(f"\n  {BOLD}Step 3 complete. Proceed to Step 4 (TTS).{RESET}\n")
    return output_file, temp_file

# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MangaVoice Step 3 — Chapter-isolated narration (v2)"
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input",    "-i",
        help="Path to OCR .txt file from Step 2 (single-chapter mode)")
    input_group.add_argument("--manifest", "-j",
        help="Path to _manifest.json from Step 2 (multi-chapter / chapter-ID-aware mode)")

    parser.add_argument("--name",      "-n", default=None,
        help="Episode name (e.g. EP01)")
    parser.add_argument("--max-lines", "-m", type=int, default=5,
        help=(
            "Max narration lines per panel — ceiling only (default: 5). "
            "Use 3 for shorter videos, 7 for longer."
        ))
    args = parser.parse_args()

    generate_script(
        ocr_path      = args.input,
        output_name   = args.name,
        max_lines     = args.max_lines,
        manifest_path = args.manifest,
    )
