"""
step1_test.py — Verify your local LLM is working correctly.

This script:
  1. Connects to your Ollama server
  2. Sends a test narration prompt
  3. Prints the response so you can evaluate quality
  4. Measures response time (so you know what to expect)

Run with:
    python step1_test.py

Ollama must be running first:
    ollama serve      (in a separate terminal)
"""

import time
import sys

# ── Color helpers ─────────────────────────────────────────────────────────────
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

# ── Import check ──────────────────────────────────────────────────────────────
print(f"\n{BOLD}MangaVoice — Step 1: LLM Test{RESET}\n")

try:
    import ollama
    ok("ollama Python package found")
except ImportError:
    err("ollama package not installed.")
    info("Run: pip install ollama")
    sys.exit(1)

# ── Config ────────────────────────────────────────────────────────────────────
try:
    from config import LLM_MODEL, LLM_HOST, NARRATION_SYSTEM_PROMPT
    ok(f"Config loaded — model: {LLM_MODEL}")
except ImportError:
    err("config.py not found. Make sure you're running from the mangavoice/ folder.")
    sys.exit(1)

# ── Test 1: Server connection ─────────────────────────────────────────────────
print(f"\n{BOLD}Test 1 — Ollama server connection{RESET}")

try:
    client = ollama.Client(host=LLM_HOST)
    models = client.list()
    ok(f"Connected to Ollama at {LLM_HOST}")

    # Ollama API returns either dicts or model objects depending on version
    raw = models.get('models', []) if isinstance(models, dict) else getattr(models, 'models', [])
    available = []
    for m in raw:
        if isinstance(m, dict):
            available.append(m.get('name', m.get('model', '')))
        else:
            available.append(getattr(m, 'model', getattr(m, 'name', str(m))))
    if available:
        ok(f"Models available: {', '.join(available)}")
    else:
        warn("No models downloaded yet.")
        info(f"Run: ollama pull {LLM_MODEL}")
        sys.exit(1)

    if not any(LLM_MODEL in m for m in available):
        warn(f"'{LLM_MODEL}' not found in downloaded models.")
        info(f"Run: ollama pull {LLM_MODEL}")
        info(f"Or edit config.py and change LLM_MODEL to one of: {available}")
        sys.exit(1)
    else:
        ok(f"'{LLM_MODEL}' is ready")

except Exception as e:
    err(f"Cannot connect to Ollama: {e}")
    info("Make sure Ollama is running: ollama serve")
    info("If you just installed it on Windows, check the system tray.")
    sys.exit(1)

# ── Test 2: Basic inference ───────────────────────────────────────────────────
print(f"\n{BOLD}Test 2 — Basic inference (quick sanity check){RESET}")

info("Sending a short test prompt...")
start = time.time()

try:
    response = client.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "user", "content": "Say exactly: 'MangaVoice is ready.' Nothing else."}
        ]
    )
    elapsed = time.time() - start
    # Ollama Python client returns either an object or a dict depending on version.
    # Handle both to avoid AttributeError on older/newer installs.
    if hasattr(response, 'message'):
        reply = response.message.content.strip()
    else:
        reply = response['message']['content'].strip()
    ok(f"Response received in {elapsed:.1f}s")
    ok(f"Model replied: '{reply}'")
except Exception as e:
    err(f"Inference failed: {e}")
    sys.exit(1)

# ── Test 3: Narration style test ──────────────────────────────────────────────
print(f"\n{BOLD}Test 3 — Narration style (this is the real test){RESET}")

# Simulated raw manga dialogue — replace with your actual content later
TEST_DIALOGUE = """
Panel 1: [Forest clearing, night. Two figures face each other.]
Ed: "You knew all along, didn't you."
Sylph: "The sword chose you. Not them."

Panel 2: [Close-up on Ed's hand — trembling, gripping the hilt.]
Ed (internal): "If I pull it now... there's no going back."

Panel 3: [Wide shot — three enemies emerge from the treeline.]
Enemy captain: "Hand over the blade or we burn the village."

Panel 4: [Ed's eyes go cold. He smiles — wrong kind of smile.]
Narration box: "This was the moment Ed Rothtaylor stopped running."
"""

info("Sending narration test with your style prompt...")
info("(This takes 10–30 seconds on first run while the model loads into VRAM)")
print()

start = time.time()

try:
    response = client.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": NARRATION_SYSTEM_PROMPT},
            {"role": "user",   "content": f"Write the narration script for this manga chapter segment:\n\n{TEST_DIALOGUE}"}
        ]
    )
    elapsed = time.time() - start
    if hasattr(response, 'message'):
        script = response.message.content.strip()
    else:
        script = response['message']['content'].strip()

    ok(f"Script generated in {elapsed:.1f}s")
    print()
    print("─" * 60)
    print(f"{CYAN}GENERATED NARRATION SCRIPT:{RESET}")
    print("─" * 60)
    print(script)
    print("─" * 60)
    print()

except Exception as e:
    err(f"Narration generation failed: {e}")
    info("Try running again — sometimes the first cold load times out.")
    sys.exit(1)

# ── Result ────────────────────────────────────────────────────────────────────
print(f"{BOLD}Step 1 complete.{RESET}")
print()
print("  Checklist:")
print(f"  {GREEN}✓{RESET}  Ollama server running")
print(f"  {GREEN}✓{RESET}  Model downloaded and responding")
print(f"  {GREEN}✓{RESET}  Narration style prompt working")
print()
print(f"  {BOLD}How does the script quality look?{RESET}")
print(f"  If you want to tweak the style, edit {CYAN}NARRATION_SYSTEM_PROMPT{RESET} in config.py")
print(f"  Then rerun this test until you're happy with the output.")
print()
print(f"  When ready: tell me to proceed to {BOLD}Step 2 (OCR){RESET}")
print()
