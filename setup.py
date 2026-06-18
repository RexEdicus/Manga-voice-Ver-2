import subprocess
import sys
import os
import platform

# Load LLM_MODEL from config so setup always targets the right model.
# Falls back to a safe default if config.py isn't present yet.
try:
    from config import LLM_MODEL, VISION_MODEL
except ImportError:
    LLM_MODEL    = "qwen2.5:14b"  # default; matches config.py
    VISION_MODEL = "qwen2-vl"     # default; matches config.py
 
# ── Color helpers ────────────────────────────────────────────────────────────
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
def header(msg):print(f"\n{BOLD}{msg}{RESET}")
 
# ── 1. Python version ─────────────────────────────────────────────────────────
header("Step 1 — Python version")
major, minor = sys.version_info.major, sys.version_info.minor
if major == 3 and minor >= 9:
    ok(f"Python {major}.{minor} detected")
else:
    err(f"Python 3.9+ required. You have {major}.{minor}.")
    err("Download from https://python.org and rerun.")
    sys.exit(1)
 
# ── 2. GPU / CUDA check ───────────────────────────────────────────────────────
header("Step 2 — GPU / CUDA")
try:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        gpu_info = result.stdout.strip()
        ok(f"GPU found: {gpu_info}")
        ok("CUDA available — LLM and TTS will run accelerated")
    else:
        warn("nvidia-smi not found or no GPU. Will fall back to CPU.")
        warn("Inference will be slower but will still work.")
except FileNotFoundError:
    warn("nvidia-smi not found. Make sure NVIDIA drivers are installed.")
    warn("If you have the RTX 5050, reinstall NVIDIA drivers from NVIDIA's site.")
 
# ── 3. Ollama check ──────────────────────────────────────────────────────────
header("Step 3 — Ollama (local LLM server)")
 
def check_ollama_running():
    try:
        import urllib.request
        urllib.request.urlopen("http://localhost:11434", timeout=3)
        return True
    except:
        return False
 
def check_ollama_installed():
    result = subprocess.run(["ollama", "--version"], capture_output=True, text=True)
    return result.returncode == 0
 
if check_ollama_installed():
    ok("Ollama is installed")
    if check_ollama_running():
        ok("Ollama server is running")
    else:
        warn("Ollama installed but not running.")
        info("Start it by running: ollama serve")
        info("(Run this in a separate terminal and leave it open)")
else:
    err("Ollama is NOT installed.")
    print()
    print("  Install instructions:")
    print("  ─────────────────────────────────────────────────────────")
    if platform.system() == "Windows":
        print("  1. Go to https://ollama.com/download")
        print("  2. Download the Windows installer (.exe)")
        print("  3. Run the installer — it sets up everything including the server")
        print("  4. After install, Ollama runs automatically in the system tray")
    elif platform.system() == "Linux":
        print("  Run: curl -fsSL https://ollama.com/install.sh | sh")
        print("  Then: ollama serve   (in a separate terminal)")
    else:
        print("  Go to https://ollama.com and follow the install guide for your OS")
    print("  ─────────────────────────────────────────────────────────")
    print()
    warn("After installing, rerun this setup script.")
 
# ── 4. Pull LLM model ────────────────────────────────────────────────────────
header("Step 4 — LLM model")
 
if check_ollama_installed() and check_ollama_running():
    # Check if model is already pulled
    result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
    if any(LLM_MODEL.split(":")[0] in m for m in result.stdout.split("\n")):
        ok(f"{LLM_MODEL} model already downloaded")
    else:
        info(f"Pulling {LLM_MODEL} model (may be several GB — only happens once)...")
        info("This takes a few minutes on first run.")
        print()
        pull = subprocess.run(["ollama", "pull", LLM_MODEL])
        if pull.returncode == 0:
            ok(f"{LLM_MODEL} downloaded successfully")
        else:
            err(f"Failed to pull {LLM_MODEL}. Check your internet connection.")
else:
    warn("Skipping model pull — Ollama not running yet")
    info(f"After starting Ollama, run: ollama pull {LLM_MODEL}")
 

# ── 4b. Pull vision model (Qwen2-VL for step5b zoom) ──────────────────────
header("Step 4b — Vision model (Qwen2-VL for zoom)")
 
if check_ollama_installed() and check_ollama_running():
    result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
    if any(VISION_MODEL.split(":")[0] in m for m in result.stdout.split("\n")):
        ok(f"{VISION_MODEL} already downloaded")
    else:
        info(f"Pulling {VISION_MODEL} (vision model for action panel zoom)...")
        info("This is ~4-8 GB. Only happens once.")
        print()
        pull = subprocess.run(["ollama", "pull", VISION_MODEL])
        if pull.returncode == 0:
            ok(f"{VISION_MODEL} downloaded successfully")
        else:
            warn(f"Failed to pull {VISION_MODEL}.")
            warn("Action panels will use centre-zoom fallback until you pull it manually.")
            info(f"Pull manually later: ollama pull {VISION_MODEL}")
else:
    warn("Skipping vision model pull — Ollama not running yet")
    info(f"After starting Ollama, run: ollama pull {VISION_MODEL}")
 
# ── 5. FFmpeg check ──────────────────────────────────────────────────────────
header("Step 5 — FFmpeg (video assembly)")
 
result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
if result.returncode == 0:
    version_line = result.stdout.split("\n")[0]
    ok(f"FFmpeg found: {version_line[:50]}")
else:
    err("FFmpeg not found.")
    print()
    print("  Install FFmpeg:")
    print("  ─────────────────────────────────────────────────────────")
    if platform.system() == "Windows":
        print("  Option A (easiest): Install via winget:")
        print("    winget install ffmpeg")
        print()
        print("  Option B (manual):")
        print("    1. Go to https://ffmpeg.org/download.html")
        print("    2. Download the Windows build")
        print("    3. Extract and add the bin/ folder to your PATH")
    elif platform.system() == "Linux":
        print("    sudo apt install ffmpeg     # Ubuntu/Debian")
        print("    sudo dnf install ffmpeg     # Fedora")
    print("  ─────────────────────────────────────────────────────────")
 
# ── 6. Python dependencies ───────────────────────────────────────────────────
header("Step 6 — Python dependencies")
 
info("Installing from requirements.txt...")
print()
result = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "--quiet"],
    capture_output=False  # show pip output
)
if result.returncode == 0:
    ok("All Python packages installed")
else:
    err("Some packages failed to install. Check the output above.")
    info("You can try installing manually: pip install <package_name>")
 
# ── Summary ──────────────────────────────────────────────────────────────────
header("Setup Summary")
print()
print(f"  {BOLD}Next steps:{RESET}")
print(f"  1. Make sure Ollama is running: {CYAN}ollama serve{RESET}  (keep it open in a terminal)")
print(f"  2. Run the LLM test:            {CYAN}python step1_test.py{RESET}")
print()
print(f"  Once step1_test.py passes, come back and we'll build Step 2 (OCR).")
print()
print(f"  {BOLD}New in this version:{RESET}")
print(f"    Step 5b (zoom) uses Qwen2-VL for intelligent panel zoom.")
print(f"    If {CYAN}qwen2-vl{RESET} pull failed above, run manually: {CYAN}ollama pull qwen2-vl{RESET}")
print(f"    Without it, action panels fall back to centre-zoom automatically.")
print()