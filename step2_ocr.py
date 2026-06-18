"""
step2_ocr.py — Extract text from manhwa/manhua/manga English panels.

Uses EasyOCR with image preprocessing for better accuracy on stylized fonts:
  - Contrast enhancement
  - Speech bubble isolation
  - Adaptive thresholding

Output:
  - .temp/ocr/<chapter_name>.txt

Run:
    python step2_ocr.py --input "C:\Manga Voice\input\chapter_01"
"""

import os
import sys
import argparse
import zipfile
import json
import re
from pathlib import Path
from tqdm import tqdm
import numpy as np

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
    from config import SUPPORTED_IMAGE_FORMATS, TEMP_DIR
except ImportError:
    err("config.py not found. Run from C:\\Manga Voice\\")
    sys.exit(1)

OCR_TEMP_DIR = os.path.join(TEMP_DIR, "ocr")
os.makedirs(OCR_TEMP_DIR, exist_ok=True)

# ── Load EasyOCR ──────────────────────────────────────────────────────────────
def load_ocr_model():
    print(f"\n{BOLD}Loading OCR model...{RESET}")
    try:
        import easyocr
        import torch
        gpu = torch.cuda.is_available()
        reader = easyocr.Reader(['en'], gpu=gpu, verbose=False)
        ok(f"EasyOCR loaded — GPU: {'Yes' if gpu else 'No'}")
        return reader
    except ImportError:
        err("easyocr not installed. Run: python -m pip install easyocr")
        sys.exit(1)
    except Exception as e:
        err(f"Failed to load EasyOCR: {e}")
        sys.exit(1)

# ── Image preprocessing ───────────────────────────────────────────────────────
def preprocess_image(img_bgr):
    """
    Preprocess a manga panel for better OCR accuracy.

    Steps:
    1. Upscale small images (OCR works better on larger images)
    2. Convert to grayscale
    3. Enhance contrast with CLAHE
    4. Denoise
    5. Return both original color and preprocessed for OCR
    """
    import cv2

    h, w = img_bgr.shape[:2]

    # Upscale if too small
    scale = 1.0
    if w < 600:
        scale = 600 / w
        img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_CUBIC)

    # Grayscale
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # CLAHE — adaptive histogram equalization for contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Mild denoise
    denoised = cv2.fastNlMeansDenoising(enhanced, h=10)

    # Return color original (for EasyOCR), preprocessed, and upscale factor
    return img_bgr, denoised, scale

def extract_speech_bubble_regions(img_bgr, denoised):
    """
    Try to find white/light speech bubble regions.
    Returns list of cropped regions sorted top-to-bottom.
    Falls back to full image if no bubbles found.
    """
    import cv2

    h, w = img_bgr.shape[:2]

    # Threshold to find light speech bubble regions.
    # 180 (not 220) catches grey/lightly-shaded bubbles common in manhwa.
    # OTSU picks the natural foreground/background split if the image is bimodal.
    _, thresh_fixed = cv2.threshold(denoised, 180, 255, cv2.THRESH_BINARY)
    _, thresh_otsu  = cv2.threshold(denoised, 0,   255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # Union: keep any region that either method thinks is light
    thresh = cv2.bitwise_or(thresh_fixed, thresh_otsu)

    # Find contours of white regions
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    MIN_AREA = (h * w) * 0.005   # at least 0.5% of image
    MAX_AREA = (h * w) * 0.5     # at most 50% of image

    regions = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if MIN_AREA < area < MAX_AREA:
            x, y, rw, rh = cv2.boundingRect(cnt)
            # Must be somewhat square-ish (not a thin line)
            aspect = rw / max(rh, 1)
            if 0.2 < aspect < 5.0:
                # Add padding
                pad = 8
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(w, x + rw + pad)
                y2 = min(h, y + rh + pad)
                regions.append((y1, x1, y2, x2))  # sort by y

    # Sort top to bottom
    regions.sort(key=lambda r: r[0])

    return regions

# ── Input resolution ──────────────────────────────────────────────────────────
def get_images_from_folder(folder_path):
    folder = Path(folder_path)
    if not folder.exists():
        err(f"Folder not found: {folder_path}")
        sys.exit(1)

    images = []
    for fmt in SUPPORTED_IMAGE_FORMATS:
        images.extend(folder.glob(f"*{fmt}"))
        images.extend(folder.glob(f"*{fmt.upper()}"))

    def sort_key(p):
        digits = ''.join(filter(str.isdigit, p.stem))
        return int(digits) if digits else p.stem

    images = sorted(set(images), key=sort_key)
    if not images:
        err(f"No images found in {folder_path}")
        sys.exit(1)

    ok(f"Found {len(images)} panels")
    return images

def extract_cbz(cbz_path):
    cbz_path = Path(cbz_path)
    extract_to = Path(TEMP_DIR) / "extracted" / cbz_path.stem
    extract_to.mkdir(parents=True, exist_ok=True)
    info(f"Extracting {cbz_path.name}...")
    try:
        with zipfile.ZipFile(cbz_path, 'r') as z:
            z.extractall(extract_to)
        ok(f"Extracted to {extract_to}")
        return str(extract_to)
    except zipfile.BadZipFile:
        err(f"Could not open {cbz_path.name}")
        sys.exit(1)

def resolve_input(input_path):
    p = Path(input_path)
    if not p.exists():
        err(f"Input not found: {input_path}")
        sys.exit(1)
    if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_FORMATS:
        return [p], p.stem
    if p.is_file() and p.suffix.lower() in ['.cbz', '.zip']:
        folder = extract_cbz(p)
        return get_images_from_folder(folder), p.stem
    if p.is_file() and p.suffix.lower() == '.cbr':
        err("CBR not supported. Rename to .cbz and retry.")
        sys.exit(1)
    if p.is_dir():
        return get_images_from_folder(p), p.name
    err(f"Unsupported input: {p.suffix}")
    sys.exit(1)

# ── OCR core ──────────────────────────────────────────────────────────────────
def ocr_image(reader, image_path):
    """
    OCR a single panel with preprocessing.

    Strategy:
    1. Preprocess image for better contrast
    2. Try to find speech bubble regions
    3. Run EasyOCR on each region (better accuracy than full page)
    4. Fall back to full image if regions fail
    """
    import cv2

    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        warn(f"Could not read: {image_path.name}")
        return [], [], (0, 0)

    orig_h, orig_w = img_bgr.shape[:2]
    img_bgr, denoised, scale = preprocess_image(img_bgr)
    h, w = img_bgr.shape[:2]

    results = []

    # Try region-based OCR first
    regions = extract_speech_bubble_regions(img_bgr, denoised)

    if regions:
        for (y1, x1, y2, x2) in regions:
            crop = img_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            try:
                region_results = reader.readtext(crop, detail=1,
                                                 paragraph=False)
                # Sort by actual y position WITHIN the crop (bbox[0][1] = top-left y).
                # Without this, multi-line bubbles come out in EasyOCR's arbitrary order
                # and all get stamped with y1 (region top), so clean_results can't sort them.
                region_results = sorted(region_results, key=lambda r: r[0][0][1])
                for (bbox, text, conf) in region_results:
                    text = text.strip()
                    if text and conf > 0.25 and len(text) > 1:
                        # y_pos = region top + text top within crop → absolute panel position
                        y_pos = y1 + bbox[0][1]
                        results.append((text, conf, y_pos))
            except:
                continue

    # Fall back to full image if regions gave nothing
    if not results:
        try:
            full_results = reader.readtext(str(image_path), detail=1,
                                           paragraph=False)
            full_sorted  = sorted(full_results, key=lambda r: r[0][0][1])
            for (bbox, text, conf) in full_sorted:
                text = text.strip()
                if text and conf > 0.3 and len(text) > 1:
                    y_pos = bbox[0][1]
                    results.append((text, conf, y_pos))
        except Exception as e:
            warn(f"Full image OCR failed on {image_path.name}: {e}")

    # Convert regions from (y1,x1,y2,x2) to {x,y,w,h} dicts for zoom module.
    # Divide by scale so coords map to the ORIGINAL file dimensions on disk —
    # step5b_zoom.py loads the original file, not the upscaled version.
    # NOTE: if region detection failed and we fell back to full-image OCR,
    # regions is empty → bubble_coords is [] → zoom module will centre-zoom
    # this panel, which is the correct safe fallback.
    bubble_coords = [
        {
            "x": int(x1 / scale), "y": int(y1 / scale),
            "w": int((x2 - x1) / scale), "h": int((y2 - y1) / scale)
        }
        for (y1, x1, y2, x2) in regions
    ]

    # Report original file dimensions — zoom module works on original files
    return results, bubble_coords, (orig_w, orig_h)

# ── Text cleaning ─────────────────────────────────────────────────────────────
NOISE_PATTERNS = [
    # ── Generic scan/scanlation site patterns ─────────────────────────────────
    # Catches ANY domain, not just hardcoded names like asurascans/dragonink
    r'\.(com|net|org|io|gg|cc|xyz|me|co)\b',
    r'read\s*(at|on|manga|manhwa|manhua)',
    r'fastest\s*releases?',
    r'scan(s|lation|lations|s\.)',
    r'translate[ds]?\s*by',
    r'©|copyright|\(c\)',
    r'discord\.gg',
    r'patreon\.com',
    r'subscribe\s*(to|now|here)?',
    r'follow\s*us',
    r'support\s*(us|the\s*team)',
    # ── Watermark / credits noise ─────────────────────────────────────────────
    r'^\(.*\)$',
    r'\bcast\b|art\s*work|artwork|adaptation',
    r'editor|translator|cleaner|typeset',
    # ── OCR garbage / pure sound effects ─────────────────────────────────────
    r'^(huff|growl|blugh|blech|phew|grunt|ugh|yok|grolz|blugl|dlech|sfx)[\._!\s]*$',
    # ── Numeric / symbolic junk ───────────────────────────────────────────────
    r'^\d+$',
    r'^[~@#\*\-\_\.\,\|\!\?]+$',
    # ── Single/double char OCR fragments ────────────────────────────────────
    r'^[a-zA-Z]{1,2}$',
]

def clean_results(results):
    seen  = set()
    lines = []

    for text, conf, y_pos in sorted(results, key=lambda r: r[2]):
        text_lower = text.lower().strip()

        is_noise = any(re.search(p, text_lower) for p in NOISE_PATTERNS)
        if is_noise: continue
        if len(text) <= 1: continue
        if not any(c.isalpha() for c in text): continue

        key = text_lower.replace(" ", "")
        if key in seen: continue
        seen.add(key)

        lines.append(text.strip())

    return "\n".join(lines)

# ── Main pipeline ─────────────────────────────────────────────────────────────
def ocr_chapter(input_path, output_name=None):
    print(f"\n{BOLD}MangaVoice — Step 2: OCR{RESET}")
    print(f"Engine: EasyOCR + preprocessing\n")

    images, chapter_name = resolve_input(input_path)
    if output_name:
        chapter_name = output_name

    info(f"Chapter: {chapter_name}")
    info(f"Panels:  {len(images)}")

    reader = load_ocr_model()

    print(f"\n{BOLD}Processing panels...{RESET}")
    all_blocks  = []
    panels_data = []   # structured data for JSON manifest
    skipped     = 0

    for idx, img_path in enumerate(tqdm(images, desc="  OCR", unit="panel"), 1):
        results, bubble_coords, panel_size = ocr_image(reader, img_path)
        cleaned = clean_results(results)
        panel_id = f"panel_{idx:04d}"

        if cleaned.strip():
            all_blocks.append(f"[Panel: {img_path.name}]")
            all_blocks.append(cleaned)
            all_blocks.append("")
            panels_data.append({
                "panel_id":     panel_id,
                "chapter_id":   chapter_name,   # required by step3 multi-chapter grouping
                "filename":     img_path.name,
                "has_text":     True,
                "ocr_text":     cleaned,
                "bubble_coords": bubble_coords, # [{x,y,w,h}] for each speech bubble
                "panel_size":   {"w": panel_size[0], "h": panel_size[1]}
            })
        else:
            all_blocks.append(f"[Panel: {img_path.name}] — no text (action panel)")
            all_blocks.append("")
            skipped += 1
            panels_data.append({
                "panel_id":     panel_id,
                "chapter_id":   chapter_name,   # required by step3 multi-chapter grouping
                "filename":     img_path.name,
                "has_text":     False,
                "ocr_text":     "",
                "bubble_coords": [],            # empty — action panel, Qwen2-VL handles zoom
                "panel_size":   {"w": panel_size[0], "h": panel_size[1]}
            })

    output_file = os.path.join(OCR_TEMP_DIR, f"{chapter_name}.txt")
    header = (
        f"# MangaVoice OCR Output\n"
        f"# Chapter: {chapter_name}\n"
        f"# Total panels: {len(images)}\n"
        f"# Text panels: {len(images) - skipped}\n"
        f"# Action panels: {skipped}\n\n"
    )

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(header)
        f.write("\n".join(all_blocks))

    # Save structured JSON manifest (used by Step 3 for panel-level narration)
    manifest = {
        "chapter":       chapter_name,
        "total_panels":  len(images),
        "text_panels":   len(images) - skipped,
        "action_panels": skipped,
        "panels":        panels_data
    }
    manifest_file = os.path.join(OCR_TEMP_DIR, f"{chapter_name}_manifest.json")
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print()
    ok(f"Panels processed: {len(images)}")
    ok(f"Panels with text: {len(images) - skipped}")
    if skipped:
        info(f"Action panels: {skipped} (normal)")

    print()
    print(f"  {BOLD}Preview:{RESET}")
    print("  " + "─" * 55)
    for line in "\n".join(all_blocks[:20]).split("\n"):
        print(f"  {line}")
    print("  " + "─" * 55)
    print()
    ok(f"Saved: {output_file}")
    ok(f"Manifest: {manifest_file}")
    print()
    print(f"  {BOLD}Step 2 complete.{RESET}")
    print(f"  When ready: proceed to {BOLD}Step 3{RESET}")
    print()

    return output_file

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MangaVoice Step 2 — OCR with preprocessing"
    )
    parser.add_argument("--input", "-i", required=True)
    parser.add_argument("--name",  "-n", default=None)
    args = parser.parse_args()
    ocr_chapter(args.input, args.name)
