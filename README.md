# MangaVoice — Local Manga Recap Pipeline

Zero API cost. Fully local. Built for YouTube narration channels.

## Hardware (your setup)
- GPU: RTX 5050 (CUDA accelerated)
- CPU: Ryzen 7 (fallback)
- RAM: 16GB

## Project Structure
```
mangavoice/
├── README.md
├── requirements.txt
├── setup.py              ← run this first, once
├── config.py             ← all settings in one place
├── step1_test.py         ← verify LLM works (today)
├── step2_ocr.py          ← extract text from panels
├── step3_script.py       ← generate narration script
├── step4_tts.py          ← generate voiceover audio
├── step5_video.py        ← assemble final video
├── step6_subtitles.py    ← generate SRT/ASS subtitles
└── pipeline.py           ← run the full chain end-to-end
```

## Build Steps
| Step | Script | What it does |
|------|--------|--------------|
| 1 | `step1_test.py` | Install Ollama, pull LLM, verify inference |
| 2 | `step2_ocr.py` | Extract dialogue from manga panel images |
| 3 | `step3_script.py` | Generate cinematic narration from dialogue |
| 4 | `step4_tts.py` | Convert script to voiceover WAV |
| 5 | `step5_video.py` | Combine panels + audio into MP4 + FCPXML |
| 6 | `step6_subtitles.py` | Generate SRT, ASS subtitles and inject into FCPXML |
| full | `pipeline.py` | One command, full pipeline |

## Quick Start (after all steps done)
```bash
python pipeline.py --input ./chapters/chapter_01 --name EP01
```
