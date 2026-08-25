"""
ADD NEW SONGS & RETRAIN — Run this whenever you add new audio files.

Usage:
    python add_songs_and_retrain.py

What it does:
    1. Scans ALL subfolders in Data/genres_original/ for audio files
    2. Shows you what's new / what will be indexed
    3. Retrains the FAISS fingerprint database
    4. Done! Restart app.py to use the updated database.

Supported formats: .wav  .mp3  .flac  .ogg  .m4a
"""

import os
import sys
import glob
import subprocess
import time

# ── Paths ─────────────────────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))   # project root
DATA_DIR     = os.path.join(_THIS_DIR, 'Data', 'genres_original')
MODELS_DIR   = os.path.join(_THIS_DIR, 'models')
TRAIN_SCRIPT = os.path.join(MODELS_DIR, 'train_dl.py')

SUPPORTED_FORMATS = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']

# ── Step 1: Scan and report all audio files ───────────────────────────────────
print("=" * 65)
print("  AUDIO FINGERPRINTING — Add Songs & Retrain")
print("=" * 65)
print(f"\n Scanning: {DATA_DIR}\n")

if not os.path.isdir(DATA_DIR):
    print(f"ERROR: Data directory not found:\n  {DATA_DIR}")
    sys.exit(1)

all_files   = []
genre_counts = {}

for root, dirs, files in os.walk(DATA_DIR):
    genre = os.path.relpath(root, DATA_DIR).replace("\\", "/")
    if genre == ".":
        genre = "(root)"
    audio_files = [f for f in files if os.path.splitext(f)[1].lower() in SUPPORTED_FORMATS]
    if audio_files:
        genre_counts[genre] = len(audio_files)
        for f in audio_files:
            all_files.append(os.path.join(root, f))

if not all_files:
    print("  No audio files found!")
    print(f"  Add your MP3/WAV files to subfolders inside:\n  {DATA_DIR}")
    sys.exit(1)

print("  Files found by folder:")
print("  " + "-" * 50)
for genre, count in sorted(genre_counts.items()):
    bar = "█" * min(count, 40)
    print(f"  {genre:<25} {count:>4} files  {bar}")
print("  " + "-" * 50)
print(f"\n  TOTAL: {len(all_files)} audio files will be indexed")

# Break down by format
fmt_counts = {}
for f in all_files:
    ext = os.path.splitext(f)[1].lower()
    fmt_counts[ext] = fmt_counts.get(ext, 0) + 1
print("\n  Format breakdown:")
for fmt, cnt in sorted(fmt_counts.items()):
    print(f"    {fmt:<8} {cnt} files")

# ── Step 2: Confirm ───────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  Ready to retrain the FAISS fingerprint database.")
print("  This will make ALL the above songs recognizable.")
print("  Training takes ~2-5 minutes depending on file count.")
print("=" * 65)

answer = input("\n  Proceed with retraining? [Y/n]: ").strip().lower()
if answer == 'n':
    print("\n  Retraining cancelled. No changes made.")
    sys.exit(0)

# ── Step 3: Run training ──────────────────────────────────────────────────────
print("\n  Starting training...\n")
start = time.time()

result = subprocess.run(
    [sys.executable, TRAIN_SCRIPT],
    cwd=MODELS_DIR
)

elapsed = time.time() - start

print("\n" + "=" * 65)
if result.returncode == 0:
    print(f"  SUCCESS! Training completed in {elapsed:.0f} seconds.")
    print(f"\n  {len(all_files)} songs are now in the fingerprint database.")
    print("\n  Next step:")
    print("    Restart app.py to load the updated database:")
    print("    > python app.py")
    print("\n  Then upload any of these songs through the web app")
    print("  and they will be recognized with high confidence!")
else:
    print(f"  ERROR: Training failed (exit code {result.returncode})")
    print("  Check the error messages above for details.")
print("=" * 65)
