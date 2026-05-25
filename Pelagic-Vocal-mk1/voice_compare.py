import wave
import os
import glob
import winsound
from piper.voice import PiperVoice

MODEL_DIR = os.path.join(os.path.dirname(__file__), "piper_models")
TEXT = "Pelagic system online. Awaiting your command. How may I assist you today?"

# Find all .onnx files (skip json)
models = sorted(glob.glob(os.path.join(MODEL_DIR, "**", "*.onnx"), recursive=True))
models = [m for m in models if not m.endswith(".onnx.json")]

print(f"\n  Found {len(models)} voices.\n")
print("  ─────────────────────────────────────")

out_path = os.path.join(MODEL_DIR, "_compare_test.wav")
favorites = []

for i, model_path in enumerate(models):
    name = os.path.basename(model_path).replace(".onnx", "")
    print(f"\n  [{i+1}/{len(models)}] {name}")

    try:
        voice = PiperVoice.load(model_path)
        with wave.open(out_path, "wb") as wf:
            voice.synthesize_wav(TEXT, wf)
        winsound.PlaySound(out_path, winsound.SND_FILENAME)

        rating = input("    Rate (1-5, or 's' to skip): ").strip()
        if rating.isdigit():
            favorites.append((name, int(rating)))
    except Exception as e:
        print(f"    ✗ Error: {e}")

# Show rankings
if favorites:
    print("\n  ═══════════════════════════════════════")
    print("  YOUR RANKINGS:")
    print("  ═══════════════════════════════════════")
    for name, score in sorted(favorites, key=lambda x: -x[1]):
        stars = "★" * score + "☆" * (5 - score)
        print(f"    {stars}  {name}")

print("\n  Done!")
