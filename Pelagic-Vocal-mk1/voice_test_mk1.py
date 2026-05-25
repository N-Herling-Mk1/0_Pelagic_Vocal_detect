"""
Piper TTS Test — Pelagic-Vocal-mk1
"""
import wave
import tempfile
import os
import winsound

from piper.voice import PiperVoice

# ──────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "piper_models", "en", "en_US", "lessac", "medium",
    "en_US-lessac-medium.onnx"
)

# ──────────────────────────────────────────
#  SPEAK FUNCTION
# ──────────────────────────────────────────
def speak(text, voice):
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = tmp.name
    tmp.close()  # Close handle so wave can write
    with wave.open(tmp_path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(voice.config.sample_rate)
        voice.synthesize(text, wav_file)
    winsound.PlaySound(tmp_path, winsound.SND_FILENAME)
    try:
        os.unlink(tmp_path)
    except PermissionError:
        pass  # Windows will clean up temp files later

# ──────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────
def main():
    print()
    print("  ╔══════════════════════════════════════╗")
    print("  ║       PIPER TTS TEST                 ║")
    print("  ╚══════════════════════════════════════╝")
    print()

    if not os.path.exists(MODEL_PATH):
        print(f"  ✗ Model not found at: {MODEL_PATH}")
        return
    print(f"  ✓ Model found.")

    print(f"  Loading voice...")
    voice = PiperVoice.load(MODEL_PATH)
    print(f"  ✓ Voice loaded.\n")

    # Demo
    demos = [
        "Pelagic system online. All modules initialized.",
        "Voice synthesis operational. Ready for commands.",
    ]
    for i, text in enumerate(demos):
        print(f"  [{i+1}] \"{text}\"")
        speak(text, voice)
        print(f"      ✓ played\n")

    # Interactive
    print("  Type text to hear it. 'quit' to exit.\n")
    while True:
        text = input("  > ")
        if text.lower() in ("quit", "exit", "q"):
            break
        if text.strip():
            speak(text, voice)

    print("\n  Done.")

if __name__ == "__main__":
    main()
