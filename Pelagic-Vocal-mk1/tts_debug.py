import os
import wave
from piper.voice import PiperVoice

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "piper_models", "en", "en_US", "lessac", "medium",
    "en_US-lessac-medium.onnx"
)

print("Loading model...")
voice = PiperVoice.load(MODEL_PATH)
print(f"Sample rate: {voice.config.sample_rate}")

out_path = os.path.join(os.path.dirname(__file__), "test_output.wav")
print("Generating audio...")

with wave.open(out_path, "wb") as wav_file:
    voice.synthesize_wav("Hello. This is Pelagic. All systems online.", wav_file)

file_size = os.path.getsize(out_path)
print(f"WAV file size: {file_size} bytes")
print(f"Saved to: {out_path}")

print("Attempting playback...")
import winsound
winsound.PlaySound(out_path, winsound.SND_FILENAME)
print("Done.")
