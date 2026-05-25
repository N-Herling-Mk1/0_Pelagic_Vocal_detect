from pvrecorder import PvRecorder
import numpy as np
import whisper
import tempfile
import wave
import sys

DEVICE_INDEX = 0
RECORD_SECONDS = 4
SAMPLE_RATE = 16000
FRAME_LENGTH = 1280

# --- Load Whisper ---
print("[Whisper Test] Loading model (first run downloads ~140MB)...")
model = whisper.load_model("base")
print("[Whisper Test] Model loaded!\n")

# --- Record ---
print(f"[Whisper Test] Recording for {RECORD_SECONDS} seconds — say something!")
recorder = PvRecorder(frame_length=FRAME_LENGTH, device_index=DEVICE_INDEX)
recorder.start()

frames = []
total_frames = int(SAMPLE_RATE / FRAME_LENGTH * RECORD_SECONDS)
for i in range(total_frames):
    frame = recorder.read()
    frames.extend(frame)
    dots = "." * ((i % 3) + 1) + " " * (3 - (i % 3))
    sys.stdout.write(f"\r  ● recording{dots}")
    sys.stdout.flush()

recorder.stop()
recorder.delete()
print("\n[Whisper Test] Recording complete.\n")

# --- Save to temp WAV ---
audio_data = np.array(frames, dtype=np.int16)
tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
with wave.open(tmp.name, "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(SAMPLE_RATE)
    wf.writeframes(audio_data.tobytes())

# --- Transcribe ---
print("[Whisper Test] Transcribing...")
result = model.transcribe(tmp.name, fp16=False)
print(f"\n  >>> You said: \"{result['text'].strip()}\"\n")