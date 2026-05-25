from pvrecorder import PvRecorder
from openwakeword.model import Model
import numpy as np
import time
import sys

# --- Config ---
DEVICE_INDEX = 0
FRAME_LENGTH = 1280
THRESHOLD = 0.7
WAKE_WORD = "hey_jarvis"
DEBUG = True  # Set to False to hide live scores

# --- Init ---
print("[Pelagic-Vocal-mk1] Initializing...")
oww_model = Model(wakeword_models=[WAKE_WORD], inference_framework="onnx")
recorder = PvRecorder(frame_length=FRAME_LENGTH, device_index=DEVICE_INDEX)

# --- Listen ---
recorder.start()
print(f"[Pelagic-Vocal-mk1] Wake word: '{WAKE_WORD}'")
print(f"[Pelagic-Vocal-mk1] Threshold: {THRESHOLD}")
print("[Pelagic-Vocal-mk1] Ctrl+C to quit.\n")

try:
    dot_count = 0
    while True:
        frame = recorder.read()
        audio = np.array(frame, dtype=np.int16)

        energy = np.abs(audio).mean()
        prediction = oww_model.predict(audio)
        score = prediction[WAKE_WORD]

        if score > THRESHOLD:
            sys.stdout.write("\r" + " " * 80 + "\r")
            print(f"  >>> WAKE WORD DETECTED! (confidence: {score:.3f})")
            print(f"  >>> [PELAGIC ACTIVATED] — ready for command...\n")
            oww_model.reset()  # <-- Clear accumulated scores
            time.sleep(1.5)    # Longer cooldown
            dot_count = 0
        elif DEBUG:
            sys.stdout.write("\r" + " " * 80 + "\r")
            sys.stdout.write(f"  score: {score:.3f} | energy: {energy:.0f}")
            sys.stdout.flush()
        elif energy > 100:
            sys.stdout.write("\r" + " " * 80 + "\r")
            sys.stdout.write(f"  ~ audio picked up! (energy: {energy:.0f})")
            sys.stdout.flush()
            dot_count = 0
        else:
            dot_count = (dot_count + 1) % 4
            dots = "." * dot_count + " " * (3 - dot_count)
            sys.stdout.write(f"\r  ○ listening{dots}")
            sys.stdout.flush()

except KeyboardInterrupt:
    print("\n\n[Pelagic-Vocal-mk1] Shutting down...")

finally:
    recorder.stop()
    recorder.delete()
    print("[Pelagic-Vocal-mk1] Goodbye.")