"""
╔══════════════════════════════════════════════════════════════╗
║                   PELAGIC-VOCAL-MK1                         ║
║         Wake Word Detection + Speech-to-Text                ║
║                                                              ║
║  Pipeline:                                                   ║
║    1. openWakeWord listens for "Hey Jarvis"                  ║
║    2. Whisper records & transcribes the command              ║
║    3. Fuzzy matcher resolves "Pelagic" aliases               ║
║    4. Command parser extracts the action                     ║
╚══════════════════════════════════════════════════════════════╝
"""

from pvrecorder import PvRecorder
from openwakeword.model import Model
from difflib import SequenceMatcher
import numpy as np
import whisper
import tempfile
import wave
import time
import sys

# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────
DEVICE_INDEX = 0              # [0] Microphone (USB PnP Audio Device)
FRAME_LENGTH = 1280           # openWakeWord expects 1280 samples
SAMPLE_RATE = 16000
WAKE_WORD = "hey_jarvis"
WAKE_THRESHOLD = 0.7          # Wake word confidence threshold
COMMAND_RECORD_SECONDS = 4    # How long to record after wake word
WHISPER_MODEL = "base"        # tiny | base | small | medium | large
DEBUG = False                 # Show live wake word scores

# ──────────────────────────────────────────────
#  PELAGIC FUZZY MATCHING
# ──────────────────────────────────────────────
PELAGIC_ALIASES = {
    "pelagic", "pallagic", "pellajic", "palagic", "pellagic",
    "pelajic", "pelagick", "pillajic", "pellagick", "plagic",
    "pallejic", "pellargic", "pelaggic", "pllagic", "pelargic",
    "pallagick", "peligic", "pulagic", "pelagik", "pellergic",
}

def is_pelagic(word, threshold=0.65):
    """Check if a word is a phonetic variant of 'Pelagic'."""
    cleaned = word.lower().strip(",.!?;:'\"")
    if cleaned in PELAGIC_ALIASES:
        return True
    return SequenceMatcher(None, cleaned, "pelagic").ratio() > threshold

def extract_command(text):
    """
    Strip the 'Pelagic' trigger word from the transcription
    and return the remaining command text.
    """
    words = text.strip().split()
    command_words = [w for w in words if not is_pelagic(w)]
    command = " ".join(command_words).strip(",.!? ")
    return command if command else None

# ──────────────────────────────────────────────
#  COMMAND HANDLER (extend this!)
# ──────────────────────────────────────────────
def handle_command(command):
    """
    Process the parsed command. Extend this with your own logic.
    """
    print(f"  ┌─────────────────────────────────────────")
    print(f"  │ COMMAND: \"{command}\"")
    print(f"  └─────────────────────────────────────────")

    cmd_lower = command.lower()

    # --- Example command handlers ---
    if "time" in cmd_lower:
        from datetime import datetime
        now = datetime.now().strftime("%I:%M %p")
        print(f"  ⏰ The time is {now}\n")

    elif "hello" in cmd_lower or "hi" in cmd_lower:
        print(f"  👋 Hello! Pelagic is online and listening.\n")

    elif "status" in cmd_lower:
        print(f"  ✅ All systems operational.\n")

    elif "stop" in cmd_lower or "quit" in cmd_lower or "exit" in cmd_lower:
        print(f"  🛑 Shutdown requested.\n")
        return "SHUTDOWN"

    else:
        print(f"  ❓ Command not recognized. (But I heard you!)\n")

    return None

# ──────────────────────────────────────────────
#  RECORD COMMAND AUDIO
# ──────────────────────────────────────────────
def record_command(recorder):
    """
    Record audio with silence detection.
    Stops when silence is detected after speech, or after max duration.
    """
    MAX_SECONDS = 6
    SILENCE_THRESHOLD = 80     # Energy below this = silence
    SILENCE_DURATION = 1.2     # Seconds of silence before stopping
    
    print("  🎤 Speak your command now...")

    frames = []
    max_frames = int(SAMPLE_RATE / FRAME_LENGTH * MAX_SECONDS)
    silence_frames = 0
    silence_limit = int(SAMPLE_RATE / FRAME_LENGTH * SILENCE_DURATION)
    heard_speech = False

    for i in range(max_frames):
        frame = recorder.read()
        frames.extend(frame)
        energy = np.abs(np.array(frame, dtype=np.int16)).mean()

        if energy > SILENCE_THRESHOLD:
            heard_speech = True
            silence_frames = 0
            sys.stdout.write(f"\r  🔴 recording... (energy: {energy:.0f})   ")
        else:
            silence_frames += 1
            sys.stdout.write(f"\r  ⚫ recording... (silence: {silence_frames}/{silence_limit})")
        sys.stdout.flush()

        # Stop if we heard speech and then got enough silence
        if heard_speech and silence_frames >= silence_limit:
            break

    print(f"\n  ✓ Recording complete ({len(frames)/SAMPLE_RATE:.1f}s captured).")
    return np.array(frames, dtype=np.int16)

# ──────────────────────────────────────────────
#  TRANSCRIBE WITH WHISPER
# ──────────────────────────────────────────────
def transcribe(audio_data, whisper_model):
    """Save audio to temp WAV and transcribe with Whisper."""
    print("  🔄 Transcribing...")

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_data.tobytes())

    result = whisper_model.transcribe(tmp.name, fp16=False)
    text = result["text"].strip()
    return text

# ──────────────────────────────────────────────
#  MAIN LOOP
# ──────────────────────────────────────────────
def main():
    print()
    print("  ╔══════════════════════════════════════╗")
    print("  ║        PELAGIC-VOCAL-MK1             ║")
    print("  ╠══════════════════════════════════════╣")
    print("  ║  Wake Word : hey_jarvis              ║")
    print("  ║  STT Engine: Whisper (base)          ║")
    print("  ║  Status    : Initializing...         ║")
    print("  ╚══════════════════════════════════════╝")
    print()

    # --- Load models ---
    print("  [1/2] Loading openWakeWord...")
    oww_model = Model(wakeword_models=[WAKE_WORD], inference_framework="onnx")

    print(f"  [2/2] Loading Whisper ({WHISPER_MODEL})...")
    whisper_model = whisper.load_model(WHISPER_MODEL)

    print("  ✓ All models loaded.\n")

    # --- Init recorder ---
    recorder = PvRecorder(frame_length=FRAME_LENGTH, device_index=DEVICE_INDEX)
    recorder.start()

    print("  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("  Say 'Hey Jarvis' to activate.")
    print("  Then speak your command.")
    print("  Ctrl+C to quit.")
    print("  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")

    try:
        dot_count = 0
        while True:
            frame = recorder.read()
            audio = np.array(frame, dtype=np.int16)
            energy = np.abs(audio).mean()

            prediction = oww_model.predict(audio)
            score = prediction[WAKE_WORD]

            # --- WAKE WORD DETECTED ---
            if score > WAKE_THRESHOLD:
                sys.stdout.write("\r" + " " * 80 + "\r")
                print(f"\n  >>> WAKE WORD DETECTED (confidence: {score:.3f})")
                oww_model.reset()
                time.sleep(0.3)  # Brief pause to avoid clipping

                # Step 1: Record command
                command_audio = record_command(recorder)

                # Step 2: Transcribe
                raw_text = transcribe(command_audio, whisper_model)
                print(f"  📝 Heard: \"{raw_text}\"")

                # Step 3: Extract command (strip Pelagic alias)
                command = extract_command(raw_text)

                if command:
                    # Step 4: Handle command
                    result = handle_command(command)
                    if result == "SHUTDOWN":
                        break
                else:
                    print("  ⚠ No command detected in speech.\n")

                print("  ○ Returning to listening mode...\n")
                dot_count = 0

            # --- DEBUG / UI ---
            elif DEBUG:
                sys.stdout.write("\r" + " " * 80 + "\r")
                sys.stdout.write(f"  score: {score:.3f} | energy: {energy:.0f}")
                sys.stdout.flush()
            elif energy > 100:
                sys.stdout.write("\r" + " " * 80 + "\r")
                sys.stdout.write(f"  ~ audio picked up (energy: {energy:.0f})")
                sys.stdout.flush()
                dot_count = 0
            else:
                dot_count = (dot_count + 1) % 4
                dots = "." * dot_count + " " * (3 - dot_count)
                sys.stdout.write(f"\r  ○ listening{dots}")
                sys.stdout.flush()

    except KeyboardInterrupt:
        pass

    print("\n\n  ╔══════════════════════════════════════╗")
    print("  ║     PELAGIC-VOCAL-MK1 — OFFLINE      ║")
    print("  ╚══════════════════════════════════════╝\n")

    recorder.stop()
    recorder.delete()

if __name__ == "__main__":
    main()