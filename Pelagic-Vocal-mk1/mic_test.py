from pvrecorder import PvRecorder

# List available audio devices
devices = PvRecorder.get_available_devices()
print("Available microphones:")
for i, device in enumerate(devices):
    print(f"  [{i}] {device}")

# Quick capture test (default mic)
recorder = PvRecorder(frame_length=512, device_index=-1)
recorder.start()
print("\nListening for 3 seconds... speak into your mic!")

import time
frames_captured = 0
start = time.time()
while time.time() - start < 3:
    frame = recorder.read()
    frames_captured += 1

recorder.stop()
recorder.delete()
print(f"Captured {frames_captured} frames. Mic is working!")