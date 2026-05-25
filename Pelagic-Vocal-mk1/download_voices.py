from huggingface_hub import hf_hub_download
import os

model_dir = os.path.join(os.path.dirname(__file__), "piper_models")

voices = [
    # US English
    "en/en_US/amy/medium/en_US-amy-medium",
    "en/en_US/danny/low/en_US-danny-low",
    "en/en_US/joe/medium/en_US-joe-medium",
    "en/en_US/john/medium/en_US-john-medium",
    "en/en_US/kathleen/low/en_US-kathleen-low",
    "en/en_US/kristin/medium/en_US-kristin-medium",
    "en/en_US/kusal/medium/en_US-kusal-medium",
    "en/en_US/bryce/medium/en_US-bryce-medium",
    "en/en_US/hfc_female/medium/en_US-hfc_female-medium",
    "en/en_US/hfc_male/medium/en_US-hfc_male-medium",
    # British English
    "en/en_GB/alan/medium/en_GB-alan-medium",
    "en/en_GB/alba/medium/en_GB-alba-medium",
    "en/en_GB/aru/medium/en_GB-aru-medium",
    "en/en_GB/cori/medium/en_GB-cori-medium",
    "en/en_GB/jenny_dioco/medium/en_GB-jenny_dioco-medium",
    "en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium",
]

for v in voices:
    name = v.split("/")[-1]
    print(f"Downloading {name}...")
    try:
        hf_hub_download(repo_id="rhasspy/piper-voices",
                        filename=f"{v}.onnx", local_dir=model_dir)
        hf_hub_download(repo_id="rhasspy/piper-voices",
                        filename=f"{v}.onnx.json", local_dir=model_dir)
        print(f"  ✓ {name}")
    except Exception as e:
        print(f"  ✗ {name} failed: {e}")

print("\nDone!")
