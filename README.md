# Pelagic-Vocal-mk1

Offline voice assistant pipeline: wake-word detection → speech-to-text → text-to-speech, all running locally with no cloud dependencies.

## Stack

- **Wake word**: [openWakeWord](https://github.com/dscripka/openWakeWord) — always-on, low-overhead keyword spotting
- **Speech-to-text**: [OpenAI Whisper](https://github.com/openai/whisper) — local transcription
- **Text-to-speech**: [Piper](https://github.com/rhasspy/piper) — fast neural TTS with downloadable voice models

## Requirements

- Python 3.11 (other 3.x may work but 3.11 is what this was built/tested on)
- Working microphone
- Windows, macOS, or Linux
- ~2–4 GB free disk for Python deps + Whisper + Piper voices

## Setup

Clone the repo and set up a virtual environment:

```bash
git clone https://github.com/N-Herling-Mk1/0_Pelagic_Vocal_detect.git
cd 0_Pelagic_Vocal_detect/Pelagic-Vocal-mk1
python -m venv venv
```

Activate the venv:

```bash
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Windows (cmd)
venv\Scripts\activate.bat

# macOS / Linux
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r ../requirements.txt
```

Download Piper voice models:

```bash
python download_voices.py
```

This populates `piper_models/` with the voices used by the main app. The folder is gitignored — voices are pulled fresh on each clone.

## Usage

Run the main pipeline:

```bash
python pelagic_vocal_mk1.py
```

The assistant will listen for the wake word, transcribe what follows with Whisper, and respond via Piper TTS.

## Project layout

```
Pelagic-Vocal-mk1/
├── pelagic_vocal_mk1.py    # main pipeline (entry point)
├── wake_listener.py        # openWakeWord integration
├── download_voices.py      # fetches Piper voice models
├── mic_test.py             # microphone sanity check
├── whisper_test.py         # standalone STT test
├── tts_debug.py            # standalone TTS test
├── voice_test_mk1.py       # voice pipeline smoke test
├── voice_compare.py        # A/B compare Piper voices
└── piper_models/           # downloaded voices (gitignored)
```

## Troubleshooting

- **No microphone detected**: run `python mic_test.py` to enumerate available devices.
- **Wake word not triggering**: check microphone gain and ambient noise; openWakeWord is sensitive to input level.
- **Piper voice missing**: re-run `python download_voices.py`.
- **Whisper slow on first run**: the model is downloaded and cached on first invocation; subsequent runs are faster.

## License

Personal project. No license declared yet.

## Author

Nathan Herling ([N-Herling-Mk1](https://github.com/N-Herling-Mk1))
