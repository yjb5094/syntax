# syntax

Hold Fn to speak, release to transcribe. Text appears wherever your cursor is.

Runs locally on Apple Silicon using mlx-whisper. No API keys, no internet needed after first run.

## Requirements

- macOS (Apple Silicon — M1/M2/M3)
- Python 3.10+

## Setup

```bash
# Clone or download this folder, then:
cd syntax

# Install dependencies
pip3 install mlx-whisper sounddevice numpy pyobjc-framework-Cocoa pyobjc-framework-Quartz

# Run
python3 syntax.py
```

On first run it'll download the Whisper model (~400MB). After that it's fully offline.

## Permissions

macOS will ask for two things:

1. **Microphone access** — so it can hear you
2. **Accessibility access** — so it can detect the Fn key and paste text

Go to System Settings → Privacy & Security → add your terminal app (Terminal, iTerm2, etc.) to both Microphone and Accessibility.

## Usage

1. Run `python3 syntax.py`
2. Click into any text field (Notes, Slack, VS Code, browser, whatever)
3. Hold **Fn** and speak
4. Release **Fn** — text appears at your cursor

The dot in the top-right corner shows status:
- 🔴 Recording
- 🟡 Transcribing
- 🟢 Pasting

Ctrl+C to quit.
