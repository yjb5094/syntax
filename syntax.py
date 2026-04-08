#!/usr/bin/env python3
"""Willow Voice — hold Fn to dictate, text appears wherever your cursor is.
Uses mlx-whisper for fast Apple Silicon inference. Pastes text instantly."""

import sys
import os
import time
import threading
import warnings
import subprocess
import numpy as np
import sounddevice as sd
import Quartz
import objc
from AppKit import (
    NSApplication, NSWindow, NSView, NSColor, NSBezierPath,
    NSWindowStyleMaskBorderless, NSBackingStoreBuffered,
    NSFloatingWindowLevel, NSScreen, NSRunLoop, NSDate,
)
from Foundation import NSRect, NSPoint, NSSize

warnings.filterwarnings("ignore")

WHISPER_RATE = 16000  # Whisper expects 16kHz
FN_FLAG = 1 << 23  # NSEventModifierFlagFunction
DOT_SIZE = 16
DOT_MARGIN = 12
MLX_MODEL = "mlx-community/whisper-turbo"

# ── State ───────────────────────────────────────────────────────────────────
recording = False
audio_chunks = []
dot_window = None
dot_view = None
device_rate = None  # Mic's native sample rate


# ── Resample ────────────────────────────────────────────────────────────────
def resample_audio(audio, orig_rate, target_rate):
    """Resample audio from orig_rate to target_rate."""
    if orig_rate == target_rate:
        return audio
    ratio = target_rate / orig_rate
    n_samples = int(len(audio) * ratio)
    # Use numpy interp for fast linear resampling
    x_old = np.linspace(0, 1, len(audio))
    x_new = np.linspace(0, 1, n_samples)
    return np.interp(x_new, x_old, audio).astype(np.float32)


# ── Dot Overlay ─────────────────────────────────────────────────────────────
class DotView(NSView):
    def initWithFrame_(self, frame):
        self = objc.super(DotView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._color = NSColor.redColor()
        return self

    def drawRect_(self, rect):
        self._color.set()
        NSBezierPath.bezierPathWithOvalInRect_(self.bounds()).fill()

    def setDotColor_(self, color):
        self._color = color
        self.setNeedsDisplay_(True)


def create_dot_window():
    global dot_window, dot_view
    screen = NSScreen.mainScreen().frame()
    x = screen.size.width - DOT_SIZE - DOT_MARGIN
    y = screen.size.height - DOT_SIZE - DOT_MARGIN - 30

    dot_window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        NSRect(NSPoint(x, y), NSSize(DOT_SIZE, DOT_SIZE)),
        NSWindowStyleMaskBorderless,
        NSBackingStoreBuffered,
        False,
    )
    dot_window.setLevel_(NSFloatingWindowLevel + 1)
    dot_window.setOpaque_(False)
    dot_window.setBackgroundColor_(NSColor.clearColor())
    dot_window.setIgnoresMouseEvents_(True)
    dot_window.setCollectionBehavior_(1 << 0 | 1 << 4)

    dot_view = DotView.alloc().initWithFrame_(
        NSRect(NSPoint(0, 0), NSSize(DOT_SIZE, DOT_SIZE))
    )
    dot_window.setContentView_(dot_view)


def show_dot(color="red"):
    if dot_window is None:
        return
    c = {"red": NSColor.redColor(), "yellow": NSColor.yellowColor(), "green": NSColor.greenColor()}
    dot_view.performSelectorOnMainThread_withObject_waitUntilDone_('setDotColor:', c.get(color, NSColor.redColor()), False)
    dot_window.performSelectorOnMainThread_withObject_waitUntilDone_('orderFront:', None, False)


def hide_dot():
    if dot_window:
        dot_window.performSelectorOnMainThread_withObject_waitUntilDone_('orderOut:', None, False)


# ── Transcription ───────────────────────────────────────────────────────────
def transcribe(audio):
    """Transcribe audio using mlx-whisper (Apple Silicon optimized)."""
    import mlx_whisper
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=MLX_MODEL,
        language="en",
    )
    return result["text"].strip()


# ── Paste ───────────────────────────────────────────────────────────────────
def paste_text(text):
    """Paste text at cursor instantly via clipboard + Cmd+V."""
    old = subprocess.run(["pbpaste"], capture_output=True, text=True).stdout
    subprocess.run(["pbcopy"], input=text, text=True)
    time.sleep(0.05)
    # Use osascript for reliable Cmd+V into the frontmost app
    subprocess.run([
        "osascript", "-e",
        'tell application "System Events" to keystroke "v" using command down'
    ], capture_output=True)
    time.sleep(0.15)
    subprocess.run(["pbcopy"], input=old, text=True)


# ── Recording ───────────────────────────────────────────────────────────────
def on_recording_start():
    global recording, audio_chunks
    audio_chunks = []
    recording = True
    show_dot("red")
    print("\r\033[K  🎤 recording...", end="", flush=True)


def on_recording_stop():
    global recording
    recording = False

    if not audio_chunks:
        hide_dot()
        print("\r\033[K  (no audio)", flush=True)
        return

    audio = np.concatenate(audio_chunks, axis=0).flatten()

    # Resample from mic's native rate to 16kHz for Whisper
    if device_rate and device_rate != WHISPER_RATE:
        audio = resample_audio(audio, device_rate, WHISPER_RATE)

    if len(audio) < WHISPER_RATE * 0.3:
        hide_dot()
        print("\r\033[K  (too short)", flush=True)
        return

    # Skip if audio is too quiet (Whisper hallucinates on silence)
    rms = np.sqrt(np.mean(audio ** 2))
    print(f"\r\033[K  (rms={rms:.5f})", end="", flush=True)
    if rms < 0.0005:
        hide_dot()
        print(f"\r\033[K  (too quiet, rms={rms:.5f})", flush=True)
        return

    show_dot("yellow")
    print("\r\033[K  📝 transcribing...", end="", flush=True)

    t0 = time.time()
    raw_text = transcribe(audio)
    elapsed = time.time() - t0

    # Filter out common Whisper hallucinations on near-silence
    hallucinations = {
        "thank you", "thank you.", "thanks for watching",
        "thanks for watching.", "you", "the end", "bye",
        "thank you. thank you.", "thanks.", "thanks",
        "subscribe", "like and subscribe",
    }
    if raw_text.lower().strip().rstrip('.') in {h.rstrip('.') for h in hallucinations}:
        hide_dot()
        print(f"\r\033[K  (filtered hallucination: \"{raw_text}\")", flush=True)
        return

    if not raw_text or len(raw_text) < 2:
        hide_dot()
        print("\r\033[K  (nothing detected)", flush=True)
        return

    print(f"\r\033[K  ✓ \"{raw_text}\" ({elapsed:.1f}s)", flush=True)

    show_dot("green")
    paste_text(raw_text)
    hide_dot()


def audio_callback(indata, frames, time_info, status):
    if recording:
        audio_chunks.append(indata.copy())


# ── Fn Key Monitor ──────────────────────────────────────────────────────────
def start_fn_monitor():
    fn_held = False

    def callback(proxy, event_type, event, refcon):
        nonlocal fn_held
        flags = Quartz.CGEventGetFlags(event)
        fn_now = bool(flags & FN_FLAG)

        if fn_now and not fn_held:
            fn_held = True
            threading.Thread(target=on_recording_start, daemon=True).start()
        elif not fn_now and fn_held:
            fn_held = False
            threading.Thread(target=on_recording_stop, daemon=True).start()

        return event

    tap = Quartz.CGEventTapCreate(
        Quartz.kCGSessionEventTap,
        Quartz.kCGHeadInsertEventTap,
        Quartz.kCGEventTapOptionListenOnly,
        Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged),
        callback,
        None,
    )

    if tap is None:
        print("\n⚠️  Could not create event tap!")
        print("   System Settings → Privacy & Security → Accessibility")
        print("   → add your terminal app")
        sys.exit(1)

    source = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
    loop = Quartz.CFRunLoopGetCurrent()
    Quartz.CFRunLoopAddSource(loop, source, Quartz.kCFRunLoopCommonModes)
    Quartz.CGEventTapEnable(tap, True)
    Quartz.CFRunLoopRun()


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    global device_rate

    print("\n╔══════════════════════════════════════════╗")
    print("║      🌿 willow voice — dictation app      ║")
    print("╠══════════════════════════════════════════╣")
    print("║  hold Fn to speak, release to transcribe  ║")
    print("║  🔴 recording  🟡 transcribing             ║")
    print("║  ctrl+c to quit                           ║")
    print("╚══════════════════════════════════════════╝\n")

    # Warm up mlx-whisper
    print("  loading mlx-whisper turbo...", end=" ", flush=True)
    import mlx_whisper
    t0 = time.time()
    mlx_whisper.transcribe(np.zeros(WHISPER_RATE, dtype=np.float32), path_or_hf_repo=MLX_MODEL, language="en")
    print(f"done ({time.time()-t0:.1f}s)")

    # Find a real microphone (prefer MacBook Pro Mic, skip virtual devices)
    dev_info = None
    mic_index = None
    for i, d in enumerate(sd.query_devices()):
        if d['max_input_channels'] > 0 and 'MacBook' in d['name']:
            dev_info = d
            mic_index = i
            break
    if dev_info is None:
        # Fall back to any 48kHz mic, skip weird sample rates (virtual devices)
        for i, d in enumerate(sd.query_devices()):
            if d['max_input_channels'] > 0 and d['default_samplerate'] >= 44100:
                dev_info = d
                mic_index = i
                break
    if dev_info is None:
        dev_info = sd.query_devices(kind='input')
        mic_index = None

    device_rate = int(dev_info['default_samplerate'])
    print(f"  mic: {dev_info['name']} @ {device_rate}Hz")

    print("\n✅ ready — hold Fn to start dictating\n")

    # Init NSApplication
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(1)
    create_dot_window()

    # Audio stream at mic's native rate
    stream = sd.InputStream(
        device=mic_index, samplerate=device_rate, channels=1, dtype="float32",
        blocksize=int(device_rate * 0.1), callback=audio_callback,
    )
    stream.start()

    # Fn monitor on background thread
    threading.Thread(target=start_fn_monitor, daemon=True).start()

    try:
        while True:
            NSRunLoop.currentRunLoop().runUntilDate_(
                NSDate.dateWithTimeIntervalSinceNow_(0.1)
            )
    except KeyboardInterrupt:
        print("\n\n✌️ later")
    finally:
        stream.stop()
        stream.close()


if __name__ == "__main__":
    main()
