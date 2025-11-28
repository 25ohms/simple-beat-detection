#!/usr/bin/env python3
"""Realtime beat detection service that exposes state via stdout and HTTP."""
from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Deque, Dict, Optional

import numpy as np
import sounddevice as sd
import librosa


@dataclass
class AudioSettings:
    """Container for runtime audio configuration values."""

    sample_rate: int
    block_size: int
    window_seconds: float


class RollingAudioBuffer:
    """Thread-safe rolling buffer that keeps the latest N seconds of audio."""

    def __init__(self, sample_rate: int, window_seconds: float) -> None:
        self.sample_rate = sample_rate
        self.window_seconds = window_seconds
        self.max_samples = int(sample_rate * window_seconds)
        self._chunks: Deque[np.ndarray] = deque()
        self._sample_count = 0
        self._lock = threading.Lock()

    def add_chunk(self, chunk: np.ndarray) -> None:
        if chunk.size == 0:
            return
        with self._lock:
            self._chunks.append(chunk)
            self._sample_count += len(chunk)
            self._trim()

    def _trim(self) -> None:
        while self._sample_count > self.max_samples and self._chunks:
            overflow = self._sample_count - self.max_samples
            first = self._chunks[0]
            if len(first) <= overflow:
                self._chunks.popleft()
                self._sample_count -= len(first)
            else:
                self._chunks[0] = first[overflow:]
                self._sample_count -= overflow

    def get_audio(self) -> np.ndarray:
        with self._lock:
            if not self._chunks:
                return np.array([], dtype=np.float32)
            return np.concatenate(list(self._chunks))


class StateRequestHandler(BaseHTTPRequestHandler):
    """Simple handler that returns the latest audio analysis state."""

    service: "RealtimeBeatService" = None  # type: ignore
    ui_document: bytes = b""

    def do_GET(self) -> None:  # noqa: D401
        route = self.path.split("?", 1)[0].rstrip("/") or "/"
        if route == "/state":
            state = self.service.get_state()  # type: ignore[attr-defined]
            payload = json.dumps(state, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif route in {"/", "/ui", "/index.html"}:
            service = self.service  # type: ignore[attr-defined]
            if not getattr(service, "ui_enabled", True):
                self.send_error(404, "UI disabled on the server (--disable-ui)")
                return
            if not self.ui_document:
                self.send_error(404, "UI not available")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(self.ui_document)))
            self.end_headers()
            self.wfile.write(self.ui_document)
        else:
            self.send_error(404, "Unknown endpoint. Try /state or /ui")

    def log_message(self, format: str, *args) -> None:  # noqa: D401
        # Silence default stdout logging so the JSON stream stays clean.
        return


class RealtimeBeatService:
    """Manages audio capture, analysis, and JSON state exposure."""

    def __init__(
        self,
        device: Optional[str],
        settings: AudioSettings,
        http_host: str,
        http_port: Optional[int],
        stdout_updates: bool,
        analysis_interval: float,
        silence_threshold: float,
        ui_enabled: bool,
    ) -> None:
        self.device = device
        self.settings = settings
        self.http_host = http_host
        self.http_port = http_port
        self.stdout_updates = stdout_updates
        self.analysis_interval = analysis_interval
        self.silence_threshold = silence_threshold
        self.ui_enabled = ui_enabled

        self.buffer = RollingAudioBuffer(settings.sample_rate, settings.window_seconds)
        self.state_lock = threading.Lock()
        self._state: Dict[str, object] = {
            "message": "initializing",
            "sample_rate": settings.sample_rate,
            "buffer_duration_seconds": settings.window_seconds,
            "songActive": False,
            "content_type": {"label": "general", "confidence": 1.0},
        }
        self._last_section = "unknown"
        self._stop_event = threading.Event()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._analysis_thread: Optional[threading.Thread] = None
        self._stream: Optional[sd.InputStream] = None
        self._last_status: Optional[str] = None
        self._device_info: Optional[dict] = None

    # ------------------------------------------------------------------
    def start(self) -> None:
        device_info = self._resolve_device()
        self._device_info = device_info
        self._log_start(device_info)
        self._install_signal_handlers()
        self._stream = sd.InputStream(
            callback=self._audio_callback,
            channels=1,
            samplerate=self.settings.sample_rate,
            blocksize=self.settings.block_size,
            device=self.device,
        )
        self._stream.start()
        self._analysis_thread = threading.Thread(target=self._analysis_loop, daemon=True)
        self._analysis_thread.start()
        if self.http_port:
            StateRequestHandler.service = self
            StateRequestHandler.ui_document = self._load_ui_document() if self.ui_enabled else b""
            self._httpd = ThreadingHTTPServer((self.http_host, int(self.http_port)), StateRequestHandler)
            threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
            if self.ui_enabled:
                ui_msg = "UI available at /ui" if StateRequestHandler.ui_document else "UI assets missing (ui/index.html)"
            else:
                ui_msg = "UI disabled (--disable-ui)"
            print(f"HTTP endpoint listening at http://{self.http_host}:{self.http_port}/state ({ui_msg})")
        try:
            while not self._stop_event.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nStopping service...")
            self.stop()

    def stop(self) -> None:
        self._stop_event.set()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
        if self._httpd is not None:
            self._httpd.shutdown()
        if self._analysis_thread is not None:
            self._analysis_thread.join(timeout=2)

    # ------------------------------------------------------------------
    def get_state(self) -> Dict[str, object]:
        with self.state_lock:
            return dict(self._state)

    # ------------------------------------------------------------------
    def _audio_callback(self, indata, frames, time_info, status) -> None:  # noqa: D401
        if status:
            self._last_status = str(status)
        mono = np.mean(indata, axis=1).astype(np.float32)
        self.buffer.add_chunk(mono.copy())

    def _analysis_loop(self) -> None:
        while not self._stop_event.is_set():
            time.sleep(self.analysis_interval)
            audio = self.buffer.get_audio()
            if audio.size < self.settings.sample_rate * 2:
                continue
            rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
            content_label, content_confidence = self._classify_content(audio, rms)
            analyze_music = content_label == "music" and rms >= self.silence_threshold
            if analyze_music:
                bpm, beat_times = self._estimate_bpm(audio)
            else:
                bpm, beat_times = 0.0, []
            song_active = analyze_music
            section_label, confidence = self._label_section(audio, bpm if analyze_music else None, rms)
            device_snapshot = {
                "id": self.device if self.device is not None else "default",
                "name": self._device_info.get("name") if self._device_info else None,
                "max_input_channels": self._device_info.get("max_input_channels") if self._device_info else None,
            }
            waveform = self._downsample_waveform(audio)
            state = {
                "timestamp": time.time(),
                "sample_rate": self.settings.sample_rate,
                "block_size": self.settings.block_size,
                "buffer_duration_seconds": round(len(audio) / self.settings.sample_rate, 2),
                "bpm": bpm,
                "beat_times_seconds": beat_times[-8:],
                "songActive": song_active,
                "content_type": {
                    "label": content_label,
                    "confidence": content_confidence,
                },
                "waveform": waveform,
                "section": {
                    "label": section_label,
                    "confidence": confidence,
                },
                "trigger_events": {
                    "section_changed": section_label != self._last_section,
                },
                "device": device_snapshot,
                "last_portaudio_status": self._last_status,
                "http_endpoint": f"http://{self.http_host}:{self.http_port}/state" if self.http_port else None,
                "analysis_interval_seconds": self.analysis_interval,
            }
            self._last_section = section_label
            with self.state_lock:
                self._state = state
            if self.stdout_updates:
                print(json.dumps(state))

    # ------------------------------------------------------------------
    def _estimate_bpm(self, audio: np.ndarray) -> tuple[Optional[float], list[float]]:
        tempo, beats = librosa.beat.beat_track(y=audio, sr=self.settings.sample_rate, hop_length=512)
        bpm = float(tempo) if tempo else None
        beat_times = list(librosa.frames_to_time(beats, sr=self.settings.sample_rate))
        return bpm, beat_times

    def _label_section(self, audio: np.ndarray, bpm: Optional[float], rms: float) -> tuple[str, float]:
        if audio.size == 0 or rms < self.silence_threshold:
            return "silence/ambient", 0.9
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=audio)))
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=self.settings.sample_rate)))
        label = "steady"
        confidence = 0.5
        if bpm and bpm > 140 and rms > 0.05:
            label, confidence = "energetic", 0.8
        elif zcr > 0.2:
            label, confidence = "percussive", 0.7
        elif centroid < 1500:
            label, confidence = "warm/melodic", 0.6
        return label, confidence

    def _classify_content(self, audio: np.ndarray, rms: float) -> tuple[str, float]:
        if audio.size == 0 or rms < self.silence_threshold * 0.5:
            return "general", 0.95
        onset_env = librosa.onset.onset_strength(y=audio, sr=self.settings.sample_rate)
        if onset_env.size == 0:
            return "general", 0.85
        onset_mean = float(np.mean(onset_env))
        onset_std = float(np.std(onset_env))
        rhythmic_variation = onset_std / (onset_mean + 1e-6)
        spectral_flatness = float(np.mean(librosa.feature.spectral_flatness(y=audio)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=audio)))

        def _score(value: float, low: float, high: float) -> float:
            return float(np.clip((value - low) / (high - low + 1e-9), 0.0, 1.0))

        rhythmic_score = _score(onset_mean, 0.05, 0.4)
        variation_score = _score(rhythmic_variation, 0.15, 0.6)
        tonal_score = float(np.clip((0.5 - spectral_flatness) / 0.5, 0.0, 1.0))
        zcr_score = float(np.clip((0.3 - zcr) / 0.3, 0.0, 1.0))
        music_score = 0.4 * rhythmic_score + 0.2 * variation_score + 0.2 * tonal_score + 0.2 * zcr_score
        label = "music" if music_score >= 0.5 else "general"
        confidence = 0.5 + abs(music_score - 0.5)
        return label, float(np.clip(confidence, 0.5, 1.0))

    def _downsample_waveform(self, audio: np.ndarray, target_points: int = 1024) -> list[float]:
        if audio.size == 0:
            return []
        if audio.size <= target_points:
            return audio.astype(float).tolist()
        stride = np.linspace(0, audio.size - 1, target_points, dtype=int)
        return audio[stride].astype(float).tolist()

    def _resolve_device(self):
        try:
            device_info = sd.query_devices(self.device, kind="input")
        except Exception as exc:  # noqa: BLE001
            print(f"Could not resolve device '{self.device}': {exc}")
            sys.exit(1)
        return device_info

    def _install_signal_handlers(self) -> None:
        def _handler(signum, frame):  # noqa: ANN001
            print(f"Received signal {signum}, stopping service")
            self.stop()

        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)

    def _log_start(self, device_info) -> None:
        readable_name = device_info.get("name", "Unknown")
        default_sr = device_info.get("default_samplerate")
        print(
            f"Starting realtime beat service on '{readable_name}' | sample_rate={self.settings.sample_rate} Hz, "
            f"default_device_rate={default_sr}, block_size={self.settings.block_size}, window={self.settings.window_seconds}s"
        )
    def _load_ui_document(self) -> bytes:
        ui_path = Path(__file__).with_name("ui").joinpath("index.html")
        try:
            return ui_path.read_bytes()
        except FileNotFoundError:
            print("UI file not found at", ui_path)
            return b""
        except OSError as exc:  # noqa: BLE001
            print(f"Failed to read UI file {ui_path}: {exc}")
            return b""


# ---------------------------------------------------------------------------
def list_input_devices() -> None:
    devices = sd.query_devices()
    default_input = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else None
    print("Available input devices:")
    for idx, device in enumerate(devices):
        if device["max_input_channels"] <= 0:
            continue
        marker = "*" if idx == default_input else " "
        samplerate = device.get("default_samplerate", "?")
        print(f" {marker} [{idx}] {device['name']} (max_channels={device['max_input_channels']}, default_sr={samplerate})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Realtime BPM and section metadata service")
    parser.add_argument("--device", help="Input device id or name. Defaults to system default.")
    parser.add_argument("--sample-rate", type=int, default=44100, help="Sample rate in Hz")
    parser.add_argument("--block-size", type=int, default=2048, help="Buffer size per audio callback")
    parser.add_argument("--analysis-window", type=float, default=12.0, help="Seconds of audio kept for analysis")
    parser.add_argument("--analysis-interval", type=float, default=1.5, help="Seconds between state refreshes")
    parser.add_argument(
        "--silence-threshold",
        type=float,
        default=0.01,
        help="RMS threshold used to consider the song active (values below are treated as silence)",
    )
    parser.add_argument(
        "--disable-ui",
        action="store_true",
        help="Disable the built-in HTML dashboard while keeping the JSON endpoint active",
    )
    parser.add_argument("--http-port", type=int, default=8000, help="HTTP port for JSON state. 0 disables the server")
    parser.add_argument("--http-host", default="127.0.0.1", help="Address to bind the HTTP server")
    parser.add_argument("--no-stdout", action="store_true", help="Disable JSON prints to stdout")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_devices:
        list_input_devices()
        return
    settings = AudioSettings(
        sample_rate=args.sample_rate,
        block_size=args.block_size,
        window_seconds=args.analysis_window,
    )
    http_port = args.http_port or None
    service = RealtimeBeatService(
        device=args.device,
        settings=settings,
        http_host=args.http_host,
        http_port=http_port,
        stdout_updates=not args.no_stdout,
        analysis_interval=args.analysis_interval,
        silence_threshold=args.silence_threshold,
        ui_enabled=not args.disable_ui,
    )
    service.start()


if __name__ == "__main__":
    main()
