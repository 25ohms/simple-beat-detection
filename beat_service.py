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
from urllib.parse import parse_qs, urlsplit

import numpy as np
import sounddevice as sd
import librosa
import webrtcvad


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

    def get_recent_samples(self, sample_count: int) -> np.ndarray:
        """Return the most recent sample_count samples without disturbing the buffer."""
        if sample_count <= 0:
            return np.array([], dtype=np.float32)
        with self._lock:
            if not self._chunks:
                return np.array([], dtype=np.float32)
            if sample_count >= self._sample_count:
                return np.concatenate(list(self._chunks))
            needed = sample_count
            segments: list[np.ndarray] = []
            for chunk in reversed(self._chunks):
                if needed <= 0:
                    break
                if len(chunk) >= needed:
                    segments.append(chunk[-needed:])
                    break
                segments.append(chunk)
                needed -= len(chunk)
            if not segments:
                return np.array([], dtype=np.float32)
            return np.concatenate(list(reversed(segments)))


class StateRequestHandler(BaseHTTPRequestHandler):
    """Simple handler that returns the latest audio analysis state."""

    service: "RealtimeBeatService" = None  # type: ignore
    ui_document: bytes = b""

    def do_GET(self) -> None:  # noqa: D401
        parsed = urlsplit(self.path)
        route = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        if route == "/state":
            state = self.service.get_state()  # type: ignore[attr-defined]
            payload = json.dumps(state, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif route == "/waveform":
            service = self.service  # type: ignore[attr-defined]
            try:
                points = int(query.get("points", [1024])[0])
            except (ValueError, TypeError):
                points = 1024
            waveform = service.get_realtime_waveform(points)  # type: ignore[attr-defined]
            payload = waveform.tobytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Point-Count", str(len(waveform)))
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

    def do_POST(self) -> None:  # noqa: D401
        parsed = urlsplit(self.path)
        route = parsed.path.rstrip("/") or "/"
        if route != "/config":
            self.send_error(404, "Unknown endpoint. Use /config for updates.")
            return
        service = self.service  # type: ignore[attr-defined]
        if service is None:
            self.send_error(503, "Service not ready")
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = self.rfile.read(length) if length > 0 else b""
        except Exception:  # noqa: BLE001
            self.send_error(400, "Failed to read request body")
            return
        try:
            payload = json.loads(body.decode("utf-8")) if body else {}
        except Exception:  # noqa: BLE001
            self.send_error(400, "Invalid JSON payload")
            return
        updates = {
            "silence_rms": payload.get("silence_rms"),
            "speech_ratio": payload.get("speech_ratio"),
            "music_score": payload.get("music_score"),
        }
        try:
            thresholds = service.update_thresholds(**updates)
        except ValueError as exc:
            self.send_error(400, str(exc))
            return
        payload = json.dumps({"thresholds": thresholds}, indent=2).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args) -> None:  # noqa: D401
        # Silence default stdout logging so the JSON stream stays clean.
        return


class RealtimeBeatService:
    """Manages audio capture, analysis, and JSON state exposure."""

    def __init__(
        self,
        device: Optional[int | str],
        settings: AudioSettings,
        http_host: str,
        http_port: Optional[int],
        stdout_updates: bool,
        analysis_interval: float,
        silence_threshold: float,
        speech_ratio_threshold: float,
        music_score_threshold: float,
        ui_enabled: bool,
    ) -> None:
        self.device = device
        self.settings = settings
        self.http_host = http_host
        self.http_port = http_port
        self.stdout_updates = stdout_updates
        self.analysis_interval = analysis_interval
        self.ui_enabled = ui_enabled
        self.waveform_window_seconds = max(0.25, min(1.0, settings.window_seconds))

        self.buffer = RollingAudioBuffer(settings.sample_rate, settings.window_seconds)
        self.state_lock = threading.Lock()
        self._state: Dict[str, object] = {
            "message": "initializing",
            "sample_rate": settings.sample_rate,
            "buffer_duration_seconds": settings.window_seconds,
            "songActive": False,
            "content_type": {"label": "general", "confidence": 1.0},
            "speech_activity": {"detected": False, "ratio": 0.0},
            "music_activity": {"detected": False, "confidence": 0.0},
        }
        self._last_section = "unknown"
        self._last_speech_detected = False
        self._stop_event = threading.Event()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._analysis_thread: Optional[threading.Thread] = None
        self._stream: Optional[sd.InputStream] = None
        self._last_status: Optional[str] = None
        self._device_info: Optional[dict] = None
        self.vad = webrtcvad.Vad(2)
        self._vad_sample_rate = 16000
        self._vad_frame_duration_ms = 20
        self._threshold_lock = threading.Lock()
        self._thresholds = {
            "silence_rms": float(silence_threshold),
            "speech_ratio": float(speech_ratio_threshold),
            "music_score": float(music_score_threshold),
        }

    def get_thresholds(self) -> Dict[str, float]:
        with self._threshold_lock:
            return dict(self._thresholds)

    def update_thresholds(
        self,
        *,
        silence_rms: Optional[float] = None,
        speech_ratio: Optional[float] = None,
        music_score: Optional[float] = None,
    ) -> Dict[str, float]:
        pending: Dict[str, float] = {}
        if silence_rms is not None:
            pending["silence_rms"] = self._normalize_threshold("silence_rms", silence_rms)
        if speech_ratio is not None:
            pending["speech_ratio"] = self._normalize_threshold("speech_ratio", speech_ratio)
        if music_score is not None:
            pending["music_score"] = self._normalize_threshold("music_score", music_score)
        if not pending:
            return self.get_thresholds()
        with self._threshold_lock:
            self._thresholds.update(pending)
            return dict(self._thresholds)

    def _normalize_threshold(self, key: str, value: float) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid value for {key}") from exc
        bounds = {
            "silence_rms": (0.0, 0.2),
            "speech_ratio": (0.05, 0.95),
            "music_score": (0.3, 0.95),
        }
        low, high = bounds.get(key, (0.0, 1.0))
        clamped = float(np.clip(numeric, low, high))
        return clamped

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
            thresholds = self.get_thresholds()
            silence_threshold = thresholds["silence_rms"]
            speech_ratio_threshold = thresholds["speech_ratio"]
            music_score_threshold = thresholds["music_score"]
            rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
            speech_detected, speech_ratio = self._detect_speech_activity(audio, speech_ratio_threshold)
            music_detected, music_confidence = self._detect_music_presence(
                audio,
                rms,
                silence_threshold,
                music_score_threshold,
            )
            music_present = music_detected and rms >= silence_threshold
            speech_without_music = speech_detected and not music_present
            analyze_music = music_present
            speech_started = speech_detected and not self._last_speech_detected
            if analyze_music:
                bpm, beat_times = self._estimate_bpm(audio)
            else:
                bpm, beat_times = 0.0, []
            song_active = analyze_music
            content_label = "song" if analyze_music else "general"
            if not analyze_music and not speech_detected and rms >= silence_threshold:
                # energetic non-music sources are still treated as general
                content_confidence = max(0.55, 1.0 - music_confidence * 0.5)
            elif speech_without_music:
                content_confidence = max(0.75, 1.0 - music_confidence)
            else:
                content_confidence = max(0.5, music_confidence)
            section_label, confidence = self._label_section(audio, bpm if analyze_music else None, rms, silence_threshold)
            device_snapshot = {
                "id": self.device if self.device is not None else "default",
                "name": self._device_info.get("name") if self._device_info else None,
                "max_input_channels": self._device_info.get("max_input_channels") if self._device_info else None,
            }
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
                "speech_activity": {
                    "detected": speech_detected,
                    "ratio": round(speech_ratio, 3),
                },
                "music_activity": {
                    "detected": music_present,
                    "confidence": round(music_confidence, 3),
                },
                "thresholds": {
                    "silence_rms": round(silence_threshold, 4),
                    "speech_ratio": round(speech_ratio_threshold, 3),
                    "music_score": round(music_score_threshold, 3),
                },
                "section": {
                    "label": section_label,
                    "confidence": confidence,
                },
                "trigger_events": {
                    "section_changed": section_label != self._last_section,
                    "speech_started": speech_started,
                },
                "device": device_snapshot,
                "last_portaudio_status": self._last_status,
                "http_endpoint": f"http://{self.http_host}:{self.http_port}/state" if self.http_port else None,
                "analysis_interval_seconds": self.analysis_interval,
                "waveform_endpoint": f"http://{self.http_host}:{self.http_port}/waveform" if self.http_port else None,
            }
            self._last_section = section_label
            self._last_speech_detected = speech_detected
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

    def _label_section(self, audio: np.ndarray, bpm: Optional[float], rms: float, silence_threshold: float) -> tuple[str, float]:
        if audio.size == 0 or rms < silence_threshold:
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

    def _detect_speech_activity(self, audio: np.ndarray, ratio_threshold: float) -> tuple[bool, float]:
        if audio.size == 0:
            return False, 0.0
        target_sr = self._vad_sample_rate
        frame_length = int(target_sr * self._vad_frame_duration_ms / 1000)
        if frame_length <= 0:
            return False, 0.0
        try:
            resampled = librosa.resample(audio, orig_sr=self.settings.sample_rate, target_sr=target_sr)
        except Exception:  # noqa: BLE001
            return False, 0.0
        if resampled.size < frame_length:
            return False, 0.0
        pcm = np.clip(resampled, -1.0, 1.0)
        pcm16 = (pcm * 32767).astype(np.int16)
        total_frames = 0
        speech_frames = 0
        for start in range(0, len(pcm16) - frame_length + 1, frame_length):
            frame = pcm16[start : start + frame_length]
            try:
                is_speech = self.vad.is_speech(frame.tobytes(), target_sr)
            except Exception:  # noqa: BLE001
                is_speech = False
            speech_frames += 1 if is_speech else 0
            total_frames += 1
        if total_frames == 0:
            return False, 0.0
        ratio = speech_frames / total_frames
        return ratio >= ratio_threshold, ratio

    def _detect_music_presence(
        self,
        audio: np.ndarray,
        rms: float,
        silence_threshold: float,
        music_score_threshold: float,
    ) -> tuple[bool, float]:
        if audio.size == 0 or rms < silence_threshold * 0.4:
            return False, 0.5
        onset_env = librosa.onset.onset_strength(y=audio, sr=self.settings.sample_rate)
        if onset_env.size == 0:
            return False, 0.5
        onset_mean = float(np.mean(onset_env))
        onset_std = float(np.std(onset_env))
        rhythmic_variation = onset_std / (onset_mean + 1e-6)
        spectral_flatness = float(np.mean(librosa.feature.spectral_flatness(y=audio)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=audio)))

        def _score(value: float, low: float, high: float) -> float:
            return float(np.clip((value - low) / (high - low + 1e-9), 0.0, 1.0))

        rhythmic_score = _score(onset_mean, 0.04, 0.35)
        variation_score = _score(rhythmic_variation, 0.1, 0.55)
        tonal_score = float(np.clip((0.55 - spectral_flatness) / 0.55, 0.0, 1.0))
        zcr_score = float(np.clip((0.32 - zcr) / 0.32, 0.0, 1.0))
        music_score = 0.45 * rhythmic_score + 0.2 * variation_score + 0.2 * tonal_score + 0.15 * zcr_score
        confidence = float(np.clip(0.5 + abs(music_score - 0.5), 0.5, 1.0))
        return music_score >= music_score_threshold, confidence

    def get_realtime_waveform(self, target_points: int = 1024) -> np.ndarray:
        """Return a fresh waveform snapshot for UI polling."""
        sample_window = int(self.settings.sample_rate * self.waveform_window_seconds)
        recent = self.buffer.get_recent_samples(sample_window)
        return self._downsample_waveform_array(recent, target_points)

    def _downsample_waveform(self, audio: np.ndarray, target_points: int = 1024) -> list[float]:
        return self._downsample_waveform_array(audio, target_points).astype(float).tolist()

    def _downsample_waveform_array(self, audio: np.ndarray, target_points: int = 1024) -> np.ndarray:
        if audio.size == 0 or target_points <= 0:
            return np.array([], dtype=np.float32)
        if audio.size <= target_points:
            return audio.astype(np.float32)
        stride = np.linspace(0, audio.size - 1, target_points, dtype=int)
        return audio[stride].astype(np.float32)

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
    parser.add_argument(
        "--device",
        help="Input device index (from --list-devices) or exact name. Defaults to the system default.",
    )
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
        "--speech-ratio-threshold",
        type=float,
        default=0.2,
        help="Minimum VAD ratio required to consider speech active",
    )
    parser.add_argument(
        "--music-score-threshold",
        type=float,
        default=0.45,
        help="Minimum heuristic score to consider music present",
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


def normalize_device_arg(device: Optional[str]) -> Optional[int | str]:
    if device is None:
        return None
    trimmed = device.strip()
    if not trimmed:
        return None
    try:
        return int(trimmed)
    except ValueError:
        return trimmed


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
    device = normalize_device_arg(args.device)
    http_port = args.http_port or None
    service = RealtimeBeatService(
        device=device,
        settings=settings,
        http_host=args.http_host,
        http_port=http_port,
        stdout_updates=not args.no_stdout,
        analysis_interval=args.analysis_interval,
        silence_threshold=args.silence_threshold,
        speech_ratio_threshold=args.speech_ratio_threshold,
        music_score_threshold=args.music_score_threshold,
        ui_enabled=not args.disable_ui,
    )
    service.start()


if __name__ == "__main__":
    main()
