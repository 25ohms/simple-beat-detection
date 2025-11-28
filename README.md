# Simple Beat Detection Service

This project contains a realtime Python service that captures audio from any available input device, estimates tempo (BPM), and surfaces naive song-state metadata for downstream consumers. It relies on widely used realtime audio and DSP APIs (`sounddevice`/PortAudio and `librosa`) so it stays portable across macOS, Linux, and Windows.

## Quick start
1. **Create a Conda environment** (recommended for reproducibility):
   ```bash
   conda create -n beat-service python=3.10
   conda activate beat-service
   pip install -r requirements.txt
   # Optional: pip install torchaudio  # if you need Torch-based features later
   ```
2. **Inspect available input devices and defaults:**
   ```bash
   python beat_service.py --list-devices
   ```
3. **Run the service:**
   ```bash
   python beat_service.py --device 2 --http-port 8080
   ```
   Omit `--device` to use the system default input. While running, the script prints a JSON state snapshot to stdout on every analysis tick and simultaneously serves the latest state at `http://<host>:<port>/state`.
4. **Open the realtime UI (optional):**
   Visit `http://<host>:<port>/ui` in a browser (served directly by `beat_service.py`). The dashboard polls `/state` at ~60 fps and visualizes BPM, section labels, beat timings, trigger changes, content type, the time-domain waveform, and the raw JSON payload. This works on any OS with a modern browser; no additional build step is required. Use `--disable-ui` if you only want the JSON endpoint.

## Configuration flags
- `--sample-rate`: Target capture sample rate in Hz (default `44100`). Device defaults are logged for transparency.
- `--block-size`: Buffer size per callback (default `2048`). Larger sizes reduce CPU usage; smaller sizes lower latency.
- `--analysis-window`: Rolling audio window in seconds that feeds the analyzer (default `12`).
- `--analysis-interval`: How often the JSON state is refreshed (default `1.5` seconds).
- `--silence-threshold`: RMS threshold used to decide when the song is active. Below this value the service flags `songActive=false` and zeroes the BPM (default `0.01`).
- `--disable-ui`: Stop serving the built-in dashboard while keeping the `/state` JSON endpoint alive.
- `--http-port` / `--http-host`: Bind address for the lightweight HTTP server. Use `--http-port 0` to disable the server when stdout streaming is enough.
- `--no-stdout`: Suppress console JSON if you only want the HTTP endpoint.

## JSON state payload
Both stdout and the `/state` endpoint emit the same structure (consumed by the `/ui` dashboard), e.g.
```json
{
  "timestamp": 1700000000.0,
  "sample_rate": 44100,
  "block_size": 2048,
  "buffer_duration_seconds": 11.7,
  "songActive": true,
  "content_type": {"label": "music", "confidence": 0.82},
  "bpm": 122.0,
  "beat_times_seconds": [0.11, 0.6, 1.08],
  "section": {"label": "energetic", "confidence": 0.8},
  "trigger_events": {"section_changed": true},
  "waveform": [0.01, -0.05, ...],
  "device": {"id": 2, "name": "External Mic", "max_input_channels": 2},
  "analysis_interval_seconds": 1.5
}
```
`content_type.label` toggles between `"music"` and `"general"` using rhythmic cues from `librosa` (onset strength, spectral flatness, ZCR). When the service believes the source is `"general"` speech/non-music, it forces `songActive=false`, zeros the BPM/beat times, and pauses downstream triggers. `songActive` also flips to `false` when the rolling RMS falls below `--silence-threshold`. The `waveform` array holds a downsampled time-domain slice of the most recent window (capped at 1024 samples) so visualizers can draw DJ-style scopes without needing direct audio access. The `section` field is a naive label generated from RMS energy, zero-crossing rate, spectral centroid, and current tempo. `trigger_events.section_changed` flips to `true` whenever the latest label differs from the previous estimate so that external systems can react to section transitions.

## How it works
- **Audio capture:** `sounddevice` (PortAudio) streams realtime audio from the selected input. The service can list all available input devices and defaults so you can connect microphones, loopback devices, or virtual cables on any OS.
- **Analysis:** A rolling buffer preserves the last *N* seconds of mono audio. Every analysis tick, the service uses `librosa.beat.beat_track`, onset strength, spectral flatness, and ZCR heuristics to decide whether the signal is rhythmic **music** or **general** speech/noise before attempting tempo extraction. Music sources get BPM + beat analyses, while general sources force `songActive=false` and BPM `0`. When the RMS energy drops below the adjustable silence threshold, `songActive` flips to `false` as well, keeping the output quiet during silent passages.
- **State exposure:** The most recent analysis is stored in an in-memory dictionary and exposed synchronously through stdout (for piping), via `/state`, and through a lightweight `/ui` dashboard that visualizes the metrics (including a waveform scope) at ~60 fps.

## Realtime dashboard
- Opens at `/ui` as soon as the HTTP server is enabled (no extra tooling).
- Polls the `/state` endpoint at ~60 fps to keep latency extremely low.
- Highlights BPM, `songActive` status, content type (`music`/`general`), section labels, buffer duration, device metadata, trigger flags, the live waveform scope, and shows the verbatim JSON so you can prototype downstream consumers quickly.

## Extending the service
- Adjust `--analysis-window` and `--analysis-interval` to tune responsiveness versus stability.
- Swap in alternative analyzers (e.g., `torchaudio`-based transient detectors or ML classifiers) without changing the I/O contract.
- Use the `/state` endpoint in other processes, or pipe stdout into tools such as `jq` for downstream automation.

Because the service processes the microphone input/loopback stream in realtime, it intentionally avoids any “load file then analyze” workflows. Attach your preferred live input source and start collecting BPM + metadata immediately.
