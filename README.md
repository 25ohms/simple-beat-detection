# Simple Beat Detection Service

This project contains a realtime Python service that captures audio from any available input device, estimates tempo (BPM), and surfaces naive song-state metadata for downstream consumers. It relies on widely used realtime audio and DSP APIs (`sounddevice`/PortAudio, `librosa`, and WebRTC's `webrtcvad`) so it stays portable across macOS, Linux, and Windows.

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
   Visit `http://<host>:<port>/ui` in a browser (served directly by `beat_service.py`). The dashboard polls `/state` for metadata while independently streaming the waveform via `/waveform`, so BPM/section data and the scope stay smooth without shuttling huge JSON payloads. This works on any OS with a modern browser; no additional build step is required. Use `--disable-ui` if you only want the JSON endpoint.

## Configuration flags
- `--sample-rate`: Target capture sample rate in Hz (default `44100`). Device defaults are logged for transparency.
- `--block-size`: Buffer size per callback (default `2048`). Larger sizes reduce CPU usage; smaller sizes lower latency.
- `--analysis-window`: Rolling audio window in seconds that feeds the analyzer (default `12`).
- `--analysis-interval`: How often the JSON state is refreshed (default `1.5` seconds).
- `--silence-threshold`: RMS threshold used to decide when the song is active. Below this value the service flags `songActive=false` and zeroes the BPM (default `0.01`).
- `--speech-ratio-threshold`: Minimum fraction of WebRTC VAD-positive frames required before the service calls the window "speech active" (default `0.2`). Lower values make speech triggers fire easier; higher values demand more consistent speech before muting music activity.
- `--music-score-threshold`: Minimum heuristic score (from onset strength + spectral stats) required before the analyzer treats the window as music/bpm-friendly (default `0.45`). Raising the threshold biases the detector toward "speech/ambient" unless the incoming audio is strongly rhythmic.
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
  "content_type": {"label": "song", "confidence": 0.9},
  "bpm": 122.0,
  "beat_times_seconds": [0.11, 0.6, 1.08],
  "speech_activity": {"detected": false, "ratio": 0.02},
  "music_activity": {"detected": true, "confidence": 0.88},
  "thresholds": {"silence_rms": 0.01, "speech_ratio": 0.2, "music_score": 0.45},
  "section": {"label": "energetic", "confidence": 0.8},
  "trigger_events": {"section_changed": true, "speech_started": false},
  "waveform_endpoint": "http://127.0.0.1:8000/waveform",
  "device": {"id": 2, "name": "External Mic", "max_input_channels": 2},
  "analysis_interval_seconds": 1.5
}
```
`content_type.label` now comes from a WebRTC Voice Activity Detector (`webrtcvad`) combined with a lightweight rhythmic classifier. `speech_activity` shows how much of the current window was tagged as speech, while `music_activity` indicates whether a musical bed is present (plus its confidence). The `thresholds` object echoes the live RMS/VAD/music score cutoffs that the analyzer is currently using (and exposes the same values to the UI for tweaking). `trigger_events.section_changed` flips to `true` whenever the latest label differs from the previous estimate, while `trigger_events.speech_started` is raised the moment VAD transitions from silence to detected speech so downstream automation can react immediately. Whenever music is present—regardless of whether speech is on top—the service emits `content_type.label="song"`, keeps `songActive=true`, and continues providing BPM/beat info. If VAD detects speech without a musical backing (or the RMS falls below `--silence-threshold`), the system forces `content_type.label="general"`, sets `songActive=false`, and zeroes BPM so downstream consumers treat the source as ambient dialog. The time-domain waveform is no longer embedded directly in the `/state` JSON—instead it is exposed via the dedicated `/waveform` endpoint so visualizers can pull it at high FPS without bloating the state payload. The `section` field is a naive label generated from RMS energy, zero-crossing rate, spectral centroid, and current tempo.

## Low-latency waveform endpoint
- `GET /waveform?points=1024` streams the newest slice of the rolling audio buffer as a binary `Float32Array`. The UI fetches this independently from `/state` so the scope can refresh ~30 fps even though heavy DSP runs on a slower cadence.
- The point count is optional (defaults to 1024) and the server automatically down-samples the requested window (~1 second of audio) from the live buffer.
- Clients should interpret the payload as little-endian float32 samples normalized to `[-1, 1]`. Example in JS:
  ```js
  const response = await fetch('/waveform');
  const samples = new Float32Array(await response.arrayBuffer());
  draw(samples);
  ```
- When the HTTP server is enabled, the `/state` payload includes a `waveform_endpoint` field pointing at this route for downstream consumers.

## How it works
- **Audio capture:** `sounddevice` (PortAudio) streams realtime audio from the selected input. The service can list all available input devices and defaults so you can connect microphones, loopback devices, or virtual cables on any OS.
- **Analysis:** A rolling buffer preserves the last *N* seconds of mono audio. Each tick, the pipeline resamples the window through WebRTC VAD (`webrtcvad`) to mark speech vs non-speech frames and simultaneously scores musical content using onset strength, spectral flatness, variation, and ZCR heuristics from `librosa`. If music is present—whether or not there is narration on top—the service keeps `songActive=true`, emits `content_type.label="song"`, and continues estimating BPM/beat timings. If speech is detected without a musical bed (or the buffer is effectively silent) the service tags the source as `"general"`, forces `songActive=false`, and outputs BPM `0`. The adjustable silence threshold is still applied to suppress silent windows.
- **State exposure:** The most recent analysis is stored in an in-memory dictionary and exposed synchronously through stdout (for piping), via `/state`, and through a lightweight `/ui` dashboard that visualizes the metrics. The UI now grabs the live waveform from the shared buffer via `/waveform`, so the scope can update independently of the heavier `/state` payload.

## Realtime dashboard
- Opens at `/ui` as soon as the HTTP server is enabled (no extra tooling).
- Polls the `/state` endpoint for metadata while separately streaming `/waveform` at high FPS so heavy DSP summaries and the scope stay decoupled.
- Highlights BPM, `songActive` status, content type (`music`/`general`), section labels, buffer duration, device metadata, trigger flags (including the VAD "speech started" pulse), the live waveform scope (fed from `/waveform`), and shows the verbatim JSON so you can prototype downstream consumers quickly.
- Includes a "Live Thresholds" card that lets you tune the silence RMS, speech ratio, and music score cutoffs in real time. The UI posts the new values to `/config`, the backend immediately applies them, and the `/state` payload reflects the updated thresholds on the next analysis tick. This makes it easy to bias the detector toward music or speech without restarting the service: lower `silence_rms` if quiet music is being missed, raise `speech_ratio` if spoken intros keep muting BPM, or increase `music_score` if your voice is being misclassified as a song.

## Runtime threshold tuning
- **Silence RMS (`silence_rms`)**: Sets the universal floor for energy-sensitive decisions. When the rolling RMS dips below this value the service forces `songActive=false`, zeroes BPM, and `section.label` falls back to `"silence/ambient"`. Raising it suppresses false song positives caused by quiet rooms; lowering it helps capture delicate musical beds.
- **Speech ratio (`speech_ratio`)**: Defines how much of the window must be flagged by WebRTC VAD before `speech_activity.detected` flips to true. This drives `content_type` (speech wins when no music is present), the new `trigger_events.speech_started` pulse, and any downstream VAD automations. Higher ratios ignore sporadic consonants while lower ratios capture quick interjections.
- **Music score (`music_score`)**: Controls the heuristic cutoff applied to the rhythmic/spectral classifier. Only windows scoring above this value set `music_activity.detected=true` and keep `songActive` running. Increase it if VAD-only speech keeps being mistaken for music, or lower it to keep BPM running even under sparse arrangements.

All three values can be supplied at launch via CLI flags or patched live by POSTing JSON to `/config`, e.g.
```bash
curl -X POST localhost:8000/config \
  -H 'Content-Type: application/json' \
  -d '{"silence_rms":0.015,"speech_ratio":0.35,"music_score":0.6}'
```
The response mirrors the applied thresholds, and the dashboard keeps the inputs in sync with the service.

## Extending the service
- Adjust `--analysis-window` and `--analysis-interval` to tune responsiveness versus stability.
- Swap in alternative analyzers (e.g., `torchaudio`-based transient detectors or ML classifiers) without changing the I/O contract.
- Use the `/state` endpoint in other processes, or pipe stdout into tools such as `jq` for downstream automation.

Because the service processes the microphone input/loopback stream in realtime, it intentionally avoids any “load file then analyze” workflows. Attach your preferred live input source and start collecting BPM + metadata immediately.
