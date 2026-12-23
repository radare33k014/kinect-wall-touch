# Kinect Wall Touch

Interactive projected wall dashboard powered by **Kinect v2** (`libfreenect2`), a projector, and **Home Assistant**.

##### Warning! This project is completely vibe coded! That means it's made with AI

## Features

- **Touch detection on any wall:** Uses per-pixel depth baselines with a global Winner-Takes-All gesture state machine and veto filters to avoid false triggers.
- **Animated Bubble Menu (`PC LED`):** Tapping `PC LED` bursts open a spring-animated menu with:
  - Power toggle (`ON/OFF`) with live state sync from Home Assistant
  - Brightness slider (`1–100%`)
  - Color slider (warm white + full HSV spectrum)
  - Close button (`×`) with auto-close countdown
- **ArUco Auto-Calibration:** Automatic projector-to-Kinect homography calibration via 4 corner markers.
- **Web Dashboard & Control UI:**
  - `/` — Projector dashboard (clock, weather, virtual buttons, sliders, bubble menu)
  - `/control` — Live depth map overlay with zone visualization and calibration controls

## Project Structure

- `tools_button/virtual_button_live.py` — Main Python backend, depth processing, gesture engine, Home Assistant client, and HTTP server
- `tools_button/dashboard.html` — Projector wall UI
- `tools_button/control.html` — Depth map debug & calibration interface
- `.env.example` — Environment variable template

## Setup

1. Copy `.env.example` to `.env` and fill in your Home Assistant URL and long-lived access token:

```bash
export HA_URL="[http://homeassistant.local:8123](http://homeassistant.local:8123)"
export HA_TOKEN="your_long_lived_token_here"

```

2. Run the pipeline (requires compiled `libfreenect2` with `depth_stream_out`):

```bash
LD_LIBRARY_PATH=./lib:./build/lib:$LD_LIBRARY_PATH ./build/depth_stream_out gl -reg 2>/dev/null | python3 tools_button/virtual_button_live.py --web

```

3. Open in your browser:
* Dashboard: `http://localhost:8080/`
* Control / Calibration: `http://localhost:8080/control`



