#!/usr/bin/env python3
"""
Virtual Button Live - Multi-button depth detection with projector overlay,
Home Assistant control, weather clock, and AI status panel.

Reads raw float32 depth frames (512x424) from stdin (output of depth_stream_out),
displays depth image with virtual button ROI rectangles, and detects press/release
events per button using per-pixel baseline maps.

Usage:
    ./build/depth_stream_out cpu -reg | python3 virtual_button_live.py [--proj-w W] [--proj-h H] [--proj-x X]

Controls:
    'r' - Recalibrate all button baselines
    'c' - Enter projector calibration mode (click 4 corners in depth image)
    'x' - Clear projector calibration
    'a' - Automatic calibration with ArUco markers (requires RGB stream)
    'q' or ESC - Quit

Home Assistant:
    On button PRESS sends POST to HA light.toggle service
    (env: HA_URL, HA_TOKEN, HA_ENTITY_ID per button) in daemon thread with
    User-Agent: curl/8.0 so network latency never blocks depth capture.

Projector:
    Second OpenCV window (1920x1080 default) with time, weather (Open-Meteo),
    per-button overlays via homography, and AI status panel at bottom.

AI:
    Reads ai_status.json for last query/response to display on projector.
    Independent script can write to ai_status.json with microphone input.

Auto-calibration:
    Press 'a' to enable auto-calibration. Dashboard shows 4 ArUco markers (DICT_4X4_50,
    IDs 0,1,2,3) at screen corners. Registered RGB frame from Kinect is used to
    detect markers and compute homography automatically.
"""

import sys
import struct
import os
import json
import argparse
import time
import threading
import urllib.request
import urllib.error
import datetime
import numpy as np
import cv2
import signal
import http.server
import socketserver
import socket

# Pillow (PIL) for UTF-8/diacritics-safe text rendering on the projector window
try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except Exception as e:
    PIL_AVAILABLE = False
    print(f"[PIL] Not available: {e}", file=sys.stderr)

# Reusable TCP Server to avoid "Address already in use" on restart
class ReusableThreadingTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    """Threading TCPServer with SO_REUSEADDR and daemon threads for concurrent requests."""
    def server_bind(self):
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        super().server_bind()
    def verify_request(self, request, client_address):
        # Reject connections from localhost (except for the dashboard)
        if client_address[0] == '127.0.0.1' or client_address[0] == '::1':
            return True
        # Log external connections
        self.logger.info(f"External connection from {client_address}")
        return True

# Font cache for PIL rendering (loaded lazily, tries multiple common paths)
_PIL_FONTS = {}


def _get_pil_font(size):
    if size not in _PIL_FONTS:
        font = None
        # Try multiple common font paths on Linux/Fedora
        font_paths = [
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/gnu-free/FreeSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
        ]
        for path in font_paths:
            try:
                font = ImageFont.truetype(path, size)
                break
            except Exception:
                pass
        _PIL_FONTS[size] = font
        if font is None:
            print(f"[PIL] No suitable TTF font found for size {size}", file=sys.stderr)
    return _PIL_FONTS[size]


def _draw_rounded_rect(img, x, y, w, h, radius, color, thickness=-1):
    """Draw a rounded rectangle on a numpy array (BGR)."""
    if radius <= 0:
        if thickness == -1:
            cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
        else:
            cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)
        return

    # Ensure radius doesn't exceed half of width/height
    radius = min(radius, w // 2, h // 2)

    if thickness == -1:  # Filled
        # Draw main rectangles
        cv2.rectangle(img, (x + radius, y), (x + w - radius, y + h), color, -1)
        cv2.rectangle(img, (x, y + radius), (x + w, y + h - radius), color, -1)
        # Draw four corner circles
        cv2.circle(img, (x + radius, y + radius), radius, color, -1)
        cv2.circle(img, (x + w - radius, y + radius), radius, color, -1)
        cv2.circle(img, (x + radius, y + h - radius), radius, color, -1)
        cv2.circle(img, (x + w - radius, y + h - radius), radius, color, -1)
    else:  # Outline
        # Top and bottom edges
        cv2.line(img, (x + radius, y), (x + w - radius, y), color, thickness)
        cv2.line(img, (x + radius, y + h - 1), (x + w - radius, y + h - 1), color, thickness)
        # Left and right edges
        cv2.line(img, (x, y + radius), (x, y + h - radius), color, thickness)
        cv2.line(img, (x + w - 1, y + radius), (x + w - 1, y + h - radius), color, thickness)
        # Four corner arcs
        cv2.ellipse(img, (x + radius, y + radius), (radius, radius), 180, 0, 90, color, thickness)
        cv2.ellipse(img, (x + w - radius, y + radius), (radius, radius), 270, 0, 90, color, thickness)
        cv2.ellipse(img, (x + radius, y + h - radius), (radius, radius), 90, 0, 90, color, thickness)
        cv2.ellipse(img, (x + w - radius, y + h - radius), (radius, radius), 0, 0, 90, color, thickness)


def _draw_rounded_rect_on_pil(pil_img, x, y, w, h, radius, color, thickness=1):
    """Draw a rounded rectangle on a PIL image (RGB). Color is BGR tuple."""
    from PIL import ImageDraw
    draw = ImageDraw.Draw(pil_img)
    # PIL uses RGB, color passed as BGR
    rgb_color = (color[2], color[1], color[0])

    # Ensure radius doesn't exceed half of width/height
    radius = min(radius, w // 2, h // 2)

    if thickness <= 0:  # Filled
        # Draw using rounded rectangle
        draw.rounded_rectangle([x, y, x + w, y + h], radius=radius, fill=rgb_color)
    else:  # Outline
        draw.rounded_rectangle([x, y, x + w, y + h], radius=radius, outline=rgb_color, width=thickness)


def _pil_draw_text_on_img(pil_img, x, y, text, size, color=(255, 255, 255), bg_color=None, bg_padding=4, align='left'):
    """Draw text on a PIL image with optional background. Returns (width, height) of drawn text."""
    font = _get_pil_font(size)
    if font is None:
        return 0, 0

    draw = ImageDraw.Draw(pil_img)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    # Adjust x for alignment using PIL anchor
    # anchor="mm" = middle-middle (exact centering)
    # anchor="lm" = left-middle (left-aligned, vertical center)
    if align == 'center':
        # Use anchor="mm" for exact centering
        draw.text((x, y), text, font=font, fill=(color[2], color[1], color[0]), anchor="mm")
    elif align == 'right':
        x = x - tw
        draw.text((x, y), text, font=font, fill=(color[2], color[1], color[0]), anchor="rd")
    elif align == 'lm':
        # anchor="lm" = left-middle for left-aligned row text
        draw.text((x, y), text, font=font, fill=(color[2], color[1], color[0]), anchor="lm")
    else:
        # Default: left-aligned, no anchor (top-left)
        draw.text((x, y), text, font=font, fill=(color[2], color[1], color[0]))

    if bg_color is not None:
        # For non-anchor text, we need to compute bounding box manually
        if align != 'center' and align != 'lm':
            # Recompute position after text is drawn to draw background
            draw.rectangle(
                [x - bg_padding, y - bg_padding - th,
                 x + tw + bg_padding, y + bg_padding],
                fill=bg_color
            )

    return tw, th

# ---------------------------------------------------------------------------
# Frame dimensions
# ---------------------------------------------------------------------------
DEPTH_W = 512
DEPTH_H = 424
FRAME_SIZE = DEPTH_W * DEPTH_H
FRAME_BYTES = FRAME_SIZE * 4  # float32 = 4 bytes

# Valid depth range (mm) - filter out noise and invalid values
DEPTH_MIN = 300
DEPTH_MAX = 4500

# Detection parameters
CALIBRATION_FRAMES = 15
PRESS_THRESHOLD_MM = 25      # Hand must be this much closer than baseline (mm)
MIN_VALID_PIXELS = 0.4       # Minimum fraction of valid pixels required (40%)
FRAME_JUMP_THRESHOLD = 250   # Max allowed jump in median depth per frame (mm)

# Size of per-pixel baseline map (matches button ROI)
BASELINE_MAP_SHAPE = (80, 80)  # matches BUTTON_H x BUTTON_W below

# ===========================================================================
# GLOBAL GESTURE STATE MACHINE PARAMETERS (Winner-Takes-All + Veto)
# ===========================================================================
# Denominator for all ratios: number of pixels where baseline > 0 (valid baseline)
# This is FIXED per-zone and does NOT change per frame

# Gesture timing (seconds, using time.monotonic())
MAX_GESTURE_SEC = 1.5          # Max time from touch-down to release for valid tap
GLOBAL_COOLDOWN_SEC = 0.25      # Global lockout after veto or tap before new gesture can start
BTN_CONFIRM_SEC = 0.08          # Sustained contact needed for tap (~3 frames @ 31 FPS)
PRESS_MIN_MM = 25              # Minimum depth diff for touch (mm)
PRESS_MAX_MM = 110             # Maximum depth diff for touch (mm) - beyond this = arm/body

# Veto thresholds (ratios relative to baseline_valid_count)
MIN_TOUCH_RATIO = 0.15         # Min touch_mask pixels to enter TRACKING (15%)
MAX_TOUCH_RATIO = 1.00         # Max touch_mask pixels (larger = palm/body -> VETO) - adjustable 5%-60% via +/- keys
MIN_BLOB_PIXELS = 15           # Min connected component size in touch_mask (noise filter)
NEAR_VETO_RATIO = 0.25         # near_mask (hand approaching) too large -> VETO (25%)
INVALID_VETO_RATIO = 0.05      # invalid_mask (lost baseline / NaN) too large -> VETO
# MULTI_BTN_VETO removed - replaced by Winner-Takes-All (only one button can win)

# Runtime adjustable MAX_TOUCH_RATIO (for '+'/'-' keys)
MAX_TOUCH_RATIO_MIN = 0.05     # 5%
MAX_TOUCH_RATIO_MAX = 0.60     # 60%
MAX_TOUCH_RATIO_STEP = 0.05    # 5% step

# Zone offset persistence (applied to homography-mapped zones)
ZONE_OFFSET_X = 0              # pixels, +/- shifts zone in Kinect X
ZONE_OFFSET_Y = 0              # pixels, +/- shifts zone in Kinect Y
ZONE_OFFSET_FILE = "zone_offsets.json"  # persists ZONE_OFFSET_X/Y

# ---------------------------------------------------------------------------
# Button configuration: list of buttons, each with independent baseline/state
# Ordered left-to-right: ALL OFF (x=180), LAMP (x=270), PC LED (x=360)
# This matches the physical button layout on the wall
# ---------------------------------------------------------------------------
BUTTONS = [
    {
        'id': 'all_off',
        'label': 'ALL OFF',
        'x': 180,
        'y': 120,
        'w': 80,
        'h': 80,
        'entity_id': 'switch.all_off',
        'color': (255, 50, 50),   # BGR - red-ish
    },
    {
        'id': 'lamp',
        'label': 'LAMP',
        'x': 270,
        'y': 120,
        'w': 80,
        'h': 80,
        'entity_id': 'light.lamp',
        'color': (0, 255, 255),   # BGR - yellow
    },
    {
        'id': 'pc_led',
        'label': 'PC LED',
        'x': 360,
        'y': 120,
        'w': 80,
        'h': 80,
        'entity_id': 'light.light_strip_rgbcw',
        'color': (0, 150, 255),   # BGR - orange-ish
    },
]

# Button HA service URL per domain (derived from entity_id prefix)
def _ha_domain(entity_id):
    return entity_id.split(".")[0] if "." in entity_id else "switch"


# ---------------------------------------------------------------------------
# Home Assistant configuration (env override with sensible defaults)
# ---------------------------------------------------------------------------
HA_URL = os.getenv("HA_URL", "[http://homeassistant.local:8123](http://homeassistant.local:8123)")
HA_TOKEN = os.getenv(
    "HA_TOKEN",
    "",
)

# Per-button HA toggle URLs
HA_API_URLS = {
    btn['id']: f"{HA_URL.rstrip('/')}/api/services/{_ha_domain(btn['entity_id'])}/toggle"
    for btn in BUTTONS
}

# ---------------------------------------------------------------------------
# Projector configuration (env / CLI override with sensible defaults)
# ---------------------------------------------------------------------------
PROJ_W = int(os.getenv("PROJ_W", "1920"))
PROJ_H = int(os.getenv("PROJ_H", "1080"))
PROJ_X = int(os.getenv("PROJ_X", "1920"))  # Position on second monitor

# Calibration file
PROJECTOR_CALIB_FILE = os.getenv("PROJECTOR_CALIB_FILE", "projector_calib.json")

# AI status file (shared with microphone script)
AI_STATUS_FILE = os.getenv("AI_STATUS_FILE", "ai_status.json")

# Weather (Open-Meteo, no key needed)
WEATHER_INTERVAL = 900  # 15 minutes
WEATHER_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=49.36&longitude=16.64&current_weather=true&timezone=Europe/Prague"
)

# Button appearance on projector
PROJ_BUTTON_W = 300
PROJ_BUTTON_H = 150
PROJ_BUTTON_CORNER_RADIUS = 20

# HUD panel height on Virtual Button window (old, will be replaced by new canvas layout)
HUD_PANEL_HEIGHT = 160

# ===========================================================================
# NEW MODERN UI CONFIGURATION
# ===========================================================================
# Canvas size for the modern Virtual Button window (16:9)
CANVAS_W = 1600
CANVAS_H = 900

# Sidebar configuration - fixed within 900px height budget
DEPTH_MAP_H = CANVAS_H  # 900
DEPTH_MAP_W = int(DEPTH_MAP_H * DEPTH_W / DEPTH_H)  # 1086 (maintains 512x424 aspect ratio)
SIDEBAR_W = CANVAS_W - DEPTH_MAP_W  # 514

# Color scheme (Dark Mode) - BGR format for OpenCV
# Converted from hex: #0F1117, #171A21, #262B36, #E6EAF2, #8B94A7, #22C55E, #2A3140, #F59E0B, #EF4444, #06B6D4
# Final verified colors on 1600x900 canvas:
COLOR_BG = (23, 17, 15)            # Main background #0F1117 - verified at (5,5)
COLOR_SIDEBAR_BG = (33, 26, 23)    # Sidebar background #171A21
COLOR_CARD_BG = (54, 43, 38)       # Card background #262B36
COLOR_CARD_BORDER = (66, 53, 48)   # Card border - slightly darker than bg
COLOR_TEXT_PRIMARY = (242, 234, 230)  # Text #E6EAF2
COLOR_TEXT_SECONDARY = (167, 148, 139) # Text #8B94A7
COLOR_TEXT_DIM = (150, 120, 100)   # Text dim - softer than pure secondary
COLOR_ACCENT = (94, 197, 34)       # Green accent/OK #22C55E
COLOR_ACCENT_DIM = (64, 155, 25)   # Green dim
COLOR_WARN = (11, 158, 245)        # Yellow/orange tracking #F59E0B (BGR)
COLOR_DANGER = (68, 68, 239)       # Red/Veto #EF4444 (BGR)
COLOR_WHITE = (255, 255, 255)

# Button status colors - BGR converted from hex
COLOR_IDLE = (64, 49, 42)          # Neutral #2A3140 (BGR)
COLOR_TRACKING = (11, 158, 245)    # Tracking #F59E0B (BGR)
COLOR_COOLDOWN = (212, 182, 6)     # Cooldown #06B6D4 (BGR)
COLOR_PRESSED = (94, 197, 34)      # Pressed/OK #22C55E (BGR)
COLOR_ERROR = (68, 68, 239)        # Error/Veto #EF4444 (BGR)

# Font sizes (PIL points) - optimized for 1600x900 canvas
FONT_SIZE_TITLE = 36
FONT_SIZE_SUBTITLE = 22
FONT_SIZE_BODY = 18
FONT_SIZE_SMALL = 14
FONT_SIZE_TINY = 12
FONT_SIZE_STAT = 44

# Layout constants - optimized for 1600x900 with 16:9 ratio
SIDEBAR_PADDING = 32
CARD_PADDING = 20
CARD_RADIUS = 16
SECTION_GAP = 24
ROW_GAP = 16

# Depth map colormap for modern look
DEPTH_COLORMAP = cv2.COLORMAP_TURBO  # TURBO for better contrast around wall distance

# Event log
MAX_EVENT_LOG_ENTRIES = 50

# Clickable UI control areas (in canvas coordinates)
# These will be populated dynamically in _create_display_frame
UI_CONTROLS = []  # List of dicts: {'rect': (x, y, w, h), 'action': callable, 'label': str}


# ===========================================================================
class VirtualButtonDetector:
    # -----------------------------------------------------------------------
    def __init__(self):
        # Per-button state: id -> {baseline_map, baseline_distance,
        #                          calibration_stack, calibration_frame_count,
        #                          is_pressed, baseline_valid_count,
        #                          last_touch_ratio, last_near_ratio, last_invalid_ratio,
        #                          max_blob_pixels}
        self.button_states = {}
        for btn in BUTTONS:
            self.button_states[btn['id']] = {
                'baseline_map': None,
                'baseline_distance': None,
                'calibration_stack': [],
                'calibration_frame_count': 0,
                'is_pressed': False,
                'baseline_valid_count': 0,
                # Per-frame detection values (for HUD and global gesture tracking)
                'last_touch_ratio': 0.0,
                'last_near_ratio': 0.0,
                'last_invalid_ratio': 0.0,
                'last_max_blob_pixels': 0,
                'last_current_distance': 0.0,
                'last_cover_ratio': 0.0,
            }

        # Global gesture state machine (Winner-Takes-All across all buttons)
        # State: 'IDLE' | 'TRACKING' | 'COOLDOWN'
        self.global_gesture_state = 'IDLE'
        self.global_gesture_start_t = 0.0
        self.global_gesture_candidate_bid = None  # button id that won WTA
        self.global_gesture_peak_touch_ratio = 0.0
        self.global_gesture_peak_near_ratio = 0.0
        self.global_gesture_peak_invalid_ratio = 0.0
        self.global_gesture_max_blob_pixels = 0
        self.global_cooldown_until = 0.0

        # Projector calibration state
        self.projector_calibrated = False
        self.homography_kinect_to_proj = None  # 3x3 matrix
        self.homography_proj_to_kinect = None  # inverse
        self.kinect_zones = {}  # bid -> 4 corner points in Kinect coords
        self.projector_calibration_mode = False
        self.projector_calib_clicks = []       # list of (x, y) in kinect coords
        self.projector_calib_target_idx = 0

        # Weather / time state
        self.weather_data = {'temp': None, 'condition': None, 'updated': None}
        self.weather_thread_started = False

        # AI status
        self.ai_status = {'query': '', 'response': 'Pripraveno...'}

        # FPS tracking
        self.frame_times = []
        self.fps = 0.0
        self.depth_lock = threading.Lock()
        self.last_depth_frame = None

        # HA status
        self.ha_status = {'last': 'IDLE', 'entity': ''}  # OK / ERROR / IDLE

        # Calibration mode state (for auto calibration with ArUco)
        self.calib_mode = None  # None or "auto_markers"
        self.latest_rgb_frame = None  # Latest registered RGB frame from KRGB stream
        self.rgb_frame_count = 0  # Total KRGB frames received
        self.auto_calib_attempt = 0
        self.auto_calib_start_time = 0
        self.auto_calib_aruco_detector = None

        # Zone offsets (persisted)
        self.zone_offset_x = 0
        self.zone_offset_y = 0
        self._load_zone_offsets()

        # --- Modern UI state ---
        self.event_log = []  # List of (timestamp, message, level) tuples
        self.last_canvas_frame = None  # For mouse coordinate mapping
        self.ui_controls = []  # Dynamic clickable controls for this frame
        self.min_touch_ratio = MIN_TOUCH_RATIO  # Local copy adjustable via UI

        self.running = True

        # Setup signal handler
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        # Load projector calibration if exists
        self._load_projector_calibration()

        # Setup windows
        self._setup_windows()

    def _add_event(self, message, level='info'):
        """Add an entry to the event log."""
        timestamp = time.strftime('%H:%M:%S', time.localtime())
        self.event_log.append((timestamp, message, level))
        if len(self.event_log) > MAX_EVENT_LOG_ENTRIES:
            self.event_log.pop(0)

    def _setup_http_server(self):
        """Start a minimal background HTTP server for the dashboard with new endpoints."""
        global detector_ref
        detector_ref = self
        httpd = ReusableThreadingTCPServer(("0.0.0.0", 8080), DashboardHandler)
        httpd.daemon_threads = True
        # Store server reference for controlled shutdown
        self.http_server = httpd
        # Set up custom routes
        def _log(msg):
            if not msg.startswith('/state') and not msg.startswith('/depth.jpg') and not msg.startswith('/control'):
                print(f"[HTTP] {msg}")
        DashboardHandler.routes = {
            '/': 'GET:dashboard',
            '/control': 'GET:control_page',
            '/depth.jpg': 'GET:depth_frame',
            '/action': 'POST:execute_action',
            '/state': 'GET:state',
        }
        DashboardHandler._log = _log
        # Start in separate thread
        threading.Thread(target=httpd.serve_forever, name="http-server").start()
        print("[HTTP] Dashboard server started on http://localhost:8080")

    # -----------------------------------------------------------------------
    def _signal_handler(self, signum, frame):
        self.running = False
        # Gracefully shutdown HTTP server if running
        if hasattr(self, 'http_server'):
            self.http_server.shutdown()
            self.http_server.server_close()
        print("[HTTP] Dashboard server stopped")

    # -----------------------------------------------------------------------
    # Depth filtering
    # -----------------------------------------------------------------------
    def _filter_depth(self, depth_frame):
        """Filter depth frame: replace NaN/Inf and clamp to valid range."""
        filtered = np.nan_to_num(depth_frame, nan=0.0, posinf=0.0, neginf=0.0)
        valid_mask = (filtered >= DEPTH_MIN) & (filtered <= DEPTH_MAX)
        filtered = np.where(valid_mask, filtered, 0.0)
        valid_ratio = np.sum(valid_mask) / valid_mask.size
        return filtered, valid_ratio

    # -----------------------------------------------------------------------
    # Per-button calibration
    # -----------------------------------------------------------------------
    def _add_calibration_sample_to_state(self, state, roi_depth):
        roi_float = roi_depth.astype(np.float64)
        roi_float[roi_float == 0] = np.nan
        state['calibration_stack'].append(roi_float)
        state['calibration_frame_count'] += 1

    def _finalize_calibration_for_state(self, state):
        """Compute per-pixel baseline map for a single button state."""
        if len(state['calibration_stack']) == 0:
            return False
        stack = np.stack(state['calibration_stack'], axis=0)
        baseline_map = np.nanmedian(stack, axis=0)
        baseline_map = np.nan_to_num(baseline_map, nan=0.0)
        valid_baseline = baseline_map[baseline_map > 0]
        if len(valid_baseline) > 0:
            state['baseline_distance'] = float(np.median(valid_baseline))
        else:
            state['baseline_distance'] = None
        state['baseline_map'] = baseline_map
        # Compute fixed denominator: number of pixels with baseline > 0
        state['baseline_valid_count'] = int(np.sum(baseline_map > 0))
        state['calibration_stack'] = []
        # Reset per-button detection values
        state['last_touch_ratio'] = 0.0
        state['last_near_ratio'] = 0.0
        state['last_invalid_ratio'] = 0.0
        state['last_max_blob_pixels'] = 0
        state['last_current_distance'] = 0.0
        state['last_cover_ratio'] = 0.0
        print(f"\n[CALIBRATED] Button baseline ready. Median: {state['baseline_distance']:.1f} mm, valid_pixels: {state['baseline_valid_count']}")
        return True

    def calibrate_button(self, state, roi_depth, full_frame_valid_ratio):
        """Collect calibration samples for one button."""
        if full_frame_valid_ratio < MIN_VALID_PIXELS:
            return False
        self._add_calibration_sample_to_state(state, roi_depth)
        progress = state['calibration_frame_count'] / CALIBRATION_FRAMES * 100
        sys.stdout.write(f"\r[CALIBRATING] {progress:.0f}% ({state['calibration_frame_count']}/{CALIBRATION_FRAMES})")
        sys.stdout.flush()
        if state['calibration_frame_count'] >= CALIBRATION_FRAMES:
            return self._finalize_calibration_for_state(state)
        return False

    def recalibrate(self):
        """Reset calibration for all buttons."""
        for state in self.button_states.values():
            state['baseline_map'] = None
            state['baseline_distance'] = None
            state['calibration_stack'] = []
            state['calibration_frame_count'] = 0
            state['is_pressed'] = False
            state['baseline_valid_count'] = 0
            state['last_touch_ratio'] = 0.0
            state['last_near_ratio'] = 0.0
            state['last_invalid_ratio'] = 0.0
            state['last_max_blob_pixels'] = 0
            state['last_current_distance'] = 0.0
            state['last_cover_ratio'] = 0.0
        # Also clear kinect zones - they will be recomputed when projector recalibrated
        self.kinect_zones = {}
        # Přepočítat zónu horizontálního testovacího slideru nad tlačítky
        self._recompute_slider_zone()
        # Reset global gesture state
        self.global_gesture_state = 'IDLE'
        self.global_gesture_start_t = 0.0
        self.global_gesture_candidate_bid = None
        self.global_gesture_peak_touch_ratio = 0.0
        self.global_gesture_peak_near_ratio = 0.0
        self.global_gesture_peak_invalid_ratio = 0.0
        self.global_gesture_max_blob_pixels = 0
        self.global_cooldown_until = 0.0
        print("\n[RECALIBRATING] All buttons...")

    # -----------------------------------------------------------------------
    # Frame processing
    # -----------------------------------------------------------------------
    def process_frame(self, depth_frame):
        """Process a single depth frame: filter, calibrate/detect all buttons."""
        depth_frame, full_frame_valid_ratio = self._filter_depth(depth_frame)
        with self.depth_lock:
            self.last_depth_frame = depth_frame.copy()
        if getattr(self, '_pending_auto_cal', False):
            self._pending_auto_cal = False
            self.calib_mode = getattr(self, '_auto_cal_prev_mode', None)
            print("[AUTO-CAL] Executing auto_calibrate() from web UI...")
            try:
                self.auto_calibrate()
            except Exception as e:
                print(f"[AUTO-CAL] Error: {e}")
                self._add_event(f"Auto-cal error: {e}", "error")

        if full_frame_valid_ratio < MIN_VALID_PIXELS:
            return self._create_display_frame(depth_frame, skipped=True)

        # Per-button ROI extraction + detection
        button_results = {}
        frame_median = None

        for btn in BUTTONS:
            bid = btn['id']
            state = self.button_states[bid]

            # Get ROI in Kinect coords:
            # If we have kinect_zones from projector calibration, use the quadrilateral
            # Otherwise fall back to fixed button ROI from BUTTONS config
            if bid in self.kinect_zones and len(self.kinect_zones[bid]) == 4:
                # Use polygon mask for the quadrilateral zone
                kinect_pts = self.kinect_zones[bid]
                # Create a mask for this zone
                mask = np.zeros(depth_frame.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mask, [kinect_pts.astype(np.int32)], 255)
                roi = depth_frame[mask > 0]
                if len(roi) == 0:
                    button_results[bid] = {
                        'skipped': True,
                        'cover_ratio': 0.0,
                        'current_distance': None,
                        'button_x': int(kinect_pts[0, 0]),
                        'roi': np.array([]),
                        'kinect_pts': kinect_pts,
                    }
                    continue
                roi_valid_ratio = np.sum(roi > 0) / roi.size
                button_x = int(kinect_pts[0, 0])
                by = int(kinect_pts[0, 1])
            else:
                # Fallback to fixed button ROI
                button_x = btn['x']
                by = btn['y']

                roi = depth_frame[
                    by:by + btn['h'],
                    button_x:button_x + btn['w']
                ]
                roi_valid_ratio = np.sum(roi > 0) / roi.size
                kinect_pts = None

            # Skip if ROI too noisy
            if roi_valid_ratio < 0.3:
                button_results[bid] = {
                    'skipped': True,
                    'cover_ratio': 0.0,
                    'current_distance': None,
                    'button_x': button_x,
                    'roi': roi,
                    'kinect_pts': kinect_pts,
                }
                continue

            # Frame jump detection (global per-frame)
            current_median = np.median(roi[roi > 0]) if np.any(roi > 0) else 0
            if frame_median is not None and abs(current_median - frame_median) > FRAME_JUMP_THRESHOLD:
                button_results[bid] = {
                    'skipped': True,
                    'cover_ratio': 0.0,
                    'current_distance': None,
                    'button_x': button_x,
                    'roi': roi,
                    'kinect_pts': kinect_pts,
                }
                continue
            frame_median = current_median

            # Calibration phase
            if state['baseline_map'] is None:
                self.calibrate_button(state, roi, full_frame_valid_ratio)
                button_results[bid] = {
                    'skipped': False,
                    'calibrating': True,
                    'cover_ratio': 0.0,
                    'current_distance': None,
                    'button_x': button_x,
                    'roi': roi,
                    'kinect_pts': kinect_pts,
                }
                continue

            # During projector calibration mode: pause detection & HA calls
            if self.projector_calibration_mode:
                button_results[bid] = {
                    'skipped': False,
                    'calibrating': False,
                    'cover_ratio': 0.0,
                    'current_distance': None,
                    'button_x': button_x,
                    'roi': roi,
                    'kinect_pts': kinect_pts,
                }
                continue

            # Per-pixel detection using baseline map - NEW GLOBAL GESTURE STATE MACHINE
            roi_f = roi.astype(np.float64)
            # Safety: if baseline map shape doesn't match current ROI (e.g. after projector recalib),
            # reset baseline for this button and skip this frame
            if state['baseline_map'].shape != roi_f.shape:
                print(f"[SHAPE MISMATCH] {btn['id']}: baseline {state['baseline_map'].shape} vs ROI {roi_f.shape} — resetting baseline")
                state['baseline_map'] = None
                state['baseline_distance'] = None
                state['calibration_stack'] = []
                state['calibration_frame_count'] = 0
                state['is_pressed'] = False
                state['baseline_valid_count'] = 0
                state['last_touch_ratio'] = 0.0
                state['last_near_ratio'] = 0.0
                state['last_invalid_ratio'] = 0.0
                state['last_max_blob_pixels'] = 0
                state['last_current_distance'] = 0.0
                state['last_cover_ratio'] = 0.0
                button_results[bid] = {
                    'skipped': True,
                    'cover_ratio': 0.0,
                    'current_distance': None,
                    'button_x': button_x,
                    'roi': roi,
                    'kinect_pts': kinect_pts,
                }
                continue

            # Compute masks using FIXED denominator: baseline_valid_count
            baseline_map = state['baseline_map']
            # Fixed denominator (computed once when baseline is finalized)
            valid_denom = state['baseline_valid_count']
            if valid_denom == 0:
                # Baseline not ready
                button_results[bid] = {
                    'skipped': False,
                    'calibrating': True,
                    'cover_ratio': 0.0,
                    'current_distance': None,
                    'button_x': button_x,
                    'roi': roi,
                    'kinect_pts': kinect_pts,
                }
                continue

            # valid_both: pixels where baseline > 0 AND current depth > 0
            valid_both = (baseline_map > 0) & (roi_f > 0)
            # diff_matrix: how much closer current is vs baseline
            diff_matrix = baseline_map - roi_f

            # touch_mask: significantly closer (press threshold) - bounded by PRESS_MIN_MM and PRESS_MAX_MM
            touch_mask = valid_both & (diff_matrix > PRESS_MIN_MM) & (diff_matrix <= PRESS_MAX_MM)
            # near_mask: hand approaching but not yet in touch range
            near_mask = valid_both & (diff_matrix > PRESS_THRESHOLD_MM // 2) & (diff_matrix <= PRESS_MIN_MM)
            # invalid_mask: lost valid depth where baseline existed
            invalid_mask = (baseline_map > 0) & (roi_f == 0)

            # Counts (numerators for ratios)
            touch_count = int(np.sum(touch_mask))
            near_count = int(np.sum(near_mask))
            invalid_count = int(np.sum(invalid_mask))

            # Ratios using FIXED denominator
            touch_ratio = touch_count / valid_denom
            near_ratio = near_count / valid_denom
            invalid_ratio = invalid_count / valid_denom

            # Blob detection on touch_mask (connected components)
            num_labels, labels = cv2.connectedComponents(touch_mask.astype(np.uint8), connectivity=8)
            max_blob_pixels = 0
            for lbl in range(1, num_labels):
                blob_size = int(np.sum(labels == lbl))
                if blob_size > max_blob_pixels:
                    max_blob_pixels = blob_size

            # Store per-button detection values for HUD and global gesture tracking
            state['last_touch_ratio'] = touch_ratio
            state['last_near_ratio'] = near_ratio
            state['last_invalid_ratio'] = invalid_ratio
            state['last_max_blob_pixels'] = max_blob_pixels

            # Distance for display
            valid_depths = roi[roi > 0]
            current_distance = (
                float(np.percentile(valid_depths, 10)) if len(valid_depths) > 0
                else state['baseline_distance'] if state['baseline_distance'] else 0.0
            )
            state['last_current_distance'] = current_distance
            state['last_cover_ratio'] = touch_ratio  # For HUD

            button_results[bid] = {
                'skipped': False,
                'calibrating': False,
                'cover_ratio': touch_ratio,
                'current_distance': current_distance,
                'button_x': button_x,
                'roi': roi,
                'kinect_pts': kinect_pts,
                'touch_ratio': touch_ratio,
                'near_ratio': near_ratio,
                'invalid_ratio': invalid_ratio,
            }

        # ========================================================================
        # GLOBAL GESTURE STATE MACHINE (Winner-Takes-All across all buttons)
        # ========================================================================
        now = time.monotonic()

        # Only run global gesture tracking if all buttons are calibrated
        all_calibrated = all(s['baseline_map'] is not None for s in self.button_states.values())
        if getattr(self, 'pc_menu_open', False) and not self.projector_calibration_mode:
            if full_frame_valid_ratio >= MIN_VALID_PIXELS:
                self._update_pc_menu(depth_frame, now)
        else:
            if all_calibrated and not self.projector_calibration_mode:
                self._update_global_gesture_state(button_results, now)
            if full_frame_valid_ratio >= MIN_VALID_PIXELS:
                self._update_slider(depth_frame)
                self._update_pc_menu_bg_baselines(depth_frame)
        # Update FPS
        now_wall = time.time()
        self.frame_times.append(now_wall)
        self.frame_times = [t for t in self.frame_times if now_wall - t < 1.0]
        self.fps = len(self.frame_times)

        return self._create_display_frame(depth_frame, button_results, skipped=full_frame_valid_ratio < MIN_VALID_PIXELS)

    # -----------------------------------------------------------------------
    # Global Gesture State Machine (Winner-Takes-All)
    # -----------------------------------------------------------------------
    def _update_global_gesture_state(self, button_results, now):
        """Global Winner-Takes-All gesture tracking across all 3 buttons."""
        # 1. Compute per-button gesture scores (only if touch_ratio >= MIN_TOUCH_RATIO and blob >= MIN_BLOB_PIXELS)
        candidates = []
        for bid, state in self.button_states.items():
            touch_ratio = state['last_touch_ratio']
            near_ratio = state['last_near_ratio']
            invalid_ratio = state['last_invalid_ratio']
            max_blob_pixels = state['last_max_blob_pixels']

            # Check basic entry conditions
            if touch_ratio >= MIN_TOUCH_RATIO and max_blob_pixels >= MIN_BLOB_PIXELS:
                # Valid candidate - use peak touch_ratio as score
                candidates.append((bid, touch_ratio, near_ratio, invalid_ratio, max_blob_pixels))

        gs = self.global_gesture_state

        # Během aktivního tahu sliderem (+0.30s po puštění) blokovat start tlačítek
        slider_st = getattr(self, 'slider_state', None)
        slider_blocks_btn = bool(
            slider_st is not None and (
                slider_st.get('active', False)
                or now < slider_st.get('btn_block_until', 0.0)
            )
        )
        if slider_blocks_btn:
            if gs == 'IDLE':
                return
            if gs == 'TRACKING' and not getattr(self, 'global_gesture_fired', False):
                self.global_gesture_state = 'IDLE'
                self.global_gesture_candidate_bid = None
                self.global_gesture_fired = False
                return

        if gs == 'IDLE':
            # Check if we're in global cooldown
            if now < self.global_cooldown_until:
                self.global_gesture_state = 'COOLDOWN'
                return

            # Winner-Takes-All: pick the button with highest touch_ratio
            if candidates:
                # Sort by touch_ratio descending
                candidates.sort(key=lambda x: x[1], reverse=True)
                winner_bid, winner_touch, winner_near, winner_invalid, winner_blob = candidates[0]

                # Enter TRACKING with the winner
                self.global_gesture_state = 'TRACKING'
                self.global_gesture_start_t = now
                self.global_gesture_candidate_bid = winner_bid
                self.global_gesture_peak_touch_ratio = winner_touch
                self.global_gesture_peak_near_ratio = winner_near
                self.global_gesture_peak_invalid_ratio = winner_invalid
                self.global_gesture_max_blob_pixels = winner_blob
                self.global_gesture_fired = False
                print(f"\n[GLOBAL GESTURE] TRACKING started: {winner_bid} (touch={winner_touch:.1%})")
            # else stay IDLE

        elif gs == 'TRACKING':
            # Update peaks using the current winner's values
            state = self.button_states[self.global_gesture_candidate_bid]
            touch_ratio = state['last_touch_ratio']
            near_ratio = state['last_near_ratio']
            invalid_ratio = state['last_invalid_ratio']
            max_blob_pixels = state['last_max_blob_pixels']

            if touch_ratio > self.global_gesture_peak_touch_ratio:
                self.global_gesture_peak_touch_ratio = touch_ratio
            if near_ratio > self.global_gesture_peak_near_ratio:
                self.global_gesture_peak_near_ratio = near_ratio
            if invalid_ratio > self.global_gesture_peak_invalid_ratio:
                self.global_gesture_peak_invalid_ratio = invalid_ratio
            if max_blob_pixels > self.global_gesture_max_blob_pixels:
                self.global_gesture_max_blob_pixels = max_blob_pixels

            # VETO CONDITIONS (using winner's current frame values)
            veto = False
            veto_reason = ""

            if touch_ratio > MAX_TOUCH_RATIO:
                veto = True
                veto_reason = f"MAX_TOUCH_RATIO ({touch_ratio:.1%} > {MAX_TOUCH_RATIO:.0%})"
            elif near_ratio > NEAR_VETO_RATIO:
                veto = True
                veto_reason = f"NEAR_VETO_RATIO ({near_ratio:.1%} > {NEAR_VETO_RATIO:.0%})"
            elif invalid_ratio > INVALID_VETO_RATIO:
                veto = True
                veto_reason = f"INVALID_VETO_RATIO ({invalid_ratio:.1%} > {INVALID_VETO_RATIO:.0%})"
            elif now - self.global_gesture_start_t > MAX_GESTURE_SEC:
                veto = True
                veto_reason = f"MAX_GESTURE_SEC ({now - self.global_gesture_start_t:.2f}s > {MAX_GESTURE_SEC}s)"

            if getattr(self, 'global_gesture_fired', False):
                if touch_ratio < MIN_TOUCH_RATIO:
                    self.global_gesture_state = 'COOLDOWN'
                    self.global_cooldown_until = now + GLOBAL_COOLDOWN_SEC
                    self.global_gesture_fired = False
                    self.global_gesture_candidate_bid = None
            elif veto:
                self.global_gesture_state = 'COOLDOWN'
                self.global_cooldown_until = now + GLOBAL_COOLDOWN_SEC
                print(f"\n[GLOBAL VETO] {self.global_gesture_candidate_bid} vetoed: {veto_reason}")
                self.global_gesture_fired = False
                self.global_gesture_candidate_bid = None
            elif touch_ratio >= MIN_TOUCH_RATIO:
                elapsed = now - self.global_gesture_start_t
                if elapsed >= BTN_CONFIRM_SEC:
                    bid = self.global_gesture_candidate_bid
                    self.global_gesture_fired = True
                    print(f"\n[GLOBAL TAP OK] {bid} on-touch! touch={touch_ratio:.1%} confirm={elapsed:.2f}s")
                    btn_map = {b['id']: b for b in BUTTONS}
                    if bid == 'pc_led' and hasattr(self, '_open_pc_menu'):
                        self._open_pc_menu(now)
                    elif bid in btn_map:
                        self.toggle_ha_light(btn_map[bid])
                        self.button_states[bid]['is_pressed'] = True
            elif touch_ratio < MIN_TOUCH_RATIO:
                # Krátké škrtnutí pod BTN_CONFIRM_SEC zahodit (bez 1-frame fast-tap duchů)
                self.global_gesture_state = 'IDLE'
                self.global_gesture_fired = False
                self.global_gesture_candidate_bid = None
            # else stay TRACKING (winner continues to track)

        elif gs == 'COOLDOWN':
            if now >= self.global_cooldown_until:
                self.global_gesture_state = 'IDLE'
                # Clear pressed state for all buttons
                for s in self.button_states.values():
                    s['is_pressed'] = False
                print(f"\n[GLOBAL RELEASE] Cooldown ended")

    # -----------------------------------------------------------------------
    # Display frame (Modern Virtual Button window with sidebar UI)
    # -----------------------------------------------------------------------
    def _create_display_frame(self, depth_frame, button_results=None, calibrating=False,
                             skipped=False):
        if getattr(self, '_web_mode', False):
            return None
        """Create modern 1600x900 canvas with depth map on left, sidebar on right."""
        global MIN_TOUCH_RATIO
        MIN_TOUCH_RATIO = self.min_touch_ratio

        # Create canvas with 16:9 aspect ratio
        canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
        canvas[:] = COLOR_BG

        # ============================================================
        # LEFT PANEL: Depth Map (DEPTH_MAP_W x DEPTH_MAP_H)
        # ============================================================
        # Normalize depth for visualization with TURBO colormap
        # TURBO provides better contrast around wall distance (baseline median)
        display_depth = np.clip(depth_frame, DEPTH_MIN, DEPTH_MAX)
        display_depth = (
            (display_depth - DEPTH_MIN) / (DEPTH_MAX - DEPTH_MIN) * 255
        ).astype(np.uint8)

        colored = cv2.applyColorMap(display_depth, DEPTH_COLORMAP)
        # Resize to fit depth map area maintaining aspect ratio
        depth_map_resized = cv2.resize(colored, (DEPTH_MAP_W, DEPTH_MAP_H), interpolation=cv2.INTER_LINEAR)

        # Draw button zones on depth map
        button_results = button_results or {}
        for btn in BUTTONS:
            bid = btn['id']
            res = button_results.get(bid, {})
            state = self.button_states[bid]

            # Outline color based on button state
            if res.get('calibrating', False):
                outline_color = (0, 255, 255)   # yellow = calibrating
            elif state['is_pressed']:
                outline_color = COLOR_PRESSED      # green = pressed (BGR)
            elif res.get('skipped', False):
                outline_color = (0, 165, 255)   # orange = skipped
            else:
                outline_color = (100, 100, 100) # gray = idle

            # Draw detection zone
            kinect_pts = res.get('kinect_pts')
            if kinect_pts is not None and len(kinect_pts) == 4:
                # Scale quadrilateral from 512x424 to DEPTH_MAP_W x DEPTH_MAP_H
                scale_x = DEPTH_MAP_W / DEPTH_W
                scale_y = DEPTH_MAP_H / DEPTH_H
                pts_scaled = kinect_pts.copy()
                pts_scaled[:, 0] = pts_scaled[:, 0] * scale_x
                pts_scaled[:, 1] = pts_scaled[:, 1] * scale_y
                pts_int = pts_scaled.astype(np.int32)
                cv2.polylines(depth_map_resized, [pts_int], True, outline_color, 3)
            else:
                # Fallback to fixed rectangle (scaled)
                bx = int(res.get('button_x', btn['x']) * DEPTH_MAP_W / DEPTH_W)
                by = int(btn['y'] * DEPTH_MAP_H / DEPTH_H)
                bw = int(btn['w'] * DEPTH_MAP_W / DEPTH_W)
                bh = int(btn['h'] * DEPTH_MAP_H / DEPTH_H)
                cv2.rectangle(depth_map_resized, (bx, by), (bx + bw, by + bh), outline_color, 2)

        # Place depth map on canvas with letterboxing margins
        # Depth map starts at margin_x, margin_y so that (5,5) shows background color
        # This provides a letterboxed border of #0F1117 around the depth map
        margin_x, margin_y = 20, 20
        # Ensure depth map fits within canvas with margins
        effective_dmap_h = min(DEPTH_MAP_H, CANVAS_H - margin_y)
        effective_dmap_w = min(DEPTH_MAP_W, CANVAS_W - margin_x)
        canvas[margin_y:margin_y+effective_dmap_h, margin_x:margin_x+effective_dmap_w] =             cv2.resize(colored, (effective_dmap_w, effective_dmap_h), interpolation=cv2.INTER_LINEAR)

        # Draw separator line between depth map and sidebar, accounting for margin
        sep_x = margin_x + effective_dmap_w
        cv2.line(canvas, (sep_x, 0), (sep_x, CANVAS_H), COLOR_CARD_BORDER, 1)

        # Adjust sidebar x position to account for margin
        sidebar_x = sep_x

        # Sidebar background
        canvas[0:CANVAS_H, sidebar_x:CANVAS_W] = COLOR_SIDEBAR_BG

        # Convert to PIL for high-quality text rendering with smooth TTF fonts
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

        # --- Draw sidebar content ---
        y = SIDEBAR_PADDING
        content_w = sidebar_x - 2 * SIDEBAR_PADDING

        # Title
        _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING, y, "VIRTUAL BUTTON", FONT_SIZE_TITLE,
                               color=COLOR_TEXT_PRIMARY)
        y += FONT_SIZE_TITLE + 4
        _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING, y, "Kinect v2 Depth Detection", FONT_SIZE_SMALL,
                               color=COLOR_TEXT_DIM)
        y += SECTION_GAP + 8

        # --- Status Badges Row ---
        badge_w = (content_w - 8) // 3
        badge_h = 40

        # Calibration badge
        calib_done = all(s['baseline_map'] is not None for s in self.button_states.values())
        calib_color = COLOR_ACCENT if calib_done else COLOR_WARN
        calib_text = "CALIB OK" if calib_done else "CALIB PENDING"
        _draw_rounded_rect(canvas, sidebar_x + SIDEBAR_PADDING, y, badge_w, badge_h, 8, calib_color, -1)
        _draw_rounded_rect_on_pil(pil_img, sidebar_x + SIDEBAR_PADDING, y, badge_w, badge_h, 8, calib_color, -1)
        # Use anchor="mm" for exact centering in pills
        _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING + badge_w // 2, y + badge_h // 2 + 5, calib_text,
                               FONT_SIZE_TINY, color=COLOR_WHITE, align='center')

        # Projector badge
        proj_color = COLOR_ACCENT if self.projector_calibrated else COLOR_WARN
        proj_text = "PROJ OK" if self.projector_calibrated else "PROJ PENDING"
        _draw_rounded_rect(canvas, sidebar_x + SIDEBAR_PADDING + badge_w + 4, y, badge_w, badge_h, 8, proj_color, -1)
        _draw_rounded_rect_on_pil(pil_img, sidebar_x + SIDEBAR_PADDING + badge_w + 4, y, badge_w, badge_h, 8, proj_color, -1)
        _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING + badge_w + 4 + badge_w // 2, y + badge_h // 2 + 5, proj_text,
                               FONT_SIZE_TINY, color=COLOR_WHITE, align='center')

        # HA badge
        ha_color = COLOR_ACCENT if self.ha_status['last'] == 'OK' else (COLOR_DANGER if self.ha_status['last'] == 'ERROR' else COLOR_TEXT_DIM)
        ha_text = f"HA {self.ha_status['last']}"
        _draw_rounded_rect(canvas, sidebar_x + SIDEBAR_PADDING + 2 * (badge_w + 4), y, badge_w, badge_h, 8, ha_color, -1)
        _draw_rounded_rect_on_pil(pil_img, sidebar_x + SIDEBAR_PADDING + 2 * (badge_w + 4), y, badge_w, badge_h, 8, ha_color, -1)
        _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING + 2 * (badge_w + 4) + badge_w // 2, y + badge_h // 2 + 5, ha_text,
                               FONT_SIZE_TINY, color=COLOR_WHITE, align='center')

        y += badge_h + SECTION_GAP

        # --- FPS ---
        _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING, y, f"FPS: {self.fps:.1f}", FONT_SIZE_BODY,
                               color=COLOR_TEXT_SECONDARY)
        y += ROW_GAP + 4

        # Gesture state badge - use anchor="mm" for exact horizontal and vertical centering
        ggs = self.global_gesture_state
        if ggs == 'TRACKING':
            gs_color = COLOR_TRACKING
            gs_text = f"TRACKING: {self.global_gesture_candidate_bid or '?'}"
        elif ggs == 'COOLDOWN':
            gs_color = COLOR_COOLDOWN
            gs_text = "COOLDOWN"
        else:
            gs_color = COLOR_IDLE
            gs_text = "IDLE"
        _draw_rounded_rect(canvas, sidebar_x + SIDEBAR_PADDING, y, content_w, 36, 8, gs_color, -1)
        _draw_rounded_rect_on_pil(pil_img, sidebar_x + SIDEBAR_PADDING, y, content_w, 36, 8, gs_color, -1)
        # anchor="mm" for exact horizontal and vertical centering
        _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING + content_w // 2, y + 18 + 5, gs_text,
                               FONT_SIZE_SMALL, color=COLOR_WHITE, align='center')

        y += 36 + SECTION_GAP

        # --- Button Cards ---
        for btn in BUTTONS:
            bid = btn['id']
            state = self.button_states[bid]
            res = button_results.get(bid, {})

            # Determine card state
            is_candidate = (bid == self.global_gesture_candidate_bid and ggs in ('TRACKING', 'COOLDOWN'))
            is_pressed = state['is_pressed']

            if is_pressed:
                border_color = COLOR_PRESSED
                status_text = "PRESSED"
                status_color = COLOR_PRESSED
            elif is_candidate and ggs == 'TRACKING':
                border_color = COLOR_TRACKING
                status_text = f"TRACKING {self.global_gesture_peak_touch_ratio*100:.0f}%"
                status_color = COLOR_TRACKING
            elif is_candidate and ggs == 'COOLDOWN':
                border_color = COLOR_COOLDOWN
                status_text = "TAP DETECTED"
                status_color = COLOR_COOLDOWN
            else:
                border_color = COLOR_CARD_BORDER
                status_text = "IDLE"
                status_color = COLOR_TEXT_DIM

            # Card background
            card_h = 90
            _draw_rounded_rect(canvas, sidebar_x + SIDEBAR_PADDING, y, content_w, card_h, CARD_RADIUS, COLOR_CARD_BG, -1)
            _draw_rounded_rect_on_pil(pil_img, sidebar_x + SIDEBAR_PADDING, y, content_w, card_h, CARD_RADIUS, COLOR_CARD_BG, -1)
            # Border
            _draw_rounded_rect(canvas, sidebar_x + SIDEBAR_PADDING, y, content_w, card_h, CARD_RADIUS, border_color, 2)
            _draw_rounded_rect_on_pil(pil_img, sidebar_x + SIDEBAR_PADDING, y, content_w, card_h, CARD_RADIUS, border_color, 2)

            # Button label (left side) - use anchor="lm" for left-aligned row text
            _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING + CARD_PADDING, y + CARD_PADDING + 5,
                                   btn['label'], FONT_SIZE_BODY, color=COLOR_TEXT_PRIMARY, align='lm')

            # Status badge (top-right)
            badge_text_w = 120
            badge_text_h = 26
            badge_x = sidebar_x + SIDEBAR_PADDING + content_w - badge_text_w - CARD_PADDING
            _draw_rounded_rect(canvas, badge_x, y + CARD_PADDING, badge_text_w, badge_text_h, 6, status_color, -1)
            _draw_rounded_rect_on_pil(pil_img, badge_x, y + CARD_PADDING, badge_text_w, badge_text_h, 6, status_color, -1)
            # anchor="center" for the text within the badge pill
            _pil_draw_text_on_img(pil_img, badge_x + badge_text_w // 2, y + CARD_PADDING + badge_text_h // 2 + 4,
                                   status_text, FONT_SIZE_TINY, color=COLOR_WHITE, align='center')

            # Progress bar (cover ratio) - add vertical threshold marker lines on progress bar
            cover = res.get('cover_ratio', state.get('last_cover_ratio', 0.0))
            cover_pct = cover * 100
            bar_y = y + CARD_PADDING + 38
            bar_h = 10
            bar_x = sidebar_x + SIDEBAR_PADDING + CARD_PADDING
            bar_w = content_w - 2 * CARD_PADDING

            # Background
            _draw_rounded_rect(canvas, bar_x, bar_y, bar_w, bar_h, 5, COLOR_CARD_BORDER, -1)
            _draw_rounded_rect_on_pil(pil_img, bar_x, bar_y, bar_w, bar_h, 5, COLOR_CARD_BORDER, -1)
            # Add vertical threshold marker lines on progress bar
            marker_x = bar_x + int(bar_w * 0.5)
            cv2.line(canvas, (marker_x, bar_y), (marker_x, bar_y + bar_h), COLOR_TEXT_DIM, 1)
            cv2.line(canvas, (marker_x, bar_y), (marker_x, bar_y + bar_h), COLOR_TEXT_DIM, 1)
            # Fill
            fill_w = int(bar_w * min(cover_pct / 100.0, 1.0))
            if fill_w > 0:
                fill_color = COLOR_ACCENT if cover_pct < 100 else COLOR_DANGER
                _draw_rounded_rect(canvas, bar_x, bar_y, fill_w, bar_h, 5, fill_color, -1)
                _draw_rounded_rect_on_pil(pil_img, bar_x, bar_y, fill_w, bar_h, 5, fill_color, -1)
            # Label
            _pil_draw_text_on_img(pil_img, bar_x, bar_y + bar_h + 2,
                                   f"Cover: {cover_pct:.1f}%", FONT_SIZE_TINY, color=COLOR_TEXT_SECONDARY)

            # Distance and touch ratio info
            dist = res.get('current_distance', state.get('last_current_distance', None))
            dist_str = f"{dist:.0f}mm" if dist else "--mm"
            touch_ratio = res.get('touch_ratio', state.get('last_touch_ratio', 0.0))
            near_ratio = res.get('near_ratio', state.get('last_near_ratio', 0.0))

            info_y = bar_y + bar_h + 18
            # Use anchor="lm" for left-aligned row text
            _pil_draw_text_on_img(pil_img, bar_x, info_y,
                                   f"Depth: {dist_str}", FONT_SIZE_TINY, color=COLOR_TEXT_SECONDARY, align='lm')
            _pil_draw_text_on_img(pil_img, bar_x + 120, info_y,
                                   f"Touch: {touch_ratio*100:.1f}%", FONT_SIZE_TINY, color=COLOR_TEXT_SECONDARY, align='lm')
            _pil_draw_text_on_img(pil_img, bar_x + 240, info_y,
                                   f"Near: {near_ratio*100:.1f}%", FONT_SIZE_TINY, color=COLOR_TEXT_SECONDARY, align='lm')

            y += card_h + 8

        y += SECTION_GAP // 2

        # --- Global Status Card ---
        card_h = 70
        _draw_rounded_rect(canvas, sidebar_x + SIDEBAR_PADDING, y, content_w, card_h, CARD_RADIUS, COLOR_CARD_BG, -1)
        _draw_rounded_rect(canvas, sidebar_x + SIDEBAR_PADDING, y, content_w, card_h, CARD_RADIUS, COLOR_CARD_BORDER, 1)

        _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING + CARD_PADDING, y + CARD_PADDING,
                               "GLOBAL GESTURE STATE", FONT_SIZE_SMALL, color=COLOR_TEXT_DIM)

        # State details - use anchor="lm" for left-aligned
        info_y = y + CARD_PADDING + 24
        if ggs == 'TRACKING':
            _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING + CARD_PADDING, info_y,
                                   f"Candidate: {self.global_gesture_candidate_bid or '—'}", FONT_SIZE_SMALL, color=COLOR_TEXT_PRIMARY, align='lm')
            _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING + CARD_PADDING + 180, info_y,
                                   f"Peak Touch: {self.global_gesture_peak_touch_ratio*100:.1f}%", FONT_SIZE_SMALL, color=COLOR_WARN, align='lm')
            _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING + CARD_PADDING + 380, info_y,
                                   f"Max Blob: {self.global_gesture_max_blob_pixels}px", FONT_SIZE_SMALL, color=COLOR_TEXT_SECONDARY, align='lm')
        elif ggs == 'COOLDOWN':
            remaining = max(0, self.global_cooldown_until - time.time())
            _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING + CARD_PADDING, info_y,
                                   f"COOLDOWN: {remaining:.1f}s remaining", FONT_SIZE_SMALL, color=COLOR_COOLDOWN, align='lm')
        else:
            _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING + CARD_PADDING, info_y,
                                   "Waiting for gesture...", FONT_SIZE_SMALL, color=COLOR_TEXT_DIM, align='lm')

        y += card_h + SECTION_GAP

        # --- Threshold Controls (Clickable) ---
        # Separate MIN TOUCH and MAX TOUCH labels
        _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING, y, "THRESHOLDS", FONT_SIZE_SMALL, color=COLOR_TEXT_DIM)
        y += ROW_GAP + 4

        control_h = 36
        ctrl_w = (content_w - 8) // 2

        # Min Touch Ratio display with separate label
        min_ratio_pct = int(self.min_touch_ratio * 100)
        _draw_rounded_rect(canvas, sidebar_x + SIDEBAR_PADDING, y, ctrl_w, control_h, 8, COLOR_CARD_BG, -1)
        _draw_rounded_rect(canvas, sidebar_x + SIDEBAR_PADDING, y, ctrl_w, control_h, 8, COLOR_CARD_BORDER, 1)
        # Use anchor="lm" for left-aligned text
        _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING + 12, y + 10,
                               f"MIN TOUCH: {min_ratio_pct}%", FONT_SIZE_SMALL, color=COLOR_TEXT_PRIMARY, align='lm')
        # Minus button for MIN (draw on both canvas and PIL to survive conversion)
        minus_x = sidebar_x + SIDEBAR_PADDING + ctrl_w - 70
        _draw_rounded_rect(canvas, minus_x, y + 4, 30, 28, 6, COLOR_CARD_BORDER, -1)
        _draw_rounded_rect_on_pil(pil_img, minus_x, y + 4, 30, 28, 6, COLOR_CARD_BORDER)
        _pil_draw_text_on_img(pil_img, minus_x + 15, y + 18, "−", FONT_SIZE_BODY, color=COLOR_TEXT_PRIMARY, align='center')
        self.ui_controls.append({
            'rect': (minus_x, y + 4, 30, 28),
            'action': lambda: self._adjust_min_touch_ratio(-1),
            'label': 'MIN_TOUCH_RATIO -'
        })
        # Plus button for MIN (draw on both canvas and PIL to survive conversion)
        plus_x = sidebar_x + SIDEBAR_PADDING + ctrl_w - 36
        _draw_rounded_rect(canvas, plus_x, y + 4, 30, 28, 6, COLOR_CARD_BORDER, -1)
        _draw_rounded_rect_on_pil(pil_img, plus_x, y + 4, 30, 28, 6, COLOR_CARD_BORDER)
        _pil_draw_text_on_img(pil_img, plus_x + 15, y + 18, "+", FONT_SIZE_BODY, color=COLOR_TEXT_PRIMARY, align='center')
        self.ui_controls.append({
            'rect': (plus_x, y + 4, 30, 28),
            'action': lambda: self._adjust_min_touch_ratio(+1),
            'label': 'MIN_TOUCH_RATIO +'
        })

        # MAX_TOUCH_RATIO display (read-only in new design, adjusted via keys) - separate line
        max_ratio_pct = int(MAX_TOUCH_RATIO * 100)
        _draw_rounded_rect(canvas, sidebar_x + SIDEBAR_PADDING + ctrl_w + 8, y, ctrl_w, control_h, 8, COLOR_CARD_BG, -1)
        _draw_rounded_rect(canvas, sidebar_x + SIDEBAR_PADDING + ctrl_w + 8, y, ctrl_w, control_h, 8, COLOR_CARD_BORDER, 1)
        _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING + ctrl_w + 8 + 12, y + 10,
                               f"MAX TOUCH: {max_ratio_pct}% (keys +/-)", FONT_SIZE_SMALL, color=COLOR_TEXT_SECONDARY, align='lm')

        y += control_h + SECTION_GAP

        # --- Quick Actions ---
        _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING, y, "ACTIONS", FONT_SIZE_SMALL, color=COLOR_TEXT_DIM)
        y += ROW_GAP + 4

        btn_h = 36
        btn_w = (content_w - 16) // 3

        actions = [
            ("RECALIBRATE", 'r', self.recalibrate, COLOR_ACCENT),
            ("PROJ CAL", 'c', self._start_projector_calibration, COLOR_WARN),
            ("AUTO CAL", 'a', self.auto_calibrate, COLOR_TEXT_PRIMARY),
        ]

        for i, (label, key, action, color) in enumerate(actions):
            ax = sidebar_x + SIDEBAR_PADDING + i * (btn_w + 8)
            _draw_rounded_rect(canvas, ax, y, btn_w, btn_h, 8, COLOR_CARD_BG, -1)
            _draw_rounded_rect_on_pil(pil_img, ax, y, btn_w, btn_h, 8, COLOR_CARD_BG, -1)
            _draw_rounded_rect(canvas, ax, y, btn_w, btn_h, 8, color, 2)
            _draw_rounded_rect_on_pil(pil_img, ax, y, btn_w, btn_h, 8, color, 2)
            # Use anchor="center" for button labels
            _pil_draw_text_on_img(pil_img, ax + btn_w // 2, y + btn_h // 2 + 5,
                                   f"{label} [{key}]", FONT_SIZE_TINY, color=color, align='center')
            self.ui_controls.append({
                'rect': (ax, y, btn_w, btn_h),
                'action': action,
                'label': label
            })

        y += btn_h + 8

        # Second row of actions
        actions2 = [
            ("CLEAR CAL", 'x', self._clear_projector_calibration, COLOR_DANGER),
            ("ZONE ↑", 'w', lambda: self._adjust_zone_offset(0, -1), COLOR_TEXT_SECONDARY),
            ("ZONE ↓", 's', lambda: self._adjust_zone_offset(0, +1), COLOR_TEXT_SECONDARY),
        ]
        for i, (label, key, action, color) in enumerate(actions2):
            ax = sidebar_x + SIDEBAR_PADDING + i * (btn_w + 8)
            _draw_rounded_rect(canvas, ax, y, btn_w, btn_h, 8, COLOR_CARD_BG, -1)
            _draw_rounded_rect_on_pil(pil_img, ax, y, btn_w, btn_h, 8, COLOR_CARD_BG, -1)
            _draw_rounded_rect(canvas, ax, y, btn_w, btn_h, 8, color, 2)
            _draw_rounded_rect_on_pil(pil_img, ax, y, btn_w, btn_h, 8, color, 2)
            _pil_draw_text_on_img(pil_img, ax + btn_w // 2, y + btn_h // 2 + 5,
                                   f"{label} [{key}]", FONT_SIZE_TINY, color=color, align='center')
            self.ui_controls.append({
                'rect': (ax, y, btn_w, btn_h),
                'action': action,
                'label': label
            })

        y += btn_h + SECTION_GAP

        # --- Event Log ---
        log_title = "EVENT LOG"
        log_area_h = CANVAS_H - y - SIDEBAR_PADDING
        if log_area_h > 60:
            _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING, y, log_title, FONT_SIZE_SMALL, color=COLOR_TEXT_DIM)
            y += ROW_GAP + 4

            log_bg_h = log_area_h - 24
            _draw_rounded_rect(canvas, sidebar_x + SIDEBAR_PADDING, y, content_w, log_bg_h, 8, COLOR_BG, -1)
            _draw_rounded_rect(canvas, sidebar_x + SIDEBAR_PADDING, y, content_w, log_bg_h, 8, COLOR_CARD_BORDER, 1)

            # Draw event entries (newest at bottom)
            entry_h = 20
            max_entries = log_bg_h // entry_h
            entries_to_show = self.event_log[-max_entries:] if self.event_log else []

            for i, (ts, msg, level) in enumerate(entries_to_show):
                entry_y = y + 4 + i * entry_h
                level_color = COLOR_ACCENT if level == 'ok' else (COLOR_DANGER if level == 'error' else (COLOR_WARN if level == 'warn' else COLOR_TEXT_SECONDARY))
                # Use anchor="lm" for left-aligned event log entries
                _pil_draw_text_on_img(pil_img, sidebar_x + SIDEBAR_PADDING + 8, entry_y,
                                       f"[{ts}] {msg}", FONT_SIZE_TINY, color=level_color, align='lm')

        # Convert back to OpenCV
        rgb = np.array(pil_img)
        canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Store for coordinate mapping
        self.last_canvas_frame = canvas.copy()

        return canvas

    # -----------------------------------------------------------------------
    # UI Control Callbacks
    # -----------------------------------------------------------------------
    def _adjust_min_touch_ratio(self, delta):
        """Adjust MIN_TOUCH_RATIO by delta steps (5% per step)."""
        global MIN_TOUCH_RATIO
        step = 0.05  # 5%
        MIN_TOUCH_RATIO = np.clip(MIN_TOUCH_RATIO + delta * step, 0.05, 0.60)
        self.min_touch_ratio = MIN_TOUCH_RATIO
        self._add_event(f"MIN_TOUCH_RATIO set to {int(MIN_TOUCH_RATIO*100)}%", 'info')

    def _adjust_zone_offset(self, dx, dy):
        """Adjust zone offset and recompute zones."""
        self.zone_offset_x += dx
        self.zone_offset_y += dy
        self._save_zone_offsets()
        self._recompute_kinect_zones()
        self._add_event(f"Zone offset: X={self.zone_offset_x}, Y={self.zone_offset_y}", 'info')

    # -----------------------------------------------------------------------
    # Home Assistant toggle (per-button entity_id)
    # -----------------------------------------------------------------------
    def toggle_ha_light(self, btn):
        """Send toggle POST to Home Assistant in a daemon thread per button."""
        entity_id = btn['entity_id']
        domain = _ha_domain(entity_id)
        api_url = f"{HA_URL.rstrip('/')}/api/services/{domain}/toggle"

        def _send():
            payload = json.dumps({"entity_id": entity_id}).encode("utf-8")
            req = urllib.request.Request(
                api_url,
                data=payload,
                headers={
                    "Authorization": f"Bearer {HA_TOKEN}",
                    "Content-Type": "application/json",
                    "User-Agent": "curl/8.0",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=2) as resp:
                    resp.read()
                self.ha_status = {'last': 'OK', 'entity': entity_id}
                print(f"[HA] Toggle OK for {entity_id}", file=sys.stderr)
            except Exception as exc:
                self.ha_status = {'last': 'ERROR', 'entity': entity_id}
                print(f"[HA] Toggle failed: {exc}", file=sys.stderr)

        t = threading.Thread(target=_send, daemon=True)
        t.start()

    # -----------------------------------------------------------------------
    # Projector calibration methods
    # -----------------------------------------------------------------------
    def _setup_windows(self):
        """Create and position the two OpenCV windows."""
        # [WEB-ONLY] Staré OpenCV GUI vypnuto — používá se jen webový dashboard
        # cv2.namedWindow('Virtual Button', cv2.WINDOW_GUI_NORMAL)
        # cv2.resizeWindow('Virtual Button', CANVAS_W, CANVAS_H)
        # cv2.setMouseCallback('Virtual Button', self._on_mouse_click)
        # cv2.namedWindow('Projector', cv2.WINDOW_NORMAL)
        # cv2.moveWindow('Projector', PROJ_X, 0)
        # cv2.resizeWindow('Projector', PROJ_W, PROJ_H)
        # cv2.setWindowProperty('Projector', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        return

    def _load_projector_calibration(self):
        """Load homography from JSON file if it exists."""
        try:
            if os.path.exists(PROJECTOR_CALIB_FILE):
                with open(PROJECTOR_CALIB_FILE, 'r') as f:
                    data = json.load(f)
                self.homography_kinect_to_proj = np.array(data['kinect_to_proj'], dtype=np.float64)
                self.homography_proj_to_kinect = np.array(data['proj_to_kinect'], dtype=np.float64)
                self.projector_calibrated = True
                print(f"[PROJ] Loaded calibration from {PROJECTOR_CALIB_FILE}")
                self._recompute_kinect_zones()
        except Exception as exc:
            print(f"[PROJ] Failed to load calibration: {exc}", file=sys.stderr)

    def _save_projector_calibration(self):
        """Save homography to JSON file."""
        try:
            data = {
                'kinect_to_proj': self.homography_kinect_to_proj.tolist(),
                'proj_to_kinect': self.homography_proj_to_kinect.tolist(),
            }
            with open(PROJECTOR_CALIB_FILE, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"[PROJ] Saved calibration to {PROJECTOR_CALIB_FILE}")
        except Exception as exc:
            print(f"[PROJ] Failed to save calibration: {exc}", file=sys.stderr)

    def _clear_projector_calibration(self):
        """Clear calibration and delete file."""
        self.projector_calibrated = False
        self.homography_kinect_to_proj = None
        self.homography_proj_to_kinect = None
        try:
            if os.path.exists(PROJECTOR_CALIB_FILE):
                os.remove(PROJECTOR_CALIB_FILE)
                print(f"[PROJ] Cleared calibration (deleted {PROJECTOR_CALIB_FILE})")
        except Exception as exc:
            print(f"[PROJ] Failed to clear calibration file: {exc}", file=sys.stderr)

    def _on_mouse_click(self, event, x, y, flags, param):
        """Mouse callback for Virtual Button window.
        Handles:
        - Projector calibration clicks (in depth map area)
        - Clickable UI controls in sidebar (MIN_TOUCH_RATIO adjust, etc.)
        """
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # Map canvas coordinates to internal coordinates
        # The displayed frame is CANVAS_W x CANVAS_H
        # Store the click for UI control detection
        canvas_x, canvas_y = x, y

        # Check if click is on a UI control (sidebar buttons)
        for control in self.ui_controls:
            cx, cy, cw, ch = control['rect']
            if cx <= canvas_x < cx + cw and cy <= canvas_y < cy + ch:
                print(f"[UI] Click on control: {control['label']}")
                control['action']()
                return

        # If in projector calibration mode, handle depth map clicks
        if self.projector_calibration_mode:
            # Map canvas coordinates back to depth frame coordinates (512x424)
            # Depth map is at left side of canvas, size DEPTH_MAP_W x DEPTH_MAP_H
            if canvas_x < DEPTH_MAP_W and canvas_y < DEPTH_MAP_H:
                # Scale from canvas depth map to original 512x424
                kinect_x = int(canvas_x * DEPTH_W / DEPTH_MAP_W)
                kinect_y = int(canvas_y * DEPTH_H / DEPTH_MAP_H)
                kinect_x = np.clip(kinect_x, 0, DEPTH_W - 1)
                kinect_y = np.clip(kinect_y, 0, DEPTH_H - 1)

                new_pt = (kinect_x, kinect_y)

                # Avoid registering nearly identical clicks as distinct points
                if self.projector_calib_clicks:
                    last_pt = self.projector_calib_clicks[-1]
                    if np.sqrt((new_pt[0] - last_pt[0]) ** 2 + (new_pt[1] - last_pt[1]) ** 2) < 10.0:
                        print(f"[PROJ CAL] Skipping near-duplicate click at ({kinect_x}, {kinect_y})")
                        if self.projector_calib_target_idx < 4:
                            self.projector_calib_target_idx += 1
                        return

                self.projector_calib_clicks.append(new_pt)
                self.projector_calib_target_idx += 1
                print(f"[PROJ CAL] Point {len(self.projector_calib_clicks)}/4: ({kinect_x}, {kinect_y})")

                if self.projector_calib_target_idx >= 4:
                    self._finalize_projector_calibration()

    def _finalize_projector_calibration(self):
        """Compute homography from 4 clicked points and 4 projector corners."""
        if len(self.projector_calib_clicks) != 4:
            return

        kinect_pts = np.array(self.projector_calib_clicks, dtype=np.float32)
        dists = np.sqrt(np.sum((kinect_pts[1:] - kinect_pts[:-1]) ** 2, axis=1))
        if np.all(dists < 10.0):
            print("[PROJ CAL] Warning: All clicked points are too close together.", file=sys.stderr)
            self.projector_calib_clicks = []
            self.projector_calib_target_idx = 0
            return

        proj_pts = np.array([
            [0, 0],
            [PROJ_W - 1, 0],
            [PROJ_W - 1, PROJ_H - 1],
            [0, PROJ_H - 1],
        ], dtype=np.float32)

        H, status = cv2.findHomography(kinect_pts, proj_pts, cv2.RANSAC, 3.0)
        if H is None or status is None or np.sum(status) < 4:
            print("[PROJ CAL] Failed to compute homography (singular or degenerate)", file=sys.stderr)
            self.projector_calib_clicks = []
            self.projector_calib_target_idx = 0
            return

        try:
            cond = np.linalg.cond(H)
            if cond > 1e12:
                print(f"[PROJ CAL] Warning: Homography condition number {cond:.1e} is very large.", file=sys.stderr)
        except Exception:
            pass

        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            print("[PROJ CAL] Failed to invert homography (singular matrix)", file=sys.stderr)
            self.projector_calib_clicks = []
            self.projector_calib_target_idx = 0
            return

        self.homography_kinect_to_proj = H.astype(np.float64)
        self.homography_proj_to_kinect = H_inv.astype(np.float64)
        self.projector_calibrated = True
        self.projector_calibration_mode = False
        self.projector_calib_clicks = []
        self.projector_calib_target_idx = 0

        # Recompute Kinect-space detection zones from inverse homography
        self._recompute_kinect_zones()

        self._save_projector_calibration()
        print("[PROJ CAL] Calibration complete!")

    def _recompute_kinect_zones(self):
        """Use inverse homography (proj->kinect) to map the 3 fixed projector tiles
        back to Kinect space as detection zones (quadrilaterals)."""
        self.kinect_zones = {}  # bid -> list of 4 (x,y) points in Kinect coords
        if self.homography_proj_to_kinect is None:
            return
        for btn in BUTTONS:
            bx, by, bw, bh = self._draw_button_on_projector(None, btn, return_coords=True)
            # 4 corners of tile in projector coords
            proj_corners = np.array([
                [bx, by],
                [bx + bw, by],
                [bx + bw, by + bh],
                [bx, by + bh],
            ], dtype=np.float32).reshape(-1, 1, 2)
            # Transform to Kinect coords via inverse homography
            kinect_corners = cv2.perspectiveTransform(proj_corners, self.homography_proj_to_kinect)
            kinect_corners = kinect_corners.reshape(-1, 2)
            # Validate
            if np.any(np.isnan(kinect_corners)) or np.any(np.isinf(kinect_corners)):
                print(f"[PROJ] Warning: invalid Kinect zone for {btn['id']}", file=sys.stderr)
                continue
            # Clamp to Kinect image bounds
            kinect_corners[:, 0] = np.clip(kinect_corners[:, 0], 0, DEPTH_W - 1)
            kinect_corners[:, 1] = np.clip(kinect_corners[:, 1], 0, DEPTH_H - 1)
            # Apply zone offsets
            kinect_corners = self._apply_zone_offsets(kinect_corners)
            self.kinect_zones[btn['id']] = kinect_corners
            print(f"[PROJ] Kinect zone for {btn['id']}: {kinect_corners.astype(int).tolist()}")

        # Reset all button baselines because ROI shapes changed (polygon vs rectangle)
        print("[PROJ] Resetting all button baselines due to new kinect zones...")
        for state in self.button_states.values():
            state['baseline_map'] = None
            state['baseline_distance'] = None
            state['calibration_stack'] = []
            state['calibration_frame_count'] = 0
            state['is_pressed'] = False
            state['baseline_valid_count'] = 0
            state['last_touch_ratio'] = 0.0
            state['last_near_ratio'] = 0.0
            state['last_invalid_ratio'] = 0.0
            state['last_max_blob_pixels'] = 0
            state['last_current_distance'] = 0.0
            state['last_cover_ratio'] = 0.0
        # Přepočítat zónu i baseline slideru spolu s tlačítky (včetně Auto-Cal)
        self._recompute_slider_zone()
        if hasattr(self, '_recompute_pc_menu_zones'):
            self._recompute_pc_menu_zones()
        # Reset global gesture state
        self.global_gesture_state = 'IDLE'
        self.global_gesture_start_t = 0.0
        self.global_gesture_candidate_bid = None
        self.global_gesture_peak_touch_ratio = 0.0
        self.global_gesture_peak_near_ratio = 0.0
        self.global_gesture_peak_invalid_ratio = 0.0
        self.global_gesture_max_blob_pixels = 0
        self.global_cooldown_until = 0.0

    # -----------------------------------------------------------------------
    # Zone offset persistence
    # -----------------------------------------------------------------------
    def _load_zone_offsets(self):
        """Load ZONE_OFFSET_X/Y from JSON file."""
        try:
            if os.path.exists(ZONE_OFFSET_FILE):
                with open(ZONE_OFFSET_FILE, 'r') as f:
                    data = json.load(f)
                self.zone_offset_x = int(data.get('x', 0))
                self.zone_offset_y = int(data.get('y', 0))
                print(f"[ZONE] Loaded offsets: X={self.zone_offset_x}, Y={self.zone_offset_y}")
        except Exception as exc:
            print(f"[ZONE] Failed to load offsets: {exc}", file=sys.stderr)

    def _recompute_slider_zone(self):
        """Vypočítá zónu horizontálního testovacího slideru přímo nad tlačítky."""
        if self.homography_proj_to_kinect is None or not BUTTONS:
            self.slider_zone = None
            self.slider_proj_rect = None
            return
        b0x, b0y, b0w, b0h = self._draw_button_on_projector(None, BUTTONS[0], return_coords=True)
        bLx, bLy, bLw, bLh = self._draw_button_on_projector(None, BUTTONS[-1], return_coords=True)
        sx = min(b0x, bLx)
        sw = max(b0x + b0w, bLx + bLw) - sx
        # Větší mezera nad tlačítky (~130 px v projektoru, těsně pod hlavičkou)
        sh = 84
        gap = 130
        sy = max(248, b0y - sh - gap)
        print(f"[SLIDER] Proj rect: x={sx:.0f} y={sy:.0f} w={sw:.0f} h={sh:.0f} (gap={b0y - (sy + sh):.0f}px nad tlačítky)")

        proj_corners = np.array([
            [sx, sy],
            [sx + sw, sy],
            [sx + sw, sy + sh],
            [sx, sy + sh],
        ], dtype=np.float32).reshape(-1, 1, 2)
        kinect_corners = cv2.perspectiveTransform(proj_corners, self.homography_proj_to_kinect).reshape(-1, 2)
        if np.any(np.isnan(kinect_corners)) or np.any(np.isinf(kinect_corners)):
            print("[SLIDER] Warning: invalid Kinect zone", file=sys.stderr)
            self.slider_zone = None
            self.slider_proj_rect = None
            return
        kinect_corners[:, 0] = np.clip(kinect_corners[:, 0], 0, DEPTH_W - 1)
        kinect_corners[:, 1] = np.clip(kinect_corners[:, 1], 0, DEPTH_H - 1)
        kinect_corners = self._apply_zone_offsets(kinect_corners)

        self.slider_proj_rect = (float(sx), float(sy), float(sw), float(sh))
        self.slider_zone = kinect_corners
        self.slider_state = {
            'value': getattr(self, 'slider_state', {}).get('value', 50.0),
            'active': False,
            'baseline_map': None,
            'poly_mask': None,
            'bbox': None,
            'calibration_stack': [],
            'baseline_valid_count': 0,
            'touch_pixels': 0,
            'cursor': None,
            'last_log_t': 0.0,
            'last_log_val': -1.0,
            'pending_since': None,
            'block_until': 0.0,
            'btn_block_until': 0.0,
            'drag_start_t': 0.0,
            'value_before_drag': None,
        }
        print(f"[SLIDER] Kinect zone: {kinect_corners.astype(int).tolist()}")

    def _update_slider(self, depth_frame):
        """Per-pixel detekce prstu na horizontálním slideru + projekce polohy 0-100 %."""
        if getattr(self, 'slider_zone', None) is None or getattr(self, 'slider_proj_rect', None) is None:
            if self.homography_proj_to_kinect is not None:
                self._recompute_slider_zone()
            if getattr(self, 'slider_zone', None) is None:
                return
        if self.homography_kinect_to_proj is None:
            return

        st = self.slider_state
        pts = self.slider_zone
        x0 = max(0, int(np.floor(np.min(pts[:, 0]))))
        x1 = min(DEPTH_W, int(np.ceil(np.max(pts[:, 0]))) + 1)
        y0 = max(0, int(np.floor(np.min(pts[:, 1]))))
        y1 = min(DEPTH_H, int(np.ceil(np.max(pts[:, 1]))) + 1)
        if x1 <= x0 or y1 <= y0:
            return

        roi = depth_frame[y0:y1, x0:x1].astype(np.float32)
        if st['bbox'] != (x0, y0, x1, y1) or st['poly_mask'] is None:
            local_pts = np.round(pts - np.array([x0, y0])).astype(np.int32)
            mask = np.zeros(roi.shape, dtype=np.uint8)
            cv2.fillPoly(mask, [local_pts], 1)
            st['poly_mask'] = mask.astype(bool)
            st['bbox'] = (x0, y0, x1, y1)
            st['baseline_map'] = None
            st['calibration_stack'] = []
            st['baseline_valid_count'] = 0

        poly_mask = st['poly_mask']

        # Kalibrace per-pixel baseline mapy
        if st['baseline_map'] is None or st['baseline_map'].shape != roi.shape:
            st['calibration_stack'].append(roi.copy())
            if len(st['calibration_stack']) >= CALIBRATION_FRAMES:
                stack = np.stack(st['calibration_stack'], axis=0)
                valid_stack = np.where((stack >= 300) & (stack <= 4500), stack, np.nan)
                with np.errstate(all='ignore'):
                    med = np.nanmedian(valid_stack, axis=0)
                med = np.nan_to_num(med, nan=0.0)
                med = np.where(poly_mask, med, 0.0).astype(np.float32)
                st['baseline_map'] = med
                st['baseline_valid_count'] = int(np.sum(med > 0))
                st['calibration_stack'] = []
                print(f"[SLIDER] Baseline ready: valid_pixels={st['baseline_valid_count']}")
            st['active'] = False
            st['touch_pixels'] = 0
            st['cursor'] = None
            return

        valid_denom = st['baseline_valid_count']
        if valid_denom < 20:
            return

        bm = st['baseline_map']
        valid_both = poly_mask & (bm > 0) & (roi > 0)
        diff = bm - roi
        touch_mask = valid_both & (diff > PRESS_MIN_MM) & (diff <= PRESS_MAX_MM)

        now = time.monotonic()
        btn_fired = (
            getattr(self, 'global_gesture_fired', False)
            or any(bs.get('is_pressed', False) for bs in self.button_states.values())
        )
        if st.get('active', False):
            # Aktivní tah slideru nepřerušovat jen kvůli předloktí nad tlačítky
            if btn_fired:
                st['block_until'] = now + 0.30
                st['pending_since'] = None
                if now - st.get('drag_start_t', 0.0) < 0.25 and st.get('value_before_drag') is not None:
                    st['value'] = st['value_before_drag']
                    print(f"[SLIDER] Reverted to {st['value']:.0f}% (button press)")
                st['active'] = False
                st['cursor'] = None
                st['touch_pixels'] = 0
                return
        else:
            any_btn_busy = (
                btn_fired
                or getattr(self, 'global_gesture_state', 'IDLE') != 'IDLE'
                or any(bs.get('last_touch_ratio', 0.0) >= 0.09 for bs in self.button_states.values())
            )
            if any_btn_busy:
                st['block_until'] = now + 0.30
                st['pending_since'] = None
                st['touch_pixels'] = 0
                return

        if now < st.get('block_until', 0.0):
            st['pending_since'] = None
            st['active'] = False
            st['cursor'] = None
            st['touch_pixels'] = 0
            return

        num_labels, labels, cc_stats, _ = cv2.connectedComponentsWithStats(
            touch_mask.astype(np.uint8), connectivity=8
        )
        best_lbl = -1
        best_area = 0
        if num_labels > 1:
            areas = cc_stats[1:, cv2.CC_STAT_AREA]
            idx = int(np.argmax(areas))
            best_area = int(areas[idx])
            best_lbl = idx + 1

        was_active = st.get('active', False)
        min_px_start = max(26, int(valid_denom * 0.025))
        min_px_hold = max(14, int(valid_denom * 0.013))
        need_px = min_px_hold if was_active else min_px_start
        st['touch_pixels'] = best_area

        if best_lbl > 0 and best_area >= need_px:
            if not was_active:
                if st.get('pending_since') is None:
                    st['pending_since'] = now
                    return
                if now - st['pending_since'] < 0.09:
                    return
                st['pending_since'] = None
                st['drag_start_t'] = now
                st['value_before_drag'] = st['value']

            ys, xs = np.nonzero(labels == best_lbl)
            cx = x0 + float(np.median(xs))
            cy = y0 + float(np.median(ys))
            st['cursor'] = [round(cx, 1), round(cy, 1)]

            # Odečíst zone_offset před projekcí zpět na souřadnice projektoru
            ux = cx - self.zone_offset_x
            uy = cy - self.zone_offset_y
            pt_proj = cv2.perspectiveTransform(
                np.array([[[ux, uy]]], dtype=np.float32),
                self.homography_kinect_to_proj,
            )[0, 0]
            sx, sy, sw, sh = self.slider_proj_rect
            frac = (float(pt_proj[0]) - sx) / max(sw, 1.0)
            # 4% okraj na každé straně pro snadné dotažení na přesných 0 % i 100 %
            raw_val = float(np.clip((frac - 0.04) / 0.92 * 100.0, 0.0, 100.0))

            if not was_active:
                st['value'] = raw_val
            else:
                st['value'] = 0.45 * raw_val + 0.55 * st['value']
            st['active'] = True
            st['btn_block_until'] = now + 0.30

            if (not was_active) or (abs(st['value'] - st['last_log_val']) >= 5.0 and now - st['last_log_t'] >= 0.12):
                st['last_log_t'] = now
                st['last_log_val'] = st['value']
                print(f"[SLIDER] {st['value']:.0f}% (px={best_area})")
        else:
            st['pending_since'] = None
            if was_active:
                print(f"[SLIDER] Released at {st['value']:.0f}%")
                st['block_until'] = max(st.get('block_until', 0.0), now + 0.18)
                st['btn_block_until'] = max(st.get('btn_block_until', 0.0), now + 0.30)
            st['active'] = False
            st['cursor'] = None

    def get_slider_state(self):
        """Bezpečný snapshot stavu slideru pro HTTP /state."""
        if getattr(self, 'slider_zone', None) is None or getattr(self, 'slider_proj_rect', None) is None:
            return None
        st = getattr(self, 'slider_state', {})
        sx, sy, sw, sh = self.slider_proj_rect
        bm_ready = st.get('baseline_map') is not None
        cal_count = len(st.get('calibration_stack', []))
        return {
            "value": round(float(st.get('value', 50.0)), 1),
            "active": bool(st.get('active', False)),
            "calibrating": not bm_ready,
            "calib_pct": 100 if bm_ready else int(min(100, cal_count / max(CALIBRATION_FRAMES, 1) * 100)),
            "touch_pixels": int(st.get('touch_pixels', 0)),
            "cursor": st.get('cursor'),
            "zone": [[int(round(pt[0])), int(round(pt[1]))] for pt in self.slider_zone],
            "proj": {
                "x": round(sx, 1),
                "y": round(sy, 1),
                "w": round(sw, 1),
                "h": round(sh, 1),
                "x_pct": round(sx / PROJ_W * 100.0, 3),
                "y_pct": round(sy / PROJ_H * 100.0, 3),
                "w_pct": round(sw / PROJ_W * 100.0, 3),
                "h_pct": round(sh / PROJ_H * 100.0, 3),
            },
        }

    # -----------------------------------------------------------------------
    # PC LED Bubble Menu (Power + Brightness + Color + Close)
    # -----------------------------------------------------------------------
    _PC_MENU_LAYOUT = {
        'power':      (300, 380, 220, 220),   # kruhová power bublina vlevo
        'brightness': (620, 310, 820, 120),   # horizontální slider jasu
        'color':      (620, 550, 820, 120),   # horizontální slider barvy (běl + duha)
        'close':      (1540, 425, 130, 130),  # zavírací bublina vpravo
    }
    _PC_MENU_TIMEOUT_SEC = 15.0

    @staticmethod
    def _color_pos_to_hs(pos_pct):
        """0-8% = teplá bílá, 8-100% = plné HSV spektrum 0-360°."""
        p = max(0.0, min(100.0, float(pos_pct)))
        if p <= 10.0:
            return 35.0, 12.0, "#fff4df", "BÍLÁ"
        hue = (p - 10.0) / 90.0 * 360.0
        import colorsys
        r, g, b = colorsys.hsv_to_rgb((hue % 360.0) / 360.0, 1.0, 1.0)
        hex_col = f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"
        h = hue % 360.0
        if h < 18 or h >= 340:
            name = "ČERVENÁ"
        elif h < 45:
            name = "ORANŽOVÁ"
        elif h < 70:
            name = "ŽLUTÁ"
        elif h < 160:
            name = "ZELENÁ"
        elif h < 205:
            name = "TYRKYSOVÁ"
        elif h < 260:
            name = "MODRÁ"
        elif h < 305:
            name = "FIALOVÁ"
        else:
            name = "RŮŽOVÁ"
        return round(h, 1), 100.0, hex_col, name

    @staticmethod
    def _hs_to_color_pos(hue, sat):
        if sat < 25.0:
            return 4.0
        return round(10.0 + (float(hue) % 360.0) / 360.0 * 90.0, 1)

    def _get_pc_entity_id(self):
        for b in BUTTONS:
            if b['id'] == 'pc_led':
                return b['entity_id']
        return 'light.light_strip_rgbcw'

    def _recompute_pc_menu_zones(self):
        if self.homography_proj_to_kinect is None:
            self.pc_menu_zones = {}
            return
        zones = {}
        for cid, (px, py, pw, ph) in self._PC_MENU_LAYOUT.items():
            proj_corners = np.array([
                [px, py],
                [px + pw, py],
                [px + pw, py + ph],
                [px, py + ph],
            ], dtype=np.float32).reshape(-1, 1, 2)
            kc = cv2.perspectiveTransform(proj_corners, self.homography_proj_to_kinect).reshape(-1, 2)
            if np.any(np.isnan(kc)) or np.any(np.isinf(kc)):
                print(f"[PC MENU] Warning: invalid Kinect zone for {cid}", file=sys.stderr)
                continue
            kc[:, 0] = np.clip(kc[:, 0], 0, DEPTH_W - 1)
            kc[:, 1] = np.clip(kc[:, 1], 0, DEPTH_H - 1)
            kc = self._apply_zone_offsets(kc)
            zones[cid] = {
                'proj': (float(px), float(py), float(pw), float(ph)),
                'kinect': kc,
                'baseline_map': None,
                'poly_mask': None,
                'bbox': None,
                'calibration_stack': [],
                'baseline_valid_count': 0,
                'touch_pixels': 0,
            }
        self.pc_menu_zones = zones
        if not hasattr(self, 'pc_menu_open'):
            self.pc_menu_open = False
        if not hasattr(self, 'pc_menu_state'):
            self.pc_menu_state = {
                'is_on': False,
                'brightness': 75.0,
                'color_pos': 54.0,  # výchozí tyrkysová
                'active_ctrl': None,
                'cursor': None,
                'pending_ctrl': None,
                'pending_since': 0.0,
                'block_until': 0.0,
                'power_latched': False,
                'power_release_t': 0.0,
                'last_activity_t': 0.0,
                'opened_t': 0.0,
            }
        self._pc_menu_rev = getattr(self, '_pc_menu_rev', 0)
        self._pc_ha_lock = getattr(self, '_pc_ha_lock', threading.Lock())
        self._pc_ha_event = getattr(self, '_pc_ha_event', threading.Event())
        self._pc_ha_pending = getattr(self, '_pc_ha_pending', {})
        print(f"[PC MENU] Ready: {len(zones)} zones mapped (power/brightness/color/close)")

    def _ensure_pc_menu_init(self):
        if not getattr(self, 'pc_menu_zones', None) and self.homography_proj_to_kinect is not None:
            self._recompute_pc_menu_zones()

    def _ensure_pc_ha_worker(self):
        if getattr(self, '_pc_ha_worker_started', False):
            return
        self._pc_ha_worker_started = True
        t = threading.Thread(target=self._pc_ha_worker_loop, daemon=True)
        t.start()

    def _pc_ha_post(self, service, data):
        entity_id = self._get_pc_entity_id()
        domain = _ha_domain(entity_id)
        api_url = f"{HA_URL.rstrip('/')}/api/services/{domain}/{service}"
        body = {"entity_id": entity_id}
        body.update(data)
        req = urllib.request.Request(
            api_url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {HA_TOKEN}",
                "Content-Type": "application/json",
                "User-Agent": "curl/8.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=4) as resp:
                resp.read()
            self.ha_status = {'last': 'OK', 'entity': entity_id}
            print(f"[HA PC] {service} {data} OK", file=sys.stderr)
        except Exception as exc:
            self.ha_status = {'last': 'ERROR', 'entity': entity_id}
            print(f"[HA PC] {service} failed: {exc}", file=sys.stderr)

    def _pc_ha_worker_loop(self):
        last_slider_send = 0.0
        last_bri_sent = None
        last_hs_sent = None
        while True:
            self._pc_ha_event.wait(timeout=0.5)
            with self._pc_ha_lock:
                power_cmd = self._pc_ha_pending.pop('power', None)
                force_flush = self._pc_ha_pending.pop('force', False)
                has_slider = ('brightness_pct' in self._pc_ha_pending) or ('hs_color' in self._pc_ha_pending)
                if not power_cmd and not has_slider:
                    self._pc_ha_event.clear()
                    continue

            if power_cmd is not None:
                self._pc_ha_post(power_cmd, {})
                continue

            now = time.monotonic()
            wait_s = 0.18 - (now - last_slider_send)
            if not force_flush and wait_s > 0:
                time.sleep(min(wait_s, 0.18))

            with self._pc_ha_lock:
                payload = {}
                if 'brightness_pct' in self._pc_ha_pending:
                    payload['brightness_pct'] = self._pc_ha_pending.pop('brightness_pct')
                if 'hs_color' in self._pc_ha_pending:
                    payload['hs_color'] = self._pc_ha_pending.pop('hs_color')
                self._pc_ha_pending.pop('force', None)
                if not self._pc_ha_pending:
                    self._pc_ha_event.clear()

            if 'brightness_pct' in payload:
                b = payload['brightness_pct']
                if last_bri_sent is not None and ((not force_flush and abs(b - last_bri_sent) < 2) or b == last_bri_sent):
                    payload.pop('brightness_pct', None)
            if 'hs_color' in payload:
                h, s = payload['hs_color']
                if last_hs_sent is not None:
                    dh = min(abs(h - last_hs_sent[0]), 360.0 - abs(h - last_hs_sent[0]))
                    ds = abs(s - last_hs_sent[1])
                    if (not force_flush and dh < 4.0 and ds < 5.0) or (dh < 0.8 and ds < 1.0):
                        payload.pop('hs_color', None)
            if payload:
                if 'brightness_pct' in payload:
                    last_bri_sent = payload['brightness_pct']
                if 'hs_color' in payload:
                    last_hs_sent = tuple(payload['hs_color'])
                last_slider_send = time.monotonic()
                self._pc_ha_post('turn_on', payload)

    def _queue_pc_ha_cmd(self, power=None, brightness_pct=None, hs_color=None, force=False):
        self._ensure_pc_ha_worker()
        with self._pc_ha_lock:
            if power is not None:
                self._pc_ha_pending['power'] = power
                if power == 'turn_off':
                    self._pc_ha_pending.pop('brightness_pct', None)
                    self._pc_ha_pending.pop('hs_color', None)
            if brightness_pct is not None:
                self._pc_ha_pending['brightness_pct'] = int(max(1, min(100, round(brightness_pct))))
            if hs_color is not None:
                self._pc_ha_pending['hs_color'] = [round(float(hs_color[0]), 1), round(float(hs_color[1]), 1)]
            if force:
                self._pc_ha_pending['force'] = True
            self._pc_ha_event.set()

    def _fetch_pc_led_state_async(self):
        req_rev = self._pc_menu_rev
        entity_id = self._get_pc_entity_id()
        url = f"{HA_URL.rstrip('/')}/api/states/{entity_id}"

        def _fetch():
            req = urllib.request.Request(
                url,
                headers={
                    "Authorization": f"Bearer {HA_TOKEN}",
                    "User-Agent": "curl/8.0",
                },
                method="GET",
            )
            try:
                with urllib.request.urlopen(req, timeout=4) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if self._pc_menu_rev != req_rev:
                    return  # Uživatel už mezitím menu ovládl
                st = self.pc_menu_state
                attrs = data.get("attributes") or {}
                st['is_on'] = (data.get("state") == "on")
                bri = attrs.get("brightness")
                if bri is not None:
                    st['brightness'] = round(max(1.0, min(100.0, float(bri) / 255.0 * 100.0)), 1)
                hs = attrs.get("hs_color")
                if isinstance(hs, (list, tuple)) and len(hs) == 2:
                    st['color_pos'] = self._hs_to_color_pos(hs[0], hs[1])
                else:
                    rgb = attrs.get("rgb_color")
                    if isinstance(rgb, (list, tuple)) and len(rgb) == 3:
                        import colorsys
                        h, s, _ = colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
                        st['color_pos'] = self._hs_to_color_pos(h * 360.0, s * 100.0)
                print(
                    f"[PC MENU] Synced HA: on={st['is_on']} bri={st['brightness']:.0f}% color_pos={st['color_pos']:.0f}%",
                    file=sys.stderr,
                )
            except Exception as exc:
                print(f"[PC MENU] HA state sync failed: {exc}", file=sys.stderr)

        threading.Thread(target=_fetch, daemon=True).start()

    def _open_pc_menu(self, now):
        self._ensure_pc_menu_init()
        if not getattr(self, 'pc_menu_zones', None):
            print("[PC MENU] Cannot open (no homography calibration)", file=sys.stderr)
            return
        self.pc_menu_open = True
        st = self.pc_menu_state
        st['active_ctrl'] = None
        st['cursor'] = None
        st['pending_ctrl'] = None
        st['pending_since'] = 0.0
        st['block_until'] = now + 0.45  # chrání před rukou vracející se z PC LED
        st['power_latched'] = False
        st['power_release_t'] = 0.0
        st['opened_t'] = now
        st['last_activity_t'] = now
        self.global_gesture_state = 'COOLDOWN'
        self.global_cooldown_until = now + 0.35
        self.global_gesture_fired = False
        self.global_gesture_candidate_bid = None
        for bs in self.button_states.values():
            bs['is_pressed'] = False
            bs['last_touch_ratio'] = 0.0
        self._fetch_pc_led_state_async()
        print("\n[PC MENU] OPENED")

    def _close_pc_menu(self, now, reason="user"):
        if not getattr(self, 'pc_menu_open', False):
            return
        st = self.pc_menu_state
        if st.get('active_ctrl') == 'brightness':
            self._queue_pc_ha_cmd(brightness_pct=st['brightness'], force=True)
        elif st.get('active_ctrl') == 'color':
            h, s, _, _ = self._color_pos_to_hs(st['color_pos'])
            self._queue_pc_ha_cmd(hs_color=(h, s), force=True)
        self.pc_menu_open = False
        st['active_ctrl'] = None
        st['cursor'] = None
        st['pending_ctrl'] = None
        self.global_gesture_state = 'COOLDOWN'
        self.global_cooldown_until = now + 0.45
        self.global_gesture_fired = False
        self.global_gesture_candidate_bid = None
        for bs in self.button_states.values():
            bs['is_pressed'] = False
            bs['last_touch_ratio'] = 0.0
        if getattr(self, 'slider_state', None) is not None:
            self.slider_state['active'] = False
            self.slider_state['pending_since'] = None
            self.slider_state['block_until'] = now + 0.45
        print(f"\n[PC MENU] CLOSED ({reason})")

    def _collect_pc_zone_baseline(self, zone, depth_frame):
        pts = zone['kinect']
        x0 = max(0, int(np.floor(np.min(pts[:, 0]))))
        x1 = min(DEPTH_W, int(np.ceil(np.max(pts[:, 0]))) + 1)
        y0 = max(0, int(np.floor(np.min(pts[:, 1]))))
        y1 = min(DEPTH_H, int(np.ceil(np.max(pts[:, 1]))) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        roi = depth_frame[y0:y1, x0:x1].astype(np.float32)
        if zone['bbox'] != (x0, y0, x1, y1) or zone['poly_mask'] is None:
            local_pts = np.round(pts - np.array([x0, y0])).astype(np.int32)
            mask = np.zeros(roi.shape, dtype=np.uint8)
            cv2.fillPoly(mask, [local_pts], 1)
            zone['poly_mask'] = mask.astype(bool)
            zone['bbox'] = (x0, y0, x1, y1)
            zone['baseline_map'] = None
            zone['calibration_stack'] = []
            zone['baseline_valid_count'] = 0

        zone['calibration_stack'].append(roi.copy())
        if len(zone['calibration_stack']) >= CALIBRATION_FRAMES:
            stack = np.stack(zone['calibration_stack'], axis=0)
            valid_stack = np.where((stack >= 300) & (stack <= 4500), stack, np.nan)
            with np.errstate(all='ignore'):
                med = np.nanmedian(valid_stack, axis=0)
            med = np.nan_to_num(med, nan=0.0)
            med = np.where(zone['poly_mask'], med, 0.0).astype(np.float32)
            zone['baseline_map'] = med
            zone['baseline_valid_count'] = int(np.sum(med > 0))
            zone['calibration_stack'] = []

    def _update_pc_menu_bg_baselines(self, depth_frame):
        """Sbírá baseline mapy bublin na pozadí (jen když jsou ruce pryč), ať menu reaguje hned."""
        self._ensure_pc_menu_init()
        zones = getattr(self, 'pc_menu_zones', None)
        if not zones:
            return
        if all(z['baseline_map'] is not None for z in zones.values()):
            return
        if getattr(self, 'global_gesture_state', 'IDLE') != 'IDLE':
            return
        if any(bs.get('last_touch_ratio', 0.0) >= 0.05 for bs in self.button_states.values()):
            return
        if getattr(self, 'slider_state', {}).get('active', False):
            return
        for z in zones.values():
            if z['baseline_map'] is None:
                self._collect_pc_zone_baseline(z, depth_frame)

    def _update_pc_menu(self, depth_frame, now):
        if getattr(self, 'calib_mode', None) is not None:
            self._close_pc_menu(now, reason="calib")
            return
        st = self.pc_menu_state
        zones = getattr(self, 'pc_menu_zones', {})
        if not zones:
            self._close_pc_menu(now, reason="no_zones")
            return

        if now - st['last_activity_t'] >= self._PC_MENU_TIMEOUT_SEC:
            self._close_pc_menu(now, reason="timeout")
            return

        # Po otevření počkat na dokončení animace a oddálení ruky z PC LED
        if now < st['block_until']:
            for z in zones.values():
                if z['baseline_map'] is None:
                    self._collect_pc_zone_baseline(z, depth_frame)
                z['touch_pixels'] = 0
            st['cursor'] = None
            return

        best_cid = None
        best_area = 0
        best_score = 0.0
        best_centroid = None
        power_touched = False

        for cid, z in zones.items():
            if z['baseline_map'] is None:
                self._collect_pc_zone_baseline(z, depth_frame)
                z['touch_pixels'] = 0
                continue
            valid_denom = z['baseline_valid_count']
            if valid_denom < 20:
                z['touch_pixels'] = 0
                continue

            x0, y0, x1, y1 = z['bbox']
            roi = depth_frame[y0:y1, x0:x1].astype(np.float32)
            bm = z['baseline_map']
            if bm.shape != roi.shape:
                z['baseline_map'] = None
                continue
            valid_both = z['poly_mask'] & (bm > 0) & (roi > 0)
            diff = bm - roi
            touch_mask = valid_both & (diff > PRESS_MIN_MM) & (diff <= PRESS_MAX_MM)

            num_labels, labels, cc_stats, _ = cv2.connectedComponentsWithStats(
                touch_mask.astype(np.uint8), connectivity=8
            )
            area = 0
            lbl = -1
            if num_labels > 1:
                areas = cc_stats[1:, cv2.CC_STAT_AREA]
                idx = int(np.argmax(areas))
                area = int(areas[idx])
                lbl = idx + 1

            z['touch_pixels'] = area
            is_slider = cid in ('brightness', 'color')
            is_active_this = (st['active_ctrl'] == cid)
            if is_slider:
                min_px = max(14, int(valid_denom * 0.015)) if is_active_this else max(24, int(valid_denom * 0.025))
            else:
                min_px = max(18, int(valid_denom * 0.09))

            if lbl > 0 and area >= min_px:
                if cid == 'power':
                    power_touched = True
                # Aktivní slider má přednost, jinak vyhrává relativně největší plocha dotyku
                score = (area / max(valid_denom, 1)) * (2.5 if is_active_this else 1.0)
                if score > best_score:
                    best_score = score
                    best_cid = cid
                    best_area = area
                    ys, xs = np.nonzero(labels == lbl)
                    best_centroid = (x0 + float(np.median(xs)), y0 + float(np.median(ys)))

        if not power_touched and st['power_latched']:
            if st['power_release_t'] == 0.0:
                st['power_release_t'] = now
            elif now - st['power_release_t'] >= 0.15:
                st['power_latched'] = False
                st['power_release_t'] = 0.0
        elif power_touched:
            st['power_release_t'] = 0.0

        active = st['active_ctrl']

        # Pokud byl aktivní slider a ruka z něj sjela -> uložit finální hodnotu
        if active in ('brightness', 'color') and best_cid != active:
            if active == 'brightness':
                self._queue_pc_ha_cmd(brightness_pct=st['brightness'], force=True)
                print(f"[PC MENU] Brightness set -> {st['brightness']:.0f}%")
            else:
                h, s, _, name = self._color_pos_to_hs(st['color_pos'])
                self._queue_pc_ha_cmd(hs_color=(h, s), force=True)
                print(f"[PC MENU] Color set -> {name} ({h:.0f}°)")
            st['active_ctrl'] = None
            st['cursor'] = None
            st['pending_ctrl'] = None
            st['block_until'] = now + 0.10
            return

        if best_cid is None:
            st['pending_ctrl'] = None
            st['cursor'] = None
            if active not in ('brightness', 'color'):
                st['active_ctrl'] = None
            return

        st['last_activity_t'] = now

        # Průběžné tažení sliderů jasu nebo barvy
        if best_cid in ('brightness', 'color'):
            if active != best_cid:
                if st['pending_ctrl'] != best_cid:
                    st['pending_ctrl'] = best_cid
                    st['pending_since'] = now
                    return
                if now - st['pending_since'] < 0.05:
                    return
                st['active_ctrl'] = best_cid
                st['pending_ctrl'] = None
                self._pc_menu_rev += 1

            cx, cy = best_centroid
            st['cursor'] = [round(cx, 1), round(cy, 1)]
            ux = cx - self.zone_offset_x
            uy = cy - self.zone_offset_y
            pt_proj = cv2.perspectiveTransform(
                np.array([[[ux, uy]]], dtype=np.float32),
                self.homography_kinect_to_proj,
            )[0, 0]
            px, py, pw, ph = zones[best_cid]['proj']
            frac = (float(pt_proj[0]) - px) / max(pw, 1.0)
            pct = float(np.clip((frac - 0.05) / 0.90 * 100.0, 0.0, 100.0))

            if best_cid == 'brightness':
                raw_bri = max(1.0, min(100.0, pct))
                st['brightness'] = raw_bri if active != best_cid else (0.38 * raw_bri + 0.62 * st['brightness'])
                st['is_on'] = True
                self._queue_pc_ha_cmd(brightness_pct=st['brightness'])
            else:
                # Při přechodu přes bílou / 360° neinterpolovat zdlouhavě kolem celé duhy
                st['color_pos'] = pct if (active != best_cid or abs(pct - st['color_pos']) > 35.0) else (0.50 * pct + 0.50 * st['color_pos'])
                st['is_on'] = True
                h, s, _, _ = self._color_pos_to_hs(st['color_pos'])
                self._queue_pc_ha_cmd(hs_color=(h, s))
            return

        # Tlačítko POWER (toggle s latchem proti opakování při podržení)
        if best_cid == 'power':
            st['cursor'] = [round(best_centroid[0], 1), round(best_centroid[1], 1)]
            if st['power_latched']:
                return
            if st['pending_ctrl'] != 'power':
                st['pending_ctrl'] = 'power'
                st['pending_since'] = now
                return
            if now - st['pending_since'] < 0.08:
                return
            st['pending_ctrl'] = None
            st['power_latched'] = True
            self._pc_menu_rev += 1
            st['is_on'] = not st['is_on']
            self._queue_pc_ha_cmd(power='turn_on' if st['is_on'] else 'turn_off')
            st['block_until'] = now + 0.25
            print(f"[PC MENU] Power -> {'ON' if st['is_on'] else 'OFF'} (px={best_area})")
            return

        # Tlačítko CLOSE (×)
        if best_cid == 'close':
            st['cursor'] = [round(best_centroid[0], 1), round(best_centroid[1], 1)]
            if st['pending_ctrl'] != 'close':
                st['pending_ctrl'] = 'close'
                st['pending_since'] = now
                return
            if now - st['pending_since'] < 0.09:
                return
            self._close_pc_menu(now, reason="close_bubble")

    def get_pc_menu_state(self):
        """Snapshot stavu PC LED bubble menu pro HTTP /state."""
        if not getattr(self, 'pc_menu_zones', None):
            return None
        st = self.pc_menu_state
        now = time.monotonic()
        h, s, color_hex, color_name = self._color_pos_to_hs(st['color_pos'])
        is_open = bool(getattr(self, 'pc_menu_open', False))
        remaining = max(0.0, self._PC_MENU_TIMEOUT_SEC - (now - st['last_activity_t'])) if is_open else 0.0

        items = {}
        for cid, z in self.pc_menu_zones.items():
            px, py, pw, ph = z['proj']
            items[cid] = {
                "proj": {
                    "x": round(px, 1),
                    "y": round(py, 1),
                    "w": round(pw, 1),
                    "h": round(ph, 1),
                    "x_pct": round(px / PROJ_W * 100.0, 3),
                    "y_pct": round(py / PROJ_H * 100.0, 3),
                    "w_pct": round(pw / PROJ_W * 100.0, 3),
                    "h_pct": round(ph / PROJ_H * 100.0, 3),
                },
                "zone": [[int(round(pt[0])), int(round(pt[1]))] for pt in z['kinect']],
                "touch_pixels": int(z.get('touch_pixels', 0)),
                "ready": z['baseline_map'] is not None,
            }

        return {
            "open": is_open,
            "is_on": bool(st['is_on']),
            "brightness": round(float(st['brightness']), 1),
            "color_pos": round(float(st['color_pos']), 1),
            "color_hue": h,
            "color_hex": color_hex,
            "color_name": color_name,
            "active_ctrl": st['active_ctrl'],
            "cursor": st['cursor'],
            "timeout_sec": self._PC_MENU_TIMEOUT_SEC,
            "timeout_left": round(remaining, 1),
            "items": items,
        }

    def _save_zone_offsets(self):
        """Save ZONE_OFFSET_X/Y to JSON file."""
        try:
            data = {'x': self.zone_offset_x, 'y': self.zone_offset_y}
            with open(ZONE_OFFSET_FILE, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"[ZONE] Saved offsets: X={self.zone_offset_x}, Y={self.zone_offset_y}")
        except Exception as exc:
            print(f"[ZONE] Failed to save offsets: {exc}", file=sys.stderr)

    def _apply_zone_offsets(self, kinect_pts):
        """Apply zone offsets to a 4-point quadrilateral."""
        if self.zone_offset_x != 0 or self.zone_offset_y != 0:
            kinect_pts = kinect_pts.copy()
            kinect_pts[:, 0] += self.zone_offset_x
            kinect_pts[:, 1] += self.zone_offset_y
            # Clamp to Kinect image bounds
            kinect_pts[:, 0] = np.clip(kinect_pts[:, 0], 0, DEPTH_W - 1)
            kinect_pts[:, 1] = np.clip(kinect_pts[:, 1], 0, DEPTH_H - 1)
        return kinect_pts

    def _start_projector_calibration(self):
        """Enter projector calibration mode."""
        if self.projector_calibrated:
            print("[PROJ] Already calibrated. Press 'x' to clear first.")
            return
        self.projector_calibration_mode = True
        self.projector_calib_clicks = []
        self.projector_calib_target_idx = 0
        print("[PROJ CAL] Entered calibration mode. Click 4 corners (TL, TR, BR, BL).")

    # -----------------------------------------------------------------------
    # Automatic calibration with ArUco markers
    # -----------------------------------------------------------------------
    def auto_calibrate(self):
        """Start automatic projector calibration using ArUco markers on registered RGB frame.
        This sets the calibration mode; actual detection runs in the main loop."""
        print("[AUTO CAL] Starting automatic calibration with ArUco markers...")

        # Initialize ArUco detector
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        parameters = cv2.aruco.DetectorParameters()
        # Tune detection parameters for better robustness with registered RGB frames
        parameters.adaptiveThreshWinSizeMin = 3
        parameters.adaptiveThreshWinSizeMax = 23
        parameters.adaptiveThreshWinSizeStep = 10
        parameters.minMarkerPerimeterRate = 0.02
        parameters.maxMarkerPerimeterRate = 4.0
        parameters.polygonalApproxAccuracyRate = 0.05
        parameters.minCornerDistanceRate = 0.05
        parameters.minDistanceToBorder = 3
        self.auto_calib_aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

        # Signal dashboard to show ArUco markers
        self.calib_mode = "auto_markers"
        self.latest_rgb_frame = None
        self.auto_calib_attempt = 0
        self.auto_calib_start_time = time.time()
        self.required_ids = {0, 1, 2, 3}
        self.max_retries = 30
        # Accumulate found marker centers across frames
        self.auto_calib_found_markers = {}  # marker_id -> (center_x, center_y)

        print("[AUTO CAL] Waiting for dashboard to display markers...")

    def _process_auto_calibration(self):
        """Process auto-calibration detection in the main loop (non-blocking).
        Accumulates detected markers across frames - once all 4 are found, computes homography."""
        if self.calib_mode != "auto_markers":
            return

        # Wait a bit for dashboard to render
        if time.time() - self.auto_calib_start_time < 1.5:
            return

        # Check if we have an RGB frame
        if self.latest_rgb_frame is None:
            self.auto_calib_attempt += 1
            if self.auto_calib_attempt % 30 == 0:  # Log every 30 attempts (~1 second at 30fps)
                print(f"[AUTO CAL] Waiting for RGB frame... (attempt {self.auto_calib_attempt})")
            return

        rgb_frame = self.latest_rgb_frame.copy()
        self.latest_rgb_frame = None  # Consume the frame
        self.auto_calib_attempt += 1

        # Detect markers
        # Flip horizontally for detection (match web dashboard orientation), then map back
        rgb_frame_flipped = cv2.flip(rgb_frame, 1)
        corners, ids, rejected = self.auto_calib_aruco_detector.detectMarkers(rgb_frame_flipped)

        if ids is not None:
            found_ids = set(ids.flatten())
            print(f"[AUTO CAL] Attempt {self.auto_calib_attempt}/{self.max_retries}: Detected {len(ids)} markers: {sorted(list(found_ids))}")

            # Save debug image on every detection attempt (so user can see why it fails)
            debug_frame = cv2.aruco.drawDetectedMarkers(rgb_frame_flipped.copy(), corners, ids)
            debug_path = os.path.join("/home/radar/libfreenect2", "debug_autocal.png")
            cv2.imwrite(debug_path, debug_frame)
            print(f"[AUTO CAL] Saved debug image to {debug_path}")

            # Accumulate found marker centers across frames
            ids = ids.flatten()
            for i, marker_id in enumerate(ids):
                if marker_id in self.required_ids and marker_id not in self.auto_calib_found_markers:
                    marker_corners = corners[i][0]
                    center_x_flipped = float(np.mean(marker_corners[:, 0]))
                    center_y = float(np.mean(marker_corners[:, 1]))
                    # Map back from flipped frame to original frame
                    center_x = 512 - 1 - center_x_flipped
                    self.auto_calib_found_markers[marker_id] = (center_x, center_y)
                    print(f"[AUTO CAL] Stored marker {marker_id} center: ({center_x:.1f}, {center_y:.1f})")

            # Check if we have all 4 markers accumulated
            if self.required_ids.issubset(self.auto_calib_found_markers.keys()):
                # Found all 4 markers across frames!
                kinect_pts = np.zeros((4, 2), dtype=np.float32)
                for marker_id in range(4):
                    kinect_pts[marker_id] = self.auto_calib_found_markers[marker_id]

                self._finalize_auto_calibration(kinect_pts)
                return
        else:
            print(f"[AUTO CAL] Attempt {self.auto_calib_attempt}/{self.max_retries}: 0 markers detected")
            debug_path = os.path.join("/home/radar/libfreenect2", "debug_autocal.png")
            cv2.imwrite(debug_path, rgb_frame_flipped)
            print(f"[AUTO CAL] Saved debug image to {debug_path}")

        # Check max retries
        if self.auto_calib_attempt >= self.max_retries:
            print(f"[AUTO CAL] Failed: Could not detect all 4 markers after {self.max_retries} attempts.", file=sys.stderr)
            self.calib_mode = None
            self.auto_calib_aruco_detector = None

    def _finalize_auto_calibration(self, kinect_pts):
        """Finalize auto-calibration with detected marker centers."""
        print(f"[AUTO CAL] Success! Detected marker centers (TL, TR, BR, BL):")
        for i in range(4):
            print(f"  Marker {i}: ({kinect_pts[i, 0]:.1f}, {kinect_pts[i, 1]:.1f})")

        # Projector marker positions (matching dashboard.html positions):
        # TL: top=160px, left=200px
        # TR: top=160px, right=200px
        # BR: bottom=160px, right=200px
        # BL: bottom=160px, left=200px
        proj_pts = np.array([
            [200, 160],                              # TL (ID 0)
            [PROJ_W - 200, 160],                     # TR (ID 1)
            [PROJ_W - 200, PROJ_H - 160],            # BR (ID 2)
            [200, PROJ_H - 160],                     # BL (ID 3)
        ], dtype=np.float32)

        # Compute homography: kinect -> projector (marker positions)
        H, status = cv2.findHomography(kinect_pts, proj_pts, cv2.RANSAC, 3.0)
        if H is None or status is None or np.sum(status) < 4:
            print("[AUTO CAL] Failed to compute homography (singular or degenerate)", file=sys.stderr)
            self.calib_mode = None
            self.auto_calib_aruco_detector = None
            return

        try:
            cond = np.linalg.cond(H)
            if cond > 1e12:
                print(f"[AUTO CAL] Warning: Homography condition number {cond:.1e} is very large.", file=sys.stderr)
        except Exception:
            pass

        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            print("[AUTO CAL] Failed to invert homography (singular matrix)", file=sys.stderr)
            self.calib_mode = None
            self.auto_calib_aruco_detector = None
            return

        self.homography_kinect_to_proj = H.astype(np.float64)
        self.homography_proj_to_kinect = H_inv.astype(np.float64)
        self.projector_calibrated = True

        # Recompute Kinect-space detection zones from inverse homography
        self._recompute_kinect_zones()

        self._save_projector_calibration()

        # Clear calibration mode
        self.calib_mode = None
        self.auto_calib_aruco_detector = None
        print("[AUTO CAL] Automatic calibration complete!")

    # -----------------------------------------------------------------------
    # Weather thread
    # -----------------------------------------------------------------------
    def _ensure_weather_thread(self):
        if self.weather_thread_started:
            return
        self.weather_thread_started = True
        t = threading.Thread(target=self._weather_loop, daemon=True)
        t.start()

    def _weather_loop(self):
        """Fetch weather from Open-Meteo every 15 minutes."""
        while self.running:
            try:
                req = urllib.request.Request(
                    WEATHER_URL,
                    headers={"User-Agent": "curl/8.0"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                current = data.get('current_weather', {})
                self.weather_data = {
                    'temp': current.get('temperature'),
                    'windspeed': current.get('windspeed'),
                    'weathercode': current.get('weathercode'),
                    'updated': time.time(),
                }
            except Exception as exc:
                print(f"[WEATHER] Failed: {exc}", file=sys.stderr)
            # Sleep in small increments so we can exit quickly on shutdown
            for _ in range(WEATHER_INTERVAL):
                if not self.running:
                    break
                time.sleep(1)

    def _load_ai_status(self):
        """Load AI status from shared JSON file."""
        try:
            if os.path.exists(AI_STATUS_FILE):
                with open(AI_STATUS_FILE, 'r', encoding='utf-8') as f:
                    self.ai_status = json.load(f)
        except Exception:
            pass

    def _weathercode_to_text(self, code):
        """Convert Open-Meteo weather code to Czech text."""
        codes = {
            0: "Jasno",
            1: "Jasno",
            2: "Polojasno",
            3: "Polojasno",
            45: "Mlha",
            48: "Mrazivá mlha",
            51: "Lehký déšť",
            53: "Déšť",
            55: "Silný déšť",
            56: "Lehký mrznoucí déšť",
            57: "Hustý mrznoucí déšť",
            61: "Mírný déšť",
            63: "Déšť",
            65: "Silný déšť",
            71: "Mírný sníh",
            73: "Sníh",
            75: "Hustý sníh",
            77: "Kroupy",
            80: "Přeháňky",
            81: "Přeháňky",
            82: "Silné přeháňky",
            95: "Bouřka",
            96: "Bouřka s kroupami",
            99: "Silná bouřka s kroupami",
        }
        return codes.get(code, "Nezname")

    def _pil_draw_text(self, frame, x, y, text, size, color=(255, 255, 255),
                      bg_color=None, bg_padding=4):
        """Draw text on a numpy BGR frame using PIL for proper UTF-8/diacritics support.
        Falls back to cv2.putText (ASCII only) if PIL or font fails.
        """
        if not PIL_AVAILABLE:
            # Fallback: cv2.putText (ASCII only, no diacritics)
            cv2.putText(frame, text.encode('ascii', 'replace').decode('ascii'),
                       (x, y), cv2.FONT_HERSHEY_SIMPLEX, size / 30.0, color, 2)
            return frame
        font = _get_pil_font(size)
        if font is None:
            cv2.putText(frame, text.encode('ascii', 'replace').decode('ascii'),
                       (x, y), cv2.FONT_HERSHEY_SIMPLEX, size / 30.0, color, 2)
            return frame

        try:
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            _pil_draw_text_on_img(pil_img, x, y, text, size, color, bg_color, bg_padding)
            rgb = np.array(pil_img)
            frame[:] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"[PIL] Text draw failed: {e}", file=sys.stderr)
            # Fallback to OpenCV
            cv2.putText(frame, text.encode('ascii', 'replace').decode('ascii'),
                       (x, y), cv2.FONT_HERSHEY_SIMPLEX, size / 30.0, color, 2)
        return frame


    # -----------------------------------------------------------------------
    # Projector frame
    # -----------------------------------------------------------------------
    def _create_projector_frame(self):
        """Create the projector window frame with time, weather, buttons, AI panel."""
        frame = np.zeros((PROJ_H, PROJ_W, 3), dtype=np.uint8)

        if self.projector_calibration_mode:
            corners = [
                (50, 50), (PROJ_W - 50, 50),
                (PROJ_W - 50, PROJ_H - 50), (50, PROJ_H - 50),
            ]
            for i, (cx, cy) in enumerate(corners):
                cv2.line(frame, (cx - 30, cy), (cx + 30, cy), (255, 255, 255), 3)
                cv2.line(frame, (cx, cy - 30), (cx, cy + 30), (255, 255, 255), 3)
                cv2.putText(frame, str(i + 1), (cx - 15, cy + 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
            cv2.putText(frame, "PROJECTOR CALIBRATION MODE",
                       (PROJ_W // 2 - 400, PROJ_H // 2 - 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
            cv2.putText(frame, "Click corners in 'Virtual Button' window: TL, TR, BR, BL",
                       (PROJ_W // 2 - 500, PROJ_H // 2 + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
        else:
            # Top bar: time + date (rendered with PIL for UTF-8/diacritics)
            now = datetime.datetime.now()
            time_str = now.strftime("%H:%M:%S")
            date_str = now.strftime("%d.%m.%Y")

            frame = self._pil_draw_text(frame, PROJ_W // 2 - 200, 30, time_str, 90,
                                       color=(255, 255, 255))
            frame = self._pil_draw_text(frame, PROJ_W // 2 - 150, 130, date_str, 40,
                                       color=(180, 180, 180))

            # Weather top right
            self._ensure_weather_thread()
            self._load_ai_status()
            if self.weather_data.get('temp') is not None:
                weather_text = f"{self.weather_data['temp']:.1f}°C  {self._weathercode_to_text(self.weather_data.get('weathercode', 0))}"
                frame = self._pil_draw_text(frame, PROJ_W - 700, 40, weather_text, 45,
                                           color=(100, 200, 255))

            # Draw all buttons via fixed tile layout
            if self.projector_calibrated:
                for btn in BUTTONS:
                    self._draw_button_on_projector(frame, btn)
            else:
                frame = self._pil_draw_text(frame, PROJ_W // 2 - 450, PROJ_H // 2,
                                           "Stisknete 'c' pro kalibraci projektoru", 50,
                                           color=(100, 100, 255))

            # AI status panel at bottom
            panel_h = 100
            panel_y = PROJ_H - panel_h
            cv2.rectangle(frame, (0, panel_y), (PROJ_W, PROJ_H), (20, 20, 40), -1)
            cv2.line(frame, (0, panel_y), (PROJ_W, panel_y), (100, 100, 150), 2)

            ai_text = self.ai_status.get('response', 'Pripraveno...')
            if len(ai_text) > 60:
                ai_text = ai_text[:57] + "..."
            frame = self._pil_draw_text(frame, 40, panel_y + 30,
                                       "AI: " + ai_text, 50,
                                       color=(0, 255, 200))

            q_text = self.ai_status.get('query', '')
            if q_text:
                if len(q_text) > 80:
                    q_text = q_text[:77] + "..."
                frame = self._pil_draw_text(frame, 40, panel_y + 95,
                                           "Dotaz: " + q_text, 35,
                                           color=(200, 200, 255))

        return frame

    def _draw_button_on_projector(self, frame, btn, return_coords=False):
        """Draw one button as a fixed clean tile on the projector window.

        Uses a fixed side-by-side grid (independent of any homography):
        3 rounded-rectangle tiles centered horizontally, evenly spaced,
        on a black background. Label and status drawn with PIL for diacritics.

        Args:
            frame: numpy BGR frame to draw on
            btn: button config dict
            return_coords: if True, return (bx, by, w, h) in projector coords instead of drawing

        Returns:
            If return_coords: (x, y, w, h) of the tile in projector coords
            Otherwise: None (draws on frame)
        """
        state = self.button_states[btn['id']]

        # Fixed grid: tiles centered horizontally, evenly spaced across width
        total_w = len(BUTTONS) * PROJ_BUTTON_W + (len(BUTTONS) - 1) * 60
        start_x = max(0, (PROJ_W - total_w) // 2)
        center_y = PROJ_H // 2

        idx = next(i for i, b in enumerate(BUTTONS) if b['id'] == btn['id'])
        bx = start_x + idx * (PROJ_BUTTON_W + 60)
        by = center_y - PROJ_BUTTON_H // 2

        if return_coords:
            return bx, by, PROJ_BUTTON_W, PROJ_BUTTON_H

        # Rounded rectangle fill (cv2 doesn't have rounded rect, so draw rect + circles)
        color = (0, 180, 0) if state['is_pressed'] else (70, 70, 70)
        border = (255, 255, 255) if state['is_pressed'] else (150, 150, 150)

        cx = bx + PROJ_BUTTON_W // 2
        cy = center_y

        # Fill rectangle
        cv2.rectangle(frame, (bx, by), (bx + PROJ_BUTTON_W, by + PROJ_BUTTON_H),
                     color, -1)
        cv2.rectangle(frame, (bx, by), (bx + PROJ_BUTTON_W, by + PROJ_BUTTON_H),
                     border, 4)
        # Corners rounded (draw circles at corners)
        r = PROJ_BUTTON_CORNER_RADIUS
        cv2.circle(frame, (bx + r, by + r), r, color, -1)
        cv2.circle(frame, (bx + PROJ_BUTTON_W - r, by + r), r, color, -1)
        cv2.circle(frame, (bx + r, by + PROJ_BUTTON_H - r), r, color, -1)
        cv2.circle(frame, (bx + PROJ_BUTTON_W - r, by + PROJ_BUTTON_H - r), r, color, -1)

        # Label centered with PIL (diacritics-safe)
        text = btn['label']
        frame = self._pil_draw_text(frame, cx - 100, cy - 40, text, 70,
                                   color=(255, 255, 255))

        # Status line under label (ASCII only)
        status_text = "PRESSED" if state['is_pressed'] else "IDLE"
        status_color = (0, 255, 0) if state['is_pressed'] else (150, 150, 150)
        cv2.putText(frame, status_text,
                   (cx - 50, cy + PROJ_BUTTON_H // 2 - 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

    # -----------------------------------------------------------------------
    # Main loop
    # -----------------------------------------------------------------------
    def run(self):
        """Main loop reading frames from stdin."""
        print("Virtual Button Live - Reading depth stream from stdin...")
        print(f"Buttons: {', '.join(b['label'] for b in BUTTONS)}")
        print(f"Valid depth range: {DEPTH_MIN}-{DEPTH_MAX} mm")
        print(f"Press threshold: {PRESS_THRESHOLD_MM}mm closer than baseline (per-pixel)")
        print(f"Calibration frames: {CALIBRATION_FRAMES}")
        print("Press 'r' to recalibrate, 'f' to flip, 'c' for projector cal, 'x' to clear proj cal, 'a' for auto-calibration, 'q' or ESC to quit\n")

        # Windows are set up in __init__

        # Frame sizes: KNCT = float32 512x424, KRGB = BGRX 512x424 = 4 bytes/pixel
        KNCT_FRAME_BYTES = DEPTH_H * DEPTH_W * 4  # 512 * 424 * 4 = 868352
        KRGB_FRAME_BYTES = DEPTH_H * DEPTH_W * 4  # 512 * 424 * 4 = 868352 (BGRX)

        # Store latest registered RGB frame for auto-calibration
        self.latest_rgb_frame = None

        # Need to modify global MAX_TOUCH_RATIO in key handler
        global MAX_TOUCH_RATIO

        while self.running:
            found, header_type = self._find_magic_header()
            if not found:
                print("\n[EOF] Stream ended")
                self.running = False
                break

            # Read frame based on header type
            if header_type == 'depth':
                expected_bytes = KNCT_FRAME_BYTES
            elif header_type == 'rgb':
                expected_bytes = KRGB_FRAME_BYTES
            else:
                print(f"\n[SKIP] Unknown header type: {header_type}")
                continue

            skip_rgb = (
                header_type == 'rgb'
                and self.calib_mode is None
                and self.latest_rgb_frame is not None
            )
            if skip_rgb:
                frame_bytes = getattr(self, '_rgb_discard_buf', None)
                if frame_bytes is None or len(frame_bytes) != expected_bytes:
                    frame_bytes = bytearray(expected_bytes)
                    self._rgb_discard_buf = frame_bytes
            else:
                frame_bytes = bytearray(expected_bytes)

            view = memoryview(frame_bytes)
            bytes_read = 0
            while bytes_read < expected_bytes:
                n = sys.stdin.buffer.readinto(view[bytes_read:])
                if not n:
                    print("\n[EOF] Stream ended")
                    self.running = False
                    break
                bytes_read += n
            del view

            if not self.running:
                break

            if bytes_read != expected_bytes:
                print(f"\n[SKIP] Partial frame read: {bytes_read}/{expected_bytes} bytes")
                continue

            if header_type == 'depth':
                # Parse depth frame
                frame_data = np.frombuffer(frame_bytes, dtype=np.float32)
                depth_frame = frame_data.reshape((DEPTH_H, DEPTH_W))

                display_frame = self.process_frame(depth_frame)

                # [WEB-ONLY] Staré OpenCV GUI vypnuto
                # cv2.imshow('Virtual Button', display_frame)
                # if not hasattr(self, '_web_mode') or not self._web_mode:
                #     proj_frame = self._create_projector_frame()
                #     cv2.imshow('Projector', proj_frame)
            elif header_type == 'rgb':
                # Parse registered RGB frame (BGRX format from libfreenect2)
                if not skip_rgb:
                    rgb_data = np.frombuffer(frame_bytes, dtype=np.uint8)
                    rgb_frame = rgb_data.reshape((DEPTH_H, DEPTH_W, 4))[:, :, :3]  # BGRX -> BGR
                    self.latest_rgb_frame = rgb_frame.copy()
                self.rgb_frame_count += 1
                if self.rgb_frame_count % 30 == 0:
                    if not getattr(self, "_rgb_logged", False):
                        self._rgb_logged = True
                        print("[RGB] Registered RGB stream active")

            # [WEB-ONLY] Bez OpenCV okna není potřeba cv2.waitKey
            # key = cv2.waitKey(1) & 0xFF
            key = 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('r'):
                self.recalibrate()
            elif key == ord('c'):
                self._start_projector_calibration()
            elif key == ord('x'):
                self._clear_projector_calibration()
            elif key == ord('a'):
                self.auto_calibrate()
            elif key == ord('+') or key == ord('='):  # '+' or '=' - adjust MIN_TOUCH_RATIO
                self._adjust_min_touch_ratio(+1)
                print(f"\n[THRESHOLD] Min touch ratio increased to {MIN_TOUCH_RATIO:.0%} (range: 5%-60%)")
            elif key == ord('-') or key == ord('_'):  # '-' or '_' - adjust MIN_TOUCH_RATIO
                self._adjust_min_touch_ratio(-1)
                print(f"\n[THRESHOLD] Min touch ratio decreased to {MIN_TOUCH_RATIO:.0%} (range: 5%-60%)")
            elif key == ord('w'):  # Zone offset Y up
                self.zone_offset_y -= 1
                self._save_zone_offsets()
                self._recompute_kinect_zones()
                print(f"\n[ZONE] Offset Y={self.zone_offset_y}")
            elif key == ord('s'):  # Zone offset Y down
                self.zone_offset_y += 1
                self._save_zone_offsets()
                self._recompute_kinect_zones()
                print(f"\n[ZONE] Offset Y={self.zone_offset_y}")
            elif key == ord('j'):  # Zone offset X left
                self.zone_offset_x -= 1
                self._save_zone_offsets()
                self._recompute_kinect_zones()
                print(f"\n[ZONE] Offset X={self.zone_offset_x}")
            elif key == ord('l'):  # Zone offset X right
                self.zone_offset_x += 1
                self._save_zone_offsets()
                self._recompute_kinect_zones()
                print(f"\n[ZONE] Offset X={self.zone_offset_x}")

            # Process auto-calibration if active (non-blocking, runs in main loop)
            self._process_auto_calibration()

        # [WEB-ONLY] cv2.destroyAllWindows()
        print("\n[EXIT] Virtual Button Live stopped")

    # -----------------------------------------------------------------------
    def _find_magic_header(self):
        """Scan stdin until magic header b'KNCT' or b'KRGB' is found.
        Returns (found, header_type) where header_type is 'depth' or 'rgb'."""
        headers = {b'KNCT': 'depth', b'KRGB': 'rgb'}
        buf = b''
        while len(buf) < 4:
            byte = sys.stdin.buffer.read(1)
            if not byte:
                return False, None
            buf += byte
            if len(buf) > 4:
                buf = buf[-4:]
        for h, t in headers.items():
            if buf == h:
                return True, t
        while True:
            byte = sys.stdin.buffer.read(1)
            if not byte:
                return False, None
            buf += byte
            buf = buf[-4:]
            for h, t in headers.items():
                if buf == h:
                    return True, t


# Global reference for HTTP handler
detector_ref = None


class DashboardHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        self.detector = detector_ref
        base_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
        super().__init__(*args, directory=base_dir, **kwargs)

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        req = str(args[0]) if len(args) >= 1 else ""
        code = str(args[1]) if len(args) >= 2 else ""
        if code in ("200", "204", "304") and (
            req.startswith("GET /state")
            or req.startswith("GET /depth.jpg")
            or req.startswith("GET /favicon.ico")
        ):
            return
        super().log_message(format, *args)

    def do_GET(self):
        self.path = self.path.split('?', 1)[0]
        if self.path == '/state':
            # Compute projector coords for each button from homography
            btn_coords = {}
            for btn in BUTTONS:
                bx, by, bw, bh = self.detector._draw_button_on_projector(None, btn, return_coords=True)
                btn_coords[btn['id']] = {
                    'x_pct': bx / PROJ_W * 100,
                    'y_pct': by / PROJ_H * 100,
                    'w_pct': bw / PROJ_W * 100,
                    'h_pct': bh / PROJ_H * 100,
                }
            depth_snap = None
            if self.detector and getattr(self.detector, 'last_depth_frame', None) is not None:
                with self.detector.depth_lock:
                    depth_snap = self.detector.last_depth_frame.copy()

            buttons_payload = []
            if self.detector:
                k_zones = getattr(self.detector, 'kinect_zones', {})
                for b in BUTTONS:
                    bid = b['id']
                    bs = self.detector.button_states.get(bid, {})
                    kz = k_zones.get(bid)
                    zone_pts = [[int(pt[0]), int(pt[1])] for pt in kz] if kz is not None and len(kz) == 4 else None

                    depth_mm = 0.0
                    if depth_snap is not None and zone_pts is not None:
                        xs = [pt[0] for pt in zone_pts]
                        ys = [pt[1] for pt in zone_pts]
                        x0, x1 = max(0, min(xs)), min(depth_snap.shape[1], max(xs) + 1)
                        y0, y1 = max(0, min(ys)), min(depth_snap.shape[0], max(ys) + 1)
                        if x1 > x0 and y1 > y0:
                            roi = depth_snap[y0:y1, x0:x1]
                            valid = roi[(roi >= 300) & (roi <= 4500)]
                            if valid.size > 0:
                                depth_mm = float(np.median(valid))
                    if depth_mm == 0.0:
                        bm = bs.get('baseline_map')
                        if bm is not None:
                            valid_bm = bm[(bm >= 300) & (bm <= 4500)]
                            if valid_bm.size > 0:
                                depth_mm = float(np.median(valid_bm))

                    buttons_payload.append({
                        "id": bid,
                        "label": b['label'],
                        "is_pressed": bool(bs.get('is_pressed', False)),
                        "cover_ratio": float(bs.get('last_cover_ratio', bs.get('cover_ratio', 0.0))),
                        "touch_ratio": float(bs.get('last_touch_ratio', bs.get('touch_ratio', 0.0))),
                        "near_ratio": float(bs.get('last_near_ratio', bs.get('near_ratio', 0.0))),
                        "depth": round(depth_mm, 1),
                        "proj": btn_coords[bid],
                        "zone": zone_pts,
                    })

            state = {
                "time": datetime.datetime.now().strftime("%H:%M"),
                "slider": self.detector.get_slider_state() if (self.detector and hasattr(self.detector, "get_slider_state")) else None,
                "pc_menu": self.detector.get_pc_menu_state() if (self.detector and hasattr(self.detector, "get_pc_menu_state")) else None,
                "date": datetime.datetime.now().strftime("%d. %m. %Y"),
                "weather": self.detector.weather_data if self.detector else {},
                "buttons": buttons_payload,
                "proj_cal_mode": self.detector.projector_calibration_mode if self.detector else False,
                "calib_mode": self.detector.calib_mode if self.detector else None,
                "ai": self.detector.ai_status if self.detector else {},
                "min_touch_ratio": getattr(self.detector, 'min_touch_ratio', 0.15) if self.detector else 0.15,
                "zone_offset_x": getattr(self.detector, 'zone_offset_x', 0) if self.detector else 0,
                "zone_offset_y": getattr(self.detector, 'zone_offset_y', 0) if self.detector else 0,
                "global_gesture_state": getattr(self.detector, 'global_gesture_state', 'IDLE') if self.detector else 'IDLE',
                "global_gesture_candidate_bid": getattr(self.detector, 'global_gesture_candidate_bid', None) if self.detector else None,
                "global_gesture_peak_touch_ratio": getattr(self.detector, 'global_gesture_peak_touch_ratio', 0.0) if self.detector else 0.0,
                "event_log": list(self.detector.event_log) if self.detector else [],
                "ha": dict(self.detector.ha_status) if self.detector and isinstance(getattr(self.detector, "ha_status", None), dict) else {"last": "IDLE", "entity": ""},
                "fps": round(float(getattr(self.detector, "fps", 0.0)), 1),
                "calib_ok": bool(self.detector.button_states and all(s.get("baseline_map") is not None for s in self.detector.button_states.values())) if self.detector else False,
                "proj_ok": bool(getattr(self.detector, "projector_calibrated", False) or getattr(self.detector, "projector_matrix", None) is not None or len(getattr(self.detector, "kinect_zones", {})) > 0) if self.detector else False,
            }
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(state, default=lambda o: o.tolist() if hasattr(o, 'tolist') else list(o) if hasattr(o, '__iter__') and not isinstance(o, (str, bytes)) else str(o)).encode())
        elif self.path.startswith('/marker/'):
            # Serve ArUco marker images
            try:
                marker_id = int(self.path.split('/')[-1].split('.')[0])
                if marker_id in [0, 1, 2, 3]:
                    self._serve_aruco_marker(marker_id)
                    return
            except (ValueError, IndexError):
                pass
            self.send_error(404, "Marker not found")
        elif self.path == '/control':
            # Serve control.html
            self.path = '/control.html'
            super().do_GET()
        elif self.path == '/depth.jpg':
            # Serve depth map as JPEG with TURBO colormap
            self._serve_depth_jpg()
        elif self.path == '/' or self.path == '/index.html':
            # Serve dashboard.html
            self.path = '/dashboard.html'
            super().do_GET()
        elif self.path == '/favicon.ico':
            # Ignore favicon
            self.send_response(204)
            self.end_headers()
        else:
            super().do_GET()

    def do_POST(self):
        self.path = self.path.split('?', 1)[0]
        if self.path == '/layout':
            # Receive precise marker/button positions from web dashboard
            content_length = int(self.headers.get('Content-Length', 0))
            raw = self.rfile.read(content_length)
            try:
                data = json.loads(raw.decode('utf-8'))
                # Expected: { "markers": { "0": [x,y], "1": [x,y], ... }, "buttons": { "all_off": [x,y,w,h], ... } }
                # For now just acknowledge
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"status": "ok", "received": True}).encode())
                print(f"[LAYOUT] Received layout update: {data}")
            except Exception as e:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"status": "error", "message": str(e)}).encode())
            return
        elif self.path == '/action':
            # Execute actions from control panel
            content_length = int(self.headers.get('Content-Length', 0))
            raw = self.rfile.read(content_length)
            try:
                data = json.loads(raw.decode('utf-8'))
                action = data.get('action')
                if not action:
                    self.send_response(400)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({"status": "error", "message": "Missing action"}).encode())
                    return

                result = self._execute_action(action, data)
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(result).encode())
            except Exception as e:
                print(f"[HTTP] Action error: {e}")
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"status": "error", "message": str(e)}).encode())
            return
        self.send_error(404, "Not found")

    def _execute_action(self, action, data):
        """Execute an action from the control panel."""
        if not self.detector:
            return {"status": "error", "message": "Detector not available"}

        try:
            if action == 'recalibrate':
                # Reset all button baselines
                for bid in self.detector.button_states:
                    self.detector.button_states[bid]['baseline'] = None
                    self.detector.button_states[bid]['calib_frames'] = 0
                    self.detector.button_states[bid]['calibrated'] = False
                self.detector._add_event("All baselines reset", "info")
                return {"status": "ok", "message": "All baselines reset"}

            elif action == 'clear_cal':
                # Clear projector calibration
                self.detector.projector_matrix = None
                self.detector.projector_calibrated = False
                self.detector.projector_calibration_mode = False
                self.detector.projector_points = []
                if os.path.exists(self.detector.calib_file):
                    os.remove(self.detector.calib_file)
                self.detector._add_event("Projector calibration cleared", "info")
                return {"status": "ok", "message": "Projector calibration cleared"}

            elif action == 'auto_cal':
                # Zařadí auto-kalibraci bezpečně do hlavního vlákna (mimo HTTP thread)
                cur_mode = getattr(self.detector, 'calib_mode', None)
                if cur_mode not in (None, '', 'NONE', 'IDLE'):
                    msg = f"Calibration already in progress ({cur_mode})"
                    print(f"[HTTP] auto_cal rejected: {msg}")
                    return {"status": "error", "message": msg}
                if getattr(self.detector, '_pending_auto_cal', False):
                    return {"status": "error", "message": "Auto-calibration already queued"}
                self.detector._auto_cal_prev_mode = cur_mode
                self.detector._pending_auto_cal = True
                self.detector.calib_mode = 'AUTO'
                self.detector._add_event("Auto-calibration queued (ArUco markers)", "info")
                print(f"[HTTP] auto_cal queued (prev calib_mode={cur_mode!r})")
                return {"status": "ok", "message": "Auto-calibration started"}

            elif action == 'min_touch':
                delta = float(data.get('delta', 0))
                step = max(-0.05, min(0.05, delta))
                if self.detector:
                    global MIN_TOUCH_RATIO
                    old = float(self.detector.min_touch_ratio)
                    new_val = round(max(0.05, min(0.60, old + step)), 2)
                    self.detector.min_touch_ratio = new_val
                    MIN_TOUCH_RATIO = new_val
                    self.detector._add_event(f"Min touch ratio: {old:.2f} -> {new_val:.2f}", "info")
                return {"status": "ok", "min_touch_ratio": float(self.detector.min_touch_ratio)}

            elif action == 'zone_offset':
                dx = int(data.get('dx', 0))
                dy = int(data.get('dy', 0))
                if self.detector:
                    if dx == 0 and dy == 0:
                        return {"status": "ok", "zone_offset_x": int(self.detector.zone_offset_x), "zone_offset_y": int(self.detector.zone_offset_y)}
                    old_x, old_y = self.detector.zone_offset_x, self.detector.zone_offset_y
                    self.detector.zone_offset_x += dx
                    self.detector.zone_offset_y += dy
                    if hasattr(self.detector, '_save_zone_offsets'):
                        self.detector._save_zone_offsets()
                    if hasattr(self.detector, '_recompute_kinect_zones'):
                        self.detector._recompute_kinect_zones()
                    self.detector._add_event(f"Zone offset: ({old_x},{old_y}) -> ({self.detector.zone_offset_x},{self.detector.zone_offset_y})", "info")
                return {"status": "ok", "zone_offset_x": int(self.detector.zone_offset_x), "zone_offset_y": int(self.detector.zone_offset_y)}

            else:
                return {"status": "error", "message": f"Unknown action: {action}"}

        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _serve_depth_jpg(self):
        """Serve depth map as JPEG with TURBO colormap and timestamp cache busting."""
        try:
            if not self.detector or not hasattr(self.detector, 'last_depth_frame') or self.detector.last_depth_frame is None:
                self.send_error(503, "No depth frame available")
                return

            with self.detector.depth_lock:
                depth_frame = self.detector.last_depth_frame.copy()

            # Normalize depth around calibrated wall baseline with TURBO colormap
            valid_mask = (depth_frame >= 300) & (depth_frame <= 4500)
            baselines = []
            for s in getattr(self.detector, 'button_states', {}).values():
                b = s.get('baseline')
                if s.get('calibrated') and b is not None:
                    arr = np.asarray(b, dtype=np.float32)
                    pos = arr[(arr >= 300) & (arr <= 4500)]
                    if pos.size > 0:
                        baselines.append(float(np.median(pos)))
            if baselines:
                wall_dist = float(np.median(baselines))
            elif np.any(valid_mask):
                wall_dist = float(np.median(depth_frame[valid_mask]))
            else:
                wall_dist = float(getattr(self.detector, 'wall_distance', 1500))
            min_depth = max(300.0, wall_dist - 350.0)
            max_depth = min(4500.0, wall_dist + 120.0)
            depth_norm = np.clip((depth_frame.astype(np.float32) - min_depth) / max(1.0, max_depth - min_depth), 0.0, 1.0)
            depth_uint8 = (depth_norm * 255).astype(np.uint8)
            depth_color = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_TURBO)
            depth_color[~valid_mask] = (15, 11, 9)  # #090B0F v BGR

            # Encode as JPEG
            _, jpg_data = cv2.imencode('.jpg', depth_color, [cv2.IMWRITE_JPEG_QUALITY, 85])

            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Cache-Control', 'no-cache, must-revalidate')
            self.send_header('ETag', str(int(time.time() * 1000)))
            self.end_headers()
            self.wfile.write(jpg_data.tobytes())
        except Exception as e:
            print(f"[HTTP] Error serving depth.jpg: {e}")
            self.send_error(500, str(e))

    def _serve_aruco_marker(self, marker_id):
        """Generate and serve an ArUco marker image with white quiet zone."""
        # Generate ArUco marker using OpenCV
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        # Marker size: 160px for the actual marker, plus quiet zone
        marker_size = 160
        marker_img = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_size)

        # Add white quiet zone border (20px on each side = 200px total)
        border_size = 20
        full_size = marker_size + 2 * border_size
        full_img = np.full((full_size, full_size), 255, dtype=np.uint8)  # White background
        full_img[border_size:border_size+marker_size, border_size:border_size+marker_size] = marker_img

        # Encode as PNG
        _, png_data = cv2.imencode('.png', full_img)

        self.send_response(200)
        self.send_header('Content-Type', 'image/png')
        self.send_header('Cache-Control', 'public, max-age=3600')
        self.end_headers()
        self.wfile.write(png_data.tobytes())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Virtual Button Live - Multi-button depth detection with projector overlay",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--proj-w", type=int, default=PROJ_W, help="Projector window width")
    parser.add_argument("--proj-h", type=int, default=PROJ_H, help="Projecter window height")
    parser.add_argument("--proj-x", type=int, default=PROJ_X, help="Projector window X position")
    parser.add_argument("--calib-file", type=str, default=PROJECTOR_CALIB_FILE, help="Projector calibration JSON file")
    parser.add_argument("--ai-status-file", type=str, default=AI_STATUS_FILE, help="AI status JSON file path")
    parser.add_argument("--preview", nargs='?', const="preview", default=None,
                       help="Preview mode: render one frame to preview_projector.png and preview_hud.png (no live stream needed)")
    parser.add_argument("--web", action="store_true", default=False,
                       help="Web dashboard mode: serve dashboard.html on http://localhost:8080 instead of OpenCV projector window")
    return parser.parse_args()


def main():
    args = parse_args()

    global PROJ_W, PROJ_H, PROJ_X, PROJECTOR_CALIB_FILE, AI_STATUS_FILE
    PROJ_W = args.proj_w
    PROJ_H = args.proj_h
    PROJ_X = args.proj_x
    PROJECTOR_CALIB_FILE = args.calib_file
    AI_STATUS_FILE = args.ai_status_file

    if args.preview is not None:
        # Preview mode - render static frames and exit
        preview_projector = "preview_projector.png" if args.preview == "preview" else args.preview.replace('.png', '_projector.png')
        preview_hud = "preview_hud.png" if args.preview == "preview" else args.preview.replace('.png', '_hud.png')
        run_preview(preview_projector, preview_hud)
        return

    detector = VirtualButtonDetector()
    if args.web:
        detector._web_mode = True
        detector._setup_http_server()
    detector.run()


def run_preview(projector_output="preview_projector.png", hud_output="preview_hud.png"):
    """Render static preview frames for UI inspection without live Kinect stream."""
    print(f"[PREVIEW] Rendering preview to {projector_output} and {hud_output}...")

    # Create dummy depth frame with some realistic structure
    depth_frame = np.zeros((DEPTH_H, DEPTH_W), dtype=np.float32)
    # Add a gradient background simulating a wall
    for y in range(DEPTH_H):
        depth_frame[y, :] = 1500 + (y / DEPTH_H) * 500  # 1500-2000mm gradient
    # Add some "button" regions at different depths
    # Three buttons at x positions matching BUTTONS config
    for btn in BUTTONS:
        bx = btn['x']
        by = btn['y']
        bw = btn['w']
        bh = btn['h']
        # Make button area slightly closer (like a hand hovering)
        depth_frame[by:by+bh, bx:bx+bw] = 1200  # 1200mm - closer

    # Add some noise
    noise = np.random.normal(0, 30, depth_frame.shape).astype(np.float32)
    depth_frame += noise
    depth_frame = np.clip(depth_frame, DEPTH_MIN, DEPTH_MAX)

    # Create detector instance (but don't setup windows)
    detector = VirtualButtonDetector()
    # Override window setup to not create actual windows
    cv2.namedWindow('Virtual Button', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Virtual Button', DEPTH_W, DEPTH_H + HUD_PANEL_HEIGHT)
    cv2.namedWindow('Projector', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Projector', PROJ_W, PROJ_H)

    # Manually load calibration
    detector._load_projector_calibration()
    detector._load_ai_status()
    detector._ensure_weather_thread()
    # Give weather thread a moment
    time.sleep(0.5)

    # Simulate calibration done for all buttons so we get nice HUD
    for state in detector.button_states.values():
        state['baseline_map'] = np.full((80, 80), 1500.0, dtype=np.float64)
        state['baseline_distance'] = 1500.0
        state['calibration_frame_count'] = CALIBRATION_FRAMES
        state['is_pressed'] = False

    # Simulate one button pressed for visual variety
    detector.button_states['pc_led']['is_pressed'] = True

    # Process the dummy frame to get button_results with kinect_pts
    display_frame = detector.process_frame(depth_frame)

    # Save HUD frame
    cv2.imwrite(hud_output, display_frame)
    print(f"[PREVIEW] Saved HUD preview: {hud_output}")

    # Create and save projector frame
    proj_frame = detector._create_projector_frame()
    cv2.imwrite(projector_output, proj_frame)
    print(f"[PREVIEW] Saved Projector preview: {projector_output}")

    cv2.destroyAllWindows()
    print("[PREVIEW] Done.")


if __name__ == "__main__":
    main()