r"""
Automated Live Frontend Walkthrough Demo Video Recorder
Records the REAL running Karachi Real Estate Price Prediction React Frontend + Flask ML Backend
at 1280x720 HD (24 fps, H.264 MP4) with smooth virtual cursor, click ripples, and step-by-step callouts.

Zero third-party automation packages required — drives installed Google Chrome directly via CDP.

Output:
    G:\projects university\Karachi Price App\demo\karachi_price_app_demo.mp4
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# =============================================================================
# CONFIGURATION
# =============================================================================
PROJECT_ROOT = Path(r"G:\projects university\Karachi Price App")
BACKEND_DIR = PROJECT_ROOT / "backend"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DEMO_DIR = PROJECT_ROOT / "demo"
DEMO_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_MP4 = DEMO_DIR / "karachi_price_app_demo.mp4"
CHROME_PROFILE = DEMO_DIR / "_chrome_profile"
PREVIEW_DIR = DEMO_DIR / "_preview_frames"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

WIDTH, HEIGHT = 1280, 720
FPS = 24
CDP_PORT = 9233
BACKEND_PORT = 5055
FRONTEND_PORT = 5179
BACKEND_URL = f"http://127.0.0.1:{BACKEND_PORT}"
FRONTEND_URL = f"http://127.0.0.1:{FRONTEND_PORT}"

NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


# =============================================================================
# FONTS
# =============================================================================
def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\calibrib.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf"]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_TITLE_LG = load_font(44, bold=True)
FONT_TITLE_MD = load_font(26, bold=True)
FONT_BODY = load_font(20, bold=False)
FONT_STEP_BADGE = load_font(15, bold=True)
FONT_CAPTION = load_font(18, bold=False)
FONT_CAPTION_BOLD = load_font(18, bold=True)
FONT_SMALL = load_font(15, bold=False)


# =============================================================================
# PURE-PYTHON RFC 6455 WEBSOCKET CLIENT FOR CHROME DEVTOOLS PROTOCOL
# =============================================================================
class CDPClient:
    def __init__(self, ws_url: str, timeout: float = 20.0) -> None:
        assert ws_url.startswith("ws://")
        rest = ws_url[len("ws://"):]
        host_port, path = rest.split("/", 1)
        path = "/" + path
        if ":" in host_port:
            host, port_str = host_port.split(":", 1)
            port = int(port_str)
        else:
            host, port = host_port, 80

        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self._buf = bytearray()
        self._msg_id = 0

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(handshake.encode("ascii"))

        header_data = bytearray()
        while b"\r\n\r\n" not in header_data:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake failed: connection closed")
            header_data.extend(chunk)

        sep = header_data.index(b"\r\n\r\n") + 4
        headers_text = header_data[:sep].decode("utf-8", errors="replace")
        if "101" not in headers_text.splitlines()[0]:
            raise RuntimeError(f"WebSocket upgrade rejected: {headers_text}")
        self._buf.extend(header_data[sep:])

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(65536, n - len(self._buf)))
            if not chunk:
                raise RuntimeError("WebSocket connection closed unexpectedly")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        length = len(payload)
        header = bytearray([0x81])  # FIN + text frame
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        mask = os.urandom(4)
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> str:
        fragments: list[bytes] = []
        while True:
            b1, b2 = self._read_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else None
            payload = self._read_exact(length)
            if mask:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))

            if opcode == 0x8:  # close
                raise RuntimeError("WebSocket closed by Chrome")
            if opcode == 0x9:  # ping -> pong
                continue
            if opcode == 0xA:  # pong
                continue

            fragments.append(payload)
            if fin:
                return b"".join(fragments).decode("utf-8", errors="replace")

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._msg_id += 1
        req_id = self._msg_id
        msg = {"id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self._send_text(json.dumps(msg))

        while True:
            raw = self._recv_message()
            data = json.loads(raw)
            if data.get("id") == req_id:
                if "error" in data:
                    raise RuntimeError(f"CDP error in {method}: {data['error']}")
                return data.get("result", {})

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


# =============================================================================
# DRAWING / COMPOSITING HELPERS
# =============================================================================
def draw_cursor(draw: ImageDraw.ImageDraw, x: float, y: float, ripple: float = 0.0) -> None:
    """Draw a crisp pointer arrow + optional gold click ripple (ripple in 0..1)."""
    ix, iy = int(round(x)), int(round(y))
    if ripple > 0.0:
        radius = int(10 + ripple * 26)
        alpha = int(max(0, (1.0 - ripple) * 230))
        draw.ellipse(
            [ix - radius, iy - radius, ix + radius, iy + radius],
            outline=(245, 184, 0, alpha),
            width=4,
        )
        inner_r = max(2, int(6 + ripple * 10))
        draw.ellipse(
            [ix - inner_r, iy - inner_r, ix + inner_r, iy + inner_r],
            fill=(245, 184, 0, int(alpha * 0.35)),
        )

    # Pointer arrow polygon with subtle drop shadow
    pts_shadow = [
        (ix + 2, iy + 2),
        (ix + 2, iy + 24),
        (ix + 8, iy + 18),
        (ix + 13, iy + 27),
        (ix + 17, iy + 25),
        (ix + 12, iy + 16),
        (ix + 19, iy + 16),
    ]
    pts = [(px - 2, py - 2) for px, py in pts_shadow]
    draw.polygon(pts_shadow, fill=(10, 20, 45, 130))
    draw.polygon(pts, fill=(255, 255, 255, 255), outline=(10, 31, 77, 255))


def overlay_caption_and_cursor(
    base_img: Image.Image,
    step_label: str,
    caption: str,
    cursor_pos: tuple[float, float] | None = None,
    ripple: float = 0.0,
    progress: float = 0.0,
) -> np.ndarray:
    """Composite cursor + bottom Navy/Gold step instruction bar onto a 1280x720 RGB frame."""
    frame = base_img.convert("RGBA")
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Cursor & ripple
    if cursor_pos is not None:
        draw_cursor(draw, cursor_pos[0], cursor_pos[1], ripple=ripple)

    # Bottom instructional bar
    bar_h = 54
    bar_top = HEIGHT - bar_h
    draw.rectangle([0, bar_top, WIDTH, HEIGHT], fill=(10, 31, 77, 232))
    draw.line([(0, bar_top), (WIDTH, bar_top)], fill=(245, 184, 0, 210), width=2)

    # Step badge pill
    badge_x, badge_y = 20, bar_top + 11
    badge_w, badge_h = 112, 30
    draw.rounded_rectangle(
        [badge_x, badge_y, badge_x + badge_w, badge_y + badge_h],
        radius=8,
        fill=(245, 184, 0, 255),
    )
    draw.text(
        (badge_x + badge_w // 2, badge_y + badge_h // 2),
        step_label,
        fill=(10, 31, 77, 255),
        font=FONT_STEP_BADGE,
        anchor="mm",
    )

    # Caption text
    draw.text(
        (badge_x + badge_w + 18, bar_top + 26),
        caption,
        fill=(255, 255, 255, 255),
        font=FONT_CAPTION,
        anchor="lm",
    )

    # Progress bar along bottom 4px
    prog_w = int(WIDTH * max(0.0, min(1.0, progress)))
    draw.rectangle([0, HEIGHT - 4, WIDTH, HEIGHT], fill=(255, 255, 255, 45))
    if prog_w > 0:
        draw.rectangle([0, HEIGHT - 4, prog_w, HEIGHT], fill=(245, 184, 0, 255))

    combined = Image.alpha_composite(frame, overlay).convert("RGB")
    return cv2.cvtColor(np.array(combined), cv2.COLOR_RGB2BGR)


def make_title_card(title: str, subtitle: str, bullets: list[str], badge_text: str) -> Image.Image:
    """Create a polished deep-navy + gold branded title/outro slide."""
    img = Image.new("RGB", (WIDTH, HEIGHT), (10, 31, 77))
    draw = ImageDraw.Draw(img)

    # Subtle vertical navy gradient
    for y in range(HEIGHT):
        t = y / HEIGHT
        r = int(8 + t * 10)
        g = int(24 + t * 22)
        b = int(64 + t * 44)
        draw.line([(0, y), (WIDTH, y)], fill=(r, g, b))

    # Decorative gold top & side accent bars
    draw.rectangle([0, 0, WIDTH, 8], fill=(245, 184, 0))
    draw.rounded_rectangle([84, 96, 84 + 340, 136], radius=10, fill=(245, 184, 0))
    draw.text((84 + 170, 116), badge_text, fill=(10, 31, 77), font=FONT_STEP_BADGE, anchor="mm")

    draw.text((84, 175), title, fill=(255, 255, 255), font=FONT_TITLE_LG)
    draw.text((84, 240), subtitle, fill=(245, 184, 0), font=FONT_TITLE_MD)

    # Divider
    draw.line([(84, 292), (WIDTH - 84, 292)], fill=(255, 255, 255), width=1)

    y_pos = 330
    for bullet in bullets:
        draw.ellipse([90, y_pos + 7, 102, y_pos + 19], fill=(245, 184, 0))
        draw.text((118, y_pos), bullet, fill=(228, 238, 255), font=FONT_BODY)
        y_pos += 48

    draw.text(
        (84, HEIGHT - 60),
        "Karachi Complete Data  •  Decision Tree Regressor + K-Means (K=3)  •  Flask + React",
        fill=(155, 180, 225),
        font=FONT_SMALL,
    )
    return img


# =============================================================================
# RECORDER ENGINE
# =============================================================================
class DemoRecorder:
    def __init__(self, cdp: CDPClient, writer: cv2.VideoWriter, total_est_frames: int = 1350) -> None:
        self.cdp = cdp
        self.writer = writer
        self.total_est_frames = total_est_frames
        self.frames_written = 0
        self.cursor = (640.0, 360.0)
        self.step_label = "STEP 1/9"
        self.caption = ""
        self.last_frame: Image.Image | None = None

    def set_step(self, step_label: str, caption: str) -> None:
        self.step_label = step_label
        self.caption = caption
        print(f"  [{step_label}] {caption}")

    def _progress(self) -> float:
        return min(1.0, self.frames_written / max(1, self.total_est_frames))

    def capture(self) -> Image.Image:
        res = self.cdp.call("Page.captureScreenshot", {"format": "jpeg", "quality": 92})
        raw = base64.b64decode(res["data"])
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if img.size != (WIDTH, HEIGHT):
            img = img.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        self.last_frame = img
        return img

    def write_raw_card(self, card_img: Image.Image, seconds: float) -> None:
        bgr = cv2.cvtColor(np.array(card_img), cv2.COLOR_RGB2BGR)
        count = max(1, int(round(seconds * FPS)))
        for _ in range(count):
            self.writer.write(bgr)
            self.frames_written += 1

    def write_current(self, seconds: float, refresh_first: bool = True, ripple: float = 0.0) -> None:
        img = self.capture() if (refresh_first or self.last_frame is None) else self.last_frame
        bgr = overlay_caption_and_cursor(
            img, self.step_label, self.caption, self.cursor, ripple=ripple, progress=self._progress()
        )
        count = max(1, int(round(seconds * FPS)))
        for _ in range(count):
            self.writer.write(bgr)
            self.frames_written += 1

    def capture_live_burst(self, duration_sec: float, samples: int = 10) -> None:
        """Capture real live browser frames during CSS/Framer Motion animations."""
        frames_per_sample = max(1, int(round((duration_sec * FPS) / max(1, samples))))
        sleep_between = max(0.02, duration_sec / max(1, samples) - 0.04)
        for _ in range(samples):
            img = self.capture()
            bgr = overlay_caption_and_cursor(
                img, self.step_label, self.caption, self.cursor, ripple=0.0, progress=self._progress()
            )
            for _ in range(frames_per_sample):
                self.writer.write(bgr)
                self.frames_written += 1
            time.sleep(sleep_between)

    def move_cursor(self, target_x: float, target_y: float, duration: float = 0.55) -> None:
        if self.last_frame is None:
            self.capture()
        assert self.last_frame is not None
        x0, y0 = self.cursor
        steps = max(6, int(round(duration * FPS)))
        for i in range(1, steps + 1):
            t = i / steps
            # Smooth cubic ease-in-out
            e = 3 * t * t - 2 * t * t * t
            cx = x0 + (target_x - x0) * e
            cy = y0 + (target_y - y0) * e
            self.cursor = (cx, cy)
            bgr = overlay_caption_and_cursor(
                self.last_frame, self.step_label, self.caption, self.cursor, progress=self._progress()
            )
            self.writer.write(bgr)
            self.frames_written += 1

    def eval_js(self, expr: str) -> Any:
        res = self.cdp.call(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": True},
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def get_rect(self, js_element_expr: str) -> dict[str, float]:
        rect = self.eval_js(
            f"""(() => {{
                const el = {js_element_expr};
                if (!el) return null;
                const r = el.getBoundingClientRect();
                return {{ x: r.left, y: r.top, w: r.width, h: r.height, cx: r.left + r.width/2, cy: r.top + r.height/2 }};
            }})()"""
        )
        if not rect:
            raise RuntimeError(f"Element not found for JS: {js_element_expr}")
        return rect

    def click_at(self, x: float, y: float, post_burst_sec: float = 0.45, samples: int = 6) -> None:
        self.move_cursor(x, y, duration=0.48)
        # Send real mouse click via CDP
        self.cdp.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
        self.cdp.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
        self.cdp.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})

        # Animate gold click ripple while capturing live page updates
        ripple_frames = 8
        for i in range(ripple_frames):
            img = self.capture() if (i in (1, 4, 7)) else (self.last_frame or self.capture())
            bgr = overlay_caption_and_cursor(
                img, self.step_label, self.caption, self.cursor, ripple=(i + 1) / ripple_frames, progress=self._progress()
            )
            self.writer.write(bgr)
            self.frames_written += 1

        if post_burst_sec > 0:
            self.capture_live_burst(post_burst_sec, samples=samples)

    def click_element(self, js_element_expr: str, post_burst_sec: float = 0.45, samples: int = 6) -> None:
        r = self.get_rect(js_element_expr)
        self.click_at(r["cx"], r["cy"], post_burst_sec=post_burst_sec, samples=samples)

    def type_chars(self, text: str, delay_frames: int = 2) -> None:
        for ch in text:
            self.cdp.call("Input.insertText", {"text": ch})
            time.sleep(0.03)
            img = self.capture()
            bgr = overlay_caption_and_cursor(
                img, self.step_label, self.caption, self.cursor, progress=self._progress()
            )
            for _ in range(delay_frames):
                self.writer.write(bgr)
                self.frames_written += 1

    def set_react_input(self, selector: str, value: str) -> None:
        self.eval_js(
            f"""(() => {{
                const el = document.querySelector({json.dumps(selector)});
                if (!el) return;
                const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
                setter.call(el, {json.dumps(value)});
                el.dispatchEvent(new Event('input', {{ bubbles: true }}));
                el.dispatchEvent(new Event('change', {{ bubbles: true }}));
            }})()"""
        )

    def set_react_select(self, selector: str, value: str) -> None:
        self.eval_js(
            f"""(() => {{
                const el = document.querySelector({json.dumps(selector)});
                if (!el) return;
                const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, 'value').set;
                setter.call(el, {json.dumps(value)});
                el.dispatchEvent(new Event('change', {{ bubbles: true }}));
            }})()"""
        )

    def smooth_scroll_to(self, target_y: float, steps: int = 16, frames_per_step: int = 2) -> None:
        start_y = float(self.eval_js("window.scrollY") or 0)
        for i in range(1, steps + 1):
            t = i / steps
            e = 3 * t * t - 2 * t * t * t
            cur_y = start_y + (target_y - start_y) * e
            self.eval_js(f"window.scrollTo({{ top: {cur_y:.1f}, behavior: 'instant' }})")
            time.sleep(0.025)
            img = self.capture()
            bgr = overlay_caption_and_cursor(
                img, self.step_label, self.caption, self.cursor, progress=self._progress()
            )
            for _ in range(frames_per_step):
                self.writer.write(bgr)
                self.frames_written += 1

    def save_preview(self, name: str) -> None:
        if self.last_frame is not None:
            bgr = overlay_caption_and_cursor(
                self.last_frame, self.step_label, self.caption, self.cursor, progress=self._progress()
            )
            cv2.imwrite(str(PREVIEW_DIR / f"{name}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])


# =============================================================================
# SERVICE LAUNCHERS
# =============================================================================
def wait_http(url: str, timeout: float = 40.0) -> None:
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            with NO_PROXY_OPENER.open(url, timeout=3) as resp:
                if resp.status < 500:
                    return
        except Exception as exc:
            last_err = exc
        time.sleep(0.5)
    raise TimeoutError(f"Service at {url} did not become ready within {timeout}s (last error: {last_err})")


def find_chrome() -> str:
    for path in CHROME_CANDIDATES:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Google Chrome or Microsoft Edge not found.")


def select_location_via_ui(rec: DemoRecorder, search_text: str, exact_label: str) -> None:
    # Click the searchable location button inside #predict-section
    rec.click_element(
        """document.querySelector('#predict-section form button[type="button"]')""",
        post_burst_sec=0.35,
        samples=4,
    )
    # Click the search input inside the open dropdown & type query
    rec.click_element(
        """document.querySelector('#predict-section input[placeholder*="Search"]')""",
        post_burst_sec=0.15,
        samples=2,
    )
    rec.type_chars(search_text, delay_frames=2)
    rec.write_current(0.45, refresh_first=True)
    # Click matching option button
    rec.click_element(
        f"""Array.from(document.querySelectorAll('#predict-section ul li button')).find(b => b.textContent.trim() === {json.dumps(exact_label)})""",
        post_burst_sec=0.35,
        samples=4,
    )


def set_stepper(rec: DemoRecorder, aria_dec: str, aria_inc: str, current: int, target: int) -> None:
    diff = target - current
    if diff == 0:
        return
    aria = aria_inc if diff > 0 else aria_dec
    for _ in range(abs(diff)):
        rec.click_element(
            f"""document.querySelector('#predict-section button[aria-label="{aria}"]')""",
            post_burst_sec=0.12,
            samples=2,
        )


# =============================================================================
# MAIN DEMO SCRIPT
# =============================================================================
def run_demo() -> None:
    procs: list[subprocess.Popen] = []
    cdp: CDPClient | None = None
    writer: cv2.VideoWriter | None = None

    try:
        # 1. Start Flask Backend on isolated demo port
        print(f"Starting Flask backend on {BACKEND_URL} ...")
        flask_env = os.environ.copy()
        flask_env["PORT"] = str(BACKEND_PORT)
        flask_proc = subprocess.Popen(
            [sys.executable, "app.py"],
            cwd=str(BACKEND_DIR),
            env=flask_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        procs.append(flask_proc)
        wait_http(f"{BACKEND_URL}/api/health", timeout=45.0)
        print("  -> Flask backend healthy!")

        # 2. Start Vite Frontend directly via Node on isolated demo port
        print(f"Starting Vite React frontend on {FRONTEND_URL} ...")
        vite_env = os.environ.copy()
        vite_env["VITE_API_URL"] = BACKEND_URL
        vite_proc = subprocess.Popen(
            ["node", r".\node_modules\vite\bin\vite.js", "--host", "127.0.0.1", "--port", str(FRONTEND_PORT)],
            cwd=str(FRONTEND_DIR),
            env=vite_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        procs.append(vite_proc)
        wait_http(FRONTEND_URL, timeout=45.0)
        print("  -> Vite frontend ready!")

        # 3. Launch Headless Chrome with Remote Debugging
        chrome_exe = find_chrome()
        if CHROME_PROFILE.exists():
            shutil.rmtree(CHROME_PROFILE, ignore_errors=True)
        CHROME_PROFILE.mkdir(parents=True, exist_ok=True)

        print(f"Launching headless Chromium: {chrome_exe}")
        chrome_proc = subprocess.Popen(
            [
                chrome_exe,
                "--headless=new",
                f"--remote-debugging-port={CDP_PORT}",
                f"--user-data-dir={CHROME_PROFILE}",
                f"--window-size={WIDTH},{HEIGHT}",
                "--force-device-scale-factor=1",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-networking",
                "--disable-gpu",
                "--no-proxy-server",
                "--hide-scrollbars",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        procs.append(chrome_proc)
        wait_http(f"http://127.0.0.1:{CDP_PORT}/json/list", timeout=25.0)

        with NO_PROXY_OPENER.open(f"http://127.0.0.1:{CDP_PORT}/json/list", timeout=5) as resp:
            targets = json.loads(resp.read().decode("utf-8"))
        page_target = next(t for t in targets if t.get("type") == "page")
        ws_url = page_target["webSocketDebuggerUrl"]

        cdp = CDPClient(ws_url, timeout=60.0)
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": WIDTH, "height": HEIGHT, "deviceScaleFactor": 1, "mobile": False},
        )
        print(f"Navigating Chrome to {FRONTEND_URL} ...")
        cdp.call("Page.navigate", {"url": FRONTEND_URL})

        # Wait for React + /api/locations + /api/stats + /api/featured to hydrate
        print("Waiting for frontend API data & images to load...")
        for _ in range(40):
            ready = cdp.call(
                "Runtime.evaluate",
                {
                    "expression": "document.querySelectorAll('article').length >= 3 && document.body.innerText.includes('34,228')",
                    "returnByValue": True,
                },
            ).get("result", {}).get("value")
            if ready:
                break
            time.sleep(0.4)
        time.sleep(1.2)  # let initial hero animations settle

        # 4. Initialize H.264 MP4 VideoWriter via Windows Media Foundation
        writer = cv2.VideoWriter(
            str(OUTPUT_MP4),
            cv2.CAP_MSMF,
            cv2.VideoWriter_fourcc(*"avc1"),
            FPS,
            (WIDTH, HEIGHT),
        )
        if not writer.isOpened():
            print("Falling back to mp4v codec...")
            writer = cv2.VideoWriter(
                str(OUTPUT_MP4),
                cv2.VideoWriter_fourcc(*"mp4v"),
                FPS,
                (WIDTH, HEIGHT),
            )
        assert writer.isOpened(), "Failed to initialize VideoWriter"

        rec = DemoRecorder(cdp, writer, total_est_frames=1400)

        # =====================================================================
        # INTRO TITLE SLIDE
        # =====================================================================
        print("Recording Intro Card...")
        intro_card = make_title_card(
            title="Karachi Real Estate Price Predictor",
            subtitle="Interactive Frontend Walkthrough & Live ML Test Demo",
            bullets=[
                "Stage 1: Decision Tree Regressor predicts listing price in PKR (R² = 0.8752)",
                "Stage 2: K-Means (K=3) classifies Affordable, Mid-Range & Premium tiers",
                "Step-by-step guide: Location search, Marla/Sq.Ft. switch, Validation & Featured Listings",
                "Trained on 34,228 cleaned Zameen.com Karachi listings (Aug 2018 – Jul 2019)",
            ],
            badge_text="LIVE FRONTEND DEMO GUIDE",
        )
        rec.write_raw_card(intro_card, seconds=3.0)

        # =====================================================================
        # STEP 1: LANDING HERO & PREDICTION CARD OVERVIEW
        # =====================================================================
        rec.set_step("STEP 1/9", "Welcome to Karachi Complete Data — explore the Mazar-e-Quaid Hero & Predict Price card.")
        rec.cursor = (260.0, 220.0)
        rec.write_current(2.4, refresh_first=True)
        rec.move_cursor(620.0, 490.0, duration=0.8)
        rec.write_current(1.2, refresh_first=False)
        rec.save_preview("01_hero_landing")

        # =====================================================================
        # STEP 2: SEARCHABLE LOCATION DROPDOWN (194 KARACHI LOCATIONS)
        # =====================================================================
        rec.set_step("STEP 2/9", "Click Location to search from 194 Karachi areas — let's pick 'Gulistan-e-Jauhar'.")
        select_location_via_ui(rec, "Gulistan", "Gulistan-e-Jauhar")
        rec.write_current(0.8, refresh_first=True)

        # =====================================================================
        # STEP 3: PROPERTY TYPE, SQFT/MARLA TOGGLE & BEDS/BATHS STEPPERS
        # =====================================================================
        rec.set_step("STEP 3/9", "Switch to 'Flat', test the Marla/Sq.Ft. area unit toggle, and set 2 Beds & 2 Baths.")
        # Select Flat
        r_sel = rec.get_rect("document.getElementById('property-type-select')")
        rec.click_at(r_sel["cx"], r_sel["cy"], post_burst_sec=0.15, samples=2)
        rec.set_react_select("#property-type-select", "Flat")
        rec.write_current(0.6, refresh_first=True)

        # Click Marla button to show conversion
        rec.click_element(
            """Array.from(document.querySelectorAll('#predict-section [role="group"] button')).find(b => b.textContent.trim() === 'Marla')""",
            post_burst_sec=0.3,
            samples=3,
        )
        r_area = rec.get_rect("document.getElementById('area-input')")
        rec.click_at(r_area["cx"], r_area["cy"], post_burst_sec=0.1, samples=2)
        rec.set_react_input("#area-input", "3.5")
        rec.write_current(1.1, refresh_first=True)

        # Switch back to Sq.Ft. and enter 950
        rec.click_element(
            """Array.from(document.querySelectorAll('#predict-section [role="group"] button')).find(b => b.textContent.trim() === 'Sq.Ft.')""",
            post_burst_sec=0.25,
            samples=3,
        )
        rec.set_react_input("#area-input", "950")
        rec.write_current(0.5, refresh_first=True)

        # Adjust Beds (4 -> 2) and Baths (4 -> 2)
        set_stepper(rec, "Decrease bedrooms", "Increase bedrooms", 4, 2)
        set_stepper(rec, "Decrease bathrooms", "Increase bathrooms", 4, 2)
        rec.write_current(0.6, refresh_first=True)

        # =====================================================================
        # STEP 4: CLICK PREDICT — AFFORDABLE FLAT RESULT & SEGMENT METER
        # =====================================================================
        rec.set_step("STEP 4/9", "Click gold 'Predict' — Stage 1 returns PKR 47.24 Lakh & Stage 2 assigns Affordable (Cluster 0).")
        rec.click_element(
            """document.querySelector('#predict-section button[type="submit"]')""",
            post_burst_sec=1.0,
            samples=10,
        )
        rec.smooth_scroll_to(260, steps=10, frames_per_step=2)
        rec.write_current(2.8, refresh_first=True)
        rec.save_preview("02_affordable_result")

        # =====================================================================
        # STEP 5: INLINE VALIDATION GUARD TEST
        # =====================================================================
        rec.set_step("STEP 5/9", "Inline validation catches invalid inputs — entering Area = 50 shows an instant warning.")
        rec.smooth_scroll_to(160, steps=8, frames_per_step=2)
        r_area = rec.get_rect("document.getElementById('area-input')")
        rec.click_at(r_area["cx"], r_area["cy"], post_burst_sec=0.1, samples=2)
        rec.set_react_input("#area-input", "50")
        rec.write_current(0.4, refresh_first=True)
        rec.click_element(
            """document.querySelector('#predict-section button[type="submit"]')""",
            post_burst_sec=0.5,
            samples=5,
        )
        rec.write_current(1.8, refresh_first=True)

        # =====================================================================
        # STEP 6: MID-RANGE (DHA DEFENCE) & PREMIUM (CLIFTON) LIVE TESTS
        # =====================================================================
        rec.set_step("STEP 6/9", "Test Mid-Range: House in DHA Defence (4,500 Sq.Ft., 5 Bed, 6 Bath) → PKR 6.65 Crore!")
        select_location_via_ui(rec, "DHA", "DHA Defence")
        rec.set_react_select("#property-type-select", "House")
        rec.set_react_input("#area-input", "4500")
        set_stepper(rec, "Decrease bedrooms", "Increase bedrooms", 2, 5)
        set_stepper(rec, "Decrease bathrooms", "Increase bathrooms", 2, 6)
        rec.click_element(
            """document.querySelector('#predict-section button[type="submit"]')""",
            post_burst_sec=1.0,
            samples=10,
        )
        rec.smooth_scroll_to(260, steps=8, frames_per_step=2)
        rec.write_current(2.3, refresh_first=True)
        rec.save_preview("03_midrange_result")

        rec.set_step("STEP 6/9", "Test Premium: House in Clifton (9,000 Sq.Ft., 6 Bed, 7 Bath) → PKR 12.77 Crore (Purple)!")
        rec.smooth_scroll_to(160, steps=6, frames_per_step=2)
        select_location_via_ui(rec, "Clifton", "Clifton")
        rec.set_react_input("#area-input", "9000")
        set_stepper(rec, "Decrease bedrooms", "Increase bedrooms", 5, 6)
        set_stepper(rec, "Decrease bathrooms", "Increase bathrooms", 6, 7)
        rec.click_element(
            """document.querySelector('#predict-section button[type="submit"]')""",
            post_burst_sec=1.0,
            samples=10,
        )
        rec.smooth_scroll_to(260, steps=8, frames_per_step=2)
        rec.write_current(2.4, refresh_first=True)
        rec.save_preview("04_premium_result")

        # =====================================================================
        # STEP 7: CATEGORY CARDS (HOUSES & FLATS QUICK SELECTOR)
        # =====================================================================
        rec.set_step("STEP 7/9", "Click 'Houses' or 'Flats' category cards to quickly pre-select property type in the form.")
        rec.smooth_scroll_to(720, steps=14, frames_per_step=2)
        rec.write_current(1.6, refresh_first=True)
        # Click the Flats category card
        rec.click_element(
            """Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Flats') && b.textContent.includes('View Listings'))""",
            post_burst_sec=0.8,
            samples=8,
        )
        rec.write_current(1.2, refresh_first=True)

        # =====================================================================
        # STEP 8: FEATURED REAL LISTINGS, INSIGHTS PANEL & "PREDICT THIS"
        # =====================================================================
        rec.set_step("STEP 8/9", "Explore Featured Real Listings & Karachi Insights (34,228 listings, 194 areas, PKR 1.3 Cr median).")
        rec.smooth_scroll_to(1090, steps=16, frames_per_step=2)
        rec.write_current(2.2, refresh_first=True)
        rec.save_preview("05_featured_insights")

        # Click Refresh Listings
        rec.set_step("STEP 8/9", "Click 'Refresh Listings' for new random Zameen properties, or click 'Predict this' to compare!")
        rec.click_element(
            """Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Refresh Listings'))""",
            post_burst_sec=0.8,
            samples=8,
        )
        rec.write_current(1.2, refresh_first=True)

        # Click "Predict this" on first Featured Card
        rec.click_element(
            """Array.from(document.querySelectorAll('article button')).find(b => b.textContent.includes('Predict this'))""",
            post_burst_sec=1.1,
            samples=10,
        )
        rec.smooth_scroll_to(260, steps=8, frames_per_step=2)
        rec.write_current(2.5, refresh_first=True)
        rec.save_preview("06_predict_this_compare")

        # =====================================================================
        # STEP 9: ABOUT TWO-STAGE MODEL, LIVE META.JSON METRICS & FOOTER
        # =====================================================================
        rec.set_step("STEP 9/9", "Scroll to 'About' to view the 3-step ML flow, live meta.json metrics (R² 87.5%), and Recharts graphs.")
        rec.smooth_scroll_to(1620, steps=18, frames_per_step=2)
        rec.write_current(2.4, refresh_first=True)
        rec.save_preview("07_about_model")

        rec.smooth_scroll_to(2150, steps=14, frames_per_step=2)
        rec.write_current(2.5, refresh_first=True)
        rec.save_preview("08_charts_footer")

        # =====================================================================
        # OUTRO CARD
        # =====================================================================
        print("Recording Outro Card...")
        outro_card = make_title_card(
            title="Start the App on Your PC in 2 Steps",
            subtitle="Complete University Project — Ready for Live Demo & Viva",
            bullets=[
                "Terminal 1 (Backend):   cd backend  →  python app.py   (http://localhost:5000)",
                "Terminal 2 (Frontend):  cd frontend →  npm run dev     (http://localhost:5173)",
                "Retrain Anytime:        cd backend  →  python train.py  (or run notebooks/training.ipynb)",
                "Note: 2018–19 Zameen.com asking prices — Academic decision-support tool only",
            ],
            badge_text="SETUP & QUICK LAUNCH",
        )
        rec.write_raw_card(outro_card, seconds=3.2)

        duration_s = rec.frames_written / FPS
        print(f"\nSUCCESS! Recorded {rec.frames_written} frames ({duration_s:.1f}s at {FPS} fps)")

    finally:
        if writer is not None:
            writer.release()
        if cdp is not None:
            cdp.close()
        for p in procs:
            try:
                p.terminate()
                p.wait(timeout=4)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        if CHROME_PROFILE.exists():
            shutil.rmtree(CHROME_PROFILE, ignore_errors=True)

    if OUTPUT_MP4.exists():
        mb = OUTPUT_MP4.stat().st_size / (1024 * 1024)
        print(f"Saved Demo Video: {OUTPUT_MP4} ({mb:.2f} MB)")


if __name__ == "__main__":
    run_demo()
