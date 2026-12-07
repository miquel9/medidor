"""Live camera viewer for the PC prototype of the live measuring mode.

Sources accepted by OpenCV's ``VideoCapture``:

- a webcam index (``0``), or
- a network stream URL, e.g. the phone camera through an app such as
  "IP Webcam" (``http://<phone-ip>:8080/video``) or DroidCam.

It uses Tkinter for the window because the project depends on the *headless*
OpenCV build (no ``cv2.imshow``). Keys: ``espacio`` freeze/resume, ``s`` save,
``r`` reset tracking, ``q``/``Esc`` quit.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from medidor.catalog.models import Reference
from medidor.detection.preprocess import PreprocessConfig
from medidor.live.smoother import LiveState, MeasurementSmoother
from medidor.pipeline import MeasurementResult, draw_result, measure_image


class LatestFrameReader:
    """Read frames in a background thread, keeping only the most recent one.

    Network cameras buffer frames; processing them in order would add seconds
    of delay. Dropping stale frames keeps the preview real-time.
    """

    def __init__(self, source: int | str) -> None:
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la cámara: {source!r}")
        self._lock = threading.Lock()
        self._frame: NDArray[np.uint8] | None = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = np.asarray(frame, dtype=np.uint8)

    def latest(self) -> NDArray[np.uint8] | None:
        with self._lock:
            return self._frame

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self._cap.release()


def draw_live_overlay(
    frame: NDArray[np.uint8],
    result: MeasurementResult,
    state: LiveState,
    fps: float,
    frozen: bool,
) -> NDArray[np.uint8]:
    """Per-frame annotations plus a HUD with the smoothed, tracked measurement."""
    canvas = draw_result(frame, result)
    color = (60, 220, 60) if state.stable else (0, 200, 255)
    lines = []
    if state.length is not None and state.width is not None:
        lines.append(f"L {state.length.to_text(ascii_only=True)}")
        lines.append(f"A {state.width.to_text(ascii_only=True)}")
    status = "CONGELADO" if frozen else ("ESTABLE" if state.stable else "estabilizando")
    lines.append(f"{status} | {state.frames_used} fot. | {fps:.0f} fps")

    scale = max(0.6, frame.shape[1] / 1100)
    line_h = int(36 * scale)
    panel_w = max(
        cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] for t in lines
    ) + int(28 * scale)
    panel_h = line_h * len(lines) + int(16 * scale)
    roi = canvas[0:panel_h, 0:panel_w]
    canvas[0:panel_h, 0:panel_w] = (roi * 0.35).astype(np.uint8)  # darkened HUD panel
    y = int(34 * scale)
    for text in lines:
        cv2.putText(canvas, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
        y += line_h
    return canvas


class _LastFrame:
    """Most recent processed frame, kept for redrawing while frozen and for saving."""

    def __init__(self) -> None:
        self.frame: NDArray[np.uint8] | None = None
        self.canvas: NDArray[np.uint8] | None = None
        self.dirty = False
        self.state: LiveState | None = None
        self.result: MeasurementResult | None = None


def run_live(
    source: int | str,
    references: Sequence[Reference],
    *,
    reference_id: str | None,
    max_dimension: int = 960,
    save_dir: Path = Path("capturas"),
    window_width: int = 1100,
) -> None:
    """Open the camera and show live measurements until the user quits."""
    import tkinter as tk

    from PIL import Image, ImageTk

    reader = LatestFrameReader(source)
    smoother = MeasurementSmoother()
    config = PreprocessConfig(max_dimension=max_dimension)

    root = tk.Tk()
    root.title(
        "Medidor — vista en vivo  (espacio: congelar · s: guardar · r: reiniciar · q: salir)"
    )
    panel = tk.Label(root)
    panel.pack()
    status = tk.Label(root, anchor="w", font=("Segoe UI", 12))
    status.pack(fill="x")

    frozen = False
    last = _LastFrame()
    fps = 0.0
    photo_ref: list[ImageTk.PhotoImage] = []

    def _save() -> None:
        if last.canvas is None or last.state is None or last.result is None:
            return
        save_dir.mkdir(parents=True, exist_ok=True)
        stem = save_dir / f"medida_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        cv2.imwrite(str(stem.with_suffix(".jpg")), last.canvas)
        payload = {"live": last.state.model_dump(), "frame": last.result.model_dump()}
        stem.with_suffix(".json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        status.config(text=f"Guardado en {stem}.jpg / .json")

    def _on_key(event: tk.Event) -> None:
        nonlocal frozen
        key = event.keysym.lower()
        if key in ("q", "escape"):
            _close()
        elif key == "space":
            frozen = not frozen
            if last.frame is not None and last.result is not None and last.state is not None:
                last.canvas = draw_live_overlay(last.frame, last.result, last.state, fps, frozen)
                last.dirty = True
        elif key == "s":
            _save()
        elif key == "r":
            smoother.reset()

    def _close() -> None:
        reader.close()
        root.destroy()

    def _tick() -> None:
        nonlocal fps
        if not frozen:
            frame = reader.latest()
            if frame is not None:
                t0 = time.perf_counter()
                result = measure_image(
                    frame, references, reference_id=reference_id, preprocess=config
                )
                state = smoother.update(result)
                dt = time.perf_counter() - t0
                fps = 0.8 * fps + 0.2 * (1.0 / max(dt, 1e-3)) if fps else 1.0 / max(dt, 1e-3)
                canvas = draw_live_overlay(frame, result, state, fps, frozen)
                last.frame, last.canvas, last.state, last.result = frame, canvas, state, result
                last.dirty = True
                status.config(text=state.message or "; ".join(result.warnings))
        if last.canvas is not None and last.dirty:
            last.dirty = False
            canvas = last.canvas
            h, w = canvas.shape[:2]
            ratio = min(1.0, window_width / w)
            shown = cv2.resize(canvas, (int(w * ratio), int(h * ratio))) if ratio < 1 else canvas
            img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)))
            panel.config(image=img)
            photo_ref[:] = [img]  # keep a reference or Tk drops the image
        root.after(10, _tick)

    root.bind("<Key>", _on_key)
    root.protocol("WM_DELETE_WINDOW", _close)
    root.after(10, _tick)
    root.mainloop()
