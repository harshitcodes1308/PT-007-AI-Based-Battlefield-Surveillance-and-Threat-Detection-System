"""Video input (file, camera, network stream) and frame preprocessing."""

from __future__ import annotations

from pathlib import Path

import cv2

STREAM_SCHEMES = ("rtsp://", "rtmp://", "http://", "https://", "udp://")


class VideoSource:
    """A thin wrapper over cv2.VideoCapture that knows whether the input is live."""

    def __init__(self, source: str | int | Path) -> None:
        if isinstance(source, str) and source.strip().isdigit():
            source = int(source.strip())
        self.is_live = isinstance(source, int) or (
            isinstance(source, str) and source.lower().startswith(STREAM_SCHEMES)
        )
        self._capture = cv2.VideoCapture(source if isinstance(source, int) else str(source))
        if not self._capture.isOpened():
            self._capture.release()
            if self.is_live:
                raise ValueError("Could not open the camera or stream. Check the address and camera permission.")
            raise ValueError("Unsupported or unreadable video. Upload a valid MP4, MOV, or AVI file.")

        self.fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        self.total_frames = 0 if self.is_live else max(0, int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._pending = None
        if self.is_live:
            # Cameras and streams often report no usable metadata until a frame arrives.
            ok, frame = self._capture.read()
            if not ok:
                self.release()
                raise ValueError("The camera or stream opened but returned no frames.")
            self._pending = frame
            self.height, self.width = frame.shape[:2]
            if not 1 <= self.fps <= 120:
                self.fps = 25.0
        if self.fps <= 0 or self.width <= 0 or self.height <= 0:
            self.release()
            raise ValueError("The video has invalid metadata (zero FPS or frame dimensions).")

    def read(self):
        if self._pending is not None:
            frame, self._pending = self._pending, None
            return True, frame
        return self._capture.read()

    def release(self) -> None:
        self._capture.release()


class Preprocessor:
    """Optional enhancement applied before detection.

    ``enhance_contrast`` applies CLAHE to the lightness channel for hazy or dim
    footage. ``denoise`` applies a light Gaussian blur for noisy sensors.
    """

    def __init__(self, enhance_contrast: bool = False, denoise: bool = False) -> None:
        self.enhance_contrast = enhance_contrast
        self.denoise = denoise
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def __call__(self, frame):
        if self.denoise:
            frame = cv2.GaussianBlur(frame, (3, 3), 0)
        if self.enhance_contrast:
            lightness, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
            frame = cv2.cvtColor(cv2.merge((self._clahe.apply(lightness), a, b)), cv2.COLOR_LAB2BGR)
        return frame
