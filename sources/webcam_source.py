import cv2
import time
from typing import Iterator, Tuple, Optional
import numpy as np

class WebcamSource:
    """Handles webcam capture for real-time face detection."""

    def __init__(self, camera_index: int = 0, target_fps: int = 30):
        """
        Initialize webcam source.

        Args:
            camera_index: Index of the camera (0 = default webcam)
            target_fps: Target frames per second for capture
        """
        self.camera_index = camera_index
        self.target_fps = target_fps
        self.cap = None
        self.start_time = None

    def open(self) -> bool:
        """Open the webcam and return success status."""
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            return False

        # Set camera properties for consistent capture
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.start_time = time.time()
        return True

    def close(self):
        """Release the webcam."""
        if self.cap:
            self.cap.release()
            self.cap = None

    def get_info(self) -> dict:
        """Get webcam information."""
        if self.cap:
            width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            fps = self.cap.get(cv2.CAP_PROP_FPS)
        else:
            width, height, fps = None, None, None

        return {
            'fps': fps,
            'width': width,
            'height': height,
            'source_type': 'webcam',
            'camera_index': self.camera_index
        }

    def _wait_for_frame(self):
        """Wait to achieve target FPS."""
        frame_time = 1.0 / self.target_fps
        elapsed = time.time() - self.start_time if self.start_time else 0
        expected_time = (self.frame_count * frame_time) if hasattr(self, 'frame_count') else 0

        sleep_time = expected_time - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    def __iter__(self) -> Iterator[Tuple[np.ndarray, int, float]]:
        """Iterate through webcam frames."""
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError("Webcam not opened. Call open() first.")

        self.frame_count = 0
        while True:
            self._wait_for_frame()

            ret, frame = self.cap.read()
            if not ret:
                break

            timestamp = time.time() - self.start_time
            yield frame, self.frame_count, timestamp
            self.frame_count += 1

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
