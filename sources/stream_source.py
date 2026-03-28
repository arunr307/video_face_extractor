import cv2
import time
from typing import Iterator, Tuple, Optional
import numpy as np

class StreamSource:
    """Handles streaming video sources (RTSP, HTTP, etc.)."""

    def __init__(self, stream_url: str, timeout: int = 30):
        """
        Initialize stream source.

        Args:
            stream_url: URL of the stream (rtsp://, http://, etc.)
            timeout: Connection timeout in seconds
        """
        self.stream_url = stream_url
        self.timeout = timeout
        self.cap = None
        self.start_time = None
        self.fps = 30  # Default fps for streams

    def open(self) -> bool:
        """Open the stream and return success status."""
        # Set up OpenCV to read from stream
        self.cap = cv2.VideoCapture(self.stream_url)

        # Configure stream buffer
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            return False

        # Try to get FPS from stream
        stream_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if stream_fps > 0:
            self.fps = stream_fps

        self.start_time = time.time()
        return True

    def close(self):
        """Release the stream."""
        if self.cap:
            self.cap.release()
            self.cap = None

    def get_info(self) -> dict:
        """Get stream information."""
        if self.cap:
            width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            fps = self.cap.get(cv2.CAP_PROP_FPS)
        else:
            width, height, fps = None, None, None

        return {
            'fps': fps if fps > 0 else self.fps,
            'width': width,
            'height': height,
            'source_type': 'stream',
            'stream_url': self.stream_url
        }

    def __iter__(self) -> Iterator[Tuple[np.ndarray, int, float]]:
        """Iterate through stream frames."""
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError("Stream not opened. Call open() first.")

        frame_num = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                # Stream ended or connection lost
                break

            timestamp = time.time() - self.start_time
            yield frame, frame_num, timestamp
            frame_num += 1

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
