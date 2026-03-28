import cv2
from typing import Iterator, Tuple, Optional
import numpy as np

class FileSource:
    """Handles video file processing."""

    def __init__(self, file_path: str):
        """
        Initialize with a video file path.

        Args:
            file_path: Path to the video file
        """
        self.file_path = file_path
        self.cap = None
        self.fps = None
        self.total_frames = None
        self.duration = None

    def open(self) -> bool:
        """Open the video file and return success status."""
        self.cap = cv2.VideoCapture(self.file_path)
        if not self.cap.isOpened():
            return False

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.fps > 0:
            self.duration = self.total_frames / self.fps
        return True

    def close(self):
        """Release the video capture."""
        if self.cap:
            self.cap.release()
            self.cap = None

    def get_info(self) -> dict:
        """Get video file information."""
        return {
            'fps': self.fps,
            'total_frames': self.total_frames,
            'duration_seconds': self.duration,
            'source_type': 'file'
        }

    def __iter__(self) -> Iterator[Tuple[np.ndarray, int, float]]:
        """Iterate through all frames in the video."""
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError("Video file not opened. Call open() first.")

        frame_num = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            timestamp = frame_num / self.fps if self.fps > 0 else 0
            yield frame, frame_num, timestamp
            frame_num += 1

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
