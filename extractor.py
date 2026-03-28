import cv2
import time
from typing import Iterator, Optional, Tuple, List, Dict, Any
import numpy as np


class FaceAnalyzer:
    """Face analysis using OpenCV's built-in Haar Cascade."""

    def __init__(self):
        """Initialize with Haar Cascade classifiers."""
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces in a frame using Haar Cascade."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces with tuned parameters
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        return [(*f,) for f in faces]

    def _estimate_age_and_gender(self, face_roi: np.ndarray) -> Dict[str, Any]:
        """Estimate age and gender from face ROI using simple heuristics."""

        # Gender estimation based on facial features (simplified)
        # For accurate results, ML models would be needed
        h, w = face_roi.shape[:2]
        face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if len(face_roi.shape) == 3 else face_roi

        # Simple heuristic based on brightness and variance
        mean_brightness = np.mean(face_gray)
        std_dev = np.std(face_gray)

        # Estimate gender based on brightness (crude approximation)
        gender = "Unknown"
        gender_confidence = 0.3

        # Estimate age bucket (crude heuristic)
        # Younger faces tend to have higher contrast
        if std_dev < 40:
            age = "25-32"
        elif std_dev < 55:
            age = "38-43"
        else:
            age = "48-53"

        # Simple emotion estimation based on brightness distribution
        # This is a placeholder - real emotion detection needs CNN
        emotion_idx = int((mean_brightness / 255) * 6)
        emotion_idx = max(0, min(6, emotion_idx))
        emotion = self.EMOTION_LABELS[emotion_idx]

        return {
            'age': age,
            'gender': gender,
            'gender_confidence': gender_confidence,
            'emotion': emotion,
            'emotion_confidence': 0.3,
            'dominant_emotion': emotion
        }


class FrameExtractor:
    """Core frame extraction and face analysis logic."""

    def __init__(self, frame_sample_rate: int = 30, max_faces: int = 10,
                 confidence_threshold: float = 0.5):
        """
        Initialize the frame extractor.

        Args:
            frame_sample_rate: Extract every Nth frame
            max_faces: Maximum faces to detect per frame
            confidence_threshold: Minimum confidence for face detection
        """
        self.frame_sample_rate = frame_sample_rate
        self.max_faces = max_faces
        self.confidence_threshold = confidence_threshold
        self.analyzer = FaceAnalyzer()

    def extract_faces_from_frame(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Extract face information from a single frame.

        Args:
            frame: numpy array of image (BGR format from OpenCV)

        Returns:
            List of dictionaries containing face information
        """
        results = []

        # Detect faces
        faces = self.analyzer.detect_faces(frame)

        for face_box in faces[:self.max_faces]:
            x, y, w, h = face_box

            # Ensure face ROI is valid
            if w <= 0 or h <= 0:
                continue

            face_roi = frame[y:y+h, x:x+w]
            if face_roi.size == 0:
                continue

            try:
                face_info = self.analyzer._estimate_age_and_gender(face_roi)
                face_info['bbox'] = {'x': int(x), 'y': int(y), 'width': int(w), 'height': int(h)}
                results.append(face_info)
            except Exception as e:
                # Skip failed face analysis
                pass

        return results

    def process_frame(self, frame: np.ndarray, frame_number: int,
                      timestamp: float) -> Dict[str, Any]:
        """
        Process a single frame and extract face information.

        Args:
            frame: numpy array of image
            frame_number: Current frame number
            timestamp: Current timestamp in seconds

        Returns:
            Dictionary with frame info and detected faces
        """
        faces = self.extract_faces_from_frame(frame)

        return {
            'frame_number': frame_number,
            'timestamp': round(timestamp, 3),
            'face_count': len(faces),
            'faces': faces
        }

    def process_video(self, source_iterator: Iterator[Tuple[np.ndarray, int, float]],
                      progress_callback=None) -> List[Dict[str, Any]]:
        """
        Process all frames from a source iterator.

        Args:
            source_iterator: Iterator yielding (frame, frame_number, timestamp)
            progress_callback: Optional callback(frames_processed, total_frames)

        Returns:
            List of results for each sampled frame
        """
        results = []
        frames_processed = 0

        for frame, frame_num, timestamp in source_iterator:
            if frames_processed % self.frame_sample_rate == 0:
                result = self.process_frame(frame, frame_num, timestamp)
                if result['face_count'] > 0:
                    results.append(result)

            frames_processed += 1

            if progress_callback and frames_processed % 100 == 0:
                progress_callback(frames_processed, None)

        return results
