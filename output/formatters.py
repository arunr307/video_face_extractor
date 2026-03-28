import json
import csv
from typing import List, Dict, Any
from pathlib import Path

class OutputFormatter:
    """Base class for output formatters."""

    def format(self, results: List[Dict[str, Any]], metadata: Dict[str, Any]) -> str:
        """Format results to string."""
        raise NotImplementedError

    def save(self, results: List[Dict[str, Any]], metadata: Dict[str, Any], output_path: str):
        """Save formatted results to file."""
        content = self.format(results, metadata)
        Path(output_path).write_text(content)


class JSONFormatter(OutputFormatter):
    """JSON output formatter."""

    def format(self, results: List[Dict[str, Any]], metadata: Dict[str, Any]) -> str:
        output = {
            'metadata': metadata,
            'results': results
        }
        return json.dumps(output, indent=2)


class CSVFormatter(OutputFormatter):
    """CSV output formatter (flattened)."""

    def format(self, results: List[Dict[str, Any]], metadata: Dict[str, Any]) -> str:
        lines = []
        lines.append("frame_number,timestamp,face_count,face_age,face_gender,dominant_emotion")

        for frame in results:
            for face in frame.get('faces', []):
                lines.append(",".join([
                    str(frame['frame_number']),
                    str(frame['timestamp']),
                    str(frame['face_count']),
                    str(face.get('age', '')),
                    str(face.get('gender', '')),
                    str(face.get('emotion', ''))
                ]))

        return "\n".join(lines)


class TXTFormatter(OutputFormatter):
    """Human-readable text output formatter."""

    def format(self, results: List[Dict[str, Any]], metadata: Dict[str, Any]) -> str:
        lines = []

        # Header
        lines.append("=" * 60)
        lines.append("VIDEO FACE EXTRACTION REPORT")
        lines.append("=" * 60)

        # Metadata
        lines.append("\nSource Information:")
        for key, value in metadata.items():
            lines.append(f"  {key}: {value}")

        # Summary
        total_faces = sum(f['face_count'] for f in results)
        lines.append(f"\nTotal frames with faces: {len(results)}")
        lines.append(f"Total faces detected: {total_faces}")

        # Detailed results
        lines.append("\n" + "-" * 60)
        lines.append("DETAILED RESULTS")
        lines.append("-" * 60)

        for frame in results:
            lines.append(f"\nFrame {frame['frame_number']} @ {frame['timestamp']:.2f}s")
            lines.append(f"  Faces detected: {frame['face_count']}")

            for i, face in enumerate(frame['faces'], 1):
                lines.append(f"  Face {i}:")
                lines.append(f"    Age: {face.get('age', 'N/A')}")
                lines.append(f"    Gender: {face.get('gender', 'N/A')}")
                lines.append(f"    Emotion: {face.get('emotion', 'N/A')}")

        return "\n".join(lines)


def get_formatter(output_format: str) -> OutputFormatter:
    """Get formatter by name."""
    formatters = {
        'json': JSONFormatter,
        'csv': CSVFormatter,
        'txt': TXTFormatter
    }
    formatter_class = formatters.get(output_format.lower(), JSONFormatter)
    return formatter_class()
