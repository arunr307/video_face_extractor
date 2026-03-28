#!/usr/bin/env python3
"""
Video Face Extractor CLI

Extract face information (age, gender, emotion) from video frames.
Supports video files, webcam, and streaming sources.
"""

import sys
import click
import time
from pathlib import Path
from typing import Optional

from extractor import FrameExtractor
from sources.file_source import FileSource
from sources.webcam_source import WebcamSource
from sources.stream_source import StreamSource
from output.formatters import get_formatter


@click.group()
@click.version_option(version='1.0.0')
def cli():
    """Video Face Extractor - Extract face information from video frames."""
    pass


@cli.command()
@click.argument('video_file', type=click.Path(exists=True))
@click.option('--output', '-o', default='results.json', help='Output file path')
@click.option('--format', '-f', 'output_format', type=click.Choice(['json', 'csv', 'txt']),
              default='json', help='Output format')
@click.option('--sample-rate', '-s', default=30, help='Process every Nth frame')
@click.option('--max-faces', '-m', default=10, help='Maximum faces per frame')
@click.option('--threshold', '-t', default=0.5, help='Confidence threshold')
def process(video_file: str, output: str, output_format: str,
            sample_rate: int, max_faces: int, threshold: float):
    """Process a video file and extract face information."""

    click.echo(f"Processing video: {video_file}")
    click.echo(f"Output: {output} (format: {output_format})")

    # Initialize components
    extractor = FrameExtractor(
        frame_sample_rate=sample_rate,
        max_faces=max_faces,
        confidence_threshold=threshold
    )

    # Open video file
    with FileSource(video_file) as source:
        info = source.get_info()
        click.echo(f"Video info: {info['total_frames']} frames, {info['fps']:.1f} fps, "
                   f"{info['duration_seconds']:.1f}s duration")

        # Process frames
        click.echo("Analyzing frames...")
        results = []
        frame_count = 0

        for frame, frame_num, timestamp in source:
            if frame_count % sample_rate == 0:
                result = extractor.process_frame(frame, frame_num, timestamp)
                if result['face_count'] > 0:
                    results.append(result)
                    click.echo(f"  Frame {frame_num}: {result['face_count']} face(s) detected")

            frame_count += 1

            if frame_count % 500 == 0:
                click.echo(f"  Processed {frame_count} frames...")

        # Save results
        metadata = {
            'video_file': video_file,
            'frames_processed': frame_count,
            'frames_with_faces': len(results),
            'sample_rate': sample_rate
        }
        metadata.update(info)

        formatter = get_formatter(output_format)
        formatter.save(results, metadata, output)

        click.echo(f"\nDone! Results saved to {output}")
        click.echo(f"Total faces detected: {sum(r['face_count'] for r in results)}")


@cli.command()
@click.option('--duration', '-d', default=30, help='Capture duration in seconds (0 = unlimited)')
@click.option('--output', '-o', default='webcam_results.json', help='Output file path')
@click.option('--format', '-f', 'output_format', type=click.Choice(['json', 'csv', 'txt']),
              default='json', help='Output format')
@click.option('--camera', '-c', default=0, help='Camera index')
def webcam(duration: int, output: str, output_format: str, camera: int):
    """Capture from webcam and extract face information in real-time."""

    click.echo(f"Starting webcam capture (camera {camera})")
    click.echo(f"Duration: {'unlimited' if duration == 0 else f'{duration}s'}")

    extractor = FrameExtractor(frame_sample_rate=10, max_faces=5)
    results = []
    start_time = time.time()

    try:
        with WebcamSource(camera_index=camera) as source:
            info = source.get_info()
            click.echo(f"Camera active: {info['width']}x{info['height']}")

            for frame, frame_num, timestamp in source:
                elapsed = time.time() - start_time
                if duration > 0 and elapsed >= duration:
                    break

                result = extractor.process_frame(frame, frame_num, timestamp)
                if result['face_count'] > 0:
                    results.append(result)
                    for face in result['faces']:
                        gender = face.get('gender', 'N/A')
                        age = face.get('age', 'N/A')
                        emotion = face.get('emotion', 'N/A')
                        click.echo(f"  [{elapsed:.1f}s] Face: {gender}, ~{age} years, emotion: {emotion}")

                if frame_num % 30 == 0:
                    click.echo(f"  Live... (frame {frame_num})")

    except KeyboardInterrupt:
        click.echo("\nInterrupted by user")

    # Save results
    if results:
        metadata = {
            'source_type': 'webcam',
            'camera_index': camera,
            'duration_seconds': time.time() - start_time,
            'frames_captured': len(results)
        }

        formatter = get_formatter(output_format)
        formatter.save(results, metadata, output)

        click.echo(f"\nDone! Results saved to {output}")
    else:
        click.echo("\nNo faces detected.")


@cli.command()
@click.argument('stream_url')
@click.option('--output', '-o', default='stream_results.json', help='Output file path')
@click.option('--format', '-f', 'output_format', type=click.Choice(['json', 'csv', 'txt']),
              default='json', help='Output format')
@click.option('--sample-rate', '-s', default=30, help='Process every Nth frame')
@click.option('--max-faces', '-m', default=10, help='Maximum faces per frame')
def stream(stream_url: str, output: str, output_format: str,
           sample_rate: int, max_faces: int):
    """Process a video stream (RTSP, HTTP) and extract face information."""

    click.echo(f"Connecting to stream: {stream_url}")

    extractor = FrameExtractor(
        frame_sample_rate=sample_rate,
        max_faces=max_faces
    )

    try:
        with StreamSource(stream_url) as source:
            if not source.cap or not source.cap.isOpened():
                click.echo("Error: Could not open stream", err=True)
                sys.exit(1)

            info = source.get_info()
            click.echo(f"Stream connected: {info.get('width', '?')}x{info.get('height', '?')} @ {info.get('fps', '?')} fps")

            results = []
            frame_count = 0

            click.echo("Analyzing stream...")
            for frame, frame_num, timestamp in source:
                if frame_count % sample_rate == 0:
                    result = extractor.process_frame(frame, frame_num, timestamp)
                    if result['face_count'] > 0:
                        results.append(result)
                        click.echo(f"  Frame {frame_num}: {result['face_count']} face(s) detected")

                frame_count += 1

                if frame_count % 500 == 0:
                    click.echo(f"  Processed {frame_count} frames...")

            # Save results
            metadata = {
                'stream_url': stream_url,
                'frames_processed': frame_count,
                'frames_with_faces': len(results),
                'sample_rate': sample_rate
            }

            formatter = get_formatter(output_format)
            formatter.save(results, metadata, output)

            click.echo(f"\nDone! Results saved to {output}")
            click.echo(f"Total faces detected: {sum(r['face_count'] for r in results)}")

    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


if __name__ == '__main__':
    cli()
