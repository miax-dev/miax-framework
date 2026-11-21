"""Audio payloads and optional FFmpeg preparation."""

from .clip import AudioClip, PreparedAudio
from .ffmpeg import AudioError, FFmpegAudioProcessor

__all__ = ["AudioClip", "PreparedAudio", "AudioError", "FFmpegAudioProcessor"]
