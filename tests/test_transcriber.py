"""
Unit Tests for Groq Whisper Transcriber Module

Tests stateless audio chunk transcription, rate limiting backoff handling,
file validation, and integration with ChunkStateManager.
"""

import unittest
from unittest.mock import MagicMock, patch, mock_open
import tempfile
import os
from pathlib import Path

from bot.transcriber import GroqTranscriber, transcribe_chunk, TranscriptionError
from bot.meeting_state import ChunkStateManager, ChunkState
from groq import RateLimitError, APIConnectionError


class DummyResponse:
    """Mock response from Groq transcription API."""
    def __init__(self, text="Test meeting transcription", duration=12.5, language="en", segments=None):
        self.text = text
        self.duration = duration
        self.language = language
        self.segments = segments or []


class TestTranscriber(unittest.TestCase):
    """Test suite for GroqTranscriber and transcribe_chunk function."""

    def setUp(self):
        """Set up temporary directory and test audio file."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.audio_path = Path(self.temp_dir.name) / "test_chunk.mp3"
        # Write dummy audio bytes
        self.audio_path.write_bytes(b"\xFF\xFB\x90\x44" * 100)

    def tearDown(self):
        """Clean up temporary test directory."""
        self.temp_dir.cleanup()

    @patch("bot.transcriber.Groq")
    def test_transcribe_success(self, mock_groq_class):
        """Test successful audio chunk transcription returns structured result."""
        mock_client = MagicMock()
        mock_groq_class.return_value = mock_client
        mock_client.audio.transcriptions.create.return_value = DummyResponse(
            text="Action item: finish the documentation.",
            duration=15.0,
            language="en"
        )

        transcriber = GroqTranscriber(api_key="gsk_dummy_key")
        result = transcriber.transcribe(str(self.audio_path))

        self.assertEqual(result["text"], "Action item: finish the documentation.")
        self.assertEqual(result["duration"], 15.0)
        self.assertEqual(result["language"], "en")
        self.assertEqual(result["filename"], "test_chunk.mp3")

    @patch("bot.transcriber.Groq")
    def test_file_validation_errors(self, mock_groq_class):
        """Test validation fails for non-existent, empty, or unsupported audio files."""
        transcriber = GroqTranscriber(api_key="gsk_dummy_key")

        # Non-existent file
        with self.assertRaises(TranscriptionError):
            transcriber.transcribe("non_existent_file.mp3")

        # Empty file
        empty_file = Path(self.temp_dir.name) / "empty.mp3"
        empty_file.write_bytes(b"")
        with self.assertRaises(TranscriptionError):
            transcriber.transcribe(str(empty_file))

        # Unsupported extension
        txt_file = Path(self.temp_dir.name) / "audio.txt"
        txt_file.write_bytes(b"hello")
        with self.assertRaises(TranscriptionError):
            transcriber.transcribe(str(txt_file))

    @patch("time.sleep", return_value=None)
    @patch("bot.transcriber.Groq")
    def test_rate_limit_backoff_and_retry_success(self, mock_groq_class, mock_sleep):
        """Test exponential backoff retries upon HTTP 429 RateLimitError and succeeds."""
        mock_client = MagicMock()
        mock_groq_class.return_value = mock_client

        # Mock rate limit error on first call, success on second
        rate_limit_err = RateLimitError(
            message="Rate limit reached",
            response=MagicMock(headers={"retry-after": "1.5"}),
            body={"error": {"message": "Rate limit reached"}}
        )
        mock_client.audio.transcriptions.create.side_effect = [
            rate_limit_err,
            DummyResponse(text="Transcribed after rate limit retry")
        ]

        transcriber = GroqTranscriber(api_key="gsk_dummy_key", max_retries=3, base_delay=0.1)
        result = transcriber.transcribe(str(self.audio_path))

        self.assertEqual(result["text"], "Transcribed after rate limit retry")
        self.assertEqual(mock_client.audio.transcriptions.create.call_count, 2)
        mock_sleep.assert_called_once_with(1.5)

    @patch("time.sleep", return_value=None)
    @patch("bot.transcriber.Groq")
    def test_rate_limit_exhaustion(self, mock_groq_class, mock_sleep):
        """Test raising TranscriptionError when rate limit retries are exhausted."""
        mock_client = MagicMock()
        mock_groq_class.return_value = mock_client

        rate_limit_err = RateLimitError(
            message="Rate limit reached",
            response=MagicMock(headers={}),
            body={"error": {"message": "Rate limit reached"}}
        )
        mock_client.audio.transcriptions.create.side_effect = rate_limit_err

        transcriber = GroqTranscriber(api_key="gsk_dummy_key", max_retries=3, base_delay=0.01)
        with self.assertRaises(TranscriptionError) as ctx:
            transcriber.transcribe(str(self.audio_path))

        self.assertIn("failed after 3 attempts", str(ctx.exception))
        self.assertEqual(mock_client.audio.transcriptions.create.call_count, 3)

    @patch("bot.transcriber.Groq")
    def test_transcribe_chunk_with_state_manager(self, mock_groq_class):
        """Test transcribe_chunk updating ChunkStateManager from RECORDED to TRANSCRIBED."""
        mock_client = MagicMock()
        mock_groq_class.return_value = mock_client
        mock_client.audio.transcriptions.create.return_value = DummyResponse(
            text="Meeting chunk discussion"
        )

        state_manager = ChunkStateManager()
        chunk = state_manager.register_chunk(file_path=str(self.audio_path), meeting_id="meet-1")

        success, result, error = transcribe_chunk(
            file_path=str(self.audio_path),
            state_manager=state_manager,
            chunk_id=chunk.chunk_id,
            api_key="gsk_dummy_key",
            save_transcript=True
        )

        self.assertTrue(success)
        self.assertIsNone(error)
        self.assertEqual(chunk.state, ChunkState.TRANSCRIBED)
        self.assertEqual(chunk.transcript_text, "Meeting chunk discussion")
        self.assertTrue(Path(chunk.transcript_path).exists())


if __name__ == "__main__":
    unittest.main()
