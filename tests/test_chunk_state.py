"""
Unit Tests for Chunk State Management in Meeting Bot

Tests the lifecycle, state transitions, and querying of audio chunks.
"""

import unittest
from bot.meeting_state import ChunkStateManager, ChunkState, AudioChunk, MeetingSession


class TestChunkState(unittest.TestCase):
    """Test suite for ChunkStateManager and AudioChunk model."""

    def setUp(self):
        """Initialize fresh ChunkStateManager before each test."""
        self.manager = ChunkStateManager()

    def test_register_chunk(self):
        """Test registering a new audio chunk initializes with RECORDED state."""
        chunk = self.manager.register_chunk(
            file_path="/path/to/chunk1.mp3",
            meeting_id="meeting-123",
            duration_seconds=30.0
        )
        self.assertIsNotNone(chunk.chunk_id)
        self.assertEqual(chunk.file_path, "/path/to/chunk1.mp3")
        self.assertEqual(chunk.meeting_id, "meeting-123")
        self.assertEqual(chunk.state, ChunkState.RECORDED)
        self.assertEqual(chunk.duration_seconds, 30.0)

    def test_state_transitions(self):
        """Test transitioning chunk through RECORDED -> TRANSCRIBING -> TRANSCRIBED."""
        chunk = self.manager.register_chunk(file_path="/path/to/chunk2.mp3")
        self.assertEqual(chunk.state, ChunkState.RECORDED)

        # Transition to TRANSCRIBING
        self.manager.update_chunk_state(chunk.chunk_id, ChunkState.TRANSCRIBING)
        self.assertEqual(chunk.state, ChunkState.TRANSCRIBING)

        # Transition to TRANSCRIBED
        self.manager.mark_transcribed(
            chunk_id=chunk.chunk_id,
            transcript_text="Hello world this is a test.",
            transcript_path="/path/to/chunk2.json"
        )
        self.assertEqual(chunk.state, ChunkState.TRANSCRIBED)
        self.assertEqual(chunk.transcript_text, "Hello world this is a test.")
        self.assertEqual(chunk.transcript_path, "/path/to/chunk2.json")
        self.assertIsNone(chunk.error_message)

    def test_failure_state(self):
        """Test recording failure error message and state transition to FAILED."""
        chunk = self.manager.register_chunk(file_path="/path/to/chunk3.mp3")
        self.manager.update_chunk_state(
            chunk.chunk_id,
            ChunkState.FAILED,
            error_message="API Rate Limit Exceeded"
        )
        self.assertEqual(chunk.state, ChunkState.FAILED)
        self.assertEqual(chunk.error_message, "API Rate Limit Exceeded")

    def test_query_by_meeting_and_state(self):
        """Test retrieving chunks filtered by meeting ID and lifecycle state."""
        c1 = self.manager.register_chunk("/chunk1.mp3", meeting_id="m1")
        c2 = self.manager.register_chunk("/chunk2.mp3", meeting_id="m1")
        c3 = self.manager.register_chunk("/chunk3.mp3", meeting_id="m2")

        self.manager.update_chunk_state(c1.chunk_id, ChunkState.TRANSCRIBED)
        self.manager.update_chunk_state(c2.chunk_id, ChunkState.FAILED)

        m1_chunks = self.manager.get_chunks_by_meeting("m1")
        self.assertEqual(len(m1_chunks), 2)

        transcribed = self.manager.get_chunks_by_state(ChunkState.TRANSCRIBED)
        self.assertEqual(len(transcribed), 1)
        self.assertEqual(transcribed[0].chunk_id, c1.chunk_id)

    def test_meeting_session_chunk_ids(self):
        """Test adding chunk IDs to a meeting session and avoiding duplicates."""
        session = MeetingSession(guild_id=1, voice_channel_id=2, text_channel_id=3, initiator_id=4)
        session.add_chunk("chunk-abc")
        session.add_chunk("chunk-abc")  # Duplicate
        session.add_chunk("chunk-def")
        self.assertEqual(len(session.chunk_ids), 2)
        self.assertIn("chunk-abc", session.chunk_ids)
        self.assertIn("chunk-def", session.chunk_ids)


if __name__ == "__main__":
    unittest.main()
