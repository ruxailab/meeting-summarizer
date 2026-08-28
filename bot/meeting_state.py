from datetime import datetime, timezone
from enum import Enum
from typing import Optional, Dict, List
import uuid


class MeetingStatus(Enum):
    IDLE = "idle"
    RECORDING = "recording"
    ENDED = "ended"


class ChunkState(Enum):
    RECORDED = "recorded"
    TRANSCRIBING = "transcribing"
    TRANSCRIBED = "transcribed"
    FAILED = "failed"


class AudioChunk:
    """Represents a single recorded/compressed audio chunk and its transcription lifecycle."""
    
    def __init__(
        self,
        chunk_id: str,
        file_path: str,
        meeting_id: Optional[str] = None,
        state: ChunkState = ChunkState.RECORDED,
        duration_seconds: Optional[float] = None
    ):
        self.chunk_id = chunk_id
        self.file_path = file_path
        self.meeting_id = meeting_id
        self.state = state
        self.duration_seconds = duration_seconds
        self.transcript_text: Optional[str] = None
        self.transcript_path: Optional[str] = None
        self.error_message: Optional[str] = None
        self.created_at = datetime.now(timezone.utc)
        self.updated_at = datetime.now(timezone.utc)
        
    def set_state(self, state: ChunkState, error_message: Optional[str] = None) -> None:
        self.state = state
        self.error_message = error_message
        self.updated_at = datetime.now(timezone.utc)
        
    def set_transcribed(self, transcript_text: str, transcript_path: Optional[str] = None) -> None:
        self.state = ChunkState.TRANSCRIBED
        self.transcript_text = transcript_text
        self.transcript_path = transcript_path
        self.error_message = None
        self.updated_at = datetime.now(timezone.utc)
        
    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "meeting_id": self.meeting_id,
            "file_path": self.file_path,
            "state": self.state.value,
            "duration_seconds": self.duration_seconds,
            "transcript_text": self.transcript_text,
            "transcript_path": self.transcript_path,
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }
        
    def __repr__(self) -> str:
        return (
            f"AudioChunk(id={self.chunk_id[:8]}, "
            f"file={self.file_path}, state={self.state.value})"
        )


class ChunkStateManager:
    """Tracks and manages lifecycle state of individual audio chunks."""
    
    def __init__(self):
        self._chunks: Dict[str, AudioChunk] = {}
        
    def register_chunk(
        self,
        file_path: str,
        meeting_id: Optional[str] = None,
        chunk_id: Optional[str] = None,
        duration_seconds: Optional[float] = None
    ) -> AudioChunk:
        chunk_id = chunk_id or str(uuid.uuid4())
        chunk = AudioChunk(
            chunk_id=chunk_id,
            file_path=file_path,
            meeting_id=meeting_id,
            state=ChunkState.RECORDED,
            duration_seconds=duration_seconds
        )
        self._chunks[chunk_id] = chunk
        return chunk
        
    def get_chunk(self, chunk_id: str) -> Optional[AudioChunk]:
        return self._chunks.get(chunk_id)
        
    def update_chunk_state(
        self,
        chunk_id: str,
        state: ChunkState,
        error_message: Optional[str] = None
    ) -> Optional[AudioChunk]:
        chunk = self._chunks.get(chunk_id)
        if chunk:
            chunk.set_state(state, error_message=error_message)
        return chunk
        
    def mark_transcribed(
        self,
        chunk_id: str,
        transcript_text: str,
        transcript_path: Optional[str] = None
    ) -> Optional[AudioChunk]:
        chunk = self._chunks.get(chunk_id)
        if chunk:
            chunk.set_transcribed(transcript_text, transcript_path)
        return chunk
        
    def get_chunks_by_meeting(self, meeting_id: str) -> List[AudioChunk]:
        return [c for c in self._chunks.values() if c.meeting_id == meeting_id]
        
    def get_chunks_by_state(self, state: ChunkState) -> List[AudioChunk]:
        return [c for c in self._chunks.values() if c.state == state]
        
    def get_all_chunks(self) -> Dict[str, AudioChunk]:
        return self._chunks.copy()


class MeetingSession:
    def __init__(
        self,
        guild_id: int,
        voice_channel_id: int,
        text_channel_id: int,
        initiator_id: int
    ):
        self.meeting_id = str(uuid.uuid4())
        self.guild_id = guild_id
        self.voice_channel_id = voice_channel_id
        self.text_channel_id = text_channel_id
        self.initiator_id = initiator_id
        self.start_timestamp = datetime.now(timezone.utc)
        self.end_timestamp: Optional[datetime] = None
        self.status = MeetingStatus.RECORDING
        self.recording_path: Optional[str] = None
        self.chunk_ids: List[str] = []
        
    def add_chunk(self, chunk_id: str) -> None:
        if chunk_id not in self.chunk_ids:
            self.chunk_ids.append(chunk_id)
        
    def end(self) -> None:
        self.status = MeetingStatus.ENDED
        self.end_timestamp = datetime.now(timezone.utc)
        
    def duration_seconds(self) -> Optional[float]:
        if self.end_timestamp:
            return (self.end_timestamp - self.start_timestamp).total_seconds()
        return (datetime.now(timezone.utc) - self.start_timestamp).total_seconds()
    
    def __repr__(self) -> str:
        return (
            f"MeetingSession(id={self.meeting_id[:8]}, "
            f"guild={self.guild_id}, status={self.status.value})"
        )


class MeetingStateManager:
    def __init__(self):
        self._active_meetings: Dict[int, MeetingSession] = {}
        
    def start_meeting(
        self,
        guild_id: int,
        voice_channel_id: int,
        text_channel_id: int,
        initiator_id: int
    ) -> tuple[bool, Optional[MeetingSession], Optional[str]]:
        if guild_id in self._active_meetings:
            existing = self._active_meetings[guild_id]
            return (
                False,
                None,
                f"A meeting is already in progress (ID: {existing.meeting_id[:8]})"
            )
        
        session = MeetingSession(
            guild_id=guild_id,
            voice_channel_id=voice_channel_id,
            text_channel_id=text_channel_id,
            initiator_id=initiator_id
        )
        
        self._active_meetings[guild_id] = session
        return (True, session, None)
    
    def end_meeting(self, guild_id: int) -> tuple[bool, Optional[MeetingSession], Optional[str]]:
        if guild_id not in self._active_meetings:
            return (False, None, "No active meeting to end")
        
        session = self._active_meetings[guild_id]
        session.end()
        del self._active_meetings[guild_id]
        
        return (True, session, None)
    
    def get_active_meeting(self, guild_id: int) -> Optional[MeetingSession]:
        return self._active_meetings.get(guild_id)
    
    def is_meeting_active(self, guild_id: int) -> bool:
        return guild_id in self._active_meetings
    
    def get_all_active_meetings(self) -> Dict[int, MeetingSession]:
        return self._active_meetings.copy()
