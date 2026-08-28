"""
Groq API Audio Transcription Module for Discord Meeting Bot

Handles transcription of audio chunks using Groq's Whisper API.
Stateless per-chunk processing with robust error and rate limit handling.
"""

import os
import time
import json
import logging
import random
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from datetime import datetime, timezone

from dotenv import load_dotenv
from groq import Groq, RateLimitError, APIError, APIConnectionError, InternalServerError

# Handle relative/absolute imports for meeting_state
try:
    from bot.meeting_state import ChunkStateManager, ChunkState, AudioChunk
except ImportError:
    from meeting_state import ChunkStateManager, ChunkState, AudioChunk

logger = logging.getLogger(__name__)
load_dotenv()

# Constants
SUPPORTED_EXTENSIONS = {'.mp3', '.mp4', '.mpeg', '.mpga', '.m4a', '.wav', '.webm', '.ogg', '.flac'}
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB Groq limit
DEFAULT_MODEL = "whisper-large-v3"


class TranscriptionError(Exception):
    """Raised when transcription fails."""
    pass


class GroqTranscriber:
    """
    Stateless transcriber using Groq Whisper API.
    Handles rate limits (429) with exponential backoff and retry-after headers.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        max_retries: int = 5,
        base_delay: float = 2.0,
        max_delay: float = 60.0
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found. Please provide api_key or set GROQ_API_KEY in environment.")

        self.model = model
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.client = Groq(api_key=self.api_key)

    def validate_audio_file(self, file_path: str) -> Tuple[bool, Optional[str]]:
        """Validates that file exists, is non-empty, supported format, and within size limit."""
        path = Path(file_path)
        if not path.exists():
            return (False, f"Audio file not found: {file_path}")
        if not path.is_file():
            return (False, f"Path is not a regular file: {file_path}")

        file_size = path.stat().st_size
        if file_size == 0:
            return (False, f"Audio file is empty (0 bytes): {file_path}")

        if file_size > MAX_FILE_SIZE_BYTES:
            return (
                False,
                f"File size ({file_size / 1024 / 1024:.2f} MB) exceeds Groq limit of "
                f"{MAX_FILE_SIZE_BYTES / 1024 / 1024:.2f} MB"
            )

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return (
                False,
                f"Unsupported audio format '{path.suffix}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

        return (True, None)

    def transcribe(
        self,
        file_path: str,
        response_format: str = "verbose_json",
        prompt: Optional[str] = None,
        language: Optional[str] = None,
        temperature: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Transcribes a single audio file with retry and exponential backoff on rate limits.
        
        Args:
            file_path: Path to audio file
            response_format: 'verbose_json', 'json', or 'text'
            prompt: Optional context prompt to improve transcription
            language: Optional ISO-639-1 language code (e.g. 'en')
            temperature: Optional sampling temperature between 0 and 1
            
        Returns:
            Dict containing transcription details
        """
        is_valid, error = self.validate_audio_file(file_path)
        if not is_valid:
            raise TranscriptionError(error)

        path = Path(file_path)
        attempt = 0
        last_error = None

        while attempt < self.max_retries:
            try:
                logger.info(f"Sending {path.name} to Groq API (model: {self.model}, attempt: {attempt + 1}/{self.max_retries})")
                
                with open(path, "rb") as audio_file:
                    kwargs: Dict[str, Any] = {
                        "file": (path.name, audio_file.read()),
                        "model": self.model,
                        "response_format": response_format
                    }
                    if prompt:
                        kwargs["prompt"] = prompt
                    if language:
                        kwargs["language"] = language
                    if temperature is not None:
                        kwargs["temperature"] = temperature

                    response = self.client.audio.transcriptions.create(**kwargs)

                # Format standardized output dictionary
                result: Dict[str, Any] = {
                    "chunk_file": str(path),
                    "filename": path.name,
                    "model": self.model,
                    "transcribed_at": datetime.now(timezone.utc).isoformat()
                }

                if hasattr(response, "text"):
                    result["text"] = response.text
                elif isinstance(response, dict):
                    result["text"] = response.get("text", "")
                else:
                    result["text"] = str(response)

                if hasattr(response, "duration"):
                    result["duration"] = response.duration
                elif isinstance(response, dict) and "duration" in response:
                    result["duration"] = response["duration"]

                if hasattr(response, "language"):
                    result["language"] = response.language
                elif isinstance(response, dict) and "language" in response:
                    result["language"] = response["language"]

                if hasattr(response, "segments"):
                    result["segments"] = [
                        s.model_dump() if hasattr(s, "model_dump") else (s if isinstance(s, dict) else str(s))
                        for s in response.segments
                    ] if response.segments else []
                elif isinstance(response, dict) and "segments" in response:
                    result["segments"] = response["segments"]

                logger.info(f"Successfully transcribed {path.name} ({len(result.get('text', ''))} chars)")
                return result

            except RateLimitError as e:
                attempt += 1
                last_error = e
                # Attempt to extract retry-after header if provided by Groq
                retry_after_str = None
                if hasattr(e, "response") and e.response is not None:
                    retry_after_str = e.response.headers.get("retry-after") or e.response.headers.get("Retry-After")

                if retry_after_str:
                    try:
                        wait_time = float(retry_after_str)
                    except ValueError:
                        wait_time = min(self.max_delay, self.base_delay * (2 ** (attempt - 1))) + random.uniform(0, 1)
                else:
                    wait_time = min(self.max_delay, self.base_delay * (2 ** (attempt - 1))) + random.uniform(0, 1)

                logger.warning(
                    f"Rate limit (429) hit for {path.name} on attempt {attempt}/{self.max_retries}. "
                    f"Waiting {wait_time:.2f}s before retry. Details: {e}"
                )

                if attempt < self.max_retries:
                    time.sleep(wait_time)
                else:
                    break

            except (APIConnectionError, InternalServerError) as e:
                attempt += 1
                last_error = e
                wait_time = min(self.max_delay, self.base_delay * (2 ** (attempt - 1))) + random.uniform(0, 0.5)
                logger.warning(
                    f"Temporary API error ({type(e).__name__}) for {path.name} on attempt {attempt}/{self.max_retries}. "
                    f"Waiting {wait_time:.2f}s before retry: {e}"
                )
                if attempt < self.max_retries:
                    time.sleep(wait_time)
                else:
                    break

            except APIError as e:
                logger.error(f"Groq API unrecoverable error for {path.name}: {e}")
                raise TranscriptionError(f"Groq API error: {e}") from e

            except Exception as e:
                logger.error(f"Unexpected error transcribing {path.name}: {e}", exc_info=True)
                raise TranscriptionError(f"Unexpected transcription error: {e}") from e

        error_msg = f"Transcription failed after {self.max_retries} attempts: {last_error}"
        logger.error(error_msg)
        raise TranscriptionError(error_msg)


def transcribe_chunk(
    file_path: str,
    state_manager: Optional[ChunkStateManager] = None,
    chunk_id: Optional[str] = None,
    output_json_path: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    save_transcript: bool = True
) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    """
    Stateless helper function to transcribe a single audio chunk and optionally update ChunkStateManager.
    
    Args:
        file_path: Path to the compressed audio chunk (e.g. .mp3, .wav)
        state_manager: Optional ChunkStateManager instance to track state transitions
        chunk_id: Optional chunk ID if already registered with state_manager
        output_json_path: Optional custom path for storing per-chunk transcript JSON
        api_key: Optional Groq API key (defaults to GROQ_API_KEY env)
        model: Whisper model to use (default: 'whisper-large-v3')
        save_transcript: If True, writes transcript JSON next to chunk audio
        
    Returns:
        Tuple of (success, transcript_data, error_message)
    """
    # Update state to TRANSCRIBING if state_manager is provided
    if state_manager:
        if not chunk_id:
            # Check if chunk already exists with this file path
            for existing_chunk in state_manager.get_all_chunks().values():
                if existing_chunk.file_path == file_path:
                    chunk_id = existing_chunk.chunk_id
                    break
            if not chunk_id:
                new_chunk = state_manager.register_chunk(file_path=file_path)
                chunk_id = new_chunk.chunk_id

        state_manager.update_chunk_state(chunk_id, ChunkState.TRANSCRIBING)

    try:
        transcriber = GroqTranscriber(api_key=api_key, model=model)
        result = transcriber.transcribe(file_path=file_path)
        transcript_text = result.get("text", "")

        saved_path = None
        if save_transcript:
            if output_json_path is None:
                audio_p = Path(file_path)
                output_json_path = str(audio_p.with_suffix(".json"))

            out_p = Path(output_json_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            saved_path = str(out_p)
            result["transcript_json_path"] = saved_path
            logger.info(f"Saved per-chunk transcript to: {saved_path}")

        if state_manager and chunk_id:
            state_manager.mark_transcribed(
                chunk_id=chunk_id,
                transcript_text=transcript_text,
                transcript_path=saved_path
            )

        return (True, result, None)

    except Exception as e:
        error_msg = str(e)
        logger.error(f"Failed to transcribe chunk {file_path}: {error_msg}")
        if state_manager and chunk_id:
            state_manager.update_chunk_state(
                chunk_id=chunk_id,
                state=ChunkState.FAILED,
                error_message=error_msg
            )
        return (False, None, error_msg)
