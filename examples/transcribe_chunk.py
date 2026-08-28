#!/usr/bin/env python3
"""
Example script demonstrating stateless audio chunk transcription using Groq Whisper API.

Usage:
    python transcribe_chunk.py <audio_chunk_file>
    python transcribe_chunk.py <audio_chunk_file> --output <output_json>
"""

import sys
import os
import json
import logging
from pathlib import Path

# Add parent directory to path to import bot modules
sys.path.insert(0, str(Path(__file__).parent.parent / "bot"))

from transcriber import transcribe_chunk, GroqTranscriber, TranscriptionError
from meeting_state import ChunkStateManager, ChunkState

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def transcribe_single_chunk(chunk_path: str, output_json: str = None):
    """Demonstrates single chunk transcription integrated with ChunkStateManager."""
    logger.info(f"Transcribing chunk: {chunk_path}")
    
    # Initialize chunk state manager
    state_manager = ChunkStateManager()
    
    # Register chunk
    chunk = state_manager.register_chunk(file_path=chunk_path)
    logger.info(f"Registered chunk {chunk.chunk_id[:8]} with state: {chunk.state.value}")
    
    # Transcribe chunk (stateless execution)
    success, result, error = transcribe_chunk(
        file_path=chunk_path,
        state_manager=state_manager,
        chunk_id=chunk.chunk_id,
        output_json_path=output_json,
        save_transcript=True
    )
    
    logger.info(f"\n{'='*60}")
    logger.info("Transcription Summary:")
    logger.info(f"  Chunk ID: {chunk.chunk_id[:8]}")
    logger.info(f"  Final State: {chunk.state.value}")
    
    if success and result:
        logger.info(f"  Status: ✅ Success")
        logger.info(f"  Model: {result.get('model')}")
        if 'duration' in result and result['duration']:
            logger.info(f"  Duration: {result['duration']:.2f}s")
        if 'language' in result and result['language']:
            logger.info(f"  Language: {result['language']}")
        logger.info(f"  Transcript Output: {result.get('transcript_json_path')}")
        logger.info(f"\nTranscript Text:\n{result.get('text', '').strip()}")
    else:
        logger.error(f"  Status: ❌ Failed")
        logger.error(f"  Error: {error}")
    logger.info(f"{'='*60}")
    
    return success


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python transcribe_chunk.py <audio_chunk_file> [--output <output_json>]")
        sys.exit(1)
        
    chunk_path = sys.argv[1]
    output_json = None
    
    if len(sys.argv) >= 4 and sys.argv[2] in ("--output", "-o"):
        output_json = sys.argv[3]
        
    if not os.path.exists(chunk_path):
        logger.error(f"Audio file not found: {chunk_path}")
        sys.exit(1)
        
    transcribe_single_chunk(chunk_path, output_json)


if __name__ == "__main__":
    main()
