import os
import openai

client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def transcribe_audio(audio_path: str) -> str:
    """Transcribes a .wav audio file to text using OpenAI Whisper."""
    with open(audio_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file
        )
    return response.text


def generate_structured_summary(transcript: str) -> str:
    """Takes a plain-text transcript and returns a structured AI summary."""
    if not transcript or not transcript.strip():
        return "⚠️ No transcript content to summarize."

    prompt = """
You are an AI assistant that creates structured meeting summaries.

Given the raw transcript below, produce a summary with exactly these three sections:

## 🗝️ Key Topics Discussed
- List the main subjects and themes covered.

## ✅ Decisions Made
- List any concrete decisions or agreements reached.

## 📋 Action Items / Follow-ups
- List tasks to be completed, with owner and deadline if mentioned.

If a section has nothing to report, write: "None identified."

Keep it concise and professional. Do not add any extra sections.

---
Transcript:
{transcript}
""".format(transcript=transcript.strip())

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=800
    )

    return response.choices[0].message.content.strip()


def process_meeting_recordings(output_dir: str) -> str:
    """
    Finds all .wav files in the meeting directory,
    transcribes each one, and combines into a single transcript.
    """
    from pathlib import Path

    wav_files = list(Path(output_dir).glob("*.wav"))

    if not wav_files:
        return ""

    full_transcript = []

    for wav_file in wav_files:
        # Use filename as speaker label (e.g. user_123456_John)
        speaker = wav_file.stem.split("_")[-1]
        try:
            text = transcribe_audio(str(wav_file))
            if text.strip():
                full_transcript.append(f"{speaker}: {text.strip()}")
        except Exception as e:
            full_transcript.append(f"[Could not transcribe {wav_file.name}: {e}]")

    return "\n".join(full_transcript)