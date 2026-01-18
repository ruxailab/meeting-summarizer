import os
import time
import json
import glob
from groq import Groq, RateLimitError
from dotenv import load_dotenv


load_dotenv()

client = Groq(
    api_key=os.environ.get("GROQ_API_KEY"),
)

#extensions for the scanner
SUPPORTED_EXTENSIONS = ('.mp3', '.m4a', '.wav', '.webm', '.mp4', '.mpeg', '.mpga')

def transcribe_audio(file_path):
    """
    Layer 1: The Basic Request
    Sends the file (any supported format) to Groq.
    """
    with open(file_path, "rb") as file:
        transcription = client.audio.transcriptions.create(
            file=(file_path, file.read()),
            model="whisper-large-v3", 
            response_format="json"
        )
    return transcription.text

def transcribe_with_backoff(file_path, max_retries=5):
    """
    Layer 2: The Rate Limit Handler
    """
    attempt = 0
    while attempt < max_retries:
        try:
            return transcribe_audio(file_path)
        except RateLimitError as e:
            attempt += 1
            wait_time = float(e.response.headers.get("retry-after", 20.0))
            print(f"Rate limit hit on {os.path.basename(file_path)}. Waiting {wait_time}s...")
            time.sleep(wait_time)
        except Exception as e:
            print(f"Error processing {os.path.basename(file_path)}: {str(e)}")
            return None
    return None

#Audio_to_text-code
def process_folder(input_folder="input_audio", output_folder="transcripts"):
    """
    Layer 3: The Batch Processor (Smart Update)
    Scans the input folder and only processes NEW files.
    """

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output folder: {output_folder}")


    audio_files = []
    for ext in SUPPORTED_EXTENSIONS:
        audio_files.extend(glob.glob(os.path.join(input_folder, f"*{ext}")))
    
    if not audio_files:
        print(f"No audio files found in '{input_folder}/'. Drop some files there!🔎")
        return

    print(f"Found {len(audio_files)} audio files. Checking for new ones...\n")

    results = {}
    new_files_count = 0

    for file_path in audio_files:
        filename = os.path.basename(file_path)
        base_name = os.path.splitext(filename)[0]
        output_path = os.path.join(output_folder, f"{base_name}.json")

        if os.path.exists(output_path):
            print(f"⏩ Skipping: {filename} (Already exists)")
            continue


        print(f"Processing NEW file: {filename}...")
        new_files_count += 1
        
        text = transcribe_with_backoff(file_path)
        
        if text:
            data = {"filename": filename, "transcript": text}
            
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
                
            print(f"Saved: {output_path}")
            results[filename] = text
        else:
            print(f"Failed: {filename}")

    if new_files_count == 0:
        print("\nAll files are already up to date! No new work needed.👍")
    else:
        print(f"\nDone! Processed {new_files_count} new files.")

    return results


if __name__ == "__main__":

    if not os.path.exists("input_audio"):
        os.makedirs("input_audio")
        print("Created 'input_audio' folder.")
    else:

        process_folder()