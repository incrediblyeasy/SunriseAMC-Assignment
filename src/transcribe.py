import json
import os
from faster_whisper import WhisperModel

def transcribe_audio(audio_path: str, output_path: str) -> dict:
    print("Loading Whisper model...")
    model = WhisperModel("base", device="cpu", compute_type="int8")

    print(f"Transcribing: {audio_path}")
    segments, info = model.transcribe(audio_path, word_timestamps=True)

    transcript_text = ""
    words_data = []

    for segment in segments:
        transcript_text += segment.text + " "
        if segment.words:
            for word in segment.words:
                words_data.append({
                    "word": word.word.strip(),
                    "start": round(word.start, 3),
                    "end": round(word.end, 3),
                    "confidence": round(word.probability, 4)
                })

    result = {
        "transcript": transcript_text.strip(),
        "language": info.language,
        "duration_seconds": round(info.duration, 2),
        "words": words_data
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Transcript: {result['transcript']}")
    return result

if __name__ == "__main__":
    result = transcribe_audio(
        audio_path="../input/investor_sample.mp3",
        output_path="../output/transcript.json"
    )
    print(json.dumps(result, indent=2))