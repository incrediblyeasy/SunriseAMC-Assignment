import json
import os
import time
from transcribe import transcribe_audio
from rag_engine import build_vector_store, query_rag

def run_pipeline():
    os.makedirs("../output", exist_ok=True)

    print("=" * 50)
    print("SUNRISE AMC — VOICE SUPPORT PIPELINE")
    print("=" * 50)

    # STEP 1: Transcribe
    print("\n[1/3] Transcribing audio...")
    t1 = time.time()
    transcript = transcribe_audio(
        audio_path="../input/investor_sample.mp3",
        output_path="../output/transcript.json"
    )
    t1_done = round(time.time() - t1, 2)
    print(f"Done in {t1_done}s")

    # STEP 2: Build knowledge base
    print("\n[2/3] Building FAQ knowledge base...")
    t2 = time.time()
    build_vector_store("../input/SunriseAMC_FAQ.pdf")
    t2_done = round(time.time() - t2, 2)
    print(f"Done in {t2_done}s")

    # STEP 3: Answer using transcript as question
    print("\n[3/3] Getting RAG answer...")
    t3 = time.time()
    result = query_rag(transcript["transcript"])
    t3_done = round(time.time() - t3, 2)
    print(f"Done in {t3_done}s")

    # Save final output
    final = {
        "transcript": transcript,
        "rag_response": result,
        "latency": {
            "transcription_s": t1_done,
            "kb_build_s": t2_done,
            "rag_query_s": t3_done,
            "total_s": round(t1_done + t2_done + t3_done, 2)
        }
    }

    with open("../output/final_output.json", "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 50)
    print(f"QUESTION: {transcript['transcript']}")
    print(f"\nANSWER:\n{result['answer']}")
    print(f"\nSOURCES: {result['sources']}")
    print(f"\nTotal time: {final['latency']['total_s']}s")
    print("Output saved to output/final_output.json")

if __name__ == "__main__":
    run_pipeline()