# Sunrise AMC — Voice Investor Support Pipeline

## Stack
- Faster-Whisper (base, CPU) — transcription
- sentence-transformers all-MiniLM-L6-v2 — embeddings
- ChromaDB — local vector store
- Ollama llama3.2 — local LLM

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.2
```

Place input files in `input/` folder.

## Run

```bash
cd src
python pipeline.py
```

## Output
- `output/transcript.json` — transcription with word confidence
- `output/final_output.json` — full pipeline result with latency