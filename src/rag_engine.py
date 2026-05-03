import os
import re
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import ollama

def load_faq_chunks(pdf_path: str) -> list:
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() + "\n"

    # Smart chunking: split by FAQ question number (Q1, Q2...)
    questions = re.split(r'(?=Q\d+\.)', full_text)
    chunks = []

    for i, chunk in enumerate(questions):
        chunk = chunk.strip()
        if len(chunk) < 20:
            continue
        q_match = re.match(r'(Q\d+)\.', chunk)
        q_num = q_match.group(1) if q_match else f"chunk_{i}"
        chunks.append({"id": q_num, "text": chunk, "source": q_num})

    print(f"Loaded {len(chunks)} FAQ chunks")
    return chunks

def build_vector_store(pdf_path: str, db_path: str = "../data/chroma_db"):
    os.makedirs(db_path, exist_ok=True)
    print("Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    chunks = load_faq_chunks(pdf_path)

    client = chromadb.PersistentClient(path=db_path)
    try:
        client.delete_collection("faq")
    except:
        pass

    collection = client.create_collection("faq")
    for chunk in chunks:
        embedding = embedder.encode(chunk["text"]).tolist()
        collection.add(
            ids=[chunk["id"]],
            embeddings=[embedding],
            documents=[chunk["text"]],
            metadatas=[{"source": chunk["source"]}]
        )

    print("Vector store ready!")
    return collection, embedder

def query_rag(question: str, db_path: str = "../data/chroma_db") -> dict:
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_collection("faq")

    q_embedding = embedder.encode(question).tolist()
    results = collection.query(query_embeddings=[q_embedding], n_results=3)

    context = "\n\n".join(results["documents"][0])
    sources = [m["source"] for m in results["metadatas"][0]]

    prompt = f"""You are an investor support assistant for Sunrise Asset Management.
Answer ONLY using the FAQ context below. Cite the FAQ question number in your answer.
If the answer is not in the FAQ, say "I don't have information on this."

FAQ CONTEXT:
{context}

INVESTOR QUESTION: {question}

ANSWER:"""

    print("Querying Ollama LLM...")
    response = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}]
    )

    return {
        "question": question,
        "answer": response["message"]["content"],
        "sources": sources
    }

if __name__ == "__main__":
    import json
    build_vector_store("../input/SunriseAMC_FAQ.pdf")
    result = query_rag("What happens if my SIP fails?")
    print(json.dumps(result, indent=2))