#!/usr/bin/env python3
"""
English-only RAG chatbot for Hong Kong labour regulations.

Pipeline steps:
1) collect      - download source documents
2) preprocess   - extract, clean, and chunk text
3) index        - build embeddings and FAISS index
4) demo         - run sample queries and print outputs
5) chat         - interactive CLI
6) all          - run collect -> preprocess -> index -> demo
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import faiss
import numpy as np
import requests
import trafilatura
from bs4 import BeautifulSoup
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
INDEX_DIR = ROOT / "index"
OUTPUT_DIR = ROOT / "outputs"

MANIFEST_PATH = RAW_DIR / "manifest.json"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
FAISS_PATH = INDEX_DIR / "faiss.index"
META_PATH = INDEX_DIR / "chunk_meta.pkl"
DEMO_OUTPUT_PATH = OUTPUT_DIR / "sample_outputs.md"

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5
CONFIDENCE_THRESHOLD = 0.33


@dataclass
class SourceDoc:
    title: str
    url: str
    type: str  # "pdf" | "html"


@dataclass
class Chunk:
    chunk_id: str
    title: str
    url: str
    text: str


SOURCES: Sequence[SourceDoc] = [
    SourceDoc(
        title="Employment Ordinance, Chapter 57 (Labour Department)",
        url="https://www.labour.gov.hk/eng/legislat/content2.htm",
        type="html",
    ),
    SourceDoc(
        title="A Concise Guide to the Employment Ordinance (PDF)",
        url="https://www.labour.gov.hk/eng/public/wcp/ConciseGuide/EO_guide_full.pdf",
        type="pdf",
    ),
    SourceDoc(
        title="Labour Department FAQ",
        url="https://www.labour.gov.hk/eng/faq/content.htm",
        type="html",
    ),
    SourceDoc(
        title="Practical Guide For Operating An Employment Agency",
        url="https://www.labour.gov.hk/eng/public/guide/",
        type="html",
    ),
    SourceDoc(
        title="Standard Employment Contract for FDH (Immigration Department)",
        url="https://www.immd.gov.hk/eng/forms/forms/id407.html",
        type="html",
    ),
]

DEMO_QUERIES: Sequence[str] = [
    "What are the rights of domestic workers in Hong Kong?",
    "What are the rules for recruitment agencies?",
    "When is severance payment required under the Employment Ordinance?",
    "Can an employment contract reduce statutory employee rights?",
    "What should an employer do after a workplace injury?",
]


def ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def download_file(url: str, dst: Path) -> None:
    response = requests.get(url, timeout=45)
    response.raise_for_status()
    dst.write_bytes(response.content)


def collect_sources() -> None:
    ensure_dirs()
    manifest: List[Dict[str, str]] = []

    for i, source in enumerate(SOURCES, start=1):
        ext = ".pdf" if source.type == "pdf" else ".html"
        out_path = RAW_DIR / f"doc_{i}{ext}"
        print(f"[collect] {source.title}")

        try:
            download_file(source.url, out_path)
        except Exception as exc:
            print(f"  [warn] skipped {source.url} ({exc})")
            continue

        manifest.append(
            {
                "doc_id": f"doc_{i}",
                "title": source.title,
                "url": source.url,
                "type": source.type,
                "raw_path": str(out_path),
            }
        )

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[collect] saved manifest to {MANIFEST_PATH}")


def extract_html_text(path: Path) -> str:
    raw = path.read_bytes()

    extracted = trafilatura.extract(
        raw,
        include_links=False,
        include_comments=False,
        favor_recall=True,
        deduplicate=True,
    )
    if extracted:
        return extracted

    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer"]):
        tag.decompose()
    return soup.get_text(separator="\n")


def extract_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    pages: List[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\s+\n", "\n", text)

    cleaned_lines: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if len(line) <= 2:
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def chunk_text(text: str, chunk_size: int = 1300, overlap: int = 220) -> List[str]:
    chunks: List[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        window = text[start:end]

        if end < n:
            split_at = max(window.rfind("\n"), window.rfind(". "))
            if split_at > int(0.55 * chunk_size):
                window = window[: split_at + 1]
                end = start + len(window)

        window = window.strip()
        if len(window) > 100:
            chunks.append(window)

        if end >= n:
            break
        start = max(0, end - overlap)

    return chunks


def preprocess_sources() -> None:
    ensure_dirs()
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError("Manifest not found. Run `--step collect` first.")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    output_chunks: List[Chunk] = []

    for entry in manifest:
        raw_path = Path(entry["raw_path"])
        print(f"[preprocess] {entry['title']}")
        try:
            if entry["type"] == "pdf":
                text = extract_pdf_text(raw_path)
            else:
                text = extract_html_text(raw_path)
            text = clean_text(text)
            chunks = chunk_text(text)
        except Exception as exc:
            print(f"  [warn] skipped {raw_path} ({exc})")
            continue

        for idx, body in enumerate(chunks):
            output_chunks.append(
                Chunk(
                    chunk_id=f"{entry['doc_id']}_chunk_{idx}",
                    title=entry["title"],
                    url=entry["url"],
                    text=body,
                )
            )

    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for chunk in output_chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    print(f"[preprocess] wrote {len(output_chunks)} chunks to {CHUNKS_PATH}")


def load_chunks() -> List[Chunk]:
    items: List[Chunk] = []
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            items.append(Chunk(**json.loads(line)))
    return items


def build_index() -> None:
    ensure_dirs()
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError("Chunks not found. Run `--step preprocess` first.")

    chunks = load_chunks()
    corpus = [c.text for c in chunks]

    print(f"[index] loading embedder: {EMBED_MODEL_NAME}")
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    print("[index] encoding corpus")
    vectors = embedder.encode(corpus, convert_to_numpy=True, show_progress_bar=True)
    vectors = vectors.astype("float32")
    faiss.normalize_L2(vectors)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    faiss.write_index(index, str(FAISS_PATH))
    META_PATH.write_bytes(pickle.dumps(chunks))

    print(f"[index] saved index to {FAISS_PATH}")
    print(f"[index] saved metadata to {META_PATH}")


class RAGChatbot:
    def __init__(self) -> None:
        if not FAISS_PATH.exists() or not META_PATH.exists():
            raise FileNotFoundError("Index files missing. Run `--step index` first.")

        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)
        self.index = faiss.read_index(str(FAISS_PATH))
        try:
            self.chunks = pickle.loads(META_PATH.read_bytes())
        except Exception:
            # Pickled class paths can break across different entrypoints (CLI vs Streamlit).
            # Fall back to JSONL chunks to keep the app portable on hosting platforms.
            self.chunks = load_chunks()

        # Lazy setup for generator.
        self.use_openai = bool(os.getenv("OPENAI_API_KEY"))
        if self.use_openai:
            from openai import OpenAI

            self.client = OpenAI()
        else:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            # Local fallback that does not rely on pipeline task registration.
            self.local_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
            self.local_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

    def retrieve(self, query: str, k: int = TOP_K) -> Tuple[List[Chunk], List[float]]:
        q_vec = self.embedder.encode([query], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(q_vec)
        scores, idxs = self.index.search(q_vec, k)

        out_chunks: List[Chunk] = []
        out_scores: List[float] = []
        for idx, score in zip(idxs[0].tolist(), scores[0].tolist()):
            if idx < 0:
                continue
            out_chunks.append(self.chunks[idx])
            out_scores.append(float(score))
        return out_chunks, out_scores

    def _build_prompt(self, question: str, contexts: List[Chunk]) -> str:
        context_lines: List[str] = []
        for i, ch in enumerate(contexts, start=1):
            excerpt = ch.text[:900]
            context_lines.append(
                f"[Source {i}] {ch.title}\nURL: {ch.url}\nExcerpt:\n{excerpt}\n"
            )
        packed_context = "\n".join(context_lines)

        return (
            "You are an assistant for Hong Kong labour and employment regulations.\n"
            "Rules:\n"
            "1) Answer in English only.\n"
            "2) Use only facts from the provided context.\n"
            "3) If context is insufficient, say: "
            "'Insufficient information in indexed documents.'\n"
            "4) Do not provide legal advice, only informational guidance.\n"
            "5) Include citations in brackets like [Source 1].\n\n"
            f"Question:\n{question}\n\n"
            f"Context:\n{packed_context}\n\n"
            "Return:\n"
            "- Direct answer\n"
            "- Key points (bullets)\n"
            "- Sources used\n"
        )

    def generate(self, question: str, contexts: List[Chunk], scores: List[float]) -> str:
        if not contexts:
            return "Insufficient information in indexed documents."

        confidence = float(np.mean(scores))
        if confidence < CONFIDENCE_THRESHOLD:
            return (
                "Insufficient information in indexed documents.\n"
                "Try rephrasing the question or expanding the source set."
            )

        prompt = self._build_prompt(question, contexts)
        if self.use_openai:
            resp = self.client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}],
            )
            return (resp.choices[0].message.content or "").strip()

        # Fallback local model.
        # Keep prompt bounded to avoid memory spikes on CPU-only environments.
        model_inputs = self.local_tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )
        generated = self.local_model.generate(
            **model_inputs,
            do_sample=False,
            max_new_tokens=280,
        )
        output = self.local_tokenizer.decode(generated[0], skip_special_tokens=True)
        return output.strip()

    def ask(self, question: str) -> Dict[str, object]:
        contexts, scores = self.retrieve(question)
        answer = self.generate(question, contexts, scores)
        refs = [
            {
                "title": c.title,
                "url": c.url,
                "chunk_id": c.chunk_id,
                "score": round(s, 4),
            }
            for c, s in zip(contexts, scores)
        ]
        return {"question": question, "answer": answer, "references": refs}


def run_demo() -> None:
    ensure_dirs()
    bot = RAGChatbot()

    lines: List[str] = [
        "# Sample Queries and Outputs",
        "",
        "This file is auto-generated by `python rag_chatbot.py --step demo`.",
        "",
    ]

    for q in DEMO_QUERIES:
        result = bot.ask(q)
        print(f"\nQ: {q}\n")
        print(result["answer"])
        print("\nReferences:")
        for ref in result["references"]:
            print(f"- {ref['title']} ({ref['score']})")

        lines.append(f"## Query: {q}")
        lines.append("")
        lines.append("### Answer")
        lines.append("")
        lines.append(result["answer"])
        lines.append("")
        lines.append("### References")
        lines.append("")
        for ref in result["references"]:
            lines.append(
                f"- {ref['title']} | score={ref['score']} | {ref['url']}"
            )
        lines.append("")

    lines.extend(
        [
            "## Limitation",
            "",
            "- If the indexed documents do not cover a subtopic (for example, "
            "a narrow immigration exception), the answer can be incomplete even "
            "with high retrieval similarity.",
            "",
        ]
    )
    DEMO_OUTPUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[demo] wrote outputs to {DEMO_OUTPUT_PATH}")


def interactive_chat(show_sources: bool = False) -> None:
    bot = RAGChatbot()
    print("Hong Kong Labour RAG Chatbot (English-only). Type 'exit' to quit.")
    if not show_sources:
        print("Source links are hidden. Use --show-sources to display citations.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        result = bot.ask(question)
        print(f"\nAssistant:\n{result['answer']}\n")
        if show_sources:
            print("Sources:")
            for ref in result["references"]:
                print(f"- {ref['title']} | score={ref['score']} | {ref['url']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="English-only HK labour RAG chatbot")
    parser.add_argument(
        "--step",
        required=True,
        choices=["collect", "preprocess", "index", "demo", "chat", "all"],
        help="Which step of the pipeline to run",
    )
    parser.add_argument(
        "--show-sources",
        action="store_true",
        help="Show source links during interactive chat",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    step = args.step

    if step == "collect":
        collect_sources()
    elif step == "preprocess":
        preprocess_sources()
    elif step == "index":
        build_index()
    elif step == "demo":
        run_demo()
    elif step == "chat":
        interactive_chat(show_sources=args.show_sources)
    elif step == "all":
        collect_sources()
        preprocess_sources()
        build_index()
        run_demo()


if __name__ == "__main__":
    main()
