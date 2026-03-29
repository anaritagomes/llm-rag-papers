"""
ingest.py — Load PDFs from /papers, chunk them, embed, and store in ChromaDB.
Run this once (or again when you add new papers).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

PAPERS_DIR = Path("papers")
DB_DIR = Path("db")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_papers():
    docs = []
    for pdf in PAPERS_DIR.glob("*.pdf"):
        print(f"Loading: {pdf.name}")
        loader = PyPDFLoader(str(pdf))
        docs.extend(loader.load())
    return docs


def ingest():
    docs = load_papers()
    if not docs:
        print("No PDFs found in /papers. Add some and run again.")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks.")

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(DB_DIR),
    )
    print(f"Stored {len(chunks)} chunks in ChromaDB at ./{DB_DIR}")


if __name__ == "__main__":
    ingest()
