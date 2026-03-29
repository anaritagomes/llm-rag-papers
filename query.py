"""
query.py — CLI interface to query the RAG pipeline.
Make sure LM Studio is running with the model loaded before using this.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

DB_DIR = Path("db")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

PROMPT_TEMPLATE = """You are an expert on AI and machine learning research papers.
Use the following excerpts from research papers to answer the question.
If you don't know the answer based on the provided context, say so — do not make things up.

Context:
{context}

Question: {question}

Answer:"""


def build_chain():
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    db = Chroma(persist_directory=str(DB_DIR), embedding_function=embeddings)
    retriever = db.as_retriever(search_kwargs={"k": 4})

    llm = ChatOpenAI(
        base_url=os.getenv("LM_STUDIO_BASE_URL"),
        api_key=os.getenv("LM_STUDIO_API_KEY"),
        model=os.getenv("MODEL_NAME"),
        temperature=0.2,
    )

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )
    return chain


def main():
    if not DB_DIR.exists() or not any(DB_DIR.iterdir()):
        print("No database found. Run ingest.py first.")
        return

    print("RAG over LLM Papers — ask anything. Type 'exit' to quit.\n")
    chain = build_chain()

    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        result = chain.invoke({"query": question})
        print(f"\nAnswer: {result['result']}")

        sources = {doc.metadata.get("source", "unknown") for doc in result["source_documents"]}
        print(f"Sources: {', '.join(sources)}\n")


if __name__ == "__main__":
    main()
