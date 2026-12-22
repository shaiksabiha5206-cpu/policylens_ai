from contextlib import asynccontextmanager
import os
import evaluate
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5
import pymupdf
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings,ChatGoogleGenerativeAI
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from fastapi import FastAPI
from pydantic import BaseModel,Field
from dotenv import load_dotenv

load_dotenv()
PDF_PATH = Path(__file__).resolve().parent / "java.pdf"
CONNECTION_STRING = os.getenv(
    "PGVECTOR_URL",
    "postgresql+psycopg://postgres:12345@localhost:5432/rag_db",
)
CONNECTION_NAME = "enterprise_policies"
api_key = os.getenv("GEMINI_API_KEY")
embedding = GoogleGenerativeAIEmbeddings(
    model = "gemini-embedding-001",
    api_key=api_key,
)
vector_store = PGVector(
    embeddings=embedding,
    collection_name=CONNECTION_NAME,
    connection=CONNECTION_STRING,
    use_jsonb=True,
)
llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0,
    api_key = api_key,
)
class Ask(BaseModel):
    question:str
    doc_name:str | None = None


class Citation(BaseModel):
    doc_name: str
    page: int | str


class RagAnswer(BaseModel):
    answer: str
    is_found: bool = Field(description="True only if supported by the provided context")
    citations: list[Citation] = Field(default_factory=list)


def load_pdf() -> None:
    if not PDF_PATH.is_file():
        raise FileNotFoundError(f"PDF file not found: {PDF_PATH}")

    with pymupdf.open(PDF_PATH) as pdf:
        pages = [
            Document(
                page_content=page.get_text(),
                metadata={"doc_name": PDF_PATH.name, "page": page.number + 1},
            )
            for page in pdf
            if page.get_text().strip()
        ]

    if not pages:
        raise ValueError(f"No readable text found in {PDF_PATH.name}")

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    ).split_documents(pages)
    chunk_ids = [
        str(uuid5(NAMESPACE_URL, f"{PDF_PATH.name}:{index}:{chunk.page_content}"))
        for index, chunk in enumerate(chunks)
    ]
    vector_store.add_documents(chunks, ids=chunk_ids)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_pdf()
    yield


app = FastAPI(
    title="PolicyLens AI",
    description="Enterprise RAG Assistant with Hybrid Search, Reranking and Citations",
    version="1.0.0",
    lifespan=lifespan,
)
SYSTEM_PROMPT = """you are a strict enterprise policy and contract assistant.
RULES:
1.answer only using the provided context chunks.
2.donot use outside knowledge,assumptions,or guesses.
3.if the context does not contain enough evidence,set is_found to false,answer to "not found ",and citations to [].
4.when is_found is true ,include citations with the exact doc_name and page from the supporting chunks.
"""
qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system",SYSTEM_PROMPT),
        ("human","Question:\n{question}\n\nContext:\n{context}")
    ]
)
structured_llm = llm.with_structured_output(RagAnswer)
@app.get("/")
def home():
    return {
        "project": "PolicyLens AI",
        "message": "Welcome to PolicyLens AI",
        "description": "Ask questions from policy and contract documents",
        "status": "running"
    }
@app.post("/ask",response_model=RagAnswer)
def post(ques: Ask) -> RagAnswer:
    documents = vector_store.similarity_search(ques.question, k=5)
    if not documents:
        return RagAnswer(answer="not found", is_found=False, citations=[])

    context = "\n\n".join(
        (
            f"[doc_name: {document.metadata.get('doc_name', document.metadata.get('source', 'unknown'))}; "
            f"page: {document.metadata.get('page', 'unknown')}]\n{document.page_content}"
        )
        for document in documents
    )
    return structured_llm.invoke(
        qa_prompt.format_messages(question=ques.question, context=context)
    )
@app.post("/run-eval")
def trigger_eval():
    from evaluate import run_evaluation
    return run_evaluation()