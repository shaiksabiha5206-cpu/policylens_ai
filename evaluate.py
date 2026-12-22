import os
import httpx
from dotenv import load_dotenv
from langsmith import Client, evaluate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()

API_URL = os.getenv("POLICY_LENS_URL", "http://127.0.0.1:8000/ask")
DATASET_NAME = "rag-eval"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

ls_client = Client()
judge_llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0,
    google_api_key=GEMINI_API_KEY,
)

class JudgeScore(BaseModel):
    passed: bool = Field(description="True if the actual answer matches the expected answer accurately")
    reason: str = Field(description="Brief explanation of the score")

structured_judge = judge_llm.with_structured_output(JudgeScore)

SAMPLE_EXAMPLES = [
    {
        "inputs": {
            "question": "How can I store elements of the same data type in Java?",
            "doc_name": "java.pdf",
            "expected_found": True,
        },
        "outputs": {
            "answer": "Elements of the same data type can be stored in an array under a single variable name.",
        },
    },
    {
        "inputs": {
            "question": "What is the company maternity leave policy?",
            "doc_name": None,
            "expected_found": False,
        },
        "outputs": {
            "answer": "Not found in the provided documents.",
        },
    },
]

def get_or_create_dataset(name: str):
    if ls_client.has_dataset(dataset_name=DATASET_NAME):
        return ls_client.read_dataset(dataset_name=DATASET_NAME)
    dataset = ls_client.create_dataset(
        dataset_name=DATASET_NAME,
        description="Evaluation examples for PolicyLens AI RAG pipeline",
    )
    ls_client.create_examples(
        inputs=[ex["inputs"] for ex in SAMPLE_EXAMPLES],
        outputs=[ex["outputs"] for ex in SAMPLE_EXAMPLES],
        dataset_id=dataset.id,
    )
    return dataset

def target_ask_endpoint(inputs: dict) -> dict:
    payload = {"question": inputs["question"]}
    if inputs.get("doc_name"):
        payload["doc_name"] = inputs["doc_name"]

    with httpx.Client(timeout=60.0) as http:
        resp = http.post(API_URL, json=payload)
        resp.raise_for_status()
        data = resp.json()

    return {
        "answer": data.get("answer", ""),
        "is_found": bool(data.get("is_found", False)),
        "citations": data.get("citations", []),
    }

def grounding_and_citation_check(inputs: dict, outputs: dict) -> dict:
    expected_found = inputs.get("expected_found")
    actual_found = outputs.get("is_found", False)
    citations = outputs.get("citations", [])

    if expected_found is False:
        passed = (actual_found is False) and (len(citations) == 0)
        return {
            "key": "abstention_and_citations",
            "score": 1.0 if passed else 0.0,
            "comment": f"Expected is_found=False & no citations; got is_found={actual_found}, citations={len(citations)}",
        }

    passed = (actual_found is True) and (len(citations) > 0)
    return {
        "key": "abstention_and_citations",
        "score": 1.0 if passed else 0.0,
        "comment": f"is_found={actual_found}, citations_count={len(citations)}",
    }

def correctness_judge(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    prompt = (
        "Compare the ACTUAL answer against the EXPECTED answer.\n"
        f"Question: {inputs.get('question')}\n"
        f"Expected: {reference_outputs.get('answer', '')}\n"
        f"Actual: {outputs.get('answer', '')}\n"
        "Mark passed=True if the actual answer is factually consistent with the expected answer "
        "(or properly abstains when not in documents)."
    )
    verdict: JudgeScore = structured_judge.invoke(prompt)
    return {
        "key": "correctness",
        "score": 1.0 if verdict.passed else 0.0,
        "comment": verdict.reason,
    }

if __name__ == "__main__":
    dataset = get_or_create_dataset(DATASET_NAME)
    results = evaluate(
        target_ask_endpoint,
        data=dataset.name,
        evaluators=[grounding_and_citation_check, correctness_judge],
        experiment_prefix="policylens-v1",
        max_concurrency=1,
    )
    print("Evaluation finished. Open LangSmith to inspect experiment results.")