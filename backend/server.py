
import os
import shutil
import logging

from typing import List

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langserve import add_routes
from langchain_core.runnables import RunnableLambda, RunnableSequence

# --- PIPELINE IMPORTS ---
from pipeline.query_parser import parse_query
from pipeline.retrieval import retrieve_top_k_per_paper
from pipeline.claim_extraction import extract_claims_per_paper
from pipeline.claim_validation import validate_claims
from pipeline.claim_summarizer import summarize_claims
from pipeline.claim_ranker import rank_claims


logger = logging.getLogger(__name__)

app = FastAPI(title="Comparative Research Evidence Engine")

frontend_origins = os.environ.get(
    "FRONTEND_ORIGIN",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in frontend_origins
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------- INPUT SCHEMA ----------------

class ResearchInput(BaseModel):
    question: str


# ---------------- UTILS ----------------

def load_prompts():

    with open("prompts/parse_query.txt", encoding="utf-8") as f:
        parse_p = f.read()

    with open("prompts/extract_claims.txt", encoding="utf-8") as f:
        extract_p = f.read()

    with open("prompts/validate_claim.txt", encoding="utf-8") as f:
        validate_p = f.read()

    with open("prompts/rank_claims.txt", encoding="utf-8") as f:
        rank_p = f.read()

    return parse_p, extract_p, validate_p, rank_p


def compute_graph_stats(claims_dict: dict) -> dict:

    real_ids = [
        pid for pid in claims_dict.keys()
        if pid != "TABLE_INFERRED"
    ]

    table_claims = (
        claims_dict.get("TABLE_INFERRED", {})
        .get("claims", [])
    )

    table_count = len(table_claims) if table_claims else 0

    bars = []
    max_c = 0

    for i, pid in enumerate(real_ids):

        claims_list = claims_dict[pid].get("claims", [])
        count = len(claims_list) if claims_list else 0

        if i == 2:
            count += table_count

        max_c = max(max_c, count)

        bars.append({
            "id": pid,
            "count": count
        })

    return {
        "data": bars,
        "y_max": max_c + 1
    }


def pipeline_error():

    return {
        "stage": "error",
        "claims": {},
        "graph_stats": {
            "data": [],
            "y_max": 0
        }
    }


# ---------------- RUNNABLE STAGES ----------------

def parse_stage(state: dict) -> dict:
    try:
        structured_query = parse_query(
            state["question"],
            state["parse_prompt"]
        )

        if (
            not isinstance(structured_query, dict)
            or structured_query.get("error")
            or not structured_query.get("model_a")
            or not structured_query.get("model_b")
        ):
            logger.error(
                "Query parsing failed: %s",
                structured_query.get("error")
                if isinstance(structured_query, dict)
                else "Invalid parser response"
            )
            state["error"] = True
            return state

        state["structured_query"] = structured_query

        logger.info(
            "Structured query: %r",
            structured_query
        )

        return state

    except Exception:
        logger.exception("Unexpected query parsing failure")
        state["error"] = True
        return state


def retrieval_stage(state: dict) -> dict:
    if state.get("error"):
        return state

    try:
        retrieved = retrieve_top_k_per_paper(
            structured_query=state["structured_query"],
            k=6
        )

        if not isinstance(retrieved, dict):
            logger.error("Retrieval returned an invalid result")
            state["error"] = True
            return state

        state["retrieved"] = retrieved

        for paper_id, chunks in retrieved.items():
            logger.info(
                "Retrieval: %s -> %d chunks",
                paper_id,
                len(chunks or [])
            )

        return state

    except Exception:
        logger.exception("Retrieval failed")
        state["error"] = True
        return state


def extraction_stage(state: dict) -> dict:
    if state.get("error"):
        return state

    if not state["retrieved"]:
        state["extracted_claims"] = {}
        return state

    try:
        extracted_claims = extract_claims_per_paper(
            retrieved_chunks=state["retrieved"],
            structured_query=state["structured_query"],
            prompt_template=state["extract_prompt"],
            question=state["question"]
        )

        if not isinstance(extracted_claims, dict):
            logger.error("Claim extraction returned an invalid result")
            state["error"] = True
            return state

        state["extracted_claims"] = extracted_claims
        return state

    except Exception:
        logger.exception("Claim extraction pipeline failed")
        state["error"] = True
        return state


preprocessing_chain = RunnableSequence(
    RunnableLambda(parse_stage),
    RunnableLambda(retrieval_stage),
    RunnableLambda(extraction_stage)
)


# ---------------- PIPELINE ----------------

def run_pipeline(payload) -> dict:

    if isinstance(payload, BaseModel):
        payload = payload.model_dump()

    question = (
        payload.get("question")
        if isinstance(payload, dict)
        else None
    )

    if not isinstance(question, str) or not question.strip():
        logger.error("Pipeline received an empty or invalid question")
        return pipeline_error()

    question = question.strip()

    try:

        parse_p, extract_p, validate_p, rank_p = load_prompts()

    except Exception:

        logger.exception("Failed to load pipeline prompts")

        return pipeline_error()

    # ---------------- 1–3. PREPROCESSING CHAIN ----------------

    state = preprocessing_chain.invoke({
        "question": question,
        "parse_prompt": parse_p,
        "extract_prompt": extract_p
    })

    if state.get("error"):
        return pipeline_error()

    retrieved = state["retrieved"]
    extracted_claims = state["extracted_claims"]

    if not retrieved:
        logger.warning("Retrieval returned no papers or chunks")

        return {
            "stage": "completed",
            "claims": {},
            "graph_stats": {
                "data": [],
                "y_max": 0
            }
        }

    # ---------------- 4. VALIDATION ----------------

    validated_claims = {}

    for paper_id, data in extracted_claims.items():

        raw_claims = (
            data.get("claims", [])
            if isinstance(data, dict)
            else []
        )

        logger.info(
            "Extraction: %s -> %d candidate claims",
            paper_id,
            len(raw_claims)
        )

        try:

            verdicts = validate_claims(
                question=question,
                structured_query=state["structured_query"],
                claims=raw_claims,
                prompt_template=validate_p
            )

        except Exception:

            logger.exception(
                "Batch validation failed for %s",
                paper_id
            )

            verdicts = [
                {
                    "status": "error",
                    "is_valid": None,
                    "coverage": None,
                    "reason": "Unexpected validation failure"
                }
                for _ in raw_claims
            ]

        valid_claims = []

        invalid_count = 0
        error_count = 0

        for claim, verdict in zip(raw_claims, verdicts):

            if (
                isinstance(verdict, dict)
                and verdict.get("status") == "valid"
                and verdict.get("is_valid") is True
            ):

                valid_claims.append(claim)

            elif (
                isinstance(verdict, dict)
                and verdict.get("status") == "invalid"
            ):

                invalid_count += 1

                logger.info(
                    "Claim rejected for %s: %s",
                    paper_id,
                    verdict.get("reason")
                )

            else:

                error_count += 1

                logger.warning(
                    "Claim not accepted for %s: %s",
                    paper_id,
                    verdict.get("reason")
                    if isinstance(verdict, dict)
                    else "Invalid verdict"
                )

        logger.info(
            "Validation: %s -> %d valid, %d invalid, %d errors "
            "out of %d claims",
            paper_id,
            len(valid_claims),
            invalid_count,
            error_count,
            len(raw_claims)
        )

        if not valid_claims:

            validated_claims[paper_id] = {
                "claims": []
            }

            continue

        # ---------------- 5. SUMMARISATION ----------------

        try:

            summarized = summarize_claims(valid_claims)

        except Exception:

            logger.exception(
                "Summarisation failed for %s. "
                "Preserving validated claims.",
                paper_id
            )

            summarized = valid_claims

        logger.info(
            "Summarisation: %s -> %d claims",
            paper_id,
            len(summarized)
        )

        # ---------------- 6. RANKING ----------------

        try:

            ranked = rank_claims(
                question=question,
                claims=summarized,
                prompt_template=rank_p, 
                paper_id=paper_id
            )

        except Exception:

            logger.exception(
                "Ranking failed for %s. "
                "Preserving original order.",
                paper_id
            )

            ranked = summarized

        validated_claims[paper_id] = {
            "claims": ranked[:3]
        }

        logger.info(
            "Final output: %s -> %d claims",
            paper_id,
            len(validated_claims[paper_id]["claims"])
        )

    # ---------------- 7. RESULT ----------------

    graph_stats = compute_graph_stats(validated_claims)

    return {
        "stage": "Synthesizing results…",
        "claims": validated_claims,
        "graph_stats": graph_stats
    }


# ---------------- LANGSERVE ----------------

rag_chain = RunnableLambda(
    run_pipeline
).with_types(input_type=ResearchInput)

add_routes(
    app,
    rag_chain,
    path="/analyze"
)


# ---------------- UPLOAD ENDPOINT ----------------

@app.post("/upload")
async def upload(files: List[UploadFile] = File(...)):

    if not files:
        return {
            "status": "error",
            "message": "No files were uploaded"
        }

    if os.path.exists("data/processed_embeddings.npy"):
        os.remove("data/processed_embeddings.npy")

    if os.path.exists("data/embedding_meta.json"):
        os.remove("data/embedding_meta.json")

    if os.path.exists("data/papers"):
        shutil.rmtree("data/papers")

    os.makedirs("data/papers", exist_ok=True)

    try:

        for file in files:

            filename = os.path.basename(file.filename or "")

            if not filename.lower().endswith(".pdf"):
                raise ValueError(
                    f"Only PDF files are accepted: {filename}"
                )

            path = os.path.join(
                "data",
                "papers",
                filename
            )

            with open(path, "wb") as f:
                shutil.copyfileobj(file.file, f)

        from scripts.ingest_pdf import ingest_pdfs

        ingest_pdfs()

    except Exception:

        logger.exception("PDF upload/ingestion failed")

        raise

    return {
        "status": "success",
        "files": [
            os.path.basename(file.filename or "")
            for file in files
        ]
    }


# ---------------- APPLICATION START ----------------

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000))
    )
