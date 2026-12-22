# 📚 RAG Comparative Evidence Engine

A **Retrieval-Augmented Generation (RAG)** system for **extracting, validating, and ranking comparative evidence from research papers** in response to analytical research questions.

This project focuses on **evidence-grounded reasoning**, avoiding hallucinations by grounding all outputs in retrieved academic text.

## Application Preview

![Application Dashboard](Screenshots/Image 1.png)

![Evidence Extraction Results](Screenshots/Image 2.png)

---

## 🚀 What This Project Does

Given a **comparative research question**, the system:

1. Parses the question into a structured comparison.
2. Retrieves relevant evidence from uploaded research papers.
3. Extracts evidence-backed claims independently from each paper.
4. Validates claims against their corresponding supporting evidence.
5. Summarizes validated claims.
6. Ranks claims by relevance to the research question.
7. Returns the top three claims per paper with comparative visualizations.

The system maintains paper-wise evidence and supporting passages to make generated findings traceable to their original sources.

---

## 🧠 Motivation

Large language models often:
- Hallucinate facts  
- Mix evidence across sources  
- Produce ungrounded summaries  

This system separates **retrieval, extraction, validation, and ranking** to ensure that responses remain evidence-based and inspectable.

---

## 🏗️ System Architecture

```text
User Research Question
        |
        v
Structured Query Parsing (Groq LLM)
        |
        v
Hybrid Evidence Retrieval
(E5 Embeddings + FAISS + BM25)
        |
        v
Per-Paper Claim Extraction (LLM)
        |
        v
Evidence-Based Claim Validation (LLM)
        |
        v
Claim Summarization (LLM)
        |
        v
Relevance-Based Claim Ranking (LLM)
        |
        v
Comparative Evidence Results

```
---

## Key Implementations

- Implemented hybrid retrieval using E5 semantic embeddings, FAISS-based vector similarity, BM25 keyword scoring, and evidence-likelihood weighting, with embedding caching.
- Integrated LangChain PromptTemplates for prompt management and RunnableSequence-based orchestration of query parsing, retrieval, and claim extraction.
- Implemented evidence-based claim validation, summarization, and relevance ranking, with structured JSON outputs and fallback claim extraction.

---

## 🛠️ Technology Stack

- **Backend:** Python, FastAPI, LangServe
- **LLM:** Groq API (`openai/gpt-oss-20b`)
- **Embeddings:** Sentence Transformers (`intfloat/e5-small-v2`)
- **Retrieval:** FAISS, BM25
- **Orchestration:** LangChain
- **Data Processing:** NumPy, Pandas, PyPDF

---

## 📁 Project Structure

```text

RAG_PROJECT/
│
├── backend/
│   ├── pipeline/
│   │   ├── query_parser.py
│   │   ├── retrieval.py
│   │   ├── claim_extraction.py
│   │   ├── claim_validation.py
│   │   ├── claim_summarizer.py
│   │   └── claim_ranker.py
│   │
│   ├── prompts/
│   │   ├── parse_query.txt
│   │   ├── extract_claims.txt
│   │   ├── validate_claim.txt
│   │   ├── summarize_claim.txt
│   │   └── rank_claims.txt
│   │
│   ├── scripts/
│   │   └── ingest_pdf.py
│   │
│   ├── data/
│   │   ├── papers/
│   │   ├── processed_chunks.json
│   │   ├── processed_embeddings.npy
│   │   └── embedding_meta.json
│   │
│   ├── server.py
│   └── requirements.txt
│
├── frontend/
│   ├── app/
│   ├── public/
│   ├── package.json
│   └── package-lock.json
│
└── README.md

```

---

## 🔒 Environment Variables

The backend requires the following environment variable:

```env
GROQ_API_KEY=your_api_key_here

```
---

## ▶️ Running Locally

Backend 
```text
cd backend 
pip install -r requirements.txt 
python server.py
```

Frontend 
```text
cd frontend 
npm install 
npm run dev
```
---

## 📜 License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.

