# RAG Policy Search — Research & Evaluation

The original research implementation and full evaluation of a
retrieval-augmented generation (RAG) system for semantic search across
20 QMUL Finance & Governance policy documents (237 section-level chunks).

**➡ Productionised version:** [ml-classics-rag](https://github.com/rgsraj77/ml-classics-rag)
— the same pipeline refactored into a deployable app · **[live demo](https://ml-classics-rag.streamlit.app/)**

## What's here

A single end-to-end notebook covering:

- **Preprocessing:** PDF ingestion (PyMuPDF / pdfplumber), boilerplate removal,
  section-level chunking
- **Hybrid retrieval:** BM25 (k1=1.2, b=0.5) + TF-IDF vector space model,
  fused with Reciprocal Rank Fusion (k=60); controlled synonym query
  expansion; section-title boosting
- **Test collection (Cranfield paradigm):** 40 hand-written queries
  (2 per document) with 230 graded relevance judgements (qrels)
- **Stage 1 evaluation** — classical IR metrics via `ir_measures`
- **Stage 2 evaluation** — RAG answer quality via RAGAS, with GPT-4o-mini as
  generator and Gemini 2.5 Flash as an independent LLM judge

## Results

Classical IR (cutoff 10):

| Model | P@10 | MRR@10 | R@10 | nDCG@10 |
|-------|------|--------|------|---------|
| BM25  | 0.280 | **0.786** | 0.609 | **0.589** |
| VSM   | 0.295 | 0.673 | 0.632 | 0.546 |
| RRF   | 0.295 | 0.761 | **0.639** | 0.588 |

RAG answer quality (RAGAS):

| Model | Faithfulness | Answer relevancy | Context utilization |
|-------|--------------|------------------|---------------------|
| BM25  | 0.965 | 0.908 | **0.665** |
| VSM   | 0.943 | 0.912 | 0.591 |
| RRF   | **0.974** | **0.926** | 0.629 |

Key improvements over the baseline: section-title boosting, BM25 parameter
tuning for short policy chunks, and claim-level faithfulness judging.

## Context

MSc Information Retrieval coursework, Queen Mary University of London (2026).
Group coursework — my contributions: implemented all three retrieval models
(BM25, TF-IDF vector space model, and Reciprocal Rank Fusion) with query
expansion, and built the LLM integration — prompt construction and grounded answer generation with citations (GPT-4o-mini). 
