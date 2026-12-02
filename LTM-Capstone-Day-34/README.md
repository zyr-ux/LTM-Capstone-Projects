# Day 34 Capstone: Document Q&A Assistant (RAG)

## Overview

This project builds an end-to-end Retrieval-Augmented Generation (RAG) assistant on CPU over an offline Northwind Robotics employee handbook corpus (`DOCS`, 7 policy documents). It compares a naive dense bi-encoder retriever against an advanced retriever (metadata filtering, multi-query expansion, and cross-encoder re-ranking) and evaluates both on a 6-question `GOLD` set.

## Approach

1. **Chunking**: Split the 7 documents into 13 overlapping word-window chunks (`size=40`, `overlap=12`) with `doc_id` and `category` metadata.
2. **Vector Index**: Embedded chunks into a normalized `(13, 384)` matrix using `sentence-transformers/all-MiniLM-L6-v2`.
3. **Naive RAG**: Top-4 cosine retrieval paired with `google/flan-t5-base` under a strict context-only grounding prompt.
4. **Advanced RAG**: Category metadata filtering + 3-paraphrase multi-query pooling + `cross-encoder/ms-marco-MiniLM-L-6-v2` re-ranking.
5. **Evaluation**: Measured `recall@4`, `groundedness` (max answer-to-context cosine), and `relevance` (answer-to-reference cosine) on `GOLD`.

## Files

- `day34_capstone.ipynb`: Executed Jupyter notebook with all outputs and Step 8 written analysis.
- `README.md`: Project summary and observed results.

## Results (`GOLD`, 6 Questions)

| Pipeline | Recall@4 | Groundedness | Relevance |
| :--- | :---: | :---: | :---: |
| `naive` | 1.00 | 0.23 | 0.42 |
| `advanced` | 1.00 | 0.21 | 0.42 |

While `recall@4` saturated at `1.00` on this 13-chunk corpus, metadata filtering removed cross-domain distractors (`hr` chunks from `it` queries) and cross-encoder re-ranking widened the top-1 vs. top-2 margin on the travel-meal query from `0.131` (`0.351` vs. `0.220`) to `13.66` (`+2.97` vs. `-10.69`).

## How to Run

```bash
uv run jupyter nbconvert --to notebook --execute --inplace LTM-Capstone-Day-34/day34_capstone.ipynb
```
