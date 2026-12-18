# 5–10 Minute Demo Video Script

**Important:** Record the actual running application and actual Langfuse dashboard. Do not show API keys.

## 0:00–1:00 — Introduction and problem statement
"Hello. My project is Intelligent Document Q&A System Using Retrieval-Augmented Generation. Searching long documents manually takes time. This application lets a user upload documents and ask questions in natural language. It retrieves relevant passages and generates an answer based on those passages."

## 1:00–2:00 — GitHub repository
Show the repository and explain:
- `app.py`: Streamlit interface.
- `rag.py`: extraction, chunking, embeddings, retrieval, generation and tracing.
- `evaluate.py`: evaluation.
- `evaluation/golden_dataset.json`: test questions and expected keywords.
- `requirements.txt`: dependencies.

## 2:00–5:00 — Live demonstration
1. Run `streamlit run app.py`.
2. Upload `sample_knowledge.txt` or a suitable PDF.
3. Click Process documents.
4. Ask: "What are the main stages of a RAG pipeline?"
5. Show the generated answer and retrieved source passages.
6. Ask a question not covered by the document and show the insufficient-context response.

## 5:00–6:30 — Evaluation
Show `python evaluate.py` and explain Retrieval Hit@4 and answer keyword coverage. Report the actual values printed by your run. Explain that these are baseline metrics and that manual checking is also necessary.

## 6:30–8:00 — Langfuse traces
Open the Langfuse dashboard. Show a real `rag_answer` trace, its input/output, and any available timing or generation details. Explain how traces help debug LLM applications.

## 8:00–9:00 — Conclusion
"The project demonstrates document ingestion, vector embeddings, semantic retrieval, LLM answer generation, source display, evaluation, and LLM observability. Future improvements include OCR, reranking, hybrid search, and a larger evaluation dataset."

## Before recording
- Ensure the app works from a fresh terminal.
- Use a non-sensitive sample document.
- Run at least three evaluation questions.
- Confirm a real trace appears in Langfuse.
- Hide terminal secrets and `.env`.
- Keep the video between 5 and 10 minutes.
