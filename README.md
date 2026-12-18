# Intelligent Document Q&A System Using RAG

## 1. Problem statement
Users often need to find answers inside long PDF and text documents. Manually searching these files is time-consuming. This project builds a Retrieval-Augmented Generation (RAG) application that retrieves relevant document passages and uses an LLM to answer questions grounded in those passages.

## 2. Features
- Upload PDF and TXT files.
- Extract text and split it into overlapping chunks.
- Generate embeddings using OpenAI embeddings.
- Store and retrieve vectors using ChromaDB.
- Generate context-grounded answers using an OpenAI chat model.
- Display retrieved passages and source filenames.
- Trace the RAG answer operation with Langfuse when configured.
- Evaluate retrieval Hit@4 and answer keyword coverage using a small golden dataset.

## 3. Architecture
```text
PDF/TXT Upload
     |
Text Extraction (pypdf)
     |
Chunking with overlap
     |
OpenAI Embeddings
     |
ChromaDB Vector Store
     |
User Question -> Query Embedding
     |
Top-K Similarity Retrieval
     |
Retrieved Context + Question
     |
OpenAI Chat Model
     |
Answer + Retrieved Source Passages
     |
Langfuse Trace / Evaluation
```

## 4. Requirements
- Python 3.10 or newer
- OpenAI API key with API access and available credits
- Langfuse account/project for hosted traces (optional for local app operation, but required for the Langfuse portion of the assignment)

## 5. Installation
```bash
python -m venv .venv
```
Activate the environment:

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install packages:
```bash
pip install -r requirements.txt
```

Create environment file:
```bash
# Windows
copy .env.example .env

# macOS/Linux
cp .env.example .env
```
Edit `.env` and add your OpenAI API key. Add Langfuse public key, secret key, and host to enable hosted traces. Never commit `.env` or expose API keys in a demo video or GitHub repository.

## 6. Run the application
```bash
streamlit run app.py
```
Upload `sample_knowledge.txt` or your own PDF/TXT file, click **Process documents**, then ask a question.

## 7. Run evaluation
First index `sample_knowledge.txt` in the app. Then run:
```bash
python evaluate.py
```
The evaluation script reports:
- Retrieval Hit@4: whether the expected source file is present among retrieved passages.
- Average answer keyword coverage: a simple automated indicator of whether expected terms appear in the answer.

These are baseline metrics only. Include manual review of factual correctness, relevance, groundedness, and source support in the final evaluation.

## 8. Langfuse setup
1. Create a Langfuse project.
2. Copy the project's public key, secret key, and host into `.env`.
3. Restart the Streamlit app.
4. Ask several questions.
5. Open the Langfuse project dashboard and inspect the `rag_answer` traces.
6. Capture a screenshot of a real trace for the demo. Do not fabricate traces.

If traces do not appear, check that the keys and host are correct and that the environment has network access.

## 9. Suggested evaluation table
| Test | Expected behaviour | Result to record |
|---|---|---|
| Relevant question | Answer supported by retrieved text | Pass/Fail |
| Missing information | System says context is insufficient | Pass/Fail |
| Different wording | Relevant passage is still retrieved | Pass/Fail |
| Multiple documents | Relevant source is identified | Pass/Fail |
| Langfuse | Trace is visible in dashboard | Pass/Fail |

Record actual results after running the application. Do not claim unperformed tests.

## 10. Limitations
- Requires an OpenAI API key and may incur API charges.
- Scanned PDFs without a text layer need OCR, which is not included.
- Retrieval quality depends on document quality, chunking, and embedding model.
- Similarity score is not a calibrated probability of correctness.
- The evaluation dataset is small and should be expanded for a serious assessment.

## 11. Future enhancements
- Add OCR for scanned PDFs.
- Add document-level access controls.
- Add reranking and hybrid keyword/vector search.
- Add larger human-reviewed evaluation sets.
- Add feedback collection and richer Langfuse evaluations.

## 12. Author details
Add your name, internship name, institution, and submission date before publishing.
