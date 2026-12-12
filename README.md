# Traffic Law Agentic RAG

Traffic Law Agentic RAG answers Vietnamese traffic-law questions with citations to legal documents and, when the local corpus is insufficient, web sources, prioritizing official domains. It combines hybrid search over a Vietnamese legal corpus with a bounded LangGraph workflow that checks the evidence before generating an answer or explaining that it lacks sufficient evidence.

## How it works

1. **Ingest and index.** Parse and clean legal PDFs, then split them along the Vietnamese legal hierarchy (Điều, Khoản, Điểm). Store chunk text and legal metadata in JSONL and index multilingual E5 embeddings in Qdrant.
2. **Retrieve and rank.** Fuse Qdrant dense retrieval with a local BM25 index using Reciprocal Rank Fusion (RRF). The retriever supports optional cross-encoder reranking.
3. **Verify and recover.** A deterministic LangGraph planner can expand the query once and check relevance, coverage, source authority, and date requirements. If the evidence is insufficient or generation returns an invalid citation or a refusal, the agent can run one Tavily search and verify the new evidence.
4. **Generate and cite.** The generator answers in Vietnamese using selected evidence and stable source IDs. The runtime resolves IDs to source metadata and records the agent's decisions, tool calls, latency, and stop reason.

```mermaid
flowchart TD
    A["Legal PDFs"] --> B["Hierarchical chunks"]
    B --> C["Qdrant vectors and local BM25 corpus"]
    Q["Vietnamese question"] --> R["Hybrid retrieval"]
    C --> R
    R --> V["Verify evidence"]
    V -->|Sufficient| G["Generate an answer with citations"]
    V -->|Recovery available| W["Tavily search"]
    W --> V
    V -->|Insufficient after recovery| F["Explain that evidence is insufficient"]
```

## Benchmark results

### Hybrid retrieval and reranking

On 50 queries, reranking the top 50 fused candidates with `BAAI/bge-reranker-v2-m3` raised **Recall@10 from 0.91 to 0.92**, with mean retrieval latency rising from **118 ms to 5.36 s** on the benchmark setup. Reranking is disabled in the example CLI and in the agent comparison below. [Benchmark instructions](test/evaluation_retriever/README.md) · [Saved retrieval results](test/evaluation_retriever/results_full/reranker_benchmark_summary.csv)

### Agent versus single-pass RAG

The comparison covered 65 Vietnamese questions: 10 pilot questions and 55 test questions. Both variants used the same corpus, retriever, context selector, and generator within each split. The agent added query expansion, evidence verification, and bounded web recovery. The quality scores below include manual review of test scores and use the questions with valid scores in both variants for each metric.

| Metric | Single-pass RAG | Agent | Questions |
| --- | ---: | ---: | ---: |
| Factual Correctness (Ragas) | 0.6142 | **0.7368** | 59 |
| Faithfulness (Ragas) | 0.9390 | **0.9442** | 49 |
| Claim-level Citation F1 | 0.5928 | **0.6102** | 50 |
| Answer coverage | 49/60 (81.7%) | **57/60 (95.0%)** | 60 answerable |
| Mean end-to-end latency | **4.36 s** | 8.87 s | 65 |

The agent produced answers for seven of the ten questions that required web evidence, compared with zero for the baseline. Answer coverage counts responses marked `answered`. Factual Correctness measures answer content separately. Citation F1 scores whether each claim's cited sources support it. The benchmark compares the complete agent workflow with the baseline. [Evaluation protocol and commands](test/evaluation_agent/README.md)

## Run locally

### 1. Install dependencies

Use Python 3.13, the version used for the saved retrieval benchmark. From the repository root:

```bash
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `.\venv\Scripts\python.exe` in place of `python` for the install and run commands after creating the environment.

### 2. Configure the services

Create a local `.env` file. This example uses Claude. Set `GENERATOR_MODEL` to a model ID available to your account.

```dotenv
QDRANT_URL=https://your-qdrant-endpoint
QDRANT_API_KEY=your_qdrant_key
QDRANT_COLLECTION=Traffic_Law_Hybrid
QDRANT_TIMEOUT=120
VECTOR_SIZE=768
GENERATOR_PROVIDER=anthropic
GENERATOR_MODEL=your_claude_model_id
ANTHROPIC_API_KEY=your_anthropic_key
TAVILY_API_KEY=your_tavily_key
```

For Qdrant running locally at `localhost:6333`, omit `QDRANT_URL` and set `QDRANT_HOST=localhost` and `QDRANT_PORT=6333` for the indexer. For an alternative generator, use `GENERATOR_PROVIDER=openai` with `OPENAI_API_KEY`, or `GENERATOR_PROVIDER=google` with `GOOGLE_API_KEY`, and set the corresponding model ID. If you override `EMBEDDING_MODEL`, use the same model for indexing and querying, and match `VECTOR_SIZE` to its output dimension.

### 3. Prepare the corpus and Qdrant collection

The repository contains the ingestion, indexing, and evaluation code. The legal corpus and the full evaluation datasets are kept under the Git-ignored `Data/` directory and are not bundled. To run a query, put the prepared chunks in `Data/all_chunks.jsonl` and use a Qdrant collection indexed from that same file. Keep the JSONL row order consistent with the Qdrant point IDs because the local BM25 index uses that mapping.

For a new corpus, start with the [PDF cleaning scripts](Sources/ingestion) to populate `Data/cleaned/luat`, `Data/cleaned/nghidinh`, and `Data/cleaned/thongtu`. Run the [hierarchical chunker](Sources/ingestion/semantic_chunker.py) to export JSONL, then build the collection:

```bash
python -m Sources.ingestion.semantic_chunker
python -X utf8 -m Sources.indexing.indexer --jsonl Data/all_chunks.jsonl
```

The recency and coverage of the answer depend on the source documents you index.

### 4. Ask a question

```bash
python -m Sources.agentic_rag.example "Ô tô vượt đèn đỏ bị phạt bao nhiêu?"
```

The CLI returns JSON with the answer, resolved sources, citation status, and execution metrics. Add `--debug` to inspect the evidence and execution trace. [Workflow configuration and CLI options](Sources/agentic_rag/README.md)

## Repository guide

- [`Sources/ingestion/`](Sources/ingestion) — legal PDF cleaning and hierarchical chunking.
- [`Sources/indexing/`](Sources/indexing) — Qdrant collection setup and document indexing.
- [`Sources/rag_core/`](Sources/rag_core) — hybrid retrieval, reranking, and source-grounded generation.
- [`Sources/agentic_rag/`](Sources/agentic_rag) — planning, evidence verification, Tavily recovery, and tracing.
- [`test/evaluation_retriever/`](test/evaluation_retriever) and [`test/evaluation_agent/`](test/evaluation_agent) — retrieval benchmarks, comparison runners, and answer scoring.

Run the workflow tests with fake components:

```bash
python -m unittest test.test_agentic_rag
```

The evaluation runners require a configured corpus and model credentials to reproduce the model-based comparisons. Use the saved retrieval results to inspect the reported recall and latency without calling external services.
