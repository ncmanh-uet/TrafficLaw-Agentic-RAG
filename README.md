# Traffic Law Agentic RAG

Traffic Law Agentic RAG answers Vietnamese traffic-law questions with citations to legal documents and, when the local corpus is insufficient, web sources, prioritizing official domains. It combines hybrid search over a Vietnamese legal corpus with a bounded LangGraph workflow that checks the evidence before generating an answer or explaining that it lacks sufficient evidence.

## Web chatbot

TrafficRAG runs locally with a React and TypeScript frontend, a FastAPI backend, and PostgreSQL conversation history. Ask a question in Vietnamese, follow retrieval and generation progress through Server-Sent Events (SSE), and select a citation to inspect its source. You can reopen a conversation, ask follow-up questions, stop a run, retry a failed or cancelled run, and copy an answer with its sources.

[Run the web chatbot locally](#5-run-the-web-chatbot) · [Open the chat home screen](assets/screenshots/chat-home.png)

### Example conversation

**Xe máy đi vào đường cấm thì xử lý thế nào?**

The chatbot distinguishes a restricted road from an expressway. Select **S1** to inspect the cited provision. The [full answer](assets/screenshots/restricted-road.png) also shows where the agent found insufficient evidence to determine a license-point deduction.

![TrafficRAG desktop conversation about motorcycles entering a restricted road](assets/screenshots/restricted-road-original.png)

### Live checks

Two additional questions sent through the web interface with Claude Haiku 5.5 both returned answers. After reopening each conversation, I checked the first citation against the saved source metadata. These examples illustrate the interface and source lookup. See [benchmark results](#benchmark-results) for the separate quality evaluation.

| Question | What to look for |
| --- | --- |
| Người lái xe máy có được dùng điện thoại khi đang chạy xe không? | [Desktop answer](assets/screenshots/phone.png) with three distinct sources and a copy button. |
| Người ngồi sau xe máy có bắt buộc đội mũ bảo hiểm không? | [Mobile answer](assets/screenshots/helmet.png) with four distinct sources. **S4** opens the document title, article, clause and document number. |

<p align="center">
  <img src="assets/screenshots/helmet.png" alt="Mobile answer about helmet use for motorcycle passengers" width="320">
  <img src="assets/screenshots/mobile-source.png" alt="Source S4 showing Article 33, Clause 2 of Law 36/2024/QH15" width="320">
</p>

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
GENERATOR_MODEL=claude-haiku-5-5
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
python -m Sources.agentic_rag.example --env-file .env "Ô tô vượt đèn đỏ bị phạt bao nhiêu?"
```

The CLI returns JSON with the answer, resolved sources, citation status, and execution metrics. Add `--debug` to inspect the evidence and execution trace. [Workflow configuration and CLI options](Sources/agentic_rag/README.md)

### 5. Run the web chatbot

Complete steps 1–3, install Node.js 24 with npm, and set `DATABASE_URL` in the root `.env` to a PostgreSQL connection string using `postgresql+psycopg`. See [the environment template](.env.example) for the format. Keep credentials on the backend.

From the repository root, apply the migrations and start FastAPI in the first terminal:

```bash
python -m Sources.infrastructure.database.migrate upgrade --env-file .env
python -m Sources.api --env-file .env
```

Wait for [API readiness](http://127.0.0.1:8000/api/v1/health/ready). In a second terminal, run:

```bash
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open [http://localhost:5173](http://localhost:5173). The frontend connects to `http://127.0.0.1:8000` by default. For a different API origin, set `VITE_API_BASE_URL` in `frontend/.env.local` and update the backend CORS allowlist. Sending a question can consume model credits.

The local demo uses one shared development identity. Keep it local until authentication and usage limits are in place.

## Repository guide

- [`frontend/`](frontend) — React chat interface, Markdown answers and source panels.
- [`Sources/api/`](Sources/api) and [`Sources/application/`](Sources/application) — HTTP endpoints, SSE, conversation context and run execution.
- [`Sources/infrastructure/database/`](Sources/infrastructure/database) — PostgreSQL repositories and migrations.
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

## Application foundation

Install `requirements/api.txt` for the API/runtime environment, or the root
`requirements.txt` for the full development environment (API, evaluation and
data utilities). Nested requirements include the shared runtime automatically.

`Sources.api` and `Sources.application` define the new application boundaries.
The configuration check does not start a server or call the agent:

```powershell
.\venv\Scripts\python.exe -m Sources.application --env-file .env
```

See [local setup and environment configuration](docs/development/P1-01-local-setup.md).
`.env.example` contains public defaults and empty credential fields; keep `.env`
private and ignored.

The local FastAPI app runs in one process and loads the agent at startup. See [local API and limitations](docs/development/P1-03-local-api.md).
See [SSE execution and replay](docs/development/P3-02-streams.md). Authentication is scheduled for P5-01.
The [cleanup registry](docs/architecture/temporary-components.md) tracks temporary components.

P2-01 adds the PostgreSQL schema and Alembic migration CLI. P2-02 uses the [PostgreSQL history API](docs/development/P2-02-history.md). See
[database setup, verification and rollback policy](docs/development/P2-01-database-migrations.md).

Health endpoints are available at `/api/v1/health/live` and
`/api/v1/health/ready`. Readiness uses cached PostgreSQL, embedding and Qdrant checks;
missing optional web configuration is degraded, not a liveness failure. It does
not validate model credit or spend search quota. See [health policy and offline
localhost smoke test](docs/development/P1-04-health-readiness.md).

See [execution slots and recovery](docs/development/P2-03-execution.md) for dispatch, leases and shutdown.

The chatbot CLI now uses the shared factory/service with Anthropic and
`claude-haiku-5-5` defaults. Provider/model/token flags are reserved for benchmark
commands. See [agent service and resource lifetime](docs/development/P1-02-agent-service.md).

See [the retriever/reranker benchmark report](reports/benchmark/retriever_benchmark.md)
for Recall@10 and latency trade-offs, and [the baseline-versus-agent benchmark
report](reports/benchmark/agent_benchmark.md) for answer quality, coverage,
latency, and score review details. Both reports are written in Vietnamese.
