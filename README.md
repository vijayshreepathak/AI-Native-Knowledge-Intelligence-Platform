# Nexus Search AI

**AI Knowledge Intelligence Platform** — a production-style hybrid search engine that combines keyword, vector, entity, and graph retrieval with full pipeline transparency.

Built for teams who need more than a basic search box: every result explains *why* it ranked, and the **AI Search Playground** exposes each pipeline stage in real time.

---

## Screenshots

### Home — landing page
The entry point with hybrid search, AI reranking, and entity search highlighted. Users can search from here or open the Playground.

![Home page](Screenshots/V1.jpeg)

### Search results — hybrid ranking
Search for `virat kohli` returns ranked articles with vector (V), keyword (K), and entity (E) scores, extracted entity tags, and AI-generated related questions.

![Search results](Screenshots/V2.jpeg)

### Search results — explainability
Each result card shows source metadata, relevance scores, entity badges, and a **Why this result?** link for full signal breakdown.

![Search explainability](Screenshots/V3.jpeg)

### Article detail — enriched reading view
Full article page with AI summary, table of contents, and a sidebar of NER-extracted entities (people, orgs, locations).

![Article detail](Screenshots/v4.jpeg)

### Export — Markdown
One-click export of search results to Markdown for reports, docs, or sharing with stakeholders.

![Markdown export](Screenshots/v5.jpeg)

### Export — CSV
Structured CSV export with title, source, author, score, and URL — ready for spreadsheets or downstream analysis.

![CSV export](Screenshots/v6.jpeg)

---

## What It Does

| Capability | Description |
|------------|-------------|
| **Hybrid retrieval** | BM25 + vector embeddings + entity matching + knowledge graph in parallel |
| **Smart ranking** | Reciprocal Rank Fusion (RRF) + cross-encoder reranking |
| **Query intelligence** | Intent detection, expansion, spell correction, synonym injection |
| **Entity resolution** | Aliases resolve to one canonical entity (e.g. Virat / King Kohli / VK18) |
| **Explainability** | Per-result breakdown of keyword, vector, entity, and graph signals |
| **AI Search Playground** | Live debugger for the full retrieval pipeline |
| **Research copilot** | Evidence-based answers with citations from indexed articles |
| **Observability** | OpenTelemetry, Prometheus, Grafana, structured request logs |

No external LLM or paid API keys are required for core search.

---

## Architecture

### System overview

```mermaid
flowchart LR
    subgraph Frontend["Frontend — Next.js :3000"]
        UI[Search UI]
        PG[Playground]
    end

    subgraph API["Backend — FastAPI :8000"]
        QP[Query Processor]
        RRF[RRF Fusion]
        RE[Reranker]
    end

    subgraph Engines["Retrieval Engines"]
        B[BM25]
        V[Vector]
        E[Entity]
        G[Graph]
    end

    subgraph Stores["Data Layer"]
        PGDB[(PostgreSQL)]
        OS[(OpenSearch)]
        QD[(Qdrant)]
        NEO[(Neo4j)]
        RD[(Redis)]
    end

    UI & PG --> API
    QP --> B & V & E & G
    B & V & E & G --> RRF --> RE
    API --> PGDB & OS & QD & NEO & RD
```

### Search request flow

```
User query
    │
    ▼
┌─────────────────┐
│ Query Processor │  intent · expansion · NER · spell-check
└────────┬────────┘
         │
    ┌────┴────┬────────────┬────────────┐
    ▼         ▼            ▼            ▼
  BM25     Vector       Entity        Graph
(OpenSearch) (Qdrant)  (Postgres)   (Neo4j)
    │         │            │            │
    └────┬────┴────────────┴────────────┘
         ▼
┌─────────────────┐
│  RRF Fusion     │  merge rank lists (k=60)
└────────┬────────┘
         ▼
┌─────────────────┐
│ Cross-Encoder   │  final relevance scoring
│ Reranker        │
└────────┬────────┘
         ▼
   Ranked results + explainability metadata
```

---

## Technology Stack

| Layer | Technology | Role |
|-------|------------|------|
| **Frontend** | Next.js 16, React 19, Tailwind CSS | Web UI, Playground, API proxy |
| **Backend** | FastAPI, Python 3.11 | REST API, search orchestration |
| **ORM** | SQLAlchemy (async), asyncpg | PostgreSQL access |
| **Keyword search** | OpenSearch 2.11 | BM25 full-text index |
| **Vector search** | Qdrant 1.7, sentence-transformers | Embedding retrieval (MiniLM-L6-v2) |
| **Reranking** | Cross-encoder (ms-marco-MiniLM) | Query–passage relevance |
| **Database** | PostgreSQL 16 | Articles, entities, analytics |
| **Cache / queue** | Redis 7, Celery | Search cache, async indexing |
| **Knowledge graph** | Neo4j 5.15 | Entity relationships |
| **NLP** | spaCy (en_core_web_sm) | Named entity recognition |
| **Auth** | Clerk (optional) | Sign-in, bookmarks |
| **Monitoring** | Prometheus, Grafana, OpenTelemetry | Metrics and tracing |

---

## Project Structure

### Root files & folders

| Path | Description |
|------|-------------|
| **`backend/`** | FastAPI application — search orchestration, indexing, graph, copilot, and REST API |
| **`frontend/`** | Next.js web app — search UI, Playground, admin, and local API proxy |
| **`infra/`** | Prometheus and Grafana configuration for metrics and dashboards |
| **`.github/`** | CI workflows (lint, test, build) |
| **`Screenshots/`** | UI screenshots referenced in this README |
| **`docker-compose.yml`** | Spins up PostgreSQL, Redis, OpenSearch, Qdrant, Neo4j, backend, Celery, and monitoring |
| **`start-local.bat`** | Windows one-click script — starts Docker services, seeds data, and launches the frontend |
| **`.env.example`** files | Environment templates for backend (`backend/`) and frontend (`frontend/.env.local.example`) |
| **`.pre-commit-config.yaml`** | Pre-commit hooks for code quality |
| **`.gitignore`** | Excludes build artifacts, secrets, and local env files |

### Code layout

```
nexus-search/
├── docker-compose.yml          # All backend services (name: nexus-search)
├── start-local.bat             # Windows local startup helper
├── Screenshots/                # README screenshots (V1–v6)
├── backend/
│   ├── app/
│   │   ├── api/routes/         # REST endpoints
│   │   ├── services/
│   │   │   ├── search/         # BM25, vector, RRF, reranker, NER
│   │   │   ├── playground/     # Pipeline instrumentation
│   │   │   ├── graph/          # Neo4j knowledge graph
│   │   │   ├── indexing/       # Article ingest pipeline
│   │   │   └── copilot/        # Research assistant
│   │   └── models/             # Database + API schemas
│   ├── scripts/seed.py         # Sample article dataset
│   └── tests/
├── frontend/
│   ├── src/app/                # Pages (search, playground, admin)
│   ├── src/components/         # UI components
│   └── src/app/api/v1/         # Local API proxy → backend
└── infra/                      # Prometheus & Grafana configs
```

---

## How to Run

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) — running
- **Node.js 20+**
- **8 GB RAM** recommended (OpenSearch + embedding models)

### Step 1 — Start backend services

From the project root:

```bash
docker compose up -d --build
```

Wait until all containers are healthy (~1–2 minutes on first run).

Seed sample articles:

```bash
docker compose exec backend python -m scripts.seed
```

### Step 2 — Configure frontend

```bash
cd frontend
cp .env.local.example .env.local
npm install
```

Default `frontend/.env.local`:

```env
NEXT_PUBLIC_API_URL=/api/v1
BACKEND_URL=http://localhost:8000
```

Clerk keys are optional for local use — sign-in is skipped with placeholder keys.

### Step 3 — Start frontend

```bash
npm run dev
```

**Windows shortcut:** run `start-local.bat` from the project root (starts Docker + frontend).

### Step 4 — Open the app

| Page | URL |
|------|-----|
| Home | http://localhost:3000 |
| Search | http://localhost:3000/search |
| **AI Search Playground** | http://localhost:3000/playground |
| API documentation | http://localhost:8000/docs |
| Neo4j Browser | http://localhost:7474 |
| Grafana | http://localhost:3001 |

### Step 5 — Verify

```bash
curl http://localhost:8000/health
curl "http://localhost:8000/api/v1/search?q=Virat%20Kohli"
```

Try searches: `Virat Kohli`, `Google AI`, `machine learning`.

> **Note:** The first search after startup may take ~30 seconds while embedding models load. Subsequent searches are much faster.

---

## Key API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/search?q=` | Hybrid search with explainability |
| `POST` | `/api/v1/playground/analyze` | Full pipeline debug response |
| `POST` | `/api/v1/copilot` | Research copilot with citations |
| `GET` | `/api/v1/graph/{entity_id}` | Knowledge graph subgraph |
| `GET` | `/health` | Service health check |

Interactive API docs: http://localhost:8000/docs

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| **Search failed / Failed to fetch** | Ensure Docker Desktop is running → `docker compose up -d` |
| **Internal Server Error** | `docker compose restart backend`, wait 15s, hard-refresh browser |
| **No search results** | Re-run seed: `docker compose exec backend python -m scripts.seed` |
| **Slow first query** | Normal — ML models loading on cold start |
| **Port 3000 in use** | Stop other Next.js instances or use `npm run dev -- -p 3001` |

---

## License

MIT
