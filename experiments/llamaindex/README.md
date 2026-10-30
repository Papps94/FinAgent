# FinAgent offline LlamaIndex experiment

This package is intentionally isolated from FinAgent's production `app/`
pipeline. It reads canonical `chunks.jsonl` and `facts.jsonl` files, builds a
temporary in-memory LlamaIndex index, evaluates retrieval, and writes only to
`data/experiments/llamaindex/`.

## Setup (PowerShell)

Install the optional dependency in FinAgent's existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-llamaindex.txt
```

No OpenAI, Qdrant, `.env`, or production credentials are used.

## Run

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m experiments.llamaindex --top-k 5
```

The command discovers existing `data/processed/**/chunks.jsonl` files, validates
the evaluation references against persisted VERIFIED facts, and creates a
timestamped `results-v1-*.json` file under
`data/experiments/llamaindex/`.

## Scope

LlamaIndex supplies `TextNode`, `VectorStoreIndex`, the in-memory simple vector
store, metadata filters, and the retriever. FinAgent experiment code supplies
read-only corpus loading, metadata mapping, deterministic fake embeddings,
fact-derived evaluation cases, metrics, validation, and result versioning.

The fake embedding is a signed SHA-256 feature-hashing representation of words
and adjacent word pairs. It is deterministic and somewhat lexical, but it has
not learned semantic meaning. Its scores are useful for testing wiring and
evaluation mechanics, not for judging production retrieval quality.

## Milestone 2: real-vector retrieval benchmark

Milestone 2 compares four retrieval configurations without changing the
production pipeline:

1. FinAgent's raw Qdrant cosine search without financial reranking.
2. A LlamaIndex retriever using a read-only adapter over the same collection,
   document vectors, filters, query vector, distance metric, and top-k.
3. The same LlamaIndex results followed by FinAgent's existing deterministic
   financial reranker.

The focused comparison now also reports **FinAgent existing retrieval** as its
primary baseline: expanded raw Qdrant candidates followed by the production
financial reranker. Raw FinAgent Qdrant search remains as a parity diagnostic,
so ranking changes caused by the adapter can be distinguished from changes
caused by the reranker.

FinAgent's payload is not in LlamaIndex's native serialized-node format. The
custom adapter maps the existing explicit payload to `TextNode` objects and
uses `chunk_id` as the node ID. Its write methods always raise an error. No
experimental collection or document-vector copy is required.

`retrieve_chunks_with_llamaindex()` has the same arguments and returns the same
`RetrievalResult` records as FinAgent's production `retrieve_chunks()`. It uses
FinAgent's embedding provider unchanged and supports company, reporting year,
document type, and document ID filters. It intentionally returns raw cosine
neighbors and does not reproduce the financial reranker unless the benchmark's
explicit reranked configuration is selected.

The free/default command never calls OpenAI:

```powershell
.\.venv\Scripts\python.exe -m experiments.llamaindex.real_vector_benchmark
```

It runs only when local Qdrant is available and all questions have compatible
cached vectors in:

```text
data/experiments/llamaindex/query_vectors-v1.jsonl
```

Otherwise it writes a versioned blocked/readiness report listing the missing
prerequisites. It never substitutes fake vectors.

Generating missing query vectors is a separate, explicitly paid action. It
requires both flags below and may consume OpenAI API credit:

```powershell
.\.venv\Scripts\python.exe -m experiments.llamaindex.real_vector_benchmark `
  --allow-paid-query-embeddings `
  --paid-confirmation ALLOW_OPENAI_EMBEDDING_CHARGES
```

This paid mode embeds only missing benchmark questions, atomically persists the
cache, and never re-embeds document chunks.

## Milestone 3: complete independent RAG

`complete_rag.py` is a separate end-to-end LlamaIndex demonstration over the
original five-page VINCI FY2025 PDF. It does not import or reuse FinAgent's
ingestion, chunks, Qdrant vectors, retriever, financial reranker, prompts, or
answer generator.

The pipeline is:

```text
PDFReader -> SentenceSplitter -> OpenAIEmbedding -> VectorStoreIndex

On managed Windows hosts, application control may block `tiktoken`'s native
extension. The experiment prefers cl100k tokenization and configures LlamaIndex
with it when available. If it cannot load, the offline splitter and cost estimator
use deterministic UTF-8 byte lengths, a conservative upper bound that creates
smaller nodes and higher cost estimates. This does not modify persisted indexes;
reuse an existing index unless you intentionally approve re-indexing.
          -> Retriever / QueryEngine -> OpenAIResponses
```

It uses `text-embedding-3-small` and `gpt-5-mini`. The answer model is isolated
from FinAgent's production `OPENAI_MODEL` setting and can be selected with the
global `--llm-model` option or the experiment-only `LLAMAINDEX_LLM_MODEL`
environment variable. The command-line option takes precedence. The index is stored below
`experiments/llamaindex/storage/vinci-2025/<configuration fingerprint>/`.
The fingerprint covers the PDF content, reader/splitter settings, embedding
model, and dimensions. Re-running `ingest` reuses an exact persisted index and
does not regenerate document embeddings.

### Free offline inspection

```powershell
.\.venv\Scripts\python.exe -m experiments.llamaindex.complete_rag inspect
```

This reads and splits the PDF locally, shows page/node counts, reports whether
a compatible index already exists, and estimates API cost. It does not create
an index or call OpenAI.

### Build the persisted index

This makes a paid embedding request only when the exact index is absent:

```powershell
.\.venv\Scripts\python.exe -m experiments.llamaindex.complete_rag ingest `
  --allow-paid-api `
  --paid-confirmation ALLOW_OPENAI_API_CHARGES
```

### Inspect retrieval

This uses the persisted document embeddings and makes one query-embedding call:

```powershell
.\.venv\Scripts\python.exe -m experiments.llamaindex.complete_rag retrieve `
  "What were VINCI's total assets in 2025?" `
  --top-k 3 `
  --allow-paid-api `
  --paid-confirmation ALLOW_OPENAI_API_CHARGES
```

### Ask with the QueryEngine

This makes a query-embedding call and an LLM generation call:

```powershell
.\.venv\Scripts\python.exe -m experiments.llamaindex.complete_rag `
  --llm-model gpt-5-mini `
  ask `
  "What were VINCI's total assets in 2025, and where is the figure reported?" `
  --top-k 3 `
  --allow-paid-api `
  --paid-confirmation ALLOW_OPENAI_API_CHARGES
```

The standard-token cost estimate for `gpt-5-mini` uses the OpenAI prices checked
on 2026-10-14: $0.25 per million input tokens and $2.00 per million output
tokens. Estimates exclude caching effects and can differ from billed usage.

### Use the same answer model as FinAgent

`gpt-5.6-terra` is a valid OpenAI Responses API model, but the pinned
`llama-index-llms-openai==0.7.8` package predates it. The experiment supplies
the model's documented 1,050,000-token context window so LlamaIndex does not
reject the model through its stale local registry. It also omits sampling
parameters for Terra's default reasoning mode. The exact model ID is still sent
to OpenAI; there is no model substitution.

The persisted index does not include the answer model in its fingerprint, so
this command reuses the existing VINCI document embeddings:

```powershell
.\.venv\Scripts\python.exe -m experiments.llamaindex.complete_rag `
  --llm-model gpt-5.6-terra `
  ask `
  "What were VINCI's total assets in 2025, and where is the figure reported?" `
  --top-k 3 `
  --allow-paid-api `
  --paid-confirmation ALLOW_OPENAI_API_CHARGES
```

The Terra estimate uses standard pricing checked on 2026-10-14: $2.00 per
million input tokens and $12.00 per million output tokens. Account access can
only be confirmed by an explicitly approved real API request.

Both `retrieve` and `ask` print node IDs, page labels, similarity scores, source
filenames, and retrieved text. No credentials are printed or persisted.

### Manual comparison with FinAgent

Ask the same questions through this CLI and FinAgent's `/ask` endpoint, then
compare retrieved pages, chunk boundaries, factual answer, citation support,
latency, and observed OpenAI usage. This is deliberately a hands-on comparison,
not another benchmark framework.

The PDF reader uses PyPDF text extraction. It does not perform OCR or preserve
the original two-dimensional table structure. Financial tables can be flattened,
column headers can become detached from values, and `SentenceSplitter` can split
logical rows or notes. Page provenance remains available, but a visually checked
PDF or a layout-aware parser is still necessary for high-assurance table facts.

## Five-question FinAgent vs LlamaIndex comparison

Run the free readiness check first. It verifies the configured model, existing
VINCI LlamaIndex storage, production Qdrant collection and VINCI points, API-key
presence, and verified reference facts without calling OpenAI:

```powershell
.\.venv\Scripts\python.exe -m experiments.llamaindex.compare_complete_rag readiness
```

The comparison retains each pipeline's existing retrieval, chunks, prompts, and
generation behavior. It records answers, sources, pages, scores, elapsed time,
and API usage fields returned by OpenAI. The reference-value check is only a
screening aid; final factual correctness remains explicitly marked for manual
review. Generated JSON files are written under
`experiments/llamaindex/results/` and ignored by Git.

The VINCI fixtures preserve the income statement's accounting labels. In
particular, `Revenue (*)` is EUR 74,599 million for 2025 (EUR 71,623 million
for 2024), while the distinct `Total revenue` row is EUR 75,372 million for
2025 (EUR 72,459 million for 2024). Evidence quotes in the fixtures are checked
as exact, contiguous substrings of the canonical source chunks.

## Expanded multi-company answer benchmark

`expanded_benchmark.py` is the manually reviewable Airbus/Safran/VINCI
comparison. It covers reported figures, year-over-year questions, IFRS versus
adjusted measures, parent-shareholder attribution, and insufficient evidence.
The dataset is `expanded_evaluation_cases.jsonl`; every supported reference has
an exact source quote, chunk ID, and pages.

For each question, both configurations receive the same text, company/year
filter, top-k, precomputed query vector, answer prompt, and answer model:

1. **FinAgent** uses production candidate expansion and the existing financial
   reranker.
2. **LlamaIndex** uses raw dense retrieval through the read-only adapter over
   the same production Qdrant collection.

The runner records retrieval and generation latency separately, retrieved
chunks/pages/scores, answers, citations, and provider token-usage fields. JSON
aggregates are grouped by company and question category. Automated correctness
and citation checks are screening signals only; the output deliberately keeps
factual correctness and passage relevance marked for human review.

The benchmark is paid-gated. This exact command embeds the 13 questions once
and generates two answers per question; it does not re-embed documents or
mutate Qdrant:

```powershell
.\.venv\Scripts\python.exe -m experiments.llamaindex.expanded_benchmark `
  --model gpt-5.6-terra `
  --top-k 5 `
  --allow-paid-api `
  --paid-confirmation ALLOW_OPENAI_EXPANDED_BENCHMARK_CHARGES
```

Do not run that command unless OpenAI charges are explicitly approved. The
experiment cannot isolate the value of LlamaIndex alone from the value of
FinAgent's reranker: removing the latter is precisely the replacement scenario
being measured. The systems share vectors and Qdrant, so this is not a
comparison of alternative indexing or chunking strategies.
