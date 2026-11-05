# FinAgent vs LlamaIndex real-vector retrieval benchmark

Status: **blocked**

## Blockers

- Local production Qdrant collection is unavailable or incompatible
- 8 benchmark query vectors are not cached

No retrieval configuration ran and no fake vectors were substituted.
## Limitations

- All ground-truth cases are provisional pending human retrieval review.
- Latency is a local single-run measurement, not a load test.
- This benchmark evaluates retrieval only, not answer generation.
