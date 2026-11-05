# FinAgent vs LlamaIndex real-vector retrieval benchmark

Status: **completed**

## Aggregate results

### finagent_existing_retrieval

- Mean latency: 2073.259 ms
- Hit@1: 0.000; Recall@1: 0.000
- Hit@3: 0.500; Recall@3: 0.500
- Hit@5: 0.500; Recall@5: 0.500
- Hit@10: 0.625; Recall@10: 0.625
- MRR@10: 0.245

### llamaindex_vector

- Mean latency: 2066.439 ms
- Hit@1: 0.250; Recall@1: 0.250
- Hit@3: 0.500; Recall@3: 0.500
- Hit@5: 0.500; Recall@5: 0.500
- Hit@10: 0.625; Recall@10: 0.625
- MRR@10: 0.393

### finagent_vector_baseline

- Mean latency: 2062.155 ms
- Hit@1: 0.250; Recall@1: 0.250
- Hit@3: 0.500; Recall@3: 0.500
- Hit@5: 0.500; Recall@5: 0.500
- Hit@10: 0.625; Recall@10: 0.625
- MRR@10: 0.393

### llamaindex_financial_reranker

- Mean latency: 2065.220 ms
- Hit@1: 0.000; Recall@1: 0.000
- Hit@3: 0.500; Recall@3: 0.500
- Hit@5: 0.500; Recall@5: 0.500
- Hit@10: 0.625; Recall@10: 0.625
- MRR@10: 0.245

## Per-question results

### airbus-2024-revenue (provisional)

Question: What was Airbus revenue for fiscal year 2024?

- **finagent_existing_retrieval** — 2080.038 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0046, airbus-2024-airbus-fy-2024-financial-statements-0051, airbus-2024-airbus-fy-2024-financial-statements-0007, airbus-2024-airbus-fy-2024-financial-statements-0188, airbus-2024-airbus-fy-2024-financial-statements-0182
- **llamaindex_vector** — 2067.143 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0007, airbus-2024-airbus-fy-2024-financial-statements-0046, airbus-2024-airbus-fy-2024-financial-statements-0051, airbus-2024-airbus-fy-2024-financial-statements-0001, airbus-2024-airbus-fy-2024-financial-statements-0008
- **finagent_vector_baseline** — 2093.472 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0007, airbus-2024-airbus-fy-2024-financial-statements-0046, airbus-2024-airbus-fy-2024-financial-statements-0051, airbus-2024-airbus-fy-2024-financial-statements-0001, airbus-2024-airbus-fy-2024-financial-statements-0008
- **llamaindex_financial_reranker** — 2065.548 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0046, airbus-2024-airbus-fy-2024-financial-statements-0051, airbus-2024-airbus-fy-2024-financial-statements-0007, airbus-2024-airbus-fy-2024-financial-statements-0188, airbus-2024-airbus-fy-2024-financial-statements-0182
- Existing FinAgent/LlamaIndex overlap@10: 0.700

### airbus-2024-total-assets (provisional)

Question: What were Airbus total assets at the end of fiscal year 2024?

- **finagent_existing_retrieval** — 2067.647 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0183, airbus-2024-airbus-fy-2024-financial-statements-0009, airbus-2024-airbus-fy-2024-financial-statements-0188, airbus-2024-airbus-fy-2024-financial-statements-0182, airbus-2024-airbus-fy-2024-financial-statements-0163
- **llamaindex_vector** — 2070.664 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0009, airbus-2024-airbus-fy-2024-financial-statements-0183, airbus-2024-airbus-fy-2024-financial-statements-0069, airbus-2024-airbus-fy-2024-financial-statements-0182, airbus-2024-airbus-fy-2024-financial-statements-0163
- **finagent_vector_baseline** — 2067.479 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0009, airbus-2024-airbus-fy-2024-financial-statements-0183, airbus-2024-airbus-fy-2024-financial-statements-0069, airbus-2024-airbus-fy-2024-financial-statements-0182, airbus-2024-airbus-fy-2024-financial-statements-0163
- **llamaindex_financial_reranker** — 2053.907 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0183, airbus-2024-airbus-fy-2024-financial-statements-0009, airbus-2024-airbus-fy-2024-financial-statements-0188, airbus-2024-airbus-fy-2024-financial-statements-0182, airbus-2024-airbus-fy-2024-financial-statements-0163
- Existing FinAgent/LlamaIndex overlap@10: 0.800

### airbus-2025-revenue (provisional)

Question: What was Airbus revenue for fiscal year 2025?

- **finagent_existing_retrieval** — 2073.177 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0034, airbus-2025-airbus-fy-2025-financial-statements-0037, airbus-2025-airbus-fy-2025-financial-statements-0036, airbus-2025-airbus-fy-2025-financial-statements-0035, airbus-2025-airbus-fy-2025-financial-statements-0033
- **llamaindex_vector** — 2061.310 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0037, airbus-2025-airbus-fy-2025-financial-statements-0034, airbus-2025-airbus-fy-2025-financial-statements-0036, airbus-2025-airbus-fy-2025-financial-statements-0035, airbus-2025-airbus-fy-2025-financial-statements-0146
- **finagent_vector_baseline** — 2060.632 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0037, airbus-2025-airbus-fy-2025-financial-statements-0034, airbus-2025-airbus-fy-2025-financial-statements-0036, airbus-2025-airbus-fy-2025-financial-statements-0035, airbus-2025-airbus-fy-2025-financial-statements-0146
- **llamaindex_financial_reranker** — 2082.648 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0034, airbus-2025-airbus-fy-2025-financial-statements-0037, airbus-2025-airbus-fy-2025-financial-statements-0036, airbus-2025-airbus-fy-2025-financial-statements-0035, airbus-2025-airbus-fy-2025-financial-statements-0033
- Existing FinAgent/LlamaIndex overlap@10: 0.700

### airbus-2025-total-assets (provisional)

Question: What were Airbus total assets at the end of fiscal year 2025?

- **finagent_existing_retrieval** — 2080.023 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0145, airbus-2025-airbus-fy-2025-financial-statements-0142, airbus-2025-airbus-fy-2025-financial-statements-0126, airbus-2025-airbus-fy-2025-financial-statements-0034, airbus-2025-airbus-fy-2025-financial-statements-0054
- **llamaindex_vector** — 2057.179 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0142, airbus-2025-airbus-fy-2025-financial-statements-0054, airbus-2025-airbus-fy-2025-financial-statements-0126, airbus-2025-airbus-fy-2025-financial-statements-0123, airbus-2025-airbus-fy-2025-financial-statements-0061
- **finagent_vector_baseline** — 2050.683 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0142, airbus-2025-airbus-fy-2025-financial-statements-0054, airbus-2025-airbus-fy-2025-financial-statements-0126, airbus-2025-airbus-fy-2025-financial-statements-0123, airbus-2025-airbus-fy-2025-financial-statements-0061
- **llamaindex_financial_reranker** — 2069.847 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0145, airbus-2025-airbus-fy-2025-financial-statements-0142, airbus-2025-airbus-fy-2025-financial-statements-0126, airbus-2025-airbus-fy-2025-financial-statements-0034, airbus-2025-airbus-fy-2025-financial-statements-0054
- Existing FinAgent/LlamaIndex overlap@10: 0.700

### safran-2025-revenue (provisional)

Question: What was Safran revenue for fiscal year 2025?

- **finagent_existing_retrieval** — 2081.540 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0023, safran-2025-safran-2025-universal-registration-document-0561, safran-2025-safran-2025-universal-registration-document-0120, safran-2025-safran-2025-universal-registration-document-0490, safran-2025-safran-2025-universal-registration-document-0452
- **llamaindex_vector** — 2075.813 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0023, safran-2025-safran-2025-universal-registration-document-0490, safran-2025-safran-2025-universal-registration-document-0119, safran-2025-safran-2025-universal-registration-document-0127, safran-2025-safran-2025-universal-registration-document-0473
- **finagent_vector_baseline** — 2048.873 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0023, safran-2025-safran-2025-universal-registration-document-0490, safran-2025-safran-2025-universal-registration-document-0119, safran-2025-safran-2025-universal-registration-document-0127, safran-2025-safran-2025-universal-registration-document-0473
- **llamaindex_financial_reranker** — 2058.124 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0023, safran-2025-safran-2025-universal-registration-document-0561, safran-2025-safran-2025-universal-registration-document-0120, safran-2025-safran-2025-universal-registration-document-0490, safran-2025-safran-2025-universal-registration-document-0452
- Existing FinAgent/LlamaIndex overlap@10: 0.500

### safran-2025-total-assets (provisional)

Question: What were Safran total assets at the end of fiscal year 2025?

- **finagent_existing_retrieval** — 2081.045 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0468, safran-2025-safran-2025-universal-registration-document-0454, safran-2025-safran-2025-universal-registration-document-0459, safran-2025-safran-2025-universal-registration-document-0452, safran-2025-safran-2025-universal-registration-document-0453
- **llamaindex_vector** — 2085.581 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0128, safran-2025-safran-2025-universal-registration-document-0454, safran-2025-safran-2025-universal-registration-document-0490, safran-2025-safran-2025-universal-registration-document-0452, safran-2025-safran-2025-universal-registration-document-0453
- **finagent_vector_baseline** — 2064.131 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0128, safran-2025-safran-2025-universal-registration-document-0454, safran-2025-safran-2025-universal-registration-document-0490, safran-2025-safran-2025-universal-registration-document-0452, safran-2025-safran-2025-universal-registration-document-0453
- **llamaindex_financial_reranker** — 2086.259 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0468, safran-2025-safran-2025-universal-registration-document-0454, safran-2025-safran-2025-universal-registration-document-0459, safran-2025-safran-2025-universal-registration-document-0452, safran-2025-safran-2025-universal-registration-document-0453
- Existing FinAgent/LlamaIndex overlap@10: 0.800

### vinci-2025-revenue (provisional)

Question: What was VINCI revenue for fiscal year 2025?

- **finagent_existing_retrieval** — 2055.136 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- **llamaindex_vector** — 2044.676 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- **finagent_vector_baseline** — 2046.605 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- **llamaindex_financial_reranker** — 2043.540 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- Existing FinAgent/LlamaIndex overlap@10: 1.000

### vinci-2025-total-assets (provisional)

Question: What were VINCI total assets at the end of fiscal year 2025?

- **finagent_existing_retrieval** — 2067.469 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- **llamaindex_vector** — 2069.148 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- **finagent_vector_baseline** — 2065.363 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- **llamaindex_financial_reranker** — 2061.886 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- Existing FinAgent/LlamaIndex overlap@10: 1.000

## Conclusion

Raw Qdrant and the read-only LlamaIndex adapter produced the same top-10 ordering for every case. Any difference from existing FinAgent retrieval is therefore attributable to FinAgent's financial reranker.

## Limitations

- All ground-truth cases are provisional pending human retrieval review.
- Latency is a local single-run measurement, not a load test.
- This benchmark evaluates retrieval only, not answer generation.
