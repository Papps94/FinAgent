# FinAgent vs LlamaIndex real-vector retrieval benchmark

Status: **completed**

## Aggregate results

### finagent_existing_retrieval

- Mean latency: 2062.205 ms
- Hit@1: 0.000; Recall@1: 0.000
- Hit@3: 0.500; Recall@3: 0.500
- Hit@5: 0.500; Recall@5: 0.500
- Hit@10: 0.625; Recall@10: 0.625
- MRR@10: 0.245

### llamaindex_vector

- Mean latency: 2061.407 ms
- Hit@1: 0.250; Recall@1: 0.250
- Hit@3: 0.500; Recall@3: 0.500
- Hit@5: 0.500; Recall@5: 0.500
- Hit@10: 0.625; Recall@10: 0.625
- MRR@10: 0.393

### finagent_vector_baseline

- Mean latency: 2058.233 ms
- Hit@1: 0.250; Recall@1: 0.250
- Hit@3: 0.500; Recall@3: 0.500
- Hit@5: 0.500; Recall@5: 0.500
- Hit@10: 0.625; Recall@10: 0.625
- MRR@10: 0.393

### llamaindex_financial_reranker

- Mean latency: 2057.829 ms
- Hit@1: 0.000; Recall@1: 0.000
- Hit@3: 0.500; Recall@3: 0.500
- Hit@5: 0.500; Recall@5: 0.500
- Hit@10: 0.625; Recall@10: 0.625
- MRR@10: 0.245

## Per-question results

### airbus-2024-revenue (provisional)

Question: What was Airbus revenue for fiscal year 2024?

- **finagent_existing_retrieval** — 2062.701 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0046, airbus-2024-airbus-fy-2024-financial-statements-0051, airbus-2024-airbus-fy-2024-financial-statements-0007, airbus-2024-airbus-fy-2024-financial-statements-0188, airbus-2024-airbus-fy-2024-financial-statements-0182
- **llamaindex_vector** — 2054.531 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0007, airbus-2024-airbus-fy-2024-financial-statements-0046, airbus-2024-airbus-fy-2024-financial-statements-0051, airbus-2024-airbus-fy-2024-financial-statements-0001, airbus-2024-airbus-fy-2024-financial-statements-0008
- **finagent_vector_baseline** — 2045.530 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0007, airbus-2024-airbus-fy-2024-financial-statements-0046, airbus-2024-airbus-fy-2024-financial-statements-0051, airbus-2024-airbus-fy-2024-financial-statements-0001, airbus-2024-airbus-fy-2024-financial-statements-0008
- **llamaindex_financial_reranker** — 2052.007 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0046, airbus-2024-airbus-fy-2024-financial-statements-0051, airbus-2024-airbus-fy-2024-financial-statements-0007, airbus-2024-airbus-fy-2024-financial-statements-0188, airbus-2024-airbus-fy-2024-financial-statements-0182
- Existing FinAgent/LlamaIndex overlap@10: 0.700

### airbus-2024-total-assets (provisional)

Question: What were Airbus total assets at the end of fiscal year 2024?

- **finagent_existing_retrieval** — 2058.294 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0183, airbus-2024-airbus-fy-2024-financial-statements-0009, airbus-2024-airbus-fy-2024-financial-statements-0188, airbus-2024-airbus-fy-2024-financial-statements-0182, airbus-2024-airbus-fy-2024-financial-statements-0163
- **llamaindex_vector** — 2047.628 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0009, airbus-2024-airbus-fy-2024-financial-statements-0183, airbus-2024-airbus-fy-2024-financial-statements-0069, airbus-2024-airbus-fy-2024-financial-statements-0182, airbus-2024-airbus-fy-2024-financial-statements-0163
- **finagent_vector_baseline** — 2055.648 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0009, airbus-2024-airbus-fy-2024-financial-statements-0183, airbus-2024-airbus-fy-2024-financial-statements-0069, airbus-2024-airbus-fy-2024-financial-statements-0182, airbus-2024-airbus-fy-2024-financial-statements-0163
- **llamaindex_financial_reranker** — 2064.565 ms; Hit@5=1.000; top IDs: airbus-2024-airbus-fy-2024-financial-statements-0183, airbus-2024-airbus-fy-2024-financial-statements-0009, airbus-2024-airbus-fy-2024-financial-statements-0188, airbus-2024-airbus-fy-2024-financial-statements-0182, airbus-2024-airbus-fy-2024-financial-statements-0163
- Existing FinAgent/LlamaIndex overlap@10: 0.800

### airbus-2025-revenue (provisional)

Question: What was Airbus revenue for fiscal year 2025?

- **finagent_existing_retrieval** — 2056.187 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0034, airbus-2025-airbus-fy-2025-financial-statements-0037, airbus-2025-airbus-fy-2025-financial-statements-0036, airbus-2025-airbus-fy-2025-financial-statements-0035, airbus-2025-airbus-fy-2025-financial-statements-0033
- **llamaindex_vector** — 2071.929 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0037, airbus-2025-airbus-fy-2025-financial-statements-0034, airbus-2025-airbus-fy-2025-financial-statements-0036, airbus-2025-airbus-fy-2025-financial-statements-0035, airbus-2025-airbus-fy-2025-financial-statements-0146
- **finagent_vector_baseline** — 2055.765 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0037, airbus-2025-airbus-fy-2025-financial-statements-0034, airbus-2025-airbus-fy-2025-financial-statements-0036, airbus-2025-airbus-fy-2025-financial-statements-0035, airbus-2025-airbus-fy-2025-financial-statements-0146
- **llamaindex_financial_reranker** — 2056.285 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0034, airbus-2025-airbus-fy-2025-financial-statements-0037, airbus-2025-airbus-fy-2025-financial-statements-0036, airbus-2025-airbus-fy-2025-financial-statements-0035, airbus-2025-airbus-fy-2025-financial-statements-0033
- Existing FinAgent/LlamaIndex overlap@10: 0.700

### airbus-2025-total-assets (provisional)

Question: What were Airbus total assets at the end of fiscal year 2025?

- **finagent_existing_retrieval** — 2068.054 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0145, airbus-2025-airbus-fy-2025-financial-statements-0142, airbus-2025-airbus-fy-2025-financial-statements-0126, airbus-2025-airbus-fy-2025-financial-statements-0034, airbus-2025-airbus-fy-2025-financial-statements-0054
- **llamaindex_vector** — 2076.868 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0142, airbus-2025-airbus-fy-2025-financial-statements-0054, airbus-2025-airbus-fy-2025-financial-statements-0126, airbus-2025-airbus-fy-2025-financial-statements-0123, airbus-2025-airbus-fy-2025-financial-statements-0061
- **finagent_vector_baseline** — 2043.952 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0142, airbus-2025-airbus-fy-2025-financial-statements-0054, airbus-2025-airbus-fy-2025-financial-statements-0126, airbus-2025-airbus-fy-2025-financial-statements-0123, airbus-2025-airbus-fy-2025-financial-statements-0061
- **llamaindex_financial_reranker** — 2068.394 ms; Hit@5=0.000; top IDs: airbus-2025-airbus-fy-2025-financial-statements-0145, airbus-2025-airbus-fy-2025-financial-statements-0142, airbus-2025-airbus-fy-2025-financial-statements-0126, airbus-2025-airbus-fy-2025-financial-statements-0034, airbus-2025-airbus-fy-2025-financial-statements-0054
- Existing FinAgent/LlamaIndex overlap@10: 0.700

### safran-2025-revenue (provisional)

Question: What was Safran revenue for fiscal year 2025?

- **finagent_existing_retrieval** — 2087.905 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0023, safran-2025-safran-2025-universal-registration-document-0561, safran-2025-safran-2025-universal-registration-document-0120, safran-2025-safran-2025-universal-registration-document-0490, safran-2025-safran-2025-universal-registration-document-0452
- **llamaindex_vector** — 2058.945 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0023, safran-2025-safran-2025-universal-registration-document-0490, safran-2025-safran-2025-universal-registration-document-0119, safran-2025-safran-2025-universal-registration-document-0127, safran-2025-safran-2025-universal-registration-document-0473
- **finagent_vector_baseline** — 2056.035 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0023, safran-2025-safran-2025-universal-registration-document-0490, safran-2025-safran-2025-universal-registration-document-0119, safran-2025-safran-2025-universal-registration-document-0127, safran-2025-safran-2025-universal-registration-document-0473
- **llamaindex_financial_reranker** — 2052.547 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0023, safran-2025-safran-2025-universal-registration-document-0561, safran-2025-safran-2025-universal-registration-document-0120, safran-2025-safran-2025-universal-registration-document-0490, safran-2025-safran-2025-universal-registration-document-0452
- Existing FinAgent/LlamaIndex overlap@10: 0.500

### safran-2025-total-assets (provisional)

Question: What were Safran total assets at the end of fiscal year 2025?

- **finagent_existing_retrieval** — 2053.050 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0468, safran-2025-safran-2025-universal-registration-document-0454, safran-2025-safran-2025-universal-registration-document-0459, safran-2025-safran-2025-universal-registration-document-0452, safran-2025-safran-2025-universal-registration-document-0453
- **llamaindex_vector** — 2045.890 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0128, safran-2025-safran-2025-universal-registration-document-0454, safran-2025-safran-2025-universal-registration-document-0490, safran-2025-safran-2025-universal-registration-document-0452, safran-2025-safran-2025-universal-registration-document-0453
- **finagent_vector_baseline** — 2073.301 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0128, safran-2025-safran-2025-universal-registration-document-0454, safran-2025-safran-2025-universal-registration-document-0490, safran-2025-safran-2025-universal-registration-document-0452, safran-2025-safran-2025-universal-registration-document-0453
- **llamaindex_financial_reranker** — 2050.904 ms; Hit@5=0.000; top IDs: safran-2025-safran-2025-universal-registration-document-0468, safran-2025-safran-2025-universal-registration-document-0454, safran-2025-safran-2025-universal-registration-document-0459, safran-2025-safran-2025-universal-registration-document-0452, safran-2025-safran-2025-universal-registration-document-0453
- Existing FinAgent/LlamaIndex overlap@10: 0.800

### vinci-2025-revenue (provisional)

Question: What was VINCI revenue for fiscal year 2025?

- **finagent_existing_retrieval** — 2053.992 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- **llamaindex_vector** — 2062.364 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- **finagent_vector_baseline** — 2074.026 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- **llamaindex_financial_reranker** — 2074.604 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- Existing FinAgent/LlamaIndex overlap@10: 1.000

### vinci-2025-total-assets (provisional)

Question: What were VINCI total assets at the end of fiscal year 2025?

- **finagent_existing_retrieval** — 2057.459 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- **llamaindex_vector** — 2073.098 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- **finagent_vector_baseline** — 2061.609 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- **llamaindex_financial_reranker** — 2043.330 ms; Hit@5=1.000; top IDs: vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0003, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0002, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0001, vinci-2025-2025-vinci-consolidated-financial-statements-1edba4387b3a-0004
- Existing FinAgent/LlamaIndex overlap@10: 1.000

## Conclusion

Raw Qdrant and the read-only LlamaIndex adapter produced the same top-10 ordering for every case. Any difference from existing FinAgent retrieval is therefore attributable to FinAgent's financial reranker.

## Limitations

- All ground-truth cases are provisional pending human retrieval review.
- Latency is a local single-run measurement, not a load test.
- This benchmark evaluates retrieval only, not answer generation.
