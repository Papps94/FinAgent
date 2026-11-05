# FinAgent v4 vs v5 real-world validation assessment

## Scope

- Production collection: `finagent_chunks_openai_text_embedding_3_small_v1`
- Collection size before and after: 1,326 points
- Extraction model: `gpt-5.6-terra`
- Embedding model: `text-embedding-3-small`
- Targets: Airbus 2024, Airbus 2025, Safran 2025, VINCI 2025
- Concepts: revenue, operating profit, net income attributable to owners, total assets, total equity, and equity attributable to owners
- Three extraction attempts per target
- Retrieval was performed once per target and reused for all three attempts

The benchmark projected every v5 model candidate into the current v4 validator,
then validated the same candidate with v5. This isolates validation differences
from retrieval differences. Persisted verified facts were used as a read-only
reference baseline, not as extraction inputs.

## Execution summary

| Measure | Result |
|---|---:|
| Planned extraction calls | 12 |
| Successful structured extractions | 11 |
| Structured extraction errors | 1 |
| Candidate facts returned | 67 |
| v4 verified candidates | 12 |
| v5 verified candidates | 10 |
| v4/v5 status disagreements | 2 |
| Generation latency, min / average / max | 22.68 / 28.78 / 38.68 seconds |
| Average retrieval latency per target | 44.90 seconds |

The failed call was Airbus 2025 repetition 3 with a Pydantic
`ValidationError`. Provider usage was unavailable for that failed parse.

## Validator disagreements

Both disagreements occurred in Safran 2025 repetition 2:

| Concept | Value | v4 | v5 | Explanation |
|---|---:|---|---|---|
| Revenue | EUR 31,189m | verified | review_required | The GPT-provided consolidation-scope span was not an exact substring of its cited chunk. |
| Equity attributable to owners | EUR 14,839m | verified | review_required | The same non-contiguous or altered consolidation-scope evidence failed exact containment. |

These are conservative v5 rejections. They do not show an incorrect v5
acceptance, but they show that the current evidence-span contract is difficult
for the model to satisfy consistently with flattened PDF text.

## Material extraction findings

### Correct values but unstable formatting

The model alternated between `normalized_value="69230"` and
`normalized_value="69,230"`. The latter correctly conveys the amount but
violates the deterministic normalized-number contract and therefore becomes
`review_required`. This affected many candidates in Airbus, Safran, and VINCI.

### Attribution mistakes

- Safran net income was returned as total profit for the period, EUR 7,286m,
  in all three runs. The required owners-attributable value is EUR 7,177m.
- VINCI net income was returned as total net income, EUR 5,275m, in all three
  runs. The persisted owners-attributable value is EUR 4,903m.
- Several total-assets candidates were assigned the wrong attribution enum.

Python prevented all of these candidates from being verified, but the semantic
extractor did not reliably implement the requested accounting concept.

### VINCI Revenue versus Total revenue

Runs 1 and 3 selected VINCI Revenue of EUR 74,599m. Run 2 returned both Revenue
of EUR 74,599m and Total revenue of EUR 75,372m as ambiguous competing
candidates. The conservative ambiguity decision is appropriate, but the
three-run behavior is not stable.

### Evidence-span fidelity

Safran runs 2 and 3 produced accounting-basis or consolidation-scope spans
whose wrapping differed from the cited chunk. Exact containment correctly
failed. The architecture needs a deterministic line/span selection mechanism
or source-provided span identifiers rather than relying on GPT to reproduce
long wrapped text exactly.

### Label-rule difference observed without status change

For Safran total equity, v4 sometimes interpreted a multi-line evidence span as
owners-attributable equity because the span also contained that neighboring
row. V5 did not make that label-based mistake. The candidate still remained
under review for other objective failures, so this did not create a final-status
disagreement.

## Repeatability

- No target achieved identical validator signatures for every requested concept
  across all three attempts.
- Airbus values were financially stable, but normalized formatting, attribution,
  and one parsing failure changed validation outcomes.
- Safran values were stable except that net income was consistently the wrong
  accounting measure; evidence fidelity and normalization varied.
- VINCI balance-sheet and operating-profit values were stable. Revenue semantics
  varied in one run, and net income was consistently the wrong attribution.

Consistency of the wrong value is not evidence of correctness. Safran and VINCI
net-income results demonstrate why deterministic attribution validation remains
essential.

## API usage and cost

| Usage | Count |
|---|---:|
| Embedding requests | 28 |
| Embedding input tokens | 495 |
| Recorded generation input tokens | 151,122 |
| Recorded cached input tokens | 98,360 |
| Recorded cache-write tokens | 52,729 |
| Recorded output tokens | 49,133 |
| Recorded total generation tokens | 200,255 |

Estimated standard-tier cost recorded by the runner:

- Generation: USD 0.741156
- Embeddings: USD 0.000010
- Total recorded estimate: USD 0.741166

This estimate is a lower bound because the failed structured-output call did not
return usage to the benchmark. Actual billing also depends on account service
tier and provider cache accounting.

## Production protection

- All four production `facts.jsonl` SHA-256 hashes were unchanged.
- Qdrant contained 1,326 points before and after.
- No points were inserted, updated, deleted, or reconfigured.
- v5 was not enabled in production.

## Decision

**v5 is not reliable enough to replace v4.**

The deterministic v5 checks are appropriately conservative and prevented every
observed wrong-attribution value from becoming verified. However, the semantic
extraction contract is not yet repeatable enough: it produced one schema error,
frequent normalized-number violations, inconsistent evidence spans, unstable
VINCI revenue interpretation, and consistently selected total rather than
owners-attributable net income for Safran and VINCI.

Before another paid benchmark, the smallest necessary improvements are:

1. Define every requested concept explicitly in the semantic prompt, especially
   net income attributable to owners and the attribution expected for totals.
2. Make `normalized_value` structurally numeric or normalize it deterministically
   in Python from `value_text` instead of asking GPT to format it.
3. Replace long GPT-copied basis/scope evidence with exact source span identifiers
   or deterministic source-line resolution.
4. Treat Revenue and Total revenue as distinct requested concepts or define a
   clear selection policy.
5. Catch and record structured-output validation details safely at the experiment
   boundary, then add regression cases for the failing shape.
6. Repeat the same benchmark and require zero wrong-concept candidates, zero
   parse failures, and stable decisions across all three runs before considering
   production activation.
