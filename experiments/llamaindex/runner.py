"""CLI and orchestration for the offline LlamaIndex experiment."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Sequence

from .corpus import chunks_to_text_nodes, discover_chunk_files, load_chunks
from .dataset import validate_fact_derived_cases
from .evaluation import evaluate_cases, load_evaluation_cases
from .fake_embeddings import DeterministicHashEmbedding
from .retriever import OfflineLlamaIndexRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
DEFAULT_DATASET = Path(__file__).with_name("evaluation_cases.jsonl")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "experiments" / "llamaindex"
RESULT_SCHEMA_VERSION = "llamaindex-offline-retrieval-v1"


def run_experiment(
    *,
    chunk_paths: Sequence[Path],
    dataset_path: Path,
    output_dir: Path,
    top_k: int = 5,
    dimensions: int = 512,
    project_root: Path = PROJECT_ROOT,
    now: datetime | None = None,
) -> tuple[Path, dict[str, object]]:
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    chunks = load_chunks(chunk_paths)
    cases = load_evaluation_cases(dataset_path)
    validate_fact_derived_cases(cases, chunks=chunks, project_root=project_root)

    nodes = chunks_to_text_nodes(chunks)
    embed_model = DeterministicHashEmbedding(dimensions=dimensions)
    retriever = OfflineLlamaIndexRetriever(nodes, embed_model=embed_model)
    evaluation = evaluate_cases(retriever, cases, top_k=top_k)

    timestamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    created_at = timestamp.isoformat().replace("+00:00", "Z")
    result: dict[str, object] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "created_at": created_at,
        "configuration": {
            "llama_index_core_version": version("llama-index-core"),
            "embedding_model": embed_model.model_name,
            "embedding_dimensions": dimensions,
            "vector_store": "LlamaIndex SimpleVectorStore (in memory)",
            "top_k": top_k,
            "chunk_files": [
                str(path.resolve().relative_to(project_root.resolve())).replace("\\", "/")
                for path in chunk_paths
            ],
        },
        "corpus": {"chunk_count": len(chunks), "node_count": len(nodes)},
        "dataset": {
            "path": str(dataset_path.resolve().relative_to(project_root.resolve())).replace(
                "\\", "/"
            ),
            "case_count": len(cases),
            "manual_review_required_count": sum(
                case.manual_review_required for case in cases
            ),
            "ground_truth_origin": "persisted VERIFIED financial facts",
        },
        "evaluation": evaluation,
        "interpretation": {
            "semantic_quality_claim": False,
            "note": (
                "Scores describe a deterministic lexical fake-embedding baseline. "
                "They do not estimate OpenAI embedding or production RAG quality."
            ),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"results-v1-{timestamp.strftime('%Y%m%dT%H%M%SZ')}.json"
    output_path = output_dir / filename
    temporary_path = output_dir / f".{filename}.{os.getpid()}.tmp"
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return output_path, result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run FinAgent's isolated offline LlamaIndex retrieval experiment."
    )
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--dimensions", type=int, default=512)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    chunk_paths = discover_chunk_files(args.processed_root)
    if not chunk_paths:
        raise SystemExit(f"No chunks.jsonl files found below {args.processed_root}")
    output_path, result = run_experiment(
        chunk_paths=chunk_paths,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        top_k=args.top_k,
        dimensions=args.dimensions,
    )
    aggregate = result["evaluation"]["aggregate"]  # type: ignore[index]
    print(f"Indexed {result['corpus']['chunk_count']} existing chunks in memory.")  # type: ignore[index]
    print(
        "Offline metrics: "
        f"Hit@{args.top_k}={aggregate['hit_at_k']:.3f}, "
        f"Recall@{args.top_k}={aggregate['recall_at_k']:.3f}, "
        f"MRR={aggregate['reciprocal_rank']:.3f}"
    )
    print(f"Saved versioned result: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

