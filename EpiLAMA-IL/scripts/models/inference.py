"""Run EpiLAMA-IL inference with the bundled ESM-C/LightAutoML models.

Input coordinates are one-based and inclusive, matching the training pipeline.
The module can also consume a precomputed ``.npy`` embedding matrix; this is
useful when embeddings are produced on a GPU host separately from inference.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
import yaml


AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
DEFAULT_CONFIG = Path(__file__).with_name("inference_config.yml")
EMBEDDING_SIZE = 1152
MAX_PROTEIN_LENGTH = 2048
REQUIRED_COLUMNS = (
    "Protein ID",
    "Protein Seq",
    "Starting Position",
    "Ending Position",
)


@dataclass(frozen=True)
class PreparedEpitope:
    row_index: int
    protein_id: str
    protein_sequence: str
    epitope_sequence: str
    start: int
    end: int


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}

    missing = {"models_dir", "models", "esmc_model_name"} - config.keys()
    if missing:
        raise ValueError(f"Missing config keys: {', '.join(sorted(missing))}")
    return config


def _normalise_sequence(value: Any, column: str, row_number: int) -> str:
    sequence = str(value).strip().upper().replace(" ", "")
    invalid = sorted(set(sequence) - AMINO_ACIDS)
    if not sequence or invalid:
        detail = f"invalid amino acids: {''.join(invalid)}" if invalid else "empty sequence"
        raise ValueError(f"Row {row_number}: {column} has {detail}")
    return sequence


def validate_input(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Input is missing columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Input contains no rows")

    result = frame.copy()
    for row_number, index in enumerate(result.index, start=1):
        protein = _normalise_sequence(result.at[index, "Protein Seq"], "Protein Seq", row_number)
        try:
            start = int(result.at[index, "Starting Position"])
            end = int(result.at[index, "Ending Position"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Row {row_number}: coordinates must be integers") from error

        if start < 1 or end < start or end > len(protein):
            raise ValueError(
                f"Row {row_number}: expected 1 <= start <= end <= {len(protein)}, "
                f"got {start}..{end}"
            )

        epitope = protein[start - 1 : end]
        if "Epitope Seq" in result.columns and pd.notna(result.at[index, "Epitope Seq"]):
            supplied = _normalise_sequence(result.at[index, "Epitope Seq"], "Epitope Seq", row_number)
            if supplied != epitope:
                raise ValueError(
                    f"Row {row_number}: Epitope Seq does not match Protein Seq at {start}..{end}"
                )
        result.at[index, "Protein Seq"] = protein
        result.at[index, "Epitope Seq"] = epitope

    if "Epitope ID" not in result.columns:
        result.insert(0, "Epitope ID", np.arange(1, len(result) + 1))
    return result.reset_index(drop=True)


def prepare_epitopes(frame: pd.DataFrame, length_limit: int = MAX_PROTEIN_LENGTH) -> list[PreparedEpitope]:
    prepared: list[PreparedEpitope] = []
    for row_index, row in frame.iterrows():
        protein = row["Protein Seq"]
        start = int(row["Starting Position"]) - 1
        end = int(row["Ending Position"])

        if len(protein) > length_limit:
            epitope_length = end - start
            if epitope_length > length_limit:
                raise ValueError(f"Row {row_index + 1}: epitope is longer than {length_limit} residues")
            left = max(0, min(start - (length_limit - epitope_length) // 2, len(protein) - length_limit))
            protein = protein[left : left + length_limit]
            start -= left
            end = start + epitope_length

        prepared.append(
            PreparedEpitope(
                row_index=row_index,
                protein_id=str(row["Protein ID"]),
                protein_sequence=protein,
                epitope_sequence=str(row["Epitope Seq"]),
                start=start,
                end=end,
            )
        )
    return prepared


def _batches(epitopes: Iterable[PreparedEpitope], token_limit: int) -> Iterable[list[PreparedEpitope]]:
    batch: list[PreparedEpitope] = []
    tokens = 0
    for epitope in epitopes:
        required = len(epitope.protein_sequence) + 2
        if batch and tokens + required > token_limit:
            yield batch
            batch, tokens = [], 0
        batch.append(epitope)
        tokens += required
    if batch:
        yield batch


def extract_esmc_embeddings(
    epitopes: list[PreparedEpitope],
    model_name: str,
    device: Any,
    token_limit: int,
) -> np.ndarray:
    # Importing ESM lazily keeps --help and precomputed-embedding inference lightweight.
    import torch
    from esm.models.esmc import ESMC

    model = ESMC.from_pretrained(model_name).to(device)
    model.eval()
    rows: list[np.ndarray] = []

    with torch.no_grad():
        for batch in _batches(epitopes, token_limit):
            sequences = [item.protein_sequence for item in batch]
            tokens = model._tokenize(sequences).to(device)
            embeddings = model(tokens).embeddings.detach().cpu()
            for index, item in enumerate(batch):
                residue_embeddings = embeddings[index, 1 : len(item.protein_sequence) + 1]
                epitope_embedding = residue_embeddings[item.start : item.end].mean(dim=0)
                rows.append(epitope_embedding.numpy())

    matrix = np.stack(rows)
    if matrix.shape != (len(epitopes), EMBEDDING_SIZE):
        raise ValueError(
            f"Expected embeddings of shape ({len(epitopes)}, {EMBEDDING_SIZE}), got {matrix.shape}"
        )
    return matrix


def load_embeddings(path: Path, expected_rows: int) -> np.ndarray:
    matrix = np.load(path, allow_pickle=False)
    if matrix.shape != (expected_rows, EMBEDDING_SIZE):
        raise ValueError(
            f"Expected embeddings of shape ({expected_rows}, {EMBEDDING_SIZE}), got {matrix.shape}"
        )
    return matrix.astype(np.float32, copy=False)


def feature_frame(embeddings: np.ndarray) -> pd.DataFrame:
    columns = [f"Component_{index}" for index in range(EMBEDDING_SIZE)]
    return pd.DataFrame(embeddings, columns=columns)


def _resolve_path(value: str, config_path: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (config_path.parent / path).resolve()


def load_models(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    models_dir = _resolve_path(str(config["models_dir"]), config_path)
    loaded: dict[str, Any] = {}
    for cytokine, filename in config["models"].items():
        model_path = models_dir / str(filename)
        if not model_path.is_file():
            raise FileNotFoundError(f"Model for {cytokine} not found: {model_path}")
        loaded[str(cytokine)] = joblib.load(model_path)
    if not loaded:
        raise ValueError("No models configured")
    return loaded


def predict(models: dict[str, Any], features: pd.DataFrame, threshold: float) -> pd.DataFrame:
    result: dict[str, np.ndarray] = {}
    for cytokine, model in models.items():
        scores = np.asarray(model.predict(features).data).reshape(-1)
        if len(scores) != len(features):
            raise ValueError(f"Model {cytokine} returned {len(scores)} predictions for {len(features)} rows")
        result[f"Score_{cytokine}"] = scores
        result[f"Prediction_{cytokine}"] = (scores >= threshold).astype(np.int8)
    return pd.DataFrame(result)


def run(args: argparse.Namespace) -> pd.DataFrame:
    config_path = Path(args.config).expanduser().resolve()
    config = load_config(config_path)
    input_frame = validate_input(pd.read_csv(args.input, sep=None, engine="python"))

    if args.embeddings:
        embeddings = load_embeddings(Path(args.embeddings), len(input_frame))
    else:
        import torch

        device = torch.device(
            "cpu" if args.cpu or not torch.cuda.is_available() else f"cuda:{args.cuda}"
        )
        embeddings = extract_esmc_embeddings(
            prepare_epitopes(input_frame),
            model_name=str(config["esmc_model_name"]),
            device=device,
            token_limit=args.token_limit,
        )

    models = load_models(config, config_path)
    predictions = predict(models, feature_frame(embeddings), float(config.get("threshold", 0.5)))
    output = pd.concat([input_frame, predictions], axis=1)
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict IL2, IL4, IL10 and IFNG responses")
    parser.add_argument("-i", "--input", required=True, help="Input CSV")
    parser.add_argument("-o", "--output", required=True, help="Output CSV")
    parser.add_argument("-c", "--config", default=str(DEFAULT_CONFIG), help="YAML configuration")
    parser.add_argument("--embeddings", help="Optional precomputed N x 1152 .npy matrix")
    parser.add_argument("--cpu", action="store_true", help="Force CPU embedding extraction")
    parser.add_argument("--cuda", type=int, default=0, help="CUDA device index")
    parser.add_argument(
        "--token-limit",
        type=int,
        default=4096,
        help="Maximum approximate number of ESM-C tokens per batch",
    )
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
