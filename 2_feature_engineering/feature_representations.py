"""Reusable molecular feature representations.

This module generates molecule-local representations from SMILES. It performs
RDKit parsing and sanitization for every representation, converts each valid
structure to canonical isomeric SMILES, and reports invalid inputs instead of
silently treating them as valid zero-valued fingerprints. The ``graph_emb``
representation is the exception: it looks up embeddings precomputed by an
external graph model rather than computing them here.

The module intentionally does not perform imputation, scaling, feature
selection, dimensionality reduction, class balancing, or train/test fitting.
Those operations belong in the downstream feature-engineering pipeline and
must be fitted on training data only.
"""

from __future__ import annotations

import csv
import gzip
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator


RDLogger.DisableLog("rdApp.*")


DEFAULT_ECFP_RADIUS = 2
DEFAULT_ECFP_BITS = 2048
DEFAULT_ECFP_USE_CHIRALITY = True
DEFAULT_ECFP_USE_BOND_TYPES = True
MACCS_BITS = 167
DEFAULT_CHEMBERTA_CHECKPOINT = "DeepChem/ChemBERTa-77M-MTR"
# Hugging Face commit of the checkpoint used for the cached embeddings. Pinned so
# that later uploads to the model repository cannot change the generated features.
DEFAULT_CHEMBERTA_REVISION = "66b895cab8adebea0cb59a8effa66b2020f204ca"
DEFAULT_CHEMBERTA_MAX_LENGTH = 256


@dataclass(frozen=True)
class MoleculeRecord:
    """Validated molecule information for one input SMILES."""

    input_smiles: str | None
    canonical_smiles: str | None
    molecule: Chem.Mol | None
    status: str


def validate_smiles(smiles: object, *, require_canonical: bool = False) -> MoleculeRecord:
    """Parse, sanitize, canonicalize, and round-trip one SMILES.

    Parameters
    ----------
    smiles:
        Input SMILES value.
    require_canonical:
        If true, noncanonical but valid SMILES are reported as
        ``"not_canonical"`` rather than being accepted after conversion.

    Returns
    -------
    MoleculeRecord
        The canonical isomeric SMILES and sanitized RDKit molecule when valid.

    Notes
    -----
    ``Chem.MolFromSmiles`` sanitizes by default. The explicit round-trip check
    makes the canonicalization invariant visible and protects downstream
    representations from malformed structures.
    """

    if smiles is None or pd.isna(smiles):
        return MoleculeRecord(None, None, None, "missing")

    input_smiles = str(smiles).strip()
    if not input_smiles:
        return MoleculeRecord(input_smiles, None, None, "empty")

    try:
        molecule = Chem.MolFromSmiles(input_smiles, sanitize=True)
        if molecule is None:
            return MoleculeRecord(input_smiles, None, None, "invalid")

        canonical_smiles = Chem.MolToSmiles(
            molecule, canonical=True, isomericSmiles=True
        )
        roundtrip_molecule = Chem.MolFromSmiles(canonical_smiles, sanitize=True)
        if roundtrip_molecule is None:
            return MoleculeRecord(
                input_smiles, None, None, "canonical_roundtrip_failed"
            )

        roundtrip_canonical = Chem.MolToSmiles(
            roundtrip_molecule, canonical=True, isomericSmiles=True
        )
        if roundtrip_canonical != canonical_smiles:
            return MoleculeRecord(
                input_smiles, None, None, "canonical_roundtrip_not_stable"
            )

        if require_canonical and input_smiles != canonical_smiles:
            return MoleculeRecord(
                input_smiles, canonical_smiles, roundtrip_molecule, "not_canonical"
            )

        status = "valid" if input_smiles == canonical_smiles else "canonicalized"
        return MoleculeRecord(
            input_smiles, canonical_smiles, roundtrip_molecule, status
        )
    except Exception:
        return MoleculeRecord(input_smiles, None, None, "parse_error")


def prepare_molecules(
    smiles: Iterable[object], *, require_canonical: bool = False
) -> tuple[list[MoleculeRecord], pd.DataFrame]:
    """Validate a sequence of SMILES and return records plus a failure report."""

    records = [
        validate_smiles(value, require_canonical=require_canonical) for value in smiles
    ]
    report = pd.DataFrame(
        {
            "Input_SMILES": [record.input_smiles for record in records],
            "Canonical_SMILES": [record.canonical_smiles for record in records],
            "Status": [record.status for record in records],
        }
    )
    return records, report


def _raise_for_invalid(records: Sequence[MoleculeRecord]) -> None:
    invalid = [
        (index, record.input_smiles, record.status)
        for index, record in enumerate(records)
        if record.molecule is None
    ]
    if invalid:
        preview = ", ".join(
            f"row {index}: {status} ({smiles!r})"
            for index, smiles, status in invalid[:5]
        )
        suffix = "" if len(invalid) <= 5 else f"; {len(invalid) - 5} more"
        raise ValueError(f"Invalid SMILES encountered: {preview}{suffix}")


def _feature_frame(
    records: Sequence[MoleculeRecord], values: np.ndarray, columns: Sequence[str]
) -> pd.DataFrame:
    frame = pd.DataFrame(values, columns=list(columns))
    frame.insert(
        0,
        "SMILES",
        [record.canonical_smiles for record in records],
    )
    return frame


def generate_maccs(
    smiles: Iterable[object], *, strict: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate RDKit's complete 167-bit MACCS representation.

    Returns
    -------
    features, report:
        ``features`` contains ``SMILES`` plus ``maccs_000`` through
        ``maccs_166``. Invalid rows contain ``NaN`` feature values unless
        ``strict=True``. ``report`` records canonicalization and validation
        status for every input row.
    """

    records, report = prepare_molecules(smiles)
    if strict:
        _raise_for_invalid(records)

    values = np.full((len(records), MACCS_BITS), np.nan, dtype=np.float32)
    for row, record in enumerate(records):
        if record.molecule is None:
            continue
        fingerprint = MACCSkeys.GenMACCSKeys(record.molecule)
        bits = np.zeros(MACCS_BITS, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fingerprint, bits)
        values[row] = bits

    columns = [f"maccs_{index:03d}" for index in range(MACCS_BITS)]
    return _feature_frame(records, values, columns), report


def _ecfp_generator(
    *,
    radius: int,
    n_bits: int,
    use_chirality: bool,
    use_bond_types: bool,
):
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=n_bits,
        includeChirality=use_chirality,
        useBondTypes=use_bond_types,
        includeRedundantEnvironments=False,
    )


def generate_ecfp(
    smiles: Iterable[object],
    *,
    radius: int = DEFAULT_ECFP_RADIUS,
    n_bits: int = DEFAULT_ECFP_BITS,
    fingerprint_type: str = "count",
    use_chirality: bool = DEFAULT_ECFP_USE_CHIRALITY,
    use_bond_types: bool = DEFAULT_ECFP_USE_BOND_TYPES,
    strict: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate an ECFP/Morgan fingerprint.

    The default is ECFP4 with radius 2, 2,048 dimensions, and integer counts.
    Set ``fingerprint_type="bit"`` for the conventional binary presence
    fingerprint. Count and binary fingerprints are intentionally distinct
    representations and must not be mixed under one feature name.
    """

    if radius < 0:
        raise ValueError("radius must be nonnegative")
    if n_bits <= 0:
        raise ValueError("n_bits must be positive")
    if fingerprint_type not in {"count", "bit"}:
        raise ValueError("fingerprint_type must be either 'count' or 'bit'")

    records, report = prepare_molecules(smiles)
    if strict:
        _raise_for_invalid(records)

    generator = _ecfp_generator(
        radius=radius,
        n_bits=n_bits,
        use_chirality=use_chirality,
        use_bond_types=use_bond_types,
    )
    values = np.full((len(records), n_bits), np.nan, dtype=np.float32)

    for row, record in enumerate(records):
        if record.molecule is None:
            continue
        if fingerprint_type == "count":
            sparse_counts = generator.GetCountFingerprint(record.molecule)
            values[row] = 0.0
            for bit, count in sparse_counts.GetNonzeroElements().items():
                values[row, bit] = count
        else:
            bit_vector = generator.GetFingerprint(record.molecule)
            bits = np.zeros(n_bits, dtype=np.float32)
            DataStructs.ConvertToNumpyArray(bit_vector, bits)
            values[row] = bits

    prefix = f"ecfp4_{fingerprint_type}"
    columns = [f"{prefix}_{index:04d}" for index in range(n_bits)]
    return _feature_frame(records, values, columns), report


def generate_rdkit_2d(
    smiles: Iterable[object], *, strict: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate every numeric descriptor in the installed RDKit 2D registry.

    Descriptor names are taken from ``rdkit.Chem.Descriptors.descList`` and
    are prefixed with ``rdkit2d_``. The exact descriptor list is therefore
    version-dependent and should be recorded alongside saved features.
    """

    records, report = prepare_molecules(smiles)
    if strict:
        _raise_for_invalid(records)

    descriptor_definitions = list(Descriptors.descList)
    values = np.full(
        (len(records), len(descriptor_definitions)), np.nan, dtype=np.float64
    )
    for row, record in enumerate(records):
        if record.molecule is None:
            continue
        for column, (_, calculator) in enumerate(descriptor_definitions):
            try:
                value = calculator(record.molecule)
                numeric_value = float(value)
                if np.isfinite(numeric_value):
                    values[row, column] = numeric_value
            except Exception:
                # Keep descriptor-specific failures as NaN for downstream audit.
                continue

    columns = [f"rdkit2d_{name}" for name, _ in descriptor_definitions]
    return _feature_frame(records, values, columns), report


def generate_chemberta2(
    smiles: Iterable[object],
    *,
    checkpoint: str = DEFAULT_CHEMBERTA_CHECKPOINT,
    revision: str | None = DEFAULT_CHEMBERTA_REVISION,
    batch_size: int = 32,
    max_length: int = DEFAULT_CHEMBERTA_MAX_LENGTH,
    device: str | None = None,
    tokenizer=None,
    model=None,
    strict: bool = False,
    progress: bool = True,
    progress_every: int = 25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate frozen ChemBERTa-2 mean-pooled molecular embeddings.

    The default checkpoint is the MTR variant, which was pretrained with a
    multitask molecular-property regression objective. Canonical isomeric
    SMILES are tokenized with the checkpoint tokenizer. The final hidden-layer
    token embeddings are mean-pooled over attention-mask-valid tokens,
    including valid special tokens and excluding padding.

    Parameters
    ----------
    smiles:
        Input SMILES values.
    checkpoint:
        Hugging Face checkpoint identifier. The default public identifier is
        ``DeepChem/ChemBERTa-77M-MTR``.
    revision:
        Hugging Face commit hash, branch, or tag of ``checkpoint`` to load.
        Defaults to the pinned commit of the default checkpoint; pass ``None``
        to load the repository's current ``main`` branch.
    batch_size:
        Number of valid molecules processed per inference batch.
    max_length:
        Maximum tokenized sequence length. Longer SMILES are truncated and the
        report contains ``Truncated=True`` for those rows.
    device:
        Torch device, such as ``"cpu"``, ``"cuda"``, or ``"mps"``. If
        omitted, CUDA is preferred, then Apple MPS, then CPU.
    tokenizer, model:
        Optional already-loaded tokenizer/model objects. Supplying these is
        useful when generating several representation blocks in one session.
    strict:
        Raise on invalid SMILES instead of returning NaN embedding rows.
    progress:
        Print periodic batch progress during embedding generation.
    progress_every:
        Print progress every this many batches when ``progress=True``.

    Returns
    -------
    features, report:
        ``features`` contains canonical ``SMILES`` plus one column per model
        embedding dimension. ``report`` records SMILES validation status and
        token truncation status for every input row.

    Notes
    -----
    ``torch`` and ``transformers`` are imported lazily so the RDKit, MACCS,
    and ECFP functions remain usable without the ChemBERTa dependencies.
    This function performs no scaling, feature selection, or fine-tuning.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    if progress_every <= 0:
        raise ValueError("progress_every must be positive")

    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "ChemBERTa-2 requires the optional 'torch' and 'transformers' "
            "packages. Install them before calling generate_chemberta2()."
        ) from exc

    records, report = prepare_molecules(smiles)
    if strict:
        _raise_for_invalid(records)

    valid_indices = [
        index for index, record in enumerate(records) if record.molecule is not None
    ]
    if not valid_indices:
        report = report.copy()
        report["Truncated"] = False
        return (
            _feature_frame(
                records,
                np.empty((len(records), 0), dtype=np.float32),
                [],
            ),
            report,
        )

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
    if model is None:
        # The checkpoint is a regression model, but this pipeline uses only
        # its frozen encoder hidden states. Disable the unused Roberta pooler
        # because the checkpoint does not provide pooler weights.
        model = AutoModel.from_pretrained(
            checkpoint, revision=revision, add_pooling_layer=False
        )

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    torch_device = torch.device(device)
    model = model.to(torch_device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    embedding_values = None
    truncated = np.zeros(len(records), dtype=bool)
    valid_smiles = [records[index].canonical_smiles for index in valid_indices]

    total_batches = (len(valid_smiles) + batch_size - 1) // batch_size
    if progress:
        print(
            f"ChemBERTa2: {len(valid_smiles):,} valid molecules, "
            f"batch_size={batch_size}, device={torch_device}, "
            f"{total_batches:,} batches",
            flush=True,
        )

    with torch.inference_mode():
        for batch_number, start in enumerate(
            range(0, len(valid_smiles), batch_size), start=1
        ):
            stop = start + batch_size
            batch_smiles = valid_smiles[start:stop]
            encoded = tokenizer(
                batch_smiles,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_attention_mask=True,
                return_tensors="pt",
            )
            encoded = {key: value.to(torch_device) for key, value in encoded.items()}
            outputs = model(**encoded)
            hidden = outputs.last_hidden_state
            attention_mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * attention_mask).sum(dim=1) / attention_mask.sum(
                dim=1
            ).clamp_min(1.0)
            pooled = pooled.detach().cpu().numpy().astype(np.float32)

            if embedding_values is None:
                embedding_values = np.full(
                    (len(records), pooled.shape[1]), np.nan, dtype=np.float32
                )
            embedding_values[valid_indices[start:stop]] = pooled

            sequence_lengths = encoded["attention_mask"].sum(dim=1).cpu().numpy()
            for offset, sequence_length in enumerate(sequence_lengths):
                original_tokens = tokenizer(
                    batch_smiles[offset],
                    add_special_tokens=True,
                    truncation=False,
                )["input_ids"]
                truncated[valid_indices[start + offset]] = (
                    len(original_tokens) > int(sequence_length)
                )

            if progress and (
                batch_number == 1
                or batch_number % progress_every == 0
                or batch_number == total_batches
            ):
                print(
                    f"ChemBERTa2 progress: {stop if stop < len(valid_smiles) else len(valid_smiles):,}/"
                    f"{len(valid_smiles):,} molecules "
                    f"({batch_number:,}/{total_batches:,} batches)",
                    flush=True,
                )

    report = report.copy()
    report["Truncated"] = truncated
    columns = [
        f"chemberta2_mtr_{index:04d}" for index in range(embedding_values.shape[1])
    ]
    return _feature_frame(records, embedding_values, columns), report


@lru_cache(maxsize=2)
def _read_graph_embeddings(path: str) -> tuple[dict[str, int], np.ndarray]:
    """Stream a precomputed ``smiles,graph_emb`` CSV into a SMILES index and array.

    Each ``graph_emb`` value is a bracketed, comma-separated list of floats.
    Rows are parsed one at a time so the raw text never has to be held in
    memory at once. The result is cached per path for the life of the process.
    """

    csv.field_size_limit(sys.maxsize)
    opener = gzip.open if path.endswith(".gz") else open
    index: dict[str, int] = {}
    vectors: list[np.ndarray] = []
    with opener(path, "rt", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        if header[:2] != ["smiles", "graph_emb"]:
            raise ValueError(f"Unexpected graph embedding header: {header}")
        for line_number, (smiles, embedding) in enumerate(reader, start=2):
            vector = np.fromstring(embedding.strip().strip("[]"), sep=",", dtype=np.float32)
            if vectors and vector.shape != vectors[0].shape:
                raise ValueError(
                    f"Line {line_number}: embedding length {vector.size} "
                    f"differs from {vectors[0].size}"
                )
            if smiles in index:
                raise ValueError(f"Line {line_number}: duplicate SMILES {smiles!r}")
            index[smiles] = len(vectors)
            vectors.append(vector)
    if not vectors:
        raise ValueError(f"No graph embeddings found in {path}")
    return index, np.vstack(vectors)


def load_graph_embeddings(
    smiles: Iterable[object], *, path: str | Path, strict: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Look up precomputed graph-neural-network embeddings by SMILES.

    Unlike the other representations, these embeddings are not computed here;
    they are read from a ``smiles,graph_emb`` CSV (optionally gzipped)
    produced by an external graph model. Rows are matched on the input SMILES
    string, falling back to the canonical SMILES.

    Returns
    -------
    features, report:
        ``features`` contains canonical ``SMILES`` plus ``graph_emb_000``
        onward. Invalid SMILES and SMILES without an embedding contain ``NaN``
        feature values unless ``strict=True``. ``report`` records
        canonicalization and validation status plus ``Graph_embedding_found``.
    """

    index, embeddings = _read_graph_embeddings(str(Path(path).resolve()))
    records, report = prepare_molecules(smiles)
    if strict:
        _raise_for_invalid(records)

    values = np.full((len(records), embeddings.shape[1]), np.nan, dtype=np.float32)
    found = np.zeros(len(records), dtype=bool)
    for row, record in enumerate(records):
        if record.molecule is None:
            continue
        position = index.get(record.input_smiles)
        if position is None:
            position = index.get(record.canonical_smiles)
        if position is not None:
            values[row] = embeddings[position]
            found[row] = True

    if strict and not found[[record.molecule is not None for record in records]].all():
        missing = [
            record.input_smiles
            for record, has_embedding in zip(records, found)
            if record.molecule is not None and not has_embedding
        ]
        raise ValueError(
            f"{len(missing)} SMILES have no graph embedding, e.g. {missing[:5]}"
        )

    report["Graph_embedding_found"] = found
    columns = [f"graph_emb_{dim:03d}" for dim in range(embeddings.shape[1])]
    return _feature_frame(records, values, columns), report


def generate_features(
    data: pd.DataFrame | Iterable[object],
    *,
    representations: Sequence[str],
    smiles_column: str = "SMILES",
    strict: bool = False,
    chemberta_batch_size: int = 32,
    chemberta_device: str | None = None,
    chemberta_progress: bool = True,
    chemberta_progress_every: int = 25,
    graph_emb_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate and concatenate selected representation blocks.

    Parameters
    ----------
    data:
        A DataFrame containing ``smiles_column`` or an iterable of SMILES.
    representations:
        Any combination of ``"maccs"``, ``"ecfp4_count"``,
        ``"ecfp4_bit"``, ``"rdkit2d"``, ``"chemberta2_mtr"``, and
        ``"graph_emb"``.
    strict:
        Raise on invalid SMILES instead of returning NaN rows and a report.
    chemberta_batch_size, chemberta_device, chemberta_progress,
    chemberta_progress_every:
        Options passed to ``generate_chemberta2`` when that representation is
        requested.
    graph_emb_path:
        Precomputed embedding CSV passed to ``load_graph_embeddings``; required
        when ``"graph_emb"`` is requested.

    Returns
    -------
    features, report:
        A single feature table with canonical ``SMILES`` and prefixed feature
        columns, plus one validation report shared by all blocks.
    """

    if isinstance(data, pd.DataFrame):
        if smiles_column not in data.columns:
            raise KeyError(f"Missing SMILES column: {smiles_column}")
        smiles = data[smiles_column].tolist()
    else:
        smiles = list(data)

    supported = {
        "maccs",
        "ecfp4_count",
        "ecfp4_bit",
        "rdkit2d",
        "chemberta2_mtr",
        "graph_emb",
    }
    unknown = sorted(set(representations).difference(supported))
    if unknown:
        raise ValueError(f"Unsupported representations: {unknown}")
    if not representations:
        raise ValueError("representations must contain at least one option")
    if "graph_emb" in representations and graph_emb_path is None:
        raise ValueError("graph_emb_path is required for the graph_emb representation")

    blocks = []
    shared_report = None
    for representation in representations:
        if representation == "maccs":
            block, report = generate_maccs(smiles, strict=strict)
        elif representation == "ecfp4_count":
            block, report = generate_ecfp(
                smiles, fingerprint_type="count", strict=strict
            )
        elif representation == "ecfp4_bit":
            block, report = generate_ecfp(
                smiles, fingerprint_type="bit", strict=strict
            )
        elif representation == "rdkit2d":
            block, report = generate_rdkit_2d(smiles, strict=strict)
        elif representation == "graph_emb":
            block, report = load_graph_embeddings(
                smiles, path=graph_emb_path, strict=strict
            )
        else:
            block, report = generate_chemberta2(
                smiles,
                batch_size=chemberta_batch_size,
                device=chemberta_device,
                progress=chemberta_progress,
                progress_every=chemberta_progress_every,
                strict=strict,
            )

        if shared_report is None:
            shared_report = report
        elif not shared_report[['Canonical_SMILES', 'Status']].equals(
            report[['Canonical_SMILES', 'Status']]
        ):
            raise RuntimeError("Representation validation reports do not agree")
        blocks.append(block.drop(columns="SMILES"))

    features = pd.concat(blocks, axis=1)
    features.insert(0, "SMILES", shared_report["Canonical_SMILES"])
    return features, shared_report


__all__ = [
    "DEFAULT_ECFP_BITS",
    "DEFAULT_ECFP_RADIUS",
    "DEFAULT_CHEMBERTA_CHECKPOINT",
    "DEFAULT_CHEMBERTA_MAX_LENGTH",
    "DEFAULT_CHEMBERTA_REVISION",
    "MACCS_BITS",
    "generate_chemberta2",
    "generate_ecfp",
    "generate_features",
    "generate_maccs",
    "generate_rdkit_2d",
    "load_graph_embeddings",
    "prepare_molecules",
    "validate_smiles",
]
