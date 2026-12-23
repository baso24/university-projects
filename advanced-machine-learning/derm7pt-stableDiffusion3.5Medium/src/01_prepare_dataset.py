# Step 1: Prepara il manifest del dataset Derm7pt con split ufficiali e prompt clinici.

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config


# Carica gli indici ufficiali 0-based da data/meta/{train,valid,test}_indexes.csv.
def load_split_indexes() -> dict[str, set[int]]:
    split_files = {
        "train": config.TRAIN_INDEXES_CSV,
        "val": config.VALID_INDEXES_CSV,
        "test": config.TEST_INDEXES_CSV,
    }
    split_index_map: dict[str, set[int]] = {}
    for split_name, csv_path in split_files.items():
        idx_df = pd.read_csv(csv_path)
        if "indexes" not in idx_df.columns:
            raise ValueError(f"Expected 'indexes' column in {csv_path}, found {list(idx_df.columns)}")
        indexes = idx_df["indexes"].astype(int).tolist()
        if len(indexes) != len(set(indexes)):
            raise ValueError(f"Duplicate indexes detected in {csv_path}")
        split_index_map[split_name] = set(indexes)
    return split_index_map


def build_image_lookup(images_dir: Path) -> tuple[set[str], dict[str, str]]:
    """Scansiona data/images/ costruendo una mappa esatta e una case-insensitive.

    La scansione esplicita su disco rileva eventuali differenze di maiuscole/minuscole
    anche su filesystem case-insensitive (Windows/macOS), garantendo portabilità su Linux.
    """
    exact_paths: set[str] = set()
    lower_to_exact: dict[str, str] = {}

    for path in images_dir.rglob("*"):
        if path.is_file():
            rel_posix = path.relative_to(images_dir).as_posix()
            exact_paths.add(rel_posix)
            lower_key = rel_posix.lower()
            if lower_key in lower_to_exact and lower_to_exact[lower_key] != rel_posix:
                raise RuntimeError(
                    f"Case-insensitive collision in {images_dir}: "
                    f"{lower_to_exact[lower_key]!r} vs {rel_posix!r}"
                )
            lower_to_exact[lower_key] = rel_posix

    return exact_paths, lower_to_exact


# Risolve i percorsi della colonna derm con match esatto e fallback case-insensitive.
def resolve_derm_paths(
    derm_series: pd.Series,
    exact_paths: set[str],
    lower_to_exact: dict[str, str],
) -> list[str]:
    resolved_paths: list[str] = []

    for raw_val in derm_series:
        if pd.isna(raw_val):
            resolved_paths.append("")
            continue

        normalized = str(raw_val).strip().replace("\\", "/")
        if normalized in exact_paths:
            resolved_paths.append(normalized)
        elif normalized.lower() in lower_to_exact:
            resolved_paths.append(lower_to_exact[normalized.lower()])
        else:
            resolved_paths.append(normalized)

    return resolved_paths


# Legge i metadati grezzi e gli split ufficiali, risolve i path e costruisce i prompt clinici.
def build_manifest() -> pd.DataFrame:
    raw_meta_df = pd.read_csv(config.META_CSV)
    split_index_map = load_split_indexes()

    index_to_split: dict[int, str] = {}
    for split_name, indices in split_index_map.items():
        for idx in indices:
            if idx in index_to_split:
                raise ValueError(
                    f"Index {idx} appears in multiple splits: '{index_to_split[idx]}' and '{split_name}'"
                )
            index_to_split[idx] = split_name

    exact_paths, lower_to_exact = build_image_lookup(config.IMAGES_DIR)
    resolved_paths = resolve_derm_paths(
        raw_meta_df[config.IMAGE_COL],
        exact_paths=exact_paths,
        lower_to_exact=lower_to_exact,
    )

    row_indices = list(range(len(raw_meta_df)))
    splits = [index_to_split.get(idx, "") for idx in row_indices]

    elevation = raw_meta_df["elevation"].astype(str).str.strip()
    location = raw_meta_df["location"].astype(str).str.strip()
    sex = raw_meta_df["sex"].astype(str).str.strip()

    prompts = [
        config.PROMPT_TEMPLATE.format(elevation=e, location=loc, sex=s)
        for e, loc, s in zip(elevation, location, sex)
    ]

    return pd.DataFrame(
        {
            "row_index": row_indices,
            "case_num": raw_meta_df["case_num"].astype(int),
            "split": splits,
            config.TARGET_COL: raw_meta_df[config.TARGET_COL].astype(np.float32),
            "elevation": elevation,
            "location": location,
            "sex": sex,
            config.IMAGE_COL: raw_meta_df[config.IMAGE_COL].astype(str).str.strip(),
            "image_rel_path": resolved_paths,
            "prompt": prompts,
        }
    )


if __name__ == "__main__":
    config.ensure_output_dirs()
    manifest_df = build_manifest()
    manifest_df.to_csv(config.MANIFEST_CSV, index=False)
    print(f"Step 1 completato: salvato {config.MANIFEST_CSV} ({len(manifest_df)} righe).")
