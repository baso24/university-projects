"""Step 1: Prepare the Derm7pt dataset manifest with official splits and clinical prompts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config
import sanity_checks


def load_split_indexes() -> dict[str, set[int]]:
    """Load official 0-based split indexes from data/meta/{train,valid,test}_indexes.csv."""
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
    """Scan data/images/ once to build exact and case-insensitive POSIX path lookups.

    Using an explicit on-disk walk detects real case mismatches even on
    case-insensitive filesystems (Windows/macOS), ensuring portability to Linux.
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


def resolve_derm_paths(
    derm_series: pd.Series,
    exact_paths: set[str],
    lower_to_exact: dict[str, str],
) -> tuple[list[str], list[tuple[int, str, str]], list[tuple[int, str]]]:
    """Resolve derm column paths with exact match first and case-insensitive fallback."""
    resolved_paths: list[str] = []
    fallback_cases: list[tuple[int, str, str]] = []
    missing_cases: list[tuple[int, str]] = []

    for row_idx, raw_val in enumerate(derm_series):
        if pd.isna(raw_val):
            resolved_paths.append("")
            missing_cases.append((row_idx, str(raw_val)))
            continue

        normalized = str(raw_val).strip().replace("\\", "/")
        if normalized in exact_paths:
            resolved_paths.append(normalized)
        elif normalized.lower() in lower_to_exact:
            matched = lower_to_exact[normalized.lower()]
            resolved_paths.append(matched)
            fallback_cases.append((row_idx, normalized, matched))
        else:
            resolved_paths.append(normalized)
            missing_cases.append((row_idx, normalized))

    return resolved_paths, fallback_cases, missing_cases


def build_manifest() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, set[int]], list, list]:
    """Read raw metadata and official splits, resolve paths, and build clinical prompts."""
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
    resolved_paths, fallback_cases, missing_cases = resolve_derm_paths(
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

    manifest_df = pd.DataFrame(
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

    return manifest_df, raw_meta_df, split_index_map, fallback_cases, missing_cases


def print_summary(
    manifest_df: pd.DataFrame,
    fallback_cases: list[tuple[int, str, str]],
    missing_cases: list[tuple[int, str]],
) -> None:
    """Print dataset counts, target distributions per split, path resolution, and samples."""
    print("=== Image Path Resolution Summary ===")
    exact_count = len(manifest_df) - len(fallback_cases) - len(missing_cases)
    print(f"  Exact matches:             {exact_count}")
    print(f"  Case-insensitive fallback: {len(fallback_cases)}")
    print(f"  Missing paths:             {len(missing_cases)}")
    if fallback_cases:
        print("  Fallback examples (row_index, meta_derm -> resolved_on_disk):")
        for row_idx, raw_p, resolved_p in fallback_cases[:15]:
            print(f"    - row {row_idx}: {raw_p} -> {resolved_p}")
        if len(fallback_cases) > 15:
            print(f"    ... and {len(fallback_cases) - 15} more.")
    if missing_cases:
        print("  Missing examples:")
        for row_idx, raw_p in missing_cases[:10]:
            print(f"    - row {row_idx}: {raw_p}")

    print("\n=== Target Distribution (seven_point_score) by Split ===")
    for split_name in config.SPLIT_NAMES:
        sub = manifest_df.loc[manifest_df["split"] == split_name, config.TARGET_COL]
        counts = sub.astype(int).value_counts().sort_index().to_dict()
        high_risk = int((sub >= config.CLINICAL_SCORE_THRESHOLD).sum())
        low_risk = int((sub < config.CLINICAL_SCORE_THRESHOLD).sum())
        print(
            f"  [{split_name:<5}] n={len(sub):3d} | "
            f"mean={sub.mean():.3f}, std={sub.std():.3f}, "
            f"min={int(sub.min())}, median={sub.median():.1f}, max={int(sub.max())} | "
            f"score<3: {low_risk}, score>=3: {high_risk}"
        )
        print(f"          counts: {counts}")

    print("\n=== Sample Manifest Rows (3 examples) ===")
    sample_rows = manifest_df.head(3)
    for row in sample_rows.itertuples(index=False):
        print(
            f"  row_index={row.row_index} | case_num={row.case_num} | split={row.split} | "
            f"score={row.seven_point_score:.1f} | image_rel_path={row.image_rel_path}\n"
            f"    prompt: {row.prompt}"
        )


def main() -> None:
    config.ensure_output_dirs()

    manifest_df, raw_meta_df, split_index_map, fallback_cases, missing_cases = build_manifest()

    if config.RUN_SANITY_CHECKS:
        sanity_checks.check_manifest(
            manifest_df,
            images_dir=config.IMAGES_DIR,
            split_index_map=split_index_map,
            raw_meta_df=raw_meta_df,
        )

    manifest_df.to_csv(config.MANIFEST_CSV, index=False)
    print(f"Saved clean manifest to: {config.MANIFEST_CSV}")

    print_summary(manifest_df, fallback_cases=fallback_cases, missing_cases=missing_cases)


if __name__ == "__main__":
    main()
