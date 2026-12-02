"""Phase 1: Prepare balanced, integrity-verified, leakage-free dataset manifest.

Reads ``data/raw/labels.csv`` using only the required metadata columns, filters
to binary dermatoscopic classes (MEL -> 1, NV -> 0), validates image integrity
on disk, performs reproducible stratified sampling per split, verifies zero
lesion_id/filepath leakage across splits, and writes ``data/manifest.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config import (  # noqa: E402
    LABEL_MAP,
    MANIFEST_COLUMNS,
    MANIFEST_PATH,
    PROJECT_ROOT,
    RAW_CSV_COLUMNS,
    RAW_DATA_DIR,
    RAW_LABELS_CSV,
    SEED,
    SPLIT_SAMPLES_PER_CLASS,
    TARGET_CLASSES,
)


def validate_image(path: Path) -> bool:
    """Return True if ``path`` exists, is a valid image, and converts to RGB."""
    if not path.is_file():
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        # Pillow requires re-opening the file after .verify() before pixel decoding.
        with Image.open(path) as img:
            img.convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError):
        return False
    return True


def load_and_filter_raw_labels() -> pd.DataFrame:
    """Load raw metadata CSV, filter to ``TARGET_CLASSES``, and map labels to int."""
    if not RAW_LABELS_CSV.is_file():
        raise FileNotFoundError(
            f"Raw labels CSV not found at {RAW_LABELS_CSV}. "
            "Please place the dataset under data/raw/ before running this script."
        )

    df = pd.read_csv(RAW_LABELS_CSV, usecols=RAW_CSV_COLUMNS)
    filtered = df[df["label"].isin(TARGET_CLASSES)].copy()
    filtered["label"] = filtered["label"].map(LABEL_MAP).astype(int)
    return filtered


def sample_stratified_valid_records(df: pd.DataFrame) -> pd.DataFrame:
    """Sample balanced, integrity-verified records per ``(split, label)`` stratum."""
    selected_records: list[dict[str, object]] = []
    total_skipped = 0

    for split, target_count in SPLIT_SAMPLES_PER_CLASS.items():
        for class_name in TARGET_CLASSES:
            label_int = LABEL_MAP[class_name]
            group = df[(df["split"] == split) & (df["label"] == label_int)]
            shuffled = group.sample(frac=1.0, random_state=SEED)

            collected: list[dict[str, object]] = []
            skipped = 0

            with tqdm(
                shuffled.itertuples(index=False),
                total=len(shuffled),
                desc=f"Validating {split}/{class_name}",
                unit="img",
            ) as pbar:
                for row in pbar:
                    disk_path = RAW_DATA_DIR / str(row.image_path)
                    if not validate_image(disk_path):
                        skipped += 1
                        continue

                    rel_filepath = disk_path.relative_to(PROJECT_ROOT).as_posix()
                    collected.append(
                        {
                            "filepath": rel_filepath,
                            "label": label_int,
                            "split": split,
                            "lesion_id": row.lesion_id,
                        }
                    )
                    if len(collected) >= target_count:
                        break

            total_skipped += skipped
            if skipped > 0:
                print(
                    f"[WARNING] Skipped {skipped} missing/corrupt image(s) in "
                    f"split='{split}', class='{class_name}'."
                )

            if len(collected) < target_count:
                raise ValueError(
                    f"Insufficient valid images for split='{split}', class='{class_name}': "
                    f"collected {len(collected)} of {target_count} required "
                    f"(candidates={len(shuffled)}, skipped={skipped})."
                )

            selected_records.extend(collected)

    if total_skipped > 0:
        print(f"Total skipped missing/corrupt images: {total_skipped}")

    return pd.DataFrame(selected_records)


def _extract_non_null_lesion_ids(df: pd.DataFrame, split: str) -> set[str]:
    """Extract non-empty stripped ``lesion_id`` strings for a given split."""
    series = df.loc[df["split"] == split, "lesion_id"]
    non_null = series[series.notna()].astype(str).str.strip()
    return {lid for lid in non_null if lid}


def verify_anti_leakage(manifest_df: pd.DataFrame) -> None:
    """Assert zero ``lesion_id`` and ``filepath`` overlap across splits."""
    set_train = _extract_non_null_lesion_ids(manifest_df, "train")
    set_val = _extract_non_null_lesion_ids(manifest_df, "val")
    set_test = _extract_non_null_lesion_ids(manifest_df, "test")

    assert set_train & set_val == set(), f"Lesion leakage between train and val: {set_train & set_val}"
    assert set_train & set_test == set(), f"Lesion leakage between train and test: {set_train & set_test}"
    assert set_val & set_test == set(), f"Lesion leakage between val and test: {set_val & set_test}"

    fp_train = set(manifest_df.loc[manifest_df["split"] == "train", "filepath"])
    fp_val = set(manifest_df.loc[manifest_df["split"] == "val", "filepath"])
    fp_test = set(manifest_df.loc[manifest_df["split"] == "test", "filepath"])

    assert fp_train & fp_val == set(), f"Filepath overlap between train and val: {fp_train & fp_val}"
    assert fp_train & fp_test == set(), f"Filepath overlap between train and test: {fp_train & fp_test}"
    assert fp_val & fp_test == set(), f"Filepath overlap between val and test: {fp_val & fp_test}"
    assert manifest_df["filepath"].is_unique, "Manifest contains duplicate filepaths."


def save_manifest_and_report(manifest_df: pd.DataFrame) -> None:
    """Save ``MANIFEST_COLUMNS`` to ``MANIFEST_PATH`` and print split/class summary."""
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    output_df = manifest_df[MANIFEST_COLUMNS]
    output_df.to_csv(MANIFEST_PATH, index=False)

    print("\nAnti-leakage checks passed (zero lesion_id and filepath overlap across splits).")
    print("Manifest split summary:")
    for split in SPLIT_SAMPLES_PER_CLASS:
        split_df = output_df[output_df["split"] == split]
        counts = {
            cls_name: int((split_df["label"] == LABEL_MAP[cls_name]).sum())
            for cls_name in TARGET_CLASSES
        }
        parts = " / ".join(f"{counts[cls_name]} {cls_name}" for cls_name in TARGET_CLASSES)
        print(f"  {split}: {parts} (total: {len(split_df)})")

    try:
        output_display = MANIFEST_PATH.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        output_display = str(MANIFEST_PATH)
    print(f"Saved manifest to: {output_display}")


def main() -> None:
    """Execute Phase 1 manifest preparation."""
    raw_df = load_and_filter_raw_labels()
    manifest_df = sample_stratified_valid_records(raw_df)
    verify_anti_leakage(manifest_df)
    save_manifest_and_report(manifest_df)


if __name__ == "__main__":
    main()
