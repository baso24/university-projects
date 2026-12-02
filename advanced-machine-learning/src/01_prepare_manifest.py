import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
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


# Carica il CSV, filtra le classi target e mappa le etichette in interi.
def load_and_filter_raw_labels() -> pd.DataFrame:
    df = pd.read_csv(RAW_LABELS_CSV, usecols=RAW_CSV_COLUMNS)
    df = df[df["label"].isin(TARGET_CLASSES)].copy()
    df["label"] = df["label"].map(LABEL_MAP).astype(int)
    return df


# Campiona in modo stratificato e riproducibile i record per ogni split e classe.
def sample_stratified_records(df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for split, target_count in SPLIT_SAMPLES_PER_CLASS.items():
        for class_name in TARGET_CLASSES:
            label_int = LABEL_MAP[class_name]
            mask = (df["split"] == split) & (df["label"] == label_int)
            group = df[mask]
            sampled = group.sample(n=target_count, random_state=SEED)
            frames.append(sampled)

    manifest_df = pd.concat(frames, ignore_index=True)

    filepaths = []
    for rel_path in manifest_df["image_path"]:
        full_path = RAW_DATA_DIR / str(rel_path)
        filepaths.append(full_path.relative_to(PROJECT_ROOT).as_posix())
    manifest_df["filepath"] = filepaths

    return manifest_df


# Verifica che nessun lesion_id o filepath compaia in più split.
def verify_anti_leakage(manifest_df: pd.DataFrame):
    assert manifest_df["filepath"].is_unique, "Rilevati filepath duplicati nel manifest."
    non_null = manifest_df.dropna(subset=["lesion_id"])
    assert (non_null.groupby("lesion_id")["split"].nunique() == 1).all(), "Rilevato leakage di lesion_id tra gli split."


# Salva il manifest su disco e stampa il riepilogo per split e classe.
def save_manifest_and_report(manifest_df: pd.DataFrame):
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    output_df = manifest_df[MANIFEST_COLUMNS]
    output_df.to_csv(MANIFEST_PATH, index=False)

    print("Verifica anti-leakage superata.")
    print(pd.crosstab(output_df["split"], output_df["label"]).rename(columns={1: "MEL", 0: "NV"}))
    print(f"\nManifest salvato in: {MANIFEST_PATH.relative_to(PROJECT_ROOT).as_posix()}")


# Esegue la preparazione completa del manifest.
def main():
    raw_df = load_and_filter_raw_labels()
    manifest_df = sample_stratified_records(raw_df)
    verify_anti_leakage(manifest_df)
    save_manifest_and_report(manifest_df)


if __name__ == "__main__":
    main()
