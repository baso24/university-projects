"""Centralized, removable sanity checks for the Derm7pt SD 3.5 pipeline.

All checks are gated behind `config.RUN_SANITY_CHECKS` in the main scripts so
this module can be disabled with a single boolean or removed cleanly.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import pandas as pd
from PIL import Image

import config


def _check_split_coverage_and_disjointness(
    df: pd.DataFrame,
    split_index_map: Optional[dict[str, set[int]]] = None,
) -> None:
    """Verify full coverage of 0..1010 indices and zero overlap across splits."""
    expected_indices = set(range(config.EXPECTED_NUM_SAMPLES))

    assert len(df) == config.EXPECTED_NUM_SAMPLES, (
        f"Expected {config.EXPECTED_NUM_SAMPLES} rows in manifest, found {len(df)}."
    )
    assert "row_index" in df.columns, "Manifest is missing 'row_index' column."
    assert df["row_index"].is_unique, "Duplicate 'row_index' entries found in manifest."

    actual_indices = set(df["row_index"].astype(int).tolist())
    assert actual_indices == expected_indices, (
        f"row_index mismatch: missing={sorted(expected_indices - actual_indices)[:10]}, "
        f"extra={sorted(actual_indices - expected_indices)[:10]}."
    )

    if split_index_map is not None:
        splits = list(split_index_map.keys())
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                s_a, s_b = splits[i], splits[j]
                overlap = split_index_map[s_a] & split_index_map[s_b]
                assert len(overlap) == 0, (
                    f"Overlap detected between '{s_a}' and '{s_b}': {sorted(overlap)[:10]}"
                )
        union_indices = set().union(*split_index_map.values())
        assert union_indices == expected_indices, (
            f"Union of split indexes does not match 0..{config.EXPECTED_NUM_SAMPLES - 1}: "
            f"missing={len(expected_indices - union_indices)}, "
            f"extra={len(union_indices - expected_indices)}."
        )

    assert "split" in df.columns, "Manifest is missing 'split' column."
    actual_splits = set(df["split"].unique())
    expected_splits = set(config.SPLIT_NAMES)
    assert actual_splits == expected_splits, (
        f"Unexpected split labels: {actual_splits} (expected {expected_splits})."
    )

    split_sets = {
        split: set(df.loc[df["split"] == split, "row_index"].astype(int).tolist())
        for split in config.SPLIT_NAMES
    }
    for i, s_a in enumerate(config.SPLIT_NAMES):
        for s_b in config.SPLIT_NAMES[i + 1 :]:
            overlap = split_sets[s_a] & split_sets[s_b]
            assert len(overlap) == 0, f"Overlap between {s_a} and {s_b}: {overlap}"
        expected_count = config.EXPECTED_SPLIT_COUNTS[s_a]
        assert len(split_sets[s_a]) == expected_count, (
            f"Split '{s_a}' has {len(split_sets[s_a])} samples, expected {expected_count}."
        )

    if "case_num" in df.columns:
        assert df["case_num"].is_unique, "Duplicate 'case_num' entries detected (lesion leakage)."


def _check_no_missing_values(df: pd.DataFrame) -> None:
    """Verify zero NaN/null or empty values on target, image path, and prompt metadata."""
    required_cols = (
        config.TARGET_COL,
        config.IMAGE_COL,
        *config.ALLOWED_PROMPT_COLS,
        "image_rel_path",
        "prompt",
    )
    for col in required_cols:
        assert col in df.columns, f"Required column '{col}' missing from manifest."
        null_count = int(df[col].isna().sum())
        assert null_count == 0, f"Column '{col}' has {null_count} NaN/null values."

    string_cols = (config.IMAGE_COL, *config.ALLOWED_PROMPT_COLS, "image_rel_path", "prompt")
    for col in string_cols:
        empty_count = int((df[col].astype(str).str.strip() == "").sum())
        assert empty_count == 0, f"Column '{col}' has {empty_count} empty/whitespace values."

    scores = pd.to_numeric(df[config.TARGET_COL], errors="raise")
    assert scores.between(0, 10).all(), (
        f"'{config.TARGET_COL}' contains values outside [0, 10]: "
        f"min={scores.min()}, max={scores.max()}."
    )


def _check_images_exist_and_readable(df: pd.DataFrame, images_dir: Path) -> None:
    """Verify that every resolved dermoscopic image exists and has a readable header."""
    missing = []
    unreadable = []

    for row in df.itertuples(index=False):
        img_path = images_dir / Path(row.image_rel_path)
        if not img_path.is_file():
            missing.append(row.image_rel_path)
            continue
        try:
            with Image.open(img_path) as img:
                img.verify()
        except Exception as exc:
            unreadable.append((row.image_rel_path, str(exc)))

    assert len(missing) == 0, (
        f"{len(missing)} dermoscopic image(s) missing. Examples: {missing[:5]}"
    )
    assert len(unreadable) == 0, (
        f"{len(unreadable)} dermoscopic image(s) failed Pillow header verification. "
        f"Examples: {unreadable[:5]}"
    )


def _check_prompt_anti_leakage(
    df: pd.DataFrame,
    raw_meta_df: Optional[pd.DataFrame] = None,
) -> None:
    """Verify prompts use only the 3 pre-diagnosis metadata fields with zero leakage."""
    leaked_cols = [c for c in config.FORBIDDEN_LEAKAGE_COLS if c in df.columns]
    assert len(leaked_cols) == 0, (
        f"Forbidden leakage columns present in manifest: {leaked_cols}"
    )

    for row in df.itertuples(index=False):
        expected_prompt = config.PROMPT_TEMPLATE.format(
            elevation=row.elevation,
            location=row.location,
            sex=row.sex,
        )
        assert row.prompt == expected_prompt, (
            f"Prompt mismatch at row_index={row.row_index}: "
            f"got {row.prompt!r}, expected {expected_prompt!r}."
        )

    if raw_meta_df is not None:
        indexed_raw = raw_meta_df.iloc[df["row_index"].to_numpy()].reset_index(drop=True)
        for col in config.ALLOWED_PROMPT_COLS:
            raw_vals = indexed_raw[col].astype(str).str.strip().tolist()
            manifest_vals = df[col].astype(str).str.strip().tolist()
            assert raw_vals == manifest_vals, (
                f"Metadata column '{col}' in manifest does not match raw meta.csv."
            )

    forbidden_col_names = set(config.FORBIDDEN_LEAKAGE_COLS)
    all_prompts_lower = " ".join(df["prompt"].astype(str).tolist()).lower()
    for col_name in forbidden_col_names:
        assert col_name not in all_prompts_lower, (
            f"Forbidden column name '{col_name}' appeared inside generated prompts."
        )


def check_manifest(
    df: pd.DataFrame,
    images_dir: Path = config.IMAGES_DIR,
    split_index_map: Optional[dict[str, set[int]]] = None,
    raw_meta_df: Optional[pd.DataFrame] = None,
) -> None:
    """Run all Step 1 sanity checks on the prepared dataset manifest."""
    print("\n[SANITY CHECKS - Step 1: Dataset & Manifest]")

    _check_split_coverage_and_disjointness(df, split_index_map=split_index_map)
    print(
        "  [PASS] Split coverage & disjointness: "
        f"{len(df)} unique indices (0..{config.EXPECTED_NUM_SAMPLES - 1}), "
        f"counts={ {k: int((df['split'] == k).sum()) for k in config.SPLIT_NAMES} }, "
        "0 overlap."
    )

    _check_no_missing_values(df)
    print(
        "  [PASS] Completeness: 0 NaN/empty values in target, derm path, "
        f"metadata {config.ALLOWED_PROMPT_COLS}, and prompt; target in [0, 10]."
    )

    _check_images_exist_and_readable(df, images_dir=images_dir)
    print(
        f"  [PASS] Image integrity: all {len(df)} dermoscopic images exist "
        "and passed Pillow header verification."
    )

    _check_prompt_anti_leakage(df, raw_meta_df=raw_meta_df)
    print(
        "  [PASS] Anti-leakage: 0 forbidden columns in manifest; all prompts strictly "
        f"match template using only {config.ALLOWED_PROMPT_COLS}."
    )
    print("[SANITY CHECKS - Step 1] ALL CHECKS PASSED.\n")


def check_text_embeddings(
    output_path: Path,
    manifest_df: pd.DataFrame,
    expected_num_cases: Optional[int] = None,
) -> dict[str, float]:
    """Run all Step 2 sanity checks on the saved CLIP text embeddings artifact.

    Returns a summary dict containing cosine similarity diagnostics between two
    distinct clinical prompts.
    """
    import torch
    import torch.nn.functional as F

    print("\n[SANITY CHECKS - Step 2: CLIP Text Embeddings]")

    assert output_path.is_file(), f"Text embeddings file not found: {output_path}"
    payload = torch.load(output_path, map_location="cpu", weights_only=False)

    required_keys = (
        "prompt_embeds",
        "pooled_prompt_embeds",
        "unique_prompts",
        "prompt_to_id",
        "row_index_to_prompt_id",
        "case_num_to_prompt_id",
    )
    for key in required_keys:
        assert key in payload, f"Missing key '{key}' in {output_path}"

    prompt_embeds = payload["prompt_embeds"]
    pooled_embeds = payload["pooled_prompt_embeds"]
    unique_prompts = payload["unique_prompts"]
    row_index_to_prompt_id = payload["row_index_to_prompt_id"]
    case_num_to_prompt_id = payload["case_num_to_prompt_id"]

    expected_cases = (
        expected_num_cases if expected_num_cases is not None else len(manifest_df)
    )
    assert len(row_index_to_prompt_id) == expected_cases, (
        f"Expected {expected_cases} entries in row_index_to_prompt_id, "
        f"found {len(row_index_to_prompt_id)}."
    )
    assert len(case_num_to_prompt_id) == expected_cases, (
        f"Expected {expected_cases} entries in case_num_to_prompt_id, "
        f"found {len(case_num_to_prompt_id)}."
    )

    manifest_row_indices = set(manifest_df["row_index"].astype(int).tolist())
    manifest_case_nums = set(manifest_df["case_num"].astype(int).tolist())
    assert set(row_index_to_prompt_id.keys()) == manifest_row_indices, (
        "row_index_to_prompt_id keys do not match manifest row_index values."
    )
    assert set(case_num_to_prompt_id.keys()) == manifest_case_nums, (
        "case_num_to_prompt_id keys do not match manifest case_num values."
    )

    num_unique = len(unique_prompts)
    assert num_unique > 0, "unique_prompts list is empty."
    assert all(0 <= pid < num_unique for pid in row_index_to_prompt_id.values()), (
        "Out-of-range prompt_id found in row_index_to_prompt_id."
    )
    assert all(0 <= pid < num_unique for pid in case_num_to_prompt_id.values()), (
        "Out-of-range prompt_id found in case_num_to_prompt_id."
    )
    print(
        f"  [PASS] File & lookup coverage: {output_path.name} exists, "
        f"{expected_cases} cases mapped to {num_unique} unique prompts (0 missing keys)."
    )

    # Shape & dtype checks
    assert prompt_embeds.ndim == 3, (
        f"prompt_embeds must be 3D, got shape {tuple(prompt_embeds.shape)}."
    )
    assert pooled_embeds.ndim == 2, (
        f"pooled_prompt_embeds must be 2D, got shape {tuple(pooled_embeds.shape)}."
    )
    assert tuple(prompt_embeds.shape) == (
        num_unique,
        config.TEXT_SEQ_LEN,
        config.JOINT_ATTENTION_DIM,
    ), (
        f"Unexpected prompt_embeds shape {tuple(prompt_embeds.shape)}, "
        f"expected {(num_unique, config.TEXT_SEQ_LEN, config.JOINT_ATTENTION_DIM)}."
    )
    assert tuple(pooled_embeds.shape) == (num_unique, config.POOLED_EMBED_DIM), (
        f"Unexpected pooled_prompt_embeds shape {tuple(pooled_embeds.shape)}, "
        f"expected {(num_unique, config.POOLED_EMBED_DIM)}."
    )
    assert prompt_embeds.dtype == torch.float16, (
        f"Expected prompt_embeds dtype torch.float16, got {prompt_embeds.dtype}."
    )
    assert pooled_embeds.dtype == torch.float16, (
        f"Expected pooled_prompt_embeds dtype torch.float16, got {pooled_embeds.dtype}."
    )
    print(
        f"  [PASS] Shapes & dtype: prompt_embeds={tuple(prompt_embeds.shape)} ({prompt_embeds.dtype}), "
        f"pooled_prompt_embeds={tuple(pooled_embeds.shape)} ({pooled_embeds.dtype})."
    )

    # Finite values check (no NaN / Inf)
    assert torch.isfinite(prompt_embeds).all(), "NaN or Inf detected in prompt_embeds."
    assert torch.isfinite(pooled_embeds).all(), "NaN or Inf detected in pooled_prompt_embeds."
    print("  [PASS] Numerical validity: 0 NaN/Inf values in prompt_embeds and pooled_prompt_embeds.")

    # Non-zero L2 norms on CLIP slice and pooled embeddings
    clip_slice = prompt_embeds[..., : config.CLIP_EMBED_DIM].float()
    clip_norms = torch.linalg.vector_norm(clip_slice.reshape(num_unique, -1), dim=-1)
    pooled_norms = torch.linalg.vector_norm(pooled_embeds.float(), dim=-1)
    assert (clip_norms > 0).all(), (
        f"Zero L2 norm detected in CLIP slice of prompt_embeds (min={clip_norms.min().item()})."
    )
    assert (pooled_norms > 0).all(), (
        f"Zero L2 norm detected in pooled_prompt_embeds (min={pooled_norms.min().item()})."
    )
    print(
        f"  [PASS] Non-zero L2 norms: CLIP slice min={clip_norms.min().item():.3f}, "
        f"pooled min={pooled_norms.min().item():.3f}."
    )

    # Exact zeros in T5-reserved channels [..., 2048:]
    t5_slice = prompt_embeds[..., config.CLIP_EMBED_DIM :]
    nonzero_t5 = int(torch.count_nonzero(t5_slice).item())
    assert nonzero_t5 == 0, (
        f"Expected all-zero T5-reserved channels [..., {config.CLIP_EMBED_DIM}:], "
        f"found {nonzero_t5} non-zero elements."
    )
    print(
        f"  [PASS] T5 zero-padding: all {t5_slice.numel():,} values in "
        f"prompt_embeds[..., {config.CLIP_EMBED_DIM}:] are strictly 0."
    )

    # Distinctness across two different clinical prompts
    diagnostics: dict[str, float] = {}
    assert num_unique >= 2, (
        f"Need at least 2 distinct prompts to verify embedding sensitivity, found {num_unique}."
    )
    p0_pooled = pooled_embeds[0].float()
    p1_pooled = pooled_embeds[1].float()
    pooled_cos = float(F.cosine_similarity(p0_pooled.unsqueeze(0), p1_pooled.unsqueeze(0)).item())
    pooled_max_diff = float((p0_pooled - p1_pooled).abs().max().item())

    p0_clip = clip_slice[0].reshape(-1)
    p1_clip = clip_slice[1].reshape(-1)
    clip_cos = float(F.cosine_similarity(p0_clip.unsqueeze(0), p1_clip.unsqueeze(0)).item())
    clip_max_diff = float((p0_clip - p1_clip).abs().max().item())

    assert pooled_cos < 1.0 and pooled_max_diff > 0.0, (
        f"Distinct prompts produced identical pooled embeddings: cos={pooled_cos}, max_diff={pooled_max_diff}"
    )
    assert clip_cos < 1.0 and clip_max_diff > 0.0, (
        f"Distinct prompts produced identical CLIP sequence embeddings: cos={clip_cos}, max_diff={clip_max_diff}"
    )

    diagnostics["pooled_cosine_similarity"] = pooled_cos
    diagnostics["clip_seq_cosine_similarity"] = clip_cos
    diagnostics["pooled_max_abs_diff"] = pooled_max_diff
    diagnostics["clip_seq_max_abs_diff"] = clip_max_diff

    print(
        "  [PASS] Prompt distinctness (prompt[0] vs prompt[1]): "
        f"pooled cos_sim={pooled_cos:.6f} (max_diff={pooled_max_diff:.4f}), "
        f"CLIP seq cos_sim={clip_cos:.6f} (max_diff={clip_max_diff:.4f})."
    )
    print(f"         prompt[0]: {unique_prompts[0]!r}")
    print(f"         prompt[1]: {unique_prompts[1]!r}")
    print("[SANITY CHECKS - Step 2] ALL CHECKS PASSED.\n")

    return diagnostics


def check_latents(
    latents_path: Path,
    manifest_df: pd.DataFrame,
    expected_num_cases: Optional[int] = None,
) -> dict[str, float]:
    """Run Step 3A sanity checks on cached clean VAE latents z_0."""
    import torch

    print("\n[SANITY CHECKS - Step 3A: Clean VAE Latents (z_0)]")

    assert latents_path.is_file(), f"VAE latents file not found: {latents_path}"
    payload = torch.load(latents_path, map_location="cpu", weights_only=False)

    for key in ("latents", "row_index", "case_num", "meta"):
        assert key in payload, f"Missing key '{key}' in {latents_path}"

    latents = payload["latents"]
    row_indices = [int(x) for x in payload["row_index"]]
    case_nums = [int(x) for x in payload["case_num"]]

    expected_cases = (
        expected_num_cases if expected_num_cases is not None else len(manifest_df)
    )
    expected_row_indices = manifest_df["row_index"].astype(int).tolist()
    expected_case_nums = manifest_df["case_num"].astype(int).tolist()

    assert len(row_indices) == expected_cases, (
        f"Expected {expected_cases} latent entries, found {len(row_indices)}."
    )
    assert row_indices == expected_row_indices, (
        "Latent row_index ordering/values do not match manifest."
    )
    assert case_nums == expected_case_nums, (
        "Latent case_num ordering/values do not match manifest."
    )
    assert len(set(case_nums)) == expected_cases, "Duplicate case_num found in latents."

    expected_h = config.IMAGE_SIZE // 8
    expected_w = config.IMAGE_SIZE // 8
    assert latents.ndim == 4, f"Expected 4D latents tensor, got shape {tuple(latents.shape)}."
    assert tuple(latents.shape) == (
        expected_cases,
        config.VAE_LATENT_CHANNELS,
        expected_h,
        expected_w,
    ), (
        f"Unexpected latents shape {tuple(latents.shape)}, "
        f"expected {(expected_cases, config.VAE_LATENT_CHANNELS, expected_h, expected_w)}."
    )
    print(
        f"  [PASS] File, coverage & shape: {latents_path.name}, "
        f"shape={tuple(latents.shape)} ({latents.dtype}), 0 missing/duplicate IDs."
    )

    assert torch.isfinite(latents).all(), "NaN or Inf detected in VAE latents."
    latents_f32 = latents.float()
    mean_val = float(latents_f32.mean().item())
    std_val = float(latents_f32.std().item())
    norms = torch.linalg.vector_norm(latents_f32.reshape(expected_cases, -1), dim=-1)
    min_norm = float(norms.min().item())
    assert math.isfinite(mean_val) and math.isfinite(std_val) and std_val > 0.0, (
        f"Invalid latent distribution: mean={mean_val}, std={std_val}."
    )
    assert min_norm > 0.0, f"Zero L2 norm detected in VAE latents (min={min_norm})."
    print(
        f"  [PASS] Numerical validity & norms: 0 NaN/Inf, mean={mean_val:.4f}, "
        f"std={std_val:.4f}, min L2 norm={min_norm:.3f}."
    )
    print("[SANITY CHECKS - Step 3A] ALL CHECKS PASSED.\n")

    return {"mean": mean_val, "std": std_val, "min_l2_norm": min_norm}


def check_visual_features(
    feature_paths_by_block: dict[int, Path],
    manifest_df: pd.DataFrame,
    expected_num_cases: Optional[int] = None,
) -> dict[str, object]:
    """Run Step 3B sanity checks on pooled MMDiT-X visual features across blocks."""
    import torch
    import torch.nn.functional as F

    print("\n[SANITY CHECKS - Step 3B: MMDiT-X Visual Features]")

    expected_cases = (
        expected_num_cases if expected_num_cases is not None else len(manifest_df)
    )
    expected_row_indices = manifest_df["row_index"].astype(int).tolist()
    expected_case_nums = manifest_df["case_num"].astype(int).tolist()

    loaded_features: dict[int, torch.Tensor] = {}
    feature_dim: Optional[int] = None
    within_block_cos: dict[int, float] = {}

    for block_idx in config.TRANSFORMER_BLOCKS:
        assert block_idx in feature_paths_by_block, (
            f"Missing path entry for Transformer block {block_idx}."
        )
        fpath = feature_paths_by_block[block_idx]
        assert fpath.is_file(), f"Feature file not found for block {block_idx}: {fpath}"

        payload = torch.load(fpath, map_location="cpu", weights_only=False)
        for key in ("features", "row_index", "case_num", "meta"):
            assert key in payload, f"Missing key '{key}' in {fpath}"

        feats = payload["features"]
        row_indices = [int(x) for x in payload["row_index"]]
        case_nums = [int(x) for x in payload["case_num"]]

        assert len(row_indices) == expected_cases, (
            f"Block {block_idx}: expected {expected_cases} rows, found {len(row_indices)}."
        )
        assert row_indices == expected_row_indices, (
            f"Block {block_idx}: row_index does not align with manifest."
        )
        assert case_nums == expected_case_nums, (
            f"Block {block_idx}: case_num does not align with manifest."
        )
        assert len(set(case_nums)) == expected_cases, (
            f"Block {block_idx}: duplicate case_num detected."
        )

        assert feats.ndim == 2, (
            f"Block {block_idx}: expected 2D tensor [N, D], got {tuple(feats.shape)}."
        )
        assert feats.shape[0] == expected_cases, (
            f"Block {block_idx}: first dim {feats.shape[0]} != {expected_cases}."
        )
        if feature_dim is None:
            feature_dim = int(feats.shape[1])
            assert feature_dim == config.FEATURE_DIM, (
                f"Block {block_idx}: feature dim {feature_dim} != expected {config.FEATURE_DIM}."
            )
        else:
            assert int(feats.shape[1]) == feature_dim, (
                f"Block {block_idx}: inconsistent feature dim {feats.shape[1]} != {feature_dim}."
            )

        assert torch.isfinite(feats).all(), f"Block {block_idx}: NaN or Inf detected."
        feats_f32 = feats.float()
        norms = torch.linalg.vector_norm(feats_f32, dim=-1)
        assert (norms > 0).all(), (
            f"Block {block_idx}: zero L2 norm detected (min={norms.min().item()})."
        )

        assert expected_cases >= 2, "Need at least 2 images to verify feature distinctness."
        cos_01 = float(
            F.cosine_similarity(feats_f32[0].unsqueeze(0), feats_f32[1].unsqueeze(0)).item()
        )
        diff_01 = float((feats_f32[0] - feats_f32[1]).abs().max().item())
        assert cos_01 < 1.0 and diff_01 > 0.0, (
            f"Block {block_idx}: distinct images produced identical features "
            f"(cos_sim={cos_01}, max_diff={diff_01})."
        )
        within_block_cos[block_idx] = cos_01
        loaded_features[block_idx] = feats_f32

        print(
            f"  [PASS] Block {block_idx:2d}: shape={tuple(feats.shape)} ({feats.dtype}), "
            f"0 NaN/Inf, min L2 norm={norms.min().item():.3f}, "
            f"img[0] vs img[1] cos_sim={cos_01:.6f} (max_diff={diff_01:.4f})."
        )

    # Cross-block distinctness check (verify hooks captured 3 genuinely distinct depths)
    cross_block_cos: dict[str, float] = {}
    blocks = list(config.TRANSFORMER_BLOCKS)
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            b_a, b_b = blocks[i], blocks[j]
            fa, fb = loaded_features[b_a], loaded_features[b_b]
            max_diff = float((fa - fb).abs().max().item())
            mean_cos = float(F.cosine_similarity(fa, fb, dim=-1).mean().item())
            assert max_diff > 0.0 and not torch.allclose(fa, fb, atol=1e-5, rtol=1e-4), (
                f"Blocks {b_a} and {b_b} produced identical features! Check hook registration."
            )
            cross_block_cos[f"{b_a}_vs_{b_b}"] = mean_cos
            print(
                f"  [PASS] Cross-block depth check (block {b_a} vs block {b_b}): "
                f"mean cos_sim={mean_cos:.6f}, max_diff={max_diff:.4f}."
            )

    print("[SANITY CHECKS - Step 3B] ALL CHECKS PASSED.\n")

    return {
        "feature_dim": feature_dim,
        "within_block_cos": within_block_cos,
        "cross_block_cos": cross_block_cos,
    }


def check_scaler(
    X_train_scaled,
    X_val_scaled,
    X_test_scaled,
    block_idx: int,
) -> None:
    """Verify anti-leakage StandardScaler statistics on train, val, and test."""
    import numpy as np

    train_means = np.mean(X_train_scaled, axis=0)
    train_stds = np.std(X_train_scaled, axis=0, ddof=0)
    max_abs_train_mean = float(np.max(np.abs(train_means)))
    # Check std ≈ 1 on non-constant dimensions
    nonzero_mask = train_stds > 0
    max_train_std_err = float(np.max(np.abs(train_stds[nonzero_mask] - 1.0)))

    assert max_abs_train_mean < 1e-4, (
        f"Block {block_idx}: X_train_scaled mean deviates from 0 (max abs={max_abs_train_mean:.6e})."
    )
    assert max_train_std_err < 1e-2, (
        f"Block {block_idx}: X_train_scaled std deviates from 1 (max err={max_train_std_err:.6e})."
    )

    # Anti-leakage: val and test must NOT be independently re-centered to exact 0/1
    for split_name, arr in (("val", X_val_scaled), ("test", X_test_scaled)):
        mean_err = float(np.max(np.abs(np.mean(arr, axis=0))))
        std_err = float(np.max(np.abs(np.std(arr, axis=0, ddof=0) - 1.0)))
        assert mean_err > 1e-4 or std_err > 1e-3, (
            f"Block {block_idx}: X_{split_name}_scaled appears re-standardized to (0, 1) "
            f"(max_mean={mean_err:.6e}, max_std_err={std_err:.6e}) — possible scaler leakage!"
        )

    print(
        f"  [PASS] Block {block_idx:2d} scaler anti-leakage: "
        f"train max|mean|={max_abs_train_mean:.2e}, max|std-1|={max_train_std_err:.2e}; "
        "val/test not re-centered."
    )


def check_regressor_outputs(
    block_idx: int,
    checkpoint_path: Path,
    history_path: Path,
    predictions_path: Path,
    manifest_df: pd.DataFrame,
    X_train_scaled,
    X_val_scaled,
    X_test_scaled,
) -> None:
    """Run all Step 4 sanity checks for one trained MLP regressor."""
    import numpy as np
    import torch

    print(f"\n[SANITY CHECKS - Step 4: MLP Regressor (Block {block_idx})]")

    # 1. Anti-leakage scaler check
    check_scaler(
        X_train_scaled=X_train_scaled,
        X_val_scaled=X_val_scaled,
        X_test_scaled=X_test_scaled,
        block_idx=block_idx,
    )

    # 2. Checkpoint weights & scaler parameters finite check
    assert checkpoint_path.is_file(), f"Checkpoint not found: {checkpoint_path}"
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    for key in ("model_state_dict", "scaler_mean", "scaler_scale", "best_epoch", "best_val_mae"):
        assert key in ckpt, f"Missing key '{key}' in {checkpoint_path}"

    for param_name, tensor in ckpt["model_state_dict"].items():
        assert torch.isfinite(tensor).all(), (
            f"Block {block_idx}: NaN or Inf in best model parameter '{param_name}'."
        )
    assert np.isfinite(ckpt["scaler_mean"]).all(), f"Block {block_idx}: NaN/Inf in scaler_mean."
    assert np.isfinite(ckpt["scaler_scale"]).all(), f"Block {block_idx}: NaN/Inf in scaler_scale."
    print(
        f"  [PASS] Checkpoint integrity: {checkpoint_path.name} loaded "
        f"(best_epoch={ckpt['best_epoch']}, 0 NaN/Inf in weights & scaler)."
    )

    # 3. Learning curve history finite check
    assert history_path.is_file(), f"History file not found: {history_path}"
    hist_df = pd.read_csv(history_path)
    for col in ("epoch", "train_loss", "val_loss", "val_mae", "val_rmse", "lr"):
        assert col in hist_df.columns, f"Missing column '{col}' in {history_path}"
        vals = hist_df[col].to_numpy(dtype=np.float64)
        assert np.isfinite(vals).all(), f"Block {block_idx}: NaN/Inf in history column '{col}'."
    assert len(hist_df) >= 1, f"Block {block_idx}: history CSV is empty."
    print(
        f"  [PASS] Learning curves: {history_path.name} ({len(hist_df)} epochs, 0 NaN/Inf)."
    )

    # 4. Out-of-sample predictions coverage, ID alignment, finiteness, and anti-collapse
    assert predictions_path.is_file(), f"Predictions file not found: {predictions_path}"
    preds_df = pd.read_csv(predictions_path)
    for col in ("row_index", "case_num", "split", "y_true", "y_pred_raw", "y_pred_clipped"):
        assert col in preds_df.columns, f"Missing column '{col}' in {predictions_path}"

    for col in ("y_true", "y_pred_raw", "y_pred_clipped"):
        vals = preds_df[col].to_numpy(dtype=np.float64)
        assert np.isfinite(vals).all(), f"Block {block_idx}: NaN/Inf in predictions column '{col}'."

    assert set(preds_df["split"].unique()) == {"val", "test"}, (
        f"Block {block_idx}: unexpected splits in predictions: {set(preds_df['split'].unique())}."
    )

    for split_name in ("val", "test"):
        expected_sub = manifest_df.loc[manifest_df["split"] == split_name]
        actual_sub = preds_df.loc[preds_df["split"] == split_name]
        expected_n = config.EXPECTED_SPLIT_COUNTS[split_name]

        assert len(actual_sub) == expected_n, (
            f"Block {block_idx}: expected {expected_n} '{split_name}' predictions, "
            f"found {len(actual_sub)}."
        )
        assert actual_sub["row_index"].is_unique and actual_sub["case_num"].is_unique, (
            f"Block {block_idx}: duplicate IDs in '{split_name}' predictions."
        )
        assert actual_sub["row_index"].astype(int).tolist() == expected_sub["row_index"].astype(int).tolist(), (
            f"Block {block_idx}: row_index alignment mismatch on '{split_name}' predictions."
        )
        assert actual_sub["case_num"].astype(int).tolist() == expected_sub["case_num"].astype(int).tolist(), (
            f"Block {block_idx}: case_num alignment mismatch on '{split_name}' predictions."
        )

        pred_std = float(np.std(actual_sub["y_pred_raw"].to_numpy(dtype=np.float64)))
        assert pred_std > 0.0, (
            f"Block {block_idx}: model collapsed to constant prediction on '{split_name}' (std=0)."
        )

    val_std = float(preds_df.loc[preds_df["split"] == "val", "y_pred_raw"].std())
    test_std = float(preds_df.loc[preds_df["split"] == "test", "y_pred_raw"].std())
    print(
        f"  [PASS] Predictions & anti-collapse: val={config.EXPECTED_SPLIT_COUNTS['val']}, "
        f"test={config.EXPECTED_SPLIT_COUNTS['test']} (0 missing/duplicate IDs, 0 NaN/Inf, "
        f"std val={val_std:.4f}, test={test_std:.4f})."
    )
    print(f"[SANITY CHECKS - Step 4 (Block {block_idx})] ALL CHECKS PASSED.\n")


def check_evaluation_outputs(
    metrics_csv_path: Path,
    paired_csv_path: Path,
    subgroup_csv_path: Path,
    report_md_path: Path,
    figure_paths: dict[str, Path],
) -> None:
    """Run all Step 5 sanity checks on evaluation tables, Bootstrap CIs, and PNG plots."""
    import numpy as np

    print("\n[SANITY CHECKS - Step 5: Evaluation Tables, Bootstrap CIs & Plots]")

    # 1. Verify all expected tables and PNG figures exist and are non-empty
    all_files = {
        "metrics_summary.csv": metrics_csv_path,
        "paired_bootstrap_tests.csv": paired_csv_path,
        "subgroup_metrics.csv": subgroup_csv_path,
        "evaluation_report.md": report_md_path,
        **{f"{k}.png": p for k, p in figure_paths.items()},
    }
    for label, fpath in all_files.items():
        assert fpath.is_file(), f"Expected Step 5 output file missing: {fpath}"
        fsize = fpath.stat().st_size
        assert fsize > 0, f"Step 5 output file is empty (0 bytes): {fpath}"
    print(
        f"  [PASS] File existence & size: all {len(all_files)} output files "
        "(4 tables/reports + 4 PNG figures) exist and are non-empty."
    )

    # 2. Check metrics_summary.csv for NaN/Inf (allowing NaN only for MeanBaseline rho/r)
    metrics_df = pd.read_csv(metrics_csv_path)
    assert len(metrics_df) > 0, f"{metrics_csv_path} is empty."

    metric_names = ("mae", "rmse", "r2", "spearman", "pearson")
    corr_cols = {
        "spearman",
        "spearman_ci_low",
        "spearman_ci_high",
        "pearson",
        "pearson_ci_low",
        "pearson_ci_high",
    }
    eps = 1e-12

    ci_checked_count = 0
    for row in metrics_df.itertuples(index=False):
        is_baseline = str(row.model) == "MeanBaseline"
        for m in metric_names:
            val = getattr(row, m)
            lo = getattr(row, f"{m}_ci_low")
            hi = getattr(row, f"{m}_ci_high")

            if is_baseline and m in ("spearman", "pearson"):
                continue

            for col_label, num in ((m, val), (f"{m}_ci_low", lo), (f"{m}_ci_high", hi)):
                assert math.isfinite(float(num)), (
                    f"NaN/Inf in {metrics_csv_path.name} for model={row.model}, "
                    f"split={row.split}, mode={row.prediction_mode}, col={col_label}: {num}"
                )

            assert float(lo) - eps <= float(val) <= float(hi) + eps, (
                f"Bootstrap CI inconsistency in {metrics_csv_path.name} for "
                f"model={row.model}, split={row.split}, mode={row.prediction_mode}, metric={m}: "
                f"ci_low={lo}, est={val}, ci_high={hi}."
            )
            ci_checked_count += 1

    # Also verify no unexpected Inf anywhere in numeric columns
    for col in metrics_df.select_dtypes(include=[np.number]).columns:
        vals = metrics_df[col].to_numpy(dtype=np.float64)
        assert not np.isinf(vals).any(), f"Inf detected in {metrics_csv_path.name} column '{col}'."
        if col not in corr_cols:
            assert not np.isnan(vals).any(), f"Unexpected NaN in {metrics_csv_path.name} column '{col}'."

    # 3. Check paired_bootstrap_tests.csv
    paired_df = pd.read_csv(paired_csv_path)
    assert len(paired_df) > 0, f"{paired_csv_path} is empty."
    for col in ("val_a", "val_b", "diff", "ci_low", "ci_high", "p_value_two_sided"):
        vals = paired_df[col].to_numpy(dtype=np.float64)
        assert np.isfinite(vals).all(), f"NaN/Inf in {paired_csv_path.name} column '{col}'."
    for row in paired_df.itertuples(index=False):
        assert float(row.ci_low) - eps <= float(row.diff) <= float(row.ci_high) + eps, (
            f"Paired bootstrap CI inconsistency for {row.model_a} vs {row.model_b} ({row.metric}): "
            f"ci_low={row.ci_low}, diff={row.diff}, ci_high={row.ci_high}."
        )
        assert 0.0 <= float(row.p_value_two_sided) <= 1.0, (
            f"Invalid p-value {row.p_value_two_sided} in {paired_csv_path.name}."
        )
        ci_checked_count += 1

    # 4. Check subgroup_metrics.csv
    sub_df = pd.read_csv(subgroup_csv_path)
    assert len(sub_df) > 0, f"{subgroup_csv_path} is empty."
    for col in ("n", "mae", "rmse", "mean_residual"):
        vals = sub_df[col].to_numpy(dtype=np.float64)
        assert np.isfinite(vals).all(), f"NaN/Inf in {subgroup_csv_path.name} column '{col}'."

    print(
        f"  [PASS] Tables & Bootstrap CI consistency: 0 unexpected NaN/Inf across all tables; "
        f"all {ci_checked_count} CIs satisfy ci_low <= point_estimate <= ci_high."
    )
    print("[SANITY CHECKS - Step 5] ALL CHECKS PASSED.\n")
