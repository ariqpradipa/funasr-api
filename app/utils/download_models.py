#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model pre-download script
Used for pre-downloading all models when building Docker images

- Paraformer models are downloaded from ModelScope
- Qwen3-ASR models are downloaded from HuggingFace (CUDA vLLM / CPU Rust)
"""

import argparse
import json
from pathlib import Path
from typing import Optional

from huggingface_hub import snapshot_download as hf_snapshot_download
from modelscope.hub.snapshot_download import snapshot_download as ms_snapshot_download
from app.services.asr.model_capabilities import (
    get_camplusplus_replacement_paths,
    get_download_modelscope_assets,
    get_enabled_qwen_huggingface_assets,
)


def _get_huggingface_assets():
    """Return HuggingFace assets for the current Qwen runtime plan."""
    from app.core.device import has_gpu, get_vram_gb

    hf_assets = get_enabled_qwen_huggingface_assets()
    if not hf_assets:
        print("Qwen3-ASR is not enabled for the current deployment plan, skipping HuggingFace model download")
        return []

    if has_gpu():
        print(f"VRAM/RAM {get_vram_gb():.1f}GB, loading Qwen models required by the current runtime plan")
    else:
        print("CPU environment: loading Qwen models required by the current runtime plan (including forced aligner)")
    return hf_assets

def _get_cache_path(model_id: str, source: str = "modelscope") -> Path:
    """Get the local cache path for a model."""
    if source == "huggingface":
        # HF cache format: ~/.cache/huggingface/hub/models--{org}--{model}/
        cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
        org, model = model_id.split("/", 1)
        model_path = cache_dir / f"models--{org}--{model}"
    else:
        cache_dir = Path.home() / ".cache" / "modelscope"
        model_path = cache_dir / "hub" / "models" / model_id
    return model_path


def check_model_exists(model_id: str, source: str = "modelscope") -> tuple[bool, str]:
    """Check whether a model already exists in the local cache."""
    try:
        model_path = _get_cache_path(model_id, source)

        if model_path.exists() and model_path.is_dir():
            if any(model_path.iterdir()):
                return True, str(model_path)
    except Exception:
        pass

    return False, ""


def check_all_models() -> list[tuple[str, str, str, Optional[str]]]:
    """Check whether all models exist locally.

    Returns:
        List of missing models, each element is (model_id, description, source, revision)
    """
    missing = []
    ms_assets = get_download_modelscope_assets()
    hf_assets = _get_huggingface_assets()

    # Check ModelScope models
    for asset in ms_assets:
        exists, _ = check_model_exists(asset.model_id, source="modelscope")
        if not exists:
            missing.append((asset.model_id, asset.description, "modelscope", asset.revision))

    # Check HuggingFace models (HF models do not currently support specifying a revision)
    for asset in hf_assets:
        exists, _ = check_model_exists(asset.model_id, source="huggingface")
        if not exists:
            missing.append((asset.model_id, asset.description, "huggingface", None))

    return missing


def fix_camplusplus_config() -> bool:
    """Fix CAM++ configuration file by replacing model IDs with local paths (for offline environments)

    Fixes issue #15: In offline environments, CAM++ model attempts to fetch
    dependent model configs from modelscope.cn

    Returns:
        Whether the fix was applied successfully
    """
    try:
        cache_dir = Path.home() / ".cache" / "modelscope" / "hub" / "models"
        config_file = cache_dir / "iic/speech_campplus_speaker-diarization_common/configuration.json"

        if not config_file.exists():
            return False

        # Read configuration file
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)

        # Model ID -> local path mapping for replacements
        replacements = get_camplusplus_replacement_paths(str(cache_dir))

        # Check whether modifications are needed
        modified = False
        if "model" in config:
            for key in ["speaker_model", "change_locator", "vad_model"]:
                if key in config["model"]:
                    old_value = config["model"][key]
                    if old_value in replacements:
                        new_value = replacements[old_value]
                        # Check whether the local path exists
                        if Path(new_value).exists():
                            config["model"][key] = new_value
                            modified = True

        # Write back the configuration file
        if modified:
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=4, ensure_ascii=False)
            return True

        return False

    except Exception as e:
        print(f"⚠️  Failed to fix CAM++ configuration file: {e}")
        return False


def download_models(
    auto_mode: bool = False,
    export_dir: Optional[str] = None,
) -> bool:
    """Download all required models

    Args:
        auto_mode: If True, indicates automatic mode (called from start.py) with simplified output
        export_dir: If specified, export downloaded models to this directory (for offline deployment)

    Returns:
        Whether all downloads succeeded
    """
    import shutil

    # Check for missing models
    missing = check_all_models()
    ms_assets = get_download_modelscope_assets()
    hf_assets = _get_huggingface_assets()

    export_path = Path(export_dir) if export_dir else None

    if not missing:
        if not auto_mode:
            print("✅ All models already exist, no download needed")
        if not export_path:
            return True

    ms_cache_dir = Path.home() / ".cache" / "modelscope"
    hf_cache_dir = Path.home() / ".cache" / "huggingface"

    if auto_mode:
        print(f"📦 Detected {len(missing)} models to download...")
    else:
        print("=" * 60)
        print("FunASR-API Model Pre-download")
        print("=" * 60)
        print(f"ModelScope cache: {ms_cache_dir}")
        print(f"HuggingFace cache: {hf_cache_dir}")
        print(f"Models to download: {len(missing)}")
        print("=" * 60)

    failed = []
    downloaded = []

    # Download ModelScope models (Paraformer)
    ms_missing = [(mid, desc, rev) for mid, desc, src, rev in missing if src == "modelscope"]
    if ms_missing:
        if not auto_mode:
            print("\n📦 Downloading ModelScope models (Paraformer)...")
            print("-" * 60)

        for i, (model_id, desc, revision) in enumerate(ms_missing, 1):
            if not auto_mode:
                print(f"\n[{i}/{len(ms_missing)}] {desc}")
                print(f"    Model ID: {model_id}")
                if revision:
                    print(f"    Revision: {revision}")
                print(f"    📥 Downloading...", end="")

            try:
                # Pass revision parameter if specified
                if revision:
                    path = ms_snapshot_download(model_id, revision=revision)
                else:
                    path = ms_snapshot_download(model_id)
                if not auto_mode:
                    print(f" ✅ Done: {path}")
                downloaded.append((model_id, "modelscope", path))
            except Exception as e:
                if not auto_mode:
                    print(f" ❌ Failed: {e}")
                failed.append((model_id, str(e)))

    # Download HuggingFace models (Qwen3-ASR)
    hf_missing = [(mid, desc, rev) for mid, desc, src, rev in missing if src == "huggingface"]
    if hf_missing:
        if not auto_mode:
            print("\n📦 Downloading HuggingFace models (Qwen3-ASR)...")
            print("-" * 60)

        for i, (model_id, desc, _) in enumerate(hf_missing, 1):
            if not auto_mode:
                print(f"\n[{i}/{len(hf_missing)}] {desc}")
                print(f"    Model ID: {model_id}")
                print(f"    📥 Downloading...", end="")

            try:
                path = hf_snapshot_download(model_id)
                if not auto_mode:
                    print(f" ✅ Done: {path}")
                downloaded.append((model_id, "huggingface", path))
            except Exception as e:
                if not auto_mode:
                    print(f" ❌ Failed: {e}")
                failed.append((model_id, str(e)))

    # Fix CAM++ configuration file (for offline environments)
    if not auto_mode:
        print("\n🔧 Fixing CAM++ configuration file...")
    if fix_camplusplus_config():
        if not auto_mode:
            print("  ✅ CAM++ configuration fixed (available for offline use)")
    else:
        if not auto_mode:
            print("  ℹ️  No fix needed or configuration file does not exist")

    # Export: copy models to project models/ directory (matching docker-compose mount paths)
    if export_path and not failed:
        if not auto_mode:
            print(f"\n📦 Exporting models to: {export_path}")

        # models/modelscope/ and models/huggingface/ structure
        ms_target = export_path / "modelscope"
        hf_target = export_path / "huggingface"

        # Collect all models to export
        all_models = []
        for asset in ms_assets:
            all_models.append((asset.model_id, "modelscope"))
        for asset in hf_assets:
            all_models.append((asset.model_id, "huggingface"))

        exported = 0
        for model_id, source in all_models:
            cache_path = _get_cache_path(model_id, source)
            if cache_path.exists():
                # Compute relative path, preserving original structure
                if source == "modelscope":
                    rel_path = cache_path.relative_to(Path.home() / ".cache" / "modelscope")
                    target_dir = ms_target / rel_path
                else:
                    rel_path = cache_path.relative_to(Path.home() / ".cache" / "huggingface" / "hub")
                    target_dir = hf_target / "hub" / rel_path

                target_dir.parent.mkdir(parents=True, exist_ok=True)
                if not auto_mode:
                    print(f"  📂 {model_id}", end="")
                try:
                    shutil.copytree(cache_path, target_dir, dirs_exist_ok=True)
                    exported += 1
                    if not auto_mode:
                        print(" ✅")
                except Exception as e:
                    if not auto_mode:
                        print(f" ❌ {e}")

        if not auto_mode:
            print(f"\n✅ Exported {exported} models to models/")

    if not auto_mode:
        print("\n" + "=" * 60)
        print("📊 Download summary:")
        print(f"  ✅ Downloaded: {len(downloaded)}")
        print(f"  ❌ Failed: {len(failed)}")
        print("=" * 60)

        if failed:
            print(f"\nFailed models:")
            for model_id, err in failed:
                print(f"  - {model_id}: {err}")
            return False
        else:
            print("\n✅ All models are ready!")
            print("=" * 60)

    return len(failed) == 0


def main() -> int:
    """CLI entrypoint for model download and export."""
    parser = argparse.ArgumentParser(description="Download or export FunASR-API models")
    parser.add_argument(
        "--export-dir",
        default=None,
        help="Optional export directory for offline deployment packaging",
    )
    parser.add_argument(
        "--auto-mode",
        action="store_true",
        help="Reduce output for startup/bootstrap usage",
    )
    args = parser.parse_args()

    success = download_models(
        auto_mode=args.auto_mode,
        export_dir=args.export_dir,
    )
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
