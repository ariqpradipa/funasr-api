# -*- coding: utf-8 -*-
"""Shared bootstrap helpers for process startup."""

from __future__ import annotations

import sys


def ensure_models_downloaded(interactive: bool) -> bool:
    """Ensure declared deployment models already exist locally."""
    try:
        from app.utils.download_models import check_all_models

        missing = check_all_models()
        if not missing:
            return True

        print(f"\n⚠️  {len(missing)} model(s) not downloaded")
        for model_id, *_ in missing:
            print(f"  - {model_id}")

        print(
            "\nHF_HUB_LOCAL_FILES_ONLY=1 is enabled by default; models will not be auto-downloaded at startup."
        )
        if interactive:
            print("Please prepare models first by running:")
            print("  ./scripts/prepare-models.sh")
            print("or:")
            print("  uv run python -m app.utils.download_models")
        else:
            print("Pre-download model cache before starting in non-interactive mode.")
            print("Recommended command: uv run python -m app.utils.download_models")
        return False
    except Exception as exc:
        print(f"⚠️  Model check failed: {exc}")
        return False


def run_cli_preflight() -> bool:
    """Preflight checks for the CLI entrypoint."""
    return ensure_models_downloaded(interactive=sys.stdin.isatty())
