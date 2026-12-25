#!/usr/bin/env python3
"""Download weights to the fixed paths used by STDec evaluation."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from stdec_paths import CHECKPOINT_REPOS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*CHECKPOINT_REPOS, "all"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    selected = CHECKPOINT_REPOS if args.model == "all" else [args.model]
    for model in selected:
        for repo_id, path in CHECKPOINT_REPOS[model]:
            print(f"{repo_id} -> {path}", flush=True)
            if not args.dry_run:
                from huggingface_hub import snapshot_download
                snapshot_download(repo_id=repo_id, local_dir=path)


if __name__ == "__main__":
    main()
