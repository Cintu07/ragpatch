"""upload grouped circuits to a huggingface model repo.

the mib example repo lays circuits out as importances/json with one
folder per task and model pair inside it. this script mirrors that
layout under the signed in namespace by default. run the login flow
first and the upload uses the stored token. nothing secret enters
this repo because the token lives in the user cache outside it.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# the leaderboard validator only accepts these task and model pairs.
# mcqa on gpt2 is measured in the github repo but is not a valid pair.
VALID_COMBOS = {"ioi_gpt2", "ioi_qwen2.5", "mcqa_qwen2.5"}

README_TEXT = """ragpatch circuits

eap ig circuits from the folded engine in the ragpatch repo.
grouped batches by token length. ig steps folded into the batch axis.
cells included here are ioi on gpt2 small, ioi on qwen2.5 0.5b, and
mcqa on qwen2.5 0.5b. each cell used 100 train examples at batch size
five with five ig steps. timing and parity tables live in the github
repo under docs/results.md. code lives at
https://github.com/Cintu07/ragpatch
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-id", default=None, help="defaults to username/ragpatch-circuits")
    p.add_argument(
        "--folder",
        default=str(REPO_ROOT / "results" / "bench_circuits" / "folded_grouped"),
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    from huggingface_hub import HfApi, whoami

    username = whoami()["name"]
    repo_id = args.repo_id or f"{username}/ragpatch-circuits"
    folder = Path(args.folder)
    files = sorted(f for f in folder.rglob("importances.json") if f.parent.name in VALID_COMBOS)
    if not files:
        raise SystemExit(f"no importances.json files under {folder}")
    for f in files:
        print(f.relative_to(folder))

    if args.dry_run:
        print(f"would upload {len(files)} files to {repo_id} under importances/json")
        return

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    for combo in sorted(VALID_COMBOS):
        api.upload_folder(
            folder_path=str(folder / combo),
            repo_id=repo_id,
            repo_type="model",
            path_in_repo=f"importances/json/{combo}",
        )
    api.upload_file(
        path_or_fileobj=io.BytesIO(README_TEXT.encode("utf-8")),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"uploaded to https://huggingface.co/{repo_id}/tree/main/importances/json")


if __name__ == "__main__":
    main()
