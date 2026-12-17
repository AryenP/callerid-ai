"""Publish one run to the Hugging Face Hub: a model repo (ONNX export, sidecar, checkpoint, model card) and the demo
Space (``space/`` plus the torch-free part of the package it imports).

    python scripts/publish_hf.py --run r4_wavlm_asv5_tel                  # dry run: lists what would be uploaded
    python scripts/publish_hf.py --run r4_wavlm_asv5_tel --stage /tmp/sp  # also writes the Space bundle locally
    python scripts/publish_hf.py --run r4_wavlm_asv5_tel --push           # creates private repos and uploads

Nothing leaves the machine without ``--push``. The token is read only by ``huggingface_hub.get_token`` (the
``HF_TOKEN`` environment variable, then the cached ``hf auth login``); there is no token flag and it is never printed.
New repos are private unless ``--public``; an existing repo keeps its visibility. ``--push`` refuses a model card
that still has PENDING placeholders unless ``--allow-pending``.

The Space gets a copy of the package modules it imports (``SPACE_MODULES``) rather than a ``pip install`` of the
repo: those modules need only NumPy, SciPy and ONNX Runtime, the copy is taken from the same commit as the export, and
the Space builds without network access to GitHub or a torch install. It scores with the serving ``OnnxRunner``
itself; ``tests/test_space.py`` imports every listed module from a staged bundle and fails if torch is loaded.
``model.json`` in the Space pins the model repo commit this run uploaded, so a later model push cannot change what an
existing Space serves.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "AryenP/callerid-ai"  # the model repo and the Space may share a name: they are different repo types
SPACE_FILES = ("app.py", "README.md", "requirements.txt", "packages.txt")
SPACE_MODULES = (
    "callerid/__init__.py",
    "callerid/serve/__init__.py",
    "callerid/serve/model_runner.py",
    "callerid/serve/onnx_runner.py",
    "callerid/serve/sidecar.py",
    "callerid/aug/__init__.py",
    "callerid/aug/ffmpeg_codecs.py",
    "callerid/aug/g711.py",
    "callerid/aug/packet_loss.py",
    "callerid/aug/rawboost.py",
    "callerid/aug/telephony.py",
)
SPACE_LEGAL = ("LICENSE", "NOTICE")


@dataclass(frozen=True)
class Item:
    """One file of a repo: ``source`` is a local path or the bytes to write."""

    path_in_repo: str
    source: Path | bytes

    @property
    def exists(self) -> bool:
        return isinstance(self.source, bytes) or self.source.is_file()

    @property
    def size(self) -> int:
        if isinstance(self.source, bytes):
            return len(self.source)
        return self.source.stat().st_size if self.source.is_file() else 0


def model_items(run: str, onnx: Path, checkpoint: Path | None, card: Path, int8: bool) -> list[Item]:
    """The model repo: the card as README.md, ``onnx/<run>.onnx`` (and int8) with sidecars, ``checkpoint/``."""
    items = [Item("README.md", card), Item(f"onnx/{run}.onnx", onnx),
             Item(f"onnx/{run}.onnx.json", Path(f"{onnx}.json"))]
    if int8:
        q = onnx.with_suffix(".int8.onnx")
        items += [Item(f"onnx/{run}.int8.onnx", q), Item(f"onnx/{run}.int8.onnx.json", Path(f"{q}.json"))]
    if checkpoint is not None:
        items += [Item(f"checkpoint/{checkpoint.name}", checkpoint),
                  Item(f"checkpoint/{checkpoint.name}.calib.json", Path(f"{checkpoint}.calib.json"))]
    return items


def space_readme(text: str, model_repo: str) -> str:
    """The Space README with its ``models:`` front-matter entry set to ``model_repo`` (links the two on the Hub)."""
    out, n = re.subn(r"(?m)^models:\n(?:  - .*\n)+", f"models:\n  - {model_repo}\n", text, count=1)
    if n != 1:
        raise ValueError("space/README.md front matter has no `models:` list to point at the model repo")
    return out


def space_items(root: Path, model_repo: str, onnx_in_repo: str, revision: str) -> list[Item]:
    """The Space bundle: ``space/`` files, the package modules ``app.py`` imports, the licence, and ``model.json``."""
    items = [Item(name, root / "space" / name) for name in SPACE_FILES if name != "README.md"]
    items.append(Item("README.md", space_readme((root / "space" / "README.md").read_text(), model_repo).encode()))
    items += [Item(rel, root / rel) for rel in SPACE_MODULES + SPACE_LEGAL]
    pin = {"repo_id": model_repo, "filename": onnx_in_repo, "revision": revision}
    items.append(Item("model.json", (json.dumps(pin, indent=2) + "\n").encode()))
    return items


def materialise(items: list[Item], dest: Path) -> None:
    """Write ``items`` under ``dest``, e.g. to run the staged Space locally exactly as the Hub will."""
    for item in items:
        out = dest / item.path_in_repo
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(item.source if isinstance(item.source, bytes) else item.source.read_bytes())


def describe(title: str, items: list[Item]) -> list[str]:
    """Print the plan for one repo; returns the paths that are missing locally."""
    print(f"{title}: {len(items)} files, {sum(i.size for i in items) / 1e6:.1f} MB")
    missing = []
    for item in items:
        src = "(generated)" if isinstance(item.source, bytes) else str(item.source)
        flag = "" if item.exists else "   MISSING"
        print(f"  {item.path_in_repo:<44} {item.size / 1e6:>9.2f} MB  {src}{flag}")
        if not item.exists:
            missing.append(item.path_in_repo)
    return missing


def push(items: list[Item], repo_id: str, repo_type: str, private: bool, message: str) -> str:
    """Create the repo if needed and upload ``items`` as one commit; returns the commit hash."""
    from huggingface_hub import CommitOperationAdd, HfApi, get_token

    token = get_token()  # HF_TOKEN, then the cached login; never printed
    if not token:
        raise SystemExit("no Hugging Face token: set HF_TOKEN or run `hf auth login`")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True,
                    **({"space_sdk": "gradio"} if repo_type == "space" else {}))
    ops = [CommitOperationAdd(i.path_in_repo, i.source if isinstance(i.source, bytes) else str(i.source))
           for i in items]
    info = api.create_commit(repo_id, ops, commit_message=message, repo_type=repo_type)
    print(f"pushed {repo_type} {repo_id} @ {info.oid[:8]}: {info.commit_url}")
    return info.oid


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run", default="r4_wavlm_asv5_tel")
    p.add_argument("--onnx", type=Path, help="fp32 export (default export/<run>.onnx); its sidecar travels with it")
    p.add_argument("--checkpoint", type=Path, help="default checkpoints/<run>/best.pt")
    p.add_argument("--no-checkpoint", action="store_true", help="upload the ONNX export only")
    p.add_argument("--int8", action="store_true", help="also upload <onnx stem>.int8.onnx and its sidecar")
    p.add_argument("--card", type=Path, default=ROOT / "MODEL_CARD.md")
    p.add_argument("--model-repo", default=DEFAULT_REPO)
    p.add_argument("--space-repo", default=DEFAULT_REPO)
    p.add_argument("--stage", type=Path, help="write the Space bundle to this directory")
    p.add_argument("--push", action="store_true", help="upload; without it this is a dry run")
    p.add_argument("--public", action="store_true", help="create new repos public (default private)")
    p.add_argument("--allow-pending", action="store_true", help="push a model card that still says PENDING")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    onnx = (args.onnx or ROOT / "export" / f"{args.run}.onnx").resolve()
    checkpoint = None if args.no_checkpoint else (args.checkpoint or ROOT / "checkpoints" / args.run / "best.pt")
    onnx_in_repo = f"onnx/{args.run}.onnx"
    model = model_items(args.run, onnx, checkpoint, args.card, args.int8)
    space = space_items(ROOT, args.model_repo, onnx_in_repo, "main")

    print(("PUSH" if args.push else "DRY RUN (add --push to upload)") +
          f", new repos {'public' if args.public else 'private'}\n")
    missing = describe(f"model {args.model_repo}", model) + describe(f"\nspace {args.space_repo}", space)
    print("\nmodel.json revision: " + ("the model commit made by this push" if args.push else "main (dry run)"))
    pending = args.card.is_file() and "PENDING" in args.card.read_text()
    if pending:
        print(f"{args.card.name} still has PENDING placeholders" + ("" if args.allow_pending else
                                                                    "; --push will refuse without --allow-pending"))
    if args.stage:
        materialise(space, args.stage)
        print(f"staged the Space bundle in {args.stage}")
    if missing:
        print(f"\n{len(missing)} file(s) missing: {', '.join(missing)}", file=sys.stderr)
        return 1
    if not args.push:
        return 0
    if pending and not args.allow_pending:
        print("refusing to publish a model card with PENDING placeholders", file=sys.stderr)
        return 1

    sidecar = json.loads(Path(f"{onnx}.json").read_text())
    sha = str(sidecar.get("git_sha", "unknown"))[:8]
    revision = push(model, args.model_repo, "model", not args.public, f"{args.run} @ {sha}: ONNX export and card")
    push(space_items(ROOT, args.model_repo, onnx_in_repo, revision), args.space_repo, "space", not args.public,
         f"Demo for {args.run} @ {sha}, model revision {revision[:8]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
