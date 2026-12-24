"""Download public pinned assets; never execute remote Python code."""

import json
import os
import urllib.request
from pathlib import Path

from vifactcheck.config import DATASET_ID, DATASET_REVISION, MODEL_ID, MODEL_REVISION
from vifactcheck.io import sha256, write_json

SEGMENTER_REVISION = "62bbc58fe5d113c898eae112656be97dcf50b3a0"
CHECKSUMS = {
    "dataset/train.parquet": "ff054bc61afb59e3c9aa1dd402f0eb44700a30866c75ee6c66e117517bd510e8",
    "dataset/dev.parquet": "16b6d8b244ec07be1a6d80fcb389486c2f26e5c10cdc66f6cab72bd159920454",
    "dataset/test.parquet": "d797eb5a3797f12c052d4c8dbdda0b9cf7174f3dfce91050f95354b044816214",
    "phobert/config.json": "71df79a67a65b1ee472938d0dff77297c0d77e20fef1af41e0013b1d384efb0d",
    "phobert/vocab.txt": "dffd7543c401fb6567253ae7c3313004532c33d062525250049c616544bad777",
    "phobert/bpe.codes": "9dfe53fb8abbddd3387da99641c36e00bee757a3679aad9cf0a7cdc4b30f6ef8",
    "phobert/pytorch_model.bin": "a0b0f0912c710147fbaac015b0a4011216a0061a56c03b840b639e40d3bb49cc",
    "vncorenlp/VnCoreNLP-1.2.jar": "9e2811cdbc2ddfc71d04be5dc36e185c88dcd1ad4d5d69e4ff2e1369dccf7793",
    "vncorenlp/models/wordsegmenter/vi-vocab": "0a47c5b55bbce163029d37730a67b9479740388695c29c106c112b815613eaa5",
    "vncorenlp/models/wordsegmenter/wordsegmenter.rdr": "9e62f96bd93e37a24f364238e8d8ae986fa5dad6dbc9f4eae622ab3651b7fa06",
}


def download(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + ".part")
        print(f"Downloading {destination.name}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
            while block := response.read(1024 * 1024):
                stream.write(block)
        os.replace(temporary, destination)


def asset_urls():
    """Return immutable download locations for the reference experiment."""
    urls = {}
    for path in CHECKSUMS:
        folder, name = path.split("/", 1)
        if folder == "dataset":
            split = Path(name).stem
            url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}/data/{split}-00000-of-00001.parquet"
        elif folder == "phobert":
            url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{name}"
        else:
            url = (
                f"https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/{SEGMENTER_REVISION}/{name}"
            )
        urls[path] = url
    return urls


def ensure_file(cache, path, url, offline=False):
    target = Path(cache) / path
    expected = CHECKSUMS[path]
    if not target.is_file() or sha256(target) != expected:
        if offline:
            raise ValueError(f"Cached asset missing or checksum mismatch: {path}")
        # Preserve the previous file if a transfer fails or its contents differ.
        replacement = target.with_name(target.name + ".download")
        download(url, replacement)
        if sha256(replacement) != expected:
            replacement.unlink()
            raise ValueError(f"Downloaded asset differs from its pinned checksum: {path}")
        os.replace(replacement, target)
    return {"path": path, "url": url, "sha256": expected, "bytes": target.stat().st_size}


def ensure_segmenter(cache=".cache"):
    """Fetch only the Java segmenter for preprocessing integration tests."""
    for path, url in asset_urls().items():
        if path.startswith("vncorenlp/"):
            ensure_file(cache, path, url)


def ensure_assets(cache=".cache", offline=False):
    manifest_path = Path(cache) / "assets.json"
    if offline and not manifest_path.exists():
        raise FileNotFoundError("Offline setup needs a completed assets.json manifest")
    entries = [ensure_file(cache, path, url, offline) for path, url in asset_urls().items()]
    manifest = {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "segmenter_revision": SEGMENTER_REVISION,
        "files": entries,
    }
    if offline:
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Cached manifest differs from the pinned experiment")
    else:
        write_json(manifest_path, manifest)
    return manifest
