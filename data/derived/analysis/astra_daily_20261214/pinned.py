"""Verify exactly the Pine edition that produced the saved v3 trade list."""

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from market import A, HERE, ROOT
from gbrc import manifest

VERSION = "e7e398a9551cfed52eb976d5a345aad15d2fbac6"
PINE = A / "raw_rescan_20261211/pine/soxs_rest_and_go_v3.pine"
PROOF = HERE / "current_manifest.json"


def verify_v3():
    """Only the versioned Pine source is read from its commit. Check all 11 hashes."""
    obj = json.loads(PROOF.read_bytes())
    combined = "\n".join(f"{x['path']} {x['sha256']}" for x in obj["files"])
    if hashlib.sha256(combined.encode()).hexdigest() != obj["combined_sha256"] or (
        len(obj["files"]) != 11
        or obj["combined_sha256"]
        != "ffa5862c859d1f11095288aba155f35cfac885d5587b1b01af220883ce7d16e3"
    ):
        raise manifest.ManifestMismatch("v3 comparison input list changed")
    with tempfile.TemporaryDirectory(prefix="astra-v3-") as tmp:
        staging = Path(tmp).resolve()
        if staging.is_relative_to(ROOT):
            raise ValueError("Use a temporary folder outside the checkout")
        for item in obj["files"]:
            path = Path(item["path"])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(path)
            original = ROOT / path
            target = staging / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if original == PINE and (
                not original.is_file()
                or hashlib.sha256(original.read_bytes()).hexdigest() != item["sha256"]
            ):
                content = subprocess.check_output(
                    ["git", "cat-file", "blob", VERSION + ":" + path.as_posix()], cwd=ROOT
                )
            else:
                content = original.read_bytes()
            target.write_bytes(content)
        return manifest.verify(PROOF, staging)
