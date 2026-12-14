"""Identity of the locally verified v1 release, for display after prediction.

These constants never enter the forecaster. Keeping them in the package makes
comparison available on installations without the repository's evidence files.
"""
from __future__ import annotations

ORIGINAL = {
    "model_sha256": "e59fc2ca15aaec2eb96db21160fdb7e058e64975764963d48fb1f6fd7e1012e9",
    "evaluation_sha256": "3e65f061b7c4d98dba9cf96ee0369708a44061faada7fa9ff1dfee12dfe1cedd",
    "train_sha256": "9b238fa35beaabab40c16651a5ca3f4486f2d20bfb4b074383d745b681d773aa",
    "data_sha256": "cf5443f8566b022395538cfc426760e26a509395b46d4bfd3502fab2493ee67d",
    "predictions_sha256": "d06e0e995aab3affd0d6920d23072775d70aca2bc2dd37f60e2820ead8a0a914",
    "fit_sha256": "1d0a4a70f70154f5d0c81ab26def028b11b0da35c721926da28acd2ba51abee8",
}
_NAMES = {
    "model_sha256": "model source", "evaluation_sha256": "evaluation source",
    "train_sha256": "training history", "data_sha256": "evaluation history",
    "predictions_sha256": "test rows", "fit_sha256": "fitted parameters",
}


def compare(report: dict, digest: str) -> dict:
    """Identify changed inputs or outputs, including cross-platform rounding."""
    current = {**report, "fit_sha256": digest}
    different = [k for k, expected in ORIGINAL.items() if current.get(k) != expected]
    message = None
    if different:
        parts = ", ".join(_NAMES[k] for k in different)
        message = (f"This rebuild differs from the original Tide v1 release ({parts}). "
                   "These scores describe the local build. Check for exchange revisions or numerical differences.")
    return {"matches": not different, "different": different, "notice": message}
