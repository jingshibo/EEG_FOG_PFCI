"""Small shared helpers and public constant re-exports."""
from __future__ import annotations

import hashlib

from config import BANDS, EEG_CHANNELS, PFCI_COMPONENTS, ROIS

__all__ = ["BANDS", "EEG_CHANNELS", "PFCI_COMPONENTS", "ROIS", "stable_seed"]


def stable_seed(*parts: object) -> int:
    """Return a reproducible integer seed from stable text parts."""
    text = "|".join(str(part) for part in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16) % (2**32)
