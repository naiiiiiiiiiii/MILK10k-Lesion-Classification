"""
test_final_helpers.py
----------------------
Helper routines to test data preprocessing integrity and label mappings.
"""

import json
from pathlib import Path

CLASSES = [
    "AKIEC", "BCC", "BEN_OTH", "BKL", "DF",
    "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"
]


def verify_label_maps():
    root = Path(__file__).resolve().parent
    map_path = root / "label_map.json"
    if map_path.exists():
        with open(map_path) as f:
            lm = json.load(f)
        assert len(lm) == 11
        assert list(lm.values()) == CLASSES
        print("label_map.json validated successfully.")


if __name__ == "__main__":
    verify_label_maps()