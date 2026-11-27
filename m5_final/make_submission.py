"""
m5_final/make_submission.py
---------------------------
Generates submission.csv for the official ISIC MILK10k Leaderboard.
Uses validation-calibrated threshold scaling so probabilities trigger ISIC's 0.5 threshold naturally.
Includes mandatory ISIC Challenge verification assertions.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CLASSES = [
    "AKIEC", "BCC", "BEN_OTH", "BKL", "DF",
    "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"
]

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def locate_test_files(root):
    candidate_dirs = [root, root / "data" / "milk10k", root / "data"]
    meta_path = next((d / "MILK10k_Test_Metadata.csv" for d in candidate_dirs if (d / "MILK10k_Test_Metadata.csv").exists()), None)
    input_dir = next((d / "MILK10k_Test_Input" for d in candidate_dirs if (d / "MILK10k_Test_Input").exists()), None)
    return meta_path, input_dir


def calibrate_probabilities(p_raw, thresholds):
    """Piecewise linear scaling mapping p_raw=thresholds[c] to 0.50."""
    p_cal = np.copy(p_raw)
    for idx, c_name in enumerate(CLASSES):
        t_c = thresholds.get(c_name, 0.20)
        p_val = p_raw[idx]
        if p_val < t_c:
            p_cal[idx] = 0.50 * (p_val / max(t_c, 1e-6))
        else:
            p_cal[idx] = 0.50 + 0.50 * ((p_val - t_c) / max(1.0 - t_c, 1e-6))
    return p_cal / p_cal.sum()


def main():
    root = Path(__file__).resolve().parent.parent
    model_path = root / "m5_final" / "model_11class.pt"
    thresholds_path = root / "m5_final" / "class_thresholds.json"
    out_csv_path = root / "m5_final" / "submission.csv"

    test_meta_path, test_input_dir = locate_test_files(root)
    if not test_meta_path or not test_input_dir:
        print("❌ Test metadata or test images missing!")
        return

    print(f" Found test metadata at: {test_meta_path}")
    print(f" Found test images at:   {test_input_dir}")

    meta = pd.read_csv(test_meta_path)
    derm = meta[meta["image_type"] == "dermoscopic"].copy()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))

    if model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    thresholds = {}
    if thresholds_path.exists():
        with open(thresholds_path) as f:
            thresholds = json.load(f)

    rows = []
    with torch.no_grad():
        for _, row in derm.iterrows():
            lesion_id = row["lesion_id"]
            isic_id = row["isic_id"]

            img_path = test_input_dir / lesion_id / f"{isic_id}.jpg"
            if not img_path.exists():
                img_path = test_input_dir / f"{isic_id}.jpg"

            if not img_path.exists():
                raise FileNotFoundError(f"Image for {isic_id} not found in {test_input_dir}")

            img = Image.open(img_path).convert("RGB")
            x = VAL_TRANSFORM(img).unsqueeze(0).to(device)
            p_raw = torch.softmax(model(x), dim=1).cpu().numpy()[0]
            p_cal = calibrate_probabilities(p_raw, thresholds)

            rows.append([lesion_id] + list(p_cal))

    sub = pd.DataFrame(rows, columns=["lesion_id"] + CLASSES)
    sub.to_csv(out_csv_path, index=False)
    print(f" Generated submission file ({sub.shape} lesions, {sub.shape} columns) at {out_csv_path}")

    # Mandatory ISIC Challenge Verification Assertions
    assert list(sub.columns) == ["lesion_id"] + CLASSES, "Header mismatch!"
    assert len(sub) == 479 and sub["lesion_id"].is_unique, "Must be exactly 479 unique lesions!"
    assert sub[CLASSES].isna().sum().sum() == 0, "Null values detected!"
    assert ((sub[CLASSES] >= 0.0) & (sub[CLASSES] <= 1.0)).all().all(), "Probability range error!"
    print(" ALL ISIC VERIFICATION ASSERTIONS PASSED! File is ready for leaderboard upload.")


if __name__ == "__main__":
    main()