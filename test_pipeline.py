"""
test_pipeline.py
----------------
Automated unit test suite verifying end-to-end prediction and submission compliance.
"""

import unittest
from pathlib import Path
import pandas as pd
from m5_final.predict import predict, CLASSES


class TestMILK10kPipeline(unittest.TestCase):

    def test_predict_format(self):
        root = Path(__file__).resolve().parent
        sample_img = root / "data" / "milk10k" / "images" / "ISIC_0089407.jpg"

        if not sample_img.exists():
            imgs = list((root / "data" / "milk10k" / "images").rglob("*.jpg"))
            if not imgs:
                self.skipTest("No test image found on disk.")
            sample_img = imgs[0]

        res = predict(sample_img)
        self.assertIsInstance(res, dict)
        self.assertEqual(list(res.keys()), CLASSES)
        self.assertTrue(all(isinstance(v, float) for v in res.values()))
        self.assertTrue(all(0.0 <= v <= 1.0 for v in res.values()))
        self.assertAlmostEqual(sum(res.values()), 1.0, places=3)

    def test_submission_assertions(self):
        root = Path(__file__).resolve().parent
        sub_path = root / "m5_final" / "submission.csv"

        if not sub_path.exists():
            self.skipTest("submission.csv not yet generated.")

        sub = pd.read_csv(sub_path)
        self.assertEqual(list(sub.columns), ["lesion_id"] + CLASSES)
        self.assertEqual(len(sub), 479)
        self.assertTrue(sub["lesion_id"].is_unique)
        self.assertEqual(sub[CLASSES].isna().sum().sum(), 0)
        self.assertTrue(((sub[CLASSES] >= 0.0) & (sub[CLASSES] <= 1.0)).all().all())


if __name__ == "__main__":
    unittest.main()