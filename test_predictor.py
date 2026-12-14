"""Automated regression tests for HousePrice AI prediction contract."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import (
    ROOT_DIR,
    check_logical_consistency,
    compute_frame_fingerprint,
    load_artifacts,
    predict_with_components,
)


class TestHousePricePredictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.metadata, cls.ridge, cls.xgb = load_artifacts(ROOT_DIR)
        cls.example_df = pd.read_csv(ROOT_DIR / "data" / "example.csv")

    def test_example_prediction_matches_baseline(self) -> None:
        hybrid, ridge_p, xgb_p = predict_with_components(
            self.example_df, self.metadata, self.ridge, self.xgb
        )
        self.assertEqual(len(hybrid), 1)
        self.assertAlmostEqual(float(hybrid[0]), 143653.95343096, places=4)
        self.assertAlmostEqual(float(ridge_p[0]), 144801.64138990, places=4)
        self.assertAlmostEqual(float(xgb_p[0]), 142888.82812500, places=4)
        expected_blend = (
            self.metadata["ridge_weight"] * ridge_p[0]
            + self.metadata["xgb_weight"] * xgb_p[0]
        )
        self.assertAlmostEqual(float(hybrid[0]), float(expected_blend), places=6)

    def test_batch_ordering_and_extra_columns(self) -> None:
        row0 = self.example_df.copy()
        row1 = self.example_df.copy()
        row1.loc[0, "GrLivArea"] = 2200
        row1.loc[0, "OverallQual"] = 8
        row2 = self.example_df.copy()
        batch = pd.concat([row0, row1, row2], ignore_index=True)
        batch["ExtraIgnoredCol"] = ["a", "b", "c"]

        hybrid, _, _ = predict_with_components(batch, self.metadata, self.ridge, self.xgb)
        self.assertEqual(len(hybrid), 3)
        self.assertAlmostEqual(float(hybrid[0]), 143653.95343096, places=4)
        self.assertAlmostEqual(float(hybrid[2]), 143653.95343096, places=4)
        self.assertGreater(float(hybrid[1]), float(hybrid[0]))

    def test_missing_column_raises(self) -> None:
        bad_df = self.example_df.drop(columns=["LotArea"])
        with self.assertRaises(ValueError) as ctx:
            predict_with_components(bad_df, self.metadata, self.ridge, self.xgb)
        self.assertIn("LotArea", str(ctx.exception))

    def test_empty_dataframe_raises(self) -> None:
        empty_df = self.example_df.iloc[0:0].copy()
        with self.assertRaises(ValueError):
            predict_with_components(empty_df, self.metadata, self.ridge, self.xgb)

    def test_nonnumeric_value_raises(self) -> None:
        bad_df = self.example_df.copy()
        bad_df["LotArea"] = bad_df["LotArea"].astype(object)
        bad_df.loc[0, "LotArea"] = "bukan_angka"
        with self.assertRaises(ValueError) as ctx:
            predict_with_components(bad_df, self.metadata, self.ridge, self.xgb)
        self.assertIn("LotArea", str(ctx.exception))

    def test_infinite_value_raises(self) -> None:
        bad_df = self.example_df.copy()
        bad_df["GrLivArea"] = bad_df["GrLivArea"].astype(float)
        bad_df.loc[0, "GrLivArea"] = np.inf
        with self.assertRaises(ValueError) as ctx:
            predict_with_components(bad_df, self.metadata, self.ridge, self.xgb)
        self.assertIn("GrLivArea", str(ctx.exception))

    def test_logical_consistency_checks(self) -> None:
        self.assertEqual(check_logical_consistency(self.example_df), [])
        bad_df = self.example_df.copy()
        bad_df.loc[0, "LotArea"] = -100
        bad_df.loc[0, "YearRemodAdd"] = 1940
        bad_df.loc[0, "GarageCars"] = 0
        warnings = check_logical_consistency(bad_df)
        self.assertGreaterEqual(len(warnings), 3)

    def test_fingerprint_changes_on_edit(self) -> None:
        fp1 = compute_frame_fingerprint(self.example_df)
        edited = self.example_df.copy()
        edited.loc[0, "OverallQual"] = 9
        fp2 = compute_frame_fingerprint(edited)
        self.assertNotEqual(fp1, fp2)


if __name__ == "__main__":
    unittest.main()
