"""CPU tests with fabricated tensors. No clinical inputs are needed."""

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torchio as tio

from scripts import data
from scripts import pretrain_supcon as p
from scripts.models import build_model


def config(mode, *args):
    with patch("sys.argv", ["pretrain", "--input", mode, *args]):
        return p.build_config(p.parse_args())


class PretrainTests(unittest.TestCase):
    def test_four_modes_retain_padding_and_channel_count(self):
        expected = {
            "spect": ("spect", 1, "torchio-default"),
            "zscore_clipped": ("zscore", 1, "torchio-default"),
            "zscore_unclipped": ("zscore_noclip", 1, "zero"),
            "spect_zscore_clipped": ("spect_zscore", 2, "zero"),
        }
        for name, value in expected.items():
            cfg = config(name)
            self.assertEqual(tuple(cfg[key] for key in ("input", "in_channels", "padding")), value)
            transform = p.make_train_transform(cfg["padding"])
            self.assertIsInstance(transform.transforms[1], tio.RandomElasticDeformation)
            self.assertEqual(isinstance(transform.transforms[1], p.ZeroFillRandomElasticDeformation),
                             cfg["padding"] == "zero")

    def test_clip_is_in_the_input_not_the_loader_and_channels_are_ordered(self):
        shape = (3, 3, 3)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            streams = {"scan.raw": 4, "clipped.raw": 0, "unclipped.raw": -2}
            for filename, value in streams.items():
                np.full(shape, value, dtype="<f4").tofile(root / filename)
            table = root / "cl_train.csv"
            with table.open("w", newline="") as stream:
                csv.writer(stream).writerows([["label", "path", "zscore_path"],
                                              ["AD", "scan.raw", "clipped.raw"]])
            noclip = root / "unclipped.csv"
            with noclip.open("w", newline="") as stream:
                csv.writer(stream).writerows([["path", "zscore_noclip_path"],
                                              ["scan.raw", "unclipped.raw"]])
            with patch.object(data, "IMAGE_SHAPE", shape), patch.object(data, "_NBYTES", 108), \
                    patch.object(p, "IMAGE_SHAPE", shape):
                both_cfg = config("spect_zscore_clipped", "--data-dir", str(root))
                both, labels, _ = p.load_input(table, both_cfg, verbose=False)
                self.assertEqual(labels.tolist(), ["ad"])
                self.assertEqual(both.shape, (1, 2, *shape))
                self.assertTrue(np.all(both[:, 0] == 4))
                self.assertTrue(np.all(both[:, 1] == 0))
                nc_cfg = config("zscore_unclipped", "--data-dir", str(root), "--noclip-csv", str(noclip))
                signed, _, _ = p.load_input(table, nc_cfg, verbose=False)
                self.assertTrue(np.all(signed == -2))

    def test_heterogeneous_class_pairs_only_each_scan_with_its_own_view(self):
        torch.manual_seed(42)
        one = torch.randn(6, 8, requires_grad=True)
        y = torch.tensor([0, 0, 1, 1, 1, 1])
        sids = torch.tensor([0, 0, 1, 1, 2, 2])
        loss, info = p.AsymmetricSupConLoss(0.07, 1)(one, y, sids)
        self.assertEqual(info["positive"], 1.0)
        loss.backward()
        self.assertTrue(torch.isfinite(one.grad).all())

    def test_model_returns_512d_features_and_128d_projections(self):
        torch.set_num_threads(2)
        model = build_model(in_channels=2).eval()
        images = torch.randn(2, 2, 16, 16, 16)
        with torch.inference_mode():
            self.assertEqual(model.encoder(images).shape, (2, 512))
            output = model(images)
        self.assertEqual(output.shape, (2, 128))
        torch.testing.assert_close(output.norm(dim=1), torch.ones(2))

    def test_public_cli_rejects_unsplit_downstream_as_training_input(self):
        with self.assertRaisesRegex(ValueError, "held-out or unsplit"):
            config("spect", "--train-csv", "downstream_pool.csv")


if __name__ == "__main__":
    unittest.main()
