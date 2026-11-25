import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

from utils.wandb_logger import log_wandb_metrics
from utils.setup_logger import init_wandb


class FakeRun:
    def __init__(self):
        self.history = []
        self.summary = {}
        self.definitions = []

    def log(self, values):
        self.history.append(dict(values))

    def define_metric(self, *args, **kwargs):
        self.definitions.append((args, kwargs))


class WandbLoggingTests(unittest.TestCase):
    def test_metrics_and_class_names(self):
        run = FakeRun()
        log_wandb_metrics(run, "val", {"AP50": 0.5, "per_class_ap": {"traffic light": 0.7}, "undefined": -1, "nan": float("nan")})
        self.assertEqual(run.summary, {"val_AP50": 0.5, "val_per_class_ap_traffic_light": 0.7})
        log_wandb_metrics(run, "test", {"classes": [2], "per_class_ap": [0.8]}, class_names=["a", "b"])
        self.assertEqual(run.summary["test_per_class_ap_2_b"], 0.8)
        log_wandb_metrics(run, "val", {"per_class_iou": [0.9, 0.4]}, class_names=["background", "cat"])
        self.assertEqual(run.summary["val_per_class_iou_0_background"], 0.9)
        self.assertEqual(run.summary["val_per_class_iou_1_cat"], 0.4)
        log_wandb_metrics(None, "val", {"AP50": 1})

    def test_search_does_not_overwrite_best(self):
        run = FakeRun()
        log_wandb_metrics(run, "search", {"top_p": 0.9, "mean_iou": 0.1}, summary=False)
        self.assertEqual(run.summary, {})
        log_wandb_metrics(run, "val", {"top_p": 0.2, "mean_iou": 0.7})
        self.assertEqual(run.summary["val_top_p"], 0.2)
        self.assertEqual(run.summary["val_mean_iou"], 0.7)

    def test_initialization_without_network(self):
        fake = FakeRun()
        init = Mock(return_value=fake)
        config = {"wandb": {"enabled": True, "project": "O2M", "entity": "test-team", "mode": "offline"}}
        info = {"id": "abc", "name": "test", "directory": "/tmp/test", "task": "mlic"}
        with patch.dict("sys.modules", {"wandb": SimpleNamespace(init=init)}):
            self.assertIs(init_wandb(config, info), fake)
            self.assertEqual(init.call_args.kwargs["entity"], "test-team")
            self.assertEqual(init.call_args.kwargs["mode"], "offline")
            self.assertEqual(init.call_args.kwargs["job_type"], "mlic")
            self.assertEqual(len(fake.definitions), 2)
            init.reset_mock()
            self.assertIsNone(init_wandb({"wandb": {"enabled": False}}, info))
            init.assert_not_called()

    def test_four_task_entry_points(self):
        import main_mlic, main_od, main_ss, main_is
        mask_metrics = {key: 0.5 for key in ["map", "map_50", "map_75", "mar_100", "map_small", "map_medium", "map_large", "mar_1", "mar_10"]}
        mask_metrics.update(classes=[1], per_class_ap=[0.5])
        specs = [
            (main_mlic, "Prototype_MLIC_Trainer", "multi_label_image_classification/voc/mae/voc_prototype.json", (0.4, 0.5, 0.6), "mean_iou"),
            (main_od, "Prototype_OD_Trainer", "objection_detection/voc/mae/voc_roi_prototype.json", {"mAP": 0.5, "AP50": 0.5, "per_class_ap": {"aeroplane": 0.5}}, "AP50"),
            (main_ss, "Prototype_SS_Trainer", "semantic_segmentation/voc/dino/voc_prototype.json", {"miou": 1, "pixel_accuracy": 1, "mean_class_accuracy": 1, "per_class_iou": [1]*21}, "miou"),
            (main_is, "Prototype_IS_Trainer", "instance_segmentation/voc/dino/voc_prototype.json", mask_metrics, "map"),
        ]
        for module, name, path, result, metric in specs:
            config = json.loads((Path("config/train")/path).read_text())
            run = FakeRun()
            trainer = SimpleNamespace(train=lambda: None, val=lambda: result, test=lambda: result)
            with tempfile.TemporaryDirectory() as directory, patch.object(module, "logger", SimpleNamespace(info=lambda *a: None), create=True), patch.object(module, "get_loader", return_value=(None, None, None)), patch.object(module, "build_model", return_value=(None, None)), patch.object(module, name, return_value=trainer):
                module.main(config, run, {"directory": directory})
                self.assertIn(f"val_{metric}", run.summary)
                self.assertIn(f"test_{metric}", run.summary)
                self.assertTrue((Path(directory)/"metrics_test.json").is_file())
                if module is main_mlic:
                    self.assertEqual(len(run.history), 20)
                    self.assertEqual(run.summary["val_top_p"], 0.05)
                    self.assertEqual(run.summary["test_top_p"], 0.05)
                else:
                    self.assertEqual(len(run.history), 2)


if __name__ == "__main__":
    unittest.main()
