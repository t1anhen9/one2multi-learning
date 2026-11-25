"""CPU regressions: python -B -m unittest discover -s tests -p test_pipeline_regressions.py"""
import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from transformers import ViTConfig, ViTModel, ViTMAEConfig, ViTMAEModel, ViTImageProcessor
from utils.evaluate import InstanceSegmentationEvaluator, SemanticSegmentationEvaluator, compute_iou_precision_recall
from utils.image_encoder import build_image_encoder, extract_image_features
from utils.maskcut_generator import MaskCutGenerator
from utils.setup_logger import setup_logger, save_metrics


class PipelineRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def samples(self):
        mask = torch.zeros(1, 16, 16, dtype=torch.bool)
        mask[:, 2:10, 3:12] = True
        gt = {"masks": mask, "labels": torch.tensor([1]), "area": torch.tensor([72.])}
        pred = {"masks": mask, "labels": torch.tensor([1]), "scores": torch.tensor([0.9])}
        empty = {"masks": mask[:0], "labels": torch.empty(0, dtype=torch.long)}
        return pred, gt, empty

    def ap(self, prediction, target):
        evaluator = InstanceSegmentationEvaluator(21)
        evaluator.update(prediction, target)
        return evaluator.compute()

    def test_perfect_and_empty_predictions(self):
        pred, gt, empty = self.samples()
        self.assertEqual(self.ap(pred, gt)["map"], 1)
        self.assertEqual(self.ap({**empty, "scores": torch.empty(0)}, gt)["map"], 0)

    def test_false_positive_on_empty_gt_image(self):
        pred, gt, empty = self.samples()
        fp = {**pred, "scores": torch.tensor([0.99])}
        self.assertEqual(self.ap([pred, fp], [gt, empty])["map"], 0.5)

    def test_missed_image_crowd_and_void(self):
        pred, gt, empty = self.samples()
        result = self.ap([pred, {**empty, "scores": torch.empty(0)}], [gt, gt])
        self.assertAlmostEqual(result["mar_100"], 0.5)
        self.assertEqual(self.ap(pred, {**gt, "iscrowd": torch.tensor([1])})["map"], -1)
        self.assertEqual(self.ap(pred, {**gt, "ignore_mask": torch.ones(16, 16, dtype=torch.bool)})["map"], -1)

    def test_hand_computable_metrics(self):
        np.testing.assert_allclose(compute_iou_precision_recall(torch.tensor([0, 1]), torch.tensor([1, 2, 3]), 4), [0.25, 1/3, 0.5])
        evaluator = SemanticSegmentationEvaluator(3)
        evaluator.update(np.array([[0, 1], [1, 2]]), np.array([[0, 1], [2, 255]]))
        self.assertAlmostEqual(evaluator.compute()["miou"], 0.5)

    def test_encoder_patch_sizes_and_loading(self):
        image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (32, 40, 3), dtype=np.uint8))
        for family, size, dim in [("dino", 8, 32), ("dino", 16, 48), ("mae", 16, 32), ("mae", 14, 48)]:
            C, M = (ViTConfig, ViTModel) if family == "dino" else (ViTMAEConfig, ViTMAEModel)
            config = C(image_size=224, patch_size=size, hidden_size=dim, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64, mask_ratio=0.0)
            model = M(config, add_pooling_layer=False) if family == "dino" else M(config)
            processor = ViTImageProcessor(size={"height": 224, "width": 224})
            with tempfile.TemporaryDirectory() as directory:
                model.save_pretrained(directory)
                processor.save_pretrained(directory)
                model, processor = build_image_encoder({"model": {"encoder": directory, "encoder_type": family}})
                with self.assertRaises(ValueError):
                    build_image_encoder({"model": {"encoder": directory, "encoder_type": "mae" if family == "dino" else "dino"}})
                with torch.no_grad():
                    for pooling in ["cls", "mean_patch"]:
                        features = extract_image_features(model, torch.randn(2, 3, size*2, size*3), pooling)
                        self.assertEqual(tuple(features.shape), (2, dim))
                for kind in ["key", "query", "value", "output"]:
                    generator = MaskCutGenerator(model, processor, fixed_size=size*3, feature_type=kind, use_crf=False)
                    batch, grid = generator.extract_patch_features_batch([image, image])
                    single, _ = generator.extract_patch_features_batch([image])
                    self.assertEqual(batch[0].shape, (9, dim))
                    np.testing.assert_allclose(batch[0], single[0], atol=1e-5)
                if size == 14:
                    self.assertEqual(MaskCutGenerator(model, processor, fixed_size=480).fixed_size, 490)

    def test_coco_class_names_and_logs(self):
        import main_ss, main_is
        names = tuple(f"class{i}" for i in range(80))
        lines = []
        logger = SimpleNamespace(info=lambda message: lines.append(message))
        main_ss.log_segmentation_results(logger, "test", {"miou": 1, "pixel_accuracy": 1, "mean_class_accuracy": 1, "per_class_iou": [1]*81}, names)
        pred, gt, _ = self.samples()
        metrics = self.ap(pred, gt)
        metrics["classes"] = [80]
        main_is.log_segmentation_results(logger, "test", metrics, names)
        self.assertEqual(sum("class79" in line for line in lines), 2)
        with tempfile.TemporaryDirectory() as directory:
            config = {"model": {"name": "prototype", "encoder": "facebook/vit-mae-base", "encoder_type": "mae", "pooling": "cls", "task": "instance_segmentation"}, "dataset": {"name": "coco", "train": {"shots": 10, "background": True}}, "maskcut": {"encoder": "facebook/dino-vits8", "encoder_type": "dino", "feature_type": "key"}, "logging": {"directory": directory, "level": "ERROR"}}
            log, info = setup_logger(config, task="is")
            try:
                self.assertIn("vit-mae-base", info["name"])
                self.assertIn("dino-vits8", info["name"])
                save_metrics(info, "val", {"iou": float("nan")})
                self.assertEqual(json.loads((Path(info["directory"])/"metrics_val.json").read_text()), {"iou": None})
            finally:
                log.remove()


    def test_four_entry_points_save_results(self):
        import main_mlic, main_od, main_ss, main_is
        common_is = self.ap(*self.samples()[:2])
        specs = [
            (main_mlic, "Prototype_MLIC_Trainer", "multi_label_image_classification/voc/mae/voc_prototype.json", (0.4, 0.5, 0.6)),
            (main_od, "Prototype_OD_Trainer", "objection_detection/voc/mae/voc_roi_prototype.json", {"mAP": 0.5, "AP50": 0.5, "per_class_ap": {"aeroplane": 0.5}}),
            (main_ss, "Prototype_SS_Trainer", "semantic_segmentation/voc/dino/voc_prototype.json", {"miou": 1, "pixel_accuracy": 1, "mean_class_accuracy": 1, "per_class_iou": [1]*21}),
            (main_is, "Prototype_IS_Trainer", "instance_segmentation/voc/dino/voc_prototype.json", common_is),
        ]
        for module, trainer_name, config_path, result in specs:
            config = json.loads((Path("config/train")/config_path).read_text())
            if module in (main_od, main_ss, main_is):
                result = {shots: result for shots in (1, 5, 10)}
            trainer = SimpleNamespace(train=lambda: None, val=lambda: result, test=lambda: result)
            best = {1: 0.1, 5: 0.5, 10: 0.9}
            if module is main_mlic:
                def validate(top_ps):
                    return {k: {p: (1.0 if p == best[k] else 0.1, 0.5, 0.6)
                                for p in top_ps} for k in best}
                def test(selected):
                    self.assertEqual(selected, best)
                    return {k: (0.4, 0.5, 0.6) for k in best}
                trainer = SimpleNamespace(train=lambda: None, val=validate, test=test)
            definitions = {}
            logged = []
            run = SimpleNamespace(
                define_metric=lambda name, **options: definitions.update({name: options}),
                log=lambda values: logged.append(values), summary={},
            )
            with tempfile.TemporaryDirectory() as directory, patch.object(module, "logger", SimpleNamespace(info=lambda *a: None), create=True), patch.object(module, "get_loader", return_value=(None, None, None)), patch.object(module, "build_model", return_value=(None, None)), patch.object(module, trainer_name, return_value=trainer):
                module.main(config, run, {"directory": directory})
                for split in ["val", "test"]:
                    combined = json.loads((Path(directory)/f"metrics_{split}.json").read_text())
                    self.assertEqual(set(combined), {"1", "5", "10"})
                    for shots in (1, 5, 10):
                        individual = json.loads((Path(directory)/f"metrics_{split}_{shots}shot.json").read_text())
                        self.assertEqual(combined[str(shots)], individual)
                        self.assertTrue(any(key.startswith(f"{split}_{shots}shot_") for key in run.summary))
                        if module is main_mlic:
                            self.assertEqual(individual["top_p"], best[shots])
                if module is main_mlic:
                    for shots in (1, 5, 10):
                        step = f"search_{shots}shot_top_p"
                        self.assertEqual(definitions[f"search_{shots}shot_mean_iou"]["step_metric"], step)
                        self.assertEqual(sum(step in values for values in logged), 18)


if __name__ == "__main__":
    unittest.main()
