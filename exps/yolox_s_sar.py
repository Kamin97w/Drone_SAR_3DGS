"""YOLOX-s on JKU SARAOS thermal images (1 class: person), noAHE, 512x512."""
import os

from yolox.exp import Exp as MyExp

ROOT = os.path.abspath("data/YOLO/data/SARAOS/img")


class Exp(MyExp):
    def __init__(self):
        super().__init__()
        self.depth, self.width = 0.33, 0.50          # yolox-s
        self.num_classes = 1
        self.data_dir = ROOT
        self.train_ann, self.val_ann = "instances_train.json", "instances_valid.json"
        self.input_size = self.test_size = (512, 512)
        self.multiscale_range = 3
        self.max_epoch = int(os.environ.get("EPOCHS", 15))
        self.no_aug_epochs = 3
        self.warmup_epochs = 1
        self.eval_interval = 3
        self.data_num_workers = int(os.environ.get("WORKERS", 4))
        self.test_conf = 0.0001                      # same low threshold as JKU JSON
        self.nmsthre = 0.45
        self.exp_name = "yolox_s_sar"
        self.output_dir = os.path.abspath("outputs/yolox")
        # thermal, mostly top-down: no HSV jitter, flips are fine
        self.hsv_prob = 0.0
        self.flip_prob = 0.5

    def get_dataset(self, cache: bool = False, cache_type: str = "ram"):
        from yolox.data import COCODataset, TrainTransform
        return COCODataset(
            data_dir=self.data_dir, json_file=self.train_ann, name="TRAIN",
            img_size=self.input_size,
            preproc=TrainTransform(max_labels=50, flip_prob=self.flip_prob, hsv_prob=self.hsv_prob),
            cache=cache, cache_type=cache_type,
        )

    def get_eval_dataset(self, **kwargs):
        from yolox.data import COCODataset, ValTransform
        testdev = kwargs.get("testdev", False)   # testdev -> use the TEST split
        return COCODataset(
            data_dir=self.data_dir,
            json_file="instances_test.json" if testdev else self.val_ann,
            name="TEST" if testdev else "VALID",
            img_size=self.test_size,
            preproc=ValTransform(legacy=kwargs.get("legacy", False)),
        )
