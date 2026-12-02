"""Proposed method: YOLO CNN detector fine-tuned on RDD2022 (Ultralytics)."""
from . import config
from .data import Detection


def _map_class_names(names):
    aliases = {}
    for i, code in enumerate(config.CLASSES):
        aliases[code.lower()] = i
        aliases[config.NAMES[code].lower()] = i
        aliases[config.NAMES[code].lower().replace(" ", "_")] = i
    return {
        i: aliases[name.strip().lower().replace("_", " ")]
        for i, name in names.items()
        if name.strip().lower().replace("_", " ") in aliases
    }


class YoloDetector:
    name = "yolo"

    def __init__(self, weights=config.YOLO_MODEL, imgsz=640, device=None):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.imgsz = imgsz
        self.device = device or config.best_device()
        names = self.model.names  # {idx: name}
        self.map = _map_class_names(names)
        if not self.map:
            expected = config.CLASSES + list(config.NAMES.values())
            raise ValueError(f"{weights} has classes {names}, expected one of {expected}. "
                             "Train it with scripts/train_yolo.py")

    def predict(self, bgr, conf=0.05):
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=conf, device=self.device,
                               verbose=False)[0]
        out = []
        if r.boxes is None:
            return out
        for xyxy, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                              r.boxes.conf.cpu().numpy()):
            if int(c) in self.map:
                out.append(Detection(tuple(float(v) for v in xyxy), self.map[int(c)], float(s)))
        return out
