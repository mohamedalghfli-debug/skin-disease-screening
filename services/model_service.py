"""The single model authority: deployment metadata, custom layers, loading and inference.

deployment_bundle/metadata.json decides everything at runtime: model files, class order,
display labels, architectures and input size. Both inference strategies exported by the
notebook are loaded, validated and warmed at startup:

  * flat       flat_model: one network predicts every class directly
  * two_stage  stage1 routes burn/skin, then stage2_burn or stage2_skin assigns the class

metadata["deployment_mode"] is the ACTIVE strategy: the default for every screening request,
chosen by the notebook's evaluation (cell 147: higher test macro F1). The other strategy is
fully integrated and can be selected explicitly per request.

Decision rule (Advanced Pipeline notebook): the predicted class is the argmax of the model's
softmax output, in metadata class order (cells 95, 147, 151). In two-stage mode the stage-1
argmax picks the specialist and the specialist's argmax and score are the final result
(cell 140). The metadata `temperature` and `class_priors` were evaluation experiments
(cells 105, 113-114) and are not part of the deployed decision rule, so they are not applied.
"""
import json
import logging
import threading
import time
from pathlib import Path

import numpy as np

from services.image_service import prepare_image_array
from utils.errors import ScreeningError

logger = logging.getLogger(__name__)

MODES = {"flat": ("flat_model",), "two_stage": ("stage1", "stage2_burn", "stage2_skin")}
STRATEGY_LABELS = {"flat": "Flat classification", "two_stage": "Two-stage classification"}
SPECIALISTS = {"burn": "stage2_burn", "skin": "stage2_skin"}
ROLE_LABELS = {"flat_model": "Flat classifier", "stage1": "Stage 1 router",
               "stage2_burn": "Stage 2 burn specialist", "stage2_skin": "Stage 2 skin specialist"}
# Stage-1 metadata has no display labels; these name its two routing classes.
ROUTE_LABELS = {"burn": "Burn", "skin": "Skin Condition"}


class ModelManager:
    def __init__(self, bundle):
        self.bundle = Path(bundle).resolve()
        self.metadata = {}
        self.models = {}
        self.status = "not_initialized"  # readiness of the ACTIVE strategy
        self.metadata_status = "unavailable"
        self._init_lock = threading.Lock()
        self._predict_lock = threading.Lock()

    # ------------------------------------------------------------------ metadata
    def load_metadata(self):
        try:
            data = json.loads((self.bundle / "metadata.json").read_text(encoding="utf-8"))
            self.validate_metadata(data)
        except Exception:
            self.metadata_status = "invalid"
            raise
        self.metadata = data
        self.metadata_status = "ok"
        logger.info("Deployment metadata validated: active strategy=%s", data["deployment_mode"])
        return data

    def resolve_model_path(self, section):
        path = (self.bundle / str(section.get("file", ""))).resolve()
        if not path.is_relative_to(self.bundle) or path.suffix != ".keras" or not path.is_file():
            raise ValueError("Model file is missing or outside the deployment bundle")
        return path

    def validate_metadata(self, data):
        """Validate global fields and the active strategy (the alternative is checked on load)."""
        mode = data.get("deployment_mode")
        if mode not in MODES:
            raise ValueError("Unsupported deployment mode")
        sizes = [data[key] for key in ("input_size", "image_size") if key in data]
        if not sizes or any(s != sizes[0] for s in sizes):
            raise ValueError("Input size missing or inconsistent")
        size = sizes[0]
        if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v < 1 for v in size):
            raise ValueError("Invalid input size")
        self.validate_strategy(data, mode)

    def validate_strategy(self, data, mode):
        for name in MODES[mode]:
            section = data.get(name)
            if not isinstance(section, dict):
                raise ValueError(f"Missing metadata section: {name}")
            classes = section.get("classes")
            if (not isinstance(classes, list) or not classes or len(set(classes)) != len(classes)
                    or any(not isinstance(c, str) or not c for c in classes)):
                raise ValueError(f"Invalid classes: {name}")
            if not isinstance(section.get("architecture"), str) or not section["architecture"].strip():
                raise ValueError(f"Architecture missing: {name}")
            pretty = section.get("pretty")
            if pretty is not None and (not isinstance(pretty, list) or len(pretty) != len(classes)
                                       or any(not isinstance(v, str) for v in pretty)):
                raise ValueError(f"Display labels do not match classes: {name}")
            self.resolve_model_path(section)
        if mode == "two_stage":
            if sorted(data["stage1"]["classes"]) != sorted(SPECIALISTS):
                raise ValueError("Stage 1 classes must be exactly burn and skin")
            if set(data["stage2_burn"]["classes"]) & set(data["stage2_skin"]["classes"]):
                raise ValueError("Specialist class sets overlap")

    @property
    def input_size(self):
        return tuple(self.metadata.get("input_size", self.metadata.get("image_size", ())))

    @property
    def active_strategy(self):
        return self.metadata.get("deployment_mode")

    # ------------------------------------------------------------------ loading
    def initialize(self):
        """Load, validate and warm every strategy's models exactly once per process.

        A failure in the active strategy makes screening unavailable (HTTP 503); a failure in
        the alternative strategy disables only that strategy.
        """
        if self.status != "not_initialized":
            return
        with self._init_lock:
            if self.status != "not_initialized":
                return
            self.status = "loading"
            started = time.perf_counter()
            try:
                self.load_metadata()
            except Exception:
                self.status = "unavailable"
                logger.exception("Deployment metadata invalid; screening will return 503")
                return
            active = self.active_strategy
            for mode in sorted(MODES, key=lambda m: m != active):  # active strategy first
                try:
                    if mode != active:
                        self.validate_strategy(self.metadata, mode)
                    self.models.update(self._load_strategy(mode))
                except Exception:
                    for name in MODES[mode]:
                        self.models.pop(name, None)
                    logger.exception("Strategy %s could not be loaded%s", mode,
                                     "; screening will return 503" if mode == active else "")
            self.status = "ready" if all(n in self.models for n in MODES[active]) else "unavailable"
            logger.info("Models initialized in %.1f s: %s", time.perf_counter() - started,
                        {m: self.strategy_status(m) for m in MODES})

    def _load_strategy(self, mode):
        import tensorflow as tf
        from models.custom_layers import CUSTOM_OBJECTS  # registers the exact notebook layers

        loaded = {}
        for name in MODES[mode]:
            section = self.metadata[name]
            model = tf.keras.models.load_model(self.resolve_model_path(section), compile=False,
                                               custom_objects=CUSTOM_OBJECTS)
            if tuple(model.input_shape[1:]) != (*self.input_size, 3):
                raise ValueError(f"Model input shape does not match metadata: {name}")
            if tuple(model.output_shape[1:]) != (len(section["classes"]),):
                raise ValueError(f"Model output units do not match class count: {name}")
            # Warm-up on a blank batch: builds the graph and checks the output is a valid
            # probability vector. Never logged as a screening.
            self._probabilities(model, np.zeros((1, *self.input_size, 3), np.float32), section)
            loaded[name] = model
            logger.info("Loaded and warmed %s: %s, %d classes", name, section["architecture"],
                        len(section["classes"]))
        return loaded

    def strategy_status(self, mode):
        if self.status in ("not_initialized", "loading"):
            return self.status
        return "ready" if self.metadata and all(n in self.models for n in MODES[mode]) else "unavailable"

    def resolve_strategy(self, requested=None):
        """Return the strategy to run: the active one by default, or a valid explicit choice."""
        self.initialize()
        mode = requested or self.active_strategy
        if mode is not None and mode not in MODES:
            raise ScreeningError("invalid_strategy")
        if mode is None or (mode == self.active_strategy and self.status != "ready"):
            raise ScreeningError("model_unavailable")
        if self.strategy_status(mode) != "ready":
            raise ScreeningError("strategy_unavailable")
        return mode

    # ------------------------------------------------------------------ inference
    @staticmethod
    def _probabilities(model, batch, section):
        output = np.asarray(model(batch, training=False), dtype=np.float64)
        if (output.shape != (1, len(section["classes"])) or not np.isfinite(output).all()
                or (output < 0).any() or not np.isclose(output.sum(), 1.0, atol=1e-3)):
            raise ValueError("Model returned an invalid probability vector")
        return output[0]

    def _run_stage(self, name, batch):
        section = self.metadata[name]
        scores = self._probabilities(self.models[name], batch, section)
        index = int(scores.argmax())
        internal = section["classes"][index]
        labels = section.get("pretty") or [ROUTE_LABELS.get(c, c) for c in section["classes"]]
        return {"architecture": section["architecture"], "internal_class": internal,
                "display_class": labels[index], "confidence": float(scores[index]),
                "class_probabilities": {c: float(s) for c, s in zip(section["classes"], scores)}}

    def predict(self, image, strategy=None):
        """Classify a decoded PIL image with the active (default) or requested strategy."""
        mode = self.resolve_strategy(strategy)
        started = time.perf_counter()
        try:
            batch = prepare_image_array(image, self.input_size)
            result = {"deployment_mode": mode, "model_input_size": list(self.input_size),
                      "strategy_role": "active" if mode == self.active_strategy else "alternative"}
            with self._predict_lock:
                if mode == "flat":
                    stage = self._run_stage("flat_model", batch)
                    result["architecture"] = stage["architecture"]
                else:
                    # Genuine routing: only the specialist chosen by stage 1 runs.
                    route = self._run_stage("stage1", batch)
                    stage = self._run_stage(SPECIALISTS[route["internal_class"]], batch)
                    result["stage1"], result["stage2"] = route, stage
                    result["architecture"] = f'{route["architecture"]} + {stage["architecture"]}'
            result["final"] = {k: stage[k] for k in ("internal_class", "display_class", "confidence")}
            result["class_probabilities"] = stage["class_probabilities"]
            result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
            return result
        except ScreeningError:
            raise
        except Exception as exc:
            logger.exception("Inference failed")
            raise ScreeningError("processing_error") from exc

    # ------------------------------------------------------------------ status
    def _section_info(self, name):
        section = self.metadata[name]
        labels = section.get("pretty") or [ROUTE_LABELS.get(c, c) for c in section["classes"]]
        return {"role": name, "role_label": ROLE_LABELS[name], "architecture": section["architecture"],
                "classes": section["classes"], "labels": labels,
                "test_accuracy": section.get("test_accuracy"), "macro_f1": section.get("macro_f1")}

    def get_strategies(self):
        """Both strategies, active first, with their models and readiness (no paths)."""
        strategies = []
        for mode in sorted(MODES, key=lambda m: m != self.active_strategy):
            if not all(isinstance(self.metadata.get(n), dict) and self.metadata[n].get("architecture")
                       for n in MODES[mode]):
                continue
            models = [self._section_info(n) for n in MODES[mode]]
            strategies.append({
                "mode": mode, "label": STRATEGY_LABELS[mode],
                "role": "active" if mode == self.active_strategy else "available",
                "status": self.strategy_status(mode), "models": models,
                "architecture": " + ".join(dict.fromkeys(m["architecture"] for m in models)),
            })
        return strategies

    def get_model_status(self):
        """Safe, path-free description of the runtime deployment for pages and the API."""
        mode = self.active_strategy
        sections = [self._section_info(n) for n in MODES.get(mode, ())]
        outputs = [s for s in sections if s["role"] != "stage1"]
        classes = [c for s in outputs for c in s["classes"]]
        labels = [label for s in outputs for label in s["labels"]]
        return {"readiness": self.status, "metadata": self.metadata_status, "deployment_mode": mode,
                "active_strategy": mode, "input_size": list(self.input_size), "models": sections,
                "strategies": self.get_strategies(), "supported_classes": classes, "labels": labels,
                "groups": self._class_groups(dict(zip(classes, labels)))}

    def _class_groups(self, labels):
        """Group output classes using the metadata's burn/skin specialist class lists."""
        groups = []
        for key, title in (("stage2_burn", "Burns"), ("stage2_skin", "Skin Conditions")):
            members = [c for c in (self.metadata.get(key) or {}).get("classes", []) if c in labels]
            if members:
                groups.append({"key": key.removeprefix("stage2_"), "title": title,
                               "classes": [{"internal": c, "label": labels[c]} for c in members]})
        if sum(len(g["classes"]) for g in groups) != len(labels):
            groups = [{"key": "all", "title": "Supported Classes",
                       "classes": [{"internal": c, "label": l} for c, l in labels.items()]}] if labels else []
        return groups

    def get_runtime_model_info(self):
        """Model-page facts: each strategy's test metrics, only where metadata records them."""
        info = self.get_model_status()
        meta = self.metadata
        flat = meta.get("flat_model") or {}
        metrics = {"flat": (flat.get("test_accuracy"), flat.get("macro_f1")),
                   "two_stage": (meta.get("pipeline_test_accuracy"), meta.get("pipeline_macro_f1"))}
        for strategy in info["strategies"]:
            strategy["accuracy"], strategy["macro_f1"] = metrics[strategy["mode"]]
        return info
