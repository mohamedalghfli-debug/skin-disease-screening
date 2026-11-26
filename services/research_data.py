"""Verified research figures read directly from the deployment bundle's exported tables.

Every value shown on the Model & Evaluation page comes from these CSV files, which the
Advanced Pipeline notebook wrote during evaluation (cells 89-95, 114, and the dataset
cells). Nothing is typed in by hand; a missing or unreadable table simply hides its section.
"""
import csv
import logging

logger = logging.getLogger(__name__)

# Only these figures, exported by the notebook into deployment_bundle/figures, may be served.
FIGURES = {
    "evaluation_confusion_matrices.png": "Test-set confusion matrix of the selected six-class model "
                                         "(counts and row-normalised)",
}


def _read(bundle, name):
    path = bundle / "tables" / name
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    except OSError:
        logger.warning("Research table unavailable: %s", name)
        return []


def get_research_model_info(bundle, labels):
    """Return verified research data; `labels` maps internal class names to display names."""
    info = {"models": [], "per_class": [], "dataset": [], "dataset_total": None}
    try:
        info["models"] = [{"name": r["Model"], "accuracy": float(r["Accuracy"]),
                           "macro_f1": float(r["MacroF1"]),
                           "balanced_accuracy": float(r["BalancedAcc"]),
                           "latency_ms": float(r["Latency_ms"])}
                          for r in _read(bundle, "table_model_comparison.csv")]
        info["models"].sort(key=lambda r: r["macro_f1"], reverse=True)
        info["per_class"] = [{"label": r[""], "precision": float(r["precision"]),
                              "recall": float(r["recall"]), "f1": float(r["f1-score"]),
                              "support": int(float(r["support"]))}
                             for r in _read(bundle, "table_classification_report.csv")
                             if r[""] in labels.values()]
        for r in _read(bundle, "table_dataset_distribution.csv"):
            row = {"label": labels.get(r["class"], r["class"]), "train": int(r["train"]),
                   "valid": int(r["valid"]), "test": int(r["test"]), "total": int(r["total"])}
            if r["class"] == "TOTAL":
                info["dataset_total"] = row
            else:
                info["dataset"].append(row)
    except (KeyError, ValueError):
        logger.exception("Research table has an unexpected format")
        return {"models": [], "per_class": [], "dataset": [], "dataset_total": None}
    return info


def figure_path(bundle, name):
    """Resolve a whitelisted figure inside the bundle, or None."""
    if name not in FIGURES:
        return None
    path = bundle / "figures" / name
    return path if path.is_file() else None
