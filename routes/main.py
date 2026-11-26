"""Informational pages and the health/status API. All model facts come from services."""
from flask import Blueprint, abort, current_app, jsonify, render_template, send_file

from services.research_data import FIGURES, figure_path, get_research_model_info

bp = Blueprint("main", __name__)


def manager():
    return current_app.extensions["model_manager"]


@bp.get("/")
def home():
    return render_template("pages/home.html", title="Home",
                           strategies=manager().get_runtime_model_info()["strategies"])


@bp.get("/how-it-works")
def how_it_works():
    return render_template("pages/how_it_works.html", title="How It Works",
                           strategies=manager().get_runtime_model_info()["strategies"])


@bp.get("/model")
def model():
    runtime = manager().get_runtime_model_info()
    labels = dict(zip(runtime["supported_classes"], runtime["labels"]))
    return render_template("pages/model.html", title="Model & Evaluation", runtime_info=runtime,
                           research=get_research_model_info(manager().bundle, labels), figures=FIGURES)


@bp.get("/research/figures/<name>")
def research_figure(name):
    path = figure_path(manager().bundle, name)
    if path is None:
        abort(404)
    return send_file(path, mimetype="image/png", max_age=3600)


@bp.get("/conditions")
def conditions():
    return render_template("pages/conditions.html", title="Supported Conditions")


@bp.get("/about")
def about():
    return render_template("pages/about.html", title="About, Safety & Limitations")


@bp.get("/health")
def health():
    m = manager()
    database = current_app.extensions["screening_logs"].health()
    strategies = {s["mode"]: s["status"] for s in m.get_strategies()}
    serving = database == "ok" and m.metadata_status == "ok" and m.status == "ready"
    ok = serving and bool(strategies) and all(v == "ready" for v in strategies.values())
    # HTTP 200 while the active strategy can serve; "degraded" also flags a failed alternative.
    return jsonify(status="ok" if ok else "degraded", database=database, metadata=m.metadata_status,
                   model=m.status, deployment_mode=m.active_strategy,
                   strategies=strategies), 200 if serving else 503


@bp.get("/api/model-status")
def model_status():
    m = manager()
    status = m.get_model_status()
    keep = ("role", "architecture", "classes")
    status["models"] = [{k: s[k] for k in keep} for s in status["models"]]
    status["strategies"] = [{"mode": s["mode"], "role": s["role"], "status": s["status"],
                             "models": [{k: x[k] for k in keep} for x in s["models"]]}
                            for s in status["strategies"]]
    return jsonify(status), 200 if m.status == "ready" else 503
