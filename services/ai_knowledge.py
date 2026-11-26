"""Small, approved knowledge source for the AI explanation and educational assistant.

Everything here is either general educational wording already shown on the Supported
Conditions page, or a value read at runtime from deployment_bundle/metadata.json and the
notebook's exported research tables (via services.research_data). No metric is typed in by
hand, and anything missing is reported as unavailable instead of being guessed.
"""
from services.research_data import get_research_model_info

# Same general educational descriptions as templates/pages/conditions.html (kept in sync by a test).
CONDITION_DESCRIPTIONS = {
    "burn_1st": "Involves only the outer layer of the skin (epidermis). Commonly associated with redness, dryness and pain, without blisters.",
    "burn_2nd": "Extends below the outer layer into part of the dermis. Commonly associated with blistering, swelling and a moist, reddened appearance.",
    "burn_3rd": "Extends through the full thickness of the skin. The area may look white, brown, leathery or charred, and sensation can be reduced.",
    "dermatitis": "A general term for inflammation of the skin. It often appears as redness, irritation or itching and has many possible causes, such as contact with irritants or allergens.",
    "eczema": "A common, often long-lasting inflammatory skin condition associated with dry, itchy and inflamed patches that can flare and settle over time.",
    "ringworm": "A fungal skin infection (tinea), not caused by a worm. It often appears as a ring-shaped, scaly patch with a clearer centre.",
}

APPLICATION_FACTS = """\
Application: {app_name}, a research-oriented visual screening application (senior project: {project_title}).
- The trained TensorFlow/Keras models perform every classification. AI language models only explain stored results and answer educational questions; they never classify images or change results.
- Input: one photograph, validated on the server, converted to RGB and resized to {input} pixels for the models. The image is processed in memory and never stored; the screening log keeps metadata only.
- Decision rule: the predicted class is the class with the highest softmax score.
- Flat classification: one {flat_arch} network predicts all {n_classes} classes directly.
- Two-stage classification: Stage 1 ({stage1_arch}) routes the image to Burn or Skin Condition; only the matching Stage 2 specialist runs (burn specialist: {burn_arch}; skin specialist: {skin_arch}). Stage confidences are reported separately and never combined.
- Active (default) strategy in this deployment: {active}. The other strategy is integrated and can be selected per screening.
- Model confidence is the model's classification score for the predicted class. It is NOT the probability that a person has the condition, and a high score can still be wrong.
- Only these classes are supported: {class_list}. Healthy skin and any other condition are not recognised; the classifier can force such images into one of the supported classes.
- An optional AI image suitability check (only with the user's consent) can stop obviously unrelated or unclear photographs before classification. It does not diagnose and cannot confirm that skin is healthy.
- Known limitations: image quality, focus, lighting, colour casts, camera angle and distance, skin tone differences and domain shift between training images and real photos can change results. The training data is imbalanced: skin-condition classes have far fewer images than burn classes, so their results are less reliable. The metrics come from a research test set; the system has not been clinically validated and is not a medical device.
- Safety: results are preliminary and educational, not a confirmed diagnosis and not treatment advice. People with concerns should consult a qualified healthcare professional; severe, large, deep, facial, hand, genital, chemical or electrical burns, burns in infants or older adults, signs of infection, or rapidly worsening symptoms need prompt or emergency care."""


def _pct(value):
    return "unavailable" if value is None else f"{value * 100:.2f}%"


def build_project_context(manager, app_name, project_title):
    """Return the verified project facts as compact text for the model instructions."""
    meta = manager.metadata or {}
    status = manager.get_model_status()
    labels = dict(zip(status["supported_classes"], status["labels"]))

    def arch(key):
        return (meta.get(key) or {}).get("architecture", "unavailable")

    text = APPLICATION_FACTS.format(
        app_name=app_name, project_title=project_title,
        input=" x ".join(map(str, status["input_size"])) or "unavailable",
        flat_arch=arch("flat_model"), n_classes=len(labels) or "the supported",
        stage1_arch=arch("stage1"), burn_arch=arch("stage2_burn"), skin_arch=arch("stage2_skin"),
        active={"flat": "flat classification", "two_stage": "two-stage classification"}.get(
            manager.active_strategy, "unavailable"),
        class_list=", ".join(labels.values()) or "unavailable")

    lines = [text, "", "Supported conditions (general educational descriptions):"]
    for internal, label in labels.items():
        lines.append(f"- {label}: {CONDITION_DESCRIPTIONS.get(internal, 'No approved description available.')}")

    flat = meta.get("flat_model") or {}
    lines += ["", "Verified research test-set metrics (from the deployment metadata):",
              f"- Flat {arch('flat_model')}: accuracy {_pct(flat.get('test_accuracy'))}, macro F1 {_pct(flat.get('macro_f1'))}",
              f"- Two-stage pipeline: accuracy {_pct(meta.get('pipeline_test_accuracy'))}, "
              f"macro F1 {_pct(meta.get('pipeline_macro_f1'))}",
              f"- Stage 1 router ({arch('stage1')}): accuracy {_pct((meta.get('stage1') or {}).get('test_accuracy'))}",
              f"- Burn specialist ({arch('stage2_burn')}): accuracy {_pct((meta.get('stage2_burn') or {}).get('test_accuracy'))}",
              f"- Skin specialist ({arch('stage2_skin')}): accuracy {_pct((meta.get('stage2_skin') or {}).get('test_accuracy'))}"]

    research = get_research_model_info(manager.bundle, labels)
    if research["per_class"]:
        lines.append("Per-class test results of the selected six-class model (precision / recall / F1, support):")
        lines += [f"- {r['label']}: {_pct(r['precision'])} / {_pct(r['recall'])} / {_pct(r['f1'])}, "
                  f"{r['support']} test images" for r in research["per_class"]]
    if research["dataset"]:
        lines.append("Dataset images per class (train / valid / test):")
        lines += [f"- {r['label']}: {r['train']} / {r['valid']} / {r['test']}" for r in research["dataset"]]
    lines.append("Any other statistic (clinical sensitivity, real-world accuracy, outcomes) is not available "
                 "and must not be estimated.")
    return "\n".join(lines)


def result_context(record, labels=None):
    """Compact description of ONE stored, successful screening (read from SQLite, never the browser)."""
    labels = labels or {}
    result = record["result"]
    final = result["final"]
    two_stage = result["deployment_mode"] == "two_stage"
    lines = [f"Predicted class: {final['display_class']}",
             f"{'Stage 2 model' if two_stage else 'Model'} confidence: {_pct(final['confidence'])}",
             "Strategy: " + ("Two-stage classification" if two_stage else "Flat classification")
             + (" (active default)" if result.get("strategy_role", "active") == "active" else " (selected alternative)"),
             f"Model architecture: {result['architecture']}"]
    if two_stage:
        s1, s2 = result["stage1"], result["stage2"]
        lines += [f"Stage 1 ({s1['architecture']}) route: {s1['display_class']}, confidence {_pct(s1['confidence'])}",
                  f"Stage 2 ({s2['architecture']}) class: {s2['display_class']}, confidence {_pct(s2['confidence'])}"]
    scores = sorted(result["class_probabilities"].items(), key=lambda kv: kv[1], reverse=True)
    lines.append("Softmax scores of the classes the final model considered: "
                 + ", ".join(f"{labels.get(name, name)} {_pct(value)}" for name, value in scores))
    lines.append(f"Screened at: {record['created_at']} (UTC)")
    lines.append("No visual findings (such as redness or blistering), heatmaps or saliency maps are available "
                 "for this result; only the class scores above.")
    return "\n".join(lines)
