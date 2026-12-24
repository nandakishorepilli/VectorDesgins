"""VectorMind-AI local text-to-editable-vector application."""
from __future__ import annotations

import json
from pathlib import Path
import streamlit as st

from editor.svg_editor import editable_elements, editable_layers, edit_layers, edit_svg
from learning.feedback import approve_candidate, feedback_history, list_candidates, record_feedback
from learning.inference import generate as model_generate
from learning.registry import ModelRegistry
from model.baseline import generate_document
from vector_engine.export import export_pdf, export_png
from vector_engine.render import render_svg
from vector_engine.validator import sanitize_svg

st.set_page_config(page_title="VectorMind AI", page_icon=":material/gesture:", layout="wide")
REGISTRY = ModelRegistry()
for key, value in {"svg": None, "original_svg": None, "prompt": "", "generation_source": "", "model_error": None}.items():
    st.session_state.setdefault(key, value)


def dataset_stats() -> dict:
    manifests = list(Path("datasets").rglob("manifest.json")) if Path("datasets").exists() else []
    return {"versions": len(manifests), "validated": sum(json.loads(path.read_text(encoding="utf-8")).get("statistics", {}).get("total_validated", 0) for path in manifests)}


def generate(prompt: str) -> tuple[str, str, str | None]:
    active = REGISTRY.active()
    if active and Path(active["checkpoint_path"]).is_file():
        try:
            result = model_generate(prompt, active["checkpoint_path"], device="cpu")
            return result["svg"], active["version"], None
        except Exception as exc:
            return render_svg(generate_document(prompt)), "rule-based-baseline", f"Active model generation was rejected: {exc}"
    return render_svg(generate_document(prompt)), "rule-based-baseline", None


st.title("VECTOR MIND AI")
st.caption("Local text-to-structured-vector generation. SVG is validated before editing or export; no cloud inference is used.")
active_model, stats = REGISTRY.active(), dataset_stats()
with st.sidebar:
    st.subheader("Local status")
    st.write(f"**Current model:** {active_model['version'] if active_model else 'No promoted ML model'}")
    st.write(f"**Generation mode:** {st.session_state.generation_source or 'Not generated'}")
    st.write(f"**Validated samples:** {stats['validated']}")
    st.write(f"**Dataset manifests:** {stats['versions']}")
    if not active_model: st.info("No evaluated local checkpoint is promoted. Generation uses the deterministic baseline until a reviewed model is promoted.")

with st.form("generation_form", border=True):
    prompt = st.text_input("Enter design description", key="prompt", placeholder="Create a simple cartoon cat with blue eyes and black outlines.")
    submitted = st.form_submit_button("Generate vector", type="primary", icon=":material/auto_awesome:", width="stretch")
if submitted:
    try:
        svg, source, warning = generate(prompt)
        st.session_state.svg, st.session_state.original_svg = sanitize_svg(svg), svg
        st.session_state.generation_source, st.session_state.model_error = source, warning
        st.success(f"Generated a validated vector draft with {source}.")
    except ValueError as exc: st.error(str(exc))
if not st.session_state.svg:
    st.info("Enter a description to generate a local editable vector draft.")
    st.stop()
if st.session_state.model_error: st.warning(st.session_state.model_error)

left, right = st.columns((3, 2), vertical_alignment="top")
with left:
    st.subheader("SVG preview")
    try: st.image(export_png(st.session_state.svg, 1), alt="Preview of the current editable vector design")
    except Exception as exc:
        st.warning(f"Preview unavailable: {exc}"); st.code(st.session_state.svg, language="xml")
    with st.container(horizontal=True):
        if st.button("Regenerate", icon=":material/refresh:"):
            try:
                svg, source, warning = generate(st.session_state.prompt)
                st.session_state.svg, st.session_state.original_svg = sanitize_svg(svg), svg
                st.session_state.generation_source, st.session_state.model_error = source, warning; st.rerun()
            except ValueError as exc: st.error(str(exc))
        if st.button("Reset edits", icon=":material/restart_alt:"):
            st.session_state.svg = st.session_state.original_svg; st.rerun()
with right:
    st.subheader("Edit vector")
    elements = editable_elements(st.session_state.svg)
    if elements:
        choice = st.selectbox("Select vector element", list(range(len(elements))), format_func=lambda i: f"#{i + 1} · {elements[i]['tag']}", key="element_choice")
        selected = elements[choice]
        with st.form("element_editor", border=True):
            fill = st.color_picker("Fill color", selected["fill"] if selected["fill"].startswith("#") else "#111111")
            stroke = st.color_picker("Stroke color", selected["stroke"] if selected["stroke"].startswith("#") else "#111111")
            stroke_width = st.number_input("Stroke width", min_value=0.0, value=float(selected["stroke_width"] or 0), step=0.5)
            visible = st.checkbox("Element visible", selected["visible"])
            geometry = st.text_area("Supported path or coordinate attributes (JSON object)", value=json.dumps(selected["geometry"]), help="Edit d, points, x, y, width, height, cx, cy, r, rx, or ry. Invalid SVG is rejected.")
            apply_edit = st.form_submit_button("Apply element changes", icon=":material/edit:")
        if apply_edit:
            try:
                change = json.loads(geometry); change.update({"fill": fill, "stroke": stroke, "stroke-width": stroke_width, "visible": visible})
                st.session_state.svg = edit_svg(st.session_state.svg, {choice: change}); st.success("Applied validated vector edit.")
            except (ValueError, json.JSONDecodeError) as exc: st.error(f"Edit rejected: {exc}")
    layers = editable_layers(st.session_state.svg)
    if layers:
        with st.form("layer_editor", border=True):
            visibility = {layer["index"]: st.checkbox(f"Show {layer['name']}", layer["visible"], key=f"layer_{layer['index']}") for layer in layers}
            if st.form_submit_button("Apply layer visibility", icon=":material/layers:"):
                st.session_state.svg = edit_layers(st.session_state.svg, visibility); st.success("Applied validated layer visibility.")

st.subheader("Export")
with st.container(horizontal=True):
    st.download_button("Download SVG", st.session_state.svg.encode("utf-8"), "vectormind-draft.svg", "image/svg+xml", icon=":material/download:")
    try:
        st.download_button("Download PNG", export_png(st.session_state.svg, 2), "vectormind-draft.png", "image/png", icon=":material/image:")
        st.download_button("Download PDF", export_pdf(st.session_state.svg), "vectormind-draft.pdf", "application/pdf", icon=":material/picture_as_pdf:")
    except Exception as exc: st.warning(f"PNG/PDF export unavailable: {exc}")

st.subheader("Feedback and controlled learning")
st.caption("Accept/reject events are logged. Only an edited SVG becomes a pending candidate; it still needs named review and rights confirmation. No interaction trains a model automatically.")
feedback_buttons = st.columns(3)
if feedback_buttons[0].button("Accept", icon=":material/thumb_up:"):
    record_feedback(st.session_state.prompt, st.session_state.original_svg, None, "accepted", st.session_state.generation_source, "unversioned"); st.success("Acceptance recorded as feedback, not training data.")
if feedback_buttons[1].button("Reject", icon=":material/thumb_down:"):
    record_feedback(st.session_state.prompt, st.session_state.original_svg, None, "rejected", st.session_state.generation_source, "unversioned"); st.success("Rejection recorded.")
if feedback_buttons[2].button("Submit edited design", icon=":material/rate_review:"):
    record_feedback(st.session_state.prompt, st.session_state.original_svg, st.session_state.svg, "edited", st.session_state.generation_source, "unversioned"); st.success("Edited design is pending human review; it was not added to training data.")
with st.expander("Review pending feedback candidates"):
    candidates = [item for item in list_candidates() if item.get("candidate_status") == "pending_review"]
    if not candidates: st.info("No pending edited candidates.")
    else:
        candidate = st.selectbox("Candidate", candidates, format_func=lambda item: f"{item['id']} — {item['prompt'][:60]}")
        reviewer = st.text_input("Reviewer name", key="reviewer_name")
        rights = st.text_input("License or rights note", key="rights_note")
        version = st.text_input("New dataset version", value="0.1.0-feedback", key="feedback_dataset_version")
        if st.button("Approve candidate into dataset", icon=":material/verified:"):
            try:
                sample = approve_candidate(candidate["id"], reviewer, rights, Path("datasets") / f"approved-{version}", version); st.success(f"Approved {sample['sample_id']} into dataset version {version}. Train and evaluate separately before promotion.")
            except (ValueError, OSError) as exc: st.error(f"Approval rejected: {exc}")
with st.expander("Model information and feedback history"):
    st.write("A promoted model requires a local checkpoint, frozen dataset version, held-out evaluation, and named human approval in the model registry.")
    st.code(json.dumps({"active_model": active_model, "feedback_events": len(feedback_history()), "registry_history": REGISTRY._read()["history"][-10:]}, indent=2), language="json")
with st.expander("View editable SVG source"):
    st.code(st.session_state.svg, language="xml")
