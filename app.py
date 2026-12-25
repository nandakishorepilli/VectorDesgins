"""VectorMind AI image-to-editable-vector application."""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from editor.svg_editor import editable_elements, editable_layers, edit_layers, edit_svg
from learning.feedback import approve_candidate, list_candidates, record_feedback
from learning.inference import generate as model_generate
from learning.registry import ModelRegistry
from legacy_raster.image_upload import load_upload
from model.baseline import generate_document
from reconstruction.engine import reconstruct_image
from vector_engine.export import export_pdf, export_png
from vector_engine.render import render_svg
from vector_engine.validator import sanitize_svg

st.set_page_config(page_title="VectorMind AI — Image to vector", page_icon=":material/gesture:", layout="wide")
REGISTRY = ModelRegistry()
for key, value in {
    "svg": None, "original_svg": None, "source_label": "", "reconstruction_source": "",
    "model_error": None, "original_image": None, "boundary_preview": None,
}.items():
    st.session_state.setdefault(key, value)


def dataset_stats() -> dict:
    manifests = list(Path("datasets").rglob("manifest.json")) if Path("datasets").exists() else []
    return {"versions": len(manifests), "validated": sum(json.loads(path.read_text(encoding="utf-8")).get("statistics", {}).get("total_validated", 0) for path in manifests)}


def generate_experimental(prompt: str) -> tuple[str, str, str | None]:
    """Preserved secondary prompt experiment; it is not the product workflow."""
    active = REGISTRY.active()
    if active and Path(active["checkpoint_path"]).is_file():
        try:
            result = model_generate(prompt, active["checkpoint_path"], device="cpu")
            return result["svg"], active["version"], None
        except Exception as exc:
            return render_svg(generate_document(prompt)), "rule-based-baseline", f"Experimental model output was rejected: {exc}"
    return render_svg(generate_document(prompt)), "rule-based-baseline", None


def set_reconstruction(svg: str, label: str, source: str, original_image=None, boundary_preview=None) -> None:
    st.session_state.svg = sanitize_svg(svg)
    st.session_state.original_svg = st.session_state.svg
    st.session_state.source_label = label
    st.session_state.reconstruction_source = source
    st.session_state.original_image = original_image
    st.session_state.boundary_preview = boundary_preview
    st.session_state.model_error = None


st.title("VectorMind AI")
st.caption("Reconstruct raster images into editable mathematical vector graphics. Local processing only; SVG output is validated before editing or export.")
active_model, stats = REGISTRY.active(), dataset_stats()
with st.sidebar:
    st.subheader("Local status")
    st.write(f"**Reconstruction:** {st.session_state.reconstruction_source or 'Not started'}")
    st.write(f"**Experimental model:** {active_model['version'] if active_model else 'No promoted model'}")
    st.write(f"**Reviewed vector samples:** {stats['validated']}")
    st.info("The primary pipeline uses image analysis, contour reconstruction, and colour regions. No trained image model is claimed or required.")

with st.container(border=True):
    st.subheader("1. Upload and reconstruct an image")
    with st.form("reconstruction_form"):
        upload = st.file_uploader("Raster image", type=["png", "jpg", "jpeg", "webp"], help="PNG, JPG, JPEG, or WebP; maximum 15 MB and 24 megapixels.")
        strategy = st.selectbox("Reconstruction strategy", ["auto", "signature", "logo", "illustration"], format_func=lambda option: option.title())
        detail = st.slider("Geometry detail", min_value=1, max_value=10, value=6, help="Higher detail preserves more contours and creates more editable paths.")
        submitted = st.form_submit_button("Reconstruct vector", type="primary", icon=":material/polyline:", width="stretch")
    if submitted:
        if upload is None:
            st.error("Upload a raster image before starting reconstruction.")
        else:
            try:
                uploaded = load_upload(upload)
                with st.spinner("Analyzing regions, boundaries, geometry, and colours…"):
                    result = reconstruct_image(uploaded.image, strategy, detail)
                set_reconstruction(result.svg, uploaded.name, f"{result.strategy} baseline · {result.region_count} regions", uploaded.image, result.boundary_preview)
                st.success(f"Reconstructed {result.region_count} editable regions using the {result.strategy} strategy.")
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))

with st.expander("Experimental prompt-to-vector", icon=":material/science:"):
    st.caption("This retained experiment is separate from image reconstruction and does not define VectorMind AI's primary workflow.")
    with st.form("experimental_generation_form"):
        prompt = st.text_input("Experimental design description", placeholder="Create a simple geometric mark.")
        generate = st.form_submit_button("Generate experimental draft", icon=":material/auto_awesome:")
    if generate:
        try:
            svg, source, warning = generate_experimental(prompt)
            set_reconstruction(svg, prompt, f"Experimental {source}")
            st.session_state.model_error = warning
            st.success("Generated an experimental editable draft.")
        except ValueError as exc:
            st.error(str(exc))

if not st.session_state.svg:
    st.info("Upload an image to begin image-to-editable-vector reconstruction.")
    st.stop()
if st.session_state.model_error:
    st.warning(st.session_state.model_error)

if st.session_state.original_image is not None:
    original, boundaries = st.columns(2)
    with original:
        st.subheader("Original image")
        st.image(st.session_state.original_image, alt="Original raster image selected for vector reconstruction")
    with boundaries:
        st.subheader("Detected boundaries")
        st.image(st.session_state.boundary_preview, alt="Detected contour boundaries used to create editable vector regions")

left, right = st.columns((3, 2), vertical_alignment="top")
with left:
    st.subheader("2. Editable vector reconstruction")
    try:
        st.image(export_png(st.session_state.svg, 1), alt="Current editable SVG reconstruction")
    except Exception as exc:
        st.warning(f"Preview unavailable: {exc}")
        st.code(st.session_state.svg, language="xml")
    if st.button("Reset edits", icon=":material/restart_alt:"):
        st.session_state.svg = st.session_state.original_svg
        st.rerun()
with right:
    st.subheader("3. Inspect and edit")
    elements = editable_elements(st.session_state.svg)
    if elements:
        choice = st.selectbox("Select vector object", list(range(len(elements))), format_func=lambda i: f"#{i + 1} · {elements[i]['tag']}", key="element_choice")
        selected = elements[choice]
        with st.form("element_editor", border=True):
            fill = st.color_picker("Fill colour", selected["fill"] if selected["fill"].startswith("#") else "#111111")
            stroke = st.color_picker("Stroke colour", selected["stroke"] if selected["stroke"].startswith("#") else "#111111")
            stroke_width = st.number_input("Stroke width", min_value=0.0, value=float(selected["stroke_width"] or 0), step=0.5)
            visible = st.checkbox("Object visible", selected["visible"])
            geometry = st.text_area("Path or coordinate attributes (JSON object)", value=json.dumps(selected["geometry"]), help="Edit supported d, points, x, y, width, height, cx, cy, r, rx, or ry values. Invalid SVG is rejected.")
            apply_edit = st.form_submit_button("Apply object changes", icon=":material/edit:")
        if apply_edit:
            try:
                change = json.loads(geometry)
                change.update({"fill": fill, "stroke": stroke, "stroke-width": stroke_width, "visible": visible})
                st.session_state.svg = edit_svg(st.session_state.svg, {choice: change})
                st.success("Applied validated vector edit.")
            except (ValueError, json.JSONDecodeError) as exc:
                st.error(f"Edit rejected: {exc}")
    layers = editable_layers(st.session_state.svg)
    if layers:
        with st.form("layer_editor", border=True):
            visibility = {layer["index"]: st.checkbox(f"Show {layer['name']}", layer["visible"], key=f"layer_{layer['index']}") for layer in layers}
            if st.form_submit_button("Apply layer visibility", icon=":material/layers:"):
                st.session_state.svg = edit_layers(st.session_state.svg, visibility)
                st.success("Applied validated layer visibility.")

st.subheader("4. Export")
with st.container(horizontal=True):
    st.download_button("Download SVG", st.session_state.svg.encode("utf-8"), "vectormind-reconstruction.svg", "image/svg+xml", icon=":material/download:")
    try:
        st.download_button("Download PNG", export_png(st.session_state.svg, 2), "vectormind-reconstruction.png", "image/png", icon=":material/image:")
        st.download_button("Download PDF", export_pdf(st.session_state.svg), "vectormind-reconstruction.pdf", "application/pdf", icon=":material/picture_as_pdf:")
    except Exception as exc:
        st.warning(f"PNG/PDF export unavailable: {exc}")

st.subheader("Feedback and controlled learning")
st.caption("Feedback preserves reconstruction corrections for human review. Nothing is added to a training set or learned automatically.")
feedback_buttons = st.columns(3)
if feedback_buttons[0].button("Accept", icon=":material/thumb_up:"):
    record_feedback(st.session_state.source_label, st.session_state.original_svg, None, "accepted", st.session_state.reconstruction_source, "unversioned")
    st.success("Acceptance recorded as feedback, not training data.")
if feedback_buttons[1].button("Reject", icon=":material/thumb_down:"):
    record_feedback(st.session_state.source_label, st.session_state.original_svg, None, "rejected", st.session_state.reconstruction_source, "unversioned")
    st.success("Rejection recorded.")
if feedback_buttons[2].button("Submit edited reconstruction", icon=":material/rate_review:"):
    record_feedback(st.session_state.source_label, st.session_state.original_svg, st.session_state.svg, "edited", st.session_state.reconstruction_source, "unversioned")
    st.success("Edited reconstruction is pending human review; it was not added to training data.")
with st.expander("Review pending feedback candidates"):
    candidates = [item for item in list_candidates() if item.get("candidate_status") == "pending_review"]
    if not candidates:
        st.info("No pending edited candidates.")
    else:
        candidate = st.selectbox("Candidate", candidates, format_func=lambda item: f"{item['id']} — {item['prompt'][:60]}")
        reviewer = st.text_input("Reviewer name", key="reviewer_name")
        rights = st.text_input("License or rights note", key="rights_note")
        version = st.text_input("New dataset version", value="0.1.0-feedback", key="feedback_dataset_version")
        if st.button("Approve candidate into dataset", icon=":material/verified:"):
            try:
                sample = approve_candidate(candidate["id"], reviewer, rights, Path("datasets") / f"approved-{version}", version)
                st.success(f"Approved {sample['sample_id']} into dataset version {version}. Train and evaluate separately before promotion.")
            except (ValueError, OSError) as exc:
                st.error(f"Approval rejected: {exc}")
with st.expander("View editable SVG source"):
    st.code(st.session_state.svg, language="xml")
