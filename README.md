# VectorMind AI

VectorMind AI is a local text-to-vector workbench.

Local ML-powered mathematical vector generation.

`description → structured VectorMind IR → validated SVG → editable/exportable vector graphic`

The app uses a promoted local ML checkpoint only when one exists in the local model registry. This checkout has no approved samples, trained checkpoint, or promoted ML model, so it uses the deterministic local baseline. No cloud inference, paid API, automatic dataset download, or automatic training is used.

## Architecture

- `model/` — deterministic baseline and typed geometry.
- `vector_engine/` — strict IR validation, SVG serialization, sanitization, preview, and exports.
- `editor/` — safe element/layer visibility, color, stroke, and supported geometry-attribute editing.
- `data/` — licensed SVG import, normalizing, manifests, and split utilities.
- `learning/` — optional PyTorch Transformer, tokenizer, training, evaluation, inference, feedback candidates, and model registry.
- `benchmarks/` — frozen benchmark specification; empty until held-out approved samples exist.

## Installation and running

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Run tests with `.\.venv\Scripts\pytest.exe -q`.

For ML features, install a user-selected PyTorch build for the installed NVIDIA driver from [pytorch.org](https://pytorch.org/get-started/locally/), then install `requirements-ml.txt`. The project never downloads it automatically. See [docs/LOCAL_MODEL.md](docs/LOCAL_MODEL.md) for 4 GB RTX 3050 settings.

## Using the application

1. Enter a design description and select **Generate vector**.
2. Inspect the validated SVG preview.
3. Select an element to change fill/stroke, width, visibility, or supported path/geometry values. Layers can be hidden/shown.
4. Download SVG, PNG, or PDF. SVG remains the source of truth.
5. Record **Accept**, **Reject**, or **Submit edited design** feedback.

Preview/PNG/PDF availability depends on a working CairoSVG/Cairo installation. SVG download/editing remains available when preview rendering is unavailable.

## Dataset preparation

No filename is treated as a description. Import only reviewed, properly licensed source SVGs:

```powershell
python -m data.dataset import .\incoming-svg .\datasets\approved .\metadata.json --version 0.1.0
python -m data.dataset manifest .\datasets\approved --version 0.1.0
```

Read [data/README.md](data/README.md) for metadata, supported SVG subset, licensing, reports, and inspection commands.

## Local training and inference

After an approved corpus exists:

```powershell
python -m learning.train .\datasets\approved --output-dir .\checkpoints --version v0.1 --epochs 20 --batch-size 1 --gradient-accumulation 16
python -m learning.evaluate .\datasets\approved v0.1-epoch020 --checkpoints-dir .\checkpoints --output evaluation.json
python -m learning.inference "Create a simple cartoon cat with blue eyes and black outlines." v0.1-epoch020 --checkpoints-dir .\checkpoints --output cat.svg
```

Training refuses an empty dataset. Evaluation does not fabricate relevance, coordinate-accuracy, or rendered-similarity scores without a suitable benchmark protocol.

## Controlled feedback, retraining, and versions

Feedback is append-only in `feedback/feedback.jsonl` and records prompt, generated SVG, corrected SVG (only for edits), category, model/dataset versions, and timestamp.

- Accept/reject actions are never training targets.
- Only an edited SVG becomes a `pending_review` candidate.
- A reviewer must provide a name and license/rights note to approve it into a new dataset version.
- Training is always a separate user action.
- Register an evaluated checkpoint in `model_registry.json`; it remains a candidate until a named reviewer supplies a passing benchmark comparison.
- Promotion never overwrites a prior checkpoint. Rollback restores an existing non-active registered version with a reviewer and reason.

## Troubleshooting

- **“No validated samples exist”**: curate/import reviewed SVGs before training.
- **PyTorch missing**: install a local CPU or NVIDIA-compatible CUDA build manually; the app baseline still works without it.
- **Preview/export unavailable**: install a Windows Cairo runtime compatible with CairoSVG, or use SVG download directly.
- **Edit rejected**: restore valid JSON geometry attributes and supported SVG values; safety validation rejects unsafe SVG.

Current constraints and evidence are maintained in [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md).
