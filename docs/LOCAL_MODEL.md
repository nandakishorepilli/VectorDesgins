# Experimental local prompt-to-vector model

> This document describes a preserved research experiment, not VectorMind AI's primary product workflow. The application is an image-to-editable-vector reconstruction system. Any future image model should produce segmentation/boundary evidence for `reconstruction/` and must pass the same Vector IR validation described here.

## Phase 5 reconstruction-model interfaces

`learning/reconstruction.py` defines the current image-model boundary. A compatible segmentation/boundary model returns `ReconstructionPrediction`: integer region labels, an aligned boundary map, and an RGB palette. `prediction_to_svg()` passes those regions back to `reconstruction.reconstruct_image`; the model never emits SVG directly.

The module also supplies grouped split assignment and offline metrics (IoU, Dice, boundary F-score, Chamfer distance, colour error, and SVG complexity). `prepare` validates a paired dataset and writes `training-plan.json` with model source/license and split assignments. It does **not** download weights, create a checkpoint, or run training. Select a suitably licensed pretrained segmentation/boundary architecture and implement a narrow `ReconstructionModel` adapter before fine-tuning.

## Design decision

| Option | Strength | Cost/risk | Decision |
| --- | --- | --- | --- |
| Direct SVG command prediction | Covers arbitrary SVG/XML | XML, CSS, IDs, transforms, external-reference safety, and many equivalent serializations waste a small model's capacity; syntactic errors are common | Not the training target |
| Structured VectorMind IR prediction | Small fixed grammar, validated output, canonical coordinates, explicit layers/paint/stroke/path fields, directly editable output | Does not cover all SVG features yet | Chosen |

The model emits a quantized program for the Part 2A JSON IR, not raw SVG. It preserves layers; circle/ellipse/rect/polygon/path primitives; `M/L/Q/C/Z`; coordinates and Bézier controls; RGB/none fills/strokes; and stroke widths. The decoder regenerates safe IDs and validates before SVG rendering. This follows the useful idea in vector-generation research of using command-oriented, quantized representations rather than treating an SVG as arbitrary text; DeepSVG specifically models commands and quantizes coordinates. [DeepSVG (NeurIPS 2020)](https://proceedings.neurips.cc/paper_files/paper/2020/file/bcf9d6bd14a2095866ce8c950b702341-Paper.pdf)

## Architecture and hardware

`learning/model.py` is a conditional encoder-decoder Transformer: a prompt word-token encoder attends into an autoregressive vector-program decoder. Default width 192, 4 heads, 2 encoder + 2 decoder blocks, batch size 1, gradient accumulation 16, sequence cap 512, and zero data-loader workers are selected for a 4 GB RTX 3050 Laptop. CUDA AMP is enabled only when CUDA is available; PyTorch recommends saving the AMP scaler state for resumable AMP training. [PyTorch AMP guidance](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html)

Install PyTorch yourself using the selector at [pytorch.org](https://pytorch.org/get-started/locally/) for the installed NVIDIA driver/CUDA runtime, then install project requirements. VectorMind does not download weights, data, or frameworks automatically. A CPU build works for tests/small experiments but will be slow.

## Commands

```powershell
python -m learning.train .\datasets\approved --output-dir .\checkpoints --version v0.1 --epochs 20 --batch-size 1 --gradient-accumulation 16 --learning-rate 0.0003
python -m learning.inference "Create a simple cartoon cat with blue eyes and black outlines." v0.1-epoch020 --checkpoints-dir .\checkpoints --output cat.svg
python -m learning.evaluate .\datasets\approved v0.1-epoch020 --checkpoints-dir .\checkpoints --output evaluation.json
```

Training refuses to run with no validated samples. Checkpoints are local, versioned, atomic writes; an existing version is never overwritten unless code explicitly requests it. Resume with `--resume VERSION_OR_PATH`. Evaluation reports validity and generation time. Coordinate alignment, rendering similarity, and prompt relevance stay explicitly unscored until an agreed benchmark metric and human review protocol exist.
