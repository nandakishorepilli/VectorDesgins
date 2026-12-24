"""Deterministic grammar tokenizer for the restricted VectorMind IR.

It intentionally serializes geometry, not XML/SVG text.  Identifiers and
relationships are regenerated during decoding because they are implementation
details rather than visual geometry.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any, Iterable

from vector_engine.validator import validate_document

SPECIAL = ("<pad>", "<bos>", "<eos>", "<unk>")
GRAMMAR = ("<doc>", "<layer>", "</layer>", "<shape>", "</shape>", "circle", "ellipse", "rect", "polygon", "path", "fill", "stroke", "none", "sw", "cx", "cy", "r", "rx", "ry", "x", "y", "w", "h", "point", "m", "l", "q", "c", "z")
WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


class VectorTokenizer:
    """Word encoder plus a fixed, quantized vector-program grammar."""

    def __init__(self, token_to_id: dict[str, int] | None = None, resolution: int = 256):
        if resolution < 2:
            raise ValueError("resolution must be at least 2")
        self.resolution = resolution
        if token_to_id is None:
            tokens = list(SPECIAL) + list(GRAMMAR)
            tokens += [f"n:{value}" for value in range(resolution)]
            tokens += [f"r:{value}" for value in range(256)] + [f"g:{value}" for value in range(256)] + [f"b:{value}" for value in range(256)]
            token_to_id = {token: index for index, token in enumerate(tokens)}
        self.token_to_id = token_to_id
        self.id_to_token = {value: key for key, value in token_to_id.items()}
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = (self.token_to_id[item] for item in SPECIAL)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def build(cls, descriptions: Iterable[str], resolution: int = 256, min_frequency: int = 1) -> "VectorTokenizer":
        tokenizer = cls(resolution=resolution)
        counts = Counter(word for text in descriptions for word in WORD.findall(text.lower()))
        for word in sorted(word for word, count in counts.items() if count >= min_frequency):
            tokenizer.token_to_id.setdefault(f"word:{word}", len(tokenizer.token_to_id))
        tokenizer.id_to_token = {value: key for key, value in tokenizer.token_to_id.items()}
        return tokenizer

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"resolution": self.resolution, "token_to_id": self.token_to_id}, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "VectorTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({str(key): int(value) for key, value in data["token_to_id"].items()}, int(data["resolution"]))

    def _ids(self, tokens: Iterable[str]) -> list[int]:
        return [self.token_to_id.get(token, self.unk_id) for token in tokens]

    def encode_text(self, text: str, max_length: int = 64) -> list[int]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Prompt must be non-empty text.")
        return self._ids(["<bos>"] + [f"word:{word}" for word in WORD.findall(text.lower())][: max_length - 2] + ["<eos>"])

    def _number(self, value: float, canvas: float) -> str:
        return f"n:{max(0, min(self.resolution - 1, round(float(value) / canvas * (self.resolution - 1))))}"

    def _paint(self, colour: str) -> list[str]:
        if colour == "none":
            return ["none"]
        value = colour.lstrip("#")
        if len(value) == 3:
            value = "".join(item * 2 for item in value)
        return [f"r:{int(value[0:2], 16)}", f"g:{int(value[2:4], 16)}", f"b:{int(value[4:6], 16)}"]

    def encode_vector(self, document: dict[str, Any], max_length: int = 512) -> list[int]:
        document = validate_document(document)
        width, height = document["canvas"]["width"], document["canvas"]["height"]
        tokens = ["<bos>", "<doc>"]
        for layer in document["layers"]:
            tokens.append("<layer>")
            for shape in layer["shapes"]:
                tokens += ["<shape>", shape["type"], "fill", *self._paint(shape["fill"]), "stroke", *self._paint(shape["stroke"]), "sw", self._number(shape["stroke_width"], max(width, height))]
                kind = shape["type"]
                fields = {"circle": ("cx", "cy", "r"), "ellipse": ("cx", "cy", "rx", "ry"), "rect": ("x", "y", "w", "h")}
                if kind in fields:
                    source = {"w": "width", "h": "height"}
                    for field in fields[kind]:
                        tokens += [field, self._number(shape[source.get(field, field)], width if field in {"cx", "x", "w", "r", "rx"} else height)]
                elif kind == "polygon":
                    for point in shape["points"]:
                        tokens += ["point", self._number(point["x"], width), self._number(point["y"], height)]
                else:
                    for command in shape["commands"]:
                        tokens.append(command["cmd"].lower())
                        for field in ("x1", "y1", "x2", "y2", "x", "y"):
                            if field in command:
                                tokens.append(self._number(command[field], width if field.startswith("x") else height))
                tokens.append("</shape>")
            tokens.append("</layer>")
        tokens.append("<eos>")
        if len(tokens) > max_length:
            raise ValueError(f"Vector program has {len(tokens)} tokens; maximum is {max_length}.")
        return self._ids(tokens)

    def _token(self, values: list[str], index: int, expected: str | None = None) -> tuple[str, int]:
        if index >= len(values):
            raise ValueError("Unexpected end of vector program.")
        value = values[index]
        if expected is not None and value != expected:
            raise ValueError(f"Expected {expected}, found {value}.")
        return value, index + 1

    def _read_number(self, values: list[str], index: int, canvas: int) -> tuple[float, int]:
        token, index = self._token(values, index)
        if not token.startswith("n:"):
            raise ValueError("Expected a quantized number.")
        return int(token[2:]) / (self.resolution - 1) * canvas, index

    def _read_paint(self, values: list[str], index: int) -> tuple[str, int]:
        token, index = self._token(values, index)
        if token == "none":
            return "none", index
        if not token.startswith("r:"):
            raise ValueError("Expected paint value.")
        red = int(token[2:]); green, index = self._token(values, index); blue, index = self._token(values, index)
        if not green.startswith("g:") or not blue.startswith("b:"):
            raise ValueError("Malformed RGB paint.")
        return f"#{red:02x}{int(green[2:]):02x}{int(blue[2:]):02x}", index

    def decode_vector(self, ids: Iterable[int], canvas_size: int = 256) -> dict[str, Any]:
        values = [self.id_to_token.get(int(value), "<unk>") for value in ids]
        values = [value for value in values if value != "<pad>"]
        if not values or values[0] != "<bos>":
            raise ValueError("Vector program must start with <bos>.")
        index = 1; _, index = self._token(values, index, "<doc>")
        layers: list[dict[str, Any]] = []; shape_count = 0
        while index < len(values) and values[index] != "<eos>":
            _, index = self._token(values, index, "<layer>")
            shapes: list[dict[str, Any]] = []
            while index < len(values) and values[index] != "</layer>":
                _, index = self._token(values, index, "<shape>"); kind, index = self._token(values, index)
                if kind not in {"circle", "ellipse", "rect", "polygon", "path"}:
                    raise ValueError("Unknown shape type.")
                _, index = self._token(values, index, "fill"); fill, index = self._read_paint(values, index)
                _, index = self._token(values, index, "stroke"); stroke, index = self._read_paint(values, index)
                _, index = self._token(values, index, "sw"); stroke_width, index = self._read_number(values, index, canvas_size)
                shape_count += 1; shape: dict[str, Any] = {"id": f"shape{shape_count}", "type": kind, "fill": fill, "stroke": stroke, "stroke_width": stroke_width}
                fields = {"circle": ("cx", "cy", "r"), "ellipse": ("cx", "cy", "rx", "ry"), "rect": ("x", "y", "w", "h")}
                if kind in fields:
                    rename = {"w": "width", "h": "height"}
                    for field in fields[kind]:
                        _, index = self._token(values, index, field); value, index = self._read_number(values, index, canvas_size)
                        shape[rename.get(field, field)] = value
                elif kind == "polygon":
                    points = []
                    while values[index] == "point":
                        index += 1; x, index = self._read_number(values, index, canvas_size); y, index = self._read_number(values, index, canvas_size); points.append({"x": x, "y": y})
                    shape["points"] = points
                else:
                    commands = []
                    arity = {"m": ("x", "y"), "l": ("x", "y"), "q": ("x1", "y1", "x", "y"), "c": ("x1", "y1", "x2", "y2", "x", "y"), "z": ()}
                    while values[index] in arity:
                        command, index = self._token(values, index); item = {"cmd": command.upper()}
                        for field in arity[command]:
                            item[field], index = self._read_number(values, index, canvas_size)
                        commands.append(item)
                    shape["commands"] = commands
                _, index = self._token(values, index, "</shape>"); shapes.append(shape)
            _, index = self._token(values, index, "</layer>")
            if shapes:
                layers.append({"id": f"layer{len(layers) + 1}", "name": f"Layer {len(layers) + 1}", "shapes": shapes})
        _, index = self._token(values, index, "<eos>")
        if index != len(values) or not layers:
            raise ValueError("Malformed or empty vector program.")
        return validate_document({"schema_version": "1.0", "canvas": {"width": canvas_size, "height": canvas_size, "view_box": [0, 0, canvas_size, canvas_size]}, "layers": layers, "title": "Model prediction"})
