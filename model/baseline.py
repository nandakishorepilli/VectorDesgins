"""Offline direct-geometry baseline used until a trainable model is introduced."""
from __future__ import annotations

import re

from model.schema import Circle, Polygon, VectorDocument


def _palette(prompt: str) -> tuple[str, str]:
    prompt = prompt.lower()
    if "red" in prompt:
        return "#c62828", "#ffffff"
    if "blue" in prompt:
        return "#1565c0", "#ffffff"
    if "green" in prompt:
        return "#2e7d32", "#ffffff"
    if "gold" in prompt or "yellow" in prompt:
        return "#f9a825", "#111111"
    return "#111111", "#ffffff"


def _title(prompt: str) -> str:
    words = re.sub(r"[^a-zA-Z0-9 ]", "", prompt).strip().split()
    return " ".join(words[:8]) or "Untitled vector"


def generate_document(prompt: str) -> VectorDocument:
    """Generate a simple direct-geometry draft for the local UI baseline."""
    if not prompt or not prompt.strip():
        raise ValueError("Describe the vector graphic you want to create.")
    primary, accent = _palette(prompt)
    if "wolf" in prompt.lower():
        primitives = (
            Polygon(((112, 410), (150, 126), (222, 198), (256, 82), (290, 198), (362, 126), (400, 410), (256, 456)), primary, name="wolf silhouette"),
            Polygon(((170, 288), (256, 214), (342, 288), (256, 410)), accent, name="wolf face"),
            Polygon(((202, 292), (236, 312), (218, 328)), primary, name="left face mark"),
            Polygon(((310, 292), (276, 312), (294, 328)), primary, name="right face mark"),
            Circle(218, 268, 10, primary, name="left eye"),
            Circle(294, 268, 10, primary, name="right eye"),
            Polygon(((256, 332), (278, 360), (256, 376), (234, 360)), primary, name="nose"),
        )
    else:
        primitives = (
            Circle(256, 256, 186, primary, name="outer form"),
            Polygon(((256, 126), (348, 348), (256, 302), (164, 348)), accent, name="central mark"),
            Circle(256, 256, 40, primary, name="center"),
        )
    return VectorDocument(primitives=primitives, title=_title(prompt))
