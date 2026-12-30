"""Canonical CADBench (DeCoDELab/CADBench) splits, modalities, and HF schema."""

from __future__ import annotations

HF_REPO = "DeCoDELab/CADBench"

# Official HuggingFace split names -> human family descriptions
SPLITS: dict[str, str] = {
    "benchB": "DeepCAD (extrude-only)",
    "benchF": "Fusion 360 Gallery",
    "benchE": "ABC (sketch-extrude)",
    "benchA": "ABC (non-extrude / general)",
    "benchM": "MCB (mechanical components)",
    "benchO": "Objaverse (general 3D)",
}

# HF split name -> parquet shard filename prefix (dataset card `configs`)
HF_FILE_PREFIX: dict[str, str] = {
    "benchB": "bench0",
    "benchF": "bench0F",
    "benchE": "bench1A",
    "benchA": "bench1B",
    "benchM": "bench2",
    "benchO": "bench3",
}

ALL_SPLITS: tuple[str, ...] = tuple(SPLITS.keys())

# Modality dir name -> (HF dataset column, file extension)
MODALITIES: dict[str, tuple[str, str]] = {
    "singleview": ("singleview_image", "png"),
    "multiview": ("multiview_image", "png"),
    "pbr": ("pbr", "png"),
    "mesh": ("stl", "stl"),
    "noisy_mesh": ("noisy_stl", "stl"),
}

IMAGE_MODALITIES: tuple[str, ...] = ("singleview", "multiview", "pbr")
MESH_MODALITIES: tuple[str, ...] = ("mesh", "noisy_mesh")
