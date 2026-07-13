"""Silero VAD filter — same logic as Wing process_audio._vad_silero_filter.

Standalone so the case-study path does not import speechbrain via process_audio.
"""
from __future__ import annotations

import os

import torch


def load_silero() -> tuple:
    hub_dir = torch.hub.get_dir()
    repo_dir = os.path.join(hub_dir, "snakers4_silero-vad_master")
    source = "local" if os.path.exists(repo_dir) else "github"
    repo = repo_dir if source == "local" else "snakers4/silero-vad"
    model, utils = torch.hub.load(
        repo_or_dir=repo,
        model="silero_vad",
        source=source,
        trust_repo=True,
    )
    return model, utils


def vad_filter_waveform(
    y: torch.Tensor,
    model,
    utils,
    sr: int,
    vad_cfg: dict,
) -> tuple[torch.Tensor | None, list, str | None]:
    get_speech_timestamps, _, _, _, collect_chunks = utils
    timestamps = get_speech_timestamps(
        y,
        model,
        sampling_rate=sr,
        threshold=vad_cfg.get("threshold", 0.5),
    )
    if not timestamps:
        return None, [], "VAD (filter): no speech detected"
    speech = collect_chunks(timestamps, y)
    return speech, timestamps, None
