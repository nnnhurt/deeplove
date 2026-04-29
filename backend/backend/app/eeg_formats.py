"""Допустимые расширения для загрузки ЭЭГ (согласовано с конвертером / API)."""

from __future__ import annotations


def is_eeg_filename(filename: str) -> bool:
    n = filename.lower()
    return bool(
        n.endswith(".fif")
        or n.endswith(".fif.gz")
        or n.endswith(".vhdr")
        or n.endswith(".vmrk")
        or n.endswith(".vmrb")
    )


def eeg_extensions_human() -> str:
    return ".fif, .fif.gz, .vhdr, .vmrk, .vmrb"
