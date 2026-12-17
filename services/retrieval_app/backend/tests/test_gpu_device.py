"""Unit test cho pick_device() — model CHỈ chạy GPU, không lùi về CPU.

Máy dùng chung nên VRAM lúc có lúc không; các test này khoá lại hành vi
"không có GPU đủ VRAM thì ném GpuUnavailableError" thay vì âm thầm trả 'cpu'.
"""
import subprocess

import pytest

from config import settings


def test_khong_gpu_nao_du_vram_nem_loi(monkeypatch):
    monkeypatch.setattr(settings, "SIGCLIP_GPU_ID", None)
    monkeypatch.setattr(settings, "MIN_FREE_VRAM_MB", 2500)
    monkeypatch.setattr(
        subprocess, "check_output",
        lambda *a, **k: b"0, 200\n1, 93\n2, 1696\n",
    )
    with pytest.raises(settings.GpuUnavailableError):
        settings.pick_device()


def test_co_gpu_du_vram_tra_ve_cuda_idx(monkeypatch):
    monkeypatch.setattr(settings, "SIGCLIP_GPU_ID", None)
    monkeypatch.setattr(settings, "MIN_FREE_VRAM_MB", 2500)
    monkeypatch.setattr(
        subprocess, "check_output",
        lambda *a, **k: b"0, 200\n1, 4000\n2, 1696\n",
    )
    assert settings.pick_device() == "cuda:1"


def test_nvidia_smi_loi_nem_gpu_unavailable(monkeypatch):
    monkeypatch.setattr(settings, "SIGCLIP_GPU_ID", None)

    def boom(*a, **k):
        raise subprocess.CalledProcessError(1, "nvidia-smi")

    monkeypatch.setattr(subprocess, "check_output", boom)
    with pytest.raises(settings.GpuUnavailableError):
        settings.pick_device()


def test_sigclip_gpu_id_dat_thi_dung_luon_khong_goi_nvidia_smi(monkeypatch):
    monkeypatch.setattr(settings, "SIGCLIP_GPU_ID", "3")

    def boom(*a, **k):
        raise AssertionError("khong duoc goi nvidia-smi khi da co SIGCLIP_GPU_ID")

    monkeypatch.setattr(subprocess, "check_output", boom)
    assert settings.pick_device() == "cuda:3"
