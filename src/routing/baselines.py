"""Baseline B0–B2 và hàm đánh giá dùng chung cho mọi chính sách định tuyến (Tuần 3).

Một chính sách định tuyến được biểu diễn bằng vector bool `use_strong` (True = gọi m_s)
trên một tập truy vấn; mọi chính sách dùng cùng hàm `evaluate` để tính S(π), C(π),
tỷ lệ gọi mô hình mạnh, tỷ lệ tiết kiệm so với B1, PGR và IBC (mục 2.2.4 của báo cáo).
"""
from __future__ import annotations

import numpy as np


def b0_always_cheap(n: int) -> np.ndarray:
    """B0: luôn chọn mô hình yếu (rẻ)."""
    return np.zeros(n, dtype=bool)


def b1_always_strong(n: int) -> np.ndarray:
    """B1: luôn chọn mô hình mạnh."""
    return np.ones(n, dtype=bool)


def b2_random(n: int, p: float, seed: int) -> np.ndarray:
    """B2: chọn mô hình mạnh với xác suất p, độc lập với nội dung truy vấn."""
    rng = np.random.default_rng(seed)
    return rng.random(n) < p


def oracle(s_strong: np.ndarray, s_weak: np.ndarray) -> np.ndarray:
    """Oracle (tham chiếu, không triển khai được): gọi m_s chỉ khi m_s có điểm cao hơn hẳn."""
    return s_strong > s_weak


def evaluate(use_strong, s_strong, s_weak, c_strong, c_weak) -> dict:
    """Tính các chỉ số của một chính sách trên cùng một tập truy vấn."""
    use_strong = np.asarray(use_strong, dtype=bool)
    s = np.where(use_strong, s_strong, s_weak)
    c = np.where(use_strong, c_strong, c_weak)
    S, C = float(s.mean()), float(c.mean())
    S0, S1 = float(np.mean(s_weak)), float(np.mean(s_strong))
    C0, C1 = float(np.mean(c_weak)), float(np.mean(c_strong))
    return dict(
        n=int(len(s)),
        diem_tb=S,
        chi_phi_tb_usd=C,
        tong_chi_phi_usd=float(c.sum()),
        ty_le_goi_manh=float(use_strong.mean()),
        tiet_kiem_so_voi_B1=1.0 - C / C1,
        PGR=(S - S0) / (S1 - S0) if S1 != S0 else float("nan"),
        IBC=(S - S0) / (C - C0) if C != C0 else float("nan"),
    )


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05):
    """Khoảng tin cậy bootstrap (percentile) cho giá trị trung bình, lấy mẫu lại theo truy vấn."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
