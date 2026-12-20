"""M1 – Định tuyến dựa trên quy tắc (rule-based), Tuần 4.

Ý tưởng: chia truy vấn thành các "ô" (cell) theo đặc trưng có sẵn TRƯỚC khi gọi mô hình
(nhóm tác vụ, tác vụ con, độ dài prompt). Trên dữ liệu huấn luyện, mỗi ô có
    Δs = TB(s_strong − s_weak)   (lợi ích chất lượng khi gọi m_s)
    Δc = TB(c_strong − c_weak)   (chi phí tăng thêm, USD/truy vấn)
Quy tắc: gọi m_s cho ô có Δs > 0 và Δs/Δc ≥ λ. λ (điểm/USD) là "mức sẵn lòng chi trả";
quét λ cho một đường cong chi phí – chất lượng (tương đương tham lam knapsack theo tỷ số).

Mọi ngưỡng (biên khoảng độ dài, bảng ô, λ) chỉ học trên development.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _bin_edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Biên trong (n_bins-1 giá trị) theo phân vị của x, bỏ trùng."""
    if n_bins <= 1:
        return np.array([])
    q = np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.unique(q)


class CellRouter:
    """Bộ định tuyến theo ô.

    kieu:
        "L"  – chỉ độ dài prompt, n_bins khoảng theo phân vị;
        "T"  – nhóm tác vụ (7 benchmark);
        "TL" – nhóm tác vụ × n_bins khoảng độ dài (biên tính riêng cho từng nhóm);
        "S"  – tác vụ con (eval_name); ô có ít hơn n_min mẫu huấn luyện lùi về nhóm tác vụ.
    """

    def __init__(self, kieu: str, n_bins: int = 4, n_min: int = 30):
        self.kieu, self.n_bins, self.n_min = kieu, n_bins, n_min

    # ---- gán ô ----
    def _cells(self, df: pd.DataFrame) -> np.ndarray:
        k = self.kieu
        if k == "L":
            b = np.searchsorted(self.edges_["__all__"], df["len_tok"].to_numpy(float), side="right")
            return np.array([f"L{i}" for i in b], dtype=object)
        if k == "T":
            return df["family"].astype(str).to_numpy(object)
        if k == "TL":
            out = []
            for f, l in zip(df["family"].astype(str), df["len_tok"].to_numpy(float)):
                e = self.edges_.get(f, np.array([]))
                out.append(f"{f}|L{int(np.searchsorted(e, l, side='right'))}")
            return np.array(out, dtype=object)
        if k == "S":
            sub = df["eval_name"].astype(str).to_numpy(object)
            fam = df["family"].astype(str).to_numpy(object)
            return np.array([s if s in self.keep_sub_ else f for s, f in zip(sub, fam)], dtype=object)
        raise ValueError(k)

    def fit(self, df, ss, sw, cs, cw):
        self.edges_, self.keep_sub_ = {}, set()
        if self.kieu == "L":
            self.edges_["__all__"] = _bin_edges(df["len_tok"].to_numpy(float), self.n_bins)
        elif self.kieu == "TL":
            for f, g in df.groupby("family"):
                self.edges_[str(f)] = _bin_edges(g["len_tok"].to_numpy(float), self.n_bins)
        elif self.kieu == "S":
            vc = df["eval_name"].astype(str).value_counts()
            self.keep_sub_ = set(vc[vc >= self.n_min].index)
        cell = self._cells(df)
        t = pd.DataFrame(dict(o=cell, ds=ss - sw, dc=cs - cw)).groupby("o").agg(
            n=("ds", "size"), delta_s=("ds", "mean"), delta_c=("dc", "mean"))
        t["ty_so"] = np.where(t.delta_s > 0, t.delta_s / t.delta_c.clip(lower=1e-12), -np.inf)
        # ô gặp lần đầu ở dữ liệu mới (không có ở huấn luyện) – lùi về tỷ số chung của tập huấn luyện
        ds_all, dc_all = float(np.mean(ss - sw)), float(np.mean(cs - cw))
        self.default_ratio_ = ds_all / dc_all if ds_all > 0 else -np.inf
        self.table_ = t.sort_values("ty_so", ascending=False)
        return self

    def ratio(self, df) -> np.ndarray:
        """Tỷ số Δs/Δc (học trên huấn luyện) của ô chứa từng truy vấn."""
        r = self.table_["ty_so"].to_dict()
        return np.array([r.get(c, self.default_ratio_) for c in self._cells(df)], dtype=float)

    def route(self, df, lam: float) -> np.ndarray:
        """True = gọi mô hình mạnh."""
        return self.ratio(df) >= lam


def apgr(call_rate: np.ndarray, pgr: np.ndarray) -> float:
    """Diện tích dưới đường PGR theo tỷ lệ gọi m_s, thêm hai đầu mút (0,0) và (1,1), hình thang."""
    x = np.concatenate([[0.0], np.asarray(call_rate, float), [1.0]])
    y = np.concatenate([[0.0], np.asarray(pgr, float), [1.0]])
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))
