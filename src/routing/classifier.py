"""M2 – Bộ phân loại nhẹ (Tuần 5): Logistic Regression trên TF-IDF của prompt.

y(q) = 1 nếu s(q, m_s) > s(q, m_w), tức mô hình yếu không đủ tốt. Hai cách ra quyết định:
    điểm(q) = P(y=1 | q)                     (ngưỡng xác suất, như RouteLLM / Hybrid LLM)
    điểm(q) = P(y=1 | q) / Δĉ(q)             (xét chi phí, tương ứng tỷ số Δs/Δc của M1)
với Δĉ(q) là chi phí tăng thêm dự đoán bằng Ridge trên log Δc, cùng đặc trưng. Gọi m_s khi điểm ≥ ngưỡng.
Không dùng câu trả lời hay chi phí thực của truy vấn cần định tuyến.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder


class TextFeatures:
    """TF-IDF từ/cặp từ + log độ dài; tùy chọn thêm one-hot nhãn tác vụ con."""

    def __init__(self, tfidf: dict, nhan_tac_vu: bool):
        kw = dict(tfidf); kw["ngram_range"] = tuple(kw["ngram_range"])
        self.vec, self.nhan = TfidfVectorizer(**kw), nhan_tac_vu
        self.ohe = OneHotEncoder(handle_unknown="ignore")

    def fit(self, df):
        self.vec.fit(df.text)
        self.mu_, self.sd_ = np.log1p(df.len_tok).mean(), np.log1p(df.len_tok).std()
        if self.nhan:
            self.ohe.fit(df[["eval_name"]])
        return self

    def transform(self, df):
        x = [self.vec.transform(df.text), sp.csr_matrix(((np.log1p(df.len_tok) - self.mu_) / self.sd_).to_numpy()[:, None])]
        if self.nhan:
            x.append(self.ohe.transform(df[["eval_name"]]))
        return sp.hstack(x).tocsr()


def fit_prob(X, y, C: float, seed: int) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(X, y)


def fit_cost(X, dc, alpha: float) -> Ridge:
    return Ridge(alpha=alpha).fit(X, np.log(np.clip(dc, 1e-6, None)))


def score(prob: np.ndarray, log_dc: np.ndarray, theo_chi_phi: bool) -> np.ndarray:
    return prob / np.exp(log_dc) if theo_chi_phi else prob


def apgr_cost(cost: np.ndarray, pgr: np.ndarray, c0: float, c1: float) -> float:
    """Như APGR nhưng trục hoành là chi phí chuẩn hóa (C − C0)/(C1 − C0); đường nội suy B0–B1 cho 0,5."""
    x = np.concatenate([[0.0], (np.asarray(cost, float) - c0) / (c1 - c0), [1.0]])
    y = np.concatenate([[0.0], np.asarray(pgr, float), [1.0]])
    o = np.argsort(x, kind="stable")
    return float(np.trapezoid(y[o], x[o]))
