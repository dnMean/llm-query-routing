"""Nạp dữ liệu dùng chung cho Tuần 5 (cùng quy tắc với script Tuần 3–4)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

_TIEN_TO = [("mmlu-", "MMLU"), ("hellaswag", "HellaSwag"), ("winogrande", "Winogrande"),
            ("arc-challenge", "ARC-Challenge"), ("grade-school-math", "GSM8K"),
            ("mbpp", "MBPP"), ("mtbench", "MT-Bench")]


def family(t) -> str:
    for k, v in _TIEN_TO:
        if str(t).startswith(k):
            return v
    return "Khác"


def to_text(v) -> str:
    if isinstance(v, (list, tuple, np.ndarray)):
        return "\n".join(map(str, v))
    return "" if v is None else str(v)


def load_split(root: Path, cfg: dict, phan_vung: str) -> pd.DataFrame:
    """Trả về một phân vùng ('dev' hoặc 'test') của 7 bộ, kèm family, text, len_tok, ss, sw, cs, cw."""
    raw = root / cfg["du_lieu"]
    sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    if sha != cfg["sha256"]:
        raise SystemExit(f"Mã băm dữ liệu không khớp cấu hình: {sha}")
    s, w = cfg["mo_hinh_manh"], cfg["mo_hinh_yeu"]
    df = pd.read_pickle(raw)
    split = pd.read_csv(root / cfg["bang_chia"])
    df = df.merge(split[["sample_id", "_group", "split"]], on="sample_id", how="left", validate="one_to_one")
    df["family"] = df["eval_name"].map(family)
    d = df[df.family.isin(cfg["pham_vi"]) & (df.split == phan_vung)].reset_index(drop=True)
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    text = [to_text(v) for v in d["prompt"]]
    return pd.DataFrame(dict(
        sample_id=d.sample_id, _group=d._group.astype(str), split=d.split, family=d.family,
        eval_name=d.eval_name.astype(str), text=text,
        len_tok=[float(len(enc.encode(t, disallowed_special=()))) for t in text],
        ss=pd.to_numeric(d[s]).astype(float), sw=pd.to_numeric(d[w]).astype(float),
        cs=pd.to_numeric(d[f"{s}|total_cost"]).astype(float), cw=pd.to_numeric(d[f"{w}|total_cost"]).astype(float)))


def folds(group: pd.Series, k: int) -> np.ndarray:
    """Fold = MD5(_group) mod k, giống Tuần 4."""
    return group.map(lambda g: int(hashlib.md5(g.encode()).hexdigest(), 16) % k).to_numpy()
