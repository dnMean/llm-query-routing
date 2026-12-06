"""Tuần 2 – Khảo sát RouterBench (0-shot): data dictionary, độ phủ, chọn cặp LLM,
chia development/test theo prompt gốc, pilot 40 mẫu.

Chạy:  python scripts/khao_sat_routerbench.py  (từ thư mục gốc repo)
Đầu ra: data/raw/routerbench_0shot.pkl (không commit), results/tables/tuan02_*.csv,
        data/processed/split_dev_test.csv, results/tuan02_summary.json
"""
import hashlib, json, os, sys, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
URL = "https://huggingface.co/datasets/withmartian/routerbench/resolve/784021482c3f320c6619ed4b3bb3b41a21424fcb/routerbench_0shot.pkl"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/routerbench_0shot.pkl"
TAB = ROOT / "results/tables"; TAB.mkdir(parents=True, exist_ok=True)
PROC = ROOT / "data/processed"; PROC.mkdir(parents=True, exist_ok=True)

if not RAW.exists():
    RAW.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading", URL); urllib.request.urlretrieve(URL, RAW)
sha = hashlib.sha256(RAW.read_bytes()).hexdigest()
df = pd.read_pickle(RAW)
print("shape", df.shape); print(list(df.columns))

# ---------- 1. Data dictionary ----------
rows = []
for c in df.columns:
    s = df[c]
    ex = s.dropna().iloc[0] if s.notna().any() else None
    ex = str(ex).replace("\n", " ")[:80] if ex is not None else ""
    rows.append(dict(cot=c, kieu=str(s.dtype), so_null=int(s.isna().sum()),
                     so_gia_tri_khac_nhau=int(s.astype(str).nunique()), vi_du=ex))
pd.DataFrame(rows).to_csv(TAB / "tuan02_data_dictionary.csv", index=False)

# ---------- 2. Identify model columns ----------
cost_cols = [c for c in df.columns if str(c).endswith("|total_cost")]
models = [c.split("|")[0] for c in cost_cols]
models = [m for m in models if m in df.columns]          # score column = model name
task_col = "eval_name" if "eval_name" in df.columns else None
print("models", models)

cov = []
for m in models:
    sc, co = df[m], df[f"{m}|total_cost"]
    ok = sc.notna() & co.notna()
    cov.append(dict(model=m, n=len(df), du_ca_hai=int(ok.sum()), ty_le_phu=round(ok.mean(), 4),
                    diem_tb=round(sc.mean(), 4), chi_phi_tb_usd=float(co.mean()),
                    tong_chi_phi_usd=float(co.sum()),
                    diem_ngoai_01=int(((sc < 0) | (sc > 1)).sum()),
                    diem_khong_nhi_phan=int((~sc.dropna().isin([0, 1])).sum())))
cov = pd.DataFrame(cov).sort_values("chi_phi_tb_usd")
cov.to_csv(TAB / "tuan02_do_phu_mo_hinh.csv", index=False)
print(cov.to_string())

if task_col:
    df["_task"] = df[task_col].astype(str).str.split(".").str[0]
    per_task = df.groupby("_task").agg(so_prompt=("sample_id", "size") if "sample_id" in df else (task_col, "size"))
    for m in models:
        per_task[m] = df.groupby("_task")[m].mean().round(3)
    per_task.to_csv(TAB / "tuan02_theo_tac_vu.csv")
    print(per_task.to_string())

# ---------- 3. Pair selection (rule fixed before looking at test) ----------
full = cov[cov.ty_le_phu == 1.0]
pref = [("gpt-4-1106-preview", "mistralai/mixtral-8x7b-chat")]  # cặp giống RouteLLM [3]
strong, weak = None, None
for s, w in pref:
    if s in set(full.model) and w in set(full.model):
        strong, weak = s, w
if strong is None:
    strong = full.sort_values("diem_tb").model.iloc[-1]
    weak = full[full.model != strong].sort_values("chi_phi_tb_usd").model.iloc[0]
print("pair:", strong, "/", weak)

# ---------- 4. Grouped dev/test split ----------
key = df["prompt"].astype(str) if "prompt" in df else df["sample_id"].astype(str)
df["_group"] = key.map(lambda t: hashlib.md5(t.encode()).hexdigest())
pair_ok = df[strong].notna() & df[weak].notna() & df[f"{strong}|total_cost"].notna() & df[f"{weak}|total_cost"].notna()
d = df[pair_ok].copy()
gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)   # grouped by prompt gốc
_, b = next(gss.split(d, groups=d["_group"]))
test_idx = list(d.index[b])
d["split"] = "dev"; d.loc[test_idx, "split"] = "test"
leak = len(set(d.loc[d.split == "dev", "_group"]) & set(d.loc[d.split == "test", "_group"]))
idcol = "sample_id" if "sample_id" in d else d.index.name or "index"
d.reset_index()[[c for c in ["sample_id", "_task", "_group", "split"] if c in d.reset_index()]].to_csv(PROC / "split_dev_test.csv", index=False)
split_tab = d.groupby(["_task", "split"]).size().unstack(fill_value=0)
split_tab.to_csv(TAB / "tuan02_chia_dev_test.csv"); print(split_tab.to_string())

# ---------- 5. Pilot 40 dev prompts ----------
dev = d[d.split == "dev"]
pilot = dev.groupby("_task", group_keys=False).apply(lambda g: g.sample(min(len(g), 1), random_state=SEED))
rest = dev.drop(pilot.index).sample(max(0, 40 - len(pilot)), random_state=SEED)
pilot = pd.concat([pilot, rest]).head(40)
def stats(x):
    s, w = x[strong], x[weak]; cs, cw = x[f"{strong}|total_cost"], x[f"{weak}|total_cost"]
    return dict(n=len(x), diem_manh=round(s.mean(), 4), diem_yeu=round(w.mean(), 4),
                cp_manh_tb=float(cs.mean()), cp_yeu_tb=float(cw.mean()),
                ty_le_cp_manh_tren_yeu=float(cs.sum() / cw.sum()),
                yeu_dung_manh_sai=int(((w == 1) & (s == 0)).sum()),
                ca_hai_dung=int(((w == 1) & (s == 1)).sum()),
                ca_hai_sai=int(((w == 0) & (s == 0)).sum()),
                manh_dung_yeu_sai=int(((w == 0) & (s == 1)).sum()),
                oracle_diem=round(np.maximum(s, w).mean(), 4),
                ty_le_can_manh=round(((s > w)).mean(), 4))
summary = dict(file_sha256=sha, hf_revision="784021482c3f320c6619ed4b3bb3b41a21424fcb",
               shape=list(df.shape), n_models=len(models), models=models,
               n_tasks=int(df["_task"].nunique()) if task_col else None,
               strong=strong, weak=weak, n_pair=int(len(d)), n_dev=int((d.split == "dev").sum()),
               n_test=int((d.split == "test").sum()), leak_groups=leak,
               dup_prompt_rows=int(len(df) - df["_group"].nunique()),
               pilot=stats(pilot), dev=stats(dev), pilot_tasks=pilot["_task"].value_counts().to_dict(),
               versions=dict(python=sys.version.split()[0], pandas=pd.__version__, numpy=np.__version__))
import sklearn; summary["versions"]["sklearn"] = sklearn.__version__
pilot.reset_index()[[c for c in ["sample_id", "_task", strong, weak, f"{strong}|total_cost", f"{weak}|total_cost"] if c in pilot.reset_index()]].to_csv(TAB / "tuan02_pilot40.csv", index=False)
(ROOT / "results/tuan02_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
