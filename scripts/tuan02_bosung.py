"""Tuần 2 – bổ sung sau lần chạy đầu: nhóm tác vụ, pilot phân tầng, chỉ số không cần nhị phân hoá.
Chạy sau khao_sat_routerbench.py:  python scripts/tuan02_bosung.py
Chỉ dùng tập development (không đọc kết quả trên test).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results/tables"
df = pd.read_pickle(ROOT / "data/raw/routerbench_0shot.pkl")
S, W = "gpt-4-1106-preview", "mistralai/mixtral-8x7b-chat"
for m in [S, W]:
    df[m] = pd.to_numeric(df[m])
split = pd.read_csv(ROOT / "data/processed/split_dev_test.csv")
df["split"] = split.set_index("sample_id").loc[df["sample_id"], "split"].values

def family(t):
    t = str(t)
    for k, v in [("mmlu-", "MMLU"), ("hellaswag", "HellaSwag"), ("winogrande", "Winogrande"),
                 ("arc-challenge", "ARC-Challenge"), ("grade-school-math", "GSM8K"),
                 ("mbpp", "MBPP"), ("mtbench", "MT-Bench")]:
        if t.startswith(k):
            return v
    return "Khác (ngoài 7 bộ trong bài báo)"
df["family"] = df["eval_name"].map(family)
df["core"] = df["family"] != "Khác (ngoài 7 bộ trong bài báo)"

fam = df.groupby("family").agg(so_prompt=("sample_id", "size"), so_tac_vu=("eval_name", "nunique"),
                               dev=("split", lambda s: int((s == "dev").sum())),
                               test=("split", lambda s: int((s == "test").sum())))
fam.to_csv(TAB / "tuan02_nhom_tac_vu.csv"); print(fam.to_string())
other = df[~df.core]["eval_name"].value_counts(); other.to_csv(TAB / "tuan02_tac_vu_khac.csv")

nb = []
for m in [S, W]:
    x = df[~df[m].isin([0, 1])]
    for f, g in x.groupby("family"):
        nb.append(dict(model=m, family=f, so_dong=len(g), gia_tri=sorted(g[m].round(3).unique().tolist())[:12]))
pd.DataFrame(nb).to_csv(TAB / "tuan02_diem_khong_nhi_phan.csv", index=False)

dev = df[(df.split == "dev") & df.core]
def pair_stats(x):
    s, w = x[S], x[W]; cs, cw = x[f"{S}|total_cost"], x[f"{W}|total_cost"]
    return pd.Series(dict(n=len(x), diem_manh=s.mean(), diem_yeu=w.mean(),
        cp_manh_tb_usd=cs.mean(), cp_yeu_tb_usd=cw.mean(), ty_le_cp=cs.sum() / cw.sum(),
        yeu_khong_kem=(w >= s).mean(), manh_tot_hon=(s > w).mean(), yeu_tot_hon=(w > s).mean(),
        oracle_diem=np.maximum(s, w).mean(),
        oracle_cp_tb_usd=np.where(w >= s, cw, cs).mean()))
by = dev.groupby("family").apply(pair_stats, include_groups=False)
by.loc["Tổng (7 bộ)"] = pair_stats(dev)
by.round(6).to_csv(TAB / "tuan02_cap_mo_hinh_dev.csv"); print(by.round(4).to_string())

strat = dev["family"].where(dev["family"].map(dev["family"].value_counts()) >= 2, "Khác")
pilot, _ = train_test_split(dev, train_size=40, stratify=strat, random_state=SEED)
pilot[["sample_id", "eval_name", "family", S, W, f"{S}|total_cost", f"{W}|total_cost"]].to_csv(TAB / "tuan02_pilot40.csv", index=False)
ps = pair_stats(pilot)
assert abs(ps["diem_manh"] - pilot[S].sum() / 40) < 1e-12
out = dict(pilot=ps.round(6).to_dict(), pilot_family=pilot["family"].value_counts().to_dict(),
           n_dev_core=int(len(dev)), n_test_core=int(((df.split == "test") & df.core).sum()),
           n_core=int(df.core.sum()), n_other=int((~df.core).sum()))
(ROOT / "results/tuan02_bosung.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
print(json.dumps(out, ensure_ascii=False, indent=2))
