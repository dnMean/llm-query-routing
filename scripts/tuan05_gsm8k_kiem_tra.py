"""Tuần 5 – Kiểm tra độ nhạy (hậu kiểm): điểm GSM8K của RouterBench so với đáp số chuẩn của GSM8K.

RouterBench cho GSM8K điểm 0,25/0,5/0,75 thay vì 0/1. Script đối chiếu đáp số cuối của từng mô hình với
đáp số chuẩn (openai/grade-school-math, giấy phép MIT), rồi tính lại điểm các chính sách ĐÃ CHỐT khi thay
điểm GSM8K bằng đúng/sai. Ba tiêu chí đúng/sai: số cuối cùng bằng đáp số (cận dưới, bỏ sót câu kết
nhắc lại dữ kiện sau đáp số, ví dụ "407 papers in 11 hours"); đáp số nằm trong câu cuối có chứa số (tiêu chí
chính); đáp số xuất hiện ở bất kỳ đâu (cận trên, có thể nhận nhầm số trung gian). Không chọn lại tham số, không đổi quyết định định tuyến nào.

Chạy sau tuan05_test.py (từ thư mục gốc repo):
    curl -sSfL -o data/raw/gsm8k_train.jsonl https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl
    curl -sSfL -o data/raw/gsm8k_test.jsonl  https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
    python scripts/tuan05_gsm8k_kiem_tra.py 2>&1 | tee results/tuan05_gsm8k_log.txt
"""
import json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.routing.baselines import evaluate
from src.routing.data import load_split, to_text

CFG = json.loads((ROOT / "configs/tuan05_m2.json").read_text())
TAB, S, W = ROOT / "results/tables", CFG["mo_hinh_manh"], CFG["mo_hinh_yeu"]
SO = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
chuan = lambda t: re.sub(r"[^a-z0-9]", "", re.sub(r"\\[nrt]", " ", t.lower()))


def so(t):
    try:
        return float(t.replace(",", ""))
    except ValueError:
        return None


CAU = re.compile(r"\\n|\n|(?<=[.!?])\s+")


def cau_cuoi(t):
    """Các số trong câu cuối cùng có chứa số."""
    for c in reversed(CAU.split(t)):
        v = [x for x in (so(z) for z in SO.findall(c)) if x is not None]
        if v:
            return v
    return []


gold = []
for f in ["train", "test"]:
    for d in open(ROOT / f"data/raw/gsm8k_{f}.jsonl", encoding="utf-8"):
        d = json.loads(d); gold.append((chuan(d["question"]), so(d["answer"].split("####")[-1].strip())))

def tim(prompt, goi_y):
    p = chuan(prompt)
    for j in goi_y:
        if 0 <= j < len(gold) and gold[j][0] in p:
            return gold[j][1]
    return next((g for q, g in gold if q in p), None)

raw = pd.read_pickle(ROOT / CFG["du_lieu"]).set_index("sample_id")
phan = {}
for pv in ["dev", "test"]:
    d = load_split(ROOT, CFG, pv); d = d[d.family == "GSM8K"].copy()
    ix = d.sample_id.str.extract(r"(\d+)$")[0].astype(int)
    d["dap_so"] = [tim(t, [i, i - 1, i + 1]) for t, i in zip(d.text, ix)]
    for m, k in [(S, "s"), (W, "w")]:
        tl = raw.loc[d.sample_id, f"{m}|model_response"].map(to_text)
        so_ = tl.map(lambda t: [x for x in (so(v) for v in SO.findall(t)) if x is not None])
        d[f"cuoi_{k}"] = so_.map(lambda v: v[-1] if v else np.nan).to_numpy(float)
        d[f"dung_{k}"] = (abs(d[f"cuoi_{k}"] - d.dap_so) < 1e-6).astype(float)
        d[f"cau_{k}"] = [float(any(abs(x - g) < 1e-6 for x in cau_cuoi(t))) if g is not None else 0. for t, g in zip(tl, d.dap_so)]
        d[f"co_{k}"] = [float(any(abs(x - g) < 1e-6 for x in v)) if g is not None else 0. for v, g in zip(so_, d.dap_so)]
    phan[pv] = d

rows = []
for pv, d in phan.items():
    ok = d.dap_so.notna()
    print(pv, "GSM8K:", len(d), "| ghép được đáp số chuẩn:", int(ok.sum()))
    d = d[ok]
    for k, m in [("s", "GPT-4"), ("w", "Mixtral")]:
        for v, g in d.groupby(d["s" + k].round(2)):
            rows.append(dict(phan_vung=pv, mo_hinh=m, diem_RouterBench=v, n=len(g), ty_le=len(g) / len(d), dung_dap_so_cuoi=g[f"dung_{k}"].mean(), dap_so_o_cau_cuoi=g[f"cau_{k}"].mean(), co_dap_so_trong_cau_tra_loi=g[f"co_{k}"].mean()))
        rows.append(dict(phan_vung=pv, mo_hinh=m, diem_RouterBench=np.nan, n=len(d), ty_le=1., dung_dap_so_cuoi=d[f"dung_{k}"].mean(), dap_so_o_cau_cuoi=d[f"cau_{k}"].mean(), co_dap_so_trong_cau_tra_loi=d[f"co_{k}"].mean()))
muc = pd.DataFrame(rows); muc.to_csv(TAB / "tuan05_gsm8k_muc_diem.csv", index=False); print(muc.round(4).to_string())
d = phan["test"][phan["test"].dap_so.notna()]
cheo = pd.crosstab(np.sign(d.ss - d.sw).map({1: "điểm GPT-4 cao hơn", 0: "bằng nhau", -1: "điểm Mixtral cao hơn"}),
                   [f"GPT-4 {'đúng' if a else 'sai'}, Mixtral {'đúng' if b else 'sai'}" for a, b in zip(d.cau_s, d.cau_w)])
cheo.to_csv(TAB / "tuan05_gsm8k_cheo_test.csv"); print(cheo.to_string())

qd = pd.read_csv(ROOT / "data/processed/tuan05_test_quyet_dinh.csv").set_index("sample_id")
cham = [("điểm gốc", qd)]
for ten, k in [("số cuối", "dung"), ("câu cuối", "cau"), ("có đáp số", "co")]:
    moi = qd.copy(); moi.loc[d.sample_id, "ss"] = d[f"{k}_s"].to_numpy(); moi.loc[d.sample_id, "sw"] = d[f"{k}_w"].to_numpy()
    cham.append((ten, moi))
out = []
for t in ["B0", "B1", "M1-S@A", "M1-S@B", "M1-T@A", "M2-C@A", "M2-C@B", "Oracle"]:
    for ten, q in cham:
        u = (q.ss > q.sw).to_numpy() if t == "Oracle" else q[t].to_numpy(bool)
        e = evaluate(u, q.ss.to_numpy(), q.sw.to_numpy(), q.cs.to_numpy(), q.cw.to_numpy())
        s0, s1, c0, c1 = q.sw.mean(), q.ss.mean(), q.cw.mean(), q.cs.mean()
        out.append(dict(chinh_sach=t, cach_cham=ten, diem=e["diem_tb"], ty_le_diem_B1=e["diem_tb"] / s1, tiet_kiem=e["tiet_kiem_so_voi_B1"], PGR=e["PGR"], goi_GPT4=e["ty_le_goi_manh"],
                        hon_B2=e["diem_tb"] - (s0 + (e["chi_phi_tb_usd"] - c0) / (c1 - c0) * (s1 - s0))))
out = pd.DataFrame(out); out.to_csv(TAB / "tuan05_gsm8k_do_nhay.csv", index=False); print(out.round(4).to_string())

# mẫu để đọc bằng mắt (chỉ lưu cục bộ)
with open(ROOT / "data/processed/tuan05_gsm8k_mau.txt", "w") as fo:
    v = phan["dev"][phan["dev"].dap_so.notna()]
    for ten, k, dung in [("GPT-4 đúng", "s", 1), ("GPT-4 sai", "s", 0), ("Mixtral đúng", "w", 1), ("Mixtral sai", "w", 0)]:
        mk = v[f"cau_{k}"] == dung; m = S if k == "s" else W
        for r in v[mk].sample(min(10, int(mk.sum())), random_state=7).itertuples():
            fo.write(f"\n### {ten} | {r.sample_id} | điểm {getattr(r, 's' + k)} | câu cuối {cau_cuoi(to_text(raw.loc[r.sample_id, m + "|model_response"]))} | chuẩn {r.dap_so}\n...{to_text(raw.loc[r.sample_id, m + '|model_response'])[-350:]}\n")
print("Đã lưu mẫu đọc: data/processed/tuan05_gsm8k_mau.txt")
