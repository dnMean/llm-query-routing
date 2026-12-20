"""Tuần 4 – M1: định tuyến dựa trên quy tắc (nhóm tác vụ / tác vụ con / độ dài prompt) trên development.

Chạy (từ thư mục gốc repo, trong .venv):
    python scripts/tuan04_m1.py 2>&1 | tee results/tuan04_log.txt
Cần: data/raw/routerbench_0shot.pkl và data/processed/split_dev_test.csv (tạo ở Tuần 2).
Chỉ dùng development; tập test vẫn đóng băng – Tuần 5 áp dụng configs/tuan04_m1_dong_bang.json lên test.

Thiết kế đánh giá: mọi quy tắc học trên 4/5 development và được chấm trên 1/5 còn lại
(5 fold chia theo nhóm prompt `_group`, gán fold bằng md5 để không phụ thuộc phiên bản thư viện),
gọi là đánh giá ngoài fold (OOF). Số "trong mẫu" (học và chấm trên cùng dev) chỉ để đo mức quá khớp.

Đầu ra:
    results/tables/tuan04_m1_tong_hop.csv        4 biến thể M1: APGR (OOF, trong mẫu), điểm vận hành A, B
    results/tables/tuan04_m1_duong_cong.csv      đường cong theo λ (OOF và trong mẫu) cho từng biến thể
    results/tables/tuan04_m1_bang_quy_tac.csv    bảng ô của biến thể chọn (học trên toàn dev) + quyết định ở A, B
    results/tables/tuan04_m1_theo_do_dai.csv     Δs, Δc theo 10 khoảng độ dài (toàn dev)
    results/tables/tuan04_m1_theo_nhom.csv       biến thể chọn tại điểm A, B theo nhóm benchmark (OOF)
    results/tables/tuan04_sanity_check.csv       sanity-check
    results/figures/tuan04_m1_duong_cong.png     mặt phẳng chi phí – chất lượng: M1 (OOF) so với B0, B1, B2, Oracle
    results/figures/tuan04_m1_theo_nhom.png      tỷ lệ gọi GPT-4 theo nhóm tại điểm A, B
    configs/tuan04_m1_dong_bang.json             cấu hình M1 đóng băng để chạy trên test ở Tuần 5
    results/tuan04_m1.json                       tóm tắt + phiên bản thư viện
"""
import hashlib, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.routing.baselines import evaluate, bootstrap_ci, oracle
from src.routing.rule_based import CellRouter, apgr

CFG = json.loads((ROOT / "configs/tuan04_m1.json").read_text())
S, W = CFG["mo_hinh_manh"], CFG["mo_hinh_yeu"]
TAB = ROOT / "results/tables"; FIG = ROOT / "results/figures"
TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
t0 = time.time()

# ---------------- 0. Nạp dữ liệu (giống Tuần 3) ----------------
raw = ROOT / CFG["du_lieu"]
sha = hashlib.sha256(raw.read_bytes()).hexdigest()
print("sha256", sha, "khớp cấu hình:", sha == CFG["sha256"])
df = pd.read_pickle(raw)
for m in [S, W]:
    df[m] = pd.to_numeric(df[m])
split = pd.read_csv(ROOT / CFG["bang_chia"])
df = df.merge(split[["sample_id", "_group", "split"]], on="sample_id", how="left", validate="one_to_one")

def family(t):
    t = str(t)
    for k, v in [("mmlu-", "MMLU"), ("hellaswag", "HellaSwag"), ("winogrande", "Winogrande"),
                 ("arc-challenge", "ARC-Challenge"), ("grade-school-math", "GSM8K"),
                 ("mbpp", "MBPP"), ("mtbench", "MT-Bench")]:
        if t.startswith(k):
            return v
    return "Khác"
df["family"] = df["eval_name"].map(family)
core = df[df.family.isin(CFG["pham_vi"])]
dev = core[core.split == "dev"].reset_index(drop=True)
n_test_core = int((core.split == "test").sum())
assert (dev.split == "dev").all()
print("dev (7 bộ):", len(dev), "| test (7 bộ, không dùng):", n_test_core)

def to_text(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return "\n".join(map(str, v))
    return "" if v is None else str(v)
try:
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    ntok = lambda t: len(enc.encode(t, disallowed_special=()))
    tok_method = "tiktoken cl100k_base " + tiktoken.__version__
except Exception:
    ntok = lambda t: len(t) / 4.0
    tok_method = "xấp xỉ 4 ký tự/token (không có tiktoken)"
dev["len_tok"] = dev["prompt"].map(lambda v: ntok(to_text(v))).astype(float)
print("Đếm token:", tok_method, "| độ dài TB", round(dev.len_tok.mean(), 1))

ss, sw = dev[S].to_numpy(float), dev[W].to_numpy(float)
cs, cw = dev[f"{S}|total_cost"].to_numpy(float), dev[f"{W}|total_cost"].to_numpy(float)
n = len(dev)
S0, S1, C0, C1 = sw.mean(), ss.mean(), cw.mean(), cs.mean()
ev = lambda u, i=slice(None): evaluate(u, ss[i], sw[i], cs[i], cw[i])

# ---------------- 1. Chia 5 fold theo nhóm prompt ----------------
K = CFG["so_fold"]
fold = dev["_group"].astype(str).map(lambda g: int(hashlib.md5(g.encode()).hexdigest(), 16) % K).to_numpy()
print("Cỡ fold:", np.bincount(fold, minlength=K).tolist())

LAMS = np.concatenate([[np.inf], np.geomspace(CFG["lambda_max"], CFG["lambda_min"], CFG["lambda_so_diem"]),
                       [0.0, -np.inf]])

def make(cfg):
    return CellRouter(cfg["kieu"], n_bins=cfg.get("n_bins", 4), n_min=cfg.get("n_min", 30))

def curve(ratio, ten, che_do):
    rows = []
    for lam in LAMS:
        r = ev(ratio >= lam)
        rows.append(dict(bien_the=ten, che_do=che_do, lam=lam, **r))
    return pd.DataFrame(rows)

def pick(cv, op):
    """Chọn λ trên đường cong OOF theo định nghĩa điểm vận hành."""
    if "ty_le_diem_B1" in op:
        ok = cv[cv.diem_tb >= op["ty_le_diem_B1"] * S1]
        return None if ok.empty else ok.sort_values(["chi_phi_tb_usd", "lam"], ascending=[True, False]).iloc[0]
    ok = cv[cv.chi_phi_tb_usd <= op["ty_le_chi_phi_B1"] * C1]
    return ok.sort_values(["diem_tb", "lam"], ascending=[False, False]).iloc[0]

def b2_at_cost(c):
    """Điểm kỳ vọng của B2 có cùng chi phí trung bình (nội suy tuyến tính B0–B1)."""
    return S0 + (c - C0) / (C1 - C0) * (S1 - S0)

NB, SEED = CFG["bootstrap_so_lan"], CFG["seed"]
OPS = CFG["diem_van_hanh"]
curves, summ, oof_ratio, models = [], [], {}, {}
for ten, vc in CFG["bien_the_M1"].items():
    ro = np.full(n, np.nan)
    for k in range(K):
        tr, te = fold != k, fold == k
        m = make(vc).fit(dev[tr], ss[tr], sw[tr], cs[tr], cw[tr])
        ro[te] = m.ratio(dev[te])
    oof_ratio[ten] = ro
    full = make(vc).fit(dev, ss, sw, cs, cw)
    models[ten] = full
    ri = full.ratio(dev)
    cv_o, cv_i = curve(ro, ten, "OOF"), curve(ri, ten, "trong_mau")
    curves += [cv_o, cv_i]
    row = dict(bien_the=ten, mo_ta=vc["mo_ta"], so_o=len(full.table_),
               APGR_OOF=apgr(cv_o.ty_le_goi_manh, cv_o.PGR), APGR_trong_mau=apgr(cv_i.ty_le_goi_manh, cv_i.PGR))
    for key, op in OPS.items():
        p = pick(cv_o, op)
        if p is None:
            row.update({f"{key}_lam": np.nan}); continue
        u = ro >= p.lam
        sel = np.where(u, ss, sw)
        lo, hi = bootstrap_ci(sel, NB, SEED)
        dlo, dhi = bootstrap_ci(sel - ss, NB, SEED)
        row.update({f"{key}_lam": p.lam, f"{key}_ty_le_goi_manh": p.ty_le_goi_manh, f"{key}_diem": p.diem_tb,
                    f"{key}_diem_ci_lo": lo, f"{key}_diem_ci_hi": hi,
                    f"{key}_chi_phi_tb_usd": p.chi_phi_tb_usd, f"{key}_tiet_kiem_so_voi_B1": p.tiet_kiem_so_voi_B1,
                    f"{key}_PGR": p.PGR, f"{key}_hon_B2_cung_chi_phi": p.diem_tb - b2_at_cost(p.chi_phi_tb_usd),
                    f"{key}_lech_B1": p.diem_tb - S1, f"{key}_lech_B1_ci_lo": dlo, f"{key}_lech_B1_ci_hi": dhi})
    summ.append(row)
cur = pd.concat(curves, ignore_index=True)
cur.to_csv(TAB / "tuan04_m1_duong_cong.csv", index=False)
summ = pd.DataFrame(summ)
# Tham chiếu trên cùng định nghĩa
e_or = ev(oracle(ss, sw))
ref = pd.DataFrame([
    dict(bien_the="B0 (luôn Mixtral)", APGR_OOF=np.nan, B_diem=S0, B_chi_phi_tb_usd=C0),
    dict(bien_the="B1 (luôn GPT-4)", APGR_OOF=np.nan, B_diem=S1, B_chi_phi_tb_usd=C1),
    dict(bien_the="B2 (ngẫu nhiên, lý thuyết)", APGR_OOF=0.5, B_diem=b2_at_cost(OPS["B"]["ty_le_chi_phi_B1"] * C1),
         B_chi_phi_tb_usd=OPS["B"]["ty_le_chi_phi_B1"] * C1),
    dict(bien_the="Oracle (tham chiếu)", APGR_OOF=np.nan, B_diem=e_or["diem_tb"], B_chi_phi_tb_usd=e_or["chi_phi_tb_usd"])])
tong = pd.concat([summ, ref], ignore_index=True)
tong.to_csv(TAB / "tuan04_m1_tong_hop.csv", index=False)
pd.set_option("display.width", 250)
print(tong.round(4).T.to_string())

# ---------------- 2. Chọn biến thể, đóng băng ----------------
best = summ.sort_values("APGR_OOF", ascending=False).iloc[0]
BT = best.bien_the
bm = models[BT]
lamA, lamB = float(best.get("A_lam", np.nan)), float(best["B_lam"])
print("Biến thể chọn:", BT, "| λ_A =", lamA, "| λ_B =", lamB)
tab = bm.table_.reset_index().rename(columns={"o": "o_quy_tac"})
tab["goi_manh_A"] = tab.ty_so >= lamA if np.isfinite(lamA) else np.nan
tab["goi_manh_B"] = tab.ty_so >= lamB
tab.to_csv(TAB / "tuan04_m1_bang_quy_tac.csv", index=False)
print(tab.round(5).to_string())
frozen = dict(
    ngay_dong_bang="2026-12-20", bien_the=BT, cau_hinh=CFG["bien_the_M1"][BT],
    hoc_tren="toàn bộ development (7 bộ, n=%d)" % n, sha256_du_lieu=sha,
    lambda_A=lamA, lambda_B=lamB, diem_van_hanh=OPS,
    bien_do_dai={k: list(map(float, v)) for k, v in bm.edges_.items()},
    tac_vu_con_giu_rieng=sorted(bm.keep_sub_), ty_so_mac_dinh=bm.default_ratio_,
    bang_o={str(k): float(v) for k, v in bm.table_["ty_so"].items()},
    ghi_chu="Tuần 5: áp dụng nguyên trạng lên test (10.442 truy vấn), không chỉnh lại λ hay bảng ô.")
(ROOT / "configs/tuan04_m1_dong_bang.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2, default=float))

# ---------------- 3. Phân tích độ dài, theo nhóm ----------------
ml = make(CFG["bien_the_M1"]["M1-L"]).fit(dev, ss, sw, cs, cw)
cell_l = ml._cells(dev)
lt = (pd.DataFrame(dict(o=cell_l, len_tok=dev.len_tok, ds=ss - sw, dc=cs - cw, s0=sw, s1=ss))
      .groupby("o").agg(n=("ds", "size"), len_min=("len_tok", "min"), len_max=("len_tok", "max"),
                         len_tb=("len_tok", "mean"), diem_B0=("s0", "mean"), diem_B1=("s1", "mean"),
                         delta_s=("ds", "mean"), delta_c=("dc", "mean")))
lt["ty_so"] = lt.delta_s / lt.delta_c
lt = lt.sort_values("len_tb")
lt.to_csv(TAB / "tuan04_m1_theo_do_dai.csv")
rho = float(pd.Series(dev.len_tok).corr(pd.Series(ss - sw), method="spearman"))
print(lt.round(5).to_string(), "\nSpearman(độ dài, Δs) =", round(rho, 4))

ro = oof_ratio[BT]
uA = ro >= lamA if np.isfinite(lamA) else np.zeros(n, bool)
uB = ro >= lamB
fr = []
for f, g in dev.groupby("family"):
    i = g.index.to_numpy()
    eA, eB = ev(uA[i], i), ev(uB[i], i)
    fr.append(dict(nhom=f, n=len(i), diem_B0=sw[i].mean(), diem_B1=ss[i].mean(),
                   A_ty_le_goi_manh=eA["ty_le_goi_manh"], A_diem=eA["diem_tb"], A_chi_phi_tb_usd=eA["chi_phi_tb_usd"],
                   B_ty_le_goi_manh=eB["ty_le_goi_manh"], B_diem=eB["diem_tb"], B_chi_phi_tb_usd=eB["chi_phi_tb_usd"],
                   ty_le_oracle_goi_manh=float((ss[i] > sw[i]).mean())))
fam = pd.DataFrame(fr).sort_values("n", ascending=False)
fam.to_csv(TAB / "tuan04_m1_theo_nhom.csv", index=False)
print(fam.round(4).to_string())

# ---------------- 4. Sanity-check ----------------
chk = []
def add(ten, gia_tri, nguong, dat):
    chk.append(dict(kiem_tra=ten, gia_tri=gia_tri, nguong=nguong, dat=bool(dat)))
add("Mã SHA-256 tệp dữ liệu khớp Tuần 2–3", sha[:12], CFG["sha256"][:12], sha == CFG["sha256"])
add("Số truy vấn development (7 bộ)", n, "24336", n == 24336)
add("Chỉ dùng development (số dòng test trong dữ liệu chạy)", int((dev.split != "dev").sum()), "0", (dev.split == "dev").all())
add("S(B0), S(B1) khớp Tuần 3", f"{S0:.3f} / {S1:.3f}", "0,552 / 0,792", round(S0, 3) == 0.552 and round(S1, 3) == 0.792)
fs = np.bincount(fold, minlength=K)
nan_oof = int(sum(np.isnan(r).sum() for r in oof_ratio.values()))
add("5 fold phủ mỗi truy vấn đúng một lần (tổng cỡ fold; ô OOF thiếu)", f"{int(fs.sum())}; {nan_oof}", f"{n}; 0",
    fs.sum() == n and nan_oof == 0)
cross = int(pd.Series(fold).groupby(dev["_group"].values).nunique().gt(1).sum())
add("Nhóm prompt nằm ở nhiều hơn một fold", cross, "0", cross == 0)
add("Cỡ fold nhỏ nhất / lớn nhất", f"{fs.min()} / {fs.max()}", "chênh < 10%", fs.min() / fs.max() > 0.9)
ok_end = True
for ten, r in oof_ratio.items():
    e_inf, e_ninf = ev(r >= np.inf), ev(r >= -np.inf)
    ok_end &= abs(e_inf["diem_tb"] - S0) < 1e-12 and abs(e_ninf["diem_tb"] - S1) < 1e-12
add("λ = +∞ trùng B0, λ = −∞ trùng B1 (cả 4 biến thể)", "trùng" if ok_end else "khác", "trùng", ok_end)
mono = all((np.diff(cur[(cur.bien_the == t) & (cur.che_do == "OOF")].ty_le_goi_manh.to_numpy()) >= -1e-12).all()
           for t in oof_ratio)
add("Tỷ lệ gọi m_s tăng đơn điệu khi λ giảm (OOF)", "đơn điệu" if mono else "không", "đơn điệu", mono)
add("APGR của đường nội suy B0–B1 (B2 lý thuyết) = 0,5", f"{apgr(np.linspace(0, 1, 11), np.linspace(0, 1, 11)):.4f}",
    "0,5", abs(apgr(np.linspace(0, 1, 11), np.linspace(0, 1, 11)) - 0.5) < 1e-12)
rep = make(CFG["bien_the_M1"][BT]).fit(dev, ss, sw, cs, cw)
same = rep.table_.equals(bm.table_)
add("Tái lập: học lại trên toàn dev cho cùng bảng ô", "trùng" if same else "khác", "trùng", same)
fz = json.loads((ROOT / "configs/tuan04_m1_dong_bang.json").read_text())
r_fz = np.array([fz["bang_o"].get(c, fz["ty_so_mac_dinh"]) for c in bm._cells(dev)])
same_fz = np.array_equal(r_fz >= fz["lambda_B"], bm.ratio(dev) >= lamB)
add("Đọc lại cấu hình đóng băng cho cùng quyết định (điểm B, trên dev)", "trùng" if same_fz else "khác", "trùng", same_fz)
gap = float(best.APGR_trong_mau - best.APGR_OOF)
add(f"Quá khớp {BT}: APGR trong mẫu − OOF", f"{gap:.4f}", "< 0,05", gap < 0.05)
add(f"{BT} tại điểm B không kém B2 cùng chi phí", f"{best.B_hon_B2_cung_chi_phi:+.4f}", "≥ 0", best.B_hon_B2_cung_chi_phi >= 0)
add(f"{BT} tại điểm B: chi phí ≤ 50% C(B1)", f"{best.B_chi_phi_tb_usd / C1:.3f}", "≤ 0,5", best.B_chi_phi_tb_usd <= 0.5 * C1 + 1e-15)
add("Oracle là cận trên: điểm Oracle ≥ điểm M1 tại A và B", f"{e_or['diem_tb']:.3f}",
    f"≥ {np.nanmax([best.get('A_diem', np.nan), best.B_diem]):.3f}",
    e_or["diem_tb"] >= np.nanmax([best.get("A_diem", np.nan), best.B_diem]))
chk = pd.DataFrame(chk)
chk.to_csv(TAB / "tuan04_sanity_check.csv", index=False)
print(chk.to_string())

# ---------------- 5. Đồ thị ----------------
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    COL = {"M1-L": "#257de0", "M1-T": "#f47230", "M1-TL": "#00b894", "M1-S": "#6a4ce2"}
    fig, ax = plt.subplots(figsize=(6.6, 4.5), dpi=200)
    ax.plot([C0 * 1e3, C1 * 1e3], [S0, S1], "--", color="#9c9c9c", lw=1.2, label="B2 ngẫu nhiên (nội suy B0–B1)")
    for t in oof_ratio:
        c = cur[(cur.bien_the == t) & (cur.che_do == "OOF")].sort_values("chi_phi_tb_usd")
        a = float(summ.loc[summ.bien_the == t, "APGR_OOF"].iloc[0])
        ax.plot(c.chi_phi_tb_usd * 1e3, c.diem_tb, "-", lw=2 if t == BT else 1.4, color=COL.get(t, "#666666"),
                label=f"{t} (APGR = {a:.3f})".replace(".", ","))
    for name, x, y, mk in [("B0", C0, S0, "s"), ("B1", C1, S1, "D"), ("Oracle", e_or["chi_phi_tb_usd"], e_or["diem_tb"], "*")]:
        ax.plot(x * 1e3, y, mk, ms=10 if mk == "*" else 7, color="#191919", mec="white", mew=1.5, zorder=5)
        ax.annotate(name, (x * 1e3, y), xytext=(6, -10 if name == "B1" else 4), textcoords="offset points", color="#191919")
    for key, mk in [("A", "o"), ("B", "o")]:
        if np.isfinite(best.get(f"{key}_lam", np.nan)):
            x, y = best[f"{key}_chi_phi_tb_usd"] * 1e3, best[f"{key}_diem"]
            ax.plot(x, y, mk, ms=9, mfc="none", mec="#191919", mew=1.5, zorder=6)
            ax.annotate(f"Điểm {key}", (x, y), xytext=(6, -12), textcoords="offset points", color="#191919")
    ax.set_xlabel("Chi phí trung bình (10⁻³ USD / truy vấn)")
    ax.set_ylabel("Điểm chất lượng trung bình")
    ax.set_title("M1 rule-based trên development, đánh giá ngoài fold (n = " + f"{n:,}".replace(",", ".") + ")", fontsize=9)
    ax.grid(alpha=.25); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "tuan04_m1_duong_cong.png")

    fig, ax = plt.subplots(figsize=(6.6, 3.8), dpi=200)
    f2 = fam.sort_values("n")
    y = np.arange(len(f2)); h = 0.36
    ax.barh(y + h / 2, f2.A_ty_le_goi_manh, h * 0.92, color="#257de0", label="Điểm A (≥ 95% chất lượng B1)")
    ax.barh(y - h / 2, f2.B_ty_le_goi_manh, h * 0.92, color="#f47230", label="Điểm B (≤ 50% chi phí B1)")
    ax.plot(f2.ty_le_oracle_goi_manh, y, "|", ms=14, mew=2, color="#191919", label="Oracle (tỷ lệ GPT-4 hơn hẳn)")
    ax.set_yticks(y, [f"{a} (n={b})" for a, b in zip(f2.nhom, f2.n)])
    ax.set_xlim(0, 1.02); ax.set_xlabel("Tỷ lệ truy vấn được gửi tới GPT-4")
    ax.set_title(f"{BT}: tỷ lệ gọi mô hình mạnh theo nhóm benchmark (OOF)", fontsize=9)
    ax.grid(axis="x", alpha=.25); ax.spines[["top", "right"]].set_visible(False)
    hd, lb = ax.get_legend_handles_labels()
    ax.legend([hd[1], hd[2], hd[0]], [lb[1], lb[2], lb[0]], fontsize=7, loc="upper center",
              bbox_to_anchor=(0.4, -0.16), ncol=3, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "tuan04_m1_theo_nhom.png")
    fig_ok = True
except Exception as e:
    print("Không vẽ được đồ thị:", e); fig_ok = False

# ---------------- 6. Tóm tắt ----------------
try:
    import sklearn; skv = sklearn.__version__
except Exception:
    skv = None
out = dict(sha256=sha, n_dev=n, n_test_core_khong_dung=n_test_core, dem_token=tok_method,
           co_fold=fs.tolist(), bien_the_chon=BT, lambda_A=lamA, lambda_B=lamB,
           tong_hop=summ.to_dict(orient="records"), oracle=e_or, spearman_do_dai_delta_s=rho,
           sanity_dat=f"{int(chk.dat.sum())}/{len(chk)}", do_thi=fig_ok,
           thoi_gian_chay_giay=round(time.time() - t0, 1),
           versions=dict(python=sys.version.split()[0], pandas=pd.__version__, numpy=np.__version__, sklearn=skv))
(ROOT / "results/tuan04_m1.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float))
print("Sanity:", out["sanity_dat"], "| thời gian chạy:", out["thoi_gian_chay_giay"], "giây")
