"""Tuần 3 – Cài đặt và kiểm chứng các baseline B0, B1, B2 trên tập development.

Chạy (từ thư mục gốc repo, trong .venv):
    python scripts/tuan03_baseline.py 2>&1 | tee results/tuan03_log.txt
Cần: data/raw/routerbench_0shot.pkl và data/processed/split_dev_test.csv (tạo ở Tuần 2).
Chỉ dùng phân vùng development; tập test vẫn đóng băng đến Tuần 5.

Đầu ra:
    results/tables/tuan03_baseline_dev.csv        B0, B1, B2(p=0.5), Oracle – chỉ số tổng hợp + CI bootstrap
    results/tables/tuan03_b2_quet_p.csv           B2 với p = 0..1, 200 hạt giống: TB, độ lệch chuẩn, giá trị lý thuyết
    results/tables/tuan03_baseline_theo_nhom.csv  B0, B1 theo nhóm benchmark
    results/tables/tuan03_kiem_tra_chi_phi.csv    đơn giá ngầm định (USD/1M token) so với bảng giá công bố
    results/tables/tuan03_sanity_check.csv        bảng sanity-check (tên, giá trị, ngưỡng, đạt/không)
    results/figures/tuan03_b0_b2_dev.png          mặt phẳng chi phí – chất lượng của B0, B1, B2, Oracle
    results/tuan03_baseline.json                  tóm tắt + phiên bản thư viện
"""
import hashlib, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.routing.baselines import (b0_always_cheap, b1_always_strong, b2_random, oracle,
                                   evaluate, bootstrap_ci)

CFG = json.loads((ROOT / "configs/tuan03_baseline.json").read_text())
S, W = CFG["mo_hinh_manh"], CFG["mo_hinh_yeu"]
TAB = ROOT / "results/tables"; FIG = ROOT / "results/figures"
TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
t0 = time.time()

# ---------------- 0. Nạp dữ liệu, kiểm tra phiên bản ----------------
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
print("dev (7 bộ):", len(dev), "| test (7 bộ, không dùng):", n_test_core)

ss, sw = dev[S].to_numpy(float), dev[W].to_numpy(float)
cs, cw = dev[f"{S}|total_cost"].to_numpy(float), dev[f"{W}|total_cost"].to_numpy(float)
n = len(dev)
ev = lambda u: evaluate(u, ss, sw, cs, cw)

# ---------------- 1. B0, B1, B2(p=0.5), Oracle ----------------
NB, SEED = CFG["bootstrap_so_lan"], CFG["seed"]
rows = []
for name, u in [("B0 (luôn Mixtral)", b0_always_cheap(n)), ("B1 (luôn GPT-4)", b1_always_strong(n)),
                ("B2 (p=0,5; seed 42)", b2_random(n, 0.5, SEED)), ("Oracle (tham chiếu)", oracle(ss, sw))]:
    r = ev(u)
    lo, hi = bootstrap_ci(np.where(u, ss, sw), NB, SEED)
    clo, chi = bootstrap_ci(np.where(u, cs, cw), NB, SEED)
    rows.append(dict(chinh_sach=name, **r, diem_ci_lo=lo, diem_ci_hi=hi, cp_ci_lo=clo, cp_ci_hi=chi))
base = pd.DataFrame(rows)
base.to_csv(TAB / "tuan03_baseline_dev.csv", index=False)
print(base.round(6).to_string())

# ---------------- 2. B2: quét p, nhiều hạt giống ----------------
S0, S1, C0, C1 = sw.mean(), ss.mean(), cw.mean(), cs.mean()
K, seed0 = CFG["B2_so_hat_giong"], CFG["B2_hat_giong_dau"]
b2 = []
for p in CFG["B2_p"]:
    res = [ev(b2_random(n, p, seed0 + k)) for k in range(K)]
    d = pd.DataFrame(res)
    b2.append(dict(p=p, so_hat_giong=K,
                   ty_le_goi_manh_tb=d.ty_le_goi_manh.mean(),
                   diem_tb=d.diem_tb.mean(), diem_sd=d.diem_tb.std(ddof=1),
                   diem_ly_thuyet=p * S1 + (1 - p) * S0,
                   cp_tb_usd=d.chi_phi_tb_usd.mean(), cp_sd_usd=d.chi_phi_tb_usd.std(ddof=1),
                   cp_ly_thuyet_usd=p * C1 + (1 - p) * C0,
                   PGR_tb=d.PGR.mean(), tiet_kiem_tb=d.tiet_kiem_so_voi_B1.mean()))
b2 = pd.DataFrame(b2)
se = b2.diem_sd / np.sqrt(K)
b2["lech_diem_chuan_hoa"] = np.where(b2.p.between(0, 1, inclusive="neither"), (b2.diem_tb - b2.diem_ly_thuyet) / se, np.nan)
b2.to_csv(TAB / "tuan03_b2_quet_p.csv", index=False)
print(b2.round(6).to_string())
# APGR của B2: diện tích dưới đường PGR theo tỷ lệ gọi mô hình mạnh (quy tắc hình thang)
x, y = b2.ty_le_goi_manh_tb.to_numpy(), b2.PGR_tb.to_numpy()
apgr_b2 = float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))

# ---------------- 3. B0, B1 theo nhóm benchmark ----------------
fam_rows = []
for f, g in dev.groupby("family"):
    i = g.index.to_numpy()
    e0 = evaluate(np.zeros(len(i), bool), ss[i], sw[i], cs[i], cw[i])
    e1 = evaluate(np.ones(len(i), bool), ss[i], sw[i], cs[i], cw[i])
    fam_rows.append(dict(nhom=f, n=len(i), diem_B0=e0["diem_tb"], diem_B1=e1["diem_tb"],
                         chenh_diem=e1["diem_tb"] - e0["diem_tb"],
                         cp_B0_usd=e0["chi_phi_tb_usd"], cp_B1_usd=e1["chi_phi_tb_usd"],
                         ty_le_cp=e1["tong_chi_phi_usd"] / e0["tong_chi_phi_usd"],
                         ty_trong_chi_phi_B1=cs[i].sum() / cs.sum()))
fam = pd.DataFrame(fam_rows).sort_values("n", ascending=False)
fam.to_csv(TAB / "tuan03_baseline_theo_nhom.csv", index=False)
print(fam.round(6).to_string())

# ---------------- 4. Kiểm tra đơn vị chi phí ----------------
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
print("Đếm token:", tok_method)
n_in = dev["prompt"].map(lambda v: ntok(to_text(v))).to_numpy(float)
cost_rows = []
for m in [S, W]:
    n_out = dev[f"{m}|model_response"].map(lambda v: ntok(to_text(v))).to_numpy(float)
    c = dev[f"{m}|total_cost"].to_numpy(float)
    X = np.column_stack([n_in, n_out])
    coef, *_ = np.linalg.lstsq(X, c, rcond=None)
    pred = X @ coef
    r2 = 1 - ((c - pred) ** 2).sum() / ((c - c.mean()) ** 2).sum()
    pub = CFG["don_gia_cong_bo_usd_per_1M_token"][m]
    pub_cost = (n_in * pub["input"] + n_out * pub["output"]) / 1e6
    cost_rows.append(dict(mo_hinh=m, so_truy_van=len(c), chi_phi_min=c.min(), chi_phi_max=c.max(),
                          so_chi_phi_le_0=int((c <= 0).sum()),
                          token_vao_tb=n_in.mean(), token_ra_tb=n_out.mean(),
                          don_gia_vao_ngam_dinh=coef[0] * 1e6, don_gia_ra_ngam_dinh=coef[1] * 1e6,
                          R2=r2, don_gia_vao_cong_bo=pub["input"], don_gia_ra_cong_bo=pub["output"],
                          ty_le_tong_cp_benchmark_tren_uoc_tinh=c.sum() / pub_cost.sum(),
                          nguon_don_gia=pub["nguon"]))
cost = pd.DataFrame(cost_rows)
cost.to_csv(TAB / "tuan03_kiem_tra_chi_phi.csv", index=False)
print(cost.round(4).to_string())

# ---------------- 5. Sanity-check ----------------
def same_metrics(a, b, tol=1e-12):
    return all((np.isnan(a[k]) and np.isnan(b[k])) or abs(a[k] - b[k]) <= tol for k in a)
chk = []
def add(ten, gia_tri, nguong, dat):
    chk.append(dict(kiem_tra=ten, gia_tri=gia_tri, nguong=nguong, dat=bool(dat)))
add("Mã SHA-256 tệp dữ liệu khớp Tuần 2", sha[:12], CFG["sha256"][:12], sha == CFG["sha256"])
add("Số truy vấn development (7 bộ)", n, "24336 (Tuần 2)", n == 24336)
add("Số truy vấn test (7 bộ) – không dùng", n_test_core, "10442 (Tuần 2)", n_test_core == 10442)
leak = len(set(core.loc[core.split == "dev", "_group"]) & set(core.loc[core.split == "test", "_group"]))
add("Nhóm prompt xuất hiện ở cả dev và test", leak, "0", leak == 0)
nan = int(np.isnan(np.concatenate([ss, sw, cs, cw])).sum())
add("Giá trị thiếu (điểm, chi phí của cặp)", nan, "0", nan == 0)
add("Điểm nằm trong [0, 1]", f"[{min(ss.min(), sw.min()):.2f}; {max(ss.max(), sw.max()):.2f}]", "[0; 1]",
    min(ss.min(), sw.min()) >= 0 and max(ss.max(), sw.max()) <= 1)
add("Chi phí > 0 với mọi truy vấn", int(((cs <= 0) | (cw <= 0)).sum()), "0 bản ghi ≤ 0", ((cs > 0) & (cw > 0)).all())
r0, r1 = base.iloc[0], base.iloc[1]
add("S(B0) tính lại độc lập = trung bình cột điểm Mixtral", f"{r0.diem_tb:.6f}", f"{dev[W].sum() / n:.6f}",
    abs(r0.diem_tb - dev[W].sum() / n) < 1e-12)
add("S(B1) tính lại độc lập = trung bình cột điểm GPT-4", f"{r1.diem_tb:.6f}", f"{dev[S].sum() / n:.6f}",
    abs(r1.diem_tb - dev[S].sum() / n) < 1e-12)
add("S(B0), S(B1) khớp Bảng 3.3 Tuần 2", f"{r0.diem_tb:.3f} / {r1.diem_tb:.3f}", "0,552 / 0,792",
    round(r0.diem_tb, 3) == 0.552 and round(r1.diem_tb, 3) == 0.792)
ratio = cs.sum() / cw.sum()
add("Tỷ lệ chi phí GPT-4 / Mixtral khớp Tuần 2", f"{ratio:.2f}", "24,3", round(ratio, 1) == 24.3)
add("PGR(B0) = 0 và PGR(B1) = 1", f"{r0.PGR:.3f} / {r1.PGR:.3f}", "0 / 1", abs(r0.PGR) < 1e-12 and abs(r1.PGR - 1) < 1e-12)
add("Tiết kiệm của B1 so với B1 = 0", f"{r1.tiet_kiem_so_voi_B1:.3f}", "0", abs(r1.tiet_kiem_so_voi_B1) < 1e-12)
e_p0, e_p1 = ev(b2_random(n, 0.0, 1)), ev(b2_random(n, 1.0, 1))
add("B2 với p=0 trùng B0, p=1 trùng B1", f"{e_p0['diem_tb']:.4f} / {e_p1['diem_tb']:.4f}", "= S(B0) / S(B1)",
    same_metrics(e_p0, ev(b0_always_cheap(n))) and same_metrics(e_p1, ev(b1_always_strong(n))))
mx = float(np.nanmax(np.abs(b2.lech_diem_chuan_hoa)))
add("B2: |TB mô phỏng − lý thuyết| / SE (lớn nhất theo p)", f"{mx:.2f}", "< 3", mx < 3)
mxr = float(np.max(np.abs(b2.ty_le_goi_manh_tb - b2.p)))
add("B2: tỷ lệ gọi mô hình mạnh thực tế so với p (lệch lớn nhất)", f"{mxr:.4f}", "< 0,01", mxr < 0.01)
add("APGR của B2 ≈ 0,5", f"{apgr_b2:.4f}", "0,5 ± 0,01", abs(apgr_b2 - 0.5) < 0.01)
same = same_metrics(ev(b2_random(n, 0.3, 7)), ev(b2_random(n, 0.3, 7)), 0)
add("Tái lập: cùng hạt giống cho cùng kết quả", "trùng" if same else "khác", "trùng", same)
ro = base.iloc[3]
add("Oracle ≥ B1 về điểm và ≤ B1 về chi phí", f"{ro.diem_tb:.3f}; {ro.chi_phi_tb_usd * 1e3:.3f}e-3",
    f"≥ {r1.diem_tb:.3f}; ≤ {r1.chi_phi_tb_usd * 1e3:.3f}e-3",
    ro.diem_tb >= r1.diem_tb and ro.chi_phi_tb_usd <= r1.chi_phi_tb_usd)
for _, c in cost.iterrows():
    k = c.ty_le_tong_cp_benchmark_tren_uoc_tinh
    add(f"Đơn vị chi phí {c.mo_hinh}: tổng chi phí benchmark / ước tính theo bảng giá", f"{k:.2f}",
        "0,5–2 (cùng bậc độ lớn, đơn vị USD)", 0.5 <= k <= 2)
chk = pd.DataFrame(chk)
chk.to_csv(TAB / "tuan03_sanity_check.csv", index=False)
print(chk.to_string())

# ---------------- 6. Đồ thị ----------------
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=200)
    ax.plot(b2.cp_ly_thuyet_usd * 1e3, b2.diem_ly_thuyet, "-", color="#9AA5B1", lw=1, label="Nội suy B0–B1 (lý thuyết)")
    ax.errorbar(b2.cp_tb_usd * 1e3, b2.diem_tb, yerr=1.96 * b2.diem_sd, fmt="o", ms=3.5, color="#2C6E9B",
                capsize=2, label=f"B2, p = 0…1 ({K} hạt giống, ±1,96 SD)")
    for name, mk, col in [("B0 (luôn Mixtral)", "s", "#1B7F5B"), ("B1 (luôn GPT-4)", "D", "#8E2637"),
                          ("Oracle (tham chiếu)", "*", "#C98A00")]:
        r = base[base.chinh_sach == name].iloc[0]
        ax.plot(r.chi_phi_tb_usd * 1e3, r.diem_tb, mk, ms=9 if mk == "*" else 7, color=col, label=name)
    ax.set_xlabel("Chi phí trung bình (10⁻³ USD / truy vấn)")
    ax.set_ylabel("Điểm chất lượng trung bình")
    ax.set_title("B0, B1, B2 trên tập development (n = " + f"{n:,}".replace(",", ".") + ")", fontsize=10)
    ax.grid(alpha=.3); ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout(); fig.savefig(FIG / "tuan03_b0_b2_dev.png")
    fig_ok = True
except Exception as e:
    print("Không vẽ được đồ thị:", e); fig_ok = False

# ---------------- 7. Tóm tắt ----------------
try:
    import sklearn; skv = sklearn.__version__
except Exception:
    skv = None
out = dict(sha256=sha, n_dev=n, n_test_core_khong_dung=n_test_core, mo_hinh_manh=S, mo_hinh_yeu=W,
           B0=base.iloc[0].to_dict(), B1=base.iloc[1].to_dict(), B2_p05=base.iloc[2].to_dict(),
           Oracle=base.iloc[3].to_dict(), APGR_B2=apgr_b2, dem_token=tok_method,
           sanity_dat=f"{int(chk.dat.sum())}/{len(chk)}", do_thi=fig_ok,
           thoi_gian_chay_giay=round(time.time() - t0, 1),
           versions=dict(python=sys.version.split()[0], pandas=pd.__version__, numpy=np.__version__,
                         sklearn=skv))
(ROOT / "results/tuan03_baseline.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float))
print(json.dumps(out, ensure_ascii=False, indent=2, default=float))
