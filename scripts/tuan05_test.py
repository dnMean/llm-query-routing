"""Tuần 5, bước 2 – Đánh giá trên tập test đóng băng (10.442 truy vấn), chạy đúng MỘT lần.

Chạy (từ thư mục gốc repo, sau khi configs/tuan05_dong_bang.json đã được commit):
    python scripts/tuan05_test.py 2>&1 | tee results/tuan05_test_log.txt
Nếu results/tuan05_test.json đã tồn tại, script dừng. Để kiểm tra tái lập ở Tuần 6 dùng
    python scripts/tuan05_test.py --tai-lap      (tính lại, so với bảng đã lưu, không ghi đè)
Không có tham số nào được chọn trong script này. Bảng quyết định từng truy vấn và mẫu lỗi có nội dung
prompt chỉ lưu cục bộ trong data/processed/ (không đưa lên git).
"""
import hashlib, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.routing.baselines import b2_random, evaluate, oracle
from src.routing.classifier import TextFeatures, apgr_cost, fit_cost, fit_prob, score
from src.routing.data import load_split
from src.routing.rule_based import CellRouter, apgr

LAI = "--tai-lap" in sys.argv
OUT = ROOT / "results/tuan05_test.json"
if OUT.exists() and not LAI:
    raise SystemExit("Tập test đã được chạy; không chạy lại (dùng --tai-lap để kiểm tra tái lập).")
t0 = time.time()
CFG = json.loads((ROOT / "configs/tuan05_m2.json").read_text())
fz_raw = (ROOT / "configs/tuan05_dong_bang.json").read_bytes(); FZ = json.loads(fz_raw)
m1_raw = (ROOT / FZ["M1_S"]["tep"]).read_bytes(); M1 = json.loads(m1_raw)
assert hashlib.sha256(m1_raw).hexdigest() == FZ["M1_S"]["sha256_tep"], "cấu hình M1-S đã bị đổi"
TAB, SEED, NB = ROOT / "results/tables", CFG["seed"], CFG["bootstrap_so_lan"]

# ---------------- 1. Học lại trên TOÀN development với tham số đóng băng ----------------
dev = load_split(ROOT, CFG, "dev"); test = load_split(ROOT, CFG, "test")
n = len(test)
print("dev", len(dev), "| test", n, "| cấu hình đóng băng", hashlib.sha256(fz_raw).hexdigest()[:12])
diem, prob = {}, {}
ydev = (dev.ss > dev.sw).astype(int).to_numpy()
for nhan, khoa in [(False, "van_ban"), (True, "van_ban_va_nhan")]:
    f = TextFeatures(CFG["tfidf"], nhan).fit(dev); X, Xt = f.transform(dev), f.transform(test)
    prob[nhan] = fit_prob(X, ydev, FZ["C"][khoa], SEED).predict_proba(Xt)[:, 1]
    lc = fit_cost(X, (dev.cs - dev.cw).to_numpy(), CFG["ridge_alpha"]).predict(Xt)
    for t, v in CFG["bien_the_M2"].items():
        if v["nhan_tac_vu"] == nhan:
            diem[t] = score(prob[nhan], lc, v["theo_chi_phi"])
giu = set(M1["tac_vu_con_giu_rieng"])
o_s = np.where(test.eval_name.isin(giu), test.eval_name, test.family)
diem["M1-S"] = np.array([M1["bang_o"].get(o, M1["ty_so_mac_dinh"]) for o in o_s])
diem["M1-T"] = CellRouter("T").fit(dev, *(dev[c].to_numpy() for c in ["ss", "sw", "cs", "cw"])).ratio(test)
nguong = {"M1-S": {"A": M1["lambda_A"], "B": M1["lambda_B"]}, "M1-T": FZ["M1_T"], **FZ["nguong"]}

# ---------------- 2. Chính sách trên test ----------------
ss, sw, cs, cw = (test[c].to_numpy() for c in ["ss", "sw", "cs", "cw"])
S0, S1, C0, C1 = sw.mean(), ss.mean(), cw.mean(), cs.mean()
yt = ss > sw
U = {"B0": np.zeros(n, bool), "B1": np.ones(n, bool), "B2 (p=0,5)": b2_random(n, .5, SEED), "Oracle": oracle(ss, sw)}
for t in ["M1-S", "M1-T", "M2-P", "M2-C", "M2-CS"]:
    for k in "AB":
        U[f"{t}@{k}"] = diem[t] >= nguong[t][k]
ten = list(U)
Sm = np.column_stack([np.where(U[t], ss, sw) for t in ten]); Cm = np.column_stack([np.where(U[t], cs, cw) for t in ten])
rng = np.random.default_rng(SEED)
BS, BC = np.empty((NB, len(ten))), np.empty((NB, len(ten)))
for b in range(NB):
    i = rng.integers(0, n, n); BS[b], BC[b] = Sm[i].mean(0), Cm[i].mean(0)
b0, b1 = ten.index("B0"), ten.index("B1")
ci = lambda v: (float(np.quantile(v, .025)), float(np.quantile(v, .975)))
hB2 = lambda S, C, s0, s1, c0, c1: S - (s0 + (C - c0) / (c1 - c0) * (s1 - s0))
rows = []
for j, t in enumerate(ten):
    r = dict(chinh_sach=t, **evaluate(U[t], ss, sw, cs, cw))
    r["hon_B2_cung_chi_phi"] = hB2(r["diem_tb"], r["chi_phi_tb_usd"], S0, S1, C0, C1)
    for nhan, v in [("diem", BS[:, j]), ("tiet_kiem", 1 - BC[:, j] / BC[:, b1]), ("lech_B1", BS[:, j] - BS[:, b1]),
                    ("hon_B2", hB2(BS[:, j], BC[:, j], BS[:, b0], BS[:, b1], BC[:, b0], BC[:, b1]))]:
        r[f"{nhan}_ci_lo"], r[f"{nhan}_ci_hi"] = ci(v)
    r["ty_le_diem_B1"] = r["diem_tb"] / S1
    rows.append(r)
tong = pd.DataFrame(rows)
cap = []
for a, b in [("M2-C@A", "M1-S@A"), ("M2-C@B", "M1-S@B"), ("M2-P@A", "M1-S@A"), ("M2-P@B", "M1-S@B"),
             ("M2-CS@A", "M1-S@A"), ("M2-CS@B", "M1-S@B"), ("M1-S@A", "M1-T@A"), ("M1-S@B", "M1-T@B")]:
    i, j = ten.index(a), ten.index(b)
    d, dc = BS[:, i] - BS[:, j], BC[:, i] - BC[:, j]
    cap.append(dict(so_sanh=f"{a} − {b}", chenh_diem=Sm[:, i].mean() - Sm[:, j].mean(), diem_lo=ci(d)[0], diem_hi=ci(d)[1],
                    chenh_chi_phi_usd=Cm[:, i].mean() - Cm[:, j].mean(), cp_lo=ci(dc)[0], cp_hi=ci(dc)[1]))
cap = pd.DataFrame(cap)
# B2 mô phỏng trên test
b2 = pd.DataFrame([dict(p=p, **{k: np.mean([evaluate(b2_random(n, p, CFG["B2_hat_giong_dau"] + s), ss, sw, cs, cw)[k] for s in range(CFG["B2_so_hat_giong"])])
                    for k in ["diem_tb", "chi_phi_tb_usd", "ty_le_goi_manh", "PGR"]}) for p in np.linspace(0, 1, 11)])
# Đường cong (mô tả, không chọn tham số)
cvs, ap = [], []
for t, sc in diem.items():
    ng = np.concatenate([[np.inf], np.unique(sc[np.isfinite(sc)])[::-1] if t.startswith("M1") else np.unique(np.quantile(sc, np.linspace(0, 1, 401)))[::-1], [-np.inf]])
    cv = pd.DataFrame([dict(bien_the=t, nguong=x, **evaluate(sc >= x, ss, sw, cs, cw)) for x in ng]); cvs.append(cv)
    ap.append(dict(bien_the=t, APGR=apgr(cv.ty_le_goi_manh, cv.PGR), APGR_chi_phi=apgr_cost(cv.chi_phi_tb_usd, cv.PGR, C0, C1)))
cvs, ap = pd.concat(cvs), pd.DataFrame(ap)
# Khả năng phân biệt của M2
pb = []
for t, q in [("M2 văn bản", prob[False]), ("M2 văn bản + nhãn", prob[True])]:
    r = dict(mo_hinh=t, AUC=roc_auc_score(yt, q), Brier=brier_score_loss(yt, q), do_chinh_xac_05=accuracy_score(yt, q >= .5), lop_da_so=float(1 - yt.mean()))
    for f, g in test.groupby("family"):
        r[f"AUC_{f}"] = roc_auc_score(yt[g.index], q[g.index]) if 0 < yt[g.index].sum() < len(g) else np.nan
    pb.append(r)
pb = pd.DataFrame(pb)

# ---------------- 3. Theo nhóm tác vụ và lỗi định tuyến ----------------
fam_rows, loi = [], []
So = np.maximum(ss, sw)
nhom = [("Cộng", np.arange(n))] + [(f, g.index.to_numpy()) for f, g in test.groupby("family")]
rng = np.random.default_rng(SEED); idx = {f: rng.integers(0, len(i), (NB, len(i))) for f, i in nhom if f != "Cộng"}
for f, i in nhom:
    for t in ten:
        u = U[t][i]; e = evaluate(u, ss[i], sw[i], cs[i], cw[i])
        r = dict(nhom=f, chinh_sach=t, **e, lech_B1=e["diem_tb"] - ss[i].mean())
        if f != "Cộng" and "@" in t:
            c, d, c1 = np.where(u, cs[i], cw[i]), np.where(u, ss[i], sw[i]) - ss[i], cs[i]
            r["tiet_kiem_ci_lo"], r["tiet_kiem_ci_hi"] = ci(1 - c[idx[f]].mean(1) / c1[idx[f]].mean(1))
            r["lech_B1_ci_lo"], r["lech_B1_ci_hi"] = ci(d[idx[f]].mean(1))
        fam_rows.append(r)
        thieu = ~u & (ss[i] > sw[i]); thua = u & (ss[i] == sw[i]); hai = u & (ss[i] < sw[i])
        loi.append(dict(nhom=f, chinh_sach=t, n=len(i), dung=1 - (thieu | thua | hai).mean(), thieu=thieu.mean(), thua=thua.mean(), hai=hai.mean(),
                        thua_ca_hai_dung=(thua & (ss[i] == 1)).mean(), thua_ca_hai_0=(thua & (ss[i] == 0)).mean(),
                        mat_diem_thieu=((ss[i] - sw[i]) * thieu).sum() / n, mat_diem_hai=((sw[i] - ss[i]) * hai).sum() / n,
                        lang_phi_usd=((cs[i] - cw[i]) * (thua | hai)).sum() / n, kem_oracle=(So[i] - np.where(u, ss[i], sw[i])).sum() / n))
fam_rows, loi = pd.DataFrame(fam_rows), pd.DataFrame(loi)
# tác vụ con có nhiều lỗi "thiếu" nhất với M1-S@A
sub = test.assign(thieu=(~U["M1-S@A"] & yt), goi=U["M1-S@A"], mat=(ss - sw) * (~U["M1-S@A"] & yt), hai=(U["M1-S@A"] & (ss < sw))).groupby("eval_name").agg(
    n=("ss", "size"), B0=("sw", "mean"), B1=("ss", "mean"), goi_GPT4=("goi", "mean"), thieu=("thieu", "mean"), hai=("hai", "mean"), mat_diem=("mat", "sum")).reset_index()
sub["mat_diem"] /= n; sub = sub.sort_values("mat_diem", ascending=False)

# ---------------- 4. Sanity-check ----------------
et = tong.set_index("chinh_sach")
chk = [("Số truy vấn test (7 bộ)", n, "10442", n == 10442),
       ("Nhóm prompt có ở cả development và test", len(set(dev._group) & set(test._group)), "0", not set(dev._group) & set(test._group)),
       ("Giá trị thiếu (điểm, chi phí)", int(test[["ss", "sw", "cs", "cw"]].isna().sum().sum()), "0", not test[["ss", "sw", "cs", "cw"]].isna().any().any()),
       ("S(B0), S(B1) tính lại độc lập", f"{S0:.6f} / {S1:.6f}", f"{et.diem_tb['B0']:.6f} / {et.diem_tb['B1']:.6f}", abs(S0 - et.diem_tb["B0"]) < 1e-12 and abs(S1 - et.diem_tb["B1"]) < 1e-12),
       ("Tác vụ con test không có trong bảng ô M1-S", int((~pd.Series(o_s).isin(M1["bang_o"])).sum()), "0", bool(pd.Series(o_s).isin(M1["bang_o"]).all())),
       ("APGR của B2 trên test", f"{apgr(b2.ty_le_goi_manh, b2.PGR):.4f}", "0.5 ± 0.01", abs(apgr(b2.ty_le_goi_manh, b2.PGR) - .5) < .01),
       ("Oracle có điểm cao nhất", f"{et.diem_tb['Oracle']:.4f}", f"≥ {et.diem_tb.drop('Oracle').max():.4f}", et.diem_tb["Oracle"] >= et.diem_tb.drop("Oracle").max()),
       ("Khoảng cách tới Oracle = mất điểm do thiếu + hại", f"{abs(loi.kem_oracle - loi.mat_diem_thieu - loi.mat_diem_hai).max():.1e}", "< 1e-12", bool((abs(loi.kem_oracle - loi.mat_diem_thieu - loi.mat_diem_hai) < 1e-12).all())),
       ("Tổng số truy vấn theo nhóm", int(fam_rows[(fam_rows.nhom != "Cộng") & (fam_rows.chinh_sach == "B0")].n.sum()), str(n), int(fam_rows[(fam_rows.nhom != "Cộng") & (fam_rows.chinh_sach == "B0")].n.sum()) == n)]
chk = pd.DataFrame(chk, columns=["kiem_tra", "gia_tri", "nguong", "dat"])
bang = {"tong_hop": tong, "so_sanh_cap": cap, "b2": b2, "duong_cong": cvs, "apgr": ap, "phan_biet": pb, "theo_nhom": fam_rows, "loi": loi, "tac_vu_con": sub, "sanity": chk}
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
if LAI:
    for k, d in bang.items():
        a = pd.read_csv(TAB / f"tuan05_test_{k}.csv"); nu = d.select_dtypes("number").columns
        x, y_ = d[nu].to_numpy(float), a[nu].to_numpy(float)
        print(k, "khớp" if np.allclose(x, y_, rtol=1e-6, atol=1e-9, equal_nan=True) else "KHÁC")
    raise SystemExit(0)
for k, d in bang.items():
    d.to_csv(TAB / f"tuan05_test_{k}.csv", index=False)
    if k not in ("duong_cong", "theo_nhom", "loi"): print("\n==", k); print(d.round(6).to_string())

# ---------------- 5. Chỉ lưu cục bộ: quyết định từng truy vấn, mẫu lỗi có nội dung ----------------
loc = ROOT / "data/processed"
qd = test.drop(columns="text").assign(prob_van_ban=prob[False], **{t: U[t] for t in ten}); qd.to_csv(loc / "tuan05_test_quyet_dinh.csv", index=False)
chinh = FZ["bien_the_M2_chinh"] + "@A"
raw = pd.read_pickle(ROOT / CFG["du_lieu"]).set_index("sample_id")
with open(loc / "tuan05_mau_loi.txt", "w") as fo:
    for loai, mk in [("THIẾU", ~U[chinh] & yt), ("HẠI", U[chinh] & (ss < sw))]:
        for f, g in test[mk].groupby("family"):
            for i in g.sample(min(3, len(g)), random_state=SEED).index:
                r = raw.loc[test.sample_id[i]]
                fo.write(f"\n##### {loai} | {f} | {test.sample_id[i]} | GPT-4 {ss[i]} Mixtral {sw[i]} | p={prob[False][i]:.2f}\nPROMPT: {test.text[i][-700:]}\n"
                         f"GPT-4: {str(r[CFG['mo_hinh_manh'] + '|model_response'])[:500]}\nMIXTRAL: {str(r[CFG['mo_hinh_yeu'] + '|model_response'])[:500]}\n")
OUT.write_text(json.dumps(dict(ngay_chay=time.strftime("%Y-%m-%d %H:%M"), n_test=n, sha256_dong_bang=hashlib.sha256(fz_raw).hexdigest(),
                               bien_the_M2_chinh=FZ["bien_the_M2_chinh"], sanity=f"{int(chk.dat.sum())}/{len(chk)}",
                               thoi_gian_giay=round(time.time() - t0, 1), python=sys.version.split()[0]), ensure_ascii=False, indent=2))
print(OUT.read_text())
