"""Tuần 5, bước 1 – M2 trên development: chọn siêu tham số, biến thể, ngưỡng; đóng băng.

Chạy (từ thư mục gốc repo, trong .venv):
    python scripts/tuan05_m2_dev.py 2>&1 | tee results/tuan05_m2_dev_log.txt
Chỉ nạp phân vùng development. Đầu ra: configs/tuan05_dong_bang.json, results/tuan05_m2_dev.json,
results/tables/tuan05_m2_dev_*.csv. Bước 2 (scripts/tuan05_test.py) chạy trên test đúng một lần.
"""
import hashlib, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.routing.baselines import bootstrap_ci, evaluate
from src.routing.classifier import TextFeatures, apgr_cost, fit_cost, fit_prob, score
from src.routing.data import folds, load_split
from src.routing.rule_based import CellRouter, apgr

t0 = time.time()
CFG = json.loads((ROOT / "configs/tuan05_m2.json").read_text())
TAB = ROOT / "results/tables"; TAB.mkdir(parents=True, exist_ok=True)
SEED, K = CFG["seed"], CFG["so_fold"]
dev = load_split(ROOT, CFG, "dev")
n = len(dev)
ss, sw, cs, cw = (dev[c].to_numpy() for c in ["ss", "sw", "cs", "cw"])
S0, S1, C0, C1 = sw.mean(), ss.mean(), cw.mean(), cs.mean()
y = (ss > sw).astype(int)
fold = folds(dev._group, K)
print("dev:", n, "| tỷ lệ y=1:", round(y.mean(), 4), "| fold:", np.bincount(fold).tolist())

# ---------------- 1. Dự đoán ngoài fold cho mỗi bộ đặc trưng và mỗi C ----------------
prob, logdc, luoi, conv = {}, {}, [], True
fam_oof = np.empty(n, object)
for nhan in [False, True]:
    p = {C: np.zeros(n) for C in CFG["luoi_C"]}; lc = np.zeros(n)
    for k in range(K):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        f = TextFeatures(CFG["tfidf"], nhan).fit(dev.iloc[tr])
        Xtr, Xte = f.transform(dev.iloc[tr]), f.transform(dev.iloc[te])
        for C in CFG["luoi_C"]:
            m = fit_prob(Xtr, y[tr], C, SEED)
            conv &= int(m.n_iter_[0]) < 2000
            p[C][te] = m.predict_proba(Xte)[:, 1]
        lc[te] = fit_cost(Xtr, (cs - cw)[tr], CFG["ridge_alpha"]).predict(Xte)
        if not nhan:  # văn bản có lộ nhóm tác vụ không? (kiểm chứng nhận định ở mục 3.4.1)
            fam_oof[te] = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, dev.family.iloc[tr]).predict(Xte)
        print(f"nhãn={nhan} fold {k}: {Xtr.shape[1]} đặc trưng, {time.time() - t0:.0f} giây", flush=True)
    ll = {C: log_loss(y, p[C]) for C in p}
    Cb = min(ll, key=ll.get)
    for C in p:
        luoi.append(dict(nhan_tac_vu=nhan, C=C, log_loss=ll[C], AUC=roc_auc_score(y, p[C]), chon=C == Cb))
    prob[nhan], logdc[nhan] = (Cb, p[Cb]), lc
luoi = pd.DataFrame(luoi); luoi.to_csv(TAB / "tuan05_m2_dev_luoi_C.csv", index=False)
print(luoi.round(4).to_string())
acc_fam = accuracy_score(dev.family, fam_oof)
print("Độ chính xác đoán nhóm tác vụ từ văn bản (OOF):", round(acc_fam, 4))

# ---------------- 2. Khả năng phân biệt: tổng thể và trong từng nhóm ----------------
rows = []
base_sub = np.zeros(n)  # tham chiếu: tần suất y=1 của tác vụ con, học ngoài fold
for k in range(K):
    tr, te = fold != k, fold == k
    r = pd.Series(y[tr]).groupby(dev.eval_name[tr].to_numpy()).mean()
    base_sub[te] = dev.eval_name[te].map(r).fillna(y[tr].mean())
for ten, q in [("Tần suất theo tác vụ con", base_sub), ("M2 văn bản", prob[False][1]), ("M2 văn bản + nhãn", prob[True][1])]:
    r = dict(mo_hinh=ten, AUC=roc_auc_score(y, q), log_loss=log_loss(y, np.clip(q, 1e-6, 1 - 1e-6)), Brier=brier_score_loss(y, q),
             do_chinh_xac_05=accuracy_score(y, q >= .5))
    for f, g in dev.groupby("family"):
        r[f"AUC_{f}"] = roc_auc_score(y[g.index], q[g.index])
    rows.append(r)
pb = pd.DataFrame(rows); pb.to_csv(TAB / "tuan05_m2_dev_phan_biet.csv", index=False)
print("Lớp đa số:", round(1 - y.mean(), 4)); print(pb.round(4).T.to_string())
r2dc = {str(k): float(1 - ((np.log(cs - cw) - v) ** 2).sum() / ((np.log(cs - cw) - np.log(cs - cw).mean()) ** 2).sum()) for k, v in logdc.items()}
print("R² OOF của log Δc:", r2dc)

# ---------------- 3. Đường cong và điểm vận hành ----------------
ev = lambda u: evaluate(u, ss, sw, cs, cw)
b2 = lambda c: S0 + (c - C0) / (C1 - C0) * (S1 - S0)

def curve(sc, ten, nguong):
    return pd.DataFrame([dict(bien_the=ten, nguong=t, **ev(sc >= t)) for t in nguong])

def pick(cv, op):
    if "ty_le_diem_B1" in op:
        ok = cv[cv.diem_tb >= op["ty_le_diem_B1"] * S1]
        return ok.sort_values(["chi_phi_tb_usd", "nguong"], ascending=[True, False]).iloc[0]
    ok = cv[cv.chi_phi_tb_usd <= op["ty_le_chi_phi_B1"] * C1]
    return ok.sort_values(["diem_tb", "nguong"], ascending=[False, False]).iloc[0]

diem = {t: score(prob[v["nhan_tac_vu"]][1], logdc[v["nhan_tac_vu"]], v["theo_chi_phi"]) for t, v in CFG["bien_the_M2"].items()}
for ten, kieu in [("M1-S", "S"), ("M1-T", "T")]:  # đối chứng, đánh giá OOF như Tuần 4
    ro = np.zeros(n)
    for k in range(K):
        tr, te = fold != k, fold == k
        ro[te] = CellRouter(kieu).fit(dev[tr], ss[tr], sw[tr], cs[tr], cw[tr]).ratio(dev[te])
    diem[ten] = ro
cvs, summ = [], []
for ten, sc in diem.items():
    if ten.startswith("M1"):
        ng = np.concatenate([[np.inf], np.unique(sc[np.isfinite(sc)])[::-1], [-np.inf]])
    else:
        ng = np.concatenate([[np.inf], np.unique(np.quantile(sc, np.linspace(0, 1, CFG["so_diem_nguong"] + 1)))[::-1], [-np.inf]])
    cv = curve(sc, ten, ng); cvs.append(cv)
    r = dict(bien_the=ten, APGR_OOF=apgr(cv.ty_le_goi_manh, cv.PGR), APGR_chi_phi_OOF=apgr_cost(cv.chi_phi_tb_usd, cv.PGR, C0, C1))
    for key, op in CFG["diem_van_hanh"].items():
        p_ = pick(cv, op); u = sc >= p_.nguong
        lo, hi = bootstrap_ci(np.where(u, ss, sw), CFG["bootstrap_so_lan"], SEED)
        r.update({f"{key}_nguong": p_.nguong, f"{key}_ty_le_goi_manh": p_.ty_le_goi_manh, f"{key}_diem": p_.diem_tb,
                  f"{key}_diem_ci_lo": lo, f"{key}_diem_ci_hi": hi, f"{key}_chi_phi_tb_usd": p_.chi_phi_tb_usd,
                  f"{key}_tiet_kiem": p_.tiet_kiem_so_voi_B1, f"{key}_PGR": p_.PGR, f"{key}_hon_B2": p_.diem_tb - b2(p_.chi_phi_tb_usd)})
    summ.append(r)
summ = pd.DataFrame(summ); summ.to_csv(TAB / "tuan05_m2_dev_tong_hop.csv", index=False)
cvs = pd.concat(cvs); cvs.to_csv(TAB / "tuan05_m2_dev_duong_cong.csv", index=False)
pd.set_option("display.width", 220); print(summ.round(6).T.to_string())
chinh = summ[summ.bien_the.isin(CFG["bien_the_chinh_chi_dung_van_ban"])].sort_values("APGR_chi_phi_OOF", ascending=False).iloc[0].bien_the
print("Biến thể M2 chính:", chinh)

# ---------------- 4. Từ khóa có trọng số lớn nhất (học trên toàn dev) ----------------
f = TextFeatures(CFG["tfidf"], False).fit(dev)
m = fit_prob(f.transform(dev), y, prob[False][0], SEED)
ten_dt = np.append(f.vec.get_feature_names_out(), "[log độ dài]")
o = np.argsort(m.coef_[0])
kw = pd.DataFrame(dict(goi_GPT4=ten_dt[o[::-1][:25]], he_so_duong=m.coef_[0][o[::-1][:25]], giu_Mixtral=ten_dt[o[:25]], he_so_am=m.coef_[0][o[:25]]))
kw.to_csv(TAB / "tuan05_m2_dev_tu_khoa.csv", index=False); print(kw.round(3).to_string())

# ---------------- 5. Thành phần nhóm tác vụ theo 10 khoảng độ dài (bổ sung Bảng 3.12) ----------------
q = np.unique(np.quantile(dev.len_tok, np.linspace(0, 1, 11)[1:-1]))
kh = np.searchsorted(q, dev.len_tok, side="right")
tp = pd.crosstab([f"L{i}" for i in kh], dev.family.to_numpy(), normalize="index")
tp.to_csv(TAB / "tuan05_do_dai_thanh_phan_nhom.csv"); print(tp.round(3).to_string())

# ---------------- 6. Đóng băng ----------------
m1_path = ROOT / "configs/tuan04_m1_dong_bang.json"
frozen = dict(ghi_chu="Đóng băng trước khi đọc bất kỳ kết quả test nào; tuan05_test.py áp dụng nguyên trạng.",
              sha256_du_lieu=CFG["sha256"], n_dev=n, bien_the_M2_chinh=chinh,
              C={"van_ban": prob[False][0], "van_ban_va_nhan": prob[True][0]},
              nguong={r.bien_the: {"A": r.A_nguong, "B": r.B_nguong} for r in summ.itertuples() if r.bien_the.startswith("M2")},
              M1_S={"tep": "configs/tuan04_m1_dong_bang.json", "sha256_tep": hashlib.sha256(m1_path.read_bytes()).hexdigest()},
              M1_T=CFG["M1_T_lambda"])
(ROOT / "configs/tuan05_dong_bang.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2, default=float))

# ---------------- 7. Sanity-check ----------------
w4 = pd.read_csv(TAB / "tuan04_m1_tong_hop.csv").set_index("bien_the")
s5 = summ.set_index("bien_the")
chk = [("Số truy vấn development", n, "24336", n == 24336), ("Số dòng test được nạp", int((dev.split != "dev").sum()), "0", bool((dev.split == "dev").all())),
       ("S(B0), S(B1) khớp Tuần 3", f"{S0:.3f} / {S1:.3f}", "0.552 / 0.792", round(S0, 3) == .552 and round(S1, 3) == .792),
       ("Mọi lần học Logistic Regression hội tụ", conv, "True", conv),
       ("Mọi truy vấn có dự đoán ngoài fold", int((prob[False][1] == 0).sum()), "0", bool((prob[False][1] > 0).all())),
       ("Đánh giá lại M1-S OOF khớp Tuần 4 (APGR lệch)", f"{abs(s5.APGR_OOF['M1-S'] - w4.APGR_OOF['M1-S']):.4f}", "< 0.01", abs(s5.APGR_OOF["M1-S"] - w4.APGR_OOF["M1-S"]) < .01),
       ("Ngưỡng M1-T Tuần 4 vẫn cho đúng điểm A (OOF)", f"{ev(diem['M1-T'] >= CFG['M1_T_lambda']['A'])['diem_tb']:.6f}", f"{w4.A_diem['M1-T']:.6f}",
        abs(ev(diem["M1-T"] >= CFG["M1_T_lambda"]["A"])["diem_tb"] - w4.A_diem["M1-T"]) < 1e-9)]
chk = pd.DataFrame(chk, columns=["kiem_tra", "gia_tri", "nguong", "dat"]); chk.to_csv(TAB / "tuan05_m2_dev_sanity.csv", index=False)
print(chk.to_string())
import sklearn
out = dict(n_dev=n, ty_le_y1=float(y.mean()), do_chinh_xac_doan_nhom=acc_fam, R2_log_dc=r2dc, bien_the_chinh=chinh, C=frozen["C"],
           sanity=f"{int(chk.dat.sum())}/{len(chk)}", thoi_gian_giay=round(time.time() - t0, 1),
           versions=dict(python=sys.version.split()[0], pandas=pd.__version__, numpy=np.__version__, sklearn=sklearn.__version__))
(ROOT / "results/tuan05_m2_dev.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float))
print(json.dumps(out, ensure_ascii=False, default=float))
