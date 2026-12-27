"""Tính lại từ dữ liệu gốc các con số nêu trong lời văn của báo cáo (mục 2.4, 3.1–3.8, Kết luận).
Không gọi src/routing: chỉ đọc tệp RouterBench, bảng chia, bảng quyết định trên test và các bảng/log kết quả.
Dùng: python kiem_tra_so_lieu_trong_loi_van.py <repository> <thư mục data> <tệp csv đầu ra>"""
import sys, json, csv, hashlib, os, re
import numpy as np, pandas as pd
REPO, DATA, OUT = sys.argv[1:4]
T = lambda f: pd.read_csv(f"{REPO}/results/tables/{f}.csv")
J = lambda f: json.load(open(f"{REPO}/results/{f}.json"))
L = lambda f: open(f"{REPO}/results/{f}", encoding="utf-8").read()
rows = []
def c(muc, mota, bao_cao, tinh, le=None, nguon="tính lại từ dữ liệu gốc"):
    if isinstance(bao_cao, str): ok = str(tinh) == bao_cao
    else:
        d = le if le is not None else (len(repr(bao_cao).split(".")[1]) if isinstance(bao_cao, float) else 0)
        ok = abs(float(tinh) - bao_cao) <= .5 * 10 ** -d + 1e-9
    rows.append([muc, mota, bao_cao, tinh if isinstance(tinh, str) else f"{float(tinh):.8g}", nguon, "khớp" if ok else "KHÔNG KHỚP"])
G, M = "gpt-4-1106-preview", "mistralai/mixtral-8x7b-chat"
p = DATA + "/raw/routerbench_0shot.pkl"
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
raw = pd.read_pickle(p); sp = pd.read_csv(DATA + "/processed/split_dev_test.csv")
c("3.1", "Kích thước tệp (byte)", 99567659, os.path.getsize(p)); c("3.1", "SHA-256", "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d", sha(p))
c("3.1", "Số dòng", 36497, len(raw)); c("3.1", "Số cột", 37, raw.shape[1]); c("3.1", "Số giá trị thiếu", 0, raw.isna().sum().sum()); c("3.1", "Số tác vụ", 86, raw.eval_name.nunique())
mods = [x[:-len("|total_cost")] for x in raw.columns if x.endswith("|total_cost")]
c("3.1", "Số mô hình", 11, len(mods)); c("2.4", "Số kết quả = truy vấn × mô hình", 401467, len(raw) * len(mods))
txt = raw.prompt.astype(str); md = txt.map(lambda s: hashlib.md5(s.encode()).hexdigest())
c("PL C", "Số prompt khác nhau", 36481, txt.nunique()); c("PL C", "Số bản ghi trùng", 16, len(raw) - txt.nunique()); c("PL C", "Số giá trị oracle_model_to_route_to", 12, raw.oracle_model_to_route_to.nunique())
sc = raw[mods].astype(float); 
nb = ~sc.isin([0, 1]); c("2.4", "Tỷ lệ điểm không nhị phân, % (trên mọi cặp truy vấn–mô hình)", 21, nb.to_numpy().mean() * 100, nguon="tính lại từ dữ liệu gốc")
d = raw.set_index("sample_id")[["eval_name"]].assign(s=raw[G].astype(float).values, w=raw[M].astype(float).values, cs=raw[G + "|total_cost"].values, cw=raw[M + "|total_cost"].values)
d = d.join(sp.set_index("sample_id"))
fam = lambda e: "MMLU" if e.startswith("mmlu") else "MT-Bench" if e.startswith("mtbench") else {"hellaswag": "HellaSwag", "grade-school-math": "GSM8K", "arc-challenge": "ARC-Challenge", "winogrande": "Winogrande", "mbpp": "MBPP"}.get(e, "Khác")
d["f"] = d.eval_name.map(fam)
c("3.1", "Tỷ lệ chi phí GPT-4/Mixtral toàn tệp", 24, d.cs.mean() / d.cw.mean())
dv = sp.set_index("sample_id").split.eq("dev"); scd = sc.set_index(raw.sample_id)[dv.reindex(raw.sample_id).values].mean()
c("3.1", "Mô hình điểm cao nhất trên development", G, scd.idxmax()); c("3.1", "Điểm GPT-4 trên development (toàn tệp)", .781, scd.max())
c("3.2", "Dev toàn tệp", 25544, dv.sum()); c("3.2", "Test toàn tệp", 10953, (~dv).sum())
gr = sp.groupby("_group").split.nunique(); c("3.2", "Nhóm prompt ở cả hai phân vùng", 0, (gr > 1).sum())
c("3.2", "Truy vấn ngoài 7 bộ", 1719, (d.f == "Khác").sum()); c("3.2", "Tác vụ ngoài 7 bộ", 21, d[d.f == "Khác"].eval_name.nunique())
D, X = d[(d.split == "dev") & (d.f != "Khác")], d[(d.split == "test") & (d.f != "Khác")]
c("3.2", "Development 7 bộ", 24336, len(D)); c("3.2", "Test 7 bộ", 10442, len(X))
orc = lambda z: z.s > z.w
def ev(z, g):
    S, Cc = np.where(g, z.s, z.w).mean(), np.where(g, z.cs, z.cw).mean(); S0, S1, C0, C1 = z.w.mean(), z.s.mean(), z.cw.mean(), z.cs.mean()
    return dict(S=S, C=Cc, r=np.mean(g), t=1 - Cc / C1, pgr=(S - S0) / (S1 - S0), ibc=(S - S0) / (Cc - C0) if Cc > C0 else np.nan, tl=S / S1, b2=S - (S0 + (Cc - C0) / (C1 - C0) * (S1 - S0)))
o, b0, b1 = ev(D, orc(D)), ev(D, np.zeros(len(D), bool)), ev(D, np.ones(len(D), bool))
c("3.2", "Mixtral không kém, dev, %", 66.5, (D.w >= D.s).mean() * 100); c("3.2", "Chi phí Oracle / B1, %", 43, o["C"] / b1["C"] * 100); c("3.2", "Chi phí Oracle, 1e-3", 1.41, o["C"] * 1e3); c("3.2", "Chi phí B1, 1e-3", 3.26, b1["C"] * 1e3)
pl = J("tuan02_bosung")["pilot"]; pc = T("tuan02_pilot40")
for a, b, k in [("GPT-4", .769, pc[G].mean()), ("Mixtral", .600, pc[M].mean()), ("tỷ lệ chi phí", 23.8, pc[G + "|total_cost"].mean() / pc[M + "|total_cost"].mean()), ("Mixtral không kém %", 72.5, (pc[M] >= pc[G]).mean() * 100), ("Oracle", .831, pc[[G, M]].max(axis=1).mean())]: c("3.2", "Pilot: " + a, b, k, 3 if b < 1 else 1, "tuan02_pilot40.csv")
c("3.2", "MBPP + MT-Bench, % development (dưới 1,3)... nhỏ hơn 1,5", "True", str(bool(D.f.isin(["MBPP", "MT-Bench"]).mean() < .015)))
for f in ["MBPP", "MT-Bench"]: rows.append(["3.2", f"Tỷ trọng {f} trong development, %", "< 1,3", f"{(D.f == f).mean() * 100:.4g}", "tính lại từ dữ liệu gốc", "khớp" if (D.f == f).mean() < .013 else "KHÔNG KHỚP"])
c("3.3", "Thời gian chạy Tuần 3 (giây)", 13.2, J("tuan03_baseline")["thoi_gian_chay_giay"], nguon="results/tuan03_baseline.json")
c("3.3.2", "Giảm điểm B0 so với B1", .240, b1["S"] - b0["S"], 3); c("3.3.2", "Giảm tương đối, %", 30.3, (1 - b0["S"] / b1["S"]) * 100); c("3.3.2", "Mixtral cao hơn GPT-4, %", 5.7, (D.w > D.s).mean() * 100)
c("3.3.2", "IBC(B1)", 76.8, b1["ibc"]); c("3.3.2", "IBC Oracle", 217.5, o["ibc"]); bt = T("tuan03_baseline_dev").set_index("chinh_sach"); c("3.3.2", "IBC(B2)", 75.6, bt[bt.index.str.startswith("B2")].IBC.iloc[0], nguon="tuan03_baseline_dev.csv")
q = T("tuan03_b2_quet_p"); c("3.3.2", "|z| lớn nhất", .88, q.lech_diem_chuan_hoa.abs().max(), nguon="tuan03_b2_quet_p.csv"); c("3.3.2", "Lệch tỷ lệ gọi lớn nhất, điểm %", .06, (q.ty_le_goi_manh_tb - q.p).abs().max() * 100, nguon="tuan03_b2_quet_p.csv")
c("3.3.2", "APGR của B2", .5001, J("tuan03_baseline")["APGR_B2"], nguon="results/tuan03_baseline.json"); c("3.3.2", "SD lớn nhất", .0017, q.diem_sd.max(), nguon="tuan03_b2_quet_p.csv")
rows.append(["3.3.2", "1,96 × SD (báo cáo: khoảng 0,0035)", "≈0.0035", f"{1.96 * q.diem_sd.max():.3g}", "tuan03_b2_quet_p.csv", "khớp" if .0030 < 1.96 * q.diem_sd.max() < .0036 else "KHÔNG KHỚP"])
c("3.3.2", "GSM8K, % truy vấn dev", 21.4, (D.f == "GSM8K").mean() * 100); c("3.3.2", "GSM8K, % chi phí B1 dev", 56.1, D[D.f == "GSM8K"].cs.sum() / D.cs.sum() * 100)
hm = D.f.isin(["HellaSwag", "MMLU"]); c("3.3.2", "HellaSwag + MMLU, % truy vấn", 69, hm.mean() * 100); c("3.3.2", "HellaSwag + MMLU, % chi phí", 37, D[hm].cs.sum() / D.cs.sum() * 100)
# 3.4
r = T("tuan04_m1_bang_quy_tac"); fz = json.load(open(REPO + "/configs/tuan04_m1_dong_bang.json"))
e = D.groupby("eval_name").agg(n=("s", "size"), ds=("s", "mean"), dw=("w", "mean"), c1=("cs", "mean"), c0=("cw", "mean")); e["ty"] = (e.ds - e.dw) / (e.c1 - e.c0)
for k, v in [("winogrande", 544), ("mmlu-elementary-mathematics", 455), ("mmlu-conceptual-physics", 386), ("mmlu-abstract-algebra", 357), ("mmlu-high-school-mathematics", 330), ("mmlu-moral-scenarios", 320), ("hellaswag", 208), ("mbpp", 15), ("grade-school-math", 17), ("mmlu-high-school-european-history", 15), ("mmlu-high-school-world-history", 10), ("mtbench", 2)]: c("3.4.4", "Δs/Δc " + k, v, e.ty[k])
c("3.4.4", "Δs/Δc MT-Bench lùi về nhóm", 17, r.set_index("o_quy_tac").ty_so["MT-Bench"], nguon="tuan04_m1_bang_quy_tac.csv"); rr = r.sort_values("ty_so", ascending=False).reset_index(drop=True)
c("3.4.4", "Hạng của HellaSwag", 12, rr.index[rr.o_quy_tac == "hellaswag"][0] + 1, nguon="tuan04_m1_bang_quy_tac.csv")
c("3.4.1", "Số ô M1-S", 64, len(r), nguon="tuan04_m1_bang_quy_tac.csv"); c("3.4.4", "Ô gọi GPT-4 tại A", 51, r.goi_manh_A.sum()); c("3.4.4", "Ô giữ Mixtral tại A", 13, (~r.goi_manh_A).sum()); c("3.4.4", "Truy vấn giữ tại A", 6755, r[~r.goi_manh_A].n.sum())
c("3.4.4", "Ô gọi GPT-4 tại B", 58, r.goi_manh_B.sum()); c("3.4.4", "Truy vấn giữ tại B", 5872, r[~r.goi_manh_B].n.sum()); c("3.4.4", "Chủ đề MMLU giữ Mixtral tại A", 9, (~r.goi_manh_A & r.o_quy_tac.str.startswith("mmlu")).sum())
c("3.4.3", "Ô nhỏ nhất", 27, r.n.min()); c("3.4.6", "IBC toàn development (tỷ số mặc định)", 76.76, b1["ibc"])
mj = J("tuan04_m1"); c("3.4.6", "λ_A", 61.78, mj["lambda_A"], nguon="results/tuan04_m1.json"); c("3.4.6", "λ_B", 17.52, mj["lambda_B"], nguon="results/tuan04_m1.json"); c("3.4.2", "Fold nhỏ nhất", 4800, min(mj["co_fold"])); c("3.4.2", "Fold lớn nhất", 4927, max(mj["co_fold"]))
fo = D._group.map(lambda g: int(hashlib.md5(g.encode()).hexdigest(), 16) % 5); c("3.4.2", "Cỡ fold tính lại", "[4800, 4902, 4875, 4927, 4832]", str(fo.value_counts().sort_index().tolist()))
c("3.4.2", "Ngưỡng 95% S(B1) dev", .752, .95 * b1["S"]); c("3.4.2", "50% C(B1) dev, 1e-3", 1.632, .5 * b1["C"] * 1e3); c("3.4.2", "Số giá trị λ", 184, T("tuan04_m1_duong_cong").query("bien_the=='M1-S'").groupby("che_do").size().iloc[0], nguon="tuan04_m1_duong_cong.csv")
c("3.4.2", "Thời gian chạy Tuần 4 (giây)", 8.0, re.search(r"thời gian chạy: ([\d.]+)", L("tuan04_log.txt"))[1], nguon="results/tuan04_log.txt")
s = T("tuan04_m1_tong_hop").set_index("bien_the"); a = s.loc["M1-S"]; n4 = "tuan04_m1_tong_hop.csv"
c("3.4.3", "M1-S@A, % S(B1)", 95.2, a.A_diem / b1["S"] * 100, nguon=n4); c("3.4.3", "Giảm điểm M1-S@A", .038, -a.A_lech_B1, nguon=n4); c("3.4.3", "… cận dưới", .036, -a.A_lech_B1_ci_hi, nguon=n4); c("3.4.3", "… cận trên", .041, -a.A_lech_B1_ci_lo, nguon=n4)
c("3.4.3", "B2 cùng chi phí", .633, a.A_diem - a.A_hon_B2_cung_chi_phi, nguon=n4); rows.append(["3.4.3", "Hơn B2 / 0,0035", "> 30", f"{a.A_hon_B2_cung_chi_phi / .0035:.4g}", n4, "khớp" if a.A_hon_B2_cung_chi_phi / .0035 > 30 else "KHÔNG KHỚP"])
c("3.4.3", "Chi phí A / B1, %", 36.5, a.A_chi_phi_tb_usd / b1["C"] * 100, nguon=n4); c("3.4.3", "Chi phí B / B1, %", 40.0, a.B_chi_phi_tb_usd / b1["C"] * 100, nguon=n4); c("3.4.4", "Oracle − M1-S@B", .071, o["S"] - a.B_diem, nguon=n4)
u = T("tuan04_m1_duong_cong").query("bien_the=='M1-S' and che_do=='OOF'").sort_values("chi_phi_tb_usd"); u1 = u[u.chi_phi_tb_usd < .002].iloc[-1]; u2 = u[u.chi_phi_tb_usd > .002].iloc[0]; n7 = "tuan04_m1_duong_cong.csv"
c("3.4.3", "Điểm gãy: chi phí trước, 1e-3", 1.31, u1.chi_phi_tb_usd * 1e3, nguon=n7); c("3.4.3", "Điểm gãy: chi phí sau, 1e-3", 3.08, u2.chi_phi_tb_usd * 1e3, nguon=n7); c("3.4.3", "Điểm gãy: số lần tăng", 2.4, u2.chi_phi_tb_usd / u1.chi_phi_tb_usd, nguon=n7); c("3.4.3", "Điểm gãy: điểm thêm", .030, u2.diem_tb - u1.diem_tb, 3, nguon=n7)
c("3.4.6", "Tác vụ con giữ riêng", 63, r.o_quy_tac.isin(D.eval_name.unique()).sum(), nguon="tuan04_m1_bang_quy_tac.csv"); rows.append(["3.4.3", "Phần lớn ô có từ khoảng 70 truy vấn", "> 50% số ô", f"{(r.n >= 70).mean() * 100:.0f}%", "tuan04_m1_bang_quy_tac.csv", "khớp" if (r.n >= 70).mean() > .5 else "KHÔNG KHỚP"])
dd = T("tuan05_do_dai_thanh_phan_nhom").set_index("row_0") * 100
for k, v in [("Winogrande", 38.2), ("MMLU", 34.6), ("MBPP", 13.0), ("ARC-Challenge", 12.7), ("MT-Bench", 1.6)]: c("3.4.4", "L0: % " + k, v, dd.loc["L0", k], nguon="tuan05_do_dai_thanh_phan_nhom.csv")
c("3.4.4", "GSM8K ở L7–L9, thấp nhất %", 62, dd.loc[["L7", "L8", "L9"], "GSM8K"].min()); c("3.4.4", "… cao nhất %", 74, dd.loc[["L7", "L8", "L9"], "GSM8K"].max()); c("3.4.4", "HellaSwag ở L5–L6, thấp nhất %", 64, dd.loc[["L5", "L6"], "HellaSwag"].min()); c("3.4.4", "… cao nhất %", 77, dd.loc[["L5", "L6"], "HellaSwag"].max())
c("3.4.4", "Spearman độ dài – Δs", .097, re.search(r"Spearman\(độ dài, Δs\) = ([\d.]+)", L("tuan04_log.txt"))[1], nguon="results/tuan04_log.txt")
mm = J("tuan05_m2_dev"); n5 = "results/tuan05_m2_dev.json"
c("3.4.7", "Tỷ lệ y=1, %", 33.5, (D.s > D.w).mean() * 100); c("3.4.7", "R² log Δc", .953, mm["R2_log_dc"]["False"], nguon=n5); c("3.4.7", "C", .3, mm["C"]["van_ban"], nguon=n5); c("3.4.7", "C (có nhãn)", .3, mm["C"]["van_ban_va_nhan"], nguon=n5); c("3.4.7", "Đoán nhóm, %", 99.6, mm["do_chinh_xac_doan_nhom"] * 100, nguon=n5); c("3.4.7", "Thời gian (giây)", 152, mm["thoi_gian_giay"], nguon=n5)
z = T("tuan05_m2_dev_tong_hop").set_index("bien_the"); c("3.4.7", "M2-CS − M2-C APGR chi phí", .007, z.APGR_chi_phi_OOF["M2-CS"] - z.APGR_chi_phi_OOF["M2-C"], nguon="tuan05_m2_dev_tong_hop.csv"); c("3.4.7", "τ_A", 112.8, z.A_nguong["M2-C"]); c("3.4.7", "τ_B", 60.8, z.B_nguong["M2-C"])
kw = T("tuan05_m2_dev_tu_khoa").goi_GPT4.tolist(); c("3.4.7", "title, header, substeps, how to nằm trong các từ dương lớn nhất", "True", str(all(k in kw for k in ["title", "header", "substeps", "how to"])), nguon="tuan05_m2_dev_tu_khoa.csv")
# 3.5: tính lại từ quyết định
Q = pd.read_csv(DATA + "/processed/tuan05_test_quyet_dinh.csv").set_index("sample_id"); X = X.loc[Q.index]
c("3.5", "Điểm, chi phí trong bảng quyết định trùng dữ liệu gốc", "True", str(bool(np.allclose(X[["s", "w", "cs", "cw"]], Q[["ss", "sw", "cs", "cw"]])))); th = T("tuan05_test_tong_hop").set_index("chinh_sach")
E = {k: ev(X, Q[k].to_numpy(bool)) for k in th.index}
for k in th.index:
    v = th.loc[k]; ok = np.allclose([E[k][x] for x in ("S", "C", "r", "t", "pgr", "tl")], [v.diem_tb, v.chi_phi_tb_usd, v.ty_le_goi_manh, v.tiet_kiem_so_voi_B1, v.PGR, v.ty_le_diem_B1], rtol=1e-9) and abs(E[k]["b2"] - v.hon_B2_cung_chi_phi) < 1e-9
    rows.append(["3.5.2", f"{k}: S, C, tỷ lệ gọi, tiết kiệm, PGR, % S(B1), hơn B2 tính lại = Bảng 3.16", f"{v.diem_tb:.6f}; {v.tiet_kiem_so_voi_B1:.6f}", f"{E[k]['S']:.6f}; {E[k]['t']:.6f}", "tính lại từ dữ liệu gốc + quyết định", "khớp" if ok else "KHÔNG KHỚP"])
c("3.5.1", "Thời gian test (giây)", 26.6, J("tuan05_test")["thoi_gian_giay"], nguon="results/tuan05_test.json"); c("3.5.1", "Sanity", "9/9", J("tuan05_test")["sanity"], nguon="results/tuan05_test.json")
A = th.loc["M1-S@A"]; n6 = "tuan05_test_tong_hop.csv"
c("3.5.2", "Tiết kiệm CI dưới", 61.2, A.tiet_kiem_ci_lo * 100, nguon=n6); c("3.5.2", "CI trên", 63.3, A.tiet_kiem_ci_hi * 100, nguon=n6); c("3.5.2", "Giảm điểm", .035, E["B1"]["S"] - E["M1-S@A"]["S"]); c("3.5.2", "CI", .032, -A.lech_B1_ci_hi, nguon=n6); c("3.5.2", "CI", .039, -A.lech_B1_ci_lo, nguon=n6)
c("3.5.2", "Min % S(B1) ở điểm A", 95.0, min(E[k]["tl"] for k in E if k.endswith("@A")) * 100); rows.append(["3.5.2", "Chi phí điểm B ≤ 50% C(B1)", "đúng", f"{max(1 - E[k]['t'] for k in E if k.endswith('@B')):.4f}", "tính lại", "khớp" if max(1 - E[k]["t"] for k in E if k.endswith("@B")) <= .5 else "KHÔNG KHỚP"])
ap = T("tuan05_test_apgr").set_index("bien_the").APGR_chi_phi
for k, v in [("M1-S", .785), ("M2-C", .782), ("M2-CS", .788), ("M1-T", .766)]: c("3.5.2", "APGR chi phí test " + k, v, ap[k], 3, "tuan05_test_apgr.csv")
c("3.5.3", "M1-T@A đắt hơn M1-S@A, %", 7.5, (E["M1-T@A"]["C"] / E["M1-S@A"]["C"] - 1) * 100); c("3.5.3", "M1-T@A − M1-S@A", .0035, E["M1-T@A"]["S"] - E["M1-S@A"]["S"]); c("3.5.3", "Khoảng cách B0–B1", .24, E["B1"]["S"] - E["B0"]["S"])
g = T("tuan05_test_theo_nhom").set_index(["nhom", "chinh_sach"]); c("3.5.4", "MMLU tiết kiệm CI", 14.6, g.tiet_kiem_ci_lo["MMLU", "M1-S@A"] * 100); c("3.5.4", "MMLU CI trên", 17.7, g.tiet_kiem_ci_hi["MMLU", "M1-S@A"] * 100)
I = X.f == "GSM8K"; c("3.5.4", "GSM8K % truy vấn test", 21.4, I.mean() * 100); c("3.5.4", "GSM8K % chi phí B1 test", 56.4, X[I].cs.sum() / X.cs.sum() * 100); c("3.5.4", "Chênh điểm GSM8K", .137, X[I].s.mean() - X[I].w.mean())
mu = X.f == "MMLU"; S_ = lambda k, z: np.where(Q[k][z], X.s[z], X.w[z]).mean(); c("3.5.4", "MMLU: M1-S − M2-C", .011, S_("M1-S@A", mu) - S_("M2-C@A", mu))
# 3.6
k1 = Q["M1-S@A"].to_numpy(bool); eq = X.s == X.w
c("3.6.1", "Gọi thừa, cả hai điểm tối đa, %", 36.5, (k1 & eq & (X.s == 1)).mean() * 100); c("3.6.1", "Gọi thừa, cả hai 0 điểm, %", 9.5, (k1 & eq & (X.s == 0)).mean() * 100); c("3.6.1", "Gọi thừa, %", 46.0, (k1 & eq).mean() * 100)
gap = lambda k, z: ((np.maximum(X.s, X.w) - np.where(Q[k], X.s, X.w)) * z).sum() / len(X)
for f, v in [("GSM8K", .037), ("MMLU", .019), ("HellaSwag", .010), ("Winogrande", .004)]: c("3.6.1", "Kém Oracle do " + f, v, gap("M1-S@A", X.f == f), 3)
mt = lambda k: ((X.s - X.w).clip(lower=0) * ~Q[k].to_numpy(bool) * mu).sum() / len(X); c("3.6.1", "Gọi thiếu MMLU, M2-C", .011, mt("M2-C@A")); c("3.6.1", "Gọi thiếu MMLU, M1-S", .005, mt("M1-S@A"))
tv = T("tuan05_test_tac_vu_con"); c("3.6.1", "Ba chủ đề MMLU mất điểm nhiều nhất", "mmlu-high-school-us-history, mmlu-marketing, mmlu-security-studies", ", ".join(sorted(tv[tv.eval_name.str.startswith("mmlu")].nlargest(3, "mat_diem").eval_name)), nguon="tuan05_test_tac_vu_con.csv")
for sid, a_, b_ in [("grade-school-math.dev.2361", .5, .25), ("grade-school-math.dev.4780", .75, .5), ("arc-challenge.test.514", 1, 0), ("mmlu-professional-law.val.661", 1, 0), ("mbpp.dev.213", 1, 0), ("hellaswag.val.1238", 0, 1), ("arc-challenge.val.229", 0, 1), ("winogrande.dev.548", 0, 1), ("mtbench-math.dev.1", .1, 1)]:
    k = bool(Q["M2-C@A"][sid]); ok = X.s[sid] == a_ and X.w[sid] == b_ and k == (a_ < b_); rows.append(["Bảng 3.20", sid, f"{a_} / {b_}", f"{X.s[sid]} / {X.w[sid]}; M2-C@A gọi GPT-4: {k}", "tính lại từ dữ liệu gốc", "khớp" if ok else "KHÔNG KHỚP"])
ml = open(DATA + "/processed/tuan05_mau_loi.txt", encoding="utf-8").read(); c("3.6.2", "Số mẫu lỗi", 28, ml.count("#####"), nguon="data/processed/tuan05_mau_loi.txt")
gd = D[D.f == "GSM8K"]; c("3.6.3", "GPT-4 đạt điểm 1 trên GSM8K dev, %", .06, (gd.s == 1).mean() * 100)
lg = L("tuan05_gsm8k_log.txt"); gh = [tuple(map(int, x)) for x in re.findall(r"GSM8K: (\d+) \| ghép được đáp số chuẩn: (\d+)", lg)]; c("3.6.3", "Ghép được", "7444/7450", f"{sum(b for a, b in gh)}/{sum(a for a, b in gh)}", nguon="results/tuan05_gsm8k_log.txt")
gm = T("tuan05_gsm8k_muc_diem"); tt = gm[(gm.phan_vung == "test") & gm.diem_RouterBench.isna()].set_index("mo_hinh")
for a_, v in [("dap_so_o_cau_cuoi", .334), ("dung_dap_so_cuoi", .295), ("co_dap_so_trong_cau_tra_loi", .266)]: c("3.6.3", "Chênh đúng/sai: " + a_, v, tt[a_]["GPT-4"] - tt[a_]["Mixtral"], 3, "tuan05_gsm8k_muc_diem.csv")
ch = T("tuan05_gsm8k_cheo_test").set_index("row_0").loc["điểm GPT-4 cao hơn"]; n = ch.sum(); c("3.6.3", "GPT-4 điểm cao hơn", 976, n, nguon="tuan05_gsm8k_cheo_test.csv"); c("3.6.3", "cả hai đúng", 256, ch["GPT-4 đúng, Mixtral đúng"]); c("3.6.3", "%", 26.2, ch["GPT-4 đúng, Mixtral đúng"] / n * 100); c("3.6.3", "GPT-4 đúng, Mixtral sai", 713, ch["GPT-4 đúng, Mixtral sai"]); c("3.6.3", "%", 73.1, ch["GPT-4 đúng, Mixtral sai"] / n * 100)
gsr = raw[raw.eval_name == "grade-school-math"]; c("3.6.3", "Có câu trả lời chứa “407 papers in 11 hours”", "True", str(any("407 papers in 11 hours" in str(t) for m in (G, M) for t in gsr[m + "|model_response"])))
# 3.7
nI = ~I.to_numpy(); sv = (X.cs - np.where(k1, X.cs, X.cw)); ls = X.s - np.where(k1, X.s, X.w); w = ev(X[nI], k1[nI])
c("3.7.1", "Chi phí giảm (lần)", 2.6, 1 / (1 - E["M1-S@A"]["t"])); c("3.7.1", "Giảm số lời gọi, %", 27.5, (1 - k1.mean()) * 100); c("3.7.1", "Hơn B2, chấm đúng/sai", .107, T("tuan05_gsm8k_do_nhay").query("chinh_sach=='M1-S@A' and cach_cham=='câu cuối'").hon_B2.iloc[0], nguon="tuan05_gsm8k_do_nhay.csv")
c("3.7.3", "GSM8K, % tổng tiết kiệm", 87.9, sv[I].sum() / sv.sum() * 100); c("3.7.3", "GSM8K, % tổng giảm điểm", 83.7, ls[I].sum() / ls.sum() * 100); c("3.7.3", "Bỏ GSM8K: tiết kiệm, %", 17.3, w["t"] * 100); c("3.7.3", "Bỏ GSM8K: % S(B1)", 99.1, w["tl"] * 100); c("3.7.3", "Bỏ GSM8K: hơn B2", .042, w["b2"], 3); c("3.7.3", "Kém Oracle", .074, E["Oracle"]["S"] - E["M1-S@A"]["S"])
with open(OUT, "w", newline="", encoding="utf-8-sig") as f: q = csv.writer(f); q.writerow(["muc", "noi_dung", "so_trong_bao_cao", "gia_tri_tinh_lai", "nguon", "ket_qua"]); q.writerows(rows)
z = pd.DataFrame(rows); print("Tổng", len(z), "| khớp", (z[5] == "khớp").sum()); print(z[z[5] != "khớp"].to_string())
