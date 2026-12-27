"""Đối chiếu từng con số trong các bảng kết quả của báo cáo (Bảng 3.1–3.23) với tệp kết quả thực nghiệm.
Dùng: python doi_chieu_so_lieu.py <báo cáo .docx> <thư mục repository> <tệp csv đầu ra>
Mỗi ô số được so với đúng dòng, đúng cột của tệp nguồn, sai số cho phép = nửa đơn vị ở chữ số cuối."""
import re, sys, csv
import pandas as pd, docx
DOC, REPO, OUT = sys.argv[1:4]
T = REPO + "/results/tables/"
R = lambda f: pd.read_csv(T + f + ".csv")
rows = []
def nums(s):
    s = s.replace("−", "-").replace("–", " ")
    s = re.sub(r"(?<=\d)\.(?=\d{3}(\D|$))", "", s)
    return re.findall(r"[-+]?\d+(?:,\d+)?", s)
def so(bang, dong, cot, txt, refs, nguon):
    """refs: danh sách (giá trị nguồn) đã nhân hệ số, theo thứ tự số xuất hiện trong ô"""
    ns = nums(txt)
    if len(ns) != len(refs):
        if txt.strip() in "–-" and all(pd.isna(r) or r == 0 for r in refs): return
        rows.append([bang, dong, cot, txt, refs, nguon, "KHÔNG KHỚP (số lượng số)"]); return
    for n, r in zip(ns, refs):
        d = len(n.split(",")[1]) if "," in n else 0
        v = float(n.replace(",", "."))
        ok = abs(v - r) <= 0.5 * 10 ** -d + 1e-9
        rows.append([bang, dong, cot, n, f"{r:.10g}", nguon, "khớp" if ok else "KHÔNG KHỚP"])
D = docx.Document(DOC)
BY = {}
from docx.table import Table
from docx.text.paragraph import Paragraph
cap = None
for e in D.element.body.iterchildren():
    if e.tag.endswith("}p"):
        t = Paragraph(e, D).text.strip()
        m = re.match(r"(Bảng (?:\d|[A-Z])\.\d+)\. ", t)
        if m: cap = m[1]
    elif e.tag.endswith("}tbl") and cap:
        BY.setdefault(cap, [[c.text.replace("\n", " ").strip() for c in r.cells] for r in Table(e, D).rows]); cap = None
def bang(ten, f, khoa, cot, tim=None, nguon=None):
    """cot: {chỉ số cột báo cáo: [(cột nguồn, hệ số), ...]}"""
    df = f if isinstance(f, pd.DataFrame) else R(f); ng = nguon or (f + ".csv")
    head = BY[ten][0]
    for r in BY[ten][1:]:
        k = khoa(r)
        if k is None: continue
        q = df[tim(df, k)] if tim else df[df.iloc[:, 0].astype(str) == str(k)]
        if len(q) != 1: rows.append([ten, r[0], "", k, "", ng, f"KHÔNG KHỚP (tìm thấy {len(q)} dòng)"]); continue
        q = q.iloc[0]
        for c, spec in cot.items():
            spec = spec(r) if callable(spec) else spec
            if spec: so(ten, " / ".join(r[:2])[:60], head[c], r[c], [q[a] * h for a, h in spec], ng + ": " + ", ".join(a for a, _ in spec))
P = 100; K = 1e3
# ---- Tuần 2
MH = {"Mistral-7B": "mistralai/mistral-7b-chat", "WizardLM": "WizardLM/WizardLM-13B-V1.2", "Mixtral": "mistralai/mixtral-8x7b-chat", "Code Llama": "meta/code-llama-instruct-34b-chat",
      "Yi-34B": "zero-one-ai/Yi-34B-Chat", "Llama-2": "meta/llama-2-70b-chat", "Claude Instant": "claude-instant-v1", "GPT-3.5": "gpt-3.5-turbo-1106", "Claude v1": "claude-v1", "Claude v2": "claude-v2", "GPT-4": "gpt-4-1106-preview"}
mh = lambda r: next(v for k, v in MH.items() if r[0].startswith(k))
bang("Bảng 3.1", "tuan02_do_phu_mo_hinh", mh, {1: [("ty_le_phu", P)], 2: [("diem_tb", 1)], 3: [("chi_phi_tb_usd", K)], 4: [("tong_chi_phi_usd", 1)]})
nt = R("tuan02_nhom_tac_vu"); core = nt[~nt.family.str.startswith("Khác")]
s = core.sum(numeric_only=True); s["family"] = "Cộng 7 bộ"; nt = pd.concat([nt, s.to_frame().T]); nt.loc[nt.family.str.startswith("Khác"), "family"] = "Khác (không dùng)"
bang("Bảng 3.2", nt, lambda r: r[0], {1: [("so_prompt", 1)], 2: [("so_tac_vu", 1)], 3: [("dev", 1)], 4: [("test", 1)]}, nguon="tuan02_nhom_tac_vu.csv")
cm = R("tuan02_cap_mo_hinh_dev"); print(cm.family.tolist())
cong = lambda r: r[0]
bang("Bảng 3.3", cm, lambda r: r[0], {1: [("n", 1)], 2: [("diem_manh", 1)], 3: [("diem_yeu", 1)], 4: [("ty_le_cp", 1)], 5: [("yeu_khong_kem", P)], 6: [("oracle_diem", 1)]},
     lambda d, k: d.family.str.startswith(k.split(" 7")[0]) | (k.startswith("Cộng") & d.family.str.contains("Cộng|7 bộ|Tổng|core", regex=True)), "tuan02_cap_mo_hinh_dev.csv")
# ---- Tuần 3
bang("Bảng 3.4", "tuan03_kiem_tra_chi_phi", mh, {1: [("token_vao_tb", 1), ("token_ra_tb", 1)], 2: [("don_gia_vao_ngam_dinh", 1), ("don_gia_ra_ngam_dinh", 1)], 4: [("R2", 1)], 5: [("ty_le_tong_cp_benchmark_tren_uoc_tinh", 1)]})
bd = R("tuan03_baseline_dev")
CI = lambda a: [(a, 1), (a + "_ci_lo", 1), (a + "_ci_hi", 1)]
bang("Bảng 3.5", bd, lambda r: r[0][:2] if r[0][0] == "B" else "Oracle", {1: [("diem_tb", 1), ("diem_ci_lo", 1), ("diem_ci_hi", 1)], 2: [("chi_phi_tb_usd", K)], 3: [("ty_le_goi_manh", P)], 4: [("tiet_kiem_so_voi_B1", P)], 5: [("PGR", 1)]},
     lambda d, k: d.chinh_sach.str.startswith(k), "tuan03_baseline_dev.csv")
bang("Bảng 3.6", "tuan03_b2_quet_p", lambda r: float(r[0].replace(",", ".")), {1: [("ty_le_goi_manh_tb", P)], 2: [("diem_tb", 1), ("diem_sd", 1)], 3: [("diem_ly_thuyet", 1)], 4: lambda r: [("lech_diem_chuan_hoa", 1)] if r[4] != "–" else None, 5: [("cp_tb_usd", K)], 6: [("tiet_kiem_tb", P)]})
t7 = R("tuan03_baseline_theo_nhom"); b0, b1 = bd.iloc[0], bd.iloc[1]
if not t7.nhom.str.startswith("Cộng").any(): t7.loc[len(t7)] = ["Cộng 7 bộ", int(b0.n), b0.diem_tb, b1.diem_tb, b1.diem_tb - b0.diem_tb, b0.chi_phi_tb_usd, b1.chi_phi_tb_usd, b1.chi_phi_tb_usd / b0.chi_phi_tb_usd, t7.ty_trong_chi_phi_B1.sum()]
bang("Bảng 3.7", t7, lambda r: r[0][:4], {1: [("n", 1)], 2: [("diem_B0", 1)], 3: [("diem_B1", 1)], 4: [("chenh_diem", 1)], 5: [("cp_B1_usd", K)], 6: [("ty_le_cp", 1)], 7: [("ty_trong_chi_phi_B1", P)]}, lambda d, k: d.nhom.str.startswith(k), "tuan03_baseline_theo_nhom.csv, tuan03_baseline_dev.csv")
# ---- Tuần 4
bang("Bảng 3.9", "tuan04_m1_tong_hop", lambda r: r[0] if r[0].startswith("M1") else None, {2: [("so_o", 1)], 3: [("APGR_OOF", 1)], 4: [("APGR_trong_mau", 1)]})
def m1(r, v):
    p = r[1] + "_"; return [(p + a, h) for a, h in v] if r[0].startswith("M1") else None
bang("Bảng 3.10", "tuan04_m1_tong_hop", lambda r: r[0] if r[0].startswith("M1") else None, {2: lambda r: m1(r, [("lam", 1)]), 3: lambda r: m1(r, [("ty_le_goi_manh", P)]), 4: lambda r: m1(r, [("diem", 1), ("diem_ci_lo", 1), ("diem_ci_hi", 1)]),
     5: lambda r: m1(r, [("chi_phi_tb_usd", K)]), 6: lambda r: m1(r, [("tiet_kiem_so_voi_B1", P)]), 7: lambda r: m1(r, [("PGR", 1)]), 8: lambda r: m1(r, [("hon_B2_cung_chi_phi", 1)])})
bang("Bảng 3.10", bd, lambda r: None if r[0].startswith("M1") else r[0][:2] if r[0][0] == "B" else "Oracle", {3: [("ty_le_goi_manh", P)], 4: [("diem_tb", 1), ("diem_ci_lo", 1), ("diem_ci_hi", 1)], 5: [("chi_phi_tb_usd", K)], 6: [("tiet_kiem_so_voi_B1", P)], 7: [("PGR", 1)]}, lambda d, k: d.chinh_sach.str.startswith(k), "tuan03_baseline_dev.csv")
t11 = R("tuan04_m1_theo_nhom"); q = R("tuan04_m1_tong_hop").set_index("bien_the").loc["M1-S"]
t11.loc[len(t11)] = ["Cộng 7 bộ", int(b0.n), b0.diem_tb, b1.diem_tb, q.A_ty_le_goi_manh, q.A_diem, q.A_chi_phi_tb_usd, q.B_ty_le_goi_manh, q.B_diem, q.B_chi_phi_tb_usd, bd[bd.chinh_sach.str.startswith("Oracle")].ty_le_goi_manh.iloc[0]]
bang("Bảng 3.11", t11, lambda r: r[0], {1: [("n", 1)], 2: [("diem_B0", 1)], 3: [("diem_B1", 1)], 4: [("A_ty_le_goi_manh", P)], 5: [("A_diem", 1)], 6: [("B_ty_le_goi_manh", P)], 7: [("B_diem", 1)], 8: [("ty_le_oracle_goi_manh", P)]}, nguon="tuan04_m1_theo_nhom.csv, tuan04_m1_tong_hop.csv")
bang("Bảng 3.12", "tuan04_m1_theo_do_dai", lambda r: r[0], {1: [("len_min", 1), ("len_max", 1)], 2: [("n", 1)], 3: [("diem_B0", 1)], 4: [("diem_B1", 1)], 5: [("delta_s", 1)], 6: [("delta_c", K)], 7: [("ty_so", 1)]})
for ten, f in (("Bảng 3.8", "tuan03_sanity_check"), ("Bảng 3.13", "tuan04_sanity_check")):
    ch = lambda x: re.sub(r"\s|10⁻³", "", str(x).replace(".", ",").replace("USD", ""))
    for r, (_, q) in zip(BY[ten][1:], R(f).iterrows()):
        ok = r[4] == "Đạt" and bool(q.dat); a_, b_ = ch(r[2]), ch(q.gia_tri)
        rows.append([ten, r[1], "Giá trị, kết quả", f"{r[2]}; {r[4]}", f"{q.gia_tri}; {q.dat}", f + ".csv", "khớp" if ok and a_ == b_ else "khớp (khác cách viết)" if ok else "KHÔNG KHỚP"])
# ---- Tuần 5
bang("Bảng 3.14", "tuan05_m2_dev_tong_hop", lambda r: r[0] if r[0][0] == "M" else None, {2: [("APGR_OOF", 1)], 3: [("APGR_chi_phi_OOF", 1)], 4: [("A_diem", 1)], 5: [("A_tiet_kiem", P)], 6: [("B_diem", 1)], 7: [("B_tiet_kiem", P)]})
pd_, pt = R("tuan05_m2_dev_phan_biet"), R("tuan05_test_phan_biet")
j = pd.DataFrame({"dev0": pd_.set_index("mo_hinh").iloc[0], "dev1": pd_.set_index("mo_hinh").iloc[1], "dev2": pd_.set_index("mo_hinh").iloc[2], "t1": pt.set_index("mo_hinh").iloc[0], "t2": pt.set_index("mo_hinh").iloc[1]}).reset_index()
bang("Bảng 3.15", j, lambda r: "AUC" if r[0].startswith("Tổng") else "AUC_" + r[0], {1: [("dev0", 1)], 2: [("dev1", 1)], 3: [("dev2", 1)], 4: [("t1", 1)], 5: [("t2", 1)]}, nguon="tuan05_m2_dev_phan_biet.csv / tuan05_test_phan_biet.csv")
def cs(r):
    t = r[0]
    if t[0] == "B": return t[:2]
    if t.startswith("Oracle"): return "Oracle"
    return t.split(",")[0] + "@" + re.search(r"điểm (\w)", t)[1]
th = R("tuan05_test_tong_hop"); fs = lambda d, k: d.chinh_sach.str.startswith(k)
h = lambda r: None if r[7] == "–" else [("hon_B2_cung_chi_phi", 1), ("hon_B2_ci_lo", 1), ("hon_B2_ci_hi", 1)]
bang("Bảng 3.16", th, cs, {1: [("diem_tb", 1), ("diem_ci_lo", 1), ("diem_ci_hi", 1)], 2: [("ty_le_diem_B1", P)], 3: [("ty_le_goi_manh", P)], 4: [("chi_phi_tb_usd", K)], 5: [("tiet_kiem_so_voi_B1", P)], 6: [("PGR", 1)], 7: h}, fs, "tuan05_test_tong_hop.csv")
sc = R("tuan05_test_so_sanh_cap"); C = th.set_index("chinh_sach").chi_phi_tb_usd
sc["td"] = [C[a] / C[b] - 1 for a, b in sc.so_sanh.str.split(" − ")]
bang("Bảng 3.17", sc, lambda r: f"{r[0].split(' so với ')[0]}@{r[1]} − {r[0].split(' so với ')[1]}@{r[1]}", {2: [("chenh_diem", 1), ("diem_lo", 1), ("diem_hi", 1)], 3: [("chenh_chi_phi_usd", K), ("cp_lo", K), ("cp_hi", K)], 4: [("td", P)]}, nguon="tuan05_test_so_sanh_cap.csv, tuan05_test_tong_hop.csv")
g = R("tuan05_test_theo_nhom"); W = g.pivot(index="nhom", columns="chinh_sach")
w = pd.DataFrame({"n": W["n"]["B0"], "b0": W["diem_tb"]["B0"], "b1": W["diem_tb"]["B1"], "cb1": W["tong_chi_phi_usd"]["B1"], "orc": W["ty_le_goi_manh"]["Oracle"],
     **{f"{a}_{b}": W[c][f"{a}@A"] for a in ("M1-S", "M2-C") for b, c in (("g", "ty_le_goi_manh"), ("d", "diem_tb"), ("t", "tiet_kiem_so_voi_B1"), ("c", "tong_chi_phi_usd"))}}).reset_index()
bang("Bảng 3.18", w, lambda r: r[0].split(" 7")[0], {1: [("n", 1)], 2: [("b0", 1)], 3: [("b1", 1)], 4: [("M1-S_g", P)], 5: [("M1-S_d", 1)], 6: [("M1-S_t", P)], 7: [("M2-C_g", P)], 8: [("M2-C_d", 1)], 9: [("M2-C_t", P)], 10: [("orc", P)]}, nguon="tuan05_test_theo_nhom.csv")
lo = R("tuan05_test_loi"); lo = lo[lo.nhom == "Cộng"].drop(columns="nhom")
bang("Bảng 3.19", lo, cs, {1: [("dung", P)], 2: [("thieu", P)], 3: [("thua", P)], 4: [("hai", P)], 5: [("mat_diem_thieu", 1)], 6: [("mat_diem_hai", 1)], 7: [("kem_oracle", 1)], 8: [("lang_phi_usd", K)]}, nguon="tuan05_test_loi.csv")
gm = R("tuan05_gsm8k_muc_diem"); gm = gm[gm.phan_vung == "test"]; gm["diem_RouterBench"] = gm.diem_RouterBench.fillna(-1)
a, b = [gm[gm.mo_hinh == x].set_index("diem_RouterBench").add_prefix(x[0] + "_") for x in ("GPT-4", "Mixtral")]
q = a.join(b).reset_index(); cc = ["n", "dung_dap_so_cuoi", "dap_so_o_cau_cuoi", "co_dap_so_trong_cau_tra_loi"]
bang("Bảng 3.21", q, lambda r: -1.0 if r[0] == "Tất cả" else float(r[0].replace(",", ".")), {1 + i: [(("G_" if i < 4 else "M_") + cc[i % 4], 1 if i % 4 == 0 else P)] for i in range(8)}, nguon="tuan05_gsm8k_muc_diem.csv")
dn = R("tuan05_gsm8k_do_nhay"); z = dn.pivot(index="chinh_sach", columns="cach_cham"); oo = pd.DataFrame({f"{c}|{k}": z[c][k] for c in ("diem", "ty_le_diem_B1", "hon_B2") for k in dn.cach_cham.unique()})
tc = ["số cuối", "câu cuối", "có đáp số"]; oo["lo"] = oo[[f"ty_le_diem_B1|{k}" for k in tc]].min(axis=1); oo["hi"] = oo[[f"ty_le_diem_B1|{k}" for k in tc]].max(axis=1)
nz = lambda i, s: (lambda r: None if r[i] == "–" else s)
bang("Bảng 3.22", oo.reset_index(), cs, {1: [("diem|điểm gốc", 1)], 2: [("diem|câu cuối", 1)], 3: [("ty_le_diem_B1|điểm gốc", P)], 4: [("ty_le_diem_B1|câu cuối", P)], 5: nz(5, [("lo", P), ("hi", P)]), 6: nz(6, [("hon_B2|điểm gốc", 1)]), 7: nz(7, [("hon_B2|câu cuối", 1)])}, nguon="tuan05_gsm8k_do_nhay.csv")
tot = w[w.nhom == "Cộng"].iloc[0]
w["tn"], w["tc"], w["pt"], w["dg"] = w.n / tot.n, w.cb1 / tot.cb1, (w.cb1 - w["M1-S_c"]) / (tot.cb1 - tot["M1-S_c"]), (w.b1 - w["M1-S_d"]) * w.n / tot.n
bang("Bảng 3.23", w, lambda r: r[0].split(" 7")[0], {1: [("tn", P)], 2: [("tc", P)], 3: [("M1-S_t", P)], 4: [("pt", P)], 5: [("dg", 1)]}, nguon="tính từ tuan05_test_theo_nhom.csv")
with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    c = csv.writer(f); c.writerow(["bang", "dong", "cot", "so_trong_bao_cao", "gia_tri_nguon", "nguon", "ket_qua"]); c.writerows(rows)
df = pd.DataFrame(rows, columns=list("BDCVRNK")); print(df.groupby("B", sort=False).K.agg(["size", lambda x: (x.str.startswith("khớp")).sum()]).to_string())
print("TỔNG", len(df), "khớp", df.K.str.startswith("khớp").sum()); print(df[df.K.str.contains("KHÔNG|viết")].to_string())
