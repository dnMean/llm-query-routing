"""Tuần 5 – Vẽ Hình 3.4–3.6 chỉ từ các bảng kết quả test đã lưu (không cần dữ liệu gốc).

Chạy (từ thư mục gốc repo):  python scripts/tuan05_ve_hinh.py
"""
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "results/tables", ROOT / "results/figures"
COL = {"M1-S": "#6a4ce2", "M1-T": "#f47230", "M2-C": "#257de0", "M2-CS": "#00b894", "M2-P": "#c2498b"}
MOTA = {"M1-S": "M1-S (tác vụ con)", "M1-T": "M1-T (nhóm)", "M2-C": "M2-C (văn bản, xét chi phí)",
        "M2-CS": "M2-CS (văn bản + nhãn)", "M2-P": "M2-P (văn bản, chỉ xác suất)"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
tong = pd.read_csv(TAB / "tuan05_test_tong_hop.csv").set_index("chinh_sach")
cur = pd.read_csv(TAB / "tuan05_test_duong_cong.csv")
fam = pd.read_csv(TAB / "tuan05_test_theo_nhom.csv")
loi = pd.read_csv(TAB / "tuan05_test_loi.csv")
n = int(tong.n.iloc[0]); nn = f"{n:,}".replace(",", ".")

# Hình 3.4 – mặt phẳng chi phí – chất lượng
fig, ax = plt.subplots(figsize=(6.6, 4.5), dpi=200)
ax.plot(tong.chi_phi_tb_usd[["B0", "B1"]] * 1e3, tong.diem_tb[["B0", "B1"]], "--", color="#9c9c9c", lw=1.2, label="B2 ngẫu nhiên (nội suy B0–B1)")
for t in ["M1-T", "M2-P", "M2-CS", "M1-S", "M2-C"]:
    c = cur[cur.bien_the == t].sort_values("chi_phi_tb_usd")
    ax.plot(c.chi_phi_tb_usd * 1e3, c.diem_tb, lw=2 if t in ("M1-S", "M2-C") else 1.2, color=COL[t], label=MOTA[t])
for t, mk, off in [("B0", "s", (7, -4)), ("B1", "D", (-4, -13)), ("Oracle", "*", (8, -3))]:
    x, y = tong.chi_phi_tb_usd[t] * 1e3, tong.diem_tb[t]
    ax.plot(x, y, mk, ms=10 if mk == "*" else 7, color="#191919", mec="white", mew=1.2, zorder=5)
    ax.annotate(t, (x, y), xytext=off, textcoords="offset points", color="#191919")
for t in ["M1-S", "M2-C"]:
    for k, mk in [("A", "o"), ("B", "^")]:
        ax.plot(tong.chi_phi_tb_usd[f"{t}@{k}"] * 1e3, tong.diem_tb[f"{t}@{k}"], mk, ms=8, mfc="white", mec=COL[t], mew=1.8, zorder=6)
ax.plot([], [], "o", mfc="white", mec="#191919", label="Điểm A đóng băng"); ax.plot([], [], "^", mfc="white", mec="#191919", label="Điểm B đóng băng")
ax.set_xlabel("Chi phí trung bình (10⁻³ USD / truy vấn)"); ax.set_ylabel("Điểm chất lượng trung bình")
ax.set_title(f"M1 và M2 trên tập test đóng băng (n = {nn})", fontsize=9)
ax.grid(alpha=.25); ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=7, loc="lower right", frameon=False)
fig.tight_layout(); fig.savefig(FIG / "tuan05_test_duong_cong.png"); plt.close(fig)

# Hình 3.5 – tiết kiệm và lệch điểm so với B1 theo nhóm (điểm A)
ord_ = fam[(fam.chinh_sach == "B1") & (fam.nhom != "Cộng")].sort_values("n")
fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.6), dpi=200, sharey=True)
y = np.arange(len(ord_))
for d, t in [(.17, "M1-S"), (-.17, "M2-C")]:
    g = fam[fam.chinh_sach == f"{t}@A"].set_index("nhom").loc[ord_.nhom]
    for ax, v in [(axs[0], "tiet_kiem"), (axs[1], "lech_B1")]:
        gt = g["tiet_kiem_so_voi_B1"] if v == "tiet_kiem" else g["lech_B1"]
        ax.errorbar(gt, y + d, xerr=[np.clip(gt - g[f"{v}_ci_lo"], 0, None), np.clip(g[f"{v}_ci_hi"] - gt, 0, None)], fmt="o", ms=5, color=COL[t], lw=1.4, label=f"{t}, điểm A")
axs[0].set_yticks(y, [f"{a} (n={b})" for a, b in zip(ord_.nhom, ord_.n)])
axs[0].set_xlabel("Tiết kiệm chi phí so với B1"); axs[1].set_xlabel("Chênh lệch điểm so với B1")
axs[1].axvline(0, color="#9c9c9c", lw=1)
for ax in axs: ax.grid(axis="x", alpha=.25); ax.spines[["top", "right"]].set_visible(False)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(FIG / "tuan05_test_theo_nhom.png"); plt.close(fig)

# Hình 3.6 – phân rã khoảng cách tới Oracle theo nhóm và loại lỗi
fig, ax = plt.subplots(figsize=(6.6, 3.6), dpi=200)
for d, t in [(.19, "M1-S"), (-.19, "M2-C")]:
    g = loi[loi.chinh_sach == f"{t}@A"].set_index("nhom").loc[ord_.nhom]
    a = 1 if t == "M1-S" else .55
    ax.barh(y + d, g.mat_diem_thieu, .34, color="#257de0", alpha=a, label=f"{t}: gọi thiếu")
    ax.barh(y + d, g.mat_diem_hai, .34, left=g.mat_diem_thieu, color="#f47230", alpha=a, label=f"{t}: gọi có hại")
ax.set_yticks(y, ord_.nhom); ax.set_xlabel("Đóng góp vào khoảng cách điểm tới Oracle (trên toàn tập test)")
ax.grid(axis="x", alpha=.25); ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "tuan05_test_loi.png"); plt.close(fig)
print("Đã vẽ 3 hình Tuần 5.")
