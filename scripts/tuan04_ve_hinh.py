"""Tuần 4 – Vẽ Hình 3.2, 3.3 chỉ từ các bảng kết quả đã lưu (không cần dữ liệu gốc).

Chạy (từ thư mục gốc repo):  python scripts/tuan04_ve_hinh.py
Đọc:  results/tables/tuan04_m1_duong_cong.csv, tuan04_m1_tong_hop.csv, tuan04_m1_theo_nhom.csv
Ghi:  results/figures/tuan04_m1_duong_cong.png, results/figures/tuan04_m1_theo_nhom.png
scripts/tuan04_m1.py gọi hàm ve() này ở cuối, nên hình luôn khớp với bảng.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "results/tables", ROOT / "results/figures"
COL = {"M1-L": "#257de0", "M1-T": "#f47230", "M1-TL": "#00b894", "M1-S": "#6a4ce2"}


def ve():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    cur = pd.read_csv(TAB / "tuan04_m1_duong_cong.csv")
    tong = pd.read_csv(TAB / "tuan04_m1_tong_hop.csv")
    fam = pd.read_csv(TAB / "tuan04_m1_theo_nhom.csv")
    m1 = tong[tong.bien_the.str.startswith("M1")]
    ref = tong.set_index("bien_the")
    best = m1.sort_values("APGR_OOF", ascending=False).iloc[0]
    BT = best.bien_the
    S0, C0 = ref.loc["B0 (luôn Mixtral)", ["B_diem", "B_chi_phi_tb_usd"]]
    S1, C1 = ref.loc["B1 (luôn GPT-4)", ["B_diem", "B_chi_phi_tb_usd"]]
    So, Co = ref.loc["Oracle (tham chiếu)", ["B_diem", "B_chi_phi_tb_usd"]]
    n = int(cur.n.iloc[0])

    fig, ax = plt.subplots(figsize=(6.6, 4.5), dpi=200)
    ax.plot([C0 * 1e3, C1 * 1e3], [S0, S1], "--", color="#9c9c9c", lw=1.2, label="B2 ngẫu nhiên (nội suy B0–B1)")
    for _, r in m1.iterrows():
        t = r.bien_the
        c = cur[(cur.bien_the == t) & (cur.che_do == "OOF")].sort_values("chi_phi_tb_usd")
        ax.plot(c.chi_phi_tb_usd * 1e3, c.diem_tb, "-", lw=2 if t == BT else 1.4, color=COL.get(t, "#666666"),
                label=f"{t} (APGR = {r.APGR_OOF:.3f})".replace(".", ","))
    for name, x, y, mk in [("B0", C0, S0, "s"), ("B1", C1, S1, "D"), ("Oracle", Co, So, "*")]:
        ax.plot(x * 1e3, y, mk, ms=10 if mk == "*" else 7, color="#191919", mec="white", mew=1.5, zorder=5)
        ax.annotate(name, (x * 1e3, y), xytext=(6, -10 if name == "B1" else 4), textcoords="offset points", color="#191919")
    for key, off, ha in [("A", (-8, 8), "right"), ("B", (8, -16), "left")]:
        if np.isfinite(best.get(f"{key}_lam", np.nan)):
            x, y = best[f"{key}_chi_phi_tb_usd"] * 1e3, best[f"{key}_diem"]
            ax.plot(x, y, "o", ms=9, mfc="none", mec="#191919", mew=1.5, zorder=6)
            ax.annotate(f"Điểm {key}", (x, y), xytext=off, textcoords="offset points", color="#191919", ha=ha)
    ax.set_xlabel("Chi phí trung bình (10⁻³ USD / truy vấn)")
    ax.set_ylabel("Điểm chất lượng trung bình")
    ax.set_title("M1 rule-based trên development, đánh giá ngoài fold (n = " + f"{n:,}".replace(",", ".") + ")", fontsize=9)
    ax.grid(alpha=.25); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "tuan04_m1_duong_cong.png"); plt.close(fig)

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
    fig.tight_layout(); fig.savefig(FIG / "tuan04_m1_theo_nhom.png"); plt.close(fig)


if __name__ == "__main__":
    ve()
    print("Đã vẽ lại 2 hình Tuần 4 từ bảng kết quả.")
