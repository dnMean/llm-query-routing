# Bằng chứng chạy lại và đối chiếu số liệu (27/12/2026)

- `doi_chieu_bang.csv`: từng số trong Bảng 3.1–3.23 của báo cáo, giá trị nguồn, tệp và cột nguồn (1.101 mục, khớp hết).
- `doi_chieu_loi_van.csv`: các số kết quả trong lời văn, tính lại từ dữ liệu gốc hoặc lấy từ log (194 mục, khớp hết).
- `doi_chieu_so_lieu.py`, `kiem_tra_so_lieu_trong_loi_van.py`: hai script tạo ra hai tệp trên.
- `ket-qua-chay-lai/`: log và bảng của lần chạy lại toàn bộ từ dữ liệu gốc.
- `so_sanh_ket_qua.txt`: so từng bảng giữa lần chạy chính thức và lần chạy lại.

Số liệu trong báo cáo là của lần chạy chính thức trên máy Mac (repository, commit 081e368). Lần chạy lại dùng Linux,
Python 3.12.3, pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.9.1, tiktoken 0.14.0. Bộ từ vựng cl100k_base của tiktoken
lấy từ gói litellm (cùng nội dung) vì môi trường này không tải được từ máy chủ của OpenAI.
Baseline và M1 trùng khớp; M2 lệch nhỏ (Bảng D.2 của báo cáo).

Điểm và chi phí của từng mô hình là dữ liệu của RouterBench, không phải do đề tài đo.

## Chạy lại từ đầu
Đặt `routerbench_0shot.pkl`, `gsm8k_train.jsonl`, `gsm8k_test.jsonl` vào `data/raw/`; xóa `results/tuan05_test.json`; rồi chạy lần lượt trong thư mục repository:
khao_sat_routerbench.py, tuan02_bosung.py, tuan03_baseline.py, tuan04_m1.py, tuan05_m2_dev.py, tuan05_test.py, tuan05_gsm8k_kiem_tra.py, tuan05_ve_hinh.py (đều trong `scripts/`).
