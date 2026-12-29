# Dữ liệu

Dữ liệu không được đưa lên git. Thư mục này chỉ mô tả nguồn và cách tải.

- `raw/`: dữ liệu gốc tải về (RouterBench từ Hugging Face).
- `processed/`: dữ liệu đã lọc, chia development/test theo prompt gốc.

- Nguồn: https://huggingface.co/datasets/withmartian/routerbench, revision `784021482c3f`, tệp `routerbench_0shot.pkl` (99.567.659 byte, SHA-256 bắt đầu bằng `ba4f77f19517`). `scripts/khao_sat_routerbench.py` tự tải tệp này.
- Giấy phép: thẻ dữ liệu không ghi giấy phép; mã nguồn đi kèm theo giấy phép MIT. Vì vậy repo không phân phối lại dữ liệu.
- Data dictionary: `results/tables/tuan02_data_dictionary.csv` và Phụ lục C của báo cáo.
- Bước hậu kiểm GSM8K cần `gsm8k_train.jsonl` và `gsm8k_test.jsonl` trong `raw/` (lệnh tải ở README gốc).
