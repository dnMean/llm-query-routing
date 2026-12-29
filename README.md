# Định tuyến truy vấn giữa các LLM theo chất lượng và chi phí

**A Comparative Study of Quality- and Cost-Aware Query Routing Methods for Large Language Models**

Repo thực tập tốt nghiệp Thạc sĩ Kỹ thuật (định hướng nghiên cứu ứng dụng), Học viện Công nghệ Bưu chính Viễn thông.

| | |
|---|---|
| Học viên | Đỗ Nhật Minh (B25CHKH075) |
| Chuyên ngành | Khoa học máy tính |
| Giảng viên hướng dẫn | TS. Nguyễn Tất Thắng |
| Thời gian | 22/11/2026 – 03/01/2027 (6 tuần), có thể gia hạn đến 17/01/2027 |

## Mục tiêu

Đánh giá thực nghiệm (offline) một số chiến lược định tuyến giữa hai LLM trên benchmark công khai (RouterBench hoặc nguồn tương đương), làm rõ đánh đổi giữa chất lượng trả lời và chi phí ước tính theo từng nhóm truy vấn.

**Câu hỏi nghiên cứu**

- **RQ1.** Các chính sách chọn mô hình cố định và định tuyến theo quy tắc khác nhau thế nào về chất lượng và chi phí ước tính?
- **RQ2.** Đặc trưng truy vấn cơ bản (độ dài, nhóm tác vụ, từ khóa) có hỗ trợ chọn mô hình hợp lý không?
- **RQ3.** Kết quả và mức tiết kiệm thay đổi thế nào giữa các nhóm tác vụ, và lỗi chủ yếu xuất hiện ở đâu?

## Các cấu hình đối chứng

| Mã | Phương pháp | Vai trò |
|---|---|---|
| B0 | Always-cheap | Luôn chọn LLM rẻ hơn, đối chứng thiên về tiết kiệm |
| B1 | Always-strong | Luôn chọn LLM mạnh hơn, đối chứng thiên về chất lượng |
| B2 | Random routing | Chọn ngẫu nhiên theo xác suất cố định, kiểm tra cơ chế đánh giá |
| M1 | Rule-based routing | Bảng quy tắc theo nhóm tác vụ / tác vụ con / độ dài prompt; ngưỡng chọn trên tập development |
| M2 | Classifier nhẹ | Logistic Regression trên TF-IDF và độ dài prompt; ngưỡng chọn trên tập development |

## Kết quả chính

Cặp mô hình GPT-4-1106-preview (mạnh) / Mixtral-8x7B-chat (yếu), RouterBench 0-shot, tập test đóng băng gồm 10.442 truy vấn của 7 bộ dữ liệu. Điểm vận hành A: chi phí nhỏ nhất trên development với điểm ≥ 95% của B1.

| Chính sách | Điểm TB | So với B1 | Gọi GPT-4 | Tiết kiệm chi phí | Hơn B2 cùng chi phí |
|---|---|---|---|---|---|
| B0 – luôn Mixtral | 0,551 | 69,5% | 0,0% | 95,9% | – |
| B1 – luôn GPT-4 | 0,793 | 100,0% | 100,0% | 0,0% | – |
| M1-S, điểm A | 0,758 | 95,6% | 72,5% | 62,2% | +0,122 |
| M2-C, điểm A | 0,753 | 95,0% | 71,8% | 63,6% | +0,121 |
| Oracle (cận trên) | 0,831 | 104,9% | 33,8% | 56,5% | +0,181 |

Cần đọc kèm hai giới hạn: nếu chấm GSM8K theo đáp số đúng/sai thì M1-S ở điểm A chỉ còn 91,0% điểm của B1; và 87,9% mức tiết kiệm của M1-S đến từ riêng nhóm GSM8K. Điểm và chi phí của từng mô hình là dữ liệu có sẵn của RouterBench, đề tài không tự gọi hay chấm điểm LLM. Bảng đầy đủ: `results/tables/tuan05_test_tong_hop.csv`; phân tích: mục 3.5–3.7 của báo cáo.

## Cấu trúc thư mục

```
docs/
  de-cuong/          Đề cương thực tập
  bao-cao-tuan/      Báo cáo tích lũy từng tuần (Tuan01 ... Tuan06, Final)
                     và nhật ký tuần (NhatKyTuan_Tuan01 ... Tuan06), hai tệp nộp độc lập
  mau/               Mẫu báo cáo và mẫu nhật ký tuần của Học viện (để đối chiếu)
notes/               Ma trận tài liệu
papers/              Danh mục bài báo (chỉ link, không push PDF có bản quyền)
src/routing/         Mã nguồn baseline B0–B2, M1, M2 và hàm đánh giá
scripts/             Script chạy từng bước, đặt tên theo tuần
configs/             Cấu hình thí nghiệm (cặp LLM, ngưỡng, seed) và cấu hình đã đóng băng
data/                Dữ liệu (không push lên git, xem data/README.md)
results/             Log, tóm tắt JSON, bảng kết quả (tables/) và biểu đồ (figures/)
```

## Hướng dẫn chạy

Mọi lệnh chạy từ thư mục gốc của repo. Không cần GPU và không cần khóa API.

### 1. Cài đặt

Cần Python 3.12. `requirements.txt` ghi đúng phiên bản thư viện đã dùng cho kết quả trong báo cáo.

```bash
git clone https://github.com/dnMean/llm-query-routing.git
cd llm-query-routing
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Dữ liệu

`scripts/khao_sat_routerbench.py` tự tải `routerbench_0shot.pkl` (khoảng 95 MB, revision cố định `784021482c3f`) từ Hugging Face vào `data/raw/`. Các bước sau kiểm tra mã SHA-256 của tệp với cấu hình. Lần đầu đếm token, thư viện `tiktoken` tải bộ từ vựng `cl100k_base` nên cũng cần mạng.

Bước hậu kiểm GSM8K cần thêm hai tệp đáp số chuẩn:

```bash
curl -sSfL -o data/raw/gsm8k_train.jsonl https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl
curl -sSfL -o data/raw/gsm8k_test.jsonl  https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
```

### 3. Cách A – kiểm tra kết quả đã công bố (nên dùng trước)

Dùng nguyên cấu hình đã đóng băng, tính lại kết quả test rồi so với các bảng trong `results/tables/`, không ghi đè bảng nào của bước test.

```bash
python scripts/khao_sat_routerbench.py      # tải dữ liệu, chia development/test
python scripts/tuan05_test.py --tai-lap     # in "khớp" hoặc "KHÁC" cho từng bảng
```

Cách đọc kết quả: trên máy đã dùng cho báo cáo (macOS) cả 10 bảng đều "khớp". Trên Linux, bảng `b2` và `sanity` khớp, 8 bảng còn lại hiện "KHÁC" vì có dòng M2 lệch rất nhỏ; các dòng B0–B2, Oracle và M1 vẫn trùng tuyệt đối (xem mục 5).

`khao_sat_routerbench.py` ghi lại `results/tuan02_summary.json` và bảng pilot của lần lấy mẫu đầu; bảng pilot chính thức do `tuan02_bosung.py` tạo. Muốn đưa `results/` về bản đã công bố, chạy `git checkout -- results/`.

### 4. Cách B – chạy lại toàn bộ từ dữ liệu gốc

Các lệnh dưới đây ghi đè `results/` và `configs/*_dong_bang.json`, nên hãy chạy trên một bản clone riêng. `tuan05_test.py` từ chối chạy khi đã có `results/tuan05_test.json` (tập test chỉ đánh giá chính thức một lần), vì vậy phải xóa tệp này trước.

```bash
rm results/tuan05_test.json
python scripts/khao_sat_routerbench.py
python scripts/tuan02_bosung.py
python scripts/tuan03_baseline.py
python scripts/tuan04_m1.py
python scripts/tuan05_m2_dev.py
python scripts/tuan05_test.py
python scripts/tuan05_gsm8k_kiem_tra.py
python scripts/tuan05_ve_hinh.py
git diff --stat results/ configs/           # xem tệp nào khác bản đã công bố
```

| Script | Việc | Bảng, hình trong báo cáo | Thời gian (MacBook Air) |
|---|---|---|---|
| `khao_sat_routerbench.py`, `tuan02_bosung.py` | Khảo sát dữ liệu, chia development/test, pilot | Bảng 3.1–3.3 | – |
| `tuan03_baseline.py` | B0–B2, Oracle, kiểm tra đơn vị chi phí (development) | Bảng 3.4–3.8, Hình 3.1 | 13,2 giây |
| `tuan04_m1.py` | Bốn biến thể M1, đóng băng M1-S (development) | Bảng 3.9–3.13, Hình 3.2–3.3 | 8,0 giây |
| `tuan05_m2_dev.py` | Ba biến thể M2, đóng băng ngưỡng (development) | Bảng 3.14–3.15 | 152 giây (máy cloud Linux 4 nhân: khoảng 7 phút) |
| `tuan05_test.py` | Đánh giá trên test | Bảng 3.15–3.20 | 26,6 giây |
| `tuan05_gsm8k_kiem_tra.py` | Độ nhạy theo thang điểm GSM8K | Bảng 3.21–3.22 | – |
| `tuan05_ve_hinh.py` | Vẽ hình kết quả test | Hình 3.4–3.6 | – |

### 5. Kết quả mong đợi

- Bảng chia dữ liệu, B0–B2, Oracle và M1 phải trùng với bản đã công bố. Vài ô có thể khác ở chữ số thập phân cuối do sai số dấu phẩy động, nên `git diff` có thể liệt kê thêm tệp.
- M2 có thể lệch rất nhỏ khi đổi hệ điều hành. Hai lần chạy lại trên Linux (27/12 và 29/12/2026) cho cùng kết quả ở bảng tổng hợp test. So với bản đã công bố, lần chạy ngày 27/12 làm đổi 14–99 trong 10.442 quyết định tùy biến thể; M2-C ở điểm A đạt 94,97% điểm của B1 thay vì 95,02%, tiết kiệm 63,66% thay vì 63,58%. Vì vậy các bảng có dòng M2 có thể hiện "KHÁC".
- Log và bảng của lần chạy lại đó, cùng bảng đối chiếu từng con số trong báo cáo, nằm ở `docs/bao-cao-tuan/Final/bang-chung-chay-lai/`.

### 6. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `Tập test đã được chạy; không chạy lại` | Dùng `--tai-lap` (cách A), hoặc xóa `results/tuan05_test.json` nếu chạy cách B |
| `Mã băm dữ liệu không khớp cấu hình` | Tệp tải về bị thiếu hoặc sai phiên bản: xóa `data/raw/routerbench_0shot.pkl` rồi chạy lại `khao_sat_routerbench.py` |
| Không thấy `data/processed/split_dev_test.csv` | Chạy `khao_sat_routerbench.py` trước |
| Không thấy `data/raw/gsm8k_*.jsonl` | Tải hai tệp ở mục 2 |

## Tiến độ

Tiến độ hằng tuần được theo dõi trên GitHub Project của repo. Tóm tắt kế hoạch:

| Tuần | Thời gian | Nội dung chính |
|---|---|---|
| 1 | 23–29/11/2026 | Đọc FrugalGPT, RouterBench, RouteLLM; ma trận 5–7 tài liệu; chốt mục tiêu, RQ1–RQ3 |
| 2 | 30/11–06/12 | Khảo sát benchmark, chọn cặp LLM, data dictionary, chia dev/test, pilot 30–50 mẫu |
| 3 | 07–13/12 | Cài đặt B0, B1, B2; kiểm tra đơn vị chi phí; sanity-check |
| 4 | 14–20/12 | Xây dựng M1 rule-based, chọn đặc trưng/ngưỡng trên dev; kết quả ban đầu |
| 5 | 21–27/12 | Đánh giá frozen test, phân tích nhóm tác vụ và lỗi; M2 nếu kịp |
| 6 | 28/12–03/01/2027 | Kiểm tra tái lập, viết toàn văn, slide và minh chứng |

## Tài liệu tham khảo chính

1. Chen, Zaharia & Zou (2024). *FrugalGPT*. TMLR.
2. Hu et al. (2024). *RouterBench: A Benchmark for Multi-LLM Routing Systems*.
3. Ong et al. (2025). *RouteLLM: Learning to Route LLMs from Preference Data*. ICLR.
4. Li et al. (2026). *LLMRouterBench*. Findings of ACL.
