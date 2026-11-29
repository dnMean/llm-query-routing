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
| M1 | Rule-based routing | Theo độ dài truy vấn / nhóm tác vụ, ngưỡng hiệu chỉnh trên tập development |
| M2 | Classifier nhẹ (tùy chọn) | Logistic Regression / Random Forest trên đặc trưng văn bản đơn giản |

## Cấu trúc thư mục

```
docs/
  de-cuong/          Đề cương thực tập
  bao-cao-tuan/      Báo cáo tích lũy từng tuần (Tuan01 ... Tuan06, Final)
                     và nhật ký tuần (NhatKyTuan_Tuan01 ... Tuan06), hai tệp nộp độc lập
  mau/               Mẫu báo cáo và mẫu nhật ký tuần của Học viện (để đối chiếu)
notes/               Ghi chú đọc tài liệu, ma trận tài liệu, data dictionary
papers/              Danh mục bài báo (chỉ link, không push PDF có bản quyền)
src/routing/         Mã nguồn baseline B0–B2, M1, M2 và hàm đánh giá
configs/             Cấu hình thí nghiệm (cặp LLM, ngưỡng, seed)
data/                Dữ liệu (không push lên git, xem data/README.md)
notebooks/           Notebook khám phá dữ liệu và phân tích
results/             Bảng kết quả (tables/) và biểu đồ (figures/)
```

## Cài đặt

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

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
3. Ong et al. (2025). *RouteLLM: Learning to Route LLMs with Preference Data*. ICLR.
4. Li et al. (2026). *LLMRouterBench*. Findings of ACL.
