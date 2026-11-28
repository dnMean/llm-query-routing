#!/usr/bin/env bash
# Tạo repo public, push, tạo GitHub Project và task 6 tuần theo đề cương.
set -euo pipefail
cd "$(dirname "$0")/.."
OWNER=dnMean
REPO=llm-query-routing

gh repo create "$OWNER/$REPO" --public \
  --description "Định tuyến truy vấn giữa các LLM theo chất lượng và chi phí (TTTN ThS PTIT, RouterBench)" \
  --source . --remote origin --push

NUM=$(gh project create --owner "$OWNER" --title "TTTN – LLM Query Routing" --format json --jq .number)
gh project link "$NUM" --owner "$OWNER" --repo "$OWNER/$REPO"

add() { gh project item-create "$NUM" --owner "$OWNER" --title "$1" --body "$2" >/dev/null; echo "  + $1"; }

add "Tuần 1 (23–29/11): Đọc FrugalGPT, RouterBench, RouteLLM" "Ghi chú từng bài vào notes/."
add "Tuần 1 (23–29/11): Ma trận 5–7 tài liệu" "notes/ma-tran-tai-lieu.md"
add "Tuần 1 (23–29/11): Chốt mục tiêu, RQ1–RQ3, thuật ngữ; viết Mở đầu, Ch.1–2" "Nộp báo cáo Tuần 01 lên LMS ngày 29/11."
add "Tuần 2 (30/11–06/12): Khảo sát benchmark, chọn cặp LLM" "Kiểm tra giấy phép, độ phủ điểm/chi phí."
add "Tuần 2 (30/11–06/12): Data dictionary, chia dev/test theo prompt gốc" "GroupShuffleSplit; notes/data_dictionary.md"
add "Tuần 2 (30/11–06/12): Pilot 30–50 mẫu; viết Ch.2, Ch.3.1–3.2" "Nộp báo cáo Tuần 02 ngày 06/12."
add "Tuần 3 (07–13/12): Cài đặt B0, B1, B2" "src/routing/"
add "Tuần 3 (07–13/12): Kiểm tra đơn vị chi phí, sanity-check, lưu log; viết Ch.3.3" "Nộp báo cáo Tuần 03 ngày 13/12."
add "Tuần 4 (14–20/12): Xây dựng M1 rule-based, chọn đặc trưng/ngưỡng trên dev" "Đóng băng ngưỡng trước test."
add "Tuần 4 (14–20/12): Bảng kết quả ban đầu, đồ thị đánh đổi; viết Ch.3.4" "Nộp báo cáo Tuần 04 ngày 20/12."
add "Tuần 5 (21–27/12): Đánh giá frozen test, phân tích nhóm tác vụ và lỗi" "results/"
add "Tuần 5 (21–27/12): M2 classifier nhẹ (tùy chọn); viết Ch.3.5–3.6" "Nộp báo cáo Tuần 05 ngày 27/12."
add "Tuần 6 (28/12–03/01): Kiểm tra tái lập, hướng dẫn chạy" "README, configs/"
add "Tuần 6 (28/12–03/01): Toàn văn, kết luận, tài liệu tham khảo, slide, minh chứng" "Nộp báo cáo Final trước 03/01/2027."

echo
echo "Repo:    https://github.com/$OWNER/$REPO"
echo "Project: https://github.com/users/$OWNER/projects/$NUM"
