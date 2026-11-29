# Chuẩn bị Stage 5 · Ứng dụng và chạy thử thực tế

[Kết quả chạy thử, hướng dẫn chạy ứng dụng và ảnh minh chứng](../results/05_practical_demo/findings.md)

## Đầu vào đã chuẩn bị

- **Mô hình.** Twitter‑RoBERTa Base theo [khóa Stage 4](../results/04_model_selection/extension_2022/selection_lock.json). Đọc checkpoint và tokenizer từ `artifacts/` với `run_id` `twitter_roberta_tweeteval-b3a375b_preprocess-v1_baseline-001`. Mô hình này đạt Accuracy 72,27%, Macro F1 72,41% và Macro Recall 73,96% trên tập test TweetEval. [Bảng test Stage 4](../results/04_model_selection/extension_2022/test_metrics.csv)
- **Suy luận.** `app/inference.py` kiểm tra hash artifact, nạp mô hình trên CPU, dùng chuẩn hóa `v1` của Stage 2 và giới hạn 128 token theo khóa Stage 4. Kiểm tra đầu vào chỉ có khoảng trắng, điểm softmax và nhãn dự đoán. Đối chiếu 12 mẫu validation đã lưu, bốn mẫu cho mỗi nhãn dự đoán, khớp 12/12. [Mã suy luận](../app/inference.py)
- **Môi trường.** Streamlit 1.67.0 đã được cài trong `.venv` và kiểm tra tương thích với các thư viện hiện có. [Thư viện dự án](../requirements.txt)
- **Mẫu chạy thử.** `data/processed/practical_demo/v1/samples.jsonl` có 24 tweet tiếng Anh, tám mẫu cho mỗi nhãn. Chọn tweet mở đầu luồng thảo luận và giữ nhãn tham chiếu từ nguồn. Quy đổi placeholder của nguồn về `@user` và `http`, rồi kiểm tra trùng văn bản sau chuẩn hóa với cả ba split TweetEval Sentiment. Nguồn dùng giấy phép CC BY-NC 4.0. [Danh mục dữ liệu](../results/05_practical_demo/input_manifest.json) · [DataHive AI](https://huggingface.co/datasets/datahiveai/Twitter-Conversations-Sentiment-Dataset)

Tạo lại bộ mẫu từ thư mục gốc của dự án bằng `./.venv/Scripts/python.exe notebooks/stage5_prepare.py`. Mã dùng đúng phiên bản DataHive đã ghi trong danh mục và kiểm tra lại hash của nguồn.

## Ghi chú trước khi xem dự đoán

| Mẫu | Điểm cần chú ý khi phân tích |
|---|---|
| `demo-06` | Câu ngắn, phần ngữ cảnh có thể nằm trong liên kết. |
| `demo-17` | Từ “sick” là tiếng lóng có thể mang nghĩa khen. |
| `demo-20` | Phê phán và bày tỏ sự nhẹ nhõm trong cùng tweet. |

Bộ 24 mẫu được cân bằng để minh họa cả ba nhãn. Tỷ lệ đúng của bộ này mô tả lần chạy thử, còn điểm benchmark lấy từ test Stage 4. Kiểm tra thêm emoji, đầu vào rỗng và đầu vào dài khi làm giao diện.

## Đầu ra Stage 5 và cách kiểm tra

| Hạng mục | Đầu ra dự kiến | Câu trong đề |
|---|---|---|
| Streamlit chạy local | `app/app.py` nhận tweet tiếng Anh và trả nhãn, tên mô hình, thời gian suy luận. Nếu hiện điểm ba lớp, ghi rõ là điểm softmax. | **Câu 4** · Người dùng thao tác thế nào và ứng dụng trả kết quả gì? |
| Đánh giá mẫu thực tế | `results/05_practical_demo/predictions.csv` có mã mẫu, nhãn tham chiếu, nhãn dự đoán, đúng/sai và thời gian suy luận. `findings.md` giải thích vài ca đúng và ca dễ nhầm. | **Câu 3** · Mô hình cho kết quả thế nào trên mẫu ngoài TweetEval và nhầm trong những trường hợp nào? |
| Hình cho báo cáo | Sinh `figures/practical_correctness.png` từ `summary.csv` tổng hợp số mẫu đúng/sai theo nhãn. Lưu ảnh chụp giao diện với kết quả thật trong `screenshots/`. Đăng ký đường dẫn, nguồn và mã lần chạy trong `results/report_inputs.csv`. | **Câu 3 và 4** · Minh chứng cho kết quả chạy thử và cách sử dụng ứng dụng. |
