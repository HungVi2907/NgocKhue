# Stage 5 (Mở rộng bộ chạy thử) · Đánh giá trên 200 tweet `SetFit/tweet_sentiment_extraction`

## Nguồn dữ liệu và cách chuẩn bị

- **Mô hình sử dụng:** **Twitter‑RoBERTa Base** (`twitter_roberta_tweeteval-b3a375b_preprocess-v1_baseline-001`) theo [khóa Stage 4](../../04_model_selection/extension_2022/selection_lock.json), chạy qua đúng form **Analyze sentiment** của ứng dụng Streamlit (`streamlit.testing.v1.AppTest`). [Cấu hình lần chạy](run.json)
- **Nguồn dữ liệu:** `SetFit/tweet_sentiment_extraction` (tập `test`, revision `0d5359cfbb2470332f2b82e62269cf755e0ac5c3`), độc lập với TweetEval/SemEval. [Thông tin bộ mẫu](input_manifest.json)
- **Quy mô và tỷ lệ nhãn:** **200 tweet tiếng Anh** theo tỷ lệ **67 Negative / 67 Neutral / 66 Positive**. Đã đối chiếu văn bản sau chuẩn hóa với toàn bộ 3 split của TweetEval – Sentiment (45.615 train / 2.000 validation / 12.284 test), xác nhận **0 mẫu trùng lặp**.

## Kết quả phân loại tổng hợp và theo lớp

| Chỉ số | Giá trị |
|---|---:|
| **Accuracy (tổng thể)** | **74,00% (148/200)** |
| **Macro F1** | **0,7290** |
| **Macro Recall** | **0,7408** |
| **Weighted F1** | **0,7286** |
| **Độ trễ CPU trung vị (p50)** | **24,3 ms** |
| **Độ trễ CPU p95** | **45,1 ms** |
| **Thời gian nạp mô hình** | **525,2 ms** |

| Nhãn tham chiếu | Số mẫu | Đúng | Sai | Precision | Recall (Tỷ lệ đúng) | F1-score |
|---|---:|---:|---:|---:|---:|---:|
| Negative | 67 | 56 | 11 | 0,7568 | 83,58% | 0,7943 |
| Neutral | 67 | 33 | 34 | 0,7021 | 49,25% | 0,5789 |
| Positive | 66 | 59 | 7 | 0,7468 | 89,39% | 0,8138 |
| **Tất cả** | **200** | **148** | **52** | — | — | **Macro F1: 0,7290** |

![Số dự đoán đúng và sai theo nhãn tham chiếu](figures/practical_correctness.png)

## So sánh với DataHive (v1) và tập Test TweetEval chính thức

| Bộ đánh giá | Số mẫu | Accuracy | Macro F1 | Macro Recall | Nhận xét |
|---|---:|---:|---:|---:|---|
| **TweetEval Test (chính thức)** | 12.284 | 72,27% | 0,7241 | 0,7396 | Mốc chuẩn benchmark đã khóa ở Stage 4 |
| **SetFit TSE (bộ chạy thử mới)** | **200** | **74,00%** | **0,7290** | **0,7408** | Văn phong tweet ngắn và phân định 3 nhãn tương đồng cao với TweetEval |
| DataHive (v1, giữ nguyên) | 24 | 58,33% | — | — | Cỡ mẫu nhỏ (24), tweet 2025 nhiều câu dài/tiếng lóng mới và lệch chuẩn nhãn |

## Phân tích hành vi và một số mẫu tiêu biểu

- Lớp **Positive** (89,39% đúng) và **Negative** (83,58% đúng) được nhận diện rất tốt, tương đương hoặc nhỉnh hơn trên benchmark gốc.
- Phần lớn lỗi tập trung ở lớp **Neutral** (34/67 mẫu bị đoán lệch, chia đều 17 mẫu sang Negative và 17 mẫu sang Positive) do ranh giới giữa câu trần thuật có từ mang cảm xúc nhẹ với câu thực sự có cảm xúc.

| Mẫu | Tham chiếu → Dự đoán | Nhận xét |
|---|---|---|
| `tse-001` | Negative → Negative | *"I heard it was disappointing, which I am disappointed by before I\`ve even seen it. What a waste of C. Bale."* — Dự đoán đúng với softmax 94,1% nhờ tín hiệu tiêu cực rõ ràng. |
| `tse-006` | Neutral → Negative | *"__ Thanks. It\`s SO annoying!"* — Câu có sắc thái bực bội rõ (*SO annoying!*), mô hình đoán Negative (91,9%) dù nhãn gốc TSE ghi Neutral (nhiễu gán nhãn nguồn). |
| `tse-009` | Negative → Neutral | *"My dead grandpa pays more attention to me than you do"* — Câu mỉa mai gián tiếp, điểm Neutral (49,9%) và Negative (45,6%) sát nhau. |
| `tse-023` | Negative → Positive | *"Listening to Busted - 3AM. I miss them"* — Cảm xúc hoài niệm (*I miss them*), mô hình nghiêng về Positive (53,1%) khi gắn với hoạt động nghe nhạc. |
