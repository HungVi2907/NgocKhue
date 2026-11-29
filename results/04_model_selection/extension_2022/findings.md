# Stage 4 · Bổ sung Twitter-RoBERTa 2022-154M

## Tinh chỉnh trên train và so sánh trên validation

Vòng bổ sung kế thừa năm cấu hình đã khóa ở [Stage 4 ban đầu](../findings.md). Twitter-RoBERTa 2022-154M được thử thêm một epoch trên toàn bộ train, với learning rate 1e-5 và AdamW khởi tạo lại. Bảng dùng cùng validation để so sánh baseline với lượt tinh chỉnh.

| Mô hình | Macro F1 baseline | Macro F1 tinh chỉnh | Thay đổi (điểm %) | Cấu hình giữ lại |
|---|---:|---:|---:|---|
| Multinomial Naive Bayes | 0.4867 | 0.6007 | +11.40 | Tinh chỉnh |
| Logistic Regression | 0.6309 | 0.6454 | +1.45 | Tinh chỉnh |
| Linear SVM | 0.6340 | 0.6525 | +1.85 | Tinh chỉnh |
| BERT Base Uncased | 0.7320 | 0.7310 | -0.10 | Baseline |
| Twitter-RoBERTa Base | 0.7387 | 0.7167 | -2.20 | Baseline |
| Twitter-RoBERTa 2022-154M | 0.7419 | 0.7382 | -0.37 | Baseline |

![Macro F1 trước và sau tinh chỉnh](figures/validation_comparison.png)

### Tham số đem so sánh

| Mô hình | Baseline | Thử tinh chỉnh |
|---|---|---|
| Multinomial Naive Bayes | ngram_range=[1, 2], alpha=1.0 | ngram_range=[1, 2], alpha=0.1 |
| Logistic Regression | ngram_range=[1, 2], C=1.0, class_weight=None | ngram_range=[1, 2], C=2.0, class_weight=balanced |
| Linear SVM | ngram_range=[1, 2], C=1.0, class_weight=None | ngram_range=[1, 2], C=0.5, class_weight=balanced |
| BERT Base Uncased | epochs=1, learning_rate=2e-05, batch_size=16 | epochs=2, learning_rate=1e-05, batch_size=16 |
| Twitter-RoBERTa Base | epochs=1, learning_rate=2e-05, batch_size=16 | epochs=2, learning_rate=1e-05, batch_size=16 |
| Twitter-RoBERTa 2022-154M | epochs=1, learning_rate=2e-05, batch_size=16 | epochs=2, learning_rate=1e-05, batch_size=16 |

## Độ trễ và lựa chọn cho ứng dụng

Đo trên cùng CPU với tối đa 4 luồng, batch 1, 120 tweet validation, 2 lượt đo và 20 lượt warm-up cho từng mô hình. Thời gian mỗi tweet gồm chuẩn hóa văn bản, TF-IDF hoặc tokenizer và dự đoán. Thời gian nạp mô hình được đo riêng.

| Mô hình | Mean (ms) | p50 (ms) | p95 (ms) | Nạp mô hình (ms) | Dung lượng (MiB) |
|---|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.96 | 0.92 | 1.20 | 302.20 | 2.30 |
| Logistic Regression | 0.46 | 0.45 | 0.66 | 175.73 | 1.64 |
| Linear SVM | 0.60 | 0.50 | 1.07 | 162.57 | 1.63 |
| BERT Base Uncased | 35.46 | 33.61 | 54.19 | 208.20 | 418.57 |
| Twitter-RoBERTa Base | 35.98 | 33.47 | 54.52 | 176.82 | 480.11 |
| Twitter-RoBERTa 2022-154M | 34.00 | 31.20 | 56.04 | 107.52 | 480.11 |

![Độ trễ p50 và p95 trên CPU](figures/cpu_latency.png)

**Chọn Twitter-RoBERTa Base** cho Stage 5. Macro F1 validation là **0.7387** và p95 trên CPU là **54.52 ms**. Điểm validation cách mức cao nhất 0.32 điểm phần trăm. Tiêu chí ưu tiên p95 thấp trong nhóm cách mức cao nhất tối đa 0.5 điểm phần trăm, sau đó xét dung lượng. Mã lần chạy được chọn là twitter_roberta_tweeteval-b3a375b_preprocess-v1_baseline-001. Quyết định và SHA-256 của sáu artifact nằm trong [selection_lock.json](selection_lock.json), được ghi trước khi chạy test cho mô hình 2022-154M.

## Đối chiếu mở rộng trên tập test

Bảng đối chiếu sáu cấu hình trên **12,284 tweet** test TweetEval. Năm mô hình dùng dự đoán đã lưu từ vòng ban đầu. Mô hình 2022-154M được chạy test sau khi khóa cấu hình vòng bổ sung. Đây là so sánh mở rộng trên benchmark đã xem kết quả ở vòng trước.

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted Precision | Weighted Recall | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Twitter-RoBERTa 2022-154M | 0.7233 | 0.7156 | 0.7427 | 0.7250 | 0.7290 | 0.7233 | 0.7218 |
| Twitter-RoBERTa Base | 0.7227 | 0.7153 | 0.7396 | 0.7241 | 0.7274 | 0.7227 | 0.7215 |
| BERT Base Uncased | 0.7080 | 0.7013 | 0.7116 | 0.7060 | 0.7089 | 0.7080 | 0.7079 |
| Logistic Regression | 0.5933 | 0.5846 | 0.6006 | 0.5906 | 0.5982 | 0.5933 | 0.5936 |
| Linear SVM | 0.5878 | 0.5765 | 0.5921 | 0.5824 | 0.5911 | 0.5878 | 0.5882 |
| Multinomial Naive Bayes | 0.5795 | 0.5803 | 0.5632 | 0.5587 | 0.5891 | 0.5795 | 0.5712 |

Mô hình dành cho ứng dụng đạt Macro F1 test **0.7241**. Recall lớp negative là **0.8034** trên 3,972 tweet lớp này.
Macro F1 test cao nhất thuộc **Twitter-RoBERTa 2022-154M** (0.7250).

### So sánh hai phiên bản Twitter-RoBERTa

| Mô hình | Macro F1 validation | Macro F1 test | Accuracy test | Macro Recall test | Recall neutral test | CPU p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Twitter-RoBERTa Base | 0.7387 | 0.7241 | 72.27% | 0.7396 | 0.6529 | 54.52 |
| Twitter-RoBERTa 2022-154M | 0.7419 | 0.7250 | 72.33% | 0.7427 | 0.6456 | 56.04 |

![Ma trận nhầm lẫn test](figures/test_confusion.png)

Mỗi ô trên hình ghi số tweet và tỷ lệ theo hàng. Bảng [theo từng nhãn](test_by_class.csv) lưu Precision, Recall, F1 và số mẫu của tất cả mô hình. Cột predictions_path trong [bảng test](test_metrics.csv) chỉ nguồn dự đoán từng mô hình.
