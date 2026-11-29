# Stage 4 · Tinh chỉnh, so sánh và chọn mô hình

## Tinh chỉnh trên train và so sánh trên validation

Thử 16 cấu hình TF-IDF và bộ phân loại qua ba fold phân tầng trong train. Mỗi Transformer tiếp tục từ baseline thêm một epoch trên toàn bộ train với learning rate 1e-5 và AdamW khởi tạo lại. Mỗi họ mô hình giữ cấu hình có Macro F1 cao hơn trên cùng 2,000 mẫu validation.

| Mô hình | Macro F1 baseline | Macro F1 tinh chỉnh | Thay đổi (điểm %) | Cấu hình giữ lại |
|---|---:|---:|---:|---|
| Multinomial Naive Bayes | 0.4867 | 0.6007 | +11.40 | Tinh chỉnh |
| Logistic Regression | 0.6309 | 0.6454 | +1.45 | Tinh chỉnh |
| Linear SVM | 0.6340 | 0.6525 | +1.85 | Tinh chỉnh |
| BERT Base Uncased | 0.7320 | 0.7310 | -0.10 | Baseline |
| Twitter-RoBERTa Base | 0.7387 | 0.7167 | -2.20 | Baseline |

![Macro F1 trước và sau tinh chỉnh](figures/validation_comparison.png)

### Tham số đem so sánh

| Mô hình | Baseline | Thử tinh chỉnh |
|---|---|---|
| Multinomial Naive Bayes | ngram_range=[1, 2], alpha=1.0 | ngram_range=[1, 2], alpha=0.1 |
| Logistic Regression | ngram_range=[1, 2], C=1.0, class_weight=None | ngram_range=[1, 2], C=2.0, class_weight=balanced |
| Linear SVM | ngram_range=[1, 2], C=1.0, class_weight=None | ngram_range=[1, 2], C=0.5, class_weight=balanced |
| BERT Base Uncased | epochs=1, learning_rate=2e-05, batch_size=16 | epochs=2, learning_rate=1e-05, batch_size=16 |
| Twitter-RoBERTa Base | epochs=1, learning_rate=2e-05, batch_size=16 | epochs=2, learning_rate=1e-05, batch_size=16 |

## Độ trễ và lựa chọn cho ứng dụng

Đo trên cùng CPU với tối đa 4 luồng, batch 1, 120 tweet validation, 2 lượt đo và 20 lượt warm-up cho từng mô hình. Thời gian mỗi tweet gồm chuẩn hóa văn bản, TF-IDF hoặc tokenizer và dự đoán. Thời gian nạp mô hình được đo riêng.

| Mô hình | Mean (ms) | p50 (ms) | p95 (ms) | Nạp mô hình (ms) | Dung lượng (MiB) |
|---|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | 1.22 | 1.03 | 2.09 | 438.34 | 2.30 |
| Logistic Regression | 0.79 | 0.77 | 1.40 | 244.75 | 1.64 |
| Linear SVM | 0.91 | 0.90 | 1.36 | 258.67 | 1.63 |
| BERT Base Uncased | 57.47 | 56.74 | 75.08 | 301.81 | 418.57 |
| Twitter-RoBERTa Base | 57.32 | 56.76 | 72.76 | 322.30 | 480.11 |

![Độ trễ p50 và p95 trên CPU](figures/cpu_latency.png)

**Chọn Twitter-RoBERTa Base** cho Stage 5. Macro F1 validation là **0.7387** và p95 trên CPU là **72.76 ms**. Đây là Macro F1 validation cao nhất trong năm cấu hình. Tiêu chí ưu tiên p95 thấp trong nhóm cách mức cao nhất tối đa 0.5 điểm phần trăm, sau đó xét dung lượng. Mã lần chạy được chọn là twitter_roberta_tweeteval-b3a375b_preprocess-v1_baseline-001. Quyết định và SHA-256 của năm artifact nằm trong [selection_lock.json](selection_lock.json), được ghi trước khi chạy test.

## Đánh giá cuối trên tập test

Năm cấu hình đã khóa được đánh giá trên cùng **12,284 tweet** test chính thức. TF-IDF chạy trên CPU. Transformer chạy trên GPU với chế độ tính toán đã ghi trong khóa cấu hình. Weighted Recall bằng Accuracy trong phân loại mỗi tweet có một nhãn.

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted Precision | Weighted Recall | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Twitter-RoBERTa Base | 0.7227 | 0.7153 | 0.7396 | 0.7241 | 0.7274 | 0.7227 | 0.7215 |
| BERT Base Uncased | 0.7080 | 0.7013 | 0.7116 | 0.7060 | 0.7089 | 0.7080 | 0.7079 |
| Logistic Regression | 0.5933 | 0.5846 | 0.6006 | 0.5906 | 0.5982 | 0.5933 | 0.5936 |
| Linear SVM | 0.5878 | 0.5765 | 0.5921 | 0.5824 | 0.5911 | 0.5878 | 0.5882 |
| Multinomial Naive Bayes | 0.5795 | 0.5803 | 0.5632 | 0.5587 | 0.5891 | 0.5795 | 0.5712 |

Mô hình dành cho ứng dụng đạt Macro F1 test **0.7241** và đứng đầu bảng test. Recall lớp negative là **0.8034** trên 3,972 tweet lớp này.

![Ma trận nhầm lẫn test](figures/test_confusion.png)

Mỗi ô trên hình ghi số tweet và tỷ lệ theo hàng. Bảng [theo từng nhãn](test_by_class.csv) lưu Precision, Recall, F1 và số mẫu của tất cả mô hình. Các tệp trong predictions lưu nhãn thực tế, dự đoán và mã cấu hình gắn với quyết định đã khóa.
