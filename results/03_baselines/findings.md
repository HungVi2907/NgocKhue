# Stage 3 · Kết quả huấn luyện ban đầu

Đã hoàn thành **6/6 mô hình**. Mỗi mô hình được chấm trên cùng 2,000 mẫu validation. Stage 4 dành tập test cho các cấu hình đã chốt.

## Chỉ số phân loại tổng hợp

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted Precision | Weighted Recall | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Twitter-RoBERTa 2022-154M | 0.7590 | 0.7373 | 0.7473 | 0.7419 | 0.7601 | 0.7590 | 0.7593 |
| Twitter-RoBERTa Base | 0.7530 | 0.7315 | 0.7478 | 0.7387 | 0.7555 | 0.7530 | 0.7537 |
| BERT Base Uncased | 0.7485 | 0.7274 | 0.7379 | 0.7320 | 0.7515 | 0.7485 | 0.7496 |
| Linear SVM | 0.6645 | 0.6449 | 0.6265 | 0.6340 | 0.6640 | 0.6645 | 0.6630 |
| Logistic Regression | 0.6800 | 0.6723 | 0.6153 | 0.6309 | 0.6824 | 0.6800 | 0.6733 |
| Multinomial Naive Bayes | 0.6270 | 0.6637 | 0.5066 | 0.4867 | 0.6473 | 0.6270 | 0.5873 |

Macro lấy trung bình đều qua ba nhãn. Weighted lấy trung bình theo số mẫu thực tế của từng nhãn. Với bài toán mỗi tweet có một nhãn, Weighted Recall bằng Accuracy.

![Các chỉ số phân loại trên validation](figures/validation_metrics.png)

**Twitter-RoBERTa 2022-154M** có Macro F1 cao nhất trong các baseline đã chạy (0.7419). Recall của nhãn negative ở mô hình này là 0.6987.

## Thí nghiệm bổ sung với Twitter-RoBERTa 2022-154M

Thí nghiệm này được bổ sung vào Stage 3 sau khi hoàn thành Stage 4 ban đầu. Hai lượt dùng cùng cấu hình huấn luyện baseline và cùng dữ liệu. Mỗi mô hình dùng tokenizer của checkpoint gốc.

| Chỉ số validation | Twitter-RoBERTa Base | Twitter-RoBERTa 2022-154M | Chênh lệch (điểm %) |
|---|---:|---:|---:|
| Accuracy | 0.7530 | 0.7590 | +0.60 |
| Macro F1 | 0.7387 | 0.7419 | +0.32 |
| Macro Recall | 0.7478 | 0.7473 | -0.06 |
| Recall của neutral | 0.7169 | 0.7250 | +0.81 |

Bảng trên dùng validation. [Khóa Stage 4](../04_model_selection/selection_lock.json) ghi năm cấu hình và mô hình ứng dụng của vòng đánh giá ban đầu.

## Precision, Recall và F1 theo nhãn

| Mô hình | Nhãn | Precision | Recall | F1 | Số mẫu |
|---|---|---:|---:|---:|---:|
| Twitter-RoBERTa 2022-154M | negative | 0.6488 | 0.6987 | 0.6728 | 312 |
| Twitter-RoBERTa 2022-154M | neutral | 0.7491 | 0.7250 | 0.7368 | 869 |
| Twitter-RoBERTa 2022-154M | positive | 0.8141 | 0.8181 | 0.8161 | 819 |
| Twitter-RoBERTa Base | negative | 0.6384 | 0.7244 | 0.6787 | 312 |
| Twitter-RoBERTa Base | neutral | 0.7461 | 0.7169 | 0.7312 | 869 |
| Twitter-RoBERTa Base | positive | 0.8101 | 0.8022 | 0.8061 | 819 |
| BERT Base Uncased | negative | 0.6327 | 0.6955 | 0.6626 | 312 |
| BERT Base Uncased | neutral | 0.7317 | 0.7342 | 0.7329 | 869 |
| BERT Base Uncased | positive | 0.8178 | 0.7839 | 0.8005 | 819 |
| Linear SVM | negative | 0.5698 | 0.4840 | 0.5234 | 312 |
| Linear SVM | neutral | 0.6445 | 0.7031 | 0.6725 | 869 |
| Linear SVM | positive | 0.7205 | 0.6923 | 0.7061 | 819 |
| Logistic Regression | negative | 0.6290 | 0.3750 | 0.4699 | 312 |
| Logistic Regression | neutral | 0.6367 | 0.7664 | 0.6956 | 869 |
| Logistic Regression | positive | 0.7513 | 0.7045 | 0.7272 | 819 |
| Multinomial Naive Bayes | negative | 0.7200 | 0.0577 | 0.1068 | 312 |
| Multinomial Naive Bayes | neutral | 0.5784 | 0.7687 | 0.6601 | 869 |
| Multinomial Naive Bayes | positive | 0.6927 | 0.6935 | 0.6931 | 819 |

## Ma trận nhầm lẫn

Mỗi ô là số tweet. Hàng là nhãn thực tế và cột là nhãn dự đoán.

### Twitter-RoBERTa 2022-154M

| Nhãn thực tế | Negative | Neutral | Positive |
|---|---:|---:|---:|
| negative | 218 | 82 | 12 |
| neutral | 98 | 630 | 141 |
| positive | 20 | 129 | 670 |

### Twitter-RoBERTa Base

| Nhãn thực tế | Negative | Neutral | Positive |
|---|---:|---:|---:|
| negative | 226 | 70 | 16 |
| neutral | 108 | 623 | 138 |
| positive | 20 | 142 | 657 |

### BERT Base Uncased

| Nhãn thực tế | Negative | Neutral | Positive |
|---|---:|---:|---:|
| negative | 217 | 79 | 16 |
| neutral | 104 | 638 | 127 |
| positive | 22 | 155 | 642 |

### Linear SVM

| Nhãn thực tế | Negative | Neutral | Positive |
|---|---:|---:|---:|
| negative | 151 | 120 | 41 |
| neutral | 79 | 611 | 179 |
| positive | 35 | 217 | 567 |

### Logistic Regression

| Nhãn thực tế | Negative | Neutral | Positive |
|---|---:|---:|---:|
| negative | 117 | 156 | 39 |
| neutral | 51 | 666 | 152 |
| positive | 18 | 224 | 577 |

### Multinomial Naive Bayes

| Nhãn thực tế | Negative | Neutral | Positive |
|---|---:|---:|---:|
| negative | 18 | 237 | 57 |
| neutral | 6 | 668 | 195 |
| positive | 1 | 250 | 568 |

## Thời gian huấn luyện và kích thước mô hình

| Mô hình | Thời gian huấn luyện ghi nhận (giây) | Kích thước (MiB) |
|---|---:|---:|
| Twitter-RoBERTa 2022-154M | 271.12 | 480.11 |
| Twitter-RoBERTa Base | 289.52 | 480.11 |
| BERT Base Uncased | 297.02 | 418.57 |
| Linear SVM | 4.88 | 1.63 |
| Logistic Regression | 7.30 | 1.64 |
| Multinomial Naive Bayes | 3.76 | 2.29 |

TF-IDF được fit trong pipeline trên train. Stage 4 lưu độ trễ của các cấu hình trong vòng đánh giá ban đầu.

Bảng đo thử ghi tốc độ và VRAM theo batch trước khi chạy Transformer trên toàn bộ train.

- **BERT Base Uncased** dùng 1 epoch, batch hiệu dụng 16, checkpoint ở epoch 1 và train trên 45,582 mẫu bằng NVIDIA GeForce RTX 3050 Laptop GPU.
- **Twitter-RoBERTa Base** dùng 1 epoch, batch hiệu dụng 16, checkpoint ở epoch 1 và train trên 45,582 mẫu bằng NVIDIA GeForce RTX 3050 Laptop GPU.
- **Twitter-RoBERTa 2022-154M** dùng 1 epoch, batch hiệu dụng 16, checkpoint ở epoch 1 và train trên 45,582 mẫu bằng NVIDIA GeForce RTX 3050 Laptop GPU.
