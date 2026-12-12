# Stage 3 (Luồng tách riêng · Modal L4) · Trọng số gốc đóng băng + Linear Probing

## Phương pháp thực hiện

- **Thiết kế:** Giữ nguyên toàn bộ trọng số gốc (pre-trained) của 3 mô hình Transformer (`requires_grad=False`), trích xuất vector biểu diễn bằng mean-pooling trên `last_hidden_state` (theo attention mask), sau đó chỉ huấn luyện bộ phân loại tuyến tính `StandardScaler + LogisticRegression(C=1.0, max_iter=2000)` trên tập train (45.582 mẫu).
- **Phần cứng:** Chạy trên GPU **NVIDIA L4** (Modal) qua [modal_stage3_4.py](../../notebooks/modal_stage3_4.py).
- **Mục đích:** Tạo mốc baseline thực sự chưa fine-tune của các mô hình pre-trained trên validation (2.000 mẫu), tách riêng hoàn toàn khỏi `results/03_baselines/`.

## Kết quả trên tập Validation (2.000 mẫu)

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Thời gian (s) |
|---|---:|---:|---:|---:|---:|---:|
| **Twitter-RoBERTa 2022-154M** | **0,7105** | 0,6980 | 0,6856 | **0,6906** | 0,7108 | 48,03 |
| **Twitter-RoBERTa Base** | 0,7010 | 0,6896 | 0,6768 | 0,6822 | 0,7011 | 33,15 |
| **BERT Base Uncased** | 0,6800 | 0,6639 | 0,6473 | 0,6540 | 0,6796 | 34,41 |

## Nhận xét chính

- Ngay cả khi **đóng băng hoàn toàn trọng số gốc**, hai mô hình pre-trained theo miền Twitter (`0,6906` và `0,6822` Macro F1) vẫn vượt nhóm Machine Learning truyền thống đã tinh chỉnh ở luồng cũ (`Linear SVM` 0,6525; `Logistic Regression` 0,6454).
- `BERT Base Uncased` khi đóng băng đạt `0,6540` Macro F1, ngang mức `Linear SVM` tinh chỉnh nhưng thấp hơn hai bản Twitter-RoBERTa do chưa được tiền huấn luyện trên dữ liệu Twitter.
- Số liệu chi tiết theo lớp và ma trận nhầm lẫn lưu tại [validation_by_class.csv](validation_by_class.csv) và [validation_confusion.csv](validation_confusion.csv).
