# Stage 4 (Tối ưu nâng cao · Modal L4) · Weighted/Focal Loss, Ensemble & Threshold Tuning

## Thiết kế thực nghiệm

Thử nghiệm 3 phương pháp tối ưu trên GPU **NVIDIA L4** (Modal) qua [modal_stage4_opt.py](../../notebooks/modal_stage4_opt.py) với cấu hình nền `batch_size=16, lr=2e-5, epochs=1, max_length=128`, lưu tách riêng tại `results/04_model_selection_opt/`:

1. **Method 1 (Hàm mất mát xử lý mất cân bằng):** `Weighted Cross-Entropy` và `Focal Loss` ($\gamma=2.0$, $\alpha = \text{class\_weights}$ nghịch đảo tần suất từ tập train).
2. **Method 2 (Soft-Voting Ensemble):** Trung bình xác suất softmax từ **3-Fold CV** của từng mô hình (`CV3`) và kết hợp đa kiến trúc (`3-Arch`: BERT + Twitter-RoBERTa Base + Twitter-RoBERTa 2022-154M).
3. **Method 3 (Threshold / Class-Prior Tuning):** Tối ưu bộ nhân xác suất $(w_0, 1.0, w_2)$ trên tập **validation (2.000 mẫu)** để tối đa hóa **Macro F1**, sau đó áp dụng cố định lên tập **test (12.284 mẫu)** (không rò rỉ dữ liệu test).

---

## 1. Kết quả Method 1: Weighted CE vs Focal Loss (trước Threshold Tuning)

| Mô hình | Phương pháp | Val Macro F1 | Test Accuracy | Test Macro F1 | Test Macro Recall | Recall `Negative` | Recall `Neutral` |
|---|---|---:|---:|---:|---:|---:|---:|
| BERT Base Uncased | Weighted CE | 0,7035 | 0,6765 | 0,6788 | 0,7110 | 89,30% | 51,04% |
| BERT Base Uncased | Focal Loss | 0,6966 | 0,6814 | 0,6840 | 0,7104 | 88,32% | 53,28% |
| Twitter-RoBERTa Base | Weighted CE | 0,7046 | 0,6884 | 0,6923 | 0,7305 | 90,79% | 50,58% |
| Twitter-RoBERTa Base | Focal Loss | 0,7095 | 0,6873 | 0,6912 | 0,7305 | 90,58% | 50,29% |
| Twitter-RoBERTa 2022-154M | Weighted CE | 0,7109 | 0,6861 | 0,6897 | 0,7321 | **91,09%** | 49,33% |
| Twitter-RoBERTa 2022-154M | Focal Loss | **0,7106** | **0,6929** | **0,6959** | **0,7340** | 89,83% | 51,84% |

- **Nhận xét:** Trọng số nghịch đảo tần suất đẩy Recall lớp `Negative` lên rất cao (**88,3% – 91,1%**), nhưng nếu giữ ngưỡng mặc định (`argmax`) thì mô hình dự đoán `Negative` quá mức làm giảm Recall `Neutral` xuống ~49–53%.

---

## 2. Kết quả Method 2: Soft-Voting Ensemble (trước Threshold Tuning)

| Tổ hợp mô hình | Số mô hình | Val Macro F1 | Test Accuracy | Test Macro F1 | Test Macro Recall |
|---|---:|---:|---:|---:|---:|
| BERT Base Uncased (`CV3`) | 3 | 0,7184 | 0,7091 | 0,7063 | 0,7112 |
| Twitter-RoBERTa Base (`CV3`) | 3 | 0,7354 | 0,7245 | **0,7267** | 0,7400 |
| Twitter-RoBERTa 2022-154M (`CV3`) | 3 | **0,7430** | 0,7282 | **0,7296** | **0,7421** |
| RoBERTa-Pair `CV3` Ensemble | 6 | 0,7370 | 0,7277 | 0,7296 | 0,7421 |
| **3-Arch `CV3` Ensemble** | **9** | 0,7408 | **0,7305** | **0,7315** | 0,7417 |
| 3-Arch Weighted CE Ensemble | 3 | 0,7150 | 0,6924 | 0,6961 | 0,7345 |
| 3-Arch Focal Loss Ensemble | 3 | 0,7136 | 0,7022 | 0,7063 | 0,7391 |

- **Nhận xét:** Ensemble 3 fold CV giúp mọi kiến trúc đều **vượt mốc baseline Lần 1 và CV Refit Lần 2** (`Twitter-RoBERTa 2022-154M CV3` đạt **0,7296**; kết hợp 9 mô hình `3-Arch CV3` đạt **0,7315 Macro F1** và **73,05% Accuracy**).

---

## 3. Kết quả Method 3: Threshold Tuning & Tổng hợp tốt nhất

Khi kết hợp **Focal Loss** (học biên phân tách tốt trên ca khó) với **Threshold Tuning** trên validation (hạ hệ số nhân của `Negative` xuống `0,62–0,65` để triệt tiêu dự đoán thừa), hiệu năng tăng vọt **+2,5 đến +3,0 điểm %** trên tập test:

| Cấu hình | Bộ nhân $(w_{neg}, w_{neu}, w_{pos})$ | Test F1 trước | Test F1 sau | Mức tăng | Test Accuracy sau |
|---|---|---:|---:|---:|---:|
| **3-Arch Focal Loss Ensemble + Thresh** *(Cao nhất toàn dự án)* | `0.62 / 1.00 / 0.79` | 0,7063 | **0,7349** | **+2,86 pts** | **73,69%** |
| **3-Arch 3-Fold CV Ensemble (9 models, raw)** | `1.00 / 1.00 / 1.00` | **0,7315** | 0,7290 | -0,25 pts | 73,05% |
| **Twitter-RoBERTa 2022-154M (`CV3`, raw)** | `1.00 / 1.00 / 1.00` | **0,7296** | 0,7263 | -0,33 pts | 72,82% |
| **Twitter-RoBERTa 2022-154M (Focal Loss + Thresh)** *(Mô hình đơn cao nhất)* | `0.65 / 1.00 / 0.86` | 0,6959 | **0,7260** | **+3,01 pts** | **72,49%** |
| **Twitter-RoBERTa Base (Weighted CE + Thresh)** | `0.44 / 1.00 / 0.75` | 0,6923 | **0,7219** | **+2,95 pts** | 71,93% |

*(Lưu ý: Với nhóm `CV3` vốn đã dùng Cross-Entropy chuẩn, xác suất đầu ra đã cân đối sẵn nên áp thêm threshold từ tập validation 2.000 mẫu làm giảm nhẹ -0,25 đến -0,36 điểm % trên test; ngược lại, với nhóm `Weighted CE / Focal Loss`, Threshold Tuning là bước thiết yếu giúp chuyển lợi thế học biên thành **+2,00 đến +3,01 điểm %** thực tế).*

---

## 4. Đối chiếu tổng thể qua các giai đoạn (Test Macro F1)

- **Stage 3 Frozen (Modal L4):** `0,6540 – 0,6906` *(Validation)*
- **Stage 4 Baseline Lần 1 (1 ep, `bs=16`):** `0,7060 – 0,7250` *(Test)*
- **Stage 4 CV Refit Lần 2 (2 ep, `bs=32`):** `0,6954 – 0,7192` *(Test)*
- **Stage 4 Tối ưu (Focal Loss + Threshold Tuning, mô hình đơn):** **0,7260** *(vượt cả Lần 1 & Lần 2 mà không tăng chi phí suy luận)*
- **Stage 4 Tối ưu (3-Arch Focal Loss Ensemble + Threshold Tuning, 3 mô hình):** **0,7349** (**+0,99 điểm %** so với mốc cao nhất Lần 1, **+1,57 điểm %** so với Lần 2).
