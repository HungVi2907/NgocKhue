# Stage 4 (Luồng tách riêng · Modal L4) · Fine-Tune + 3-Fold CV + Refit

## Thiết kế thực nghiệm

- **Không gian tìm kiếm (4 cấu hình/mô hình):** Thử `batch_size=32`, `weight_decay=0.01`, `warmup_ratio=0.06` với `(lr=2e-5, epochs=1)`, `(lr=2e-5, epochs=2)`, `(lr=3e-5, epochs=2)`, và `(lr=1e-5, epochs=2)`.
- **Cross-Validation:** `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` trên tập train (45.582 mẫu), chọn cấu hình có **CV Macro F1** trung bình cao nhất.
- **Refit & Đánh giá cuối:** Huấn luyện lại mô hình từ đầu với cấu hình tốt nhất trên **toàn bộ tập train**, kiểm tra trên validation (2.000 mẫu) và đánh giá trên tập **test chính thức (12.284 mẫu)**.
- **Lưu trữ tách riêng:** Toàn bộ kết quả lưu tại `results/04_model_selection_cv/`, không ghi đè `results/04_model_selection/`.

## Kết quả 3-Fold CV và mức cải thiện so với Stage 3 (Frozen)

Cả 3 mô hình đều đạt CV Macro F1 cao nhất ở cấu hình **`lr=3e-5, epochs=2, batch_size=32`** (`cfg_3`):

| Mô hình | Stage 3 Frozen (Val Macro F1) | Stage 4 CV Macro F1 (3-fold) | Stage 4 Refit (Val Macro F1) | Cải thiện vs Frozen |
|---|---:|---:|---:|---:|
| **Twitter-RoBERTa 2022-154M** | 0,6906 | **0,7386** (±0,0015) | **0,7357** | **+4,51 điểm %** |
| **Twitter-RoBERTa Base** | 0,6822 | 0,7373 (±0,0024) | 0,7350 | **+5,28 điểm %** |
| **BERT Base Uncased** | 0,6540 | 0,7193 (±0,0045) | 0,7264 | **+7,25 điểm %** |

Chi tiết toàn bộ 12 lượt thử nghiệm xem tại [search_trials.csv](search_trials.csv).

## Đánh giá cuối trên tập Test chính thức (12.284 tweet)

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| **Twitter-RoBERTa 2022-154M** | **0,7174** | 0,7087 | **0,7375** | **0,7192** | 0,7161 |
| **Twitter-RoBERTa Base** | 0,7169 | 0,7080 | 0,7352 | 0,7183 | 0,7160 |
| **BERT Base Uncased** | 0,6966 | 0,6877 | 0,7056 | 0,6954 | 0,6966 |

- **Mô hình đứng đầu luồng CV:** **Twitter-RoBERTa 2022-154M** (Val Refit Macro F1 = **0,7357**, Test Macro F1 = **0,7192**), nhỉnh hơn rất nhẹ so với `Twitter-RoBERTa Base` (+0,09 điểm % trên test).
- **Ý nghĩa thực nghiệm:** Việc tách rõ **Stage 3 (đóng băng trọng số gốc)** → **Stage 4 (fine-tune toàn mạng + 3-fold CV)** chứng minh fine-tuning giúp tăng **+4,51 đến +7,25 điểm % Macro F1**, đặc biệt giúp `BERT Base Uncased` thích nghi mạnh với ngôn ngữ Twitter.
