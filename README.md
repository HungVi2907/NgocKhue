# Twitter Sentiment Analysis: A Comparative Study of Machine Learning and Transformer-Based Models

Nghiên cứu thực nghiệm so sánh giữa các mô hình **Học máy truyền thống (TF-IDF)** và **Transformer tiền huấn luyện** cho bài toán phân loại cảm xúc 3 nhãn (`Negative`, `Neutral`, `Positive`) trên tweet tiếng Anh, kết hợp tối ưu hóa trên **Modal Cloud GPU (NVIDIA L4)** và đóng gói thành ứng dụng web **Streamlit MVP**.

---

## 1. Tổng quan đề tài

- **Bài toán:** Phân loại văn bản đa lớp có giám sát (`Negative = 0`, `Neutral = 1`, `Positive = 2`).
- **Bộ dữ liệu chính:** **TweetEval – Sentiment** (`cardiffnlp/tweet_eval`, cấu hình `sentiment`, revision `b3a375b`) gồm **59.899 tweet** (45.615 train / 2.000 validation / 12.284 test; sau làm sạch còn 45.582 train).
- **Bộ kiểm thử ngoài benchmark:**
  - `SetFit/tweet_sentiment_extraction` (`test` split, **200 mẫu** cân bằng `67/67/66`, 0 trùng lặp với TweetEval).
  - `datahiveai/Twitter-Conversations-Sentiment-Dataset` (**24 mẫu** năm 2025, `8/8/8`).
- **Các mô hình so sánh:**
  - *Nhóm Học máy truyền thống (TF-IDF):* Multinomial Naive Bayes, Logistic Regression, Linear SVM.
  - *Nhóm Transformer tiền huấn luyện:* `google-bert/bert-base-uncased`, `cardiffnlp/twitter-roberta-base`, `cardiffnlp/twitter-roberta-base-2022-154m`.
- **Metric chính:** **Macro F1-score**, kết hợp Accuracy, Macro Recall, độ trễ suy luận CPU (`p50`/`p95`) và dung lượng mô hình (`MiB`).

---

## 2. Kết quả chính

### 2.1. Hiệu năng trên tập Test chính thức (12.284 tweet) & Chi phí triển khai

| Mô hình / Cấu hình | Phương pháp | Test Accuracy | Test Macro Recall | Test Macro F1 | CPU p95 (ms) | Dung lượng (MiB) |
|---|---|---:|---:|---:|---:|---:|
| **3-Arch Focal Loss Ensemble + Thresh** *(Cao nhất)* | Focal Loss + Soft-Voting (3 models) + Threshold Tuning | **73,69%** | 0,7343 | **0,7349** | ~164,8 *(3x)* | ~1.378,8 |
| **3-Arch 3-Fold CV Ensemble (raw)** | Cross-Arch Soft-Voting (9 models) | 73,05% | 0,7417 | 0,7315 | — | — |
| **Twitter-RoBERTa 2022-154M** *(Đơn cao nhất)* | Focal Loss + Threshold Tuning | 72,49% | 0,7393 | **0,7260** | 56,04 | 480,11 |
| **Twitter-RoBERTa Base** *(Chọn cho MVP)* | Weighted CE + Threshold Tuning | 71,93% | 0,7383 | **0,7219** | **54,52** | 480,11 |
| **BERT Base Uncased** | Focal Loss + Threshold Tuning | 71,25% | 0,7100 | 0,7092 | 54,19 | 418,57 |
| **Logistic Regression** | TF-IDF + 3-Fold CV (`C=2.0, balanced`) | 59,33% | 0,6006 | 0,5906 | **0,66** | 1,64 |
| **Linear SVM** | TF-IDF + 3-Fold CV (`C=0.5, balanced`) | 58,78% | 0,5921 | 0,5824 | 1,07 | **1,63** |
| **Multinomial Naive Bayes** | TF-IDF + 3-Fold CV (`alpha=0.1`) | 57,95% | 0,5632 | 0,5587 | 1,20 | 2,30 |

*(Ghi chú: Mô hình triển khai trong ứng dụng Streamlit MVP là `Twitter-RoBERTa Base` bản chuẩn hóa đã khóa trước kiểm thử, đạt **72,27% Accuracy / 0,7241 Macro F1** trên Test chính thức và **54,52 ms** CPU p95).*

### 2.2. Kiểm thử ngoài benchmark (Ứng dụng Streamlit MVP)
- **`SetFit/tweet_sentiment_extraction` (200 tweet):** Đạt **74,00% Accuracy (148/200)**, **0,7290 Macro F1**, **0,7408 Macro Recall** (Positive 89,39%, Negative 83,58%, Neutral 49,25%), độ trễ CPU trung vị **24,3 ms** (p95: **45,1 ms**).
- **`DataHive` (24 tweet năm 2025):** Đạt **58,33% Accuracy (14/24)**, minh họa tác động của độ lệch miền/thời gian, tiếng lóng mới và câu pha trộn cảm xúc.

---

## 3. Cấu trúc thư mục

```text
project_data_science_application/
├── app/                          # Ứng dụng web Streamlit MVP
│   ├── app.py                    # Giao diện người dùng Streamlit
│   ├── inference.py              # Nạp artifact (kiểm tra SHA-256) và suy luận CPU
│   └── styles.css                # CSS tùy chỉnh giao diện
├── docs/                         # Đề xuất nghiên cứu (Twitter_Sentiment_Analysis_Proposal.md)
├── notebooks/                    # Notebook và script thực nghiệm cho từng giai đoạn
│   ├── 01_data_exploration.ipynb # Khám phá dữ liệu (EDA)
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_baselines.ipynb
│   ├── 04_model_comparison*.ipynb
│   ├── modal_stage3_4.py         # Frozen + Linear Probe & 3-Fold CV trên Modal L4
│   ├── modal_stage4_opt.py       # Tối ưu 3 tầng (Focal/WCE, Ensemble, Threshold) trên Modal L4
│   ├── stage5_prepare_tse.py     # Chuẩn bị 200 mẫu SetFit TSE (0 trùng TweetEval)
│   ├── stage5_practical_demo_tse.py
│   ├── stage6_generate_figures.py
│   ├── stage6_md_to_docx.py
│   └── stage6_polish_docx_inplace.py
├── report/                       # Báo cáo hoàn chỉnh (Markdown & Word DOCX)
│   ├── bao_cao_day_du.md
│   └── Bao_cao_Khoa_hoc_du_lieu_ung_dung.docx
├── results/                      # Bảng CSV, ma trận nhầm lẫn, biểu đồ PNG và findings
│   ├── 01_eda/
│   ├── 02_preprocessing/
│   ├── 03_baselines/ & 03_baselines_frozen/
│   ├── 04_model_selection/, 04_model_selection_cv/ & 04_model_selection_opt/
│   ├── 05_practical_demo/ & 05_practical_demo/tse_200/
│   └── report_figures/
└── requirements.txt
```

> **Lưu ý `.gitignore`:** Các thư mục dung lượng lớn hoặc tải về cục bộ (`/data/raw/`, `/data/processed/`, `/artifacts/`, `/.cache/`, `.venv/`) được loại trừ khỏi Git.

---

## 4. Cài đặt môi trường

Yêu cầu **Python 3.10+**. Từ thư mục gốc dự án (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install torch
```

*(Tùy chọn: cài thêm `modal` nếu chạy lại thực nghiệm trên Modal Cloud GPU, và `python-docx` nếu xuất lại file Word từ Markdown).*

---

## 5. Hướng dẫn chạy

### 5.1. Khởi chạy ứng dụng web Streamlit MVP (Local)
Đảm bảo đã có artifact mô hình đã chọn trong `artifacts/` và chạy từ thư mục gốc:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py --server.address=127.0.0.1
```

Mở địa chỉ hiển thị trên terminal (mặc định `http://127.0.0.1:8501`), dán một tweet tiếng Anh (tối đa 1.000 ký tự) và bấm **Analyze sentiment** để xem nhãn dự đoán, thời gian suy luận CPU và điểm softmax của 3 lớp.

### 5.2. Tái lập quy trình thực nghiệm

```powershell
# 1. Khám phá dữ liệu & tiền xử lý
.\.venv\Scripts\python.exe notebooks/stage1_eda.py
.\.venv\Scripts\python.exe notebooks/stage2_preprocessing.py

# 2. Huấn luyện & tinh chỉnh local (ML + Transformer)
.\.venv\Scripts\python.exe notebooks/stage3_baselines.py
.\.venv\Scripts\python.exe notebooks/stage3_transformers.py
.\.venv\Scripts\python.exe notebooks/stage4_tuning.py
.\.venv\Scripts\python.exe notebooks/stage4_model_selection.py

# 3. Chạy trên Modal Cloud GPU (cần cấu hình `modal setup` trước)
modal run notebooks/modal_stage3_4.py
modal run notebooks/modal_stage4_opt.py

# 4. Đánh giá 200 mẫu SetFit/tweet_sentiment_extraction qua giao diện Streamlit
.\.venv\Scripts\python.exe notebooks/stage5_prepare_tse.py
.\.venv\Scripts\python.exe notebooks/stage5_practical_demo_tse.py

# 5. Sinh lại biểu đồ báo cáo
.\.venv\Scripts\python.exe notebooks/stage6_generate_figures.py
```

---

## 6. Nguồn dữ liệu, License & Tham khảo

- **TweetEval – Sentiment:** `cardiffnlp/tweet_eval` (`sentiment`), Barbieri et al. (EMNLP 2020) — license trên Hugging Face ghi là `unknown`.
- **Tweet Sentiment Extraction:** `SetFit/tweet_sentiment_extraction` (từ Kaggle / Figure Eight) — license `unknown`.
- **Twitter Conversations Sentiment:** `datahiveai/Twitter-Conversations-Sentiment-Dataset` — license `CC BY-NC 4.0`.
- **Các mô hình tiền huấn luyện:** `google-bert/bert-base-uncased` (Devlin et al., 2019), `cardiffnlp/twitter-roberta-base` (Barbieri et al., 2020), `cardiffnlp/twitter-roberta-base-2022-154m` (Loureiro et al., ACL 2022).
