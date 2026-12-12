# ĐỒ ÁN KHOA HỌC DỮ LIỆU ỨNG DỤNG

## PHÂN TÍCH CẢM XÚC TRÊN TWITTER: NGHIÊN CỨU SO SÁNH CÁC MÔ HÌNH HỌC MÁY TRUYỀN THỐNG VÀ MÔ HÌNH TRANSFORMER

---

## PHẦN ĐẦU

### Trang bìa (Mẫu thông tin)
- **Môn học:** Khoa học dữ liệu ứng dụng
- **Tên đề tài:** Phân tích cảm xúc trên Twitter: Nghiên cứu so sánh các mô hình Học máy truyền thống và mô hình Transformer
- **Bộ dữ liệu chính:** TweetEval – Sentiment (`cardiffnlp/tweet_eval`, cấu hình `sentiment`)
- **Bộ dữ liệu kiểm thử ngoài benchmark:** `SetFit/tweet_sentiment_extraction` (200 mẫu) và `datahiveai/Twitter-Conversations-Sentiment-Dataset` (24 mẫu)

### Mục lục
- **Chương 1.** Giới thiệu đề tài
- **Chương 2.** Khám phá và phân tích dữ liệu *(Câu 1)*
- **Chương 3.** Tiền xử lý dữ liệu và xây dựng mô hình *(Câu 2)*
- **Chương 4.** Thực nghiệm, tối ưu hóa và lựa chọn mô hình *(Câu 3)*
- **Chương 5.** Xây dựng ứng dụng MVP *(Câu 4)*
- **Kết luận và hướng phát triển**
- **Tài liệu tham khảo & Phụ lục**

### Danh mục từ viết tắt
| Từ viết tắt | Diễn giải |
|---|---|
| **BERT** | Bidirectional Encoder Representations from Transformers |
| **BPE** | Byte-Pair Encoding |
| **CPU / GPU** | Central Processing Unit / Graphics Processing Unit |
| **CV** | Cross-Validation (Kiểm chứng chéo) |
| **EDA** | Exploratory Data Analysis (Khám phá dữ liệu) |
| **LR** | Logistic Regression |
| **ML** | Machine Learning (Học máy) |
| **MNB** | Multinomial Naive Bayes |
| **MVP** | Minimum Viable Product (Sản phẩm khả dụng tối thiểu) |
| **NLP** | Natural Language Processing (Xử lý ngôn ngữ tự nhiên) |
| **RoBERTa** | A Robustly Optimized BERT Pretraining Approach |
| **SVM** | Support Vector Machine |
| **TF-IDF** | Term Frequency – Inverse Document Frequency |

### Tóm tắt đồ án
Đồ án thực hiện nghiên cứu thực nghiệm so sánh giữa nhóm mô hình **Học máy truyền thống (TF-IDF kết hợp Multinomial Naive Bayes, Logistic Regression, Linear SVM)** và nhóm **Transformer tiền huấn luyện (BERT Base Uncased, Twitter-RoBERTa Base, Twitter-RoBERTa 2022-154M)** trên bài toán phân loại cảm xúc 3 nhãn (`Negative`, `Neutral`, `Positive`) của bộ dữ liệu **TweetEval – Sentiment** (59.899 tweet tiếng Anh). Quy trình thực nghiệm được tổ chức thành 5 bước liên hoàn: khám phá dữ liệu, làm sạch và chuẩn hóa văn bản, đánh giá mô hình cơ sở (bao gồm đóng băng trọng số gốc kết hợp Linear Probing cho Transformer), tinh chỉnh qua 3-Fold Stratified Cross-Validation kết hợp tối ưu hóa 3 tầng (**Weighted/Focal Loss**, **Soft-Voting Ensemble**, và **Threshold Tuning**), cuối cùng tích hợp mô hình phù hợp nhất vào ứng dụng web **Streamlit MVP** và kiểm thử trên dữ liệu thực tế ngoài benchmark.

Kết quả trên tập kiểm tra chính thức (12.284 tweet) cho thấy nhóm Transformer vượt trội nhóm Học máy truyền thống khoảng **12–14 điểm % Macro F1**. Ở nhóm mô hình đơn tối ưu cuối cùng, **`Twitter-RoBERTa 2022-154M (Focal Loss + Threshold Tuning)`** đạt **0,7260 Macro F1** (**72,49% Accuracy**), trong khi tổ hợp **`3-Arch Focal Loss Ensemble + Threshold Tuning`** đạt hiệu năng cao nhất toàn đồ án với **0,7349 Macro F1** (**73,69% Accuracy**). Xét cân bằng giữa hiệu năng, độ trễ suy luận trên CPU (p95 = **54,52 ms**) và dung lượng lưu trữ (480,11 MiB), **`Twitter-RoBERTa Base`** được lựa chọn để triển khai trong ứng dụng web MVP. Khi kiểm thử trên **200 tweet độc lập** từ `SetFit/tweet_sentiment_extraction`, ứng dụng đạt **74,00% Accuracy** (**0,7290 Macro F1**).

---

## CHƯƠNG 1. GIỚI THIỆU ĐỀ TÀI

### 1.1. Bối cảnh và lý do chọn đề tài
Twitter/X là một trong những nền tảng mạng xã hội có tốc độ lan truyền thông tin nhanh nhất, nơi người dùng liên tục bày tỏ quan điểm về sản phẩm, sự kiện và đời sống xã hội. Tuy nhiên, văn bản tweet tiếng Anh có độ dài ngắn, mang tính hội thoại cao, thường xuyên chứa từ viết tắt, tiếng lóng, hashtag, mention (`@user`), liên kết (`http`) và biểu tượng cảm xúc (emoji) `[1], [2]`. Những đặc trưng này khiến các thuật toán phân loại văn bản truyền thống dựa trên tần suất từ (như Bag-of-Words hay TF-IDF) gặp nhiều hạn chế khi phải nắm bắt ngữ cảnh, phủ định hoặc sắc thái mỉa mai.

Sự phát triển của các mô hình ngôn ngữ tiền huấn luyện theo kiến trúc Transformer — đặc biệt là các mô hình được tiền huấn luyện chuyên biệt trên dữ liệu mạng xã hội như Twitter-RoBERTa `[1], [6]` — mở ra khả năng cải thiện đáng kể độ chính xác phân tích cảm xúc. Tuy vậy, mô hình Transformer đòi hỏi chi phí tính toán và dung lượng lưu trữ lớn hơn nhiều so với mô hình Học máy truyền thống. Do đó, việc thiết kế một thực nghiệm so sánh công bằng trên cùng bộ dữ liệu chuẩn, đồng thời đánh giá cả hiệu năng phân loại lẫn chi phí triển khai thực tế vào ứng dụng web là cần thiết và có giá trị ứng dụng cao.

### 1.2. Mục tiêu và câu hỏi nghiên cứu
Đồ án hướng tới 4 câu hỏi nghiên cứu (Research Questions) xuyên suốt:
- **RQ1:** Các mô hình Học máy truyền thống đạt hiệu năng như thế nào trong bài toán phân loại cảm xúc trên Twitter?
- **RQ2:** Các mô hình Transformer tiền huấn luyện có vượt trội so với Học máy truyền thống trên bộ dữ liệu TweetEval – Sentiment hay không?
- **RQ3:** Mô hình nào đạt sự cân bằng tốt nhất giữa hiệu năng phân loại (**Macro F1**) và hiệu quả tính toán (**độ trễ CPU, dung lượng mô hình**)?
- **RQ4:** Mô hình được chọn được tích hợp vào ứng dụng web MVP như thế nào và hoạt động ra sao trên các tweet thực tế ngoài benchmark?

### 1.3. Đối tượng, phạm vi và quy trình thực hiện
- **Phạm vi thực hiện:** Giải quyết bài toán phân loại văn bản có giám sát đa lớp (*supervised multi-class text classification*) với 3 nhãn (`Negative`, `Neutral`, `Positive`) trên tweet tiếng Anh của bộ **TweetEval – Sentiment**; so sánh 3 thuật toán ML truyền thống (`MNB`, `LR`, `Linear SVM`) và 3 mô hình Transformer (`BERT Base Uncased`, `Twitter-RoBERTa Base`, `Twitter-RoBERTa 2022-154M`); xây dựng ứng dụng MVP bằng Streamlit chạy cục bộ và kiểm thử trên hai tập mẫu ngoài benchmark (`SetFit/tweet_sentiment_extraction` 200 mẫu và `DataHive` 24 mẫu).
- **Ngoài phạm vi:** Không thu thập dữ liệu thời gian thực qua Twitter/X API; không mở rộng sang tiếng Việt hoặc đa ngôn ngữ; không áp dụng các phương pháp giải thích mô hình (SHAP/LIME).

![Quy trình thực nghiệm 5 bước](../results/report_figures/fig1_1_pipeline_overview.png)
*Hình 1.1. Sơ đồ quy trình thực nghiệm 5 bước của đồ án.*

### 1.4. Cấu trúc báo cáo
Phần còn lại của báo cáo gồm 4 chương trọng tâm: **Chương 2** trình bày khám phá và phân tích dữ liệu (Câu 1); **Chương 3** mô tả quy trình tiền xử lý, biểu diễn văn bản và cơ sở lý thuyết của 6 mô hình (Câu 2); **Chương 4** trình bày kết quả thực nghiệm, phương pháp và lý do tinh chỉnh – tối ưu hóa 3 tầng, lựa chọn mô hình và kiểm thử ngoài benchmark (Câu 3); **Chương 5** trình bày kiến trúc, giao diện và kiểm thử ứng dụng Streamlit MVP (Câu 4), tiếp theo là Kết luận, Tài liệu tham khảo và Phụ lục.

---

## CHƯƠNG 2. KHÁM PHÁ VÀ PHÂN TÍCH DỮ LIỆU *(Câu 1)*

### 2.1. Nguồn dữ liệu và cấu trúc bộ TweetEval – Sentiment
Bộ dữ liệu sử dụng là **TweetEval – Sentiment** phát hành bởi Cardiff NLP trên Hugging Face (`cardiffnlp/tweet_eval`, cấu hình `sentiment`) `[1]`, được chuẩn hóa từ benchmark SemEval-2017 Task 4 `[2]`. Mỗi mẫu dữ liệu gồm hai trường:
- `text`: nội dung tweet tiếng Anh.
- `label`: nhãn cảm xúc nguyên thủy gồm 3 giá trị: `0` (**Negative** – tiêu cực), `1` (**Neutral** – trung tính), `2` (**Positive** – tích cực).

Tổng cộng bộ dữ liệu có **59.899 tweet**, được chia sẵn thành 3 tập: **Train** (45.615 mẫu), **Validation** (2.000 mẫu) và **Test** (12.284 mẫu).

### 2.2. Kiểm tra chất lượng dữ liệu
Kết quả kiểm tra chất lượng trên cả 3 tập dữ liệu cho thấy:
- **Tính đầy đủ và hợp lệ:** Cả 3 tập đều có **0 mẫu thiếu văn bản**, **0 mẫu rỗng hoặc chỉ chứa khoảng trắng**, **0 mẫu thiếu nhãn** và **0 mẫu có nhãn ngoài miền `{0, 1, 2}`**.
- **Trùng lặp nội bộ (sau chuẩn hóa khoảng trắng và chữ hoa/thường):** Tập train có **30 dòng trùng nội dung**, tập validation có **0 dòng**, tập test có **4 dòng**.
- **Trùng lặp xuyên tập (Cross-split leakage):** Số mẫu trùng giữa `train–validation`, `train–test` và `validation–test` đều bằng **0**, đảm bảo tính độc lập hoàn toàn giữa huấn luyện và đánh giá.

### 2.3. Thống kê mô tả phân bố nhãn và độ dài văn bản

| Tập dữ liệu | Tổng mẫu | Negative (0) | Neutral (1) | Positive (2) | Độ dài trung vị (ký tự) | Phân vị 95 (ký tự) | Số từ trung vị |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Train** | 45.615 | 7.093 (15,55%) | 20.673 (45,32%) | 17.849 (39,13%) | 113 | 141 | 20 |
| **Validation** | 2.000 | 312 (15,60%) | 869 (43,45%) | 819 (40,95%) | 113 | 141 | 20 |
| **Test** | 12.284 | 3.972 (32,33%) | 5.937 (48,33%) | 2.375 (19,33%) | 95 | 135 | 15 |
| **Tổng** | **59.899** | **11.377** | **27.479** | **21.043** | — | — | — |

![Phân bố nhãn theo split](../results/01_eda/figures/label_distribution.png)
*Hình 2.1. Phân bố số lượng và tỷ lệ 3 nhãn cảm xúc trên các tập train, validation và test.*

![Phân bố độ dài tweet](../results/01_eda/figures/tweet_length_distribution.png)
*Hình 2.2. Phân bố độ dài tweet (theo ký tự và số từ) trên các tập dữ liệu.*

### 2.4. Phân tích đặc trưng ngôn ngữ tweet và hiện tượng mất cân bằng lớp
Qua thống kê các mẫu nhận diện văn bản:
- **Dấu câu:** Xuất hiện ở khoảng **95,45% – 96,23%** số tweet trên cả 3 tập.
- **Mention (`@user`):** Chiếm **29,35%** ở train, **31,00%** ở validation và tăng lên **40,53%** ở test.
- **Hashtag (`#...`):** Chiếm **18,64%** ở train, **17,55%** ở validation và **38,93%** ở test.
- **Emoji và URL:** Tập test có tỷ lệ emoji (**6,59%**) và dấu hiệu URL (**1,38%**) cao hơn đáng kể so với train/validation.
- **Mất cân bằng lớp và dịch chuyển phân bố:** Trong tập train và validation, lớp **Negative là lớp thiểu số** (chỉ ~**15,55%**), còn `Neutral` (~45%) và `Positive` (~39–41%) chiếm đa số. Tuy nhiên trên tập test, tỷ lệ `Negative` tăng hơn gấp đôi lên **32,33%**, trong khi `Positive` giảm còn **19,33%**. Sự dịch chuyển phân bố này khiến việc tối ưu chỉ số Accuracy trở nên thiếu tin cậy nếu mô hình bỏ sót lớp `Negative`.

### 2.5. Kết luận chương và định hướng tiền xử lý
Từ kết quả khám phá dữ liệu, đồ án xác định 3 định hướng tiền xử lý: (1) loại bỏ các bản ghi trùng lặp và mâu thuẫn nhãn trong tập train nhưng giữ nguyên tập test chính thức; (2) chuẩn hóa các thực thể mạng xã hội (`@user`, `http`) nhưng **giữ nguyên hashtag, emoji, dấu câu và từ phủ định** để bảo toàn tín hiệu cảm xúc; (3) sử dụng **Macro F1** làm thước đo chính và áp dụng cơ chế trọng số lớp trong bước tinh chỉnh.

---

## CHƯƠNG 3. TIỀN XỬ LÝ DỮ LIỆU VÀ XÂY DỰNG MÔ HÌNH *(Câu 2)*

### 3.1. Quy trình làm sạch và chuẩn hóa văn bản
Quy trình tiền xử lý chuẩn hóa toàn bộ văn bản tweet theo 4 quy tắc nhất quán cho mọi mô hình:
1. **Gộp khoảng trắng:** Loại bỏ khoảng trắng dư thừa ở hai đầu và chuẩn hóa khoảng trắng liên tiếp thành một dấu cách.
2. **Ẩn danh hóa liên kết và tài khoản:** Thay mọi URL bằng token `http` (giữ nguyên dấu câu kết câu phía sau) và thay mọi mention `@username` bằng `@user` theo chuẩn đầu vào của Twitter-RoBERTa `[1], [6]`.
3. **Bảo toàn tín hiệu cảm xúc:** Giữ nguyên hashtag, emoji, dấu câu và các từ phủ định (`not`, `never`, `no`, `n't`). Không xóa stopwords hoặc stemming mặc định vì dễ làm mất sắc thái phủ định.
4. **Kiểm soát trùng lặp và rò rỉ dữ liệu:** Trong tập train, loại bỏ **33 mẫu** gồm **27 dòng lặp cùng nhãn** và **6 dòng thuộc nhóm có nhãn mâu thuẫn**, đưa tập train từ 45.615 xuống còn **45.582 mẫu** (`Negative`: 7.091 — 15,56%; `Neutral`: 20.663 — 45,33%; `Positive`: 17.828 — 39,11%). Tập validation (2.000 mẫu) và tập test chính thức (12.284 mẫu) giữ nguyên số lượng; hàm chuẩn hóa văn bản được áp dụng động cho 1.337 dòng test có chứa liên kết/mention/khoảng trắng thừa khi suy luận.

![Thay đổi số mẫu trước và sau tiền xử lý](../results/02_preprocessing/figures/sample_changes.png)
*Hình 3.1. Số lượng mẫu trước và sau khi làm sạch trên 3 tập dữ liệu.*

### 3.2. Chiến lược xử lý mất cân bằng lớp
Để tránh làm biến dạng phân bố tự nhiên hoặc tạo dữ liệu giả thiếu kiểm soát (như SMOTE trên không gian TF-IDF thưa nhiều chiều), đồ án **giữ nguyên phân bố gốc ở bước tiền xử lý** và xử lý mất cân bằng trực tiếp ở **tầng thuật toán**:
- Với **Logistic Regression** và **Linear SVM**: áp dụng `class_weight='balanced'`.
- Với **Multinomial Naive Bayes**: tinh chỉnh hệ số làm mịn `alpha` (`0.1, 0.5, 1.0`).
- Với **Transformer**: áp dụng **Weighted Cross-Entropy** và **Focal Loss** ($\gamma = 2.0$) sử dụng vector trọng số nghịch đảo tần suất $w_c = \frac{N}{3 \times N_c}$ kết hợp **Threshold Tuning** trên validation `[15]`.

### 3.3. Biểu diễn văn bản
- **Nhóm Học máy truyền thống:** Sử dụng **TF-IDF** (*Term Frequency – Inverse Document Frequency*) `[14]` đặt bên trong `Pipeline` của `scikit-learn` `[12]` (chỉ `fit` trên tập train hoặc fold huấn luyện để tránh rò rỉ dữ liệu) với `ngram_range=(1, 2)`, `max_features=50.000`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`.
- **Nhóm Transformer:** Sử dụng tokenizer tương ứng của từng mô hình với độ dài tối đa `max_length = 128` token: **WordPiece** (chuyển chữ thường – uncased, từ điển 30.522 token) cho BERT `[4]` và **Byte-level BPE** (giữ phân biệt chữ hoa/thường – cased, từ điển 50.265 token) cho Twitter-RoBERTa `[5], [6]`.

### 3.4. Các mô hình phân loại được xây dựng

#### 3.4.1. Nhóm Học máy truyền thống
1. **Multinomial Naive Bayes (MNB)** `[7]`**:**
   - *Nguyên lý:* Mô hình phân loại xác suất sinh dựa trên định lý Bayes với giả định các đặc trưng (từ/n-gram) độc lập có điều kiện khi biết nhãn lớp $c$: $\hat{y} = \arg\max_c P(c) \prod_{i=1}^{V} P(w_i \mid c)^{x_i}$, trong đó $P(w_i \mid c)$ được ước lượng theo phân phối đa thức có hệ số làm mịn Laplace/Lidstone $\alpha$.
   - *Đặc tính:* Cực nhẹ, tốc độ huấn luyện và suy luận rất nhanh, trả về trực tiếp xác suất hậu nghiệm. Tuy nhiên, giả định độc lập từ không nắm bắt được ngữ cảnh phụ thuộc xa và mô hình rất nhạy cảm với mất cân bằng lớp khi $\alpha$ lớn (tiên nghiệm ưu tiên lớp đa số).
2. **Logistic Regression (LR)** `[8], [9], [12]`**:**
   - *Nguyên lý:* Mô hình phân biệt tuyến tính (log-linear) tối ưu trực tiếp hàm mất mát Cross-Entropy đa lớp (hồi quy softmax): $P(y = c \mid x) = \frac{\exp(w_c^\top x + b_c)}{\sum_{k=1}^{3} \exp(w_k^\top x + b_k)}$, kết hợp chuẩn hóa L2 với hệ số nghịch đảo $C$ và thuật toán tối ưu `lbfgs`.
   - *Đặc tính:* Là baseline tuyến tính mạnh và ổn định cho phân loại văn bản, cho xác suất đầu ra tin cậy và hỗ trợ `class_weight='balanced'` để bù trừ cho lớp `Negative` ít mẫu. Hạn chế chính là ranh giới tuyến tính trên biểu diễn túi từ (bag-of-n-grams), khó xử lý câu mỉa mai hoặc phủ định phức tạp.
3. **Linear Support Vector Machine (Linear SVM)** `[10], [11], [13]`**:**
   - *Nguyên lý:* Tìm siêu phẳng phân tách các lớp sao cho biên phân cách (margin) giữa các lớp là lớn nhất, tối ưu hóa hàm mất mát `squared_hinge` cùng tham số điều chuẩn $C$ kiểm soát mức phạt sai số.
   - *Đặc tính:* Được chứng minh đặc biệt hiệu quả trong không gian đặc trưng văn bản thưa và rất nhiều chiều như TF-IDF (50.000 chiều) `[11]`, dung lượng nhỏ và suy luận nhanh. Tuy nhiên, `LinearSVC` chỉ trả về giá trị quyết định (*decision score*) chứ không cung cấp xác suất hiệu chuẩn mặc định.

#### 3.4.2. Nhóm Transformer tiền huấn luyện
4. **BERT Base Uncased (`google-bert/bert-base-uncased`)** `[3], [4]`**:**
   - *Kiến trúc và tiền huấn luyện:* Gồm 12 tầng Transformer Encoder, kích thước ẩn $H=768$, 12 đầu chú ý (*self-attention heads*), tổng ~110 triệu tham số. Mô hình sử dụng cơ chế Self-Attention hai chiều `[3]` và được tiền huấn luyện trên kho văn bản tiếng Anh chuẩn mực (Wikipedia + BookCorpus, ~3,3 tỷ từ) qua hai tác vụ Masked Language Modeling (MLM) và Next Sentence Prediction (NSP) `[4]`.
   - *Vai trò:* Đại diện cho mô hình Transformer ngôn ngữ tổng quát, dùng để đối chứng lợi ích của tiền huấn luyện chuyên miền Twitter. Hạn chế là tokenizer *uncased* (bỏ phân biệt chữ hoa/thường) và ít tiếp xúc với tiếng lóng mạng xã hội.
5. **Twitter-RoBERTa Base (`cardiffnlp/twitter-roberta-base`)** `[1], [5]`**:**
   - *Kiến trúc và tiền huấn luyện:* Xây dựng trên kiến trúc RoBERTa (12 tầng Encoder, ~125 triệu tham số) cải tiến từ BERT bằng cách loại bỏ tác vụ NSP, sử dụng che mặt nạ động (*dynamic masking*) và huấn luyện lâu hơn với batch lớn `[5]`. Phiên bản của Cardiff NLP được tiền huấn luyện chuyên biệt trên **~58 triệu tweet tiếng Anh** (giai đoạn 2018–2019), dùng Byte-level BPE giữ phân biệt chữ hoa/thường `[1]`.
   - *Vai trò:* Đại diện Transformer chuyên miền Twitter, nắm bắt tốt từ viết tắt, emoji, hashtag và sắc thái nhấn mạnh bằng chữ in hoa.
6. **Twitter-RoBERTa 2022-154M (`cardiffnlp/twitter-roberta-base-2022-154m`)** `[6]`**:**
   - *Kiến trúc và tiền huấn luyện:* Giữ nguyên kiến trúc và kích thước (~125 triệu tham số) của Twitter-RoBERTa Base, nhưng được tiền huấn luyện theo trục thời gian (*diachronic pretraining* – TimeLMs) trên kho dữ liệu lớn hơn gấp ~2,6 lần gồm **~154 triệu tweet** cập nhật đến hết năm 2022 `[6]`.
   - *Vai trò:* Kiểm chứng xem việc mở rộng quy mô và cập nhật thời sự dữ liệu tiền huấn luyện có giúp nâng cao khả năng tổng quát hóa và độ ổn định khi tinh chỉnh trên TweetEval hay không.

### 3.5. Hệ thống chỉ số đánh giá
- **Metric chính:** **Macro F1-score** (trung bình cộng F1 của cả 3 lớp, đặt trọng số ngang nhau cho lớp thiểu số `Negative` và hai lớp còn lại).
- **Các metric bổ sung:** Accuracy, Macro Recall (chỉ số chính thức của bài báo TweetEval `[1]`), Precision/Recall/F1 theo từng lớp, Ma trận nhầm lẫn 3×3, **độ trễ suy luận trên CPU** (mean, p50, p95 với `batch_size=1`, 4 luồng, tách riêng thời gian nạp model) và **dung lượng mô hình (MiB)**.

---

## CHƯƠNG 4. THỰC NGHIỆM, TỐI ƯU HÓA VÀ LỰA CHỌN MÔ HÌNH *(Câu 3)*

### 4.1. Thiết lập môi trường thực nghiệm
Toàn bộ thí nghiệm cố định `random_seed = 42` và thực hiện trên hai môi trường:
- **Máy cá nhân (Local):** CPU Intel (4 luồng cho đo độ trễ đồng nhất), GPU **NVIDIA GeForce RTX 3050 Laptop** cho nhóm ML truyền thống, đo độ trễ CPU và chạy ứng dụng Streamlit MVP (`transformers 4.57.6`, `scikit-learn 1.9.1`).
- **Đám mây Modal (Cloud GPU):** GPU **NVIDIA L4 (24 GB VRAM)** với độ chính xác hỗn hợp `bfloat16` cho toàn bộ các thí nghiệm đánh giá mô hình cơ sở đóng băng, tinh chỉnh 3-Fold Cross-Validation và tối ưu hóa 3 tầng của nhóm Transformer.

### 4.2. Kết quả mô hình cơ sở (Chưa tinh chỉnh / Trọng số gốc)
Để đánh giá điểm xuất phát thực sự trước khi tinh chỉnh, 3 mô hình Học máy truyền thống được huấn luyện với cấu hình mặc định, còn 3 mô hình Transformer được **đóng băng toàn bộ trọng số gốc** (*frozen backbone*), trích xuất vector biểu diễn bằng *mean-pooling* trên tầng cuối rồi chỉ huấn luyện một lớp phân loại tuyến tính `StandardScaler + LogisticRegression` ở đầu ra (**Linear Probing**) trên tập train (45.582 mẫu).

| Mô hình | Phương pháp cơ sở | Accuracy (Val) | Macro Precision (Val) | Macro Recall (Val) | Macro F1 (Val) | Thời gian (s) | Dung lượng (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Twitter-RoBERTa 2022-154M** | Frozen Backbone + Linear Probe | **0,7105** | **0,6980** | **0,6856** | **0,6906** | 48,03 | 480,11 |
| **Twitter-RoBERTa Base** | Frozen Backbone + Linear Probe | 0,7010 | 0,6896 | 0,6768 | 0,6822 | 33,15 | 480,11 |
| **BERT Base Uncased** | Frozen Backbone + Linear Probe | 0,6800 | 0,6639 | 0,6473 | 0,6540 | 34,41 | 418,57 |
| **Linear SVM** | TF-IDF Baseline (`C=1.0`) | 0,6645 | 0,6449 | 0,6265 | 0,6340 | 4,88 | 1,63 |
| **Logistic Regression** | TF-IDF Baseline (`C=1.0`) | 0,6800 | 0,6723 | 0,6153 | 0,6309 | 7,30 | 1,64 |
| **Multinomial Naive Bayes** | TF-IDF Baseline (`alpha=1.0`) | 0,6270 | 0,6637 | 0,5066 | 0,4867 | 3,76 | 2,30 |

**Nhận xét:** Ngay cả khi **đóng băng hoàn toàn trọng số gốc**, hai mô hình tiền huấn luyện theo miền Twitter (`0,6906` và `0,6822` Macro F1) đã vượt nhóm Học máy truyền thống; riêng `MNB` mặc định bị sụt nặng ở lớp `Negative` (Recall chỉ **5,77%** trên validation) do tiên nghiệm lớp lệch.

### 4.3. Phương pháp tinh chỉnh và tối ưu hóa mô hình

#### 4.3.1. Tinh chỉnh 3-Fold Stratified CV cho nhóm Học máy truyền thống
- **Lý do tinh chỉnh:** Với cấu hình mặc định, cả 3 mô hình ML đều bỏ sót lớp thiểu số `Negative` (Recall của MNB chỉ 5,77%, LR 37,50%, SVM 48,40%) vì tập train lệch lớp mạnh. Cần điều chỉnh mức độ điều chuẩn, làm mịn xác suất và trọng số lớp để tối đa hóa **Macro F1**.
- **Phương pháp thực hiện:** Sử dụng `GridSearchCV` với **3-Fold `StratifiedKFold`** trên tập train (scoring = `f1_macro`), thử nghiệm `ngram_range` (`(1,1)` vs `(1,2)`), hệ số `alpha` cho MNB, tham số `C` và `class_weight='balanced'` cho LR và Linear SVM.
- **Kết quả đạt được trên Validation (2.000 mẫu):**
  - **Multinomial Naive Bayes:** Giảm `alpha` từ `1.0` → **`0.1`** giúp Macro F1 tăng mạnh **+11,40 điểm %** (`0,4867` → **`0,6007`**).
  - **Logistic Regression:** Chọn `C=2.0, class_weight='balanced'`, tăng **+1,45 điểm %** (`0,6309` → **`0,6454`**).
  - **Linear SVM:** Chọn `C=0.5, class_weight='balanced'`, tăng **+1,85 điểm %** (`0,6340` → **`0,6525`**).

#### 4.3.2. Fine-tuning toàn mạng kết hợp 3-Fold Stratified CV cho nhóm Transformer
- **Lý do tinh chỉnh:** Đóng băng trọng số gốc chỉ tận dụng được đặc trưng tổng quát của tác vụ MLM, chưa điều chỉnh các tầng biểu diễn sâu cho ranh giới cảm xúc 3 lớp trên TweetEval. Đồng thời, cần kiểm chứng độ ổn định của các siêu tham số (`learning_rate`, `epochs`) qua nhiều phân vùng dữ liệu thay vì chỉ dựa vào một lần chia đơn lẻ.
- **Phương pháp thực hiện:** Mở khóa toàn bộ trọng số Transformer và fine-tune bằng bộ tối ưu `AdamW` (`weight_decay=0.01`, `warmup_ratio=0.06`, linear scheduler). Tiến hành **3-Fold `StratifiedKFold`** trên tập train với 4 cấu hình (`batch_size=32`): `(2e-5, 1 ep)`, `(2e-5, 2 ep)`, `(3e-5, 2 ep)`, `(1e-5, 2 ep)`, sau đó huấn luyện lại (*refit*) trên 100% tập train với cấu hình có CV Macro F1 cao nhất.
- **Kết quả:** Cả 3 mô hình đều đạt CV Macro F1 cao nhất và ổn định nhất ở **`cfg_3` (`lr=3e-5, epochs=2`)** (`Twitter-RoBERTa 2022-154M`: **0,7386 ± 0,0015**; `Twitter-RoBERTa Base`: **0,7373 ± 0,0024**; `BERT Base Uncased`: **0,7193 ± 0,0045**). So với mốc cơ sở đóng băng trên validation, fine-tuning giúp tăng **+4,51 đến +7,25 điểm %** (`BERT`: 0,6540 → **0,7264**; `Twitter-RoBERTa Base`: 0,6822 → **0,7350**; `Twitter-RoBERTa 2022-154M`: 0,6906 → **0,7357**).

![Kết quả 3-Fold CV theo 4 cấu hình](../results/report_figures/fig4_3_cv_search_trials.png)
*Hình 4.1. Kết quả 3-Fold Stratified CV (trung bình ± độ lệch chuẩn) của 4 cấu hình siêu tham số.*

#### 4.3.3. Tối ưu hóa nâng cao 3 tầng: Weighted/Focal Loss, Soft-Voting Ensemble và Threshold Tuning
- **Lý do tối ưu hóa tiếp:** Khi chuyển sang đánh giá trên tập test (12.284 mẫu — nơi tỷ lệ `Negative` tăng gấp đôi lên 32,33% và ranh giới `Neutral` dễ nhầm lẫn), việc fine-tune đơn thuần với Cross-Entropy đồng đều và `batch_size=32` chỉ đạt `0,6954 – 0,7192` Test Macro F1. Đồ án triển khai 3 kỹ thuật bổ trợ trên cấu hình nền `batch_size=16, lr=2e-5, epochs=1` nhằm giải quyết triệt để 3 điểm nghẽn:
  1. **Weighted Cross-Entropy & Focal Loss (Xử lý mất cân bằng & ca khó khi huấn luyện):** Áp dụng trọng số lớp nghịch đảo tần suất $w_c = \frac{N}{3 \times N_c}$ và hàm **Focal Loss** `[15]` với $\gamma = 2.0$:
     $$\mathcal{L}_{\text{FL}} = -\alpha_{y} (1 - p_{y})^{\gamma} \log(p_{y})$$
     nhằm phạt nặng hơn các mẫu dễ bị đoán sai ở lớp thiểu số và vùng biên.
  2. **Soft-Voting Ensemble (Giảm phương sai dự đoán):** Trung bình cộng phân phối xác suất softmax từ nhiều mô hình thành phần: $\bar{p}(y \mid x) = \frac{1}{M} \sum_{m=1}^{M} p_m(y \mid x)$, bao gồm **Ensemble 3-Fold CV** cùng kiến trúc (3 mô hình/kiến trúc) và **Ensemble đa kiến trúc** (3 đến 9 mô hình).
  3. **Threshold / Class-Prior Tuning (Tối ưu hậu xử lý theo Macro F1):** Thay vì chọn nhãn mặc định $\arg\max_c p(c \mid x)$, tối ưu bộ hệ số nhân $(w_{\text{neg}}, 1.0, w_{\text{pos}})$ trên tập **validation (2.000 mẫu)** để cực đại hóa trực tiếp **Macro F1**: $\hat{y} = \arg\max_c \big(w_c \cdot p(c \mid x)\big)$, sau đó giữ cố định bộ hệ số này khi đánh giá trên tập test (hoàn toàn không rò rỉ dữ liệu test).

![Tiến trình hiệu năng Transformer](../results/report_figures/fig4_4_stage3_to_stage4_progression.png)
*Hình 4.2. Tiến trình cải thiện Macro F1 từ mô hình cơ sở đóng băng → tinh chỉnh 3-Fold CV → tối ưu đơn cuối cùng & đỉnh Ensemble.*

![Tác động của Threshold Tuning](../results/report_figures/fig4_5_threshold_tuning_impact.png)
*Hình 4.3. Tác động của Threshold Tuning trên Test Macro F1 (tăng mạnh +2,00 đến +3,01 điểm % ở nhóm Focal/Weighted CE).*

**Phát hiện quan trọng từ tối ưu hóa 3 tầng:**
- Dùng riêng **Weighted CE / Focal Loss** đẩy Recall lớp `Negative` trên test lên **88,3% – 91,1%**, nhưng nếu giữ ngưỡng mặc định `argmax` sẽ dự đoán thừa `Negative` làm giảm Recall `Neutral` xuống ~49–53%.
- Khi kết hợp **Focal Loss / Weighted CE + Threshold Tuning** (hạ hệ số `Negative` xuống `0,44–0,65` trên validation), mô hình giữ được biên phân tách sắc nét của Focal Loss đồng thời cân bằng lại ranh giới `Neutral`: Test Macro F1 tăng vọt **+2,00 đến +3,01 điểm %**! Nhờ đó, mô hình đơn **`Twitter-RoBERTa 2022-154M (Focal + Thresh)`** đạt **0,7260**, và tổ hợp **`3-Arch Focal Loss Ensemble + Thresh`** đạt đỉnh **0,7349 Macro F1** (**73,69% Accuracy**).

### 4.4. So sánh toàn diện trên tập Test chính thức và phân tích Confusion Matrix
Bảng tổng hợp kết quả cuối cùng (lấy kết quả tối ưu mới nhất của từng mô hình đơn và các cấu hình Ensemble tiêu biểu) trên **12.284 tweet** tập test chính thức:

| Mô hình / Cấu hình | Phương pháp tối ưu cuối cùng | Số mô hình | Test Accuracy | Test Macro Recall | Test Macro F1 |
|---|---|---:|---:|---:|---:|
| **3-Arch Focal Loss Ensemble + Thresh** *(Cao nhất)* | Focal Loss + Soft-Voting + Threshold Tuning | 3 | **0,7369** | 0,7343 | **0,7349** |
| **3-Arch 3-Fold CV Ensemble (raw)** | Cross-Arch 3-Fold Soft-Voting | 9 | 0,7305 | 0,7417 | 0,7315 |
| **Twitter-RoBERTa 2022-154M (`CV3`, raw)** | 3-Fold CV Soft-Voting | 3 | 0,7282 | **0,7421** | 0,7296 |
| **Twitter-RoBERTa Base (`CV3`, raw)** | 3-Fold CV Soft-Voting | 3 | 0,7245 | 0,7400 | 0,7267 |
| **Twitter-RoBERTa 2022-154M** *(Đơn cao nhất)* | Focal Loss + Threshold Tuning (`0.65/1.00/0.86`) | 1 | 0,7249 | 0,7393 | **0,7260** |
| **Twitter-RoBERTa Base** *(Chọn cho MVP)* | Weighted CE + Threshold Tuning (`0.44/1.00/0.75`) | 1 | 0,7193 | 0,7383 | **0,7219** |
| **BERT Base Uncased** | Focal Loss + Threshold Tuning (`0.65/1.00/0.84`) | 1 | 0,7125 | 0,7100 | 0,7092 |
| **Logistic Regression** | TF-IDF + 3-Fold CV (`C=2.0, balanced`) | 1 | 0,5933 | 0,6006 | 0,5906 |
| **Linear SVM** | TF-IDF + 3-Fold CV (`C=0.5, balanced`) | 1 | 0,5878 | 0,5921 | 0,5824 |
| **Multinomial Naive Bayes** | TF-IDF + 3-Fold CV (`alpha=0.1`) | 1 | 0,5795 | 0,5632 | 0,5587 |

![Ma trận nhầm lẫn tập test các mô hình đơn](../results/04_model_selection/extension_2022/figures/test_confusion.png)
*Hình 4.4. Ma trận nhầm lẫn trên tập test chính thức của 6 mô hình đơn.*

![Ma trận nhầm lẫn 3-Arch Focal Ensemble + Thresh](../results/report_figures/fig4_7_best_ensemble_confusion.png)
*Hình 4.5. Ma trận nhầm lẫn trên tập test của cấu hình cao nhất `3-Arch Focal Loss Ensemble + Thresh`.*

**Phân tích lỗi từ Confusion Matrix:**
- Nhóm Transformer nhận diện rất mạnh lớp `Negative` và `Positive`, vượt trội nhóm Học máy truyền thống ở mọi lớp (đặc biệt `Logistic Regression` chỉ đạt 59,06% Macro F1 do nhầm lẫn lớn giữa `Neutral` và hai lớp cảm xúc).
- Điểm nghẽn chung vẫn nằm ở **ranh giới giữa lớp `Neutral` với `Negative` và `Positive`**. Cấu hình `3-Arch Focal Ensemble + Thresh` khắc phục tốt nhất lỗi này nhờ cân chỉnh hệ số `(0.62, 1.00, 0.79)`, nâng Accuracy tổng thể lên **73,69%**.

### 4.5. Phân tích đánh đổi hiệu năng – chi phí triển khai và lựa chọn mô hình cho MVP
Đo độ trễ suy luận trên cùng CPU (4 luồng, `batch_size=1`, 240 lượt đo sau 20 lượt warm-up, gồm chuẩn hóa văn bản, trích xuất đặc trưng/token hóa và suy luận):

| Mô hình | Độ trễ p50 (ms) | Độ trễ p95 (ms) | Thời gian nạp (ms) | Dung lượng (MiB) | Test Macro F1 |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** (Tuned) | **0,45** | **0,66** | 175,73 | 1,64 | 0,5906 |
| **Linear SVM** (Tuned) | 0,50 | 1,07 | 162,57 | **1,63** | 0,5824 |
| **Multinomial Naive Bayes** (Tuned) | 0,92 | 1,20 | 302,20 | 2,30 | 0,5587 |
| **BERT Base Uncased** (Focal + Thresh) | 33,61 | **54,19** | 208,20 | 418,57 | 0,7092 |
| **Twitter-RoBERTa Base** *(MVP)* | 33,47 | **54,52** | 176,82 | 480,11 | 0,7219 |
| **Twitter-RoBERTa 2022-154M** (Focal + Thresh) | 31,20 | 56,04 | 107,52 | 480,11 | 0,7260 |
| **3-Arch Focal Ensemble + Thresh** *(ước tính 3x)* | ~98,3 | ~164,8 | ~492,5 | ~1.378,8 | **0,7349** |

![Độ trễ CPU p50 và p95](../results/04_model_selection/extension_2022/figures/cpu_latency.png)
*Hình 4.6. Độ trễ p50 và p95 trên CPU của 6 mô hình đơn.*

![Đánh đổi F1 - Độ trễ - Dung lượng](../results/report_figures/fig4_9_tradeoff_f1_latency_size.png)
*Hình 4.7. Biểu đồ đánh đổi giữa Test Macro F1, độ trễ CPU p95 (thang log) và dung lượng mô hình (MiB).*

**Quyết định lựa chọn mô hình cho MVP (trả lời RQ3):**
- Nhóm ML truyền thống rất nhanh (~1 ms) nhưng Macro F1 chỉ đạt ~0,56–0,59, chưa đủ độ tin cậy cho ứng dụng thực tế.
- Tổ hợp `3-Arch Focal Ensemble + Thresh` đạt điểm cao nhất (`0,7349`), nhưng tiêu tốn bộ nhớ và độ trễ CPU gấp ~3 lần (~1,38 GiB, ~165 ms p95) so với một mô hình đơn.
- Dựa trên quy tắc lựa chọn ưu tiên mô hình đơn nằm trong nhóm hiệu năng cao nhất nhưng có độ trễ CPU p95 thấp hơn và đã được đóng gói sẵn, **`Twitter-RoBERTa Base`** (đạt **72,27% Accuracy / 0,7241 Macro F1** ở cấu hình đóng gói chuẩn trên tập test và `54,52 ms` CPU p95) được chọn để tích hợp vào ứng dụng Streamlit MVP.

### 4.6. Kiểm thử trên dữ liệu thực tế ngoài benchmark và phân tích lỗi

#### 4.6.1. Đánh giá trên 200 tweet `SetFit/tweet_sentiment_extraction`
Bộ mẫu gồm **200 tweet tiếng Anh** `[18]` theo tỷ lệ **67 Negative / 67 Neutral / 66 Positive**, đã kiểm tra **0 mẫu trùng lặp** với cả 3 tập của TweetEval. Kết quả chạy qua đúng giao diện ứng dụng Streamlit:
- **Accuracy:** **74,00% (148/200)** · **Macro F1:** **0,7290** · **Macro Recall:** **0,7408**
- **Theo từng lớp:** `Positive` đạt **89,39%** (59/66, F1 = 0,8138), `Negative` đạt **83,58%** (56/67, F1 = 0,7943), `Neutral` đạt **49,25%** (33/67, F1 = 0,5789).
- **Độ trễ CPU thực tế trên giao diện:** trung vị **24,3 ms**, p95 = **45,1 ms** (thời gian nạp mô hình: **525,2 ms**).

![Đúng sai theo nhãn trên 200 tweet TSE](../results/05_practical_demo/tse_200/figures/practical_correctness.png)
*Hình 4.8a. Số lượng dự đoán đúng và sai theo nhãn trên 200 tweet `SetFit/tweet_sentiment_extraction`.*

![Ma trận nhầm lẫn trên 200 tweet TSE](../results/report_figures/fig4_11_tse200_confusion.png)
*Hình 4.8b. Ma trận nhầm lẫn trên 200 tweet `SetFit/tweet_sentiment_extraction`.*

#### 4.6.2. Đối chứng trên 24 tweet `DataHive` và phân tích các ca dự đoán sai
Khi đối chứng trên 24 tweet mới năm 2025 từ `DataHive` `[19]` (8 mẫu/nhãn), tỷ lệ đúng đạt **14/24 (58,33%)** (`Neutral`: 75,0%, `Positive`: 62,5%, `Negative`: 37,5%).

![Đối chiếu hiệu năng trên 3 miền dữ liệu](../results/report_figures/fig4_13_three_domains_comparison.png)
*Hình 4.9. So sánh tỷ lệ đúng tổng thể và Recall từng lớp của `Twitter-RoBERTa Base` trên 3 miền kiểm thử.*

**Phân tích nguyên nhân các ca sai điển hình:**
1. **Độ lệch miền & thời gian (Temporal/Domain Shift):** Bộ `DataHive` gồm các tweet năm 2025 dài, nhiều vế, chứa thuật ngữ và tiếng lóng mới (crypto, AI) nên lệch đáng kể so với phân bố TweetEval; trong khi `SetFit TSE` có văn phong và độ dài tương đồng TweetEval nên đạt tới **74,00% Accuracy**.
2. **Tiếng lóng đảo nghĩa:** Mẫu *"banner on dex is fucking sick"* (nhãn `Positive`) bị đoán nhầm thành `Negative` (92,8% softmax) do mô hình diễn giải nghĩa đen tiêu cực của `"fucking"` và `"sick"`.
3. **Cảm xúc pha trộn / nhiều vế:** Các tweet vừa khen vừa phàn nàn ở hai vế khác nhau dễ bị mô hình trung bình hóa thành `Neutral` (58,7%) hoặc bám theo vế cuối để đoán `Positive` (83,0%).
4. **Ranh giới lớp `Neutral` và nhiễu gán nhãn nguồn:** Trên 200 mẫu `SetFit TSE`, 34/67 mẫu `Neutral` bị đoán chia đều sang `Negative` (17) và `Positive` (17) — ví dụ câu *"__ Thanks. It\`s SO annoying!"* có sắc thái bực bội rõ nhưng nguồn TSE gán `Neutral` trong khi mô hình dự đoán `Negative` (91,9%).

### 4.7. Kết luận chương
Thực nghiệm khẳng định nhóm Transformer vượt trội Học máy truyền thống (~12–14 điểm % Macro F1). Việc kết hợp **3-Fold CV**, **Focal Loss**, **Soft-Voting Ensemble** và **Threshold Tuning** nâng hiệu năng lên đỉnh **0,7349 Macro F1** (Ensemble) và **0,7260 Macro F1** (mô hình đơn), đồng thời chứng minh `Twitter-RoBERTa Base` là lựa chọn cân bằng nhất để triển khai thực tế.

---

## CHƯƠNG 5. XÂY DỰNG ỨNG DỤNG MVP *(Câu 4)*

### 5.1. Mục tiêu, yêu cầu chức năng và công nghệ sử dụng
Ứng dụng web MVP được xây dựng nhằm minh họa trực quan khả năng phân loại cảm xúc của mô hình đã chọn trên máy cá nhân:
- **Công nghệ:** `Streamlit 1.67.0` (xây dựng giao diện web bằng Python) `[16]`, `PyTorch` + `Hugging Face Transformers 4.57.6` (suy luận mô hình trên CPU) `[17]`.
- **Yêu cầu chức năng:** Nhập tweet tiếng Anh (tối đa 1.000 ký tự), kiểm tra hợp lệ đầu vào, hiển thị nhãn dự đoán (`Negative` / `Neutral` / `Positive`), điểm softmax theo 3 lớp (có công tắc bật/tắt), tên mô hình và thời gian suy luận CPU (ms).

### 5.2. Kiến trúc hệ thống và tích hợp mô hình
Hệ thống ứng dụng gồm 3 lớp xử lý gọn nhẹ:
1. **Kiểm tra toàn vẹn & nạp mô hình:** Bộ phân loại kiểm tra mã băm **SHA-256** của trọng số và tokenizer trước khi nạp `Twitter-RoBERTa Base` một lần vào bộ nhớ đệm (`@st.cache_resource`), tránh nạp lại sau mỗi lượt nhấn nút.
2. **Tiền xử lý & suy luận:** Khi người dùng gửi tweet qua biểu mẫu **Analyze sentiment**, văn bản đi qua đúng hàm chuẩn hóa (gộp khoảng trắng, thay URL → `http`, mention → `@user`), token hóa tối đa 128 token và suy luận trên CPU (`torch.inference_mode()`).
3. **Trả kết quả:** Xuất nhãn cảm xúc có xác suất cao nhất, vector xác suất softmax 3 lớp và thời gian thực thi (ms).

### 5.3. Thiết kế giao diện và hướng dẫn vận hành
- **Giao diện gồm 2 cột chính:** Cột nhập liệu (`Tweet` + nút `Analyze sentiment`) và cột kết quả (`Prediction` hiển thị badge màu theo cảm xúc, thời gian suy luận CPU và thanh tiến trình điểm softmax 3 lớp), kèm khung thông tin mô hình và khuyến cáo giới hạn đối với câu mỉa mai hoặc thiếu ngữ cảnh ở phía dưới.

![Giao diện dự đoán ca đúng](../results/05_practical_demo/screenshots/demo_correct.png)
*Hình 5.1. Giao diện Streamlit MVP minh họa ca dự đoán đúng (Positive → Positive).*

![Giao diện dự đoán ca sai](../results/05_practical_demo/screenshots/demo_incorrect.png)
*Hình 5.2. Giao diện Streamlit MVP minh họa ca dự đoán lệch (câu pha trộn cảm xúc).*

### 5.4. Kiểm thử chức năng và đánh giá ứng dụng
Ứng dụng đã được kiểm thử đầy đủ cả về logic suy luận lẫn giao diện trên trình duyệt Chrome (bao gồm khung nhìn di động 390 px):
- **Tính nhất quán suy luận:** Đối chiếu 12 mẫu validation (4 mẫu mỗi nhãn) cho kết quả **khớp 12/12** giữa giao diện web và quy trình đánh giá ngoại tuyến.
- **Kiểm tra biên đầu vào (Edge cases):** Hiển thị cảnh báo phù hợp khi chuỗi rỗng, chỉ có khoảng trắng hoặc vượt quá 1.000 ký tự; xử lý chính xác đầu vào chứa đầy đủ mention, hashtag, URL và emoji.
- **Xử lý lỗi hệ thống:** Khi mô phỏng thiếu tệp mô hình, ứng dụng bắt ngoại lệ an toàn và hiển thị hướng dẫn khôi phục rõ ràng thay vì sập giao diện.

---

## KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 1. Tổng kết kết quả đạt được
Đồ án đã trả lời trọn vẹn 4 câu hỏi nghiên cứu đề ra:
- **RQ1 (Học máy truyền thống):** Ba mô hình ML đạt Test Macro F1 từ **0,5587 đến 0,5906** (`Logistic Regression` cao nhất nhóm), rất nhẹ (~1,6 MiB) và cực nhanh (~0,66–1,20 ms p95 trên CPU) nhưng hạn chế trước ngữ cảnh phức tạp.
- **RQ2 (So sánh với Transformer):** Các mô hình Transformer vượt trội rõ rệt (~12–14 điểm % Macro F1). Fine-tuning từ trọng số gốc đóng băng giúp tăng **+4,51 đến +7,25 điểm %**, và tối ưu hóa 3 tầng (Focal Loss + Soft-Voting + Threshold Tuning) đưa hiệu năng lên đỉnh **0,7349 Macro F1** (Ensemble) và **0,7260 Macro F1** (mô hình đơn).
- **RQ3 (Cân bằng hiệu năng – chi phí):** **`Twitter-RoBERTa Base`** đạt điểm cân bằng tốt nhất cho triển khai thực tế (`54,52 ms` CPU p95, `480,11 MiB`), thay vì dùng Ensemble 3 mô hình nặng gấp 3 lần.
- **RQ4 (Ứng dụng thực tế):** Đóng gói thành công ứng dụng **Streamlit MVP** ổn định, kiểm thử trên 200 tweet `SetFit/tweet_sentiment_extraction` đạt **74,00% Accuracy (0,7290 Macro F1)**.

### 2. Hạn chế của đề tài
- Lớp `Neutral` vẫn là điểm nghẽn chính khi ranh giới giữa câu trung tính và câu có cảm xúc nhẹ còn dễ nhầm lẫn.
- Mô hình tiền huấn luyện trên tweet giai đoạn trước bị giảm độ chính xác khi gặp tiếng lóng hiện đại (2025) hoặc các câu mỉa mai, cảm xúc pha trộn nhiều vế.
- Nghiên cứu mới dừng ở tiếng Anh và chưa tích hợp giải thích từ khóa đóng góp (XAI).

### 3. Hướng phát triển
- **Tiếp tục tiền huấn luyện theo miền (DAPT)** trên tập tweet mới để cập nhật từ lóng và chủ đề hiện đại.
- **Tối ưu suy luận cho Ensemble:** Lượng tử hóa mô hình sang **ONNX / INT8** để giảm độ trễ CPU, mở đường đưa tổ hợp `3-Arch Focal Ensemble` vào ứng dụng web mà vẫn giữ tốc độ mượt mà.
- **Bổ sung giải thích trực quan** (Attention / Integrated Gradients) giúp người dùng nhận biết từ khóa quyết định nhãn cảm xúc.

---

## TÀI LIỆU THAM KHẢO

- **`[1]`** Barbieri, F., Camacho-Collados, J., Neves, L., & Espinosa-Anke, L. (2020). *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification*. Findings of EMNLP 2020, 1644–1650.
- **`[2]`** Rosenthal, S., Farra, N., & Nakov, P. (2017). *SemEval-2017 Task 4: Sentiment Analysis in Twitter*. Proceedings of SemEval-2017, 502–518.
- **`[3]`** Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems (NeurIPS), 30, 5998–6008.
- **`[4]`** Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. Proceedings of NAACL-HLT 2019, 4171–4186.
- **`[5]`** Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach*. arXiv preprint arXiv:1907.11692.
- **`[6]`** Loureiro, D., Barbieri, F., Neves, L., Espinosa Anke, L., & Camacho-Collados, J. (2022). *TimeLMs: Diachronic Language Models from Twitter*. Proceedings of ACL 2022: System Demonstrations, 251–260.
- **`[7]`** McCallum, A., & Nigam, K. (1998). *A Comparison of Event Models for Naive Bayes Text Classification*. AAAI Workshop on Learning for Text Categorization, 41–48.
- **`[8]`** Cox, D. R. (1958). *The Regression Analysis of Binary Sequences*. Journal of the Royal Statistical Society: Series B, 20(2), 215–232.
- **`[9]`** Jurafsky, D., & Martin, J. H. (2024). *Speech and Language Processing* (3rd ed. draft), Chapter 5: Logistic Regression.
- **`[10]`** Cortes, C., & Vapnik, V. (1995). *Support-Vector Networks*. Machine Learning, 20(3), 273–297.
- **`[11]`** Joachims, T. (1998). *Text Categorization with Support Vector Machines: Learning with Many Relevant Features*. European Conference on Machine Learning (ECML), 137–142.
- **`[12]`** Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
- **`[13]`** Fan, R.-E., Chang, K.-W., Hsieh, C.-J., Wang, X.-R., & Lin, C.-J. (2008). *LIBLINEAR: A Library for Large Linear Classification*. Journal of Machine Learning Research, 9, 1871–1874.
- **`[14]`** Salton, G., & Buckley, C. (1988). *Term-Weighting Approaches in Automatic Text Retrieval*. Information Processing & Management, 24(5), 513–523.
- **`[15]`** Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *Focal Loss for Dense Object Detection*. Proceedings of IEEE ICCV 2017, 2980–2988.
- **`[16]`** Streamlit Inc. *Streamlit Documentation (v1.67.0)* — https://docs.streamlit.io/
- **`[17]`** Wolf, T., Debut, L., Sanh, V., et al. (2020). *Transformers: State-of-the-Art Natural Language Processing*. Proceedings of EMNLP 2020: System Demonstrations, 38–45.
- **`[18]`** SetFit / Kaggle (2020). *Tweet Sentiment Extraction Dataset*. Hugging Face Hub: `SetFit/tweet_sentiment_extraction`.
- **`[19]`** DataHive AI. *Twitter Conversations Sentiment Dataset*. Hugging Face Hub: `datahiveai/Twitter-Conversations-Sentiment-Dataset` (CC BY-NC 4.0).

---

## PHỤ LỤC

### Hướng dẫn cài đặt và khởi chạy ứng dụng MVP
1. **Yêu cầu môi trường:** Python 3.10+, môi trường ảo đã cài đặt các thư viện cốt lõi (`streamlit`, `torch`, `transformers`, `scikit-learn`, `pandas`, `regex`).
2. **Khởi chạy cục bộ:** Mở PowerShell tại thư mục gốc của dự án, kích hoạt môi trường ảo và chạy lệnh khởi động giao diện Streamlit trên địa chỉ `127.0.0.1`, sau đó truy cập đường dẫn hiển thị trên trình duyệt để nhập tweet và kiểm tra kết quả phân loại.
