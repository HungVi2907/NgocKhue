# RESEARCH PROPOSAL

## Twitter Sentiment Analysis: A Comparative Study of Machine Learning and Transformer-Based Models

**Phiên bản:** 1.1  
**Loại đề tài:** Nghiên cứu thực nghiệm kết hợp phát triển sản phẩm MVP  
**Lĩnh vực:** Natural Language Processing (NLP) – Text Classification  
**Ngôn ngữ dữ liệu:** Tiếng Anh  
**Dataset:** TweetEval – Sentiment  
**Môi trường thực nghiệm:** Python và Jupyter Notebook trên máy cá nhân

---

## 1. Tên đề tài

**Tiếng Anh:** *Twitter Sentiment Analysis: A Comparative Study of Machine Learning and Transformer-Based Models*

**Tiếng Việt:** *Phân tích cảm xúc trên Twitter: Nghiên cứu so sánh các mô hình học máy truyền thống và mô hình Transformer*

### 1.1. Bối cảnh và vấn đề nghiên cứu

Twitter/X là nền tảng mạng xã hội có lượng lớn nội dung do người dùng tạo ra. Các bài đăng thường ngắn, mang tính hội thoại và có thể chứa hashtag, emoji, từ viết tắt, cách viết không chuẩn hoặc liên kết. Những đặc điểm này tạo ra thách thức cho các hệ thống phân loại văn bản và phân tích cảm xúc.

Đề tài tập trung xây dựng và đánh giá các mô hình phân loại cảm xúc từ nội dung tweet tiếng Anh. Nghiên cứu so sánh các thuật toán Machine Learning truyền thống với các mô hình Transformer đã được tiền huấn luyện, từ đó xác định mô hình phù hợp dựa trên hiệu quả phân loại và chi phí triển khai.

### 1.2. Mục tiêu nghiên cứu

1. Khảo sát và phân tích bộ dữ liệu TweetEval – Sentiment.
2. Xây dựng các mô hình phân loại cảm xúc sử dụng phương pháp Machine Learning và Transformer.
3. Thiết kế quy trình thực nghiệm thống nhất để so sánh các mô hình.
4. Đánh giá mô hình bằng các chỉ số phân loại và chỉ số hiệu quả triển khai.
5. Lựa chọn mô hình phù hợp nhất theo kết quả thực nghiệm.
6. Phát triển một ứng dụng web MVP cho phép người dùng nhập tweet và nhận kết quả phân loại cảm xúc.
7. Chạy thử mô hình đã chọn trên các tweet ngoài bộ benchmark để đánh giá cách ứng dụng hoạt động với đầu vào thực tế.

### 1.3. Câu hỏi nghiên cứu

- **RQ1:** How do traditional Machine Learning models perform in Twitter sentiment classification?
- **RQ2:** Do Transformer-based models outperform traditional Machine Learning models on the TweetEval sentiment dataset?
- **RQ3:** Which model achieves the best balance between classification performance and computational efficiency?
- **RQ4:** How can the selected model be integrated into a practical Twitter Sentiment Analysis web application?

---

## 2. Dataset

### 2.1. Dataset được lựa chọn

**Tên:** TweetEval – Sentiment  
**Nhà phát hành:** Cardiff NLP  
**Nguồn chính:** [Hugging Face – cardiffnlp/tweet_eval](https://huggingface.co/datasets/cardiffnlp/tweet_eval)  
**Kho mã nguồn:** [GitHub – cardiffnlp/tweeteval](https://github.com/cardiffnlp/tweeteval)  
**Bài báo tham khảo:** [TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification](https://arxiv.org/abs/2010.12421)

TweetEval là benchmark gồm nhiều tác vụ phân loại tweet bằng tiếng Anh. Trong phạm vi đề tài, chỉ sử dụng cấu hình `sentiment`, không sử dụng các cấu hình khác như `emotion`, `irony`, `offensive` hoặc `hate`.

Giảng viên đã chấp nhận TweetEval – Sentiment làm bộ dữ liệu chính thức cho bài tập môn học. Nghiên cứu dùng bộ này cho thống kê mô tả, huấn luyện, tinh chỉnh và so sánh mô hình.

### 2.2. Thông tin dữ liệu

| Thuộc tính | Mô tả |
|---|---|
| Domain | Twitter/X posts |
| Language | English |
| Task | Multi-class text classification |
| Input | Nội dung tweet (`text`) |
| Target | Nhãn cảm xúc (`label`) |
| Number of classes | 3 |
| Dataset configuration | `sentiment` |

### 2.3. Các nhãn phân loại

| Mã nhãn | Nhãn | Ý nghĩa |
|---:|---|---|
| 0 | Negative | Tweet thể hiện cảm xúc hoặc quan điểm tiêu cực |
| 1 | Neutral | Tweet trung tính, không thể hiện rõ cảm xúc tích cực hoặc tiêu cực |
| 2 | Positive | Tweet thể hiện cảm xúc hoặc quan điểm tích cực |

### 2.4. Phân chia dữ liệu

Theo Dataset Card Hugging Face hiện tại:

| Tập dữ liệu | Số lượng mẫu | Mục đích |
|---|---:|---|
| Train | 45.615 | Huấn luyện mô hình |
| Validation | 2.000 | Điều chỉnh tham số, lựa chọn mô hình và theo dõi quá trình fine-tuning |
| Test | 12.284 | Đánh giá cuối cùng sau khi đã khóa cấu hình mô hình |
| **Tổng** | **59.899** | |

**Lưu ý về phiên bản dữ liệu:** Bài báo TweetEval gốc công bố số lượng sentiment khác với Dataset Card hiện tại. Vì vậy, nghiên cứu phải ghi nhận phiên bản/revision dataset và số lượng mẫu thực tế sau khi tải về. Không trộn số liệu từ các phiên bản khác nhau trong cùng báo cáo.

### 2.5. Cấu trúc dữ liệu

Dataset có hai trường chính:

- `text`: nội dung tweet bằng tiếng Anh.
- `label`: mã nhãn cảm xúc từ 0 đến 2.

Ví dụ cấu trúc minh họa:

```python
{
    "text": "I really love this!",
    "label": 2
}
```

Ví dụ trên chỉ minh họa cấu trúc trường dữ liệu, không phải một mẫu được trích dẫn nguyên văn từ tập dữ liệu.

### 2.6. Thống kê mô tả và kiểm tra chất lượng dữ liệu

- Số lượng mẫu thực tế trong từng split.
- Số lượng và tỷ lệ từng nhãn trong train, validation và test.
- Dữ liệu thiếu, dữ liệu rỗng và dữ liệu trùng lặp.
- Độ dài tweet theo số ký tự và số token.
- Sự xuất hiện của URL, mention, hashtag, emoji, dấu câu và từ viết tắt.
- Khả năng có mẫu trùng lặp giữa các split.

Notebook `01_data_exploration.ipynb` sẽ xuất bảng số lượng và tỷ lệ từng nhãn theo split, biểu đồ phân bố độ dài tweet, cùng bảng số mẫu thiếu, rỗng và trùng trước và sau khi xử lý. Báo cáo sẽ nhận xét mức độ mất cân bằng lớp, khác biệt giữa các split và ảnh hưởng của các phát hiện này đến tiền xử lý hoặc đánh giá mô hình.

**License và điều kiện sử dụng:** Dataset Card hiện hiển thị license là `unknown`. Trước khi chia sẻ lại dữ liệu hoặc đưa dữ liệu vào sản phẩm công khai, cần kiểm tra điều khoản của các nguồn dữ liệu gốc và chính sách liên quan của Twitter/X. Trong báo cáo cần ghi rõ nguồn, phiên bản và ngày truy cập.

---

## 3. Scope – Phạm vi nghiên cứu

### 3.1. Phạm vi thực hiện

1. Chỉ nghiên cứu tweet tiếng Anh.
2. Dùng cấu hình `sentiment` của TweetEval cho thực nghiệm so sánh và một nhóm mẫu độc lập cho chạy thử thực tế.
3. Giải quyết bài toán supervised multi-class text classification với ba nhãn Negative, Neutral và Positive.
4. So sánh ba thuật toán Machine Learning và hai mô hình Transformer.
5. Dùng split train, validation và test được cung cấp trong dataset, áp dụng quy tắc xử lý mẫu trùng tại mục 6.1.
6. Đánh giá chất lượng phân loại và hiệu quả tính toán.
7. Phát triển một web app MVP để trình diễn khả năng phân loại của mô hình được chọn.

### 3.2. Ngoài phạm vi

- Không thu thập tweet mới thông qua Twitter/X API.
- Không mở rộng sang tiếng Việt hoặc đa ngôn ngữ.
- Không giải quyết các tác vụ emotion detection, hate speech, irony detection hoặc topic classification.
- Không triển khai Explainable AI (XAI), LIME, SHAP hoặc highlight từ/cụm từ giải thích trong phiên bản nghiên cứu này.
- Không xây dựng hệ thống sản xuất quy mô lớn hoặc hệ thống phân tích dữ liệu mạng xã hội theo thời gian thực.
- Không xem xác suất đầu ra là mức độ chắc chắn đã được hiệu chuẩn nếu chưa thực hiện calibration.

### 3.3. Đơn vị đầu vào và đầu ra

- **Input:** Một đoạn tweet tiếng Anh dưới dạng văn bản.
- **Output:** Một trong ba nhãn `Negative`, `Neutral` hoặc `Positive`.
- **Thông tin bổ sung trong ứng dụng:** Điểm/xác suất theo từng lớp nếu mô hình cung cấp xác suất đáng tin cậy hoặc đã được hiệu chuẩn; tên mô hình đang sử dụng; thời gian suy luận.

---

## 4. Công nghệ và môi trường thực nghiệm

### 4.1. Môi trường thực nghiệm: Python trên máy cá nhân

Toàn bộ thực nghiệm chạy bằng Python trong môi trường ảo trên máy cá nhân. Jupyter Notebook được dùng để nạp dữ liệu, khám phá, tiền xử lý, huấn luyện, đánh giá và lưu mô hình. Notebook đầu tiên dùng Hugging Face `datasets.load_dataset` với cấu hình `sentiment` và revision đã ghi nhận, sau đó kiểm tra tên split, kiểu dữ liệu và ánh xạ nhãn trước khi xử lý.

Cấu hình môi trường dự kiến:

| Thành phần | Công nghệ |
|---|---|
| Notebook/compute | Jupyter Notebook trên máy cá nhân, dùng CPU hoặc GPU tương thích với PyTorch |
| Ngôn ngữ | Python 3 |
| Data processing | Pandas, NumPy |
| Data visualization | Matplotlib, Seaborn |
| Classical ML | Scikit-learn |
| Deep Learning | PyTorch |
| Transformer | Hugging Face Transformers, Datasets, Evaluate |
| Tokenization | Hugging Face Tokenizers |
| Experiment tracking | CSV/JSON, thư mục output theo experiment ID; có thể dùng Weights & Biases nếu được phép |
| Model serialization | Joblib (ML), `save_pretrained`/PyTorch (Transformer) |
| Source control | GitHub (mã nguồn, cấu hình, tài liệu; không đẩy dữ liệu/model lớn nếu chưa kiểm tra quyền và dung lượng) |

Chạy ba baseline Machine Learning trên CPU trước. Với Transformer, chạy thử một cấu hình để đo thời gian và bộ nhớ, rồi xác định số lượt tinh chỉnh phù hợp với máy. Dùng GPU khi PyTorch nhận diện thiết bị tương thích. Ghi lại phiên bản Python, thư viện, CPU/GPU và RAM hoặc VRAM liên quan để tái lập thực nghiệm. Đo độ trễ suy luận của các mô hình trên cùng CPU và với cùng bộ đầu vào để phục vụ việc chọn mô hình cho ứng dụng.

### 4.2. Công nghệ xây dựng Web App

| Thành phần | Công nghệ đề xuất | Vai trò |
|---|---|---|
| Web framework | Streamlit | Xây dựng giao diện web bằng Python |
| Model inference | Scikit-learn / PyTorch / Transformers | Nạp mô hình đã chọn và dự đoán |
| Visualization | Plotly hoặc Matplotlib | Biểu đồ điểm/xác suất theo lớp |
| Model/config storage | Joblib, PyTorch, JSON | Lưu mô hình và metadata |
| Quản lý mã nguồn | GitHub | Lưu mã nguồn và tài liệu dự án |
| Môi trường chạy ứng dụng | Streamlit trên máy cá nhân | Mở MVP bằng trình duyệt và demo trong buổi trình bày |

Sau khi chọn mô hình, đóng gói model, tokenizer hoặc vectorizer và mã inference dùng chung. Từ thư mục dự án, chạy MVP bằng `python -m streamlit run app/app.py` rồi mở địa chỉ mà Streamlit hiển thị trong terminal.

---

## 5. Các mô hình được lựa chọn

Tổng cộng năm mô hình được đưa vào thực nghiệm chính.

### 5.1. Nhóm A – Machine Learning truyền thống

#### Model 1: Multinomial Naive Bayes (MNB)

- Biểu diễn văn bản: TF-IDF hoặc Count Vector.
- Cơ sở: xác suất Bayes với giả định độc lập có điều kiện giữa các đặc trưng.
- Vai trò: baseline nhẹ, tốc độ huấn luyện nhanh.

#### Model 2: Logistic Regression (LR)

- Biểu diễn văn bản: TF-IDF.
- Cơ sở: mô hình tuyến tính ước lượng xác suất lớp.
- Vai trò: baseline mạnh và dễ tái lập cho phân loại văn bản.

#### Model 3: Linear Support Vector Machine (Linear SVM)

- Biểu diễn văn bản: TF-IDF.
- Cơ sở: tìm siêu phẳng phân tách các lớp với biên phân cách lớn.
- Vai trò: mô hình tuyến tính thường phù hợp với không gian đặc trưng văn bản thưa và nhiều chiều.
- Lưu ý: `LinearSVC` không cung cấp `predict_proba` mặc định. Nếu MVP cần xác suất, cần dùng calibration được fit chỉ trên dữ liệu huấn luyện/validation phù hợp; nếu không, hiển thị nhãn và decision score thay vì gọi score đó là xác suất.

### 5.2. Nhóm B – Transformer

#### Model 4: BERT Base Uncased

- Checkpoint: [`google-bert/bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased).
- Dùng tokenizer BERT và `AutoModelForSequenceClassification` với `num_labels=3`.
- Fine-tune trên tập train TweetEval – Sentiment.
- Vai trò: đại diện Transformer ngôn ngữ tổng quát.

#### Model 5: Twitter-RoBERTa Base

- Checkpoint: [`cardiffnlp/twitter-roberta-base`](https://huggingface.co/cardiffnlp/twitter-roberta-base).
- Dùng tokenizer tương ứng và `AutoModelForSequenceClassification` với `num_labels=3`.
- Fine-tune trên cùng tập train TweetEval – Sentiment.
- Vai trò: đại diện Transformer được tiền huấn luyện trên dữ liệu Twitter, nhằm kiểm tra lợi ích của pretraining theo miền.

**Lưu ý công bằng:** Không sử dụng checkpoint `cardiffnlp/twitter-roberta-base-sentiment` đã fine-tune sẵn trên TweetEval làm một trong năm mô hình chính để so sánh trên test split của chính benchmark này, vì có nguy cơ mô hình đã học từ dữ liệu thuộc benchmark và kết quả không còn là phép so sánh độc lập. Có thể dùng checkpoint đó làm tham chiếu bên ngoài, nhưng phải ghi rõ tính chất và không dùng để kết luận so sánh công bằng.

### 5.3. Sơ đồ pipeline

```text
Tweet text
    |
    v
Text preprocessing
    |
    +------------------------------+
    |                              |
    v                              v
TF-IDF vectorization          Model tokenizer
    |                              |
    v                              v
MNB / LR / Linear SVM         BERT / Twitter-RoBERTa
    |                              |
    +---------------+--------------+
                    |
                    v
          Predicted sentiment label
                    |
                    v
       Negative / Neutral / Positive
```

---

## 6. Tiền xử lý và chuẩn bị dữ liệu

### 6.1. Kiểm tra dữ liệu

- Xác nhận schema chỉ có `text` và `label`.
- Kiểm tra missing/null, chuỗi rỗng và nhãn ngoài miền `{0, 1, 2}`.
- Kiểm tra duplicate trong từng split và khả năng trùng lặp xuyên split.
- Thống kê label distribution và chiều dài văn bản.

Loại bản ghi huấn luyện có văn bản rỗng hoặc nhãn không hợp lệ. Dùng nội dung đã chuẩn hóa khoảng trắng và chữ hoa/thường để phát hiện mẫu trùng. Trong tập train, giữ một bản ghi cho mỗi nhóm trùng cùng nhãn và loại nhóm có nhãn mâu thuẫn. Để hạn chế rò rỉ dữ liệu, loại mẫu train trùng validation hoặc test và loại mẫu validation trùng test khỏi tập dùng để chọn mô hình. Việc đối chiếu giữa các split dựa trên văn bản. Giữ nguyên test set chính thức và ghi lại số mẫu bị loại ở từng tập.

### 6.2. Chiến lược preprocessing

Áp dụng một quy tắc tiền xử lý được ghi nhận và giữ nhất quán giữa các mô hình ở mức có thể:

1. Chuẩn hóa khoảng trắng trong văn bản hợp lệ.
2. Thay URL bằng placeholder thống nhất như `http`.
3. Thay username/mention bằng placeholder như `@user`.
4. Giữ hashtag, emoji, dấu câu và từ phủ định trong baseline ban đầu vì chúng có thể mang tín hiệu cảm xúc.
5. Không loại bỏ stopwords hoặc stemming một cách mặc định; chỉ thử nghiệm khi có giả thuyết và lưu thành cấu hình riêng.
6. Với Transformer, sử dụng tokenizer đúng với checkpoint. Với Twitter-RoBERTa, áp dụng quy tắc thay username và link theo hướng dẫn model card.

Không làm sạch theo cách khiến dữ liệu đầu vào thực nghiệm khác quá xa dữ liệu đầu vào người dùng sẽ nhập trong MVP. Mọi thay đổi preprocessing phải được lưu version.

### 6.3. Cân bằng dữ liệu

- Trước tiên thống kê số lượng và tỷ lệ ba nhãn.
- Huấn luyện baseline không cân bằng dữ liệu để có mốc so sánh.
- Nếu lớp ít mẫu có Recall hoặc F1 thấp trên validation, thử `class_weight='balanced'` đối với LR/SVM và đối chiếu lại Macro F1 cùng kết quả theo lớp trước khi chọn cấu hình.
- Với Naive Bayes, thử class prior hoặc điều chỉnh tham số phù hợp nếu cần.
- Không resample validation/test.
- Không áp dụng SMOTE một cách mặc định cho TF-IDF sparse hoặc Transformer; chỉ cân nhắc khi có lý do, thiết kế kiểm tra phù hợp và chỉ tác động lên training set.

---

## 7. Evaluation Metrics

Đề tài sử dụng đầy đủ các metric sau. Với bài toán ba lớp, Precision, Recall và F1 cần báo cáo theo từng lớp, đồng thời báo cáo Macro Average và Weighted Average.

### 7.1. Accuracy

Tỷ lệ dự đoán đúng trên tổng số mẫu.

\[
Accuracy = \frac{\text{Number of correct predictions}}{\text{Total number of predictions}}
\]

Ý nghĩa: phản ánh tỷ lệ đúng tổng thể. Không nên dùng riêng Accuracy nếu phân bố lớp mất cân bằng.

### 7.2. Precision

Với một lớp cụ thể:

\[
Precision = \frac{TP}{TP + FP}
\]

Ý nghĩa: trong các mẫu được dự đoán thuộc lớp đó, tỷ lệ mẫu thực sự thuộc lớp đó.

### 7.3. Recall

Với một lớp cụ thể:

\[
Recall = \frac{TP}{TP + FN}
\]

Ý nghĩa: trong các mẫu thực sự thuộc lớp đó, tỷ lệ được mô hình nhận diện đúng.

### 7.4. F1-score

Trung bình điều hòa giữa Precision và Recall:

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
\]

Báo cáo F1 riêng cho Negative, Neutral và Positive.

### 7.5. Macro F1-score – Metric chính

\[
Macro\ F1 = \frac{F1_{Negative} + F1_{Neutral} + F1_{Positive}}{3}
\]

Mỗi lớp có trọng số như nhau, không phụ thuộc vào số lượng mẫu của lớp. Đây là metric chính để lựa chọn mô hình vì nghiên cứu cần đánh giá khả năng phân loại đồng đều trên cả ba lớp.

### 7.6. Weighted F1-score

\[
Weighted\ F1 = \sum_{i=1}^{3} \frac{N_i}{N} \times F1_i
\]

Trong đó `N_i` là số mẫu thực tế của lớp `i`, `N` là tổng số mẫu. Metric này phản ánh hiệu quả theo tỷ lệ xuất hiện của từng lớp.

### 7.7. Confusion Matrix

Ma trận nhầm lẫn thể hiện số lượng mẫu thực tế ở từng lớp được dự đoán thành từng lớp nào. Với ba nhãn, ma trận có kích thước 3 × 3.

Sử dụng ma trận để phân tích:

- Negative bị dự đoán nhầm thành Neutral hoặc Positive ở mức nào.
- Neutral có thường bị nhầm với hai lớp cảm xúc còn lại không.
- Positive có được nhận diện tốt không.
- Loại nhầm lẫn nào xuất hiện nhiều nhất.

### 7.8. Inference Time / Latency

Thời gian cần để mô hình đưa ra dự đoán cho đầu vào. Nên đo riêng theo điều kiện CPU/GPU, batch size và độ dài đầu vào.

Quy trình đo đề xuất:

- Thực hiện warm-up trước khi ghi nhận.
- Đo lặp lại nhiều lần với batch size = 1.
- Báo cáo mean, median và p95 latency nếu đủ số lần đo.
- Tách thời gian load model khỏi thời gian inference.
- So sánh mô hình trong cùng điều kiện phần cứng khi có thể.

### 7.9. Model Size

Dung lượng artefact mô hình sau khi lưu, tính bằng MB hoặc GB. Báo cáo riêng:

- Kích thước model weights.
- Kích thước tokenizer/vectorizer và các file phụ trợ.
- Tổng dung lượng gói cần thiết để triển khai MVP.

### 7.10. Bảng tổng hợp metric

| Metric | Cấp độ báo cáo | Vai trò |
|---|---|---|
| Accuracy | Validation và test | Hiệu quả phân loại tổng thể |
| Precision | Mỗi lớp + Macro + Weighted trên validation/test | Mức chính xác của dự đoán từng lớp |
| Recall | Mỗi lớp + Macro + Weighted trên validation/test | Khả năng tìm đúng mẫu của từng lớp |
| F1-score | Mỗi lớp + Macro + Weighted trên validation/test | Cân bằng Precision và Recall |
| Macro F1 | Validation để chọn mô hình; test để báo cáo cuối | **Metric chính** |
| Macro Recall | Validation và test | Chỉ số chính thức của tác vụ Sentiment trên TweetEval |
| Weighted F1 | Validation và test | Hiệu quả theo phân bố lớp |
| Confusion Matrix | 3 × 3 trên validation/test | Phân tích lỗi phân loại |
| Inference Time | ms/sample hoặc samples/second | Hiệu quả suy luận |
| Model Size | MB/GB | Chi phí lưu trữ và triển khai |

Có thể báo cáo thêm số tham số (parameter count) và tốc độ huấn luyện để bổ sung phân tích chi phí tính toán, nhưng không thay thế các metric chính.

Khi đối chiếu với kết quả công bố của TweetEval, dùng Macro Recall và ghi rõ phiên bản, số mẫu và split của từng kết quả. [Bài báo TweetEval, mục 2.2](https://aclanthology.org/2020.findings-emnlp.148.pdf#page=3)

---

## 8. Tham số mô hình và cấu hình khởi tạo

Các giá trị dưới đây là **cấu hình khởi tạo và không gian tìm kiếm đề xuất**, không phải kết quả tối ưu đã được xác nhận. Giá trị cuối cùng phải được quyết định bằng thực nghiệm trên train/validation.

### 8.1. Tham số dùng chung cho TF-IDF

| Tham số | Cấu hình baseline | Giá trị thử nghiệm |
|---|---|---|
| `ngram_range` | `(1, 2)` | `(1, 1)`, `(1, 2)` |
| `max_features` | `50000` | `30000`, `50000`, `100000` |
| `min_df` | `2` | `1`, `2`, `5` |
| `max_df` | `0.95` | `0.90`, `0.95`, `1.0` |
| `sublinear_tf` | `True` | `True`, `False` |
| `lowercase` | `True` | Giữ thống nhất; có thể thử cấu hình riêng nếu cần |

Vectorizer phải được fit trên training data bên trong pipeline/CV để tránh leakage.

### 8.2. Multinomial Naive Bayes

| Tham số | Baseline | Search space |
|---|---:|---|
| `alpha` | `1.0` | `0.1`, `0.5`, `1.0`, `2.0` |
| `fit_prior` | `True` | `True`, `False` |
| Vectorizer | TF-IDF | Các cấu hình TF-IDF ở mục 8.1 |

### 8.3. Logistic Regression

| Tham số | Baseline | Search space |
|---|---:|---|
| `C` | `1.0` | `0.1`, `0.5`, `1.0`, `3.0`, `10.0` |
| `solver` | `lbfgs` | Giữ `lbfgs` cho baseline multinomial |
| `max_iter` | `2000` | `1000`, `2000` nếu cần kiểm tra hội tụ |
| `class_weight` | `None` | `None`, `balanced` |
| `Vectorizer` | TF-IDF | Các cấu hình ở mục 8.1 |

### 8.4. Linear SVM

| Tham số | Baseline | Search space |
|---|---:|---|
| `C` | `1.0` | `0.1`, `0.5`, `1.0`, `2.0`, `5.0` |
| `class_weight` | `None` | `None`, `balanced` |
| `loss` | `squared_hinge` | Giữ mặc định trong baseline |
| `max_iter` | `5000` | Tăng nếu chưa hội tụ; ghi nhận convergence warning |
| `Vectorizer` | TF-IDF | Các cấu hình ở mục 8.1 |

Nếu cần hiển thị xác suất trong MVP, bổ sung `CalibratedClassifierCV` cho SVM và fit calibration chỉ trên dữ liệu huấn luyện phù hợp. Nếu không thực hiện calibration, chỉ hiển thị predicted label và decision score, không gọi decision score là probability.

### 8.5. BERT Base Uncased

| Tham số | Cấu hình khởi tạo | Search space đề xuất |
|---|---:|---|
| Checkpoint | `google-bert/bert-base-uncased` | Cố định checkpoint |
| `num_labels` | `3` | Cố định |
| `max_length` | `128` | `128`, `160` |
| Learning rate | `2e-5` | `2e-5`, `3e-5`, `5e-5` |
| Batch size | `16` | `16`, `32` tùy GPU memory |
| Epochs | `3` | `2`, `3`, `4` |
| Weight decay | `0.01` | `0.0`, `0.01`, `0.05` |
| Warmup ratio | `0.06` | `0.06`, `0.1` |
| Scheduler | Linear | Cố định trong baseline |
| Optimizer | AdamW | Cố định trong baseline |
| Early stopping | Theo Validation Macro F1 | Patience khoảng 2 epoch |

### 8.6. Twitter-RoBERTa Base

| Tham số | Cấu hình khởi tạo | Search space đề xuất |
|---|---:|---|
| Checkpoint | `cardiffnlp/twitter-roberta-base` | Cố định checkpoint |
| `num_labels` | `3` | Cố định |
| `max_length` | `128` | `128`, `160` |
| Learning rate | `2e-5` | `1e-5`, `2e-5`, `3e-5` |
| Batch size | `16` | `8`, `16`, `32` tùy GPU memory |
| Epochs | `3` | `2`, `3`, `4` |
| Weight decay | `0.01` | `0.0`, `0.01`, `0.05` |
| Warmup ratio | `0.06` | `0.06`, `0.1` |
| Scheduler | Linear | Cố định trong baseline |
| Optimizer | AdamW | Cố định trong baseline |
| Early stopping | Theo Validation Macro F1 | Patience khoảng 2 epoch |

Batch size và max sequence length cần điều chỉnh theo GPU memory thực tế. Có thể sử dụng gradient accumulation nếu cần batch hiệu dụng lớn hơn.

---

## 9. Kế hoạch điều chỉnh tham số (Hyperparameter Tuning)

### 9.1. Nguyên tắc chung

1. Không sử dụng test set để chọn mô hình hoặc điều chỉnh tham số.
2. Chọn cấu hình theo Macro F1 trên validation; dùng các metric còn lại để đánh giá toàn diện.
3. Lưu lại mọi cấu hình và kết quả, kể cả thí nghiệm không tốt.
4. Cố định random seed và ghi nhận phiên bản thư viện, loại accelerator.
5. Không tìm kiếm tổ hợp tham số quá rộng gây lãng phí tài nguyên.

### 9.2. Cách tìm tham số cho Machine Learning

- Đưa `TfidfVectorizer` và classifier vào một `Pipeline`.
- Sử dụng `GridSearchCV` hoặc `RandomizedSearchCV` với `StratifiedKFold` (ví dụ 3 folds) trên training set.
- Scoring chính: `f1_macro`.
- Có thể sử dụng `accuracy` và `f1_weighted` làm scoring bổ sung.
- Kiểm tra kết quả tốt nhất trên tập validation sau bước kiểm tra trùng tại mục 6.1.

### 9.3. Cách tìm tham số cho Transformer

- Dùng cùng tập validation với nhóm Machine Learning để theo dõi quá trình fine-tuning.
- Thử một số learning rate, batch size, epoch và weight decay trong search space đã nêu.
- Lưu checkpoint có Validation Macro F1 tốt nhất.
- Dùng early stopping hoặc chọn epoch tốt nhất để hạn chế overfitting.
- Ưu tiên thử learning rate và epoch trong ngân sách đã xác định tại mục 4.1. Điều chỉnh batch size theo bộ nhớ thực tế và thử weight decay nếu còn thời gian.
- Với cả hai nhóm mô hình, bảng tổng hợp ghi tham số gốc, tham số được chọn và thay đổi Macro F1 trên cùng tập validation để thể hiện tác động của việc tinh chỉnh.

### 9.4. Tiêu chí lựa chọn mô hình

Tiêu chí chính là **Macro F1 cao nhất trên validation**, sau đó xác nhận bằng kết quả test một lần khi đã khóa mô hình/cấu hình. Khi các mô hình có Macro F1 gần nhau, xem xét thêm:

- Per-class Precision, Recall và F1.
- Confusion Matrix.
- Weighted F1 và Accuracy.
- Inference latency trên cùng điều kiện phần cứng.
- Dung lượng mô hình và khả năng chạy trong môi trường web app.

Không chọn mô hình chỉ dựa trên Accuracy.

### 9.5. Quy trình đánh giá cuối cùng

1. Khóa preprocessing, kiến trúc và hyperparameters của các mô hình đã huấn luyện dựa trên train/validation.
2. Lưu phiên bản artifact và metadata của từng mô hình đã khóa.
3. Chạy từng mô hình đã khóa trên cùng test set, mỗi cấu hình một lần theo quy trình đánh giá cuối.
4. Lưu predictions, metric và confusion matrix của từng mô hình đã đánh giá để lập bảng so sánh cuối cùng. Ghi rõ cấu hình dự kiến nào chưa chạy được và lý do.
5. Không tiếp tục điều chỉnh tham số dựa trên test score. Nếu có thay đổi sau khi xem test, phải ghi nhận đây là vòng thí nghiệm mới và cần một tập kiểm tra độc lập khác để có kết luận không thiên lệch.
6. Chọn mô hình cho MVP dựa trên kết quả validation và tiêu chí triển khai đã xác định; dùng kết quả test để báo cáo/kiểm tra khả năng tổng quát hóa, không dùng để tuning.

### 9.6. Chạy thử mô hình trong thực tế

1. Chuẩn bị khoảng 20–30 tweet tiếng Anh từ nguồn được phép sử dụng. Đối chiếu văn bản để loại mẫu trùng với các split TweetEval. Chọn ví dụ bao phủ ba nhãn và một số trường hợp khó như phủ định, emoji, mỉa mai hoặc thiếu ngữ cảnh.
2. Ghi nguồn, nhãn tham chiếu và ghi chú cho trường hợp mơ hồ trước khi chạy. Dùng mô hình đã khóa và nhập các mẫu qua MVP Streamlit chạy trên máy cá nhân.
3. Lưu mã mẫu, nhãn tham chiếu, nhãn dự đoán và thời gian suy luận. Trong báo cáo, trình bày số mẫu dự đoán đúng, ví dụ thành công và một vài ca sai. Dùng kết quả để mô tả hành vi của mô hình trên nhóm mẫu minh họa.

---

## 10. Quản lý thí nghiệm và lưu trữ kết quả

### 10.1. Cấu trúc thư mục đề xuất

```text
project/
├── data/
│   ├── raw/
│   ├── processed/
│   └── metadata/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_classical_ml.ipynb
│   ├── 03_transformer_training.ipynb
│   └── 04_model_comparison.ipynb
├── artifacts/
│   ├── tfidf_logreg_v001/
│   ├── tfidf_svm_v001/
│   ├── tfidf_nb_v001/
│   ├── bert_v001/
│   └── twitter_roberta_v001/
├── results/
│   ├── metrics/
│   ├── predictions/
│   ├── confusion_matrices/
│   ├── practical_demo.csv
│   └── experiment_log.csv
├── app/
│   ├── app.py
│   ├── inference.py
│   └── requirements.txt
├── requirements.txt
└── README.md
```

### 10.2. Quy ước experiment ID

Đặt tên mỗi lần chạy theo mẫu:

`{model}_{dataset-version}_{preprocess-version}_{run-id}`

Ví dụ: `logreg_tweeteval-r1_preprocess-v1_run-001`.

Mỗi experiment cần lưu:

- Experiment ID và timestamp.
- Dataset source, revision/version, số lượng mẫu từng split.
- Preprocessing configuration.
- Model checkpoint/algorithm.
- Hyperparameters.
- Random seed.
- Python và package versions.
- Accelerator/hardware.
- Train duration, inference time và model size.
- Validation metrics và test metrics (chỉ sau khi khóa mô hình).
- Đường dẫn artifact, log và predictions.

### 10.3. Định dạng kết quả

- `experiment_log.csv`: bảng tổng hợp tất cả lần chạy.
- `metrics.json`: metric chi tiết theo lớp và tổng hợp.
- `predictions.csv`: `text_id`, `true_label`, `predicted_label`, và score/probability nếu có.
- `confusion_matrix.csv` hoặc file ảnh PNG.
- `config.json`: hyperparameters và preprocessing.
- `practical_demo.csv`: nguồn, nhãn tham chiếu, dự đoán và thời gian suy luận của các mẫu chạy thử thực tế.

---

## 11. Thiết kế giao diện Web Application MVP

### 11.1. Mục tiêu ứng dụng

Ứng dụng cho phép người dùng nhập một tweet tiếng Anh và xem nhãn cảm xúc dự đoán từ mô hình đã chọn theo mục 9.4. MVP chạy trên máy cá nhân để minh họa kết quả nghiên cứu trong buổi trình bày.

### 11.2. Công nghệ

- Frontend và app framework: Streamlit.
- Inference: scikit-learn cho nhóm ML; PyTorch + Transformers cho nhóm Transformer.
- Model artifact: Joblib hoặc thư mục mô hình đã lưu bằng Hugging Face `save_pretrained`.
- Biểu đồ: Plotly hoặc Matplotlib.

### 11.3. Wireframe đề xuất

```text
+--------------------------------------------------------------+
|                    TWITTER SENTIMENT ANALYZER                |
|          Classify the sentiment of an English tweet          |
+---------------------------+----------------------------------+
| SIDEBAR                   | MAIN                             |
|                           |                                  |
| Model information         | Enter your tweet                 |
| Selected model            | +------------------------------+ |
|                           | | Paste an English tweet       | |
| Settings                  | |                              | |
| [ ] Show class scores     | +------------------------------+ |
|                           |                                  |
|                           | [ Analyze sentiment ]            |
|                           |                                  |
|                           | Prediction                       |
|                           | +------------------------------+ |
|                           | |           POSITIVE           | |
|                           | +------------------------------+ |
|                           |                                  |
|                           | Class scores (if available)      |
|                           | Negative  | Neutral | Positive   |
|                           |   0.05    |  0.10   |  0.85      |
|                           |                                  |
|                           | Model: Selected model            |
|                           | Inference time: ... ms           |
+---------------------------+----------------------------------+
```

Các con số trong wireframe chỉ là minh họa giao diện, không phải kết quả dự đoán thực tế.

### 11.4. Các màn hình/chức năng

| Màn hình/chức năng | Mô tả | Mức ưu tiên |
|---|---|---|
| Home / Introduction | Giới thiệu mục tiêu và phạm vi của ứng dụng | Must-have |
| Single Tweet Classification | Nhập một tweet và chạy dự đoán | Must-have |
| Selected Model | Dùng mô hình được chọn theo kết quả nghiên cứu | Must-have |
| Prediction Result | Hiển thị Negative/Neutral/Positive | Must-have |
| Class Score Chart | Hiển thị điểm/xác suất từng lớp nếu phù hợp | Should-have |
| Inference Metadata | Tên mô hình và thời gian suy luận | Must-have |
| Switch Model | Đổi sang mô hình khác đã đóng gói để minh họa | Nice-to-have |
| Batch CSV Prediction | Tải CSV và phân loại nhiều tweet | Nice-to-have |
| Model Comparison | Minh họa bảng metric của các mô hình đã đánh giá | Should-have |
| Prediction History | Lưu các truy vấn trong phiên sử dụng | Nice-to-have |

### 11.5. Quy tắc giao diện và kiểm tra đầu vào

- Chỉ chấp nhận chuỗi văn bản không rỗng.
- Hiển thị cảnh báo nếu input trống hoặc quá dài theo giới hạn ứng dụng.
- Không yêu cầu người dùng nhập API key hoặc thông tin Twitter.
- Hiển thị rõ tên mô hình đang dùng.
- Nhãn dự đoán phải hiển thị nổi bật; ba lớp có màu/biểu tượng nhất quán.
- Chỉ hiển thị probability khi mô hình có `predict_proba` hoặc đã được calibration. Nếu chỉ có decision score, ghi nhãn đúng là `decision score`.
- Hiển thị thông báo rằng mô hình được huấn luyện trên TweetEval và có thể dự đoán sai với câu mỉa mai, ngữ cảnh thiếu hoặc nội dung ngoài miền dữ liệu.

### 11.6. Kiến trúc MVP

```text
User Browser
    |
    v
Streamlit UI
    |
    v
Input validation & preprocessing
    |
    v
Selected model loader
    |
    +-----------------------------+
    |                             |
    v                             v
ML pipeline                  Transformer pipeline
(TF-IDF + classifier)        (tokenizer + classifier)
    |                             |
    +--------------+--------------+
                   |
                   v
          Label + score + latency
                   |
                   v
             Result display
```

### 11.7. Kiểm thử MVP

- Input rỗng, chỉ khoảng trắng và input dài.
- Input có hashtag, mention, URL, emoji và dấu câu.
- Kiểm tra cả ba nhãn có thể được trả về.
- Đối chiếu một số dự đoán của web app với notebook inference.
- Kiểm tra ứng dụng có xử lý đúng khi thiếu artifact hoặc không tải được model.
- Đo thời gian khởi tạo model và thời gian suy luận riêng biệt.

---

## 12. Kết quả dự kiến và tiêu chí hoàn thành

### 12.1. Kết quả nghiên cứu

1. Báo cáo khám phá dữ liệu TweetEval.
2. Pipeline preprocessing có version.
3. Ba mô hình Machine Learning được huấn luyện và đánh giá.
4. Hai mô hình Transformer được fine-tune và đánh giá.
5. Bảng so sánh tất cả metric.
6. Phân tích lỗi dựa trên confusion matrix và ví dụ dự đoán.
7. Phân tích trade-off giữa hiệu năng, latency và model size.
8. Lựa chọn mô hình phù hợp để tích hợp MVP.
9. Kết quả chạy thử với mẫu độc lập qua MVP và nhận xét về các trường hợp dự đoán sai.

### 12.2. Kết quả sản phẩm

- Mã nguồn và notebook có thể tái lập.
- Artifact của mô hình cuối cùng.
- Web App MVP chạy được trên trình duyệt.
- Tài liệu hướng dẫn cài đặt và chạy ứng dụng.
- Báo cáo tổng hợp, slide và kịch bản demo cho buổi trình bày.

### 12.3. Tiêu chí hoàn thành

| Hạng mục | Điều kiện hoàn thành |
|---|---|
| Dataset và thống kê mô tả | Xác nhận cấu hình sentiment, split và ánh xạ nhãn. Có bảng phân bố nhãn, biểu đồ độ dài và số liệu kiểm tra chất lượng dữ liệu |
| ML | Ba mô hình chạy thành công và có log |
| Transformer | Hai mô hình fine-tune hoặc có ghi rõ lý do nếu giới hạn compute ngăn cản một thử nghiệm |
| Evaluation | Có đầy đủ Accuracy, Precision, Recall, F1, Macro F1, Macro Recall, Weighted F1, Confusion Matrix, Inference Time và Model Size |
| Tuning và chọn mô hình | Có bảng trước và sau tinh chỉnh trên validation. Báo cáo test cho các cấu hình đã khóa và chọn mô hình theo mục 9.4 |
| Chạy thử thực tế | Có bảng nhãn tham chiếu, kết quả chạy thử qua ứng dụng và nhận xét về các trường hợp dự đoán sai |
| MVP | Streamlit chạy trên máy cá nhân. Có thể nhập tweet và xem nhãn, tên mô hình đã chọn và thời gian suy luận |
| Báo cáo và vấn đáp | Có báo cáo theo bốn câu của đề, slide và kịch bản demo. Trình bày kết quả và trả lời câu hỏi về phương pháp, kết quả và giới hạn |
| Reproducibility | Có experiment log, config, seed và phiên bản thư viện |

### 12.4. Trình bày báo cáo và trả lời câu hỏi

Báo cáo và slide đi theo bốn câu của đề. Trình bày nguồn dữ liệu và thống kê mô tả, quy trình làm sạch và huấn luyện, kết quả so sánh và tinh chỉnh, sau đó trình diễn Streamlit bằng ví dụ đúng và ví dụ mô hình dễ nhầm. Chuẩn bị giải thích cách tách train/validation/test, lý do chọn Macro F1 và mô hình cuối, tác động của mất cân bằng nhãn và giới hạn của lần chạy thử thực tế.

---

## 13. Hạn chế và rủi ro

| Rủi ro | Ảnh hưởng | Biện pháp |
|---|---|---|
| Máy cá nhân không có GPU tương thích hoặc thiếu RAM/VRAM | Chậm hoặc gián đoạn fine-tuning Transformer | Chạy baseline ML trước. Giới hạn số lượt tìm kiếm, giảm batch size khi cần và lưu checkpoint. Ghi rõ các cấu hình đã chạy cùng giới hạn phần cứng |
| Mất cân bằng nhãn | Metric tổng thể có thể che lấp lớp yếu | Báo cáo per-class và Macro F1; thử class weight nếu cần |
| Khác biệt preprocessing | So sánh mô hình thiếu công bằng | Dùng quy tắc tiền xử lý được version hóa và ghi rõ tokenizer/model-specific steps |
| Leakage từ test | Kết quả đánh giá quá lạc quan | Không tuning trên test; khóa cấu hình trước lần đánh giá cuối |
| SVM không có probability mặc định | UI dễ hiển thị sai ý nghĩa score | Dùng calibration hoặc chỉ hiển thị decision score |
| Mô hình quá nặng để chạy trên máy cá nhân | MVP phản hồi chậm hoặc thiếu bộ nhớ | Đo độ trễ và kích thước trên máy demo. Dùng kết quả cùng Macro F1 để chọn mô hình phù hợp cho MVP |
| License/điều khoản dữ liệu chưa rõ | Hạn chế chia sẻ dữ liệu | Kiểm tra license và điều khoản nguồn gốc trước khi phân phối |

---

## 14. Tài liệu tham khảo và liên kết

1. Barbieri, F., Camacho-Collados, J., Neves, L., & Espinosa-Anke, L. (2020). *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification*. [arXiv:2010.12421](https://arxiv.org/abs/2010.12421).
2. Cardiff NLP. *TweetEval Dataset Card*. [Hugging Face](https://huggingface.co/datasets/cardiffnlp/tweet_eval).
3. Cardiff NLP. *TweetEval Repository*. [GitHub](https://github.com/cardiffnlp/tweeteval).
4. Google. *BERT Base Uncased*. [Hugging Face Model Card](https://huggingface.co/google-bert/bert-base-uncased).
5. Cardiff NLP. *Twitter-RoBERTa Base*. [Hugging Face Model Card](https://huggingface.co/cardiffnlp/twitter-roberta-base).
6. Scikit-learn. *Classification metrics*. [Scikit-learn Documentation](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics).

---

**Kết thúc Proposal**
