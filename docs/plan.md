# Kế hoạch thực hiện theo 6 stage

**Stage 1–5 tạo dữ liệu, mô hình, bảng kết quả và hình minh họa. Stage 6 dùng các đầu ra đã lưu để trả lời bốn câu trong đề.** Số lượng bên dưới là dự kiến, riêng số mẫu TweetEval là số liệu trước khi làm sạch. :codex-file-citation{path="D:/Bé Khuê/project_data_science_application/docs/k2023-2027_1_.pdf" purpose="source"}

## Stage 1 · Nạp và khám phá dữ liệu

- **Đầu vào.** TweetEval – Sentiment đã được duyệt, gồm 59.899 tweet tiếng Anh với ba nhãn.
- **Việc làm.** Nạp dữ liệu trong Jupyter trên máy cá nhân. Ghi phiên bản dữ liệu, kiểm tra tên và kích thước từng split, thống kê tỷ lệ nhãn, độ dài tweet, mẫu rỗng và mẫu trùng.
- **Đầu ra.** Dữ liệu gốc trong `data/raw/`. Bảng phân bố nhãn, bảng chất lượng dữ liệu và hai biểu đồ PNG về phân bố nhãn và độ dài tweet trong `results/01_eda/`.
- **Trả lời Câu 1.** Dữ liệu gồm những gì, nhãn nào ít mẫu, và những vấn đề nào cần xử lý trước khi huấn luyện?

## Stage 2 · Làm sạch và chuẩn bị các tập dữ liệu

- **Đầu vào.** Ba tập gốc gồm 45.615 train, 2.000 validation và 12.284 test, cùng các phát hiện từ Stage 1.
- **Việc làm.** Chuẩn hóa khoảng trắng, URL và mention. Xử lý mẫu rỗng hoặc nhãn lỗi trong train. Kiểm tra trùng theo văn bản giữa các split, lọc train và validation theo quy tắc trong proposal và giữ tập test chính thức để đánh giá cuối. Đặt tiêu chí thử cân bằng lớp nếu lớp ít mẫu có Recall hoặc F1 thấp ở Stage 3.
- **Đầu ra.** Ba tập trong `data/processed/`, số mẫu thực tế sau xử lý, bảng đối chiếu trước/sau và biểu đồ số mẫu thay đổi trong `results/02_preprocessing/`.
- **Trả lời Câu 2.** Dữ liệu đã được làm sạch và chuẩn hóa thế nào, có cần cân bằng lớp không, và mỗi split được dùng vào việc gì?

## Stage 3 · Huấn luyện mô hình ban đầu

- **Đầu vào.** Các tập train và validation sau xử lý, cùng cấu hình ban đầu trong proposal.
- **Việc làm.** Huấn luyện Naive Bayes, Logistic Regression và Linear SVM với TF-IDF. Chạy thăm dò để đo thời gian và bộ nhớ trên máy cá nhân, rồi thực hiện các lượt fine-tune ban đầu cho BERT và Twitter-RoBERTa theo tài nguyên thực tế. Đánh giá các mô hình trên cùng validation bằng Macro F1 và điểm theo từng lớp.
- **Đầu ra.** Năm baseline cho vòng đánh giá ban đầu và **một thí nghiệm bổ sung Twitter-RoBERTa 2022-154M** trên validation. Mỗi lượt chạy có cấu hình, seed và mô hình đã lưu trong `artifacts/<run_id>/`. Bảng điểm và biểu đồ nằm trong `results/03_baselines/`. Kết quả của vòng đánh giá năm mô hình nằm trong khóa riêng của Stage 4.
- **Trả lời Câu 2 và chuẩn bị cho Câu 3.** Đã xây dựng những mô hình nào, đánh giá bằng gì, và mức kết quả ban đầu của từng mô hình ra sao?

## Stage 4 · Tinh chỉnh, so sánh và chọn mô hình

- **Đầu vào.** Mô hình, cấu hình và điểm ban đầu từ Stage 3, cùng ba tập dữ liệu đã chuẩn bị.
- **Việc làm.** Thử một số cấu hình có giới hạn. Với ML, ưu tiên tham số TF-IDF, tham số bộ phân loại và trọng số lớp nếu cần. Với Transformer, ưu tiên learning rate và số epoch. So sánh trước/sau trên validation, chốt cấu hình rồi đánh giá trên cùng tập test. Chọn mô hình cho ứng dụng theo Macro F1 trên validation, có xét độ trễ và kích thước khi các kết quả sát nhau.
- **Đầu ra.** Một bảng trước/sau tinh chỉnh, một bảng so sánh trên test và một mô hình được chọn. Lưu thêm dự đoán, ma trận nhầm lẫn và biểu đồ so sánh độ trễ trong `results/04_model_selection/`.
- **Vòng bổ sung 2022-154M.** Thử tiếp một epoch cho mô hình mới, đo độ trễ sáu cấu hình và lưu một khóa riêng trong `results/04_model_selection/extension_2022/`. Bảng đối chiếu trên test dùng dự đoán gốc của năm cấu hình đã khóa và một lượt chạy mới cho mô hình 2022-154M.
- **Trả lời Câu 3.** Tinh chỉnh cải thiện bao nhiêu, mô hình nào phù hợp nhất, và bằng chứng nào giải thích lựa chọn đó?

## Stage 5 · Làm ứng dụng và chạy thử thực tế

- **Đầu vào.** Một mô hình đã chọn, quy trình tiền xử lý tương ứng và khoảng **20–30 tweet tiếng Anh ngoài TweetEval** có nhãn tham chiếu được ghi trước khi chạy.
- **Việc làm.** Tích hợp mô hình vào Streamlit chạy local. Kiểm tra nhập liệu, nhãn dự đoán và thời gian phản hồi. Chạy bộ mẫu thực tế qua giao diện, đối chiếu nhãn và chọn vài ca sai để giải thích.
- **Đầu ra.** Một ứng dụng trong `app/`. Bảng kết quả từng mẫu, biểu đồ số mẫu dự đoán đúng/sai và ảnh chụp giao diện trong `results/05_practical_demo/`.
- **Trả lời Câu 3 và Câu 4.** Mô hình hoạt động ra sao với tweet ngoài benchmark, thường nhầm ở đâu, và người dùng thao tác trên ứng dụng thế nào?

## Stage 6 · Tổng hợp báo cáo, demo và vấn đáp

- **Đầu vào.** Bảng, biểu đồ, cấu hình, kết quả chạy thử và ảnh giao diện từ Stage 1–5.
- **Việc làm.** Viết báo cáo theo bốn câu của đề. Mỗi kết luận dẫn tới bảng, hình hoặc kết quả chạy tương ứng. Chuẩn bị demo một ca dự đoán đúng và một ca dễ nhầm, cùng câu trả lời về cách chia tập, lý do chọn mô hình và giới hạn của lần chạy thử.
- **Đầu ra.** Một báo cáo, một bộ slide và một kịch bản demo trong `report/`.
- **Trả lời Câu 4.** Có thể trình bày quy trình, chạy ứng dụng và giải thích các kết quả bằng minh chứng cụ thể.

**Quy ước bàn giao giữa các stage.** Mỗi biểu đồ lưu trong `figures/` của stage tương ứng và có tệp CSV nguồn. Một dòng trong `results/report_inputs.csv` ghi **stage, câu trong đề, đường dẫn bảng hoặc ảnh, notebook tạo hình, và phiên bản dữ liệu hoặc `run_id`**. Cập nhật danh mục ngay khi chốt đầu ra của từng stage để Stage 6 lấy đúng minh chứng.
