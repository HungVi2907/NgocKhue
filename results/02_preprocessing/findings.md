# Stage 2 · Làm sạch và chuẩn bị dữ liệu

Phiên bản tiền xử lý **v1** dùng revision b3a375baf0f409c77e6bc7aa35102b7b3534f8be.

| Split | Trước | Sau | Số mẫu loại | Dòng đổi văn bản khi lưu |
|---|---:|---:|---:|---:|
| train | 45,615 | 45,582 | 33 | 4,461 |
| validation | 2,000 | 2,000 | 0 | 188 |
| test | 12,284 | 12,284 | 0 | 0 |

Đã loại **27 dòng lặp cùng nhãn** và **6 dòng thuộc nhóm có nhãn mâu thuẫn**. Nhật ký lưu chỉ số dòng gốc bắt đầu từ 0 và lý do của từng dòng bị loại.

Văn bản train và validation đã được gộp khoảng trắng, thay URL thành **http** và mention thành **@user**. Hashtag, emoji, dấu câu và từ phủ định được giữ trong văn bản. Tập test lưu bản sao khớp SHA-256 với tập chính thức. Khi đánh giá, áp dụng hàm **normalize_text** cho đầu vào test và dữ liệu demo.

Bảng kiểm tra cách ly dữ liệu ghi số khóa văn bản chung giữa các split trước và sau chuẩn bị. Khóa sau chuẩn bị được tính trên văn bản sẽ đưa vào mô hình, kể cả test.

Lớp ít mẫu nhất sau xử lý là **negative** (7,091 mẫu, 15.56%). Giữ phân bố lớp này khi chạy baseline. Nếu Recall hoặc F1 của lớp ít mẫu thấp trên validation, thử class_weight='balanced' cho Logistic Regression và Linear SVM ở bước tinh chỉnh rồi đối chiếu lại Macro F1 và điểm theo lớp.
