# Stage 1 · Khám phá TweetEval – Sentiment

Dữ liệu gồm **59,899 mẫu** từ [Cardiff NLP](https://huggingface.co/datasets/cardiffnlp/tweet_eval/tree/b3a375baf0f409c77e6bc7aa35102b7b3534f8be/sentiment).
Revision được dùng là b3a375baf0f409c77e6bc7aa35102b7b3534f8be.

## Phân bố nhãn

| Split | Tổng mẫu | Negative | Neutral | Positive |
|---|---:|---:|---:|---:|
| train | 45,615 | 7,093 (15.55%) | 20,673 (45.32%) | 17,849 (39.13%) |
| validation | 2,000 | 312 (15.60%) | 869 (43.45%) | 819 (40.95%) |
| test | 12,284 | 3,972 (32.33%) | 5,937 (48.33%) | 2,375 (19.33%) |

Trong train, **negative** ít mẫu nhất (15.55%). Lớp **neutral** chiếm 45.32%. Tỷ lệ **negative** trong test là 32.33%. Theo dõi Recall và F1 theo lớp trong Stage 3 để quyết định có thử cân bằng lớp hay không.

## Độ dài và chất lượng dữ liệu

- **train** có độ dài trung vị 113 ký tự, phân vị 95 là 141. Có 0 mẫu thiếu văn bản, 0 mẫu trắng, 0 mẫu thiếu nhãn, 0 mẫu có nhãn ngoài miền và 30 dòng trùng nội dung sau chuẩn hóa.
- **validation** có độ dài trung vị 113 ký tự, phân vị 95 là 141. Có 0 mẫu thiếu văn bản, 0 mẫu trắng, 0 mẫu thiếu nhãn, 0 mẫu có nhãn ngoài miền và 0 dòng trùng nội dung sau chuẩn hóa.
- **test** có độ dài trung vị 95 ký tự, phân vị 95 là 135. Có 0 mẫu thiếu văn bản, 0 mẫu trắng, 0 mẫu thiếu nhãn, 0 mẫu có nhãn ngoài miền và 4 dòng trùng nội dung sau chuẩn hóa.

## Mẫu trùng giữa các split

| Hai split | Văn bản trùng phân biệt | Số dòng trùng ở split trái | Số dòng trùng ở split phải |
|---|---:|---:|---:|
| train và validation | 0 | 0 | 0 |
| train và test | 0 | 0 | 0 |
| validation và test | 0 | 0 | 0 |

Khóa so khớp bỏ khoảng trắng ở hai đầu, gộp khoảng trắng và chuẩn hóa chữ hoa/thường. Dòng trùng trong một split được đếm từ lần xuất hiện thứ hai trên văn bản có nội dung. Bảng chất lượng cũng ghi số nhóm văn bản trùng có nhiều nhãn để Stage 2 xử lý.

Độ dài tính trên văn bản có nội dung. Số từ dùng cách tách theo khoảng trắng. Các cờ URL, mention, hashtag, emoji, dấu câu và từ viết tắt là thống kê theo mẫu nhận diện trong notebook.
