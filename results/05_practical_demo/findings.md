# Stage 5 · Ứng dụng và chạy thử thực tế

## Câu 3 · Kết quả trên tweet ngoài TweetEval

Ứng dụng dùng **Twitter‑RoBERTa Base** theo [khóa Stage 4](../04_model_selection/extension_2022/selection_lock.json). Đã gửi từng tweet qua nút **Analyze sentiment** bằng `streamlit.testing.v1.AppTest`, dùng đúng mã suy luận của giao diện. Một câu riêng được chạy để khởi động suy luận trước khi đo. [Cấu hình lần chạy](run.json)

Bộ chạy thử có **24 tweet tiếng Anh**, tám mẫu mỗi nhãn. Nhãn tham chiếu được lấy từ DataHive trước khi chạy. Văn bản đã được kiểm tra trùng với cả ba split của TweetEval Sentiment sau chuẩn hóa. [Thông tin bộ mẫu](input_manifest.json) · [Nguồn DataHive](https://huggingface.co/datasets/datahiveai/Twitter-Conversations-Sentiment-Dataset)

| Nhãn tham chiếu | Số mẫu | Đúng | Sai | Tỷ lệ đúng |
|---|---:|---:|---:|---:|
| Negative | 8 | 3 | 5 | 37,50% |
| Neutral | 8 | 6 | 2 | 75,00% |
| Positive | 8 | 5 | 3 | 62,50% |
| **Tất cả** | **24** | **14** | **10** | **58,33%** |

![Số dự đoán đúng và sai theo nhãn tham chiếu](figures/practical_correctness.png)

Biểu đồ được tạo từ [bảng tổng hợp](summary.csv), tính từ [24 dự đoán đã lưu](predictions.csv). Trong 5 mẫu Negative đoán sai, 3 mẫu bị gán Neutral và 2 mẫu bị gán Positive. Tỷ lệ 58,33% mô tả bộ mẫu minh họa được cân bằng theo nhãn. Kết quả benchmark của mô hình triển khai là **72,27% Accuracy trên 12.284 tweet test chính thức**. [Bảng test Stage 4](../04_model_selection/extension_2022/test_metrics.csv)

| Mẫu | Tham chiếu → Dự đoán | Nhận xét về nội dung |
|---|---|---|
| `demo-10` | Positive → Positive | Đoạn tự động viên nhắc đến sai lầm trong quá khứ rồi bày tỏ sự chấp nhận và quyết tâm cải thiện. |
| `demo-14` | Negative → Neutral | Tweet vừa nói thích công cụ thiết kế vừa phàn nàn về hạn chế in 3D. Điểm Neutral là 58,7%, cao nhất trong ba lớp. |
| `demo-17` | Positive → Negative | Từ “sick” được dùng như lời khen tiếng lóng. Điểm Negative vẫn lên tới 92,8%, minh họa trường hợp điểm softmax cao nhưng dự đoán lệch nhãn tham chiếu. |
| `demo-20` | Negative → Positive | Tweet kết hợp nhận định phê phán với câu bày tỏ sự nhẹ nhõm. Điểm Positive là 83,0%. |

Thời gian suy luận CPU gồm chuẩn hóa, token hóa, dự đoán và tính điểm theo lớp. Trung vị là **104,5 ms**, p95 là **129,8 ms** trên 24 mẫu. Thời gian nạp checkpoint được đo riêng, khoảng **641 ms**. [Số đo lần chạy](run.json)

## Câu 4 · Trình diễn ứng dụng

Từ thư mục gốc của dự án, chạy bằng PowerShell.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py --server.address=127.0.0.1
```

Dán một tweet tiếng Anh và bấm **Analyze sentiment**. Giao diện hiển thị nhãn, tên mô hình, thời gian suy luận CPU và điểm softmax của ba lớp nếu bật **Show class scores**.

- **Ca đúng `demo-10`.** Nhãn tham chiếu và kết quả trên giao diện đều là Positive. [Ảnh ca đúng](screenshots/demo_correct.png)
- **Ca sai `demo-14`.** Nhãn tham chiếu là Negative, giao diện dự đoán Neutral. [Ảnh ca sai](screenshots/demo_incorrect.png)

Đã kiểm tra trên Chrome với đầu vào rỗng, chỉ có khoảng trắng, vượt giới hạn 1.000 ký tự, công tắc điểm theo lớp và đầu vào chứa mention, emoji, hashtag, URL ở khung nhìn 390 px. Đã mô phỏng trường hợp thiếu artifact để xác nhận ứng dụng hiển thị hướng dẫn khôi phục. Hai ảnh được chụp khi gửi lại tweet qua Chrome, nên số đo độ trễ trong ảnh thuộc lượt trình diễn đó.

Để chạy lại 24 mẫu và sinh biểu đồ từ bảng tổng hợp, dùng `./.venv/Scripts/python.exe notebooks/stage5_practical_demo.py`. File [danh mục bàn giao](../report_inputs.csv) liên kết bảng, hình và mã lần chạy cho Stage 6.
