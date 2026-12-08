# Phân loại tự động yêu cầu hỗ trợ khách hàng bằng Học máy và đánh giá độ tin cậy bằng phương pháp giải thích LIME


## 1. Giới thiệu đề tài
- **Bộ dữ liệu:** `BANKING77` (12 nhóm ý định giao dịch ngân hàng trọng yếu, 1.874 mẫu huấn luyện và 480 mẫu kiểm thử).
- **Mô hình đối sánh:** Dummy Classifier, Multinomial Naive Bayes, Logistic Regression, Calibrated LinearSVC và Hybrid (Ridge + Logistic Regression).
- **Đánh giá độ tin cậy & Giải thích (XAI):** Hiệu chỉnh xác suất (ECE, Brier Score) kết hợp giải thích cục bộ **LIME** và kiểm chứng độ ổn định/độ trung thực (Deletion Fidelity).

## 2. Cấu trúc mã nguồn
- `app.py` & `templates/index.html`: Ứng dụng Web demo tương tác trực quan (Flask + HTML/CSS/JS).
- `model_bundle.pkl`: Bộ mô hình đã huấn luyện sẵn phục vụ dự đoán trực tiếp.
- `CHAY_DEMO.bat`: Tệp khởi chạy nhanh ứng dụng web trên hệ điều hành Windows.

## 3. Hướng dẫn chạy Web Demo trên máy cá nhân (Windows)
1. Bấm nút **Code** (màu xanh lá) $\rightarrow$ chọn **Download ZIP** và giải nén thư mục.
2. Click đúp chuột vào tệp **`CHAY_DEMO.bat`** để tự động cài đặt thư viện và mở trình duyệt web.
3. Truy cập địa chỉ: `http://127.0.0.1:5000`.
