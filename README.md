# ECG CORAL Demo

Web demo phát hiện đỉnh R, thích nghi mô hình bằng CORAL và phân loại nhịp tim
N/S/V/F/Q cho một bệnh nhân mỗi lượt.

## Luồng sử dụng

1. Chọn một file `.hea` và các `.dat` cùng bệnh nhân.
2. Chọn 30 giây hoặc 1 phút ECG, mặc định 1 phút. Bấm **Nạp dữ liệu** để tự phát hiện R.
3. Bấm **Train và dự đoán** ở dưới biểu đồ, bên phải. Hộp nổi cho chỉnh cấu hình
   trước khi bấm **Bắt đầu train**.
4. Kéo ngang trên ECG hoặc dùng thanh trượt để xem các nhịp có màu theo dự đoán.
   **Xem chi tiết** mở số liệu, bảng nhịp và các file tải xuống.

Mặc định demo: 3 epoch, batch 32, tối đa 8 lô/epoch, learning rate 1e-5,
ưu tiên GPU CUDA khi có. Thời gian phụ thuộc phần cứng và dữ liệu.

## Public UI và private core

Repo này chỉ chứa giao diện, biểu đồ và adapter kết nối gói xử lý `ecg_coral_core`.
Mã phát hiện R, mô hình, trích đặc trưng, huấn luyện và kiểm thử nằm trong repo
private `mduy2k5/ECG-Coral-Demo-Backend`. Core chạy trên cùng máy chủ dưới dạng
gói Python; chưa cần một dịch vụ API riêng.

Checkpoint, cache nguồn, ECG và kết quả từng lượt không được đưa lên repo public.
Chúng cũng không nằm trong lịch sử Git của backend; cần cấp riêng cho máy chạy.
Repo public không đủ để train nếu chưa cài core và cấp tài nguyên private.

## Chạy cho người có quyền backend

Dùng Python 3.12 và môi trường ảo. Clone hai repo cạnh nhau rồi cài:

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe -m pip install -e "../ECG-Coral-Demo-Backend[train]"
$env:ECG_P2_ARCHIVE = "<duong-dan-tuyet-doi>/results.zip"
$env:ECG_RUNS_DIR = "<thu-muc-rieng>/ecg-runs"
./.venv/Scripts/python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Có thể cài core bằng Git URL ở bản phát hành `v0.1.0` với tài khoản được cấp quyền.
Không ghi token GitHub vào requirements, source hoặc URL được commit. Khi host,
cấp quyền đọc backend bằng cơ chế secret của nền tảng và cài core trong môi trường
máy chủ. Repo này không tự tải code private bằng token tại runtime.

`.env.example` chỉ mô tả biến môi trường; ứng dụng không tự đọc file `.env`.
Nếu chưa cài core, web hiện thông báo dịch vụ xử lý chưa sẵn sàng.

## Phạm vi demo

Dữ liệu đích không dùng nhãn tham chiếu để train hoặc chọn checkpoint. Điểm kiểm
định nguồn và xác suất softmax không phải độ chính xác đã xác nhận của bệnh nhân mới.
Đây là demo nghiên cứu, không phải công cụ chẩn đoán lâm sàng.

Các file bệnh nhân được đọc trên máy chạy web. Kết quả và waveform được giữ tại
`ECG_RUNS_DIR`; cần quản lý quyền truy cập và dọn dữ liệu tại môi trường host.
