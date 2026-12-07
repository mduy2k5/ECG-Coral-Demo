# ECG CORAL Demo

Web demo phát hiện đỉnh R, thích nghi mô hình bằng CORAL và phân loại nhịp tim
N/S/V/F/Q cho một bệnh nhân mỗi lượt.

## Luồng sử dụng

1. Chọn một file `.hea` và các `.dat` cùng bệnh nhân.
2. Chọn 30 giây hoặc 1 phút ECG, mặc định 1 phút. Bấm **Nạp dữ liệu** để tự phát hiện R.
3. Bấm **Huấn luyện & dự đoán** ở dưới biểu đồ, bên phải. Hộp nổi cho chỉnh cấu hình
   trước khi bấm **Bắt đầu**.
4. Kéo ngang trên ECG hoặc dùng thanh trượt để xem các nhịp có màu theo dự đoán.
   **Chi tiết** mở số liệu, bảng nhịp và các file tải xuống.

Mỗi lượt khởi tạo mô hình mới, học nguồn có nhãn rồi căn chỉnh CORAL với ECG
đích không nhãn. Không dùng checkpoint LOPO làm trọng số đầu vào.
Mặc định khởi điểm: 30 epoch, batch 32, tối đa 64 lô/epoch, lr 1e-4,
5 epoch học nguồn trước CORAL và 10 epoch tăng dần CORAL đến 0.05.
Cần tự test thời gian và chất lượng; đây chưa phải cấu hình đã xác nhận hội tụ.

## Public UI và private core

Repo này chỉ chứa giao diện, biểu đồ và adapter kết nối gói xử lý `ecg_coral_core`.
Mã phát hiện R, mô hình, trích đặc trưng, huấn luyện và kiểm thử nằm trong repo
private `mduy2k5/ECG-Coral-Demo-Backend`. Core chạy trên cùng máy chủ dưới dạng
gói Python; chưa cần một dịch vụ API riêng.

Checkpoint, cache nguồn, ECG và kết quả từng lượt không được đưa lên repo public.
Backend private đóng gói cache nguồn; cần cài core và cung cấp đường dẫn nguồn cho máy chạy.
Repo public không đủ để train nếu chưa cài core và cấp tài nguyên private.

## Chạy cho người có quyền backend

Dùng Python 3.12 và môi trường ảo. Clone hai repo cạnh nhau rồi cài:

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe -m pip install -e "../ECG-Coral-Demo-Backend[train]"
$env:ECG_SOURCE_ARCHIVE = "<duong-dan-tuyet-doi>/ECG-Coral-Demo-Backend/deploy/p2/index.json"
$env:ECG_RUNS_DIR = "<thu-muc-rieng>/ecg-runs"
./.venv/Scripts/python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Luồng v2 cần core từ checkout đã cập nhật; tag `v0.1.0` còn là giao thức fine-tune cũ.
Không ghi token GitHub vào requirements, source hoặc URL được commit. Khi host,
cấp quyền đọc backend bằng cơ chế secret của nền tảng và cài core trong môi trường
máy chủ. Repo này không tự tải code private bằng token tại runtime.

`.env.example` chỉ mô tả biến môi trường; ứng dụng không tự đọc file `.env`.
Nếu chưa cài core, web hiện thông báo dịch vụ xử lý chưa sẵn sàng.

## Phạm vi demo

Dữ liệu đích không dùng nhãn tham chiếu để train hoặc chọn mô hình. Điểm kiểm
định nguồn và xác suất softmax không phải độ chính xác đã xác nhận của bệnh nhân mới.
Đây là demo nghiên cứu, không phải công cụ chẩn đoán lâm sàng.

Các file bệnh nhân được đọc trên máy chạy web. Kết quả và waveform được giữ tại
`ECG_RUNS_DIR`; cần quản lý quyền truy cập và dọn dữ liệu tại môi trường host.

Mô hình tốt nhất của lượt train được giữ trong RAM để dự đoán; không lưu file
checkpoint và không có nút tải trọng số. Các file tải xuống là báo cáo JSON/CSV.

## Sửa UI và đưa lên web

Đây là nguồn duy nhất của UI. Sửa các file giao diện/CSS ở đây rồi push public.
Backend private tải UI từ commit được chỉ định trong `frontend.lock.json`, xác
minh checksum và cache trên host; không còn duy trì bản sao giao diện.

Sau khi push UI, tại repo Backend chạy:

```powershell
python deploy/pin_frontend.py FULL_PUBLIC_COMMIT_SHA
```

Commit/push lock mới và reboot app Streamlit để triển khai. UI không tự động
chạy mọi thay đổi trên `main`; có thể pin lại commit cũ để quay về phiên bản cũ.
Nếu UI cần thêm dependency Python, cập nhật requirements của host trong Backend.


## Giao diện hiện hành

Giao diện được tích hợp từ Web UI commit `d78c5aa`: header và ba bước xử lý,
khối bản ghi, hộp cấu hình, phân bố nhãn và timeline đồng bộ kéo/slider.
Bản chính thức đọc nội dung WFDB và phát hiện R thật; không có dữ liệu mẫu,
bộ chọn trạng thái giả, hoặc thao tác bỏ qua train. Nút **Bắt đầu** tạo worker
CORAL; chỉ kết quả hoàn tất mới hiện phân bố và nhãn dự đoán.

`ecg_timeline.py` và `ecg_timeline_component/` là thành phần trình bày biểu đồ.
Các file HTML/JS/Plotly đi kèm cần được giữ cùng nhau khi triển khai. Backend
xác minh checksum cả các file này khi tải UI từ commit được ghim.
