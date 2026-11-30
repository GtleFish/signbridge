# SignBridge

Nguyên mẫu hỗ trợ giao tiếp tại quầy F&B bằng ngôn ngữ ký hiệu Việt Nam (VSL). Khách ra dấu trước webcam, còn nhân viên xem yêu cầu và gửi phản hồi bằng văn bản. Model LSTM đi kèm nhận diện **27 nhãn**, mỗi nhãn tương ứng với một ký hiệu hoặc cụm động tác đã định nghĩa.

## Cài đặt và chạy trên Windows

Cần Python 3.11 và webcam gắn với máy chạy Flask. Mở PowerShell ở thư mục gốc của dự án.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "from src.data.video_to_dataset import ensure_model; ensure_model()"
.\.venv\Scripts\python.exe -m src.web.app
```

Lần thiết lập đầu tiên cần Internet để cài thư viện và tải `assets/hand_landmarker.task`. Bộ nhận diện và hai màn hình có thể chạy offline sau khi thiết lập. Mở [trang chọn màn hình](http://127.0.0.1:5000/) hoặc mở trực tiếp [màn hình khách](http://127.0.0.1:5000/customer) và [màn hình nhân viên](http://127.0.0.1:5000/staff).

- **Khách hàng** bấm **Bắt đầu ký hiệu**, thực hiện trọn cụm động tác rồi bấm **Xong ký hiệu**. Hệ thống gửi tối đa một nhãn cho mỗi lượt hoặc yêu cầu ra dấu lại.
- **Nhân viên** chọn câu trả lời nhanh hoặc nhập văn bản rồi bấm **Gửi cho khách**. Có thể dùng **Mock VSL** trong **Công cụ quầy** để thử luồng trao đổi khi chưa có webcam. Tùy chọn đọc ký hiệu của khách dùng giọng tiếng Việt cài trên máy.

Máy chủ mặc định lắng nghe ở `127.0.0.1:5000`. Để dùng hai thiết bị trong LAN nội bộ, đặt `$env:SIGNBRIDGE_HOST = "0.0.0.0"` trước khi chạy, rồi mở `http://<IP-máy-chủ>:5000` trên thiết bị còn lại. Hai đường dẫn phục vụ vai trò giao diện của một quầy.

### Gemini tùy chọn

Đặt biến môi trường `GEMINI_API_KEY` trong phiên PowerShell trước khi chạy ứng dụng. Gợi ý cần Internet và chỉ được lấy khi nhân viên bấm **Lấy gợi ý Gemini**. Nhân viên có thể sửa nội dung trước khi gửi.

## Cấu trúc dự án

| Đường dẫn | Nội dung |
|---|---|
| `src/web/` | Flask, Socket.IO, luồng webcam và hai giao diện |
| `src/web/config/presets.json` | Câu trả lời nhanh của quầy |
| `models/release/` | Model 27 nhãn, thứ tự nhãn và từ vựng dùng khi chạy |
| `src/data/`, `src/training/` | Công cụ thu thập, trích landmark và huấn luyện |
| `src/inference/`, `test_accuracy.py` | Công cụ thử nghiệm nhận diện |
| [PRD.md](PRD.md), [SRS.md](SRS.md) | Yêu cầu sản phẩm và đặc tả hệ thống |

Model mặc định nạp ba tệp đi cùng nhau là `vsl_model.keras`, `actions.npy` và `vocabulary.json`. Để thử bộ model khác, đặt `SIGNBRIDGE_MODEL_DIR` trỏ tới thư mục chứa bộ tệp đó trước khi chạy Flask.

## Kiểm thử và huấn luyện

```powershell
.\.venv\Scripts\python.exe test_accuracy.py "C:\video\bao_nhieu_tien.mp4" BAO_NHIEU_TIEN
```

Lệnh trên kiểm tra dự đoán từng cửa sổ trên một video. Để kiểm tra chốt cụm, dùng luồng **Bắt đầu ký hiệu → Xong ký hiệu** trên web. Xem số liệu FPS xử lý, FPS video và độ trễ suy luận tại [api/performance](http://127.0.0.1:5000/api/performance).

Trong lần đối chiếu ngoại tuyến trên cùng 80 clip giữ riêng, cơ chế chốt thủ công trả đúng **71 clip**, sai **1 clip** và yêu cầu thực hiện lại **8 clip**. Khả năng tổng quát hóa sang người ký và phiên quay mới cần được đo riêng.

Script `extract_new_data.py` đọc MP4 đặt trực tiếp trong `new_data/` và xuất landmark vào `data/dataset_vsl/`. Pipeline huấn luyện thử nghiệm `python -m src.training.train_model` ghi model và nhãn vào `models/`. Muốn chọn model để phát hành, hãy đánh giá trên tập giữ riêng, chuẩn bị từ vựng khớp nhãn rồi cập nhật cả bộ trong `models/release/`.

## Đưa lên GitHub

`.gitignore` giữ video, landmark, khóa API, môi trường Python, checkpoint thử nghiệm, bản ZIP và cấu hình IDE ở máy cục bộ. Git chỉ nhận bộ model phát hành trong `models/release/`. Kiểm tra danh sách tệp trước khi commit.

```powershell
git init -b main
git add --dry-run .
git add .
git diff --cached --stat
git commit -m "Initial commit for SignBridge"
git remote add origin <URL-repository-GitHub>
git push -u origin main
```

Các lệnh trên dành cho repository GitHub mới và trống. Với repository đã có commit, clone repository đó trước, rồi đưa các thay đổi vào nhánh làm việc của bản clone.
