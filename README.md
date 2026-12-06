# SignBridge

SignBridge hỗ trợ giao tiếp bằng Ngôn ngữ ký hiệu Việt Nam (VSL) tại quầy F&B. Khách ra dấu trước webcam, xác nhận kết quả rồi gửi yêu cầu. Nhân viên đọc câu tiếng Việt được ghép theo luật và trả lời bằng văn bản. Bản phát hành nhận diện [25 nhãn ký hiệu](models/release/vocabulary.json) trong phạm vi nghiệp vụ tại quầy.

## Dùng thử

1. Mở trang SignBridge và chọn **Mở màn hình khách** và **Mở màn hình nhân viên** trong cùng phiên.
2. Ở màn hình khách, bấm **Bắt đầu ký hiệu**, cấp quyền webcam nếu được hỏi, thực hiện một ký hiệu rồi bấm **Xong ký hiệu**.
3. Chọn **Xác nhận** hoặc **Thực hiện lại**. Có thể xác nhận nhiều ký hiệu trước khi bấm **Gửi yêu cầu**.
4. Ở màn hình nhân viên, đọc câu ghép và các ký hiệu gốc. Chọn câu trả lời nhanh, tự soạn, hoặc dùng **Gợi ý tại quầy → Đưa vào ô soạn** để chỉnh sửa trước khi gửi.
5. Kiểm tra phản hồi trên màn hình khách.

Trên Render, cần mở link mời trước. Để dùng hai thiết bị trong cùng phiên, gửi đường dẫn màn hình khách hoặc nhân viên có `?room=…` cho người còn lại sau khi họ đã mở link mời. Các phiên lưu trong bộ nhớ của máy chủ và hết hiệu lực khi dịch vụ khởi động lại.

## Chạy local

Cần Python 3.11, webcam trên thiết bị khách và Internet ở lần cài thư viện, tải tài nguyên MediaPipe đầu tiên. Mở PowerShell ở thư mục gốc của repo.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.web.browser_assets
$env:SIGNBRIDGE_SERVER_CAMERA = "0"
.\.venv\Scripts\python.exe -m src.web.app
```

Mở [trang chọn màn hình](http://127.0.0.1:5000/), [màn hình khách](http://127.0.0.1:5000/customer) hoặc [màn hình nhân viên](http://127.0.0.1:5000/staff). `SIGNBRIDGE_SERVER_CAMERA=0` dùng cùng chế độ nhận diện trong trình duyệt như Render.

### Docker

```sh
docker compose up --build -d
```

Mở [SignBridge](http://127.0.0.1:5000/). Nếu màn hình khách có ô **Dùng webcam trên thiết bị này**, bật ô đó để dùng camera của trình duyệt. Trên Linux, nếu cần webcam máy chủ tại `/dev/video0`, dùng cấu hình bổ sung.

```sh
docker compose -f compose.yaml -f compose.camera.yaml up --build -d
```

### Hai thiết bị trong LAN

Với Flask, đặt `$env:SIGNBRIDGE_HOST = "0.0.0.0"` trước khi chạy. Với Compose, đặt `SIGNBRIDGE_BIND=0.0.0.0` trong tệp `.env` rồi khởi động lại container. Thiết bị thứ hai mở địa chỉ IP LAN của máy chủ ở cổng 5000.

Camera trình duyệt cần **HTTPS hoặc localhost**. Một cấu hình LAN đơn giản là mở màn hình khách tại `localhost` trên máy có webcam và mở màn hình nhân viên qua địa chỉ LAN trên thiết bị thứ hai. Nếu màn hình khách chạy trên thiết bị khác và dùng webcam của thiết bị đó, hãy mở qua HTTPS.

## Kiến trúc

- **Trình duyệt khách** dùng MediaPipe Hand Landmarker để trích điểm mốc, sau đó chạy LSTM trên cửa sổ 16 mẫu × 252 đặc trưng. Khung hình và điểm mốc được xử lý trên thiết bị. Trình duyệt gửi nhãn và điểm tin cậy để khách xác nhận.
- **Flask và Socket.IO** phục vụ ứng dụng và đồng bộ yêu cầu, phản hồi theo phiên.
- **Trình duyệt nhân viên** nhóm các nhãn đã xác nhận theo nghiệp vụ, ghép câu tiếng Việt và hiển thị gợi ý phản hồi theo mẫu. Ví dụ, `IT_CAY` và `IT_DA` tạo thành “Khách yêu cầu ít cay, ít đá.”

Bộ mô hình trong [`models/release/`](models/release/) gồm `vsl_model.keras`, `actions.npy` và `vocabulary.json`. Nếu cần chạy một bộ thử nghiệm, đặt `SIGNBRIDGE_MODEL_DIR` trỏ tới thư mục có đủ ba tệp tương ứng.

## Triển khai và CI/CD

[GitHub Actions](.github/workflows/docker.yml) build Docker và kiểm tra cả chế độ local lẫn cấu hình cloud. Khi `main` vượt qua kiểm tra, workflow phát hành image `ghcr.io/gtlefish/signbridge` với tag `latest` và `sha-<commit>`. Nếu tự vận hành bằng Compose, đặt `SIGNBRIDGE_IMAGE` trỏ tới tag muốn dùng, đăng nhập GHCR nếu package riêng tư, rồi chạy `docker compose pull` và `docker compose up -d --no-build`.

Render lấy mã từ nhánh `main`. [`render.yaml`](render.yaml) tạo Docker Web Service và bật tự triển khai sau khi CI thành công. Tạo Blueprint từ repo nếu cần dựng dịch vụ mới. Khóa `SIGNBRIDGE_PUBLIC_INVITE` nằm trong phần **Environment** trên Render. Người thử mở link dạng `https://<tên-dịch-vụ>.onrender.com/join#<khóa-mời>`. Dịch vụ gói Free có thể mất thêm thời gian để khởi động lại sau khi không sử dụng.

## Kiểm thử và kết quả

Thử luồng webcam đầy đủ trên hai màn hình cùng phiên. Có thể dùng ba tình huống **Mang về**, **Ít cay và ít đá**, **Hỏi giá rồi Chuyển khoản** để kiểm tra nhận diện, câu ghép và phản hồi.

Bản phát hành chốt đúng **91/125 clip demo webcam** và **83/92 clip gốc** khi phát lại ngoại tuyến. Các tập này chia theo clip. Trong một phép thử riêng, mô hình LSTM huấn luyện lại từ đầu chốt đúng **3/25 clip của một người ký được giữ ngoài tập huấn luyện**, chốt sai 2 và yêu cầu ký lại 20. Đây là kết quả của checkpoint thử nghiệm trên một người ký.

Để kiểm tra dự đoán theo cửa sổ của một video, chạy lệnh sau và thay đường dẫn, mã nhãn bằng video cần thử.

```powershell
.\.venv\Scripts\python.exe test_accuracy.py "C:\video\bao_nhieu_tien.mp4" BAO_NHIEU_TIEN
```

Trong chế độ webcam máy chủ, [`/api/performance`](http://127.0.0.1:5000/api/performance) trả số liệu như `tracking_fps` và `camera_reported_fps`.

## Dữ liệu và tái lập

Mã trích điểm mốc và huấn luyện nằm trong [`src/data/`](src/data/) và [`src/training/`](src/training/). Để thử pipeline huấn luyện theo clip, đặt video MP4 hoặc MOV trong `new_data/<NHÃN>/` rồi chạy:

```powershell
.\.venv\Scripts\python.exe extract_new_data.py models/training
.\.venv\Scripts\python.exe -m src.training.train_model models/training
```

Pipeline này so sánh hai biến thể LSTM cửa sổ 30 khung hình trên cùng phân hoạch, ghi `split.json` và `evaluation.json`. Với phép thử người ký mới, hãy để toàn bộ video của người đó **ngoài cây thư mục dùng để trích dữ liệu huấn luyện**, kể cả các tệp đặt thẳng trong `new_data/`. Chỉ chạy tập đó sau khi chốt checkpoint bằng validation. Dữ liệu thô, báo cáo Word và CSV từng lượt được lưu riêng ngoài repo.

Để thu clip demo cục bộ, bật `SIGNBRIDGE_SERVER_CAMERA=1` và `SIGNBRIDGE_DEMO_RECORDING=1` trước khi chạy Flask. Mỗi lượt được lưu dưới `data/demo_recordings/` cùng `gesture.mp4` và `clip.json`. Đặt lại `SIGNBRIDGE_DEMO_RECORDING=0` khi thu xong. Dùng lệnh dưới đây để phát lại và chấm các clip đã gắn nhãn.

```powershell
.\.venv\Scripts\python.exe -m src.inference.evaluate_demo
```

Có thể truyền `--model-dir` để thử bộ mô hình khác, hoặc `--unmirror` để xử lý clip cũ bị lật trái–phải. Với webcam máy chủ xuất ảnh đúng chiều, đặt `SIGNBRIDGE_UNMIRROR_CAMERA=0` khi chạy Flask.
