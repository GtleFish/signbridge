# SignBridge

Nguyên mẫu hỗ trợ giao tiếp tại quầy F&B bằng ngôn ngữ ký hiệu Việt Nam (VSL). Khách ra dấu trước webcam, còn nhân viên xem yêu cầu và gửi phản hồi bằng văn bản. Model LSTM đi kèm nhận diện **25 nhãn**, mỗi nhãn tương ứng với một ký hiệu hoặc cụm động tác đã định nghĩa.

## Cài đặt và chạy trên Windows

Cần Python 3.11 và webcam gắn với máy chạy Flask. Mở PowerShell ở thư mục gốc của dự án.

```powershell
git clone https://github.com/GtleFish/signbridge.git signbridge
cd signbridge
```

Nếu đã có mã nguồn, chạy trực tiếp các lệnh sau từ thư mục dự án.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.web.browser_assets
.\.venv\Scripts\python.exe -m src.web.app
```

Lần thiết lập đầu tiên cần Internet để cài thư viện và tải MediaPipe cho Python và trình duyệt. Bộ nhận diện và hai màn hình có thể chạy trên mạng nội bộ sau khi thiết lập. Mở [trang chọn màn hình](http://127.0.0.1:5000/) hoặc mở trực tiếp [màn hình khách](http://127.0.0.1:5000/customer) và [màn hình nhân viên](http://127.0.0.1:5000/staff).

- **Khách hàng** bấm **Bắt đầu ký hiệu**, thực hiện trọn cụm động tác rồi bấm **Xong ký hiệu**. Hệ thống đề xuất tối đa một nhãn cho mỗi lượt hoặc yêu cầu ra dấu lại. Khách xác nhận các ký hiệu rồi bấm **Gửi yêu cầu** khi đã đủ ý.
- **Nhân viên** chọn câu trả lời nhanh hoặc nhập văn bản rồi bấm **Gửi cho khách**. Để thử khi chưa có webcam, mở **Công cụ giả lập và chẩn đoán** trên màn hình nhân viên và chọn một ký hiệu trong mục **Giả lập ký hiệu**. Tùy chọn đọc ký hiệu dùng giọng tiếng Việt cài trên thiết bị mở màn hình nhân viên.

Máy chủ mặc định lắng nghe ở `127.0.0.1:5000`. Để dùng hai thiết bị trong LAN nội bộ, đặt `$env:SIGNBRIDGE_HOST = "0.0.0.0"` trước khi chạy, rồi mở `http://<IP-máy-chủ>:5000` trên thiết bị còn lại. Hai đường dẫn phục vụ vai trò giao diện của một quầy.

### Phiên giao tiếp riêng

Các phiên có yêu cầu, phản hồi và gợi ý Gemini riêng. Khi truy cập trực tiếp máy chủ qua địa chỉ nội bộ, đường dẫn `/customer` và `/staff` mở phiên mặc định.

Khi mở link mời công khai, mỗi trình duyệt tự nhận một phiên riêng. Mở lại link mời trên cùng trình duyệt sẽ về phiên cũ khi phiên còn hiệu lực. Để người khác cùng vào phiên, gửi đường dẫn khách hoặc nhân viên có `?room=…` sau khi họ đã mở link mời.

Ở màn hình khách, chọn **Dùng webcam trên thiết bị này** để nhận diện trong trình duyệt qua HTTPS hoặc localhost. Khi vào qua link mời công khai, màn hình khách tự dùng chế độ này. Sau khi khách cấp quyền camera, trình duyệt chạy MediaPipe và LSTM trên thiết bị, vẽ khung xương tay, rồi gửi nhãn và điểm tin cậy cho máy chủ để khách xác nhận. Khung hình và landmark được xử lý tại thiết bị.

Chế độ webcam trình duyệt tự sửa ảnh gương cho cả hình xem trước và khung hình đưa vào MediaPipe.

Các trình duyệt có thể nhận diện đồng thời. Chế độ webcam gắn với máy chủ hỗ trợ một lượt ký hiệu tại một thời điểm và dùng cho chức năng ghi clip demo. Dữ liệu phiên lưu trong bộ nhớ và bị xóa khi máy chủ khởi động lại. Hãy chia sẻ đường dẫn phiên với người tham gia.

Nếu chạy mọi lượt nhận diện trong trình duyệt, đặt `SIGNBRIDGE_SERVER_CAMERA=0` trước khi chạy Flask để webcam của laptop cũng có thể được trình duyệt sử dụng.

### Gemini tùy chọn

SignBridge diễn đạt yêu cầu từ các ký hiệu đã xác nhận ngay trên máy. Để bật gợi ý phản hồi qua Gemini, đặt khóa trong phiên PowerShell trước khi khởi động Flask.

```powershell
$env:GEMINI_API_KEY = "<khóa API của bạn>"
.\.venv\Scripts\python.exe -m src.web.app
```

Khi có Internet, nhân viên có thể bấm **Gợi ý trả lời với Gemini**, đưa bản nháp vào ô soạn rồi chỉnh sửa trước khi gửi.

## Docker và CI/CD

Chạy từ thư mục gốc trên máy có Docker và Docker Compose. Image CI chạy trên Linux x86-64, kèm model phát hành và MediaPipe Hand Landmarker.

```sh
docker compose up --build -d
```

Mở [SignBridge](http://127.0.0.1:5000/) rồi dùng **Giả lập ký hiệu** trên màn hình nhân viên. Trên máy Linux có webcam tại `/dev/video0`, dùng cấu hình bổ sung để cấp webcam cho container.

```sh
docker compose -f compose.yaml -f compose.camera.yaml up --build -d
```

Để dùng hai thiết bị trong cùng LAN, đặt `SIGNBRIDGE_BIND=0.0.0.0` trong tệp `.env` ở thư mục gốc rồi chạy lại Compose. Có thể đặt `GEMINI_API_KEY` và `SIGNBRIDGE_DEMO_RECORDING` trong cùng tệp. Video demo được lưu tại `data/demo_recordings/` trên máy chủ.

[GitHub Actions](.github/workflows/docker.yml) build và chạy thử container trên pull request và khi cập nhật `main`. Sau khi kiểm tra thành công trên `main`, workflow phát hành image lên `ghcr.io/gtlefish/signbridge` với hai tag `latest` và `sha-<commit>`.

Để cập nhật máy chạy SignBridge, đặt `SIGNBRIDGE_IMAGE=ghcr.io/gtlefish/signbridge:latest` trong `.env` rồi chạy các lệnh dưới đây. Nếu package ở chế độ riêng tư, đăng nhập GHCR trước khi pull.

```sh
docker compose pull
docker compose up -d --no-build
```

Nếu máy có webcam Linux, thêm `-f compose.yaml -f compose.camera.yaml` sau `docker compose` ở cả hai lệnh. Workflow tự phát hành image, còn máy chạy SignBridge được cập nhật khi thực hiện các lệnh trên.

### Triển khai từ GitHub lên Render

Kết nối repo GitHub với Render và tạo **Blueprint** từ nhánh `main`. Tệp [`render.yaml`](render.yaml) cấu hình Docker Web Service, nhận diện trong trình duyệt và tự triển khai sau khi GitHub Actions kiểm tra thành công. Blueprint chọn gói Free, có thể chờ lâu hơn khi mở lại sau khoảng thời gian không sử dụng.

Render tạo khóa `SIGNBRIDGE_PUBLIC_INVITE` trong mục **Environment** của dịch vụ. Gửi cho người dùng đường dẫn `https://<tên-dịch-vụ>.onrender.com/join#<khóa-mời>`. Sau khi mở link, mỗi trình duyệt sẽ có phiên riêng. Phiên lưu trong bộ nhớ của một worker và hết hiệu lực khi dịch vụ khởi động lại.

## Cấu trúc dự án

- [`src/web/`](src/web/) chứa ứng dụng Flask, Socket.IO, luồng webcam và hai giao diện.
- [`src/web/config/presets.json`](src/web/config/presets.json) chứa các câu trả lời nhanh của quầy.
- [`models/release/`](models/release/) chứa model LSTM, thứ tự nhãn và [từ vựng của 25 nhãn](models/release/vocabulary.json).
- [`src/data/`](src/data/) và [`src/training/`](src/training/) chứa công cụ thu thập, trích landmark và huấn luyện.
- [`src/inference/`](src/inference/) và [`test_accuracy.py`](test_accuracy.py) chứa công cụ thử nghiệm nhận diện.

Model mặc định nạp ba tệp đi cùng nhau là `vsl_model.keras`, `actions.npy` và `vocabulary.json`. Để thử bộ model khác, đặt `SIGNBRIDGE_MODEL_DIR` trỏ tới thư mục chứa bộ tệp đó trước khi chạy Flask.

## Kiểm thử nhận diện

Màn hình khách tự ghi số đo khi người dùng hoàn tất lượt ký hiệu bằng webcam trình duyệt. Sau khi thử xong, bấm **Tải CSV** ở mục **Kết quả thử nghiệm** trước khi đóng hoặc tải lại tab. Bảng ghi nhãn đề xuất, số khung hình đã qua MediaPipe, FPS và thời gian từ **Xong ký hiệu** đến lúc giao diện khách cập nhật. Hai cột `scenario` và `expected_label` để trống. Lượt có nhãn đề xuất mang trạng thái `ungraded`, lượt chưa nhận diện được mang trạng thái `retry`.

Nếu màn hình nhân viên cùng phiên đang mở, cột `submit_to_staff_ack_ms` ghi thời gian từ lúc khách bấm gửi đến khi khách nhận xác nhận sau khi giao diện nhân viên cập nhật. Phép đo bao gồm đường truyền trả về. Ô trống nghĩa là chưa nhận xác nhận trong 15 giây hoặc lượt chưa được gửi. Với một yêu cầu gồm nhiều ký hiệu, dùng `request_id` để chỉ tính độ trễ gửi một lần. Kết quả lưu trong tab, chỉ có số đo và nhãn, không lưu hình ảnh hoặc điểm mốc.

```powershell
.\.venv\Scripts\python.exe test_accuracy.py "C:\video\bao_nhieu_tien.mp4" BAO_NHIEU_TIEN
```

Webcam được yêu cầu chạy ở 30 FPS. Chuỗi landmark liên tục được quy về 30 mẫu/giây trước khi vào LSTM để giảm ảnh hưởng khi tốc độ webcam dao động. Trong trang chẩn đoán, `tracking_fps` là tốc độ xử lý đo được và `camera_reported_fps` là tốc độ driver báo.

Lệnh trên kiểm tra dự đoán từng cửa sổ trên một video. Để kiểm tra chốt cụm, dùng luồng **Bắt đầu ký hiệu → Xong ký hiệu** trên web. Xem số liệu FPS xử lý, FPS video và độ trễ suy luận tại [api/performance](http://127.0.0.1:5000/api/performance).

## Huấn luyện model

Đặt clip MP4 hoặc MOV vào `new_data/<NHÃN>/`, mỗi video là một lần ghi độc lập. Mẫu đặt trực tiếp dưới `new_data/` với tên trùng nhãn được giữ cho tập train.

```powershell
.\.venv\Scripts\python.exe extract_new_data.py models/training
.\.venv\Scripts\python.exe -m src.training.train_model models/training
```

Pipeline loại clip trùng nội dung, chia theo clip gốc thành train, validation và test, sau đó tạo các cửa sổ 30 frame. Bản `augmented` tạo thêm một biến thể cho mỗi cửa sổ train bằng cách đổi nhẹ tốc độ, xoay và thêm nhiễu landmark. Vận tốc được tính lại sau biến đổi. Hai bản `baseline` và `augmented` dùng chung validation và test.

Kết quả gồm `split.json`, `evaluation.json` và bộ model tương ứng dưới mỗi thư mục thử nghiệm. Chọn bộ theo macro F1 trên validation, dùng test để báo cáo và sao chép đồng bộ cả ba tệp vào `models/release/` khi phát hành. Kết quả trên các clip của cùng người quay cần được bổ sung bằng thử nghiệm webcam với người mới.

Để huấn luyện một bản thử nghiệm cho webcam có FPS thấp và so sánh với model mặc định, chạy:

```powershell
.\.venv\Scripts\python.exe -m src.training.train_model models/training --webcam --output models/training-webcam
```

Bản thử nghiệm thêm cửa sổ mô phỏng 15 và 24 FPS vào tập train, chọn checkpoint theo macro F1 trên validation mô phỏng 15 FPS, rồi so sánh hai model ở 15, 24 và 30 FPS trên cùng tập test. Bộ model thử nghiệm nằm dưới `models/training-webcam/webcam/`.

## Ghi và kiểm thử phiên demo webcam

Ghi video demo mặc định tắt. Để bật lại khi cần thu dữ liệu, đặt `$env:SIGNBRIDGE_DEMO_RECORDING = "1"` trước khi khởi động Flask. Khi chế độ ghi được bật, ở màn hình `/customer`, bấm **Bắt đầu ký hiệu** để quay và **Xong ký hiệu** để lưu. Có thể chọn trước **Nhãn đúng để chấm clip**. Mỗi lượt đã lưu có một thư mục dưới `data/demo_recordings/`, chứa `gesture.mp4` và `clip.json` với nhãn nếu có, thời điểm từng khung hình và kết quả nhận diện trực tiếp. Clip vượt giới hạn 8 giây hoặc 192 MiB được đánh dấu cắt ngắn và được loại khi tính điểm. Các clip nằm trên máy chạy Flask, ngoài dữ liệu train mặc định.

Để tắt ghi video, đặt `$env:SIGNBRIDGE_DEMO_RECORDING = "0"` trước khi khởi động Flask. Nếu muốn chấm clip đã quay khi chưa chọn nhãn, điền mã nhãn đúng vào `expected_label` trong `clip.json` trước khi chạy đánh giá. Clip chưa gắn nhãn vẫn được phát lại và báo dự đoán riêng.

Chạy đánh giá trên các clip đã ghi:

```powershell
.\.venv\Scripts\python.exe -m src.inference.evaluate_demo
```

Báo cáo JSON trong `data/demo_recordings/` gồm nhãn đúng, kết quả trực tiếp và kết quả khi chạy lại video, cùng số lượt chốt đúng, chốt sai và yêu cầu làm lại. Phát lại dùng nhịp khung hình đã lưu và cùng quy tắc chốt với ứng dụng. Video nén, trạng thái theo dõi khởi tạo riêng cho mỗi clip và lịch xử lý trực tiếp có thể làm kết quả phát lại khác kết quả lúc quay. Dùng `--model-dir` để so sánh một bộ model khác trên cùng clip.

### Hướng ảnh webcam

Khi dùng model mặc định, Flask tự sửa ảnh gương của webcam trước khi nhận diện và lưu video. Nếu webcam xuất ảnh đúng chiều, đặt `$env:SIGNBRIDGE_UNMIRROR_CAMERA = "0"` trước khi chạy Flask. Nếu dùng model khác với webcam xuất ảnh gương, đặt biến này thành `"1"`. Kích thước cửa sổ nhận diện được đọc từ model.

Với các clip cũ bị lật trái–phải, chạy lại công cụ đánh giá như dưới đây. Tùy chọn `--unmirror` giữ nguyên MP4 trên đĩa và bỏ qua việc lật với clip đã được đánh dấu `camera_unmirrored`.

```powershell
.\.venv\Scripts\python.exe -m src.inference.evaluate_demo --clips "C:\video\demo" --unmirror
```
