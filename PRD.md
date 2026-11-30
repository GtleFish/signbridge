# Tài liệu yêu cầu sản phẩm — SignBridge

**Sản phẩm:** Hệ thống giao tiếp hai chiều cho người khiếm thính tại quầy F&B  
**Sinh viên thực hiện:** Trần Khánh Duy · MSSV 2251220162 · Lớp 22CT4 – Chuyên ngành CNTT  
**Phiên bản:** 1.1 · 22/11/2026

| Phiên bản | Thay đổi |
|---|---|
| 0.1–1.0 | Đặc tả ban đầu cho hệ thống giao tiếp hai chiều dựa trên VSL và giọng nói. |
| 1.1 | Chốt phạm vi quầy F&B với hai màn hình. Đổi chiều nhân viên → khách thành tin nhắn văn bản qua preset hoặc nhập tay. Bổ sung Slot Filling local và gợi ý Gemini. |

## 1. Bối cảnh và người dùng

Khách khiếm thính dùng Ngôn ngữ Ký hiệu Việt Nam (VSL) để hỏi giá, yêu cầu thêm dụng cụ, chọn hình thức phục vụ, tùy chỉnh món, hỏi tiện ích hoặc nêu phương thức thanh toán. Nhân viên quầy thường cần một câu tiếng Việt dễ đọc để hiểu và phản hồi nhanh.

- **Khách** ra dấu trước webcam và kiểm tra các nhãn, ý định vừa được nhận diện trên `/customer`. Phản hồi của nhân viên hiện riêng bằng chữ lớn.
- **Nhân viên** xem ý định, các trường đã điền và gợi ý phản hồi trên `/staff`. Nhân viên gửi tin bằng nút preset hoặc ô nhập văn bản. Màn hình `/` có liên kết mở cả hai giao diện.

## 2. Luồng sản phẩm

### Khách → Nhân viên

Webcam và MediaPipe trích tọa độ bàn tay. LSTM phân loại cử chỉ local. Khi đủ điều kiện theo SRS, hai màn hình hiển thị ngay diễn giải từ Slot Filling. Khách có thể kiểm tra nhãn và bản dịch local. Nhân viên có thể bật đọc nhãn bằng giọng tiếng Việt cài trên thiết bị.

Khi lượt đã chốt, nhân viên có thể yêu cầu Gemini diễn đạt câu của khách tự nhiên hơn và đề xuất một câu trả lời tiếng Việt có dấu. Hai nội dung này hiển thị phía nhân viên. Gợi ý local có ngay trong lượt và vẫn dùng được khi Gemini không phản hồi hợp lệ trong 2,5 giây.

### Nhân viên → Khách

1. **Preset của quán.** Nhân viên chọn một nút trong nhóm như chào hỏi, phục vụ hoặc thanh toán. Thao tác bấm gửi nội dung preset đến màn hình khách. Quán quản lý danh sách trong `src/web/config/presets.json`.
2. **Nhập tay.** Nhân viên nhập nội dung, hoặc đưa gợi ý đang hiển thị vào ô nhập và chỉnh sửa, sau đó bấm **Gửi cho khách**.

Chiều này dùng văn bản có dấu, độ tương phản cao, cỡ chữ tối thiểu 24pt. Phiên bản 1.1 bỏ STT, thu micro và mọi TTS cho phản hồi nhân viên. TTS của ký hiệu khách vẫn thuộc chiều khách → nhân viên.

## 3. Mục tiêu và đo lường

| Mã | Mục tiêu | Bằng chứng chấp nhận |
|---|---|---|
| OBJ-01 | Nhận diện tập VSL thiết yếu của quầy | Bản hiện tại có 24 nhãn. Mục tiêu mở rộng vẫn là 30–50 từ hoặc cụm từ, accuracy >85% trên tập kiểm thử độc lập. |
| OBJ-02 | Phản hồi trên thiết bị phổ thông | Luồng xử lý ≥15 FPS trên laptop mục tiêu. Đo riêng thời gian hiện kết quả local và thời gian phát TTS khi giọng Việt local được bật. |
| OBJ-03 | Gửi phản hồi bằng văn bản | Kiểm thử preset và nhập tay trên hai màn hình. Nội dung màn hình khách trùng với nội dung nhân viên đã gửi. |
| OBJ-04 | Giao tiếp hai chiều tại quầy | Thực hiện hội thoại 5 lượt cơ bản. Kiểm thử mở trang khi ngắt Internet và xác nhận camera, Slot Filling, preset và nhập tay vẫn chạy qua Flask local. |
| OBJ-05 | Gợi ý tiếng Việt tự nhiên | Gemini chỉ cập nhật bên nhân viên trong hạn 2,5 giây và khi yêu cầu vẫn thuộc lượt hiện hành. Kiểm thử lỗi và phản hồi đến muộn. |

## 4. Phạm vi và ưu tiên

| Mã | Tính năng | Ưu tiên |
|---|---|---|
| FEAT-01 | Thu hình và trích Hand Landmarks. Pose Landmarks thuộc mục tiêu mở rộng của pipeline nhận diện. | MUST cho Hand Landmarks |
| FEAT-02 | Nhận diện VSL bằng mô hình chuỗi local và ánh xạ Slot Filling. | MUST |
| FEAT-03 | Đọc nhãn VSL của khách bằng TTS tiếng Việt local khi nhân viên bật và thiết bị có giọng. | MUST |
| FEAT-04 | Nhân viên gửi preset trong cấu hình quán hoặc văn bản nhập tay. | MUST |
| FEAT-05 | Hai màn hình độc lập qua Flask và Socket.IO. Chữ khách từ 24pt, tài nguyên web cục bộ. | MUST |
| FEAT-06 | Lưu lịch sử trong phiên để đối chiếu. Bản hiện tại trình bày lượt hiện tại và tin đã gửi gần nhất. | SHOULD |
| FEAT-07 | Tùy chỉnh tốc độ và giọng đọc của TTS chiều khách → nhân viên. | COULD |
| FEAT-08 | Gemini diễn đạt yêu cầu và gợi ý phản hồi có dấu, có fallback local. | SHOULD |

Phạm vi bản này là giao tiếp tại một quầy F&B. Các nghiệp vụ POS, tự tính tiền, xử lý thanh toán, dịch ngữ pháp VSL mở và triển khai nhiều quầy cách ly nằm ngoài phạm vi. Thiết bị được bố trí để nhìn rõ tay. Tài nguyên offline bao gồm model, danh mục, mẫu câu và tài nguyên trình duyệt. Gemini cần Internet.

## 5. Hướng đánh giá kỹ thuật

| Mã | Nội dung | Bằng chứng |
|---|---|---|
| TECH-01 | Tính khả thi của MediaPipe và mô hình chuỗi trên CPU | FPS xử lý thực tế, CPU, RAM và độ trễ hiển thị. |
| TECH-02 | Đánh giá nhận diện cử chỉ động | Accuracy, F1, confusion matrix và độ trễ suy luận trên tập kiểm thử tách theo người hoặc phiên quay. Có thể đối chiếu LSTM, Bi-LSTM và GRU khi có dữ liệu tương đương. |
| TECH-03 | Độ tin cậy của đồng bộ hai màn hình và làm giàu bằng Gemini | Kiểm thử mất Internet, khôi phục kết nối local, timeout và phản hồi sai lượt. |
