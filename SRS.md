# Đặc tả yêu cầu phần mềm — SignBridge

**Phiên bản:** 1.1 · 22/11/2026  
**Bối cảnh:** Một quầy F&B, một webcam trên máy chủ và hai giao diện mở trên cùng máy hoặc trong mạng nội bộ.

## 1. Quy tắc nghiệp vụ

| Mã | Quy tắc |
|---|---|
| BR-01 | Chỉ ghi nhận cử chỉ khi phát hiện ít nhất một bàn tay liên tục từ 10 frame và đủ cửa sổ của model. Mất tay hoặc lỗi đọc frame sẽ xóa bộ đệm và phiếu vote. |
| BR-02 | Nhãn phải thắng đa số phiếu hợp lệ. Từng phiếu hỗ trợ nhãn thắng có confidence ≥0,80. Confidence phát cùng sự kiện là mức thấp nhất trong các phiếu ủng hộ nhãn thắng. Confidence thấp chỉ cập nhật trạng thái nhận diện. |
| BR-03 | Nhân viên gửi văn bản bằng preset hoặc bấm nút gửi sau khi nhập. Gợi ý được đưa vào ô nhập để nhân viên kiểm tra và gửi. Không thu mic hoặc phát âm thanh đối với tin phản hồi. |
| BR-04 | Chữ hiển thị chính trên màn hình khách từ 24pt, tương phản cao, bố cục tự xuống dòng. |
| BR-05 | Ánh sáng và khoảng cách quay do người dùng bố trí. |
| BR-06 | Gemini xử lý theo mã lượt và phiên bản trạng thái. Lượt mới, tin nhắn mới hoặc kết nối được khởi tạo lại vô hiệu hóa kết quả cũ. Timeout tính từ lúc gửi yêu cầu, tối đa 2,5 giây kể cả nhận và đọc phản hồi. |

## 2. Yêu cầu chức năng

| Mã | Yêu cầu | Tiêu chí chấp nhận |
|---|---|---|
| FR-01 | Thu webcam và cung cấp luồng video local. | `/customer` hiển thị khung camera và trạng thái dễ hiểu khi camera chưa sẵn sàng. |
| FR-02 | Trích 21 Hand Landmarks 3D mỗi tay nhìn thấy, vẽ skeleton trên hình. | Skeleton hiện khi có tay. Pose Landmarks là phần mở rộng, cần cập nhật dữ liệu và model trước khi đưa vào luồng hiện tại. |
| FR-03 | Phân loại VSL, áp dụng BR-01 và BR-02, rồi hiển thị bản dịch Slot Filling. | Cả hai màn hình cập nhật theo từng nhãn hợp lệ ngay khi nhãn được chốt. Nhãn `WIFI` đi qua cùng luồng với các nhãn model khác. |
| FR-04 | TTS tiếng Việt chiều khách → nhân viên khi bật. | Với giọng Việt cục bộ đã cài và công tắc đã bật, âm thanh nhãn bắt đầu <1 giây sau nhận diện thành công. Khi giọng không có, UI báo và vẫn hiện văn bản. |
| FR-05 | Nhân viên bấm preset theo danh mục quán. | Server tra nội dung từ cấu hình theo mã preset. Màn hình khách hiện đúng câu tương ứng. |
| FR-06 | Nhân viên nhập và gửi văn bản. | Bỏ khoảng trắng đầu/cuối, từ chối tin trống, tối đa 500 ký tự. Màn hình khách chỉ nhận nội dung tin sau thao tác gửi. |
| FR-07 | Tách `/customer` và `/staff`. | `/` có liên kết mở hai màn hình. Khách thấy camera, trạng thái, nhãn/ý định local và phản hồi riêng. Nhân viên thấy slot, câu tự nhiên, preset và ô nhập. Mock, kết nối và TTS nằm trong khu công cụ của nhân viên. |
| FR-08 | Slot Filling theo nhãn có cấu trúc. | Hỏi giá và phương thức thanh toán nằm ở hai trường. Tùy chỉnh xung đột cùng nhóm dùng giá trị mới nhất. Dụng cụ và các ý tiện ích độc lập được giữ trong lượt. |
| FR-09 | Tinh chỉnh văn bản và tạo gợi ý phản hồi tiếng Việt có dấu. | Sau khi lượt chốt, nút Gemini gửi `turnId` và `revision`. Chỉ nhận hai trường văn bản `refined_customer_text` và `staff_reply_suggestion` của yêu cầu hợp lệ theo BR-06. Fallback local khi lỗi hoặc quá hạn. |
| FR-10 | Đồng bộ trạng thái quầy bằng Socket.IO và phục hồi sau kết nối lại. | Tab mở mới nhận lượt và tin gần nhất. Hai màn hình tải được script và stylesheet local khi ngắt Internet. |

## 3. Luồng sử dụng

### UC-01 · Khách ra dấu

1. Khách mở màn hình `/customer` và ra dấu trước camera.
2. Engine nhận diện cử chỉ hợp lệ, Flask nhận sự kiện và cập nhật lượt đang mở.
3. Hai màn hình nhận snapshot. JS điền slot từ các nhãn theo đúng thứ tự và render ngay. TTS chiều khách → nhân viên có thể đọc nhãn mới trên màn hình nhân viên.
4. Lượt được chốt sau khoảng 1 giây kể từ nhãn hợp lệ cuối. Mốc này chỉ mở khả năng tinh chỉnh bằng Gemini.
5. Nếu nhân viên bấm **Lấy gợi ý Gemini**, cả câu tự nhiên và gợi ý mới chỉ hiện phía nhân viên khi kết quả còn hợp lệ.

Ngoại lệ: đưa tay ra khỏi khung sẽ đặt lại bộ đệm. Khi chưa đủ confidence, màn hình hiển thị trạng thái chưa rõ. Gemini không khả dụng thì hai màn hình giữ nội dung local.

### UC-02 · Nhân viên trả lời bằng văn bản

1. Nhân viên bấm một câu preset, hoặc chuẩn bị tin nhắn trong ô nhập và bấm **Gửi cho khách**. **Dùng gợi ý** chỉ đưa nội dung vào ô nhập.
2. Flask xác thực loại thao tác và nội dung, cập nhật snapshot.
3. Màn hình khách hiển thị tin trong vùng **Phản hồi từ nhân viên**. Màn hình nhân viên hiện tin đã gửi gần nhất. Nếu dùng lại một gợi ý chưa chỉnh sửa, server kiểm tra lượt và phiên bản vẫn hợp lệ lúc gửi.

## 4. Kiến trúc và giao diện kỹ thuật

- Web Flask nằm tại `src/web/app.py`. `conversation.py` quản lý trạng thái một quầy, phiên bản, việc chốt lượt và preset. `vsl_engine.py` phụ trách camera và suy luận. `gemini_service.py` sở hữu giao tiếp upstream và xác thực JSON.
- `vocabulary.json` là danh mục ánh xạ chung. Khi nạp model, engine kiểm tra các nhãn trong `actions.npy` có trong danh mục. Nhãn nền `BACKGROUND` chỉ phục vụ nhận diện. `presets.json` chứa mã, tiêu đề, nhóm và văn bản của quán.
- `js/core/` phụ trách giao thức local, Slot Filling, diễn giải ý định, Gemini và TTS. `js/views/` phụ trách DOM, thao tác và hiển thị theo từng màn hình.
- Model hiện tại là LSTM hai lớp, cửa sổ `(30, 252)` với vị trí 126 chiều và sai phân 126 chiều, padding khi thiếu tay. Phương án PoC một tay `(30, 63)` thuộc đặc tả thiết kế trước đây.
- Socket.IO phát `recognition` và `conversation`. Snapshot cuộc trò chuyện gồm `revision`, lượt chứa danh sách nhãn và phản hồi gần nhất. Các thao tác `staff_reply` và `mock_sign` thuộc vai trò nhân viên trên kết nối local.
- HTTP `POST /api/gemini` nhận `{turnId, revision}`. Flask lấy nhãn từ lượt đã chốt và gửi dữ liệu chữ cho Gemini. Phản hồi thành công mang cùng `turnId`, `revision` và hai trường văn bản. Browser kiểm tra lại thời hạn và phiên bản trước khi dùng dữ liệu.
- Máy chủ mặc định lắng nghe loopback. Có thể mở trên LAN nội bộ đáng tin cậy. Vai trò trên Socket.IO dùng để định tuyến thao tác trong bản một quầy. Triển khai công khai cần cơ chế xác thực và cách ly phiên phù hợp.

## 5. Yêu cầu phi chức năng

| Mã | Tiêu chí |
|---|---|
| PERF-01 | Tốc độ xử lý video ≥15 FPS trên CPU laptop Core i5 thế hệ 10 hoặc cấu hình tương đương. Đếm frame thực sự đã xử lý. |
| PERF-02 | Khi TTS local được bật và sẵn sàng, tổng thời gian từ khi hoàn tất ký hiệu đến khi âm thanh bắt đầu <1,5 giây. Đo độ trễ chữ local riêng. |
| USA-01 | Hai tác nhân có thể hoàn thành hội thoại 5 lượt. Kiểm tra chữ ≥24pt và độ dễ đọc trên màn hình khách. |
| REL-01 | Mục tiêu accuracy >85% khi mở rộng tới 30–50 nhãn, đo trên tập không dùng chọn model hoặc early stopping. Bản hiện tại có 24 nhãn. |
| REL-02 | Khi mất Internet, giao tiếp local qua camera/Slot Filling và preset/nhập tay tiếp tục chạy nếu máy khách vẫn truy cập được Flask. |

## 6. Ma trận truy vết và nghiệm thu

| PRD | SRS | Ca kiểm thử |
|---|---|---|
| OBJ-01 | FR-01–03, FR-08, REL-01 | TC-VSL-01: mất tay giữa cửa sổ; phiếu thấp; nhãn thắng và confidence đúng; danh mục đầy đủ. TC-VSL-02: hỏi giá + chuyển khoản; ít đá + không đá; mang về + Wi-Fi. |
| OBJ-02 | FR-04, PERF-01/02 | TC-PERF-01: FPS, thời gian chữ local và thời gian đến âm thanh trên máy mục tiêu. |
| OBJ-03 | FR-05/06, BR-03/04 | TC-REPLY-01: preset, tin tự nhập, bản nháp gợi ý và văn bản có dấu trên màn hình khách. |
| OBJ-04 | FR-07/10, USA-01, REL-02 | TC-UI-01: hai trình duyệt hoặc hai tab, kết nối lại, mở trang trong mạng local đã ngắt Internet, hội thoại 5 lượt. |
| OBJ-05 | FR-09, BR-06 | TC-GEMINI-01: JSON hợp lệ, quá 2,5 giây, lỗi API và phản hồi cũ sau lượt hoặc tin mới. |
