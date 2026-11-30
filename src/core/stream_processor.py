import time
from collections import deque, Counter

class SignBridgeStreamProcessor:
    def __init__(self, model, window_size=30, voting_size=7, threshold=0.80):
        self.model = model
        self.W = window_size          # Kích thước cửa sổ trượt (frames)
        self.B = voting_size          # Kích thước hàng đợi bỏ phiếu (windows)
        self.threshold = threshold    # Ngưỡng độ tin cậy

        self.frame_buffer = []
        self.voting_queue = deque(maxlen=self.B)
        self.last_emitted_sign = None

    def process_frame_landmarks(self, landmarks_vector):
        """
        Nhận ma trận landmark từ 1 frame webcam (63 giá trị tọa độ x,y,z)
        Trả về: (Từ VSL được nhận diện, Độ trễ ms, FPS)
        """
        start_time = time.time()

        # 1. Cập nhật Frame Buffer (Sliding Window S = 1)
        self.frame_buffer.append(landmarks_vector)
        if len(self.frame_buffer) > self.W:
            self.frame_buffer.pop(0)

        # Chưa đủ 1 cửa sổ thì tiếp tục nhận frame
        if len(self.frame_buffer) < self.W:
            return None, 0

        # 2. Suy luận thử nghiệm trên Cửa sổ W hiện tại
        # Giả lập hoặc gọi model LSTM/GRU
        pred_class, confidence = self.model.predict([self.frame_buffer])

        # 3. Lọc nhiễu / Khung hình rác
        if confidence >= self.threshold:
            self.voting_queue.append(pred_class)
        else:
            self.voting_queue.append("BACKGROUND")

        # 4. Bỏ phiếu đa số (Majority Voting)
        detected_sign = None
        if len(self.voting_queue) == self.B:
            vote_counts = Counter(self.voting_queue)
            most_common_sign, count = vote_counts.most_common(1)[0]

            if count > (self.B / 2) and most_common_sign != "BACKGROUND":
                if most_common_sign != self.last_emitted_sign:
                    self.last_emitted_sign = most_common_sign
                    detected_sign = most_common_sign

        latency_ms = (time.time() - start_time) * 1000
        return detected_sign, latency_ms
