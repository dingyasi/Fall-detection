import os
import logging
import warnings

# 尽量关闭日志输出
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
warnings.filterwarnings("ignore")

logging.getLogger("mediapipe").setLevel(logging.ERROR)
logging.getLogger().setLevel(logging.ERROR)

try:
    import absl.logging
    absl.logging.set_verbosity(absl.logging.ERROR)
    try:
        logging.root.removeHandler(absl.logging._absl_handler)
    except Exception:
        pass
    absl.logging._warn_preinit_stderr = False
except Exception:
    pass

import cv2
import torch
import numpy as np
import mediapipe as mp
import time
from collections import deque
from fall_detection_train_lstm import FallDetectionLSTM


class FallDetectorLSTM:
    def __init__(self, model_path):
        try:
            self.device = torch.device("cpu")
            checkpoint = torch.load(model_path, map_location=self.device)

            self.model = FallDetectionLSTM(input_size=8)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.to(self.device)
            self.model.eval()

            self.scaler = checkpoint["scaler"]
            self.sequence_length = checkpoint["sequence_length"]

            self.mp_pose = mp.solutions.pose
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )

            self.feature_buffer = deque(maxlen=self.sequence_length)
            self.bbox = None

        except Exception as e:
            print(f"初始化失败: {str(e)}")
            raise

    def extract_features(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(frame_rgb)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            h, w, _ = frame.shape

            x_coords = [lm.x * w for lm in landmarks]
            y_coords = [lm.y * h for lm in landmarks]

            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)

            self.bbox = (int(x_min), int(y_min), int(x_max), int(y_max))

            width = x_max - x_min
            height = y_max - y_min

            height_width_ratio = height / width if width > 0 else 0
            bbox_area = width * height
            frame_area = h * w
            bbox_occupancy = bbox_area / frame_area if frame_area > 0 else 0

            features = np.array([[
                height_width_ratio,
                height_width_ratio,
                bbox_occupancy,
                width / w if w > 0 else 0,
                height / h if h > 0 else 0,
                height,
                h - y_max,
                (h - y_max) / height if height > 0 else 0
            ]], dtype=np.float32)

            features = self.scaler.transform(features)
            return features, results

        self.bbox = None
        return None, None

    def draw_skeleton(self, frame, results):
        if not results or not results.pose_landmarks:
            return

        h, w, _ = frame.shape
        landmarks = results.pose_landmarks.landmark

        if self.bbox is not None:
            cv2.rectangle(
                frame,
                (self.bbox[0], self.bbox[1]),
                (self.bbox[2], self.bbox[3]),
                (0, 0, 255),
                2
            )

        for connection in self.mp_pose.POSE_CONNECTIONS:
            start_idx, end_idx = connection

            start_point = (
                int(landmarks[start_idx].x * w),
                int(landmarks[start_idx].y * h)
            )
            end_point = (
                int(landmarks[end_idx].x * w),
                int(landmarks[end_idx].y * h)
            )

            cv2.line(frame, start_point, end_point, (255, 0, 0), 3)

        for landmark in landmarks:
            point = (int(landmark.x * w), int(landmark.y * h))
            cv2.circle(frame, point, 4, (255, 0, 0), -1)

    def _run_detection_loop(self, cap, window_name="Fall Detection"):
        frame_count = 0
        start_time = time.time()
        fall_detected = False
        fall_frames = 0
        fall_prob = 0.0

        self.feature_buffer.clear()

        fps = cap.get(cv2.CAP_PROP_FPS)
        use_video_delay = fps is not None and fps > 1

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("读取结束或无法读取画面")
                break

            frame_count += 1
            frame = cv2.resize(frame, (640, 480))

            features, results = self.extract_features(frame)

            if features is not None:
                self.feature_buffer.append(features[0])

                if len(self.feature_buffer) == self.sequence_length:
                    sequence = np.array([self.feature_buffer], dtype=np.float32)
                    sequence = torch.FloatTensor(sequence).to(self.device)

                    with torch.no_grad():
                        outputs = self.model(sequence)
                        probabilities = torch.softmax(outputs, dim=1)
                        fall_prob = probabilities[0][1].item()

                        if fall_prob > 0.3:
                            fall_frames += 2
                        else:
                            fall_frames = max(0, fall_frames - 1)

                        if fall_frames >= 3:
                            fall_detected = True
                            cv2.putText(
                                frame,
                                "FALL",
                                (frame.shape[1] // 3, frame.shape[0] // 2),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                3.0,
                                (0, 0, 255),
                                3
                            )
                        elif fall_frames == 0:
                            fall_detected = False

                        prob_text = f"Fall Prob: {fall_prob:.2f}"
                        cv2.putText(
                            frame,
                            prob_text,
                            (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255) if fall_prob > 0.3 else (0, 255, 255),
                            2
                        )

                        if fall_frames > 0:
                            duration_text = f"Fall Duration: {fall_frames} frames"
                            cv2.putText(
                                frame,
                                duration_text,
                                (10, 90),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 0, 255),
                                2
                            )

                self.draw_skeleton(frame, results)

            else:
                fall_frames = max(0, fall_frames - 1)
                if fall_frames == 0:
                    fall_detected = False
                    fall_prob = 0.0

            current_fps = frame_count / max((time.time() - start_time), 1e-6)

            cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)

            if fall_detected:
                status = "FALL Warning" if fall_prob < 0.8 else "Falling"
            else:
                status = "Normal"

            text = f"Avg FPS: {current_fps:.1f}, Frame: {frame_count} Pred: {status}"
            cv2.putText(
                frame,
                text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(window_name, frame)

            if use_video_delay:
                delay = max(1, int(1000 / fps))
            else:
                delay = 1

            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

    def detect_from_camera(self, camera_id=0):
        cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            raise ValueError(f"无法打开摄像头: {camera_id}")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self._run_detection_loop(cap, "Fall Detection (Camera)")

    def detect_from_video(self, video_path):
        if not video_path or not video_path.strip():
            raise ValueError("视频路径为空，请使用 --video 指定视频文件路径")

        if not os.path.exists(video_path):
            raise ValueError(f"视频文件不存在: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")

        self._run_detection_loop(cap, "Fall Detection (Video)")

    def release(self):
        try:
            self.pose.close()
        except Exception:
            pass


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default=r"D:\xiaoD\xiaoD_keshe\moshi_keshe\dataset\fall_detection_lstm_model.pth",
        help="LSTM模型路径"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="摄像头编号，默认0"
    )
    parser.add_argument(
        "--video",
        type=str,
        default=r"D:\xiaoD\xiaoD_keshe\moshi_keshe\dataset\output_video_2.mp4",
        help="输入视频路径；如果不传，则默认打开摄像头"
    )

    args = parser.parse_args()

    detector = FallDetectorLSTM(args.model)

    try:
        if args.video.strip():
            detector.detect_from_video(args.video)
        else:
            detector.detect_from_camera(args.camera)
    finally:
        detector.release()