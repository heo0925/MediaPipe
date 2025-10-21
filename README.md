# 🧠 Mediapipe Examples

이 저장소는 **Google Mediapipe**를 활용하여 얼굴, 손, 배경 분리 등의 다양한 컴퓨터 비전 예제를 담고 있습니다.  
Python과 OpenCV를 기반으로 작성되었습니다.

## 🚀 실행 방법

### 1️⃣ 가상환경 설정
```bash
python -m venv .venv
source .venv/Scripts/activate     # (Windows)
# 또는
source .venv/bin/activate         # (Mac/Linux)

### 라이브러리 설치
pip install -r requirements.txt

### 손 감지 유튜브영상
python hand_detector_youtube.py

### 얼굴감지
python face_detector.py

###인물배경 분리
python selfie_segmentation.py

