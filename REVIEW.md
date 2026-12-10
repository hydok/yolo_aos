# REVIEW.md

AI 리뷰어(`.github/scripts/pr_reviewer.py`)가 PR을 평가할 때 읽는 팀 규칙. 머지된 PR의 사람 리뷰에서 `learn.py`가 규칙을 자동으로 덧붙인다.

## 아키텍처 및 설계 규칙

- 카메라 분석(`ImageAnalysis`)은 전용 단일 스레드 executor에서 돌리고, 결과만 Compose 상태로 넘긴다. 메인 스레드에서 추론하지 않는다.
- YOLO 입력은 letterbox(회색 패딩)로 맞춘다. 좌표를 화면으로 되돌릴 때는 `padX`/`padY`/`contentW`/`contentH`로 역변환한다.
- 라벨은 상수로 두지 않고 tflite에 붙은 Ultralytics 메타데이터(`names`)에서 읽는다.
- LiteRT는 GPU delegate를 먼저 시도하고 실패하면 CPU(4스레드)로 내려간다. 이 폴백을 제거하지 않는다.
- MediaPipe 모델은 assets에서 메모리 매핑하므로 `tflite`, `task`는 `noCompress`를 유지한다.
- 카메라 분석 루프(ImageAnalysis 콜백 등 프레임마다 실행되는 경로)에서 매 프레임 로그를 남기지 않는다. 필요하면 BuildConfig.DEBUG일 때 N프레임마다만 출력한다. (#2)

## 위험 경로 및 필수 테스트

- `app/src/main/assets/`: 모델 교체는 라이선스(Ultralytics AGPL-3.0 등)와 APK 크기에 영향. `LICENSES.md`·`README.md`를 함께 갱신해야 한다.
- `AndroidManifest.xml`: 권한 추가는 이유가 PR 설명에 있어야 한다.
- `gradle/libs.versions.toml`: LiteRT 2.x는 `litert`/`litert-api` 네임스페이스 충돌로 빌드가 깨진다. 버전 변경 시 `assembleDebug` 결과를 확인한다.
- 출력 텐서 해석(`YoloDetector`)을 바꾸면 기준 이미지로 Python(ai_edge_litert) 결과와 점수·좌표를 비교한다.
- 조정값 상수(신뢰도 임계값 등)를 바꾸면 README의 조정값 표도 같은 PR에서 함께 갱신한다. (#2)

## 과거 장애 및 주의 패턴

- 박스가 크롭 영역 밖으로 그려지던 문제: 오버레이는 콘텐츠 영역으로 `clipRect` 한 뒤 그린다.
- 깊이 맵 가장자리가 빨갛게(가깝게) 나오던 문제: letterbox 회색 테두리를 min/max 계산에서 제외한다(`EDGE`).
- 에뮬레이터의 GPU delegate는 실패한다(OpenCL 없음). 에뮬레이터 성능으로 실기기 성능을 판단하지 않는다.
