## Summary
<!-- 무엇을, 왜 바꿨는지 1~3줄 -->

## Test Plan
<!-- 확인한 명령과 기기. 예: ./gradlew :app:assembleDebug, 에뮬레이터/실기기에서 YOLO 검출 화면 확인 -->
- [ ] `./gradlew :app:assembleDebug` 통과
- [ ] 실기기 또는 에뮬레이터에서 바뀐 화면 확인

## 체크
- [ ] 모델 파일(`assets/*.tflite`, `*.task`)을 바꿨다면 `LICENSES.md`와 `README.md` 모델 표를 함께 고쳤다
- [ ] 카메라 권한·매니페스트 변경이 없다 (있다면 이유를 Summary에 적었다)
