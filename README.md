# FitCheck — 사이즈 정보를 반영한 가상 피팅 앱

종합설계프로젝트(캡스톤). 사용자 사진과 옷 사진을 합성해 입은 모습을 보여주고,
옷 치수표와 입력한 신체 치수를 비교해 S/M/L을 추천한다.

모델은 **직접 구동(self-hosted)** 한다. 외부 합성 API는 쓰지 않는다.

> - 전체 진행 현황·실험 결과·판단 근거: **[docs/PLAN.md](docs/PLAN.md)**
> - 팀원 각자 모델 하나씩 조사·실험하는 규약: **[docs/MODEL_STUDY.md](docs/MODEL_STUDY.md)**
> - 환경 함정 모음: **[docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)**
> - 시장조사 기반 총장 분류·기장 선호·집계 데이터와 PR22 소매 통합: **[docs/LENGTH_FIT_REFERENCE.md](docs/LENGTH_FIT_REFERENCE.md)**
> - 기본값을 유지하는 선택형 가슴 비교·집계와 한계: **[docs/MARKET_CHEST_EXPERIMENT.md](docs/MARKET_CHEST_EXPERIMENT.md)**

## 팀원용 빠른 시작 — 데모 보기

[![Colab에서 열기](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jhjung03eee/virtual-fitting-app/blob/master/notebooks/run_app.ipynb)

1. 위 배지를 눌러 Colab에서 `notebooks/run_app.ipynb` 를 연다
2. **런타임 → 런타임 유형 변경 → GPU (T4)**
3. 셀을 위에서부터 실행 → 마지막 셀 출력의 **공개 링크**를 연다. 기본은 Gradio이며, 마지막 실행 셀에서 `ngrok`도 선택할 수 있다.

최초 1회 설치·가중치 내려받기에 약 5분. 합성은 T4 기준 한 장 약 50초.
사진은 **정면 · 팔은 몸에서 주먹 하나 간격 · 머리부터 발끝까지 화면 가득** 이어야 한다
(앱이 올리는 순간 검사해서 안내한다).

Gradio 공유 서버에 연결하지 못하면 마지막 실행 셀의 `SHARE_MODE`를 `ngrok`으로 바꾸고
재실행한다. 본인의 [ngrok Authtoken](https://dashboard.ngrok.com/get-started/your-authtoken)을
숨김 입력하며, 토큰은 해당 앱 자식 프로세스에만 전달한다. 코드·노트북 출력·저장소에는
기록하지 않는다. Gradio를 선택하면 ngrok 토큰은 필요 없다. Kaggle 노트북도 같은 방식이다.
같은 ngrok 주소를 로컬 PC와 Colab에서 동시에 사용하면 `ERR_NGROK_334`가 발생할 수 있으므로
앞서 사용하던 연결을 종료한 뒤 실행한다. [pyngrok 공식 Colab 예시](https://pyngrok.readthedocs.io/en/latest/integrations.html#google-colaboratory).

## 진행 상황

- [x] 합성 모델 구동·비교: CatVTON → HR-VITON → 하이브리드 → **FASHN VTON v1.5 채택**, FitDiT 비교 후 보류
- [x] 환경 구성 문제 전부 규명·문서화 → `docs/ENVIRONMENT.md`
- [x] 속도/품질 실험: 정밀도·스텝·guidance 실측, Kaggle T4 2장 병렬 실험 커널
- [x] 옷 치수표 대비 여유분 계산 → S/M/L 추천 (사용자 입력 방식, 단위 테스트)
- [x] 사진 자세·거리 검사(`app/photo_check.py`)를 앱에 연결
- [x] **앱에 FASHN 연결 + 실제 GPU에서 합성·사이즈 추천·서버 기동 검증** (docs/PLAN.md F-17)
- [x] 옷 사진 검사(`app/garment_check.py`)를 FASHN 기준으로 고쳐 앱에 연결 + 후보 여러 장 생성 (F-23)
- [x] "사이즈만 추천받기" 버튼 · 판정 항목 확정(상의 총장·어깨·가슴, 하의 총장·허리), 신체 치수만으로 추천 (F-24·F-29·F-30)
- [ ] 팀원 착용 기록으로 사이즈 추천 정확도 측정 (`scripts/eval_size_fit.py`, F-24)
- [ ] 촬영 가이드대로 찍은 새 전신 사진으로 **하의(바지)** 확인 (F-12)
- [ ] 고성능 GPU(A100 등)에서 속도 측정, 시연 환경 확정
- [ ] 모바일 앱 UI + 추론 서버 분리

## 모델 구성

| 역할 | 사용 |
|---|---|
| 가상 피팅 합성 (**현재**) | [FASHN VTON v1.5](https://github.com/fashn-AI/fashn-vton-1.5) (Apache-2.0, 마스크 없이 픽셀 공간 생성) |
| 기본 설정 | fp16 · 25스텝 · torch.compile · guidance 2.5 (`app/fashn_core.py`, 근거는 docs/PLAN.md F-11·F-13·F-14·F-20~F-22) |
| 가상 피팅 합성 (이전) | [CatVTON](https://github.com/Zheng-Chong/CatVTON) — `app/tryon_core.py` 에 남아 있음(벤치마크·과거 실험 재현용) |
| 사진 자세·거리 검사 | MediaPipe Pose (`app/photo_check.py`) |
| 사이즈 추천 | 치수표 대비 여유분 계산 (`app/size_fit.py`, `app/body_profile.py`) |

## 구성

```
app/fashn_core.py          합성 엔진 (FASHN). 앱·실험이 공유하는 기본값
app/gradio_app.py          웹 데모 화면 (합성 + 사진 검사 + 사이즈 추천)
app/app_server.py          실제 앱의 Gradio/ngrok 공유 연결 및 종료 정리
app/ui_style.py            데모 화면 스타일 (색·글꼴·사이즈 추천 카드)
app/photo_check.py         인물 사진 자세·거리·역광 검사 (GPU 불필요)
app/garment_check.py       옷 사진 배경·해상도·착용컷 검사 (경고만, GPU 불필요)
app/size_fit.py            치수표 대비 여유분 계산 → S/M/L 추천
app/tryon_core.py          CatVTON 추론 (과거 실험 재현용)
notebooks/run_app.ipynb    Colab에서 데모 띄우기
kaggle_*/                  Kaggle 커널로 돌린 실험 기록 (모델 비교·속도·품질)
docs/PLAN.md               진행 현황과 모든 실험 결과·판단 근거
data/samples/results/      실험 결과 이미지 (커밋 제외)
```

## 휴대폰 QR 촬영과 사진 검사

‘01 사진’의 **휴대폰으로 촬영하기**를 누르면 QR이 나온다. 휴대폰으로 스캔한 뒤
카메라 켜기 → 촬영 → **이 사진 사용하기**를 누르면 서버에서 기존 사진 검사를 실행한다.
화면 위의 **전면 카메라 / 후면 카메라** 버튼으로 방향을 선택한다. 촬영 시작 전에도 선택할 수 있으며,
켜진 상태에서 다른 방향을 누르면 카메라를 전환한다. 전신 가이드, 즉시/5초/10초 촬영을 지원한다.
촬영 화면과 저장 사진은 세로 **3:4**다. 카메라가 가로 영상을 보내도 중앙을 잘라
화면에 보이는 영역을 저장하며, 인물 비율을 늘이거나 찌그러뜨리지 않는다.
머리·발끝 기준선과 전신 윤곽은 위치 안내용이며 몸을 윤곽에 정확히 맞출 필요는 없다.
검사 결과와 가이드 표시를 휴대폰에서 확인할 수 있고, 재촬영이 필요한 사진은 다시 찍을 수 있다.
검사 통과 후 연결된 PC의 **인물 사진 / 사진 검사 결과** 칸이 자동으로 갱신된다.
PC는 QR 연결 중에 1초 간격으로 결과를 확인한다. 두 이미지가 표시됐다는 브라우저 확인 후
서버의 대기 사진을 지운다. 응답/이미지 로딩이 끊기면 같은 전달 ID로 자동 재시도한다.
휴대폰에도 **PC 등록 완료**가 표시된다. 완료 상태만 QR 만료까지 보관해 재전송을 중복 처리하지 않는다.
완료 후에도 같은 QR의 유효시간 안에서는 **다른 사진 촬영하기**로 새 사진을 보낼 수 있다.
새 사진이 검사를 통과하면 PC의 사진과 검사 결과를 함께 교체하며, 거절되면 기존 PC 사진을 유지한다.
이미 끝난 사진 검사는 다시 실행하지 않는다. PC에서 직접 사진을 올리거나 삭제하면 기존 QR 연결은 종료된다.
QR 만료·취소·재발급 시 휴대폰은 새 QR 안내를 표시한다. 카메라 권한을 허용한 뒤 다시 켤 수 있고,
전송 실패 시 휴대폰의 **사진 전송 다시 시도 / 연결 상태 다시 확인**으로 재개할 수 있고, PC 수신은 자동으로 재시도한다.
네트워크 복구 시 서버의 접수 상태를 먼저 확인하므로 이미 도착한 사진을 다시 검사하지 않는다.
같은 탭의 새로고침/연결 복구를 위해 서버가 서명한 연결 증명과 촬영 JPEG를 브라우저의
`sessionStorage`에 임시 보관한다. 사진은 QR 남은 유효시간 안에서만 복구하며 PC 표시 완료,
재촬영, 연결 종료·만료 시 지운다. 저장 공간이 부족하면 화면 안 사진과 다운로드를 유지한다.
탭을 닫거나 서버를 재시작한 뒤의 복구는 보장하지 않는다. PC 표시 확인 전의 수신은 같은 탭에서 재개할 수 있다.
자세 인식 실행 실패는 통과로 처리하지 않고 재시도를 안내한다. 해상도/역광 등의 참고 경고는 결과에 표시한다.
사진 저장도 가능하다. 전송 사진은 10 MiB 이하 JPEG/PNG만 허용하고, 파일을 실제 디코딩해 확인한다.
서버 전송과 수신 대기 자료는 메모리에서 처리하며 EXIF 위치 정보는 보관 사진에서 제거한다.
PC 화면에 표시된 이미지는 기존 업로드와 마찬가지로 Gradio의 임시 이미지 캐시를 사용한다.
가이드선은 사진에 포함되지 않으며, 전면 카메라 미리보기의 좌우 반전도 저장본에는 적용하지 않는다.

GPU 없이 로컬에서 화면을 확인하려면:

```sh
pip install "gradio>=6.30,<7" "qrcode>=8,<9" mediapipe scikit-image opencv-python-headless numpy pillow
python scripts/ui_preview.py --share
```

출력된 HTTPS 공유 링크를 열어 QR을 만든다. `--share`를 빼면 이 PC에서만 미리 볼 수 있다.
휴대폰 카메라는 HTTPS와 브라우저 카메라 권한이 필요하다. 공유 중에는 실행 프로세스를 유지한다.
이 미리보기에서는 옷 합성만 대체 결과를 사용한다.
인물 자세 검사는 `mediapipe`, 옷 사진 검사는 `scikit-image`가 필요하다.
‘옷 사진 검사를 건너뛰었어요 (scikit-image 없음)’은 옷 검사 패키지 누락을 뜻하며,
위 설치 명령으로 준비한 뒤 앱을 다시 실행한다.

### ngrok으로 같은 Gradio 앱 공유하기

Gradio 공유 서버 연결에 문제가 있으면 ngrok을 접속 통로로 사용할 수 있다.

```sh
py -m pip install "pyngrok>=7,<8"
py scripts/ui_preview.py --port 7878 --ngrok
```

처음에는 [ngrok 계정](https://dashboard.ngrok.com/signup)에 로그인한 뒤,
[Your Authtoken](https://dashboard.ngrok.com/get-started/your-authtoken)에서 토큰을 복사해
터미널의 `ngrok Authtoken:` 입력 칸에 붙여넣는다. 입력 내용은 화면에 표시되지 않는다.
대시보드의 `ngrok config add-authtoken ...` 명령 전체를 붙여넣어도 토큰만 추출한다.
Windows에서 숨김 입력에 붙여넣기가 안 되면, 토큰을 복사한 상태로 입력 칸에서
그냥 Enter를 누르면 클립보드에서 읽는다. 잘못된 입력은 최대 3번 다시 입력할 수 있다.
토큰은 ngrok의 사용자 설정에 저장되며 프로젝트 파일에는 기록하지 않는다.
이미 등록된 사용자 설정이나 `NGROK_AUTHTOKEN` 환경변수가 있으면 다시 묻지 않는다.

실행 후 **휴대폰 접속 주소**로 출력된 HTTPS 링크를 PC에서 열고 QR을 만든다.
QR에도 같은 ngrok 주소가 들어간다. 처음 접속할 때 ngrok의 **Visit Site** 안내가 나오면 눌러 진행한다.
기존 Gradio 화면, 촬영/검사 코드, 연결 저장소는 그대로 사용한다.
종료는 `Ctrl+C`이며 이 실행에서 만든 터널만 종료한다. `--share`와 `--ngrok`은 함께 사용할 수 없다.
사진 요청이 ngrok 로컬 검사기에 남지 않도록 해당 터널의 요청 검사는 끈다.

촬영 화면 자동 확인(실제 카메라 대신 테스트 영상 사용):

```sh
pip install playwright
python scripts/check_mobile_capture_browser.py --url http://127.0.0.1:7873
```

검사·전송 흐름은 터미널 두 개에서 다음처럼 확인한다. 테스트용 영상/포즈를 사용하며,
실제 사진 검사 규칙은 그대로 실행한다.

```sh
python scripts/check_mobile_capture_browser.py --serve-fixture --port 7875
python scripts/check_mobile_capture_browser.py --url http://127.0.0.1:7875 --check-upload
python scripts/check_capture_recovery_browser.py --url http://127.0.0.1:7875
```

기본 브라우저 경로는 Windows Chrome이며, 다른 환경은 `--chrome`으로 실행 파일을 지정한다.
가로/세로/고해상도 테스트 영상과 화면 회전에서 3:4 유지, 중앙 자르기, JPEG 왜곡 여부도 검사한다.
실제 Android Chrome/iPhone Safari에서의 카메라 권한·회전 확인은 별도로 필요하다.

## 푸시 전에 Colab에서 실제 GPU 앱 검증

```sh
git fetch origin master
python scripts/build_colab_validation.py
```

`outputs/colab_validation/<생성시각>/`의 노트북을 Colab에 열고 T4 GPU를 선택한 뒤,
2번 셀에서 함께 만든 ZIP을 업로드한다. GitHub에 앱 코드를 올리지 않아도
master와 수정본을 합친 실제 FASHN 앱을 실행할 수 있다.
Gradio 공개 연결을 먼저 검사하며, 사진 교체부터 실제 합성까지 직접 확인한 결과를 기록한다.
자세한 순서는 [검증 안내](docs/VALIDATION_COLAB.md)를 참고한다.

## CatVTON(이전 엔진)을 돌려야 할 때

과거 실험을 재현할 때만 필요하다. CatVTON 저장소에 **cp39 전용으로 컴파일된 detectron2 바이너리**가
들어 있어 **Python 3.9 venv** 에서만 돌아간다(`scripts/setup_env.py` 가 만든다). 자세한 이유는
`docs/ENVIRONMENT.md`. 현재 앱(FASHN)은 반대로 Python 3.10 이상이 필요하므로 두 엔진은 같이 못 쓴다.

## 주의

- GPU는 T4(16GB) 권장. FASHN 가중치는 약 2GB(최초 1회 자동 다운로드), 추론에 fp16 기준 3.2GB 사용.
- 사람 얼굴 사진(`data/person/`)과 쇼핑몰 상품 사진(`data/samples/`)은 커밋하지 않는다(.gitignore).
