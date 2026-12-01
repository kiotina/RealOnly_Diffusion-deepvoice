# fakegen — 한국어 평가용 fake 음성 만들기

real-only 모델의 **평가에만** 쓰는 한국어 fake를 직접 만든 기록. 학습·임계값에는 쓰지 않음.
만든 음성(복제 목소리 포함)은 연구 평가용. 밖으로 내보내지 않음.

## 1. 만든 환경

| 항목 | 내용 |
|---|---|
| 컴퓨터 | Windows 11, RTX 3070 Ti 8GB, Ryzen 5 5600, RAM 16GB |
| 실행 위치 | 전부 로컬에서 실행. 웹 서비스·API 사용 안 함 → 음성 데이터가 밖으로 나가지 않음 |
| HiFi-GAN, Griffin-Lim | 프로젝트 `.venv` (Python 3.11, torch 2.11.0+cu128, speechbrain 1.1.2, librosa 0.11.0) |
| OmniVoice | 전용 venv `H:\Workspace\Dataset\.venv` (torch 2.8.0+cu128, omnivoice 0.2.1). OmniVoice가 torch 2.8을 요구해서 따로 만듦 |
| 모델 가중치 | HiFi-GAN → `outputs/pretrained/tts-hifigan-libritts-16kHz/` (약 55MB), OmniVoice → `H:\Workspace\hf_cache` (Hugging Face에서 처음 실행 때 내려받음) |

## 2. 재료 (원본 real)

AIHub 자유대화 음성(일반남여) Validation. `split_studio.py`로 화자 단위 분할(SEED 42).

| 데이터 | 녹음 조건 | fake 재료 화자 | 문장 |
|---|---|---|---|
| 녹음실 `H:\Workspace\Dataset\aihub_free_talk` | 녹음실, 화자 21명 | 4명 (여 1, 남 3) × 150 | 600 |
| 음성수집도구 `H:\Workspace\Dataset\aihub_free_talk_tool` | 실내 안드로이드 앱, 화자 237명 | 30명 (여 12, 남 18) × 20 | 600 |

- fake 재료 화자의 real은 학습·평가 real에 안 넣음. 같은 목소리를 외운 효과를 막기 위함.
- 원본 1개당 fake 1개 → "같은 화자·같은 문장" 짝 600쌍씩 생김.
- 분할 결과: 각 폴더의 `split_seed42.json`, 용도별 경로 목록 `split_seed42_<용도>.txt`.

## 3. 만든 방식

### ① HiFi-GAN 재합성 — `vocoder_resynth.py`

| 순서 | 내용 |
|---|---|
| 1 | 원본 wav를 16kHz 모노로 읽음 (크기는 원본 그대로) |
| 2 | 멜 스펙트로그램 계산: 80칸, n_fft 1024, win 1024, hop 256, 0~8kHz, slaney, log 압축. 보코더 학습 때 설정과 똑같이 맞춤 |
| 3 | 사전학습 HiFi-GAN(`speechbrain/tts-hifigan-libritts-16kHz`, 영어 LibriTTS 학습, Apache-2.0)에 멜을 넣어 파형 생성 |
| 4 | 끝에 붙는 짧은 꼬리를 잘라 원본 길이에 맞춤 → `fake_hifigan16k/<원본>_hifigan16k.wav` |

- 텍스트 필요 없음. 화자·문장·억양·길이는 원본 그대로, 파형의 미세 구조만 신경망이 다시 그림.
- 600개에 약 40초 (GPU).
- 실행: `python fakegen/vocoder_resynth.py --list <데이터 폴더>\split_seed42_fake_source.txt --out <데이터 폴더>\fake_hifigan16k`

### ② Griffin-Lim 재합성 — 실험 스크립트 안의 몇 줄 (아직 fakegen에 파일로 안 옮김)

| 순서 | 내용 |
|---|---|
| 1 | 원본 wav를 16kHz로 읽음 |
| 2 | STFT(n_fft 1024, hop 256)의 크기만 남기고 위상은 버림 |
| 3 | `librosa.griffinlim`으로 위상을 32번 반복 추정해 파형 복원 (random_state 0 고정) |
| 4 | 원본 길이로 저장 → `fake_griffinlim/<원본>_griffinlim.wav` |

- 텍스트·신경망 모두 필요 없음. 위상만 가짜, 나머지는 원본 그대로.
- 600개에 약 2분 (CPU).

### ③ OmniVoice 목소리 복제 — `tts_omnivoice.py`

| 순서 | 내용 |
|---|---|
| 1 | 화자마다 참고 음성 1개 고름: 평가 목록에 없는 4~8초 녹음 중 이름순 첫 번째. 고른 것은 `fake_omnivoice/references.json`에 기록 |
| 2 | 합성할 문장 = 원본 녹음의 AIHub 라벨 문장(`stt`). 음성수집도구 라벨의 잡음 표시 `(NO:)`, `(SN:)`, `(SP:)`, `*`는 지우고 말만 남김 (녹음실 라벨에는 없었음) |
| 3 | `model.generate(text=문장, ref_audio=참고 음성, ref_text=참고 음성 대본, language="ko")` (fp16, GPU) |
| 4 | 출력 24kHz → 16kHz로 내려서 저장 → `fake_omnivoice/<원본>_omnivoice.wav` |

- 우리가 정한 것은 문장, 참고 음성, 언어 세 가지뿐. 나머지는 라이브러리 기본값 그대로 씀.
- 기본값 중 결과에 영향이 큰 것 (omnivoice 0.2.1 `OmniVoiceGenerationConfig`):
  - `denoise=True`: 참고 음성의 잡음을 따라 하지 말고 **깨끗하게** 만들라는 표시를 넣음 → 녹음 질감(잡음·울림)은 원본보다 깨끗하게 나올 수 있음
  - `preprocess_prompt=True`: 참고 음성의 무음을 지움
  - `postprocess_output=True`: 결과의 무음 제거, 앞뒤 페이드, 가장자리 여백
  - `num_step=32`, `guidance_scale=2.0`: 토큰을 32번에 걸쳐 채움
- 원본과 같은 문장을 새로 읽은 것이라 길이·억양·속도가 원본과 다름. 짝 비교의 통제가 보코더보다 약함.
- 600개에 약 20분 (RTX 3070 Ti, fp16). 가중치 라이선스 CC-BY-NC (비상업).
- 실행: `<OmniVoice venv>\Scripts\python fakegen/tts_omnivoice.py --root <데이터 폴더>` (먼저 `--limit 3`으로 시험)

### ④ GPT-SoVITS 목소리 복제 — `tts_gptsovits.py` (시험용 평가셋용, 2026-12-01 준비)

| 항목 | 내용 |
|---|---|
| 모델 | GPT-SoVITS v2Pro (RVC-Boss/GPT-SoVITS, MIT). 자기회귀 GPT(텍스트 → 말소리 토큰) + VITS 디코더(토큰 → 파형). 출력 32kHz |
| 설정 | 기본값 그대로 (top_k 15, top_p 1, temperature 1), seed 42, 문장 나누기 cut5, 언어 ko |
| 입력 | 참고 음성 1개(3~10초) + 그 대본 + 합성할 문장 |
| 환경 | 전용 venv `H:\Workspace\Dataset\GPT-SoVITS\.venv` (Python 3.11, torch 2.7.1+cu128), 모델 `GPT_SoVITS/pretrained_models` (Hugging Face lj1995/GPT-SoVITS) |

- 이 컴퓨터에는 C++ 컴파일러가 없어서 빌드가 필요한 패키지를 대신함 (`requirements-ko.txt` = 원래 목록에서 `pyopenjtalk`(일본어), `jieba_fast`(중국어), `--no-binary=opencc` 뺀 것)
  - `jieba_fast` → `jieba`(순수 파이썬)를 가리키는 연결 파일 (venv site-packages/jieba_fast). GPT-SoVITS가 한국어에서도 중국어 모듈을 불러오기 때문
  - `eunjeon` → `python-mecab-ko`(같은 MeCab-ko, Windows 빌드 파일 있음)를 쓰는 연결 파일 (venv site-packages/eunjeon). 한국어 발음 변환 g2pk2가 형태소 분석에 씀
  - `resampy` 추가 설치
- 실행: `cd H:\Workspace\Dataset\GPT-SoVITS` 후 `.\.venv\Scripts\python <프로젝트>\fakegen\tts_gptsovits.py --ref <wav> --ref_text "<대본>" --texts <txt> --out <폴더>`
- **시험용 평가셋** (`test_samples/ko_test/gptsovits`, 2026-12-01): 음성수집도구 Training 새 화자 15명(여 6, 남 9) × 10문장 = 150개. 설계 동결 뒤 한 번만 평가함
  - 재료: `prepare_ko_test.py`가 화자마다 참고 음성(fake 재료 목록 밖 4~8초, 이름순 첫 번째)과 대본, 합성할 10문장(원본 라벨 문장, 잡음·군말 표시 제거)을 만듦 → `aihub_free_talk_tool_train	ts_jobs\jobs.json` (합성 i번 = sources[i] 원본 문장)
  - 같은 스크립트가 시험 real 20명 × 10 = 200개를 `test_samples/ko_test/real`로 복사함
- 시연용으로 내 목소리(real_csm_261124, "안녕하세요. 파랑딥보이스 팀입니다.")를 참고해 2문장을 만듦 → `test_samples/myvoice_gsv/` (시험용 평가셋 아님)

## 4. 그 밖의 파일

| 파일 | 내용 |
|---|---|
| `split_studio.py` | 화자 단위 분할 (`studio` / `tool` / `tool_test` = 시험용) |
| `prepare_ko_test.py` | 시험 real 복사 + 시험용 TTS 재료(참고 음성·문장) 만들기 |
| `make_listening_test.py` | 원본 vs HiFi-GAN 블라인드 청취 10쌍 (최대 진폭 0.9로 맞춤, 정답은 `answer_key.txt`) |

## 5. 알려진 한계

- fake 종류가 3가지뿐. 음성 변환(VC: RVC 등), 자기회귀 TTS(GPT-SoVITS 등)는 아직 없음.
- HiFi-GAN은 영어로 학습된 보코더. 한국어 전용 보코더의 흔적과는 다를 수 있음.
- OmniVoice의 `denoise=True` 때문에 fake가 원본보다 깨끗할 수 있음 → "잡음 차이"가 탐지 단서로 섞일 수 있음 (특히 잡음이 있는 음성수집도구 조건).
- Griffin-Lim 코드는 실험 스크립트 안에 있음. 다시 만들려면 위 4단계를 그대로 따르면 됨.
