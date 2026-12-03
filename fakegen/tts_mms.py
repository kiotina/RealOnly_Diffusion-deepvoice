# ===============================
# tts_mms.py
# 한국어 fake 만들기: Meta MMS-TTS 한국어 (facebook/mms-tts-kor) — 시험용 평가셋 두 번째 생성기 (2026-12-04)
#
# 하는 일: 시험용 fake 재료 15명의 같은 150문장(tts_jobs/*.txt)을 MMS-TTS로 읽게 한다.
#   MMS-TTS = VITS 구조(텍스트 → 파형을 한 번에 만드는 TTS). 목소리는 하나뿐이고 목소리 복제는 하지 않는다.
#   한국어는 글자를 바로 못 읽어서 uroman으로 로마자로 바꾼 뒤 넣는다. (모델이 학습 때 쓴 규칙)
#
# 실행: python fakegen/tts_mms.py   (프로젝트 .venv, transformers + uroman)
# 연구 평가용, 밖으로 내보내지 않는다.
# ===============================

import json  # 작업 목록 읽기
import os  # 경로

os.environ.setdefault("HF_HOME", r"H:\Workspace\hf_cache")  # 모델을 H 드라이브에 받는다. (import 전에 정해야 한다)

import soundfile as sf  # wav 저장
import torch  # 모델 실행
import uroman  # 한글 → 로마자
from transformers import AutoTokenizer, VitsModel  # MMS-TTS

# ===============================
# 1. 설정
# ===============================

MODEL = "facebook/mms-tts-kor"  # Meta MMS-TTS 한국어
JOBS = r"H:\Workspace\Dataset\aihub_free_talk_tool_train\tts_jobs\jobs.json"  # prepare_ko_test.py가 만든 목록 (문장 txt 경로)
OUT = r"H:\Workspace\PBL2_prototype\test_samples\ko_test\mms"  # 시험용 fake 폴더
SEED = 42  # VITS는 소리 길이·억양에 무작위성이 있다. 같은 결과가 나오도록 고정

# ===============================
# 2. 실행
# ===============================

if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = VitsModel.from_pretrained(MODEL).to(device).eval()
    roman = uroman.Uroman()  # 한글 → 로마자 변환기
    sr = model.config.sampling_rate  # 16000Hz
    os.makedirs(OUT, exist_ok=True)
    print(f"MMS-TTS {MODEL}, {sr}Hz, 장치 {device} → {OUT}")

    with open(JOBS, encoding="utf-8") as f:
        jobs = json.load(f)
    torch.manual_seed(SEED)
    for job in jobs:
        short = job["prefix"].split("_", 1)[1]  # "gsv_aiworker" → "aiworker" (GPT-SoVITS 파일과 같은 화자·문장 번호로 맞춘다)
        with open(job["texts"], encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]
        for i, text in enumerate(texts):
            inputs = tokenizer(roman.romanize_string(text), return_tensors="pt").to(device)
            with torch.no_grad():
                audio = model(**inputs).waveform[0].cpu().numpy()  # (샘플 수,)
            name = f"mms_{short}_{i + 1:03d}.wav"
            sf.write(os.path.join(OUT, name), audio, sr)
            print(f"  {name}: {len(audio) / sr:.2f}초 \"{text}\"")
