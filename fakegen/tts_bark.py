# ===============================
# tts_bark.py
# 한국어 fake 만들기: Suno Bark (suno/bark) — 시험용 평가셋 세 번째 생성기 (2026-12-04)
#
# 하는 일: 시험용 fake 재료 15명의 같은 150문장(tts_jobs/*.txt)을 Bark로 읽게 한다.
#   Bark = GPT식 모델 3단계(텍스트 → 의미 토큰 → 거친 소리 토큰 → 고운 소리 토큰) + EnCodec 디코더(토큰 → 파형), 24kHz
#   목소리 복제는 하지 않고, 한국어 화자 프리셋 10개(v2/ko_speaker_0~9)를 화자 순서대로 돌려 쓴다.
#   Bark는 가끔 문장을 틀리게 읽거나 소리를 덧붙이는데, 골라내지 않는다. (고르면 fake를 보고 고르는 것이 된다)
#
# 실행: python fakegen/tts_bark.py   (프로젝트 .venv, transformers)
# 연구 평가용, 밖으로 내보내지 않는다.
# ===============================

import json  # 작업 목록 읽기
import os  # 경로
import time  # 걸린 시간

os.environ.setdefault("HF_HOME", r"H:\Workspace\hf_cache")  # 모델을 H 드라이브에 받는다. (import 전에 정해야 한다)

import soundfile as sf  # wav 저장
import torch  # 모델 실행
from transformers import AutoProcessor, BarkModel  # Bark

# ===============================
# 1. 설정
# ===============================

MODEL = "suno/bark"  # Suno Bark (큰 모델)
JOBS = r"H:\Workspace\Dataset\aihub_free_talk_tool_train\tts_jobs\jobs.json"  # prepare_ko_test.py가 만든 목록
OUT = r"H:\Workspace\PBL2_prototype\test_samples\ko_test\bark"  # 시험용 fake 폴더
NUM_PRESETS = 10  # 한국어 화자 프리셋 수 (v2/ko_speaker_0 ~ 9)
SEED = 42  # Bark는 매번 무작위로 생성한다. 같은 결과가 나오도록 고정

# ===============================
# 2. 실행
# ===============================

if __name__ == "__main__":

    processor = AutoProcessor.from_pretrained(MODEL)
    model = BarkModel.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")  # 반정밀도: 8GB GPU에 맞추고 빠르게
    sr = model.generation_config.sample_rate  # 24000Hz (평가 때 16kHz로 바꿔 읽는다)
    os.makedirs(OUT, exist_ok=True)

    with open(JOBS, encoding="utf-8") as f:
        jobs = json.load(f)
    print(f"Bark {MODEL}, {sr}Hz, 화자 {len(jobs)}명 → {OUT}")

    torch.manual_seed(SEED)
    start = time.time()
    for k, job in enumerate(jobs):
        short = job["prefix"].split("_", 1)[1]  # "gsv_aiworker" → "aiworker" (다른 생성기와 같은 화자·문장 번호)
        preset = f"v2/ko_speaker_{k % NUM_PRESETS}"  # 화자 순서대로 프리셋을 돌려 쓴다.
        with open(job["texts"], encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]
        for i, text in enumerate(texts):
            inputs = processor(text, voice_preset=preset).to("cuda")
            with torch.no_grad():
                audio = model.generate(**inputs).cpu().float().numpy().squeeze()  # (샘플 수,)
            name = f"bark_{short}_{i + 1:03d}.wav"
            sf.write(os.path.join(OUT, name), audio, sr)
            print(f"  {name} ({preset}): {len(audio) / sr:.2f}초 \"{text}\" ({time.time() - start:.0f}초)", flush=True)
