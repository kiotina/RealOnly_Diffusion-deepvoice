# ===============================
# tts_gptsovits.py
# 한국어 fake 만들기: GPT-SoVITS (v2Pro) 제로샷 목소리 복제 TTS
#
# 하는 일: 참고 음성 1개(3~10초) + 그 대본 → 같은 목소리로 새 문장들을 읽게 한다.
#   GPT-SoVITS = 자기회귀 GPT(텍스트 → 말소리 토큰) + VITS 디코더(토큰 → 파형). 한국어는 v2 이상에서 지원 (언어 코드 "ko")
#
# GPT-SoVITS 전용 venv에서, GPT-SoVITS 폴더를 기준으로 실행한다. (그 폴더의 상대 경로로 모델을 찾는다)
#   cd H:\Workspace\Dataset\GPT-SoVITS
#   .\.venv\Scripts\python H:\Workspace\PBL2_prototype\fakegen\tts_gptsovits.py --ref <참고 wav> --ref_text "<참고 음성 대본>" --texts <문장 txt> --out <저장 폴더> [--aux <보조 wav> <보조 wav> ...]
#
# 기본 설정 그대로 쓴다 (top_k 15, top_p 1, temperature 1, seed만 고정). 연구 평가용, 밖으로 내보내지 않는다.
# ===============================

import argparse  # 명령줄 인자
import os  # 경로
import sys  # GPT-SoVITS 모듈 경로
import time  # 걸린 시간

import numpy as np  # 오디오 배열
import soundfile as sf  # wav 저장

sys.path.append(os.getcwd())  # GPT-SoVITS 폴더 (cd 해 두고 실행)
sys.path.append(os.path.join(os.getcwd(), "GPT_SoVITS"))
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config  # GPT-SoVITS 추론기


# ===============================
# 1. 설정
# ===============================

VERSION = "v2Pro"  # 한국어 지원 + 제로샷 목소리 복제에 화자 인식 임베딩을 더 쓰는 버전
LANG = "ko"  # 한국어
SEED = 42  # 같은 문장이면 같은 결과가 나오도록


# ===============================
# 2. 실행
# ===============================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, help="참고 음성 wav (3~10초)")
    parser.add_argument("--ref_text", required=True, help="참고 음성의 대본")
    parser.add_argument("--texts", required=True, help="합성할 문장 txt (한 줄에 한 문장)")
    parser.add_argument("--out", required=True, help="저장 폴더")
    parser.add_argument("--prefix", default="gsv", help="저장 파일 이름 앞부분")
    parser.add_argument("--aux", nargs="*", default=[], help="보조 참고 음성 wav 여러 개 (대본 필요 없음, 음색만 평균 냄)")
    args = parser.parse_args()

    config = TTS_Config({"custom": {**TTS_Config.default_configs[VERSION], "device": "cuda", "is_half": True}})  # 기본 v2Pro 모델 경로 + GPU
    tts = TTS(config)
    texts = [line.strip() for line in open(args.texts, encoding="utf-8") if line.strip()]
    os.makedirs(args.out, exist_ok=True)
    print(f"GPT-SoVITS {VERSION}, 참고 {os.path.basename(args.ref)}, 보조 참고 {len(args.aux)}개, 문장 {len(texts)}개 → {args.out}")

    start = time.time()
    for i, text in enumerate(texts):
        chunks = list(tts.run({"text": text, "text_lang": LANG, "ref_audio_path": args.ref, "prompt_text": args.ref_text,
                               "prompt_lang": LANG, "text_split_method": "cut5", "seed": SEED,
                               "aux_ref_audio_paths": args.aux}))  # (샘플레이트, int16 배열) 조각들. 보조 참고는 음색(SoVITS)에만 쓰임
        sr = chunks[0][0]
        audio = np.concatenate([c[1] for c in chunks]).astype(np.float32) / 32768.0  # int16 → -1~1
        name = f"{args.prefix}_{i + 1:03d}.wav"
        sf.write(os.path.join(args.out, name), audio, sr)
        print(f"  {name}: {len(audio) / sr:.2f}초 ({sr}Hz) \"{text}\" ({time.time() - start:.0f}초)")
