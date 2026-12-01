# ===============================
# tts_omnivoice.py
# 한국어 평가용 fake 만들기 B-1: OmniVoice(k2-fsa) 제로샷 목소리 복제 TTS
#
# 하는 일: fake 재료 화자(4명)마다
#   ① 참고 음성 1개를 고른다: 그 화자의 녹음 중 평가 목록(150개)에 없는 4~8초짜리, 이름순 첫 번째
#   ② 평가 목록 150문장의 텍스트(AIHub 라벨 stt)를 그 목소리로 합성한다
#   → "같은 화자·같은 문장"의 원본 real과 TTS fake가 짝을 이룬다. (보코더 재합성과 같은 600문장)
#
# 프로젝트 .venv가 아니라 OmniVoice 전용 venv에서 실행한다. (torch 2.8.0 + cu128이 필요해서)
#   <omnivoice venv>\Scripts\python fakegen/tts_omnivoice.py --limit 3     ← 먼저 3개로 시험
#   <omnivoice venv>\Scripts\python fakegen/tts_omnivoice.py               ← 600개 전부
#   ... fakegen/tts_omnivoice.py --root H:\Workspace\Datasetihub_free_talk_tool  ← 음성수집도구
#
# 주의: 모델 가중치는 비상업 라이선스(CC-BY-NC). 연구용 평가에만 쓰고, 만든 음성은 밖으로 내보내지 않는다.
# ===============================

import argparse  # 명령줄 인자
import inspect  # generate()가 언어 인자를 받는지 확인
import json  # 라벨 읽기
import os  # 경로
import re  # 라벨의 잡음 표시 지우기
import time  # 걸린 시간

os.environ.setdefault("HF_HOME", r"H:\Workspace\hf_cache")  # 모델을 C가 아니라 H 드라이브에 받는다. (import 전에 정해야 한다)

import soundfile as sf  # wav 읽기·저장
import torch  # GPU
import torchaudio.functional as AF  # 24kHz → 16kHz
from omnivoice import OmniVoice  # TTS 모델


# ===============================
# 1. 설정
# ===============================

ROOT = r"H:\Workspace\Dataset\aihub_free_talk"  # 데이터 폴더 (기본 = 녹음실. --root로 바꾼다)
REF_SEC = (4.0, 8.0)  # 참고 음성 길이 범위 (README 권장 3~10초)
OUT_SR = 16000  # 우리 파이프라인은 16kHz
MODEL_SR = 24000  # OmniVoice 출력 샘플레이트


# ===============================
# 2. 함수
# ===============================

def label_of(wav_path):  # 원본 wav 경로 → 라벨 json (문장, 녹음 길이)

    speaker = os.path.basename(os.path.dirname(wav_path))
    name = os.path.splitext(os.path.basename(wav_path))[0] + ".json"
    with open(os.path.join(ROOT, "라벨", speaker, name), encoding="utf-8") as f:
        info = json.load(f)["발화정보"]

    text = re.sub(r"\((NO|SN|SP):", "", info["stt"]).replace(")", "")  # 잡음 표시 "(NO:)", "(SN:말)"을 지우고 말만 남긴다. (음성수집도구 라벨에 있음)
    text = " ".join(text.replace("*", "").split())  # 알아듣기 어려운 곳 표시 *와 겹친 띄어쓰기 정리

    return text, float(info["recrdTime"])


def pick_reference(speaker, used):  # 그 화자 녹음 중 평가 목록에 없는 4~8초짜리, 이름순 첫 번째

    folder = os.path.join(ROOT, "원천", speaker)
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if name in used or not name.endswith(".wav"):
            continue
        text, sec = label_of(path)
        if REF_SEC[0] <= sec <= REF_SEC[1]:
            return path, text

    raise ValueError(f"{speaker}: 참고 음성으로 쓸 4~8초 녹음이 없다")


# ===============================
# 3. 실행
# ===============================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=ROOT, help="데이터 폴더 (split_seed42_fake_source.txt가 있는 곳)")
    parser.add_argument("--limit", type=int, default=None, help="앞에서부터 이 개수만 (시험용)")
    args = parser.parse_args()
    ROOT = args.root  # label_of, pick_reference가 이 폴더를 본다.
    LIST = os.path.join(ROOT, "split_seed42_fake_source.txt")  # fake 재료 문장 (원본 경로)
    OUT = os.path.join(ROOT, "fake_omnivoice")  # 저장 폴더

    with open(LIST, encoding="utf-8") as f:
        targets = [line.strip() for line in f if line.strip()][: args.limit]
    used = {os.path.basename(p) for p in targets}  # 평가 목록 파일 이름 (참고 음성으로 쓰지 않는다)
    os.makedirs(OUT, exist_ok=True)

    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
    lang = {"language": "ko"} if "language" in inspect.signature(model.generate).parameters else {}  # 언어 인자가 있으면 한국어로 (설치된 버전은 language)
    print(f"OmniVoice 불러옴. 언어 인자: {lang or '없음 (참고 음성·텍스트로 자동)'}, 대상 {len(targets)}개 → {OUT}")

    refs, start = {}, time.time()
    for i, path in enumerate(targets):
        speaker = os.path.basename(os.path.dirname(path))
        if speaker not in refs:  # 화자마다 참고 음성 1개
            refs[speaker] = pick_reference(speaker, used)
            print(f"  참고 음성 {speaker}: {os.path.basename(refs[speaker][0])} \"{refs[speaker][1]}\"")
        ref_path, ref_text = refs[speaker]

        text, _ = label_of(path)  # 합성할 문장 = 원본과 같은 문장
        audio = model.generate(text=text, ref_audio=ref_path, ref_text=ref_text, **lang)[0]  # (샘플 수,) 24kHz
        audio16 = AF.resample(torch.as_tensor(audio, dtype=torch.float32), MODEL_SR, OUT_SR).numpy()
        out_name = os.path.splitext(os.path.basename(path))[0] + "_omnivoice.wav"
        sf.write(os.path.join(OUT, out_name), audio16, OUT_SR)
        if i < 3 or (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(targets)} \"{text}\" → {len(audio16) / OUT_SR:.2f}초 ({time.time() - start:.0f}초)")

    with open(os.path.join(OUT, "references.json"), "w", encoding="utf-8") as f:  # 어떤 참고 음성을 썼는지 기록
        json.dump({s: {"ref_audio": p, "ref_text": t} for s, (p, t) in refs.items()}, f, ensure_ascii=False, indent=1)
    print(f"끝: {len(targets)}개, {time.time() - start:.0f}초")
