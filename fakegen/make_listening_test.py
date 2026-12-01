# ===============================
# make_listening_test.py
# 원본 vs 보코더 재합성 블라인드 청취 세트를 만든다.
#
# 쌍마다 A, B 두 파일 중 하나는 원본(real), 하나는 HiFi-GAN 재합성(fake). 어느 쪽이 fake인지는 무작위.
# 크기로 구별되지 않게 두 파일 모두 최대 진폭을 0.9로 맞춘다. (재합성은 원래 조금 작게 나온다)
# 정답은 answer_key.txt에 따로 적는다. 들어 보기 전에는 열지 않는다.
#
# 실행: python fakegen/make_listening_test.py
# ===============================

import glob  # 파일 찾기
import os  # 경로
import random  # 무작위 고르기

import librosa  # 16kHz로 읽기
import numpy as np  # 크기 맞추기
import soundfile as sf  # 저장

ROOT = r"H:\Workspace\Dataset\aihub_free_talk"  # 스튜디오 데이터 폴더
FAKE_DIR = os.path.join(ROOT, "fake_hifigan16k")  # 보코더 재합성 결과
OUT = os.path.join(ROOT, "listening_test")  # 청취 세트를 둘 곳
PAIRS = 10  # 쌍 수
PEAK = 0.9  # 두 파일 모두 이 최대 진폭으로 맞춘다.
SEED = 7  # 평가셋 분할(42)과 다른 난수 (같은 파일만 계속 뽑히지 않게)
SR = 16000

if __name__ == "__main__":

    rng = random.Random(SEED)
    os.makedirs(OUT, exist_ok=True)
    fakes = rng.sample(sorted(glob.glob(os.path.join(FAKE_DIR, "*.wav"))), PAIRS)  # fake 600개 중 10개

    key = []
    for i, fake_path in enumerate(fakes, start=1):
        name = os.path.basename(fake_path).replace("_hifigan16k", "")  # 원본 파일 이름
        speaker = "_".join(name.split("_")[:-1])  # 화자 폴더 이름 = 파일 이름에서 마지막 번호를 뺀 것
        real, _ = librosa.load(os.path.join(ROOT, "원천", speaker, name), sr=SR)
        fake, _ = librosa.load(fake_path, sr=SR)
        real, fake = real / np.abs(real).max() * PEAK, fake / np.abs(fake).max() * PEAK  # 크기 맞추기

        fake_is_a = rng.random() < 0.5  # A가 fake인지 B가 fake인지 무작위
        a, b = (fake, real) if fake_is_a else (real, fake)
        sf.write(os.path.join(OUT, f"pair{i:02d}_A.wav"), a, SR)
        sf.write(os.path.join(OUT, f"pair{i:02d}_B.wav"), b, SR)
        key.append(f"pair{i:02d}: fake = {'A' if fake_is_a else 'B'}   ({name}, {len(real) / SR:.1f}초)")

    with open(os.path.join(OUT, "answer_key.txt"), "w", encoding="utf-8") as f:
        f.write("정답 (들어 본 뒤에 열 것)\n" + "\n".join(key) + "\n")
    with open(os.path.join(OUT, "answer_sheet.txt"), "w", encoding="utf-8") as f:
        f.write("pair마다 A, B 중 가짜(보코더 재합성)라고 생각하는 쪽을 적기\n" + "\n".join(f"pair{i:02d}: " for i in range(1, PAIRS + 1)) + "\n")
    print(f"{PAIRS}쌍 저장: {OUT}")
