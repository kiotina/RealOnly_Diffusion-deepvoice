# ===============================
# vocoder_resynth.py
# 한국어 평가용 fake 만들기 A: 보코더 재합성 (copy-synthesis)
#
# 하는 일: 진짜 음성 → 멜 스펙트로그램 → 공개 신경 보코더(HiFi-GAN)로 파형을 다시 만든다.
#   화자·문장·억양은 원본 그대로이고, "신경망이 파형을 만든 흔적"만 입혀진다.
#   → real과 fake의 차이가 합성 흔적뿐인 깨끗한 비교가 된다. (텍스트가 필요 없다)
#
# 쓰는 보코더: speechbrain/tts-hifigan-libritts-16kHz (Apache-2.0, 영어 LibriTTS로 학습, 16kHz)
#   보코더는 언어와 거의 무관하게 "멜 → 파형"만 하므로 한국어 음성에도 쓸 수 있다.
#
# 주의: 여기서 만든 fake는 평가에만 쓴다. (real-only: 학습·임계값에 쓰지 않는다)
#       원본은 학습·dev에 안 쓴 화자("fake 재료" 화자)에서 가져와야 한다.
#
# 실행 (프로젝트 맨 위 폴더에서):
#   python fakegen/vocoder_resynth.py <원본 wav 폴더 또는 파일들> --out <저장 폴더>
#   예) python fakegen/vocoder_resynth.py H:\...\some_speaker --out outputs\fake_ko\hifigan16k
# ===============================

import argparse  # 명령줄 인자
import os  # 경로
import time  # 걸린 시간

import librosa  # 16kHz로 읽기 (원본이 48kHz여도 맞춘다)
import numpy as np  # 숫자 계산
import soundfile as sf  # wav 저장
import torch  # 보코더 실행
from speechbrain.inference.vocoders import HIFIGAN  # 사전학습 HiFi-GAN 불러오기
from speechbrain.lobes.models.HifiGAN import mel_spectrogram  # 보코더가 학습 때 본 것과 같은 방식의 멜 스펙트로그램
from speechbrain.utils.fetching import LocalStrategy  # 내려받은 모델 파일을 링크 대신 복사하게 (Windows는 링크 권한이 없다)


# ===============================
# 1. 설정 (이 보코더가 학습할 때 쓴 멜 설정과 반드시 같아야 한다. 모델 카드 값)
# ===============================

VOCODER_SOURCE = "speechbrain/tts-hifigan-libritts-16kHz"  # Hugging Face 모델 이름 (처음 실행 때 내려받음, 약 55MB)
VOCODER_DIR = os.path.join("outputs", "pretrained", "tts-hifigan-libritts-16kHz")  # 내려받은 모델을 둘 곳 (Git 제외 폴더)
SAMPLE_RATE = 16000  # 이 보코더는 16kHz 음성을 만든다.
MEL = dict(  # 멜 스펙트로그램 설정 (모델 카드와 같음)
    sample_rate=SAMPLE_RATE, hop_length=256, win_length=1024, n_fft=1024, n_mels=80,
    f_min=0.0, f_max=8000.0, power=1, normalized=False, norm="slaney", mel_scale="slaney", compression=True,
)
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"  # GPU가 있으면 GPU로 (speechbrain은 번호까지 적어야 한다)


# ===============================
# 2. 함수
# ===============================

def load_vocoder():  # 사전학습 HiFi-GAN을 불러온다.

    return HIFIGAN.from_hparams(source=VOCODER_SOURCE, savedir=VOCODER_DIR, run_opts={"device": DEVICE},
                                local_strategy=LocalStrategy.COPY)  # Windows: 심볼릭 링크 대신 복사


def resynthesize(wave, vocoder):  # 16kHz waveform (numpy) → 보코더로 다시 만든 waveform (numpy)

    audio = torch.from_numpy(wave.astype(np.float32))  # (샘플 수,)
    mel = mel_spectrogram(audio=audio, **MEL)  # (80, 프레임 수): 원본의 멜 스펙트로그램
    with torch.no_grad():
        out = vocoder.decode_batch(mel[None].to(DEVICE))  # (1, 1, 샘플 수): 멜 → 파형
    out = out.squeeze().cpu().numpy()

    return out[: len(wave)]  # 끝에 덧붙은 짧은 꼬리를 잘라 원본 길이에 맞춘다.


def list_inputs(paths):  # 인자로 받은 파일·폴더에서 wav/flac를 모두 찾는다. (이름순)

    files = []
    for p in paths:
        if os.path.isdir(p):
            for folder, _, names in os.walk(p):
                files += [os.path.join(folder, n) for n in names if n.lower().endswith((".wav", ".flac"))]
        else:
            files.append(p)

    return sorted(files)


# ===============================
# 3. 실행
# ===============================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="*", help="원본 wav 파일 또는 폴더")
    parser.add_argument("--list", default=None, help="원본 wav 경로를 한 줄에 하나씩 적은 txt (파일이 많을 때)")
    parser.add_argument("--out", required=True, help="재합성 음성을 저장할 폴더")
    parser.add_argument("--limit", type=int, default=None, help="앞에서부터 이 개수만 (시험용)")
    args = parser.parse_args()

    inputs = list(args.inputs)
    if args.list:  # txt에 적힌 경로들을 더한다.
        with open(args.list, encoding="utf-8") as f:
            inputs += [line.strip() for line in f if line.strip()]
    files = list_inputs(inputs)[: args.limit]
    os.makedirs(args.out, exist_ok=True)
    vocoder = load_vocoder()
    print(f"보코더 {VOCODER_SOURCE} ({DEVICE}), 원본 {len(files)}개 → {args.out}")

    start = time.time()
    for i, path in enumerate(files):
        wave, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)  # 16kHz 모노 (원본 크기 그대로)
        fake = resynthesize(wave, vocoder)
        name = os.path.splitext(os.path.basename(path))[0] + "_hifigan16k.wav"  # 원본 이름 + 보코더 이름
        sf.write(os.path.join(args.out, name), fake, SAMPLE_RATE)
        if i < 3 or (i + 1) % 200 == 0:  # 처음 몇 개와 200개마다 확인용 출력
            print(f"  {i + 1}/{len(files)} {os.path.basename(path)}: {len(wave) / SAMPLE_RATE:.2f}초 → {len(fake) / SAMPLE_RATE:.2f}초, "
                  f"최대 진폭 원본 {np.abs(wave).max():.2f} / 재합성 {np.abs(fake).max():.2f}")

    print(f"끝: {len(files)}개, {time.time() - start:.0f}초")
