# ===============================
# preprocess.py  (phonetic 브랜치. 기준: docs/phonetic_criteria.md)
# 음성 파일 하나 → 앞뒤 무음 자름·크기 맞춤 → (학습 real은 증강본도) → 1초 창으로 자름
# → 창마다 음성학 특징을 재서 창 벡터로 저장한다. 이 벡터가 디퓨전(train.py)의 입력 x와 조건 c가 된다.
# 미리 학습된 음성 모델(XLS-R 등)은 쓰지 않는다. 특징은 Praat(parselmouth)와 LPC로 직접 잰다.
#
# 만드는 파일 (FEATURE_DIR 폴더, 데이터·증강마다 하나. 이미 있으면 다시 만들지 않는다)
#   <데이터>_clean.npz : 원본 그대로         (예: 2019_train_clean.npz)
#   <데이터>_aug.npz   : 파일마다 증강본 하나 (학습 real, AUGMENT일 때) 방 환경 또는 배속
#   npz 안 (창 하나 = 한 줄)
#     특징 묶음마다 배열 하나: spec, vocal_tract, formant, formant_consistency, articulation_speed, source, f0, voicing
#     창 정보: file_id, label, attack_id, speaker_id, start_sec
#     버린 파일: skipped_file_id, skipped_label, skipped_reason ("short" = 말소리 1초 미만, "no_voiced" = 유성음 창이 하나도 없음)
#
# 모든 특징을 한 번에 뽑아 둔다. 학습할 때 config의 X_FEATURES, C_FEATURES에 있는 것만 골라 쓴다. (다시 뽑지 않고 켜고 끈다)
# 증강은 파일 ID로 난수를 정한다. → 언제 돌려도 같은 파일에 같은 증강이 입혀진다.
# ===============================

import os  # 파일 경로를 다룬다.
import subprocess  # ffmpeg 프로그램을 실행한다. (m4a 같은 압축 음성을 읽을 때)
import zlib  # 파일 ID → 난수 시작값 (crc32: 같은 글자면 늘 같은 숫자)

import imageio_ffmpeg  # venv 안에 설치된 ffmpeg 실행 파일의 위치를 알려 준다.
import librosa  # 음성 파일을 읽고, 무음을 자르고, 배속을 바꾼다.
import numpy as np  # 숫자 배열을 계산한다.
import parselmouth  # Praat를 파이썬에서 쓴다. F0, 포먼트, 소리 크기, HNR, jitter, shimmer를 잰다.
import torch  # eval 표본을 고를 때 난수를 쓴다. (지금까지와 같은 8,000개를 뽑으려고)
from parselmouth.praat import call  # Praat 명령을 이름으로 부른다. (jitter, shimmer처럼 파이썬 함수가 따로 없는 것)
from scipy.signal import fftconvolve  # 방 울림 입히기 (긴 소리도 빠르게 합성곱)

from config import *  # config.py의 모든 설정값을 가져온다.


# ===============================
# 1. 파일 목록 (라벨 파일 또는 폴더)
# ===============================

def read_protocol(data_name):  # data_name: config.py의 DATASETS 이름 (예: "2019_train", "5_eval")

    dataset = DATASETS[data_name]  # 라벨 파일, 음성 폴더, 칸 번호
    columns = dataset["columns"]  # 예: {"file_id": 1, "label": 4, ...}
    min_parts = max(columns.values()) + 1  # 필요한 칸이 모두 있으려면 최소 이만큼 조각이 있어야 한다.

    items = []  # 파일 정보를 하나씩 담을 목록

    with open(dataset["protocol"], "r", encoding="utf-8") as f:  # 라벨 파일을 연다.
        for line in f:  # 한 줄씩 읽는다.
            parts = line.strip().split()  # 예: "LA_0079 LA_T_1138215 - - bonafide" → 5조각
            if len(parts) < min_parts:  # 칸이 모자란 줄(빈 줄 등)은 건너뛴다.
                continue

            items.append({  # 파일 하나의 정보를 저장한다.
                "path": os.path.join(dataset["audio_dir"], parts[columns["file_id"]] + ".flac"),  # 음성 파일 경로
                "speaker_id": parts[columns["speaker_id"]],  # 화자 ID
                "file_id": parts[columns["file_id"]],  # 파일 ID
                "attack_id": parts[columns["attack_id"]],  # 공격 종류 (2019 real은 "-")
                "label": parts[columns["label"]],  # "bonafide"(real) 또는 "spoof"(fake)
                "codec": parts[columns["codec"]] if "codec" in columns else "-",  # 거친 코덱 (ASVspoof 5만 있다. "-" = 없음)
            })

    if len(items) == 0:  # 한 줄도 못 읽었으면 칸 번호나 라벨 파일이 잘못된 것이다. (조용히 0개로 넘어가지 않도록)
        raise ValueError(f"{data_name}: 라벨을 한 줄도 읽지 못했다. config.py의 protocol 경로와 columns를 확인할 것")

    return items  # 파일 정보 목록을 돌려준다.


def read_folder(data_name):  # 라벨 파일 없이 폴더 안의 음성을 모두 real로 읽는다. (LibriSpeech) read_protocol과 같은 모양으로 돌려준다.

    dataset = DATASETS[data_name]  # 음성 폴더, 이 데이터에 넣을 폴더 이름 목록
    items = []

    for folder, sub_folders, files in os.walk(dataset["audio_dir"]):  # 음성 폴더 아래의 모든 폴더를 하나씩 본다.
        sub_folders.sort()  # 폴더를 이름순으로 돌아서, 언제 실행해도 파일 순서가 같게 한다.
        speaker_id = os.path.basename(folder)  # 폴더 이름을 화자 ID로 쓴다. (LibriSpeech: 화자 안의 챕터 폴더)
        if not any(key in speaker_id for key in dataset["speakers"]):  # 이 데이터의 폴더가 아니면 건너뛴다.
            continue
        for name in sorted(files):  # 파일 이름순으로
            if name.lower().endswith((".wav", ".flac")):
                items.append({"path": os.path.join(folder, name), "speaker_id": speaker_id,
                              "file_id": os.path.splitext(name)[0], "attack_id": "-", "label": "bonafide"})  # 모두 진짜 사람 음성

    if len(items) == 0:  # 하나도 못 찾았으면 폴더 경로가 잘못된 것이다.
        raise ValueError(f"{data_name}: 음성을 하나도 찾지 못했다. config.py의 audio_dir와 speakers를 확인할 것")
    print(f"[{data_name}] 폴더 {len({it['speaker_id'] for it in items})}개, 파일 {len(items)}개")

    return items


def select_bonafide(data_name):  # 해당 데이터에서 real(bonafide) 파일만 고른다. (real-only)

    if "speakers" in DATASETS[data_name]:  # 라벨 파일이 없는 폴더형 데이터 (LibriSpeech)
        return read_folder(data_name)

    return [item for item in read_protocol(data_name) if item["label"] == "bonafide"]  # ASVspoof: 라벨 파일에서 bonafide만


def select_eval_items():  # eval 파일 목록 (real + fake). EVAL_LIMIT가 있으면 무작위로 그 개수만 고른다.

    items = read_protocol(EVAL_DATA)  # bona fide + spoof 전체

    if EVAL_LIMIT is not None:
        generator = torch.Generator().manual_seed(SEED)  # 언제 돌려도 같은 파일들이 뽑히도록 고정 (지금까지의 8,000개 표본과 같다)
        picked = torch.randperm(len(items), generator=generator)[:EVAL_LIMIT]  # 무작위 순서에서 앞의 EVAL_LIMIT개
        items = [items[i] for i in sorted(picked.tolist())]  # 원래 순서대로 정렬

    return items


def select_extra_eval(name):  # EXTRA_EVAL 데이터: 라벨 파일 중 실제로 내려받아 둔 파일 (ASVspoof 5는 코덱 없는 것만)

    have = set(os.listdir(DATASETS[name]["audio_dir"]))  # 폴더에 있는 파일 이름 (ASVspoof 5는 일부만 내려받았으므로)
    items = [it for it in read_protocol(name) if os.path.basename(it["path"]) in have]
    if DATASETS[name].get("codec_free_only"):  # ASVspoof 5: 코덱을 거치지 않은 파일만 ("-")
        items = [it for it in items if it["codec"] == "-"]

    if len(items) > EXTRA_EVAL_LIMIT:  # 2021 LA(18만 개)처럼 많으면 무작위로 EXTRA_EVAL_LIMIT개만 (언제 돌려도 같은 파일)
        generator = torch.Generator().manual_seed(SEED)
        picked = torch.randperm(len(items), generator=generator)[:EXTRA_EVAL_LIMIT]
        items = [items[i] for i in sorted(picked.tolist())]

    print(f"[{name}] 평가 파일 {len(items)}개 (real {sum(it['label'] == 'bonafide' for it in items)})")

    return items


# ===============================
# 2. 음성 읽기 (무음 파일 거르기 + 앞뒤 무음 자르기 + 크기 맞추기)
# ===============================

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()  # venv 안의 ffmpeg 실행 파일 경로


def read_with_ffmpeg(path):  # m4a·mp3 같은 압축 음성 → 16kHz 모노 waveform (librosa가 m4a를 못 읽어서)

    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error",  # 진행 메시지는 숨기고 오류만 보인다.
         "-i", path,  # 이 파일을 읽어서
         "-ac", "1", "-ar", str(SAMPLE_RATE),  # 모노, 16kHz로 바꾸고
         "-f", "f32le", "pipe:1"],  # 32비트 실수 숫자 그대로 돌려받는다. (파일을 따로 만들지 않는다)
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,  # ffmpeg가 실패하면 바로 오류를 낸다. (조용히 빈 소리로 넘어가지 않도록)
    )

    return np.frombuffer(result.stdout, dtype=np.float32).copy()  # bytes → 숫자 배열 (copy: 고칠 수 있는 배열로)


def trim_silence(wave):  # 앞뒤 무음을 잘라 낸다. 반환: (잘린 소리, 앞에서 잘라 낸 길이(샘플))

    trimmed, (start, _) = librosa.effects.trim(  # 가장 큰 소리보다 40dB 이상 작은 부분을 앞뒤에서만 잘라 낸다. (가운데 쉼은 그대로)
        wave,
        top_db=-SILENCE_DB_THRESHOLD,  # 40
        frame_length=WIN_LENGTH,  # 25ms 창으로 소리 크기를 잰다.
        hop_length=WIN_LENGTH // 2,  # 12.5ms씩 옮긴다.
    )

    return trimmed, int(start)  # start: 나중에 원래 녹음과 시간을 맞출 때 쓴다. (웹)


def normalize_peak(wave):  # 가장 큰 진폭이 1.0이 되도록 전체에 같은 숫자를 곱한다.

    return wave / float(np.abs(wave).max())  # load_audio에서 무음 파일을 먼저 걸러 내므로 0으로 나눌 일은 없다.


def load_audio(path):  # 음성 파일 하나를 읽는다. 학습·검증·평가·test_samples·웹 모두 이 함수를 거친다.

    if path.lower().endswith((".flac", ".wav")):  # ASVspoof(flac) 등 압축 없는 형식
        wave, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)  # 16kHz 모노로 읽는다. (이미 16kHz면 그대로)
    else:  # m4a, mp3 등 압축 형식 (test_samples 폴더)
        wave = read_with_ffmpeg(path)

    peak = float(np.abs(wave).max()) if len(wave) > 0 else 0.0  # 원래 최대 진폭 (빈 파일이면 0)
    if peak < MIN_PEAK:  # 소리가 거의 없는 파일 (디지털 무음, 마이크 꺼짐)
        raise ValueError(f"소리가 없는 파일이다 (최대 진폭 {peak:.5f} < {MIN_PEAK}): {path}")

    wave, _ = trim_silence(wave)  # 1) 앞뒤 무음을 잘라 낸다. (무음 길이가 real/fake 단서가 되지 않도록)
    wave = normalize_peak(wave)  # 2) 소리 크기만 맞춘다. (ASVspoof는 이미 1.0이라 그대로)

    return wave.astype(np.float32)  # 32비트 실수로 돌려준다.


# ===============================
# 3. 증강: 방 환경, 배속 (load_audio를 거친 소리에 입힌다)
# ===============================

def pink_noise(length, rng):  # 핑크 노이즈: 저음이 크고 고음으로 갈수록 약해지는 잡음 (방·마이크의 바닥 잡음과 비슷)

    spectrum = np.fft.rfft(rng.standard_normal(length))  # 화이트 노이즈(모든 주파수가 같은 세기)를 주파수로 바꾼다.
    freqs = np.fft.rfftfreq(length, d=1 / SAMPLE_RATE)  # 각 칸의 주파수(Hz)
    keep = freqs >= ROOM_NOISE_LOW_HZ  # 귀에 거의 안 들리는 초저음은 뺀다.
    spectrum[keep] /= np.sqrt(freqs[keep])  # 세기가 1/주파수가 되도록 → 진폭은 1/√주파수
    spectrum[~keep] = 0
    noise = np.fft.irfft(spectrum, length)  # 다시 소리로

    return noise / np.sqrt(np.mean(noise ** 2))  # 크기(RMS)를 1로 맞춘다. 실제 크기는 add_room에서 SNR로 정한다.


def room_impulse(rt60, drr_db, rng):  # 방의 잔향 응답: "손뼉을 한 번 쳤을 때 마이크에 들리는 소리"

    t = np.arange(1, int(rt60 * SAMPLE_RATE)) / SAMPLE_RATE  # 울림이 이어지는 시간 (직접 들어온 소리 바로 다음부터 RT60까지)
    tail = rng.standard_normal(len(t)) * np.exp(-np.log(1000) * t / rt60)  # 무작위 반사음이 점점 작아진다. RT60초 뒤에 1/1000 = -60dB
    tail *= np.sqrt(10 ** (-drr_db / 10) / np.sum(tail ** 2))  # 울림 전체의 에너지를 "직접 들어온 소리(1)보다 DRR dB 작게" 맞춘다.

    return np.concatenate([[1.0], tail])  # 맨 앞 1 = 입에서 마이크로 바로 들어온 소리, 그 뒤 = 벽에 반사된 울림


def add_room(wave, rng):  # 방 울림 → 핑크 노이즈로 전체 덮기. 값은 config 범위에서 무작위로

    rt60, drr_db, snr_db = (rng.uniform(*r) for r in (ROOM_RT60_RANGE, ROOM_DRR_RANGE, ROOM_SNR_RANGE))
    wet = fftconvolve(wave, room_impulse(rt60, drr_db, rng))  # (FFT로 빠르게) 말소리에 방 울림을 입힌다. (끝에 RT60만큼 울림 꼬리가 붙는다)
    # 앞뒤에 "잡음만 있는 구간"은 붙이지 않는다. 앞뒤 무음이 있느냐 없느냐로 real을 판단하게 되기 때문이다.
    noise = pink_noise(len(wet), rng) * np.sqrt(np.mean(wet ** 2)) / 10 ** (snr_db / 20)  # 말소리 크기보다 SNR dB만큼 작은 바닥 잡음

    return normalize_peak(wet + noise).astype(np.float32)  # 크기를 다시 1.0으로 (실제 녹음도 load_audio에서 이렇게 맞춘다)


def change_speed(wave, speed):  # 말 속도·목소리 높이를 함께 바꾼다. speed 1.2 = 1.2배 빠르고 약 3음 높게

    # 16kHz 소리를 16k/speed 샘플로 다시 뽑은 뒤 그대로 16kHz로 재생한다. (테이프 빨리 감기)
    # 피치만 바꾸는 방법은 소리를 다시 합성하면서 합성 흔적 같은 왜곡을 만들어서 쓰지 않는다.
    return librosa.resample(wave, orig_sr=SAMPLE_RATE, target_sr=int(round(SAMPLE_RATE / speed)), res_type="soxr_hq").astype(np.float32)


def augment(wave, rng):  # 증강본 하나: 방 환경 또는 배속(0.9, 1.1, 1.2) 중 무작위 하나. 반환: (소리, 이름)

    choice = rng.integers(1 + len(AUGMENT_SPEEDS))  # 0 = 방 환경, 1~3 = 배속
    if choice == 0:
        return add_room(wave, rng), "room"
    speed = AUGMENT_SPEEDS[choice - 1]
    return change_speed(wave, speed), f"speed{speed}"


def file_rng(file_id, variant):  # 파일·증강 종류마다 고정된 난수 (언제 돌려도 같은 증강)

    return np.random.default_rng(zlib.crc32(f"{file_id}_{variant}".encode()))


# ===============================
# 4. 창 나누기 (모든 음성을 같은 길이로 잘라 본다. 길이가 단서가 되지 않도록)
# ===============================

ALL_FEATURES = ["spec", "vocal_tract", "formant", "formant_consistency", "articulation_speed", "source",  # x 후보
                "f0", "voicing"]  # c 후보. 저장할 때는 전부 뽑고, 학습할 때 config의 목록으로 골라 쓴다.


def window_starts(num_samples):  # 창 시작점(샘플) 목록. 처음 창과 끝 창은 고정하고, 그 사이를 WINDOW_HOP_RATIO만큼씩 채운다.

    if WINDOW_SEC is None:  # 창 없음: 파일 전체가 창 하나 (0초부터 끝까지)
        return [0]

    win = int(WINDOW_SEC * SAMPLE_RATE)  # 창 하나의 샘플 수 (1초 = 16,000)
    hop = int(win * WINDOW_HOP_RATIO)  # 창을 옮기는 간격 (반씩 겹치면 0.5초 = 8,000)
    last = num_samples - win  # 끝 창의 시작점 (음성 끝에 딱 맞춘 창)
    if last < 0:  # 창 하나도 꽉 채우지 못하면 (창 길이보다 짧은 음성)
        return []  # 창이 없다. (꽉 차지 않은 창은 쓰지 않는다)

    starts = list(range(0, last, hop))  # 처음 창(0)부터 hop씩: 0, 0.5초, 1초, ... (끝 창 바로 앞까지)
    starts.append(last)  # 끝 창. 짧은 음성이면 처음 창과 같을 수 있다.

    return sorted(set(starts))  # 같은 시작점은 한 번만 (예: 정확히 1초짜리 음성은 창 하나)


# ===============================
# 5. 음성학 특징 (Praat + LPC로 직접 잰다)
# ===============================

def frame_tracks(wave):  # 파일 전체에서 FRAME_STEP_SEC(10ms)마다 F0·포먼트·대역폭·소리 크기·HNR을 한 번에 잰다.

    sound = parselmouth.Sound(wave.astype(np.float64), sampling_frequency=SAMPLE_RATE)  # numpy 소리 → Praat 소리
    pitch = sound.to_pitch(time_step=FRAME_STEP_SEC, pitch_floor=PITCH_FLOOR_HZ, pitch_ceiling=PITCH_CEILING_HZ)  # 음높이 추적
    times = pitch.xs()  # 프레임 중심 시각(초). 다른 값들도 모두 이 시각에서 잰다. → 프레임이 정확히 맞는다.
    f0 = pitch.selected_array["frequency"]  # 프레임마다 F0(Hz). 성대가 안 떠는 프레임(무성음)은 0

    formant = sound.to_formant_burg(time_step=FRAME_STEP_SEC, max_number_of_formants=FORMANT_COUNT,
                                    maximum_formant=FORMANT_MAX_HZ)  # 포먼트 추적 (Burg 방법, Praat 기본)
    formants = np.array([[formant.get_value_at_time(n, t) for n in (1, 2, 3)] for t in times])  # (프레임, 3): F1~F3 (Hz). 못 찾으면 nan
    bandwidths = np.array([[formant.get_bandwidth_at_time(n, t) for n in (1, 2, 3)] for t in times])  # (프레임, 3): B1~B3 (Hz)

    intensity = sound.to_intensity(minimum_pitch=PITCH_FLOOR_HZ, time_step=FRAME_STEP_SEC)  # 소리 크기(dB) 추적
    loudness = np.array([intensity.get_value(t) for t in times])  # (프레임,): 모음 고르는 규칙에 쓴다.

    harmonicity = sound.to_harmonicity_cc(time_step=FRAME_STEP_SEC, minimum_pitch=PITCH_FLOOR_HZ)  # HNR 추적
    hnr = np.array([harmonicity.get_value(t) for t in times])  # (프레임,): 떨림 소리가 잡음보다 몇 dB 큰가. 무성음은 -200

    point_process = call([sound, pitch], "To PointProcess (cc)")  # 성대가 한 번씩 떤 시각들 (jitter, shimmer 계산용)

    tracks = {"time": times, "f0": f0, "formants": formants, "bandwidths": bandwidths, "loudness": loudness, "hnr": hnr}
    return sound, point_process, tracks


def spectrogram_bands(wave):  # 파일 전체 스펙트로그램 → (프레임, SPEC_BANDS) 대역별 log 파워, 프레임 중심 시각(초)

    spec = np.abs(librosa.stft(wave, n_fft=SPEC_N_FFT, hop_length=SPEC_HOP, win_length=WIN_LENGTH)) ** 2  # (257, 프레임): 파워
    spec = spec[:-1]  # 맨 위 칸(8000Hz)을 버려 256칸으로 맞춘다. (대역으로 똑같이 나누려고)
    bands = spec.reshape(SPEC_BANDS, -1, spec.shape[1]).mean(axis=1)  # (32, 프레임): 8칸(250Hz)씩 묶어 평균
    times = np.arange(spec.shape[1]) * SPEC_HOP / SAMPLE_RATE  # 프레임 중심 시각 (center=True라 0초부터)

    return np.log(bands + LOG_EPS).T, times  # (프레임, 32), (프레임,)


def lpc_to_log_areas(coeffs):  # LPC 계수 → 성도 관 토막별 단면적의 log (입술 쪽을 기준 1로 둔 상대값)

    a = coeffs[1:].astype(np.float64)  # 맨 앞의 1을 빼고 a1 ~ ap
    reflection = np.zeros(len(a))  # 토막 경계마다 소리가 얼마나 되돌아오는지 (반사계수)
    for m in range(len(a), 0, -1):  # 높은 차수부터 한 단계씩 내려가며 반사계수를 꺼낸다. (Levinson을 거꾸로)
        k = np.clip(a[m - 1], -0.999, 0.999)  # 이번 경계의 반사계수. ±1이면 관이 막히거나 무한히 넓어져서 살짝 안쪽으로 자른다.
        reflection[m - 1] = k
        if m > 1:
            a = (a[:m - 1] - k * a[m - 2::-1]) / (1 - k ** 2)  # 한 차수 낮은 LPC 계수

    ratios = (1 - reflection) / (1 + reflection)  # 이웃한 두 토막의 단면적 비 (반사계수 → 단면적 비)

    return np.log(np.cumprod(ratios))  # 입술 쪽부터 곱해 나가면 토막마다 상대 단면적. log로 크기 차이를 줄인다.


def vocal_tract_areas(wave, frame_times):  # 고른 모음 프레임들 → (프레임, VOCAL_TRACT_SECTIONS) 토막별 log 단면적

    half = WIN_LENGTH // 2  # 프레임 중심에서 앞뒤로 12.5ms씩 = 25ms 창
    window = np.hamming(WIN_LENGTH)  # 창 양끝을 부드럽게 줄인다. (잘린 끝이 가짜 고음을 만들지 않도록)
    areas = []
    for t in frame_times:
        center = int(round(t * SAMPLE_RATE))  # 프레임 중심 샘플
        piece = wave[max(0, center - half): center + half]  # 25ms 조각
        if len(piece) < WIN_LENGTH:  # 음성 끝에 걸려 25ms가 안 되면 건너뛴다.
            continue
        piece = np.append(piece[0], piece[1:] - PRE_EMPHASIS * piece[:-1]) * window  # 고음 살짝 키우기 → 창 씌우기
        coeffs = librosa.lpc(piece.astype(np.float64), order=VOCAL_TRACT_SECTIONS)  # 관 토막 수만큼의 LPC
        if np.all(np.isfinite(coeffs)):  # 계산이 실패한 조각(아주 작은 소리 등)은 건너뛴다.
            areas.append(lpc_to_log_areas(coeffs))

    return np.array(areas).reshape(-1, VOCAL_TRACT_SECTIONS)  # 하나도 없으면 (0, 16)


def mean_std(values):  # 프레임 값들 (프레임, 차원) → [차원별 평균, 차원별 표준편차]. 창 하나를 숫자 몇 개로 요약한다.

    if len(values) == 0:  # 잴 프레임이 없으면 (예: 모음 프레임이 없음)
        return np.full(2 * values.shape[1], np.nan)  # 빈 값(nan). 학습할 때 이 특징을 켰으면 그 창은 버린다.

    with np.errstate(all="ignore"):  # 한 차원이 모두 nan이면 경고가 나오는데, 결과(nan)는 그대로 둔다.
        return np.concatenate([np.nanmean(values, axis=0), np.nanstd(values, axis=0)])


def window_features(wave, sound, point_process, tracks, spec, spec_times, t0, t1):  # 창 하나 [t0, t1)초 → 특징 묶음 dict. 유성음이 없으면 None

    in_win = (tracks["time"] >= t0) & (tracks["time"] < t1)  # 이 창에 들어가는 프레임
    voiced = in_win & (tracks["f0"] > 0)  # 그중 성대가 떠는 프레임 (유성음)
    if not voiced.any():  # 유성음이 하나도 없는 창은 버린다. (F0, 포먼트, jitter를 잴 수 없다)
        return None

    feats = {}

    # spec: 창 안 프레임들의 대역별 log 파워 → 평균·표준편차 (32 × 2 = 64)
    feats["spec"] = mean_std(spec[(spec_times >= t0) & (spec_times < t1)])

    # formant: 유성음 프레임의 F1~F3, B1~B3 → 평균·표준편차 (6 × 2 = 12)
    feats["formant"] = mean_std(np.hstack([tracks["formants"][voiced], tracks["bandwidths"][voiced]]))

    # vocal_tract: 모음 프레임 = 유성음이면서 창 안 가장 큰 소리보다 VOWEL_INTENSITY_DB 이내 → 토막별 log 단면적 → 평균·표준편차 (16 × 2 = 32)
    loud_enough = tracks["loudness"] >= np.nanmax(tracks["loudness"][in_win]) - VOWEL_INTENSITY_DB
    vowel = voiced & loud_enough
    feats["vocal_tract"] = mean_std(vocal_tract_areas(wave, tracks["time"][vowel]))

    # formant_consistency: 포먼트 간격으로 성도 길이(cm) 추정 → 창 안에서 평균·흔들림 (1 × 2 = 2)
    # 한쪽이 막힌 관(성대 쪽 막힘, 입술 쪽 열림)에서 n번째 포먼트 = (2n - 1) × 소리 속도 / (4 × 관 길이) → 관 길이를 거꾸로 구해 F1~F3 평균
    order = np.array([1, 3, 5])  # 2n - 1 (n = 1, 2, 3)
    lengths = (order * SPEED_OF_SOUND_CM_S / (4 * tracks["formants"][voiced])).mean(axis=1)  # 프레임마다 성도 길이(cm)
    feats["formant_consistency"] = mean_std(lengths[:, None])

    # articulation_speed: 이웃한 두 유성음 프레임 사이에 F1~F3가 1초당 몇 Hz 바뀌었나 → 평균·표준편차 (3 × 2 = 6)
    both = voiced[:-1] & voiced[1:]  # 연이은 두 프레임이 모두 유성음인 곳만 (무성음을 건너뛰면 변화가 부풀려진다)
    speed = np.abs(np.diff(tracks["formants"], axis=0))[both] / FRAME_STEP_SEC  # (쌍, 3) Hz/초
    feats["articulation_speed"] = mean_std(speed)

    # source: 창 구간의 jitter, shimmer와 유성음 프레임 HNR 평균 (3)
    jitter = call(point_process, "Get jitter (local)", t0, t1, PERIOD_FLOOR_SEC, PERIOD_CEILING_SEC, MAX_PERIOD_FACTOR)
    shimmer = call([sound, point_process], "Get shimmer (local)", t0, t1, PERIOD_FLOOR_SEC, PERIOD_CEILING_SEC,
                   MAX_PERIOD_FACTOR, MAX_AMPLITUDE_FACTOR)
    hnr = tracks["hnr"][voiced]
    hnr = hnr[hnr > -200]  # -200은 Praat가 "잴 수 없음"으로 쓰는 값
    feats["source"] = np.array([jitter, shimmer, hnr.mean() if len(hnr) else np.nan])  # 떨림 주기가 모자라면 Praat가 nan을 낸다.

    # c 후보: f0 = 유성음 프레임 F0의 평균·표준편차 (2), voicing = 창 안에서 유성음 프레임 비율 (1)
    feats["f0"] = mean_std(tracks["f0"][voiced][:, None])
    feats["voicing"] = np.array([voiced.sum() / in_win.sum()])

    return feats


def file_windows(wave):  # 음성 하나 → [(시작 초, 특징 묶음), ...]. 유성음이 없는 창은 빠진다.

    sound, point_process, tracks = frame_tracks(wave)  # 프레임 값은 파일 전체에서 한 번만 잰다. (창마다 다시 재지 않는다)
    spec, spec_times = spectrogram_bands(wave)
    windows = []
    window_len = len(wave) / SAMPLE_RATE if WINDOW_SEC is None else WINDOW_SEC  # 창 길이(초). 창 없음이면 파일 전체 길이
    for start in window_starts(len(wave)):
        t0, t1 = start / SAMPLE_RATE, start / SAMPLE_RATE + window_len  # 창 구간(초)
        feats = window_features(wave, sound, point_process, tracks, spec, spec_times, t0, t1)
        if feats is not None:
            windows.append((t0, feats))

    return windows


# ===============================
# 6. 파일 목록 → 창 벡터 묶음 저장·불러오기
# ===============================

def build_split(items, name, variant):  # name: 데이터 이름, variant: "clean" 또는 "aug"

    out_path = os.path.join(FEATURE_DIR, f"{name}_{variant}.npz")
    if os.path.exists(out_path):  # 이미 만들어 두었으면 다시 하지 않는다. (다시 만들려면 파일을 지운다)
        print(f"[{name}_{variant}] 이미 있음")
        return

    rows = {key: [] for key in ALL_FEATURES + ["file_id", "label", "attack_id", "speaker_id", "start_sec", "duration_sec"]}  # 창 하나 = 한 줄
    skipped = {"skipped_file_id": [], "skipped_label": [], "skipped_reason": []}  # 분석하지 않은 파일 (결과와 함께 밝힌다)

    for i, item in enumerate(items):
        wave = load_audio(item["path"])  # 16kHz 모노 → 무음 파일이면 오류 → 앞뒤 무음 자르기 → 최대 진폭 1.0
        if variant == "aug":  # 방 환경 또는 배속 중 하나
            wave, _ = augment(wave, file_rng(item["file_id"], variant))

        reason = None
        if len(wave) < MIN_AUDIO_SEC * SAMPLE_RATE:  # 말소리가 1초 미만이면 분석하지 않는다.
            reason = "short"
        else:
            windows = file_windows(wave)
            if not windows:  # 창은 있었지만 모두 유성음이 없었다.
                reason = "no_voiced"
        if reason:
            skipped["skipped_file_id"].append(item["file_id"])
            skipped["skipped_label"].append(item["label"])
            skipped["skipped_reason"].append(reason)
            continue

        for start_sec, feats in windows:  # 창마다 한 줄씩
            for key in ALL_FEATURES:
                rows[key].append(feats[key])
            for key in ["file_id", "label", "attack_id", "speaker_id"]:
                rows[key].append(item[key])
            rows["start_sec"].append(start_sec)
            rows["duration_sec"].append(len(wave) / SAMPLE_RATE)  # 이 창이 나온 파일의 말소리 길이 (평가에서 길이 구간별로 볼 때 쓴다)

        if (i + 1) % 500 == 0:  # 진행 상황
            print(f"  [{name}_{variant}] {i + 1}/{len(items)} 파일, 창 {len(rows['start_sec'])}개")

    arrays = {key: np.array(value, dtype=np.float32) if key in ALL_FEATURES + ["start_sec", "duration_sec"] else np.array(value)
              for key, value in rows.items()}
    np.savez(out_path, **arrays, **{key: np.array(value) for key, value in skipped.items()})

    # 확인용 출력: 창 수, 특징 묶음마다 모양·빈 값 비율·값 범위, 버린 파일
    print(f"[{name}_{variant}] 저장: 파일 {len(set(arrays['file_id']))}개, 창 {len(arrays['start_sec'])}개")
    for key in ALL_FEATURES:
        values = arrays[key]
        print(f"  {key:20s} {str(values.shape):14s} 빈 값 창 {np.isnan(values).any(axis=1).mean() * 100:5.1f}%"
              f"  값 범위 {np.nanmin(values):9.3f} ~ {np.nanmax(values):9.3f}")
    for reason in ["short", "no_voiced"]:
        labels = [lab for lab, r in zip(skipped["skipped_label"], skipped["skipped_reason"]) if r == reason]
        if labels:
            print(f"  버린 파일({reason}): real {labels.count('bonafide')}개, fake {labels.count('spoof')}개")


def load_split(name, variant="clean"):  # 저장한 창 벡터 묶음 하나를 불러온다.

    data = np.load(os.path.join(FEATURE_DIR, f"{name}_{variant}.npz"))
    return {key: data[key] for key in data.files}


def load_many(names, variants=("clean",)):  # 여러 데이터·증강을 이어 붙여 불러온다. origin: 각 창이 어느 묶음에서 왔는지

    parts = []
    for name in names:
        for variant in variants:
            part = load_split(name, variant)
            part["origin"] = np.full(len(part["file_id"]), f"{name}_{variant}")  # 예: "2019_train_clean" ("source"는 jitter·shimmer·HNR 특징 이름이라 겹치지 않게)
            parts.append(part)

    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}  # 같은 열끼리 이어 붙인다.


def stack_features(data, names):  # 불러온 묶음에서 고른 특징들만 옆으로 이어 붙인다. → (창 수, 차원 합)

    if not names:  # 조건 c를 쓰지 않을 때 (C_FEATURES = [])
        return np.zeros((len(data["file_id"]), 0), dtype=np.float32)

    return np.hstack([data[name] for name in names]).astype(np.float32)


# ===============================
# 7. 실행
# ===============================

if __name__ == "__main__":

    os.makedirs(FEATURE_DIR, exist_ok=True)
    print(f"창 {'없음 (파일 전체)' if WINDOW_SEC is None else f'{WINDOW_SEC:g}초, 이동 {WINDOW_SEC * WINDOW_HOP_RATIO:g}초'} → {FEATURE_DIR}")

    for name in TRAIN_DATA:  # 학습 real: 원본 (+ 증강본)
        items = select_bonafide(name)
        build_split(items, name, "clean")
        if AUGMENT:
            build_split(items, name, "aug")
    for name in DEV_DATA:  # dev real: 원본 그대로
        build_split(select_bonafide(name), name, "clean")
    build_split(select_eval_items(), EVAL_DATA, "clean")  # eval 8,000개 (real + fake)
    for name in EXTRA_EVAL:  # 최신 공격 확인용 (ASVspoof 5)
        build_split(select_extra_eval(name), name, "clean")
