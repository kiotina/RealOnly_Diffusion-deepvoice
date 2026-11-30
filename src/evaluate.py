# ===============================
# evaluate.py  (phonetic 브랜치. 기준: docs/phonetic_criteria.md)
# 학습한 디퓨전(RDM)으로 창마다 점수를 내고, 창 점수를 합쳐 파일을 판정한다. 임계값은 dev real로만 정한다.
# 결과는 "real 기준 → 창별 점수와 특징별 근거 → 합친 판정" 순서로 남긴다.
#
# 점수 내는 법
#   창 하나: 창 벡터 x0(표준화) → t = 50, 100, 200마다 고정 노이즈 16개를 섞어 x_t → RDM이 노이즈 예측
#     → t마다 (예측 − 정답)²의 평균 = 오차 → dev real 창 기준 t별 z → 평균 = 창 점수 (0 = 보통 real 창, 클수록 real답지 않다)
#   특징별 근거: 같은 오차를 특징 묶음(spec, vocal_tract, formant, ...)의 칸끼리만 평균 → dev real 창 기준 z → t 평균
#     = "이 창에서 어느 특징이 real과 얼마나 어긋났나". 판정에는 쓰지 않고 설명으로만 쓴다.
#   파일: 창 점수의 평균 = 파일 점수 → dev real 파일 점수의 90백분위(THRESHOLD_PERCENTILE)를 넘으면 spoof
#   창 임계값(dev real 창 점수의 90백분위)은 "수상한 창" 표시용이다.
#   창이 없으면(config WINDOW_SEC = None) 파일 하나 = 창 하나라서 창 점수가 곧 파일 점수다.
#   길이 구간(LENGTH_BINS_SEC)마다 오탐률·탐지율·EER을 따로 낸다. (길이가 점수를 움직이는지 보려고)
# 분석하지 않은 파일(말소리 1초 미만, 유성음 창 없음, 모든 창에 빈 값)은 지표에서 빼고 개수를 real/fake별로 밝힌다.
#
# 읽는 파일: FEATURE_DIR 의 dev·eval 창 벡터 (preprocess.py), checkpoints/best.pt (train.py)
# 만드는 파일 (outputs/<RUN_NAME>/evaluation_<EVAL_DATA> 폴더)
#   calibration.json          : dev real로 정한 t별·특징별 평균·표준편차, 창 임계값, 파일 임계값
#   windows_<데이터>.csv       : 창마다 시작 시각, t별 z, 창 점수, 수상한 창 여부, 특징별 z
#   predictions_<데이터>.csv   : 파일마다 창 수, 수상한 창 수, 파일 점수, 판정, 특징별 z(창 평균)
#   metrics_<데이터>.json      : EER, AUROC, 오탐률, 탐지율, 공격별 지표, 분석하지 않은 파일 수
#   score_hist_<데이터>.png    : real·fake 파일 점수 분포와 임계값
#   test_samples.csv          : test_samples 파일마다 점수와 판정, 특징별 z
# ===============================

import csv  # 결과 표를 쓴다.
import json  # 보정값과 지표를 저장한다.
import os  # 파일 경로를 다룬다.
import sys  # 화면 출력 설정을 바꾼다.
import time  # 걸린 시간을 잰다.

import matplotlib  # 그림을 저장한다.
matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장한다.
import matplotlib.pyplot as plt  # 점수 분포를 그린다.
import numpy as np  # 점수를 계산한다.
import torch  # 모델 실행
from sklearn.metrics import roc_auc_score, roc_curve  # AUROC, ROC 곡선(EER 계산용)

from config import *  # config.py의 모든 설정값을 가져온다.
from preprocess import file_windows, load_audio, load_many  # 음성 읽기와 창 특징 (학습 때와 똑같이)
from train import RDM, forward_diffusion, pick_inputs, standardize  # 모델, 노이즈 섞기, 입력 고르기, 표준화 (학습 때와 똑같이)


# ===============================
# 1. 준비: 모델, 고정 노이즈, 창 벡터 불러오기
# ===============================

def load_rdm():  # best.pt → (모델, 체크포인트). config와 다른 설정으로 학습한 모델이면 멈춘다.

    checkpoint = torch.load(os.path.join(CHECKPOINT_DIR, "best.pt"), weights_only=False)  # numpy 통계가 함께 있어서 weights_only=False
    if checkpoint["x_features"] != X_FEATURES or checkpoint["c_features"] != C_FEATURES:  # 특징이 다르면 벡터 뜻이 달라진다.
        raise ValueError(f"모델은 x={checkpoint['x_features']}, c={checkpoint['c_features']}로 학습했는데 config는 x={X_FEATURES}, c={C_FEATURES}이다.")
    if checkpoint["window_sec"] != WINDOW_SEC or checkpoint["hop_ratio"] != WINDOW_HOP_RATIO:  # 창 설정이 다르면 특징 값의 뜻이 달라진다.
        raise ValueError(f"모델은 창 {checkpoint['window_sec']}초(이동 비율 {checkpoint['hop_ratio']})로 학습했는데 config는 {WINDOW_SEC}초({WINDOW_HOP_RATIO})이다.")
    model = RDM(checkpoint["x_dim"], checkpoint["c_dim"]).to(DEVICE)
    model.load_state_dict(checkpoint["model"])
    model.eval()  # Dropout을 끈다. (늘 같은 점수가 나오도록)
    print(f"RDM: {checkpoint['train_data']} (증강 {checkpoint['augment']}), step {checkpoint['step']}, dev real 손실 {checkpoint['val_loss']:.4f}")

    return model, checkpoint


def make_fixed_noises(x_dim):  # 모든 창이 똑같은 노이즈 16개로 시험을 본다. (창마다 운이 달라지지 않도록)

    generator = torch.Generator().manual_seed(SEED)
    return torch.randn((NOISE_COUNT, x_dim), generator=generator).to(DEVICE)  # (16, x 차원)


def load_windows(names, checkpoint):  # 저장한 창 벡터(데이터 이름 목록) → 표준화한 x, c, 창 정보, 특징별 차원, 분석하지 않은 파일 수

    data = load_many(names)
    x, c, keep = pick_inputs(data, "+".join(names))  # 켠 특징만 고르고 빈 값 창을 버린다. (학습 때와 똑같이)
    x = standardize(x, checkpoint["x_mean"], checkpoint["x_std"])  # train real 통계로 표준화
    c = standardize(c, checkpoint["c_mean"], checkpoint["c_std"])
    info = {key: data[key][keep] for key in ["file_id", "label", "attack_id", "start_sec", "duration_sec", "origin"]}  # 남은 창의 정보
    dims = [data[feature].shape[1] for feature in X_FEATURES]  # x 안에서 특징 묶음마다 몇 칸인지 (예: spec 64, vocal_tract 32, ...)

    # 분석하지 않은 파일: 전처리에서 버린 것(short, no_voiced) + 창이 모두 빈 값이라 여기서 빠진 것(all_nan)
    label_of = dict(zip(data["file_id"], data["label"]))
    all_nan = sorted(set(data["file_id"]) - set(info["file_id"]))
    reasons = list(data["skipped_reason"]) + ["all_nan"] * len(all_nan)
    labels = list(data["skipped_label"]) + [label_of[file_id] for file_id in all_nan]
    skipped = {reason: {label: sum(1 for r, l in zip(reasons, labels) if r == reason and l == label) for label in ["bonafide", "spoof"]}
               for reason in ["short", "no_voiced", "all_nan"]}
    print(f"  분석하지 않은 파일: " + ", ".join(f"{r} real {n['bonafide']}·fake {n['spoof']}" for r, n in skipped.items()))

    return x, c, info, dims, skipped


# ===============================
# 2. 오차 측정과 점수
# ===============================

def measure_errors(model, x0, c, noises, dims):  # 표준화한 창 벡터 → 전체 오차 (N, t 수), 특징별 오차 (N, t 수, 특징 수). 노이즈 16개의 평균

    x0 = torch.tensor(x0, dtype=torch.float32, device=DEVICE)
    c = torch.tensor(c, dtype=torch.float32, device=DEVICE)
    edges = np.cumsum([0] + dims)  # 특징 묶음의 칸 경계 (예: 0, 64, 96, 108, ...)
    total = np.zeros((len(x0), len(SCORE_TIMESTEPS)))  # (N, 3)
    feature = np.zeros((len(x0), len(SCORE_TIMESTEPS), len(dims)))  # (N, 3, 특징 수)
    with torch.no_grad():
        for j, t_value in enumerate(SCORE_TIMESTEPS):  # t = 50, 100, 200
            t = torch.full((len(x0),), t_value, device=DEVICE)  # 모든 창에 같은 t
            for noise in noises:  # 노이즈 16개
                noise = noise.expand_as(x0)  # (x 차원,) → (N, x 차원): 모든 창에 같은 노이즈
                x_t, _ = forward_diffusion(x0, t, noise)  # x에만 노이즈를 섞는다.
                squared = (model(x_t, t, c) - noise) ** 2  # (N, x 차원): 칸마다 (예측 − 정답)²
                total[:, j] += squared.mean(dim=1).cpu().numpy() / len(noises)  # 모든 칸 평균 = 창 점수에 쓰는 오차
                for k in range(len(dims)):  # 특징 묶음의 칸끼리만 평균 = 특징별 근거
                    feature[:, j, k] += squared[:, edges[k]:edges[k + 1]].mean(dim=1).cpu().numpy() / len(noises)

    return total, feature


def calibrate(total, feature):  # dev real 창 오차의 t별·특징별 평균·표준편차 (t와 특징마다 오차 크기가 달라서 맞춘다)

    return {"total_mean": total.mean(axis=0).tolist(), "total_std": total.std(axis=0).tolist(),  # (t 수,)
            "feature_mean": feature.mean(axis=0).tolist(), "feature_std": feature.std(axis=0).tolist()}  # (t 수, 특징 수)


def window_scores(total, feature, calibration):  # 오차 → 창 점수 (N,), t별 z (N, t 수), 특징별 z (N, 특징 수)

    z_t = (total - np.array(calibration["total_mean"])) / np.array(calibration["total_std"])  # 0 = 보통 dev real 창
    z_feature = (feature - np.array(calibration["feature_mean"])) / np.array(calibration["feature_std"])  # (N, t 수, 특징 수)

    return z_t.mean(axis=1), z_t, z_feature.mean(axis=1)  # t 평균 (창 점수 계산과 같은 방식)


def score_windows(model, x, c, info, noises, dims, calibration):  # 창 정보에 점수들을 붙인다.

    total, feature = measure_errors(model, x, c, noises, dims)
    score, z_t, z_feature = window_scores(total, feature, calibration)

    return {**info, "score": score, "z_t": z_t, "z_feature": z_feature}


def summarize_files(windows, window_threshold):  # 창 → 파일: 창 점수 평균 = 파일 점수, 특징별 z도 창 평균, 수상한 창 수

    files, first, inverse, counts = np.unique(windows["file_id"], return_index=True, return_inverse=True, return_counts=True)

    def mean_per_file(values):  # 창 값 (N, ...) → 파일 값 (파일 수, ...): 같은 파일의 창끼리 평균
        sums = np.zeros((len(files),) + values.shape[1:])
        np.add.at(sums, inverse, values)  # 창 값을 자기 파일 칸에 더한다.
        return sums / counts.reshape((-1,) + (1,) * (values.ndim - 1))

    return {"file_id": files, "label": windows["label"][first], "attack_id": windows["attack_id"][first],
            "origin": windows["origin"][first], "duration_sec": windows["duration_sec"][first], "num_windows": counts,
            "num_over": np.bincount(inverse, weights=(windows["score"] > window_threshold).astype(float)).astype(int),  # 창 임계값을 넘은 창 수
            "score": mean_per_file(windows["score"]), "z_feature": mean_per_file(windows["z_feature"])}


# ===============================
# 3. 지표
# ===============================

def compute_eer(labels, scores):  # EER: 오탐률(real→fake)과 미탐률(fake→real)이 같아지는 지점의 오류율

    fpr, tpr, _ = roc_curve(labels, scores)  # 임계값을 바꿔 가며 오탐률, 탐지율을 계산한다.
    fnr = 1 - tpr  # 미탐률 = 1 − 탐지율
    idx = np.argmin(np.abs(fnr - fpr))  # 두 값이 가장 가까운 지점

    return float((fpr[idx] + fnr[idx]) / 2)


def compute_metrics(labels, attacks, scores, threshold):  # labels: "bonafide"/"spoof", attacks: 공격 ID, scores: 파일 점수

    y = (labels == "spoof").astype(int)  # fake=1, real=0

    metrics = {
        "eer": compute_eer(y, scores),
        "auroc": float(roc_auc_score(y, scores)),  # 0.5 = 우연, 0.5보다 작으면 fake의 오차가 오히려 작다는 뜻
        "threshold": float(threshold),
        "false_alarm_rate": float((scores[y == 0] > threshold).mean()),  # real인데 fake로 판정한 비율
        "detection_rate": float((scores[y == 1] > threshold).mean()),  # fake를 fake로 판정한 비율
        "per_attack": {},
    }

    for attack in sorted(set(attacks[y == 1])):  # 공격마다: eval real 전체 vs 그 공격의 fake
        use = (y == 0) | (attacks == attack)
        metrics["per_attack"][str(attack)] = {  # numpy 문자열 → 일반 문자열 (json 저장용)
            "num_spoof": int((attacks == attack).sum()),
            "eer": compute_eer(y[use], scores[use]),
            "auroc": float(roc_auc_score(y[use], scores[use])),
        }

    return metrics


def length_report(files, threshold):  # 말소리 길이 구간마다 파일 수, 오탐률, 탐지율, EER. 길이가 점수를 움직이는지 본다.

    edges = LENGTH_BINS_SEC + [float("inf")]  # 예: 1, 2, 4, 8, ∞ → 구간 1~2, 2~4, 4~8, 8초 이상
    report = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        name = f"{lo}~{hi}초" if hi != float("inf") else f"{lo}초 이상"
        use = (files["duration_sec"] >= lo) & (files["duration_sec"] < hi)
        y = (files["label"][use] == "spoof").astype(int)  # fake=1, real=0
        scores = files["score"][use]
        report[name] = {
            "num_real": int((y == 0).sum()), "num_fake": int((y == 1).sum()),
            "false_alarm_rate": float((scores[y == 0] > threshold).mean()) if (y == 0).any() else None,  # 이 구간 real 오탐
            "detection_rate": float((scores[y == 1] > threshold).mean()) if (y == 1).any() else None,  # 이 구간 fake 탐지
            "eer": compute_eer(y, scores) if (y == 0).any() and (y == 1).any() else None,  # real과 fake가 다 있을 때만
        }

    return report


def print_length_report(report):  # length_report를 한 구간에 한 줄로 출력한다. (없는 값은 -)

    for name, r in report.items():
        show = lambda v: "-" if v is None else f"{v * 100:5.1f}%"
        print(f"    {name:8s} real {r['num_real']:5d} · fake {r['num_fake']:5d} | 오탐 {show(r['false_alarm_rate'])} | "
              f"탐지 {show(r['detection_rate'])} | EER {show(r['eer'])}")


# ===============================
# 4. test_samples (라벨 파일 없는 음성 폴더. 창별 근거를 화면에 보여 준다)
# ===============================

def score_test_samples(model, checkpoint, noises, dims, calibration, out_path):  # 폴더 안 파일마다 창 점수 → 파일 판정

    if not os.path.isdir(TEST_SAMPLES_DIR):  # test_samples 폴더는 GitHub에 올리지 않아서, 저장소를 막 받은 컴퓨터에는 없다.
        print(f"[오류] test_samples 폴더가 없어 건너뜁니다: {TEST_SAMPLES_DIR}")  # eval 결과는 이미 저장됐으니 여기서 멈출 필요가 없다.
        return

    names = []  # test_samples 아래 모든 음성 파일 (하위 폴더 포함. 예: pbl_drive/KOR/...)
    for folder, sub_folders, files in os.walk(TEST_SAMPLES_DIR):
        for file in files:
            if file.lower().endswith((".wav", ".flac", ".mp3", ".m4a")):  # 음성 파일만 (txt 등은 건너뛴다)
                names.append(os.path.relpath(os.path.join(folder, file), TEST_SAMPLES_DIR))  # test_samples 기준 경로

    print(f"\ntest_samples: 창 점수 0 = 보통 real 창, 창 임계값 {calibration['window_threshold']:.2f} (*), 파일 임계값 {calibration['threshold']:.2f}")
    rows = []
    for name in sorted(names):  # 경로 이름순
        row = {"file": name}
        try:
            wave = load_audio(os.path.join(TEST_SAMPLES_DIR, name))  # 학습과 같은 음성 읽기
        except ValueError as error:  # 소리가 없는 파일 (load_audio가 낸 오류)
            print(f"  {name}: 건너뜀 ({error})")
            continue
        row["seconds"] = round(len(wave) / SAMPLE_RATE, 1)

        # 학습·평가와 같은 규칙으로 분석하지 않는 경우: 말소리 1초 미만, 유성음 창 없음, 모든 창에 빈 값
        windows = file_windows(wave) if len(wave) >= MIN_AUDIO_SEC * SAMPLE_RATE else []
        x = np.array([np.hstack([feats[f] for f in X_FEATURES]) for _, feats in windows]).reshape(len(windows), -1)
        c = np.array([np.hstack([feats[f] for f in C_FEATURES] or [[]]) for _, feats in windows]).reshape(len(windows), -1)
        keep = ~np.isnan(x).any(axis=1) & ~np.isnan(c).any(axis=1) if len(windows) else np.zeros(0, bool)
        if not keep.any():
            row["pred"] = "short" if len(wave) < MIN_AUDIO_SEC * SAMPLE_RATE else ("no_voiced" if not windows else "all_nan")
            print(f"  {name[-50:]:50s} {row['seconds']:5.1f}초 | 분석하지 않음 ({row['pred']})")
            rows.append(row)
            continue

        starts = np.array([start for start, _ in windows])[keep]
        info = {"start_sec": starts}
        x = standardize(x[keep].astype(np.float32), checkpoint["x_mean"], checkpoint["x_std"])
        c = standardize(c[keep].astype(np.float32), checkpoint["c_mean"], checkpoint["c_std"])
        scored = score_windows(model, x, c, info, noises, dims, calibration)

        # 화면: 창마다 점수와 가장 크게 어긋난 특징 → 합친 판정
        score = float(scored["score"].mean())  # 파일 점수 = 창 점수 평균
        num_over = int((scored["score"] > calibration["window_threshold"]).sum())
        row.update({"num_windows": len(starts), "num_over": num_over, "score": round(score, 3),
                    "pred": "spoof" if score > calibration["threshold"] else "bonafide"})
        row.update({f"z_{f}": round(float(z), 2) for f, z in zip(X_FEATURES, scored["z_feature"].mean(axis=0))})
        rows.append(row)
        print(f"  {name[-50:]:50s} {row['seconds']:5.1f}초, 창 {len(starts)}개")
        for start, window_score, z_feature in zip(starts, scored["score"], scored["z_feature"]):
            mark = "*" if window_score > calibration["window_threshold"] else " "
            top = X_FEATURES[int(np.argmax(z_feature))]  # 이 창에서 real과 가장 크게 어긋난 특징
            print(f"    {start:5.1f}초 {window_score:6.2f} {mark}  (가장 큰 어긋남: {top} {z_feature.max():.1f})")
        print(f"    → 창 평균 {score:.2f} {'>' if score > calibration['threshold'] else '≤'} {calibration['threshold']:.2f} → {row['pred']}"
              f" (수상한 창 {num_over}/{len(starts)})")

    fields = ["file", "seconds", "num_windows", "num_over", "score", "pred"] + [f"z_{f}" for f in X_FEATURES]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)  # 분석하지 않은 파일은 빈칸으로 남는다.
        writer.writeheader()
        writer.writerows(rows)


# ===============================
# 5. 저장
# ===============================

def save_windows(windows, window_threshold, out_path):  # 창마다 시작 시각, t별 z, 창 점수, 수상한 창 여부, 특징별 z

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_id", "label", "attack_id", "start_sec"] + [f"z_t{t}" for t in SCORE_TIMESTEPS]
                        + ["score", "over"] + [f"z_{f}" for f in X_FEATURES])
        for i in range(len(windows["score"])):
            writer.writerow([windows["file_id"][i], windows["label"][i], windows["attack_id"][i], f"{windows['start_sec'][i]:.2f}"]
                            + [f"{z:.4f}" for z in windows["z_t"][i]]
                            + [f"{windows['score'][i]:.4f}", int(windows["score"][i] > window_threshold)]
                            + [f"{z:.4f}" for z in windows["z_feature"][i]])


def save_predictions(files, threshold, out_path):  # 파일마다 창 수, 수상한 창 수, 파일 점수, 판정, 특징별 z

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_id", "label", "attack_id", "num_windows", "num_over", "score", "pred"] + [f"z_{f}" for f in X_FEATURES])
        for i in range(len(files["score"])):
            writer.writerow([files["file_id"][i], files["label"][i], files["attack_id"][i], files["num_windows"][i], files["num_over"][i],
                             f"{files['score'][i]:.6f}", "spoof" if files["score"][i] > threshold else "bonafide"]
                            + [f"{z:.4f}" for z in files["z_feature"][i]])


def save_score_hist(scores, labels, threshold, title, out_path):  # real·fake 파일 점수 분포와 임계값

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(scores[labels == "bonafide"], bins=100, density=True, alpha=0.6, label=f"bona fide ({(labels == 'bonafide').sum()})")
    ax.hist(scores[labels == "spoof"], bins=100, density=True, alpha=0.6, label=f"spoof ({(labels == 'spoof').sum()})")  # 개수가 달라서 밀도로
    ax.axvline(threshold, color="black", linestyle="--", label=f"threshold (dev real {THRESHOLD_PERCENTILE}%)")
    ax.set_title(title)
    ax.set_xlabel("file score = mean window score (higher = less real-like)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ===============================
# 6. 실행
# ===============================

if __name__ == "__main__":

    sys.stdout.reconfigure(errors="replace")  # 파일 이름에 콘솔(cp949)이 못 쓰는 글자(— 등)가 있어도 멈추지 않고 ?로 바꿔 출력한다.
    start = time.time()
    os.makedirs(EVAL_DIR, exist_ok=True)
    model, checkpoint = load_rdm()
    noises = make_fixed_noises(checkpoint["x_dim"])

    # ----- dev real: 보정과 임계값 (fake는 쓰지 않는다) -----
    dev_x, dev_c, dev_info, dims, _ = load_windows(DEV_DATA, checkpoint)  # dev 데이터 여러 개면 이어 붙인다. (예: 2019 dev + LibriSpeech test-clean)
    dev_total, dev_feature = measure_errors(model, dev_x, dev_c, noises, dims)
    calibration = calibrate(dev_total, dev_feature)  # 창 오차 기준 (dev real 창 전체)
    dev_windows = {**dev_info, **dict(zip(["score", "z_t", "z_feature"], window_scores(dev_total, dev_feature, calibration)))}
    calibration["window_threshold"] = float(np.percentile(dev_windows["score"], THRESHOLD_PERCENTILE))  # 수상한 창 표시용
    dev_files = summarize_files(dev_windows, calibration["window_threshold"])
    calibration["threshold"] = float(np.percentile(dev_files["score"], THRESHOLD_PERCENTILE))  # 판정용: dev real 파일 점수의 90백분위
    calibration["x_features"], calibration["feature_dims"] = X_FEATURES, dims
    with open(os.path.join(EVAL_DIR, "calibration.json"), "w", encoding="utf-8") as f:
        json.dump(calibration, f, indent=2)
    print(f"dev real: 창 {len(dev_windows['score'])}개, 파일 {len(dev_files['score'])}개 | "
          f"창 임계값 {calibration['window_threshold']:.3f}, 파일 임계값 {calibration['threshold']:.3f}")
    for origin in np.unique(dev_files["origin"]):  # dev 묶음마다 오탐률 (한 출처만 유난히 높으면 그 출처 real의 점수 위치가 다르다)
        part = dev_files["score"][dev_files["origin"] == origin]
        print(f"  {origin:18s} {len(part):5d}개 | 점수 중앙값 {np.median(part):6.2f} | 오탐 {np.mean(part > calibration['threshold']) * 100:4.1f}%")
    print("  길이 구간별:")
    print_length_report(length_report(dev_files, calibration["threshold"]))

    # ----- eval: 여기서 처음 fake를 본다. (1차 실험은 방 환경 eval을 하지 않는다) -----
    for eval_name in [EVAL_DATA] + EXTRA_EVAL:
        x, c, info, _, skipped = load_windows([eval_name], checkpoint)
        windows = score_windows(model, x, c, info, noises, dims, calibration)
        files = summarize_files(windows, calibration["window_threshold"])
        metrics = compute_metrics(files["label"], files["attack_id"], files["score"], calibration["threshold"])
        metrics["num_files"] = {label: int((files["label"] == label).sum()) for label in ["bonafide", "spoof"]}  # 분석한 파일 수
        metrics["skipped"] = skipped  # 분석하지 않은 파일 수 (이유별, real/fake별)
        metrics["by_length"] = length_report(files, calibration["threshold"])  # 말소리 길이 구간별 오탐·탐지·EER
        with open(os.path.join(EVAL_DIR, f"metrics_{eval_name}.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        save_windows(windows, calibration["window_threshold"], os.path.join(EVAL_DIR, f"windows_{eval_name}.csv"))
        save_predictions(files, calibration["threshold"], os.path.join(EVAL_DIR, f"predictions_{eval_name}.csv"))
        save_score_hist(files["score"], files["label"], calibration["threshold"], f"{RUN_NAME}: {eval_name}",
                        os.path.join(EVAL_DIR, f"score_hist_{eval_name}.png"))

        print(f"\n{eval_name} (파일 real {metrics['num_files']['bonafide']}·fake {metrics['num_files']['spoof']}, 창 {len(windows['score'])}개) | "
              f"EER {metrics['eer'] * 100:.2f}% | AUROC {metrics['auroc']:.4f} | "
              f"오탐률 {metrics['false_alarm_rate'] * 100:.1f}% | 탐지율 {metrics['detection_rate'] * 100:.1f}%")
        print("  공격별 AUROC: " + " ".join(f"{a[1:]}:{m['auroc']:.2f}" for a, m in metrics["per_attack"].items()))
        print("  길이 구간별:")
        print_length_report(metrics["by_length"])
        print("  특징별 z 중앙값 (파일, real / fake): " + " | ".join(
            f"{f} {np.median(files['z_feature'][files['label'] == 'bonafide', k]):.2f} / {np.median(files['z_feature'][files['label'] == 'spoof', k]):.2f}"
            for k, f in enumerate(X_FEATURES)))
    print(f"\n(test_samples 전까지 {time.time() - start:.0f}초)")

    # ----- test_samples -----
    score_test_samples(model, checkpoint, noises, dims, calibration, os.path.join(EVAL_DIR, "test_samples.csv"))
    print(f"\n끝: 전체 {time.time() - start:.0f}초")
