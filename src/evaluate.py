# ===============================
# evaluate.py
# 학습한 디퓨전(RDM)으로 파일마다 점수를 내고, dev real로 임계값을 정해 eval을 평가한다. 끝에 test_samples/도 판정한다.
#
# 점수 내는 법 (파일 하나)
#   파일 벡터(표준화) x0 → t = 50, 100, 200마다 고정 노이즈 16개를 섞어 x_t → RDM이 노이즈 예측
#   → t마다 (예측 − 정답)²의 평균 = 오차 3개 → dev real 기준 t별 z 3개 → 평균 = 이상 점수 (클수록 real답지 않다)
#   (LENGTH_CORRECTION) → 이상 점수 − "그 길이의 보통 dev real 점수" (dev real로 맞춘 직선 a·log(초) + b)
# 판정: 이상 점수 > dev real 이상 점수의 90백분위(THRESHOLD_PERCENTILE) → spoof
#
# 읽는 파일: outputs/rdm_features_xlsr_l22/ 의 dev·eval 벡터 (preprocess.py), checkpoints/best.pt (train.py)
# 만드는 파일 (outputs/<RUN_NAME>/evaluation_<EVAL_DATA> 폴더)
#   calibration.json : dev real로 정한 t별 평균·표준편차와 임계값 (웹 서버도 이 값을 쓴다)
#   metrics_<데이터>_<clean|room>.json, predictions_..., score_hist_... (EVAL_DATA clean·room, EXTRA_EVAL clean)
#                    : 깨끗한 eval, 방 환경을 입힌 eval, ASVspoof 5 각각의 지표·파일별 판정·점수 분포
#   test_samples.csv : test_samples 파일마다 점수와 판정
#   metrics_<TEST_SET>.json : 시험용 평가셋(test_samples/ko_test/real, /<생성기>)의 생성기별 EER·AUROC·탐지율, real 오탐률
# ===============================

import csv  # 결과 표를 쓴다.
import json  # 보정값과 지표를 저장한다.
import os  # 파일 경로를 다룬다.
import time  # 걸린 시간을 잰다.

import matplotlib  # 그림을 저장한다.
matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장한다.
import matplotlib.pyplot as plt  # 점수 분포를 그린다.
import numpy as np  # 점수를 계산한다.
import torch  # 모델 실행
from sklearn.metrics import roc_auc_score, roc_curve  # AUROC, ROC 곡선(EER 계산용)

from config import *  # config.py의 모든 설정값을 가져온다.
from preprocess import file_vector, item_seconds, load_audio, load_many, load_xlsr, select_bonafide, select_eval_items, select_extra_eval  # 음성 읽기와 파일 벡터 (학습 때와 똑같이), 길이
from train import RDM, forward_diffusion, standardize  # 모델, 노이즈 섞기, 표준화 (학습 때와 똑같이)


# ===============================
# 1. 준비: 모델, 고정 노이즈
# ===============================

def load_rdm(checkpoint_dir=CHECKPOINT_DIR, layer=XLSR_LAYER):  # best.pt → (모델, 표준화 평균, 표준편차)
    # 보통은 config의 모델 폴더·층. 웹은 모델을 두 개 불러서 폴더·층을 직접 넘긴다.

    checkpoint = torch.load(os.path.join(checkpoint_dir, "best.pt"), weights_only=False)  # numpy 통계가 함께 있어서 weights_only=False
    if checkpoint["layer"] != layer:  # 다른 층으로 학습한 모델이면 벡터 뜻이 달라서 멈춘다.
        raise ValueError(f"모델은 {checkpoint['layer']}층으로 학습했는데 지금 쓰려는 층은 {layer}층이다.")
    model = RDM().to(DEVICE)
    model.load_state_dict(checkpoint["model"])
    model.eval()  # Dropout을 끈다. (늘 같은 점수가 나오도록)
    print(f"RDM: {checkpoint.get('train_data', '?')} (증강 {checkpoint.get('augment', '?')}), "  # 예전 체크포인트(논문 모델)에는 학습 정보가 없다.
          f"step {checkpoint.get('step', checkpoint.get('epoch'))}, dev real 손실 {checkpoint['val_loss']:.4f}")

    return model, checkpoint["mean"], checkpoint["std"]


def make_fixed_noises():  # 모든 파일이 똑같은 노이즈 16개로 시험을 본다. (파일마다 운이 달라지지 않도록)

    generator = torch.Generator().manual_seed(SEED)
    return torch.randn((NOISE_COUNT, XLSR_DIM), generator=generator).to(DEVICE)  # (16, 1024)


# ===============================
# 2. 오차 측정과 점수
# ===============================

def measure_errors(model, x0, noises):  # 표준화한 벡터 (N, 1024) → t별 오차 (N, t 수). 노이즈 16개의 평균

    x0 = torch.tensor(x0, dtype=torch.float32, device=DEVICE)
    errors = np.zeros((len(x0), len(SCORE_TIMESTEPS)))  # (N, 3)
    with torch.no_grad():
        for j, t_value in enumerate(SCORE_TIMESTEPS):  # t = 50, 100, 200
            t = torch.full((len(x0),), t_value, device=DEVICE)  # 모든 파일에 같은 t
            for noise in noises:  # 노이즈 16개
                noise = noise.expand_as(x0)  # (1024,) → (N, 1024): 모든 파일에 같은 노이즈
                x_t, _ = forward_diffusion(x0, t, noise)  # 노이즈를 섞는다.
                error = ((model(x_t, t) - noise) ** 2).mean(dim=1)  # (N,): 파일마다 (예측 − 정답)²의 평균
                errors[:, j] += error.cpu().numpy() / len(noises)  # 16개 평균

    return errors


def calibrate(dev_errors):  # dev real 오차의 t별 평균·표준편차 (t마다 오차 크기가 달라서 맞춘다)

    return {"mean": dev_errors.mean(axis=0).tolist(), "std": dev_errors.std(axis=0).tolist()}


def file_scores(errors, calibration):  # (N, t 수) → (N,): t별 z의 평균 = 이상 점수. 0 = 보통 dev real, 클수록 real답지 않다.

    z = (errors - np.array(calibration["mean"])) / np.array(calibration["std"])

    return z.mean(axis=1)


def fit_length(scores, seconds):  # dev real: 점수 ≈ a·log(초) + b 직선 (최소제곱). 짧을수록 점수가 높은 정도를 잰다.

    a, b = np.polyfit(np.log(seconds), scores, 1)
    return [float(a), float(b)]


def correct_length(scores, seconds, calibration):  # 이상 점수 − 그 길이의 보통 real 점수. 보정값이 없으면 (LENGTH_CORRECTION = False) 그대로

    if "length_fit" not in calibration:
        return scores
    a, b = calibration["length_fit"]

    return scores - (a * np.log(seconds) + b)


# ===============================
# 3. 지표
# ===============================

def compute_eer(labels, scores):  # EER: 오탐률(real→fake)과 미탐률(fake→real)이 같아지는 지점의 오류율

    fpr, tpr, _ = roc_curve(labels, scores)  # 임계값을 바꿔 가며 오탐률, 탐지율을 계산한다.
    fnr = 1 - tpr  # 미탐률 = 1 − 탐지율
    idx = np.argmin(np.abs(fnr - fpr))  # 두 값이 가장 가까운 지점

    return float((fpr[idx] + fnr[idx]) / 2)


def compute_metrics(labels, attacks, scores, threshold):  # labels: "bonafide"/"spoof", attacks: 공격 ID, scores: 이상 점수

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


# ===============================
# 4. test_samples (라벨 파일 없는 음성 폴더)
# ===============================

def score_test_samples(model, mean, std, noises, calibration, out_path):  # 폴더 안 파일마다 점수와 판정

    if not os.path.isdir(TEST_SAMPLES_DIR):  # test_samples 폴더는 GitHub에 올리지 않아서, 저장소를 막 받은 컴퓨터에는 없다.
        print(f"[오류] test_samples 폴더가 없어 건너뜁니다: {TEST_SAMPLES_DIR}")  # eval 결과는 이미 저장됐으니 여기서 멈출 필요가 없다.
        return

    extractor, xlsr = load_xlsr()  # test_samples는 벡터가 저장되어 있지 않아서 여기서 XLS-R로 뽑는다.
    rows = []
    names = []  # test_samples 아래 모든 음성 파일 (하위 폴더 포함. 예: pbl_drive/KOR/...)
    for folder, sub_folders, files in os.walk(TEST_SAMPLES_DIR):
        for file in files:
            if file.lower().endswith((".wav", ".flac", ".mp3", ".m4a")):  # 음성 파일만 (txt 등은 건너뛴다)
                names.append(os.path.relpath(os.path.join(folder, file), TEST_SAMPLES_DIR))  # test_samples 기준 경로
    for name in sorted(names):  # 경로 이름순
        try:
            wave = load_audio(os.path.join(TEST_SAMPLES_DIR, name))  # 학습과 같은 음성 읽기
        except ValueError as error:  # 소리가 없는 파일 (load_audio가 낸 오류)
            print(f"  {name}: 건너뜀 ({error})")
            continue
        x0 = standardize(file_vector(wave, extractor, xlsr)[None], mean, std)  # (1, 1024)
        score = float(file_scores(measure_errors(model, x0, noises), calibration)[0])
        score = float(correct_length(score, len(wave) / SAMPLE_RATE, calibration))  # 길이 보정 (load_audio로 무음을 자른 뒤 길이)
        rows.append({"file": name, "seconds": round(len(wave) / SAMPLE_RATE, 1), "score": round(score, 3),
                     "pred": "spoof" if score > calibration["threshold"] else "bonafide"})

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "seconds", "score", "pred"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\ntest_samples {len(rows)}개 (임계값 {calibration['threshold']:.3f})")
    for row in rows:
        if not row["file"].startswith(TEST_SET + os.sep):  # 시험용 평가셋은 파일이 많아서 아래에 요약만 낸다.
            print(f"  {row['file'][-50:]:50s} {row['seconds']:5.1f}초 | 점수 {row['score']:7.3f} → {row['pred']}")

    return rows


def summarize_test_set(rows, threshold, out_path):  # 시험용 평가셋(test_samples/<TEST_SET>/): 폴더 이름(real / 생성기)으로 생성기별 지표

    groups = {}  # 폴더 이름 → 점수 목록
    for row in rows:
        parts = row["file"].split(os.sep)  # 예: ["ko_test", "gptsovits", "xxx.wav"]
        if len(parts) >= 3 and parts[0] == TEST_SET:
            groups.setdefault(parts[1], []).append(row["score"])
    if "real" not in groups:  # 시험용 평가셋이 아직 없으면 건너뛴다.
        return

    real = np.array(groups.pop("real"))
    results = {"threshold": threshold, "num_real": len(real), "false_alarm_rate": float((real > threshold).mean()), "generators": {}}
    print(f"\n{TEST_SET}: real {len(real)}개, 오탐률 {results['false_alarm_rate'] * 100:.1f}%")
    for name, fake in sorted(groups.items()):  # 생성기마다: real 전체 vs 그 생성기의 fake
        fake = np.array(fake)
        labels = np.r_[np.zeros(len(real)), np.ones(len(fake))]  # real=0, fake=1
        scores = np.r_[real, fake]
        results["generators"][name] = {"num_fake": len(fake), "eer": compute_eer(labels, scores),
                                       "auroc": float(roc_auc_score(labels, scores)), "detection_rate": float((fake > threshold).mean())}
        m = results["generators"][name]
        print(f"  {name:12s} fake {len(fake):4d}개 | EER {m['eer'] * 100:5.2f}% | AUROC {m['auroc']:.3f} | 탐지율 {m['detection_rate'] * 100:5.1f}%")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


# ===============================
# 5. 저장
# ===============================

def save_predictions(data, scores, threshold, out_path):  # eval 파일마다 점수와 판정

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_id", "label", "attack_id", "score", "pred"])
        for file_id, label, attack, score in zip(data["file_id"], data["label"], data["attack_id"], scores):
            writer.writerow([file_id, label, attack, f"{score:.6f}", "spoof" if score > threshold else "bonafide"])


def save_score_hist(scores, labels, threshold, title, out_path):  # real·fake 점수 분포와 임계값

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(scores[labels == "bonafide"], bins=100, density=True, alpha=0.6, label=f"bona fide ({(labels == 'bonafide').sum()})")
    ax.hist(scores[labels == "spoof"], bins=100, density=True, alpha=0.6, label=f"spoof ({(labels == 'spoof').sum()})")  # 개수가 달라서 밀도로
    ax.axvline(threshold, color="black", linestyle="--", label=f"threshold (dev real {THRESHOLD_PERCENTILE}%)")
    ax.set_title(title)
    ax.set_xlabel("score (higher = less real-like)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ===============================
# 6. 실행
# ===============================

if __name__ == "__main__":

    start = time.time()
    os.makedirs(EVAL_DIR, exist_ok=True)
    model, mean, std = load_rdm()
    noises = make_fixed_noises()

    # ----- dev real: 보정과 임계값 (fake는 쓰지 않는다) -----
    dev = load_many(DEV_DATA)  # 학습에 안 쓴 화자들, 원본 그대로
    dev_errors = measure_errors(model, standardize(dev["vectors"], mean, std), noises)  # (dev 수, 3)
    calibration = calibrate(dev_errors)
    dev_scores = file_scores(dev_errors, calibration)
    if LENGTH_CORRECTION:  # dev real로 길이 직선을 맞추고, 점수에서 뺀다. (임계값도 보정한 점수로)
        dev_seconds = np.concatenate([item_seconds(select_bonafide(name)) for name in DEV_DATA])  # load_many와 같은 순서
        calibration["length_fit"] = fit_length(dev_scores, dev_seconds)
        dev_scores = correct_length(dev_scores, dev_seconds, calibration)
        a, b = calibration["length_fit"]
        print(f"길이 보정: 점수 ≈ {a:.3f}·log(초) + {b:.3f}  (1.5초 {a * np.log(1.5) + b:.2f}, 3초 {a * np.log(3) + b:.2f}, 6초 {a * np.log(6) + b:.2f})")
    calibration["threshold"] = float(np.percentile(dev_scores, THRESHOLD_PERCENTILE))  # dev real 전체의 90백분위
    with open(os.path.join(EVAL_DIR, "calibration.json"), "w", encoding="utf-8") as f:
        json.dump(calibration, f, indent=2)
    print(f"dev real 오차 t{SCORE_TIMESTEPS}: 평균 {np.round(calibration['mean'], 4)}, 임계값 {calibration['threshold']:.3f}")
    for source in np.unique(dev["source"]):  # dev 묶음마다 오탐률 (한 출처만 유난히 높으면 그 출처 real을 덜 배운 것)
        part = dev_scores[dev["source"] == source]
        print(f"  {source:18s} {len(part):5d}개 | 점수 중앙값 {np.median(part):6.2f} | 오탐 {np.mean(part > calibration['threshold']) * 100:4.1f}%")

    # ----- eval: 여기서 처음 fake를 본다. 깨끗한 그대로, 방 환경을 입힌 것, ASVspoof 5 -----
    eval_sets = [(EVAL_DATA, "clean"), (EVAL_DATA, "room")] + [(name, "clean") for name in EXTRA_EVAL]  # (데이터, 증강)
    for eval_name, variant in eval_sets:
        data = load_many([eval_name], (variant,))
        scores = file_scores(measure_errors(model, standardize(data["vectors"], mean, std), noises), calibration)
        if LENGTH_CORRECTION:  # 평가 파일도 같은 직선으로 (preprocess와 같은 파일 목록·순서)
            items = select_eval_items() if eval_name == EVAL_DATA else select_extra_eval(eval_name)
            scores = correct_length(scores, item_seconds(items, variant), calibration)
        metrics = compute_metrics(data["label"], data["attack_id"], scores, calibration["threshold"])
        with open(os.path.join(EVAL_DIR, f"metrics_{eval_name}_{variant}.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        save_predictions(data, scores, calibration["threshold"], os.path.join(EVAL_DIR, f"predictions_{eval_name}_{variant}.csv"))
        save_score_hist(scores, data["label"], calibration["threshold"], f"{RUN_NAME}: {eval_name} {variant}",
                        os.path.join(EVAL_DIR, f"score_hist_{eval_name}_{variant}.png"))

        print(f"\n{eval_name} {variant} ({len(scores)}개) | EER {metrics['eer'] * 100:.2f}% | AUROC {metrics['auroc']:.4f} | "
              f"오탐률 {metrics['false_alarm_rate'] * 100:.1f}% | 탐지율 {metrics['detection_rate'] * 100:.1f}%")
        print("  공격별 AUROC: " + " ".join(f"{a}:{m['auroc']:.2f}" for a, m in metrics["per_attack"].items()))  # 예: A08:0.95, omnivoice:0.92
    print(f"\n(test_samples 전까지 {time.time() - start:.0f}초)")

    # ----- test_samples -----
    rows = score_test_samples(model, mean, std, noises, calibration, os.path.join(EVAL_DIR, "test_samples.csv"))
    if rows:  # 시험용 평가셋 (test_samples/<TEST_SET>/가 있을 때만)
        summarize_test_set(rows, calibration["threshold"], os.path.join(EVAL_DIR, f"metrics_{TEST_SET}.json"))
    print(f"\n끝: 전체 {time.time() - start:.0f}초")
