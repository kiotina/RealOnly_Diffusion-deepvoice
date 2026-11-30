# ===============================
# train.py  (phonetic 브랜치. 기준: docs/phonetic_criteria.md)
# 학습 real 창 벡터(음성학 특징)만으로 작은 MLP 디퓨전(DDPM)을 학습한다.
# MLP는 "노이즈가 섞인 x_t", "단계 t", "조건 c"를 보고 "x에 섞인 노이즈 ε"를 맞히도록 배운다.
#   x = 어긋남을 찾을 곳 (config X_FEATURES: 스펙트로그램 요약, 성도 단면적, 포먼트, ...). 노이즈를 섞는 대상
#   c = 비교 기준 (config C_FEATURES: F0, 유성음 비율). 노이즈 없이 힌트로만 준다. [] = 조건 없음
#   입력이 그림(2D)이 아니라 숫자가 한 줄로 놓인 벡터라서 "주변 칸"을 보는 Conv가 필요 없다. Linear로 충분하다.
#
# 읽는 파일: FEATURE_DIR 의 TRAIN_DATA·DEV_DATA 창 벡터 (preprocess.py가 만든 것)
# 만드는 파일 (outputs/<RUN_NAME>/checkpoints 폴더)
#   best.pt         : dev real 손실이 가장 낮았던 모델 + 표준화 통계(train real 평균·표준편차, x와 c 각각) + 쓴 특징 목록
#   history.csv     : VAL_EVERY step마다 train/dev 손실
#   loss_curve.png  : 손실 곡선
#
# 이 파일의 forward_diffusion, pick_inputs, standardize, RDM은 evaluate.py에서도 그대로 쓴다.
# ===============================

import csv  # history.csv를 쓴다.
import math  # timestep embedding에서 log를 계산한다.
import os  # 파일 경로를 다룬다.
import time  # 걸린 시간을 잰다.

import matplotlib  # 그림을 저장한다.
matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장한다.
import matplotlib.pyplot as plt  # 손실 곡선을 그린다.
import numpy as np  # 빈 값(nan) 창을 골라낸다.
import torch  # 텐서 계산과 학습
import torch.nn as nn  # 신경망 층(Linear, LayerNorm 등)

from config import *  # config.py의 모든 설정값을 가져온다.
from preprocess import load_many, stack_features  # 저장한 창 벡터를 불러오고, 켠 특징만 이어 붙인다.


# ===============================
# 1. 노이즈 스케줄 (미리 한 번만 계산해 둔다)
# ===============================

betas = torch.linspace(BETA_START, BETA_END, TIMESTEPS, device=DEVICE)  # 단계마다 추가할 노이즈 크기 β_t (선형으로 증가)
alphas = 1.0 - betas  # α_t = 1 − β_t : 단계마다 원본이 남는 비율
alpha_bars = torch.cumprod(alphas, dim=0)  # ᾱ_t = α_1 × α_2 × … × α_t : t단계까지 원본이 남는 비율
sqrt_alpha_bars = torch.sqrt(alpha_bars)  # √ᾱ_t : x_t에서 원본 x₀에 곱하는 값
sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - alpha_bars)  # √(1−ᾱ_t) : x_t에서 노이즈 ε에 곱하는 값


# ===============================
# 2. Forward diffusion (원본에 노이즈 섞기. x에만 섞고 c에는 섞지 않는다)
# ===============================

def select_random_timesteps(batch_size, generator=None):  # 벡터마다 t를 0 ~ TIMESTEPS-1 중 하나씩 무작위로 뽑는다.

    t = torch.randint(0, TIMESTEPS, (batch_size,), generator=generator)  # generator를 주면 그 난수로 뽑는다. (검증용)

    return t.to(DEVICE)  # (B,) 정수


def forward_diffusion(x0, t, noise=None):  # x_t = √ᾱ_t · x₀ + √(1−ᾱ_t) · ε     x0: (B, x 차원), t: (B,)

    if noise is None:  # 노이즈를 밖에서 주지 않았으면 (학습할 때)
        noise = torch.randn_like(x0)  # 표준정규분포 노이즈를 새로 만든다.
    # 검증·평가 때는 고정 노이즈를 밖에서 넣어 매번 같은 문제를 풀게 한다.

    sqrt_ab = sqrt_alpha_bars[t][:, None]  # (B,) → (B, 1): 벡터마다 다른 t의 값을 모든 칸에 곱하도록
    sqrt_1m_ab = sqrt_one_minus_alpha_bars[t][:, None]  # (B, 1)

    x_t = sqrt_ab * x0 + sqrt_1m_ab * noise  # 노이즈가 섞인 벡터

    return x_t, noise  # MLP 입력과 정답 노이즈


# ===============================
# 3. Timestep embedding (숫자 t → 벡터)
# ===============================

def get_timestep_embedding(t, dim):  # t를 sin·cos 값 dim개로 바꾼다. (Transformer의 위치 인코딩과 같은 방식)

    half = dim // 2  # 절반은 sin, 절반은 cos
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)  # 빠른 진동부터 느린 진동까지 half개의 주파수
    args = t.float()[:, None] * freqs[None, :]  # (B, half): t마다 주파수를 곱한다.
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)  # (B, dim)

    return emb  # 가까운 t는 비슷한 벡터, 먼 t는 다른 벡터가 된다.


# ===============================
# 4. 입력 고르기와 표준화 (train real 통계)
# ===============================

def pick_inputs(data, tag):  # 창 묶음 → x, c (config에서 켠 특징만), 빈 값이 없는 창 표시. tag: 출력에 붙일 이름

    x = stack_features(data, X_FEATURES)  # (창 수, x 차원)
    c = stack_features(data, C_FEATURES)  # (창 수, c 차원). 조건이 없으면 (창 수, 0)
    keep = ~np.isnan(x).any(axis=1) & ~np.isnan(c).any(axis=1)  # 켠 특징에 빈 값(nan)이 하나라도 있는 창은 버린다. (1차 기본값)

    # 확인용 출력: 어느 특징 때문에 창이 버려지는지, 창이 모두 버려져 통째로 빠진 파일이 몇 개인지
    print(f"[{tag}] 창 {len(keep)}개 중 빈 값 없는 창 {keep.sum()}개 ({keep.mean() * 100:.1f}%)")
    for name in X_FEATURES + C_FEATURES:
        print(f"  {name:20s} 빈 값 창 {np.isnan(data[name]).any(axis=1).mean() * 100:5.1f}%")
    files_all, files_kept = set(data["file_id"]), set(data["file_id"][keep])
    print(f"  파일 {len(files_all)}개 중 창이 모두 버려진 파일 {len(files_all - files_kept)}개")

    return x[keep], c[keep], keep  # keep: evaluate.py에서 창 정보(file_id, label 등)를 같이 고를 때 쓴다.


def compute_stats(vectors):  # 차원마다 평균·표준편차 (train real만으로)

    mean = vectors.mean(axis=0)  # (차원,)
    std = vectors.std(axis=0) + 1e-6  # (차원,): 0으로 나누지 않도록 아주 작은 값을 더한다.

    return mean, std


def standardize(vectors, mean, std):  # 차원마다 평균 0, 표준편차 1 근처로 맞춘다. (Hz, dB, cm처럼 단위가 다른 특징을 디퓨전 노이즈 ε(표준편차 1)와 같은 크기로)

    return (vectors - mean) / std


# ===============================
# 5. MLP (노이즈를 맞히는 선수)
# ===============================

class MLPBlock(nn.Module):  # LayerNorm → Linear → (t 더함) → SiLU → Dropout → Linear, 그리고 입력을 더하는 skip

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(HIDDEN)  # 값의 크기를 일정하게 맞춰 학습을 안정시킨다.
        self.fc1 = nn.Linear(HIDDEN, HIDDEN)  # HIDDEN → HIDDEN
        self.time_proj = nn.Linear(TIME_EMBEDDING_DIM, HIDDEN)  # t 벡터(128)를 이 블록의 크기에 맞게 바꾼다.
        self.act = nn.SiLU()  # 활성화 함수
        self.drop = nn.Dropout(DROPOUT)  # 학습 때만 일부 값을 무작위로 0으로 만든다. (외우지 않도록)
        self.fc2 = nn.Linear(HIDDEN, HIDDEN)  # 한 번 더 Linear

    def forward(self, h, t_emb):  # h: (B, HIDDEN), t_emb: (B, TIME_EMBEDDING_DIM)

        z = self.fc1(self.norm(h))  # 정규화 → Linear
        z = self.act(z + self.time_proj(t_emb))  # t 정보를 더하고 활성화 (지금 노이즈가 얼마나 섞였는지 알려 준다)
        z = self.fc2(self.drop(z))  # Dropout → Linear

        return h + z  # skip: 입력을 더해 정보가 잘 흐르게 한다.


class RDM(nn.Module):  # 노이즈 섞인 x_t (B, x 차원), t (B,), 조건 c (B, c 차원) → 예측 노이즈 (B, x 차원)

    def __init__(self, x_dim, c_dim):  # 차원은 켠 특징에 따라 바뀌므로 config 상수 대신 데이터에서 받는다.
        super().__init__()
        self.time_mlp = nn.Sequential(  # sin·cos 벡터를 학습 가능한 층에 한 번 통과시킨다.
            nn.Linear(TIME_EMBEDDING_DIM, TIME_EMBEDDING_DIM),
            nn.SiLU(),
            nn.Linear(TIME_EMBEDDING_DIM, TIME_EMBEDDING_DIM),
        )
        self.inp = nn.Linear(x_dim + c_dim, HIDDEN)  # x_t와 c를 이어 붙여 안쪽 공간으로. (c 없으면 c_dim = 0)
        self.blocks = nn.ModuleList([MLPBlock() for _ in range(BLOCKS)])  # 블록 3개
        self.out = nn.Sequential(  # 안쪽 공간 → 노이즈 예측. x에 섞은 노이즈만 맞히므로 x 차원만큼
            nn.LayerNorm(HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, x_dim),
        )

    def forward(self, x, t, c):

        t_emb = self.time_mlp(get_timestep_embedding(t, TIME_EMBEDDING_DIM))  # (B,) → (B, 128)
        h = self.inp(torch.cat([x, c], dim=1))  # (B, x 차원 + c 차원) → (B, HIDDEN)
        for block in self.blocks:
            h = block(h, t_emb)  # 블록마다 t 정보를 다시 넣는다.

        return self.out(h)  # (B, x 차원): 예측한 ε


# ===============================
# 6. 검증 (dev real, 고정 t·노이즈)
# ===============================

def make_val_problem(num, x_dim):  # dev real 창마다 t 하나와 노이즈 하나를 고정한다. (매번 같은 문제를 풀게 해서 손실을 비교할 수 있게)

    generator = torch.Generator().manual_seed(VAL_SEED)  # 학습 난수와 섞지 않는 전용 난수
    t = select_random_timesteps(num, generator=generator)  # (dev 창 수,)
    noise = torch.randn((num, x_dim), generator=generator).to(DEVICE)  # (dev 창 수, x 차원)

    return t, noise


def validate(model, x_dev, c_dev, val_t, val_noise):  # dev real 평균 MSE

    model.eval()  # Dropout을 끈다.
    with torch.no_grad():
        x_t, _ = forward_diffusion(x_dev, val_t, val_noise)  # 고정 노이즈를 섞는다.
        loss = ((model(x_t, val_t, c_dev) - val_noise) ** 2).mean()  # (예측 − 정답)²의 평균
    model.train()  # 다시 학습 모드로

    return loss.item()


# ===============================
# 7. 저장
# ===============================

def save_loss_curve(history, out_path):  # train/dev 손실 곡선

    steps = [row["step"] for row in history]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, [row["train_loss"] for row in history], label="train")
    ax.plot(steps, [row["val_loss"] for row in history], label="val (dev real)")
    ax.set_xlabel("step")
    ax.set_ylabel("MSE")
    window = "whole file" if WINDOW_SEC is None else f"{WINDOW_SEC:g}s windows"  # 창 없음이면 파일 전체
    ax.set_title(f"{RUN_NAME}: phonetic {window}, c = {C_FEATURES or 'none'}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ===============================
# 8. 실행
# ===============================

if __name__ == "__main__":

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    print(f"x = {X_FEATURES}")
    print(f"c = {C_FEATURES or '없음'}")

    # ----- 데이터: 켠 특징만 고르고 빈 값 창을 버린 뒤, train real로 표준화 통계를 정해 train·dev에 똑같이 적용 -----
    variants = ("clean", "aug") if AUGMENT else ("clean",)  # 증강을 쓰면 원본과 증강본을 함께
    train_x, train_c, _ = pick_inputs(load_many(TRAIN_DATA, variants), "train real")
    dev_x, dev_c, _ = pick_inputs(load_many(DEV_DATA), "dev real")  # 원본 그대로
    x_mean, x_std = compute_stats(train_x)
    c_mean, c_std = compute_stats(train_c)  # c가 없으면 길이 0인 배열 (아무 일도 하지 않는다)
    x_train = torch.tensor(standardize(train_x, x_mean, x_std), device=DEVICE)  # 벡터가 작아서 전부 GPU에 올려 둔다.
    c_train = torch.tensor(standardize(train_c, c_mean, c_std), device=DEVICE)
    x_dev = torch.tensor(standardize(dev_x, x_mean, x_std), device=DEVICE)
    c_dev = torch.tensor(standardize(dev_c, c_mean, c_std), device=DEVICE)
    x_dim, c_dim = x_train.shape[1], c_train.shape[1]
    print(f"학습 {TRAIN_DATA} × {variants}: x {tuple(x_train.shape)}, c {tuple(c_train.shape)} / dev {DEV_DATA}: x {tuple(x_dev.shape)}")
    print(f"표준화 뒤 train x 값 범위 {x_train.min():.1f} ~ {x_train.max():.1f}")  # 아주 큰 값이 있으면 특징 계산이 튄 창이 있다는 뜻

    # ----- 모델 -----
    model = RDM(x_dim, c_dim).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    print(f"RDM 가중치 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    val_t, val_noise = make_val_problem(len(x_dev), x_dim)

    # ----- 학습: STEPS step. 학습 창을 섞어서 앞에서부터 256개씩, 다 쓰면 다시 섞는다 -----
    history, best_loss, start = [], float("inf"), time.time()
    order, pos = torch.randperm(len(x_train), device=DEVICE), 0  # 순서와 지금 위치
    for step in range(1, STEPS + 1):
        if pos + BATCH_SIZE > len(x_train):  # 한 바퀴(epoch)를 다 돌면 순서를 다시 섞는다.
            order, pos = torch.randperm(len(x_train), device=DEVICE), 0
        idx = order[pos:pos + BATCH_SIZE]  # 이번 묶음 256개
        pos += BATCH_SIZE

        x0, c = x_train[idx], c_train[idx]  # (B, x 차원), (B, c 차원)
        t = select_random_timesteps(len(idx))  # 창마다 무작위 t
        x_t, noise = forward_diffusion(x0, t)  # x에만 노이즈를 섞는다.
        loss = ((model(x_t, t, c) - noise) ** 2).mean()  # 섞인 노이즈를 얼마나 맞혔나 (MSE)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)  # gradient가 갑자기 커지는 것을 막는다.
        optimizer.step()

        if step % VAL_EVERY == 0:  # 500 step마다 dev real 손실
            val_loss = validate(model, x_dev, c_dev, val_t, val_noise)
            history.append({"step": step, "train_loss": loss.item(), "val_loss": val_loss})
            if val_loss < best_loss:  # 가장 좋았던 모델만 남긴다. (조기 종료와 같은 효과)
                best_loss = val_loss
                torch.save({"step": step, "val_loss": val_loss,
                            "x_features": X_FEATURES, "c_features": C_FEATURES,  # 무엇을 x·c로 썼는지 (평가 때 config와 맞는지 확인)
                            "window_sec": WINDOW_SEC, "hop_ratio": WINDOW_HOP_RATIO,
                            "train_data": TRAIN_DATA, "augment": AUGMENT,  # 무엇으로 학습했는지
                            "x_mean": x_mean, "x_std": x_std, "c_mean": c_mean, "c_std": c_std,  # 평가에서 똑같이 표준화하려고 함께 저장한다.
                            "x_dim": x_dim, "c_dim": c_dim,  # 평가에서 같은 크기의 RDM을 만들려고
                            "model": model.state_dict()}, os.path.join(CHECKPOINT_DIR, "best.pt"))
            if step % (VAL_EVERY * 10) == 0:  # 5,000 step마다 출력
                print(f"step {step:5d} | train {loss.item():.4f} | dev real {val_loss:.4f} | best {best_loss:.4f} | {time.time() - start:.0f}초")

    # ----- 기록 -----
    with open(os.path.join(CHECKPOINT_DIR, "history.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(history)
    save_loss_curve(history, os.path.join(CHECKPOINT_DIR, "loss_curve.png"))
    print(f"끝: best dev real 손실 {best_loss:.4f}, 저장 {CHECKPOINT_DIR}")
