# ===============================
# split_studio.py
# AIHub 자유대화(일반남여) 스튜디오 Validation(화자 21명)을 화자 단위로 나눈다.
#
# 나누는 법 (2026-12-01 사용자 결정, SEED 42로 무작위)
#   학습 real   : 여 2 + 남 9 = 11명, 화자당 100문장
#   dev real    : 여 1 + 남 2 =  3명, 화자당 100문장 (조기 종료·임계값)
#   평가 real   : 여 1 + 남 2 =  3명, 화자당 200문장 (EER의 진짜 쪽)
#   fake 재료   : 여 1 + 남 3 =  4명, 화자당 150문장 (보코더·TTS의 원본·목소리 참고. 이 사람들의 real은 학습·평가에 안 쓴다)
#   → 한 사람은 한 용도에만 들어간다. (같은 화자가 학습과 평가에 섞이면 "외운 목소리"로 점수가 꼬인다)
#
# 만드는 파일: H:\Workspace\Dataset\aihub_free_talk\split_seed42.json  {용도: {화자 폴더: [wav 파일 이름, ...]}}
# 실행: python fakegen/split_studio.py
# ===============================

import json  # 결과 저장
import os  # 경로
import random  # 무작위로 고르기

# ===============================
# 1. 설정
# ===============================

ROOT = r"H:\Workspace\Dataset\aihub_free_talk"  # 풀어 둔 폴더 (원천 = wav, 라벨 = json)
LABEL_DIR = os.path.join(ROOT, "라벨")  # 화자 폴더마다 json (문장·성별·나이)
SEED = 42  # 프로젝트 공통 난수 시작값
SPLITS = {  # 용도: (여자 수, 남자 수, 화자당 문장 수)
    "train": (2, 9, 100),
    "dev": (1, 2, 100),
    "eval_real": (1, 2, 200),
    "fake_source": (1, 3, 150),
}

# ===============================
# 2. 나누기
# ===============================

def gender_of(folder):  # 폴더 이름 "일반남여_일반통합01_F_KKJ00_47_수도권_녹음실"에서 성별(F/M)을 꺼낸다.

    return folder.split("_")[2]


if __name__ == "__main__":

    rng = random.Random(SEED)
    speakers = sorted(os.listdir(LABEL_DIR))  # 이름순 (언제 실행해도 같은 결과가 나오도록 정렬한 뒤 섞는다)
    pool = {g: [s for s in speakers if gender_of(s) == g] for g in ("F", "M")}
    for g in pool:
        rng.shuffle(pool[g])  # 성별마다 화자 순서를 섞는다.
    print(f"화자 {len(speakers)}명: 여 {len(pool['F'])}, 남 {len(pool['M'])}")

    split = {}
    for name, (n_f, n_m, n_files) in SPLITS.items():
        chosen = [pool["F"].pop() for _ in range(n_f)] + [pool["M"].pop() for _ in range(n_m)]  # 앞 용도에서 뽑힌 사람은 다시 안 뽑힌다.
        split[name] = {}
        for spk in sorted(chosen):
            wavs = sorted(os.path.splitext(f)[0] + ".wav" for f in os.listdir(os.path.join(LABEL_DIR, spk)) if f.endswith(".json"))
            split[name][spk] = sorted(rng.sample(wavs, min(n_files, len(wavs))))  # 화자마다 n_files개를 무작위로
        print(f"{name:12s} {len(chosen)}명, {sum(len(v) for v in split[name].values())}문장: " + ", ".join(s.split("_")[3] + s.split("_")[2] for s in sorted(chosen)))

    left = pool["F"] + pool["M"]
    assert not left, f"배정되지 않은 화자: {left}"  # 21명이 모두 한 용도씩 받았는지 확인
    with open(os.path.join(ROOT, f"split_seed{SEED}.json"), "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=1)
    print("저장:", os.path.join(ROOT, f"split_seed{SEED}.json"))

    # 용도마다 wav 전체 경로 목록 txt도 만든다. (vocoder_resynth.py --list 등에 그대로 넣으려고)
    for name, spk_files in split.items():
        with open(os.path.join(ROOT, f"split_seed{SEED}_{name}.txt"), "w", encoding="utf-8") as f:
            for spk, wavs in spk_files.items():
                f.writelines(os.path.join(ROOT, "원천", spk, w) + "\n" for w in wavs)
