# ===============================
# split_studio.py
# AIHub 자유대화(일반남여) Validation을 화자 단위로 나눈다. 데이터 두 가지:
#
# studio (녹음실, 화자 21명) — 2026-12-01 사용자 결정, SEED 42로 무작위
#   학습 real   : 여 2 + 남 9 = 11명, 화자당 100문장
#   dev real    : 여 1 + 남 2 =  3명, 화자당 100문장 (조기 종료·임계값)
#   평가 real   : 여 1 + 남 2 =  3명, 화자당 200문장 (EER의 진짜 쪽)
#   fake 재료   : 여 1 + 남 3 =  4명, 화자당 150문장 (보코더·TTS의 원본·목소리 참고. 이 사람들의 real은 학습·평가에 안 쓴다)
#
# tool (음성수집도구, 실내 안드로이드, 화자 237명) — 2026-12-01, 화자 수를 늘리는 쪽으로
#   문장이 40개 미만인 화자(81명)는 평가에 쓰기엔 적어서 전부 학습으로 (문장 전부)
#   나머지 156명(여 63, 남 93) 중에서
#   평가 real   : 여 12 + 남 18 = 30명, 화자당 20문장 = 600
#   fake 재료   : 여 12 + 남 18 = 30명, 화자당 20문장 = 600
#   dev real    : 여  6 + 남 10 = 16명, 화자당 20문장 = 320
#   학습 real   : 남은 80명, 화자당 40문장 (+ 위의 81명 문장 전부)
#
# tool_test (음성수집도구 **Training**, 시험용 평가셋 — 2026-12-01 계획)
#   지금까지 쓴 모든 데이터(녹음실·음성수집도구 Validation, 원천데이터)의 화자 ID와 겹치는 사람은 뺀다. 문장이 15개 미만인 화자도 뺀다.
#   받은 묶음(Training 5번)에서 쓸 수 있는 새 화자는 48명(여 20, 남 28)뿐이라 아래처럼 나눈다 (2026-12-01 사용자 결정, 부족하면 묶음을 더 받는다)
#   시험 real : 여  8 + 남 12 = 20명, 화자당 10문장 = 200
#   fake 재료 : 여  6 + 남  9 = 15명, 화자당 10문장 = 150 (참고 음성은 이 목록 밖 녹음에서 따로 고른다)
#   dev 추가  : 여  6 + 남  7 = 13명, 화자당 20문장 = 260 (판정선만 다시 정함. 모델은 다시 학습하지 않는다)
#
# → 한 사람은 한 용도에만 들어간다. (같은 화자가 학습과 평가에 섞이면 "외운 목소리"로 점수가 꼬인다)
#
# 만드는 파일: <데이터 폴더>\split_seed42.json  {용도: {화자 폴더: [wav 파일 이름, ...]}} + 용도마다 경로 목록 txt
# 실행: python fakegen/split_studio.py studio | tool | tool_test
# ===============================

import json  # 결과 저장
import os  # 경로
import random  # 무작위로 고르기
import sys  # 명령줄 인자 (어느 데이터인지)

# ===============================
# 1. 설정
# ===============================

SEED = 42  # 프로젝트 공통 난수 시작값
USED_LABEL_DIRS = [  # 이미 학습·dev·개발용 평가에 쓴 화자들 (tool_test에서 뺀다)
    r"H:\Workspace\Dataset\aihub_free_talk\라벨",
    r"H:\Workspace\Dataset\aihub_free_talk_tool\라벨",
    r"H:\Workspace\Dataset\원천데이터",
]
PRESETS = {  # 데이터 이름: (폴더, 이 수보다 문장이 적은 화자는 (학습으로 | 빼기), {용도: (여자 수, 남자 수, 화자당 문장 수)})
    "studio": (r"H:\Workspace\Dataset\aihub_free_talk", 0, {
        "train": (2, 9, 100),
        "dev": (1, 2, 100),
        "eval_real": (1, 2, 200),
        "fake_source": (1, 3, 150),
    }),
    "tool": (r"H:\Workspace\Dataset\aihub_free_talk_tool", 40, {
        "eval_real": (12, 18, 20),
        "fake_source": (12, 18, 20),
        "dev": (6, 10, 20),
        "train": (None, None, 40),  # None = 남은 사람 모두
    }),
    "tool_test": (r"H:\Workspace\Dataset\aihub_free_talk_tool_train", 15, {  # 폴더는 Training을 풀 곳
        "eval_real": (8, 12, 10),
        "fake_source": (6, 9, 10),
        "dev": (6, 7, 20),
    }),
}

# ===============================
# 2. 나누기
# ===============================

def gender_of(folder):  # 폴더 이름 "일반남여_일반통합01_F_KKJ00_47_수도권_녹음실"에서 성별(F/M)을 꺼낸다.

    return folder.split("_")[2]


def speaker_id(folder):  # 폴더 이름의 화자 ID 부분 (예: "...통합05_F_04lymin_18_수도권_실내" → "04lymin")

    parts = folder.split("_")
    return parts[3] if len(parts) > 3 else folder


def used_speaker_ids():  # 이미 쓴 데이터의 화자 ID 모음 (폴더 이름에서. 원천데이터는 하위 폴더까지)

    ids = set()
    for root in USED_LABEL_DIRS:
        for folder, sub_folders, files in os.walk(root):
            ids.add(speaker_id(os.path.basename(folder)))
            ids.update(sub_folders)  # 원천데이터는 폴더 이름이 화자 ID 자체인 경우도 있다 (예: KYG가 붙은 폴더)
    return ids


def wavs_of(label_dir, spk):  # 그 화자의 wav 파일 이름 목록 (라벨 json과 wav가 둘 다 있는 것만, 이름순)

    if not os.path.isdir(os.path.join(label_dir, spk)):
        return []
    wav_dir = os.path.join(os.path.dirname(label_dir), "원천", spk)  # Training은 원천을 일부만 받아서 wav가 없는 화자도 있다.
    have = set(os.listdir(wav_dir)) if os.path.isdir(wav_dir) else set()
    return sorted(w for w in (os.path.splitext(f)[0] + ".wav" for f in os.listdir(os.path.join(label_dir, spk)) if f.endswith(".json")) if w in have)


if __name__ == "__main__":

    NAME = sys.argv[1]
    ROOT, MIN_FILES, SPLITS = PRESETS[NAME]
    TEST = NAME == "tool_test"  # 시험용: 이미 쓴 화자·문장 적은 화자는 빼고, 남는 사람은 쓰지 않는다.
    LABEL_DIR = os.path.join(ROOT, "라벨")  # 화자 폴더마다 json (문장·성별·나이)
    rng = random.Random(SEED)
    speakers = sorted(os.listdir(LABEL_DIR))  # 이름순 (언제 실행해도 같은 결과가 나오도록 정렬한 뒤 섞는다)
    if TEST:
        used = used_speaker_ids()
        overlap = [s for s in speakers if speaker_id(s) in used]
        speakers = [s for s in speakers if speaker_id(s) not in used]
        print(f"이미 쓴 화자와 겹쳐서 뺌: {len(overlap)}명")
    small = [s for s in speakers if len(wavs_of(LABEL_DIR, s)) < MIN_FILES]  # 문장이 적은 화자 → 학습으로만 (시험용은 빼기)
    pool = {g: [s for s in speakers if gender_of(s) == g and s not in small] for g in ("F", "M")}
    for g in pool:
        rng.shuffle(pool[g])  # 성별마다 화자 순서를 섞는다.
    print(f"화자 {len(speakers)}명: 문장 {MIN_FILES}개 미만 {len(small)}명, 나머지 여 {len(pool['F'])}, 남 {len(pool['M'])}")

    split = {}
    for name, (n_f, n_m, n_files) in SPLITS.items():
        if n_f is None:  # 남은 사람 모두
            chosen = pool["F"] + pool["M"]
            pool = {"F": [], "M": []}
        else:
            chosen = [pool["F"].pop() for _ in range(n_f)] + [pool["M"].pop() for _ in range(n_m)]  # 앞 용도에서 뽑힌 사람은 다시 안 뽑힌다.
        split[name] = {}
        for spk in sorted(chosen):
            wavs = wavs_of(LABEL_DIR, spk)
            split[name][spk] = sorted(rng.sample(wavs, min(n_files, len(wavs))))  # 화자마다 n_files개를 무작위로
        print(f"{name:12s} {len(chosen)}명, {sum(len(v) for v in split[name].values())}문장")

    for spk in ([] if TEST else small):  # 문장이 적은 화자는 문장 전부를 학습에 더한다. (시험용은 쓰지 않음)
        split["train"][spk] = wavs_of(LABEL_DIR, spk)
    if small and not TEST:  # 시험용은 문장 적은 화자를 학습에 더하지 않으므로 출력도 없음
        print(f"학습에 더함: {len(small)}명, {sum(len(split['train'][s]) for s in small)}문장 → 학습 {len(split['train'])}명, {sum(len(v) for v in split['train'].values())}문장")

    left = pool["F"] + pool["M"]
    assert TEST or not left, f"배정되지 않은 화자: {left}"  # 모든 화자가 한 용도씩 받았는지 확인 (시험용은 남아도 됨)
    if TEST:
        print(f"쓰지 않고 남긴 화자: {len(left)}명")
    with open(os.path.join(ROOT, f"split_seed{SEED}.json"), "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=1)
    print("저장:", os.path.join(ROOT, f"split_seed{SEED}.json"))

    # 용도마다 wav 전체 경로 목록 txt도 만든다. (vocoder_resynth.py --list 등에 그대로 넣으려고)
    for name, spk_files in split.items():
        with open(os.path.join(ROOT, f"split_seed{SEED}_{name}.txt"), "w", encoding="utf-8") as f:
            for spk, wavs in spk_files.items():
                f.writelines(os.path.join(ROOT, "원천", spk, w) + "\n" for w in wavs)
