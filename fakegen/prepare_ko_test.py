# ===============================
# prepare_ko_test.py
# 시험용 평가셋(test_samples/ko_test) 준비 — 2026-12-01
#
# 하는 일:
#   ① 시험 real 200개(split_seed42_eval_real.txt)를 test_samples/ko_test/real로 복사한다.
#   ② fake 재료 화자(15명)마다 TTS에 줄 재료를 만든다: 참고 음성 1개 + 그 대본, 합성할 문장 10개(txt)
#      참고 음성 = 그 화자의 녹음 중 fake 재료 목록에 없는 4~8초짜리, 이름순 첫 번째 (tts_omnivoice.py와 같은 규칙)
#   → H:\Workspace\Dataset\aihub_free_talk_tool_train\tts_jobs\ 에 화자마다 <화자>.txt, 전체 목록 jobs.json
#
# 실행: python fakegen/prepare_ko_test.py   (프로젝트 .venv)
# ===============================

import json  # 라벨 읽기, 작업 목록 저장
import os  # 경로
import re  # 라벨의 잡음 표시 지우기
import shutil  # 파일 복사

# ===============================
# 1. 설정
# ===============================

ROOT = r"H:\Workspace\Dataset\aihub_free_talk_tool_train"  # 음성수집도구 Training (시험용)
TEST_DIR = r"H:\Workspace\PBL2_prototype\test_samples\ko_test"  # 시험용 평가셋 폴더
JOB_DIR = os.path.join(ROOT, "tts_jobs")  # TTS 재료를 둘 곳 (데이터 폴더 안, Git 밖)
REF_SEC = (4.0, 8.0)  # 참고 음성 길이 범위

# ===============================
# 2. 함수
# ===============================

def label_of(wav_path):  # 원본 wav 경로 → (문장, 녹음 길이 초). 잡음 표시 "(NO:)", "(SN:말)", 알아듣기 어려운 곳 *를 지운다.

    speaker = os.path.basename(os.path.dirname(wav_path))
    name = os.path.splitext(os.path.basename(wav_path))[0] + ".json"
    with open(os.path.join(ROOT, "라벨", speaker, name), encoding="utf-8") as f:
        info = json.load(f)["발화정보"]
    text = re.sub(r"\([A-Z]+:", "", info["stt"]).replace(")", "")  # "(NO:", "(SN:", "(FP:" 같은 표시를 모두 지운다. (Training 라벨에는 군말 표시 FP도 있다)
    text = " ".join(text.replace("*", "").split())
    return text, float(info["recrdTime"])


def pick_reference(speaker, used):  # 그 화자 녹음 중 fake 재료 목록에 없는 4~8초짜리, 이름순 첫 번째

    folder = os.path.join(ROOT, "원천", speaker)
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if name in used or not name.endswith(".wav") or not os.path.exists(os.path.join(ROOT, "라벨", speaker, name[:-4] + ".json")):
            continue
        text, sec = label_of(path)
        if REF_SEC[0] <= sec <= REF_SEC[1]:
            return path, text
    raise ValueError(f"{speaker}: 참고 음성으로 쓸 4~8초 녹음이 없다")


def read_list(name):  # split 목록 txt → 경로 목록

    with open(os.path.join(ROOT, f"split_seed42_{name}.txt"), encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

# ===============================
# 3. 실행
# ===============================

if __name__ == "__main__":

    # ① 시험 real 복사 (파일 이름 그대로, 한 폴더에)
    real_dir = os.path.join(TEST_DIR, "real")
    os.makedirs(real_dir, exist_ok=True)
    reals = read_list("eval_real")
    for path in reals:
        shutil.copy2(path, real_dir)
    print(f"시험 real {len(reals)}개 → {real_dir}")

    # ② fake 재료 화자별 TTS 재료
    os.makedirs(JOB_DIR, exist_ok=True)
    by_speaker = {}  # 화자 폴더: [원본 경로, ...]
    for path in read_list("fake_source"):
        by_speaker.setdefault(os.path.basename(os.path.dirname(path)), []).append(path)

    jobs = []
    for speaker, paths in sorted(by_speaker.items()):
        short = speaker.split("_")[3]  # 화자 ID (파일 이름 앞부분으로)
        ref_path, ref_text = pick_reference(speaker, {os.path.basename(p) for p in paths})
        texts = [label_of(p)[0] for p in paths]
        text_file = os.path.join(JOB_DIR, f"{short}.txt")
        with open(text_file, "w", encoding="utf-8") as f:
            f.write("\n".join(texts) + "\n")
        jobs.append({"speaker": speaker, "prefix": f"gsv_{short}", "ref": ref_path, "ref_text": ref_text,
                     "texts": text_file, "sources": [os.path.basename(p) for p in paths]})  # sources[i] = 합성 i+1번 문장의 원본
        print(f"  {short}: 참고 {os.path.basename(ref_path)} \"{ref_text}\", 문장 {len(texts)}개")

    with open(os.path.join(JOB_DIR, "jobs.json"), "w", encoding="utf-8") as f:
        json.dump(jobs, f, ensure_ascii=False, indent=1)
    print(f"화자 {len(jobs)}명 → {os.path.join(JOB_DIR, 'jobs.json')}")
