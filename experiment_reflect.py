"""자기 말을 평가해서 배우는지 보는 실험. 실행:  python experiment_reflect.py

가짜 양육자: 아이의 말에 "엄마"가 들어 있으면 "우와 잘했어"라고 하고 좋은 느낌(+1)을 준다.
            "마"만 들어 있어도 "그래 그래"라고 하고 조금 좋은 느낌(+0.3)을 준다. (비슷하게만 해도 반기는 것)
            아니면 아무 말이나 이어 가고 느낌은 0이다.
아이는 "엄마"라고 하면 좋다는 것도, "우와 잘했어"가 칭찬이라는 것도 모르는 채로 시작한다.

  대조군       : 똑같은 말을 듣지만 느낌을 받지 않는다 (지금까지의 방식)
  평가         : 받은 느낌으로 자기 말을 되새긴다
  평가+따라 하기 : 위에 더해, 들은 말을 속으로 따라 한다 (같은 말을 자기가 하는 것처럼 약하게 배운다)

보는 것
  1. "엄마"라고 말하는 비율이 대조군보다 올라가는가
  2. 양육자의 말만 듣고 좋은 느낌을 예측하게 되는가 ("우와 잘했어"가 칭찬임을 스스로 알게 되는가)
  3. 말의 첫머리가 온전한 글자로 시작하는 비율
"""

import json
import os
import random
import statistics
import sys
import tempfile
import time

import torch

from evai.agents import RuleJudge
from evai.mind import Mind
from evai.nursery import make
from evai.senses import ME, USER, from_jamo, to_jamo

sys.stdout.reconfigure(encoding="utf-8")
TARGET, PRAISE, NEAR, NOD = "엄마", "우와 잘했어", "마", "그래 그래"
SEEDS, TURNS, BLOCK, PRENATAL = [0, 1, 2], 400, 100, 200000
PLANS = [("대조군", False, 0.0), ("평가", True, 0.0), ("평가+따라 하기", True, 0.3)]


def score(said):
    return 1.0 if TARGET in said else 0.3 if NEAR in said else 0.0


def run(seed, reflect, echo):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    home = tempfile.mkdtemp(prefix="evai_reflect_")
    lib = os.path.join(home, "library")
    os.makedirs(lib)
    text = "".join(from_jamo(make(stage, 60000, seed * 10 + stage)) for stage in (1, 2, 3))
    with open(os.path.join(lib, "아기말.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    lines = [ln for ln in text.split("\n") if ln.strip() and NEAR not in ln and len(ln) < 20]
    judge = RuleJudge(lambda said, reaction: score(said)) if reflect else None
    mind = Mind(os.path.join(home, "life"), lib, seed=seed, judge=judge, echo=echo)
    done = 0
    while done < PRENATAL:
        done += mind.read()

    hits, whole, rows = [], [], []
    said = None
    for t in range(TURNS):
        got = score(said) if said is not None else 0.0
        mind.hear(PRAISE if got == 1 else NOD if got else rng.choice(lines))   # 앞선 말에 대한 반응이자, 다음 말을 이끄는 말
        said = mind.speak(24)
        hits.append(TARGET in said)
        whole.append(bool(said) and "가" <= said[0] <= "힣")
        mind.read()                                         # 대화 사이에도 계속 읽는다
        if (t + 1) % BLOCK == 0:
            rows.append((statistics.mean(hits[-BLOCK:]), statistics.mean(whole[-BLOCK:])))

    # 양육자의 말만 듣고 예측하는 느낌: 칭찬을 들었을 때와 다른 말을 들었을 때
    def feel(reaction):
        vocab = mind.life.vocab
        return mind._feel_after({"앞": mind._context()[-64:], "말": [vocab.index[ME]],
                                 "반응": vocab.encode([USER] + to_jamo(reaction + "\n"), grow=False)})

    with mind.lock:
        praise = feel(PRAISE)
        other = statistics.mean(feel(rng.choice(lines)) for _ in range(20))
    return {"rows": rows, "praise": praise, "other": other, "trust": mind.trust(), "judged": mind.judged,
            "status": mind.status(), "sample": [mind.speak(24) for _ in range(5)]}


def main():
    t0 = time.time()
    results = {}
    for name, reflect, echo in PLANS:
        results[name] = [run(s, reflect, echo) for s in SEEDS]
        print(f"끝: {name} ({time.time() - t0:.0f}초)", flush=True)
    print(f'"{TARGET}"라고 말한 비율 (대화 {BLOCK}번씩 묶어서, 씨앗 {len(SEEDS)}개의 평균)')
    for name, rs in results.items():
        print(f"  {name:<12}" + "  ".join(f"{statistics.mean(r['rows'][b][0] for r in rs):5.1%}"
                                         for b in range(TURNS // BLOCK))
              + "   씨앗별 마지막: " + ", ".join(f"{r['rows'][-1][0]:.1%}" for r in rs))
    print("\n말이 온전한 글자로 시작한 비율")
    for name, rs in results.items():
        print(f"  {name:<12}" + "  ".join(f"{statistics.mean(r['rows'][b][1] for r in rs):5.1%}"
                                         for b in range(TURNS // BLOCK)))
    print("\n양육자의 말만 듣고 예측한 느낌")
    for name, s, r in [(n, s, r) for n in ("평가", "평가+따라 하기") for s, r in zip(SEEDS, results[n])]:
        trust = "자료 부족" if r["trust"] is None else f"{r['trust']:.2f}"
        print(f'  {name} 씨앗 {s}: "{PRAISE}" 뒤 {r["praise"]:+.2f}, 다른 말 뒤 {r["other"]:+.2f}'
              f" | 받은 점수와 맞는 정도 {trust} | 평가받은 말 {r['judged']}번")
    print("\n마지막에 한 말 (씨앗 0)")
    for name, rs in results.items():
        print(f"  {name}: {rs[0]['sample']}")
    os.makedirs("results", exist_ok=True)
    with open("results/reflect.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)
    print(f"\n결과 저장: results/reflect.json  (전체 {time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
