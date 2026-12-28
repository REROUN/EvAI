"""2단계 실험. 실행:  python experiment_stage2.py

아기 말 세 단계(낱말 -> 두 낱말 -> 짧은 문장)를 순서대로 한 번씩만 보여 주면서,
앞 단계를 얼마나 잊는지와 뒤 단계를 얼마나 배우는지를 방식별로 비교한다.

  고정            : 크기 고정, 복습 없음
  복습            : 크기 고정, 옛 경험을 섞어 배움
  성장+보호       : 조절기가 신호를 보고 자라고 보호함, 복습 없음
  복습+성장+보호  : 둘 다
  처음부터 큼+복습: 자란 모델의 최종 크기로 처음부터 시작 (비교용)
"""

import json
import os
import statistics
import sys
import time

import torch

from evai.brain import BrainConfig
from evai.life import Life, LifeConfig
from evai.nursery import STAGE_NAMES, make
from evai.senses import TEXT, show

sys.stdout.reconfigure(encoding="utf-8")
device = "cuda" if torch.cuda.is_available() else "cpu"

STEPS = 400                 # 단계마다 배우는 횟수
SEEDS = [0, 1, 2]
EVAL_EVERY = 20
TEST_JAMO = 2048            # 단계마다 시험 글의 낱자 수


def run(name, seed, replay, grow, nodes=8, heads=1, blocks=1, talk=False):
    torch.manual_seed(seed)
    cfg = LifeConfig(replay=replay, grow=grow)
    life = Life(cfg, BrainConfig(nodes_start=nodes, heads_start=heads, blocks_start=blocks), device, seed)
    chunk = cfg.batch * cfg.window
    tests = {s: make(s, TEST_JAMO, seed + 1000) for s in (1, 2, 3)}     # 학습에 쓰지 않는 시험 글
    curve = {"step": [], "nodes": [], 1: [], 2: [], 3: []}
    after = {}                                                         # 각 단계를 막 끝냈을 때의 오차

    def record():
        curve["step"].append(life.step)
        curve["nodes"].append(sum(life.brain.size()["노드"]))
        for s in (1, 2, 3):
            curve[s].append(life.measure(tests[s]))

    record()
    for stage in (1, 2, 3):
        stream = make(stage, STEPS * chunk + 1, seed)
        for i in range(STEPS):
            life.learn(stream[i * chunk:(i + 1) * chunk + 1])
            if life.step % EVAL_EVERY == 0:
                record()
        after[stage] = life.measure(tests[stage])
    end = {s: life.measure(tests[s]) for s in (1, 2, 3)}
    size = life.brain.size()
    out = {"curve": curve, "after": after, "end": end, "events": life.events,
           "nodes": sum(size["노드"]), "heads": sum(size["머리"]), "blocks": size["블록"]}
    if talk:
        ids = [life.vocab.index[TEXT]]
        out["says"] = [show(life.brain.speak(ids, len(life.vocab), 50), life.vocab) for _ in range(3)]
    return out, life


def mean_sd(xs):
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def main():
    t0 = time.time()
    plans = [("고정", dict(replay=0, grow=False)),
             ("복습", dict(replay=8, grow=False)),
             ("성장+보호", dict(replay=0, grow=True)),
             ("복습+성장+보호", dict(replay=8, grow=True))]
    results = {}
    for name, kw in plans:
        results[name] = [run(name, s, talk=True, **kw)[0] for s in SEEDS]
        print(f"끝: {name} ({time.time() - t0:.0f}초)")

    # 비교용: 자란 모델의 최종 크기로 처음부터 시작
    grown = results["복습+성장+보호"]
    big_blocks = round(statistics.mean(r["blocks"] for r in grown))
    big_nodes = round(statistics.mean(r["nodes"] for r in grown) / big_blocks)
    big_heads = round(statistics.mean(r["heads"] for r in grown) / big_blocks)
    name = "처음부터 큼+복습"
    results[name] = [run(name, s, replay=8, grow=False, nodes=big_nodes, heads=big_heads,
                         blocks=big_blocks, talk=True)[0] for s in SEEDS]
    print(f"끝: {name} (블록 {big_blocks}, 블록당 노드 {big_nodes}, 머리 {big_heads}) ({time.time() - t0:.0f}초)\n")

    # ---- 저장했다가 이어 하기 확인 ----
    _, life = run("저장 시험", 0, replay=8, grow=True)
    os.makedirs("results", exist_ok=True)
    life.save("results/checkpoint_test.pt")
    again = Life.load("results/checkpoint_test.pt", device)
    probe = make(3, TEST_JAMO, 999)
    a, b = life.measure(probe), again.measure(probe)
    print(f"[{'통과' if abs(a - b) < 1e-5 else '실패'}] 저장 후 다시 불러오기: 오차 {a:.4f} -> {b:.4f}, "
          f"사전 {len(life.vocab)} -> {len(again.vocab)}칸, 크기 {again.brain.size()}\n")
    os.remove("results/checkpoint_test.pt")

    # ---- 표 ----
    print("끝까지 배운 뒤의 오차 (낱자당 비트, 낮을수록 좋음). 씨앗 3개의 평균 ± 표준편차")
    print(f"{'방식':<16}{'낱말':>12}{'두 낱말':>12}{'짧은 문장':>12}{'평균':>8}{'낱말 잊음':>12}{'두낱말 잊음':>12}{'노드':>7}{'머리':>5}")
    summary = {}
    for name, runs in results.items():
        e = {s: mean_sd([r["end"][s] for r in runs]) for s in (1, 2, 3)}
        f1 = mean_sd([r["end"][1] - r["after"][1] for r in runs])
        f2 = mean_sd([r["end"][2] - r["after"][2] for r in runs])
        avg = statistics.mean(e[s][0] for s in (1, 2, 3))
        nodes = statistics.mean(r["nodes"] for r in runs)
        heads = statistics.mean(r["heads"] for r in runs)
        summary[name] = {"end": {STAGE_NAMES[s]: e[s] for s in e}, "avg": avg,
                         "forget1": f1, "forget2": f2, "nodes": nodes, "heads": heads}
        print(f"{name:<16}" + "".join(f"{m:>7.2f}±{sd:<4.2f}" for m, sd in e.values())
              + f"{avg:>8.2f}{f1[0]:>+8.2f}±{f1[1]:<4.2f}{f2[0]:>+8.2f}±{f2[1]:<4.2f}{nodes:>6.0f}{heads:>5.1f}")

    print("\n성장 기록 (씨앗 0)")
    for name in ("성장+보호", "복습+성장+보호"):
        ev = results[name][0]["events"]
        print(f"  {name}: " + ", ".join(f"{e['step']}번째 {e['why']}→{e['what']}" for e in ev))
        print(f"     최종: {ev[-1]['블록']}블록, 머리 {ev[-1]['머리']}, 노드 {ev[-1]['노드']}" if ev else "     성장 없음")

    print("\n끝난 뒤 내놓는 말 (씨앗 0)")
    for name, runs in results.items():
        print(f"  {name}:")
        for s in runs[0]["says"]:
            print("     " + repr(s))

    with open("results/stage2_v2.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary,
                   "runs": {n: [{k: v for k, v in r.items()} for r in rs] for n, rs in results.items()}},
                  f, ensure_ascii=False)
    print(f"\n결과 저장: results/stage2_v2.json  (전체 {time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
