"""조절기 배우기. 실행:  python experiment_learn_control.py

조절기(규칙)의 설정값 다섯 개를 사람이 정하지 않고, 짧은 삶을 여러 번 반복해 스스로 찾게 한다.

  방법: 설정값 후보를 여러 개 뽑아 각각 한 번의 삶을 살게 하고, 점수가 좋았던 후보들 쪽으로
        다음 세대의 후보를 뽑는다. (진화 방식의 탐색. 강화학습의 가장 단순한 형태)
  점수: 최종 오차 + 크기 비용 (낮을수록 좋음).   크기 비용 = 사는 동안의 평균 노드 수 × 0.001
  검증: 찾은 설정을, 탐색 때 한 번도 쓰지 않은 새 낱말 400개로 시험한다.
"""

import json
import math
import os
import random
import statistics
import sys
import time

import torch

from evai.brain import BrainConfig
from evai.life import Life, LifeConfig
from evai.nursery import lexicon, make_topic

sys.stdout.reconfigure(encoding="utf-8")
device = "cuda" if torch.cuda.is_available() else "cpu"

STAGES, STEPS, TEST_JAMO = 10, 200, 2048
NODE_COST = 0.001
GENERATIONS, POPULATION, ELITE = 6, 6, 3

# 찾을 설정값: (이름, 사람이 정했던 값, 최소, 최대, 정수 여부, 처음 탐색 폭)
KNOBS = [("grow_frac", 0.25, 0.02, 3.0, False, 1.0),        # 한 번에 얼마나 자랄지
         ("forget_margin", 0.15, 0.02, 2.0, False, 1.0),    # 얼마나 잊으면 자랄지
         ("cooldown", 40, 5, 400, True, 1.0),               # 자란 뒤 얼마나 기다릴지
         ("cooldown_new", 100, 5, 5000, True, 1.0),         # 새로움으로 다시 자라기까지
         ("protect_k", 20.0, 0.01, 5000, False, 2.0)]       # 보호의 강도


def live(seed, lex, nodes=8, **life_kw):
    """한 번의 삶. 10단계를 순서대로 배우고 결과를 돌려준다."""
    torch.manual_seed(seed)
    cfg = LifeConfig(replay=8, **life_kw)
    life = Life(cfg, BrainConfig(nodes_start=nodes), device, seed)
    chunk = cfg.batch * cfg.window
    tests = [make_topic(lex[s], TEST_JAMO, 5000 + seed * 100 + s) for s in range(STAGES)]
    after, node_steps = [], 0
    for s in range(STAGES):
        stream = make_topic(lex[s], STEPS * chunk + 1, seed * 100 + s)
        for i in range(STEPS):
            life.learn(stream[i * chunk:(i + 1) * chunk + 1])
            node_steps += sum(life.brain.size()["노드"])
        after.append(life.measure(tests[s]))
    end = [life.measure(t) for t in tests]
    err, avg_nodes = statistics.mean(end), node_steps / (STAGES * STEPS)
    return {"error": err, "avg_nodes": avg_nodes, "nodes": sum(life.brain.size()["노드"]),
            "forget": statistics.mean(e - a for e, a in zip(end[:-1], after[:-1])),
            "score": err + NODE_COST * avg_nodes, "grown": len(life.events)}


def to_settings(logs):
    out = {}
    for (name, _, lo, hi, is_int, _), x in zip(KNOBS, logs):
        v = min(hi, max(lo, math.exp(x)))
        out[name] = int(round(v)) if is_int else round(v, 4)
    return out


def main():
    t0 = time.time()
    rng = random.Random(0)
    train_lex = lexicon(STAGES, seed=1234)
    mean = [math.log(k[1]) for k in KNOBS]
    spread = [k[5] for k in KNOBS]
    log = []

    print("세대마다 후보 6개가 각각 한 번의 삶을 산다. 점수는 낮을수록 좋다.\n")
    for g in range(GENERATIONS):
        cands = [list(mean)] + [[rng.gauss(m, s) for m, s in zip(mean, spread)] for _ in range(POPULATION - 1)]
        scored = []
        for c in cands:
            r = live(g, train_lex, grow=True, **to_settings(c))
            scored.append((r["score"], c, r))
        scored.sort(key=lambda t: t[0])
        elite = [c for _, c, _ in scored[:ELITE]]
        mean = [statistics.mean(col) for col in zip(*elite)]
        spread = [max(0.15, 0.5 * s + 0.5 * statistics.stdev(col)) for s, col in zip(spread, zip(*elite))]
        best = scored[0][2]
        log.append({"generation": g + 1, "center_score": scored and next(r["score"] for s, c, r in scored if c is cands[0]),
                    "best_score": scored[0][0], "settings": to_settings(mean)})
        print(f"{g + 1}세대: 중심 후보 {log[-1]['center_score']:.3f} | 가장 좋은 후보 {scored[0][0]:.3f} "
              f"(오차 {best['error']:.2f}, 평균 노드 {best['avg_nodes']:.0f}) | 가장 나쁜 후보 {scored[-1][0]:.3f} "
              f"({time.time() - t0:.0f}초)", flush=True)
        print(f"        다음 중심: {to_settings(mean)}", flush=True)

    learned = to_settings(mean)
    default = {k[0]: k[1] for k in KNOBS}

    # ---- 검증: 탐색 때 쓰지 않은 새 낱말, 새 씨앗 ----
    test_lex = lexicon(STAGES, seed=999)
    plans = [("사람이 정한 설정", dict(grow=True, **default), 8),
             ("스스로 찾은 설정", dict(grow=True, **learned), 8),
             ("고정 128", {}, 128),
             ("고정 512", {}, 512)]
    final = {}
    for name, kw, nodes in plans:
        final[name] = [live(s, test_lex, nodes=nodes, **kw) for s in (10, 11, 12)]
        print(f"검증 끝: {name} ({time.time() - t0:.0f}초)", flush=True)

    print("\n설정값")
    print(f"{'이름':<16}{'사람이 정한 값':>14}{'스스로 찾은 값':>16}")
    for k in KNOBS:
        print(f"{k[0]:<16}{default[k[0]]:>14}{learned[k[0]]:>16}")

    print("\n검증 (새 낱말 400개, 씨앗 3개의 평균 ± 표준편차). 점수 = 오차 + 크기 비용, 낮을수록 좋음")
    print(f"{'방식':<16}{'점수':>12}{'최종 오차':>13}{'잊음':>13}{'평균 노드':>10}{'최종 노드':>10}{'자란 횟수':>9}")
    for name, runs in final.items():
        def ms(key):
            xs = [r[key] for r in runs]
            return statistics.mean(xs), statistics.stdev(xs)
        s, e, f = ms("score"), ms("error"), ms("forget")
        print(f"{name:<16}{s[0]:>8.3f}±{s[1]:<5.3f}{e[0]:>8.2f}±{e[1]:<4.2f}{f[0]:>+8.2f}±{f[1]:<4.2f}"
              f"{ms('avg_nodes')[0]:>9.0f}{ms('nodes')[0]:>10.0f}{ms('grown')[0]:>9.0f}")

    os.makedirs("results", exist_ok=True)
    with open("results/learn_control.json", "w", encoding="utf-8") as f:
        json.dump({"log": log, "learned": learned, "default": default, "final": final}, f, ensure_ascii=False)
    print(f"\n결과 저장: results/learn_control.json  (전체 {time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
