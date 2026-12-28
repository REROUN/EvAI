"""4단계 실험: 자라는 방식 견주기. 실행:  python experiment_stage4.py

어려운 실험(10단계 x 새 낱말 40개)을 그대로 쓰고, 자랄 때 무엇을 붙일지 정하는 방식만 바꾼다.

  고정 N           : 노드 N개로 처음부터 끝까지
  성장 (규칙)       : 규칙이 첫째로 권하는 것을 그대로 붙인다 (요구가 몰린 곳의 노드나 머리)
  성장 (후보 시험)   : 후보 넷(노드, 머리, 다른 종류의 부품 둘)을 복사본에 붙여 잠깐 배워 보고 가장 나은 것을 붙인다
  성장 (시험+정리)   : 위에 더해, 오래 쓰이지 않은 노드를 지운다
"""

import json
import os
import statistics
import sys
import time

import torch

from evai.brain import BrainConfig
from evai.life import Life, LifeConfig
from evai.nursery import lexicon, make_topic

sys.stdout.reconfigure(encoding="utf-8")
device = "cuda" if torch.cuda.is_available() else "cpu"

STAGES, STEPS, SEEDS, TEST_JAMO = 10, 200, [0, 1, 2], 2048
LEX = lexicon(STAGES)

PLANS = [
    ("고정 128", 128, {}),
    ("고정 512", 512, {}),
    ("성장 (규칙)", 8, dict(grow=True)),
    ("성장 (후보 시험)", 8, dict(grow=True, trial=True)),
    ("성장 (시험+정리)", 8, dict(grow=True, trial=True, prune=True, prune_every=20, prune_age=400)),
]


def run(seed, nodes, life_kw):
    torch.manual_seed(seed)
    cfg = LifeConfig(replay=8, **life_kw)
    life = Life(cfg, BrainConfig(nodes_start=nodes), device, seed)
    chunk = cfg.batch * cfg.window
    tests = [make_topic(LEX[s], TEST_JAMO, 5000 + seed * 100 + s) for s in range(STAGES)]
    after, cost_steps, t0 = [], 0, time.time()
    for s in range(STAGES):
        stream = make_topic(LEX[s], STEPS * chunk + 1, seed * 100 + s)
        for i in range(STEPS):
            life.learn(stream[i * chunk:(i + 1) * chunk + 1])
            cost_steps += life.brain.cost()
        after.append(life.measure(tests[s]))
    end = [life.measure(t) for t in tests]
    size = life.brain.size()
    return {"avg": statistics.mean(end),
            "forget": statistics.mean(e - a for e, a in zip(end[:-1], after[:-1])),
            "nodes": size["노드"], "heads": size["머리"], "blocks": size["블록"], "parts": size["부품"],
            "cost": life.brain.cost(), "avg_cost": cost_steps / (STAGES * STEPS),
            "seconds": time.time() - t0, "events": life.events, "trials": life.trials}


def main():
    t0 = time.time()
    results = {}
    for name, nodes, life_kw in PLANS:
        results[name] = [run(s, nodes, life_kw) for s in SEEDS]
        print(f"끝: {name} ({time.time() - t0:.0f}초)", flush=True)

    def m(name, key):
        return statistics.mean(r[key] for r in results[name])

    print("\n10단계를 다 배운 뒤 (오차는 낱자당 비트, 낮을수록 좋음). 씨앗 3개의 평균")
    print(f"{'방식':<18}{'최종 오차':>10}{'잊음':>9}{'최종 가중치':>12}{'평균 가중치':>12}{'걸린 시간':>10}")
    for name, *_ in PLANS:
        sd = statistics.stdev(r["avg"] for r in results[name])
        print(f"{name:<18}{m(name, 'avg'):>8.2f}±{sd:<4.2f}{m(name, 'forget'):>+9.2f}"
              f"{m(name, 'cost'):>13.0f}{m(name, 'avg_cost'):>13.0f}{m(name, 'seconds'):>9.0f}초")

    print("\n끝났을 때의 모양과 자란 내용 (씨앗마다)")
    for name, _, life_kw in PLANS:
        if not life_kw:
            continue
        for seed, r in zip(SEEDS, results[name]):
            did = {}
            for e in r["events"]:
                did[e["what"]] = did.get(e["what"], 0) + 1
            print(f"  {name} 씨앗 {seed}: 블록 {r['blocks']}, 머리 {r['heads']}, 노드 {r['nodes']}, 부품 {r['parts']}"
                  f" | {', '.join(f'{k} {v}번' for k, v in did.items())}")

    os.makedirs("results", exist_ok=True)
    with open("results/stage4.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)
    print(f"\n결과 저장: results/stage4.json  (전체 {time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
