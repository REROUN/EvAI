"""2단계 어려운 실험. 실행:  python experiment_stage2_hard.py

10단계에 걸쳐 단계마다 새 낱말 40개(모두 400개)를 순서대로 한 번씩만 보여 준다.
노드 8개로는 다 담을 수 없으므로, 크기와 성장 방식에 따라 결과가 갈리는지 본다.
모든 방식이 복습을 쓴다.

  고정 N   : 노드 N개로 처음부터 끝까지
  성장     : 노드 8개에서 시작해 조절기(규칙)가 키움. 규칙의 설정을 바꾼 것들을 함께 비교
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

STAGES = 10
STEPS = 200                 # 단계마다 배우는 횟수
SEEDS = [0, 1, 2]
TEST_JAMO = 2048
LEX = lexicon(STAGES)

PLANS = [
    ("고정 8", dict(nodes=8), {}),
    ("고정 32", dict(nodes=32), {}),
    ("고정 128", dict(nodes=128), {}),
    ("고정 512", dict(nodes=512), {}),
    ("성장 (기본)", dict(nodes=8), dict(grow=True)),
    ("성장 (조금씩)", dict(nodes=8), dict(grow=True, grow_frac=0.1, grow_min=2)),
    ("성장 (많이씩)", dict(nodes=8), dict(grow=True, grow_frac=1.0, grow_min=8)),
    ("성장 (새로움 무시)", dict(nodes=8), dict(grow=True, cooldown_new=10 ** 9)),
]


def run(seed, nodes, life_kw):
    torch.manual_seed(seed)
    cfg = LifeConfig(replay=8, **life_kw)
    life = Life(cfg, BrainConfig(nodes_start=nodes), device, seed)
    chunk = cfg.batch * cfg.window
    tests = [make_topic(LEX[s], TEST_JAMO, 5000 + seed * 100 + s) for s in range(STAGES)]
    after, online, node_steps = [], [], 0
    for s in range(STAGES):
        stream = make_topic(LEX[s], STEPS * chunk + 1, seed * 100 + s)
        for i in range(STEPS):
            online.append(life.learn(stream[i * chunk:(i + 1) * chunk + 1]))
            node_steps += sum(life.brain.size()["노드"])
        after.append(life.measure(tests[s]))
    end = [life.measure(t) for t in tests]
    size = life.brain.size()
    return {"end": end, "after": after,
            "avg": statistics.mean(end),
            "forget": statistics.mean(e - a for e, a in zip(end[:-1], after[:-1])),
            "online": statistics.mean(online),               # 사는 동안 새 글을 얼마나 틀렸는지
            "nodes": sum(size["노드"]), "heads": sum(size["머리"]), "blocks": size["블록"],
            "avg_nodes": node_steps / (STAGES * STEPS),      # 사는 동안의 평균 크기
            "events": life.events}


def main():
    t0 = time.time()
    results = {}
    for name, brain_kw, life_kw in PLANS:
        results[name] = [run(s, brain_kw["nodes"], life_kw) for s in SEEDS]
        print(f"끝: {name} ({time.time() - t0:.0f}초)", flush=True)

    def ms(name, key):
        xs = [r[key] for r in results[name]]
        return statistics.mean(xs), statistics.stdev(xs)

    print("\n10단계를 다 배운 뒤 (오차는 낱자당 비트, 낮을수록 좋음). 씨앗 3개의 평균 ± 표준편차")
    print(f"{'방식':<20}{'최종 오차':>12}{'잊음':>13}{'사는 동안 오차':>14}{'최종 노드':>10}{'평균 노드':>10}{'머리':>6}{'블록':>6}")
    for name, *_ in PLANS:
        a, f, o = ms(name, "avg"), ms(name, "forget"), ms(name, "online")
        print(f"{name:<20}{a[0]:>8.2f}±{a[1]:<4.2f}{f[0]:>+8.2f}±{f[1]:<4.2f}{o[0]:>9.2f}±{o[1]:<4.2f}"
              f"{ms(name, 'nodes')[0]:>9.0f}{ms(name, 'avg_nodes')[0]:>10.0f}"
              f"{ms(name, 'heads')[0]:>7.1f}{ms(name, 'blocks')[0]:>6.1f}")

    print("\n단계별 최종 오차 (씨앗 평균). 왼쪽이 가장 먼저 배운 단계")
    for name, *_ in PLANS:
        per = [statistics.mean(r["end"][s] for r in results[name]) for s in range(STAGES)]
        print(f"  {name:<18}" + " ".join(f"{x:5.2f}" for x in per))

    print("\n성장 기록 (씨앗 0)")
    for name, _, life_kw in PLANS:
        if life_kw.get("grow"):
            ev = results[name][0]["events"]
            why = {}
            for e in ev:
                key = f"{e['why']}→{e['what']}"
                why[key] = why.get(key, 0) + 1
            print(f"  {name}: {len(ev)}번 자람 ({', '.join(f'{k} {v}번' for k, v in why.items())})")

    os.makedirs("results", exist_ok=True)
    with open("results/stage2_hard.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)
    print(f"\n결과 저장: results/stage2_hard.json  (전체 {time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
