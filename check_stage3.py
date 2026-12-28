"""3단계 시험: 자리 늘리기, 그리고 켜 두고 키우는 부분. 실행:  python check_stage3.py

임시 폴더에서 시험하므로 실제 life 폴더와 library 폴더는 건드리지 않는다.
"""

import json
import os
import sys
import tempfile

import torch

from evai.brain import Brain, BrainConfig
from evai.life import Life, LifeConfig
from evai.mind import Mind, living_config
from evai.nursery import lexicon, make, make_topic
from evai.senses import from_jamo

sys.stdout.reconfigure(encoding="utf-8")
device = "cuda" if torch.cuda.is_available() else "cpu"


def check(name, ok, detail=""):
    print(f"[{'통과' if ok else '실패'}] {name} {detail}")
    if not ok:
        sys.exit(1)


# ================= 자리 늘리기 =================
print("== 자리 늘리기 ==")
torch.manual_seed(0)
small = BrainConfig(vocab_max=16, heads_max=2, nodes_max=16, blocks_max=1)      # 일부러 자리를 아주 작게
life = Life(LifeConfig(replay=4), small, device)
chunk = life.cfg.batch * life.cfg.window
text = make(3, 40 * chunk + 1, 0)
for i in range(20):
    life.learn(text[i * chunk:(i + 1) * chunk + 1])
check("사전이 자리보다 커지면 낱자의 자리가 늘어남", life.brain.cfg.vocab_max >= len(life.vocab) > 16,
      f"(사전 {len(life.vocab)}칸, 자리 {life.brain.cfg.vocab_max})")

x = torch.tensor([life.vocab.encode(text[:65], grow=False)], device=device)
n = len(life.vocab)
before = life.brain(x, n)
life.brain.expand_nodes()
life.brain.expand_heads()
life.brain.expand_blocks()
life.brain.expand_vocab(life.brain.cfg.vocab_max + 1)
c = life.brain.cfg
check("자리를 늘려도 답이 바뀌지 않음", (life.brain(x, n) - before).abs().max().item() == 0,
      f"(노드 {c.nodes_max}, 머리 {c.heads_max}, 블록 {c.blocks_max}, 낱자 {c.vocab_max})")

life.brain.grow_nodes(0, 100, life.step)        # 자리(32)보다 많이 켜기 -> 자리가 스스로 늘어남
for _ in range(5):
    life.brain.grow_head(0, life.step)
life.brain.grow_block(life.step)
life.brain.grow_block(life.step)
life.brain.grow_block(life.step)
size = life.brain.size()
check("자리가 모자라면 스스로 늘리며 자람", size["노드"][0] == 108 and size["머리"][0] == 6 and size["블록"] == 4,
      f"({size})")
check("자란 직후에도 답이 바뀌지 않음", (life.brain(x, n) - before).abs().max().item() < 1e-5)

err0 = life.measure(text[-2049:])
for i in range(20, 39):
    life.learn(text[i * chunk:(i + 1) * chunk + 1])
err1 = life.measure(text[-2049:])
check("자리를 늘린 뒤에도 계속 배움", err1 < err0, f"(오차 {err0:.2f} -> {err1:.2f})")
used = [float(b.mlp.w_out[b.mlp.alive].abs().sum()) for b in life.brain.blocks if b.alive]
check("새로 켠 블록과 노드도 배움에 쓰임", all(u > 0 for u in used))

with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "s.pt")
    life.save(path)
    again = Life.load(path, device)
    a, b = life.measure(text[-2049:]), again.measure(text[-2049:])
    check("늘어난 자리 그대로 저장하고 불러옴", abs(a - b) < 1e-5 and again.brain.size() == life.brain.size(),
          f"(오차 {a:.4f} -> {b:.4f})")
    torch.manual_seed(1); life.rng.seed(1); r1 = life.learn(text[39 * chunk:40 * chunk + 1])
    torch.manual_seed(1); again.rng.seed(1); r2 = again.learn(text[39 * chunk:40 * chunk + 1])
    a, b = life.measure(text[-2049:]), again.measure(text[-2049:])
    check("불러온 뒤 한 번 더 배운 결과도 같음", abs(r1 - r2) < 1e-4 and abs(a - b) < 1e-3, f"({a:.4f} / {b:.4f})")

# ================= 기억의 상한 =================
print("== 기억 ==")
life = Life(LifeConfig(replay=4, memory_max=100), BrainConfig(), device)
for i in range(40):
    life.learn(text[i * chunk:(i + 1) * chunk + 1], talk=(i == 3))
check("기억이 상한을 넘지 않음", life.mem_n == 100 and life.mem_seen == 320, f"({life.mem_n}묶음 / 겪은 것 {life.mem_seen})")
check("대화 묶음은 솎아 내지 않음", int(life.mem_talk[:life.mem_n].sum()) == 8)

# ================= 제동 =================
print("== 성장의 제동 ==")
LEX = lexicon(4)


def grown(brake):
    torch.manual_seed(0)
    lf = Life(LifeConfig(replay=8, grow=True, brake=brake), BrainConfig(), device)
    for s in range(4):
        stream = make_topic(LEX[s], 150 * chunk + 1, s)
        for i in range(150):
            lf.learn(stream[i * chunk:(i + 1) * chunk + 1])
    tests = [make_topic(LEX[s], 2048, 900 + s) for s in range(4)]
    return len(lf.events), sum(lf.brain.size()["노드"]), sum(lf.measure(t) for t in tests) / 4


free, held = grown(False), grown(True)
print(f"   제동 없음: {free[0]}번 자람, 노드 {free[1]}개, 오차 {free[2]:.2f}")
print(f"   제동 있음: {held[0]}번 자람, 노드 {held[1]}개, 오차 {held[2]:.2f}")
check("제동을 켜면 덜 자주 자람", held[0] <= free[0])

# ================= 켜 두고 키우기 =================
print("== 켜 두고 키우기 ==")
with tempfile.TemporaryDirectory() as tmp:
    home, lib = os.path.join(tmp, "life"), os.path.join(tmp, "library")
    os.makedirs(lib)
    for stage in (1, 2, 3):
        with open(os.path.join(lib, f"{stage}.txt"), "w", encoding="utf-8") as f:
            f.write(from_jamo(make(stage, 20000, stage)))
    with open(os.path.join(lib, "bom.txt"), "w", encoding="utf-8-sig") as f:
        f.write("엄마 좋아\n")
    test = make(3, 2048, 99)

    torch.manual_seed(0)
    mind = Mind(home, lib)
    check("새로 태어남", mind.born and mind.life.step == 0 and mind.life.cfg == living_config())
    print("   읽기 전 혼잣말:", repr(mind.mumble(40)))

    read = 0
    while read < 120000:
        read += mind.read()
    err = mind.life.measure(test)
    check("읽으면 오차가 내려감", err < 2.0, f"(처음 보는 글의 오차 {err:.2f}비트, 배운 횟수 {mind.life.step})")
    check("파일 머리의 표시(BOM)는 낱자로 들어가지 않음", "\ufeff" not in mind.life.vocab.index)
    print("   읽은 뒤 혼잣말:", repr(mind.mumble(60)))
    print("   상태:", mind.status())

    step, mem = mind.life.step, mind.life.mem_n
    mind.hear("엄마 좋아")
    check("들으면 기다리지 않고 바로 배움", mind.life.step == step + 1 and len(mind.buf) == 1)
    check("대화는 따로 표시되어 기억됨", int(mind.life.mem_talk.sum()) >= 1 and mind.life.mem_n <= mem + 8)

    said = mind.speak()
    print("   한 말:", repr(said))
    i = mind.buf.index(mind.life.vocab.index["<나>"])
    check("자기 말은 맞히도록 배우지 않음", mind.buf_w[i] == 1.0 and all(w == 0 for w in mind.buf_w[i + 1:]))

    ema, events = mind.life.ema, len(mind.life.events)
    for line in ["아빠 어디", "맘마 줘", "멍멍 가", "엄마 안아", "물 줘", "Hello 123 漢字 ㅋㅋㅋ!?"]:
        mind.hear(line)
        print(f"   {line!r} -> {mind.speak()!r}")
    check("짧은 대화가 '평소 오차'를 흔들지 않고, 성장을 일으키지 않음",
          mind.life.ema == ema and len(mind.life.events) == events)
    check("처음 보는 글자도 사전에 들어감", all(ch in mind.life.vocab.index for ch in "H漢ㅋ?"))

    mind.save()
    a = mind.life.measure(test)
    again = Mind(home, lib)
    b = again.life.measure(test)
    check("다시 켜면 이어서 자람", not again.born and abs(a - b) < 1e-4 and again.life.step == mind.life.step
          and again.places == mind.places and again._context() == mind._context()
          and again.life.mem_n == mind.life.mem_n and len(again.life.probe) == len(mind.life.probe),
          f"(오차 {a:.4f} -> {b:.4f}, 배운 횟수 {again.life.step})")
    again.hear("엄마")
    check("다시 켠 뒤에도 배움", again.life.step == mind.life.step + 1)
    check("임시 파일이 남지 않음", sorted(os.listdir(home)) == ["diary.jsonl", "experience.jsonl", "mind.json", "state.pt"])

    lines = [json.loads(x) for x in open(os.path.join(home, "experience.jsonl"), encoding="utf-8")]
    check("겪은 일이 기록됨", {x["종류"] for x in lines} == {"들음", "말함", "읽음"}, f"({len(lines)}줄)")
    diary = [json.loads(x) for x in open(os.path.join(home, "diary.jsonl"), encoding="utf-8")]
    check("성장 일지가 기록됨", len(diary) >= 1, f"({len(diary)}줄)")
    print("   일지:", diary[-1])

print("\n모두 통과")
