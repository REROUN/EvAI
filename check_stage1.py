"""1단계 확인 시험. 실행:  python check_stage1.py

감각(귀 -> 풀이 -> 사전)과 뇌(자랄 수 있는 트랜스포머)가 설계대로 동작하는지 확인한다.
"""

import copy
import math
import sys

import torch

from evai.brain import Brain
from evai.senses import TEXT, Vocab, from_jamo, perceive, show, to_jamo

sys.stdout.reconfigure(encoding="utf-8")
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

SHORT = "안녕하세요. 저는 지금 막 태어났어요."
LONG = (
    "옛날 어느 마을에 작은 아이가 살았어요. 아이는 날마다 숲으로 가서 나무와 새를 보았어요. "
    "어느 날 아이는 숲에서 길을 잃은 강아지를 만났어요. 강아지는 배가 고파서 울고 있었어요. "
    "아이는 가방에서 빵을 꺼내 강아지에게 주었어요. 강아지는 꼬리를 흔들며 빵을 맛있게 먹었어요. "
    "그날부터 아이와 강아지는 둘도 없는 친구가 되었어요. 둘은 함께 숲을 걷고 냇물에서 놀았어요. "
    "밤이 되면 아이는 강아지에게 별 이야기를 들려주었어요. 강아지는 아이 곁에서 조용히 잠이 들었어요."
)


def train(brain, ids, n_known, steps, window=64, batch=16, lr=3e-3):
    """글을 반복해서 보여 주며 배우게 한다. (1단계 시험용. 실시간 학습은 다음 단계)"""
    opt = torch.optim.Adam(brain.parameters(), lr=lr)
    data = torch.tensor(ids, device=device)
    for _ in range(steps):
        if len(ids) <= window + 1:
            x = data[None, :]
        else:
            starts = torch.randint(0, len(ids) - window - 1, (batch,))
            x = torch.stack([data[s:s + window + 1] for s in starts])
        loss = brain.loss_bits(x, n_known)
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def measure(brain, ids, n_known):
    """글 전체에 대한 예측 오차(낱자당 비트)."""
    data = torch.tensor(ids, device=device)
    total, count = 0.0, 0
    for s in range(0, len(ids) - 1, brain.cfg.context):
        x = data[None, s:s + brain.cfg.context + 1]
        total += brain.loss_bits(x, n_known).item() * (x.shape[1] - 1)
        count += x.shape[1] - 1
    return total / count


def say(brain, vocab, length=60):
    """<글> 표시 하나만 주고 모델이 이어서 내놓는 말."""
    return show(brain.speak([vocab.index[TEXT]], len(vocab), length), vocab)


def result(name, ok, detail):
    print(f"[{'통과' if ok else '실패'}] {name}: {detail}")


print(f"장치: {device}\n")

# ---- 0. 감각: 귀 -> 풀이 -> 사전 ----
vocab = Vocab()
print("0. 감각")
print("   글      :", SHORT)
print("   풀이    :", " ".join(to_jamo("안녕하세요")))
ids_short = perceive(TEXT, SHORT, vocab)
print("   번호    :", ids_short[:12], "...")
print(f"   사전    : 출처 표시와 모름 4칸에서 시작해 {len(vocab)}칸으로 늘어남")
samples = [SHORT, LONG, "값이 없다. 닭고기를 삶았다. 많이 앉았다. 갔다 왔다!", "ABC 123, 한글 mix."]
result("풀었다가 다시 조합", all(from_jamo(to_jamo(s)) == s for s in samples), "원래 글과 같음")
ids_long = perceive(TEXT, LONG, vocab)
n = len(vocab)
print(f"   긴 글   : 글자 {len(LONG)}개 -> 낱자 {len(ids_long) - 1}개, 사전 {n}칸\n")

# ---- 1. 모양 ----
brain = Brain().to(device)
print("크기:", brain.size())
x = torch.tensor([ids_long[:256]], device=device)
out = brain(x, n)
result("1. 모양", out.shape == (1, 256, n), f"낱자 256개 입력 -> 출력 {tuple(out.shape)}")

# ---- 2. 미래 차단 ----
x2 = x.clone()
x2[0, -1] = (x2[0, -1] + 1) % n                      # 마지막 낱자만 바꿈
diff = (brain(x2, n)[0, :-1] - out[0, :-1]).abs().max().item()
result("2. 미래 차단", diff == 0, f"마지막 낱자를 바꿨을 때 앞쪽 예측의 변화 = {diff}")

# ---- 3. 백지 ----
blank = measure(brain, ids_long, n)
guess = math.log2(n)
result("3. 백지", abs(blank - guess) < 0.3, f"오차 {blank:.2f}비트 (완전한 찍기 = {guess:.2f}비트)")

# ---- 4. 성장 무변화 ----
before = brain(x, n)
brain.grow_nodes(block=0, n=5)
d_node = (brain(x, n) - before).abs().max().item()
brain.grow_head(block=0)
d_head = (brain(x, n) - before).abs().max().item()
brain.grow_block()
d_block = (brain(x, n) - before).abs().max().item()
result("4. 성장 무변화", max(d_node, d_head, d_block) < 1e-5,
       f"출력 변화: 노드 5개 {d_node:.1e}, 머리 1개 {d_head:.1e}, 블록 1개 {d_block:.1e}")
print("   자란 뒤 크기:", brain.size(), "\n")

# ---- 5. 암기 ----
torch.manual_seed(0)
brain = Brain().to(device)
b0 = measure(brain, ids_short, n)
print("5. 암기 (짧은 문장을 300번 보여 줌)")
print("   배우기 전 말:", repr(say(brain, vocab, 40)))
train(brain, ids_short, n, steps=300)
b1 = measure(brain, ids_short, n)
print("   배운 뒤 말  :", repr(say(brain, vocab, 40)))
result("5. 암기", b1 < 0.5, f"오차 {b0:.2f} -> {b1:.2f}비트\n")

# ---- 6. 성장 효과 ----
print("6. 성장 효과 (긴 글, 노드 8개로 시작)")
torch.manual_seed(0)
small = Brain().to(device)
train(small, ids_long, n, steps=2000)
e_small = measure(small, ids_long, n)
print(f"   노드 8개로 2000번 학습      : 오차 {e_small:.2f}비트")
print("     말:", repr(say(small, vocab)))

same = copy.deepcopy(small)                          # 비교군: 자라지 않고 같은 만큼 더 학습
train(same, ids_long, n, steps=2000)
e_same = measure(same, ids_long, n)
print(f"   그대로 2000번 더            : 오차 {e_same:.2f}비트")
print("     말:", repr(say(same, vocab)))

grown = copy.deepcopy(small)                         # 실험군: 노드 56개를 켜고 같은 만큼 더 학습
grown.grow_nodes(block=0, n=56, step=2000)
e_at_birth = measure(grown, ids_long, n)
train(grown, ids_long, n, steps=2000)
e_grown = measure(grown, ids_long, n)
print(f"   노드 64개로 키운 직후        : 오차 {e_at_birth:.2f}비트 (키우기 전과 같아야 함)")
print(f"   노드 64개로 2000번 더       : 오차 {e_grown:.2f}비트")
print("     말:", repr(say(grown, vocab)))
result("6. 성장 효과", e_grown < e_same - 0.05,
       f"자라지 않음 {e_same:.2f} vs 자람 {e_grown:.2f}비트")
