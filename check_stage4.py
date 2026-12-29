"""4단계 시험: 새 부품, 후보 시험, 노드 정리, 자기 말 평가. 실행:  python check_stage4.py"""

import os
import sys
import tempfile

import torch

from evai.agents import RuleJudge, RuleTutor, _clean_lesson, _clean_pick, _clean_plan, _clean_score
from evai.brain import Brain, BrainConfig
from evai.life import Life, LifeConfig
from evai.mind import Mind
from evai.nursery import make
from evai.senses import ME, from_jamo, to_jamo

sys.stdout.reconfigure(encoding="utf-8")
device = "cuda" if torch.cuda.is_available() else "cpu"
failed = []


def check(name, ok, detail=""):
    print(f"[{'통과' if ok else '실패'}] {name} {detail}")
    if not ok:
        failed.append(name)


print("== 새 부품 ==")
torch.manual_seed(0)
brain, n = Brain(BrainConfig()).to(device), 40
x = torch.randint(0, n, (2, 64), device=device)
before = brain(x, n)
did = [brain.apply(a, 1) for a in (
    {"what": "이웃", "where": "앞", "kernel": 3}, {"what": "범위", "where": "뒤"}, {"what": "블록", "where": "앞"},
    {"what": "머리", "block": 0, "far": True}, {"what": "노드", "block": 1, "n": 20},
    {"what": "묶음", "steps": [{"what": "이웃", "kernel": 5, "hidden": 16}, {"what": "노드", "block": 0, "n": 4}]})]
check("부품 여섯 가지를 붙임", all(did), f"\n   " + "\n   ".join(did))
check("붙이는 순간 답이 바뀌지 않음", (brain(x, n) - before).abs().max().item() < 1e-5)
check("모르는 동작과 지나친 값은 걸러짐", brain.apply({"what": "삭제"}) is None
      and "9개씩" in brain.apply({"what": "이웃", "kernel": 999, "hidden": 99999}))
opt = torch.optim.Adam(brain.parameters(), 1e-2)
for _ in range(30):
    opt.zero_grad()
    brain.loss_rows(x, n).mean().backward()
    opt.step()
x2 = x.clone()
x2[:, -1] = (x2[:, -1] + 1) % n
check("새 부품도 뒤의 낱자를 미리 보지 않음", (brain(x2, n)[:, :-1] - brain(x, n)[:, :-1]).abs().max().item() < 1e-5)
check("새 부품이 배움에 쓰임", all(float(p.out.abs().sum()) > 0 for p in brain.extras))

print("== 삶: 후보 시험, 정리, 저장 ==")
torch.manual_seed(0)
text = [t for stage in (1, 2, 3) for t in make(stage, 40000, stage)]
cfg = LifeConfig(replay=8, grow=True, trial=True, prune=True, prune_every=5, prune_age=100)
life = Life(cfg, BrainConfig(), device)
chunk = cfg.batch * cfg.window
for i in range(0, len(text) - chunk - 1, chunk):
    life.learn(text[i:i + chunk + 1])
size = life.brain.size()
check("후보 시험을 거쳐 자람", len(life.trials) > 0,
      f"(시험 {len(life.trials)}번, 지금 {size})")
tr = life.trials[-1]["후보"]
check("시험 기록에 후보마다 이득과 비용이 남음", all({"후보", "이득", "늘어난 가중치", "점수", "뽑힘"} <= set(c) for c in tr),
      "\n   " + "\n   ".join(str(c) for c in tr))
check("뽑힌 후보는 많아야 하나이고 점수가 기준을 넘음",
      sum(c["뽑힘"] for c in tr) <= 1 and all(c["점수"] > cfg.trial_margin for c in tr if c["뽑힘"]))
life.suggested = [{"what": "범위", "where": "앞", "hidden": 8, "까닭": "시험"}]
life._grow([{"what": "노드", "block": 0}], "시험")
check("바깥에서 넣어 준 후보가 시험에 들어가고, 한 번 쓰면 비워짐",
      any("범위" in c["후보"] and "8개" in c["후보"] for c in life.trials[-1]["후보"]) and not life.suggested)

m = life.brain.blocks[0].mlp
life.brain.grow_nodes(0, 30, life.step - 1000)              # 쓰이지 않는 노드 30개를 일부러 만든다 (출력 가중치 0)
nodes = int(m.alive.sum())
test = text[:2049]
err = life.measure(test)
life._prune()
check("쓰이지 않는 노드를 지움", int(m.alive.sum()) <= nodes - 30, f"({nodes} -> {int(m.alive.sum())}개)")
check("지운 뒤에도 오차가 같음", abs(life.measure(test) - err) < 0.01, f"({err:.3f} -> {life.measure(test):.3f})")

path = os.path.join(tempfile.mkdtemp(), "state.pt")
life.save(path)
again = Life.load(path, device)
check("다른 종류의 부품이 있어도 저장하고 불러오면 같음",
      abs(again.measure(test) - life.measure(test)) < 1e-4 and again.brain.order == life.brain.order
      and again.brain.size() == life.brain.size(), f"(흐름 {again.brain.order})")
again.learn(text[:chunk + 1])
check("불러온 뒤에도 배움", again.step == life.step + 1)

print("== 자기 말을 평가해서 배우기 ==")
home = tempfile.mkdtemp()
lib = os.path.join(home, "library")
os.makedirs(lib)
with open(os.path.join(lib, "a.txt"), "w", encoding="utf-8") as f:
    f.write(from_jamo(text))
scores = iter([1.0] * 500)
mind = Mind(os.path.join(home, "life"), lib, judge=RuleJudge(lambda said, reaction: next(scores)))
while mind.count["읽음"] < 60000:
    mind.read()


def chance(mind, ahead, said):
    """ahead 뒤에 said를 말할 확률의 로그 (낱자마다 더한 값)."""
    ids = torch.tensor([ahead + said], device=mind.device)
    logp = mind.life.brain(ids, len(mind.life.vocab))[0].log_softmax(-1)
    return sum(logp[len(ahead) + i - 1, t].item() for i, t in enumerate(said) if i > 0)


mind.hear("엄마 어디")
said = mind.speak(12)
item = dict(mind.last)
p0 = chance(mind, item["앞"], item["말"])
mind.hear("우와 잘했어")
p1 = chance(mind, item["앞"], item["말"])
check("좋은 반응을 받은 말은 다시 할 확률이 오름", p1 > p0, f"('{said}': {p0:.2f} -> {p1:.2f})")
check("겪은 대화로 남음 (들은 말, 내 대답, 그때의 느낌)",
      mind.episodes[-1]["물음"] == "엄마 어디" and mind.episodes[-1]["대답"] == said and mind.episodes[-1]["느낌"] > 0,
      f"({mind.episodes[-1]})")
check("평가가 기록되고 기억에 남음", mind.judged == 1 and bool((mind.life.mem_w[:mind.life.mem_n] > 0).any())
      and bool((~torch.isnan(mind.life.mem_v[:mind.life.mem_n])).any()))

mind.judge = RuleJudge(lambda said, reaction: -1.0)
said = mind.speak(12)
item = dict(mind.last)
p0 = chance(mind, item["앞"], item["말"])
for _ in range(3):                                          # 같은 말에 나쁜 반응이 세 번
    mind._reflect({**item, "반응": mind.life.vocab.encode(["<사용자>", "ㅇ", "ㅏ", "\n"]), "반응 글": "아"},
                  {"score": -1.0})
p1 = chance(mind, item["앞"], item["말"])
check("나쁜 반응을 받은 말은 다시 할 확률이 내림", p1 < p0, f"('{said}': {p0:.2f} -> {p1:.2f})")

judged = mind.judged
mind._reflect({**item, "반응": mind.life.vocab.encode(["<사용자>", "ㅇ", "ㅏ", "\n"]), "반응 글": "아"},
              {"score": 0.0, "about_child": False, "reason": "딴 얘기"})
check("내 말과 상관없는 반응은 평가하지 않음", mind.judged == judged)

import json
react = {**item, "반응": mind.life.vocab.encode(["<사용자>", "ㅇ", "ㅏ", "\n"]), "반응 글": "아"}


def last_feeling():
    with open(os.path.join(home, "life", "experience.jsonl"), encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if '"평가"' in ln][-1]


mind.agree = []
mind._reflect(react, {"score": 1.0})
first = last_feeling()
check("스스로의 느낌을 아직 못 믿을 때는 에이전트가 읽어 준 대로 느낌", first["스스로의 몫"] == 0 and first["느낌"] == 1.0,
      f"(스스로 느낀 것 {first['스스로 느낀 것']:+.2f}, 쓴 느낌 {first['느낌']:+.2f})")
mind.agree = [(i / 40, i / 40) for i in range(40)]          # 스스로의 느낌이 늘 맞아 온 것처럼 꾸민다
mind._reflect(react, {"score": 1.0})
later = last_feeling()
check("스스로의 느낌이 맞아 올수록 그것이 보상이 됨",
      later["스스로의 몫"] > 0.9 and abs(later["느낌"] - later["스스로 느낀 것"]) < 0.1,
      f"(스스로의 몫 {later['스스로의 몫']}, 에이전트 +1.00, 스스로 느낀 것 {later['스스로 느낀 것']:+.2f}, 쓴 느낌 {later['느낌']:+.2f})")
mind.agree = []

mind.judge = None
judged = mind.judged
mind.hear("물 줘")
mind.speak(12)
mind.hear("그래")
check("판단해 줄 이가 없고 스스로의 예측도 아직 못 믿으면 평가하지 않음", mind.judged == judged)

mind.save()
back = Mind(os.path.join(home, "life"), lib)
check("평가 기록이 저장됨", back.judged == mind.judged and len(back.agree) == len(mind.agree))
ahead = back._context() + [back.life.vocab.index[ME]]
check("느낌 예측이 숫자로 나옴", -5 < back.life.brain.feeling(ahead) < 5, f"({back.life.brain.feeling(ahead):+.3f})")

print("== 에이전트의 답 다듬기 ==")
check("점수는 -1~1로 맞추고, 아이의 말에 대한 반응이 아니면 0",
      _clean_score({"score": 7, "about_child": True})["score"] == 1.0
      and _clean_score({"score": 0.8, "about_child": False})["score"] == 0.0 and _clean_score({"score": "좋음"}) is None)
plan = _clean_plan({"reading": "r", "candidates": [
    {"steps": [{"what": "이웃", "block": 0, "where": "앞", "n": 0, "kernel": 4, "hidden": 8, "far": False}], "why": "a"},
    {"steps": [{"what": "노드", "block": 1, "where": "", "n": 16, "kernel": 0, "hidden": 0, "far": False},
               {"what": "머리", "block": 1, "where": "", "n": 0, "kernel": 0, "hidden": 0, "far": True}], "why": "b"}]})
check("설계 에이전트의 답이 뇌가 받는 동작으로 바뀜",
      plan["candidates"][0] == {"what": "이웃", "kernel": 4, "hidden": 8, "where": "앞", "까닭": "a"}
      and plan["candidates"][1]["what"] == "묶음" and plan["candidates"][1]["steps"][1] == {"what": "머리", "block": 1, "far": True},
      f"\n   {plan['candidates']}")

print("== 찾아 배우기 ==")
seeker = Mind(os.path.join(home, "life"), lib, study=6, echo=0.3, library_study=True)
got = seeker.lookup("엄마 해봐", 6)
check("들은 말과 낱말이 겹치는 짧은 문장을 찾음", len(got) == 6 and sum("엄마" in g for g in got) >= 4, f"({got})")
check("겹치는 낱말이 없으면 아무것도 찾지 않음", seeker.lookup("크흐흫", 6) == [])
steps = seeker.life.step
seeker.hear("엄마 해봐")
logged = [json.loads(ln) for ln in open(os.path.join(home, "life", "experience.jsonl"), encoding="utf-8") if '"찾아 배움"' in ln]
check("말을 들으면 찾은 문장을 배우고 기록에 남김", bool(logged) and logged[-1]["들은 말"] == "엄마 해봐"
      and seeker.recent[-1]["횟수"] == seeker.study_rounds)
done = sum(seeker.ponder() for _ in range(40))
check("한가할 때 곱씹되, 정한 횟수까지만", done == seeker.ponder_max - seeker.study_rounds and not seeker.ponder(), f"({done}번 더 곱씹음)")
said = [seeker.speak(30) for _ in range(10)]
check("곱씹은 뒤에는 들은 낱말이 든 짧은 말을 함", sum("엄마" in s for s in said) >= 5 and max(map(len, said)) <= 30, f"({said[:5]})")

print("== 떠올리기 ==")
rec = Mind(os.path.join(home, "life"), lib, study=6, echo=0.3)
rec.episodes = [{"물음": "아빠 해봐", "대답": "아빠", "느낌": 0.9}, {"물음": "아빠 해봐", "대답": "멍멍", "느낌": -0.6},
                {"물음": "밥 먹자", "대답": "응", "느낌": 0.8}]
got = rec.recall("아빠 해봐라")
check("비슷한 말을 들었던 때의 대답과 느낌을 떠올림: 칭찬받은 것은 더 하도록, 꾸중 들은 것은 약하게 덜 하도록",
      [g[0] for g in got] == ["아빠", "멍멍"] and got[0][1] > 0 > got[1][1] and abs(got[1][1]) < abs(got[0][1]), f"({got})")
check("비슷한 대화가 없으면 아무것도 떠올리지 않음", rec.recall("크흐흫") == [])


def like(m, heard, answer):
    """heard 뒤에 answer를 말할 가능성(로그 확률)."""
    ids = m.life.vocab.encode(to_jamo(answer))
    seq = (m._context() + [m.life.vocab.index["<나>"]] + ids)[-200:]
    logp = m.life.brain(torch.tensor([seq], device=m.device), len(m.life.vocab))[0].log_softmax(-1)
    return sum(logp[len(seq) - len(ids) - 1 + i, t].item() for i, t in enumerate(ids))


rec.hear("아빠 해봐")
a0, b0 = like(rec, "아빠 해봐", "아빠"), like(rec, "아빠 해봐", "멍멍")
while rec.ponder():
    pass
a1, b1 = like(rec, "아빠 해봐", "아빠"), like(rec, "아빠 해봐", "멍멍")
check("떠올린 대화로 배움: 칭찬받았던 대답은 할 가능성이 오르고, 꾸중 들었던 대답은 그만큼 오르지 않음",
      a1 > a0 and (a1 - a0) > (b1 - b0), f"(아빠 {a0:.1f} -> {a1:.1f}, 멍멍 {b0:.1f} -> {b1:.1f})")
rec.hear("크흐흫")
check("떠올릴 것이 없으면 곱씹지 않음 (읽을 글로 대신하지 않음)",
      not rec.recent[-1]["떠올림"] and rec.recent[-1]["횟수"] == rec.ponder_max and not rec.ponder())

print("== 붙여 두고 지켜보기 ==")
lf = rec.life
lf.cfg.settle, lf.cfg.trial_test = 100, 8
probe = torch.stack([lf._recall(8)[0]])[0]
e0, size0 = lf.brain.loss_rows(probe, len(lf.vocab)).mean().item(), lf.brain.size()
ok = lf._attach("막힘")
e1, size1 = lf.brain.loss_rows(probe, len(lf.vocab)).mean().item(), lf.brain.size()
check("블록을 넉넉한 크기로 붙여 두되, 붙이는 순간 답은 바뀌지 않음",
      ok and size1["블록"] == size0["블록"] + 1 and size1["노드"][-1] == 256 and size1["머리"][-1] == 2 and abs(e1 - e0) < 1e-4,
      f"({size1}, 오차 {e0:.4f} -> {e1:.4f})")
check("지켜보는 동안에는 또 붙이지 않음", not lf._attach("막힘"))
kept = lf._settle()
e2 = lf.brain.loss_rows(probe, len(lf.vocab)).mean().item()
check("쓰이지 않는 블록은 지워서 원래대로 돌림", not kept and lf.brain.size() == size0 and abs(e2 - e0) < 1e-4 and lf.settling is None,
      f"({lf.events[-1]['한 일']})")
lf._attach("막힘")
lf.cfg.settle_gain = -1.0
check("쓰이는 블록은 남김", lf._settle() and lf.brain.size()["블록"] == size0["블록"] + 1, f"({lf.events[-1]['한 일']})")
print("== 얽힌 연결 ==")
lf.cfg.settle_gain, shapes, seen, wires0 = 0.02, set(), [], dict(lf.brain.wires)
torch.manual_seed(0)
for _ in range(40):
    e_before = lf.brain.loss_rows(probe, len(lf.vocab)).mean().item()
    lf._attach("막힘")
    shapes.add(lf.settling["꼴"])
    seen.append(abs(lf.brain.loss_rows(probe, len(lf.vocab)).mean().item() - e_before))
    blk = lf.brain.blocks[lf.settling["block"]]
    blk.mlp.w_out.data[blk.mlp.alive] = torch.randn_like(blk.mlp.w_out[blk.mlp.alive]) * 0.05     # 새 블록이 무언가를 더하게 만든다
    used = abs(lf.brain.loss_rows(probe, len(lf.vocab)).mean().item() - e_before) > 1e-6
    lf.settling["연장"] = True
    lf.cfg.settle_gain = 9.0
    lf._settle()                                            # 지운다
    lf.cfg.settle_gain = 0.02
    if not used:
        break
check("블록을 다섯 가지 꼴로 이어 본다 (뒤, 가운데, 갈래, 건너뛰기, 모으기)", len(shapes) == 5, f"({sorted(shapes)})")
check("어떤 꼴로 이어도 붙이는 순간 답은 바뀌지 않고, 이어진 블록은 실제로 흐름에 더해진다", max(seen) < 1e-4 and used, f"(가장 큰 차이 {max(seen):.6f})")
check("지운 뒤에는 연결도 남지 않고, 지워진 꼴은 다음에 피한다",
      lf.brain.wires == wires0 and lf.brain.size()["블록"] == size0["블록"] + 1 and len(lf.rejected) == 3, f"({lf.rejected})")
lf.rejected = []
while True:
    lf._attach("막힘")
    if lf.brain.wires != wires0:
        break
    lf.settling["연장"], lf.cfg.settle_gain = True, 9.0
    lf._settle()
    lf.cfg.settle_gain, lf.rejected = 0.02, []
lf.cfg.settle_gain = 0.02
lf.settling.pop("연장", None)
fake = iter([1.00, 1.03, 1.00, 1.03])                      # 빼 보면 0.03 오른다: 남기는 기준(약 0.045)에는 모자라고 그 1/4은 넘는다
lf.brain.loss_rows = lambda *a, **k: torch.tensor([next(fake)])
first, n_blocks = lf._settle(), lf.brain.size()["블록"]
again = lf.settling and lf.settling.get("연장")
second = lf._settle()
del lf.brain.loss_rows
check("쓰이기 시작했지만 모자란 블록은 한 번 더 지켜보고, 그래도 모자라면 지운다",
      first is None and again and second is False and lf.brain.size()["블록"] == n_blocks - 1 and lf.brain.wires == wires0,
      f"({lf.events[-2]['한 일']})")
print("== 이을 꼴을 고르기 ==")
lf.wire_log, lf.rejected = [], []
lf.wire_hint = {"shape": "건너뛰어 읽음", "read": ["입력"], "까닭": "시험"}
shape, wiring, who = lf._wiring("막힘")
check("경험이 없을 때는 설계 에이전트가 권한 꼴을 따름", (shape, wiring, who) == ("건너뛰어 읽음", {"src": ["입력"]}, "에이전트") and lf.wire_hint is None)
d = lf._depth()
entry = lambda s, kept: {"꼴": s, "까닭": "막힘", "깊이": d, "남김": kept, "누가": "에이전트"}
lf.wire_log = [entry("갈래", True)] * 6 + [entry("갈래", False)] * 2 \
    + [entry(s, k) for s in lf.SHAPES if s != "갈래" for k in (True, False, False)]
lf.wire_hint = {"shape": "뒤에 이음", "read": [], "까닭": "시험"}
picks = [lf._wiring("막힘") for _ in range(200)]
share = sum(p[0] == "갈래" for p in picks) / 200
check("경험이 쌓이면 스스로 고르고, 이런 때에 남았던 꼴을 주로 고르되 다른 꼴도 가끔 해 봄",
      lf.wire_share() == 1.0 and all(p[2] == "스스로" for p in picks) and 0.4 < share < 0.98, f"(갈래를 고른 비율 {share:.2f})")
n_log = len(lf.wire_log)
lf._attach("막힘")
lf.settling["연장"], lf.cfg.settle_gain = True, 9.0
lf._settle()
lf.cfg.settle_gain = 0.02
check("판정이 날 때마다 그 꼴의 결과가 경험으로 남음", len(lf.wire_log) == n_log + 1 and lf.wire_log[-1]["남김"] is False, f"({lf.wire_log[-1]})")
plan = _clean_plan({"reading": "r", "candidates": [], "wire": {"shape": "여러 곳을 모아 읽음", "blocks": [-1, 1], "why": "w"}})
check("설계 에이전트의 답에서 이을 꼴을 꺼냄", plan["wire"] == {"shape": "여러 곳을 모아 읽음", "read": ["입력", ("기본", 1)], "까닭": "w"})
lf.wire_log, lf.rejected = [], []
while lf.brain.wires == wires0:
    if lf.settling:
        lf.settling["연장"], lf.cfg.settle_gain = True, 9.0
        lf._settle()
        lf.cfg.settle_gain, lf.rejected = 0.02, []
    lf._attach("막힘")
path = os.path.join(home, "settle.pt")
lf.save(path)
back2 = Life.load(path, lf.device)
check("지켜보는 중인 것과 얽힌 연결도 저장되고 되살아남",
      back2.settling == lf.settling and back2.wire_log == lf.wire_log and back2.brain.wires == lf.brain.wires and back2.brain.order == lf.brain.order
      and abs(back2.brain.loss_rows(probe, len(lf.vocab)).mean().item() - lf.brain.loss_rows(probe, len(lf.vocab)).mean().item()) < 1e-4,
      f"({lf.brain.flow()})")

print("== 말동무 ==")


class PickFirst:
    """시험용 말동무: 목록의 첫째 말(가장 자주 한 말)을 고른다."""
    asked = None

    def ready(self):
        return True

    verdict = "none"

    def choose(self, history, phrases, practice, done):
        PickFirst.asked, PickFirst.record = phrases, practice
        done(_clean_pick({"verdict": self.verdict, "react": -1, "ask": 0, "note": "시험"}, len(phrases)))


for _ in range(3):
    rec.hear("아빠 해봐")
for t in ["엄마 해봐", "밥 먹자", "안녕", "잘했어"]:
    rec.hear(t)
book = rec.phrases()
check("양육자가 직접 한 말을 자주 한 순서로 모음", book[0] == ("아빠 해봐", 4) and ("크흐흫", 1) in book, f"({book[:3]})")
heard = []
ok = rec.converse(PickFirst(), lambda text, answer, note: heard.append((text, answer)))
last = [json.loads(ln) for ln in open(os.path.join(home, "life", "experience.jsonl"), encoding="utf-8") if '"들음"' in ln][-1]
check("말동무는 양육자가 한 말 가운데서 골라 들려주고 아이가 대답함",
      ok and heard and heard[0][0] == "아빠 해봐" and last.get("누가") == "말동무" and not rec.chatting, f"({heard})")
check("말동무가 전한 말은 양육자의 말 목록에 다시 세지 않음", dict(rec.phrases())["아빠 해봐"] == 4)
PickFirst.verdict = "right"
rec.converse(PickFirst(), None)
PickFirst.verdict = "wrong"
rec.converse(PickFirst(), None)
check("말동무가 가린 결과가 그 물음의 연습 기록에 쌓임", rec.practice == {"아빠 해봐": [True, False]}, f"({rec.practice})")
rec.converse(PickFirst(), None)
check("연습 기록을 말동무에게 보여 줌", PickFirst.record == [("아빠 해봐", 1, 2, ["맞음", "틀림"])], f"({PickFirst.record})")
rec.hear("엄마 해봐")
rec.converse(PickFirst(), None)
check("양육자가 끼어든 뒤의 대답은 연습 기록에 넣지 않음", len(rec.practice["아빠 해봐"]) == 3)
check("말동무의 답 다듬기: 반응 + 시킬 말, 번호가 범위 밖이면 버림",
      _clean_pick({"verdict": "wrong", "react": 2, "ask": 0, "note": ""}, 5)["say"] == [2, 0]
      and _clean_pick({"verdict": "none", "react": 2, "ask": 0, "note": ""}, 5)["say"] == [0]
      and _clean_pick({"verdict": "right", "react": 99, "ask": 1, "note": ""}, 5)["say"] == [1]
      and _clean_pick({"verdict": "right", "react": 1, "ask": 99, "note": ""}, 5) is None)

print("== 길잡이 ==")
lessons = iter([{"ok": [], "answers": [], "note": "없음"}, None])
pupil = Mind(os.path.join(home, "life"), lib, study=6, echo=0.3, think=5, library_study=True,
             tutor=RuleTutor(lambda heard, cands: next(lessons, None) if "엄마" not in heard else
                             {"ok": [i for i, c in enumerate(cands) if c.strip(" !~.") == "엄마"], "answers": [], "note": "규칙"}))


def lesson_log():
    with open(os.path.join(home, "life", "experience.jsonl"), encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if '"길잡이"' in ln][-1]


pupil.hear("물 줘 해봐")
first = lesson_log()
check("대답을 여러 개 떠올려 길잡이에게 보이고, 통하는 것이 없으면 읽을 글에서 찾아 배움",
      1 <= len(first["떠올린 대답"]) <= 5 and first["통한 대답"] == [] and any("물" in s for s in first["배운 대답"])
      and pupil.fluent == [False], f"({first['떠올린 대답'][:3]} -> {first['배운 대답'][:3]})")
pupil.hear("밥 먹자")
check("길잡이의 답이 오지 않아도 읽을 글에서 찾아 배움", "오지 않" in lesson_log()["까닭"] and pupil.fluent == [False])
hits = 0
for _ in range(12):
    pupil.hear("엄마 해봐")
    hits += bool(lesson_log()["통한 대답"])
    while pupil.ponder():
        pass
check("스스로 낸 대답이 통하면 그것을 곱씹고, 통하는 비율이 기록됨", hits >= 3 and sum(pupil.fluent) == hits
      and pupil.recent[-1].get("맞힘") in (True, False), f"(12번 중 {hits}번 통함, 마지막에 떠올린 대답 {lesson_log()['떠올린 대답']})")
check("길잡이의 답 다듬기: 범위 밖 번호와 한글이 아닌 글자를 걸러 냄",
      _clean_lesson({"verdicts": [{"index": 9, "ok": True}, {"index": 1, "ok": True}], "answers": ["x"], "note": ""}, 3)["ok"] == [1]
      and _clean_lesson({"verdicts": [], "answers": ["아빠 (dad)!", "ABC", "아빠 (dad)!"], "note": ""}, 3)["answers"] == ["아빠 !"]
      and _clean_lesson({"verdicts": "x"}, 3) is None)

print("== 에이전트가 발명한 부품 ==")
from evai import invent
from evai.brain import PARTS

GOOD = """class Part(nn.Module):
    hidden = 16

    def __init__(self, width):
        super().__init__()
        self.a = nn.Linear(width, 16)
        self.b = nn.Linear(width, 16)

    def forward(self, x):
        T = x.shape[1]
        prev = F.pad(x, (0, 0, 2, 0))[:, :T]
        return torch.tanh(self.a(x)) * torch.sigmoid(self.b(prev))
"""
PEEK = GOOD.replace("prev = F.pad(x, (0, 0, 2, 0))[:, :T]", "prev = x.mean(1, keepdim=True).expand(-1, T, -1)")
BAD = [GOOD.replace("class Part", "import os\nclass Part"),                       # 다른 것을 불러옴
       GOOD.replace("T = x.shape[1]", "T = x.shape[1]\n        torch.save(x, 'x.pt')"),   # 파일에 씀
       GOOD.replace("T = x.shape[1]", "T = x.shape[1]\n        open('x.txt', 'w')"),
       GOOD.replace("T = x.shape[1]", "T = x.shape[1]\n        k = x.__class__.__mro__"),  # 밑줄 이름으로 빠져나가기
       GOOD.replace("T = x.shape[1]", "T = x.shape[1]\n        eval('1')"),
       GOOD + "\nPart(64)\n"]                                                   # 클래스 밖의 코드
check("위험한 코드는 실행하기 전에 걸러짐", all(invent.check_code(c) for c in BAD) and invent.check_code(GOOD) is None,
      "".join(f"\n   - {invent.check_code(c)}" for c in BAD))


class FakeInventor:
    """정해 둔 답을 차례로 내놓는 가짜 발명 에이전트."""

    def __init__(self, answers):
        self.answers, self.failed = answers, []

    def ready(self):
        return bool(self.answers)

    def invent(self, report, done, failed=None):
        self.failed.append(failed)
        done(self.answers.pop(0))


fake = FakeInventor([{"name": "문지기", "idea": "앞의 낱자로 문을 여닫는다", "where": "앞", "code": GOOD}])
back.inventor = fake
back._invented({"name": "엿보기", "idea": "평균을 본다", "where": "뒤", "code": PEEK}, {})
parts_dir = os.path.join(home, "life", "parts")
check("뒤의 낱자를 미리 보는 부품은 격리 시험에서 떨어지고, 까닭과 함께 한 번 더 맡겨짐",
      fake.failed and "미리" in fake.failed[0]["why"] and os.path.exists(os.path.join(parts_dir, "엿보기.py.rejected")),
      f"({fake.failed[0]['why'] if fake.failed else ''})")
check("시험을 통과한 부품은 목록에 오르고, 코드가 파일로 남고, 다음 성장의 후보가 됨",
      [i["kind"] for i in back.inventions] == ["문지기"] and "문지기" in PARTS and not back.inventing
      and os.path.exists(os.path.join(parts_dir, "문지기.py")) and {"what": "문지기", "where": "앞"} in back.life.suggested)

brain, n = back.life.brain, len(back.life.vocab)
x = torch.tensor([ahead], device=brain.embed.device)
with torch.no_grad():
    before = brain(x, n)
    did = brain.apply({"what": "문지기", "where": "앞"}, back.life.step)
    after = brain(x, n)
check("발명된 부품도 붙이는 순간에는 답이 바뀌지 않음", did is not None and torch.equal(before, after), f"({did})")
back.life.learn(make(1, 2000, 5))
with torch.no_grad():
    learned = brain(x, n)
back.save()
del PARTS["문지기"]
again = Mind(os.path.join(home, "life"), lib)
with torch.no_grad():
    same = again.life.brain(x, len(again.life.vocab))
check("발명된 부품이 저장되고, 다시 켜면 코드에서 되살아남",
      "문지기" in str(again.life.brain.size()["부품"]) and (same - learned).abs().max().item() < 1e-5
      and [i["kind"] for i in again.inventions] == ["문지기"], f"({again.life.brain.size()['부품']})")

print("\n" + ("모두 통과" if not failed else f"실패: {failed}"))
