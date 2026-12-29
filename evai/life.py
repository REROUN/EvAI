"""삶: 들어오는 글을 한 번씩 보면서 계속 배운다.

  배우기 : 낱자 묶음마다 예측하고, 틀린 만큼 가중치를 고친다. (PlasticAdam)
  기억   : 겪은 묶음을 쌓아 둔다. 복습과 '잊고 있는지' 점검에 쓴다.
  점검   : 신호를 재고(signals), 조절기(control)에게 물어, 보호와 성장을 실행한다.
"""

import copy
import random
from dataclasses import asdict, dataclass

import torch

from .brain import Brain, BrainConfig, widen
from .control import RuleController
from .senses import Vocab
from .signals import apply_protection, measure


@dataclass
class LifeConfig:
    lr: float = 3e-3            # 한 번에 고치는 세기
    window: int = 64            # 낱자 묶음 하나의 길이
    batch: int = 8              # 한 번에 배우는 새 묶음 수
    replay: int = 0             # 함께 복습하는 옛 묶음 수 (0 = 복습 안 함)
    talk_replay: int = 1        #   그중 대화에서 꺼내는 묶음 수 (대화를 겪은 적이 있을 때만)
    memory_max: int = 0         # 기억해 두는 묶음의 최대 수 (0 = 끝없이). 차면 고르게 솎아 낸다
    grow: bool = False          # 스스로 자라고 보호할 것인가
    check_every: int = 10       # 몇 번 배울 때마다 정기 점검을 하는가
    patience: int = 10          # 이만큼 점검하는 동안 나아지지 않으면 '막힘'
    min_gain: float = 0.02      # 이보다 적게 줄면 나아지지 않은 것으로 본다 (비트)
    forget_margin: float = 0.15  # 옛것의 오차가 이만큼 오르면 '잊음' (비트)
    novelty: float = 0.3        # 오차가 평소보다 이만큼 높으면 '새로운 종류의 경험'
    novelty_sigma: float = 0.0  #   그리고 평소 출렁임의 이 배수보다도 높아야 한다 (0 = 쓰지 않음)
    cooldown: int = 40          # 자란 뒤 '잊음'으로 다시 자라기까지 기다리는 횟수
    cooldown_new: int = 100     # 자란 뒤 '새로움'으로 다시 자라기까지 기다리는 횟수
    grow_frac: float = 0.25     # 한 번에 켜는 노드: 그 블록 노드의 25%
    grow_min: int = 4           #   적어도 4개
    grow_max: int = 0           #   많아도 이만큼 (0 = 제한 없음)
    brake: bool = False         # 제동: 자라도 효과가 없으면, 그리고 클수록, 다음 성장까지 더 오래 기다린다
    brake_size: int = 64        #   노드가 이만큼 늘 때마다 기다림이 그만큼 배로 길어진다
    nodes_limit: int = 0        # 켜진 노드 전체의 상한 (0 = 없음). 하드웨어를 지키는 안전장치
    protect_k: float = 20.0     # 보호의 강도
    probe_size: int = 48        # 잊음 점검에 쓰는 옛 묶음 수
    feel_coef: float = 0.5      # 느낌 예측을 배우는 세기 (낱자 예측에 견주어)
    trial: bool = False         # 자랄 때 후보들을 복사본에 붙여 시험해 보고 고를 것인가
    trial_steps: int = 30       #   복사본마다 배워 보는 횟수
    trial_test: int = 32        #   시험에 쓰는 옛 묶음 수
    trial_cost: float = 0.002   #   가중치 1000개가 늘 때마다 깎는 점수 (비트)
    trial_margin: float = 0.003  #   이만큼도 나아지지 않으면 자라지 않는다 (비트)
    trial_fresh: int = 0        #   최근에 새로 겪은 묶음을 이만큼 따로 두고 시험에 쓴다 (0 = 옛 기억으로만 시험)
    # 붙여 두고 지켜보기: 블록은 붙인 직후에는 효과가 없고 수천 번 배운 뒤에야 드러난다. 그래서 짧은 시험으로 고르지 않고,
    # 막혔는데 시험에서 뽑힌 것이 없으면 블록을 일단 붙여 두고, settle번 배운 뒤에 그 블록이 쓰이고 있는지 보고 남기거나 지운다.
    settle: int = 0             # 붙인 블록을 지켜보는 횟수 (0 = 이 방식을 쓰지 않음)
    settle_nodes: int = 256     #   붙일 때 켜는 노드 수 (작게 태어난 블록은 제 몫을 못 한다)
    settle_heads: int = 2       #   붙일 때 켜는 머리 수
    settle_gain: float = 0.02   #   그 블록을 빼 봤을 때 오차가 이만큼 + 크기의 비용보다 더 올라야 남긴다 (비트)
    settle_cost: float = 0.0005  #   가중치 1000개마다의 비용 (비트)
    blocks_limit: int = 0       #   블록 수의 상한 (0 = 없음. 크기는 nodes_limit이 지킨다)
    prune: bool = False         # 안 쓰는 노드를 지울 것인가
    prune_every: int = 50       #   정기 점검 몇 번마다 살펴보는가
    prune_age: int = 2000       #   켜진 지 이만큼 지난 노드만 본다
    prune_frac: float = 0.02    #   그 블록 노드의 평균 쓰임새의 이 비율보다 낮으면 지울 후보
    prune_tol: float = 0.005    #   지워 봐서 옛 글의 오차가 이보다 많이 오르면 지우지 않는다 (비트)


class PlasticAdam:
    """Adam 방식으로 가중치를 고치되, 단위마다 '고치는 세기'를 다르게 적용한다."""

    def __init__(self, brain, lr, b1=0.9, b2=0.99, eps=1e-8):
        self.brain, self.lr, self.b1, self.b2, self.eps = brain, lr, b1, b2, eps
        self.state = {}             # 가중치마다 [최근 기울기의 평균, 최근 기울기 크기의 평균]
        self.t = 0

    def _of(self, name, p):
        """가중치 p의 기록. 뇌의 자리가 늘어났으면 기록의 자리도 함께 늘린다."""
        st = self.state.get(name)
        if st is None:
            st = self.state[name] = [torch.zeros_like(p), torch.zeros_like(p)]
        elif st[0].shape != p.shape:
            st[0], st[1] = widen(st[0], p.shape[0]), widen(st[1], p.shape[0])
        return st

    def zero_grad(self):
        for p in self.brain.parameters():
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        scales = self.brain.param_scales()
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for name, p in self.brain.named_parameters():
            if p.grad is None:                                  # 꺼진 블록은 건너뜀
                continue
            m, v = self._of(name, p)
            m.mul_(self.b1).add_(p.grad, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(p.grad, p.grad, value=1 - self.b2)
            change = (m / c1) / ((v / c2).sqrt() + self.eps)
            p.sub_(self.lr * scales[id(p)] * change)            # 보호된 것은 조금만 바뀐다

    def dump(self):
        return self.state, self.t

    def restore(self, saved):
        self.state, self.t = saved


class Life:
    def __init__(self, cfg=None, brain_cfg=None, device="cpu", seed=0, controller=None):
        self.cfg = c = cfg or LifeConfig()
        self.device = device
        self.rng = random.Random(seed)
        self.vocab = Vocab(capacity=30000)      # 사전은 필요한 만큼 늘어난다 (뇌의 자리도 따라 늘어남)
        self.brain = Brain(brain_cfg or BrainConfig()).to(device)
        self.opt = PlasticAdam(self.brain, c.lr)
        self.controller = controller or RuleController(c)       # 갈아 끼울 수 있는 자리
        # 기억: 겪은 묶음들. 자리는 두 배씩 늘리고, memory_max에 닿으면 고르게 솎아 낸다.
        self.mem = torch.zeros(1024, c.window + 1, dtype=torch.int16, device=device)   # 낱자 번호
        self.mem_w = torch.zeros(1024, c.window, dtype=torch.float16, device=device)   # 배우는 세기 (0 = 보기만, 음수 = 덜 하도록)
        self.mem_v = torch.full((1024,), float("nan"), device=device)                  # 그 묶음 끝에서의 느낌 (없으면 nan)
        self.mem_talk = torch.zeros(1024, dtype=torch.bool, device=device)             # 대화였는지
        self.mem_n = 0              # 지금 기억하고 있는 묶음 수
        self.mem_seen = 0           # 지금까지 겪은 묶음 수
        self.step = 0
        self.ema = None             # 새 글에 대한 오차의 이동 평균 ('평소'의 오차)
        self.dev = 0.0              # 오차가 평소에 얼마나 출렁이는지
        self.probe = []             # 잊음 점검용 옛 묶음: [넣은 시점, 묶음, 기준 오차]
        self.probe_seen = 0
        self.events = []            # 성장 기록
        self.trials = []            # 후보 시험 기록 (최근 것만)
        self.fresh = []             # 최근에 새로 겪은 묶음 (복사본 시험용. 저장하지 않는다)
        self.settling = None        # 붙여 두고 지켜보는 블록: {"step", "until", "block", "꼴"}
        self.wire_log = []          # 이어 본 꼴과 그 결과: {"꼴", "까닭", "깊이", "남김", "누가"}
        self.wire_hint = None       # 설계 에이전트가 권한 꼴: {"shape", "read": [읽을 곳], "까닭"}
        self.rejected = []          # 최근에 지워진 블록이 이어져 있던 꼴 (다음에는 다른 꼴로 이어 본다)
        self.suggested = []         # 바깥(설계 에이전트)에서 넣어 준 성장 후보. 다음 시험 때 함께 견준다
        self.last_demand = {}       # 마지막으로 잰 '요구'

    # ---- 배우기 ----

    def learn(self, tokens, weights=None, talk=False):
        """새 낱자 목록(길이 묶음 수*window+1)을 한 번 보고 배운다. 새 글에 대한 오차를 돌려준다.
        묶음 수는 받은 길이에서 정해진다: 길게 주면 한 번에 그만큼 많이 겪는다 (읽기는 크게, 대화는 작게).
        tokens : 낱자 목록, 또는 이미 번호로 바꾼 목록(텐서)
        weights: 낱자마다 1(맞히도록 배움) 또는 0(보기만 함. 자기가 한 말). 없으면 전부 1.
        talk   : 대화에서 온 것인가. 대화는 양이 적어서 복습할 때 따로 챙긴다."""
        c = self.cfg
        ids = (tokens.to(self.device) if torch.is_tensor(tokens)
               else torch.tensor(self.vocab.encode(tokens), device=self.device))
        self.brain.expand_vocab(len(self.vocab))
        w = (torch.ones(len(ids), device=self.device) if weights is None
             else torch.tensor(weights, dtype=torch.float, device=self.device))
        B = max(1, (len(ids) - 1) // c.window)                         # 이번에 겪는 새 묶음 수
        n = B * c.window
        x_new = torch.stack([ids[i:i + c.window + 1] for i in range(0, n, c.window)])
        w_new = w[1:n + 1].view(B, c.window)
        has = w_new.sum(1) > 0                                          # 배울 것이 있는 묶음
        if not has.any():
            return None
        x, xw, xv = x_new, w_new, torch.full((B,), float("nan"), device=self.device)
        if c.replay and self.mem_n:
            rx, rw, rv = self._recall(max(c.replay, B // 4))            # 옛 경험을 섞음 (많이 겪을수록 복습도 많이)
            x, xw, xv = torch.cat([x_new, rx]), torch.cat([w_new, rw]), torch.cat([xv, rv])
        loss, total = self._loss(x, xw, xv)
        new = loss[:B][has].mean().item()
        full = w_new.sum().item() >= n / 2          # 새 낱자가 충분히 많을 때만 '평소'와 견준다

        # 평소보다 훨씬 틀렸다 = 새로운 종류의 경험. 고치기 전에 먼저 점검해서 옛것을 지킨다.
        surprised = (full and self.ema is not None
                     and new > self.ema + max(c.novelty, c.novelty_sigma * self.dev))
        if c.grow and surprised:
            self._check(x_new, surprised=True, scheduled=False)
            loss, total = self._loss(x, xw, xv)

        self.opt.zero_grad()
        total.backward()
        self.opt.step()

        if full:
            if self.ema is not None:
                self.dev = 0.95 * self.dev + 0.05 * abs(new - self.ema)
            self.ema = new if self.ema is None else 0.9 * self.ema + 0.1 * new
        self._remember(x_new[has], w_new[has], talk)
        solid = (w_new.sum(1) >= c.window / 2).nonzero().squeeze(-1).tolist()
        if solid:
            self._remember_probe(x_new[self.rng.choice(solid)])
            if c.trial_fresh:
                self.fresh = (self.fresh + [x_new[i] for i in solid])[-c.trial_fresh:]
        self.step += 1
        if c.grow and self.step % c.check_every == 0 and self.ema is not None:
            self._check(x_new, surprised=False, scheduled=True)
        return new

    def _loss(self, x, xw, xv):
        """묶음들의 오차(묶음마다)와, 고칠 때 쓰는 전체 오차(낱자 예측 + 느낌 예측)."""
        loss, feel = self.brain.loss_rows(x, len(self.vocab), xw, feel=True)
        keep = (xw != 0).any(1)
        total = loss[keep].mean() if keep.any() else loss.sum() * 0
        known = ~torch.isnan(xv)
        if known.any():
            total = total + self.cfg.feel_coef * ((feel[known] - xv[known]) ** 2).mean()
        return loss, total

    def reflect(self, rows, w, v):
        """되새김: 평가가 붙은 묶음(자기가 한 말과 그 뒤의 반응)을 배우고 기억에 넣는다.
        rows: (k, window+1) 낱자 번호.  w: (k, window) 배우는 세기 (평가값. 음수면 덜 하도록).
        v   : (k,) 그 묶음 끝에서의 느낌 (없으면 nan). 나중에 복습할 때도 다시 되새긴다."""
        c = self.cfg
        x = torch.tensor(rows, device=self.device)
        xw = torch.tensor(w, dtype=torch.float, device=self.device)
        xv = torch.tensor(v, dtype=torch.float, device=self.device)
        self._remember(x, xw, True, xv)
        if c.replay and self.mem_n:
            rx, rw, rv = self._recall(c.replay)
            x, xw, xv = torch.cat([x, rx]), torch.cat([xw, rw]), torch.cat([xv, rv])
        _, total = self._loss(x, xw, xv)
        self.opt.zero_grad()
        total.backward()
        self.opt.step()

    # ---- 기억 ----

    def _remember(self, rows, w, talk, v=None):
        """겪은 묶음을 기억에 넣는다.
        자리가 모자라면 두 배로 늘리고, memory_max에 닿은 뒤에는 '지금까지 겪은 것 전체에서
        고르게 뽑힌 표본'이 되도록 옛 묶음과 바꿔 넣는다. 대화 묶음은 되도록 지우지 않는다."""
        cap = self.cfg.memory_max
        if v is None:
            v = torch.full((len(rows),), float("nan"), device=self.device)
        for row, rw, rv in zip(rows.to(torch.int16), w.to(torch.float16), v):
            self.mem_seen += 1
            if not cap or self.mem_n < cap:
                if self.mem_n == len(self.mem):
                    size = len(self.mem) * 2 if not cap else min(cap, len(self.mem) * 2)
                    self.mem, self.mem_w = widen(self.mem, size), widen(self.mem_w, size)
                    self.mem_talk, self.mem_v = widen(self.mem_talk, size), widen(self.mem_v, size, float("nan"))
                j = self.mem_n
                self.mem_n += 1
            else:
                if not talk and self.rng.randrange(self.mem_seen) >= cap:
                    continue                                    # 이번 것은 기억에 넣지 않는다
                j = self.rng.randrange(cap)
                for _ in range(4):                              # 대화가 아닌 자리를 찾아 바꿔 넣는다
                    if not self.mem_talk[j]:
                        break
                    j = self.rng.randrange(cap)
            self.mem[j], self.mem_w[j], self.mem_talk[j], self.mem_v[j] = row, rw, talk, rv

    def _recall(self, n):
        """기억에서 묶음 n개를 꺼낸다. 대화를 겪은 적이 있으면 그중 talk_replay개는 대화에서 꺼낸다."""
        idx = torch.randint(self.mem_n, (n,), device=self.device)
        k = min(self.cfg.talk_replay, n)
        if k:
            talks = self.mem_talk[:self.mem_n].nonzero().squeeze(-1)
            if len(talks):
                idx[:k] = talks[torch.randint(len(talks), (k,), device=self.device)]
        return self.mem[idx].long(), self.mem_w[idx].float(), self.mem_v[idx]

    def _remember_probe(self, row):
        """겪은 것 전체에서 고르게 뽑힌 표본이 되도록 점검용 묶음을 유지한다."""
        self.probe_seen += 1
        item = [self.step, row.detach(), None]
        if len(self.probe) < self.cfg.probe_size:
            self.probe.append(item)
        else:
            j = self.rng.randrange(self.probe_seen)
            if j < self.cfg.probe_size:
                self.probe[j] = item

    # ---- 점검: 신호 -> 조절기 -> 보호와 성장 ----

    def _old(self):
        """충분히 오래된 점검용 묶음들."""
        return [p for p in self.probe if self.step - p[0] >= self.cfg.check_every * 3]

    @torch.no_grad()
    def _forgetting(self, old):
        """옛 묶음들의 오차가 '기준(가장 잘 맞히던 때)'보다 평균 얼마나 올랐는지."""
        now = self.brain.loss_rows(torch.stack([p[1] for p in old]), len(self.vocab)).tolist()
        rise = 0.0
        for p, cur in zip(old, now):
            if p[2] is None or cur < p[2]:
                p[2] = cur                                      # 더 잘 맞히게 됐으면 기준을 낮춤
            rise += cur - p[2]
        return rise / len(old)

    def _check(self, new_rows, surprised, scheduled):
        old = self._old()
        has_old = len(old) >= 8
        sig = measure(self.brain, new_rows, torch.stack([p[1] for p in old]) if has_old else None,
                      len(self.vocab))
        alive = [i for i, b in enumerate(self.brain.blocks) if b.alive]
        self.last_demand = sig["요구"]
        decision = self.controller.decide({
            "step": self.step, "scheduled": scheduled, "surprised": surprised, "ema": self.ema,
            "rise": self._forgetting(old) if has_old else 0.0,
            "요구": sig["요구"], "크기": sum(self.brain.size()["노드"]),
            "자리": {"머리": {i: True for i in alive}, "블록": True},     # 자리는 차면 늘어나므로 언제나 있다
            "블록별": {i: (int(self.brain.blocks[i].attn.alive.sum()), int(self.brain.blocks[i].mlp.alive.sum()))
                     for i in alive},
        })
        apply_protection(sig["단위"], decision["protect_k"])
        if self.settling and scheduled and self.step >= self.settling["until"]:
            self._settle()
        if decision["grow"]:
            self._grow(decision["grow"], decision["why"])
        if self.cfg.prune and scheduled and (self.step // self.cfg.check_every) % self.cfg.prune_every == 0:
            self._prune()

    def _sized(self, action):
        """노드를 늘리는 후보에 '몇 개'를 채운다. 상한에 닿았으면 None."""
        c = self.cfg
        if action.get("what") == "묶음":
            steps = [self._sized(a) for a in action.get("steps", [])]
            return {"what": "묶음", "steps": [a for a in steps if a]}
        if action.get("what") != "노드":
            return {k: v for k, v in action.items() if k != "까닭"}
        alive = [i for i, b in enumerate(self.brain.blocks) if b.alive]
        block = action.get("block") if action.get("block") in alive else alive[0]
        n = action.get("n") or max(c.grow_min, int(int(self.brain.blocks[block].mlp.alive.sum()) * c.grow_frac))
        if c.grow_max:
            n = min(n, c.grow_max)
        if c.nodes_limit:
            n = min(n, c.nodes_limit - sum(self.brain.size()["노드"]))
        return {"what": "노드", "block": block, "n": n} if n > 0 else None

    def _grow(self, candidates, why):
        """후보 가운데 하나를 골라 자란다. trial이 켜져 있으면 복사본으로 시험해서 고른다."""
        c = self.cfg
        cands = []
        for a in self.suggested + candidates:                  # 바깥에서 제안한 후보를 먼저 넣는다
            a = self._sized(a)
            if a and a not in cands:
                cands.append(a)
        self.suggested = []
        if not cands:
            return
        report = None
        if c.trial and self.mem_n >= c.trial_test * 2:
            chosen, report = self._trial(cands[:6])
            self.trials = (self.trials + [{"step": self.step, "why": why, "후보": report}])[-30:]
        else:
            chosen = cands[0]
        did = self.brain.apply(chosen, self.step) if chosen else None
        if not did and self._attach(why):                       # 뽑힌 것이 없다: 블록을 일단 붙여 두고 지켜본다
            return
        if did:
            for p in self.probe:
                p[2] = None                                     # 잊음의 기준을 지금으로 다시 잡음
        self.events.append({"step": self.step, "why": why, "what": chosen["what"] if did else "없음",
                            "block": chosen.get("block") if did else None, "한 일": did or "자라지 않음",
                            **{k: v for k, v in self.brain.size().items()}})

    def _attach(self, why):
        """블록 하나를 넉넉한 크기로 붙여 두고 지켜보기 시작한다. 붙였으면 True.
        켜는 순간에는 답이 바뀌지 않는다 (출력 쪽 가중치가 0에서 시작한다)."""
        c, size = self.cfg, self.brain.size()
        if not c.settle or self.settling or (c.blocks_limit and size["블록"] >= c.blocks_limit):
            return False
        if c.nodes_limit and sum(size["노드"]) + c.settle_nodes > c.nodes_limit:
            return False
        before = {i for i, b in enumerate(self.brain.blocks) if b.alive}
        depth = self._depth()
        shape, wiring, who = self._wiring(why)
        did = self.brain.apply({"what": "블록", "nodes": c.settle_nodes, "heads": c.settle_heads, **wiring}, self.step)
        block = ({i for i, b in enumerate(self.brain.blocks) if b.alive} - before).pop()
        did = f"{did}, {shape} ({who} 고름) [{self.brain.flow()}]"
        self.settling = {"step": self.step, "until": self.step + c.settle, "block": block, "꼴": shape,
                         "누가": who, "까닭": why, "깊이": depth}
        for p in self.probe:
            p[2] = None
        self.events.append({"step": self.step, "why": why, "what": "블록", "block": block,
                            "한 일": f"{did} 붙여 둠 ({c.settle}번 배운 뒤에 남길지 정함)", **self.brain.size()})
        return True

    SHAPES = ["뒤에 이음", "가운데 끼움", "갈래", "건너뛰어 읽음", "여러 곳을 모아 읽음"]

    def wire_share(self):
        """이을 꼴을 스스로 고르는 몫 (0~1). 꼴마다 남았는지 지워졌는지의 경험이 쌓일수록 커진다 (20번이면 전부)."""
        return min(1.0, len(self.wire_log) / 20)

    def _depth(self):
        n = self.brain.size()["블록"]
        return "얕음" if n <= 3 else "중간" if n <= 6 else "깊음"

    def _wiring(self, why=None):
        """새 블록을 어디에 두고 어디를 읽게 할지 고른다. 돌려주는 것: (꼴, 뇌에 넘길 자리와 읽을 곳, 누가 골랐나)
        처음에는 설계 에이전트가 권한 꼴을 따르고, 경험이 쌓일수록 스스로 고른다 (wire_share).
        스스로 고를 때: 지금과 같은 때(자라는 까닭, 깊이)에 그 꼴이 남았던 비율이 높을수록 자주 고르되,
        덜 해 본 꼴도 가끔 고른다 (꼴마다 '남을 가능성'을 경험에 맞춰 뽑아 가장 높은 것을 고름)."""
        order, rng = self.brain.order, self.rng
        shapes = self.SHAPES if len(order) >= 2 else self.SHAPES[:1]
        hint, self.wire_hint = self.wire_hint, None
        if hint and hint.get("shape") in shapes and rng.random() >= self.wire_share():
            shape, who, picks = hint["shape"], "에이전트", [s for s in hint.get("read", []) if s == "입력" or s in order]
        else:
            who, picks, depth, best = "스스로", [], self._depth(), -1.0
            for s in [s for s in shapes if s not in self.rejected[-1:]] or shapes:
                same = [e["남김"] for e in self.wire_log if e["꼴"] == s]
                here = [e["남김"] for e in self.wire_log if e["꼴"] == s and e["까닭"] == why and e["깊이"] == depth]
                kept, gone = sum(here) + 0.5 * sum(same), len(here) - sum(here) + 0.5 * (len(same) - sum(same))
                draw = rng.betavariate(1 + kept, 1 + gone)
                if draw > best:
                    shape, best = s, draw
        if shape == "가운데 끼움":                               # picks[0]: 그 부품 바로 뒤에 끼운다
            at = order.index(picks[0]) + 1 if picks and picks[0] in order[:-1] else rng.randrange(1, len(order))
            return shape, {"at": at}, who
        if shape == "갈래":                                     # 어떤 부품(picks[0])과 같은 것을 읽고, 그 부품 바로 뒤에서 합쳐진다
            p = order.index(picks[0]) if picks and picks[0] in order else rng.randrange(len(order))
            return shape, {"at": p + 1, "src": [order[p - 1] if p else "입력"]}, who
        if shape == "건너뛰어 읽음":                             # 훨씬 앞의 메모지를 읽고, 맨 뒤에서 합쳐진다
            far = ["입력"] + order[:-1]
            return shape, {"src": [picks[0] if picks and picks[0] in far else rng.choice(far)]}, who
        if shape == "여러 곳을 모아 읽음":                       # 서로 다른 깊이의 메모지 둘을 함께 읽는다
            two = list(dict.fromkeys(picks))[:2]
            return shape, {"src": two if len(two) == 2 else rng.sample(["입력"] + order, 2)}, who
        return shape, {}, who

    @torch.no_grad()
    def _settle(self):
        """지켜보던 블록을 남길지 정한다: 그 블록을 흐름에서 빼 보고, 겪은 글의 오차가 충분히 오르면(쓰이고 있으면) 남긴다.
        오르지 않으면 그 블록은 일을 하지 않는 것이므로 지워서 빈자리로 돌린다."""
        c, n, block = self.cfg, len(self.vocab), self.settling["block"]
        tx, tw, _ = self._recall(c.trial_test * 2)
        tw = tw.clamp(min=0)
        with_it = self.brain.loss_rows(tx, n, tw).mean().item()
        order = self.brain.order
        self.brain.order = [e for e in order if e != ("기본", block)]
        without = self.brain.loss_rows(tx, n, tw).mean().item()
        self.brain.order = order
        added = self.brain.block_cost(block)
        rise, need = without - with_it, c.settle_gain + c.settle_cost * added / 1000
        keep = rise > need
        if not keep and rise > need / 4 and not self.settling.get("연장"):     # 쓰이기 시작했지만 아직 모자라다: 한 번 더 지켜본다
            self.settling.update({"until": self.step + c.settle, "연장": True})
            self.events.append({"step": self.step, "why": "지켜봄", "what": "더 지켜봄", "block": block,
                                "한 일": f"블록 {block}을 빼 보니 오차가 {rise:+.3f} (남기는 기준 {need:.3f}): 쓰이기 시작해 {c.settle}번 더 지켜봄",
                                **self.brain.size()})
            return None
        st = self.settling                                      # 이 꼴이 이런 때에 남았는지를 경험으로 남긴다
        self.wire_log = (self.wire_log + [{"꼴": st.get("꼴", "뒤에 이음"), "까닭": st.get("까닭"), "깊이": st.get("깊이"),
                                           "남김": bool(keep), "누가": st.get("누가", "스스로")}])[-200:]
        if not keep:
            self.rejected = (self.rejected + [self.settling.get("꼴", "뒤에 이음")])[-3:]
            self.brain.remove_block(block)
            for p in self.probe:
                p[2] = None
        self.events.append({"step": self.step, "why": "지켜봄", "what": "블록 남김" if keep else "블록 지움", "block": block,
                            "한 일": f"블록 {block}을 빼 보니 오차가 {rise:+.3f} (남기는 기준 {need:.3f}): "
                                    + ("쓰이고 있어 남김" if keep else "쓰이지 않아 지움"), **self.brain.size()})
        self.settling = None
        return keep

    def _trial(self, cands):
        """복사본 시험: 뇌를 복사해 후보를 하나씩 붙이고, 같은 옛 경험으로 잠깐 배워 본 뒤,
        배우지 않은 옛 묶음을 얼마나 더 잘 맞히게 됐는지 견준다. (아무것도 붙이지 않은 복사본이 기준)
        점수 = 기준보다 줄어든 오차 - 늘어난 가중치의 비용.  가장 높은 후보와, 후보별 기록을 돌려준다."""
        c, n = self.cfg, len(self.vocab)
        tx, tw, _ = self._recall(c.trial_test)
        tw = tw.clamp(min=0)
        batches = [self._recall(c.batch + c.replay) for _ in range(c.trial_steps)]
        if len(self.fresh) >= 4 * c.batch:
            # 옛 기억은 이미 잘 맞혀서 무엇을 붙여도 차이가 나지 않는다. 최근에 새로 겪은 묶음을 둘로 갈라
            # 한쪽으로 배우고 다른 쪽(배우지 않은 것)으로 견준다: 새것을 더 잘 배우게 하는 부품이 이긴다.
            rows = torch.stack(self.fresh)[torch.randperm(len(self.fresh), device=self.device)]
            held, seen = rows[:len(rows) // 4][:c.trial_test], rows[len(rows) // 4:]
            tx, tw = torch.cat([tx, held]), torch.cat([tw, torch.ones(len(held), c.window, device=self.device)])
            batches = []
            for _ in range(c.trial_steps):
                rx, rw, _ = self._recall(c.replay or c.batch)
                new = seen[torch.randint(len(seen), (c.batch,), device=self.device)]
                batches.append((torch.cat([new, rx]), torch.cat([torch.ones(c.batch, c.window, device=self.device), rw]), None))
        size0, runs = self.brain.cost(), []
        for a in [None] + cands:
            twin = copy.deepcopy(self.brain)
            did = twin.apply(a, self.step) if a else "그대로"
            if did is None:
                continue
            opt = PlasticAdam(twin, c.lr)
            opt.restore(copy.deepcopy(self.opt.dump()))
            for x, w, _ in batches:
                opt.zero_grad()
                twin.loss_rows(x, n, w)[(w != 0).any(1)].mean().backward()
                opt.step()
            with torch.no_grad():
                runs.append((a, did, twin.loss_rows(tx, n, tw).mean().item(), twin.cost() - size0))
            del twin, opt
        base, best, top, report = runs[0][2], None, c.trial_margin, []
        for a, did, after, added in runs[1:]:
            gain = base - after
            score = gain - c.trial_cost * added / 1000
            report.append({"후보": did, "이득": round(gain, 4), "늘어난 가중치": added, "점수": round(score, 4)})
            if score > top:
                best, top = a, score
        for r, (a, *_) in zip(report, runs[1:]):
            r["뽑힘"] = a is best
        return best, report

    @torch.no_grad()
    def _prune(self):
        """안 쓰는 노드 정리: 오래됐는데 거의 쓰이지 않는 노드를 꺼 보고, 옛 글의 오차가 그대로면 지운다.
        지운 자리는 빈자리가 되어 나중에 다시 쓰인다."""
        c, old = self.cfg, self._old()
        if len(old) < 8:
            return
        rows, n = torch.stack([p[1] for p in old]), len(self.vocab)
        before = self.brain.loss_rows(rows, n).mean().item()
        cut = []
        for i, b in enumerate(self.brain.blocks):
            m = b.mlp
            on = m.alive.nonzero().squeeze(-1)
            spare = len(on) - self.brain.cfg.nodes_start
            if not b.alive or spare <= 0:
                continue
            worth = m.use[on] * m.w_out[on].norm(dim=1)             # 얼마나 켜지는가 x 켜졌을 때 얼마나 더하는가
            weak = on[((self.step - m.born[on]) >= c.prune_age) & (worth < c.prune_frac * worth.mean())][:spare]
            if len(weak):
                m.alive[weak] = False
                cut.append((i, weak))
        if not cut:
            return
        rise = self.brain.loss_rows(rows, n).mean().item() - before
        for i, weak in cut:
            self.brain.blocks[i].mlp.alive[weak] = True
            if rise <= c.prune_tol:
                for node in weak.tolist():
                    self.brain.prune_node(i, node)
        if rise <= c.prune_tol:
            self.events.append({"step": self.step, "why": "안 쓰임", "what": "정리", "block": None,
                                "한 일": "노드 " + ", ".join(f"블록 {i}에서 {len(w)}개" for i, w in cut) + " 지움",
                                **{k: v for k, v in self.brain.size().items()}})

    # ---- 재기 ----

    @torch.no_grad()
    def measure(self, tokens):
        """글(낱자 목록)에 대한 예측 오차(비트). 사전을 늘리지 않고, 배우지도 않는다."""
        w = self.cfg.window
        ids = torch.tensor(self.vocab.encode(tokens, grow=False), device=self.device)
        rows = torch.stack([ids[i:i + w + 1] for i in range(0, len(ids) - w - 1, w)])
        return self.brain.loss_bits(rows, len(self.vocab)).item()

    # ---- 저장과 이어 하기 ----

    def save(self, path):
        n = self.mem_n
        torch.save({
            "cfg": asdict(self.cfg), "brain_cfg": asdict(self.brain.cfg),
            "brain": self.brain.state_dict(),
            "blocks": [(b.alive, b.born) for b in self.brain.blocks],
            "settling": self.settling, "rejected": self.rejected, "wire_log": self.wire_log, "wires": self.brain.wires, "order": self.brain.order, "extras": self.brain.extra_specs, "trials": self.trials,
            "vocab": (self.vocab.tokens, self.vocab.born, self.vocab.seen),
            "opt": self.opt.dump(),
            "controller": {k: v for k, v in vars(self.controller).items() if k != "cfg"},
            "memory": (self.mem[:n].cpu(), self.mem_w[:n].cpu(), self.mem_talk[:n].cpu(), self.mem_seen),
            "memory_v": self.mem_v[:n].cpu(),
            "probe": self.probe, "probe_seen": self.probe_seen,
            "step": self.step, "ema": self.ema, "dev": self.dev, "events": self.events,
        }, path)

    @classmethod
    def load(cls, path, device="cpu"):
        d = torch.load(path, map_location=device, weights_only=False)
        life = cls(LifeConfig(**d["cfg"]), BrainConfig(**d["brain_cfg"]), device)
        life.saved_settings = set(d["cfg"])                     # 저장할 때 있던 설정 항목 (나중에 생긴 항목을 가려내려고)
        brain = life.brain
        for b, (alive, born) in zip(brain.blocks, d["blocks"]):
            b.alive, b.born = alive, born
        for spec in d.get("extras", []):                        # 다른 종류의 부품을 같은 모양으로 다시 만든다
            if spec.get("code"):                                # 발명된 부품은 적어 둔 코드로 다시 목록에 올린다
                from .invent import register
                register(spec["kind"], spec["code"])
            brain.add_part(spec["kind"], step=spec["born"], **spec["kw"])
        brain.extra_specs = d.get("extras", [])
        # 예전에 저장한 것에는 흐름의 순서가 없다: 켜진 블록을 번호 순서대로 둔다
        brain.order = [tuple(o) for o in d["order"]] if "order" in d else \
            [("기본", i) for i, b in enumerate(brain.blocks) if b.alive]
        brain.load_state_dict(d["brain"], strict=False)         # 예전 저장에는 느낌 예측 머리가 없다
        life.trials = d.get("trials", [])
        life.settling, life.rejected = d.get("settling"), d.get("rejected", [])
        brain.wires, life.wire_log = d.get("wires", {}), d.get("wire_log", [])
        v = life.vocab
        v.tokens, v.born, v.seen = d["vocab"]
        v.index = {t: i for i, t in enumerate(v.tokens)}
        life.opt.restore(d["opt"])
        vars(life.controller).update(d["controller"])
        mem, mem_w, mem_talk, life.mem_seen = d["memory"]
        life.mem_n = len(mem)
        if life.mem_n:
            size = max(1024, life.mem_n)
            life.mem = widen(mem.to(device), size)
            life.mem_w = widen(mem_w.to(device).to(torch.float16), size)
            life.mem_talk = widen(mem_talk.to(device), size)
            life.mem_v = torch.full((size,), float("nan"), device=device)
            if "memory_v" in d:
                life.mem_v[:life.mem_n] = d["memory_v"].to(device)
        life.probe, life.probe_seen = d["probe"], d["probe_seen"]
        life.step, life.ema, life.dev, life.events = d["step"], d["ema"], d["dev"], d["events"]
        return life
