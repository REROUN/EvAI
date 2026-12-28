"""조절기: 신호를 보고 '얼마나 보호할지, 언제 어디에 자랄지'를 정하는 자리.

이 자리는 갈아 끼울 수 있다. decide(신호) -> 결정 을 구현하면 된다.
  RuleController : 사람이 정한 규칙 (기준선)
  (다음 단계)    : Claude 에이전트, 강화학습으로 배운 조절기

신호(dict):  step, scheduled, ema, rise, surprised, 요구, 자리, 크기, 블록별
결정(dict):  protect_k, why, grow(None 또는 성장 후보 목록. 앞에 있을수록 규칙이 더 권하는 것)

성장 후보 하나는 Brain.apply가 받는 동작이다. 예: {"what": "노드", "block": 0}
후보가 여럿이면 삶(Life)이 복사본에 하나씩 붙여 잠깐 배워 보고 가장 나은 것을 고른다.
"""

STRUCTURES = [{"what": "이웃", "where": "앞"}, {"what": "범위", "where": "뒤"}, {"what": "블록", "where": "뒤"}]


class RuleController:
    def __init__(self, cfg):
        self.cfg = cfg
        self.history = []                   # 정기 점검 때마다의 오차
        self.last_grow = -10 ** 9           # 마지막으로 자란 시점
        self.wait = cfg.patience            # 다음 '막힘' 성장까지 기다릴 점검 수
        self.pending = None                 # 지난 성장이 효과가 있었는지 보려고 적어 둔 오차
        self.misses = 0                     # 자랐는데 효과가 없었던 횟수(연속)
        self.backoff = 1                    # 제동: 자라도 효과가 없으면 다음 성장까지 더 오래 기다린다
        self.turn = 0                       # 구조 후보(이웃, 범위, 블록)를 돌아가며 내놓기 위한 순번

    def decide(self, s):
        c, step = self.cfg, s["step"]
        if s["surprised"]:
            self.wait = c.patience          # 새로운 종류의 경험이 오면 기다림을 처음으로 되돌림
        judge = c.patience * c.check_every  # 자란 뒤 이만큼 지나야 효과를 판정한다
        if s["scheduled"]:
            self.history = (self.history + [s["ema"]])[-c.patience - 1:]
            if self.pending is not None and step - self.last_grow >= judge:
                if self.pending - s["ema"] >= c.min_gain:           # 자란 뒤 오차가 줄었다
                    self.wait, self.misses = c.patience, 0
                    self.backoff = max(1, self.backoff // 2)
                else:                                               # 효과가 없었다 -> 더 오래 기다림
                    self.wait, self.misses = min(self.wait * 2, c.patience * 32), self.misses + 1
                    self.backoff = min(self.backoff * 2, 1024)
                self.pending = None

        since, h, why = step - self.last_grow, self.history, None
        # 제동을 켜면: 지난 성장의 효과를 판정하기 전에는 다시 자라지 않고,
        #              효과가 없었으면, 그리고 이미 클수록, 다음 성장까지 더 많은 경험이 필요하다
        size = max(1.0, s["크기"] / c.brake_size) if c.brake else 1
        hold = self.backoff * size
        ready = not (c.brake and self.pending is not None)
        if not ready:
            pass
        elif s["surprised"] and since >= c.cooldown_new * hold:
            why = "새로움"                   # 처음 보는 종류의 글 -> 새 자리를 연다
        elif s["rise"] > c.forget_margin and since >= c.cooldown * hold:
            why = "잊음"                     # 옛것의 오차가 오르고 있다
        elif (s["scheduled"] and len(h) > c.patience and h[-c.patience - 1] - h[-1] < c.min_gain
              and since >= self.wait * c.check_every * size):
            why = "막힘"                     # 새것이 더 배워지지 않는다

        grow = None
        if why:
            grow = self._candidates(s, why)
            self.last_grow, self.pending = step, s["ema"]
        return {"protect_k": c.protect_k, "grow": grow, "why": why}

    def _candidates(self, s, why):
        """성장 후보들. 요구가 몰린 곳의 노드와 머리, 그리고 다른 종류의 부품 둘."""
        sizes = s.get("블록별", {})

        def score(kind, i, v):
            # 같은 요구라면 아직 작은 쪽을 먼저 키운다 (한 블록의 노드만 불어나는 것을 막는다)
            heads, nodes = sizes.get(i, (1, 8))
            return v / (heads if kind == "머리" else max(1.0, nodes / 8)) ** 0.5

        nodes = max((score("노드", i, v), i) for i, v in s["요구"]["노드"].items())
        heads = max((score("머리", i, v), i) for i, v in s["요구"]["머리"].items())
        node = {"what": "노드", "block": nodes[1]}
        head = {"what": "머리", "block": heads[1], "far": sizes.get(heads[1], (1, 8))[0] % 2 == 1}
        first = [node, head] if nodes[0] >= heads[0] else [head, node]
        extra = [dict(STRUCTURES[(self.turn + k) % 3]) for k in range(2)]
        self.turn += 1
        if why == "막힘" and self.misses >= 2:                      # 노드와 머리를 늘려도 소용없었다
            self.misses = 0
            block = {"what": "블록", "where": "뒤"}
            return [block] + first + [e for e in extra if e["what"] != "블록"]
        return first + extra
