"""언어 뇌: 자랄 수 있는 아주 작은 트랜스포머.

흐름:  번호 -> [임베딩] -> [블록: 주의 + MLP] x N -> [출력 머리] -> 다음 낱자 점수

자라는 방법:
  자리를 미리 만들어 두고 대부분 꺼 둔다(alive = False).
  성장은 꺼진 자리를 켜는 것이다. 새로 켠 부품은 '출력 가중치'가 0이라서
  켜는 순간에는 모델의 답이 바뀌지 않는다.
  자리가 다 차면 자리 자체를 두 배로 늘린다(expand). 값을 그대로 옮기므로 이때도 답이 바뀌지 않는다.

텐서 모양 표기:  B = 한 번에 넣는 글의 수, T = 글의 길이(낱자 수), W = 메모지 칸 수
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BrainConfig:
    vocab_max: int = 512      # 사전의 자리 수   (아래 *_max 는 '지금 잡아 둔 자리'이고, 차면 두 배로 늘어난다)
    width: int = 64           # 메모지 칸 수 (비전의 채널 수에 해당). 이번 단계에서는 고정
    context: int = 256        # 한 번에 볼 수 있는 낱자 수
    head_dim: int = 32        # 주의 머리 하나가 쓰는 칸 수
    heads_max: int = 8        # 블록당 주의 머리의 최대 수
    heads_start: int = 1
    nodes_max: int = 1024     # 블록당 MLP 노드의 최대 수
    nodes_start: int = 8
    blocks_max: int = 8       # 블록의 최대 수
    blocks_start: int = 1


def widen(t, n, fill=0.0):
    """텐서의 첫 번째 축을 n칸으로 늘린다. 앞쪽에는 원래 값을 그대로 두고, 새 칸은 fill로 채운다."""
    new = torch.full((n, *t.shape[1:]), fill, dtype=t.dtype, device=t.device)
    new[:t.shape[0]] = t
    return new


def _expand(module, n, params, buffers):
    """module 안의 가중치(params: 이름들)와 이름표(buffers: 이름 -> 새 칸의 값)의 자리를 n칸으로 늘린다."""
    for name in params:
        setattr(module, name, nn.Parameter(widen(getattr(module, name).data, n)))
    for name, fill in buffers.items():
        setattr(module, name, widen(getattr(module, name), n, fill))


class Norm(nn.Module):
    """정규화: 메모지에 적힌 숫자들의 크기를 일정하게 맞춘다."""

    def __init__(self, width):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.gain


class Attention(nn.Module):
    """주의: 지금 자리에서 앞의 낱자들을 돌아보고, 관련 있는 것의 정보를 모은다.

    머리(head) 하나가 '돌아보는 방식' 하나다. 머리끼리는 서로 독립이라 하나씩 켜고 끌 수 있다.
    """

    def __init__(self, cfg):
        super().__init__()
        H, W, D = cfg.heads_max, cfg.width, cfg.head_dim
        self.head_dim = D
        self.q = nn.Parameter(torch.randn(H, W, D) * W ** -0.5)   # 무엇을 찾는가
        self.k = nn.Parameter(torch.randn(H, W, D) * W ** -0.5)   # 나는 무엇인가
        self.v = nn.Parameter(torch.randn(H, W, D) * W ** -0.5)   # 무엇을 건네줄 것인가
        self.o = nn.Parameter(torch.zeros(H, D, W))               # 출력 가중치 (0으로 시작)
        # 가까운 낱자를 먼저 보는 성향: 거리가 멀수록 점수를 깎는다. 학습으로 바뀔 수 있다.
        tilt = -torch.log1p(torch.arange(cfg.context).float())
        self.near = nn.Parameter(tilt.repeat(H, 1))               # (머리, 거리)
        self.register_buffer("near_init", tilt.clone())
        pos = torch.arange(cfg.context)
        self.register_buffer("gap", (pos[:, None] - pos[None, :]).clamp(min=0))   # 두 자리의 거리
        self.register_buffer("future", pos[None, :] > pos[:, None])               # 미래 자리 표시
        # 머리마다 붙는 이름표
        self.register_buffer("alive", torch.zeros(H, dtype=torch.bool))    # 켜짐 여부
        self.register_buffer("born", torch.full((H,), -1))                 # 태어난 시점
        self.register_buffer("use", torch.zeros(H))                        # 쓰임새
        self.register_buffer("plastic", torch.ones(H))     # 고치는 세기 (1 = 자유롭게, 작을수록 보호)

    def forward(self, x):                                   # x: (B, T, W)
        on = self.alive.nonzero().squeeze(-1)               # 켜진 머리의 번호
        if on.numel() == 0:
            return torch.zeros_like(x)
        T = x.shape[1]
        q = torch.einsum("btw,hwd->bhtd", x, self.q[on])
        k = torch.einsum("btw,hwd->bhtd", x, self.k[on])
        v = torch.einsum("btw,hwd->bhtd", x, self.v[on])
        score = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)     # (B, 머리, T, T) 관련 점수
        score = score + self.near[on][:, self.gap[:T, :T]]             # 가까울수록 유리하게
        score = score.masked_fill(self.future[:T, :T], float("-inf"))  # 뒤의 낱자는 못 보게
        weight = score.softmax(-1)                                     # 점수 -> 비율
        out = torch.einsum("bhtd,hdw->bhtw", weight @ v, self.o[on])   # 머리별 결과
        with torch.no_grad():
            self.use[on] = 0.99 * self.use[on] + 0.01 * out.abs().mean((0, 2, 3))
        return out.sum(1)                                              # 머리들의 결과를 더함

    def expand(self, n):
        """머리의 자리를 n개로 늘린다. 새 자리는 꺼진 빈자리다."""
        _expand(self, n, ("q", "k", "v", "o", "near"),
                {"alive": False, "born": -1, "use": 0.0, "plastic": 1.0})

    @torch.no_grad()
    def grow(self, step=0, quiet=True, far=False):
        """꺼진 머리 하나를 켠다. quiet=True면 출력 가중치를 0으로 두어 답이 바뀌지 않는다.
        far=True면 '멀리 보는 머리': 가까운 낱자를 먼저 보는 성향 없이 시작한다."""
        off = (~self.alive).nonzero().squeeze(-1)
        if off.numel() == 0:
            return None
        h = off[0].item()
        for p in (self.q, self.k, self.v):
            p[h].normal_(0, p.shape[1] ** -0.5)
        self.o[h].zero_() if quiet else self.o[h].normal_(0, 0.02)
        self.near[h].zero_() if far else self.near[h].copy_(self.near_init)
        self.alive[h], self.born[h], self.use[h], self.plastic[h] = True, step, 0.0, 1.0
        return h


class MLP(nn.Module):
    """MLP: 노드 하나는 '이런 무늬가 보이면(w_in) 이것을 더한다(w_out)'는 규칙 하나다."""

    def __init__(self, cfg):
        super().__init__()
        N, W = cfg.nodes_max, cfg.width
        self.w_in = nn.Parameter(torch.randn(N, W) * W ** -0.5)   # 입력 가중치: 어떤 무늬를 찾는가
        self.b_in = nn.Parameter(torch.zeros(N))
        self.w_out = nn.Parameter(torch.zeros(N, W))              # 출력 가중치: 무엇을 더하는가
        self.register_buffer("alive", torch.zeros(N, dtype=torch.bool))
        self.register_buffer("born", torch.full((N,), -1))
        self.register_buffer("use", torch.zeros(N))
        self.register_buffer("plastic", torch.ones(N))     # 고치는 세기 (1 = 자유롭게, 작을수록 보호)

    def forward(self, x):                                   # x: (B, T, W)
        on = self.alive.nonzero().squeeze(-1)               # 켜진 노드의 번호
        if on.numel() == 0:
            return torch.zeros_like(x)
        h = F.gelu(x @ self.w_in[on].T + self.b_in[on])     # (B, T, 켜진 노드 수) 각 노드가 켜진 정도
        with torch.no_grad():
            self.use[on] = 0.99 * self.use[on] + 0.01 * h.abs().mean((0, 1))
        return h @ self.w_out[on]

    def expand(self, n):
        """노드의 자리를 n개로 늘린다. 새 자리는 꺼진 빈자리다."""
        _expand(self, n, ("w_in", "b_in", "w_out"),
                {"alive": False, "born": -1, "use": 0.0, "plastic": 1.0})

    @torch.no_grad()
    def grow(self, n=1, step=0, quiet=True):
        """꺼진 노드 n개를 켠다. 켠 노드의 번호를 돌려준다."""
        new = (~self.alive).nonzero().squeeze(-1)[:n]
        self.w_in[new] = torch.randn(len(new), self.w_in.shape[1], device=self.w_in.device) \
            * self.w_in.shape[1] ** -0.5
        self.b_in[new] = 0.0
        self.w_out[new] = 0.0 if quiet else torch.randn_like(self.w_out[new]) * 0.02
        self.alive[new], self.born[new], self.use[new], self.plastic[new] = True, step, 0.0, 1.0
        return new.tolist()

    @torch.no_grad()
    def prune(self, node):
        """노드 하나를 끄고 빈자리로 되돌린다."""
        self.w_out[node] = 0.0
        self.alive[node], self.born[node], self.use[node] = False, -1, 0.0


class ConvPart(nn.Module):
    """이웃 묶기: 바로 앞의 낱자 몇 개(kernel)를 한꺼번에 본다. 비전의 합성곱과 같다.
    낱자 몇 개가 모여 글자 하나가 되는 것처럼, 가까운 것끼리의 무늬를 잡는 데 알맞다."""
    kind = "이웃"

    def __init__(self, width, hidden=32, kernel=3):
        super().__init__()
        self.kernel = kernel
        self.norm = Norm(width)
        self.w = nn.Parameter(torch.randn(hidden, width, kernel) * (width * kernel) ** -0.5)
        self.b = nn.Parameter(torch.zeros(hidden))
        self.out = nn.Parameter(torch.zeros(hidden, width))          # 출력 가중치 (0으로 시작)

    def forward(self, x):                                            # x: (B, T, W)
        h = F.pad(self.norm(x).transpose(1, 2), (self.kernel - 1, 0))    # 앞쪽만 채워서 뒤의 낱자는 못 보게
        h = F.gelu(F.conv1d(h, self.w, self.b))                      # (B, hidden, T)
        return x + h.transpose(1, 2) @ self.out


class RangePart(nn.Module):
    """여러 범위 모으기: 최근 4개, 16개, 64개 낱자의 평균을 함께 본다. (YOLO의 SPPF와 같은 생각)
    '지금 어떤 글 안에 있는가' 같은 넓은 맥락을 싸게 요약한다."""
    kind = "범위"
    ranges = (4, 16, 64)

    def __init__(self, width, hidden=32):
        super().__init__()
        self.norm = Norm(width)
        self.w = nn.Parameter(torch.randn(hidden, width * len(self.ranges)) * (width * len(self.ranges)) ** -0.5)
        self.b = nn.Parameter(torch.zeros(hidden))
        self.out = nn.Parameter(torch.zeros(hidden, width))          # 출력 가중치 (0으로 시작)

    def forward(self, x):                                            # x: (B, T, W)
        h = self.norm(x)
        T = h.shape[1]
        total = F.pad(h.cumsum(1), (0, 0, 1, 0))                     # total[t] = 처음부터 t-1번째까지의 합
        pos = torch.arange(1, T + 1, device=x.device)
        views = []
        for r in self.ranges:
            start = (pos - r).clamp(min=0)
            views.append((total[:, pos] - total[:, start]) / (pos - start)[None, :, None])   # 최근 r개의 평균
        return x + F.gelu(torch.cat(views, -1) @ self.w.T + self.b) @ self.out


PARTS = {"이웃": ConvPart, "범위": RangePart}


class Block(nn.Module):
    """블록: 주의로 정보를 모으고, MLP로 가공한다. 둘 다 메모지에 결과를 '더한다'."""

    def __init__(self, cfg):
        super().__init__()
        self.norm1, self.attn = Norm(cfg.width), Attention(cfg)
        self.norm2, self.mlp = Norm(cfg.width), MLP(cfg)
        self.alive = False
        self.born = -1
        self.tracing = False        # True면 중간값을 남긴다 (신호 측정용)
        self.trace = None

    def forward(self, x):
        a_in = self.norm1(x)                # 주의가 읽는 메모지
        x = x + self.attn(a_in)
        m_in = self.norm2(x)                # MLP가 읽는 메모지
        y = x + self.mlp(m_in)
        if self.tracing:                    # 각 지점에 오차 신호(기울기)가 얼마나 몰리는지 보려고 남김
            x.retain_grad()
            y.retain_grad()
            self.trace = (a_in, x, m_in, y)
        return y


class Brain(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg = cfg or BrainConfig()
        self.embed = nn.Parameter(torch.randn(cfg.vocab_max, cfg.width) * 0.1)   # 낱자별 메모지
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.blocks_max))
        self.norm = Norm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.vocab_max)                          # 출력 머리
        nn.init.normal_(self.head.weight, 0, 0.02)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("tok_plastic", torch.ones(cfg.vocab_max))   # 낱자별 고치는 세기
        self.register_buffer("core_plastic", torch.ones(()))             # 정규화 등 공용 부분
        self.feel = nn.Linear(cfg.width, 1)                              # 느낌 예측: 곧 좋은 반응이 올 것인가
        nn.init.zeros_(self.feel.weight)
        nn.init.zeros_(self.feel.bias)
        self.extras = nn.ModuleList()       # 기본 블록 말고 다른 종류의 부품들 (이웃 묶기, 여러 범위 모으기)
        self.extra_specs = []               #   각 부품을 다시 만들 때 필요한 정보
        self.order = []                     # 메모지가 지나가는 순서: ("기본", 블록 번호) 또는 ("부품", 부품 번호)
        # 얽힌 연결: 부품 -> 그 부품이 읽는 곳들. 적혀 있지 않은 부품은 바로 앞까지의 메모지를 읽는다(한 줄로 이어짐).
        # 읽는 곳은 "입력"(낱자 메모지) 또는 다른 부품(그 부품까지 지난 메모지). 여럿이면 평균을 읽는다.
        # 어디를 읽든 결과는 지금의 메모지에 더한다. 그래서 갈래가 나뉘었다가 다시 합쳐진다.
        self.wires = {}
        for _ in range(cfg.blocks_start):
            self.grow_block(quiet=False)

    def forward(self, ids, n_known):
        """ids: (B, T) 낱자 번호. n_known: 사전에 지금 들어 있는 낱자 수.
        돌려주는 것: (B, T, n_known) 각 자리에서 본 '다음 낱자'의 점수."""
        return self.head(self.think(ids))[..., :n_known]    # 아직 모르는 낱자의 칸은 잘라 냄

    def think(self, ids):
        """낱자 번호 -> 모든 부품을 지나고 난 메모지 (B, T, W)."""
        x = self.embed[ids]
        need = {s for srcs in self.wires.values() for s in srcs}
        seen = {"입력": x} if "입력" in need else {}
        for entry in self.order:
            kind, i = entry
            part = self.blocks[i] if kind == "기본" else self.extras[i]
            srcs = [seen[s] for s in self.wires.get(entry, ()) if s in seen]
            if srcs:                                            # 다른 곳을 읽고, 달라진 만큼을 지금의 메모지에 더한다
                read = srcs[0] if len(srcs) == 1 else torch.stack(srcs).mean(0)
                x = x + (part(read) - read)
            else:
                x = part(x)
            if entry in need:
                seen[entry] = x
        return self.norm(x)

    def flow(self):
        """흐름을 글로 적는다. 예: 블록0 → 블록1 → 블록2(블록0을 읽음)"""
        name = lambda e: "입력" if e == "입력" else ("블록" if e[0] == "기본" else "부품") + str(e[1])
        return " → ".join(name(e) + (f"({', '.join(name(s) for s in self.wires[e])}을 읽음)" if e in self.wires else "")
                          for e in self.order)

    def loss_rows(self, ids, n_known, weight=None, feel=False):
        """글 한 줄(행)마다의 예측 오차. 낱자 하나를 맞히는 데 평균 몇 비트가 부족했는지.
        weight: (B, T-1). 0인 자리는 오차에 넣지 않는다 (예: 자기가 한 말).
                음수면 '그 낱자를 덜 내놓도록' 고친다 (나쁜 평가를 받은 자기 말).
        feel  : True면 (오차, 마지막 자리에서의 느낌 예측)을 함께 돌려준다."""
        h = self.think(ids[:, :-1])                         # 마지막 낱자 뒤에는 정답이 없다
        target = ids[:, 1:]                                 # 정답은 한 칸 뒤의 낱자
        nats = F.cross_entropy(self.head(h)[..., :n_known].transpose(1, 2), target, reduction="none")   # (B, T-1)
        if weight is None:
            loss = nats.mean(1) / math.log(2)
        else:
            nats = torch.where(weight < 0, nats.clamp(max=4.0), nats)   # 밀어내기는 어느 정도까지만
            loss = (nats * weight).sum(1) / (weight != 0).sum(1).clamp(min=1) / math.log(2)
        return (loss, self.feel(h[:, -1]).squeeze(-1)) if feel else loss

    @torch.no_grad()
    def feeling(self, ids):
        """이 흐름 끝에서 예측하는 느낌 (-1 ~ +1 쯤). ids: 번호 목록."""
        x = torch.tensor([ids[-self.cfg.context:]], device=self.embed.device)
        return self.feel(self.think(x)[:, -1]).item()

    def loss_bits(self, ids, n_known):
        """전체 평균 예측 오차(비트)."""
        return self.loss_rows(ids, n_known).mean()

    # ---- 보호: 단위(노드, 머리, 낱자)마다 '고치는 세기'를 따로 둔다 ----

    def unit_groups(self, n_known):
        """보호와 성장의 단위들. (종류, 블록 번호, 고치는 세기, 켜짐 여부, 그 단위의 가중치들)"""
        known = torch.zeros_like(self.tok_plastic, dtype=torch.bool)
        known[:n_known] = True
        groups = [("낱자", None, self.tok_plastic, known, [self.embed, self.head.weight, self.head.bias])]
        for i, b in enumerate(self.blocks):
            if b.alive:
                m, a = b.mlp, b.attn
                groups.append(("노드", i, m.plastic, m.alive, [m.w_in, m.b_in, m.w_out]))
                groups.append(("머리", i, a.plastic, a.alive, [a.q, a.k, a.v, a.o, a.near]))
        return groups

    def param_scales(self):
        """가중치마다 '고치는 세기'를 짝지어 돌려준다. 배우기(PlasticAdam)가 사용한다."""
        s = {id(self.embed): self.tok_plastic[:, None],
             id(self.head.weight): self.tok_plastic[:, None],
             id(self.head.bias): self.tok_plastic,
             id(self.norm.gain): self.core_plastic}
        for b in self.blocks:
            a, m = b.attn, b.mlp
            for p in (a.q, a.k, a.v, a.o):
                s[id(p)] = a.plastic[:, None, None]
            s[id(a.near)] = a.plastic[:, None]
            s[id(m.w_in)] = m.plastic[:, None]
            s[id(m.b_in)] = m.plastic
            s[id(m.w_out)] = m.plastic[:, None]
            s[id(b.norm1.gain)] = s[id(b.norm2.gain)] = self.core_plastic
        for p in list(self.extras.parameters()) + list(self.feel.parameters()):
            s[id(p)] = self.core_plastic
        return s

    @torch.no_grad()
    def speak(self, ids, n_known, length=100, temperature=1.0, stop_id=None):
        """말하기: 확률에 따라 낱자를 하나씩 뽑아 이어 붙인다. ids: 지금까지의 번호 목록."""
        ids = list(ids)
        said = []
        device = self.embed.device
        for _ in range(length):
            ctx = torch.tensor([ids[-self.cfg.context:]], device=device)
            prob = (self(ctx, n_known)[0, -1] / temperature).softmax(-1)
            nxt = torch.multinomial(prob, 1).item()
            if nxt == stop_id:                              # 상대 차례 표시가 나오면 말을 끝냄
                break
            ids.append(nxt)
            said.append(nxt)
        return said

    # ---- 자리 늘리기: 자리가 다 차면 두 배로 늘린다. 값을 그대로 옮기므로 답은 바뀌지 않는다 ----

    @torch.no_grad()
    def expand_nodes(self):
        self.cfg.nodes_max *= 2
        for b in self.blocks:
            b.mlp.expand(self.cfg.nodes_max)

    @torch.no_grad()
    def expand_heads(self):
        self.cfg.heads_max *= 2
        for b in self.blocks:
            b.attn.expand(self.cfg.heads_max)

    @torch.no_grad()
    def expand_blocks(self):
        self.cfg.blocks_max *= 2
        while len(self.blocks) < self.cfg.blocks_max:
            self.blocks.append(Block(self.cfg).to(self.embed.device))

    @torch.no_grad()
    def expand_vocab(self, n_known):
        """사전이 자리보다 커지면 낱자의 자리(임베딩과 출력 머리)를 늘린다."""
        while self.cfg.vocab_max < n_known:
            old = self.cfg.vocab_max
            self.cfg.vocab_max *= 2
            _expand(self, self.cfg.vocab_max, ("embed",), {"tok_plastic": 1.0})
            _expand(self.head, self.cfg.vocab_max, ("weight", "bias"), {})
            self.embed[old:].normal_(0, 0.1)
            self.head.weight[old:].normal_(0, 0.02)
            self.head.out_features = self.cfg.vocab_max

    # ---- 성장 스위치 ----

    def grow_nodes(self, block=0, n=1, step=0, quiet=True):
        while int((~self.blocks[block].mlp.alive).sum()) < n:
            self.expand_nodes()
        return self.blocks[block].mlp.grow(n, step, quiet)

    def grow_head(self, block=0, step=0, quiet=True, far=False):
        if self.blocks[block].attn.alive.all():
            self.expand_heads()
        return self.blocks[block].attn.grow(step, quiet, far)

    def _place(self, entry, where, at=None, src=None):
        """새 부품을 흐름의 맨 앞(입력 쪽)이나 맨 뒤(출력 쪽), 또는 at번째 자리에 둔다. src: 읽을 곳들(없으면 바로 앞).
        어디에 두고 어디를 읽어도 켜는 순간 답은 같다 (새 부품은 0을 더하며 시작한다)."""
        if at is not None:
            self.order.insert(max(0, min(len(self.order), int(at))), entry)
        else:
            self.order.insert(0, entry) if where == "앞" else self.order.append(entry)
        src = [tuple(s) if s != "입력" else s for s in (src or [])][:3]
        if src:
            self.wires[entry] = src

    @torch.no_grad()
    def add_part(self, kind, where="뒤", step=0, **kw):
        """기본 블록이 아닌 다른 종류의 부품을 하나 붙인다. kind: "이웃" 또는 "범위"."""
        part = PARTS[kind](self.cfg.width, **kw).to(self.embed.device)
        self.extras.append(part)
        self.extra_specs.append({"kind": kind, "kw": kw, "born": step})
        if getattr(PARTS[kind], "code", None):                  # 발명된 부품은 코드를 함께 적어 둔다 (다시 켤 때 필요)
            self.extra_specs[-1]["code"] = PARTS[kind].code
        self._place(("부품", len(self.extras) - 1), where)
        return len(self.extras) - 1

    def apply(self, action, step=0):
        """성장 동작 하나를 실행한다. 조절기나 에이전트가 낸 값은 여기서 안전한 범위로 맞춘다.
        action: {"what": "노드"|"머리"|"블록"|"이웃"|"범위", ...}.  실행한 내용을 글로 돌려준다(못 하면 None).
                {"what": "묶음", "steps": [동작, ...]} 은 여러 부품을 한 묶음으로 함께 붙인다."""
        what = action.get("what")
        if what == "묶음":
            done = [self.apply(a, step) for a in action.get("steps", [])[:3] if a.get("what") != "묶음"]
            return " + ".join(d for d in done if d) or None
        alive = [i for i, b in enumerate(self.blocks) if b.alive]
        block = action.get("block", alive[0])
        where = "앞" if action.get("where") == "앞" else "뒤"
        hidden = int(min(256, max(8, action.get("hidden") or 32)))
        if what == "노드" and block in alive:
            n = int(min(256, max(1, action.get("n") or 8)))
            self.grow_nodes(block, n, step)
            return f"블록 {block}에 노드 {n}개"
        if what == "머리" and block in alive:
            far = bool(action.get("far"))
            self.grow_head(block, step, far=far)
            return f"블록 {block}에 {'멀리 보는' if far else '가까이 보는'} 머리"
        if what == "블록":
            i = self.grow_block(step, where=where, at=action.get("at"), src=action.get("src"))
            nodes = int(min(1024, max(self.cfg.nodes_start, action.get("nodes") or 0)))    # 처음부터 넉넉하게 켤 수도 있다
            heads = int(min(8, max(self.cfg.heads_start, action.get("heads") or 0)))
            if nodes > self.cfg.nodes_start:
                self.grow_nodes(i, nodes - self.cfg.nodes_start, step)
            for _ in range(heads - self.cfg.heads_start):
                self.grow_head(i, step)
            return f"기본 블록 ({where})" + (f" 노드 {nodes}개, 머리 {heads}개" if action.get("nodes") or action.get("heads") else "")
        if what == "이웃":
            kernel = int(min(9, max(2, action.get("kernel") or 3)))
            self.add_part("이웃", where, step, hidden=hidden, kernel=kernel)
            return f"이웃 묶기 부품 (낱자 {kernel}개씩, 노드 {hidden}개, {where})"
        if what == "범위":
            self.add_part("범위", where, step, hidden=hidden)
            return f"여러 범위 모으기 부품 (노드 {hidden}개, {where})"
        if what in PARTS:                                       # 에이전트가 발명한 부품
            self.add_part(what, where, step)
            return f"발명된 부품 '{what}' ({where})"
        return None

    def cost(self):
        """지금 켜져 있는 가중치의 수. 성장의 비용을 따질 때 쓴다."""
        W, D = self.cfg.width, self.cfg.head_dim
        n = sum(p.numel() for p in self.extras.parameters())
        for b in self.blocks:
            if b.alive:
                n += int(b.mlp.alive.sum()) * (2 * W + 1) + int(b.attn.alive.sum()) * 4 * W * D
        return n

    def grow_block(self, step=0, quiet=True, where="뒤", at=None, src=None):
        """꺼진 블록 하나를 켠다. 안의 머리와 노드는 시작 개수만큼 켠다."""
        if all(b.alive for b in self.blocks):
            self.expand_blocks()
        for i, block in enumerate(self.blocks):
            if not block.alive:
                block.alive, block.born = True, step
                self._place(("기본", i), where, at, src)
                for _ in range(self.cfg.heads_start):
                    block.attn.grow(step, quiet)
                block.mlp.grow(self.cfg.nodes_start, step, quiet)
                return i
        return None

    @torch.no_grad()
    def remove_block(self, i):
        """블록 하나를 끄고 빈자리로 되돌린다. (흐름에서 빼고, 안의 머리와 노드도 모두 끈다)"""
        b = self.blocks[i]
        self.order = [e for e in self.order if e != ("기본", i)]
        self.wires.pop(("기본", i), None)                        # 이 블록을 읽던 부품들은 바로 앞을 읽게 된다
        self.wires = {e: left for e, srcs in self.wires.items() if (left := [s for s in srcs if s != ("기본", i)])}
        b.alive, b.born = False, -1
        b.mlp.w_out.zero_()
        b.attn.o.zero_()
        for part in (b.mlp, b.attn):
            part.alive[:], part.born[:], part.use[:] = False, -1, 0.0

    def block_cost(self, i):
        """블록 하나에 켜져 있는 가중치의 수."""
        b, W, D = self.blocks[i], self.cfg.width, self.cfg.head_dim
        return int(b.mlp.alive.sum()) * (2 * W + 1) + int(b.attn.alive.sum()) * 4 * W * D

    def prune_node(self, block, node):
        self.blocks[block].mlp.prune(node)

    def size(self):
        """지금 켜져 있는 것의 수."""
        on = [b for b in self.blocks if b.alive]
        return {
            "블록": len(on),
            "머리": [int(b.attn.alive.sum()) for b in on],
            "노드": [int(b.mlp.alive.sum()) for b in on],
            "부품": [s["kind"] for s in self.extra_specs],
        }
