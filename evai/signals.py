"""신호: 성장과 보호를 판단하는 데 쓰는 측정값. 조절기의 '눈'에 해당한다.

재는 것
  충돌   : 단위마다, 새 글이 요구하는 수정 방향과 옛 글이 요구하는 방향이 얼마나 반대인가
  중요도 : 단위마다, 옛 글을 맞히는 데 그 단위가 얼마나 쓰이는가
  요구   : 블록마다, '여기에 새 노드(머리)가 있으면 오차를 얼마나 줄일 수 있는가'

(단위 = MLP 노드, 주의 머리, 낱자)
"""

import torch


def _flat(tensors):
    """단위별로 한 줄씩 펼친다. (단위 수, 그 단위의 가중치 수)"""
    return torch.cat([t.reshape(t.shape[0], -1) for t in tensors], dim=1)


def _grads(brain, rows, n_known, groups, trace=False):
    """rows를 맞히려면 각 단위를 어느 방향으로 고쳐야 하는지(기울기)를 구한다."""
    for p in brain.parameters():
        p.grad = None
    for b in brain.blocks:
        b.tracing = trace and b.alive
    brain.loss_bits(rows, n_known).backward()
    return [_flat([p.grad if p.grad is not None else torch.zeros_like(p) for p in params]).clone()
            for *_, params in groups]


def _top(seen, wanted):
    """새 단위가 seen을 보고 wanted 방향으로 값을 더할 수 있다면, 낼 수 있는 가장 큰 효과.
    seen, wanted: (B, T, W).  두 값의 관계를 담은 표에서 가장 강한 방향의 세기를 잰다.
    보는 값의 크기로 나누어, 노드와 머리처럼 보는 것이 다른 단위끼리도 같은 기준으로 견줄 수 있게 한다."""
    table = torch.einsum("btw,btv->wv", seen, wanted)
    return (torch.linalg.matrix_norm(table, ord=2) / (seen.norm() + 1e-12)).item()


def _pressure(brain):
    """블록마다 새 노드와 새 머리가 낼 수 있는 효과. 클수록 그곳에 요구가 몰려 있다."""
    node, head = {}, {}
    for i, b in enumerate(brain.blocks):
        if not (b.alive and b.trace):
            continue
        a_in, after_attn, m_in, after_mlp = b.trace
        T = a_in.shape[1]
        a = b.attn
        look = a.near_init[a.gap[:T, :T]].masked_fill(a.future[:T, :T], float("-inf")).softmax(-1)
        node[i] = _top(m_in.detach(), after_mlp.grad)                  # 새 노드는 그 자리의 메모지를 본다
        head[i] = _top(look @ a_in.detach(), after_attn.grad)          # 새 머리는 앞 낱자들을 모아서 본다
    return {"노드": node, "머리": head}


def measure(brain, new_rows, old_rows, n_known):
    """새 글 묶음과 옛 글 묶음으로 신호를 잰다. old_rows가 없으면 요구만 잰다."""
    groups = brain.unit_groups(n_known)
    g_new = _grads(brain, new_rows, n_known, groups, trace=True)
    out = {"요구": _pressure(brain), "단위": []}
    for b in brain.blocks:
        b.tracing, b.trace = False, None

    if old_rows is not None:
        g_old = _grads(brain, old_rows, n_known, groups)
        for (kind, block, plastic, alive, params), gn, go in zip(groups, g_new, g_old):
            cos = (gn * go).sum(1) / (gn.norm(dim=1) * go.norm(dim=1) + 1e-12)
            conflict = torch.relu(-cos)                                # 방향이 반대일수록 큼 (0~1)
            importance = (_flat([p.detach() for p in params]) * go).abs().sum(1)
            out["단위"].append((kind, block, plastic, alive, conflict, importance))
    for p in brain.parameters():
        p.grad = None
    return out


@torch.no_grad()
def apply_protection(units, k):
    """옛 글에 중요하면서 새 글과 충돌하는 단위일수록 '고치는 세기'를 낮춘다.

    세기 = 1 / (1 + k × 충돌 × 상대 중요도).   k가 클수록 강하게 보호한다.
    """
    for kind, block, plastic, alive, conflict, importance in units:
        if not alive.any():
            continue
        risk = conflict * importance / (importance[alive].max() + 1e-12)
        target = 1.0 / (1.0 + k * risk)
        plastic[alive] = 0.5 * plastic[alive] + 0.5 * target[alive]    # 급하게 바뀌지 않게 절반씩
