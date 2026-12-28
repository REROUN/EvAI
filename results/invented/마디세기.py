# 아이가 대답 첫머리에서 초성을 빠뜨립니다(ㅜㄹ←물, ㅣㅂ←집, ㅓㅁ마←엄마). 말차례의 시작이나 음절 안에서 지금이 초성·중성·종성 중 어느 자리인지를 놓치는 것으로 보입니다. 이 부품은 8개의 문지기가 '표지'(말 시작, 모음 등)를 스스로 배워 고르고, 각 문지기마다 가장 최근 표지에서 몇 낱자가 지났는지(거리)와 표지가 있었는지(존재), 그 표지 자리에 있던 값을 꺼내 줍니다. 평균이나 합성곱과 달리 '마지막 사건 이후'를 세는 계산이라 자리 감각을 줍니다.
# 자리: 앞 | 복사본 시험에서의 이득: -0.086, -0.092 (뽑히지 않음)
class Part(nn.Module):
    hidden = 48

    def __init__(self, width):
        super().__init__()
        self.gate = nn.Linear(width, 8)
        self.val = nn.Linear(width, 32)

    def forward(self, x):
        B, T, W = x.shape
        g = torch.sigmoid(self.gate(x)).clamp(1e-4, 1 - 1e-4)
        L = torch.cumsum(torch.log1p(-g), dim=1)
        Lt = L.transpose(1, 2)
        diff = Lt.unsqueeze(3) - Lt.unsqueeze(2)
        idx = torch.arange(T, device=x.device)
        rel = (idx.view(T, 1) - idx.view(1, T)).float()
        causal = rel >= 0
        diff = torch.where(causal, diff, torch.full_like(diff, -1e4))
        A = torch.exp(diff.clamp(max=0.0)) * g.transpose(1, 2).unsqueeze(2)
        A = A * causal.float()
        v = self.val(x).view(B, T, 8, 4)
        read = torch.einsum('bnts,bsnd->btnd', A, v).reshape(B, T, 32)
        dist = (A * rel.clamp(min=0)).sum(-1).transpose(1, 2)
        mass = A.sum(-1).transpose(1, 2)
        return torch.cat([read, torch.log1p(dist), mass], dim=-1)
