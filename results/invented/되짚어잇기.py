# 아이는 양육자가 방금 한 말(엄마, 물, 집)을 따라 하면서도 첫 낱자를 빠뜨리거나 틀립니다. 앞서 나온 말을 정확히 되짚어 이어 쓰는 힘이 모자라 보입니다. 이 부품은 지금 낱자(머리 하나는 직전 낱자까지 함께)를 앞 문맥의 낱자들과 같은 투영의 코사인 유사도로 맞춰 보고, 가장 비슷했던 자리 바로 다음에 왔던 낱자의 값을 꺼내 줍니다. 질의와 열쇠가 같은 가중치를 써서 처음부터 '같은 낱자 찾기'가 되므로 30번 안에 효과가 드러날 수 있고, 맞는 곳이 없으면 빈 자리를 보아 0을 내놓으며 출력은 -1~1로 눌려 있습니다.
# 자리: 앞 | 복사본 시험에서의 이득: -0.023, -0.030 (뽑히지 않음)
class Part(nn.Module):
    hidden = 32

    def __init__(self, width):
        super().__init__()
        self.heads = 2
        self.d = 16
        self.proj = nn.Linear(width, self.heads * self.d, bias=False)
        self.val = nn.Linear(width, self.heads * self.d)
        self.temp = nn.Parameter(torch.full((self.heads,), 6.0))
        self.mix = nn.Parameter(torch.tensor([0.0, 1.0]))
        self.null = nn.Parameter(torch.full((self.heads,), 2.0))
        self.rec = nn.Parameter(torch.full((self.heads,), 0.3))

    def forward(self, x):
        B, T, W = x.shape
        H, d = self.heads, self.d
        p = F.normalize(self.proj(x).view(B, T, H, d), dim=-1).transpose(1, 2)
        p1 = F.pad(p, (0, 0, 1, 0))[:, :, :T]
        p2 = F.pad(p, (0, 0, 2, 0))[:, :, :T]
        s1 = p @ p1.transpose(-1, -2)
        s2 = p1 @ p2.transpose(-1, -2)
        s = s1 + self.mix.view(1, H, 1, 1) * s2
        s = s * self.temp.view(1, H, 1, 1)
        idx = torch.arange(T, device=x.device, dtype=x.dtype)
        dist = idx.view(T, 1) - idx.view(1, T)
        s = s - self.rec.view(1, H, 1, 1) * dist / 16.0
        mask = idx.view(1, T) >= idx.view(T, 1)
        s = s.masked_fill(mask, float('-inf'))
        nul = self.null.view(1, H, 1, 1).expand(B, H, T, 1)
        a = torch.softmax(torch.cat([s, nul], -1), -1)[..., :T]
        v = torch.tanh(self.val(x)).view(B, T, H, d).transpose(1, 2)
        h = a @ v
        return h.transpose(1, 2).reshape(B, T, H * d)
