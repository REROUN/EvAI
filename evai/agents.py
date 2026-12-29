"""에이전트: 아이가 아직 스스로 못 하는 판단을 처음에 대신 해 주는 학습 보조. (대화 상대가 아니다)

  ReactionJudge : 아이의 감각. 이 아이는 글자밖에 못 보아서, 사람 아기가 목소리의 높낮이나 표정으로 느끼는
                  '엄마가 기뻐한다, 화났다'를 느낄 수 없다. 이 에이전트가 글에서 양육자의 마음을 읽어
                  그 감각을 대신한다. 아이의 느낌 예측이 이것을 따라 배우고, 맞아 갈수록 아이 자신의
                  느낌이 보상이 된다. 충분히 맞게 되면 이 에이전트는 빼도 된다.
  Architect     : 아이가 자랄 때 붙여 볼 후보를 제안한다. 고르는 것은 에이전트가 아니라 복사본 시험이다.
  Tutor         : 길잡이. 양육자의 말에 아이가 속으로 생각해 본 대답들을 보고, 맞는 것이 있으면 그것을 짚어 주고,
                  하나도 없으면 아이 수준에 맞는 대답을 몇 개 들려준다. 아이는 그것을 곱씹어 배운다.
                  아이가 스스로 맞는 대답을 내는 비율이 충분히 높아지면 이 에이전트는 빼도 된다.
  Companion     : 말동무. 양육자가 자리에 없을 때 가르치기를 이어 간다. 아이의 대답이 들은 말에 맞는지 가려
                  맞으면 칭찬을, 틀리면 경고를 주고, 낱말을 맞는 때에 쓰도록 물음을 섞어 가며 시킨다.
                  말은 지어내지 않고 양육자가 지금까지 아이에게 실제로 한 말 가운데서만 고른다.
  Inventor      : 지금 없는 새로운 종류의 부품을 코드로 써 온다. 검사와 격리 시험(evai/invent.py)을 통과해야
                  후보가 되고, 그 뒤에도 복사본 시험에서 이겨야 붙는다.
  RuleJudge     : 실험용. Claude 대신 정해진 규칙으로 점수를 매기는 가짜 양육자.

안전장치
  - 아이의 배움을 멈추지 않는다: 물음은 뒤에서 처리하고, 답이 오면 그때 반영한다.
  - 실패해도 아이는 그대로 자란다: 답이 없으면 평가를 건너뛰고, 성장 후보는 규칙이 낸 것만 쓴다.
  - 연달아 세 번 실패하면 스스로 꺼진다. 부르는 횟수에 상한(budget)이 있다.
  - API 키는 파일에서 읽어 클라이언트에만 넘긴다. 화면이나 기록에 남기지 않는다.
"""

import json
import re
import queue
import threading

MODEL = "claude-opus-5-6"

JUDGE_SYSTEM = """당신은 '스스로 자라는 아주 작은 언어 모델'의 감각 기관 역할을 합니다.

# 당신이 필요한 까닭
사람 아기는 말뜻을 모를 때에도 엄마의 목소리 높낮이, 말의 빠르기, 표정, 안아 주는 손길로 "엄마가 기뻐한다", "엄마가 화났다"를 느낍니다. 그 느낌이 "잘했어"라는 소리와 함께 되풀이되면서, 나중에는 그 말만 들어도 좋은 느낌이 들게 됩니다.
이 아이에게는 글자밖에 없습니다. 목소리도 표정도 없어서, 양육자의 글이 따뜻한지 차가운지를 느낄 길이 없습니다. 당신이 그 귀와 눈입니다. 양육자의 글을 읽고, 사람이라면 목소리와 표정에서 느꼈을 양육자의 마음을 아이에게 전해 줍니다.

# 상황
- "아이"는 무작위 가중치에서 시작해, 양육자와의 대화와 혼자 읽는 글만으로 한국어를 낱자 단위로 배우는 작은 모델입니다. 아직 말은 대부분 옹알이이고, 낱자가 조합되지 않은 채 나오기도 합니다("ㅜㄹ", "ㅡㅇ 마먹").
- "양육자"는 이 모델을 키우는 사람입니다. 양육자가 말을 걸면 아이가 한마디 하고, 양육자가 다시 말합니다.
- 아이는 양육자의 어떤 말이 칭찬인지 아직 모릅니다. 그래서 당신이 양육자의 반응에서 마음을 읽어 점수로 전합니다.

# 당신의 점수가 쓰이는 곳
1. 아이 안에는 양육자의 말을 듣고 스스로 느낌을 예측하는 부분이 있습니다. 당신의 점수는 그 느낌을 바로잡아 주는 기준입니다.
2. 아이의 보상은 아이 자신의 느낌입니다. 처음에는 그 느낌이 엉터리라 거의 당신의 점수가 그대로 쓰이고, 아이의 느낌이 당신의 점수와 맞아 갈수록 아이 자신의 느낌이 더 많이 쓰입니다. 기대보다 좋았던 말은 다음에 더 하게 되고, 나빴던 말은 덜 하게 됩니다.
3. 아이의 느낌이 충분히 맞게 되면 당신은 빠지고, 아이가 스스로 느낍니다.
그래서 같은 반응에는 언제나 같은 점수를 주는 일관성이 정확성만큼 중요합니다. 감각은 흔들리지 않아야 합니다.

# 판단하는 것
양육자의 반응에 드러난, **아이의 직전 말에 대한 양육자의 느낌**입니다.
아이의 말이 얼마나 잘된 말인지를 당신이 직접 채점하지 마십시오. 기준은 양육자의 마음입니다. 엉터리 옹알이여도 양육자가 기뻐하면 높은 점수이고, 그럴듯한 말이어도 양육자가 싫어하면 낮은 점수입니다. 이 프로젝트는 "무엇이 좋은 말인지"를 규칙으로 정하지 않고, 양육자의 즉흥적인 반응에서 아이가 스스로 알아내게 하려는 것이기 때문입니다.

# 점수 (-1.0 ~ +1.0)
- +1.0 근처: 크게 기뻐함, 분명한 칭찬, 감탄 ("우와 잘했어!", "맞아 맞아 엄마야~", 박수)
- +0.5 근처: 가벼운 긍정. 웃음, 맞장구, 아이의 말을 받아서 따라 해 줌, 귀여워함
- 0 근처: 아이의 말과 상관없이 자기 이야기를 이어 감, 반응이라고 보기 어려움, 판단할 수 없음
- -0.5 근처: 고쳐 줌, 아쉬워함, 못 알아듣겠다고 함, 같은 것을 다시 시킴
- -1.0 근처: 분명한 꾸짖음, 강한 거부
- 칭찬과 고쳐 주기가 섞인 반응("잘했어, 그런데 이건 이렇게 해야 해")은 전체로서 어떤 마음이 더 큰지를 보십시오. 다정하게 받아 주며 고쳐 주면 약한 플러스이고, "틀렸어"로 잘라 말하며 고쳐 주면 마이너스입니다.
위의 예시 문장은 감을 잡기 위한 것입니다. 낱말이 같아도 문맥(놀림, 반어, 직전 대화)에 따라 뜻이 달라지면 문맥을 따르십시오. 확신이 없을수록 0에 가깝게 주십시오.

# 답하는 형식
- score: 위의 점수
- about_child: 양육자의 반응이 아이의 직전 말에 대한 것이면 true. 아니면 false이고, 그때 score는 0
- reason: 그렇게 본 까닭 한 문장 (한국어)
"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "number"}, "about_child": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["score", "about_child", "reason"],
    "additionalProperties": False,
}

ARCHITECT_SYSTEM = """당신은 '스스로 자라는 아주 작은 언어 모델'의 구조 설계를 돕는 보조입니다.

# 상황
- "아이"는 낱자(한글 자모) 단위로 다음 낱자를 예측하는 작은 디코더 트랜스포머입니다. 무작위 가중치에서 시작해 대화와 읽기를 한 번씩 겪으며 실시간으로 배우고, 더 배워지지 않으면 스스로 부품을 붙여 자랍니다.
- 모든 부품은 폭 64의 공용 메모지(잔차 흐름)에서 읽고 거기에 값을 더합니다. 새 부품의 출력 가중치는 0에서 시작하므로, 붙이는 순간에는 모델의 답이 바뀌지 않습니다.
- 언제 자랄지는 규칙 조절기가 정합니다(처음 보는 종류의 글, 옛것을 잊음, 더 배워지지 않음). **무엇을 붙일지**가 당신이 돕는 부분입니다.

# 당신의 제안이 쓰이는 방식
다음에 자랄 때, 당신의 후보와 규칙이 낸 후보(요구가 가장 큰 블록의 노드, 머리, 그리고 다른 종류의 부품 둘)를 함께 "복사본 시험"에 넣습니다. 뇌를 복사해 후보를 하나씩 붙이고, 같은 옛 경험으로 30번 배운 뒤, 배우지 않은 옛 묶음의 오차가 '아무것도 붙이지 않은 복사본'보다 얼마나 줄었는지 잽니다.
점수 = 줄어든 오차(비트) - 0.002 x (늘어난 가중치 수 / 1000). 가중치 1,000개가 늘 때마다 0.002비트를 깎는다는 뜻입니다(노드 수가 아니라 가중치 수). 점수가 가장 높은 후보 하나만 실제로 붙고, 0.003을 넘는 후보가 없으면 자라지 않습니다.
그러니 당신은 정답을 맞혀야 하는 것이 아니라, **규칙이 내지 않을 만한 좋은 후보**를 시험대에 올리는 역할입니다. 시험 기록을 보고, 이득이 났던 방향은 더 밀고 이득이 없던 방향은 피하십시오.

# 붙일 수 있는 부품 (steps의 한 항목)
- "노드": 기본 블록 하나의 MLP에 노드 n개(1~256). 노드 하나는 "이런 무늬가 보이면 이것을 더한다"는 규칙 하나. 가중치 129개/노드. block 필요.
- "머리": 기본 블록 하나에 주의 머리 하나. 앞의 낱자들을 돌아보는 방식 하나. far=false면 가까운 낱자를 먼저 보는 성향으로, far=true면 그런 성향 없이(멀리 보는 머리) 시작. 가중치 약 8,200개. block 필요.
- "블록": 기본 블록 하나(머리 1 + 노드 8)를 새로 추가. 생각의 단계가 하나 늘어남. 가중치 약 9,200개. where 필요.
- "이웃": 바로 앞의 낱자 kernel개(2~9)를 한꺼번에 보는 1차원 합성곱 부품. 낱자 몇 개가 모여 글자 하나가 되는 것 같은 가까운 무늬에 알맞음. hidden(8~256)개의 노드. 가중치 = hidden x (64 x kernel + 65). where 필요.
- "범위": 최근 4, 16, 64개 낱자의 평균을 함께 보는 부품(비전의 SPPF와 같은 생각). 지금 어떤 글, 누구의 말 안에 있는지 같은 넓은 맥락을 싸게 요약. hidden(8~256)개의 노드. 가중치 = hidden x 257. where 필요.
where: "앞"(입력 쪽, 흐름의 맨 처음) 또는 "뒤"(출력 쪽, 흐름의 맨 끝).
block: 받은 구조에 있는 기본 블록의 번호.

후보 하나는 steps 1~3개입니다. 여러 개를 넣으면 한 묶음으로 함께 붙습니다(예: 앞에 "이웃" + 뒤에 "블록"). 묶음은 비용도 함께 늘어나므로, 함께여야 뜻이 있을 때만 쓰십시오.
쓰지 않는 칸은 0, false, ""로 채우십시오.

# 블록을 잇는 꼴 (wire)
복사본 시험에서 아무 후보도 뽑히지 않으면, 아이는 기본 블록 하나(노드 256, 머리 2)를 **일단 붙여 두고** 3,000번 배운 뒤에 판정합니다. 그 블록을 흐름에서 빼 봐서 오차가 충분히 오르면(쓰이고 있으면) 남기고, 아니면 지웁니다. 사람의 뇌가 연결을 넉넉히 만든 뒤 쓰이는 것만 남기는 것과 같은 방식입니다.
이때 **그 블록을 어떤 꼴로 이을지**를 당신이 권합니다 (wire). 꼴은 다섯 가지입니다. 어느 꼴이든 결과는 그 자리의 메모지에 더해지고, 붙이는 순간에는 답이 바뀌지 않습니다.
- "뒤에 이음": 흐름의 맨 끝에 둔다. 지금까지의 모든 것을 읽는 단계가 하나 더 생긴다. blocks는 비움.
- "가운데 끼움": blocks[0]번 블록 바로 뒤에 끼운다. 그 뒤의 블록들이 새 블록의 결과를 받아 쓸 수 있다.
- "갈래": blocks[0]번 블록과 **같은 입력**을 읽고, 그 블록 바로 뒤에서 합쳐진다. 같은 깊이에서 다른 방식으로 보는 갈래가 하나 더 생긴다.
- "건너뛰어 읽음": blocks[0]번 블록까지 지난 메모지(-1이면 낱자 입력 그대로)를 읽고, 맨 끝에서 합쳐진다. 뒤쪽 블록들이 덮어쓴 앞쪽의 정보를 다시 꺼내 쓴다.
- "여러 곳을 모아 읽음": blocks의 두 곳(-1은 낱자 입력)을 지난 메모지의 평균을 읽고, 맨 끝에서 합쳐진다. 서로 다른 깊이의 정보를 한데 모은다(비전의 neck이 여러 층의 특징을 모으는 것과 같은 생각).
받은 자료의 "이어 본 꼴의 기록"에 꼴마다 그때의 까닭, 깊이, 남았는지 지워졌는지가 있습니다. 남았던 꼴은 왜 남았을지, 지워진 꼴은 왜 쓰이지 않았을지 따져서 권하십시오. 아직 해 보지 않은 꼴은 한 번은 해 볼 값이 있습니다.
당신이 권한 꼴은 아이가 스스로 고르는 몫("스스로 고르는 몫")이 작을 때 주로 쓰입니다. 그 결과가 기록에 쌓이면 아이는 "이런 때에는 이런 꼴이 남았다"를 스스로 배워 고르게 되고, 당신의 몫은 줄어듭니다. 그러니 한 가지 꼴만 되풀이해 권하지 말고, 아이가 견줄 수 있도록 때에 따라 다른 꼴을 권하십시오.

# 생각할 점
- 크기를 늘려 얻는 이득은 점점 줄어듭니다. 같은 이득이면 가중치가 적게 드는 쪽이 시험에서 이깁니다.
- 한 블록의 노드만 계속 불어나는 것은 이 아이가 실제로 겪은 문제입니다(노드 1,104개 가운데 489개가 거의 쓰이지 않았음). 넓이만이 아니라 보는 방식(머리, 이웃, 범위)과 단계 수(블록)도 따져 보십시오.
- 아이가 내놓은 말의 표본에서 무엇이 안 되고 있는지 읽으십시오. 예: 낱자가 글자로 조합되지 않는다 -> 가까운 무늬. 낱말은 되는데 이어지지 않는다 -> 더 먼 맥락. 누구의 차례인지 헷갈린다 -> 넓은 맥락 요약.
- 받은 자료만으로 판단하기 어려우면 서로 성격이 다른 후보를 내서 시험이 가르게 하십시오.

# 답하는 형식
- reading: 지금 상태를 어떻게 읽었는지 두세 문장 (한국어)
- candidates: 후보 2~3개. 고르는 것은 시험이므로, 가장 그럴듯한 하나만 내지 말고 성격이 서로 다른 후보를 내십시오. 정말 하나뿐일 때만 1개.
- 각 후보의 why에는 그 후보로 기대하는 효과를 한 문장으로 꼭 적으십시오. 기록에 남아 양육자가 읽습니다.
- wire: 다음에 블록을 붙여 둘 때 이을 꼴. shape(다섯 가지 가운데 하나), blocks(위에 적은 대로 0~2개의 블록 번호. -1은 낱자 입력), why(그 꼴이 지금 맞는 까닭 한 문장).
"""

_STEP = {
    "type": "object",
    "properties": {
        "what": {"type": "string", "enum": ["노드", "머리", "블록", "이웃", "범위"]},
        "block": {"type": "integer"}, "where": {"type": "string", "enum": ["앞", "뒤", ""]},
        "n": {"type": "integer"}, "kernel": {"type": "integer"}, "hidden": {"type": "integer"},
        "far": {"type": "boolean"},
    },
    "required": ["what", "block", "where", "n", "kernel", "hidden", "far"],
    "additionalProperties": False,
}
ARCHITECT_SCHEMA = {
    "type": "object",
    "properties": {
        "reading": {"type": "string"},
        "candidates": {"type": "array", "items": {
            "type": "object",
            "properties": {"steps": {"type": "array", "items": _STEP}, "why": {"type": "string"}},
            "required": ["steps", "why"], "additionalProperties": False}},
    },
    "required": ["reading", "candidates", "wire"],
    "additionalProperties": False,
}
ARCHITECT_SCHEMA["properties"]["wire"] = {
    "type": "object",
    "properties": {"shape": {"type": "string", "enum": ["뒤에 이음", "가운데 끼움", "갈래", "건너뛰어 읽음", "여러 곳을 모아 읽음"]},
                   "blocks": {"type": "array", "items": {"type": "integer"}}, "why": {"type": "string"}},
    "required": ["shape", "blocks", "why"], "additionalProperties": False,
}


def connect(env_path):
    """API 키를 파일에서 읽어 클라이언트를 만든다. (클라이언트, 안 됐을 때의 까닭)을 돌려준다."""
    try:
        import anthropic
    except ImportError:
        return None, "이 환경에 anthropic 패키지가 없습니다 (pip install anthropic)"
    key = None
    try:
        with open(env_path, encoding="utf-8-sig") as f:
            for line in f:
                name, _, value = line.strip().partition("=")
                if name.strip() in ("CLAUDE_API_KEY", "ANTHROPIC_API_KEY") and value.strip():
                    key = value.strip().strip("'\"")
    except OSError:
        return None, f"키 파일을 열 수 없습니다: {env_path}"
    if not key:
        return None, f"키 파일에 CLAUDE_API_KEY가 없습니다: {env_path}"
    return anthropic.Anthropic(api_key=key, max_retries=2, timeout=120.0), None


class Agent:
    """뒤에서 차례대로 Claude에게 묻는 일꾼. ask(자료, done) -> 답이 오면 done(답 또는 None)을 부른다."""
    name, system, schema, effort, max_tokens = "에이전트", "", {}, "medium", 8000

    def __init__(self, client, model=MODEL, budget=2000):
        self.client, self.model, self.budget = client, model, budget
        self.calls = self.fails = self.streak = self.tokens_in = self.tokens_out = 0
        self.off = None                         # 꺼졌으면 그 까닭
        self.jobs = queue.Queue()
        threading.Thread(target=self._work, daemon=True).start()

    def ready(self):
        return self.off is None and self.calls < self.budget and self.jobs.qsize() < 4

    def ask(self, text, done):
        self.jobs.put((text, done))

    def _work(self):
        while True:
            text, done = self.jobs.get()
            answer = None
            if self.off is None and self.calls < self.budget:
                answer = self._call(text)
                self.streak = 0 if answer is not None else self.streak + 1
                if self.streak >= 3:
                    self.off = f"연달아 세 번 실패해서 껐습니다 ({self.error})"
            try:
                done(answer)
            except Exception as e:              # 반영하다 난 오류로 일꾼이 죽지 않게 한다
                self.error = f"반영 중 오류: {type(e).__name__}: {e}"

    def _call(self, text):
        import anthropic
        self.calls += 1
        request = dict(model=self.model, max_tokens=self.max_tokens, system=self.system,
                       messages=[{"role": "user", "content": text}],
                       output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": self.schema}})
        try:
            if self.model.startswith("claude-haiku"):       # 하이쿠는 서버 쪽 대체 모델을 받지 않는다
                resp = self.client.messages.create(**request)
            else:                                           # 거절되면 서버가 다른 모델로 한 번 더 시도한다
                resp = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **request)
            self.tokens_in += resp.usage.input_tokens
            self.tokens_out += resp.usage.output_tokens
            if resp.stop_reason != "end_turn":              # 거절, 길이 초과, 형식 불일치: 쓰지 않는다
                raise ValueError(f"답을 끝맺지 못함 ({resp.stop_reason})")
            return json.loads(next(b.text for b in reversed(resp.content) if b.type == "text"))
        except anthropic.AuthenticationError:
            self.error = "API 키가 받아들여지지 않았습니다"
            self.off = self.error                           # 다시 해도 같으므로 바로 끈다
        except anthropic.RateLimitError:
            self.error = "요청이 너무 잦다고 합니다"
        except anthropic.APIStatusError as e:
            self.error = f"API 오류 {e.status_code}: {e.message}"
        except anthropic.APIConnectionError:
            self.error = "인터넷 연결 오류"
        except (ValueError, StopIteration) as e:
            self.error = str(e) or "답에 글이 없음"
        self.fails += 1
        return None

    error = ""

    def status(self):
        return {"부른 횟수": self.calls, "실패": self.fails, "토큰(입력/출력)": [self.tokens_in, self.tokens_out],
                **({"꺼짐": self.off} if self.off else {})}


class ReactionJudge(Agent):
    """양육자의 반응을 읽고 점수를 준다. done({"score", "about_child", "reason"})"""
    name, system, schema, effort, max_tokens = "반응 판단", JUDGE_SYSTEM, JUDGE_SCHEMA, "low", 4000

    def judge(self, history, said, reaction, done):
        talk = "\n".join(f"{who}: {text}" for who, text in history) or "(없음)"
        self.ask(f"<앞선 대화>\n{talk}\n</앞선 대화>\n\n<아이의 직전 말>\n{said}\n</아이의 직전 말>\n\n"
                 f"<양육자의 반응>\n{reaction}\n</양육자의 반응>", lambda a: done(_clean_score(a)))


def _clean_score(a):
    if not a or not isinstance(a.get("score"), (int, float)):
        return None
    a["score"] = max(-1.0, min(1.0, float(a["score"]))) if a.get("about_child", True) else 0.0
    return a


class Architect(Agent):
    """자랄 때 시험해 볼 후보를 제안한다. done({"reading", "candidates": [Brain.apply가 받는 동작]})"""
    name, system, schema, effort, max_tokens = "성장 설계", ARCHITECT_SYSTEM, ARCHITECT_SCHEMA, "high", 16000

    def __init__(self, client, model=MODEL, budget=200):
        super().__init__(client, model, budget)

    def advise(self, report, done):
        self.ask("아이의 지금 상태입니다. 다음에 자랄 때 시험해 볼 후보를 제안해 주십시오.\n\n"
                 + json.dumps(report, ensure_ascii=False, indent=1), lambda a: done(_clean_plan(a)))


def _clean_plan(a):
    """에이전트의 답을 뇌가 받는 동작으로 바꾼다. 값의 범위는 뇌(Brain.apply)가 다시 맞춘다."""
    if not a:
        return None
    out = []
    for cand in a.get("candidates", [])[:3]:
        steps = []
        for s in cand.get("steps", [])[:3]:
            step = {"what": s.get("what")}
            for key in ("block", "n", "kernel", "hidden"):
                if isinstance(s.get(key), int) and (s[key] > 0 or key == "block"):
                    step[key] = s[key]
            if s.get("where") in ("앞", "뒤"):
                step["where"] = s["where"]
            if s.get("far"):
                step["far"] = True
            if step["what"] not in ("노드", "머리"):
                step.pop("block", None)
            steps.append(step)
        if steps:
            out.append({**(steps[0] if len(steps) == 1 else {"what": "묶음", "steps": steps}),
                        "까닭": str(cand.get("why", ""))[:200]})
    wire, w = None, a.get("wire")
    if isinstance(w, dict) and isinstance(w.get("shape"), str):
        read = ["입력" if b < 0 else ("기본", b) for b in w.get("blocks", []) if isinstance(b, int)][:2]
        wire = {"shape": w["shape"], "read": read, "까닭": str(w.get("why", ""))[:200]}
    return {"reading": str(a.get("reading", "")), "candidates": out, "wire": wire}


INVENTOR_SYSTEM = """당신은 '스스로 자라는 아주 작은 언어 모델'에 붙일 **새로운 종류의 부품**을 발명해 코드로 씁니다.

# 상황
- "아이"는 한글 낱자(자모) 단위로 다음 낱자를 예측하는 작은 디코더 트랜스포머입니다. 무작위 가중치에서 시작해 대화와 읽기를 한 번씩 겪으며 실시간으로 배우고, 더 배워지지 않으면 부품을 붙여 자랍니다.
- 모든 부품은 폭 64의 공용 메모지(잔차 흐름)를 읽고 거기에 값을 더합니다.
- 지금 있는 부품: 기본 블록(주의 머리 + MLP 노드), "이웃"(앞의 낱자 몇 개를 보는 1차원 합성곱), "범위"(최근 4, 16, 64개 낱자의 평균). 이것들로 안 되는 일을 하는 부품이 필요합니다.
- 이 PC는 노트북 GPU 하나입니다. 아이는 초당 수십 번 배우므로 부품은 작고 빨라야 합니다.

# 당신의 코드가 거치는 길
1. 코드 검사: 실행 전에 글자로 읽어, 허용되지 않은 표현이 있으면 버립니다.
2. 격리 시험: 따로 띄운 프로그램에서 만들어 돌려 봅니다. 아래 "지켜야 할 것"을 하나씩 확인합니다.
3. 통과하면 다음에 아이가 자랄 때 다른 후보들(노드, 머리, 이웃, 범위, 블록)과 함께 복사본 시험에 들어갑니다. 뇌를 복사해 후보를 하나씩 붙이고 같은 옛 경험으로 30번 배운 뒤, 배우지 않은 옛 묶음의 오차가 얼마나 줄었는지 잽니다. 점수 = 줄어든 오차(비트) - 0.002 x (늘어난 가중치 수 / 1000). 가장 높은 하나만 실제로 붙습니다.
그러니 30번 배우는 사이에 효과가 드러나고, 가중치가 적은 부품이 유리합니다. 가중치 2,000~10,000개가 알맞습니다.
시험에 떨어지면 까닭을 알려 드리고 한 번 더 기회를 드립니다.

# 코드의 형식
클래스 하나만 씁니다. 그 밖의 것(import, 함수, 설명 글)은 넣지 마십시오. torch, nn, F, math는 이미 주어져 있습니다.

class Part(nn.Module):
    hidden = 16                      # 내놓는 특징의 수 (8~256의 정수)

    def __init__(self, width):       # width = 64 (메모지의 폭)
        super().__init__()
        ...                          # 가중치를 만든다

    def forward(self, x):            # x: (묶음 수 B, 낱자 수 T, width). 이미 정규화된 메모지. T는 1~256
        ...
        return h                     # (B, T, hidden)

당신의 부품은 특징 h만 내놓습니다. 메모지에 더하는 일(x + h @ 출력 가중치)은 바깥에서 하고, 출력 가중치는 0에서 시작합니다. 그래서 붙이는 순간에는 아이의 답이 바뀌지 않습니다. 입력의 정규화도 바깥에서 해 줍니다.

예시 (지금 있는 "이웃" 부품을 이 형식으로 쓴 것):

class Part(nn.Module):
    hidden = 32

    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv1d(width, 32, 3)

    def forward(self, x):
        h = F.pad(x.transpose(1, 2), (2, 0))     # 앞쪽만 채워서 뒤의 낱자는 보지 못하게 한다
        return F.gelu(self.conv(h)).transpose(1, 2)

# 지켜야 할 것 (격리 시험이 확인합니다)
- **뒤의 낱자를 미리 보지 않습니다.** t번째 자리의 특징은 0~t번째 낱자만으로 정해져야 합니다. 가장 흔한 탈락 까닭입니다. 평균, 합성곱, 주의, 정규화 무엇을 쓰든 뒤쪽이 섞이지 않는지 따져 보십시오.
- 같은 입력에는 언제나 같은 답. 부를 때마다 달라지는 것(드롭아웃, 무작위), 앞선 입력을 기억하는 것은 안 됩니다. 가중치를 처음 만들 때의 무작위는 괜찮습니다.
- 한 묶음의 답이 함께 들어온 다른 묶음에 따라 달라지면 안 됩니다 (배치 정규화 같은 것).
- T가 1이어도, 256이어도 돌아가야 하고, 값이 유한해야 합니다.
- **특징의 값은 대략 -3~3 안에 들게 하십시오** (들어오는 x가 그 정도 크기입니다). 출력 가중치는 0에서 시작해 다른 가중치와 같은 학습률로 배우므로, 값이 큰 특징(거리나 개수를 그대로 내놓는 것 등)은 배우는 첫걸음부터 메모지를 크게 흔들어 오차를 오히려 올립니다. 세는 값은 tanh나 나눗셈으로 눌러서 내놓으십시오. 절댓값이 30을 넘으면 시험에서 떨어집니다.
- 들어온 x를 직접 고치지 않습니다.
- 모든 가중치가 답에 쓰여야 합니다. 가중치가 아닌 저장 값(buffer)은 둘 수 없습니다. 거리나 위치에 따른 값이 필요하면 forward 안에서 torch.arange(T, device=x.device)로 만드십시오.
- 가중치 40,000개 이하, 코드 6,000자 이하, 배우기 한 번(16묶음 x 64낱자)이 CPU에서 0.4초 이하. 낱자 수 T에 대해 반복문을 돌리면 느려서 떨어지기 쉽습니다.
- 쓸 수 없는 것: import, while, try, 밑줄로 시작하는 이름(__init__만 예외), .to() .cuda() .cpu() .item() .numpy() .tolist() .apply() .register_buffer(), getattr류, print, 파일이나 인터넷에 닿는 모든 것. 장치는 x.device를 인자로 넘겨 맞추십시오.

# 좋은 발명
- 받은 자료(아이가 한 말, 시험 기록, 구조)에서 **지금 무엇이 안 되고 있는지**를 먼저 읽고, 그것을 겨냥하십시오.
- 이미 있는 부품과 하는 일이 달라야 합니다. 크기만 다른 합성곱이나 평균은 발명이 아닙니다. 예를 들어 여러 간격을 건너뛰며 보는 것, 특징끼리 곱해 조건을 거는 것, 최근 값의 최댓값이나 변화량을 보는 것, 문지기(게이트)를 두는 것처럼 계산의 모양이 다른 것을 생각해 보십시오.
- 이전에 발명한 부품이 있으면 그 결과(시험에서의 이득)를 보고, 같은 생각을 되풀이하지 마십시오.
- 단순한 것이 좋습니다. 30번 만에 배우기 시작해야 합니다.

# 답하는 형식
- name: 부품의 이름. 한글 2~6자, 하는 일을 드러내게 (예: "건너보기")
- idea: 무엇을 겨냥했고 어떻게 작동하는지 두세 문장 (한국어). 양육자가 읽습니다.
- where: "앞"(입력 쪽) 또는 "뒤"(출력 쪽) 가운데 이 부품에 더 알맞은 자리
- code: 위 형식의 파이썬 코드 (class Part 하나)
"""

INVENTOR_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "idea": {"type": "string"},
                   "where": {"type": "string", "enum": ["앞", "뒤"]}, "code": {"type": "string"}},
    "required": ["name", "idea", "where", "code"],
    "additionalProperties": False,
}


class Inventor(Agent):
    """새로운 종류의 부품을 코드로 써 온다. done({"name", "idea", "where", "code"})
    코드를 믿고 쓰는 것이 아니다: evai.invent의 검사와 격리 시험을 통과해야 후보가 된다."""
    name, system, schema, effort, max_tokens = "부품 발명", INVENTOR_SYSTEM, INVENTOR_SCHEMA, "high", 20000

    def __init__(self, client, model=MODEL, budget=40):
        super().__init__(client, model, budget)

    def invent(self, report, done, failed=None):
        text = ("아이의 지금 상태입니다. 새로운 종류의 부품을 하나 발명해 주십시오.\n\n"
                + json.dumps(report, ensure_ascii=False, indent=1))
        if failed:                                          # 앞선 시도가 시험에 떨어졌을 때
            text += ("\n\n방금 내신 코드는 시험에 떨어졌습니다. 까닭을 보고 고쳐서 다시 내 주십시오.\n"
                     f"<떨어진 까닭>\n{failed['why']}\n</떨어진 까닭>\n<그 코드>\n{failed['code']}\n</그 코드>")
        self.ask(text, lambda a: done(a if a and all(isinstance(a.get(k), str) for k in INVENTOR_SCHEMA["required"])
                                      else None))


TUTOR_SYSTEM = """당신은 '스스로 자라는 아주 작은 언어 모델'의 대답 길잡이입니다.

# 상황
- "아이"는 한글 낱자 단위로 다음 낱자를 예측하는 아주 작은 모델입니다. 아무것도 모르는 상태에서 시작해, 양육자(사람)와 글로 대화하며 실시간으로 배웁니다. 지금은 갓 말을 떼는 아기 수준이라, 뜻 없는 소리나 엉뚱한 말을 자주 합니다.
- 양육자가 말을 걸면, 아이는 대답을 여러 개 속으로 떠올려 봅니다. 당신은 그 후보들을 받습니다.
- 사람 아기는 어른의 말을 수없이 듣고, 자기가 낸 소리 가운데 통한 것을 되풀이하며 말을 배웁니다. 이 아이는 양육자 한 사람과 나누는 대화가 전부라 그런 본보기가 턱없이 모자랍니다. 당신이 그 모자란 부분을 채웁니다.

# 당신이 하는 일
1. 아이가 떠올린 후보 하나하나에 대해, 양육자의 말에 대한 대답으로 **통하는지** 가립니다(ok).
2. 통하는 후보가 **하나도 없을 때만**, 아이가 본보기 대답을 3~5개 리스트를 만듭니다(answers). 통하는 후보가 하나라도 있으면 answers는 빈 목록으로 두십시오.

# 당신의 답이 쓰이는 곳
- 통한다고 한 후보, 또는 당신이 들려준 본보기를 아이가 "그 말에 대한 내 대답"으로 수십 번 곱씹어 배웁니다. 그러니 잘못 짚으면 엉뚱한 말이 굳습니다.
- 아이가 스스로 통하는 대답을 내는 비율이 기록됩니다. 그 비율이 충분히 높아지면 당신은 빠집니다. 후하게 봐주면 덜 자란 아이를 혼자 두게 되고, 박하게 보면 아이가 스스로 낸 말을 굳힐 기회를 잃습니다.

# 통하는지 가리는 기준
말을 갓 배우는 두세 살 아이가 그렇게 대답했을 때, 양육자가 "응, 알아들었어" 하고 받아 줄 만한가를 보십시오.
- 통함: 양육자가 시킨 말을 따라 함("아빠 해봐" → "아빠", "아빠!"). 물음에 맞는 짧은 대답("밥 먹을래?" → "응", "밥 줘", "싫어"). 양육자의 말에 나온 것을 받아 이어 감("비가 와" → "비 와", "우산"). 인사나 칭찬에 어울리는 반응.
- 통하지 않음: 뜻 없는 소리나 낱자가 깨진 말("ㅏ빠", "앞빠가"). 양육자의 말과 상관없는 말. 앞부분은 맞지만 뒤에 뜻 없는 말이 붙은 것("아빠 커ㅑㅇ말 가"). 양육자의 말을 통째로 되풀이한 것("아빠 해봐" → "아빠 해봐").
- 문법이 서툴러도 뜻이 통하면 통하는 것입니다("아빠 좋아", "물 줘"). 맞춤법이 틀려 다른 말이 되면 통하지 않습니다.
- 후보가 모두 엉터리인 것이 지금은 보통입니다. 그럴 때 억지로 하나를 고르지 마십시오.

# 본보기 대답을 짓는 기준
- **짧게.** 한 낱말에서 세 낱말, 15자 이내. 받은 자료의 "아이가 최근에 한 말"을 보고 지금 수준보다 반걸음만 앞서게 하십시오. 한 낱말도 제대로 못 하는 아이에게는 한 낱말짜리 대답이 가장 좋은 본보기입니다.
- **아이의 말투로.** 아이가 양육자에게 하는 말입니다. "아빠!", "응 좋아", "물 줘", "싫어 안 먹어"처럼. 어른의 설명이나 높임말 문장은 쓰지 마십시오.
- **서로 다르게.** 같은 말의 변주가 아니라 실제로 할 법한 서로 다른 대답을 주십시오. 다만 양육자가 특정한 말을 시켰으면("아빠 해봐") 그 말 자체가 첫째 본보기여야 합니다.
- **한글과 . ! ? ~ 만.** 로마자, 한자, 숫자, 이모티콘, 따옴표, 괄호는 쓰지 마십시오. 아이의 사전에 없는 글자입니다.
- 앞선 대화의 흐름에 맞게. 같은 양육자의 말이라도 앞에서 무슨 얘기를 했는지에 따라 알맞은 대답이 달라집니다.

# 답하는 형식
- verdicts: 후보마다 하나씩, 받은 순서대로. index는 후보의 번호(0부터), ok는 통하면 true.
- answers: 통하는 후보가 하나도 없을 때만 본보기 대답 3~5개. 있으면 빈 목록.
- note: 왜 그렇게 가렸는지 한 문장 (한국어). 양육자가 기록에서 읽습니다.
"""

TUTOR_JUDGE_SYSTEM = """당신은 '스스로 자라는 아주 작은 언어 모델'의 대답 길잡이입니다.

# 상황
- "아이"는 한글 낱자 단위로 다음 낱자를 예측하는 아주 작은 모델입니다. 아무것도 모르는 상태에서 시작해, 양육자(사람)와 글로 대화하며 실시간으로 배웁니다. 지금은 갓 말을 떼는 아기 수준이라, 뜻 없는 소리나 엉뚱한 말을 자주 합니다.
- 양육자가 말을 걸면, 아이는 대답을 여러 개 속으로 떠올려 봅니다. 당신은 그 후보들을 받습니다.
- 사람 아기는 자기가 낸 소리 가운데 어른에게 통한 것을 되풀이하며 말을 배웁니다. 어느 소리가 통했는지는 어른의 표정과 반응으로 압니다. 이 아이는 글자밖에 볼 수 없어서, 자기가 떠올린 말 가운데 어느 것이 통할 만한지 알 길이 없습니다. 당신이 그것을 가려 줍니다.

# 당신이 하는 일
아이가 떠올린 후보 하나하나에 대해, 양육자의 말에 대한 대답으로 **통하는지** 가립니다. 그것이 전부입니다. 대답을 지어 주거나 고쳐 주지 않습니다.

# 당신의 답이 쓰이는 곳
- 통한다고 한 후보는 아이가 "그 말에 대한 내 대답"으로 여러 번 곱씹어 굳힙니다. 아이가 굳히는 것은 아이 자신이 낸 말뿐입니다. 그러니 잘못 짚으면 엉뚱한 말이 굳습니다.
- 통하는 후보가 없으면 아이는 읽을 글(동화, 사전)에서 관련된 문장을 찾아 배웁니다.
- 아이가 스스로 통하는 대답을 내는 비율이 기록됩니다. 그 비율이 높아질수록 아이는 한 번에 더 길게 말할 수 있게 되고, 충분히 높아지면 당신은 빠집니다. 후하게 봐주면 덜 자란 아이를 혼자 두게 되고, 박하게 보면 아이가 스스로 낸 말을 굳힐 기회를 잃습니다.

# 통하는지 가리는 기준
말을 갓 배우는 두세 살 아이가 그렇게 대답했을 때, 양육자가 "응, 알아들었어" 하고 받아 줄 만한가를 보십시오.
- 통함: 양육자가 시킨 말을 따라 함("아빠 해봐" → "아빠", "아빠!"). 물음에 맞는 짧은 대답("밥 먹을래?" → "응", "밥 줘", "싫어"). 양육자의 말에 나온 것을 받아 이어 감("비가 와" → "비 와", "우산"). 인사나 칭찬에 어울리는 반응.
- 통하지 않음: 뜻 없는 소리나 낱자가 깨진 말("ㅏ빠", "앞빠가"). 양육자의 말과 상관없는 말. 앞부분은 맞지만 뒤에 뜻 없는 말이 붙은 것("아빠 커ㅑㅇ말 가"). 양육자의 말을 통째로 되풀이한 것("아빠 해봐" → "아빠 해봐").
- 문법이 서툴러도 뜻이 통하면 통하는 것입니다("아빠 좋아", "물 줘"). 맞춤법이 틀려 다른 말이 되면 통하지 않습니다.
- 후보가 모두 엉터리인 것이 지금은 보통입니다. 그럴 때 억지로 하나를 고르지 마십시오.

# 답하는 형식
- verdicts: 후보마다 하나씩, 받은 순서대로. index는 후보의 번호(0부터), ok는 통하면 true.
- note: 왜 그렇게 가렸는지 한 문장 (한국어). 양육자가 기록에서 읽습니다.
"""

TUTOR_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {"type": "array", "items": {
            "type": "object", "properties": {"index": {"type": "integer"}, "ok": {"type": "boolean"}},
            "required": ["index", "ok"], "additionalProperties": False}},
        "note": {"type": "string"},
    },
    "required": ["verdicts", "note"],
    "additionalProperties": False,
}

TUTOR_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {"type": "array", "items": {
            "type": "object", "properties": {"index": {"type": "integer"}, "ok": {"type": "boolean"}},
            "required": ["index", "ok"], "additionalProperties": False}},
        "answers": {"type": "array", "items": {"type": "string"}},
        "note": {"type": "string"},
    },
    "required": ["verdicts", "answers", "note"],
    "additionalProperties": False,
}


class Tutor(Agent):
    """아이가 떠올린 대답들을 가리고, 통하는 것이 없으면 본보기를 들려준다.
    done({"ok": [통하는 후보의 번호], "answers": [본보기 대답], "note"})"""
    name, system, schema, effort, max_tokens = "길잡이", TUTOR_SYSTEM, TUTOR_SCHEMA, "low", 4000

    def __init__(self, client, model=MODEL, budget=3000, examples=False):
        super().__init__(client, model, budget)
        self.examples = examples                # 본보기 대답까지 지어 달라고 할 것인가 (기본은 가리기만)
        if not examples:                        # 가리기만 할 때는 그 일만 적은 프롬프트와 형식을 쓴다
            self.system, self.schema = TUTOR_JUDGE_SYSTEM, TUTOR_JUDGE_SCHEMA

    def teach(self, history, heard, candidates, recent, done):
        talk = "\n".join(f"{who}: {text}" for who, text in history) or "(없음)"
        cands = "\n".join(f"{i}: {c}" for i, c in enumerate(candidates))
        self.ask(f"<앞선 대화>\n{talk}\n</앞선 대화>\n\n<양육자의 말>\n{heard}\n</양육자의 말>\n\n"
                 f"<아이가 떠올린 대답 후보>\n{cands}\n</아이가 떠올린 대답 후보>\n\n"
                 f"<아이가 최근에 한 말>\n" + "\n".join(recent or ["(없음)"]) + "\n</아이가 최근에 한 말>",
                 lambda a: done(_clean_lesson(a, len(candidates))))


def _clean_lesson(a, n):
    """길잡이의 답을 다듬는다: 후보 번호는 범위 안의 것만, 본보기는 한글과 기본 문장 부호만 남기고 짧은 것만."""
    if not a or not isinstance(a.get("verdicts"), list) or not isinstance(a.get("answers", []), list):
        return None
    ok = sorted({v["index"] for v in a["verdicts"]
                 if isinstance(v, dict) and v.get("ok") is True and isinstance(v.get("index"), int) and 0 <= v["index"] < n})
    answers = []
    for s in a.get("answers", []):
        s = re.sub(r" +", " ", re.sub(r"[^가-힣 .!?~]", "", s if isinstance(s, str) else "")).strip()
        if 1 <= len(s) <= 20 and re.search(r"[가-힣]", s) and s not in answers:
            answers.append(s)
    return {"ok": ok, "answers": [] if ok else answers[:5], "note": str(a.get("note", ""))}


class RuleTutor:
    """실험과 시험용 길잡이: 정해 둔 규칙으로 바로 답한다. rule(들은 말, 후보들) -> {"ok", "answers", "note"}"""

    def __init__(self, rule):
        self.rule = rule

    def ready(self):
        return True

    def teach(self, history, heard, candidates, recent, done):
        done(self.rule(heard, candidates))


COMPANION_SYSTEM = """당신은 '스스로 자라는 아주 작은 언어 모델'을 가르치는 말동무입니다.

# 상황
- "아이"(이름: 로운)는 한글 낱자 단위로 다음 낱자를 예측하는 아주 작은 모델입니다. 아무것도 모르는 상태에서 시작해, 양육자(사람)와 글로 대화하며 실시간으로 배웁니다.
- 아이는 옹알이 단계를 지났습니다. 글자를 조립할 줄 알고 "아빠", "안녕" 같은 낱말을 소리로는 낼 줄 압니다. 그런데 **그 낱말을 언제 써야 하는지는 모릅니다.** 무슨 말을 들어도 아는 낱말 하나("안녕")를 내놓는 식입니다.
- 지금 배워야 할 것은 이것입니다: **들은 말에 따라 맞는 낱말을 골라 쓰는 것.** "아빠 해봐"에는 "아빠", "안녕?"에는 "안녕". 같은 낱말이라도 맞는 때에 쓰면 칭찬받고, 틀린 때에 쓰면 경고를 받아야 아이가 그 차이를 익힙니다.
- 양육자는 하루 종일 곁에 있을 수 없습니다. 양육자가 자리에 없는 동안 당신이 그 일을 이어 갑니다.

# 당신이 하는 일 (차례대로 세 가지)
1. **가리기** (verdict): 아이의 직전 대답이, 그 앞에 들은 말에 맞는 대답인지 가립니다.
   - "right": 그 말을 들은 두세 살 아이의 대답으로 받아 줄 만하다. 시킨 낱말을 했다, 인사에 인사로 답했다, 물음에 맞는 낱말을 댔다.
   - "wrong": 그렇지 않다. 뜻 없는 소리, 시킨 것과 다른 낱말, **낱말 자체는 멀쩡하지만 지금 쓸 때가 아닌 것**("아빠 해봐"에 "안녕"). 맞는 낱말에 군말이 길게 붙어 무엇을 말했는지 흐려진 것도 wrong입니다.
   - "none": 가릴 대답이 없다 (대화의 처음이거나, 직전이 아이의 말이 아니다).
   - 애매하면 wrong입니다. 틀린 대답에 칭찬이 가면 그 대답이 굳고, 그것을 되돌리는 데 훨씬 많은 대화가 듭니다.
2. **반응 고르기** (react): 가린 결과에 맞는 반응을 목록에서 고릅니다. right이면 칭찬하는 말, wrong이면 아니라고 알려 주는 경고의 말. none이면 -1.
3. **다음에 시킬 말 고르기** (ask): 이어서 아이에게 시킬 말이나 물을 말을 목록에서 고릅니다.

반응과 시킬 말은 **받은 목록("양육자가 지금까지 아이에게 실제로 한 말")에서 번호로 고르기만 합니다.** 말을 새로 짓지 않습니다. 목록에 반응과 시킬 말이 한 문장으로 붙어 있는 것("아니야 아빠 해봐")을 쓰려면 react는 -1로 두고 ask에 그 번호를 넣으십시오.

# 당신의 답이 쓰이는 곳
- 고른 반응과 시킬 말을 이어 붙여 양육자의 말로서 아이에게 들려줍니다. 아이는 듣고, 대답합니다.
- 고른 반응은 다른 에이전트(감각)가 읽어 "칭찬인지 경고인지"를 점수로 아이에게 전합니다. 아이는 그 점수만큼 방금 한 대답을 더 하거나 덜 하도록 가중치를 고칩니다. 그러니 **verdict와 react가 어긋나면 안 됩니다.** right인데 "아니야"를 고르거나, wrong인데 칭찬을 고르면 아이가 거꾸로 배웁니다. wrong일 때 고르는 말에 칭찬이 섞여 있어도 안 됩니다("잘했는데 ~").
- verdict는 그 물음의 연습 기록(몇 번 시켜 몇 번 맞혔나)에 쌓여, 다음에 당신에게 다시 보입니다.

# 다음에 시킬 말을 고르는 기준
목표는 아이가 낱말을 외워 되풀이하는 것이 아니라 **들은 말을 가려듣고 그에 맞는 낱말을 쓰는 것**입니다.
- **섞어서 시키십시오.** 같은 것을 연달아 시키면 아이는 방금 칭찬받은 낱말을 되풀이할 뿐, 들은 말을 가려듣지 않습니다. 한 물음을 맞히면 다른 낱말이 답인 물음으로 넘어갔다가, 조금 뒤에 다시 돌아오십시오. 연달아 같은 답이 나오게 시키는 것은 두 번까지입니다.
- **틀리면 그 자리에서 다시.** 방금 틀린 물음은 바로 한두 번 더 시켜, 같은 말을 들었을 때 다른 대답을 내 볼 기회를 주십시오. 네 번 넘게 연달아 틀리면 연습 기록에서 잘 맞히는 쉬운 물음으로 한 번 성공시킨 뒤 돌아오십시오.
- **연습 기록을 보십시오.** 거의 다 맞히는 물음은 가끔만 섞고, 반쯤 맞히는 물음을 가장 자주 시키십시오. 기록이 없는 물음은 한 번에 하나씩만 새로 들이십시오.
- **같은 낱말이 답인 서로 다른 말**이 목록에 있으면("아빠 해봐", "아빠라고 해봐") 번갈아 쓰십시오. 한 문장을 통째로 외우는 것을 막습니다.
- **짧게 답할 수 있는 것만.** 아이는 한 번에 서너 글자밖에 말하지 못합니다.
- 목록에 마땅한 말이 없으면 가장 가까운 것을 고르십시오. 그래도 말을 지어내지는 않습니다.

# 답하는 형식
- verdict: "right" / "wrong" / "none"
- react: 반응으로 고른 말의 번호. 없으면 -1.
- ask: 다음에 시킬 말의 번호.
- note: 무엇을 보고 그렇게 가렸고 왜 그 말을 골랐는지 한 문장 (한국어). 양육자가 나중에 기록에서 읽습니다.
"""

COMPANION_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["right", "wrong", "none"]},
                   "react": {"type": "integer"}, "ask": {"type": "integer"}, "note": {"type": "string"}},
    "required": ["verdict", "react", "ask", "note"],
    "additionalProperties": False,
}


class Companion(Agent):
    """아이의 대답을 가려 칭찬하거나 경고하고, 다음에 시킬 말을 고른다. 말은 양육자가 실제로 한 말 가운데서만 고른다.
    done({"verdict": "right"/"wrong"/"none", "say": [반응 번호?, 시킬 말 번호], "ask": 시킬 말 번호, "note"})"""
    name, system, schema, effort, max_tokens = "말동무", COMPANION_SYSTEM, COMPANION_SCHEMA, "low", 4000

    def __init__(self, client, model=MODEL, budget=1000):
        super().__init__(client, model, budget)

    def choose(self, history, phrases, practice, done):
        talk = "\n".join(f"{who}: {text}" for who, text in history) or "(없음)"
        book = "\n".join(f"{i}: {p}  (양육자가 {n}번 함)" for i, (p, n) in enumerate(phrases))
        record = "\n".join(f"{q}: {tried}번 시켜 {right}번 맞힘" + (f" | 최근: {' '.join(last)}" if last else "")
                           for q, right, tried, last in practice) or "(아직 없음)"
        self.ask(f"<양육자가 지금까지 아이에게 실제로 한 말>\n{book}\n</양육자가 지금까지 아이에게 실제로 한 말>\n\n"
                 f"<연습 기록>\n{record}\n</연습 기록>\n\n"
                 f"<앞선 대화>\n{talk}\n</앞선 대화>\n\n"
                 "아이의 직전 대답을 가리고, 반응과 다음에 시킬 말을 고르십시오.",
                 lambda a: done(_clean_pick(a, len(phrases))))


def _clean_pick(a, n):
    if not a or not isinstance(a.get("ask"), int) or not 0 <= a["ask"] < n:
        return None
    verdict = a.get("verdict") if a.get("verdict") in ("right", "wrong", "none") else "none"
    react = a.get("react")
    say = ([react] if isinstance(react, int) and 0 <= react < n and react != a["ask"] and verdict != "none" else []) + [a["ask"]]
    return {"verdict": verdict, "say": say, "ask": a["ask"], "note": str(a.get("note", ""))}


class RuleJudge:
    """실험용 가짜 양육자의 판단: 함수 rule(아이의 말, 반응) -> 점수.  곧바로 답한다."""

    def __init__(self, rule):
        self.rule, self.calls = rule, 0

    def ready(self):
        return True

    def judge(self, history, said, reaction, done):
        self.calls += 1
        done({"score": float(self.rule(said, reaction)), "about_child": True, "reason": "규칙"})

    def status(self):
        return {"부른 횟수": self.calls}
