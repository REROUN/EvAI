"""마음: 듣기, 말하기, 읽기를 하나의 흐름으로 잇고, 겪은 것을 파일로 남긴다.

  흐름   : 들은 말, 한 말, 읽은 글이 겪은 순서대로 한 줄로 이어진다. 512낱자가 모일 때마다 배운다.
  듣기   : <사용자> 표시를 붙여 흐름에 넣고, 기다리지 않고 바로 배운다.
  말하기 : 지금까지의 흐름 뒤에 <나> 표시를 붙이고 낱자를 하나씩 뽑는다.
           자기가 한 말은 흐름에 남지만(다음 말의 맥락) 맞히도록 배우지는 않는다.
  읽기   : 읽을 글 폴더의 글을 조금씩 이어 읽는다.
  평가   : 내가 한 말 뒤에 온 반응을 듣고 드는 '느낌'이 보상이다. 기대보다 좋았던 말은 더 하도록,
           나빴던 말은 덜 하도록 되새긴다.
           이 아이는 글자밖에 못 보아서 목소리나 표정을 느낄 수 없다. 그래서 처음에는 에이전트가
           그 감각을 대신한다(글에서 양육자의 마음을 읽어 준다). 아이의 느낌이 그것과 맞아 갈수록
           에이전트의 몫을 줄이고, 아이 자신의 느낌으로 넘어간다.
  기록   : life/experience.jsonl (겪은 일), life/diary.jsonl (성장 일지), life/state.pt (뇌와 기억)
"""

import json
import math
import os
import re
import random
import threading
import time

import torch

from . import invent
from .brain import PARTS, BrainConfig
from .life import Life, LifeConfig
from .senses import ME, TEXT, UNKNOWN, USER, show, to_jamo

SPECIALS = 4            # 사전의 앞 4칸: <사용자>, <나>, <글>, <모름>


def living_config():
    """켜 두고 키울 때의 설정. 오래 켜 두어도 기억과 크기가 끝없이 불어나지 않게 한다."""
    return LifeConfig(replay=8, grow=True,
                      brake=True,               # 자라도 효과가 없으면, 그리고 클수록, 드물게 자란다
                      novelty_sigma=4.0,        # 글마다 오차가 출렁이는 것을 '새로움'으로 착각하지 않는다
                      grow_max=64,              # 한 번에 노드 64개까지만
                      trial=True,               # 자랄 때 후보들을 복사본으로 시험해 보고 고른다
                      settle=3000,              # 뽑힌 것이 없으면 블록을 붙여 두고, 3000번 배운 뒤에 남길지 정한다
                      prune=True,               # 오래 쓰이지 않은 노드는 지워서 빈자리로 돌린다
                      nodes_limit=200000,       # 켜진 노드 전체의 상한 (약 2600만 가중치)
                      memory_max=200000)        # 기억하는 묶음 20만 개 (약 1300만 낱자, 40MB)


class Mind:
    def __init__(self, home="life", library="library", device=None, seed=0, cfg=None, brain_cfg=None,
                 judge=None, architect=None, inventor=None, praise=1.0, echo=0.0,
                 study=0, study_rounds=3, ponder=30, study_strength=0.5, tutor=None, think=6, read_batch=8, breath=0,
                 library_study=False):
        self.home, self.library = home, library
        self.judge, self.architect, self.inventor = judge, architect, inventor  # 학습 보조 에이전트 (없어도 된다)
        # 곱씹기: 말을 들으면 그 말에 대한 대답을 study개까지 여러 번 되새겨 배운다. 대답은 스스로 낸 것에서만 온다
        # (길잡이가 통한다고 본 대답, 또는 예전의 비슷한 대화에서 한 대답). 읽을 글에서 문장을 찾아 대답처럼 배우는
        # 방식(library_study)은 아이가 글을 읽고 제대로 답할 수 있게 된 뒤에 쓸 것이라, 지금은 켜는 길을 막아 두었다.
        # 들은 자리에서 study_rounds번, 그 뒤로 한가할 때마다 곱씹어서 모두 ponder번까지 되풀이한다.
        self.study, self.study_rounds, self.ponder_max, self.study_strength = study, study_rounds, ponder, study_strength
        # 길잡이: 말을 들으면 대답을 think개 속으로 떠올려 길잡이 에이전트에게 보인다. 통하는 것이 있으면 그것을,
        # 없으면 예전의 비슷한 대화를 떠올린다.
        self.tutor, self.think = tutor, think
        # 숨: 한 번에 낼 수 있는 말의 길이(낱자 수). 아기는 숨이 짧아 옹알이도 짧다. 통하는 말을 하게 될수록 길어진다.
        # 0이면 스스로 정한다 (breath()). 글을 아무리 많이 읽어도 말이 글의 긴 줄을 닮아 길어지지 않게 하는 타고난 한계다.
        self.breath_fixed = breath
        self.fluent = []                        # 최근에 스스로 통하는 대답을 떠올렸는지 (True/False)
        # 떠올리기: 통하는 대답을 못 떠올렸으면, 예전에 비슷한 말을 들었을 때 자기가 한 대답과 그때 받은 느낌을 떠올려
        # 칭찬받은 대답은 더 하도록, 꾸중 들은 대답은 덜 하도록 배운다. (읽을 글에서 찾는 것은 library_study를 켤 때만)
        self.episodes = []                      # 겪은 대화: {"물음", "대답", "느낌"}
        self.name = "로운"                      # 아이의 이름 (이로운)
        self.practice = {}                      # 말동무와 한 연습: 시킨 말 -> 맞혔는지의 기록 (최근 30번, True/False)
        self.asked = None                       # 말동무가 방금 시킨 말 (아이의 대답을 가릴 때까지)
        self.chatting = 0                       # 말동무의 답을 기다리기 시작한 때 (0 = 기다리지 않음)
        self.library_study = library_study
        self.recent = []                        # 곱씹을 거리: 최근에 들은 말 [{"앞", "들음", "글", "횟수"}]
        self.index = None                       # 읽을 글에서 뽑은 짧은 문장들과 찾아보기 표
        self.inventions = []                    # 시험을 통과한 발명된 부품 [{"kind", "idea", "where", "code"}]
        self.inventing = False                  # 발명 에이전트의 답을 기다리는 중인가
        self.invented_at = 0                    # 마지막으로 발명을 맡겼을 때의 시험 횟수
        self.praise = praise                    # 평가를 배움에 반영하는 세기
        self.echo = echo                        # 들은 말을 속으로 따라 하는 세기 (0 = 따라 하지 않음)
        self.last = None                        # 방금 한 말 (반응을 기다리는 중)
        self.turns = []                         # 최근 대화 [(누가, 글)]
        self.agree = []                         # [(반응을 듣고 스스로 예측한 느낌, 받은 점수)] 최근 것
        self.judged = 0                         # 평가를 받은 횟수
        self.asking = False                     # 성장 설계 에이전트의 답을 기다리는 중인가
        self.advised_at = -1                    # 마지막으로 제안을 받았을 때의 시험 횟수
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.RLock()           # 대화와 읽기가 동시에 뇌를 건드리지 않게 한다
        self.rng = random.Random(seed)
        os.makedirs(home, exist_ok=True)
        os.makedirs(library, exist_ok=True)
        self.past = []                          # 이미 배운 흐름의 끝부분 (맥락으로 쓴다)
        self.buf, self.buf_w = [], []           # 아직 배우지 않은 낱자 번호와, 배울 대상인지
        self.places = {}                        # 글마다 어디까지 읽었는지
        self.count = {"들음": 0, "말함": 0, "읽음": 0}   # 겪은 낱자 수
        self.errors = []                        # 최근 오차
        self.texts = {}                         # 읽을 글 (파일 이름 -> [바뀐 시각, 내용])
        self.reading = {}                       # 아직 기록하지 않은 읽기 (파일 이름 -> 읽은 글자 수)
        self.reading_at = time.time()
        self.born = not os.path.exists(self._path("state.pt"))
        if self.born:
            self.life = Life(cfg or living_config(), brain_cfg or BrainConfig(), self.device, seed)
        else:
            self.life = Life.load(self._path("state.pt"), self.device)
            for key in ("trial", "prune", "settle"):                      # 예전에 태어난 아이에게도 새 기능을 켜 준다
                if key not in self.life.saved_settings:
                    setattr(self.life.cfg, key, getattr(living_config(), key))
            if os.path.exists(self._path("mind.json")):         # 없으면 흐름만 새로 시작한다
                with open(self._path("mind.json"), encoding="utf-8") as f:
                    d = json.load(f)
                self.past, self.buf, self.buf_w = d["past"], d["buf"], d["buf_w"]
                self.places, self.count = d["places"], d["count"]
                self.agree, self.judged = d.get("agree", []), d.get("judged", 0)
                self.turns = [tuple(t) for t in d.get("turns", [])]
                self.inventions, self.invented_at = d.get("inventions", []), d.get("invented_at", 0)
                self.fluent = d.get("fluent", [])
                self.episodes = d.get("episodes", [])
                self.name = d.get("name", self.name)
                self.practice = d.get("practice", {})
            if not self.episodes:
                self.episodes = self._episodes_from_log()
                for inv in self.inventions:                     # 아직 붙지 않은 발명도 부품 목록에 다시 올린다
                    invent.register(inv["kind"], inv["code"])
        self.chunk = self.life.cfg.batch * self.life.cfg.window
        # 경험 속도: 글이 많이 쌓여 있으면 한 번에 read_batch묶음까지 겪는다 (GPU에서는 묶음이 커도 걸리는 시간이 거의 같다)
        self.read_batch = max(self.life.cfg.batch, read_batch)
        self.diary_at = self.life.step

    def _path(self, name):
        return os.path.join(self.home, name)

    # ---- 흐름과 배우기 ----

    def _feed(self, source, text, weight):
        """글을 낱자 번호로 바꿔 흐름에 잇는다. 출처 표시는 언제나 맞히도록 배운다."""
        ids = self.life.vocab.encode([source] + to_jamo(text))
        self.life.brain.expand_vocab(len(self.life.vocab))      # 처음 보는 낱자의 자리를 마련
        self.buf += ids
        self.buf_w += [1.0] + [weight] * (len(ids) - 1)
        return len(ids) - 1

    def _context(self):
        """말할 때 돌아보는 최근 흐름."""
        return (self.past + self.buf)[-self.life.brain.cfg.context + 1:]

    def _learn(self, now=False):
        """512낱자가 모일 때마다 배운다. now=True면 모자라도 지난 흐름으로 앞을 채워 바로 배운다."""
        chunk, W = self.chunk, self.life.cfg.window
        while len(self.buf) > chunk:
            k = min((len(self.buf) - 1) // W, self.read_batch) * W      # 쌓인 만큼 한꺼번에
            self._step(self.buf[:k + 1], self.buf_w[:k + 1], False)
            self.past = self.buf[:k][-chunk:]
            del self.buf[:k], self.buf_w[:k]
        if now and any(w > 0 for w in self.buf_w[1:]):
            need = chunk + 1 - len(self.buf)
            old = self.past[-need:]
            pad = [self.life.vocab.index[UNKNOWN]] * (need - len(old)) + old    # 아주 처음에는 <모름>으로 채움
            self._step(pad + self.buf, [0.0] * need + self.buf_w, True)         # 채운 부분은 보기만 한다
            self.past = (self.past + self.buf[:-1])[-chunk:]
            del self.buf[:-1], self.buf_w[:-1]

    def _step(self, ids, w, talk):
        err = self.life.learn(torch.tensor(ids), w, talk)
        if err is not None:
            self.errors = (self.errors + [err])[-50:]
        if self.life.step - self.diary_at >= 200:
            self._diary()
        self._consult()

    # ---- 듣기와 말하기 ----

    def hear(self, text, who=None):
        """말을 듣는다. who: 양육자가 직접 한 말이 아니면 누가 전했는지 (예: "말동무")."""
        with self.lock:
            ahead = self._context()[-self.life.cfg.window:]
            n = self._feed(USER, text + "\n", 1.0)
            heard = self.buf[-(n + 1):]                         # <사용자> + 낱자들 + 줄바꿈
            self.count["들음"] += n
            self._learn(now=True)
            if self.echo:                                       # 속으로 따라 하기: 같은 말을 내가 하는 것처럼 배운다
                me = self.life.vocab.index[ME]
                row, w = self._row(ahead + [me] + heard[1:], [0.0] * (len(ahead) + 1) + [self.echo] * n)
                self.life.reflect([row], [w], [float("nan")])
            self._log({"종류": "들음", "글": text, **({"누가": who} if who else {})})
            if not who:
                self.asked = None                               # 양육자가 직접 끼어들면 말동무의 연습은 거기서 끊긴다
            if self.study:
                item = {"앞": ahead, "들음": heard, "글": text, "횟수": 0}
                self.recent = (self.recent + [item])[-4:]
                if self.tutor and self.tutor.ready():
                    self._think(item)                           # 대답을 떠올려 길잡이에게 보인다 (답은 나중에 온다)
                elif self.library_study:
                    found = [self._study(item) for _ in range(self.study_rounds)]
                    self._log({"종류": "찾아 배움", "들은 말": text, "찾은 글": found[0]})
                else:
                    self._remind(item)
                    for _ in range(self.study_rounds):
                        self._study(item)
            last, self.last, before = self.last, None, list(self.turns)
            self.turns = (self.turns + [("양육자", text)])[-8:]
            if last:                                            # 내가 한 말에 대한 반응일 수 있다
                self._evaluate({**last, "반응": heard, "반응 글": text}, before)

    # ---- 찾아 배우기: 들은 말과 관련된 글을 찾아, 그 말에 대한 대답처럼 배운다 ----

    def _sentences(self):
        """읽을 글에서 짧은 문장만 뽑고, 두 글자 조각으로 찾아볼 수 있는 표를 만든다. (글이 바뀌면 다시 만든다)"""
        books = self.books()
        key = tuple((n, self.texts[n][0]) for n in books)
        if not self.index or self.index["key"] != key:
            room = self.life.cfg.window - 14                    # 한 묶음 안에 '들은 말의 끝 + 내 차례 + 문장'이 들어가야 한다
            sents = set()
            for n in books:
                for s in re.split(r"(?<=[.!?~])\s+|\n", self.texts[n][1]):
                    s = s.strip()
                    if 2 <= len(s) <= 20 and len(to_jamo(s)) <= room:
                        sents.add(s)
            sents, table = sorted(sents), {}
            for i, s in enumerate(sents):
                for g in self._grams(s):
                    table.setdefault(g, []).append(i)
            self.index = {"key": key, "sents": sents, "table": table}
        return self.index

    @staticmethod
    def _grams(text):
        """낱말 안의 두 글자 조각들. 한 글자짜리 낱말은 그 글자 그대로."""
        out = set()
        for word in re.findall(r"[가-힣0-9]+", text):
            out.update([word] if len(word) == 1 else [word[j:j + 2] for j in range(len(word) - 1)])
        return out

    def lookup(self, text, k):
        """들은 말과 낱말 조각이 겹치는 짧은 문장을 k개 고른다. 드문 조각이 겹칠수록 높게 치고, 그 가운데서 골고루 뽑는다."""
        idx = self._sentences()
        sents, table, score = idx["sents"], idx["table"], {}
        for g in self._grams(text):
            hits = table.get(g, [])
            if hits and len(hits) < len(sents) / 4:             # 어디에나 나오는 조각은 단서가 못 된다
                rare = math.log(len(sents) / len(hits))
                for i in hits:
                    score[i] = score.get(i, 0.0) + rare
        if not score:
            return []
        best = sorted(score, key=lambda i: -score[i] / (4 + len(sents[i])) ** 0.5)[:k * 4]
        return [sents[i] for i in self.rng.sample(best, min(k, len(best)))]

    def _study(self, item):
        """한 번 곱씹기: 들은 말을 속으로 따라 하고, 관련된 문장들을 찾아 그 말 뒤에 내가 하는 말처럼 배운다."""
        vocab, me = self.life.vocab, self.life.vocab.index[ME]
        ahead, heard, rows = item["앞"], item["들음"], []
        if item.get("답"):                                      # 길잡이가 짚어 준 대답 (스스로 낸 것이면 더 세게)
            found = self.rng.sample(item["답"], min(self.study, len(item["답"])))
            pairs = [(s, 1.0 if item.get("맞힘") else self.study_strength) for s in found]
        elif item.get("떠올림"):                                # 예전에 비슷한 말에 내가 한 대답과 그때의 느낌
            pairs = item["떠올림"]
            found = [s for s, _ in pairs]
        elif self.library_study:                                # 들은 말을 따라 하고, 읽을 글에서 찾는다
            found = self.lookup(item["글"], self.study)
            pairs = [(s, self.study_strength) for s in found]
            rows.append(self._row(ahead + [me] + heard[1:],
                                  [0.0] * (len(ahead) + 1) + [self.echo or 0.3] * (len(heard) - 1)))
        else:                                                   # 떠올릴 것이 없다: 곱씹을 것도 없다
            item["횟수"] = self.ponder_max
            return []
        for s, strength in pairs:
            ids = vocab.encode(to_jamo(s + "\n"))
            rows.append(self._row(ahead + heard + [me] + ids,
                                  [0.0] * (len(ahead) + len(heard) + 1) + [strength] * len(ids)))
        self.life.brain.expand_vocab(len(vocab))
        self.life.reflect([r for r, _ in rows], [w for _, w in rows], [float("nan")] * len(rows))
        item["횟수"] += 1
        return found

    def phrases(self, limit=80):
        """양육자가 지금까지 직접 한 말들과 그 횟수. 자주 한 말과 최근에 한 말을 합쳐 limit개까지. (말동무가 전한 말은 뺀다)"""
        path, count, order = self._path("experience.jsonl"), {}, []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    t = (e.get("글") or "").strip()
                    if e.get("종류") == "들음" and not e.get("누가") and 1 <= len(t) <= 30 and re.search(r"[가-힣]", t):
                        count[t] = count.get(t, 0) + 1
                        if t in order:
                            order.remove(t)
                        order.append(t)
        extra = self._path("phrases.txt")                       # 양육자가 따로 적어 둔 말 (한 줄에 하나)
        if os.path.exists(extra):
            with open(extra, encoding="utf-8-sig") as f:
                for t in (ln.strip() for ln in f):
                    if 1 <= len(t) <= 30 and re.search(r"[가-힣]", t) and t not in count:
                        count[t] = 0
                        order.append(t)
        often = sorted(count, key=lambda t: -count[t])[:limit * 3 // 4]
        late = [t for t in reversed(order) if t not in often][:limit - len(often)]
        return [(t, count[t]) for t in often + late]

    def converse(self, companion, show=None):
        """말동무에게 차례를 넘긴다: 아이의 직전 대답을 가려 칭찬이나 경고를 고르고, 다음에 시킬 말을 골라 들려준다.
        그러면 아이가 대답한다. 답은 나중에 온다. show(들려준 말, 아이의 대답, 까닭)로 알려 준다. 시작했으면 True."""
        if (self.chatting and time.time() - self.chatting < 120) or not companion.ready():   # 답이 2분 넘게 없으면 다시 부른다
            return False
        book = self.phrases()
        if len(book) < 5:                                       # 양육자가 한 말이 너무 적으면 고를 것이 없다
            return False
        self.chatting = time.time()
        mark = {True: "맞음", False: "틀림"}
        record = [(q, sum(r), len(r), [mark[x] for x in r[-5:]]) for q, r in self.practice.items()]
        asked = self.asked

        def said(pick):
            try:
                if pick:
                    verdict = pick["verdict"] if asked and self.asked == asked else "none"
                    if verdict != "none":                       # 방금 시킨 말에 대한 대답을 가린 결과를 연습 기록에 남긴다
                        self.practice[asked] = (self.practice.get(asked, []) + [verdict == "right"])[-30:]
                    text = " ".join(book[i][0] for i in pick["say"])
                    self._log({"종류": "말동무", "시켰던 말": asked, "가린 결과": {"right": "맞음", "wrong": "틀림"}.get(verdict, "없음"),
                               "들려준 말": text, "까닭": pick["note"]})
                    self.hear(text, who="말동무")
                    self.asked = book[pick["ask"]][0]
                    answer = self.speak()
                    if show:
                        show(text, answer, {"right": "[맞음] ", "wrong": "[틀림] "}.get(verdict, "") + pick["note"])
            finally:
                self.chatting = 0

        companion.choose(list(self.turns), book, record, said)
        return True

    def recall(self, text, k=None):
        """예전에 비슷한 말을 들었을 때의 대화를 떠올린다. [(그때 내 대답, 배우는 세기)]를 돌려준다.
        세기 = 그때의 느낌 x 지금 말과 닮은 정도.  칭찬받은 대답은 양수(더 하도록), 꾸중 들은 대답은 음수(덜 하도록).
        꾸중 쪽은 약하게 싣는다: 하지 말 것을 세게 밀어내면 다른 말까지 함께 무너진다."""
        grams, room, seen = self._grams(text), self.life.cfg.window - 14, {}
        for ep in self.episodes:
            other = self._grams(ep["물음"])
            sim = len(grams & other) / max(1, len(grams | other))
            if sim >= 0.34 and ep["대답"] and len(to_jamo(ep["대답"])) <= room:
                seen.setdefault(ep["대답"], []).append((sim, ep["느낌"], ep["물음"]))
        out = []
        for said, hits in seen.items():
            sim = max(h[0] for h in hits)
            felt = sum(h[1] for h in hits) / len(hits)                  # 같은 대답을 여러 번 했으면 느낌의 평균
            if abs(felt) >= 0.1:
                out.append((said, round(felt * sim * (1.0 if felt > 0 else 0.3), 3), hits[-1][2], round(felt, 2)))
        out.sort(key=lambda o: -abs(o[1]))
        return out[:k or self.study]

    def _remind(self, item):
        """곱씹을 거리를 예전 대화에서 떠올려 채운다."""
        found = self.recall(item["글"])
        item["떠올림"] = [(said, w) for said, w, _, _ in found]
        self._log({"종류": "떠올림", "들은 말": item["글"],
                   "떠올린 대화": [{"그때 들은 말": q, "내 대답": said, "그때의 느낌": felt} for said, _, q, felt in found]})
        return found

    def _think(self, item):
        """대답을 여러 개 속으로 떠올려 길잡이에게 보인다. (입 밖에 내지 않으므로 흐름에는 남기지 않는다)"""
        ctx = self._context() + [self.life.vocab.index[ME]]
        cands = []
        for _ in range(self.think):
            c = self._utter(ctx).strip()
            if c and c not in cands:
                cands.append(c)
        item["기다림"] = True
        mine = [t for who, t in self.turns if who == "아이"][-4:]
        self.tutor.teach(list(self.turns), item["글"], cands, mine, lambda a: self._taught(item, cands, a))

    def _taught(self, item, cands, lesson):
        """길잡이의 답이 왔다. 통하는 후보가 있으면 그것을, 없으면 들려준 본보기를 곱씹을 거리로 삼는다.
        통하는 것이 없거나 답이 오지 않았으면 예전의 비슷한 대화를 떠올린다."""
        with self.lock:
            item.pop("기다림", None)
            room = self.life.cfg.window - 14
            fits = lambda s: len(to_jamo(s)) <= room
            good = [cands[i] for i in lesson["ok"] if fits(cands[i])] if lesson else []
            if lesson:
                self.fluent = (self.fluent + [bool(lesson["ok"])])[-100:]
                item["답"], item["맞힘"] = good or [s for s in lesson["answers"] if fits(s)], bool(good)
            if not item.get("답") and not self.library_study:   # 통하는 것이 없다: 예전의 비슷한 대화를 떠올린다
                self._remind(item)
            for _ in range(self.study_rounds):
                found = self._study(item)
            self._log({"종류": "길잡이", "들은 말": item["글"], "떠올린 대답": cands, "통한 대답": good,
                       "배운 대답": item.get("답") or found, "까닭": lesson["note"] if lesson else "답이 오지 않음"})

    def _episodes_from_log(self):
        """예전에 태어난 아이: 경험 기록에서 '들은 말 -> 내 대답 -> 받은 느낌'을 되살린다."""
        path, asked, heard, out = self._path("experience.jsonl"), {}, None, []
        if not os.path.exists(path):
            return out
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("종류") == "들음":
                    heard = e.get("글")
                elif e.get("종류") == "말함" and heard:
                    asked[e.get("글")] = heard
                elif e.get("종류") == "평가" and e.get("말") in asked and isinstance(e.get("느낌"), (int, float)):
                    out.append({"물음": asked[e["말"]], "대답": e["말"], "느낌": e["느낌"]})
        return out[-3000:]

    def fluency(self):
        """최근 50번 가운데 스스로 통하는 대답을 떠올린 비율. 자료가 모자라면 None. 이 값이 높아지면 길잡이를 뺄 수 있다."""
        last = self.fluent[-50:]
        return round(sum(last) / len(last), 2) if len(last) >= 20 else None

    def ponder(self):
        """한가할 때 곱씹기: 최근에 들은 말 가운데 덜 곱씹은 것을 한 번 더 배운다. 할 것이 없으면 False."""
        with self.lock:
            todo = [it for it in self.recent if it["횟수"] < self.ponder_max and not it.get("기다림")]
            if not self.study or not todo:
                return False
            self._study(min(todo, key=lambda it: it["횟수"]))
            return True

    # ---- 자기 말을 평가해서 배우기 ----

    def _evaluate(self, item, before):
        """반응을 듣고 평가한다. 감각 에이전트가 있으면 양육자의 마음을 읽어 달라고 하고,
        없으면 스스로의 느낌이 믿을 만할 때만 그것으로 평가한다."""
        if self.judge and self.judge.ready():
            self.judge.judge(before, item["글"], item["반응 글"], lambda a: self._reflect(item, a))
        elif (self.trust() or 0) >= 0.7:
            self._reflect(item, None)

    def _row(self, seq, weights=None):
        """낱자 번호의 줄을 배울 묶음 하나(window+1칸)로 만든다. weights: 낱자마다, 그 낱자를 내놓도록 배우는 세기."""
        W, unk = self.life.cfg.window, self.life.vocab.index[UNKNOWN]
        weights = (weights or [0.0] * len(seq))[-(W + 1):]
        seq = seq[-(W + 1):]
        pad = W + 1 - len(seq)
        return [unk] * pad + seq, ([0.0] * pad + weights)[1:]

    def _feel_after(self, item):
        """반응까지 듣고 난 뒤, 스스로 예측하는 느낌."""
        return self.life.brain.feeling(self._row(item["앞"] + item["말"] + item["반응"])[0][1:])

    def _reflect(self, item, answer):
        """평가 = 받은 느낌 - 말하기 전의 기대.  기대보다 좋았으면 그 말을 더 하도록, 나빴으면 덜 하도록 배운다.
        함께 배우는 것: (말하기 전) 이 상황에서 기대할 느낌, (말한 뒤) 이 말의 느낌, (반응을 들은 뒤) 이 반응의 느낌.
        세 번째가 '어떤 말이 칭찬인지'를 스스로 알아 가는 길이다."""
        with self.lock:
            guess = max(-1.0, min(1.0, self._feel_after(item)))     # 반응을 듣고 스스로 느낀 것 (배우기 전에)
            if answer is None:                                  # 감각 에이전트 없이: 스스로의 느낌만으로
                sensed, mine, r = None, 1.0, guess
            elif answer.get("about_child") is False:            # 내 말과 상관없는 반응이면 평가하지 않는다
                self._log({"종류": "평가 건너뜀", "말": item["글"], "반응": item["반응 글"],
                           "까닭": answer.get("reason", "")})
                return
            else:
                sensed = max(-1.0, min(1.0, float(answer["score"])))    # 에이전트가 읽어 준 양육자의 마음
                mine = max(0.0, self.trust() or 0.0)            # 스스로의 느낌이 맞아 온 만큼 그것을 믿는다
                r = (1 - mine) * sensed + mine * guess          # 보상 = 내 느낌 (처음에는 거의 에이전트가 읽어 준 대로)
            gain = max(-1.0, min(1.0, r - item["기대"])) * self.praise
            unk = self.life.vocab.index[UNKNOWN]
            ahead, said, heard = item["앞"], item["말"], item["반응"]
            teach = float("nan") if sensed is None else sensed  # 느낌 예측은 에이전트가 읽어 준 값으로만 바로잡는다
            rows = [self._row(ahead + said + heard[:1],         # 내 말: <나> 표시 뒤의 낱자들에 평가를 싣는다
                              [0.0] * (len(ahead) + 1) + [gain] * (len(said) - 1) + [0.0]),
                    self._row(ahead + said[:2]),                # 말하기 직전 (<나> 표시까지 본 상태)
                    self._row(ahead + said + heard + [unk])]    # 반응까지 들은 뒤
            self.life.reflect([x for x, _ in rows], [w for _, w in rows], [teach] * 3)
            self.judged += 1
            if item.get("물음"):                                # 이 대화를 겪은 일로 남긴다 (나중에 비슷한 말을 들으면 떠올린다)
                self.episodes = (self.episodes + [{"물음": item["물음"], "대답": item["글"], "느낌": round(r, 2)}])[-3000:]
            if sensed is not None:
                self.agree = (self.agree + [(guess, sensed)])[-200:]
            self._log({"종류": "평가", "말": item["글"], "반응": item["반응 글"],
                       "에이전트가 읽은 마음": sensed, "스스로 느낀 것": round(guess, 2),
                       "스스로의 몫": round(mine, 2), "느낌": round(r, 2),
                       "기대": round(item["기대"], 2), "평가": round(gain, 2),
                       "까닭": (answer or {}).get("reason", "스스로의 느낌")})

    def trust(self):
        """스스로의 느낌 예측이 받은 점수와 얼마나 맞는지 (상관계수, -1~1). 자료가 모자라면 None."""
        if len(self.agree) < 30:
            return None
        a, b = zip(*self.agree)
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        va, vb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
        if va < 1e-9 or vb < 1e-9:
            return None
        return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb) ** 0.5

    # ---- 성장 설계 에이전트 ----

    def _consult(self):
        """자랄 때 시험해 볼 후보를 미리 받아 둔다. 시험을 한 번 치를 때마다 새로 묻는다."""
        life = self.life
        if (self.inventor and not self.inventing and len(life.trials) >= 3
                and len(life.trials) - self.invented_at >= 5 and self.inventor.ready()):
            self.inventing, self.invented_at = True, len(life.trials)     # 시험을 다섯 번 치를 때마다 발명을 하나 맡긴다
            report = self._report()
            self.inventor.invent(report, lambda a: self._invented(a, report))
        if life.suggested or life.step < 300:
            return
        if not self.architect or not self.architect.ready():
            life.suggested = self._untried()                    # 설계 에이전트가 없어도 발명된 부품은 시험에 올린다
        elif not self.asking and len(life.trials) != self.advised_at:
            self.asking, self.advised_at = True, len(life.trials)
            self.architect.advise(self._report(), self._advised)

    # ---- 부품 발명 에이전트 ----

    def _tries(self, kind):
        """그 발명이 복사본 시험에 오른 기록: [이득, ...]"""
        return [c["이득"] for t in self.life.trials for c in t["후보"] if f"'{kind}'" in c["후보"]]

    def _untried(self):
        """아직 시험에 세 번 오르지 않은 발명들을 성장 후보로."""
        return [{"what": inv["kind"], "where": inv["where"]} for inv in self.inventions
                if len(self._tries(inv["kind"])) < 3]

    def _invented(self, answer, report, second=False):
        """에이전트가 써 온 코드를 파일로 남기고, 검사와 격리 시험을 거쳐 통과하면 부품 목록에 올린다.
        떨어지면 까닭을 알려 주고 한 번 더 맡긴다. (에이전트의 일꾼 쪽에서 돈다. 아이의 배움을 막지 않는다)"""
        if not answer:
            self.inventing = False
            return
        kind = "".join(ch for ch in answer["name"] if ch.isalnum())[:12] or "새부품"
        while kind in PARTS:
            kind += "2"
        folder = self._path("parts")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, kind + ".py")
        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(f"# {ln}\n" for ln in answer["idea"].splitlines()) + answer["code"].strip() + "\n")
        result = invent.test_file(path)
        with self.lock:
            self._log({"종류": "부품 발명", "이름": kind, "생각": answer["idea"], "시험": result,
                       "파일": path if result["ok"] else path + ".rejected"})
            if result["ok"]:
                invent.register(kind, answer["code"])
                self.inventions.append({"kind": kind, "idea": answer["idea"], "where": answer["where"],
                                        "code": answer["code"], "weights": result.get("weights")})
                self.life.suggested = self.life.suggested + self._untried()[-1:]
        if not result["ok"]:
            os.replace(path, path + ".rejected")                # 떨어진 코드도 읽어 볼 수 있게 남겨 둔다
            if not second and self.inventor.ready():
                self.inventor.invent(report, lambda a: self._invented(a, report, True),
                                     failed={"why": result["why"], "code": answer["code"]})
                return
        self.inventing = False

    def _report(self):
        life, brain = self.life, self.life.brain
        parts = [{"흐름": brain.flow()}]
        for kind, i in brain.order:
            if kind == "기본":
                a, m = brain.blocks[i].attn, brain.blocks[i].mlp
                parts.append({"종류": "기본 블록", "block": i, "머리": int(a.alive.sum()),
                              "노드": int(m.alive.sum()),
                              "거의 안 쓰이는 노드": int((m.use[m.alive] < 0.01).sum())})
            else:
                spec = brain.extra_specs[i]
                parts.append({"종류": spec["kind"], **spec["kw"]})
        ctl = life.controller
        return {
            "배운 횟수": life.step, "가중치 수": brain.cost(), "사전(낱자 종류)": len(life.vocab),
            "구조 (입력 쪽 -> 출력 쪽)": parts,
            "최근 오차 (낱자당 비트)": round(sum(self.errors) / len(self.errors), 3) if self.errors else None,
            "요구 (새 노드나 머리가 낼 수 있는 효과, 블록별)": {
                kind: {str(i): round(v, 4) for i, v in d.items()} for kind, d in life.last_demand.items()},
            "조절기": {"효과 없이 자란 횟수(연속)": getattr(ctl, "misses", None),
                    "제동 배수": getattr(ctl, "backoff", None)},
            "성장 기록 (최근)": [{"배운 횟수": e["step"], "까닭": e["why"], "한 일": e.get("한 일", e["what"])}
                           for e in life.events[-8:]],
            "시험 기록 (최근)": life.trials[-6:],
            "이어 본 꼴의 기록": life.wire_log[-30:],
            "지금 붙여 두고 지켜보는 블록": life.settling,
            "스스로 고르는 몫 (0~1)": round(life.wire_share(), 2),
            "발명된 부품 (이전의 발명과 그 결과)": [
                {"이름": inv["kind"], "생각": inv["idea"], "가중치": inv.get("weights"),
                 "복사본 시험에서의 이득": self._tries(inv["kind"]),
                 "붙었는가": inv["kind"] in brain.size()["부품"]} for inv in self.inventions],
            "아이가 혼자 내놓은 말": [self.mumble(60) for _ in range(4)],
            "최근 대화": [f"{who}: {text}" for who, text in self.turns[-6:]],
        }

    def _advised(self, plan):
        with self.lock:
            self.asking = False
            if plan and plan.get("wire"):
                self.life.wire_hint = plan["wire"]              # 다음에 블록을 붙여 둘 때 이을 꼴
            if plan and (plan["candidates"] or plan.get("wire")):
                self.life.suggested = plan["candidates"] + self._untried()
                self._log({"종류": "설계 제안", "읽기": plan["reading"], "후보": plan["candidates"],
                           **({"이을 꼴": {**plan["wire"], "read": [str(r) for r in plan["wire"]["read"]]}} if plan.get("wire") else {})})

    @torch.no_grad()
    def _babble(self, context, length):
        """맥락 뒤에 올 낱자를 확률대로 하나씩 뽑는다. 줄이 끝나거나 출처 표시가 나오면 멈춘다."""
        vocab, brain = self.life.vocab, self.life.brain
        ids, said = list(context), []
        for _ in range(length):
            ctx = torch.tensor([ids[-brain.cfg.context:]], device=self.device)
            nxt = torch.multinomial(brain(ctx, len(vocab))[0, -1].softmax(-1), 1).item()
            if nxt < SPECIALS or vocab.tokens[nxt] == "\n":
                if said:
                    break
                continue                            # 아직 아무 말도 안 했으면 다시 뽑는다
            ids.append(nxt)
            said.append(nxt)
        return said

    def breath(self):
        """지금 한 번에 낼 수 있는 낱자 수. 처음에는 12개(서너 글자). 스스로 통하는 대답을 내는 비율만큼 80개까지 길어진다."""
        return self.breath_fixed or min(80, 12 + int(68 * (self.fluency() or 0.0)))

    def _utter(self, ctx, limit=None):
        """숨이 닿는 데까지 말한다. 숨이 차서 끊겼으면 글자가 되다 만 낱자는 삼킨다."""
        limit = limit or self.breath()
        ids = self._babble(ctx, limit)
        said = show(ids, self.life.vocab)
        if len(ids) >= limit:
            said = re.sub(r"[ㄱ-ㅣ\s]+$", "", said) or said
        return said

    def speak(self, length=None):
        with self.lock:
            ahead = self._context()
            ctx = ahead + [self.life.vocab.index[ME]]
            hope = self.life.brain.feeling(ctx)                         # 말하기 전의 기대
            said = self._utter(ctx, length)
            n = self._feed(ME, said + "\n", 0.0)        # 자기 말은 따라 배우지 않는다. 평가가 오면 그때 배운다
            self.count["말함"] += n
            asked = [t for who, t in self.turns if who == "양육자"]
            self.last = {"앞": ahead[-self.life.cfg.window:], "말": self.buf[-(n + 1):], "글": said, "기대": hope,
                         "물음": asked[-1] if asked else None}
            self.turns = (self.turns + [("아이", said)])[-8:]
            self._learn()
            self._log({"종류": "말함", "글": said})
            return said

    def mumble(self, length=80):
        """혼잣말: 아무 맥락 없이 내놓는 말. 흐름에 남기지 않는다."""
        with self.lock:
            return show(self._babble([self.life.vocab.index[TEXT]], length), self.life.vocab)

    # ---- 읽기 ----

    def books(self):
        names = sorted(n for n in os.listdir(self.library) if n.lower().endswith(".txt"))
        for n in names:
            t = os.path.getmtime(os.path.join(self.library, n))
            if n not in self.texts or self.texts[n][0] != t:
                with open(os.path.join(self.library, n), encoding="utf-8-sig", errors="replace") as f:
                    self.texts[n] = [t, f.read()]
        return [n for n in names if self.texts[n][1].strip()]

    def read(self, chars=None):
        """읽을 글 하나를 골라 지난번에 멈춘 곳부터 조금 읽는다. 읽은 낱자 수를 돌려준다."""
        with self.lock:
            chars = chars or max(2000, self.read_batch * self.life.cfg.window // 2)    # 한 번에 배울 만큼 (글자 하나는 낱자 두 개 남짓)
            books = self.books()
            if not books:
                return 0
            # 글의 길이에 비례해서 고른다 (작은 글만 되풀이해 읽지 않도록). 스스로 고르기는 뒤 단계
            name = self.rng.choices(books, weights=[len(self.texts[b][1]) for b in books])[0]
            text = self.texts[name][1]
            start = self.places.get(name, 0)
            if start >= len(text):
                start = 0                           # 다 읽었으면 처음부터 다시
            piece = text[start:start + chars]
            self.places[name] = start + len(piece)
            n = self._feed(TEXT, piece, 1.0)
            self.count["읽음"] += n
            self._learn()
            self.reading[name] = self.reading.get(name, 0) + len(piece)
            if time.time() - self.reading_at >= 60:
                self._log_reading()
            return n

    def _log_reading(self):
        """읽기는 아주 잦아서 1분에 한 번씩 모아서 기록한다."""
        if self.reading:
            self._log({"종류": "읽음", "글자 수": self.reading,
                       "오차": round(sum(self.errors) / len(self.errors), 3) if self.errors else None})
        self.reading, self.reading_at = {}, time.time()

    # ---- 기록 ----

    def _log(self, item):
        with open(self._path("experience.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"시각": time.strftime("%Y-%m-%d %H:%M:%S"), "배운 횟수": self.life.step,
                                **item}, ensure_ascii=False) + "\n")

    def _diary(self):
        """성장 일지: 그 시점의 오차, 크기, 그리고 혼자 내놓은 말 한 줄."""
        self.diary_at = self.life.step
        with open(self._path("diary.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"시각": time.strftime("%Y-%m-%d %H:%M:%S"), **self.status(),
                                "혼잣말": self.mumble(60)}, ensure_ascii=False) + "\n")

    def status(self):
        with self.lock:
            size, cfg = self.life.brain.size(), self.life.brain.cfg
            return {"배운 횟수": self.life.step,
                    "오차": round(sum(self.errors) / len(self.errors), 3) if self.errors else None,
                    "블록": size["블록"], "머리": sum(size["머리"]), "노드": sum(size["노드"]),
                    "노드 자리": cfg.nodes_max, "사전": len(self.life.vocab),
                    "부품": size["부품"], "자란 횟수": len(self.life.events), "기억": self.life.mem_n,
                    "겪은 낱자": dict(self.count), "평가받은 말": self.judged,
                    "느낌 예측이 맞는 정도": None if self.trust() is None else round(self.trust(), 2),
                    "스스로 통하는 대답을 낸 비율": self.fluency(), "숨(한 번에 내는 낱자 수)": self.breath()}

    def save(self):
        """뇌와 기억을 저장한다. 쓰다가 꺼져도 이전 저장이 망가지지 않게, 다 쓴 뒤에 바꿔 놓는다."""
        with self.lock:
            self._log_reading()
            self.life.save(self._path("state.tmp"))
            with open(self._path("mind.tmp"), "w", encoding="utf-8") as f:
                json.dump({"past": self.past, "buf": self.buf, "buf_w": self.buf_w,
                           "places": self.places, "count": self.count,
                           "agree": self.agree, "judged": self.judged, "turns": self.turns,
                           "inventions": self.inventions, "invented_at": self.invented_at, "fluent": self.fluent,
                           "episodes": self.episodes, "name": self.name,
                           "practice": self.practice}, f)
            os.replace(self._path("state.tmp"), self._path("state.pt"))
            os.replace(self._path("mind.tmp"), self._path("mind.json"))
