"""아기 말: 쉬운 것부터 세 단계의 글을 만들어 낸다.

  1단계 낱말      : 엄마 / 아빠 / 맘마
  2단계 두 낱말   : 엄마 좋아 / 물 줘
  3단계 짧은 문장 : 엄마가 밥을 먹어요.

낱말을 무작위로 조합해 만들기 때문에 같은 글이 반복되지 않는다.
"""

import random

from .senses import to_jamo

WORDS = ["엄마", "아빠", "맘마", "물", "까까", "멍멍", "야옹", "빵빵", "아가", "우유",
         "밥", "코", "눈", "입", "손", "발", "곰", "공", "꽃", "새",
         "해", "달", "별", "집", "차", "책", "배", "귀", "떡", "비",
         "안녕", "응", "까꿍", "빠이", "아야", "짝짝"]

MORE_WORDS = ["할머니", "할아버지", "토끼", "나비", "사과", "바나나", "자동차", "신발", "모자", "양말"]
SAYS = ["좋아", "싫어", "줘", "와", "가", "있어", "없어", "봐", "자", "커",
        "작아", "예뻐", "먹어", "안아", "어디", "여기", "저기", "또"]

WHO = ["엄마", "아빠", "아가", "할머니", "할아버지", "멍멍이", "야옹이", "토끼", "곰", "새"]
DOES = {"먹어요": ["밥", "사과", "바나나", "빵", "떡", "까까"],
        "마셔요": ["물", "우유"],
        "봐요": ["책", "꽃", "별", "달", "새", "나비"],
        "타요": ["차", "자동차"],
        "신어요": ["신발", "양말"],
        "안아요": ["아가", "곰", "토끼"],
        "좋아해요": ["엄마", "아빠", "공", "꽃", "우유", "사과", "책"]}
WHERE = ["집", "방", "밖", "숲", "바다", "학교"]
HOW = ["커요", "작아요", "예뻐요", "귀여워요", "좋아요", "따뜻해요"]


def _josa(word, with_batchim, without):
    """받침이 있으면 with_batchim, 없으면 without을 붙인다. (이/가, 을/를, 은/는)"""
    has = (ord(word[-1]) - 0xAC00) % 28 != 0
    return word + (with_batchim if has else without)


def _line(stage, rng):
    if stage == 1:
        w = rng.choice(WORDS)
        return rng.choice([w, w, w, f"{w} {w}", f"{w}!"])
    if stage == 2:
        return f"{rng.choice(WORDS[:30] + MORE_WORDS)} {rng.choice(SAYS)}"
    kind = rng.randrange(3)
    if kind == 0:
        verb = rng.choice(list(DOES))
        return f"{_josa(rng.choice(WHO), '이', '가')} {_josa(rng.choice(DOES[verb]), '을', '를')} {verb}."
    if kind == 1:
        return f"{_josa(rng.choice(WHO), '은', '는')} {rng.choice(WHERE)}에 {rng.choice(['가요', '있어요'])}."
    return f"{_josa(rng.choice(WHO + WORDS[:30]), '은', '는')} {rng.choice(HOW)}."


def make(stage, n_jamo, seed):
    """stage(1~3)의 글을 낱자 n_jamo개 이상이 될 때까지 만들어 낱자 목록으로 돌려준다."""
    rng = random.Random(seed * 10 + stage)
    out = []
    while len(out) < n_jamo:
        out.extend(to_jamo(_line(stage, rng) + "\n"))
    return out[:n_jamo]


STAGE_NAMES = {1: "낱말", 2: "두 낱말", 3: "짧은 문장"}


# ---- 어려운 실험용: 단계마다 새 낱말 40개씩 ----
# 낱말 수를 수백 개로 늘리려고 글자를 무작위로 조합해 만든 '지어낸 낱말'을 쓴다.
# 문장의 틀(조사, 서술어)은 모든 단계가 함께 쓰고, 낱말만 단계마다 새로 나온다.

_CHO = "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ"
_JUNG = "ㅏㅓㅗㅜㅡㅣㅐㅔㅑㅕ"
_JONG = ["", "", "", "ㄴ", "ㄹ", "ㅁ", "ㅇ", "ㄱ", "ㅂ"]


def _syllable(rng):
    from .senses import CHO, JONG_INDEX, JUNG
    cho, jung, jong = rng.choice(_CHO), rng.choice(_JUNG), rng.choice(_JONG)
    return chr(0xAC00 + CHO.index(cho) * 588 + JUNG.index(jung) * 28 + (JONG_INDEX[jong] if jong else 0))


def lexicon(stages, per_stage=40, seed=1234):
    """단계마다 쓸 지어낸 낱말 목록. 같은 seed면 언제 불러도 같은 낱말이 나온다."""
    rng, seen, out = random.Random(seed), set(), []
    for _ in range(stages):
        words = []
        while len(words) < per_stage:
            w = "".join(_syllable(rng) for _ in range(rng.choice([2, 2, 2, 3, 3])))
            if w not in seen:
                seen.add(w)
                words.append(w)
        out.append(words)
    return out


def make_topic(words, n_jamo, seed):
    """주어진 낱말들로 낱말, 두 낱말, 짧은 문장이 섞인 글을 만든다."""
    rng = random.Random(seed)
    out = []
    while len(out) < n_jamo:
        w, r = rng.choice(words), rng.random()
        if r < 0.3:
            line = w
        elif r < 0.55:
            line = f"{w} {rng.choice(SAYS)}"
        elif r < 0.8:
            line = f"{_josa(w, '은', '는')} {rng.choice(HOW)}."
        else:
            line = f"{_josa(rng.choice(WHO), '이', '가')} {_josa(w, '을', '를')} {rng.choice(list(DOES))}."
        out.extend(to_jamo(line + "\n"))
    return out[:n_jamo]
