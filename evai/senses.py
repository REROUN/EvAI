"""감각: 귀 -> 풀이 -> 사전.

귀   : 글과 출처(누가 한 말인지)를 그대로 받는다.
풀이 : 글을 낱자로 푼다.            "간다" -> ㄱ ㅏ ㄴ ㄷ ㅏ
사전 : 낱자에 번호를 붙인다.         처음 보는 낱자는 새 번호를 받는다.

이 파일은 PyTorch 없이 동작한다.
"""

# 한글 글자 하나는 (첫소리, 가운뎃소리, 받침)으로 이루어진다.
CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"                 # 첫소리 19개
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"            # 가운뎃소리 21개
# 받침 28가지(없음 포함). 겹받침은 자음 두 개로 풀어 둔다. 예: ㅄ -> ㅂㅅ
JONG = ["", "ㄱ", "ㄲ", "ㄱㅅ", "ㄴ", "ㄴㅈ", "ㄴㅎ", "ㄷ", "ㄹ", "ㄹㄱ", "ㄹㅁ",
        "ㄹㅂ", "ㄹㅅ", "ㄹㅌ", "ㄹㅍ", "ㄹㅎ", "ㅁ", "ㅂ", "ㅂㅅ", "ㅅ", "ㅆ",
        "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
JONG_INDEX = {j: i for i, j in enumerate(JONG) if j}

# 출처 표시. 뜻은 알려 주지 않는다. 모델이 경험으로 익힌다.
USER, ME, TEXT = "<사용자>", "<나>", "<글>"
UNKNOWN = "<모름>"          # 사전이 가득 찼을 때 처음 보는 것을 모아 두는 칸


def to_jamo(text):
    """풀이: 글 -> 낱자 목록. 한글이 아닌 것은 글자 하나를 그대로 둔다."""
    out = []
    for ch in text:
        if "가" <= ch <= "힣":
            n = ord(ch) - 0xAC00
            out.append(CHO[n // 588])
            out.append(JUNG[(n % 588) // 28])
            out.extend(JONG[n % 28])
        else:
            out.append(ch)
    return out


def from_jamo(tokens):
    """조합: 낱자 목록 -> 글. 키보드가 낱자를 글자로 모으는 것과 같은 규칙이다.

    자음 다음에 모음이 오면 새 글자가 시작된다.
    그 뒤의 자음은, 바로 다음이 모음이 아닐 때만 받침이 된다.
    """
    n = len(tokens)

    def is_vowel(k):
        return k < n and tokens[k] in JUNG

    def is_cons(k):
        return k < n and tokens[k] in CHO

    out, i = [], 0
    while i < n:
        if is_cons(i) and is_vowel(i + 1):
            cho, jung = CHO.index(tokens[i]), JUNG.index(tokens[i + 1])
            j, jong = i + 2, 0
            pair = tokens[j] + tokens[j + 1] if is_cons(j) and is_cons(j + 1) else ""
            if pair in JONG_INDEX and not is_vowel(j + 2):      # 겹받침
                jong, j = JONG_INDEX[pair], j + 2
            elif is_cons(j) and not is_vowel(j + 1) and tokens[j] in JONG_INDEX:
                jong, j = JONG_INDEX[tokens[j]], j + 1          # 홑받침
            out.append(chr(0xAC00 + cho * 588 + jung * 28 + jong))
            i = j
        else:
            out.append(tokens[i])       # 조합되지 않는 낱자나 기호는 그대로 둔다
            i += 1
    return "".join(out)


class Vocab:
    """사전: 낱자 <-> 번호. 거의 빈 상태로 시작해, 처음 보는 낱자를 만나면 한 칸 늘어난다.

    태어날 때 들어 있는 것은 출처 표시 3개와 '모름' 칸뿐이다.
    """

    def __init__(self, capacity=512):
        self.capacity = capacity
        self.tokens = []        # 번호 -> 낱자
        self.index = {}         # 낱자 -> 번호
        self.born = []          # 각 낱자를 몇 번째 입력에서 처음 만났는지
        self.seen = 0           # 지금까지 받은 낱자 수
        for tok in (USER, ME, TEXT, UNKNOWN):
            self._add(tok)

    def _add(self, tok):
        self.index[tok] = len(self.tokens)
        self.tokens.append(tok)
        self.born.append(self.seen)

    def __len__(self):
        return len(self.tokens)

    def encode(self, tokens, grow=True):
        """낱자 목록 -> 번호 목록. grow=True면 처음 보는 낱자를 사전에 추가한다."""
        ids = []
        for tok in tokens:
            self.seen += 1
            if tok not in self.index:
                if grow and len(self.tokens) < self.capacity:
                    self._add(tok)
                else:
                    tok = UNKNOWN
            ids.append(self.index[tok])
        return ids

    def decode(self, ids):
        """번호 목록 -> 낱자 목록."""
        return [self.tokens[i] for i in ids]


def perceive(source, text, vocab, grow=True):
    """귀 -> 풀이 -> 사전을 한 번에. 출처 표시를 맨 앞에 붙인 번호 목록을 돌려준다."""
    return [vocab.index[source]] + vocab.encode(to_jamo(text), grow=grow)


def show(ids, vocab):
    """번호 목록을 사람이 읽을 수 있는 글로 되돌린다."""
    return from_jamo(vocab.decode(ids))
