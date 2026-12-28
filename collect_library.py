"""읽을 글 모으기: 자유롭게 쓸 수 있는 한국어 글을 위키문헌, 위키백과, 위키인용집에서 받아 library 폴더에 넣는다.

  위키문헌   : 저작권이 끝난 동화와 시 (방정환의 동화, 김소월과 김영랑의 시 등)
  위키백과   : 아이가 아는 낱말(동물, 음식, 날씨, 가족 등) 항목의 설명          (CC BY-SA)
  위키인용집 : 한국 속담                                                        (CC BY-SA)

두 단계로 나뉜다.
  python collect_library.py fetch     받아서 library_cache 폴더에 원문 그대로 둔다 (천천히 요청한다)
  python collect_library.py fetch wikipedia    위키백과만 다시 받는다
  python collect_library.py build     다듬어서 library 폴더에 .txt로 쓴다

다듬기: 위키 문법을 걷어 내고, 한글과 기본 문장 부호만 남긴다. 한자나 로마자가 섞인 괄호는 지운다.
옛 맞춤법으로 적힌 글(1920~30년대 표기)은 따로 걸러 낸다. 아이가 지금의 맞춤법을 배우게 하기 위해서다.
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

CACHE = "library_cache"
AGENT = "EvAI-library-collector/1.0 (small educational project; low request rate)"

AUTHORS = ["방정환", "윤동주", "권태응", "현덕", "김소월", "김영랑", "이상화", "한용운", "이육사", "주요섭", "김유정", "이효석"]
CHILD = {"저자:방정환": "동화", "분류:동화": "동화", "분류:한국의 동요": "시", "저자:김소월": "시", "저자:김영랑": "시"}
# 받기는 넓게 받되 library에는 CHILD에 있는 것만 넣는다. 나머지는 어른 소설이거나(이효석, 한용운, 김유정)
# 원문의 띄어쓰기가 깨져 있어(윤동주) 아이가 읽기에 맞지 않았다.
CATEGORIES = ["동화", "동요", "한국의 동요", "동시", "우화", "이솝 우화", "전래 동화", "민담", "설화", "자장가", "민요"]
SEARCHES = ["이솝", "동화", "옛날이야기"]

WORDS = """개 고양이 소 말 돼지 닭 오리 토끼 호랑이 사자 코끼리 기린 원숭이 곰 여우 늑대 사슴 다람쥐 쥐 양 염소 고래 상어
돌고래 물고기 개구리 거북 뱀 악어 새 참새 까치 비둘기 독수리 부엉이 펭귄 나비 벌 개미 잠자리 매미 거미 달팽이 지렁이
나무 꽃 풀 잎 뿌리 씨앗 소나무 은행나무 단풍나무 장미 해바라기 민들레 무궁화 진달래 개나리 벚꽃 튤립 선인장 버섯
사과 배 포도 딸기 수박 참외 귤 감 복숭아 바나나 토마토 오이 당근 감자 고구마 양파 마늘 배추 무 호박 콩 옥수수 쌀 밀 보리
밥 국 김치 빵 떡 국수 라면 우유 치즈 달걀 고기 생선 두부 김 과자 사탕 초콜릿 아이스크림 물 주스 차 소금 설탕 꿀
해 달 별 지구 하늘 구름 비 눈 바람 번개 천둥 무지개 안개 이슬 서리 얼음 태풍 홍수 가뭄 지진 화산
산 강 바다 호수 섬 숲 들 사막 동굴 폭포 바위 모래 흙 돌 불 공기
봄 여름 가을 겨울 아침 낮 저녁 밤 하루 주 달력 시계 시간 설날 추석 생일 어린이날 크리스마스 방학
가족 어머니 아버지 할머니 할아버지 형제 자매 아기 어린이 친구 선생님 이웃 사람
머리 얼굴 눈 코 입 귀 이 혀 목 어깨 팔 손 손가락 다리 발 배 등 심장 피 뼈 피부 머리카락
집 방 문 창문 지붕 부엌 화장실 침대 의자 책상 식탁 이불 베개 거울 시계 전화 텔레비전 냉장고 세탁기 컴퓨터
옷 바지 치마 신발 양말 모자 장갑 우산 가방 안경 한복
학교 교실 책 공책 연필 지우개 가위 풀 종이 그림 색 숫자 글자 한글 노래 춤 놀이 장난감 공 인형 연 팽이 윷놀이 숨바꼭질
자동차 버스 기차 지하철 비행기 배 자전거 오토바이 트럭 길 다리 신호등 공항 항구 역
병원 의사 간호사 약 감기 경찰 소방관 농부 어부 요리사 가게 시장 돈 은행 우체국 편지 도서관 박물관 공원 놀이터 동물원
대한민국 서울 한강 태극기 애국가 세종대왕 한글날 한옥 김장 농사 논 밭 어촌 마을 도시
잠 꿈 웃음 울음 사랑 우정 인사 약속 거짓말 용기 친절 걸음 달리기 수영 축구 야구 농구 줄넘기 운동 건강 목욕 양치질
빨강 파랑 노랑 초록 하양 검정 원 삼각형 사각형 하나 둘 셋 덧셈 뺄셈 길이 무게
소리 빛 그림자 열 전기 자석 물 얼음 수증기 공룡 화석 우주 태양 달 로켓 로봇""".split()


def api(site, **params):
    """위키 API를 부른다. 요청 사이에 쉬고, 너무 잦다고 막히면 기다렸다가 다시 한다."""
    params.update(format="json", formatversion=2, maxlag=5)
    url = f"https://ko.{site}.org/w/api.php?" + urllib.parse.urlencode(params)
    for attempt in range(8):
        time.sleep(1.2)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=40) as r:
                data = json.load(r)
            if "error" in data and data["error"].get("code") == "maxlag":
                time.sleep(10)
                continue
            return data
        except urllib.error.HTTPError as e:
            wait = int(e.headers.get("Retry-After") or 0) or 20 * (attempt + 1)
            print(f"  {e.code}: {wait}초 기다림", flush=True)
            time.sleep(min(wait, 180))
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"  연결 오류: {e}", flush=True)
            time.sleep(15)
    return {}


def listing(site, key, **params):
    """이어지는 목록을 끝까지 받는다."""
    out, cont = [], {}
    while True:
        r = api(site, action="query", **params, **cont)
        q = r.get("query", {})
        if key == "links":
            for p in q.get("pages", []):
                out += [x["title"] for x in p.get("links", [])]
        else:
            out += [x["title"] for x in q.get(key, [])]
        if "continue" not in r:
            return out
        cont = {k: v for k, v in r["continue"].items() if k != "continue"}


def texts(site, titles):
    """글의 원문(위키 문법)을 50개씩 묶어 받는다. {제목: 원문}"""
    out = {}
    for i in range(0, len(titles), 50):
        r = api(site, action="query", prop="revisions", rvprop="content", rvslots="main",
                titles="|".join(titles[i:i + 50]))
        for p in r.get("query", {}).get("pages", []):
            if p.get("revisions"):
                out[p["title"]] = p["revisions"][0]["slots"]["main"]["content"]
        print(f"  {site}: {min(i + 50, len(titles))}/{len(titles)}", flush=True)
    return out


def save(name, data):
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(CACHE, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def load(name):
    path = os.path.join(CACHE, name + ".json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fetch_wikisource():
    # ---- 위키문헌: 저자 문서와 분류에서 글 제목을 모으고, 원문을 받는다 ----
    found = {}                                              # 제목 -> 어디서 찾았는지
    for a in AUTHORS:
        for t in listing("wikisource", "links", prop="links", titles="저자:" + a, plnamespace=0, pllimit=500):
            found.setdefault(t, "저자:" + a)
        print(f"저자 {a}: 지금까지 {len(found)}편", flush=True)
    for c in CATEGORIES:
        for t in listing("wikisource", "categorymembers", list="categorymembers", cmtitle="분류:" + c,
                         cmnamespace=0, cmlimit=500):
            found.setdefault(t, "분류:" + c)
        print(f"분류 {c}: 지금까지 {len(found)}편", flush=True)
    for s in SEARCHES:
        for t in listing("wikisource", "search", list="search", srsearch="intitle:" + s, srnamespace=0, srlimit=100):
            found.setdefault(t, "찾기:" + s)
    save("wikisource_titles", found)
    pages = texts("wikisource", sorted(found))
    more = {}                                               # 모음집이면 그 안의 글(아래 문서)도 한 단계 받는다
    for title, raw in pages.items():
        for link in re.findall(r"\[\[(/[^\]|#]+|" + re.escape(title) + r"/[^\]|#]+)", raw):
            sub = (title + link if link.startswith("/") else link).rstrip("/").strip()
            if sub not in pages:
                more[sub] = found[title]
    print(f"모음집 안의 글 {len(more)}편", flush=True)
    pages.update(texts("wikisource", sorted(more)))
    found.update(more)
    save("wikisource_titles", found)
    save("wikisource", pages)


def fetch_wikipedia():
    """위키백과: 아이가 아는 낱말 항목의 본문. 넘겨주기를 따라가서 받는다."""
    words, pages = sorted(set(WORDS)), {}
    for i in range(0, len(words), 50):
        r = api("wikipedia", action="query", prop="revisions", rvprop="content", rvslots="main", redirects=1,
                titles="|".join(words[i:i + 50]))
        for p in r.get("query", {}).get("pages", []):
            if p.get("revisions"):
                pages[p["title"]] = p["revisions"][0]["slots"]["main"]["content"]
        print(f"  위키백과: {min(i + 50, len(words))}/{len(words)}", flush=True)
    save("wikipedia_full", pages)


def fetch(only=None):
    if only in (None, "wikisource"):
        fetch_wikisource()
    if only in (None, "wikipedia"):
        fetch_wikipedia()
    if only in (None, "wikiquote"):
        save("wikiquote", texts("wikiquote", ["한국 속담"]))
    print("받기 끝", flush=True)


# ---------------------------------------------------------------- 다듬기

OLD = re.compile(r"엿습니다|엇습니다|잇섯|업섯|잇슴|업슴|하얏|햇습니다|엿다|잇는|업는|갓습니다|왓습니다|ㅅ가|ᄭ|ᄯ|ᄲ|ㆍ|엿슴|"
                 r"잇서|업서|됏|밧|엇다|갓다|왓다|하엿|되엿|잇스|업스|조흔|만흔|안코|안타|가튼|갓흔|마음것|ᄒ|〮")
WIKI_MAX = 3000                                             # 위키백과 항목 하나에서 쓰는 글자 수의 상한
KEEP = re.compile(r"[^가-힣0-9 .,!?~\n]")


def unwiki(raw):
    """위키 문법을 걷어 낸다."""
    t = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
    t = re.sub(r"<ref[^>]*?/>|<ref.*?</ref>", "", t, flags=re.S)
    t = re.sub(r"<(noinclude|includeonly)>.*?</\1>", "", t, flags=re.S)
    for _ in range(6):                                      # 틀은 겹쳐 있어서 안쪽부터 여러 번 지운다
        t = re.sub(r"\{\{[^{}]*\}\}", "", t)
    t = re.sub(r"\{\|.*?\|\}", "", t, flags=re.S)           # 표
    t = re.sub(r"\[\[(?:분류|파일|File|Image|Category|그림)[^\]]*\]\]", "", t)
    t = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", t)      # [[글|보이는 말]] -> 보이는 말
    t = re.sub(r"\[\[([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+ ?([^\]]*)\]", r"\1", t)
    t = re.sub(r"<[^>]+>", "\n", t)                         # 남은 꼬리표 (poem, br 등)
    t = re.sub(r"'{2,}", "", t)
    t = re.sub(r"^[=]+.*?[=]+\s*$", "", t, flags=re.M)      # 작은 제목
    t = re.sub(r"^[*#:;]+\s*", "", t, flags=re.M)
    return t


def clean(text):
    """한글과 기본 문장 부호만 남긴다. 한자나 로마자가 섞인 괄호는 통째로 지운다."""
    t = re.sub(r"[\(（\[〔][^\)）\]〕\n]{0,80}[\)）\]〕]", "", text)
    t = t.replace("…", ".").replace("·", ", ").replace("“", "").replace("”", "").replace("‘", "").replace("’", "")
    t = t.replace("。", ".").replace("，", ",").replace("―", " ").replace("—", " ").replace("-", " ")
    lines = []
    for line in t.split("\n"):
        kept = KEEP.sub(" ", line)
        kept = re.sub(r" +", " ", kept).strip(" ,")
        kept = re.sub(r" ([.,!?])", r"\1", kept)
        hangul = len(re.findall(r"[가-힣]", kept))
        if hangul < 4 or hangul < 0.6 * len(line.replace(" ", "")):    # 한글이 아닌 것이 많이 깎여 나간 줄은 버린다
            continue
        lines.append(kept)
    return "\n".join(lines)


def old_rate(text):
    """옛 맞춤법 표지가 1,000자에 몇 번 나오는가."""
    return 1000 * len(OLD.findall(text)) / max(1, len(text))


def build(out="library"):
    os.makedirs(out, exist_ok=True)
    found, report = load("wikisource_titles"), {}
    kinds = {"동화": [], "시": []}
    old = []
    for title, raw in sorted(load("wikisource").items()):
        kind = CHILD.get(found.get(title))
        if not kind or "/제" in title:                      # '/제 1장' 꼴은 번역이 어색한 외국 동화라 뺀다
            continue
        body = clean(unwiki(raw))
        if len(body) < 60:
            continue
        if old_rate(body) > 1.5:
            old.append(title)
            continue
        kinds[kind].append((title, body))
    for name, items in kinds.items():
        report[f"위키문헌 {name}"] = {"편": len(items), "글자": sum(len(b) for _, b in items)}
    report["옛 맞춤법이라 뺀 글"] = len(old)

    intro, used = [], []
    for title, raw in sorted(load("wikipedia_full").items()):
        if re.search(r"\{\{\s*(동음이의|disambig|성씨 동음이의)", raw, flags=re.I):     # 뜻이 여럿인 낱말의 안내 문서
            continue
        raw = re.split(r"\n==+\s*(같이 보기|각주|외부 링크|참고 문헌|참고 자료|출처|주해|주석|읽을거리|관련 항목)\s*==+", raw)[0]
        lines = [x for x in clean(unwiki(raw)).split("\n")
                 if len(x) >= 25 and re.search(r"다\.", x)]              # 문장으로 된 줄만 (목록, 표의 조각은 버린다)
        body = "\n".join(lines)[:WIKI_MAX]
        body = body[:body.rfind(".") + 1]
        if len(body) >= 80:
            intro.append(body)
            used.append(title)
    with open(os.path.join(out, "위키백과_낱말 설명.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(intro) + "\n")
    report["위키백과_낱말 설명"] = {"편": len(intro), "글자": sum(map(len, intro))}

    sayings = []
    for raw in load("wikiquote").values():
        for line in clean(unwiki(raw)).split("\n"):
            if 6 <= len(line) <= 60 and line not in sayings and not re.search(r"속담|참고", line):
                sayings.append(line)
    report["위키인용집 속담"] = {"편": len(sayings), "글자": sum(map(len, sayings))}
    # 동화, 시, 속담은 한 파일로 합친다. 작은 파일이 따로 있으면 그것만 되풀이해 읽게 되기 때문이다.
    with open(os.path.join(out, "위키문헌_동화와 시.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join([b for k in kinds.values() for _, b in k] + ["\n".join(sayings)]) + "\n")

    with open(os.path.join(out, "출처.md"), "w", encoding="utf-8") as f:
        f.write("# 읽을 글의 출처\n\ncollect_library.py로 받아 다듬은 글입니다. 한글과 기본 문장 부호만 남겼습니다.\n\n"
                "- `위키문헌_동화와 시.txt`: 한국어 위키문헌 (https://ko.wikisource.org). 저작권이 끝났거나 자유 이용이 허락된 글.\n"
                "  끝에 한국어 위키인용집 (https://ko.wikiquote.org, CC BY-SA 4.0)의 속담이 붙어 있습니다.\n"
                "- `위키백과_낱말 설명.txt`: 한국어 위키백과 (https://ko.wikipedia.org) 항목의 본문 앞부분. CC BY-SA 4.0.\n"
                "\n"
                "## 위키문헌에서 받은 글\n\n"
                + "\n".join(f"- {t} ({found.get(t, '')})" for k in kinds.values() for t, _ in k) + "\n\n"
                "## 위키백과에서 받은 항목\n\n" + ", ".join(used) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return old


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["fetch"]:
        fetch(*sys.argv[2:3])
    elif sys.argv[1:2] == ["build"]:
        build(*sys.argv[2:3])
    else:
        print(__doc__)
