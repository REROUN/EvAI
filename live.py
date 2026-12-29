"""켜 두고 키우기. 실행:  python live.py

  - 처음 켜면 태어나기 전 읽기를 한 뒤 대화가 시작된다.
  - 대화를 기다리는 동안에도 library 폴더의 글을 계속 읽으며 배운다.
  - 5분마다, 그리고 끌 때 저장한다. 다시 켜면 이어서 자란다.

  명령:  /상태   지금의 크기와 오차
         /혼잣말  아무 맥락 없이 내놓는 말
         /저장   지금 저장
         /끝     저장하고 끄기

  학습 보조 에이전트 (Claude API. 키는 --env 파일의 CLAUDE_API_KEY에서 읽는다)
    감각 (반응 판단) : 이 아이는 글자밖에 못 보아서 목소리나 표정을 느낄 수 없다. 에이전트가 글에서
                     양육자의 마음을 읽어 그 감각을 대신한다. 아이의 느낌이 맞아 갈수록 몫이 줄어든다.
    길잡이           : 말을 들으면 아이가 대답을 여러 개 속으로 떠올린다. 길잡이가 그 가운데 통하는 것을 짚어 주면
                     아이는 그것을 곱씹어 배운다. 하나도 없으면 예전의 비슷한 대화에서 자기가 한 대답과 그때 받은 느낌을 떠올려 배운다.
                     아이가 스스로 통하는 대답을 내는 비율이 높아지면 뺀다.
    말동무           : (--companion 초 로 켤 때만) 양육자가 그만큼 말이 없으면 대화를 이어 간다. 말을 지어내지 않고
                     양육자가 지금까지 실제로 한 말 가운데서 골라 들려준다.
    성장 설계        : 자랄 때 시험해 볼 부품 후보를 제안한다
    부품 발명        : (--invent로 켤 때만) 지금 없는 새로운 종류의 부품을 코드로 써 온다. 코드 검사와
                     격리 시험을 통과한 것만 후보가 되고, 복사본 시험에서 이겨야 붙는다.
  --no-agents 로 끌 수 있다. 꺼도 아이는 읽기와 대화로 계속 배우고 규칙으로 자란다.
"""

import argparse
import sys
import threading
import time
import traceback

from evai import agents
from evai.mind import Mind

sys.stdout.reconfigure(encoding="utf-8")
if not sys.stdin.isatty():
    sys.stdin.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", default="life", help="뇌와 기록을 두는 폴더")
    ap.add_argument("--library", default="library", help="읽을 글(.txt)을 두는 폴더")
    ap.add_argument("--prenatal", type=int, default=200000, help="태어나기 전에 읽을 낱자 수")
    ap.add_argument("--rest", type=float, default=0.02, help="읽기 사이에 쉬는 시간(초)")
    ap.add_argument("--batch", type=int, default=128,
                    help="글을 읽을 때 한 번에 겪는 묶음 수 (묶음 하나는 낱자 64개). 클수록 같은 시간에 많이 읽는다")
    ap.add_argument("--read", action="store_true",
                    help="한가할 때 읽을 글을 처음부터 차례로 읽는다 (기본은 읽지 않고, 들은 말과 관련된 글만 찾아 배운다)")
    ap.add_argument("--no-read", action="store_true", help=argparse.SUPPRESS)      # 예전 옵션. 이제 기본이라 아무 일도 하지 않는다
    ap.add_argument("--study", type=int, default=8, help="말을 들을 때 떠올려 곱씹는 예전 대답의 수 (0 = 곱씹기를 끔)")
    ap.add_argument("--ponder", type=int, default=30, help="들은 말 하나를 곱씹는 횟수")
    ap.add_argument("--name", default=None, help="아이의 이름 (한 번 정하면 저장된다)")
    ap.add_argument("--companion", type=float, default=0,
                    help="말동무 에이전트: 이 시간(초) 동안 말이 없으면 양육자가 했던 말 가운데서 골라 대화를 이어 간다 (0 = 끔)")
    ap.add_argument("--companion-model", default=agents.MODEL, help="말동무에 쓰는 모델")
    ap.add_argument("--breath", type=int, default=0,
                    help="한 번에 내는 말의 길이(낱자 수). 0이면 스스로 정한다: 12에서 시작해 통하는 말을 할수록 길어진다")
    ap.add_argument("--echo", type=float, default=0.3, help="들은 말을 속으로 따라 하는 세기 (0 = 끔)")
    ap.add_argument("--no-agents", action="store_true", help="학습 보조 에이전트를 쓰지 않는다")
    ap.add_argument("--invent", action="store_true",
                    help="부품 발명 에이전트를 켠다 (에이전트가 쓴 코드를 검사와 격리 시험 뒤에 이 PC에서 실행한다)")
    ap.add_argument("--inventor-model", default=agents.MODEL, help="부품 발명에 쓰는 모델")
    ap.add_argument("--env", default="../Ina/.env", help="CLAUDE_API_KEY가 들어 있는 파일")
    ap.add_argument("--judge-model", default=agents.MODEL, help="반응 판단에 쓰는 모델")
    ap.add_argument("--tutor-model", default=agents.MODEL, help="길잡이에 쓰는 모델")
    ap.add_argument("--no-tutor", action="store_true", help="길잡이 에이전트를 쓰지 않는다 (예전의 비슷한 대화만 떠올려 배운다)")
    ap.add_argument("--tutor-examples", action="store_true",
                    help="통하는 대답이 없을 때 길잡이가 본보기 대답을 지어 준다 (기본은 가리기만 한다)")
    ap.add_argument("--architect-model", default=agents.MODEL, help="성장 설계에 쓰는 모델")
    a = ap.parse_args()

    judge = architect = inventor = tutor = companion = None
    if not a.no_agents:
        client, why = agents.connect(a.env)
        if client:
            judge = agents.ReactionJudge(client, a.judge_model)
            architect = agents.Architect(client, a.architect_model)
            print(f"학습 보조 에이전트: 감각({a.judge_model}), 성장 설계({a.architect_model})")
            if not a.no_tutor:
                tutor = agents.Tutor(client, a.tutor_model, examples=a.tutor_examples)
                print(f"  길잡이({a.tutor_model}): 아이가 떠올린 대답 가운데 통하는 것을 짚어 줍니다. 통하는 것이 없으면 "
                      + ("본보기를 지어 줍니다" if a.tutor_examples else "예전의 비슷한 대화를 떠올려 배웁니다"))
            if a.companion:
                companion = agents.Companion(client, a.companion_model)
                print(f"  말동무({a.companion_model}): {a.companion:g}초 동안 말이 없으면 양육자가 했던 말 가운데서 골라 대화를 이어 갑니다")
            if a.invent:
                inventor = agents.Inventor(client, a.inventor_model)
                print(f"  부품 발명({a.inventor_model}): 에이전트가 쓴 코드는 {a.home}/parts 폴더에 남습니다")
            print("  대화 내용과 아이의 상태가 Claude API로 전송됩니다. 끄려면 --no-agents")
        else:
            print(f"학습 보조 에이전트 없이 켭니다: {why}")

    mind = Mind(a.home, a.library, judge=judge, architect=architect, inventor=inventor, echo=a.echo,
                study=a.study, ponder=a.ponder, tutor=tutor, read_batch=a.batch, breath=a.breath)
    if a.name:
        mind.name = a.name
    print(f"장치: {mind.device} | 이름: {mind.name}")
    if mind.born:
        print("새로 태어납니다.")
        if not mind.books():
            print(f"읽을 글이 없습니다. '{a.library}' 폴더에 .txt 파일을 넣으면 읽기 시작합니다.")
        elif a.prenatal:
            print(f"태어나기 전 읽기: {a.prenatal}낱자 (Ctrl+C로 건너뛸 수 있습니다)")
            done, shown = 0, 0
            try:
                while done < a.prenatal:
                    done += mind.read()
                    if done - shown >= a.prenatal / 5:
                        shown = done
                        print(f"  {done}낱자 읽음 | {mind.status()}", flush=True)
            except KeyboardInterrupt:
                print("  읽기를 멈추고 대화로 넘어갑니다.")
            mind.save()
    else:
        print("이어서 자랍니다.")
    print(f"상태: {mind.status()}")
    print("말을 걸어 보세요. (/상태, /혼잣말, /저장, /끝)\n")

    stop = threading.Event()
    quiet = [time.time()]                               # 마지막으로 말이 오간 때

    def shown(text, answer, note):
        quiet[0] = time.time()
        print(f"\n말동무> {text}\n{mind.name}> {answer or '(아무 말도 못 함)'}\n나> ", end="", flush=True)

    def background():
        saved = time.time()
        while not stop.is_set():
            try:
                busy = mind.ponder()                    # 최근에 들은 말을 곱씹는다
                if a.read:
                    busy = bool(mind.read()) or busy
                if companion and time.time() - quiet[0] >= a.companion:
                    quiet[0] = time.time()
                    mind.converse(companion, shown)     # 양육자가 말이 없으면 말동무가 이어 간다
                if not busy:
                    stop.wait(0.5)
                if time.time() - saved > 300:
                    mind.save()
                    saved = time.time()
            except Exception:
                print("\n[읽는 중에 오류가 났습니다. 읽기를 멈춥니다. 대화는 계속할 수 있습니다.]")
                traceback.print_exc()
                return
            stop.wait(a.rest)

    t = threading.Thread(target=background, daemon=True)
    t.start()
    try:
        while True:
            try:
                line = input("나> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in ("/끝", "/exit", "/quit", "exit", "quit"):
                break
            if line == "/상태":
                print(mind.status())
                for ag in (judge, tutor, companion, architect, inventor):
                    if ag:
                        print(f"  {ag.name}: {ag.status()}")
            elif line == "/저장":
                mind.save()
                print("저장했습니다.")
            elif line == "/혼잣말":
                print("  " + mind.mumble())
            elif line.startswith("/"):
                print("명령: /상태, /혼잣말, /저장, /끝")
            else:
                quiet[0] = time.time()
                mind.hear(line)
                print(f"{mind.name}> " + (mind.speak() or "(아무 말도 못 함)"))
                quiet[0] = time.time()
    except KeyboardInterrupt:
        pass
    stop.set()
    t.join()
    mind.save()
    print(f"\n저장하고 끕니다. {mind.status()}")


if __name__ == "__main__":
    main()
