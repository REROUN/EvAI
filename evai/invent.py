"""발명된 부품: 에이전트가 코드로 써 온 새 부품을 검사하고, 시험하고, 부품 목록에 올린다.

에이전트가 쓴 코드를 이 PC에서 실행하게 되므로 세 겹으로 막는다.
  1. 코드 검사 (check_code): 실행하기 전에 글자로만 읽어서, 파일, 인터넷, 다른 프로그램에 닿을 수 있는
     표현(import, open, eval, 밑줄로 시작하는 이름 등)이 하나라도 있으면 받지 않는다.
  2. 격리 시험 (test_file): 따로 띄운 프로그램 안에서 만들어 돌려 본다. 멈추거나 죽어도 아이는 영향이 없다.
     뒤의 낱자를 미리 보지 않는지, 부를 때마다 같은 답인지, 크기와 속도가 한도 안인지 등을 본다.
  3. 감싸기 (Invented): 에이전트의 코드는 '특징'만 내놓고, 메모지에 더하는 일은 이쪽에서 한다.
     출력 가중치를 0에서 시작하므로, 어떤 코드든 붙이는 순간에는 아이의 답이 바뀌지 않는다.
그 뒤에도 실제로 붙는 것은 복사본 시험에서 다른 후보들을 이겼을 때뿐이다.

이것은 완벽한 격리(샌드박스)는 아니다. 검사를 통과한 코드는 아이와 같은 프로그램 안에서 돈다.
코드는 life/parts 폴더에 글로 남으므로 사람이 읽어 볼 수 있다.

따로 실행:  python -m evai.invent 파일.py     (그 파일의 부품을 시험하고 결과를 JSON으로 찍는다)
"""

import ast
import json
import math
import os
import subprocess
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .brain import PARTS, Norm

MAX_WEIGHTS = 40000         # 부품 하나의 가중치 상한
MAX_CODE = 6000             # 코드 길이 상한 (글자)
MAX_MS = 400                # 배우기 한 번(16묶음 x 64낱자)에 걸려도 되는 시간 (CPU, 밀리초)

BANNED_NAMES = {"eval", "exec", "compile", "open", "input", "breakpoint", "exit", "quit", "help", "globals",
                "locals", "vars", "dir", "getattr", "setattr", "delattr", "hasattr", "type", "object", "memoryview",
                "classmethod", "staticmethod", "property", "print", "id", "callable", "iter", "next"}
BANNED_ATTRS = {"load", "save", "hub", "jit", "utils", "package", "onnx", "multiprocessing", "distributed",
                "from_file", "serialization", "storage", "backends", "library", "classes", "ops", "compile",
                "cuda", "cpu", "to", "numpy", "tolist", "item", "share_memory", "register_forward_hook",
                "register_buffer", "register_module", "add_module", "apply", "state_dict", "load_state_dict",
                "manual_seed", "seed", "set_default_dtype", "set_default_device", "set_num_threads", "func"}
SAFE_BUILTINS = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
                 for k in ("range", "len", "int", "float", "min", "max", "abs", "sum", "super", "isinstance",
                           "tuple", "list", "dict", "enumerate", "zip", "bool", "round", "reversed", "sorted",
                           "__build_class__")}


def _loaded_only(name, globals=None, locals=None, fromlist=(), level=0):
    """PyTorch의 안쪽 코드가 계산 도중 자기 모듈을 찾을 때 쓰는 통로. 이미 불러와 있는 모듈만 돌려주고,
    새로 불러오지는 않는다. (부품의 코드는 import도, 밑줄로 시작하는 이름도 쓸 수 없어 이것을 직접 부를 수 없다)"""
    if level or name not in sys.modules:
        raise ImportError(f"발명된 부품 안에서는 새 모듈을 불러올 수 없습니다: {name}")
    return __import__(name, globals, locals, fromlist, level)


def check_code(code):
    """코드를 실행하지 않고 읽어서 검사한다. 문제가 있으면 그 까닭을, 없으면 None을 돌려준다."""
    if len(code) > MAX_CODE:
        return f"코드가 너무 깁니다 ({len(code)}자, 한도 {MAX_CODE}자)"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"문법 오류: {e.msg} ({e.lineno}번째 줄)"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return "import는 쓸 수 없습니다 (torch, nn, F, math는 이미 주어져 있습니다)"
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom,
                             ast.While, ast.Try, ast.Raise, ast.Delete)):
            return f"쓸 수 없는 문장입니다: {type(node).__name__}"
        name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else \
            node.name if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else None
        if name is None:
            continue
        if name.startswith("_") and name != "__init__":
            return f"밑줄로 시작하는 이름은 쓸 수 없습니다: {name}"
        if isinstance(node, ast.Name) and name in BANNED_NAMES:
            return f"쓸 수 없는 이름입니다: {name}"
        if isinstance(node, ast.Attribute) and name in BANNED_ATTRS:
            return f"쓸 수 없는 기능입니다: .{name}"
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    if [n.name for n in classes] != ["Part"] or len(tree.body) != 1:
        return "코드는 'class Part(nn.Module)' 하나만 담아야 합니다"
    methods = {n.name for n in classes[0].body if isinstance(n, ast.FunctionDef)}
    if not {"__init__", "forward"} <= methods:
        return "Part에는 __init__(self, width)와 forward(self, x)가 있어야 합니다"
    return None


def build(code):
    """검사를 통과한 코드에서 Part 클래스를 꺼낸다. 주어지는 이름은 torch, nn, F, math와 몇 가지 기본 함수뿐이다."""
    why = check_code(code)
    if why:
        raise ValueError(why)
    space = {"__builtins__": {**SAFE_BUILTINS, "__import__": _loaded_only}, "__name__": "invented", "torch": torch, "nn": nn, "F": F, "math": math}
    exec(compile(code, "<발명된 부품>", "exec"), space)       # 검사를 통과한 코드만 여기까지 온다
    return space["Part"]


class Invented(nn.Module):
    """발명된 부품을 감싼 것. 안쪽(에이전트의 코드)은 특징만 내놓고, 메모지에 더하는 일은 여기서 한다."""

    def __init__(self, width, cls, kind):
        super().__init__()
        self.kind = kind
        self.norm = Norm(width)
        self.inner = cls(width)
        self.out = nn.Parameter(torch.zeros(int(self.inner.hidden), width))     # 출력 가중치 (0으로 시작)

    def forward(self, x):                                   # x: (B, T, W)
        return x + self.inner(self.norm(x)) @ self.out


class Factory:
    """부품 목록(PARTS)에 올라가는 것: 부르면 그 부품을 하나 만든다. 코드를 함께 지니고 있어 저장할 때 따라간다."""

    def __init__(self, kind, code):
        self.kind, self.code, self.cls = kind, code, build(code)

    def __call__(self, width, **kw):
        return Invented(width, self.cls, self.kind)


def register(kind, code):
    """부품 목록에 올린다. (이미 시험을 통과한 코드, 또는 저장해 둔 코드에 쓴다. 코드 검사는 다시 한다)"""
    PARTS[kind] = Factory(kind, code)


def run_tests(code, width=64):
    """부품을 만들어 돌려 본다. {"ok", "why", "weights", "hidden", "ms"}.  격리 시험에서 부른다."""
    torch.manual_seed(0)
    part = Invented(width, build(code), "시험")
    hidden = part.inner.hidden
    if not isinstance(hidden, int) or not 8 <= hidden <= 256:
        return {"ok": False, "why": f"hidden은 8~256의 정수여야 합니다 (지금 {hidden!r})"}
    weights = sum(p.numel() for p in part.parameters())
    if weights > MAX_WEIGHTS:
        return {"ok": False, "why": f"가중치가 너무 많습니다 ({weights}개, 한도 {MAX_WEIGHTS}개)"}
    if any(True for _ in part.inner.buffers()):
        return {"ok": False, "why": "부품 안에 가중치가 아닌 저장 값(buffer)을 둘 수 없습니다"}
    info = {"weights": weights, "hidden": hidden}

    def fail(why):
        return {"ok": False, "why": why, **info}

    x = torch.randn(3, 64, width)
    if not torch.equal(part(x), x):
        return fail("붙인 직후(출력 가중치 0)에 메모지가 바뀝니다")
    with torch.no_grad():
        part.out.normal_(0, 0.1)
    for B, T in ((1, 1), (2, 7), (3, 64), (1, 256)):
        z = torch.randn(B, T, width)
        h = part.inner(part.norm(z))
        if tuple(h.shape) != (B, T, hidden):
            return fail(f"forward가 내놓은 모양이 ({B}, {T}, {hidden})이 아닙니다: {tuple(h.shape)}")
        if not torch.isfinite(h).all():
            return fail(f"forward가 유한하지 않은 값을 내놓습니다 (낱자 {T}개일 때)")
        if h.abs().max().item() > 30:
            return fail(f"특징의 값이 너무 큽니다 (낱자 {T}개일 때 절댓값 {h.abs().max().item():.0f}, 한도 30)")
    y = part(x)
    part(torch.randn(3, 64, width))                         # 다른 입력을 한 번 넣은 뒤에도
    if not torch.equal(part(x), y):                         # 같은 입력에는 같은 답이어야 한다
        return fail("같은 입력에 다른 답이 나옵니다 (부를 때마다 달라지거나, 앞선 입력을 기억합니다)")
    for t in (63, 20, 1):                                   # t번째 낱자를 바꿔도 그 앞의 답은 그대로여야 한다
        x2 = x.clone()
        x2[:, t:] = torch.randn(3, 64 - t, width)
        if (part(x2)[:, :t] - y[:, :t]).abs().max().item() > 1e-4:
            return fail(f"뒤의 낱자를 미리 봅니다 ({t}번째 낱자를 바꿨더니 그 앞의 답이 달라짐)")
    if (part(x[:1])[0] - y[0]).abs().max().item() > 1e-4:
        return fail("한 묶음의 답이 함께 들어온 다른 묶음에 따라 달라집니다")
    before = x.clone()
    part(x)
    if not torch.equal(x, before):
        return fail("들어온 메모지를 직접 고칩니다")
    part.zero_grad()
    part(x).pow(2).mean().backward()
    for name, p in part.inner.named_parameters():
        if p.grad is None or not torch.isfinite(p.grad).all():
            return fail(f"가중치 {name}이 배움에 쓰이지 않거나 기울기가 유한하지 않습니다")
    if not any(p.grad.abs().sum() > 0 for p in part.inner.parameters()):
        return fail("가중치가 답에 아무 영향을 주지 않습니다")
    z = torch.randn(16, 64, width)
    t0 = time.perf_counter()
    for _ in range(3):
        part.zero_grad()
        part(z).pow(2).mean().backward()
    info["ms"] = round((time.perf_counter() - t0) / 3 * 1000, 1)
    if info["ms"] > MAX_MS:
        return fail(f"너무 느립니다 (배우기 한 번에 {info['ms']}밀리초, 한도 {MAX_MS}밀리초)")
    return {"ok": True, "why": "", **info}


def test_file(path, timeout=90):
    """격리 시험: 따로 띄운 프로그램에서 부품을 시험한다. 멈추거나 죽어도 여기에는 영향이 없다."""
    with open(path, encoding="utf-8") as f:
        why = check_code(f.read())
    if why:
        return {"ok": False, "why": why}
    try:
        done = subprocess.run([sys.executable, "-W", "ignore", "-m", "evai.invent", os.path.abspath(path)],
                              capture_output=True,
                              text=True, encoding="utf-8", timeout=timeout,
                              cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    except subprocess.TimeoutExpired:
        return {"ok": False, "why": f"시험이 {timeout}초 안에 끝나지 않았습니다"}
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"ok": False, "why": "시험 프로그램이 죽었습니다: " + done.stderr.strip()[-300:]}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        with open(sys.argv[1], encoding="utf-8") as f:
            result = run_tests(f.read())
    except Exception as e:                                  # 만들거나 돌리다 난 오류는 그대로 까닭이 된다
        result = {"ok": False, "why": f"{type(e).__name__}: {e}"[:400]}
    print(json.dumps(result, ensure_ascii=False))
