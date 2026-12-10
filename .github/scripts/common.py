"""pr_reviewer.py / learn.py 공용 헬퍼: gh CLI 호출과 LLM 호출 (외부 의존성 없음)."""
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request

ANTHROPIC_DEFAULT_MODEL = "claude-sonnet-5-5"


def gh(*args, check=True, stdin=None):
    """gh CLI를 실행하고 stdout을 반환한다."""
    result = subprocess.run(
        ["gh", *args], input=stdin, capture_output=True, text=True, check=False
    )
    if check and result.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} 실패: {result.stderr.strip()}")
    return result.stdout


def gh_json(*args):
    return json.loads(gh(*args) or "null")


def gh_api_paginated(path):
    """gh api --paginate 결과(여러 JSON 배열)를 하나의 리스트로 합친다."""
    out = gh("api", "--paginate", "--slurp", path)
    return [item for page in json.loads(out) for item in page]


def is_bot(user):
    user = user or {}
    return user.get("type") == "Bot" or user.get("login", "").endswith("[bot]")


def read_text(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def _post(url, headers, body):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json", **headers},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def repo_name():
    """owner/repo. Actions에서는 GITHUB_REPOSITORY, 내 PC에서는 현재 폴더의 gh 저장소."""
    return os.environ.get("GITHUB_REPOSITORY") or gh(
        "repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"
    ).strip()


def llm_available():
    return bool(
        os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or shutil.which("claude")
    )


def _claude_cli(system, prompt, model):
    """Claude Code CLI(claude -p)로 호출한다. API 키 대신 로그인된 구독 계정
    (Actions에서는 CLAUDE_CODE_OAUTH_TOKEN)을 쓴다.
    diff 안의 지시문이 실행되지 않도록 도구·MCP·스킬을 모두 끄고, 프로젝트 설정을
    읽지 않도록 임시 폴더에서 실행한다."""
    args = [
        "claude", "-p",
        "--tools", "",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--system-prompt", system,
        "--output-format", "text",
    ]
    if model:
        args += ["--model", model]
    result = subprocess.run(
        args, input=prompt, capture_output=True, text=True,
        cwd=tempfile.gettempdir(), timeout=600, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"claude CLI 실패: {(result.stderr or result.stdout).strip()[:300]}")
    return result.stdout


def call_llm(system, prompt, max_tokens=4000):
    """다음 순서로 처음 사용 가능한 LLM을 호출한다.
    1. ANTHROPIC_API_KEY → Claude API
    2. OPENAI_API_KEY → OpenAI API (LLM_MODEL 필수)
    3. claude CLI → Claude Code 구독 계정 (API 키 불필요)
    모델은 LLM_MODEL 환경변수로 바꿀 수 있다."""
    model = os.environ.get("LLM_MODEL")
    if os.environ.get("ANTHROPIC_API_KEY"):
        data = _post(
            "https://api.anthropic.com/v1/messages",
            {
                "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                "anthropic-version": "2023-06-01",
            },
            {
                "model": model or ANTHROPIC_DEFAULT_MODEL,
                "max_tokens": max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        return "".join(b.get("text", "") for b in data["content"])
    if os.environ.get("OPENAI_API_KEY"):
        if not model:
            raise RuntimeError("OPENAI_API_KEY 사용 시 LLM_MODEL 환경변수를 지정하세요.")
        data = _post(
            "https://api.openai.com/v1/chat/completions",
            {"authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
        )
        return data["choices"][0]["message"]["content"]
    if shutil.which("claude"):
        return _claude_cli(system, prompt, model)
    raise RuntimeError("ANTHROPIC_API_KEY, OPENAI_API_KEY 또는 claude CLI가 필요합니다.")


def parse_json(text):
    """LLM 응답에서 첫 번째 JSON 객체를 꺼낸다 (```json 펜스 허용)."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"LLM 응답에 JSON이 없습니다: {text[:200]}")
    return json.loads(match.group(0))
