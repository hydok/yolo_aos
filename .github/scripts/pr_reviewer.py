"""PR 위험도(Risk Score) 산정 → AI 리뷰 → risk:* 라벨 → Auto-Merge 라우팅.

환경변수
  PR_NUMBER          (필수) 리뷰할 PR 번호
  GITHUB_REPOSITORY  (선택) owner/repo — Actions가 자동 설정, 내 PC에서는 현재 폴더 저장소
  GH_TOKEN           (Actions에서 필수) gh CLI 인증 토큰, 내 PC에서는 gh 로그인 사용
  ANTHROPIC_API_KEY / OPENAI_API_KEY  (선택) 없으면 claude CLI, 그것도 없으면 정적 점수만 사용
  LLM_MODEL          (선택) 모델 이름 덮어쓰기
  DRY_RUN            기본 "true": 자동 머지·APPROVE 대신 라벨과 COMMENT 리뷰만 남김
"""
import json
import os
import re
import sys

from common import call_llm, gh, gh_json, llm_available, parse_json, read_text, repo_name

# Android: 모델 파일(라이선스·용량), 권한 선언, 의존성 버전은 시니어 확인 대상
SENSITIVE_PATHS = [".github/workflows/", ".github/scripts/", "app/src/main/assets/", "AndroidManifest.xml", "gradle/libs.versions.toml"]
TEST_DIRS = {"test", "tests", "__tests__", "spec", "specs", "androidtest"}
DOC_EXT = {".md", ".txt", ".rst", ".png", ".jpg", ".jpeg", ".gif", ".svg"}
CONFIG_EXT = {".json", ".yml", ".yaml", ".toml", ".xml", ".ini", ".cfg", ".conf", ".properties", ".kts", ".pro"}
CONFIG_FILES = {"Dockerfile", "Makefile"}
# 잠금·빌드 산출물: 변경 규모(줄 수·파일 수)에서 제외
GENERATED_FILES = {"package-lock.json", "pnpm-lock.yaml", "go.sum", "Package.resolved", "gradle.lockfile", "bun.lockb"}
GENERATED_SUFFIX = (".lock", ".pbxproj", ".snap", ".min.js", ".min.css", ".map", ".tflite", ".task")
TIERS = [(30, "risk:low", "0e8a16"), (65, "risk:medium", "fbca04"), (100, "risk:high", "d93f0b")]
MAX_DIFF_CHARS = 60_000
LLM_ADJUST_LIMIT = 20


def is_sensitive(path):
    return any(f"/{p}" in f"/{path}" for p in SENSITIVE_PATHS)


def is_test(path):
    """테스트 폴더(tests/, spec/, __tests__/ …) 안에 있거나, 파일 이름이 언어별 테스트 관례
    (test_x.py, x_test.go, x.spec.ts, FooTest.java, user_spec.rb …)를 따르면 테스트 파일이다.
    latest.py, respect.ts처럼 단어 안에 test/spec이 들어간 것은 제외한다."""
    *dirs, name = path.split("/")
    if any(d.lower() in TEST_DIRS for d in dirs):
        return True
    return bool(
        re.search(r"(^|[._-])(tests?|spec)[._-]", name.lower())
        or re.search(r"[A-Za-z0-9](Tests?|Spec)\.", name)
    )


def is_generated(path):
    name = path.rsplit("/", 1)[-1]
    return name in GENERATED_FILES or name.endswith(GENERATED_SUFFIX)


def is_source(path):
    """테스트·생성·문서·설정 파일을 뺀 프로덕션 코드인지 판단한다."""
    name = path.rsplit("/", 1)[-1]
    ext = os.path.splitext(name)[1].lower()
    return not (
        is_test(path)
        or is_generated(path)
        or ext in DOC_EXT | CONFIG_EXT
        or name in CONFIG_FILES
        or name.startswith(".")
    )


def static_score(files):
    """파일 목록([{path, additions, deletions}])으로 정적 점수와 근거를 계산한다."""
    score, reasons = 0, []
    counted = [f for f in files if not is_generated(f["path"])]
    loc = sum(f["additions"] + f["deletions"] for f in counted)
    skipped = f", 생성 파일 {len(files) - len(counted)}개 제외" if len(counted) < len(files) else ""
    if loc > 500 or len(counted) > 15:
        score += 30
        reasons.append(f"대규모 변경 ({loc}줄, {len(counted)}개 파일{skipped}): +30")
    elif loc > 150:
        score += 15
        reasons.append(f"중간 규모 변경 ({loc}줄{skipped}): +15")

    paths = [f["path"] for f in files]
    if any(is_source(p) for p in paths) and not any(is_test(p) for p in paths):
        score += 20
        reasons.append("소스 변경에 테스트 파일 변경 없음: +20")

    sensitive = [p for p in paths if is_sensitive(p)]
    if sensitive:
        score = max(score, 70)
        reasons.append(f"민감 경로 변경 → 최소 70점: {', '.join(sensitive[:5])}")
    return min(score, 100), bool(sensitive), reasons


def tier_of(score):
    return next((label, color) for limit, label, color in TIERS if score <= limit)


def annotate_diff(diff):
    """추가된 줄 앞에 새 파일 기준 줄 번호를 붙여 LLM이 정확한 인라인 위치를 고르게 한다."""
    out, line_no = [], 0
    for line in diff.splitlines():
        hunk = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)", line)
        if hunk:
            line_no = int(hunk.group(1))
            out.append(line)
        elif line.startswith("+") and not line.startswith("+++"):
            out.append(f"L{line_no}: {line}")
            line_no += 1
        else:
            out.append(line)
            if line.startswith(" "):
                line_no += 1
    text = "\n".join(out)
    return text if len(text) <= MAX_DIFF_CHARS else text[:MAX_DIFF_CHARS] + "\n... (diff 잘림)"


def ai_review(pr, diff, static, reasons):
    system = (
        "너는 시니어 코드 리뷰어다. 팀 규칙(REVIEW.md)을 근거로 PR의 위험도를 보정하고 "
        "구체적인 문제만 지적한다. 반드시 JSON 객체 하나만 출력한다."
    )
    prompt = f"""## 팀 규칙 (REVIEW.md)
{read_text("REVIEW.md") or "(없음)"}

## PR
제목: {pr["title"]}
본문: {pr.get("body") or "(없음)"}

## 정적 위험 점수: {static}
{chr(10).join(reasons) or "(가산 요인 없음)"}

## Diff (추가된 줄 앞의 L숫자 = 새 파일 기준 줄 번호)
{annotate_diff(diff)}

## 출력 형식
{{
  "adjustment": -{LLM_ADJUST_LIMIT}~{LLM_ADJUST_LIMIT} 정수 (문맥상 더 위험하면 +, 안전하면 -),
  "reason": "보정 근거 한 줄",
  "summary": "리뷰 요약 (마크다운, 3~5줄)",
  "comments": [{{"path": "파일 경로", "line": L숫자의 숫자, "body": "지적 내용"}}]
}}
comments의 line은 반드시 diff에 L숫자로 표시된 줄만 사용한다. 문제가 없으면 빈 배열."""
    return parse_json(call_llm(system, prompt))


def ensure_labels():
    for _, label, color in TIERS:
        gh("label", "create", label, "--color", color, "--force")


def set_risk_label(number, label, current_labels):
    stale = [l["name"] for l in current_labels if l["name"].startswith("risk:") and l["name"] != label]
    args = ["pr", "edit", str(number), "--add-label", label]
    if stale:
        args += ["--remove-label", ",".join(stale)]
    gh(*args)


def post_review(repo, number, event, body, comments):
    """인라인 코멘트가 잘못된 줄을 가리켜 실패하면 본문에 합쳐 재시도하고,
    APPROVE 권한이 없으면 COMMENT로 내린다."""
    inline = [{"path": c["path"], "line": int(c["line"]), "side": "RIGHT", "body": c["body"]} for c in comments]
    folded = body + "".join(f"\n\n**`{c['path']}:{c['line']}`** {c['body']}" for c in comments)
    attempts = [(event, body, inline), (event, folded, [])]
    if event == "APPROVE":
        attempts.append(("COMMENT", folded, []))
    for ev, text, cm in attempts:
        payload = json.dumps({"event": ev, "body": text, "comments": cm})
        try:
            gh("api", "--method", "POST", f"repos/{repo}/pulls/{number}/reviews", "--input", "-", stdin=payload)
            return ev
        except RuntimeError as err:
            print(f"리뷰 등록 실패 ({ev}, 인라인 {len(cm)}개): {err}", file=sys.stderr)
    raise RuntimeError("리뷰 등록에 모두 실패했습니다.")


def main():
    number = os.environ["PR_NUMBER"]
    repo = repo_name()
    dry_run = os.environ.get("DRY_RUN", "true").lower() != "false"

    pr = gh_json("pr", "view", number, "--json", "title,body,files,labels")
    static, sensitive, reasons = static_score(pr["files"])
    score, summary, comments = static, "", []

    if llm_available():
        try:
            result = ai_review(pr, gh("pr", "diff", number), static, reasons)
            adjust = max(-LLM_ADJUST_LIMIT, min(LLM_ADJUST_LIMIT, int(result.get("adjustment", 0))))
            score = max(0, min(100, static + adjust))
            reasons.append(f"AI 문맥 보정 {adjust:+d}: {result.get('reason', '')}")
            summary = result.get("summary", "")
            comments = result.get("comments") or []
        except Exception as err:  # LLM 실패 시 정적 점수로 진행
            reasons.append(f"AI 리뷰 실패, 정적 점수만 사용: {err}")
    if sensitive:
        score = max(score, 70)

    label, _ = tier_of(score)
    ensure_labels()
    set_risk_label(number, label, pr["labels"])

    mode = " (DRY-RUN: 자동 머지 꺼짐)" if dry_run else ""
    body = f"## 🤖 Risk Score: {score} → `{label}`{mode}\n\n" + "\n".join(f"- {r}" for r in reasons)
    if summary:
        body += f"\n\n### 리뷰 요약\n{summary}"
    event = "APPROVE" if label == "risk:low" and not dry_run else "COMMENT"
    posted = post_review(repo, number, event, body, comments)

    if label == "risk:low" and not dry_run:
        gh("pr", "merge", number, "--auto", "--squash", "--delete-branch")
    else:
        gh("pr", "merge", number, "--disable-auto", check=False)  # 예약된 자동 머지가 없으면 실패해도 무방

    print(f"PR #{number}: score={score} label={label} review={posted} dry_run={dry_run}")


if __name__ == "__main__":
    main()
