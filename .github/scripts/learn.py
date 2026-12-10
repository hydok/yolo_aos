"""머지된 PR의 사람 리뷰 피드백과 hotfix/revert 커밋에서 반복 가능한 규칙을 뽑아 REVIEW.md에 추가한다.

환경변수
  PR_NUMBER          (필수) 머지된 PR 번호
  GITHUB_REPOSITORY  (선택) owner/repo — Actions가 자동 설정, 내 PC에서는 현재 폴더 저장소
  GH_TOKEN           (Actions에서 필수) gh CLI 인증 토큰, 내 PC에서는 gh 로그인 사용 (contents: write 권한)
  ANTHROPIC_API_KEY / OPENAI_API_KEY  (선택) 없으면 claude CLI(Claude Code 구독) 사용
  LLM_MODEL          (선택) 모델 이름 덮어쓰기

변경이 있으면 "docs(review): ... [skip ci]" 커밋을 PR의 base 브랜치에 푸시한다.
"""
import os
import re
import subprocess
import sys

from common import call_llm, gh_api_paginated, gh_json, is_bot, parse_json, read_text, repo_name

REVIEW_FILE = "REVIEW.md"
SECTIONS = ["아키텍처 및 설계 규칙", "위험 경로 및 필수 테스트", "과거 장애 및 주의 패턴"]
COMMIT_PREFIX = "docs(review):"
MAX_FEEDBACK_CHARS = 30_000


def collect_feedback(repo, number):
    """봇을 제외한 사람의 리뷰 본문, 인라인 코멘트, 일반 코멘트를 모은다."""
    items = []
    for r in gh_api_paginated(f"repos/{repo}/pulls/{number}/reviews"):
        if not is_bot(r.get("user")) and (r.get("body") or "").strip():
            items.append(f"[리뷰 {r['state']}] {r['body'].strip()}")
    for c in gh_api_paginated(f"repos/{repo}/pulls/{number}/comments"):
        if not is_bot(c.get("user")):
            items.append(f"[인라인 {c.get('path')}:{c.get('line') or c.get('original_line')}] {c['body'].strip()}")
    for c in gh_api_paginated(f"repos/{repo}/issues/{number}/comments"):
        if not is_bot(c.get("user")):
            items.append(f"[코멘트] {c['body'].strip()}")
    return items


def hotfix_signals(pr):
    pattern = re.compile(r"hotfix|revert", re.IGNORECASE)
    signals = [f"[PR 제목] {pr['title']}"] if pattern.search(pr["title"]) else []
    for c in pr["commits"]:
        message = f"{c['messageHeadline']}\n{c.get('messageBody', '')}".strip()
        if pattern.search(message):
            signals.append(f"[커밋] {message}")
    return signals


def extract_rules(review_md, pr, feedback, signals):
    system = (
        "너는 팀의 코드 리뷰 지식을 정리하는 편집자다. 이번 PR 한 건에만 해당하는 지적은 버리고, "
        "다른 PR에도 반복 적용할 수 있는 규칙만 뽑는다. 이미 REVIEW.md에 있는 내용과 겹치면 버린다. "
        "반드시 JSON 객체 하나만 출력한다."
    )
    material = "\n".join(feedback + signals)[:MAX_FEEDBACK_CHARS]
    prompt = f"""## 현재 REVIEW.md
{review_md or "(없음)"}

## PR #{pr['number']}: {pr['title']}

## 사람 리뷰 피드백 및 hotfix/revert 신호
{material}

## 출력 형식
{{"rules": [{{"section": {SECTIONS}, "rule": "한 줄 규칙 (명령형, 구체적으로)"}}]}}
section은 위 목록 중 하나만 쓴다. 추가할 규칙이 없으면 {{"rules": []}}."""
    return parse_json(call_llm(system, prompt)).get("rules", [])


def add_rules(review_md, rules, number):
    """규칙을 해당 섹션 끝에 '- 규칙 (#번호)' 형식으로 넣는다. 이미 있는 문장은 건너뛴다."""
    lines = review_md.splitlines() if review_md.strip() else ["# REVIEW.md"]
    added = 0
    for item in rules:
        section, rule = item.get("section"), (item.get("rule") or "").strip()
        if section not in SECTIONS or not rule or rule in review_md:
            continue
        heading = f"## {section}"
        if heading not in lines:
            lines += ["", heading]
        start = lines.index(heading)
        end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
        while end > start + 1 and not lines[end - 1].strip():
            end -= 1
        lines.insert(end, f"- {rule} (#{number})")
        review_md += rule
        added += 1
    return "\n".join(lines) + "\n", added


def git(*args):
    subprocess.run(["git", *args], check=True)


def main():
    number = os.environ["PR_NUMBER"]
    repo = repo_name()

    pr = gh_json("pr", "view", number, "--json", "number,title,commits,baseRefName")
    if pr["title"].startswith(COMMIT_PREFIX):
        print("자동 생성 PR이라 학습을 건너뜁니다.")
        return

    feedback, signals = collect_feedback(repo, number), hotfix_signals(pr)
    if not feedback and not signals:
        print("사람 리뷰 피드백과 hotfix/revert 신호가 없어 학습할 내용이 없습니다.")
        return

    review_md = read_text(REVIEW_FILE)
    rules = extract_rules(review_md, pr, feedback, signals)
    updated, added = add_rules(review_md, rules, number)
    if not added:
        print("새로 추가할 규칙이 없습니다.")
        return

    with open(REVIEW_FILE, "w", encoding="utf-8") as f:
        f.write(updated)
    git("config", "user.name", "github-actions[bot]")
    git("config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com")
    git("add", REVIEW_FILE)
    git("commit", "-m", f"{COMMIT_PREFIX} PR #{number} 리뷰 학습 규칙 {added}개 반영 [skip ci]")
    git("pull", "--rebase", "origin", pr["baseRefName"])  # 그사이 머지된 커밋 반영
    git("push", "origin", f"HEAD:{pr['baseRefName']}")
    print(f"REVIEW.md에 규칙 {added}개를 추가했습니다.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as err:
        sys.exit(f"git 명령 실패: {err}")
