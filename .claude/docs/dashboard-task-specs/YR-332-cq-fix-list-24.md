# YR-332-cq 수정 목록 24 — 파일 이름을 논문 제목으로, [4] 원문 확인, 영문판 전체 문체 검토 (272~)

- 상위: [cq 명세](YR-332-cq-paper-strengthening.md) · 이전: [수정 목록 23](YR-332-cq-fix-list-23.md)
- 사용자 지시(2026-12-21): "영문판 전체 다시 한번 문체 검토해줘", "예정사항 진행하고, 파일 이름을 논문제목으로 하라니까 왜 안하는거야?"
- 앞선 지시 "원고 제목은 논문제목으로 작성해주면 될꺼같아"를 쪽 위 머리글로 잘못 읽어 머리글만 고쳤다(목록 23의 271). 뜻은 **파일 이름**이었다. 머리글 변경(학회 양식과 같은 '논문 / 논문 제목')은 그대로 두고, 이번에 파일 이름을 바꿨다(272).

## 272 원고 파일 이름을 논문 제목으로 (반영)

| 이전 | 이후 |
|---|---|
| `docs/paper/v7/korean/manuscript.docx` | `docs/paper/v7/korean/컨테이너 터미널 야드크레인의 작업 우선순위 결정을 위한 진화 전략 기반 정책 학습 연구.docx` |
| `docs/paper/v7/korean/manuscript.pdf` | 같은 이름의 `.pdf` |
| `docs/paper/v7/english/manuscript.pdf` | `docs/paper/v7/english/A Study on Evolution-Strategy-Based Policy Learning for Job Prioritization of Container Terminal Yard Cranes.pdf` |
| `docs/paper/v7/jkics-english-source.zip` | `docs/paper/v7/A Study on Evolution-Strategy-Based Policy Learning for Job Prioritization of Container Terminal Yard Cranes.zip` |

- 국문 파일은 국문 제목, 영문 파일은 영문 제목을 그대로 썼다(공백 포함, Windows와 git에서 문제없음).
- 그대로 둔 것: 묶음 안의 LaTeX 본 파일 `manuscript.tex`. 공식 양식 예시도 본 파일을 `main.tex`처럼 짧은 이름으로 두고, 공백이 든 이름은 LaTeX 빌드 도구와 투고 시스템에서 깨질 수 있다. 원하면 이것도 제목으로 바꾼다.
- 링크를 새 이름으로 고친 곳: 보드 in-progress(cq 행)와 done(co, du 행), cq 명세 산출물 줄, co 명세, `docs/paper/v5/introduction/README.md`, 작성 하네스(파일 이름 규칙 추가). 수정 목록 16, 19, 20에 적힌 옛 이름은 당시 기록이라 그대로 둔다.
- `git mv`로 옮겨 내용은 바뀌지 않았다(이력 유지).

## 273 [4] Kim 등(2003) 원문의 네 규칙 확인 (진행, 원문 필요)

- 확인한 것: 공개 서지 정보(DOI 등록처, Semantic Scholar, OpenAlex, RePEc)에는 초록이 없다. 출판사가 초록 제공을 막았고 원문은 유료다(ScienceDirect 403). 외부로 보낸 것은 DOI와 제목뿐이다.
- Semantic Scholar의 자동 요약: "미리 알려진 트럭 도착에 대한 정적 순서 문제에 동적계획 모형을 제안하고, 트럭이 계속 도착하는 동적 상황에서는 학습 기반으로 결정 규칙을 도출하는 방법을 제안한다." ScienceDirect 검색 요약도 "강화학습으로 야드크레인 순서 규칙을 도출, 자동화 터미널용이나 재래식 터미널에도 적용 가능"이라고 한다.
- 판단: 원고의 "Kim 등은 … 선착순, 단방향 이동, 최근접 작업, SPT 같은 단순 규칙을 동적계획 방법과 함께 시뮬레이션으로 비교하였다[4]"는 공개 정보로는 **네 규칙 이름과 '비교'가 확인되지 않는다**. 동적계획 모형과 학습으로 규칙을 도출한 점은 확인된다.
- 제안(승인 전 원고 미반영): (A) 학교 도서관에서 원문 PDF를 받아 주면 네 규칙과 비교 실험을 직접 확인한다. (B) 원문 없이 투고해야 하면, 서론 문장을 확인된 범위로 바꾼다 — 국문 "Kim 등은 트럭 도착이 미리 알려진 경우의 야드크레인 작업 순서를 동적계획 모형으로 정하고, 트럭이 계속 도착하는 경우에는 학습으로 배차 규칙을 도출하였다[4]." / 영문 "Kim et al.\ sequenced yard crane jobs for trucks known in advance with a dynamic-programming model and derived dispatching rules by learning for continuously arriving trucks\cite{kim2003}." 이 경우 2.4절 "기본 규칙은 … 단방향 이동[4]이다"의 [4]도 원문 확인 전까지 빼거나 다른 근거로 바꾼다.

## 영문판 전체 문체 검토 (274~)

- 진행 중. 원고를 고치지 않는 별도 검토자가 영문 tex 전체를 문장마다 읽고 있다. 결과를 확인한 뒤 이 절에 번호를 달아 제안으로 올린다(승인 전 원고 미반영).
