---
paths:
  - "docs/paper/v7/**"
---

# 논문 작성 하네스

이 경로의 논문을 작성하거나 검토할 때 thesis-writing-harness 스킬에서 해당 작업의 가이드를 읽는다.

- 편집 원고 또는 최신본 안내
  - 국문: `docs/paper/v7/korean/manuscript.docx`. 읽기용 출력은 `docs/paper/v7/korean/manuscript.pdf`다.
  - 영문: `docs/paper/v7/english/manuscript.tex`, `docs/paper/v7/english/references.bib`, `docs/paper/v7/english/figures/`. 출력은 `docs/paper/v7/english/manuscript.pdf`, 투고용 원본 묶음은 `docs/paper/v7/jkics-english-source.zip`이다.
  - 최신본 안내: `.claude/docs/dashboard-task-specs/YR-332-cq-paper-strengthening.md`(판마다 바뀐 내용과 검증), `.claude/docs/dashboard-task-specs/YR-332-cq-fix-list.md`(수정 목록).
  - `docs/paper/v7/manuscript.docx`·`.md`·`.pdf`는 2026-12-02 첫 판이며 편집 원본이 아니다.
- 제출 양식·작성 지침
  - 영문: J-KICS 공식 LaTeX 양식 2026/10/08판. `docs/paper/v7/english/JKICS.cls`가 공식 파일과 같다. 대조 기록은 `.claude/docs/dashboard-task-specs/YR-332-du-official-latex-template.md`, 공식 예시와 다른 표기(T1~T5)는 `.claude/docs/dashboard-task-specs/YR-332-cq-restructure-plan.md` 1절에 있다.
  - 국문: 학회 국내논문지 투고양식 `논문투고양식.docx`. 출처와 SHA-256은 `.claude/docs/dashboard-task-specs/YR-332-co-v7-thesis-manuscript.md`에 있다.
- 용어·수치·인용 근거
  - 수치: `docs/paper/v7/es-manuscript-numbers.json`. `scripts/paper/v7_es_manuscript_numbers.py`가 원 기록에서 다시 계산한다.
  - 합성 작업량 타당성: `docs/paper/v7/workload-validity-check.json`(`scripts/paper/v7_workload_validity_check.py`), 외부 근거값 `configs/anchors/external_anchors_v1.json`.
  - 인용: `docs/paper/v7/english/references.bib`. 국문은 Word 원고 끝의 참고문헌 목록이다.
  - 용어: 전용 용어표는 미지정. 정한 표기는 수정 목록에 남아 있다.
- 편집·출력 절차
  - 영문: `docs/paper/v7/english/latexmkrc`(pdfLaTeX + Biber). 고친 뒤 원본 묶음을 다시 만들고, 묶음만 따로 풀어 빌드해 같은 문서가 나오는지 본다.
  - 국문: Word 원고를 고친 뒤 스키마 검증을 하고 Word로 PDF를 출력해 쪽 이미지를 확인한다. 저장소 안의 자동화 스크립트는 미지정.

## 이 프로젝트에서 함께 지킬 것

- 국문과 영문은 같은 내용과 수치를 유지하며 함께 고친다.
- 원고 수정은 수정 목록에 번호를 달아 제안하고, 사용자가 승인한 것만 원고에 반영한다. 반영 기록은 위 cq 명세에 남긴다.
- 원고의 수치는 수치 파일에서 가져온다. 새로 계산할 값은 스크립트에 넣어 수치 파일을 다시 만든다.
