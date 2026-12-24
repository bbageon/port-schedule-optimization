---
paths:
  - "docs/paper/v7/**"
---

# 논문 작성 하네스

이 경로의 논문을 작성하거나 검토할 때 thesis-writing-harness 스킬에서 해당 작업의 가이드를 읽는다.

- 편집 원고 또는 최신본 안내
  - 국문: `docs/paper/v7/korean/컨테이너 터미널 야드크레인의 작업 우선순위 결정을 위한 진화 전략 기반 정책 학습 연구.docx`. 읽기용 출력은 `docs/paper/v7/korean/컨테이너 터미널 야드크레인의 작업 우선순위 결정을 위한 진화 전략 기반 정책 학습 연구.pdf`다.
  - 영문: `docs/paper/v7/english/manuscript.tex`, `docs/paper/v7/english/references.bib`, `docs/paper/v7/english/figures/`. 출력은 `docs/paper/v7/english/A Study on Evolution-Strategy-Based Policy Learning for Job Prioritization of Container Terminal Yard Cranes.pdf`, 투고용 원본 묶음은 `docs/paper/v7/A Study on Evolution-Strategy-Based Policy Learning for Job Prioritization of Container Terminal Yard Cranes.zip`이다.
  - 최신본 안내: `.claude/docs/dashboard-task-specs/YR-332-cq-paper-strengthening.md`(판마다 바뀐 내용과 검증), `.claude/docs/dashboard-task-specs/YR-332-cq-fix-list.md`(수정 목록).
  - **파일 이름은 논문 제목**이다(사용자 지시 2026-12-21). 국문 Word와 PDF는 국문 제목, 영문 PDF와 투고용 원본 묶음은 영문 제목으로 짓는다. 제목이 바뀌면 파일 이름도 함께 바꾼다. 묶음 안의 LaTeX 본 파일만 `manuscript.tex`로 둔다(공백 있는 이름은 LaTeX 빌드와 투고 시스템에서 깨질 수 있음). 빌드가 만든 `manuscript.pdf`는 제목 이름으로 복사한다. [수정 목록 24](../docs/dashboard-task-specs/YR-332-cq-fix-list-24.md)
  - **투고 시스템에 올리는 사본**은 학회 규정(파일 이름은 영문자, 숫자, 하이픈만, 저자 정보 없음)에 맞춰 `docs/paper/v7/submission/ES-Yard-Crane-Job-Prioritization.pdf`와 `.zip`으로 둔다. 영문 PDF나 원본 묶음을 다시 만들면 이 두 사본도 같은 바이트로 바꾼다. 영문 tex의 `\pdfsuppressptexinfo=-1`은 PDF에 내 컴퓨터의 파일 경로(사용자 이름)가 남지 않게 한다. [수정 목록 26](../docs/dashboard-task-specs/YR-332-cq-fix-list-26.md) 368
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
  - 국문 줄 간격: 출력 PDF에서 본문 줄의 단어 사이 평균 간격이 원고 중앙값의 1.6배 이상인 줄을 찾는다. 줄 끝의 긴 영문, 숫자 덩어리가 원인이면 그 문단의 글자 간격을 ±0.05~0.15pt 조정하거나(줄 수 유지) 어순을 바꿔 고친다. [수정 목록 21](../docs/dashboard-task-specs/YR-332-cq-fix-list-21.md)

## 이 프로젝트에서 함께 지킬 것

- 국문과 영문은 같은 내용과 수치를 유지하며 함께 고친다.
- 원고 수정은 수정 목록에 번호를 달아 제안하고, 사용자가 승인한 것만 원고에 반영한다. 반영 기록은 위 cq 명세에 남긴다.
- 원고의 수치는 수치 파일에서 가져온다. 새로 계산할 값은 스크립트에 넣어 수치 파일을 다시 만든다.
- 문장은 **긍정형**으로 쓴다. 주장과 방법은 '…할 필요가 없다', '…하지 않는다' 대신 무엇을 하는지로 쓴다(예: '결정별 기여 평가가 필요 없다' → '일정 전체의 가중 합으로 정책을 평가한다'). 한계는 '…은 이번 검증 범위 밖이다'처럼 쓴다. 모델 범위를 밝히는 사실 문장도 긍정형으로 바꿀 수 있는지 먼저 본다. [사용자 지시 12/18, 수정 목록 15](../docs/dashboard-task-specs/YR-332-cq-fix-list-15.md)
- 초록·서론의 **배경**은 분야 전체에 해당하는 사실(설비의 역할, 지표가 중요한 이유, 문제의 일반적 어려움)을 인용 근거와 함께 쓴다. 우리 정책의 행동(예: '트럭을 먼저 처리하면 …'), 비교 기준 규칙, 시뮬레이터에서 잰 값(예: '3일에 약 24,000번')은 배경에 쓰지 않고 방법·결과에 둔다. [사용자 지시 12/18, 수정 목록 15](../docs/dashboard-task-specs/YR-332-cq-fix-list-15.md)
- 원고(제목, 머리글, 본문, 표, 캡션, 그림 라벨)에 **가운뎃점(·)을 쓰지 않는다.** 둘을 잇는 곳은 '와/과', 셋 이상은 쉼표, '와/과'가 겹치는 곳은 '및'으로 쓴다. 표의 값 나열은 영문판처럼 ' / '로 쓴다(예: '3,500 / 5,000회', '(소/중/대형)'). [사용자 지시 12/18, 수정 목록 16](../docs/dashboard-task-specs/YR-332-cq-fix-list-16.md)
- **참고문헌**은 학회 양식의 작성요령을 따른다(국문 `논문투고양식.docx`와 영문 LaTeX 양식 부록이 같은 규칙). 논문지는 "저자, “제목,” *잡지명*, vol., no., pp.(또는 Art. no.), 월 연도. (https://doi.org/…)", 학술대회는 "in *Proc. …*, pp., 개최도시, 국가, 월 연도", 단행본은 "*도서명*, 판, 출판사, (위치), 연도", 웹 문서는 "제목(연도), Retrieved 월, 일, 연도, from URL"로 쓴다. 잡지명, 논문집명, 도서명은 기울임으로 쓰고, 국문 본문의 인용 번호는 앞말에 붙인 위첨자 "[n]"로 단다(번호 앞에 Word의 폭 없는 줄바꿈 방지 문자 U+200D). 새 문헌은 넣기 전에 DOI 등록처나 원문으로 실재와 서지를 확인한다. [수정 목록 22](../docs/dashboard-task-specs/YR-332-cq-fix-list-22.md)
- **아카이브 프리프린트**는 쓰거나 비교한 방법의 원 출처가 아카이브뿐일 때만 인용하고, 같은 방법을 설명한 심사본이 있으면 함께 단다(예: GRPO는 원전 [15]와 Nature 심사본 [16]). 근거가 약한 문헌은 같은 사실을 받치는 정식 학술지 문헌으로 바꾼다([수정 목록 25](../docs/dashboard-task-specs/YR-332-cq-fix-list-25.md)).
- **영문판은 제출본**이다. 국문판을 원본으로 문단마다 대조해 같은 주장, 조건, 수치만 쓰고, 학술 영어 문체로 쓴다(방법과 설정은 현재형, 실험과 결과는 과거형, 같은 양은 끝까지 같은 말, 뜻이 두 갈래로 읽히는 축약은 풀어 씀). 영문판은 12쪽을 넘기지 않게 군더더기를 줄인다. 국문판 1쪽에 함께 실리는 영문 초록은 10줄(약 1,100자) 안에 두고, 영문 tex와 글자를 같게 한다. [수정 목록 23](../docs/dashboard-task-specs/YR-332-cq-fix-list-23.md)
- **쪽 위 머리글**은 학회 양식대로 홀수 쪽 '논문 / 논문 제목 전체', 짝수 쪽 학회지 이름이다. 영문 tex에는 `\shorttitle`을 두지 않는다(공식 클래스가 제목 전체를 쓴다). 국문 Word는 header1.xml의 '논문 / ' 뒤에 국문 제목을 둔다. [수정 목록 23](../docs/dashboard-task-specs/YR-332-cq-fix-list-23.md)
- **같은 양은 끝까지 한 이름**으로 쓴다: 가중 비용 / weighted cost(초록 포함, '가중 합', 'weighted time' 쓰지 않음), 시간 가중치 / time weight(본선 1분 = 트럭 67분, 'training weight' 쓰지 않음), 작업–크레인 조합 / job–crane pair(영문 candidate는 진화 전략의 후보 정책에만), 방문별 상한은 트럭 턴타임과 본선 작업시간(트럭 시간, 본선 시간은 평균), 일일 트럭 물량 / volume, 사전에 정한 / pre-specified(12/21 '사전 등록 / pre-registered'에서 바꿈, 외부 등록처 기록이 없어서), 최적화 방법 / optimization method(영문 optimizer는 Adam 같은 갱신 규칙에만), 학습 반복 / iteration(세 방법 공통, 세대 / generation은 진화 전략에만), 일정 / schedule(서론에서 '정해진 기간의 트럭 방문, 본선 기항, 초기 야드 재고'로 한 번 정의한 입력), 반입 / drop-off와 반출 / pickup(영문 delivery는 반출로 읽혀 쓰지 않음), 한계는 '이번 검증 범위 밖' / 'outside the scope of this study'. [수정 목록 24](../docs/dashboard-task-specs/YR-332-cq-fix-list-24.md) · [수정 목록 26](../docs/dashboard-task-specs/YR-332-cq-fix-list-26.md)
- 국문 Word에서 표나 그림이 다음 단으로 밀려 큰 빈칸이 생기면, 그 표를 처음 언급하는 절 바로 뒤로 옮겨 본다(표 3은 3.5절 끝, 그림 5 앞). 붙어 있는 두 표 사이에는 1pt 빈 문단을 둔다. [수정 목록 23](../docs/dashboard-task-specs/YR-332-cq-fix-list-23.md)

## 논문 서술의 간결성과 정보 배치 원칙

국문과 영문을 작성하거나 교정할 때 연구의 핵심 정보를 먼저 제시한다. 반복되는 설명과 수식어는 비교 범위와 결과의 해석이 유지되는 만큼 줄인다. [적용 예시 393번과 394번](../docs/dashboard-task-specs/YR-332-cq-fix-list-28.md)

1. **수량과 범위** — 실험 규모는 실험 설계에서 밝힌다. 결과에서 이미 알려진 수량이나 ‘모든’, ‘각각의’, ‘전체’, ‘총’ 등의 표현은 의미가 달라지지 않으면 생략한다. ‘각각의 정책에 대하여’는 ‘정책별로’로 줄인다. 일부 조건에서만 비교했다면 그 범위를 밝힌다. 예외 없이 같은 결과가 나타났다는 사실이 핵심이면 ‘모든’을 유지한다.
2. **핵심 결과** — 비교 대상, 평가 지표, 변화 방향과 크기를 가능하면 한 문장에 담는다. 초록과 결론에서는 평균 절감률을 제시하고, 방법이나 상세 결과에서 집계 단위와 산출 방식을 설명한다. 평균이 낮다는 사실만으로 개별 결과가 모두 낮다고 해석할 수는 없다.
3. **본문과 도표** — 본문은 연구 목적, 설정 근거, 핵심 결과와 해석을 설명한다. 실험 조건과 매개변수의 세부 값은 표에, 구조와 절차, 추세와 비교 관계는 그림에 제시한다. 본문에서는 필요한 값만 인용하고 ‘아래 표’ 대신 ‘표 1’처럼 번호로 안내한다.
4. **직접적인 서술과 시제** — 연구 목적과 실험 설계, 방법은 ‘제안한다’, ‘구성한다’, ‘설정한다’, ‘비교한다’처럼 현재형으로 직접 쓴다. 완료한 실험과 관측 결과는 ‘감소하였다’, ‘나타났다’처럼 과거형으로, 결과의 해석은 ‘의미한다’, ‘시사한다’처럼 현재형으로 쓴다. 영문에도 같은 기준을 적용한다.

### 학술 문체와 비교 기준

국문과 영문에 다음 원칙을 함께 적용한다. [승인한 교정 445~476번](../docs/dashboard-task-specs/YR-332-cq-fix-list-30.md)

1. **연구 행위와 측정 대상** — 무엇을 설정하거나 측정했는지 드러나는 동사를 쓴다. 소요시간은 “총 학습시간은 13.5시간이었다.”로, 정책 효과는 “ES는 SPT 대비 가중 비용을 8.63% 절감하였다.”로 쓴다. 명사를 길게 이어 쓰거나 불필요한 수식어를 덧붙이지 않는다.
2. **방법과 절차** — 구현 순서나 실행 기록을 나열하기보다 연구에서 사용한 정의, 조건과 연산을 설명한다. “현재 가중치에 양방향 섭동을 적용한다.”처럼 쓰고, 방향 수와 후보 생성 방식은 재현할 수 있을 만큼 밝힌다. 수식의 부호, 기준 시점, 동점 처리와 예외 조건은 보존한다.
3. **결과와 비교** — 측정 지표, 비교 기준, 관측 결과의 순서로 서술한다. 어느 방법의 어떤 지표가 어느 조건에서 얼마나 달라졌는지 명시한다. 비율은 분모와 집계 단위를 처음 나올 때 정의한다. 대칭 후보 쌍의 순위 일치율은 두 일정에서 같은 후보의 비용이 더 낮은 비교의 비율이다.
4. **해석과 한계** — “해석에 주의가 필요하다.”로 끝내지 말고 근거와 일반화할 수 있는 범위를 밝힌다. “일일 트럭 방문량이 15,000회인 조건의 관측 기간은 2일로, 해당 조건의 성능을 일반화하는 데 한계가 있다.”처럼 쓴다. 관측 결과와 추정한 원인, 향후 검증할 가설을 구분한다.
5. **영문 표현** — 간결하게 쓰되 측정량, 대조군과 분석 단위를 명시한다. “ES reduced weighted cost by 8.63% relative to SPT.”처럼 지표와 기준을 함께 쓴다. 그림의 막대 위치 대신 “Vessel calls involving both discharge and loading were included in both groups.”처럼 집계 방법을 설명한다. 정해진 용어인 time weight는 학습 시점에도 그대로 쓴다.

### 국문과 영문 예시

- 평균 절감률을 요약할 때는 “시험 시나리오에서 학습 정책의 가중 비용은 SPT 적용 시보다 평균 6.07% 낮았다.”라고 쓴다. 영문은 “Across the test scenarios, the trained policy reduced weighted cost by an average of 6.07% relative to SPT.”로 쓴다. 비교에 포함한 조건은 앞선 방법 문장에서 밝히고, 4.2절에 시나리오별 절감률의 산술평균임을 명시한다.
- 비교 범위가 달라지면 “이 중 3개 시나리오에서 최적화 방법을 비교하였다.”처럼 수량을 남긴다. 영문은 “We compared optimization methods in three of these scenarios.”로 쓴다.
- 설정의 근거를 설명한 뒤 “이 수치를 참고하여 표 1과 같이 실험 환경을 구성한다.”라고 연결한다. 영문은 “We use these figures to configure the simulation environment shown in Table 1.”로 쓴다.

### 작성과 교정을 마친 뒤 확인할 사항

- [ ] 실험 설계에서 밝힌 규모를 결과 문장에서 불필요하게 반복한 곳이 없는가?
- [ ] 수량과 한정 표현을 덜어 내도 비교 범위와 예외 여부가 분명한가?
- [ ] 같은 결과를 설명하는 두 문장을 의미 손실 없이 한 문장으로 합칠 수 있는가?
- [ ] 본문이 표와 그림의 세부 값을 나열하지 않고 핵심 결과와 의미를 설명하는가?
- [ ] 연구 방법, 관측 결과, 해석의 시제가 각 문장의 역할에 맞는가?
- [ ] 교정 전후와 국문 및 영문을 대조했을 때 비교 기준, 수치, 집계 단위와 주장의 범위가 일치하는가?
- [ ] 동사와 주어만 읽어도 어떤 대상에 어떤 연산이나 측정을 했는지 알 수 있는가?
- [ ] 실행 기록을 옮긴 문장에 방법의 정의와 적용 조건이 드러나는가?
- [ ] 결과에 측정 지표와 비교 기준이 있으며 비율의 분모와 집계 단위가 분명한가?
- [ ] 한계에는 구체적인 근거와 결론을 적용할 수 있는 범위가 제시되어 있는가?
- [ ] 영문을 줄이면서 측정량, 조건, 대조군이나 집계 단위를 생략하거나 다른 뜻의 말로 바꾸지 않았는가?

## 장·절 제목을 편집할 때

장 제목은 연구 대상과 방법을 짧게 드러내고, 절 제목에는 해당 절에서 정의하거나 비교하는 대상을 쓴다. 이 원고의 장과 절은 [승인 목차 124번](../docs/dashboard-task-specs/YR-332-cq-fix-list-5.md)을 따른다. 두 곳은 12월 18일 승인 문구를 유지한다. [3.3절](../docs/dashboard-task-specs/YR-332-cq-fix-list-15.md)은 ‘트랜스포머 정책과 모방학습’(Transformer Policy and Imitation Learning), [4.5절](../docs/dashboard-task-specs/YR-332-cq-fix-list-16.md)은 ‘배차 우선순위와 트럭 및 본선 간 상충관계’(Dispatch Priorities and the Truck–Vessel Trade-off)다.

## 표와 그림을 편집할 때

- **비교표**는 제목에서 약속한 대상만 행에 둔다. 고전 배차 규칙의 결과에는 학습 없이 작업 순서를 정하는 규칙을 싣는다. 학습 정책의 결과를 비교할 때는 기준 규칙을 명시한다. 2.4절 표 2는 하나의 머리글 아래 (a) 기본 규칙 4종과 (b) 복합 규칙 3종을 묶고 각 그룹 안에서 비용 변화율이 낮은 순서로 싣는다. [표 2 승인안, 102번](../docs/dashboard-task-specs/YR-332-cq-fix-list-4.md) 2.4절의 규칙표와 4.2절의 학습 정책표는 같은 개발 일정에서 서로 다른 질문에 답한다. [고전 규칙 30일 실험 기록](../../outputs/reports/yr332_other_rules_30day/README.md)
- **학습 설정표**는 짧은 일반 기술용어와 값으로 구성한다. 같은 의미와 값이 반복되는 방법은 열을 묶고, 공통 조건은 그 표를 처음 부르는 본문 문장에 쓴다. 서로 다른 양은 행을 나눈다. 이 원고에서는 ‘반복당 갱신 횟수’, ‘섭동 크기’, ‘확률비 클리핑 범위’를 쓴다. [승인된 설정표와 공통 조건, 100번](../docs/dashboard-task-specs/YR-332-cq-fix-list-4.md) · [용어 변경, 177번](../docs/dashboard-task-specs/YR-332-cq-fix-list-8.md)
- **여러 그래프를 묶은 그림**은 각 소제목에 무엇을 집계했는지 같은 어순으로 쓴다. 그림 2의 (a)는 ‘시간대별 트럭 게이트 진입 횟수’, (b)는 ‘시나리오 A 4일차의 양하와 적하 예정 건수’다. 일일 방문 규모는 범례, 관측된 혼잡 시간대의 음영은 2.2절 본문, 하역 계획의 대상일은 소제목에 둔다. [수정 목록 18](../docs/dashboard-task-specs/YR-332-cq-fix-list-18.md)(이전 규칙은 [101번](../docs/dashboard-task-specs/YR-332-cq-fix-list-4.md))
- **표·그림 제목**은 '무엇을(어디서)' 한 줄의 일반 기술용어로 쓴다. 같은 시나리오에서 여러 정책·규칙을 나란히 놓은 표는 '…의 ○○별 성능', 학습 정책 − SPT는 'SPT 대비 변화', 검증 일정의 비용은 '검증 비용'으로 부른다. 시나리오 규모·절차·출처는 제목에 넣지 않고 본문에 둔다. 시나리오 묶음은 기호(A~C, E~G) 대신 '개발 시나리오', '사전에 정한 시험 시나리오'(pre-specified test scenarios), '최적화 방법 비교 시나리오'(optimization-method comparison scenarios)처럼 그림 6의 이름으로 부른다([수정 목록 21](../docs/dashboard-task-specs/YR-332-cq-fix-list-21.md)). 표와 그림에는 '주:' 같은 주석을 두지 않는다. 표를 읽는 데 필요한 기호와 기준(가정값 표시, 날짜 기준, 상한 등)은 그 표를 처음 부르는 본문 문장으로 옮긴다(사용자 지시 2026-12-20). [승인 216~229](../docs/dashboard-task-specs/YR-332-cq-fix-list-13.md) · [수정 목록 19](../docs/dashboard-task-specs/YR-332-cq-fix-list-19.md)
- **그림 캡션**은 그림을 설명하는 핵심 제목 한 줄만 쓴다(사용자 지시 2026-12-20). 표식, 선, 음영, 굵은 글자의 뜻은 그림 안 범례나 직접 표기로, 패널별 조건과 'SPT 대비 변화' 같은 기준은 소제목이나 패널 제목으로, 집계 범위는 본문으로 옮긴다. 그림 크기가 바뀌면 국문 원고 속 그림도 그림 PDF의 폭과 높이 그대로 맞춘다(12/21부터, 이전에는 폭 고정). [수정 목록 18](../docs/dashboard-task-specs/YR-332-cq-fix-list-18.md)
- **그림 양식**은 하나로 맞춘다. 색은 네 최적화 방법(ES 회색, ES† 파랑, GSPO† 주황, GRPO† 보라)을 구분할 때만 쓰고 나머지 그림은 검정과 회색 농도, 선 모양으로 그린다. 도식 상자는 회색 테두리에 흰 바탕 한 가지다. 그림은 확대 축소 없이 폭 217pt(영문 단의 95%) 안으로 그려 라벨 8pt, 눈금 숫자와 곁주 7pt, 글꼴 TeX Gyre Heros로 맞추고, 소제목은 패널 아래 가운데에 보통 글자로 둔다(영문 머리말 `subcap`). 국문 그림은 같은 원본을 한글 라벨로 그려 원래 크기로 넣는다. [수정 목록 26](../docs/dashboard-task-specs/YR-332-cq-fix-list-26.md)
- **그림 안 숫자**는 본문 글꼴(산세리프)로 쓰고 빼기와 더하기 부호만 수식 기호로 둔다(그림 원본의 `\snum`). 표와 그림에서 †처럼 기호를 붙인 실행은 그 실행을 소개하는 본문 문장에서 기호의 뜻을 밝힌다. [수정 목록 20](../docs/dashboard-task-specs/YR-332-cq-fix-list-20.md)
- **방법 그림**에서 3.4절 그림 4는 배차와 진화 전략 학습의 순서를 보여 준다. 배차 후보와 신경망 점수 계산처럼 이해를 돕는 곳에만 작은 선 그림을 쓴다. 실험 구성 그림(3.6절 그림 6)은 단계 상자를 실험 순서대로 위에서 아래로 잇고, 빠진 시나리오와 선별 기준을 화살표 옆에 적는 흐름도로 그린다([수정 목록 19](../docs/dashboard-task-specs/YR-332-cq-fix-list-19.md)). 세 방법을 비교하는 그림(3.5절 그림 5)은 공통 초기 정책과 롤아웃이 끝날 때 얻는 비용을 먼저 보인 뒤, 진화 전략의 후보 정책 순위, GRPO의 결정별 확률비, GSPO의 롤아웃 전체 확률비를 보여 준다. 본문에서는 후보의 순위를 정하는 기준과 확률비를 제한하는 단위를 직접 설명한다.
