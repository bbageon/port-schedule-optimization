# YR-332-cq 수정 목록 23 — 남은 제안 반영과 국문판 기준 영문판 다시 쓰기 (243~249, 252~253, 268~271)

- 상위: [cq 명세](YR-332-cq-paper-strengthening.md) · 이전: [수정 목록 22](YR-332-cq-fix-list-22.md)
- 사용자 지시(2026-12-21): "예정사항 진행해주고, 지금 국문 버전 논문을 토대로 영문버전을 작성해야해. 제출은 영문버전을 제출할꺼라.. 기존에 있는 영어 논문을 확인하고, 문체를 수정해서 작성해주면 될꺼같아." 이어서 "아 그리고 원고 제목은 논문제목으로 작성해주면 될꺼같아"(271).
- 결과: [수정 목록 17](YR-332-cq-fix-list-17.md)의 남은 제안 243~249, 252, 253을 두 판에 반영했다. 영문판은 국문판을 원본으로 문단마다 대조해 학술 영어 문체로 다시 쓰고(268), 독립 검토로 한 번 더 대조해 고쳤다(270). 쪽 위 머리글은 두 판 모두 "논문 / 논문 제목 전체"다(271). 국문판은 13쪽, 영문판은 12쪽이다.

## 243~249, 252~253 반영 (목록 17의 제안 그대로, 두 판 함께)

| 번호 | 반영한 곳 | 내용 |
|---|---|---|
| 243 | 서론 1문단 | 둘째 문장을 분야 일반 사실로: "따라서 야드크레인의 작업 순서는 트럭의 대기와 안벽으로 보낼 컨테이너의 공급 시점을 함께 좌우한다." |
| 244 | 서론 5문단, 4.4절 | 시뮬레이터 측정값(3일에 약 24,000번 결정, 결정 하나가 수백 번의 트럭 작업을 하루 넘게 바꿈)을 4.4절 해석 문단으로 옮김. 서론은 "유휴 상태가 될 때마다 결정 … 몇 시간에서 며칠 뒤 반영(4.4절)"과 인용만 남김 |
| 245 | 서론 3문단 | "흔히 … 쓰이며"를 빼고 "Kim 등은 … 단순 규칙을 동적계획 방법과 함께 시뮬레이션으로 비교하였다[4]"로(인용이 받치는 범위). 네 규칙이 [4] 원문에 나오는지는 여전히 원문 확인 대상(OpenAlex에도 초록 없음) |
| 246 a~o | 서론, 2.1~2.4, 3.1~3.6, 4.4, 5장 | 방법, 주장, 한계의 부정형 15곳을 목록 17의 긍정형 문구로 |
| 247 | 서론 끝 문단(국문만) | "배차 정책이, 본 연구의 시뮬레이터에서" |
| 248 | 국문 초록 | "평가 시나리오 7개" → "시험 시나리오 7개" |
| 249 | 2.3, 2.4, 4.4, 국문 초록 | "경과시간", "이동시간에서 대기시간을", "이동거리", "모방학습" |
| 252 | 3.4절, 참고문헌 | Adam 인용 추가: D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," in *Proc. ICLR 2015*, San Diego, CA, USA, May 2015. arXiv 1412.6980에서 실재 확인(arXiv 주석 "Published as a conference paper at the 3rd ICLR, San Diego, 2015"). 처음 나오는 3.4절이라 [33]이 되고 이전 [33]~[35]는 [34]~[36] |
| 253 | 핵심어 | "트랜스포머" / "Transformer"를 진화 전략 다음에 넣음(6개) |

## 268 영문판을 국문판 기준으로 다시 씀 (문체)

- 방법: 국문 Word 원고의 문단과 영문 tex 문단을 하나씩 대조했다. 국문에 있는 주장, 조건, 수치만 영문에 두었다. 수치는 바꾸지 않았다.
- 국문과 어긋났던 곳: 영문 서론 2문단의 "To capture how yard decisions affect …"(국문에 없음)를 국문대로 측정 구간 문장으로 바꿈. 2.1절은 국문처럼 "Lee and Kim의 수평형 배치를 재구성, 0열에서 인계"로. 3.3절 인용 [32]의 위치를 국문처럼 정답 레이블 문장으로. 기여 셋째를 국문처럼 "상태에 따라 우선순위를 바꾸고 트럭과 본선의 상충을 다루는 방식 분석"으로.
- 문체: 뜻이 두 갈래로 읽히던 축약을 풀었다. 예: "Dispatching makes many real-time decisions …, so each is hard to judge" → "Many real-time dispatch decisions interact in queues for hours, so each is hard to evaluate", "Policy-level comparison thus suited this problem" → "… thus proved effective in this problem", "Distance alone does not explain the gap" → "The gap, however, also lies in the direction". 같은 양은 같은 말로(validation decisions, evaluation days, pickups), 방법과 설정은 현재형, 실험과 결과는 과거형으로 맞춤.
- 분량: 처음 고친 판은 본문이 5% 늘어 13쪽이 되어, 뜻을 두고 군더더기만 줄여 12쪽으로 되돌림(본문 34,383자 → 35,381자, 승인 항목 포함).
- 영문 초록: 국문판 1쪽에도 같은 영문 초록이 실리고, 국문판 1쪽에는 영문 초록 10줄(약 1,100자)까지만 들어간다(11줄이면 Key Words 둘째 줄이 2쪽으로 넘어감). 그래서 문장을 다듬되 1,116자, 164단어로 맞췄다(270을 거친 최종본은 1,078자, 162단어). 영문 tex와 국문 Word의 영문 초록은 글자가 같다.

## 269 국문판 표 3 위치

- 3.6절 두 문단이 246i, 246j 문구로 한 줄씩 늘어 4.2절 제목이 8쪽으로 밀리고, 표 4~7과 그림 7~10이 연쇄로 밀려 14쪽이 되었다(8~10쪽에 큰 빈칸).
- 표 3을 처음 언급하는 3.4절과 3.5절 바로 뒤(그림 5 앞)로 옮겼다. 6쪽 오른쪽 단 빈칸에 들어가고, 나머지 배치는 이전 판과 같아져 13쪽으로 돌아왔다. 두 표가 붙어 합쳐지지 않게 다른 그림 사이와 같은 1pt 빈 문단을 넣었다. 영문판은 LaTeX가 배치하므로 그대로다.

## 270 독립 검토 반영 (영문판 문체와 국문판 대조)

- 방법: 원고를 고치지 않는 별도 검토자가 국문판 문단 덤프와 영문 tex를 대조했다(뜻 7건, 영어 23건). 수치, 부호, 비교 방향, 절 참조는 모두 일치했다. 국문의 "이용한배차", "7,500 /12,500"은 Word의 의도한 줄바꿈이라 그대로 둔다.
- 뜻을 국문에 맞춤: 초록 "for hours" → "for hours or more"(수 시간 이상), 마지막 문장 → "Policy-level comparison worked where per-decision evaluation is hard"(결정 단위 평가가 어려운 이 문제에서), 서론 "We therefore evaluate"의 therefore 삭제, 2.1 "hand over containers to" → "exchange containers with"(인계), 2.2 "one generator with its own random seed" → "the same generator with a different random seed"(난수만 달리해), 3.4 "dominates the summed cost" → "in the summed cost … still governs the ranking"(순서를 좌우), 표 5 끝 행 "Cost vs. SPT, ES sampled (%)".
- 영어 문체: 매달린 수식어와 모호한 대명사 풀기(4.2 "With each scenario as one paired observation", 4.4 "when the GRPO and GSPO directions were extended as far as ES† moved, their costs remained …", "By our estimate from generations 0–3", 4.5 "(less than half the time with 20 or more trucks)", "we grouped the evaluation days … (Table 7)", 4.1 "On 20,286 validation decisions, pretraining raised …", 2.1 "the terminal's 42 yard cranes", 3.5 "applies the same value", "matching the 96 rollouts of an evolution-strategy generation"). 같은 양은 같은 말로: 물량은 모두 "volume"(2.2 "volume level", 표 7 제목과 4.5, 5장), 3.3 동점 규칙은 "pair index", 그림 8 제목 "seven test scenarios". 그 밖에 1장 "which makes it a theoretically grounded rule for reducing truck waits", "learned dispatching for (flexible) job shop scheduling", 2.4 "Two composite rules …; the third serves …", 3.2 "Three of its properties", 3.4 "the same three three-day schedules (7,500 truck visits per day), newly drawn …", 3.6 "count qualifying days", "A post hoc check found that the planned inventory of one block in scenario C, Y17, also exceeded capacity", 표 6 제목 "Trained-policy changes from SPT on …", 5장 "Our main claim concerns …".
- 영문 초록: 위 고침으로 국문판 1쪽에서 11줄이 되어 Key Words 둘째 줄이 2쪽으로 넘어갔다. 뜻을 두고 줄였다: "We propose a Transformer policy that …, initialized …" → "Our Transformer policy, which attends to job–crane candidates, is initialized …", 진화 전략 문장을 "an evolution strategy that ranks perturbed policies by …"로 합침, "(GRPO, GSPO)"를 비교 대상 문장으로 옮김, "Truck waits incur waiting charges; vessel delays incur charter costs." "randomly"를 되살린 판은 다시 11줄이라 뺀 판을 썼다.
- 국문 Word의 영문 캡션 3개(그림 8, 표 6, 표 7)와 영문 초록을 같은 글자로 바꿨다. 국문 본문은 그대로다.

## 271 쪽 위 머리글을 논문 제목 전체로

- 영문: `\shorttitle{Policy Learning for …}`를 지웠다. 공식 JKICS.cls는 짧은 제목이 없으면 `\@title`을 쓰므로 홀수 쪽 머리글이 "논문 / A Study on Evolution-Strategy-Based Policy Learning for Job Prioritization of Container Terminal Yard Cranes"가 되고 한 줄에 들어간다(공식 예시 main.tex도 `\shorttitle`을 쓰지 않음). [YR-332-du](YR-332-du-official-latex-template.md)의 "논문 / 짧은 제목"은 이 판부터 "논문 / 논문 제목".
- 국문: 학회 Word 양식의 머리글은 "논문 / 논문제목"인데 원고에는 제목만 있었다. 양식 그대로 "논문 / 컨테이너 터미널 야드크레인의 작업 우선순위 결정을 위한 진화 전략 기반 정책 학습 연구"로 맞췄다(header1.xml의 비어 있던 세 글자 묶음을 되살림, 한 줄).

## 검증

- 국문: 스키마 검증 381→383(참고문헌 1문단과 빈 문단 1개), Word 출력 13쪽, 초록과 핵심어 1쪽(영문 초록 10줄, Key Words 2줄), 가운뎃점 0, 줄 머리 인용 번호 0(참고문헌 목록 36줄 제외), 본문 단어 간격 최대 1.59배(그 위는 표의 숫자 칸). 문단 대조로 바뀐 곳은 위 항목과 영문 초록, 영문 캡션 3개, 표 3 위치, 참고문헌 [33]~[36]뿐. 쪽 1, 2(머리글), 6, 7, 13 이미지 확인.
- 영문: 12쪽, 넘침 0, 미정의 참조 0. underfull 80개 중 70개는 참고문헌 목록 안, 본문 10개는 모두 가벼운 것(절 제목 3줄 포함, 270 전 판도 9개로 같은 수준; 앞선 '본문 0'은 잘못 센 것이라 바로잡음). 참고문헌 36개가 국문 목록과 글자 일치(공백, 하이픈 제외). 원본 묶음 20개 파일 단독 빌드가 저장소 PDF와 12쪽 글자 일치. 쪽 1, 2, 3(머리글), 12 이미지 확인.
- 외부로 보낸 것은 Adam의 arXiv 번호와 Kim 2003의 DOI뿐이다(원고 내용은 보내지 않음).

## 다음

- 투고 전 남은 확인: [4] 원문에서 네 규칙(FCFS, 단방향, 최근접, SPT)을 직접 확인(학교 도서관 사본).
