# YR-332-cq 수정 목록 24 — 파일 이름을 논문 제목으로, [4] 원문 확인, 영문판 전체 문체 검토 (272~342)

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

## 273 [4] Kim 등(2003) 원문의 네 규칙 확인 — 12/21 원문으로 확인 완료

- 공개 서지 정보에는 초록이 없어 처음에는 확인하지 못했다(DOI와 제목만 외부로 보냄). 12/21 사용자가 원문 PDF(Int. J. Production Economics 84(3), 283–292쪽, 10쪽)를 첨부해 직접 읽었다. 원문 파일은 저작권 자료라 저장소에 넣지 않는다.
- 원고와 대조한 결과(원고는 고칠 곳 없음)
  - 서론 "Kim 등은 … 선착순(FCFS), 단방향 이동, 최근접 작업, 최단 처리시간 우선(SPT) 같은 단순 규칙을 동적계획 방법과 함께 시뮬레이션으로 비교하였다[4]": 맞다. 4절(289~290쪽)이 "현재 실무에서 쓰는 순서 규칙"으로 (i) FCFS, (ii) UT(uni-directional travel), (iii) NT(nearest truck first served), (iv) SPT를 정의하고, 첫 실험(표 6)에서 동적계획을 매 결정마다 다시 푸는 DPRHS와 이 규칙들을 시뮬레이션으로 비교한다.
  - 2.4절 "기본 규칙은 선착순, SPT, 최근접 작업 우선, 단방향 이동[4]이다": 맞다(같은 네 규칙). 원문 정의도 원고와 같다: UT는 한 방향으로 가며 남은 트럭을 처리하고 끝나면 반대로, NT는 가장 가까운 트럭, SPT는 이동시간과 하역시간(반출 시 재취급 포함)을 합한 처리시간이 가장 짧은 트럭.
  - 서지([4]): 저자 K. H. Kim, K. M. Lee, H. Hwang, 제목, 84권 3호, 283–292쪽, DOI 10.1016/S0925-5273(02)00466-8이 원문 머리말과 같다.
- 원문에서 새로 확인한 것(원고에 아직 없음)
  - Kim 등은 Q-러닝(표 형식 강화학습)으로 야드크레인의 트럭 순서 규칙 집합을 학습하고(3절), 네 규칙, DPRHS와 비교했다(표 6, 7). 트럭 도착 위치가 몰릴 때는 학습한 규칙이, 고르게 퍼질 때는 SPT가 가장 좋았다.
  - 결론(291~292쪽): "SPT는 여러 상황에서 안정적으로 높은 성능을 보였다." 우리 2.4절의 결과(일곱 규칙 중 SPT가 가장 좋음)와 같은 방향이다.
- 제안(12/21 "341, 342 둘 다 반영해줘"로 두 판에 반영, 결과는 [수정 목록 25](YR-332-cq-fix-list-25.md))
  - **341 (서론 3문단, 권장)**: 학습으로 야드크레인 배차 규칙을 만든 가장 이른 선행연구라 심사자가 언급을 기대할 수 있다. 영문 "… with a dynamic-programming method by simulation\cite{kim2003}." → "… with a dynamic-programming method and a rule set learned by Q-learning in simulation\cite{kim2003}." / 국문 "… 단순 규칙을 동적계획 방법과 함께 시뮬레이션으로 비교하였다[4]." → "… 단순 규칙을 동적계획 방법, Q-러닝으로 학습한 규칙 집합과 함께 시뮬레이션으로 비교하였다[4]." (영문 약 +30자, 국문 약 +18자)
  - **342 (2.4절, 선택)**: SPT를 기준 규칙으로 삼는 근거를 선행연구로 받친다. 영문 "SPT gave the shortest truck and vessel times of the seven rules, …" 문단 끝에 "Kim et al.\ likewise found SPT robust across truck arrival patterns\cite{kim2003}." / 국문 같은 문단 끝에 "Kim 등[4]도 트럭 배차에서 SPT가 여러 도착 상황에서 안정적으로 좋은 성능을 보였다고 보고하였다." (영문 약 +80자, 국문 한두 줄. 반영 때 영문 12쪽, 국문 13쪽 유지를 빌드로 확인)

## 영문판 전체 문체 검토 (274~340) — 12/21 필수와 권장 반영(아래 '반영 결과')

- 방법: 원고를 고치지 않는 별도 검토자가 영문 tex 전체를 문장마다 읽었다(64건). 지적한 "현재" 문구가 tex에 정확히 한 번씩 있음을 다시 확인했고, 하나씩 판단을 달았다. 원고 글은 외부로 보내지 않았다.
- 총평: 문법 오류는 없고 투고 수준에 가깝다. 남은 문제는 **같은 것을 다른 말로 부르는 곳**(가중 비용, 시간 가중치, candidate, truck time)과 **두 갈래로 읽히는 구절** 몇 개다.
- 판단: **필수** = 원어민 심사자가 짚을 곳, **권장** = 고치면 낫다, **선택** = 취향, **보류** = 고치지 않기를 권함. 국문 표시가 있는 항목은 국문판도 같이 고친다.
- 분량: 필수만 넣으면 영문 본문 약 +26자. 권장을 모두 넣어도 줄이는 항목(285, 291, 317, 318, 331)이 있어 12쪽 안에 들어갈 것으로 본다(반영 때 빌드로 확인). 초록은 국문판 1쪽 10줄 제한이 있어 반영 때 다시 잰다.

| 번호 | 곳 | 현재 → 제안 | 판단 |
|---|---|---|---|
| 274 | 초록 | interact in queues → interact through queues | 보류(초록 길이) |
| 275 | 초록 | job--crane candidates → job--crane pairs | 권장, 국문 "작업–크레인 후보" → "작업–크레인 조합" |
| 276 | 초록 | by whole-schedule weighted truck and vessel time → by the weighted cost of truck and vessel time over whole schedules | 권장, 국문 "일정 전체의 트럭과 본선 시간 가중 합" → "일정 전체에서 트럭과 본선 시간을 합한 가중 비용" (10줄을 넘으면 "by the weighted cost of whole schedules") |
| 277 | 초록 | reinforcement learning (GRPO, GSPO) → policy-gradient methods (GRPO, GSPO) | 보류(국문 "강화학습"과 맞춤) |
| 278 | 초록 | "…by 11.2~min on average versus SPT, the best classical rule, lowering weighted time by 6.07\%" → "…, cut truck turn time by 11.2~min and lowered weighted cost by 6.07\% on average versus SPT, the best classical rule" | **필수**("weighted time"은 본문에 없는 말), 국문 "가중 합을 6.07% 줄였다" → "가중 비용을 6.07% 줄였다" |
| 279 | 1장 2문단 | We measure trucks from → We time trucks from | 권장 |
| 280 | 1장 3문단 | first-come-first-served → first-come, first-served | 권장 |
| 281 | 1장 3문단 | follows one fixed order → follows a fixed order | 권장 |
| 282 | 1장 4문단 | to tune such policies → to tune such rules | 권장 |
| 283 | 1장 4문단 | learned dispatching for (flexible) job shop scheduling → learned dispatching policies for … (2곳) | 권장 |
| 284 | 1장 6문단 | can reduce weighted truck and vessel time below → can reduce the weighted cost below | 권장, 국문 "가중 시간을" → "가중 비용을" |
| 285 | 1장 6문단 | to imitate the best, SPT, and improve it → to imitate SPT, the best of them, and improve it | 권장 |
| 286 | 1장 6문단 | and we analyze why experimentally → and we analyze the cause experimentally | 권장(국문 "그 원인을 실험으로 분석") |
| 287 | 1장 6문단 | trades truck time against → trades off truck time against | 권장 |
| 288 | 2.1 | External trucks and yard tractors exchange containers with the cranes in row~0 beside each bay → In row~0 beside each bay, external trucks and yard tractors exchange containers with the cranes | 권장 |
| 289 | 2.1 | 42 yard cranes were placed → are placed | 선택 |
| 290 | 2.2 | vessel calls with their moves and the block assignment → …moves, and the block assignment | 권장 |
| 291 | 2.2 | Evaluation covers days 3--30 of each scenario, the 28 evaluation days. → Days 3--30 of each scenario are the 28 evaluation days. | 권장 |
| 292 | 2.2 | were assumed because hourly volumes are not published → are assumed because hourly volumes are unpublished | 권장(긍정형) |
| 293 | 2.3 | ends before the exit travel → ends before exit travel | 선택 |
| 294 | 2.3 | receives the weight of 67 → receives a time weight of 67 | 권장(시간 가중치 용어 통일) |
| 295 | 2.3 | KRW 2.66 million, KRW 40,000 → KRW~2.66, KRW~40,000 | 권장(줄바꿈 방지) |
| 296 | 2.4 | nearest job first → nearest job | 권장(서론, 표 2와 같게) |
| 297 | 3.1 | follow one fixed order → follow a fixed order | 권장 |
| 298 | 3.2 | Three of its properties → Three properties of the method | 권장 |
| 299 | 3.3 | so that scores do not depend on input order → so that scores are invariant to input order | 권장(긍정형) |
| 300 | 3.3 | Following ReSched, jobs → As in ReSched, jobs | 권장 |
| 301 | 3.3 | Each pair has ten features, such as …, embedded in 32 dimensions, → The ten features of each pair, such as …, are embedded in 32 dimensions, | 권장 |
| 302 | 3.3 | each attention is followed by → each attention block is followed by | 권장 |
| 303 | 3.3 | of SPT's choice over 336,184 SPT decisions → of SPT's choices over 336,184 decisions | 권장 |
| 304 | 3.4 | are added and subtracted to form → are added to and subtracted from \(\theta\) to form | 권장 |
| 305 | 3.4 | As fixed in advance, … and only recorded the validation costs. → As specified in advance, … and recorded the validation costs for reference only. | 권장 |
| 306 | 3.4 | that SPT did not complete was excluded by a rule set in advance → that SPT left incomplete was excluded under a rule fixed in advance | **필수**("a rule set"이 한 낱말로 읽힘) |
| 307 | 3.5 | we trained two policy-gradient methods that → we trained policies with two policy-gradient methods that | 권장 |
| 308 | 3.5 | applies the same value through → applies the same standardized cost through | 권장 |
| 309 | 3.5 | tables and figures mark them → tables and figures label these runs | 권장 |
| 310 | 3.6 | completed without a stop condition → completed without triggering the stop condition | **필수** |
| 311 | 3.6 | The registered measurement days → The pre-registered measurement days | 권장 |
| 312 | 3.6 | the registered verdict → the pre-registered verdict | 권장 |
| 313 | 3.6 | caps truck time at 24~h and vessel time at 72~h → caps truck turn time at 24~h and vessel handling time at 72~h | **필수**(truck time은 방문 평균으로 정의, 상한은 방문별) |
| 314 | 4.2 | In C, the truck time under sampling → In C, truck time under sampling | 선택 |
| 315 | 4.2 | and the vessel cap only to one GRPO call → and the vessel cap to only one call under GRPO | 권장 |
| 316 | 4.2 | With each scenario as one paired observation → With each scenario treated as one paired observation | 권장 |
| 317 | 4.2 | reflects variation across scenarios only, not across training runs → reflects variation across scenarios for one training run | 권장(긍정형) |
| 318 | 4.2 | the savings above are savings relative to → the savings above are relative to | 권장 |
| 319 | 4.3 | whereas GSPO and GRPO stayed near the cost of → whereas those of GRPO and GSPO stayed near that of | 권장 |
| 320 | 4.4 | The gap, however, also lies in the direction: → The update direction, however, also matters: | 권장 |
| 321 | 4.4 | (mean cosine → (mean cosine similarity | 권장 |
| 322 | 4.4 | By our estimate from generations 0--3, its gradient estimate → By our calculation from generations 0--3, its gradient estimate | 권장(estimate 반복) |
| 323 | 4.5 | The trained policy changes its priority with the truck queue. → The trained policy adjusted its priorities to the truck queue. | 권장(결과는 과거형) |
| 324 | 4.5 | whereas SPT's share → whereas SPT's vessel-job share | 권장 |
| 325 | 4.5 | by scheduled start day and averaging → by scheduled start day, and averaging | 선택 |
| 326 | 4.5 | In Eq.~(3), small savings → In (3), small savings | 선택 |
| 327 | 4.5, 그림 8 | about three times the training weight → about three times the time weight used in training; 그림 8 표시 "Training weight 67" → "Time weight 67" | **필수**(신경망 가중치로 오해), 국문 "학습에 쓴 가중치" → "학습에 쓴 시간 가중치", 그림 8 "학습 가중치 67" → "시간 가중치 67"(두 판 그림 다시 빌드) |
| 328 | 5장 1문단 | In three further scenarios with the same … → In three of these scenarios (E--G), with the same … | **필수**(E~G는 일곱 시나리오에 포함), 국문 "비교한 추가 시나리오 세 곳에서" → "이 중 같은 초기 정책과 학습 예산으로 비교한 세 곳(E~G)에서" |
| 329 | 5장 1문단 | The savings concentrated on days → The savings were concentrated on days | 권장 |
| 330 | 5장 2문단 | one network, a final cost, greedy → one network, a final-cost signal, greedy | 권장 |
| 331 | 5장 3문단 | D--G are inputs in which the planned peak inventory → In scenarios D--G, the planned peak inventory | 권장 |
| 332 | 5장 3문단 | crane speeds or of retraining → crane speeds, or of retraining | 선택 |
| 333 | 표 1 | Vessel arrivals per day, S/M/L → Vessel calls per day, S/M/L | **필수**(본문은 모두 vessel calls) |
| 334 | 표 5 | Cost vs.\ SPT, ES sampled → Cost change vs.\ SPT, ES sampled | 선택 |
| 335 | 2.3 | This weight was fixed → This time weight was fixed | 권장(294, 327과 함께) |
| 336 | 2.3 | decisions with at least two candidates → decisions with at least two feasible pairs | 권장(candidate는 3장의 후보 정책) |
| 337 | 그림 4(영문) | Feasible crane--job pairs → Feasible job--crane pairs | 권장(본문, 국문 그림과 같은 순서) |
| 338 | 4.2 | the four further scenarios → the four more scenarios | 선택(3.6절과 같게) |
| 339 | 3.3 | handling time (입력 특징) → container handling time | 선택(vessel handling time과 구별) |
| 340 | 2.2 | by planned block volumes → by planned moves per block | 선택(volume은 일일 트럭 물량에만) |

- 검토자가 짚었지만 고치지 않을 것: 반입을 서론에서 "deliveries"로 썼다는 지적은 현재 원고에 해당 낱말이 없어 해당 없음. 연속 쉼표는 지금처럼 생략하고 뜻이 헷갈리는 곳(290, 332)에만 둔다. 표 4와 그림 6의 GSPO, GRPO 순서는 그대로 둔다.

## 반영 결과 (12/21, 사용자 지시 "필수랑 권장 모두 반영해줘")

- 반영: 필수 7건(278, 306, 310, 313, 327, 328, 333)과 권장 48건(275, 276, 279~288, 290~292, 294~305, 307~309, 311, 312, 315~324, 329~331, 335~337). 영문 tex 56곳, 그림 원본 2개(그림 8 "Time weight 67" / "시간 가중치 67", 그림 4 영문 "Feasible job--crane pairs"). 선택(289, 293, 314, 325, 326, 332, 334, 338~340)과 보류(274, 277)는 그대로 둔다.
- 반영하며 바꾼 것: 286은 다음 문장의 "we analyze"와 겹치지 않게 "and we examine the cause experimentally"로 썼다.
- 국문판: 표시한 항목을 같은 뜻으로 고쳤다.
  - 초록: "작업–크레인 조합의 관계"(275), "일정 전체의 트럭과 본선 시간 가중 비용으로 비교한다"(276), "가중 비용을 6.07% 줄였다"(278). 국문 초록 마지막 줄이 거의 차 있어 한 글자만 늘어도 12줄이 되므로 "조합 간 관계" → "조합의 관계", "단축하여" → "단축해"로 길이를 맞췄다. 사용자가 요청했던 "성능 검증을 위해 …"와 "이는 결정 단위 평가가 …"는 그대로다.
  - 서론 "가중 비용을 줄일 수 있는지"(284), 4.5절 "학습에 쓴 시간 가중치의 약 3배"(327), 5장 "이 중 같은 초기 정책과 학습 예산으로 비교한 세 곳(E~G)에서"(328), 그림 8 국문 그림(PNG 600dpi, SVG, `korean/held-out-summary.pdf`).
  - 313은 국문에도 같은 문제("트럭 시간에 24시간, 본선 시간에 72시간의 상한")가 있어 "트럭 턴타임에 24시간, 본선 작업시간에 72시간의 상한"으로 함께 고쳤다(두 판 같은 뜻 유지).
  - 국문 Word 안의 영문 초록을 새 영문 초록(1,090자)과 같은 글자로 바꿨다.
  - 5장 문단의 한 줄이 낱말 간격 2.12배로 벌어져, 그 문단만 글자 간격을 −0.30pt에서 −0.40pt로 바꿨다(15줄 유지, 1.34배).
- 검증
  - 영문: 12쪽, 넘침 0, 미정의 참조 0, 본문 underfull 11개(모두 가벼움, 이전 10개), 숫자 집합 반영 전후 동일, 원본 묶음 20개 파일 단독 빌드가 저장소 PDF와 12쪽 글자 일치. 렌더링에서 "weighted time", "a rule set", "without a stop", "Vessel arrivals", "three further", "Training weight" 0건.
  - 국문: 스키마 검증 383→383 통과, Word 출력 13쪽, 1쪽에 국문 초록 11줄과 영문 초록 10줄, 핵심어 두 줄, 가운뎃점 0, 표와 그림 위치 이전 판과 같음, 고친 문단 줄 수 모두 같음, 본문 단어 간격 최대 1.59배. 문단 대조로 바뀐 곳은 위 6문단(초록 2, 서론, 3.6절, 4.5절, 5장)뿐. 그림 8 쪽 이미지 확인.
