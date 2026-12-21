# YR-332-cq 수정 목록 26 — 그림 표현 통일, 영문 용어와 표현 점검 (346~)

- 상위: [cq 명세](YR-332-cq-paper-strengthening.md) · 이전: [수정 목록 25](YR-332-cq-fix-list-25.md)
- 사용자 지시(2026-12-21): 그림 6을 보여 주며 "일부 그림을 보면, 다른 그림이랑 다르게 컬러로 되어있고 표현방식이 다른거같은데.. 점검해서 어떻게 수정할지 알려줄래?", "지금 논문 표현에 보면.. 영어논문에 맞는 표현인지,, 일반적인 기술적 용어로 사용된건지... 점검해서 알려줄래?"
- 검토 요청이므로 제안만 기록하였다. 346~350은 같은 날 승인되어 반영하였다(아래 '반영 결과'). 351~366과 수정 목록 25의 345도 같은 날 "응 모두 반영해줘"로 승인되어 반영하였다(맨 아래 '351~366, 345 반영 결과').

## 346~350 그림 표현 점검 (제안)

점검 방법: 영문 PDF에서 그림 10개를 잘라 나란히 보고, 그림 원본(`english/figures/*.tex`)의 색 정의, 표식, 선 모양, 크기 조절 방식과 PDF 안 글꼴, 글자 크기를 대조했다. 국문 그림은 같은 원본을 한글 라벨로 그린 것이라 고칠 곳이 같다.

| 그림 | 색 | 상자, 패널 제목 | 그림 안 글자 |
|---|---|---|---|
| 1 배치, 2 시간대별 트럭 | 흑백 | 소그림 제목 아래, 보통 | Latin Modern Sans 7.5pt(별도 PDF) |
| 3 측정 구간 | 트럭 파랑, 본선 갈색 | 소그림 제목 위, 굵게 | Heros 8pt |
| 4 배차와 학습 절차 | (a) 파랑 테두리, (b) 갈색 테두리, 옅은 바탕 | 위, 굵게 | Heros 8pt |
| 5 세 최적화 방법 | 방법 색 + 맨 아래 줄 진한 색 채움에 흰 굵은 글자 | 표 모양 상자 | 확대 축소로 7.0pt |
| 6 시나리오와 평가 정책 | 단계마다 색 막대(회색, 파랑, 진회색, 주황)와 옅은 바탕 | 카드 모양 상자 | 확대 축소로 7.0~7.9pt |
| 7 세대별 검증 비용 | 방법 색 | — | 확대 축소로 8.6~9.1pt |
| 8 시나리오별 비용 변화 | 방법 색 | 소그림 제목 아래, 보통 | 확대 축소로 8.5~9.0pt |
| 9 갱신 방향별 검증 비용 | 방법 색 | — | 확대 축소로 8.6~9.1pt |
| 10 우선순위와 작업 종류별 시간 | (a) 회색, (b) 파랑 막대, (c) 갈색 막대 | 위, 굵게 | Heros 8pt |

- 방법별 표식은 이미 같다(ES 빈 원, ES† 찬 원, GSPO† 세모, GRPO† 마름모, GRPO† 점선). 바꿀 필요 없다.
- **346 (권장) 색은 최적화 방법 구분에만 쓴다.** 지금은 같은 색이 그림마다 뜻이 다르다. 파랑은 트럭(그림 3, 4(a), 10(b))이면서 ES†(그림 5, 7, 8, 9)와 사전 등록 시험 단계(그림 6)이고, 주황과 갈색은 본선(그림 3, 10(c)), 진화 전략 학습(그림 4(b)), 최적화 방법 비교 단계(그림 6), GSPO†(그림 5, 7, 8, 9)다. 방법 색(ES 회색, ES† 파랑, GSPO† 주황, GRPO† 보라)은 그림 5, 7, 8, 9에만 두고, 그림 3, 4, 6, 10(b)(c)는 검정과 회색 농도, 선 모양으로 그린다. 그러면 그림 1, 2와도 맞는다.
- **347 (권장) 도식 상자 모양을 하나로 한다(그림 4, 5, 6).** 회색 테두리 0.5pt, 흰 바탕, 모서리 1pt, 같은 화살표. 그림 6의 색 막대와 옅은 바탕, 그림 5 맨 아래 줄의 진한 채움과 흰 글자를 없앤다. 그림 6 견본은 글자 8pt로 만들어 확인했다(견본 폭 234pt, 반영 때 칸 폭을 줄여 216pt로 맞춤).
- **348 (권장) 그림 안 글자를 8pt로 맞춘다.** 그림 5~9는 단 너비에 맞게 확대 축소(`\resizebox`)해 넣어서 글자가 7.0~9.1pt로 제각각이다. 확대 축소 없이 단 너비로 그려 본문 라벨 8pt, 눈금 숫자 7pt로 맞춘다.
- **349 (권장) 글꼴을 하나로 한다.** 그림 1, 2(별도 PDF 네 개: terminal-layout, yard-block, truck-entries, quay-workload)는 Latin Modern Sans, 나머지는 TeX Gyre Heros(Helvetica 계열)다. 그림 1, 2를 Heros로 다시 만든다.
- **350 (권장) 소그림 제목은 패널 아래, 보통 글자로 한다.** 그림 1, 2, 8은 아래, 그림 3, 4, 10은 위에 굵게 있다. IEEE 계열 관례이자 다수인 아래, 보통 글자로 맞춘다.
- 반영 범위: 영문 그림 원본 고친 뒤 국문 그림(PNG 600dpi, SVG)을 같은 원본으로 다시 만들어 Word에 넣는다. 그림 크기가 조금씩 바뀌므로 두 판 쪽수와 그림 위치를 다시 확인한다.

## 346~350 반영 결과

사용자 승인(2026-12-21): "이거는 반영해서 원고 수정하면 될꺼같아". 그림 원본 12개를 고쳐 영문은 다시 빌드하고, 국문은 같은 원본을 한글 라벨로 그려 Word 그림 12개(PNG 600dpi, SVG)를 바꾸었다.

- **346 색**: 그림 3은 측정 구간 선과 점을 검정으로, 그림 4는 상자와 되돌림 화살표를 회색과 검정으로, 그림 10(b)(c) 막대는 진회색(검정 65%) 한 가지로 바꾸었다. 그림 6의 단계 색을 없앴다. 방법 색은 그림 5 머리글, 그림 7, 8, 9와 그림 10(a)의 ES 회색에만 남는다.
- **347 상자**: 그림 4, 5, 6 상자를 회색 테두리(검정 60%), 흰 바탕, 모서리 1~1.5pt로 통일하였다. 그림 5 맨 아래 줄의 진한 채움과 흰 글자를 흰 상자로 바꾸고, 강조는 굵은 글자로 남겼다. 그림 6의 색 막대를 지웠다.
- **348 크기**: 영문의 `\resizebox`(그림 5~9)를 지우고, 그림 1, 2도 `width=\linewidth` 없이 원래 크기로 넣었다. 모든 그림을 폭 217.6pt(영문 단 229pt의 95%) 안으로 그려 국문 단(221pt)에도 확대 축소 없이 들어간다. 라벨은 8pt, 눈금 숫자와 곁주(그림 6 화살표 옆 글, 그림 8 '시간 가중치 67', 그림 9 '미평가 구간', 그림 10 막대 값)는 7pt다. 그림 5는 8pt로 키우면 칸에 넘쳐서, 행 이름을 2~3줄로 나누고 칸 폭을 글자 폭을 재어 정하였다(ES† 61pt, GRPO† 46pt, GSPO† 55pt, 국문은 60.5/50.9/50.9pt). 그림 6은 오른쪽 칸 폭을 4.35→4.0cm(국문 4.8→4.45cm), 그림 7, 9는 그림 틀 222→216bp, 그림 8은 가로축 간격을 줄였다(12→11.6bp/%, 0.12→0.115bp/분).
- **349 글꼴**: 그림 1, 2 원본 네 개를 Latin Modern에서 TeX Gyre Heros(`fontenc` T1, `tgheros`)로 바꾸었다. 글자는 그대로 두고 도형만 줄였다(배치도 0.862, 국문 0.83; 블록 0.815; 시간대별 그래프 둘 0.855). 축 이름('Bay', 'Row', 'Stack height')은 8pt, 눈금은 7pt다.
- **350 소그림 제목**: 그림 3, 4, 10의 소제목을 패널 아래 가운데, 보통 글자 8pt로 옮겼다. 그림 8도 7pt 눈금 글꼴에서 8pt 소제목으로 바꾸었다. 영문 머리말에 공통 스타일 `subcap`을 더했다.
- 국문 그림 8의 '손익분기 시간가치'는 국문 본문과 캡션의 말과 같아 그대로 두었다(용어 통일은 359 제안).
- **검증(영문)**: 13쪽(이전과 같음), 넘침 0, underfull 79(이전과 같음). 그림 안 산세리프 글자는 Heros 8.0pt와 7.0pt뿐이다. 마지막 쪽 왼쪽 단이 192→349pt까지 찬다. 원본 묶음 20개 파일을 따로 풀어 빌드하면 저장소 PDF와 13쪽 글자가 같다.
- **검증(국문)**: Word 출력 13쪽. 그림 10개와 표 7개의 캡션이 모두 이전과 같은 쪽, 같은 단에 있고, 11~13쪽은 단 채움까지 같다. 글자 묶음 760개가 이전과 같고, 문서 XML은 그림 크기 값만 다르다. 스키마 검증 384→384 통과, 가운뎃점 0, 핵심어까지 1쪽. 원고 속 그림 크기는 원래 크기로 맞추었다(예: 그림 5는 218.8×140.4→214.9×177.8pt, 그림 10은 218.8×238.4→176.2×208.1pt).
- 저장소의 국문 그림 PDF 8개(`korean/*.pdf`)와 그림 1, 2 PNG 4개(360dpi)도 새 원본으로 바꾸었다.

## 351~ 영문 용어와 표현 점검 (제안)

점검 방법: 별도 에이전트가 영문 원고 전체를 항만 운영, 일정 계획, 강화학습, 진화 전략 분야의 표준어와 대조하였다. 그 지적을 원고(현재 줄 번호)와 참고문헌에서 다시 확인해 아래에 남겼다. 에이전트가 근거로 든 Plappert 등(2018)은 이 원고가 인용하지 않은 문헌이다(354의 근거는 인용한 Salimans 등 [14]와 일반 용례). 총평은 문법 오류 없이 투고 수준이고, 같은 대상을 다른 말로 부르는 곳과 분야 사람이 다르게 읽을 말이 몇 군데 있다는 것이다.

| 번호 | 위치(영문 tex 줄) | 지금 | 문제 | 수정안 | 등급 |
|---|---|---|---|---|---|
| 351 | 1장 60 | truck deliveries and pickups | 항만 운영 연구에서 delivery는 터미널이 수입 컨테이너를 트럭에 내주는 일(반출)이다. 인용한 [4] 제목도 "Delivery and Receiving"이라 이 구절이 '반출과 반출'로 읽힌다. 그림 10은 Drop-off / Pickup | truck drop-offs and pickups (국문 '반입과 반출' 그대로) | 필수 |
| 352 | 초록 53, 1장 70, 3.4절 제목 등(입력을 뜻하는 곳 약 20곳, 그림 4, 5 포함) | schedule(s) = 3일 분량의 트럭 방문과 본선 기항 | 일정 계획 연구에서 schedule은 보통 결과물(작업마다 시작 시각을 정한 해)이다. 'Policy Optimization on Shared Schedules'가 '일정을 최적화'로 읽힐 수 있다 | 최소안: 처음 나오는 곳에서 한 번 정의(국영문 함께). 대안: 입력은 instance, 실행은 run으로 통일 | 필수(정의) |
| 353 | 3.5절 212, 3.6절 238, 표 6 캡션 297, 5장 364, 그림 6 | optimizer(s), optimizer comparison | 기계학습에서 optimizer는 Adam 같은 갱신 규칙이다. 이 원고도 ES 안에서 Adam을 쓴다. 4.3절 제목과 그림 5 캡션은 이미 optimization method | optimization method(s), optimization-method comparison (국문 '최적화 방법' 그대로) | 권장 |
| 354 | 그림 5 첫 행 | Search space: Parameter space / Action space | 세 방법 모두 신경망 가중치를 찾는다. 차이는 탐험 잡음을 어디에 넣느냐(가중치 대 행동)다 | 행 이름 Exploration in(국문 '탐험 위치'), 칸 내용 그대로 | 권장 |
| 355 | 1장 70, 3.6절 236~238, 표 5, 4.2절 292, 309, 표 7, 그림 6, 8 | pre-registered | 열린 과학에서 사전 등록은 공개 등록처에 시각이 찍힌 기록을 뜻해, 심사자가 등록 번호를 물을 수 있다. 저장소 안 기록만 있으면 pre-specified가 정확하다. 단 이 말은 수정 목록 24에서 사용자가 정한 용어다 | 외부 등록 기록이 없으면 pre-specified(국문 '사전에 정한'), 있으면 그대로 | 권장(조건부) |
| 356 | 3.6절 238 | (E--G), whose pre-registered aggregation caps truck turn time at 24 h… | 'aggregation caps'가 명사 덩어리로 읽혀 동사를 찾다가 다시 읽게 된다 | (E--G); their pre-registered evaluation caps each truck turn time at 24 h and each vessel handling time at 72 h | 권장 |
| 357 | 5장 364, 366, 368 | lies outside the tested range | 국문 '검증 범위 밖'을 그대로 옮긴 말이다. range는 변수 범위에 맞고 신경망 구조, 다른 배치에는 어색하다 | lies outside the scope of this study (긍정형 유지, 국문 그대로) | 권장 |
| 358 | 그림 7 가로축, 4.1절 247, 4.4절 319 | Training generation, every four generations | 그림 7에는 세대가 없는 GRPO†, GSPO†도 있고 표 3은 iteration이라 쓴다 | Training iteration, every four iterations(국문 '학습 반복') | 선택 |
| 359 | 국문 그림 8 캡션과 소제목, 4.5절 두 곳, 5장 | 손익분기 시간가치, 시간가치 | 같은 양을 영문은 time weight, 국문 2.3절은 '시간 가중치'라 한 이름 규칙에 어긋난다 | 국문 '시간가치'를 '시간 가중치'로 통일(영문 그대로) | 권장 |
| 360 | 3.6절 234, 236 | stop condition | 미리 정한 실험 규약의 표준어는 stopping rule | stopping rule | 선택 |
| 361 | 3.5절 212 | until a quay crane would stall | 항만 운영에서는 idle이라 한다. 원고도 2.2절 113줄에서 waited를 쓴다 | would become idle | 선택 |
| 362 | 3.5절 212 | by one-hour discounting | 강화학습 독자는 할인율이나 시간 상수를 기대한다 | 코드에서 할인 형태를 확인한 뒤 discounting with a one-hour time constant 등으로 | 선택 |
| 363 | 2.2절 109 | 5,400 gate containers per day | 명사를 이어 만든 말 | 5,400 containers through the gate per day | 선택 |
| 364 | 2.2절 93, 111 | discharges and loadings | 셀 수 있는 loadings는 드물다 | discharge and loading moves | 선택 |
| 365 | 2.3절 147 | receives a time weight of 67 truck-minutes | 비율과 단위가 섞였다 | is weighted as 67 truck-minutes | 선택 |
| 366 | 초록 53, 2.2절 111, 3.4절 200, 3.5절 212 | worked / Planned moves were fewer than the throughput / within pairs / a variant run | 구어, 양과 개수의 혼용, 어느 쌍인지 모호, 어색한 결합 | was effective / The number of planned moves was below / within mirrored pairs / a variant of the main evolution-strategy run | 선택 |

- 그대로 두어도 되는 말: vessel handling time, truck turn time(끝점을 식 (1)과 그림 3에서 밝힘), time weight와 break-even time weight(2.3절에서 정의), held-out, replication study와 failed replication, planned moves, gross quay crane rate, volume level, job–crane pair, greedy와 sampled selection, rollout, credit assignment, probability-ratio clipping range, search gradient, rank utilities, mirrored pairs, common random numbers, perturbation size(177번에서 정함), imitation policy, yard tractor, external truck, relocation, paired-t, Wilcoxon signed-rank test.
- ES†, GRPO†, GSPO†의 †는 표에서 각주 표시로도 쓰이지만 3.5절 본문에서 뜻을 밝히므로 쓸 수 있다. 제목의 'A Study on'은 군더더기로 보는 문체 지침이 있으나 사용자가 12/20에 정한 제목이라 제안하지 않는다.
- 반영 범위: 351, 353, 356, 357, 360~366은 영문만, 359는 국문만, 352, 354, 355, 358은 두 판을 함께 고친다. 352와 355는 원고 여러 곳이 바뀌므로 승인 때 방식을 정한다.

## 351~366, 345 반영 결과

사용자 승인(2026-12-21): 351~366과 345를 묻는 보고에 "응 모두 반영해줘". 방식을 정할 두 곳은 제안의 기본안으로 하였다. 352는 한 번 정의(최소안), 355는 저장소에서 외부 등록처(OSF 등) 기록을 찾지 못해 pre-specified다(저장소의 `registration.json`, `registry.json`은 내부 기록).

- **351**: 1장 "truck drop-offs and pickups".
- **352**: 서론 진화 전략 문장 뒤에 정의 한 문장을 두 판에 넣었다. 영문 "Here, a schedule is the set of truck visits, vessel calls and initial yard inventory of a given period, which a policy serves until all work is finished.", 국문 "여기서 일정은 정해진 기간의 트럭 방문, 본선 기항, 초기 야드 재고이며, 정책은 모든 작업이 끝날 때까지 이를 처리한다."
- **353**: 3.5절 "effect of the optimization method", 3.6절 "the optimization methods were compared", 표 6 캡션 "optimization-method comparison scenarios", 5장 "comparison of optimization methods", 그림 6 "Optimization-method comparison". 남은 optimizer는 그림 원본 파일 이름뿐이다.
- **354**: 그림 5 첫 행 이름 "Exploration in"(국문 '탐험 위치'). 영문은 이 말(40pt)이 칸에 닿아 행 이름 칸을 35→40pt로 넓히고 GRPO† 칸을 46→44pt(가장 긴 'Per-decision' 43.9pt)로 줄여 칸 위치를 다시 잡았다(폭 214.6→217.0pt).
- **355**: 영문 pre-registered 9곳과 그림 6, 8을 pre-specified로, 국문 '사전 등록' 8곳과 그림 6, 8을 '사전에 정한'으로 바꾸었다. 문장이 어색한 곳은 기준을 밝혔다: 1장 "three of them with a pre-specified criterion"(국문 '판정 기준을 사전에 정한 세 곳'), 3.6절 "the verdict under the pre-specified criterion"(국문 '사전에 정한 기준의 판정'), 4.2절 "Only A--C had a pre-specified criterion"(국문 '판정 기준을 사전에 정한 시나리오는 A~C뿐이다').
- **356**: "(E--G); their pre-specified evaluation caps each truck turn time at 24 h and each vessel handling time at 72 h".
- **357**: 5장 세 곳 "outside the scope of this study"(국문 '이번 검증 범위 밖' 그대로).
- **358**: 그림 7 가로축과 캡션 "Training iteration"(국문 '학습 반복', 캡션 '학습 반복별 검증 비용'), 4.1절 "every four iterations", "over the iterations", 4.3절 "over the iterations"(국문 '4회 반복마다', '반복할수록'). 진화 전략만 말하는 곳(16세대 정책, 0~3세대, 세대당 롤아웃 96회)은 generation/세대 그대로다. 3.5절이 "반복 하나 = 진화 전략의 한 세대와 같은 96회 롤아웃"을 밝힌다.
- **359**: 국문 그림 8 캡션과 소제목, 4.5절 두 곳, 5장 한 곳의 '시간가치'를 '시간 가중치'로 바꾸었다(그림 8 폭 208.6→213.2pt).
- **360~366**: stopping rule(두 곳), "would become idle", "the block cost discounted with a one-hour time constant"(코드 확인: [YR-332-br](YR-332-br-one-hour-discount.md)의 '1시간 할인'은 1시간 뒤 무게 37%, 즉 e^(−t/1h)), "5,400 containers observed passing through the gate per day", "discharge and loading moves"(두 곳), "One vessel-minute is weighted as 67 truck-minutes. This time weight is …"(용어 정의 유지), "was effective", "The number of planned moves was below", "within mirrored pairs", "a variant of the main evolution-strategy run". 초록 문장은 국문판 1쪽 영문 초록에도 같게 고쳤다(1,097자).
- **345**: [13] 제목 링크를 https://openreview.net/forum?id=Hyg1G2AqtQ 로 바꾸었다(영문 bib, 국문 참고문헌 링크). ICLR 2019 공식 포스터 페이지와 mlanthology가 같은 주소를 준다. 지면 글자는 그대로다.
- **검증(영문)**: 13쪽, 넘침 0, underfull 78(이전 79). 서론이 몇 줄 늘어 그림 2, 6~10과 표 4~7의 자리가 조금 옮겨졌으나 모두 처음 언급한 쪽이나 그다음 쪽에 있고, 마지막 쪽 왼쪽 단이 349→413pt까지 찬다. 원고에 pre-registered, optimizer, tested range, stop condition이 남지 않았다. 원본 묶음 20개를 따로 풀어 빌드하면 13쪽 글자가 저장소 PDF와 같다. PDF의 [13] 링크가 OpenReview다.
- **검증(국문)**: Word 출력 13쪽, 그림 10개와 표 7개의 캡션이 이전과 같은 쪽, 같은 단, 같은 높이이고 11~13쪽 단 채움도 같다(서론 정의 문장은 2쪽 오른쪽 단 아래 빈칸에 들어감). 스키마 검증 384→384 통과, 가운뎃점 0, 1쪽 핵심어 그대로. 원고에 '등록', '시간가치', '세대별', '세대마다'가 남지 않았다. 단어 간격 점검에서 새로 걸린 줄은 7쪽 "합산한 SPT 대비 비용 변화율을 4회 반복마다" 하나로, 쪽 이미지에서 윗줄과 같은 간격이라(영문 글자 묶음을 단어로 못 읽은 탓) 두었고, 9쪽 줄 하나는 '반복할수록'으로 줄어 풀렸다.
- 저장소의 국문 그림 PDF 4개(optimizer-comparison, evaluation-design, method-validation, held-out-summary)도 새 원본으로 바꾸었다. 하네스 규칙의 용어 목록에 사전에 정한 / pre-specified, 최적화 방법 / optimization method, 학습 반복 / iteration, 일정 / schedule, 반입 / drop-off를 더했다.

## 367 영문 1쪽 아래 여백 (질문 답변, 제안)

- 사용자 질문(2026-12-21): "영문 판 초록 아래에는 왜 글이 없어..? 왜 여백이 있지?"
- 원인: 영문 tex가 공식 양식의 심사용 옵션 `\documentclass[review]{JKICS}`를 쓴다. 이 옵션은 저자를 숨긴 제목과 초록 쪽을 따로 만들도록 `frontmatter` 끝에서 `\clearpage`를 하므로 본문이 2쪽부터 시작한다(`JKICS.cls` 209~219줄). 공식 예시 `main.tex`도 같은 옵션이며, [YR-332-du](YR-332-du-official-latex-template.md)에서 예시에 맞춘 설정이다. 오류가 아니다.
- 옵션을 빼고 따로 빌드해 보면 본문이 초록 바로 아래에서 시작해 12쪽(지금 13쪽)이 되고 마지막 쪽 오른쪽 단이 349pt까지 찬다. 이때 저자와 소속을 적으면 1쪽 아래 각주로 나온다(지금 원고에는 저자 정보가 없다).
- 후속 질문(12/21, 국문 1쪽 그림을 보여 주며): "국문에는 이렇게 되어있는데 왜 영문에는 저렇게 되있어 KICS 학회 영문 템플릿이 저렇게 되있어?" 공식 묶음(`Downloads/JKICS_latex_v2.zip`, SHA-256 앞자리 10fca8b2)으로 확인하였다.
  - 공식 `main.tex`(11/13)를 그대로 빌드하면 1쪽에 제목, 초록, 키워드만 있고 본문은 2쪽부터다(우리 영문판과 같음). 묶음 안의 예시 `main.pdf`(10/28, 2쪽)는 1쪽 키워드 아래에서 본문이 시작하는 게재본 모양이다.
  - `main.tex` 주석: "IF IT HASN'T BEEN ACCEPTED FOR PUBLICATION, YOU MUST COMMENT THIS PART FOR DOUBLE BLIND REVIEW"(저자, 소속, 사사). 게재 확정 전에는 이중 익명 심사본으로 낸다.
  - 국문판도 1쪽이 제목과 국영문 초록, 키워드 쪽이고 본문은 2쪽부터다. 국문은 초록 두 개와 키워드 두 줄이 들어가 1쪽이 차 보이고, 영문은 초록 하나라 아래가 빈다.
- **367 (제안)**: 심사 투고본은 공식 `main.tex`대로 `[review]`를 유지하고, 게재 확정본에서 옵션을 빼고 저자 정보를 넣는다(그때 영문 12쪽). 원고는 고치지 않았다.

## 368 영문 초록 길이와 투고 파일 이름 (질문 답변, 제안)

- 사용자 질문(12/21): "아니면 추상이 조금 더 길어야하나..? 해당학회의 영문 논문이 어떻게 되어있는지 확인하고 수정해줄래?"
- 투고 규정([Submission and Publication](https://journal.kics.or.kr/static/submission)): "A Korean abstract with maximum 600 words or an English abstract with maximum 200 words", "The paper file name must be composed of English alphabet, numerals, or hyphen, and must not include author information. (A correct example: 20390212.pdf or ATM.hwp)". 쪽수 상한은 없고 게재료가 쪽당으로 붙는다.
- 게재 논문: 학회 디지털 도서관(engjournal.kics.or.kr)의 2026년 51권 9~11호 51편을 읽어, 본문 전문에 한글이 거의 없는 영문 논문 17편을 골랐다. 영문 초록은 중앙값 166단어(65~212), 쪽수는 중앙값 11쪽(5~17)이다. 국문 논문 34편의 영문 초록은 중앙값 136단어다.
- 판정: 우리 영문 초록은 168단어로 영문 논문의 중앙값과 같고 상한 200단어 안이다. 늘릴 근거가 없어 초록은 고치지 않았다. 1쪽 아래 여백은 초록 길이가 아니라 심사용 옵션 때문이다(367). 200단어로 늘려도 3줄쯤 늘 뿐 여백은 남는다.
- **368 (제안, 필수)**: 투고 시스템에 올리는 파일 이름이 규정(영문자, 숫자, 하이픈만, 저자 정보 없음)에 어긋난다. 지금 이름은 공백(영문)과 한글(국문)을 쓴다. 저장소의 제목 이름 규칙(사용자 지시 12/21)은 두고, 올릴 때만 규정에 맞춘 사본(예: `ES-Yard-Crane-Job-Prioritization.pdf`, 원본 묶음 `.zip`도 같은 꼴)을 만드는 안을 제안한다. 원고와 파일은 바꾸지 않았다.
- **368 반영(12/21)**: 사용자 "투고용 파일 이름대로 맞춰주면 될껕아". `docs/paper/v7/submission/`에 `ES-Yard-Crane-Job-Prioritization.pdf`(영문 PDF와 같은 바이트)와 `ES-Yard-Crane-Job-Prioritization.zip`(원본 묶음과 같은 바이트, 안의 20개 파일 이름도 영문자, 숫자, 점, 하이픈, 슬래시뿐)을 두었다. 저장소의 제목 이름 파일은 그대로다.
  - 저자 정보 점검: PDF 정보의 저자 칸은 비어 있으나, 그림 1, 2의 PDF를 넣을 때 pdfLaTeX가 빌드 폴더의 절대 경로(Windows 사용자 이름 포함)를 4곳 기록하고 있었다. 영문 tex 머리말에 `\ifdefined\pdfsuppressptexinfo\pdfsuppressptexinfo=-1\relax\fi`를 넣어 없앴다. 다시 빌드한 PDF는 13쪽 글자와 쪽 이미지(60dpi 픽셀 차이 0)가 이전과 같고, 경로 문자열은 0곳이다. 국문 Word의 작성자 정보도 비어 있다.
  - 투고용 묶음을 따로 풀어 빌드하면 13쪽 글자가 투고용 PDF와 같고 경로 문자열이 없다.
