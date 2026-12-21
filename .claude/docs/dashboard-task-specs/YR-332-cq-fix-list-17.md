# YR-332-cq · 원고 수정 목록 17 — 전체 점검 243~253 (2026-12-19, 제안)

- 상위: [[YR-332-cq]] · [수정 목록 16](YR-332-cq-fix-list-16.md)(242 가운뎃점 빼기, 반영). 상태 표기와 반영 규칙은 [목록 1](YR-332-cq-fix-list.md)을 따른다. · 다음 [수정 목록 18](YR-332-cq-fix-list-18.md)(제목 변경과 그림 캡션 반영, 그림 검토 254~261 제안).
- 사용자 지시(12/19) "지금 논문 점검해줘". 점검만 하고 원고는 고치지 않았다. 아래 항목은 모두 **제안**(사용자 답 대기)이다.
- 점검 대상: fcc7290d의 국문 Word 원고와 국문 PDF, 영문 tex와 영문 PDF.
- 점검 기준: [작성 하네스](../../rules/thesis-writing-harness.md)의 긍정형, 배경, 가운뎃점, 터미널 이름 원칙. 두 판 내용 일치, 수치, 인용, 그림과 표 번호, 쪽 배치도 보았다.

## 점검 결과 — 문제없음

- **두 판 일치**
  - 장과 절의 문단을 하나씩 대조했다. 문장 내용과 수치는 두 판이 같다.
  - 본문 숫자를 기계로 대조했다. 남는 차이는 세 가지뿐이고 모두 표기 차이다.
    - 국문은 캡션이 두 언어라 같은 숫자가 두 번 나온다.
    - 영문 그림 글자는 PDF에서 글자로 뽑히지만, 국문 그림은 이미지라 뽑히지 않는다.
    - 금액 표기가 다르다('266만 원' / 'KRW 2.66 million', '4만 원' / 'KRW 40,000').
- **참고문헌**: 두 판 모두 35개이고 순서, 저자, 제목이 같다. 국문 [1]~[35]는 처음 나온 순서다.
- **그림과 표**: 그림 1~10과 표 1~7이 처음 언급된 순서대로 번호가 붙어 있고, 모두 본문에서 언급한다.
- **원칙**
  - 가운뎃점은 0개다.
  - 터미널 이름은 참고문헌 [17](설비 제원 출처)에만 있다. 52번에서 정한 대로 참고문헌은 둔다.
  - 그림 원본(.tex)에도 이름이 없다.
- **쪽 배치**: 국문 12쪽, 영문 12쪽. 쪽 이미지에서 표 넘침, 그림 잘림, 큰 빈칸은 보이지 않았다.

## 243 서론 1문단 둘째 문장을 분야 일반 사실로 (배경 원칙) — 12/21 반영([수정 목록 23](YR-332-cq-fix-list-23.md))

- 현재 국문: "대기 중인 트럭을 먼저 처리하면 트럭의 대기는 줄지만 안벽으로 보낼 컨테이너가 늦어질 수 있다."
- 현재 영문: "Serving a waiting truck releases it sooner but may delay delivery of a container to the quay."
- 문제: 하네스의 배경 원칙이 예로 든 '트럭을 먼저 처리하면 …'과 같은 문장이다. 12/18 초록에서 사용자가 "우리 연구에서 사용한 정책"이라고 지적한 문장이 서론에는 그대로 남아 있다.
- 제안 국문: "따라서 야드크레인의 작업 순서는 트럭의 대기와 안벽으로 보낼 컨테이너의 공급 시점을 함께 좌우한다."
- 제안 영문: "The crane's job order therefore shapes both truck waits and the delivery of containers to the quay."
- 근거: 앞 문장 [1](처리 능력 공유)에서 바로 따라 나오는 사실이고, 승인된 초록 3-1과 같은 뜻이다.

## 244 서론 신용 할당 문단의 시뮬레이터 측정값을 4.4절로 (배경 원칙) — 12/21 반영([수정 목록 23](YR-332-cq-fix-list-23.md))

- 현재 국문(1장 5문단): "3일 일정 하나에는 약 24,000번의 크레인 결정이 있고, …. 본 시뮬레이터에서 SPT의 결정 하나를 바꾸면 이후 수백 번의 트럭 작업 시각이 달라졌고, 그 변화는 하루 넘게 이어졌다."
- 문제: 하네스는 '3일에 약 24,000번' 같은 시뮬레이터 측정값을 배경 대신 방법이나 결과에 두라고 한다. 이 문단의 문장이 그 예와 같다.
- 제안 국문(서론):
  - "이 문제에서는 개별 결정 단위의 신용 할당이 어렵다."
  - "야드크레인은 유휴 상태가 될 때마다 결정을 내리며, 한 결정은 몇 시간에서 며칠에 걸친 대기열의 상호작용을 거친 뒤에야 턴타임과 작업시간에 반영된다(4.4절)."
  - "정책과 무관한 외부 트럭 도착의 변동도 결과를 바꾼다 [13]."
- 제안 영문(서론):
  - "A yard crane decides whenever it becomes idle, and a decision affects turn and handling times only after queues interact over hours or days (Sec. 4.4)."
- 제안 국문(4.4절 해석 문단의 둘째 문장 교체)
  - 현재: "3일 일정 하나에는 수많은 결정이 있지만 비용은 하나뿐이다."
  - 제안: "3일 일정 하나에는 약 24,000번의 결정이 있지만 비용은 하나뿐이고, SPT의 결정 하나를 바꾸면 이후 수백 번의 트럭 작업 시각이 하루 넘게 달라졌다."
- 제안 영문(4.4절): "… a three-day schedule returns one cost for about 24,000 decisions, and changing one SPT decision altered the job times of hundreds of later truck visits over more than a day."
- 효과: 4.4절의 '신용 할당이 어렵다'는 해석에 실제 측정값이 붙는다. 서론은 문제의 성질과 인용만 남는다.
- 선택지: 이 문단을 배경이 아니라 연구 문제 제기로 보고 그대로 둘 수도 있다. 권장은 옮기는 쪽이다.

## 245 서론 3문단 '흔히 … 쓰이며 [4]'를 인용이 받치는 범위로 — 12/21 반영([수정 목록 23](YR-332-cq-fix-list-23.md))

- 현재 국문: "트럭을 상대하는 야드크레인의 배차(dispatching)에는 흔히 선착순(FCFS), 단방향 이동, 최근접 작업, 최단 처리시간 우선(SPT) 같은 단순 규칙이 쓰이며, Kim 등은 이 규칙들을 동적계획 방법과 함께 시뮬레이션으로 비교하였다 [4]."
- 현재 영문: "Yard cranes serving trucks are commonly dispatched by simple rules, …, which Kim et al. compared by simulation with a dynamic-programming method [4]."
- 문제: '흔히 쓰인다'(현장 사용)를 [4]가 받치는지 확인하지 못했다.
  - Semantic Scholar에서는 출판사가 초록을 가렸다.
  - ScienceDirect는 접근이 거부되었다(403).
  - 12/18 사용자는 초록의 같은 표현을 "우리 추측"이라며 뺐다.
- 제안 국문: "트럭을 상대하는 야드크레인의 배차(dispatching) 규칙으로, Kim 등은 선착순(FCFS), 단방향 이동, 최근접 작업, 최단 처리시간 우선(SPT) 같은 단순 규칙을 동적계획 방법과 함께 시뮬레이션으로 비교하였다 [4]."
- 제안 영문: "For yard cranes serving trucks, Kim et al. compared simple dispatching rules, such as first-come-first-served (FCFS), uni-directional travel, nearest job and shortest processing time (SPT), with a dynamic-programming method by simulation [4]."
- 남는 확인: 네 규칙이 [4]에 실제로 나오는지는 원문을 보아야 한다. 2.4절 기본 규칙 문장도 같은 인용을 쓴다. 학교 도서관 사본이 있으면 확인한다.

## 246 방법, 주장, 한계의 부정형 문장을 긍정형으로 (긍정형 원칙) — 12/21 반영([수정 목록 23](YR-332-cq-fix-list-23.md))

관측 사실을 보고하는 문장은 그대로 둔다. 예: '가득 차지 않았다', '상관이 없었다', '못 미쳤다', '끝내지 못한 시나리오', '점선 구간은 평가하지 않았다', '공개되지 않아 가정하였다'.

| 위치 | 현재(국) | 제안(국) | 제안(영) |
|---|---|---|---|
| a 1장 5문단 끝 | 일정 전체의 비용을 비교하므로 결정별 신용 할당이 필요 없다 [14] | 일정 전체의 비용으로 후보 정책을 비교한다 [14] | Evolution strategies instead perturb all policy weights together and compare candidate policies by the costs of complete schedules |
| b 2.1 | 유휴 크레인은 미리 이동하지 않는다 | 유휴 크레인은 다음 작업이 정해질 때까지 제자리에서 기다린다 | idle cranes wait in place until their next job |
| c 2.2 끝 | 생성기는 수입, 수출, 공컨테이너를 구분하지 않는다 | 생성기는 수입, 수출, 공컨테이너를 한 종류로 다룬다 | The generator treats import, export and empty containers as one type. |
| c' 5장 3문단 | 컨테이너 종류(수입, 수출, 공컨테이너)의 미구분 | 한 종류로 다룬 컨테이너(수입, 수출, 공컨테이너) | a single type for import, export and empty containers |
| d 2.3 식 (1) 뒤 | 출구 이동은 포함하지 않는다 | 출구 이동은 측정 구간 밖이다 | and ends before the exit travel |
| e 2.4 | 본선 시간을 SPT보다 줄이지 못하였고 | 본선 시간이 SPT보다 길었고 | Serving vessel jobs first still left vessel time above SPT's and more than doubled truck time. |
| f 3.1 | 계획 소요시간을 고려하지만 트럭 대기열의 길이나 본선의 여유는 고려하지 않으므로 | 계획 소요시간만으로 순서를 정하므로, 트럭 대기열의 길이나 본선의 여유에 따라 … | orders jobs by planned duration alone, so a learned policy that conditions its priority on the truck queue and vessel slack may perform better |
| g 3.2 | 개별 결정에 신용을 할당하지 않는다 | 개별 결정 대신 정책 전체를 평가 단위로 삼는다 | It credits whole policies rather than single decisions, whose effects appear hours or days later. |
| h 3.5 | 설정은 미리 고정하고 조정하지 않았으며, 각 방법은 한 번씩만 학습하였다 | 정책 경사 두 방법은 미리 고정한 설정으로 한 번씩 학습하였다 | Each policy-gradient method was trained once with settings fixed in advance, whereas … |
| i 3.6 | 날짜별 검정은 하지 않았다 | 날짜별 결과는 통과 일수로만 집계하였다 | so days were only counted |
| j 3.6 | 출구 이동시간은 정책과 무관해 판정에 영향이 없다 | 출구 이동시간은 모든 정책에서 같으므로 두 기준의 판정은 같다 | exit travel is the same under every policy, so both criteria give the same verdicts |
| k 4.4 | 이동 거리만으로는 차이가 설명되지 않는다 | 차이는 이동거리뿐 아니라 방향에서도 나온다 | The gap, however, also lies in the direction: |
| l 4.4 끝 | 다른 행동의 확률은 검증되지 않으며 | 다른 행동의 확률은 학습의 검증 범위 밖에 있으며 | so the probabilities of other actions lie outside what training checks, as sampling exposed in scenario C |
| m 5장 2문단 끝 | 모방 정책에서 PPO를 학습하지 않은 것은 … 때문이다 | 모방 정책에서 출발하는 PPO 학습은 기울기 방향이 일정 간에 상관이 없어(4.4절) 비교에서 제외하였다 | PPO from the imitation policy was left out of the comparison because its gradient directions were uncorrelated across schedules (Sec. 4.4). |
| n 5장 3문단 | 생성기는 블록이 넘치는 것도 막지 않는다 | 생성기의 계획은 블록 용량을 넘을 수도 있다 | Generated plans can also exceed block capacity. |
| o 5장 끝 | 효과는 검증하지 않았다 | 효과는 이번 검증 범위 밖이다 | lies outside the tested range |

- a는 244를 받아들이면 그 안에 함께 들어간다.
- 분량: 대부분 같거나 짧아진다. 반영할 때 두 판 12쪽을 다시 확인한다.

## 247 연구 질문 문장의 꾸밈 관계 (국문만) — 12/21 반영([수정 목록 23](YR-332-cq-fix-list-23.md))

- 현재: "본 연구는 일정 전체의 최종 비용만으로 학습한 배차 정책이 구축한 시뮬레이터에서 성능이 가장 좋은 고전 규칙보다 …"
- 문제: '배차 정책이 구축한 시뮬레이터'로 읽혀, 정책이 시뮬레이터를 만든 것처럼 보인다.
- 제안: "본 연구는 일정 전체의 최종 비용만으로 학습한 배차 정책이, 본 연구의 시뮬레이터에서 성능이 가장 좋은 고전 규칙보다 …"
- 영문('in our simulator')은 그대로 둔다.

## 248 국문 초록 '평가 시나리오'를 '시험 시나리오'로 (용어 통일) — 12/21 반영([수정 목록 23](YR-332-cq-fix-list-23.md))

- 현재: "평가 시나리오 7개 평균으로"
- 제안: "시험 시나리오 7개 평균으로"
- 이유
  - 본문은 '시험 시나리오'만 9번 쓴다.
  - 본문의 '평가일'은 3~30일째 28일을 뜻하는 다른 말이다.
  - 영문 초록도 'test scenarios'다.
- 글자 수가 같아 초록 줄 수는 그대로다.

## 249 국문 띄어쓰기 통일 — 12/21 반영([수정 목록 23](YR-332-cq-fix-list-23.md))

본문에서 많이 쓴 붙여쓰기에 맞춘다.

| 바꿀 곳 | 현재 | 제안 | 같은 말의 다른 위치 |
|---|---|---|---|
| 2.4절 복합 규칙 | 크레인 이동 시간에서 대기 시간을 | 크레인 이동시간에서 대기시간을 | 표 2 '거리와 대기시간 복합', 3.3 '트럭 대기시간', 3.6 '출구 이동시간' |
| 2.3절 가중치 문단 | 모든 경과 시간에 | 모든 경과시간에 | 2.3 '경과시간을 분으로' |
| 4.4절 | 이동 거리만으로는 | 이동거리 | 3.3 '빈 이동거리' |
| 국문 초록 | 규칙 모방 학습으로 | 규칙 모방학습으로 | 3.3절 제목 '트랜스포머 정책과 모방학습' |

## 250 표 3 머리글에 † 붙이기 (경미) — 12/20 반영([수정 목록 20](YR-332-cq-fix-list-20.md), 258과 함께)

- 현재: 표 3 머리글은 'ES† | GRPO, GSPO'다. 표 4와 그림 7~9는 'GRPO†', 'GSPO†'로 쓴다.
- 제안: 표 3 머리글을 'GRPO†, GSPO†'로 고친다. 영문 표 3도 같다.
- 이유: †의 뜻(본선 입력 하나를 바꾼 변형 신경망에서 출발)은 표 3 주에서 정의한다. 표 4 주는 '†는 표 3과 같다'로 그 정의를 가리킨다.

## 251 국문 참고문헌 서지 보완 (경미) — 12/20 대체([수정 목록 22](YR-332-cq-fix-list-22.md))

- 영문 bib에는 있는데 국문 목록에 빠진 호수를 넣는다.
  - [1] no. 2
  - [6] no. 5
  - [7] no. 15
  - [19] no. 6
  - [32] no. 4
- 국문 [23]만 쓴 'art.'를 빼서 [7], [11], [24], [28], [35]처럼 번호만 쓴다.
- DOI는 국문에 넣지 않는다. 12쪽 여유가 없다.

## 252 (선택) Adam 인용 추가 — 12/21 반영([수정 목록 23](YR-332-cq-fix-list-23.md))

- 3.4절 "Adam 갱신"과 식 (5) 뒤 "Adam에 전달한다"에 인용이 없다.
- 제안: D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," ICLR, 2015를 넣는다.
- 영향: 국문은 [33]부터 번호가 하나씩 밀린다. 참고문헌이 2줄 늘어난다.
- 넣기 전에 서지를 확인한다.

## 253 (선택) 핵심어에 '트랜스포머' 추가 — 12/21 반영([수정 목록 23](YR-332-cq-fix-list-23.md))

- 233~240 이후 초록과 3.3절이 트랜스포머 정책을 앞세운다. 그런데 핵심어 다섯 개에는 그 말이 없다.
- 제안: 국문 '트랜스포머', 영문 'Transformer'를 넣는다.
- 1쪽에 핵심어 줄 여유가 있는지 반영할 때 확인한다.
