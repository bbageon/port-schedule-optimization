# YR-332-cq · 원고 수정 목록 14 — 초록 다시 쓰기 230 (2026-12-18, 제안 — 2차 안) · 트랜스포머 명시 231·232

- 상위: [[YR-332-cq]] · [수정 목록 13](YR-332-cq-fix-list-13.md)(216~229, 반영 완료). 상태 표기와 반영 규칙은 [목록 1](YR-332-cq-fix-list.md)을 따른다.
- 사용자 지시(12/18) "초록에 수평형 터미널이라고 쓰기보다는 컨테이너 터미널이라고 쓰는게 어때? 그리고 연구용어가 아닌,, 일반적인 기술적용어로 쓰는게 좋을꺼같아. 다시 한번 작성해볼래? 깝자기 합성 시나리오가 나오고, 진화전략이 나오니까 약간 이상한데 두괄식으로 구성하더라도 어느정도 논리적인 구성이 있게 한번 작성해봐".
- 사용자 의견(12/18, 1차 안을 본 뒤) "아 조금 .. 이상한데 유명한 연구 논문을 참고해서 다시 작성해볼래?" → 2차 안이 현재 제안이고, 1차 안은 기록으로만 남긴다.
- 사용자 질문(12/18, 2차 안을 본 뒤) "근데 transformer 에 대한 내용은 왜 없어? 결국 transformer 를 진화전략을 적용한거아냐?" → 231·232.
- 사용자 지시(12/18) "트랜스포머를 왜 적용하고, 어떻게 설계한것에 대한 내용이 초록에 녹아들고, 본문 내용에 포함이 되어야할꺼같은데?" → [수정 목록 15](YR-332-cq-fix-list-15.md)의 233(초록 3차 안)과 234~240이 230 2차 안·231·232를 대신한다.
- **원고는 고치지 않았다.** 승인되면 국문 Word 원고의 국·영문 초록과 영문 LaTeX 초록을 함께 바꾼다.

## 지금 초록의 문제

- 첫 문장 '수평형 터미널' 다음에 곧바로 '방법 개발에 쓴 30일 합성 시나리오'의 규칙 비교가 나오고, 이어서 진화 전략이 나온다. 왜 학습이 필요한지(규칙의 한계)와 왜 진화 전략인지(강화학습의 어려움)가 결과 뒤 마지막 문장에야 나온다.
- 이 연구 안에서만 쓰는 말이 많다: 합성 시나리오, 방법 개발, 섭동한 후보, 67배, 사전 등록, 시험 시나리오, 그룹 상대 정책 경사 두 방법, 학습 예산, 신용 할당, 관측 물량.

## 230 2차 안 — 잘 알려진 논문의 초록 구성을 따름 (현재 제안)

1차 안은 결과를 3번 '본 연구' 문장에 함께 넣고 방법 설명을 그 뒤에 두었다. 그래서 '무엇을 했나 → 어떻게 → 결과' 순서로 읽히지 않았다. 2차 안은 아래 세 초록의 구성을 따른다. 공개 초록만 읽었고, 원고 내용은 외부로 보내지 않았다.

| 참고 초록 | 따른 구성 | 2차 안의 자리 |
|---|---|---|
| Zhang 외 2020, NeurIPS "Learning to Dispatch for Job Shop Scheduling via Deep Reinforcement Learning" | 우선순위 규칙이 널리 쓰인다 → However 한계 → In this paper, we propose … → 핵심 설계 → Experiments show … | 같은 배차 문제라 뼈대(1·2·3·4·5)를 그대로 따름 |
| Salimans 외 2017 "Evolution Strategies as a Scalable Alternative to Reinforcement Learning" | 진화 전략은 효과가 늦게 나타나는 결정에도 영향을 받지 않고 가치 함수가 필요 없다는 장점을 한 문장으로 | 4 (2의 둘째 한계를 받음) |
| Mnih 외 2015, Nature "Human-level control through deep reinforcement learning" | 배경 → 도전 → Here we … → 시험 → 결과, 한 문장에 한 역할 | 문장마다 역할 하나 |

흐름: 배경(규칙이 쓰인다) → 그러나(두 한계) → 본 논문의 제안 → 방법의 핵심 → 실험 결과 → 학습된 행동 → 비교. 2의 두 한계(대기열을 고려하지 않음, 결정별 기여)를 6과 4가 하나씩 받는다.

| 순서 | 역할 | 국문 | 영문 |
|---|---|---|---|
| 2-1 | 배경 | 컨테이너 터미널의 야드크레인은 외부 트럭의 반출입과 선박 양적하를 함께 처리하며, 작업 순서는 흔히 최단 처리시간 우선(SPT) 같은 우선순위 규칙으로 정한다. | Yard cranes in container terminals serve both external trucks and vessels, usually in an order set by priority rules such as shortest processing time (SPT). |
| 2-2 | 한계 | 그러나 이러한 규칙은 대기열을 고려하지 않고, 결정의 효과가 몇 시간 뒤에 나타나 강화학습은 결정별 기여를 평가하기 어렵다. | However, such rules ignore queues, and because decisions take effect hours later, reinforcement learning struggles to credit individual decisions. |
| 2-3 | 제안 | 본 논문에서는 SPT를 모방하도록 초기화한 신경망 배차 정책을 진화 전략으로 개선하는 방법을 제안한다. | In this paper, we improve a neural dispatching policy, initialized to imitate SPT, with an evolution strategy. |
| 2-4 | 방법의 핵심 | 진화 전략은 무작위로 변형한 후보 정책들을 같은 작업 일정으로 시뮬레이션해 트럭 턴타임과 본선 작업시간의 가중 합이 작은 쪽으로 갱신하므로 결정별 기여를 평가할 필요가 없다. | It simulates randomly perturbed copies of the policy on shared schedules and moves toward copies with lower weighted truck and vessel time, without crediting individual decisions. |
| 2-5 | 실험 결과 | 시뮬레이션 실험에서 제안 방법은 학습에 쓰지 않은 시나리오 7개 모두에서 규칙 7개 중 가장 좋은 SPT보다 가중 합을 평균 6.07% 줄였다. | In simulation experiments, the trained policy had lower weighted time than SPT, the best of seven rules, in all seven scenarios unseen in training, by 6.07% on average. |
| 2-6 | 학습된 행동 | 학습된 정책은 트럭 대기열이 길면 트럭을 먼저 처리해 트럭 시간을 줄이고 본선 시간을 늘렸으며, 감소 폭은 트럭이 많은 날에 컸고 관측 수준의 물량에서는 작았다. | It served trucks first when their queues were long, so truck time fell and vessel time rose; savings were larger on busy days and small at observed volumes. |
| 2-7 | 비교 | 같은 초기 정책과 학습량에서 정책 경사 기반 강화학습인 GRPO와 GSPO의 감소율은 시나리오 3개에서 최대 1.49%로 진화 전략의 5.31~6.05%보다 낮았다. | With the same initial policy and training budget, the policy-gradient methods GRPO and GSPO saved at most 1.49% in three scenarios, against 5.31–6.05% for the evolution strategy. |

- 1차 안과 달라진 점: 결과를 '시뮬레이션 실험에서'로 시작하는 따로 문장(2-5)으로 뗐다. SPT는 배경(2-1)에서 먼저 소개하고, 국문은 논문 관용 표현 '본 논문에서는 … 제안한다'로 썼다. '가중 합'은 2-4에서 '트럭 턴타임과 본선 작업시간의 가중 합'으로 처음 정의한다.
- 2-2는 PPO(결정마다 보상)뿐 아니라 GRPO·GSPO(경로 전체에 같은 점수)도 포함하도록 '결정마다 보상을 주는 강화학습'이 아니라 '결정별 기여를 평가하기 어렵다'로 썼다. 2-7은 '시나리오 3개에서'로 비교 범위가 E~G임을 밝힌다.
- 숫자 근거([es-manuscript-numbers.json](../../../docs/paper/v7/es-manuscript-numbers.json)): 7개 모두 SPT보다 낮음·평균 6.07%(일곱 시나리오 평균 −6.067), GSPO의 E~G 최대 1.49%(−1.488), 진화 전략 5.31~6.05%(상한 적용).
- 길이: 국문 580자, 영문 1,099자. 국문 원고 사본에 넣어 Word로 출력하니 국문 11줄·영문 10줄로 지금과 같고, 핵심어까지 1쪽에 들어가 전체 12쪽이 유지되었다. 줄이기 전 안은 국문이 12줄이 되어 '강화학습으로는'→'강화학습은', '트럭 작업을'→'트럭을', '줄였으며, 평균 감소율은 6.07%였다'→'평균 6.07% 줄였다'로 줄였다.

## 231·232 트랜스포머 명시 (12/18 추가 제안)

- 사실: 정책 신경망은 트랜스포머 구조다. 4-헤드 어텐션 블록 2층, 폭 32이고, 블록마다 작업 간 셀프 어텐션과 작업–크레인 쌍 정보를 쓰는 크레인 어텐션, 잔차 연결·층 정규화·피드포워드를 둔다([actor_critic.py](../../../src/yard_rl/v7/crane/actor_critic.py), 등록 이름 `kind='transformer'`). 진화 전략은 이 정책의 가중치 39,521개 전체(임베딩·어텐션 블록·점수 헤드, 가치 헤드 제외)를 변형한다([es_training.py](../../../scripts/v7/es_training.py)).
- 구조는 ReSched(ICLR 2026)의 두 갈래 어텐션을 참고한 독립 구현이다([YR-332-av](YR-332-av-resched-ppo-diagnostic.md)). 위치 인코딩은 쓰지 않는다.
- 빠진 까닭: 본문 3.3절이 "32차원 임베딩과 4-헤드 어텐션 층 2개"라고만 쓰고 '트랜스포머'라는 이름도, ReSched 인용도 없다. 초록은 본문을 따라 '신경망'으로 일반화했다.

| 번호 | 위치 | 지금 | 제안 |
|---|---|---|---|
| 231 | 초록 2-3·2-4 | 신경망 배차 정책 / a neural dispatching policy; 같은 작업 일정으로 | 트랜스포머 기반 배차 정책 / a Transformer-based dispatching policy; 같은 일정으로(1쪽 맞춤) |
| 232 | 3.3절 정책 신경망 | 32차원 임베딩과 4-헤드 어텐션 층 2개 | 트랜스포머 인코더 2층(4-헤드, 32차원)으로, ReSched[인용]처럼 작업 간 셀프 어텐션과 작업–크레인 쌍 정보를 쓰는 크레인 어텐션을 둔다. 후보에는 순서가 없어 위치 인코딩은 쓰지 않는다. 참고문헌에 ReSched 추가(저자·제목은 반영 때 공개 논문 쪽에서 확인) |

- 231 길이: 국문 582자, 영문 1,110자. Word 출력에서 국문 11줄·영문 10줄, 핵심어 1쪽, 전체 12쪽이 유지되었다.
- 39,521개는 3.4절에 이미 있다('39,521차원 매개변수 공간'). 232는 이름과 출처만 더한다.

## 230 1차 안 (기록 — 사용자 의견 "조금 이상"으로 2차 안이 대신함)

배경 → 기존 방법의 한계 → 본 연구와 핵심 결과(두괄) → 한계를 피하는 방법의 핵심 → 학습 정책이 바꾼 것 → 강화학습과의 비교.

| 순서 | 역할 | 국문 | 영문 |
|---|---|---|---|
| 1 | 배경 | 컨테이너 터미널의 야드크레인이 외부 트럭의 반출입과 선박 양적하를 함께 처리하면, 작업 순서가 트럭 턴타임과 본선 작업시간을 좌우한다. | When yard cranes in a container terminal serve both external trucks and vessels, job order shapes truck turn time and vessel handling time. |
| 2 | 한계 | 흔히 쓰이는 우선순위 규칙은 대기 상황과 무관하게 순서가 고정되고, 강화학습은 결정의 영향이 늦게 나타나 결정별 기여를 평가하기 어렵다. | Common dispatching rules keep a fixed order regardless of queues, and reinforcement learning must assign credit to decisions whose effects appear hours later. |
| 3 | 본 연구·핵심 결과 | 본 연구는 규칙 7개 중 성능이 가장 좋은 최단 처리시간 우선(SPT)을 모방하도록 초기화한 배차 신경망을 진화 전략으로 개선하여, 학습에 쓰지 않은 시나리오 7개 모두에서 두 시간의 가중 합을 SPT보다 줄였다(평균 6.07%). | We initialize a neural dispatching policy to imitate shortest processing time (SPT), the best of seven rules, and improve it with an evolution strategy; it outperformed SPT on the weighted sum of the two times in all seven scenarios unseen in training, by 6.07% on average. |
| 4 | 방법의 핵심(2의 둘째 한계) | 진화 전략은 무작위로 변형한 후보 정책들을 같은 일정에서 실행해 이 가중 합으로 순위를 매기므로, 일정 하나에 약 24,000번인 결정 각각의 기여를 평가할 필요가 없다. | The method ranks randomly perturbed copies of the policy on shared schedules by this sum, so it never credits the roughly 24,000 decisions of a schedule one by one. |
| 5 | 바뀐 것(2의 첫째 한계) | 학습 정책은 트럭 대기열이 길면 트럭을 먼저 처리해 트럭 시간을 줄이고 본선 시간을 늘렸으며, 절감은 트럭이 많은 날에 컸고 실제 관측된 수준의 물량에서는 작았다. | The trained policy served trucks first when their queues were long, so truck time fell and vessel time rose; savings were large on busy days but small at observed volumes. |
| 6 | 비교 | 같은 초기 정책과 학습량으로 비교한 시나리오 3개에서 강화학습 방법 GRPO와 GSPO의 절감은 최대 1.49%로 진화 전략의 5.31~6.05%에 못 미쳤다. | With the same initial policy and budget, the reinforcement learning methods GRPO and GSPO saved at most 1.49% in three scenarios, against 5.31–6.05% for the evolution strategy. |

- 1차 안 길이: 국문 560자, 영문 1,086자, Word 출력에서 국문 11줄·영문 10줄·전체 12쪽. 영문 첫 안(약 1,140자)은 11줄이 되어 줄였다.

## 말 바꾸기 대응 (1·2차 공통)

| 지금 | 제안 |
|---|---|
| 수평형 터미널 / terminals with blocks parallel to the quay | 컨테이너 터미널 / container terminals (블록 배치는 1장·2.1절에 그대로) |
| 방법 개발에 쓴 30일 합성 시나리오, 시험 시나리오 | 학습에 쓰지 않은 시나리오 / scenarios unseen in training |
| 고전 배차 규칙 7종 | 우선순위 규칙 7개 / seven rules |
| 정책 전체를 섭동한 후보 | 무작위로 변형한 후보 정책 / randomly perturbed copies of the policy |
| 트럭 시간에 본선 시간의 67배를 더한 비용, 가중 비용 | 트럭 턴타임과 본선 작업시간의 가중 합 / weighted truck and vessel time |
| 그룹 상대 정책 경사 두 방법 | 정책 경사 기반 강화학습인 GRPO와 GSPO / the policy-gradient methods GRPO and GSPO |
| 학습 예산 | 학습량 / training budget |
| 결정별 신용 할당 | 결정별 기여 평가 / credit individual decisions |
| 관측 물량에 가까운 날 | 관측 수준의 물량 / observed volumes |

- '트럭 턴타임', '본선 작업시간'은 핵심어와 본문 측정값의 이름이라 유지한다. 2-1의 작업 설명만 일반어 '선박 양적하'로 쓴다.

## 초록에서 빠지는 것 (본문에는 그대로)

- 시나리오 길이 30일과 사전 등록 3곳(3.6절), 가중치 67의 근거(2.3절), 후보 정책 간 순위가 일정이 바뀌어도 일관되었다는 분석(4.4절), 일정 하나의 결정 약 24,000번(1장). 2-4가 '결정별 기여를 평가할 필요가 없다'로 비교의 이유를 앞에서 받으므로, 지금 마지막 문장은 뺀다.
- 남는 숫자는 모두 지금 초록과 같다(7개, 6.07%, 3개, 1.49%, 5.31~6.05%).

## 반영할 때

- 국문 Word 원고의 국·영문 초록 두 문단과 영문 LaTeX 초록을 2-1~2-7(231 포함)로 바꾸고, 국문 원고 1쪽에 핵심어까지 들어가는지와 영문 PDF 쪽수를 다시 확인한다.
- 232는 국문 3.3절과 영문 3.3절을 함께 고치고, 두 판의 참고문헌 번호가 하나씩 밀리는지 확인한다.
