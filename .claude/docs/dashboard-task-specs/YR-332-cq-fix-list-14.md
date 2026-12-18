# YR-332-cq · 원고 수정 목록 14 — 초록 다시 쓰기 230 (2026-12-18, 제안)

- 상위: [[YR-332-cq]] · [수정 목록 13](YR-332-cq-fix-list-13.md)(216~229, 반영 완료). 상태 표기와 반영 규칙은 [목록 1](YR-332-cq-fix-list.md)을 따른다.
- 사용자 지시(12/18) "초록에 수평형 터미널이라고 쓰기보다는 컨테이너 터미널이라고 쓰는게 어때? 그리고 연구용어가 아닌,, 일반적인 기술적용어로 쓰는게 좋을꺼같아. 다시 한번 작성해볼래? 깝자기 합성 시나리오가 나오고, 진화전략이 나오니까 약간 이상한데 두괄식으로 구성하더라도 어느정도 논리적인 구성이 있게 한번 작성해봐".
- **원고는 고치지 않았다.** 승인되면 국문 Word 원고의 국·영문 초록과 영문 LaTeX 초록을 함께 바꾼다.

## 지금 초록의 문제

- 첫 문장 '수평형 터미널' 다음에 곧바로 '방법 개발에 쓴 30일 합성 시나리오'의 규칙 비교가 나오고, 이어서 진화 전략이 나온다. 왜 학습이 필요한지(규칙의 한계)와 왜 진화 전략인지(강화학습의 어려움)가 결과 뒤 마지막 문장에야 나온다.
- 이 연구 안에서만 쓰는 말이 많다: 합성 시나리오, 방법 개발, 섭동한 후보, 67배, 사전 등록, 시험 시나리오, 그룹 상대 정책 경사 두 방법, 학습 예산, 신용 할당, 관측 물량.

## 230 제안: 여섯 문장의 흐름

배경 → 기존 방법의 한계 → 본 연구와 핵심 결과(두괄) → 한계를 피하는 방법의 핵심 → 학습 정책이 바꾼 것 → 강화학습과의 비교. 2의 두 한계(고정 순서, 결정별 기여)를 4와 5가 하나씩 받는다.

| 순서 | 역할 | 국문 | 영문 |
|---|---|---|---|
| 1 | 배경 | 컨테이너 터미널의 야드크레인이 외부 트럭의 반출입과 선박 양적하를 함께 처리하면, 작업 순서가 트럭 턴타임과 본선 작업시간을 좌우한다. | When yard cranes in a container terminal serve both external trucks and vessels, job order shapes truck turn time and vessel handling time. |
| 2 | 한계 | 흔히 쓰이는 우선순위 규칙은 대기 상황과 무관하게 순서가 고정되고, 강화학습은 결정의 영향이 늦게 나타나 결정별 기여를 평가하기 어렵다. | Common dispatching rules keep a fixed order regardless of queues, and reinforcement learning must assign credit to decisions whose effects appear hours later. |
| 3 | 본 연구·핵심 결과 | 본 연구는 규칙 7개 중 성능이 가장 좋은 최단 처리시간 우선(SPT)을 모방하도록 초기화한 배차 신경망을 진화 전략으로 개선하여, 학습에 쓰지 않은 시나리오 7개 모두에서 두 시간의 가중 합을 SPT보다 줄였다(평균 6.07%). | We initialize a neural dispatching policy to imitate shortest processing time (SPT), the best of seven rules, and improve it with an evolution strategy; it outperformed SPT on the weighted sum of the two times in all seven scenarios unseen in training, by 6.07% on average. |
| 4 | 방법의 핵심(2의 둘째 한계) | 진화 전략은 무작위로 변형한 후보 정책들을 같은 일정에서 실행해 이 가중 합으로 순위를 매기므로, 일정 하나에 약 24,000번인 결정 각각의 기여를 평가할 필요가 없다. | The method ranks randomly perturbed copies of the policy on shared schedules by this sum, so it never credits the roughly 24,000 decisions of a schedule one by one. |
| 5 | 바뀐 것(2의 첫째 한계) | 학습 정책은 트럭 대기열이 길면 트럭을 먼저 처리해 트럭 시간을 줄이고 본선 시간을 늘렸으며, 절감은 트럭이 많은 날에 컸고 실제 관측된 수준의 물량에서는 작았다. | The trained policy served trucks first when their queues were long, so truck time fell and vessel time rose; savings were large on busy days but small at observed volumes. |
| 6 | 비교 | 같은 초기 정책과 학습량으로 비교한 시나리오 3개에서 강화학습 방법 GRPO와 GSPO의 절감은 최대 1.49%로 진화 전략의 5.31~6.05%에 못 미쳤다. | With the same initial policy and budget, the reinforcement learning methods GRPO and GSPO saved at most 1.49% in three scenarios, against 5.31–6.05% for the evolution strategy. |

## 말 바꾸기 대응

| 지금 | 제안 |
|---|---|
| 수평형 터미널 / terminals with blocks parallel to the quay | 컨테이너 터미널 / container terminal (블록 배치는 1장·2.1절에 그대로) |
| 방법 개발에 쓴 30일 합성 시나리오, 시험 시나리오 | 학습에 쓰지 않은 시나리오 / scenarios unseen in training |
| 고전 배차 규칙 7종 | 우선순위 규칙 7개 / seven (dispatching) rules |
| 정책 전체를 섭동한 후보 | 무작위로 변형한 후보 정책 / randomly perturbed copies of the policy |
| 트럭 시간에 본선 시간의 67배를 더한 비용, 가중 비용 | 두 시간의 가중 합 / weighted sum of the two times |
| 그룹 상대 정책 경사 두 방법 | 강화학습 방법 GRPO와 GSPO |
| 학습 예산 | 학습량 / budget |
| 결정별 신용 할당 | 결정별 기여 평가 / assign credit to decisions |
| 관측 물량에 가까운 날 | 실제 관측된 수준의 물량 / observed volumes |

- '트럭 턴타임', '본선 작업시간'은 핵심어와 본문 측정값의 이름이라 유지한다. 1의 작업 설명만 일반어 '선박 양적하'로 쓴다.

## 초록에서 빠지는 것 (본문에는 그대로)

- 시나리오 길이 30일과 사전 등록 3곳(3.6절), 가중치 67의 근거(2.3절), 후보 정책 간 순위가 일정이 바뀌어도 일관되었다는 분석(4.4절). 4가 '결정별 기여를 평가할 필요가 없다'로 비교의 이유를 앞에서 받으므로, 지금 마지막 문장은 뺀다.
- 숫자는 모두 지금 초록과 같다(7개, 6.07%, 약 24,000번, 3개, 1.49%, 5.31~6.05%).

## 길이와 반영할 때

- 국문 560자(지금 547자), 영문 1,086자(지금 1,108자). 국문 원고 사본에 넣어 Word로 출력해 보니 국문 11줄·영문 10줄로 지금과 같고, 1쪽이 핵심어까지 담아 전체 12쪽이 유지되었다.
- 영문 첫 안(약 1,140자)은 11줄이 되어 1쪽이 넘쳤다. 1·2·3·4·5·6의 표현을 줄여 지금 안이 되었다(예: 'the job order'→'job order', 'The evolution strategy ranks'→'The method ranks'). 뜻과 숫자는 같다.
- 반영할 때 영문 LaTeX 초록도 같은 문장으로 바꾸고, 국문 원고 1쪽에 핵심어까지 들어가는지 다시 확인한다.
