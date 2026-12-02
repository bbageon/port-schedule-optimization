# YR-332-co · 국문 졸업논문 개정

- 2026-12-02 사용자 요청. [기존 졸업논문 서론](../../../docs/paper/v5/introduction/서론_문장형_초안.md)의 공유 블록 배경을 바탕으로 배차 문제, 실험 방법, 결과, 논의, 참고문헌을 갖춘 국문 원고로 개정했다.
- [편집 원고](../../../docs/paper/v7/manuscript.md) · [검토용 PDF](../../../docs/paper/v7/manuscript.pdf). 기존 서론 과제의 [안내](../../../docs/paper/v5/introduction/README.md)에서 개정판으로 연결한다.
- 원고의 완료 범위는 기존 가중합 학습, 개발 월 및 미사용 시험 월 세 개의 판정까지다. [후속 학습](YR-332-cn-joint-improvement-ranking.md)은 30일 성능 결과 없이 사전등록으로 기술한다.

## 원자료와 검산

- 제목을 「강화학습을 이용한 야드크레인의 트럭·본선 작업 우선순위 결정」으로 정했다. 두 작업이 같은 크레인을 기다릴 때 무엇을 먼저 배정할지가 연구 대상이다. 두 시간의 동시 단축은 본문의 연구 질문에서 다룬다.

- 그림 1과 정책 설명은 [후보 생성·규칙 모방](../../../outputs/reports/yr332_policy_level_search/README.md), [학습 실행기](../../../scripts/v7/es_training.py), [정책망](../../../src/yard_rl/v7/crane/actor_critic.py)과 대조한다.
- 표 1은 [개발 월 집계](../../../outputs/reports/yr332_es_training/summary.json)의 시간 합계를 완료 방문 수와 선박 수로 각각 나누었다. 이전 두 정책은 [승격 해제 후 길이 비교](../../../outputs/reports/yr332_one_hour_flat/README.md)로 대조했다. 모든 가중합 변화는 같은 월의 고전 규칙을 분모로 계산했다.
- 표 2는 [세 시험 월 네 방식의 재생 원본](../../../outputs/reports/yr332_confirmation/runs/)을 사용한다. 트럭은 `truck_minutes / trucks`, 본선은 `ship_minutes / ships / 60`이다. 출구 이동을 더한 `turn_minutes`는 원 판정의 일별 승리 판정에 사용한다. 정책별 평균의 분 단위 차이는 두 시간 정의에서 일치한다.
- 표 3은 같은 원본에서 [확증 실행기](../../../scripts/v7/confirmation_judgment.py)의 `WINDOW = range(2, 30)`을 그대로 사용한다. 일별 트럭 수로 묶어 각 정책의 트럭 총분과 본선 총분을 합한 뒤 같은 집단의 방문 수와 척수로 나눈다. 21·29·22·10·2일 합계가 84일이다.
- 가중합 학습의 확증 판정과 후속 동시 개선의 판정은 별도다. 기존 확증 원자료에서는 세 달 모두 가중합 감소와 본선 시간 증가가 함께 나타났다. 새 학습의 점수와 하루 물량 분포가 동시에 달라져 결과를 특정 변경 하나에 귀속할 수 없다.
- 검수 항목은 원고 표 3개와 원자료의 일치, 참조 대상, 국문 PDF 네 쪽의 표·그림·참고문헌 표시다.
