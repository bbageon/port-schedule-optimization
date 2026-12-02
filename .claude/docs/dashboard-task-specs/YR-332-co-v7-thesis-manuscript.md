# YR-332-co · 국문 졸업논문 개정

- 2026-12-02 사용자 요청. [기존 졸업논문 서론](../../../docs/paper/v5/introduction/서론_문장형_초안.md)의 공유 블록 배경을 바탕으로 배차 문제, 실험 방법, 결과, 논의, 참고문헌을 갖춘 국문 원고로 개정했다.
- [국문 투고양식 Word 원고](../../../docs/paper/v7/manuscript.docx) · [동일 원고 PDF](../../../docs/paper/v7/manuscript.pdf) · [본문과 실험 자료 경로](../../../docs/paper/v7/manuscript.md). 기존 서론 과제의 [안내](../../../docs/paper/v5/introduction/README.md)에서 개정판으로 연결한다.
- 원고의 완료 범위는 기존 가중합 학습, 개발 월 및 미사용 시험 월 세 개의 판정까지다. [후속 학습](YR-332-cn-joint-improvement-ranking.md)은 30일 성능 결과 없이 사전등록으로 기술한다.

## 원자료와 검산

- 제목을 「강화학습을 이용한 야드크레인의 트럭·본선 작업 우선순위 결정」으로 정했다. 두 작업이 같은 크레인을 기다릴 때 무엇을 먼저 배정할지가 연구 대상이다. 두 시간의 동시 단축은 본문의 연구 질문에서 다룬다.

- 그림 1과 정책 설명은 [후보 생성·규칙 모방](../../../outputs/reports/yr332_policy_level_search/README.md), [학습 실행기](../../../scripts/v7/es_training.py), [정책망](../../../src/yard_rl/v7/crane/actor_critic.py)과 대조한다.
- 표 1은 [개발 월 집계](../../../outputs/reports/yr332_es_training/summary.json)의 시간 합계를 완료 방문 수와 선박 수로 각각 나누었다. 이전 두 정책은 [승격 해제 후 길이 비교](../../../outputs/reports/yr332_one_hour_flat/README.md)로 대조했다. 모든 가중합 변화는 같은 월의 고전 규칙을 분모로 계산했다.
- 표 2는 [세 시험 월 네 방식의 재생 원본](../../../outputs/reports/yr332_confirmation/runs/)을 사용한다. 트럭은 `truck_minutes / trucks`, 본선은 `ship_minutes / ships / 60`이다. 출구 이동을 더한 `turn_minutes`는 원 판정의 일별 승리 판정에 사용한다. 정책별 평균의 분 단위 차이는 두 시간 정의에서 일치한다.
- 표 3은 같은 원본에서 [확증 실행기](../../../scripts/v7/confirmation_judgment.py)의 `WINDOW = range(2, 30)`을 그대로 사용한다. 일별 트럭 수로 묶어 각 정책의 트럭 총분과 본선 총분을 합한 뒤 같은 집단의 방문 수와 척수로 나눈다. 21·29·22·10·2일 합계가 84일이다.
- 가중합 학습의 확증 판정과 후속 동시 개선의 판정은 별도다. 기존 확증 원자료에서는 세 달 모두 가중합 감소와 본선 시간 증가가 함께 나타났다. 새 학습의 점수와 하루 물량 분포가 동시에 달라져 결과를 특정 변경 하나에 귀속할 수 없다.
- 검수 항목은 Word·PDF 결과표 3개와 원자료의 일치, 국·영문 초록, 도표의 양언어 캡션, 인용 번호와 참고문헌, 두 단 조판이다.

## 한국통신학회논문지 서식

- [첨부 화면의 학회 공지](https://journal.kics.or.kr/board/article/118?lang=ko)와 [학회 양식 안내](https://journal.kics.or.kr/board/article/187?lang=ko)를 확인했다. 국문 일반논문에 해당하는 [국내논문지 투고양식](https://www.kics.or.kr/html/?pmode=BBBS0000300108&smode=view&seq=2201)의 첨부 ‘논문투고양식.docx’를 사용했다. 내려받은 원본 SHA-256은 `7b4e37119d6ad9636b4efecc8ac9956e9504c272a49978b8f520472fbc078c97`이다.
- 투고용 원본의 제목·초록·키워드·본문·캡션 스타일, A4 및 두 단 본문을 적용했다. 저자란이 없는 투고양식에 맞추고 원고 내부 저장소 경로는 Markdown에 두었다. 국내 발표문헌으로 우제민 등(2012)의 야드크레인 배차 연구를 직접 인용했다.
- Word에서 편집본을 열어 PDF로 출력하고 각 쪽을 이미지로 검수했다. 출구 이동시간의 처리, 혼잡도별 지표 및 진행 중인 후속 검증의 범위는 본문에 명시했다.
