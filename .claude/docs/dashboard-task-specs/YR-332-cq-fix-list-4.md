# YR-332-cq · 원고 수정 목록 4 — 99번 제안, 100·101번 승인 (2026-12-15)

- 상위: [[YR-332-cq]] · [수정 목록 1](YR-332-cq-fix-list.md)(1~65) · [수정 목록 2](YR-332-cq-fix-list-2.md)(66~83) · [수정 목록 3](YR-332-cq-fix-list-3.md)(84~98). 상태 표기와 반영 규칙은 목록 1과 같다.
- 사용자 지시(12/15, 국문 표 1 화면 첨부) "표가 혹시 지금 너무 텍스트가 많은데.. 표에는 핵심적이고 일반적인 기술적 용어가 들어가는 게 맞아" → 1차 초안(커밋 `62cdfb60`) → "텍스트를 최소화하고, 우리 연구에서 사용한 용어가 아닌, 일반적인 용어로 사용해서 다시 작성해봐" → 2차 초안(커밋 `0c543351`) → "원래 근거 칸을 넣는 게 일반적인가? … 발생 확률·반출 비율·트럭 도착 피크·학습평가기간·선박당 양적하는 없어도 되고, 일 선박 기항은 이름이 이상하고, 야드 트랙터 왕복 470초는 없어도 될 것 같아" → 아래 3차 초안.
- **대상**: 84~97 반영본(커밋 `aecf44f8`). 항목별 상태는 각 항목에 표시한다.

## 99 · 표 1을 '항목 | 값' 2열의 짧은 표로, 설명과 비교 수치는 2.2 본문으로 (국·영)

- **문제**: 표 1의 오른쪽 열이 문장이고(셀 하나 4~7줄), '바닥·봉우리·설계값·혼잡 시험' 같은 이 논문만의 말이 들어 있다. 하네스 표 가이드는 셀 하나를 제목·머리글만으로 읽을 수 있게 하라고 한다.
- **3차 원칙(사용자 지시 12/15)**: 근거 열을 없애고 출처는 값 옆에 번호로만 단다. 인용이 없는 값은 가정값이라고 표 주석에 한 줄로 쓴다. 본문이 이미 설명하거나 세부인 행(발생 확률, 반출 비율, 트럭 도착 피크, 선박당 양적하, 학습·평가 기간)은 뺀다. '일 선박 기항'은 '하루 입항 선박'으로 바꾸고, 야드 트랙터의 왕복 470초는 뺀다.
- **바꿀 표(국)**: 제목 '표 1. 시뮬레이션 설정'.

| 항목 | 값 |
|---|---|
| 야드 블록 | 21개, 블록당 야드크레인 2대 [16] |
| 하루 트럭 반출입 | 3,500·5,000·7,500·12,500·15,000회 |
| 하루 입항 선박(소·중·대형) | 2·1·0~1척 |
| 선박당 안벽크레인(소·중·대형) | 2·4·6대 |
| 안벽크레인 총생산성 | 시간당 27.5건 [25] |
| 야드 트랙터 | 블록당 3대 |
| 초기 장치율 | 45% |

주: 인용이 없는 값은 가정값이다.

- **바꿀 표(영)**: 'Table 1. Simulation settings', 머리글 Parameter | Value. 행: Yard blocks (21, two yard cranes each\cite{hjncscale}) / Truck visits per day (3,500 / 5,000 / 7,500 / 12,500 / 15,000) / Vessel arrivals per day, S/M/L (2 / 1 / 0--1) / Quay cranes per vessel, S/M/L (2 / 4 / 6) / Gross crane rate (27.5 moves/h\cite{toolkit2007}) / Yard tractors (3 per block) / Initial yard occupancy (45\%). 주석: "Values without a citation are assumed."
- **표에서 빠지는 내용과 갈 곳**
  - 이미 본문에 있어 지우기만: 3,800대·5,400개와 혼잡 시험(2.2 셋째 문단), 도착 곡선의 바닥 38%·피크 시각·시간대 비중 고정(2.2 둘째·셋째), 대형선 확률 0.30(2.2 넷째), 균등 배치(2.1), 3일 학습 일정(3.4), 30일 시나리오(2.2 첫째), 7일 구간 집계(4.5).
  - 본문으로 옮김: 계획 양적하 3,901건과 처리량 환산 4,200~5,300건 [24], 국제 평균 23.5건 [26](2.2 넷째 문단 끝), 측정 장치율 38.6%와 52.4~73.3% [27], 높은 초기 장치율의 블록 포화, 공급 간격 157초와 크레인 주기 131초, 안벽크레인 중앙값 15.6건, 척당 29.1~31.4시간과 계획 13.6~14.1시간(2.2 끝 문단).
  - **논문에서 아예 사라지는 값(사용자 결정)**: 물량 수준의 확률 0.30·0.30·0.25·0.10·0.05, 반출 비율 60%, 선박당 양적하 450~900·1,125~2,250·2,100~4,200건. 본문 2.2는 '선박이 클수록 작업량을 늘렸다'고만 쓴다. 왕복 470초는 본문의 '공급 간격 157초'(3대로 나눈 값)로 남는다. 권장안은 재현을 위해 기존 두 문장에 숫자만 넣는 것이다.
    - 국 2.2 셋째 첫 문장: "하루 물량은 다섯 수준 중 하나다(표 1)." → "하루 물량은 표 1의 다섯 수준 중 하나를 0.30·0.30·0.25·0.10·0.05의 확률로 뽑으며, 트럭의 60%는 반출이다."
    - 국 2.2 넷째 둘째 문장: "선박이 클수록 안벽크레인 수와 작업량을 늘려" → "선박이 클수록 안벽크레인 수와 척당 작업량(450~900·1,125~2,250·2,100~4,200건)을 늘려"
    - 영: "Daily volume takes one of five levels (Table~\ref{tab:environment})." → "Daily volume takes one of the five levels in Table~\ref{tab:environment} with probabilities 0.30, 0.30, 0.25, 0.10 and 0.05, and 60\% of visits are pickups." / "Quay cranes and moves per call grow with call size" → "Quay cranes and moves per call (450--900, 1,125--2,250 and 2,100--4,200) grow with call size"
  - 없어지는 것: 관측 연도(2014년·2020년, 참고문헌에 있음), 131초/건(27.5건에서 계산됨, 본문 '크레인 주기 131초'에 남음), '정책 간 장비 용량 고정', '여러 날에 걸쳐 학습하고 대기열 이월을 평가'.
- **바꿀 본문(국)**
  - 2.2 첫 문단 끝: "표 1은 설계값을 표시하고 관측치와 비교한다." → "표 1은 주요 설정값을 정리한다."
  - 2.2 넷째 문단 끝: "계획 양적하는 크레인 수를 본뜬 터미널의 최근 처리량보다 적었다(표 1)." → "계획 양적하는 하루 평균 3,901건으로, 크레인 수를 본뜬 터미널의 2023~2025년 처리량 연 280만~310만 TEU [24]를 개당 1.6~1.8 TEU로 나눈 하루 약 4,200~5,300건보다 적었다. 안벽크레인 생산성은 총생산성 기준 시간당 25~30건 [25]의 중간값인 27.5건으로 두었으며, 지연을 포함한 2025년 국제 평균은 23.5건이다 [26]."
  - 2.2 끝 문단 앞 두 문장: "야드 장치율은 보고된 수준보다 낮았다. 안벽크레인은 블록당 야드 트랙터 3대를 기다려 본선 작업시간이 계획의 약 2배였다(표 1)." → "측정일의 야드 장치율은 평균 38.6%로, 한 터미널의 2014~2016년 월별 장치율 52.4~73.3% [27]보다 낮았다. 초기 장치율을 더 높이면 양하가 몰린 블록이 가득 찼다. 안벽크레인은 블록당 야드 트랙터 3대를 기다렸는데, 트랙터 공급 간격 157초가 크레인 주기 131초보다 길다. 그래서 시험 시나리오 A~C의 SPT에서 안벽크레인 중앙값은 시간당 15.6건이었고, 척당 작업시간은 29.1~31.4시간으로 계획 13.6~14.1시간의 약 2배였다."
- **바꿀 본문(영)**
  - "Table~\ref{tab:environment} marks design values and compares them with observations." → "Table~\ref{tab:environment} lists the main settings."
  - "Planned moves stayed below the recent throughput of the terminal whose crane count we model (Table~\ref{tab:environment})." → "Planned moves averaged 3,901 per day, below the 4,200--5,300 per day implied by the 2.8--3.1 million TEU per year that the terminal whose crane count we model handled in 2023--2025\cite{bpastats}, at 1.6--1.8 TEU per box. Quay cranes were planned at 27.5 moves/h, the midpoint of the 25--30 gross moves/h benchmark\cite{toolkit2007}; the 2025 gross mean including delays was 23.5 moves/h\cite{wbguide2026}."
  - "Yard occupancy stayed below reported levels. Quay cranes waited for the three yard tractors per block, so vessel handling took about twice its planned duration (Table~\ref{tab:environment})." → "Yard occupancy averaged 38.6\% on measured days, below the 52.4--73.3\% monthly occupancy reported for a terminal in 2014--2016\cite{park2019}; higher starting occupancy overfilled blocks receiving discharges. Quay cranes waited for the three yard tractors per block, which supply one box per 157 s against a 131 s crane cycle. Under SPT in test scenarios A--C, the median quay crane therefore achieved 15.6 moves/h, and calls took 29.1--31.4 h against 13.6--14.1 h planned, about twice the planned duration."
- **표와 본문의 말**: 피크 행이 빠져 표와 본문의 '바닥·봉우리' 차이는 없어졌다. 표의 '반출입·입항·총생산성'은 본문의 '방문·기항·생산성'과 같은 대상이다.
- **인용 순서**: 본문에 [24]→[25]→[26]→[27] 차례로 처음 나오므로 번호는 그대로다. 표에 남는 [16]·[25]는 본문에 먼저 나온다.
- **숫자**: 새 숫자는 없다. 반영 뒤 전후 숫자 대조로 위 '사라지는 값' 외에 빠진 숫자가 없는지 본다.
- **분량**: 표가 12칸 문장 표에서 7행 한 줄 표로 준다(높이 약 1/3). 본문은 4~5문장 는다(권장안이면 숫자 몇 개 더). 쪽수는 같거나 준다(반영 뒤 확인).
- **상태**: 제안(3차). '사라지는 값' 처리를 정한 뒤 국·영문 함께 반영한다.

## 100 · 3.5절에 ‘배차 정책의 학습 설정’ 표 추가

- **상태** — 승인, 원고 반영 대기. 사용자 요청(12/15) “표1 수정목록에 넣어줘”.
- **위치** — 3.5절에서 세 방법의 차이를 설명한 뒤에 넣는다. 대화에서 부른 ‘표 1’은 이 학습 설정표의 임시 번호다. 2.2절의 시뮬레이션 설정표는 99번에서 다루며, 학습 설정표의 최종 번호는 원고 순서를 따른다.

**배차 정책의 학습 설정**

| 항목 | ES† | GRPO·GSPO |
|---|---|---|
| 일정당 실행 | 후보 정책 32개 × 1회 | 단일 정책 × 32회 |
| 학습 중 배차 선택 | 최고점 선택 | 확률에 따라 선택 |
| 학습률 | 0.01 | 0.0003 |
| 회차당 가중치 조정 횟수 | 1회 | 2회 |
| 후보 생성 시 가중치 변화 폭 | 0.032 | — |
| 선택 확률비 제한 폭 | — | 0.02 |

세 방법은 같은 신경망에서 출발해 같은 3일 일정 48개로 학습했다. 한 회차에 일정 3개를 각각 32회씩 실행했으며, 16회차 학습 후에는 모두 최고점 배차를 선택해 평가했다.

† ES는 진화 전략이며, †는 선박 관련 입력 하나의 정의를 바꾼 비교용 실행을 뜻한다.

설정값은 [원고 3.4·3.5절](../../../docs/paper/v7/english/manuscript.tex), [비교용 진화 전략 설정](YR-332-ct-vessel-urgency-input.md), [GRPO 실행 기록](../../../outputs/reports/yr332_grpo16/README.md), [GSPO 실행 기록](../../../outputs/reports/yr332_gspo16/README.md)에서 확인했다.

## 101 · 2.2절 그림 2의 (a)·(b) 제목과 전체 캡션 수정

**승인 · 원고 반영 대기.** 기존 그래프에 아래 제목과 캡션을 붙인다.

- (a) 시간대별 트럭 게이트 진입 횟수
- (b) 시간대별 컨테이너 양하·적하 예정 건수

**그림 2. 시간대별 트럭 진입과 선박 하역 계획.** (a)의 세 선은 하루 트럭 방문이 각각 3,500회, 7,500회, 15,000회인 조건을 나타낸다. 음영은 국내 컨테이너 터미널에서 관측된 게이트 혼잡 시간대다. (b)는 시험 시나리오 A의 4일차 하역 계획을 나타낸다.

원고 반영 시 음영 설명에 기존 관측 문헌 인용을 붙인다. [그림 2 원고와 인용](../../../docs/paper/v7/english/manuscript.tex) · [4일차 하역 계획 대조 기록](../../../docs/paper/v7/quay-workload-day.json)
