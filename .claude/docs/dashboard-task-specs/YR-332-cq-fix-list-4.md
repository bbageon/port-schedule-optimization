# YR-332-cq · 원고 수정 목록 4 — 99~ (2026-12-15, 제안)

- 상위: [[YR-332-cq]] · [수정 목록 1](YR-332-cq-fix-list.md)(1~65) · [수정 목록 2](YR-332-cq-fix-list-2.md)(66~83) · [수정 목록 3](YR-332-cq-fix-list-3.md)(84~98). 상태 표기와 반영 규칙은 목록 1과 같다.
- 사용자 지시(12/15, 국문 표 1 화면 첨부) "표가 혹시 지금 너무 텍스트가 많은데.. 표에는 핵심적이고 일반적인 기술적 용어가 들어가는 게 맞아".
- **대상**: 84~97 반영본(커밋 `aecf44f8`). 원고는 아직 고치지 않았다. 아래는 '제안'이다.

## 99 · 표 1을 '설정 + 짧은 근거'로 줄이고, 타당성 비교 수치는 2.2 본문으로 (국·영)

- **문제**: 표 1의 오른쪽 열이 문장이다(관측치 비교, 환산 계산, 측정 결과). 셀 하나가 4~7줄이라 표가 한 단을 거의 채운다. 하네스 표 가이드는 "셀 하나를 제목·머리글만으로 읽을 수 있게"를 요구한다. 근거를 설명하는 문장은 2.2('합성 작업량과 타당성')가 맡는다.
- **바꿀 표**: 2열(실험 설정 | 선정 근거) → 3열(항목 | 설정 | 근거). 제목은 '실험환경 설정과 근거' / 'Simulation settings and their basis'.

| 항목 | 설정 | 근거 |
|---|---|---|
| 야드 | 수평형 21블록, 블록당 야드크레인 2대 | 공개 설비 규모 [16] |
| 일일 트럭 방문 | 3,500·5,000·7,500·12,500·15,000회(확률 0.30·0.30·0.25·0.10·0.05), 반출 60% | 관측치 [20][21], 5,000회 초과는 혼잡 시험 |
| 트럭 도착률 | 일평균 38%의 바닥, 10·15·21시 봉우리 | 관측 최혼잡 시간대 [21], 바닥·21시는 설계값 |
| 본선 기항 | 매일 소형 2척·중형 1척, 대형 1척(확률 0.30) | 설계값 |
| 척당 안벽크레인·작업량 | 소·중·대형 2·4·6대, 450~900·1,125~2,250·2,100~4,200건 | 설계값 |
| 안벽크레인 생산성 | 시간당 27.5건(131초/건) | 총투입시간당 25~30건 [25]의 중간값 |
| 야드 트랙터 | 블록당 3대, 왕복 470초 | 설계값 |
| 초기 야드 장치율 | 45% | 설계값 |
| 학습·평가 기간 | 3일 학습, 30일 연속 평가 | 설계값 |

- 영문 표(같은 행): Yard / Truck visits per day / Truck arrival rate / Vessel calls / Quay cranes and moves per call / Quay crane rate / Yard tractors / Initial yard occupancy / Training and testing. 근거 열은 'Published facility data\cite{hjncscale}', 'Observed\cite{park2016,kim2022}; above 5,000: stress test', 'Observed busiest periods\cite{park2016}; floor and 21:00 peak: design', 'Design', 'Midpoint of 25--30 gross moves/h\cite{toolkit2007}'.
- **표에서 빠지는 내용과 갈 곳**
  - 이미 본문에 있어 지우기만: 하루 트럭 3,800대·컨테이너 5,400개(2.2 셋째 문단), 10~12시·13~17시 관측 구간·바닥과 21시 설계값·시간대 비중 고정(2.2 둘째·셋째), 균등 배치(2.1), 7일 구간 집계(4.5).
  - 본문으로 옮김: 계획 양적하 3,901건과 처리량 환산 4,200~5,300건 [24], 국제 평균 23.5건 [26](2.2 넷째 문단 끝), 측정 장치율 38.6%와 52.4~73.3% [27], 높은 초기 장치율의 블록 포화, 공급 간격 157초와 크레인 주기 131초, 안벽크레인 중앙값 15.6건, 척당 29.1~31.4시간과 계획 13.6~14.1시간(2.2 끝 문단).
  - 없어지는 것: 관측 연도(2014년·2020년, 참고문헌에 있음), '정책 간 장비 용량 고정', '여러 날에 걸쳐 학습하고 대기열 이월을 평가'(3.4가 3일 일정을 설명).
- **바꿀 본문(국)**
  - 2.2 첫 문단 끝: "표 1은 설계값을 표시하고 관측치와 비교한다." → "표 1은 각 설정과 그 근거를 정리한다."
  - 2.2 넷째 문단 끝: "계획 양적하는 크레인 수를 본뜬 터미널의 최근 처리량보다 적었다(표 1)." → "계획 양적하는 하루 평균 3,901건으로, 크레인 수를 본뜬 터미널의 2023~2025년 처리량 연 280만~310만 TEU [24]를 개당 1.6~1.8 TEU로 나눈 하루 약 4,200~5,300건보다 적었다. 안벽크레인 생산성은 총투입시간당 25~30건 [25]의 중간값인 시간당 27.5건으로 두었으며, 지연을 포함한 2025년 국제 평균은 23.5건이다 [26]."
  - 2.2 끝 문단 앞 두 문장: "야드 장치율은 보고된 수준보다 낮았다. 안벽크레인은 블록당 야드 트랙터 3대를 기다려 본선 작업시간이 계획의 약 2배였다(표 1)." → "측정일의 야드 장치율은 평균 38.6%로, 한 터미널의 2014~2016년 월별 장치율 52.4~73.3% [27]보다 낮았다. 초기 장치율을 더 높이면 양하가 몰린 블록이 가득 찼다. 안벽크레인은 블록당 야드 트랙터 3대를 기다렸는데, 트랙터 공급 간격 157초가 크레인 주기 131초보다 길다. 그래서 시험 시나리오 A~C의 SPT에서 안벽크레인 중앙값은 시간당 15.6건이었고, 척당 작업시간은 29.1~31.4시간으로 계획 13.6~14.1시간의 약 2배였다."
- **바꿀 본문(영)**
  - "Table~\ref{tab:environment} marks design values and compares them with observations." → "Table~\ref{tab:environment} lists each setting and its basis."
  - "Planned moves stayed below the recent throughput of the terminal whose crane count we model (Table~\ref{tab:environment})." → "Planned moves averaged 3,901 per day, below the 4,200--5,300 per day implied by the 2.8--3.1 million TEU per year that the terminal whose crane count we model handled in 2023--2025\cite{bpastats}, at 1.6--1.8 TEU per box. Quay cranes were planned at 27.5 moves/h, the midpoint of 25--30 gross moves/h\cite{toolkit2007}; the 2025 gross mean including delays was 23.5 moves/h\cite{wbguide2026}."
  - "Yard occupancy stayed below reported levels. Quay cranes waited for the three yard tractors per block, so vessel handling took about twice its planned duration (Table~\ref{tab:environment})." → "Yard occupancy averaged 38.6\% on measured days, below the 52.4--73.3\% monthly occupancy reported for a terminal in 2014--2016\cite{park2019}; higher starting occupancy overfilled blocks receiving discharges. Quay cranes waited for the three yard tractors per block, which supply one box per 157 s against a 131 s crane cycle. Under SPT in test scenarios A--C, the median quay crane therefore achieved 15.6 moves/h, and calls took 29.1--31.4 h against 13.6--14.1 h planned, about twice the planned duration."
- **인용 순서**: 본문에 [24]→[25]→[26]→[27] 차례로 처음 나오므로 번호는 그대로다. 표에 남는 [16]·[20]·[21]·[25]는 모두 본문에 먼저 나온다.
- **숫자**: 새 숫자는 없고 자리만 옮긴다. 반영 뒤 전후 숫자 대조로 빠진 숫자가 없는지 본다.
- **분량**: 표는 절반 이하로 줄고 본문은 4~5문장 는다. 쪽수는 같거나 준다(반영 뒤 확인).
- **상태**: 제안. 사용자 승인 뒤 국·영문 함께 반영한다.
