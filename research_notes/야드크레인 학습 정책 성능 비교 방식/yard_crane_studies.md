# 야드크레인(및 인접 크레인) 학습·탐색 기반 배차 정책 연구의 성능 비교 설계

표기: **[전문]** 본문에서 직접 확인 / **[초록]** 초록·서지 페이지만 확인 / **[검색요약]** 검색엔진 요약 문구만 확인(본문 미확인). 수치는 원문 값 그대로이며 추정치는 넣지 않았다. 핵심 질문 Q1~Q5 종합은 `yard_crane_studies_2.md` 에 이어진다.
약어: YC=야드크레인, ASC=자동화 적치 크레인(레일식 야드크레인), QC=안벽크레인, AGV=무인 운반차, MIP/IP=(혼합)정수계획, DRL=심층강화학습, SD=표준편차, makespan=모든 작업이 끝나는 시각, gap=기준 해 대비 차이(%).

## Q0. 대표 연구 13건(+보조 1건)의 비교 설계 기록

### Takeaway
최근(2023~2026) DRL 논문의 전형은 "고정 단일 기준 규칙(SPT·LPT·최근접 등) + 다른 DRL + 메타휴리스틱(GA 등) + 작은 문제에서만 CPLEX/Gurobi"를 규모별 무작위 인스턴스(10~1,000개)에서 평균(SD)·gap·실행시간 표로 비교하는 것이며, 독립 학습 시드 수·통계검정·학습 예산 일치는 대부분 밝히지 않는다. 가중합 배차규칙을 시뮬레이션 탐색으로 최적화한 부산대 계열(Wu 2012, Kim 2021)은 온라인 재계획과의 품질-계산시간 교환, 독립 탐색 반복 수, t-검정을 명시한다. 확인 수준: 전문 8건, 초록 4건, 검색요약 1건.

### Cited Findings

#### A. 강화학습(RL/DRL) 기반 연구
- **[1] Wang, W., Liu, H., Peng, Y., Cao, Z., Yu, P., Lu, Z. (2026)** "Yard crane real-time scheduling among multi-block at terminal: A reinforcement learning based proximal policy optimization approach", *Transportation Research Part E* 207:104635, doi:10.1016/j.tre.2025.104635 — **[초록]** (ScienceDirect 403 차단, Semantic Scholar에 초록·공개 PDF 없음)
  - 설계: 다중 블록 실시간 YC 배치를 MDP(마르코프 결정 과정)로 정식화, 크레인의 블록 간 재배치 비용 포함, 공유 정책 다중 에이전트 PPO + 전역·지역 혼합 상태 — [RePEc 초록](https://ideas.repec.org/a/eee/transe/v207y2026ics136655452500657x.html)
  - 비교: 상용 솔버로 푼 MIP 벤치마크, 다른 RL, 휴리스틱; "보통 수 초 안에" 고품질 해, 정적 YC 배치 대비 운영비용 12.29% 절감 — [RePEc 초록](https://ideas.repec.org/a/eee/transe/v207y2026ics136655452500657x.html)
  - [검색요약] 문제명 YCSP-r, 블록당 최대 쌍둥이 YC, "해 품질이 CPLEX에 매우 근접, 다른 RL·휴리스틱보다 우수" — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S136655452500657X)
  - 미확인: 시험 인스턴스 수·크기, 시드, 통계검정, 학습 예산, 비교 RL 종류, 일반화·제거실험, 표 형식
- **[2] Jin, X., Mi, N., Song, W., Li, Q. (2023)** "Deep Reinforcement Learning for Dynamic Twin Automated Stacking Cranes Scheduling Problem", *Electronics* 12(15):3288, doi:10.3390/electronics12153288 — **[전문]**
  - 문제: 한 블록(41 bay) 쌍둥이 ASC 동적 배차, AGV 도착 포아송(학습 λi=1/26, λe=1/30), 목적 = AGV 총대기 + ASC 총주행 — [MDPI](https://www.mdpi.com/2079-9292/12/15/3288)
  - 방법: PPO 액터-크리틱(Stable-Baselines3), LICA-DMA 특징추출기, 병렬 환경 10개 × 2,000 epoch(C50·C60은 C40 모델에서 1,000 epoch 이어 학습) — [MDPI](https://www.mdpi.com/2079-9292/12/15/3288)
  - 기준선: Random, SPT, LPT, SST(최단 준비시간=최근접), PBC(해측 반출입 지점 비우기 우선) + 신경망 대안 AM(주의 모델)·MLP; 메타휴리스틱·정확해·타 DRL 없음 — [MDPI](https://www.mdpi.com/2079-9292/12/15/3288)
  - 시험: 5개 규모(C20~C60), 규모당 학습 30,000 / 시험 1,000 무작위 인스턴스(별도 생성); 예 C40 LICA-DMA 1644.70(SD 326.79) vs SST 1852.80(SD 417.50) — [MDPI](https://www.mdpi.com/2079-9292/12/15/3288)
  - 시드·통계·예산: 독립 학습 시드 수, 반복, 통계검정·신뢰구간, 예산 일치 모두 미기재; 결정시간은 "밀리초"(표3); 하드웨어 i9-10920X + RTX 2080Ti — [MDPI](https://www.mdpi.com/2079-9292/12/15/3288)
  - 일반화·제거: C40 모델을 C20~C60에, 수입 비율·도착률 변화에 적용(수치는 Q4); MLP/AM/DMA/LICA 조합 제거실험 — [MDPI](https://www.mdpi.com/2079-9292/12/15/3288)
  - 형식: 규모별 평균(SD 괄호) 표 6개, 학습곡선, 개선율 곡선 — [MDPI](https://www.mdpi.com/2079-9292/12/15/3288)
- **[3] Jin, X., Mi, N., Song, W., Li, Q. (2024)** "Scheduling of twin automated stacking cranes based on Deep Reinforcement Learning", *Computers & Industrial Engineering*, doi:10.1016/j.cie.2024.110104(목록 기준) — **[검색요약]**
  - 정적 쌍둥이 ASC를 MDP로, makespan·간섭 최소화, self-attention, "분포·규모가 다른 미지 인스턴스로 일반화" 주장; 기준선·인스턴스 수 미확인 — [Bohrium](https://www.bohrium.com/paper-details/scheduling-of-twin-automated-stacking-cranes-based-on-deep-reinforcement-learning/981739608624594948-3899)
- **[4] Dong, L., Fan, Y., Zhu, Z., …, Liu, Y. (2026; 온라인 2025-12-29)** "A self-attention-based reinforcement learning approach for scheduling twin automated stacking cranes in container terminals", *Complex & Intelligent Systems* 12:44, doi:10.1007/s40747-025-02174-3 — **[전문]** (페이지에서 저자 목록 일부 생략)
  - 문제: 쌍둥이 ASC를 작업장 일정(JSP) 변형으로, 40 bay(양끝 I/O), 목적 makespan, 동적 작업 도착; MHS-PPO(다중 헤드 자기주의 PPO) — [Springer](https://link.springer.com/article/10.1007/s40747-025-02174-3)
  - 기준선: Gurobi MIP(1800초 제한, C20 초과에서 합리적 시간 내 해 못 찾음), SPT·LPT, GA(개체 50·100세대), DDQN, LSTM-PPO·MHS-DDQN(학습곡선), Jin 2024의 DRL-G/DRL-S(상대 개선율만), 간섭 우선 규칙 LonRem·RemReq·LonTot — [Springer](https://link.springer.com/article/10.1007/s40747-025-02174-3)
  - 시험: C10~C100(본문은 "5세트"라 하나 이름은 6개), 규모당 100 환경(표5)·10(표7), 분포당 10(표8); Jin 등 생성기 차용, 실데이터 없음 — [Springer](https://link.springer.com/article/10.1007/s40747-025-02174-3)
  - 시드·반복·통계검정·학습시간·예산 일치 미기재; C100을 1초 미만에 해결, GA는 C60 이상 "계산시간 과다로 비실용" — [Springer](https://link.springer.com/article/10.1007/s40747-025-02174-3)
  - 결과: 최선 기준선 대비 약 10~15%, 중규모 GA 대비 10.88%, C100에서 DDQN 대비 13.85% 작은 makespan — [Springer](https://link.springer.com/article/10.1007/s40747-025-02174-3)
  - 형식: 규모별 평균 표, RPD(상대 백분율 편차) 표, 보상·수렴 곡선, 간트 차트, 크레인 가동률 — [Springer](https://link.springer.com/article/10.1007/s40747-025-02174-3)
- **[5] Li, J., Duan, X., Zhang, B., Zhan, S., Chen, Z., He, L. (2026)** "Coordinated scheduling optimization of yard cranes and internal trucks at container terminals based on the NoisyNet-A3C algorithm", *Frontiers in Marine Science* 13, doi:10.3389/fmars.2026.1953124 — **[전문]**
  - 문제: YC + 내부트럭 연계(샤먼항 하이톈 터미널 사례), 목적 = YC 총작업시간(가중 0.6) + 내부트럭 대기(0.4) — [Frontiers](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1953124/full)
  - 기준선: CPLEX 20.1, Actor-Critic, A3C(배차규칙·메타휴리스틱 없음); 실사례는 "실제 운영 일정" 대비 — [Frontiers](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1953124/full)
  - 시험: 무작위 인스턴스 10개(10~40 bay, YC 2~5대, 작업 20~200), Weibull 도착(k=1.6), 초기 점유 50%; 2024년 3분기 30일·12선석 실제 로그; 학습/시험 분리 미기재; 본문 10개 vs 표 I1~I12 불일치 — [Frontiers](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1953124/full)
  - 시드: 하이퍼파라미터 조정 10 시드, 학습곡선·상자그림은 사례당 독립 30회, CPU 시간은 10회 평균; 통계검정·신뢰구간 없음(평균±1SD 음영) — [Frontiers](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1953124/full)
  - 예산: 모든 DRL 동일 설정(4,500 에피소드 × 500 스텝, lr 3×10⁻⁴, γ 0.97); 결정 지연·하드웨어 미기재 — [Frontiers](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1953124/full)
  - 결과: 실사례에서 YC 작업시간 23.9%·트럭 대기 21.7% 개선(실제 일정 대비); 표6 캡션(전부 최적 증명)과 본문(I7~I12 시간 초과) 불일치 — [Frontiers](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1953124/full)
  - 형식: 표(CPU 시간·GAP), 학습곡선, 상자그림, 가중치 민감도 그림, 30일 막대 비교 — [Frontiers](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1953124/full)
- **[6] Yang, Y., Zhao, F., Feng, J., Sun, S., Lu, W., Chen, S. (2025)** "Simulation and Optimization of Collaborative Scheduling of AGV and Yard Crane in U-Shaped Automated Terminal Based on Deep Reinforcement Learning", *J. Mar. Sci. Eng.* 13(12):2344, doi:10.3390/jmse13122344 — **[전문]**
  - 방법: NSGA-II 안에서 PPO가 연산자 조합(6개) 선택(INSGAII-PPO), Plant Simulation 15.0과 소켓 연동; PPO는 일정을 직접 출력하지 않음 — [MDPI](https://www.mdpi.com/2077-1312/13/12/2344)
  - 기준선: NSGAII, NSGAII-PPO, MOPSO(규칙·정확해·타 DRL 없음); 지표 HV(초부피)·IGD(기준 전선과의 거리), 완료시간·에너지·AGV 대기 — [MDPI](https://www.mdpi.com/2077-1312/13/12/2344)
  - 시험: QC 3, 야드 6개×YC 2, 충전소 4; "여러 규모" 실험(그림 9·10은 4사례), 컨테이너 수·독립 실행 수·시드 미기재; HV/IGD ± SD, 검정 없음 — [MDPI](https://www.mdpi.com/2077-1312/13/12/2344)
  - 예산: 각 비교 알고리즘에 200세대·개체 30·최대 24,000 시뮬레이션 평가 명시(동일 예산이라는 표현은 없음); 학습시간·지연 미기재 — [MDPI](https://www.mdpi.com/2077-1312/13/12/2344)
  - 결과: 평균 HV 2.0371 vs 최선 비교 1.4511, IGD 0.022 vs 0.0879 — [MDPI](https://www.mdpi.com/2077-1312/13/12/2344)
- **[7] Zhang, Q., Zhu, Y., Qin, J., Duan, J., Zhou, Y., Shi, H., Nie, L. (2025)** "Study on the Multi-Equipment Integrated Scheduling Problem of a U-Shaped Automated Container Terminal Based on Graph Neural Network and Deep Reinforcement Learning", *J. Mar. Sci. Eng.* 13(2):197, doi:10.3390/jmse13020197 — **[전문]**
  - 문제: 이중 트롤리 QC + IGV + 이중 캔틸레버 레일 야드크레인 통합, makespan; GIN(그래프 신경망) + PPO, 분리 그래프 MDP — [MDPI](https://www.mdpi.com/2077-1312/13/2/197/htm)
  - 기준선: NSGA-II, GSOA, AGA(메타휴리스틱만; 규칙·정확해·타 DRL 없음) — [MDPI](https://www.mdpi.com/2077-1312/13/2/197/htm)
  - 시험: 소·중 8개 + 대 4개 규모, 규모당 100 인스턴스(무작위 생성); 학습/시험 분리 서술 모호; 20~30 규모 학습 → 50~100 적용 — [MDPI](https://www.mdpi.com/2077-1312/13/2/197/htm)
  - 지표: Cmax, 제안법 대비 gap(최적해 대비 아님), 실행시간(초); 시드·통계·학습시간·예산 미기재; 대규모 평균 gap 18.1%(NSGA-II)·19.7%(GSOA)·22.8%(AGA) — [MDPI](https://www.mdpi.com/2077-1312/13/2/197/htm)
  - 형식: 규모별 Cmax/Gap/Time 표, 수렴곡선, gap 그림 — [MDPI](https://www.mdpi.com/2077-1312/13/2/197/htm)
- **[8] Fotuhi, F., Huynh, N., Vidal, J.M., Xie, Y. (2013)** "Modeling yard crane operators as reinforcement learning agents", *Research in Transportation Economics* 42(1):3–12, doi:10.1016/j.retrec.2012.11.001 — **[초록]**
  - Q-learning 에이전트가 다음에 서비스할 트럭을 고름(수입 반출), NetLogo 시뮬레이션, 트럭 평균 대기 최소화; 효용 기반 모델보다 우수 — [RePEc](https://ideas.repec.org/a/eee/retrec/v42y2013i1p3-12.html), [EconBiz](https://www.econbiz.de/Record/modeling-yard-crane-operators-as-reinforcement-learning-agents/10010868657)
  - 보조: 비교 대상인 효용 에이전트 모델은 Huynh & Vidal (2012), *Int. J. Six Sigma and Competitive Advantage* 7(1)(첫 쪽만 확인) — [PDF](https://jmvidal.cse.sc.edu/papers/huynh12b.pdf)

#### B. 시뮬레이션 탐색으로 가중합 배차규칙을 최적화한 연구
- **[9] Wu, J.(우졔민), Yang, Y.(양영지), Choe, R.(최이), Ryu, K.R.(류광렬) (2012)** "유전 알고리즘을 이용한 자동화 컨테이너 터미널에서의 장치장 크레인의 작업 할당 전략(Automated Stacking Crane Dispatching Strategy in a Container Terminal using Genetic Algorithm)", *한국항해항만학회지* 36(5):387–394, doi:10.5394/KINPR.2012.36.5.387 — **[전문]**
  - 문제: 수직형 자동화 터미널, 블록 40 bay×10열×5단, 교차 불가 쌍둥이 ASC, AGV(해측)·외부트럭(육측); 재취급·리포지션 보조작업도 후보 — [KoreaScience PDF](https://koreascience.kr/article/JAKO201220962921405.pdf)
  - 정책: 7개 기준(무부하 이동 ET, 예상 처리 PT, 예상 마감 DL, 작업부하 WL, 절약시간 SV, 간섭확률 IM, 간섭시간 IC)을 퍼지(구간 선형) 정규화 후 가중합, 정규화 임계값도 함께 탐색 — [KoreaScience PDF](https://koreascience.kr/article/JAKO201220962921405.pdf)
  - 탐색: 사전식(우선순위) GA — AGV 지연 우선, 허용치 t_AGV=1·t_ET=20; 이진 토너먼트·엘리트 보존·SBX 교차·비균등 돌연변이; 평가 100,000회 — [KoreaScience PDF](https://koreascience.kr/article/JAKO201220962921405.pdf)
  - 시험: 1일 시뮬레이션 1개 시나리오(해측 395·육측 216 작업), "모든 수치는 10회 시뮬레이션 평균"(시드인지 GA 반복인지 미구분); 학습/시험 분리·통계검정 없음 — [KoreaScience PDF](https://koreascience.kr/article/JAKO201220962921405.pdf)
  - 기준선1 온라인 반복 재계획(룩어헤드 GA): AGV 지연 27.5초·트럭 대기 440.5초 vs 제안 28.6·647.9초 → 품질은 제안이 열세, 계산은 작업 할당 1회 0.004초 vs 재계획 1회 8.76초 — [KoreaScience PDF](https://koreascience.kr/article/JAKO201220962921405.pdf)
  - 기준선2 단일 기준 전략 7종: 다중 기준이 대부분 압도; ET 단일(최근접)·IC 단일은 트럭 대기 617.2·584.6초로 더 낮지만 AGV 지연이 164.4·129.4초로 훨씬 큼(표3 행 배열은 PDF 텍스트에서 재구성, 본문 서술과 일치) — [KoreaScience PDF](https://koreascience.kr/article/JAKO201220962921405.pdf)
  - 형식: 초 단위 작은 표 2개(표2·표3), 그림·통계 없음; 선행 연구(Wu 등 2011)는 같은 형태 전략을 NSGA-II로 탐색 — [KoreaScience PDF](https://koreascience.kr/article/JAKO201220962921405.pdf), [2011 학술대회](https://koreascience.kr/article/CFKO201132642749878.pdf)
- **[10] Kim, J., Hong, E.J., Yang, Y., Ryu, K.R. (2021)** "Noisy Optimization of Dispatching Policy for the Cranes at the Storage Yard in an Automated Container Terminal", *Applied Sciences* 11(15):6922, doi:10.3390/app11156922 — **[전문]**
  - 문제: 블록 41 bay×10열×5단, 교차 불가 쌍둥이 ASC, AGV·외부트럭; 하루 양하 120·적하 120개, 환적 45% — [MDPI](https://www.mdpi.com/2076-3417/11/15/6922/htm)
  - 정책: 9개 기준 가중합(가중치 17개, 범위 [−1,1]), 점수 최소 작업 선택 — [MDPI](https://www.mdpi.com/2076-3417/11/15/6922/htm)
  - 탐색: N-RTS(제한 토너먼트 선택 + 표본 누적형 확률적 생존 선택, 기존 NTGA 개선), 개체 100, 초기 표본 2·추가 1, t 분포 기반 비교 신뢰 임계 θ=0.98, 예산 100,000 시나리오 시뮬레이션; 평가 1회 = 학습 시나리오 1개 무작위(14일 초기화 + 7일 평가) — [MDPI](https://www.mdpi.com/2076-3417/11/15/6922/htm)
  - 시험: 학습 100 / 별도 생성 시험 10 시나리오; 독립 탐색 10회 → 정책 10개 × 시험 10개 = 표 칸당 100개 결과 평균 — [MDPI](https://www.mdpi.com/2076-3417/11/15/6922/htm)
  - 기준선: 온라인 탐색 OnS(재계획당 800 평가 롤링 GA, Choe 등), NTGA로 찾은 정책; 벤치마크 함수에서 RTS·NTGA·DS·MDE(각 50회); FCFS·EDD·최근접은 기준선으로 쓰지 않음 — [MDPI](https://www.mdpi.com/2076-3417/11/15/6922/htm)
  - 통계·계산: 비대응 t-검정 95%(표4·표7), ± 값 정의 없음; 정책 탐색 약 4.5일(10만 시뮬레이션, 2GHz PC·128GB), OnS는 시험 시나리오당 1.5 CPU일 이상, 학습된 정책 결정은 "수 초 미만" — [MDPI](https://www.mdpi.com/2076-3417/11/15/6922/htm)
  - 민감도·형식: 계획 지평 30/60/90분, AGV:트럭 가중비 50:1~500:1; 작업량·레이아웃 일반화 없음; 평균± 표, 유의성 행렬(+/=), 승률 막대 — [MDPI](https://www.mdpi.com/2076-3417/11/15/6922/htm)

#### C. 정확해·휴리스틱 비교의 고전 OR 연구
- **[11] Galle, V., Barnhart, C., Jaillet, P. (2018)** "Yard crane scheduling for container storage, retrieval, and relocation", *European Journal of Operational Research* 271(1):288–316, doi:10.1016/j.ejor.2018.05.007 — **[전문, 수락 원고]**
  - 비교: 정수계획(IP, Gurobi 7.0.1) vs 국소탐색 휴리스틱 vs 인위적 기준선 vs 실제 운영; 최적화 문제당 60초 제한(요청 5개 선행 인지 롤링) — [MIT PDF](https://www.mit.edu/~jaillet/general/ejor-5-18.pdf)
  - 시험: 무작위 30 인스턴스(각 생산 요청 1,500개); 실데이터 수입 블록 2개 × 17일(2017년 9월) — [MIT PDF](https://www.mit.edu/~jaillet/general/ejor-5-18.pdf)
  - 통계: 인스턴스별 "최선 알고리즘 대비 % 차이"의 평균·SD·t-통계 표(95% 임계 1.699), IP와 휴리스틱 차이는 "95% 신뢰구간이 겹쳐 유의하지 않음"; 60초 안에 최적 증명 못 한 문제 비율(표3) — [MIT PDF](https://www.mit.edu/~jaillet/general/ejor-5-18.pdf)
  - 결과·재현성: 최선 휴리스틱이 기준선 대비 15% 이상 개선; 파라미터 γ 격자 스윕; 계산 환경(2.6GHz 1코어, 4GB, Julia 0.5.0) 명시, 코드 공개(GitHub) — [MIT PDF](https://www.mit.edu/~jaillet/general/ejor-5-18.pdf)
- **[12] Gharehgozli, A.H., Yu, Y., de Koster, R., Udding, J.T. (2014)** "An exact method for scheduling a yard crane", *EJOR* 235(2):431–447, doi:10.1016/j.ejor.2013.09.038 — **[초록]**: 단일 YC·양측 I/O 블록, 연속시간 IP, 2단계 정확해법(할당 완화 부분순회 병합 → 분지한정), 무작위·최근접 휴리스틱 대비 총 이동시간 평균 30%·14% 이상 절감, 터미널에서 검증 — [EUR](https://repub.eur.nl/pub/76426)
- **[13] Li, W., Wu, Y., Petering, M.E.H., Goh, M., de Souza, R. (2009)** "Discrete time model and algorithms for container yard crane scheduling", *EJOR* 198(1):165–172 (PII S0377-2217(08)00736-4) — **[초록]**: 크레인 간 간섭·안전거리·동시 저장/반출을 넣은 이산시간 모델, 휴리스틱·롤링 호라이즌이 "수 초 안에 최적 근접", 문헌 대비 품질·시간 우위 주장(CPLEX 비교 세부는 초록에 없음) — [RePEc](https://ideas.repec.org/a/eee/ejores/v198y2009i1p165-172.html)

### Inferences
- DRL 논문은 거의 모두 합성 생성기 + 규모별 다수 인스턴스 + (시드 미기재) 단일 학습 모델 구조이고, 다일(7일·30일) 시뮬레이션으로 평가한 경우는 Kim 2021(14일 초기화 + 7일 평가)·Li 2026(실제 30일)·Galle 2018(실제 17일) 정도다.
- 탐색 기반 규칙 연구는 "오프라인 탐색 + 실시간 규칙 적용"의 결정시간 이점을 핵심 근거로 쓰고, 품질이 온라인 재계획보다 낮아도 그대로 보고했다(Wu 2012).
- 결과 형식의 공통분모는 "규모/시나리오별 평균(SD) 표 + 기준 대비 % + 실행시간 열"이며, 그림은 학습(보상) 곡선이 가장 흔하다.

### Gaps
- [검색요약] *기계공학학보(Journal of Mechanical Engineering)* 2024, doi:10.3901/JME.2024.06.044: 양산 4기 데이터, 포인터 네트워크·주의·액터-크리틱, AGV·외부트럭 대기 최소화, 휴리스틱 규칙 대비 약 17% — 사이트 502·접속 거부로 본문·초록 모두 미확인 — [CMES](https://qikan.cmes.org/jxgcxb/EN/10.3901/JME.2024.06.044)
- [검색요약] 하해 복합 터미널의 블록 배정 + YC 재배치 다중 에이전트 PPO(*Advanced Engineering Informatics* 2025)와 AGV·QC·YC 다중 에이전트 PPO(*Maritime Economics & Logistics* 2026) — 본문 미확인 — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1474034625011644), [TRID](https://trid.trb.org/View/2713559)
- Ng (2005) "Crane scheduling in container yards with inter-crane interference", *EJOR* 164(1):64–78: 초록조차 확보 못 함 — [RePEc](https://ideas.repec.org/a/eee/ejores/v164y2005i1p64-78.html)
- Wang 2026(TR-E)·Jin 2024(C&IE)·Fotuhi 2013 본문 접근 불가(유료) — 시험 규모·시드·통계 항목은 비어 있음.
