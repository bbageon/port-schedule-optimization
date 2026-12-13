# (계속) 야드크레인 학습·탐색 정책 연구의 성능 비교 관행 — 핵심 질문 종합

연구별 카드·서지·표기 규칙([전문]/[초록]/[검색요약])은 `yard_crane_studies.md` 를 따른다. 아래 연구 번호 [1]~[13]도 그 파일 기준이다.

## Q1. 어떤 기준선을 쓰는가, 정확해·하한 비교를 하는가

### Takeaway
학습 논문의 기준선은 ① 단일 기준 고정 규칙(SPT·LPT·최근접·무작위), ② 다른 DRL(DDQN·A3C·Actor-Critic·주의 모델), ③ 메타휴리스틱(GA·NSGA-II·MOPSO)이다. 정확해(CPLEX/Gurobi)는 최근 3건(Wang 2026, Li 2026, Dong 2026)이 작은 인스턴스에서만 쓰고 큰 규모에서는 시간 초과로 빠진다. 하한(bound)으로 최적성 간격을 보고한 학습 논문은 찾지 못했다.

### Cited Findings
- Jin 2023[2]: Random·SPT·LPT·SST(최근접)·PBC 규칙 + AM 신경망만 — [MDPI](https://www.mdpi.com/2079-9292/12/15/3288)
- Dong 2026[4]: Gurobi MIP(1800초 제한, C20 초과에서 해 못 찾음), SPT·LPT, GA, DDQN, 간섭 규칙 3종 — [Springer](https://link.springer.com/article/10.1007/s40747-025-02174-3)
- Li 2026[5]: CPLEX 20.1(소규모, GAP %로 비교), Actor-Critic, A3C; 규칙·메타휴리스틱 없음 — [Frontiers](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1953124/full)
- Wang 2026[1]: 상용 솔버 MIP + 다른 RL + 휴리스틱 [초록] — [RePEc](https://ideas.repec.org/a/eee/transe/v207y2026ics136655452500657x.html)
- Yang 2025[6]: NSGAII·NSGAII-PPO·MOPSO / Zhang 2025[7]: NSGA-II·GSOA·AGA — 둘 다 규칙·정확해 없음 — [MDPI 2344](https://www.mdpi.com/2077-1312/13/12/2344), [MDPI 197](https://www.mdpi.com/2077-1312/13/2/197/htm)
- Wu 2012[9]: 온라인 반복 재계획(GA) + 단일 기준 7종 / Kim 2021[10]: 온라인 탐색 OnS(롤링 GA) + NTGA 탐색 정책 — 둘 다 정확해 없음 — [KoreaScience](https://koreascience.kr/article/JAKO201220962921405.pdf), [MDPI](https://www.mdpi.com/2076-3417/11/15/6922/htm)
- Fotuhi 2013[8]: Q-learning vs 효용 기반 에이전트 [초록] — [RePEc](https://ideas.repec.org/a/eee/retrec/v42y2013i1p3-12.html)
- 고전 OR: Gharehgozli 2014[12] 정확해법 vs 무작위·최근접(이동시간 30%·14% 이상 절감)[초록]; Galle 2018[11] 시간 제한 IP vs 휴리스틱 vs 기준선 vs 실제 운영, "60초 안에 최적 증명 못 한 문제 비율" 보고 — [EUR](https://repub.eur.nl/pub/76426), [MIT PDF](https://www.mit.edu/~jaillet/general/ejor-5-18.pdf)

### Inferences
- 최근접/SPT 계열 단일 규칙은 동적 배차 논문의 사실상 최소 기준선이다(Jin 2023, Dong 2026, Wu 2012의 ET 단일 기준).
- 정확해는 "작은 정적 문제에서의 품질 기준점"으로만 쓰인다. 트럭 도착이 불확실한 동적 배차에서 사후(완전 정보) 최적해나 하한을 기준으로 쓴 사례는 이번 표본에 없었다.
- 강한 기준선으로 "온라인 재계획 탐색"을 쓰면 규칙·학습 정책이 품질에서 질 수 있고(Wu 2012), 이때 품질-계산시간 교환을 함께 보고하는 것이 이 계열의 관행이다.

### Gaps
- Wang 2026이 비교한 휴리스틱·RL 목록과 MIP 규모(본문 접근 불가). Ng 2005의 하한 기반 비교 미확인.

## Q2. 시험 인스턴스·독립 학습 실행·반복 수, 통계검정/신뢰구간

### Takeaway
시험 규모는 "규모별 100~1,000개 무작위 인스턴스(짧은 문제)"부터 "다일 시뮬레이션 시나리오 10개 안팎"까지 폭이 넓다. 독립 학습(탐색) 실행 수를 밝힌 것은 Kim 2021(10회)과 Li 2026(30회) 정도이고, 통계검정은 Kim 2021(비대응 t-검정)과 Galle 2018(t-통계·95% 신뢰구간)뿐이었다.

### Cited Findings
- Jin 2023[2]: 5 규모 × 시험 1,000 인스턴스, 평균(SD); 시드·검정 없음 — [MDPI](https://www.mdpi.com/2079-9292/12/15/3288)
- Dong 2026[4]: 규모당 100 환경(표5)·10(표7), 분포당 10(표8); 시드·반복·검정 없음 — [Springer](https://link.springer.com/article/10.1007/s40747-025-02174-3)
- Zhang 2025[7]: 12 규모 × 100 인스턴스, 적재 방식 비교는 10회 평균; 시드·검정 없음 — [MDPI 197](https://www.mdpi.com/2077-1312/13/2/197/htm)
- Li 2026[5]: 무작위 10개(표는 I1~I12) + 실제 30일 로그; 사례당 독립 30회, 조정용 10 시드; 검정·신뢰구간 없음(평균±1SD, 상자그림) — [Frontiers](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1953124/full)
- Yang 2025[6]: 4개 사례, HV·IGD ± SD; 실행 수 미기재 — [MDPI 2344](https://www.mdpi.com/2077-1312/13/12/2344)
- Kim 2021[10]: 학습 100 / 시험 10 시나리오(14일 초기화 + 7일 평가), 독립 탐색 10회 × 시험 10 = 표 칸당 100개 평균, 비대응 t-검정 95% — [MDPI](https://www.mdpi.com/2076-3417/11/15/6922/htm)
- Wu 2012[9]: 1일 시나리오 1개, 10회 시뮬레이션 평균, 검정 없음 — [KoreaScience](https://koreascience.kr/article/JAKO201220962921405.pdf)
- Galle 2018[11]: 30 인스턴스에서 최선 대비 % 차이의 평균·SD·t-통계(임계 1.699), "95% 신뢰구간 겹침 → 유의하지 않음"까지 서술; 실데이터 2블록 × 17일 — [MIT PDF](https://www.mit.edu/~jaillet/general/ejor-5-18.pdf)
- 결과 형식: 규모별 평균(SD) + gap % + 실행시간 표(Jin 2023, Dong 2026, Zhang 2025), 학습·보상 곡선(Jin 2023, Dong 2026, Li 2026, Yang 2025), 상자그림(Li 2026), 간트(Dong 2026), 파레토 전선(Yang 2025), 유의성 행렬·승률 막대(Kim 2021), t-통계 표(Galle 2018) — 위 각 출처

### Inferences
- Kim 2021은 모든 정책을 같은 시험 시나리오에 돌렸는데도 비대응 t-검정을 썼다. 같은 입력 쌍에 대한 대응 검정을 명시한 야드크레인 학습 논문은 이번 표본에 없었고, Galle 2018의 "인스턴스별 최선 대비 % 차이의 t-통계"가 대응 분석에 가장 가깝다(추론).
- DRL 논문 다수는 "시험 인스턴스 간 분산"(SD)은 보고하지만 "학습 시드 간 분산"은 보고하지 않는다(추론: 시드 미기재로부터).

### Gaps
- Jin 2023·Dong 2026·Zhang 2025·Yang 2025의 학습 시드 수는 본문에서 찾지 못함(부록·보충자료는 미확인). Wang 2026 시험 설계 전체 미확인.

## Q3. 학습·시뮬레이션 예산 일치, 실행시간·결정당 지연 보고

### Takeaway
예산 일치를 명시한 예는 Kim 2021(탐색 알고리즘 모두 10만 시뮬레이션), Li 2026(모든 DRL 4,500 에피소드 × 500 스텝), Yang 2025(각 알고리즘 최대 24,000 평가) 정도이고, DRL 대 메타휴리스틱·규칙 사이 예산은 맞추지 않는다. 실행시간은 주로 "인스턴스당 해 계산시간"으로, 결정당 지연은 "밀리초·수 초 이내" 같은 정성 표현으로 보고되며, 학습(오프라인 탐색) 시간을 수치로 밝힌 것은 Kim 2021(약 4.5일)뿐이었다.

### Cited Findings
- Kim 2021[10]: 탐색 예산 100,000 시나리오 시뮬레이션(N-RTS·NTGA 동일), 탐색 약 4.5일; OnS는 시험 시나리오당 1.5 CPU일 이상, 학습된 정책은 "수 초 미만" — [MDPI](https://www.mdpi.com/2076-3417/11/15/6922/htm)
- Wu 2012[9]: GA 평가 100,000회; 작업 할당 1회 평균 0.004초 vs 반복 재계획 1회(1~2개 작업 계획) 평균 8.76초 — [KoreaScience](https://koreascience.kr/article/JAKO201220962921405.pdf)
- Li 2026[5]: 모든 DRL 동일 하이퍼파라미터·에피소드 수; CPU 시간 표(NoisyNet-A3C가 AC·A3C 대비 69.7%·61.9% 짧음); 결정 지연·하드웨어 미기재 — [Frontiers](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1953124/full)
- Yang 2025[6]: 200세대·개체 30·최대 24,000 평가를 각 비교 알고리즘에 명시(동일 예산이라는 표현은 없음) — [MDPI 2344](https://www.mdpi.com/2077-1312/13/12/2344)
- Jin 2023[2]: 병렬 10환경 × 2,000 epoch, "밀리초 결정"(표3), 학습시간은 LICA-DMA가 AM보다 길다고만 서술; 예산 일치 미기재 — [MDPI](https://www.mdpi.com/2079-9292/12/15/3288)
- Dong 2026[4]: C100을 1초 미만에 해결, GA는 C60 이상 비실용, Gurobi 1800초 제한; 학습시간·예산 일치 미기재 — [Springer](https://link.springer.com/article/10.1007/s40747-025-02174-3)
- Zhang 2025[7]: 규모별 총 실행시간(예 100-8-15-10에서 20.19초), 일부 행에서 제안법이 메타휴리스틱보다 느림(3-2-2-4: 0.033초 vs 0.013초) — [MDPI 197](https://www.mdpi.com/2077-1312/13/2/197/htm)
- Galle 2018[11]: 최적화 문제당 60초 제한을 모든 방법에 동일 적용, 계산 환경 명시, 코드 공개 — [MIT PDF](https://www.mit.edu/~jaillet/general/ejor-5-18.pdf)
- Wang 2026[1]: "보통 수 초 안에" 해 산출 [초록] — [RePEc](https://ideas.repec.org/a/eee/transe/v207y2026ics136655452500657x.html)

### Inferences
- 학습 방법끼리는 "에피소드·평가 횟수 동일"로 맞추는 것이 드물게 쓰이는 관행이고(Kim 2021, Li 2026), 학습 대 탐색(온라인 GA·Gurobi) 비교는 "오프라인 학습 비용 vs 온라인 결정 시간"의 교환으로 서술된다(Wu 2012, Kim 2021, Dong 2026).
- 결정당 지연을 숫자로 분명히 낸 예는 Wu 2012(0.004초 vs 8.76초)였고, 학습 총비용(시뮬레이션 횟수·벽시계 시간)을 함께 낸 예는 Kim 2021뿐이었다.

### Gaps
- Jin 2023 표3의 실제 결정시간 수치, Wang 2026의 학습 시간·예산 미확인.

## Q4. 일반화 시험 방식 (규모·도착 강도·미지 시나리오)

### Takeaway
가장 흔한 것은 "한 규모에서 학습 → 다른 규모에 적용"(Jin 2023, Dong 2026, Zhang 2025)이고, 도착률·작업 구성 분포 변화(Jin 2023, Dong 2026)가 다음이며, 실제 터미널 기록 검증(Li 2026, Galle 2018, Gharehgozli 2014[초록])도 있다. 가중합 규칙 탐색 연구(Wu 2012, Kim 2021)는 작업량·레이아웃 변화 시험 없이 계획 지평·목적 가중치 민감도만 본다.

### Cited Findings
- Jin 2023[2]: C40 모델을 C20~C60에 적용해 SST 대비 −4.17%·4.04%·11.23%·13.70%·14.67%, 규모 전용 모델과 차이(C40 제외) 6.32%·2.68%·0.05%·2.90%; 수입 비율 40~60%에서 3.49~16.51%; 도착률 λi 1/22~1/30에서 5.19~13.04% 개선 — [MDPI](https://www.mdpi.com/2079-9292/12/15/3288)
- Dong 2026[4]: 한 모델로 C10~C100, 작업 분포(PS 0.2~0.8, PO 0~0.5, H 15~25)·동적 작업 비율(PD) 변화; PO=0.5에서 성능 저하를 저자가 인정 — [Springer](https://link.springer.com/article/10.1007/s40747-025-02174-3)
- Zhang 2025[7]: 20~30 규모 학습 모델을 50~100 규모에 적용 — [MDPI 197](https://www.mdpi.com/2077-1312/13/2/197/htm)
- Li 2026[5]: 10단계 규모 + 실제 30일 로그, 목적 가중치 민감도; 도착률 변화 시험·NoisyNet 단독 제거실험 없음 — [Frontiers](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1953124/full)
- Kim 2021[10]: 같은 생성기에서 별도 생성한 시험 시나리오 10개, 계획 지평 30/60/90분·AGV:트럭 가중비 50:1~500:1 민감도 — [MDPI](https://www.mdpi.com/2076-3417/11/15/6922/htm)
- Galle 2018[11]: 무작위 30 인스턴스 + 실데이터 2블록(블록마다 결론이 달라 "두 사례만으로 일반화 어렵다"고 명시), γ·δ·N 민감도 — [MIT PDF](https://www.mit.edu/~jaillet/general/ejor-5-18.pdf)
- 제거실험: Jin 2023(MLP/AM/DMA/LICA), Wu 2012(단일 기준 7종 vs 다중 기준 = 기준 제거 효과), Kim 2021(N-RTS vs RTS, θ 0.95 vs 0.98), Dong 2026(LSTM-PPO·MHS-DDQN 변형); Zhang 2025·Yang 2025는 명시적 제거실험 없음 — 위 각 출처

### Inferences
- "미지 시나리오" = 같은 생성기에서 새로 뽑은 시험 인스턴스가 표준이며, 블록 수·배치 방향 같은 레이아웃 변경 시험은 이번 표본에 없었다.
- 실데이터 검증은 "실제 운영 일정·현행 관행" 대비여서 방법 간 공정 비교와는 성격이 다르다(Li 2026, Galle 2018).

### Gaps
- Wang 2026의 다중 블록 확장·도착 강도 시험 여부 미확인.

## Q5. 시뮬레이션으로 튜닝한 가중합 배차규칙과의 비교

### Takeaway
가중합 배차규칙을 시뮬레이션 기반 탐색으로 최적화하는 방식은 부산대 Ryu 연구진 계열(Wu 2011 NSGA-II → Wu 2012 사전식 GA → Kim 2021 잡음 대응 진화탐색)의 핵심 방법이며, 이들은 그 규칙을 온라인 재계획·단일 기준 규칙·다른 탐색기와 비교했다. 이번에 본 DRL 논문 5건(Jin 2023, Dong 2026, Li 2026, Yang 2025, Zhang 2025)은 튜닝된 가중합 규칙을 기준선으로 쓰지 않았다(고정 단일 규칙만).

### Cited Findings
- Wu 2012[9]: 이전 연구(Wu 등 2011)가 가중합 배차 전략을 NSGA-II로 탐색했고, 본 논문은 이를 다듬어 사전식 GA(평가 10만 회)로 7개 기준 가중치·정규화 임계값을 최적화; 비교는 온라인 재계획과 단일 기준 7종 — [KoreaScience](https://koreascience.kr/article/JAKO201220962921405.pdf)
- Wu 2012 결과: 튜닝된 규칙이 온라인 재계획보다 AGV 지연(28.6 vs 27.5초)·트럭 대기(647.9 vs 440.5초) 모두 나빴으나 계산은 0.004초 vs 8.76초 — [KoreaScience](https://koreascience.kr/article/JAKO201220962921405.pdf)
- Kim 2021[10]: 9개 기준·17개 가중치를 N-RTS로 10만 시뮬레이션 탐색, 비교는 OnS(롤링 GA)·NTGA 탐색 정책 — [MDPI](https://www.mdpi.com/2076-3417/11/15/6922/htm)
- DRL 쪽 규칙 기준선은 고정 단일 규칙: Jin 2023(Random·SPT·LPT·SST·PBC), Dong 2026(SPT·LPT, 간섭 규칙 LonRem·RemReq·LonTot) — [MDPI](https://www.mdpi.com/2079-9292/12/15/3288), [Springer](https://link.springer.com/article/10.1007/s40747-025-02174-3)
- Galle 2018[11]: 휴리스틱 내부 파라미터 γ(미래 재취급 가중)를 0~1000 격자로 스윕해 최선값(γ=50)을 고름(규칙 가중치 튜닝과 비슷한 파라미터 탐색) — [MIT PDF](https://www.mit.edu/~jaillet/general/ejor-5-18.pdf)
- 컨테이너 터미널 DRL 대 "GA로 최적화한 가중 배차규칙" 비교를 찾는 검색에서는 트럭 배차의 DRL + 유전 프로그래밍 하이퍼휴리스틱(Chen 등, IEEE TEVC) 정도만 나왔고 야드크레인 사례는 없었다 [검색요약] — [Nottingham](https://nottingham-repository.worktribe.com/output/33028244/deep-reinforcement-learning-assisted-genetic-programming-ensemble-hyper-heuristics-for-dynamic-scheduling-of-container-port-trucks)

### Inferences
- 신경망 정책을 "시뮬레이션 최적화된 가중합 규칙"과 직접 비교하는 설계는 야드크레인 DRL 문헌에서 드물다(이번 표본 0건). 동시에 Wu 2012가 보여주듯 튜닝 규칙·온라인 재계획은 강한 기준선이 될 수 있다.
- Kim 2021의 예산(10만 시뮬레이션, 독립 탐색 10회)과 시험 설계(학습 100 / 시험 10 시나리오, 7일 평가)는 "튜닝 규칙 기준선"을 만들 때 쓸 수 있는 구체적 선례다.

### Gaps
- Wang 2026의 "휴리스틱"에 튜닝 규칙이 포함되는지 미확인. 같은 연구진의 AGV 배차 연구(가중치 학습형 규칙)는 이번 범위에서 확인하지 않음.
