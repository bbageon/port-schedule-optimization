# 확률적 이산사건 시뮬레이션에서 정책 비교의 통계 표준과 컨테이너 터미널 연구의 보고 관행

표기: **[원문]** = 이번 조사에서 전문을 직접 읽고 확인 · **[2차]** = 초록·검색 요약·강의노트 등으로만 확인 · **[계산]** = 이 노트 작성 중 정확 계산(경우의 수 열거·t분포)으로 직접 산출 · **[표준 t표]** = 교과서 t분포표 값.
용어: 신뢰구간(CI) · 공통 난수(CRN: 비교하는 정책들에 똑같은 무작위 입력을 주는 기법) · 독립 반복(replication: 서로 다른 난수로 돌린 독립 실행 1회) · 순위·선택(R&S: 여러 대안 중 최선을 확률 보장과 함께 고르는 절차).

## 0. 표준 비교 방법과 교과서 규칙 (쌍체 t·CRN·반복 수·종료형/정상상태·워밍업·다중비교·순위선택)

### Takeaway
표준은 "독립 반복마다 성과값을 하나씩 뽑고, 정책 간 쌍(pair) 차이에 t-신뢰구간"이다. 한 번의 실행 안 관측값(일별 값 등)에 독립 가정 공식을 쓰면 신뢰구간이 크게 과신된다(Law 예: 명목 95% → 실제 포함률 7.2%).

### Cited Findings
- [원문] 고전 CI: X̄(n) ± t_{n−1,1−α/2}·√(S²(n)/n). Xi가 정규이면 포함확률이 정확히 1−α, 분포가 "합리적으로 대칭"이면 1−α에 가깝고, n이 충분히 크면 근사적으로 성립. n을 4n으로 늘리면 반폭이 약 절반. — [Law, A.M. (2023). Design and Analysis of Simulation Experiments Using Three Simple Statistical Formulas. Proc. 2023 Winter Simulation Conference (WSC), pp. 1487–1500](https://informs-sim.org/wsc23papers/124.pdf)
- [원문] 한 실행 안의 출력 Y1, Y2, …는 일반적으로 독립·동일분포(IID)가 아니다. 서로 다른 난수·같은 초기화 규칙·통계 카운터 리셋으로 돌린 독립 반복들의 "비교 가능한" 통계량만 IID → 위 공식은 반복 단위 값에 적용. — [Law 2023](https://informs-sim.org/wsc23papers/124.pdf)
- [원문] 두 구성 비교(쌍체 t): j번째 반복의 출력 X1j, X2j로 Zj = X1j − X2j를 만들면 Zj는 IID이고 E(Zj) = μ1 − μ2. CI: Z̄(n) ± t_{n−1,1−α/2}·√(S²_Z(n)/n). 예: n = 25, Z̄ = 4.39, S²_Z = 5.783 → 95% CI [3.39, 5.38] → "유의하게 감소". — [Law 2023](https://informs-sim.org/wsc23papers/124.pdf)
- [원문] 단일 실행에 독립 공식을 쓴 피해: M/M/1(이용률 0.9)에서 15,000분 실행·5,000분 워밍업으로 95% CI를 500번 만들었더니 참값(9분)을 포함한 것은 36개(7.2%). 이런 CI 방식이 일부 상용 제품의 선택지로 들어 있다고 경고. — [Law 2023](https://informs-sim.org/wsc23papers/124.pdf)
- [원문] Law의 7대 함정: ① 한 번 실행이 "답"이라는 믿음 ② 한 실행의 출력을 독립 가정 공식으로 분석(분산 과소추정·과신 CI) ③ 정상상태 분석에서 워밍업 생략 ④ CI로 정밀도를 밝히지 않음 ⑤ CI 의미 오해 ⑥ 비교하는 두 구성을 각각 1회만 반복 ⑦ 평균만으로 평가(확률·분위수도 중요할 수 있음). — [Law 2023](https://informs-sim.org/wsc23papers/124.pdf)
- [원문] 반복 수 산정 규칙: 반폭 ∝ 1/√n이므로 목표 반폭 h*에 필요한 n ≈ n0·(h/h*)². 예: 반폭 1.10 → 0.37에 약 225회(= 9 × 25); 확률 추정 반폭 0.09 → 0.05에 약 324회(= (0.09/0.05)² × 100). — [Law 2023](https://informs-sim.org/wsc23papers/124.pdf)
- [원문] 종료형(terminating) 시뮬레이션: 실행 길이를 정하는 "자연스러운" 사건 E가 실행 전에 지정되며(발생 시각은 확률변수일 수 있음), E는 ⓐ 시스템이 비워지는 시점 ⓑ 그 이후 쓸모 있는 정보가 없는 시점 ⓒ 경영진이 지정한 시점(예: E = {12개월 모의 완료}). 초기조건은 실제 시스템을 대표해야 함. 비종료형: 자연 종료 사건이 없고 장기(정상상태) 거동에 관심. — [Law 2023](https://informs-sim.org/wsc23papers/124.pdf)
- [원문] 정상상태 평균: 초기 l개 관측을 지우는 워밍업; l은 Welch(1983) 그래프 절차(여러 예비 반복의 반복 간 평균을 이동평균해 곡선이 평탄해지는 지점)로 정함. 반복/삭제법: n개 반복, 각 길이 m은 l보다 "훨씬 커야" 하나 m을 정하는 결정적 규칙은 없음. 예: 일별 산출량, l = 15일, n = 10반복, m = 115일(반복당 100일 사용) → 반폭 < 1%. — [Law 2023](https://informs-sim.org/wsc23papers/124.pdf)
- [원문] 양(+)의 자기상관이면 E[S²/n] < Var(X̄) → IID용 고전 CI 포함확률이 명목보다 "상당히" 낮을 수 있음. 반복/삭제법의 초기 편향(체계오차)은 반복 수를 늘려도 줄지 않으며, 반복 수 k를 늘릴수록 l/ln k → ∞ 이어야 점근적으로 타당. Welch 창 폭 선택은 자기상관 꼬리가 긴 혼잡 시스템에서 어렵다. — [Alexopoulos, C. (2007). Statistical Analysis of Simulation Output: State of the Art. Proc. 2007 WSC](https://www.informs-sim.org/wsc07papers/016.pdf)
- [원문] CRN은 "상당히 일반적인 조건에서" 쌍별 차이 추정량의 분산을 줄이지만, 대안이 3개 이상(k > 2)이면 통계 분석을 복잡하게 만든다. 모든 쌍의 동시 구간에는 Tukey 절차가 Bonferroni 부등식 기반 방법보다 효율적. — [Goldsman, D. & Nelson, B.L. (1998). Statistical Screening, Selection, and Multiple Comparison Procedures in Computer Simulation. Proc. 1998 WSC](https://www.informs-sim.org/wsc98papers/020.PDF)
- [원문] 순위·선택: 무차별 구간 δ = "실무적으로 의미 있는 차이"; 최선이 나머지보다 δ 이상 좋으면 확률 1−α 이상으로 최선을 고르도록 보장. 최선과의 다중비교(MCB) 구간을 함께 제공하는 결합 절차가 표준. Rinott+MCB는 1단계 표본 n0 ≥ 2·시스템 간 독립 샘플링(다른 난수열) 가정; Nelson–Matejcik(1995) 절차는 CRN을 활용해 필요한 관측 수를 줄이도록 설계되었고 가정 위반에 "상당히 강건". — [Goldsman & Nelson 1998](https://www.informs-sim.org/wsc98papers/020.PDF)
- [2차] 많은 시뮬레이션 패키지가 CRN을 자동 적용; 다중비교는 Banks et al. 12.2절 참조를 안내. — [WSC 2016 tutorial (wsc16papers/013)](https://www.informs-sim.org/wsc16papers/013.pdf)
- [2차] 반복 수 자동 선택: CI 기반 방법에 순차 "look-ahead"를 결합한 알고리즘(제3자 문서에 따르면 look-ahead 값 5를 권장). — [Hoad, K., Robinson, S. & Davies, R. (2010). Automated selection of the number of replications for a discrete-event simulation. Journal of the Operational Research Society 61(11), doi:10.1057/jors.2009.121](https://ideas.repec.org/a/pal/jorsoc/v61y2010i11d10.1057_jors.2009.121.html); [sim-tools 문서](https://sim-tools.github.io/sim-tools/user-guide/output_analysis/automated_reps.html)

### Inferences
- Bonferroni 규칙(표준 확률 부등식): c개의 비교(지표 여러 개 또는 기준 정책 여러 개)를 동시에 주장하려면 각 구간을 1−α/c 수준으로 만들면 전체 동시 신뢰수준 ≥ 1−α. 자유도 6(시나리오 7개)에서 전체 95% 양측 t 임계값: c = 1 → 2.447, c = 2 → 2.969, c = 3 → 3.287 [계산].
- 두 정책(학습 vs SPT)만 비교하면 순위·선택 절차는 불필요하다. 여러 학습 변형 중 하나를 고르는 단계라면 CRN을 활용하는 Nelson–Matejcik 계열이 해당한다.
- 입력을 미리 만들어 모든 정책이 똑같이 재생하는 구조는 외생 입력(도착·작업량)에 대해 CRN 동기화가 완전하다는 뜻이다. 정책 결정에 따라 달라지는 내부 난수가 있으면 그 부분은 동기화가 깨질 수 있다.

### Gaps
- Banks, Carson, Nelson & Nicol(5판, 2010)·Law(5판 2015/6판 2024)·Nelson(Foundations and Methods of Stochastic Simulation)·Kleijnen 교재 본문은 이번에 열람하지 못했다. 그래서 Banks의 R ≥ (z·S0/ε)² 반복 수 공식, "실행 길이 ≥ 삭제 구간의 10배", Law & McComas의 "최소 3–5회 반복" 경험칙, Law의 순차 상대정밀도 절차(n0·γ 상한), CRN 동기화 지침(Law 11장)은 원문으로 확인하지 못했다.

## Q1. 독립 쌍체 시나리오 7개에 맞는 CI·검정은 무엇이고, 어떤 가정이 필요한가

### Takeaway
시나리오 1개를 독립 반복 1개, 정책 간 비교를 CRN 쌍으로 보면, 시나리오별 차이 7개에 쌍체 t-CI(자유도 6), 부호검정, Wilcoxon 부호순위 검정을 모두 표준대로 쓸 수 있다. 다만 n = 7이면 t는 차이 분포의 대칭·정규성에 기대고, 부호검정은 7개 모두 같은 방향일 때만 유의하다(단측 p = 0.0078; 6/7이면 0.0625로 5% 미달).

### Cited Findings
- [원문] 쌍 차이 Zj가 IID가 되려면 반복마다 독립 난수, 같은 초기화 규칙, 반복 간 "비교 가능한" 출력이 필요하다. t-구간은 정규이면 정확, 대칭이면 근사적으로 맞다. — [Law 2023](https://informs-sim.org/wsc23papers/124.pdf)
- [계산] 자유도 6: t_{0.975} = 2.447, t_{0.95} = 1.943. 사전등록 3개만 쓰면 자유도 2: t_{0.975} = 4.303 [표준 t표].
- [계산] 부호검정(n = 7): 7/7 같은 방향 → 단측 p = 1/128 = 0.0078, 양측 0.0156. 6/7 → 단측 0.0625, 양측 0.125. 3개만(3/3) → 단측 최소 p = 0.125이므로 3개로는 5% 유의에 도달할 수 없다.
- [계산] Wilcoxon 부호순위(n = 7, 정확 귀무분포): 반대 방향 순위합 W = 0 → 단측 0.0078 / 양측 0.0156; W ≤ 1 → 0.0156 / 0.031; W ≤ 2 → 0.023 / 0.047; W ≤ 3 → 0.039 / 0.078; W ≤ 4 → 단측 0.055. 즉 7개 중 1개가 반대여도 그 차이의 크기가 가장 작거나 두 번째로 작으면(순위 1–2) 양측 5%에서 유의하다. 부호검정은 이 경우 유의하지 않다.
- [2차] Wilcoxon 부호순위는 쌍 차이가 IID이고 대칭 분포에서 나왔다고 가정한다. 대칭이 깨지면 유의수준이 맞지 않는다. 대칭이 의심되면 부호검정(p = 0.5 정확 이항검정)이 안전하지만, 크기 정보를 버려 검정력이 낮다. — [PSU STAT 415, Lesson 20 Wilcoxon Tests](https://online.stat.psu.edu/stat415/book/export/html/836); [Wikipedia: Wilcoxon signed-rank test](https://en.wikipedia.org/wiki/Wilcoxon_signed-rank_test)
- [2차] 대칭 가정이 얼마나 엄격한지에는 이견이 있다. 대칭 없이도 쌍별 차이의 중앙값에 관한 귀무가설은 검정한다는 견해와, 대칭이 없으면 중앙값 0 귀무에 대해 교정이 맞지 않는다는 견해가 있다. — [R-help 2010 thread](https://stat.ethz.ch/pipermail/r-help/2010-June/243737.html); [robusTest, arXiv:2211.08784](https://arxiv.org/pdf/2211.08784)
- [2차] 딥 강화학습에서는 계산비용 때문에 3–10회 실행이 흔하며, 점추정 집계는 오도할 수 있다. 그래서 구간추정(과제별 층화 부트스트랩 CI), 성능 프로파일, 더 강건한 집계지표를 권고한다. — [Agarwal, R., Schwarzer, M., Castro, P.S., Courville, A., Bellemare, M.G. (2021). Deep Reinforcement Learning at the Edge of the Statistical Precipice. NeurIPS 2021, arXiv:2108.13264](https://arxiv.org/abs/2108.13264)

### Inferences
- 7개 시나리오는 같은 생성기에 서로 다른 시드를 쓰므로 Law의 독립 반복 정의(다른 난수·같은 초기화 규칙)에 맞는다. 따라서 시나리오별 차이 7개에 쌍체 t-CI를 쓰는 것이 표준 절차다. CRN은 이 차이의 분산을 줄여, 7개만으로도 구간을 좁히는 장치다.
- % 변화(비율)는 분포가 비대칭이 되기 쉽다. 로그비 ln(C학습/C_SPT)로 t-구간을 구한 뒤 역변환(기하평균 비율)하면 대칭 가정에 더 잘 맞는다. 이 권고는 교재 근거를 확인하지 못한 추론이다.
- 권장 보고 조합: (a) 7개 차이의 평균과 95% t-CI(자유도 6), (b) 부호검정 정확 p, (c) Wilcoxon 정확 p, (d) 사전등록 3개를 따로 표기하고, 사후에 추가한 4개는 탐색적 확인임을 명시. 세 방법의 결론이 같으면 강건성의 근거가 된다.
- "28일 중 트럭이 더 빠른 날 수"를 독립 이항검정으로 읽으면 안 된다. 독립이라고 잘못 가정하면 28일 중 19일 이상이 단측 p = 0.044, 20일 이상이 0.018[계산]이지만, 대기열이 이월되어 날들이 자기상관이므로 독립 가정이 깨지고 Law의 7.2% 사례와 같은 유형으로 과신하게 된다. 이 값은 기술 통계로만 써야 한다.
- 학습 정책 자체도 무작위다(학습 시드). 학습 모델이 1개뿐이면 CI는 시나리오 변동만 담고 "다시 학습했을 때의 변동"은 담지 못한다. 이를 한계로 명시하거나 학습 시드를 여러 개로 늘려야 한다(딥 강화학습 관행 3–10회).

### Gaps
- n = 7에서 쌍체 t의 실제 포함확률이 비대칭 분포에서 얼마나 떨어지는지에 대한 시뮬레이션 교재의 정량 근거는 찾지 못했다.
- % 변화와 로그비 중 무엇을 분석할지에 대한 시뮬레이션 교재의 명시적 권고는 확인하지 못했다.

## Q2. 30일 실행 하나 안의 7일 배치평균으로 시나리오 내부 CI를 만들어도 되는가 (배치 수·크기, 자기상관 점검)

### Takeaway
한 시나리오 안의 7일 블록 4개(판정일 28일 ÷ 7)는 교과서 권장(배치 10–30개)에 크게 못 미친다. 배치평균 4개로는 자기상관을 점검할 수도 없다. 그러므로 시나리오 내부 CI의 근거로는 약하고, 일관성을 보여 주는 기술 통계로 쓰는 것이 맞다. 통계 추론의 단위는 독립 시나리오로 두는 것이 표준에 맞다.

### Cited Findings
- [원문] 비중첩 배치평균(NBM): 관측 n = k·m개를 크기 m인 배치 k개로 나눈다. 분산 추정은 N(k,m) = m/(k−1)·Σ(Y_i,m − X̄n)²이고, CI는 X̄n ± t_{k−1,1−α/2}·√(N(k,m)/n)(= 배치평균들의 표준오차 × t_{k−1})이다. "근본 문제는 배치 크기와 배치 수의 선택"이다. 양의 자기상관이면 분산 추정에 음의 편향이 생기고 배치를 키우면 사라지지만, 표본오차는 O(1/√k)로만 줄어 m과 k 사이에 상충이 있다. — [Alexopoulos 2007](https://www.informs-sim.org/wsc07papers/016.pdf)
- [원문] 배치평균 독립성 점검: von Neumann 검정(인접 배치평균 차이의 제곱합 기반, 양의 상관에 대한 단측 검정). ABATCH(Fishman & Yarberry 1997)는 검정에서 기각되면 배치 수를 고정하고 크기를 2배로, 아니면 둘 다 약 √2배로 늘린다. ASAP3(Steiger et al. 2005)는 배치평균이 Shapiro–Wilk 정규성을 통과할 때까지 배치를 키운 뒤 AR(1)을 적합하고, AR 계수가 0.8을 유의하게 넘지 않을 때까지 더 키워 상관 보정 CI를 낸다. — [Alexopoulos 2007](https://www.informs-sim.org/wsc07papers/016.pdf)
- [원문] 중첩 배치평균(OBM)은 분산 추정량의 분산이 NBM의 약 2/3이고 자유도는 1.5(k−1)이다. 반복 배치평균(RBM, Argon & Andradóttir 2006)은 같은 길이의 소수 독립 반복마다 같은 수의 배치를 만들어 모든 배치평균의 표본분산을 쓰며, 성능이 독립 반복과 NBM의 중간이다(정상 과정일 때). 배치평균류는 정상상태 평균 추정용 방법이다. — [Alexopoulos 2007](https://www.informs-sim.org/wsc07papers/016.pdf)
- [2차·초록] 배치평균이 독립·정규라 해도 배치 10개 미만의 영향은 크고 30개 초과의 영향은 작다. — [Schmeiser, B.W. (1982). Batch Size Effects in the Analysis of Simulation Output. Operations Research 30(3):556–568, doi:10.1287/opre.30.3.556](https://ideas.repec.org/a/inm/oropre/v30y1982i3p556-568.html)
- [2차] Banks 계열 교재 기반 강의노트(교재명 미기재, 463–465쪽 인용): 총표본이 고정이면 30개보다 많이 나누는 이득은 작다. 배치 크기 선택에 일반적으로 합의된 방법은 없다. 배치평균의 lag-1 자기상관은 "적은 수의 배치평균으로 추정하면 안 된다"(배치가 작더라도 수가 많아야 함). 표본 크기를 순차로 정하면 배치 크기와 수를 함께 늘린다. — [Bucknell CS6337 notes](https://www.eg.bucknell.edu/~xmeng/Course/CS6337/Note/master/node88.html)
- [2차] Rossetti 교재(Simulation Modeling and Arena)는 Schmeiser를 근거로 배치 10–30개를 권고한다(검색 요약으로만 확인, 페이지 404). — [Rossetti, ch.5 Batch Means](https://rossetti.github.io/RossettiArenaBook/ch5-BatchMeansMethod.html)

### Inferences
- 배치 4개면 t_{3,0.975} = 3.182 [표준 t표]여서 구간이 넓다. 배치평균 사이에 상관이 남아 있어도 4개 값으로는 검출할 수 없고(von Neumann·lag-1 모두 많은 배치가 필요), Schmeiser 기준으로 "10개 미만 = 영향 큼" 영역이다.
- "3개 시나리오 × 4주 = 12블록이 모두 학습 정책 우세"를 독립 12개로 계산하면 부호검정 양측 p = 0.00049[계산]이다. 하지만 같은 시나리오 안의 블록은 대기열 이월로 연결되어 있어 이 값은 과신이다. 독립 단위인 시나리오로 보면 3/3이고 단측 p = 0.125[계산]다. 따라서 "12블록 모두 우세"는 시나리오 내부 일관성으로만 서술하는 것이 정직하다.
- 반복 배치평균(RBM)의 틀로 보면 "7개 시나리오 × 4블록"은 시나리오 간 독립성과 블록 수를 함께 쓰는 설계다. 다만 정상상태를 가정하고, 블록 간 상관을 무시하면 분산을 과소추정한다. 대안으로 시나리오를 군집으로 보는 군집 표준오차나 혼합모형이 있다(교재 확인 안 된 추론).
- 7일 블록이 주간 주기와 맞으면 요일 효과가 블록 안에서 평균되어 비정상성 문제가 줄어든다(추론). 점검 방법으로는 일별 차이 시계열의 자기상관 그림, 그리고 7개 시나리오 블록 전부(28개)를 모은 lag-1 상관이 있다. 그래도 수가 적으면 "점검 불가"라고 명시한다.
- 30일 지평은 실험자가 정한 종료 사건이므로 Law의 종료형(ⓒ 지정 시점)에 해당하고, 시나리오 1개가 반복 1개다. 판정 제외 일수(30−28)를 정상상태 워밍업으로 정당화하려면 7개 시나리오의 일별 평균으로 Welch 그림을 제시해야 한다(추론).

### Gaps
- Banks 교재의 구체 수치("배치 100–400개로 lag-1 자기상관 확인 후 10–30개로 재배치", "lag-1 ≤ 0.2" 등)는 원문으로 확인하지 못했다. 검색에서 "자기상관 검정에는 배치 최소 100개" 권고가 나왔으나 출처를 특정하지 못했다.

## Q3. 극단값 상한(예: 트럭 시간 24시간 상한)과 실행 종료 시점의 미완료 개체는 비교에서 어떻게 다루는가

### Takeaway
교재가 직접 주는 지침은 두 가지다. 첫째, 종료 사건 E를 실행 전에 정의하고, 필요하면 시스템이 비워질 때까지 돌린다(Law의 민원실 예). 둘째, 평균만 보지 말고 분위수도 본다. 상한(cap)이나 우측 중도절단(관측이 어느 값 이상에서 잘림)을 다룬 시뮬레이션 교재 구절은 이번 조사에서 찾지 못했다. 따라서 상한은 민감도 분석과 "상한에 걸린 비율" 별도 보고로 다루는 것이 안전하다(추론).

### Cited Findings
- [원문] 민원실(DMV) 예: 9시에 열고 5시에 문을 닫지만, 5시 전에 들어온 고객을 모두 처리할 때까지 운영한다. 종료 사건은 E = {8시간 경과 그리고 시스템이 비어 있음}이다. 즉 종료 사건 정의에 "남은 개체를 다 처리함"을 넣는 방식이다. 종료 사건은 실행 전에 지정하며, 발생 시각은 확률변수일 수 있다. — [Law, A.M. (2023). Design and Analysis of Simulation Experiments Using Three Simple Statistical Formulas. Proc. 2023 WSC, pp. 1487–1500](https://informs-sim.org/wsc23papers/124.pdf)
- [원문] 분위수 CI(순서통계량): [X(r), X(s)], r = ⌊nq − z_{1−α/2}·√(nq(1−q))⌋, s = ⌈nq + z_{1−α/2}·√(nq(1−q))⌉ (Conover 1999 인용). 예: n = 100, q = 0.95 → 90% CI [X(91), X(99)]. 평균만으로 평가하는 것은 7대 함정 ⑦이다. — [Law 2023](https://informs-sim.org/wsc23papers/124.pdf)
- [원문] 유한 시계(finite-horizon) 시뮬레이션은 종료 사건까지 실행되며, 추정되는 모수는 초기조건에 의존하는 과도(transient) 값이다. 예로 "차량 보관·배송 시설의 1주 시뮬레이션"을 든다. — [Alexopoulos, C. (2007). Statistical Analysis of Simulation Output: State of the Art. Proc. 2007 WSC](https://www.informs-sim.org/wsc07papers/016.pdf)
- [2차] Kelton 강의 슬라이드는 평균 체류시간을 "완료된 개체"에 대한 통계로 정의한다. 그래서 종료 시점의 미완료 개체는 자동으로 빠진다. — [Kelton, Ch.9 slides](https://cgi.di.uoa.gr/~dimosthe/Chap09Slides%20(D%20Kelton).pdf)
- [2차] 실행 시작 쪽 편향(워밍업 이전 관측을 포함하면 점추정이 편향됨)은 문서화가 잘 되어 있다. 하지만 종료 쪽 미완료 개체를 직접 다룬 자료는 검색에서 나오지 않았다. — [SAS Simulation Studio 문서](https://support.sas.com/documentation/cdl/en/simsug/67544/HTML/default/simsug_data_sect008.htm); [WSC 2002 paper (wsc02papers/270)](https://informs-sim.org/wsc02papers/270.pdf)

### Inferences
- 미완료 트럭: CRN으로 두 정책이 같은 도착을 받는다. 그러므로 (a) 30일 뒤 신규 도착을 끊고 남은 트럭을 모두 처리할 때까지 돌리는 "배출(drain)" 방식이 Law의 DMV 정의와 같은 형태다. (b) 배출이 어렵다면 정책별 미완료 대수와 그들의 경과시간(실제 체류시간의 하한)을 함께 보고한다. 미완료를 그냥 빼면, 느린 정책일수록 오래 기다린 트럭이 더 많이 빠져 유리해지는 방향으로 편향된다(논리적 추론).
- 24시간 상한은 우측 중도절단 또는 윈저화(극단값을 경계값으로 끌어내림)와 같다. 평균은 아래로 편향되고, 상한에 더 많이 걸리는 정책일수록 손해가 축소된다. 그래서 정책별 "상한 도달 비율"을 따로 보고하고, 상한 없이(또는 48시간 등으로) 다시 계산한 민감도 분석을 붙이는 것이 좋다.
- 분위수는 상한 도달 비율이 1−q 미만이면 상한의 영향을 받지 않는다. 예를 들어 상한 도달이 5% 미만이면 중앙값과 P90(100대 중 느린 쪽 10대의 경계 시간)은 그대로이고, P95는 경계에 걸린다. 따라서 분위수 기준 비교는 상한에 강건하다(수학적 사실에 기반한 추론).
- 부호검정은 쌍 차이의 부호만 쓰므로 상한이 부호를 뒤집지 않는 한 결론이 바뀌지 않는다. 쌍체 t와 Wilcoxon은 크기를 쓰므로 상한의 영향을 받는다. 두 정책 모두에서 상한에 걸린 트럭은 차이가 0(동점)이 되어 정보가 사라진다.

### Gaps
- 시뮬레이션 출력분석 교재·튜토리얼 가운데 "상한·중도절단된 체류시간"과 "종료 시점 미완료 개체" 처리를 명시적으로 다룬 원문은 확보하지 못했다. Law(2015) 본문과 Banks 교재에서 확인이 필요하다. 생존분석 쪽 중도절단 비교법(예: 중도절단 자료용 순위검정)을 시뮬레이션 정책 비교에 쓴 사례도 찾지 못했다.

## Q4. 컨테이너 터미널 시뮬레이션 연구는 비교를 어떻게 보고하는가 (반복 수·실행 길이·워밍업·CI·CRN), 그리고 학습 정책 대 규칙 비교 지침

### Takeaway
주요 리뷰 3편(Dragović 2017, Angeloudis & Bell 2011, Kastner 2019)의 초록은 응용 영역·도구·최적화 기법 분류에 초점이 있다. 반복 수나 CI 보고 품질을 정량화한 내용은 확인되지 않았다. 일반 시뮬레이션 쪽에서는 출력분석 부실이 거듭 지적된다(Law의 함정, STRESS 지침의 동기). 최근 항만 시뮬레이션 가운데 일부는 CRN과 쌍체 t 95% CI를 명시한다.

### Cited Findings
- [2차·초록] Dragović, Tzannatos & Park(2017)은 1961–2015년(54년)의 항만 개발 관련 시뮬레이션 모델 문헌을 연구분야·응용영역·도구별로 분석했다(컨테이너 터미널 중심). 대부분이 운영(operational) 이슈를 다루고 운영과학(OR) 분야에 집중되어 있으며, 시뮬레이션의 더 넓은 능력은 아직 충분히 활용되지 않았다고 결론짓는다. — [Dragović, B., Tzannatos, E., Park, N.K. (2017). Simulation modelling in ports and container terminals: literature overview and analysis by research field, application area and tool. Flexible Services and Manufacturing Journal 29(1):4–34, doi:10.1007/s10696-016-9239-5](https://link.springer.com/doi/10.1007/s10696-016-9239-5)
- [2차·초록] Angeloudis & Bell(2011)은 컨테이너 터미널 시뮬레이션 영역을 개관한다. 모델 분류, 개발상의 기술적 쟁점, 새 모델의 설계·접근법 선택에 대한 권고를 담았다. 주 연구 대상인 모델뿐 아니라 터미널 제어·계획 연구의 시험대(test-bed)로 쓰인 모델도 포함한다. — [Angeloudis, P. & Bell, M.G.H. (2011). A review of container terminal simulation models. Maritime Policy & Management 38(5):523–540, doi:10.1080/03088839.2011.597448](https://ideas.repec.org/a/taf/marpmg/v38y2011i5p523-540.html)
- [2차·초록] Kastner, Pache & Jahn(2019)은 컨테이너 터미널의 시뮬레이션 기반 최적화를 매핑 리뷰했다. 유전 알고리즘이 우세하고, no-free-lunch 정리 때문에 선택된 기법이 최선인지는 불명이라고 본다. — [Kastner, M., Pache, H., Jahn, C. (2019). Simulation-based optimization at container terminals: a literature review. Hamburg International Conference of Logistics (HICL) 2019, doi:10.15480/882.2493](https://tore.tuhh.de/handle/11420/3770)
- [원문] 일반 관행 비판: 많은 시뮬레이션 연구가 모델 개발에는 큰 비용을 쓰지만 출력분석에는 거의 노력을 들이지 않는다. 임의 길이의 단일 실행 결과를 참값처럼 취급하는 것이 "매우 흔한" 방식이다. — [Law 2023](https://informs-sim.org/wsc23papers/124.pdf)
- [2차] STRESS 지침은 이산사건·행위자 기반·시스템 다이내믹스용 20항목 체크리스트 3종이다. 불완전하거나 모호한 보고 때문에 많은 시뮬레이션 연구가 재현 불가능하다는 문제의식에서 나왔고, 경영과학(ORMS) 모델을 주 대상으로 한다. — [Monks, T., Currie, C.S.M., Onggo, B.S., Robinson, S., Kunc, M., Taylor, S.J.E. (2019). Strengthening the reporting of empirical simulation studies: Introducing the STRESS guidelines. Journal of Simulation 13(1):55–67, doi:10.1080/17477778.2018.1442155](https://www.equator-network.org/reporting-guidelines/strengthening-the-reporting-of-empirical-simulation-studies-introducing-the-stress-guidelines)
- [2차·검색요약, 식별자 미검증] 항만 시뮬레이션에서 CRN과 쌍체 t를 쓴 사례: 환적 허브 시뮬레이션 연구는 실험 2–3에서 모든 도착 모델이 반복마다 같은 템플릿과 시드를 공유하게 해(CRN) 쌍 차이가 모델 선택의 효과만 분리하도록 했다. 쌍별 차이는 쌍체 t 95% 구간으로 검정했다(0을 포함하지 않으면 α = 0.05에서 유의). — [arXiv:2608.07889, "From Annual Throughput to Vessel Schedules: A Stochastic Generator for Transshipment Hub Simulation"](https://arxiv.org/pdf/2608.07889)
- [2차·검색요약, 식별자 미검증] 정박지 대기열을 포함한 항만 용량 연구는 안정적인 출력에 필요한 반복 수를 먼저 정하고, 반복 수별 95% t 구간을 제시했다. — [arXiv:2509.22961, "Measuring capacities in multimodal maritime port systems with anchorage queues"](https://arxiv.org/pdf/2509.22961)
- [2차] 학습 정책 평가 지침(딥 강화학습): 3–10회 실행이 일반적이고 점추정 집계는 오도할 수 있다. 구간추정(과제별 층화 부트스트랩 CI), 성능 프로파일, 강건한 집계를 권고하며 rliable 라이브러리를 제공한다. — [Agarwal, R., Schwarzer, M., Castro, P.S., Courville, A., Bellemare, M.G. (2021). Deep Reinforcement Learning at the Edge of the Statistical Precipice. NeurIPS 2021, arXiv:2108.13264](https://arxiv.org/abs/2108.13264); [Google Research blog](https://research.google/blog/rliable-towards-reliable-evaluation-reporting-in-reinforcement-learning/)
- [원문] 비교의 판정 기준으로 "실무적으로 의미 있는 차이" δ(무차별 구간)를 사전에 정하는 틀이 있다. — [Goldsman, D. & Nelson, B.L. (1998). Statistical Screening, Selection, and Multiple Comparison Procedures in Computer Simulation. Proc. 1998 WSC](https://www.informs-sim.org/wsc98papers/020.PDF)
- [2차] 보고 부실의 다른 분야 사례: Kurkowski, Camp & Colagrosso(2005), "MANET Simulation Studies: The Incredibles"(ACM SIGMOBILE Mobile Computing and Communications Review)는 MobiHoc 2000–2005 논문을 조사해, 시뮬레이션 사용은 늘었지만 결과의 신뢰성은 떨어졌다고 결론지었다(초록 수준). CI 보고 비율 수치는 확보하지 못했다. — [dblp record](https://dblp1.uni-trier.de/rec/bibtex/journals/sigmobile/KurkowskiCC05)

### Inferences
- 리뷰 초록에 통계 보고 품질 평가가 보이지 않는다. 그러므로 "컨테이너 터미널 시뮬레이션 연구는 CI를 거의 보고하지 않는다"는 주장을 리뷰 인용으로 뒷받침하기는 어렵다. 논문에 그렇게 쓰려면 직접 표본조사가 필요하다(예: 최근 크레인 배치 연구 N편의 반복 수·CI·CRN 보고 여부 집계). 아니면 "일반 시뮬레이션 문헌의 지적(Law, STRESS)"으로 범위를 낮춰 서술해야 한다.
- 학습 정책 대 규칙 비교의 결합 원칙(위 출처들을 합친 추론): (1) 학습에 쓴 시나리오와 시험 시나리오를 분리한다(사전등록 시나리오가 이 역할). (2) CRN 쌍 비교를 한다. (3) 시나리오 단위로 구간을 추정한다. (4) 사전에 정한 실무적 의미 차이 δ와 비교해 판정한다. (5) 학습 시드 변동을 따로 표기한다. 단일 실행 안 일별·주별 값은 기술 통계로만 쓴다.

### Gaps
- 컨테이너 터미널 시뮬레이션 연구의 반복 수·실행 길이·워밍업·CI·CRN 보고 비율을 정량 조사한 리뷰는 찾지 못했다. Dragović 2017과 Angeloudis & Bell 2011은 전문을 열람하지 못해 본문 언급 여부도 확인하지 못했다. Stahlbock & Voß(2008, OR Spectrum)는 이번에 열람하지 못했고 서지(권·쪽·DOI)도 검증하지 못했다.
- STRESS-DES 체크리스트의 개별 항목 문구(초기화·실행 길이·반복 추정 방법·난수 처리)는 전문 접근이 실패해(연결 거부·403) 확인하지 못했다.
- 학습형 디스패칭 규칙(유전 프로그래밍 등)의 평가 설계에 대한 리뷰, 즉 Branke, Nguyen, Pickardt & Zhang(2016), IEEE Transactions on Evolutionary Computation 20(1):110–124, doi:10.1109/TEVC.2015.2429314의 학습·시험 인스턴스 분리, CRN 권고는 본문을 확인하지 못했다.
