# 진화전략(ES)·신경진화 논문의 강화학습(RL) 비교 관행과 RL 평가 방법론 — 연구 노트

> 표기 — [FT-direct]: PDF 원문 쪽을 직접 읽어 확인 · [FT]: 전문(arXiv/ar5iv HTML)을 자동 판독기로 읽어 추출(인용은 125자 이내 조각일 수 있고, 숫자는 판독 결과 그대로) · [SNIP]: 검색 결과 요약만 · [MEM]: 기억 기반·미검증(저자 목록 등 서지 일부에만 사용). 초록만 보고 쓴 항목은 없음.
> 질문자 측 맥락(추론 항목에서만 사용): ES 독립 학습 3회(모두 규칙 기준보다 5–9% 우수), 정책경사 기준선 GRPO·GSPO 각 1회, 같은 출발점·같은 일정·같은 시뮬레이션 예산(갱신당 96 rollout × 16회 갱신), 기준선 하이퍼파라미터는 사전 고정·미조정, 평가는 보류된(held-out) 30일 시나리오에서 결정적(deterministic) 실행.

## Q1. ES·신경진화 논문은 "공정한 ES vs RL 비교"를 무엇으로 보았고, 예산·튜닝 차이를 어떻게 처리했나?

### Takeaway
2017–18년 고전 ES/GA 논문은 '같은 환경 스텝'으로 맞추지 않았다 — 신경망 계산량·벽시계 시간으로 맞추거나(Salimans: ES 10억 프레임 ≈ A3C 3.2억 프레임과 같은 계산량), 서로 다른 예산을 그대로 표기했고(Conti: 약 20억 vs 2억 프레임), RL 기준선 수치는 주로 기존 논문 값을 가져다 썼다(기준선 재실행·재튜닝 거의 없음). 2025–26년 LLM 미세조정 비교는 '총 표본 평가 수' 또는 'rollout 수 + 갱신 횟수'를 맞추는 쪽으로 엄격해졌지만, 그렇게 예산을 맞춘 두 논문이 ES와 GRPO의 우열에서 정반대 결론을 냈다.

### Cited Findings
#### (1) Salimans, Ho, Chen, Sidor, Sutskever (2017). "Evolution Strategies as a Scalable Alternative to Reinforcement Learning." OpenAI, arXiv:1703.03864 (v2 2017-09-07, 프리프린트) [FT-direct]
- MuJoCo 기준선은 "a highly tuned implementation of TRPO"; 두 방법 모두 같은 신경망 구조(64유닛 은닉층 2개, tanh). 단 ES만 hopping·swimming 과제에서 행동을 10구간으로 이산화(ES 쪽 조정) — [PDF p.7](https://arxiv.org/pdf/1703.03864)
- MuJoCo 예산: "ES was able to solve these tasks up to TRPO's final performance after 5 million timesteps"; "we ran ES over 6 random seeds and compared the mean learning curves to similarly computed curves for TRPO"(TRPO 시드 수는 미기재) — [PDF p.7](https://arxiv.org/pdf/1703.03864)
- Table 1(TRPO 5백만 스텝 학습 진척의 25/50/75/100% 도달에 든 ES 스텝 ÷ TRPO 스텝): HalfCheetah 0.15/0.49/0.42/0.58 · Hopper 0.53/3.64/6.05/6.94 · InvertedDoublePendulum 0.46/0.48/0.49/1.23 · InvertedPendulum 0.28/0.52/0.78/0.88 · Swimmer 0.56/0.47/0.53/0.30 · Walker2d 0.41/5.69/8.02/7.88. 요약 "less than 10x penalty in sample complexity on the hard environments (Hopper and Walker2d)", 쉬운 환경은 "up to 3x better" — [PDF p.7](https://arxiv.org/pdf/1703.03864)
- Atari 51게임 예산: "All games were trained for 1 billion frames, which requires about the same amount of neural network computation as the published 1-day results for A3C ... which uses 320 million frames"(역전파·가치함수가 없기 때문); 720 CPU(Amazon EC2)로 게임당 약 1시간 → 데이터는 더 쓰고 계산량으로 맞춘 비교 — [PDF p.7](https://arxiv.org/pdf/1703.03864)
- 서론 요약: A3C 최종 성능을 대부분 게임에서 맞추되 "between 3x and 10x as much data", 대신 계산량 약 3배 절감; 발표된 A3C 대비 "better on 23 games tested, and worse on 28"; MuJoCo는 "no more than 10x as much data"로 TRPO 성능 도달 — [PDF p.1–2](https://arxiv.org/pdf/1703.03864)
- 기준선 출처: DQN·A3C는 Mnih et al.[2016], HyperNEAT은 Hausknecht et al.[2014]의 발표값(재실행 아님); A2C만 저자들이 320M 프레임·ES와 같은 평가 설정으로 직접 실행 — [PDF p.12 Table 2 캡션](https://arxiv.org/pdf/1703.03864)
- 평가: ES는 "deterministic policy evaluation, averaged over 10 re-runs with up to 30 random initial no-ops" — 이는 평가 반복이며, 게임당 독립 학습 횟수는 본문에 없음 — [PDF p.12](https://arxiv.org/pdf/1703.03864)
- 튜닝: "fixed hyperparameters for all the Atari environments, and a different set of fixed hyperparameters for all MuJoCo environments (with the exception of one binary hyperparameter...)" — 이를 ES가 "robust"한 근거로 제시 — [PDF p.2](https://arxiv.org/pdf/1703.03864)
- 벽시계: 3D Humanoid 점수 6000 도달이 18코어 657분 → 1,440코어 10분, "Experiments are repeated 7 times and median time is reported"; 18코어 1대 약 11시간은 "on par with RL" — [PDF p.7–8](https://arxiv.org/pdf/1703.03864)
- 주장 문구: "competitive with competing RL algorithms in terms of performance ... and is surprisingly close in terms of data efficiency, while taking less wallclock time to train"; 초록 "competitive results on most Atari games". 시드 간 분산에 대한 정량 진술은 없음 — [PDF p.1, p.8](https://arxiv.org/pdf/1703.03864)

#### (2) Such, Madhavan, Conti, Lehman, Stanley, Clune (2017). "Deep Neuroevolution: Genetic Algorithms Are a Competitive Alternative for Training Deep Neural Networks for Reinforcement Learning." arXiv:1712.06567 (프리프린트; 저자 목록 [MEM]) [FT]
- 예산: 유전 알고리즘(GA) 학습 프레임을 "constant (at one billion frames)"로 고정해 ES·A3C 열과 비교; DQN은 200M 프레임("7-10 days of computation"); GA 6B 프레임도 따로 보고("six times longer"); 무작위 탐색(RS)에는 "approximately the same amount of frames and computation as the GA" — [ar5iv](https://ar5iv.labs.arxiv.org/html/1712.06567)
- 하드웨어·벽시계: 분산 실행 "720 CPU cores across dozens of machines"; Humanoid에선 GA가 "~15 times longer to perform slightly worse than ES"(프레임 맞춤 없음); 벽시계 수치는 "approximate" — [ar5iv](https://ar5iv.labs.arxiv.org/html/1712.06567)
- 시드: GA 독립 실행 Atari 5회, Image Hard Maze 10회, Humanoid 5회(중앙값 보고). RS·기준선 시드 수는 미기재 — [ar5iv](https://ar5iv.labs.arxiv.org/html/1712.06567)
- 기준선 출처: DQN은 Hessel et al.(2017), A3C·ES는 Salimans et al.(2017) 값; "we cannot provide error bars because they were not reported in the original literature"; A3C는 human-start 평가 결과를 쓸 수밖에 없었다고 명시(GA는 최대 30회 무작위 no-op 시작 평가) — [ar5iv](https://ar5iv.labs.arxiv.org/html/1712.06567)
- 튜닝: "Hyperparameters were fixed for all Atari games, chosen from a set of 36 hyperparameters tested on six games"(Asterix, Enduro, Gravitar, Kangaroo, Seaquest, Venture); 기준선 튜닝은 기술 없음 — [ar5iv](https://ar5iv.labs.arxiv.org/html/1712.06567)
- 보고: "The final score for the domain is then the median of final run scores"(실행별 점수 = 세대 전체 최고 엘리트를 반복 평가한 평균); 학습곡선(Fig.1·3), 게임별 승패 집계(Table 4); GA vs RS는 Wilcoxon 검정 p<0.05로 13게임 중 9게임 유의 — [ar5iv](https://ar5iv.labs.arxiv.org/html/1712.06567)
- 공정성 단서: "Fair comparisons between algorithms is difficult, as evaluation procedures are non-uniform"; "all such comparisons are preliminary because more computational resources are needed" — [ar5iv](https://ar5iv.labs.arxiv.org/html/1712.06567)

#### (3) Mania, Guy, Recht (2018). 증강 무작위 탐색(ARS). NeurIPS 2018(학회판 제목 "Simple random search of static linear policies is competitive for reinforcement learning" [MEM]); arXiv:1803.07055 "Simple random search provides a competitive approach to reinforcement learning" [FT]
- 예산 지표 = 보상 문턱값까지 "the average number of episodes required", "averaged over three random seeds"(Table 1); "To put ARS on equal footing with competing methods" — "Evaluation on three random seeds is widely adopted in the literature" — [ar5iv](https://ar5iv.labs.arxiv.org/html/1803.07055)
- 기준선은 재실행 없이 문헌값(Rajeswaran, Salimans, Schulman, Haarnoja); 일부는 그림에서 근사("approximated based on the figures presented by Schulman et al."); 기준선 시드 수도 제각각("Salimans et al. and Haarnoja et al. used six and five random seeds respectively") — [ar5iv](https://ar5iv.labs.arxiv.org/html/1803.07055)
- 벽시계: Humanoid 보상 6000을 48 CPU 1대로 중앙값 약 21분 vs ES 1,440 CPU 10분 → "at least 15 times more computationally efficient than ES" — [ar5iv](https://ar5iv.labs.arxiv.org/html/1803.07055)
- 튜닝: 과제별 격자탐색, 각 설정을 고정 시드 3개로 3회씩 실행해 문턱 도달 평균 에피소드가 최소인 설정 선택(부록 A.2) — 즉 Table 1은 튜닝에 쓴 같은 3시드의 결과 — [ar5iv](https://ar5iv.labs.arxiv.org/html/1803.07055)
- 100시드 분석: 6개 MuJoCo 과제 × 무작위 시드 100개, Table 1용으로 고른 하이퍼파라미터 고정; "70% of the time ARS trains policies for all the MuJoCo locomotion tasks, with the exception of Walker2d-v1 for which it succeeds only 20% of the time"; 그림은 "dotted lines represent median rewards and the shaded regions represent percentiles"; 일부 시드는 "locally optimal behaviors"에 갇힘 — [ar5iv](https://ar5iv.labs.arxiv.org/html/1803.07055)
- 결론: "evaluations on small numbers of seeds cannot correctly capture the ability of algorithms to find good solutions"; "it is well known that RL algorithms exhibit high training variance" — [ar5iv](https://ar5iv.labs.arxiv.org/html/1803.07055)
- 민감도: 튜닝 때 시도한 모든 설정의 중앙값 성능을 그려 "not highly sensitive"라 결론(Ant-v1·Humanoid-v1만 하락) — [ar5iv](https://ar5iv.labs.arxiv.org/html/1803.07055)
- 공정성·권고: "For a fair comparison we cannot compare the average of maxima with the maximum of an average of training curves"; "separate problem instances should be used for tuning and evaluation of RL methods"; "large numbers of random seeds should be used for statistically significant evaluations"; "should we not count the number of rollouts used for every tested hyperparameters?" — [ar5iv](https://ar5iv.labs.arxiv.org/html/1803.07055)

#### (4) Conti, Madhavan, Such, Lehman, Stanley, Clune (2018). "Improving Exploration in Evolution Strategies for Deep Reinforcement Learning via a Population of Novelty-Seeking Agents." NeurIPS 2018; arXiv:1712.06560 (저자 목록 [MEM]) [FT]
- 예산 불일치를 표기만 함: "The DQN and A3C results are reported after 200M frames of, and one to many days of, training" vs "All evolutionary algorithm results are reported after ∼2B frames of, and ∼2 hours of, training"; 세대당 표본 5,000(Atari)·10,000(Humanoid) — [ar5iv](https://ar5iv.labs.arxiv.org/html/1712.06560)
- 시드: Atari "median reward across 5 independent runs of the best policy found in each run", Humanoid 10회 중앙값; RL 기준선 열은 재실행 아님·실행 수 미기재 — [ar5iv](https://ar5iv.labs.arxiv.org/html/1712.06560)
- 튜닝: "For all experiments, we fixed the training hyperparameters for fair comparison"; 단 일부 값은 "informal hyperparameter search", NSRA-ES 가중치 갱신 주기는 Seaquest 결과를 본 뒤 변경(사후 수정) — [ar5iv](https://ar5iv.labs.arxiv.org/html/1712.06560)
- 보고: 학습곡선에 "95% bootstrapped confidence intervals of the median"; p값은 "Mann-Whitney U test"; Atari 우위는 게임 수로("higher median rewards than ES on 8/12 games and NSR-ES on 9/12 games"); 평균·표준편차 없음; 표현은 "viable alternatives to contemporary exploration methods" — [ar5iv](https://ar5iv.labs.arxiv.org/html/1712.06560)

#### (5) Qiu, Gan, Hayes, Liang, Xu, Dailey, Meyerson, Hodjat, Miikkulainen (2025; v2 2026-02-06). "Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning." arXiv:2509.24372 (프리프린트, 게재처 미확인) [FT]
- 예산: "For all the ES and RL baselines, the total number of sample evaluations was the same"; RL은 "after the same total number of sample evaluations as in the ES runs"에서 중단; 간결성(conciseness) 과제는 ES·GRPO 모두 1,000회 반복, GRPO 그룹 크기 30 = ES 개체군 30; GPU·벽시계 미보고 — [arXiv HTML](https://arxiv.org/html/2509.24372v2)
- 튜닝(의도적으로 ES에 불리): ES는 "A single fixed set of hyperparameters (N=30, σ=0.001, α=5×10−4) was used for all ES Countdown experiments"; RL은 "a separate hyperparameter sweep was done for each experiment" — (β, α) ∈ {1e-3, 5e-3}×{1e-6, 1e-5} 중 모델별 최선; 저자 표현 "conservative with respect to ES" — [arXiv HTML](https://arxiv.org/html/2509.24372v2)
- 시드·분산: 간결성 과제만 "Each run was repeated four times, using a different random seed each time"; "ES achieved consistent conciseness rewards, indicated by a low standard deviation over four runs", "GRPO has 15.5× higher standard deviation"; Countdown·수학은 시드 수 미기재, Table 1은 오차막대 없는 단일 값 — [arXiv HTML](https://arxiv.org/html/2509.24372v2)
- 약점: 수학 과제 RL 기준선은 공개 체크포인트(다른 학습 데이터) → "performance differences should be interpreted in light of both algorithmic and dataset-related differences"; 검증셋 없이 MATH500을 "pseudo validation set"으로 써서 체크포인트 선택 — [arXiv HTML](https://arxiv.org/html/2509.24372v2)
- 주장 문구: "outperform established RL implementations across multiple axes"(초록), "ES improves upon RL baselines across all tested models"(Countdown), 수학은 "competitive" — [arXiv HTML](https://arxiv.org/html/2509.24372v2)

#### (6) Abdi, Gupta, Mok, Lu, Lee, Anumanchipalli (2026-01-28). "Evolutionary Strategies lead to Catastrophic Forgetting in LLMs." arXiv:2601.20861 (프리프린트) [FT]
- 예산: "identical batch size and number of rollouts"; "we maintained 30 rollouts for GRPO to mimic the 30 mutations generated by the original ES study"; 최고 성능 도달 갱신 수가 비슷 → "This makes the compute requirements of ES also comparable to GRPO"(FLOPs·벽시계 비교는 없음) — [arXiv HTML](https://arxiv.org/html/2601.20861v1)
- 튜닝·시드·보고: "previously found optimal hyperparameters. The same hyperparameters were used across ES runs and across GRPO runs"(출처 미기재); 시드 수 미보고; Table 1은 최고 검증 정확도 단일 값(표준편차·신뢰구간 없음) — [arXiv HTML](https://arxiv.org/html/2601.20861v1)
- 결론이 Qiu et al.과 반대: "GRPO still dominates ES marginally on almost all tasks", "ES is within 3-4 percentage points of GRPO"(단 Llama-3.2-1B Countdown 15.2 vs 37.6은 이 요약에 맞지 않음); 차이 원인을 "differences in GRPO implementations, hyperparameter choices, or evaluation protocols"로 설명 — [arXiv HTML](https://arxiv.org/html/2601.20861v1)
- 같은 주제의 다른 2026 비교(존재만 확인, 미열람): ESSAM arXiv:2602.01003(PPO 대비 GPU 메모리 18배·GRPO 대비 10배 절감 주장) [SNIP] — [arXiv](https://arxiv.org/html/2602.01003v1); "Understanding Evolution Strategies for LLM Reasoning: Broader Reasoning Coverage than GRPO" arXiv:2608.27351 [SNIP] — [arXiv](https://arxiv.org/pdf/2608.27351)

### Inferences
- 예산 맞춤: 고전 ES 논문은 '계산량·벽시계'(Salimans, Mania) 또는 '일부 방법끼리만 같은 프레임'(Such)으로 맞췄고 Conti는 맞추지 않았다. 최근 LLM 논문은 '총 표본 평가 수'(Qiu)·'rollout 수 + 비슷한 갱신 수'(Abdi)로 맞췄다. 우리 설계(같은 출발점·일정·갱신당 96 rollout × 16회)는 최근 논문 방식과 같고 고전 ES 논문보다 엄격하다 — 강점으로 서술 가능.
- 튜닝: 표본 논문 관행은 'ES는 전 과제 공통 고정 설정 1세트' + '기준선은 고도로 튜닝된 구현(Salimans) 또는 발표값(Such·Mania·Conti) 또는 RL만 격자탐색(Qiu)'. 기준선을 미조정으로 둔 예는 이 표본에 없다 → 우리 GRPO·GSPO 미조정은 기준선에 불리한 방향이고 Qiu의 "ES에 보수적" 구도와 반대이므로 한계로 명시해야 한다(Q3의 Patterson·Henderson 권고).
- 같은 방식의 예산 맞춤(30 rollout)에서도 Qiu(ES 우위)와 Abdi(GRPO 근소 우위)가 엇갈렸다 → 1회·미조정 정책경사 기준선 대비 ES 우위는 '이 설정에서의 관찰'로 한정해야 한다는 근거.
- 시드: 이 ES 논문들은 자기 방법을 3–10회(Mania 3, Qiu 4, Such·Conti 5, Salimans 6, Conti Humanoid 10) 돌리고 기준선은 문헌값인 경우가 많았다. 기준선을 직접 돌리는 설계라면 기준선도 여러 시드로 돌릴 수 있다는 기대를 받는다.
- 보고 형식: 중앙값(Such·Conti), 시드 평균 학습곡선(Salimans), 문턱 도달 에피소드(Mania), 이긴·진 게임 수(Salimans 23/28, Conti 8/12), 백분위 띠(Mania 100시드). 3회 실행이면 '3개 값 모두 + 범위'가 이 관행과 Q2–Q3 권고에 가장 잘 맞는다.

### Gaps
- Salimans: Atari 게임당 독립 학습 횟수, TRPO 기준선 시드 수는 본문에 없음.
- Such: 기준선·RS 시드 수 미기재; 하이퍼파라미터 표의 "1 trial" 표기가 본문(5회)과 어긋나 보이나 의미 미확인.
- Mania: 100시드 그림 백분위 띠의 정확한 경계 미확인; 100시드에 튜닝용 3시드 포함 여부 미확인; 학회판 제목은 기억 기반.
- Conti: CPU 수·벽시계 맞춤 정보 없음. Qiu·Abdi: 게재처 미확인, 시드 수 대부분 미보고. ESSAM·arXiv:2608.27351·EGGROLL 등 다른 2025–26 ES vs GRPO 비교는 열람 못함.

## Q2. 권장 최소 시드 수는? 3–5회 실행에 맞는 통계 절차는?

### Takeaway
어떤 방법론 논문도 "3회면 충분"하다고 하지 않는다. Henderson은 숫자를 처방하지 않고 검정력 분석(실제 차이가 있을 때 잡아낼 확률 계산)을 권하고, Colas는 예비실험 최소 20회와 효과 크기에 따른 N 계산을, Agarwal은 백분위 부트스트랩 신뢰구간(CI)이 10회부터 쓸 만하고 3회에선 실제보다 좁게 나온다고, Patterson은 "5회는 거의 항상 불충분"하며 3회는 에이전트·환경이 모두 결정적일 때만 허용된다고 한다. 3–5회에서는 유의성 검정·부트스트랩 대신 '모든 실행 값 + 범위(필요하면 정규 가정을 밝힌 t분포 CI)'가 권고와 가장 잘 맞는다.

### Cited Findings
#### Henderson, Islam, Bachman, Pineau, Precup, Meger (2018). "Deep Reinforcement Learning That Matters." AAAI-18, 32(1):3207–3214, DOI 10.1609/aaai.v32i1.11694; arXiv:1709.06560 [FT]
- 같은 하이퍼파라미터 10회 실행을 5회씩 두 묶음으로 나눈 TRPO(HalfCheetah-v1)가 "t=−9.0916, p=0.0016"으로 달랐다 → "statistically different distributions can be attained just from the random seeds with the same exact hyperparameters" — [ar5iv](https://ar5iv.labs.arxiv.org/html/1709.06560)
- 자기 실험은 "five experiment trials for each evaluation"; 그러나 "there can be no specific number of trials specified as a recommendation" — 검정력 분석(25% 향상 검출 여부)으로 판단하고 CI가 넓으면 시행을 늘리라 함 — [ar5iv](https://ar5iv.labs.arxiv.org/html/1709.06560)
- 쓴 도구: 2표본 t검정, Kolmogorov–Smirnov 검정, 부트스트랩 CI(10k회, pivotal 방식), 검정력 분석; 그림은 "mean and standard error across random seeds"; 관행 비판 "top-N trials to be selected from among several trials", "averaged over only small number of trials (N<5)" → "potentially misleading" — [ar5iv](https://ar5iv.labs.arxiv.org/html/1709.06560); 서지 — [DOI](https://doi.org/10.1609/aaai.v32i1.11694), [mlanthology](https://mlanthology.org/aaai/2018/henderson2018aaai-deep)

#### Colas, Sigaud, Oudeyer (2018). "How Many Random Seeds? Statistical Power Analysis in Deep Reinforcement Learning Experiments." arXiv:1806.08295 (프리프린트) [FT]
- Welch t검정(두 집단 분산이 달라도 되는 평균 비교)과 부트스트랩 CI 검정을 다룸; 부트스트랩은 "assumes the sample size is large enough to represent the underlying distribution correctly"; 작은 N에서 부트스트랩 거짓양성률(없는 차이를 '있다'고 판정할 비율) "around 10%"(명목 5%); 같은 DDPG 구현끼리 N=5로 비교해 거짓 차이가 나온 사례 제시 — [ar5iv](https://ar5iv.labs.arxiv.org/html/1806.08295)
- 검정력 분석 예(DDPG 두 변형, Half-Cheetah): 예비 5회 → 평균 3523 vs 4905, 표준편차 1341 vs 990; N=5면 놓칠 확률 β=0.51, N=10이면 β=0.19 → N=10에서 Welch p=0.0037, 차이의 부트스트랩 CI [732, 2612] — [ar5iv](https://ar5iv.labs.arxiv.org/html/1806.08295)
- 권고: "Use at least n=20 samples in the pilot study to compute robust estimates of the standard deviations"; "Use larger sample size N than the one prescribed by the power analysis"; 부트스트랩보다 Welch, α<0.05, 다중비교 보정. 현황: "all the deep RL papers reviewed by Henderson et al. (theirs included) used 5 seeds or less" — [ar5iv](https://ar5iv.labs.arxiv.org/html/1806.08295)

#### Colas, Sigaud, Oudeyer (2019). "A Hitchhiker's Guide to Statistical Comparisons of Reinforcement Learning Algorithms." arXiv:1904.06979 (프리프린트 "Work in progress", 게재처 확인 못함) [FT]
- t, Welch t, Mann–Whitney(순위 기반), 순위 t, 부트스트랩, 순열검정을 표본·효과 크기별 거짓양성률·검정력으로 시뮬레이션 비교 — [ar5iv](https://ar5iv.labs.arxiv.org/html/1904.06979)
- 작은 표본: "Using the t-test or the Welch's t-test with small sample sizes (<5) usually leads to high false positive rate"; 순열·순위 t도 N<5에서 거짓양성 큼; 부트스트랩은 N>40이 아니면 거짓양성 큼; t·Welch가 가정 위반에 가장 강건 — [ar5iv](https://ar5iv.labs.arxiv.org/html/1904.06979)
- 권고: "Welch's t-test with low confidence level"(예 α=0.01); "the bootstrap test should never be used for sample sizes below N=50"; "the permutation test should never be used for sample sizes below N=10"; "above N=20 generally meet the requirement of a 0.8 statistical power" — 필요한 N은 효과 크기 의존(그림 판독 근사: 효과 0.5·1·2 표준편차 → N≈100·20·5–10). 부트스트랩 하한이 2018년(n≥20)보다 엄격해짐 — [ar5iv](https://ar5iv.labs.arxiv.org/html/1904.06979)

#### Agarwal, Schwarzer, Castro, Courville, Bellemare (2021). "Deep Reinforcement Learning at the Edge of the Statistical Precipice." NeurIPS 2021; arXiv:2108.13264 (저자 목록 [MEM]) [FT]
- 현황: "3-10 runs are prevalent in deep RL"; Atari 100k 기존 결과는 대부분 3 또는 5회 — 저자들은 알고리즘당 100회로 재평가; 중앙값 결론을 믿으려면 "50–100 runs in Atari 100k"; 소수 실행 중앙값 편향이 "can dominate the comparison" — [ar5iv](https://ar5iv.labs.arxiv.org/html/2108.13264)
- 도구: IQM(사분위 평균 — 실행 점수 하위·상위 25%를 버린 가운데 50%의 평균), 계층(stratified) 부트스트랩 CI(과제마다 실행을 따로 복원추출), 성능 프로파일(점수 분포 꼬리 그림, 이상치에 강건), 최적성 격차 — [ar5iv](https://ar5iv.labs.arxiv.org/html/2108.13264)
- 개선확률 P(X>Y): 과제별 Mann–Whitney U 통계량 (1/NK)ΣΣS(x,y), S=1(x>y)·½(같음)·0; 2,000회 계층 부트스트랩 구간; ">0.5이고 CI가 0.5를 포함하지 않으면" 유의, 상한 >0.75면 "statistically meaningful"(Bouthillier et al. 기준 인용); 개선의 '크기'는 반영 안 함 — [ar5iv 부록](https://ar5iv.labs.arxiv.org/html/2108.13264)
- 소수 실행: "percentile CIs provide good interval estimates for as few as N=10 runs for both median and IQM"; 3회에서는 "bootstrap CIs underestimate the true 95% CIs"; 단일 과제 평균에는 "3-5 runs is a small sample size for bootstrapping" — [ar5iv](https://ar5iv.labs.arxiv.org/html/2108.13264)
- 태도: "emphasize using statistical thinking but avoid statistical significance tests"; "the problem is not solved by fixing random seeds"; 공개 라이브러리 rliable(Colab·개별 실행 데이터 포함) — [ar5iv](https://ar5iv.labs.arxiv.org/html/2108.13264), [GitHub](https://github.com/google-research/rliable)

#### Jordan, Chandak, Cohen, Zhang, Thomas (2020). "Evaluating the Performance of Reinforcement Learning Algorithms." ICML 2020 (PMLR 119); arXiv:2006.16958 (저자 목록 [MEM]) [FT]
- 문제: 환경별 튜닝 후 보고는 "ignores the amount of data used to tune"; "By only reporting only the tuned performance it shows what an algorithm can achieve not what it is likely to achieve" — [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.16958)
- 제안: 하이퍼파라미터를 분포에서 무작위 추출하는 "complete" 알고리즘 정의, 환경별 CDF 가중평균 정규화(performance percentiles), α-Rank 게임 균형 가중 집계, PBP·PBP-t 신뢰구간 — [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.16958)
- 표본: 알고리즘×환경당 10,000회; "we recommend running between 1,000, and 10,000 samples, and using the PBP-t over bootstrap"; "one should be skeptical of results that use substantially fewer trials"; 부트스트랩은 구간이 가장 좁지만 실패율이 높음(10표본·δ=0.05에서 0.112 — Table 2 판독값) — [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.16958)

#### Patterson, Neumann, White, White (2024). "Empirical Design in Reinforcement Learning." JMLR 25(318):1–63; arXiv:2304.01315 [FT]
- "in almost all cases 5 runs is insufficient to make strong claims", "even 30 runs can be insufficient if the distribution is heavily skewed", "The required number of runs depends on your performance distribution, which is unknown to you" — [ar5iv](https://ar5iv.labs.arxiv.org/html/2304.01315), [JMLR](https://jmlr.org/papers/v25/23-0183.html)
- 3회 예외: "sometimes it is OK to use as few as three runs"(예: "the agent and environment are both deterministic"), 그러나 "In the vast majority of cases this is a risky practice" — "we cannot be sure we are not simply under-estimating the variance due to (good) luck" — [ar5iv](https://ar5iv.labs.arxiv.org/html/2304.01315)
- 구간: 기본은 부트스트랩("default to bootstrap-based methods for most comparisons"); Student t CI는 근사 정규 가정 — "We can actually obtain a statistically valid confidence interval, even with only two samples!"(정규성 판단이 어렵다는 단서); 허용구간(tolerance interval)은 실행을 늘려도 0으로 줄지 않아 분포 폭을 보여 줌; "we advocate that you do not report standard errors"(낮은 신뢰수준의 CI와 같음) — [ar5iv](https://ar5iv.labs.arxiv.org/html/2304.01315)

### Inferences
- 최소 시드 정리: Henderson(처방 없음, 자기 실험 5), Colas 2018(예비 ≥20 + 검정력 분석), Colas 2019(검정력 0.8에 대개 N>20), Agarwal(구간추정 ≥10, Atari 100k 중앙값 50–100), Patterson(5는 대개 불충분, 30도 모자랄 수 있음), Jordan(1,000–10,000, '완전 알고리즘' 평가 기준) — 3회를 충분하다고 보는 출처는 없음.
- 3회에 맞는 절차: (a) 3개 값 모두 + 최소–최대 범위, (b) 원하면 정규 가정을 밝힌 t분포 95% CI(자유도 2, 임계값 4.303 → 반폭 ≈ 2.48×표본표준편차), (c) 3회 부트스트랩 CI·Welch·순열검정은 피함 — Patterson(두 표본으로도 유효한 t CI)·Agarwal(3회 부트스트랩 과소추정)·Colas 2019(N<5 t/Welch 거짓양성)를 결합한 추론.
- ES 3회 vs 규칙 기준(결정적이면 고정값 1개): '1표본' 상황. 3/3 모두 양수여도 단측 부호검정 p=0.5³=0.125라 "유의" 표현은 근거가 약함(산술 추론) — "세 번 모두 앞섰다"는 사실 기술로 충분.
- ES vs GRPO·GSPO(각 1회): 기준선 쪽 시드 분산을 추정할 수 없어 두 표본 검정·개선확률·차이 CI 모두 불가. Henderson의 '시드만 달라도 유의차' 결과를 보면 1회 기준선은 운 좋은/나쁜 실행일 수 있다.
- 결정적 평가의 함의: 평가는 결정적이어도 학습(ES 섭동·정책경사 표집)은 확률적이므로 Patterson의 3회 예외(에이전트·환경 모두 결정적)는 학습 시드 변동에 적용되지 않는다고 보는 편이 안전. 보류 시나리오별 결과는 '과제' 축 변동이라 Agarwal식 시나리오별 개선확률로 '일관성'은 보일 수 있으나 학습 시드 불확실성을 대신하지 못함.

### Gaps
- Colas 2019의 효과 크기별 필요 N(≈100/20/5–10)은 그림 판독 근사 — 인용 전 원문 확인 필요.
- Jordan: Table 2의 PBP-t 10표본 실패율 판독값(1.000)이 비정상적이라 생략 — 원문 확인 필요; PMLR 쪽수 미확인.
- '결정적 평가 + 확률적 학습' 조합을 직접 다룬 방법론 권고는 찾지 못함(추론으로만 처리).

## Q3. 소수 실행 결과를 정직하게 보고하는 법·주장 문구, 기준선 튜닝과 학습/평가 분리

### Takeaway
권고는 일관된다 — 모든 실행을 개별로 보여 주고, 오차 표시는 표준오차 대신 CI·백분위 범위로 하되 정체를 밝히고, 판단 기준은 실험 전에 정하며, 기준선에는 제안법과 같은 튜닝 예산(최소한 같은 설정 시도 수)을 주거나 못 주면 한계로 밝히고, 학습 시드와 평가(학습과 분리된 에피소드·문제 사례)를 나누고, 주장은 '더 낫다'가 아니라 '이 설정에서 관찰된 것'으로 한정한다.

### Cited Findings
- 모든 실행 공개: "we emphasize the importance of published papers providing results for all runs" — [Agarwal](https://ar5iv.labs.arxiv.org/html/2108.13264); 작은 N에서는 "the most informative solution is to represent all learning curves in addition to the mean or median" — [Colas 2019](https://ar5iv.labs.arxiv.org/html/1904.06979); 평균만 보고하면 "the range of performance across seeds and trials is unknown" — [Henderson](https://ar5iv.labs.arxiv.org/html/1709.06560)
- 오차 표시: 정규 분포면 표준오차·CI, 아니면 "interpercentile ranges"; 표준편차는 근사 정규일 때만 대표성 — [Colas 2019](https://ar5iv.labs.arxiv.org/html/1904.06979); 표준오차 보고 반대, 흔한 오류 "Invalid errorbars or shaded regions" — [Patterson](https://ar5iv.labs.arxiv.org/html/2304.01315)
- 사전 기준·실행 취급: "The criteria used to draw a conclusion must be decided before running any test" — [Colas 2019](https://ar5iv.labs.arxiv.org/html/1904.06979); "the seed is NOT a tuneable hyperparameter", 비교 조건 간 무작위 초기 가중치를 같게 — [Patterson](https://ar5iv.labs.arxiv.org/html/2304.01315)
- 학습/평가 분리: 평가는 "conducted independently from training, usually using a deterministic version of the current policy"(예 20 에피소드), 학습 에피소드 평균을 쓰면 명시 — [Colas 2019](https://ar5iv.labs.arxiv.org/html/1904.06979); 성능 = "average performance over the last 10 points (i.e. last 100 evaluation episodes)" — [Colas 2018](https://ar5iv.labs.arxiv.org/html/1806.08295); 실행 점수 = "average returns obtained in 100 evaluation episodes taking place after training", "Changes in evaluation protocols invalidates comparisons to prior work", 최댓값 기반 프로토콜은 양의 편향 — [Agarwal](https://ar5iv.labs.arxiv.org/html/2108.13264); "separate problem instances should be used for tuning and evaluation" — [Mania](https://ar5iv.labs.arxiv.org/html/1803.07055); 튜닝 후 최선 설정을 "a new set of random seeds"로 재평가하는 2단계 방식(최대 성능을 다소 과소추정하지만 "a reasonable place to start") — [Patterson](https://ar5iv.labs.arxiv.org/html/2304.01315)
- 기준선 튜닝: "At a minimum, you should ensure all algorithms have the same number of hyperparameter settings that are tested"; "you must retune baseline algorithms to avoid reporting results with untuned baselines"; "It is better to risk giving the baselines a small advantage to mitigate over-claiming"; 공정성이 비싸면 "explicitly run an unfair experiment, providing an explicit disadvantage to our own proposal algorithm" + "careful not to overclaim"; "better to avoid reporting performance for the best hyperparameters chosen in an environment" — [Patterson](https://ar5iv.labs.arxiv.org/html/2304.01315)
- 기준선 최소선: "find the working set which at least matches the original reported performance of baseline algorithms through standard hyperparameter searches"; 보상 스케일은 "fine-tuned, specific to the algorithm"; 재현성 핵심은 "report all hyperparameters, implementation details"(문장은 실험 설정·평가 방법까지 이어짐) — [Henderson](https://ar5iv.labs.arxiv.org/html/1709.06560); 튜닝 비용 셈: "tuning hyperparameters hides the lack of knowledge required to use the algorithm" — [Jordan](https://ar5iv.labs.arxiv.org/html/2006.16958)
- 흔한 오류 20개(Patterson Section 7, 체크리스트 대용): 3·5회 평균, 남의 코드·하이퍼파라미터 그대로 재사용, 절제실험 미조정, 시드 미통제, 실행 폐기·교체, 에피소드 조기 차단, 차단을 종료로 처리, 시작 상태 무작위화, HARK'ing(결과를 본 뒤 가설), 환경 과적합, 과도하게 복잡한 알고리즘, 할인율 γ 잘못 선택, 오프라인 성능으로 온라인 결론, 잘못된 오차막대, 무작위 문제 사용, 구현 세부 미보고, 단순 기준선과 비교 안 함, 비효율 코드, 예산 넘는 실험, 벤치마크로 문지기 노릇 — [Patterson](https://ar5iv.labs.arxiv.org/html/2304.01315)
- 비교 단순화: 기준 알고리즘 하나를 정하고 나머지를 그 차이로 그리기("choose an algorithm as a comparator, and plot differences") — [Patterson](https://ar5iv.labs.arxiv.org/html/2304.01315)
- 주장 문구: "Design experiments to provide insights rather than state-of-the-art claims"; "Science is first and foremost about understanding, not picking winners and losers"; "It is difficult to claim that you have a generally better algorithm only using performance across several environments" — [Patterson](https://ar5iv.labs.arxiv.org/html/2304.01315); ES 논문 문구 사례 "competitive"·"surprisingly close"(Salimans), "preliminary"(Such), "viable alternatives"(Conti), "conservative with respect to ES"(Qiu), "comparable"·"dominates marginally"(Abdi) — Q1 출처

### Inferences
- 표·그림: ES 3회를 각각 점(또는 선)으로 모두 표시하고 범위(5–9%)를 적으며, GRPO·GSPO는 '1회 값'임을 범례·각주에 명시. 오차막대를 쓴다면 정체(최소–최대 또는 자유도 2의 t-CI)를 캡션에 쓰고 표준오차는 피함.
- 튜닝 대칭성: 기준선 사전 고정·미조정은 Patterson·Henderson 기준의 '미조정 기준선' 위험. ES도 사전 고정·추가 튜닝 0회였다면 "양쪽 모두 튜닝 0회로 동일"이라 명시할 수 있고, ES만 반복 조정했다면 비대칭을 한계로 밝혀야 함. 가장 직접적 보완은 기준선에 ES와 같은 수의 설정 시도를 주거나 기준선 실행을 1회 → 3회로 늘리는 것. 현재 구도는 기준선에 불리한 불공정이라 Patterson이 허용한 '자기 방법에 불리한 불공정 실험'과 방향이 반대.
- 학습/평가 분리는 이미 강점: 보류된 30일 시나리오 + 결정적 평가 = Colas 2019·Agarwal·Mania가 권하는 '학습과 분리된 평가'. 단 평가 시나리오가 설정 선택·조기 종료·체크포인트 선택에 쓰이지 않았음을 명시해야 함(Mania의 튜닝/평가 문제 사례 분리, Qiu의 MATH500 사례가 반면교사).
- 권장 문구 예: "세 번의 독립 학습 모두 규칙 기준보다 5–9% 좋았다(개별 값 제시). 같은 출발점·같은 예산에서 각 1회 돌린 미조정 GRPO·GSPO보다도 높았으나, 기준선이 1회·미조정이므로 이는 이 설정에서의 예비 관찰이며 정책경사 방법 일반에 대한 우위 주장은 아니다."

### Gaps
- Patterson: 실행 수·튜닝 장 일부와 부록(마지막 약 17k자)은 판독 못함 — 체크리스트는 Section 7 흔한 오류 목록으로 대신함.
- Agarwal: 공식 보고 체크리스트는 판독 텍스트에서 찾지 못함(NeurIPS 2021 체크리스트의 오차막대 항목 언급만 확인). rliable GitHub 저장소는 직접 열람하지 않음.
