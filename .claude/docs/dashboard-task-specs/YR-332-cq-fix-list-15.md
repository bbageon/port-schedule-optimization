# YR-332-cq · 원고 수정 목록 15 — 트랜스포머를 쓴 이유와 설계 233~241 (2026-12-18, 제안)

- 상위: [[YR-332-cq]] · [수정 목록 14](YR-332-cq-fix-list-14.md)(230 초록 2차 안, 231·232). 상태 표기와 반영 규칙은 [목록 1](YR-332-cq-fix-list.md)을 따른다.
- 사용자 지시(12/18) "그러면 트랜스포머를 왜 적용하고, 어떻게 설계한것에 대한 내용이 초록에 녹아들고, 본문 내용에 포함이 되어야할꺼같은데?"
- 이 목록이 230 2차 안·231·232를 대신한다(233이 초록 3차 안, 236·239가 232를 넓힘). **원고는 고치지 않았다.**

## 근거 (코드와 원고 대조)

- 구조: [actor_critic.py](../../../src/yard_rl/v7/crane/actor_critic.py) `kind='transformer'`, 폭 32·헤드 4·층 2. 작업 노드와 크레인 노드를 두고, 가능한 작업–크레인 조합을 간선으로 둔다. 노드는 연결된 조합 임베딩의 평균에서 출발한다. 층마다 작업 간 셀프 어텐션, 그리고 크레인이 자기 조합과 자기 자신에 어텐션하는 크레인 어텐션(쿼리·키·값에 조합 임베딩을 더함)을 둔다. 각 어텐션 뒤에 잔차 연결·층 정규화·피드포워드가 온다. 점수 헤드는 작업·크레인·조합 임베딩을 이어 붙여 2층 신경망으로 점수를 낸다. 위치 인코딩은 없고 후보 수에 상한이 없다.
- 진화 전략은 가중치 39,521개(임베딩·어텐션 블록·점수 헤드, 가치 헤드 제외)를 변형한다([es_training.py](../../../scripts/v7/es_training.py)). 3.4절에 '39,521차원'이 이미 있다.
- 조합별 특징 10개([features.py](../../../src/yard_rl/v7/crane/features.py)): 본선 작업 여부, 처리 작업 여부, 트럭 누적 대기, 본선 여유시간, 빈 이동거리, 취급시간, 재조작, 처리 가능 후보 수, 트럭 대기열 길이, 반입 여부.
- 블록마다 크레인 2대(42대/21블록)가 함께 결정하므로 같은 작업이 두 크레인과 각각 조합된다([on_policy.py](../../../src/yard_rl/v7/crane/on_policy.py) 175행 부근).
- 출처: ReSched(Xiao·Zhang·Song·Cao, ICLR 2026)의 두 갈래 어텐션을 참고한 독립 구현([YR-332-av](YR-332-av-resched-ppo-diagnostic.md)). 원고는 이름도 인용도 없다.

## 이유를 쓸 때 지킬 선

- **트럭 대기열 길이는 이미 조합별 특징에 들어 있다.** 그러니 '어텐션이라야 대기열을 본다'라고 쓰지 않는다.
- 이유는 결정의 구조에서 댄다. (1) 조합 수가 결정마다 바뀌고 순서가 없다. (2) 한 조합의 우선순위가 다른 조합에 달려 있다. 예를 들어 같은 작업을 두 크레인 중 누가 맡을지, 그 크레인이 대신 할 다른 작업이 있는지가 그렇다.
- 진화 전략으로 단순 신경망과 트랜스포머를 비교한 실험은 없다. 그래서 '트랜스포머 덕분에 좋아졌다'라고 쓰지 않고, 238에서 비교하지 않았음을 밝힌다. 예전 PPO 진단(YR-332-av)의 구조 비교는 설정이 달라 원고 근거로 쓰지 않는다.

## 233 초록 3차 안 (12/18 논문체, 긍정형, 배경 세 문장=분야 일반 사실, 검증 설계, 트럭·본선 시간 수치, 결론 문장)

흐름: 배경 — 야드크레인이 외부 트럭 반출입과 본선 양적하를 모두 처리해 작업 순서가 두 시간을 함께 좌우한다(서론 1문단, [1] 야드 배치) → 두 시간이 비용으로 이어진다(트럭 대기료 [2], 용선료 [3]) → 실시간으로 내려지는 수많은 배차 결정의 효과가 대기열에서 수 시간 이상 얽혀 결정 단위 평가가 어렵다(문제의 일반적 성질, 결론의 전제) → 제안 → 방법의 핵심(일정 전체로 평가, 배경 셋째 문장에 대한 답) → 검증 설계 → 결과 → 강화학습과 비교(수치만 짧게) → 결론(이 문제에서 정책 단위 비교가 효과적 — 배경 셋째 문장과 짝, 원고 5장 결론과 4장 분석).

| 순서 | 역할 | 국문 | 영문 |
|---|---|---|---|
| 3-1 | 배경(야드크레인의 역할) | 컨테이너 터미널의 야드크레인은 외부 트럭과 본선 작업을 모두 처리하므로, 작업 순서가 트럭 턴타임과 본선 작업시간을 함께 좌우한다. | Yard cranes in container terminals serve external trucks and vessels, so their job order shapes truck turn and vessel handling times. |
| 3-2 | 배경(왜 중요한가) | 트럭 대기는 대기료로, 본선 지연은 용선료 부담으로 이어진다. | Truck waits incur waiting charges, and vessel delays incur charter costs. |
| 3-3 | 배경(무엇이 어려운가) | 실시간으로 내려지는 수많은 배차 결정은 효과가 대기열에서 수 시간 이상 얽혀 결정 단위로 평가하기 어렵다. | Dispatching makes many real-time decisions whose effects interact in queues for hours, so each is hard to judge. |
| 3-4 | 제안 | 본 논문은 작업–크레인 후보 간 관계를 어텐션으로 반영하는 트랜스포머 정책을 최단 처리시간 우선(SPT) 규칙 모방 학습으로 초기화하고 진화 전략으로 학습한다. | We propose a Transformer policy attending to job–crane candidates, initialized by imitating the shortest-processing-time (SPT) rule and trained by an evolution strategy. |
| 3-5 | 방법의 핵심 | 진화 전략은 무작위로 변형한 정책들을 일정 전체의 트럭·본선 시간 가중 합으로 비교한다. | The strategy compares randomly perturbed policies by whole-schedule weighted truck and vessel time. |
| 3-6 | 검증 설계 | 성능 검증을 위해 국내 터미널의 혼잡 시간대와 물량을 반영한 합성 시나리오를 구성해 고전 규칙·강화학습과 비교하였다. | We compared the method with classical rules and reinforcement learning on synthetic scenarios reflecting peak hours and volumes at Korean terminals. |
| 3-7 | 결과 | 평가 시나리오 7개 평균으로 제안 방법은 고전 규칙 중 최선인 SPT보다 본선 작업시간을 1.25시간 늘리면서 트럭 턴타임을 11.2분 단축하여 가중 합을 6.07% 줄였다. | Over seven test scenarios, it raised vessel time by 1.25 h and cut truck time by 11.2 min on average versus SPT, the best rule, lowering weighted time by 6.07%. |
| 3-8 | 강화학습과 비교 | 같은 조건의 시나리오 3개에서 강화학습 GRPO·GSPO는 최대 1.49%, 진화 전략은 5.31~6.05%를 줄였다. | In three scenarios under equal conditions, reinforcement learning (GRPO, GSPO) saved at most 1.49%, and the evolution strategy 5.31–6.05%. |
| 3-9 | 결론 | 이는 결정 단위 평가가 어려운 이 문제에서 정책 단위 비교가 효과적임을 보여 준다. | Policy-level comparison thus suited this problem. |

- 사용자 의견(12/18) "본 논문에서는 결정마다 수가 바뀌는 … 진화 전략으로 개선한다. 이거너무 논문 문체같지않은데?" — 첫 3차 안의 3-3은 서술어 셋이 이어지고(보는·초기화해·개선한다) 꾸밈말이 세 겹이며 구어(함께 보는, 수가 바뀌는)가 섞였다. 지금은 "본 논문에서는 …을 …으로 초기화하고 …으로 학습한다" 형식이다. 다른 문장도 고쳤다: 몇 시간 뒤→수 시간 후, 쓰지 않은→사용하지 않은, 가장 좋은→최선인, 먼저 처리해→우선 처리하여, beat→outperformed, served trucks first→prioritized trucks, however many there are→a variable set of.
- 사용자 의견(12/18) "강화학습은 결정별 기여를 평가하기 어렵다. 근데 갑자기 왜 강화학습이 나오는지 맥락이 없는데?" — 규칙의 한계 바로 뒤에 강화학습이 설명 없이 나왔다. 3-2에서 강화학습을 '상태에 따른 순서를 학습하는' 방법으로 소개해, 규칙의 한계 → 그 대안 → 대안의 한계로 잇는다. (이 안은 아래 "강화학습이 갑자기 초록에 나오는게 맞냐" 의견으로 바뀌었다.)
- 1쪽에 맞추느라 택하지 않은 안: 3-2를 두 문장("…고려하지 않는다. 상태에 따라 순서를 바꾸는 정책은 강화학습으로 학습할 수 있으나 …")으로 나누면 국문 605~612자로 1쪽을 넘는다. 3-3을 두 문장으로 나누는 안도 같은 이유로 택하지 않았다. 그 대신 3-4의 '가중 합이 감소하는 방향으로 갱신'을 '가중 합으로 비교'로 줄였다.
- 사용자 의견(12/18) "시뮬레이션해 트럭 턴타임과 본선 작업시간의 가중 합으로 비교하므로 결정별 기여 평가가 필요 없다. 이런 부정형 문장은 안쓰면 좋겠어" — 3-4를 무엇을 하는지로 썼다: '일정 전체의 트럭 턴타임과 본선 작업시간의 가중 합으로 정책을 평가한다' / 'scores each by the weighted truck and vessel time of whole schedules'. 3-5의 '학습에 사용하지 않은 시나리오'는 '학습과 분리한 평가 시나리오'로, 3-2의 '고려하지 않으며'도 '대기열 상태와 무관한 고정 순서를 따르며' / 'keep a fixed order regardless of queues'로 바꿨다(영문은 'unseen in training'→'unseen'으로 자리 확보). 본문 제안 238·240의 부정형도 긍정형으로 바꿨다(비교하지 않았다→검증 범위 밖이다, 순서가 없다→순서와 무관한 집합이다, has no natural order→is unordered).
- 사용자 의견(12/18) "학습에 사용하지 않은 시나리오 7개 보다는 합성데이터를 구성해서 고전규칙과 제안방법을 비교하여 평균 6.07 퍼를 줄였다. 여기서 합성데이터에 대한 요약이 등장하는게 좋아보여" — 3-5를 '국내 터미널의 혼잡 시간대와 물량을 반영해 구성한 합성 평가 시나리오 7개에서 제안 방법은 고전 규칙 7개 중 최선인 SPT보다 가중 합을 평균 6.07% 줄였다'로. 근거: 2.2절(시나리오마다 30일, 트럭 방문·선박 작업·처음 야드 재고 생성, 시간대 첨두는 관측 혼잡 시간대, 하루 3,500~15,000회 다섯 단계 중 3,500·5,000은 관측 수준·나머지는 혼잡한 날 시험), 2.4절(규칙 7개는 개발 시나리오에서 비교). 자리를 내려고 3-3 '가변 개수의'와 3-5의 '30일'을 빼고, 3-6 '물량이 많은 날에 컸고 관측된 물량에서는 작았다'→'물량이 많을수록 컸다'(표 7의 −0.11→−2.75→−4.36→−9.53→−13.41%). 영문은 'reflecting peak hours and volumes at Korean terminals', 'savings grew with volume'. 1쪽 맞춤 중 영문 첫 안(1,123자)은 11줄·13쪽이 되어 줄였다. 전부 담는 한 문장 안(국문 630~657자)은 1쪽을 넘는다.
- 사용자 의견(12/18) "내 말은 강화학습이 갑자기 초록에 나오는게 맞냐는말이야" — 강화학습은 초록에 남기되 문제 제기에서는 뺀다. 이 논문의 주제는 진화 전략이고, 강화학습은 기여 2(같은 조건의 GRPO·GSPO 비교)로만 등장한다. 그래서 3-2는 문제의 성질(효과가 수 시간 후에 나타나 결정별 평가가 어렵다, 원고 1장 "Credit assignment to individual decisions is difficult in this problem")만 말하고, 3-4의 "정책을 평가한다"가 그 답이 된다. 3-7에서 강화학습을 "선택한 결정의 확률을 조정하는" 방법으로 처음 소개해 3-4의 정책 단위 평가와 대비한다. GRPO·GSPO도 일정의 최종 비용만 쓰므로(원고 4장 "like the evolution strategy, use only the final cost") "결정별 비용을 쓴다"라고는 쓰지 않는다. 강화학습을 초록에서 아예 빼는 안은 기여 2(진화 전략을 택한 실험 근거)가 초록에서 사라져 택하지 않았다. (이후 강화학습은 아래 의견에 따라 3-5 검증 설계 문장에서 비교 방법으로 처음 나온다.)
- (이전 안) 길이: 국문 578자, 영문 1,095자. 국문 원고 사본에 넣어 Word로 출력해 보니 국문 11줄·영문 10줄이었고, 핵심어까지 1쪽에 들어가 전체 12쪽이 유지되었다(영문 첫 안 1,106자는 "strategy." 한 단어가 11줄째로 넘어가 13쪽 → 3-7을 "adjust chosen-action probabilities", "versus"로 줄임). 3-3의 "가변 개수의"는 넣으면 585자라 1쪽 경계여서 넣지 않았다. 숫자는 2차 안과 같다.
- 사용자 의견(12/18) "작업 순서는 흔히 최단 처리시간 우선(SPT) 등 우선순위 규칙으로 정한다. 아 이거는.. 우리 추측이라 넣으면 안되고,, 우리 논문에서는 합성데이터를 구성하였고,, 해당 데이터를 통해 고전규칙과 제안하는 방법을 비교한다. 제안하는 방법의 성능 검증을 위해 다른 방법론을 비교한다 이런식으로 써줘야할꺼같은데..?" — 현장이 SPT를 흔히 쓴다는 근거가 없으므로 뺀다. 3-1은 모델 안의 사실(작업 순서에 따라 트럭 턴타임과 본선 작업시간이 달라진다)만, 3-2는 문제의 성질만 쓴다. SPT는 3-3의 초기화에서 처음 풀어 쓰고, 3-5에 검증 설계 문장("성능 검증을 위해 … 합성 시나리오를 구성하고, 제안 방법을 고전 배차 규칙 및 강화학습과 비교하였다")을 새로 둔다. 강화학습은 비교 방법으로 3-5에서 처음 나온다. 규칙의 한계("대기열 상태와 무관한 고정 순서")는 앞 문장의 규칙이 빠져 함께 뺐고(원고 4장에 있음), 1쪽 맞춤으로 3-8의 "선택한 결정의 확률을 조정하는"도 뺐다.
- (이전 안) 길이: 국문 583자, 영문 1,090자. 국문 원고 사본 Word 출력에서 국문 11줄·영문 10줄, 핵심어까지 1쪽, 전체 12쪽 유지. 영문은 1,109~1,120자 안이 11줄·13쪽이라 "Decisions take effect hours later, so each is hard to evaluate", "It prioritized trucks facing long queues", "reinforcement learning (GRPO and GSPO)"로 줄였다. 숫자는 2차 안과 같다.
- 사용자 의견(12/18) "초록에 통합 감소율은 이렇게 되고, 트럭 감소율은 얼마 본선 감소율은 얼마 였다. 학습 정책은 트럭 대기열이 길 때 트럭을 우선 처리하여 본선 시간을 늘리는 대신 트럭 시간을 줄였으며 --> 이렇게 되면 정책이 희생시켰다라는 표현이 되보이니까,, 약간 본선을 이정도 수치를 늘리면서 트럭은 해당 수치만큼 감소시키는 효과성을 검증하였다. 이렇게 하면 될꺼같은데?" — 3-6을 "평가 시나리오 7개 평균으로 … SPT보다 본선 작업시간을 1.25시간 늘리면서 트럭 턴타임을 11.2분 단축하여 가중 합을 6.07% 줄였다"로, 3-7은 행동만("대기열이 길 때 트럭을 우선 처리했고, 효과는 물량이 많을수록 컸다"). 맞바꿈으로 읽히는 '대신'을 뺐다.
- 수치 근거([es-manuscript-numbers.json](../../../docs/paper/v7/es-manuscript-numbers.json)): 시나리오별 ES−SPT 차이 — 트럭(분/방문) A −11.23·B −10.34·C −14.72(`months_abc` es−spt), D −10.88(`month_d_12804801.truck_min_main`), E −10.91·F −10.55·G −9.52(`months_efg.*.es_main`, 상한 적용 값으로 6.07%와 같은 기준); 본선(시간/척) +0.96·+0.87·+2.46·+1.19·+1.91·+0.55·+0.81. 7개 모두 트럭은 줄고 본선은 늘었다. 평균 트럭 −11.16분, 본선 +1.2497시간. 퍼센트는 D~G의 SPT 기준값이 수치 파일에 없어 분·시간으로 쓴다(A~C만 보면 트럭 −9.6~−15.0%, 본선 +2.9~+7.8%).
- (이전 안) 길이: 국문 584자, 영문 1,088자. 국문 원고 사본 Word 출력에서 국문 11줄·영문 10줄, 핵심어까지 1쪽, 전체 12쪽 유지. 맞추느라 "고전 배차 규칙"→"고전 규칙", "나타나므로"→"나타나", 영문 "The evolution strategy runs"→"This strategy runs", "by whole-schedule weighted truck and vessel time", "(GRPO, GSPO)", "trucks in long queues". 첫 안(국문 595자·영문 1,114자)은 국 12줄·영 11줄·13쪽.
- 사용자 의견(12/18) "갑자기 내용이 나오니까 전체적인 배경을 설명하는 핵심적인 내용이 초록 맨앞에 들어가야할꺼같은데,," — 첫 두 문장을 서론의 배경으로 바꿨다. 3-1은 서론 첫 문단(수평형 야드에서 트럭 반출입과 본선 양적하가 크레인 처리 능력을 공유하고, 트럭을 먼저 처리하면 트럭 대기는 줄지만 안벽으로 보낼 컨테이너가 늦어질 수 있다 [1])을 줄인 상충관계, 3-2는 '배차 결정'을 '크레인이 다음 작업을 고르는' 결정으로 풀어 쓴 뒤 그 성질을 쓴다. 그래서 3-6의 '본선을 늘리면서 트럭을 단축'이 맨 앞 상충관계에 대한 답으로 읽힌다. 제목에 '컨테이너 터미널'이 없어 3-1에 넣었다.
- (이전 안) 길이: 국문 584자, 영문 1,104자. 국문 원고 사본 Word 출력에서 국문 11줄·영문 10줄, 핵심어까지 1쪽, 전체 12쪽 유지. 자리를 내느라 3-7의 '효과는 물량이 많을수록 컸다 / savings grew with volume'을 뺐고(표 7은 본문에 그대로), 3-4를 '일정 전체의 트럭·본선 시간 가중 합으로 평가한다 / scores … by the weighted truck and vessel time of whole schedules'로, 영문 3-5를 'We validated the method against … on synthetic scenarios built to reflect …'로 줄였다. 첫 안(국문 609자·영문 1,196자)은 넘쳤다. 국문 '두 시간 가중 합'은 '2시간'으로 읽혀 쓰지 않는다.
- 사용자 질문(12/18) "… 이 내용이 우리 연구와 논문의 내용에 적합한 배경이야?" — 판단: 3-1(상충관계)은 시뮬레이터 설정·학습 목표·결과·기여 3과 맞는다. 옛 3-2('효과가 수 시간 후에 나타나')는 4장 분석(일정 하나에 결정이 많고 한 결정의 영향이 오래 퍼져 결정별 기여를 가리기 어렵다)보다 약했다. 배경과 제안 사이에 '왜 규칙 대신 학습 정책인가'(규칙은 대기열과 무관한 고정 순서, 서론 3문단)가 빠져 있었다. 사용자 지시 "그럼 제안한 세 문장으로 1쪽 맞춰서 다시 보여줘"에 따라 3-1~3-3을 세 문장으로 바꿨다.
- 근거: '3일에 약 24,000번'은 서론('A three-day schedule involves about 24,000 crane decisions'), '한 결정의 영향이 대개 하루 넘게'는 수치 파일 `single_decision_ripple`(결정 247쌍, 바뀐 트럭 중앙값 383대, 마지막 변화 중앙값 32.14시간)이다. 중앙값이라 '각 결정'이 아니라 '대개'로 쓴다. 서론 3문단의 '흔히 … 단순 규칙이 쓰이며 [4]'는 Kim 등(2003)이 규칙들을 시뮬레이션으로 비교한 논문이라, 현장 사용까지 받쳐 주는지 원문 확인이 필요하다(미확인).
- (이전 안) 길이: 국문 586자, 영문 1,097자. 국문 원고 사본 Word 출력에서 국문 11줄·영문 10줄, 핵심어까지 1쪽, 전체 12쪽 유지. 자리를 내느라 결과 뒤의 행동 구절('대기열이 길 때 트럭을 우선 처리하였다')을 뺐고(3-2의 규칙 한계와 3-4의 어텐션 정책이 대신 받음, 행동 분석은 본문에 그대로), 3-2는 '대기열 길이나 본선 긴급도와'→'대기열과', 3-8은 '같은 초기 정책과 학습량에서'→'같은 조건에서', 3-6은 '구성하고,'→'구성해', 영문 3-7 'the best rule'. 첫 안(국문 634자·영문 1,187자)은 넘쳤다.
- 사용자 의견(12/18) "이거 좀 이상하다 검토해서 다시 작성해서 배경을 쓰라니까 … 자꾸 우리 연구에서 사용한 정책을 쓰노" — 앞 안의 세 문장은 배경이 아니라 우리 연구 내용이었다: '트럭을 먼저 처리하면 트럭은 줄고 본선은 늘 수 있다'는 학습 정책의 행동, '고전 배차 규칙'은 비교 기준, '3일에 약 24,000번'·'하루 넘게'는 시뮬레이터 측정값. 배경을 분야 일반 사실로 다시 썼다: 3-1 야드크레인의 역할(외부 트럭 반출입과 본선 양적하를 모두 처리 → 작업 순서가 트럭 턴타임과 본선 작업시간을 함께 좌우), 3-2 왜 중요한가(트럭 대기료 [2], 용선료 [3] — 서론 2문단의 가중 비용 근거와 같음), 3-3 무엇이 어려운가(효과가 대기열을 통해 수 시간 이상 이어져 결정 단위 평가가 어렵다 — 숫자 없이 일반 성질로). 이 원칙을 작성 하네스에 등록했다.
- (이전 안) 길이: 국문 582자, 영문 1,079자. 국문 원고 사본 Word 출력에서 국문 11줄·영문 10줄, 핵심어까지 1쪽, 전체 12쪽 유지. 3-1 '함께'의 반복을 '모두 처리하므로'로, 3-3 '거쳐 … 걸쳐'를 '통해 … 이어지므로'로 다듬었다. 3-4 이하는 앞 안과 같다.
- 사용자 의견(12/18) "같은 조건에서 강화학습 GRPO와 GSPO의 감소율은 … 이거보다는 지금 실험결과에 대한 결론을 쓰는게 초록에 더 알맞지 않나?" — 끝을 결론 문장 3-9 "이는 결정 단위 평가가 어려운 이 문제에서 정책 단위 비교가 효과적임을 보여 준다" / "Policy-level comparison thus suited this problem"으로 맺었다. 강화학습 결과를 통째로 빼면 3-6의 '강화학습과 비교하였다'가 결과 없이 남고 기여 2(같은 조건의 최적화 비교)가 초록에서 사라지므로 3-8로 짧게 남겼다("같은 조건의 시나리오 3개에서 강화학습 GRPO와 GSPO는 최대 1.49%, 진화 전략은 5.31~6.05%를 줄였다" — 같은 조건 비교는 ES†라 5.31~6.05%). 결론은 원고 5장('The comparison of optimizers holds for this problem and budget')에 맞춰 '이 문제'로 한정하고, 근거는 4장 분석(진화 전략은 정책 전체를 비교해 작은 신호가 쌓인다)이다. 원고 5장의 '절감은 붐비는 날에 몰렸고 관측 수준 물량에서는 작았다'는 1쪽 제약으로 넣지 못했다.
- (이전 안) 길이: 국문 587자, 영문 1,095자. 국문 원고 사본 Word 출력에서 국문 11줄·영문 10줄, 핵심어까지 1쪽, 전체 12쪽 유지. 자리를 내느라 3-2를 '트럭 대기는 대기료로, 본선 작업시간은 용선료 부담으로 이어진다', 3-5를 '진화 전략은 무작위로 변형한 정책들을 일정 전체의 트럭·본선 시간 가중 합으로 비교한다'로 줄이고 3-6의 '제안 방법을'을 뺐다. 첫 안(국문 600자·영문 1,139자)과 영문 1,109자 안은 넘쳤다.
- 사용자 의견(12/18) "아 근데 저렇게 결론을 낼꺼면 컨테이너 터미널 환경은 실시간 환경에 결정이 많아서 무언가가 힘들다라는 내용을 서술해야해" — 결론('결정 단위 평가가 어려운 이 문제에서 정책 단위 비교가 효과적')의 전제가 배경에 있어야 한다. 3-3을 "실시간으로 내려지는 수많은 배차 결정은 효과가 대기열에서 수 시간 이상 얽혀 결정 단위로 평가하기 어렵다" / "Dispatching makes many real-time decisions whose effects interact in queues for hours, so each is hard to judge"로 바꿨다. 배경 원칙대로 시뮬레이터 수치(3일에 약 24,000번 등)는 쓰지 않았다(근거: 서론 신용 할당 문단의 '몇 시간에서 며칠', 외부 도착 변동 [12]).
- 길이: 국문 586자, 영문 1,089자. 국문 원고 사본 Word 출력에서 국문 11줄·영문 10줄, 핵심어까지 1쪽, 전체 12쪽 유지. 자리를 내느라 3-1 '외부 트럭의 반출입과 본선 양적하를'→'외부 트럭과 본선 작업을', 3-2 '본선 작업시간은'→'본선 지연은', 3-6 '고전 규칙·강화학습과', 3-8 'GRPO·GSPO', 영문 3-1 'serve external trucks and vessels … truck turn and vessel handling times', 3-5 'by whole-schedule weighted truck and vessel time'. 첫 안(국문 591자·영문 1,114자)과 영문 1,102자 안은 넘쳤다.

## 본문 (국·영문 함께)

| 번호 | 위치 | 지금 | 제안 |
|---|---|---|---|
| 234 | 1장 관련 연구, Zhang·Wang 문장 뒤 | (없음) | Xiao 등은 작업 간 셀프 어텐션과 기계–작업 어텐션을 결합한 트랜스포머로 유연 잡숍 일정계획의 배차를 학습하였다 [ReSched]. / Xiao et al. learned flexible job-shop dispatching with a Transformer that combines self-attention among operations with attention from machines to operations\cite{xiao2026}. |
| 235 | 1장 연구 질문 | 신경망 정책을 초기화한 뒤 / initialize a neural policy | 트랜스포머 정책을 초기화한 뒤 / initialize a Transformer policy |
| 236 | 3.3절 제목 | 정책 신경망과 모방학습 / Policy Network and Imitation Learning | 트랜스포머 정책과 모방학습 / Transformer Policy and Imitation Learning |
| 237 | 그림 4 (a) 이름표 | 어텐션 신경망 f_θ / Attention network f_θ | 트랜스포머 f_θ / Transformer f_θ (국·영 원본, 국문 PNG·SVG) |
| 238 | 5장 결론 | 첫 문장 '신경망 배차 정책' / 'a neural dispatcher'. 둘째 문단에 구조 비교 없음 | '트랜스포머 배차 정책' / 'a Transformer dispatcher'. '최적화 방법의 비교는 … 한정된다' 뒤에 "신경망 구조의 기여는 이번 검증 범위 밖이다. / The contribution of the network architecture lies outside the tested range." |
| 239 | 참고문헌 | (없음) | X. Xiao, C. Zhang, W. Song, Z. Cao, "ReSched: Rethinking flexible job shop scheduling from a Transformer-based architecture with simplified states," ICLR 2026. 국문은 번호가 하나씩 밀린다. |
| 240 | 3.3절 본문 | "신경망은 대기·이동·취급 등 후보별 특징 10개를 32차원 임베딩으로 변환하고 헤드 4개의 어텐션 두 층으로 점수를 산출한다." / "The network scores ten features … two four-head attention layers." | 아래 문단 |
| 241 | 4장 결과, 일곱 시나리오 평균 −6.07% 문장 뒤 (초록 3-6의 본문 근거) | (없음. D의 트럭·본선 변화는 원고에 없음) | 일곱 시나리오 모두에서 트럭 턴타임은 줄고 본선 작업시간은 늘었으며, 평균으로 트럭 턴타임은 방문당 11.2분 줄고 본선 작업시간은 선박당 1.25시간 늘었다. / In all seven, truck time fell and vessel time rose; on average, truck time fell by 11.2 min per visit and vessel time rose by 1.25 h per call. 반영 때 평균 두 값을 수치 생성 스크립트([v7_es_manuscript_numbers.py](../../../scripts/paper/v7_es_manuscript_numbers.py))에 넣고, D의 값(−10.88분, +1.19시간)도 본문에 밝힌다. |

### 240 국문

결정마다 가능한 작업–크레인 조합의 수가 바뀌며, 조합은 순서와 무관한 집합이다. 또 한 조합의 우선순위는 다른 조합에 따라 달라진다. 블록의 크레인 두 대 중 누가 같은 작업을 맡을지, 그 크레인이 대신 처리할 작업이 있는지가 그 예이다. 따라서 크기가 다른 집합을 마스크로 받고, 위치 인코딩을 생략해 입력 순서와 무관한 점수를 내며, 어텐션으로 각 점수에 모든 조합을 반영하는 트랜스포머 인코더를 쓴다. 구조는 ReSched [n]를 따라 작업과 크레인을 노드로, 가능한 조합을 간선으로 둔다. 조합마다 트럭 대기시간, 본선 여유시간, 빈 이동거리, 취급시간, 트럭 대기열 길이 등 특징 10개를 32차원으로 임베딩하고, 각 노드는 연결된 조합 임베딩의 평균에서 출발한다. 두 층에서 작업 노드끼리 헤드 4개의 셀프 어텐션을 하고, 각 크레인은 조합 임베딩을 더한 쿼리·키·값으로 자기 조합과 자기 자신에 어텐션한다. 어텐션마다 잔차 연결, 층 정규화와 피드포워드 층이 뒤따른다. 점수 헤드는 조합의 작업·크레인·조합 임베딩을 이어 붙여 2층 신경망으로 f_θ(s,a)를 계산한다. 가중치 수(39,521개)는 3.4절에 있다.

### 240 영문

The set \(\mathcal F(s)\) changes size at every decision and is unordered, and the priority of a pair depends on the others, for example which of a block's two cranes should take a job and what else that crane could do. We therefore use a Transformer encoder, which accepts sets of any size through masking, omits positional encoding so that scores are independent of input order, and lets every score reflect all pairs through attention. Following ReSched\cite{xiao2026}, jobs and cranes are nodes and feasible pairs are edges. Each pair has ten features, such as truck waiting time, vessel slack, empty travel, handling time and truck queue length, embedded in 32 dimensions, and each node starts as the mean of its pair embeddings. Each of two layers applies four-head self-attention among jobs and lets each crane attend to its pairs and to itself, with the pair embedding added to the query, key and value; residual connections, layer normalization and a feed-forward layer follow each attention. A two-layer head maps the concatenated job, crane and pair embeddings to \(f_\theta(s,a)\).

## 반영할 때

- 233·238은 국문 Word 원고와 영문 LaTeX를 함께 고친다. 국문 초록은 1쪽에 핵심어까지 들어가는지 다시 확인한다.
- 240은 국문 약 20줄·영문 약 17줄(한 단의 3분의 1 남짓)이 늘어난다.
- 미리보기(12/18, 사본에 233~240을 모두 넣어 빌드): 영문 12쪽·줄 넘침 0, 단어 간격이 벌어진 줄 6곳 새로 생김. 국문 13쪽 — 3.3절 문단으로 그림·표가 밀려 7쪽 오른쪽 단 끝에 빈칸, 참고문헌 [35] 5줄이 13쪽으로. 지금 원고 12쪽 오른쪽 단에 약 14줄 여유가 있어 표·그림 자리를 옮겨 12쪽에 맞춘다. 국문 인용은 [12]로 넣고 뒤 번호를 민다. 두 판이 12쪽을 넘으면 늘어난 만큼을 다른 곳에서 줄일지 묻는다.
- 그림 4 (a)를 구조도(노드·간선 → 어텐션 2층 → 점수 헤드 → 탐욕적 선택)로 넓히는 안은 쪽수 부담이 커서 넣지 않았다. 필요하면 따로 제안한다.
