# YR-332-cq · 원고 수정 목록 13 — 표·그림 제목을 짧은 핵심 제목으로 216~229 (2026-12-18, 반영)

- 상위: [[YR-332-cq]] · [수정 목록 12](YR-332-cq-fix-list-12.md)(204~215, 반영 완료) · 표 2·설정표·그림 2 캡션의 이전 승인은 [목록 4](YR-332-cq-fix-list-4.md)(100~102). 상태 표기와 반영 규칙은 [목록 1](YR-332-cq-fix-list.md)을 따른다. · 다음 [수정 목록 14](YR-332-cq-fix-list-14.md)(230, 초록 다시 쓰기)
- 사용자 지시(12/18) 표 4 캡션을 보고 "이거는 왤케 기냐..? 표 제목 이랑 그림 제목은 직관적으로,, 일반적인 기술적 용어로 해서 핵심적인 제목으로 네이밍하는게 맞아보여 / 원고 검토해서 수정안 매핑해서 리스트업 해줘".
- 처음에는 원고를 고치지 않고 제안만 하였다. 사용자 지시(12/18) "응 전부 원고에 반영해줘"에 따라 216~229 전부를 국·영문 두 판에 반영하였다. 아래 '원고 반영 결과'.

## 점검 결과와 원칙

- 대상: 커밋 `e6b148b1` 원고의 그림 10개, 표 7개. 국문 Word 원고는 국문 캡션 아래에 영문 캡션 줄이 따로 있어 세 곳(국문 캡션, 국문 원고의 영문 줄, 영문 LaTeX)을 함께 보았다.
- 표 4는 제목 없이 설명 문장 다섯 개로 시작한다(국문 212자, 영문 67단어). 표 5·6·7, 그림 6~10도 제목 뒤에 시나리오 규모, 절차, 기호 풀이, 다른 그림 안내가 붙어 있다. 국문 캡션 17개는 모두 1,648자다.
- 원칙
  1. 제목은 '무엇을(어디서)' 한 줄로 쓴다. 시나리오 규모·절차·출처는 넣지 않는다.
  2. 제목 낱말을 맞춘다: 같은 시나리오에서 여러 정책·규칙의 값을 나란히 놓은 표는 '…에서의 ○○별 성능 / … performance', 학습 정책 − SPT는 'SPT 대비 변화 / changes from SPT', 검증 일정의 비용은 '검증 비용 / validation cost'.
  3. 표를 읽는 데 꼭 필요한 기호·기준만 표 아래 '주:'에 쓴다(표 3 주석과 같은 형식, 승인 100). 그림은 제목 뒤 한 문장 안에서 기호만 푼다.
  4. 본문·축 제목·그림 안 글자에 이미 있는 내용은 지운다. 캡션에만 있던 사실은 본문 해당 문장으로 옮긴다. 숫자는 바꾸지 않는다.

## 제안 (원고 순서)

| 번호 | 대상 | 제안 제목 (국 / 영) | 제목 뒤에 남길 것 | 옮기거나 지울 것 |
|---|---|---|---|---|
| — | 그림 1·표 1·그림 3 | 유지: 터미널 및 야드 블록 배치 / 시뮬레이션 설정 / 트럭 턴타임과 본선 작업시간의 측정 구간 | — | 이미 짧고 일반 용어다. |
| 216 | 그림 2 | 시간대별 트럭 진입과 본선 하역 계획 / Hourly truck entries and vessel handling plan | (a) 하루 방문 3,500·7,500·15,000회인 날, 음영은 국내 터미널에서 관측된 게이트 혼잡 시간대[21]. (b) 시나리오 A의 4일차. / (a) Days with 3,500, 7,500 and 15,000 visits; shading, congested gate hours observed at a Korean terminal [park2016]. (b) Day 4 of scenario A. | 세 문장을 패널 표시 둘로 줄인다. 지우는 정보는 없다. '선박'은 본문 용어 '본선'으로. |
| 217 | 표 2 | 개발 시나리오에서의 고전 배차 규칙별 성능 / Performance of classical dispatching rules on the development scenario | — | '7종'·'30일'은 2.4절 첫 문장에 있어 지운다. 영문이 숫자(30-day)로 시작하던 문제도 없어진다. |
| 218 | 그림 4 | 배차 정책과 진화 전략 학습 절차 / Dispatch policy and evolution-strategy training | — | '정책 학습 구조'는 무엇으로 학습하는지 드러나지 않는다. 3.4절이 "학습은 네 단계를 반복한다(그림 4)"로 이 그림을 가리킨다. (b) 패널 이름 '정책 학습 / Policy training'도 '진화 전략 학습 / Evolution-strategy training'으로 맞춘다. |
| 219 | 그림 5 | 세 정책 최적화 방법의 비교 / Comparison of the three policy optimization methods | — | '각 롤아웃의 최종 비용만 쓰는'은 그림 맨 위 공통 칸과 3.5절 첫 문장에 있다. 4.3절 제목과 같은 말이 된다. |
| 220 | 표 3 | 최적화 방법별 학습 설정 / Training settings by optimization method | 기존 '주:' 그대로 | 열이 ES†와 GRPO·GSPO다. '배차 정책의'는 어느 표에나 해당해 구별이 안 된다. |
| 221 | 그림 6 | 시나리오 구성과 시나리오별 평가 정책 / Scenarios and the policies evaluated on each | ×는 어떤 정책도 작업을 끝내지 못한 시나리오이다. / ×, no policy completed the workload. | '시간 순서로 놓은'은 행 순서와 왼쪽 단계 이름이, '재현 실험에서'는 왼쪽 막대가 보여 준다. 'SPT와 비교한'은 3.6절에 있다. |
| 222 | 그림 7 | 학습 세대별 검증 비용 / Validation cost by training generation | — | 'SPT 대비 … 변화율'은 세로축 제목, '두 검증 일정'은 4.1절, ES·†의 뜻은 표 3 주석과 3.5절에 있다. |
| 223 | 표 4 | 개발 시나리오에서의 정책별 성능 / Policy performance on the development scenario | 주: PPO의 괄호는 결정 단위 신용 할당 구간(이후 30분의 블록 비용, 1시간 할인 비용)이다. †는 표 3과 같다. / PPO labels give the per-decision credit window (block cost over the next 30 min, or one-hour discounting). \(\dagger\) as in Table 3. | 본문으로: 트럭 206,500회·본선 97척 → 4.2절 첫 문장 "개발 시나리오(…)에서", 공통 초기 정책이 SPT보다 비용이 0.68% 낮았다 → 4.3절 첫 문장 뒤. 지움: 재현 실행의 새 시드(3.6절), 공통 초기 정책의 구성(3.5절). |
| 224 | 표 5 | 시험 시나리오 A~C에서의 정책별 성능 / Policy performance on test scenarios A–C | 주: 트럭 턴타임이 짧은 날은 게이트 진입일 기준이다. / Days with shorter truck time are counted by gate-entry day. | 지움: 확률적 선택의 뜻(3.6절 첫 문단), 'ES 비용 변화율은 그림 8(a)'(4.2절 본문이 그림 8(a)를 가리킨다), 영문 'Paired results'. |
| 225 | 표 6 | 시나리오 E~G에서 학습 정책의 SPT 대비 변화 / Changes of the trained policy from SPT on scenarios E–G | 주: 사전 등록대로 트럭 시간은 24시간, 본선 시간은 72시간을 상한으로 두었다. 날짜 기준은 표 5와 같다. / Truck and vessel times are capped at 24 h and 72 h, as registered. Days are counted as in Table 5. | 본문으로(4.2절 E~G 문단): 트럭 576,000회·본선 293척은 첫 문장에, 상한 적용 범위(트럭은 어느 정책에서든 방문의 0.33% 이하, 본선은 G의 GRPO 한 척)는 "상한은 SPT에 유리" 문장 앞에. |
| 226 | 그림 8 | 일곱 시험 시나리오의 비용 변화와 손익분기 시간가치 / Cost change and break-even time weight on the seven held-out scenarios | 점선과 음영은 ES의 평균과 95% 신뢰구간, 세로선은 학습 가중치 67, 굵은 글자는 사전 등록 시나리오이다. / Dashed line and band, mean of ES and its 95% confidence interval; vertical line, training weight of 67; bold, pre-registered scenarios. | 지움: (a)(b) 패널 이름(그림 아래 축 제목), †(표 3), E~G 상한(4.5절 "E~G는 상한을 적용한 값"). 본문으로: 4.5절 "늘어난 본선 1분당 절약된 트럭 시간" 뒤에 이름 '(손익분기 시간가치)'를 붙인다. |
| 227 | 그림 9 | 갱신 방향별 검증 비용 / Validation cost along each update direction | 검은 점은 공통 초기 정책, 원은 16회 반복 뒤의 가중치이며 점선 구간은 평가하지 않았다. / Black dot, shared initial policy; circles, weights after 16 iterations; dotted segment, not evaluated. | 지움: 'SPT 대비 변화율'(세로축 제목), '그림 7과 같은 방식'(축 제목이 같다). |
| 228 | 그림 10 | 학습 정책의 배차 우선순위와 작업 유형별 시간 변화 / Dispatch priority of the trained policy and time change by job type | (a) 본선 작업과 트럭 작업을 함께 선택할 수 있었던 결정(개발 시나리오). (b), (c) 학습 정책 − SPT, 시나리오 A~C 합산. / (a) Decisions that offered both a vessel job and a truck job (development scenario). (b), (c) Trained policy minus SPT, scenarios A–C pooled. | 지움: '블록 대기 트럭 수별 본선 작업 선택 비율'(축 제목), '음수는 단축'(빼는 순서로 읽힌다). 본문으로: 양하와 적하를 모두 한 선박은 두 막대에 모두 들어간다 → 4.5절 (b)(c) 문장. |
| 229 | 표 7 | 일일 트럭 물량별 SPT 대비 변화(시나리오 A~C) / Changes from SPT by daily truck volume (scenarios A–C) | 주: 방문은 게이트 진입일, 본선은 예정 시작일로 나누고, 평균은 방문 또는 본선마다 같은 가중치를 둔다. / Visits are grouped by gate-entry day and calls by scheduled start day; means weight each visit or call equally. | 지움: '평가일 84일'(표 '일수' 열의 합), '학습 정책 − SPT'(제목의 'SPT 대비 변화'). 본문으로: '사후'를 4.5절 "표 7은 … 일일 트럭 물량별로 묶은 것이다" 문장에 넣는다. 제목의 '일일 트럭 물량'은 이 문장과 같은 말이다. |

## 효과

- 국문 캡션 17개가 1,648자에서 965자로 약 40% 줄어든다(제목 뒤 기호 풀이와 새 표 주석 포함, '그림 N.' 머리 포함). 가장 긴 표 4는 212자에서 제목 23자와 주석 67자가 된다.
- 본문으로 옮기는 문장은 다섯 곳(4.2절 둘, 4.3절, 4.5절 둘)이고 숫자는 그대로다. 쪽수는 거의 같다.

## 반영할 때

- 국문 Word 원고는 국문 캡션과 그 아래 영문 캡션 줄을 함께 고치고, 영문 LaTeX의 `\caption`과 같게 맞춘다.
- 표 주석은 표 3과 같은 '주:' 문단(국문)과 `\footnotesize` 주석(영문)으로 쓴다.
- 고친 뒤 본문이 표·그림을 부르는 문장("표 4는 …")과 제목이 같은 말을 쓰는지 대조한다.
- 그림 2 캡션은 승인 101의 내용을 줄인 것이라 정보는 그대로다. [논문 작성 하네스](../../rules/thesis-writing-harness.md)의 그림 2 문구도 함께 고친다.

## 원고 반영 결과 (12/18)

- 고친 곳: 캡션 14개(국문 캡션, 국문 원고의 영문 줄, 영문 `\caption`), 표 4~7 아래 주석 4개(국문 '주:' 문단은 표 3 주석을 본떠 만듦, 영문은 `\footnotesize` 주석), 본문 6문장(4.2절 둘, 4.3절, 4.5절 셋), 그림 4 (b) 패널 이름(국·영 원본 `figures/policy-learning.tex`, 국문 그림 PDF와 원고 속 PNG·SVG). 숫자는 바꾸지 않았다.
- 제안과 다르게 고친 곳
  - 표 2·4·5 국문 제목: '…에서의' → '…의'(개발 시나리오의 고전 배차 규칙별 성능 / 개발 시나리오의 정책별 성능 / 시험 시나리오 A~C의 정책별 성능). '-에서의'는 번역투이고, 표 2 제목은 '성/능' 사이에서 줄이 바뀌었다.
  - 표 7 영문 제목: 'daily truck volume' → 'daily truck demand'. 4.5절 영문 본문이 'daily truck demand'를 쓴다.
  - 그림 2 국문 풀이는 완결 문장으로 썼다: "(a) 세 선은 하루 방문 3,500·7,500·15,000회인 날이고, 음영은 국내 컨테이너 터미널에서 관측된 게이트 혼잡 시간대이다 [21]. (b) 시나리오 A의 4일차이다."
  - 표 7 주석은 '집단 안의 방문 또는 본선마다'로 원래 캡션의 '집단 안'을 살렸다.
- 본문으로 옮긴 문장(국/영)
  - 4.2절: "개발 시나리오(트럭 206,500회, 본선 97척)에서" / "(206,500 truck visits and 97 vessel calls)", "E~G(트럭 576,000회, 본선 293척)에서도" / "(576,000 truck visits and 293 vessel calls)", 그 뒤에 "트럭 상한은 어느 정책에서든 방문의 0.33% 이하에, 본선 상한은 시나리오 G에서 GRPO의 한 척에만 적용되었다."
  - 4.3절 첫 문장 뒤: "공통 초기 정책 자체는 개발 시나리오에서 SPT보다 비용이 0.68% 낮았다." / "The shared initial policy itself cost 0.68% less than SPT on the development scenario."
  - 4.5절: "양하와 적하를 모두 한 선박은 그림 10(c)의 두 막대에 모두 포함하였다.", "표 7은 … 사후에 묶은 것이다" / "In a post hoc analysis, Table 7 …", "늘어난 본선 1분당 절약된 트럭 시간(손익분기 시간가치)은 208~585분이었다" / "the break-even time weight, the truck-minutes saved per added vessel-minute, was 208–585".
- 국문 배치: 캡션이 줄면서 단 끝 빈칸이 생겨 감싸는 표 세 개의 자리를 옮겼다(내용 순서와 번호는 그대로).
  - 표 7: 4.5절 "표 7은" 문단 앞으로. 10쪽 오른쪽 단 아래 빈칸이 없어졌다.
  - 표 3: 3.6절 "중단 조건" 문단 앞으로. 6쪽 오른쪽 단 아래 빈칸이 없어졌다.
  - 표 2: 3.2절 제목 앞으로. 4쪽 오른쪽 단 아래 빈칸(직전 판에도 있었음)이 없어졌다.
- 검증
  - 영문: 새로 빌드 12쪽, 넘침 0, 정의되지 않은 참조 0, underfull 경고는 직전 판과 같은 곳뿐. 원본 묶음(20개 파일)만 풀어 빌드한 결과가 저장소 PDF와 글자 단위로 같았다.
  - 국문: 스키마 검증 통과(문단 382→386, 늘어난 넷은 표 주석), Word 출력 12쪽(14→12). 모든 쪽에서 단 끝 빈칸이 없음을 쪽 이미지로 확인했다.
  - 옛 캡션 문구(재현 실행의 새 시드, 시간 순서로 놓은, 그림 7과 같은 방식, 음수는 단축, 30일 성능 비교, Paired results, Post hoc breakdown 등) 0건, 새 제목·주석·본문 문장 각 1건.
- 결과: 국문 캡션 17개와 새 주석 4개를 합쳐 1,648자 → 983자(캡션 759자, 주석 224자).
