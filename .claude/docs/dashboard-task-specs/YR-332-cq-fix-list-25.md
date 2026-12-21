# YR-332-cq 수정 목록 25 — 341, 342 반영, 참고문헌 게재처 수준 검토와 343, 344 반영 (343~345)

- 상위: [cq 명세](YR-332-cq-paper-strengthening.md) · 이전: [수정 목록 24](YR-332-cq-fix-list-24.md)
- 사용자 지시(2026-12-21): "341, 342 둘 다 반영해줘", "레퍼런스에 아카이브 논문은 .. 빼는게 맞는거 같은데,,", "각 레퍼런스 논문의 학회 티어가 준수한지,, 다 검토해서 알려줘"
- 앞선 질문 "레퍼런스에서 (https://doi.org/…) 저런거는 왜 있는거야 빼는게 맞지않아?"의 답: 학회 LaTeX 양식 부록 "How to write references"가 학술지, 단행본, 학술대회, 온라인 문서 네 형식 모두 끝에 `(https://doi.org/~~)`를 붙이게 한다. 그래서 그대로 둔다. 두 판 모두 36편 중 24편에 DOI가 있고, DOI 목록이 서로 같다.
- 질문 "영어 뒤에 - 로 이어서 줄바꿈을 표시하는데 이게 학회 권장이야?"(12/21)의 답: 양식 안내에 하이픈 규정은 없다. 줄 끝에서 낱말을 하이픈으로 나누는 것은 LaTeX의 기본 동작이고, 학회 공식 클래스(설정 변경 없음)로 만든 공식 예시 PDF도 "Engineer-", "Experi-"처럼 나눈다. 현재 영문판은 본문 118곳, 참고문헌 28곳이다. 시험 빌드에서 나눔을 끄면 0곳이 되지만 12쪽이 13쪽으로 늘고, 낱말 간격이 벌어진 줄(underfull)이 81에서 170으로 는다. 나눔을 줄이는 설정(\hyphenpenalty=1000)도 71곳으로 줄지만 13쪽이 된다. 그래서 그대로 둔다. 사람 이름이 나뉜 곳은 "Shin-oda" 한 곳이다.

## 341, 342 반영 결과 (12/21)

- 영문
  - 341 서론: "… with a dynamic-programming method and a rule set learned by Q-learning in simulation\cite{kim2003}."
  - 342 2.4절 결과 문단 끝: "Kim et al.\ likewise found SPT robust across truck arrival patterns\cite{kim2003}."
- 국문
  - 341 서론: "… 단순 규칙을 동적계획 방법, Q-러닝으로 학습한 규칙 집합과 함께 시뮬레이션으로 비교하였다[4]."
  - 342 2.4절 결과 문단 끝: "Kim 등[4]도 트럭 도착 양상이 달라도 SPT가 안정적으로 좋은 성능을 보였다고 보고하였다."
  - 제안문의 "트럭 배차에서 … 여러 도착 상황에서"는 '에서'가 겹쳐서 "트럭 도착 양상이 달라도"로 다듬었다. 영문 "across truck arrival patterns"와 뜻이 같다.
- 국문 쪽 맞춤
  - 서론 문단이 9줄에서 10줄로, 2.4절 문단이 6줄에서 8줄로 늘었다. 늘어난 3줄 때문에 표 3이 6쪽에 들어가지 못해 전체가 14쪽이 되었다.
  - 3.3절 문단("결정마다 가능한 작업–크레인 조합의 수가 바뀌며 …")은 마지막 줄이 네 글자("산한다.")뿐이었다. 이 문단의 글자 간격을 −0.30pt에서 −0.45pt로 바꿔 20줄을 19줄로 줄였다. 표 3이 6쪽에 남아 13쪽을 유지한다. 이 문단의 단어 간격은 1.43배에서 1.13배로 오히려 고르게 되었다. −0.40pt로는 줄이 줄어도 14쪽이었다.
- 검증
  - 영문: 12쪽, 넘침 0, underfull 81개(이전과 같음). 렌더링에서 두 문장을 확인했다. 원본 묶음(20개 파일)을 따로 빌드한 결과가 저장소 PDF와 12쪽 모두 글자가 같다.
  - 국문: 스키마 검증 383→383 통과, Word 출력 13쪽, 1쪽 핵심어 위치 그대로, 가운뎃점 0, 새 인용 [4]가 위첨자이다. 문단 대조로 바뀐 곳은 두 문단뿐이다.
  - 국문 그림, 표 위치: 표 2(5쪽 194→224), 그림 4(6쪽 352→367), 표 3(6쪽 585→600)만 같은 쪽 안에서 내려갔다. 7~10쪽은 이전 판과 같다.

## 343~345 참고문헌 게재처 수준 검토 (12/21, 제안, 원고 미반영)

번호는 영문판 참고문헌 번호(국문판과 같음). 색인은 학술지 기준(SCIE·SSCI는 Web of Science 정식 색인, ESCI는 신흥 색인, KCI는 한국 학술지 색인)이다. 영향력 지수는 연도마다 바뀌어 적지 않았다.

| 수준 | 번호와 게재처 | 판단 |
|---|---|---|
| 분야 최상위 (12편) | [4] Int. J. Production Economics, [8] IEEE Trans. Evolutionary Computation, [11][19][36] Transportation Research Part E, [9] NeurIPS, [12][13][33] ICLR, [30][34] J. Machine Learning Research, [31] Nature Machine Intelligence | 문제 없음 |
| 정식 국제 학술지, 분야 표준 (8편) | [1] OR Spectrum, [5] Naval Research Logistics Quarterly(SPT 원전, 1956), [7] Applied Sciences(SCIE, MDPI), [20] Eur. J. Transport and Infrastructure Research(SSCI), [28] J. Marine Science and Engineering(SCIE, MDPI), [29] Natural Computing(SCIE, 진화 전략 입문 대표 문헌), [32] J. Scheduling(SCIE), [35] Winter Simulation Conference(시뮬레이션 분야 대표 학회) | 문제 없음. [7]은 야드크레인 배차 정책을 시뮬레이션으로 최적화한 가장 가까운 선행연구라 꼭 필요하다 |
| 국내 KCI 등재지 (3편) | [6][21][22] 한국항해항만학회지 | 학회 규정이 국내 논문 1편 이상을 요구하므로 필요하다 |
| 약한 편 (3편) | [18] Int. J. Marine Engineering Innovation and Research(인도네시아 국내 인증지, SCIE·Scopus 아님), [23] Cogent Business & Management(ESCI·Scopus, 경영학 오픈액세스), [24] Maritime Transport Research(ESCI·Scopus, 2020 창간 오픈액세스) | [23][24]는 설정값 근거로 쓰기에 무리가 없다. [18]이 가장 약하다(344) |
| 아카이브 프리프린트, 심사 없음 (4편) | [10] PPO, [14] Salimans 등 진화 전략, [15] DeepSeekMath(GRPO 원전), [16] GSPO | 343 |
| 공공 자료와 통계 (6편) | [2] 국토교통부 고시, [3] 한국해양수산개발원 보고서, [17] 터미널 장비 현황, [25] 부산항만공사 통계, [26][27] 세계은행 | 비용과 설정값의 출처라 등급 대상이 아니다. 발행 기관이 공식 기관이라 적절하다 |

- **343 (아카이브 4편, 권장: 빼지 말고 유지, GRPO에만 심사본 추가)** — 12/21 반영(아래 반영 결과)
  - 네 편은 우리가 쓰거나 비교한 방법의 원 출처다. PPO는 Wang 등과 우리 이전 정책의 학습법, Salimans 등은 본 연구 진화 전략의 바탕, GRPO와 GSPO는 비교 대상이다. 빼면 방법 이름만 남고 출처가 사라져, 심사에서 아카이브 인용보다 더 큰 지적을 받는다.
  - 12/21 기준 PPO와 Salimans 등은 학회나 학술지에 실린 판이 없다. GSPO도 학회 게재를 확인하지 못했다(arXiv 2507.18071, 게재처 표기 없음).
  - GRPO는 같은 팀의 DeepSeek-R1 논문이 심사를 거쳐 Nature에 실렸다(Nature 645, 633–638, 2025, DOI 10.1038/s41586-025-09422-z). 이 논문은 GRPO를 학습법으로 쓰고 설명한다. 영문 "\cite{shao2024}" 두 곳(서론, 3.5절)을 원전과 심사본을 함께 드는 인용으로 바꾸고 국문도 같게 하는 안이다. 넣기 전에 DOI 등록처와 원문으로 서지와 GRPO 설명 위치를 확인한다.
  - 진화 전략 쪽은 심사를 거친 문헌([29] Natural Computing, [30] JMLR, [31] Nature Machine Intelligence)이 이미 함께 인용되어 있다.
- **344 ([18] 교체 검토, 권장)** — 12/21 Petering과 Murty(2009)로 교체(아래 반영 결과): [18]은 "블록 길이 24베이를 가정했다"의 근거로만 쓴다(2.1절). 먼저 [1] Lee와 Kim(OR Spectrum)과 [27] 세계은행 안내서 원문에서 블록 길이(베이 수) 근거를 찾는다. 있으면 [18]을 그 문헌으로 바꾸고, 없으면 지금처럼 둔다. 바꾸면 참고문헌이 35편이 되고 번호가 당겨진다.
- **345 ([13] 연결 주소, 선택)**: [13]은 지면에 ICLR 2019로 나오지만 제목 링크가 arXiv 주소다. 링크를 ICLR 공개 심사 페이지(OpenReview)로 바꾼다. 지면 글자는 그대로다. [33] Adam은 ICLR 2015에 공식 논문집 페이지가 없어 arXiv 링크가 표준이므로 둔다.
- 근거(공개 서지 검색, 12/21): GSPO arXiv 2507.18071 게재처 없음, DeepSeek-R1 Nature DOI 10.1038/s41586-025-09422-z, EJTIR SSCI(Transportation), Maritime Transport Research ESCI·Scopus·DOAJ, Cogent Business & Management ESCI·Scopus, IJMEIR Sinta-2(Scopus 확인 안 됨).

## 343, 344 반영 결과 (12/21, 사용자 지시 "GRPO 심사본 추가랑 Shinoda 문헌 교체 반영해줘")

- 343: Guo 등, "DeepSeek-R1 Incentivizes Reasoning in LLMs through Reinforcement Learning," *Nature* 645(8081), 633–638, 2025를 [16]으로 넣었다. Crossref로 서지를 확인했고, 원문(공개)에 Methods 'GRPO' 절이 있어 GRPO의 그룹 표본과 목적함수를 설명하는 것을 확인했다. 인용은 서론 "두 방법[15][16][17]"과 3.5절 GRPO 문장 "[15][16]" 두 곳이다. 아카이브 4편은 그대로 둔다.
- 344: [18] Shinoda 등을 Petering과 Murty, "Effect of Block Length and Yard Crane Deployment Systems on Overall Performance at a Seaport Container Transshipment Terminal," *Computers & Operations Research* 36(5), 1711–1725, 2009로 바꿨다. 저자 공개본에서 확인한 근거: 블록은 길이 방향 20ft 단위(slot)로 나누고(우리 모형의 베이와 같은 단위), 수평형(parallel) 배치에서 작은 터미널 168~14, 큰 터미널 360~18 slot의 블록 길이를 비교했으며 두 목록 모두 24가 들어 있다. Crossref로 서지를 확인했다.
  - 영문 2.1절: "We assumed a block length of 24 bays, one of the lengths that Petering and Murty compared for parallel layouts\cite{petering2009}."
  - 국문 2.1절: "블록 길이는 Petering과 Murty[19]가 수평형 배치에서 비교한 길이 중 하나인 24베이로 가정하였다."
- 번호: Guo 등이 [16]에 들어가 GSPO 이후가 하나씩 밀리고(GSPO [17], 장비 현황 [18], Petering과 Murty [19]), [20] 이후는 그대로다. 참고문헌 37편. 국문 Word는 본문과 표, 참고문헌의 인용 번호 47곳을 다시 매기고, 두 항목의 DOI 링크 관계를 새로 넣었다(Shinoda 링크는 지움).
- 영문 이름 나눔 방지: "Peter-ing"으로 나뉘어 `\hyphenation`에 Petering, Murty를 더했다.
- 쪽수: 영문판은 13쪽이 되었다(마지막 쪽에 참고문헌 약 10줄). 원인은 참고문헌 두 항목 증가(약 7줄)와 2.1절 문장(1줄)이다. 시험한 방법: 문장을 더 짧게, 참고문헌 항목의 단 나눔 허용(`\interlinepenalty` 등 0), 짧은 끝줄 문단 13곳에 `\looseness=-1` — 모두 13쪽이었다. 학회 양식에 쪽수 제한이 없고 사용자가 영문 쪽수를 정한 적이 없어(대화 기록 확인), 글꼴과 간격은 양식대로 두고 13쪽으로 한다. 국문판은 13쪽 그대로다.
- 검증
  - 영문: 13쪽, 넘침 0, 미정의 참조 0, underfull 79(이전 81). 원본 묶음(20개 파일) 단독 빌드가 저장소 PDF와 13쪽 모두 글자 일치.
  - 국문: 스키마 검증 383→384 통과(문단 +1은 새 참고문헌), Word 출력 13쪽, 1쪽 핵심어 그대로, 그림과 표 17개 위치가 이전 판과 같음, 가운뎃점 0. 고친 문단: 2.1절 6→7줄, 서론과 3.5절 줄 수 그대로, 단어 간격 최대 1.35배. 새 항목의 학술지 이름 기울임 확인.
  - 두 판 대조: 참고문헌 37편이 번호마다 같은 문헌이고, 본문 인용 54곳의 번호 집합과 첫 등장 순서(1~37)가 같다.
- 345는 승인 전이다. 사용자 질문 "이거는 왜 하려고하는거야?"에 이유를 답했다(지면에는 ICLR 2019로 나오지만 제목 링크가 아카이브로 열림). 12/21 "응 모두 반영해줘"로 승인되어 반영하였다([수정 목록 26](YR-332-cq-fix-list-26.md) 맨 아래).

