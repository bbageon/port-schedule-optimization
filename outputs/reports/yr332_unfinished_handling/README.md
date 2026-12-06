# 못 끝낸 작업은 어떻게 다뤄야 하나 — 문헌 조사와 cr 세 달 재해석 (YR-332-cx)

- 2026-12-07 사용자 질문: "지금 세 달 실험할 때 못 끝낸 작업들은 어떻게 처리하는 게 맞는 건지 조사해서 알려줘".
- **사후 분석이며 보고용이다.** cr의 사전등록 판정(재현 실패)은 바꾸지 않는다. 아래 권장 규약은 다음 평가([[YR-332-cw]])의 사전등록 개정안이며, 사용자 승인을 기다린다.
- [재해석 코드](../../../scripts/v7/unfinished_handling_reanalysis.py) · [재해석 수치](reanalysis.json)

## 결론

지금 방식은 두 군데가 문헌과 어긋난다.

1. **잘린 값을 끝난 값처럼 평균한다.**
   - 35일째에 자른 시간은 실제 시간의 하한이다. 방법마다 잘린 양이 다르면 서로 비교할 수 없다.
   - Conway(1964)는 최단 작업 우선 규칙을 비교하면서, 이 '끝 효과'가 규칙 간 실제 차이를 완전히 가렸다고 보고했다.
2. **판정받는 정책만 묶는 비대칭 실격 규칙.**
   - 제외 규칙은 결과를 보기 전에 정하고, 모든 대상에 같은 객관 기준으로 적용해야 한다(ICH E9 §5.2.1).
   - 어떤 방법도 풀지 못한 문제는 방법의 실패가 아니라 문제 불량으로 따로 다룬다(MIPLIB 2017의 "적어도 한 해법이 풀 것" 요건).

## 문헌 요약

- **시뮬레이션 출력 분석**: 기간을 정해 끝내는 실험은 실행 전에 정한 종료 사건으로 끝낸다. 문헌 예시는 "5시에 문을 닫되, 안에 있는 손님을 다 처리할 때까지"다.
  - 도착을 멈추고 시스템이 빌 때까지 돌리는 방식이 표준이다(Law 2023; Alexopoulos & Seila 1998).
  - 기간 끝에 남은 개체가 있으면 평균 체류시간의 뜻이 '기간 안에 쌓인 시간'으로 바뀐다(Little 2011).
- **잘린 값(오른쪽 검열)**: 마지막 관측이 잘리면 평균이 정의되지 않는다. 그래서 미리 정한 상한 τ까지의 제한 평균(RMST)을 쓴다(Royston & Parmar 2013).
  - 못 끝낸 것은 모든 군에 같은 '가장 나쁜 결과'로 넣어 민감도를 본다(최악 순위, Lachin 1999; ICH E9(R1) 2019).
- **항만 연구**: 측정 대상 선박이 모두 끝날 때까지 돌린다(Petering & Murty 2009, 야드 크레인 배치).
  - 실무 지침은 야드 점유 70~75%부터 생산성이 떨어진다고 본다(Portwise). 세계은행 지침은 터미널 전체 기준 70% 초과를 혼잡 위험으로 본다(언론 보도로만 확인).
- **강화학습·스케줄링**: 고정 시각에 끝내면 큰 작업을 끝 시각 뒤로 미루는 법을 배울 수 있다(Mao et al. 2019, Decima).
  - 기간 끝 상태에 값을 매기거나(Fisher et al. 2001), 절단과 종료를 구분한다(Pardo et al. 2018).
  - 우리 학습 입력은 3일 도착 뒤 5일을 더 돌려 대부분 끝나므로, 이 효과는 작을 것으로 본다. 확인 항목으로 남긴다.
- **실격 규칙**: 하나라도 실패한 문제는 평균 비교에서 빼거나, 실패를 모든 방법에 같은 최악값으로 처리한다(Dolan & Moré 2002).
  - 비열등성 시험처럼 "기준보다 미리 정한 폭 이상 나쁘지 않음"으로 판정하는 상대 가드도 있다(FDA 2016).

## cr 세 달을 문헌 방식으로 다시 읽기 (보고용, 판정 아님)

측정창은 2~29일에 들어온 트럭과 2~29일에 시작한 배다. 값은 규칙 대비 가중 비용(배 1분 = 트럭 67분)이다.

| 달 | 못 끝낸 일 (규칙 / cj / 재현) | ① 35일 자르기(현행) | ② 모든 방법이 끝낸 묶음만 | ③ 상한 평균 (트럭 24시간·배 72시간) |
|---|---|---|---|---|
| 12804801 | 없음 / 없음 / 없음 | cj −5.97%, 재현 −6.48% | 같음 (28일·94척 전부) | cj −5.60%, 재현 −6.11% |
| 12904901 | 트럭 939·배 4 / 트럭 1·배 1 / 배 1 | cj −38.61%, 재현 −39.12% | cj −3.82%, 재현 −4.61% (20일·86척) | cj −12.09%, 재현 −12.63% |
| 13005001 | 트럭 1,727 / 트럭 1,354·배 1 / 트럭 1,770·배 1 | cj −12.80%, 재현 −2.14% | cj −6.14%, 재현 −5.17% (18일·92척) | cj −7.78%, 재현 −6.01% |

- 현행 ①은 막힌 사건이 숫자를 지배했다. 12904901의 −39%는 규칙의 만재 정지가 대부분이고, 13005001의 cj·재현 차이(10점)도 막힘에서 나왔다.
- ②와 ③에서는 세 달 모두 두 정책이 규칙보다 나았고, 두 정책의 차이는 1~2점 안쪽이었다.
- ②는 막힌 날을 빼므로 '평소 날의 실력'을 본다. ③은 모든 트럭을 넣되 하루 넘게 걸린 트럭을 하루로 묶는다. 두 방법 모두 못 끝낸 일의 개수는 따로 보고해야 한다.
- 결과를 본 뒤의 분석이라 판정 근거가 아니다. 다음 평가에서 미리 정해 쓰기 위한 근거다.

## 권장 규약 — cw 사전등록 개정안 (사용자 승인 대기)

**실행 전**
1. 결과와 무관한 입력 점검을 한다. 걸린 달은 모든 방법에서 함께 빼고, 미리 정한 순서의 다음 달로 바꾼다.
   - 블록 계획 최대 재고 상한([[YR-332-cu]], 후보 90%. 실무 지침을 보면 더 낮출 여지가 있다)
   - 모든 크레인 작업이 끝날 수 있는지([[YR-332-cv]] 결과로 정한다)
2. 측정 대상과 주 지표를 미리 고정한다. 측정창 진입분의 제한 평균(상한 τ)을 쓰고, 못 끝낸 개수를 함께 낸다.

**실행 중**

3. 30일에 도착을 멈추고 시스템이 빌 때까지 돌린다. 모든 방법에 같은 넉넉한 안전 상한을 둔다.
4. 중단 규칙(규칙의 3배)은 유지한다. 중단되면 그 방법의 '못 끝냄'으로 처리한다.

**판정**

5. 실격 규칙을 대칭·상대형으로 바꾼다. 판정 정책이 못 끝낸 일이 규칙보다 미리 정한 폭 이상 많을 때만 실격이다.
6. 모든 방법이 못 끝낸 달은 '무효'로 따로 보고하고 승패에서 뺀다.
7. 못 끝낸 일은 평균에 섞지 않고 별도 표로 낸다. 최악 순위로 민감도를 본다. 잘라서 낸 평균은 '하한'으로 표기한다.

## 참고문헌

- Law AM (2023) Design and analysis of simulation experiments using three simple statistical formulas. WSC. https://www.informs-sim.org/wsc23papers/124.pdf
- Alexopoulos C, Seila AF (1998) Output data analysis. Handbook of Simulation.
- Conway RW (1964) An experimental investigation of priority assignment in a job shop. RAND RM-3789-PR. https://www.rand.org/pubs/research_memoranda/RM3789.html
- Little JDC (2011) Little's Law as viewed on its 50th anniversary. Operations Research 59(3).
- Royston P, Parmar MKB (2013) Restricted mean survival time. BMC Med Res Methodol 13:152. https://doi.org/10.1186/1471-2288-13-152
- Lachin JM (1999) Worst-rank score analysis with informatively missing observations. Controlled Clinical Trials 20(5).
- ICH E9 (1998) Statistical principles for clinical trials; ICH E9(R1) (2019) Estimands addendum.
- Petering MEH, Murty KG (2009) Effect of block length and yard crane deployment systems. Computers & OR.
- Huynh NN, Walton CM (2005) Methodologies for reducing truck turn time at marine container terminals. SWUTC/05/167830-1.
- Portwise. How do you prevent yard congestion from causing delays? (실무 지침)
- Mao H et al. (2019) Learning scheduling algorithms for data processing clusters. SIGCOMM.
- Pardo F et al. (2018) Time limits in reinforcement learning. ICML.
- Fisher M, Ramdas K, Zheng YS (2001) Ending inventory valuation in multiperiod production scheduling. Management Science 47(5).
- Dolan ED, Moré JJ (2002) Benchmarking optimization software with performance profiles. Math. Program. 91.
- Gleixner A et al. (2021) MIPLIB 2017. https://doi.org/10.1007/s12532-020-00194-3
- FDA (2016) Non-inferiority clinical trials (지침).
- 확인 수준: PAR10, Fisher 등(2001), FDA 지침, 세계은행 수치는 요약·2차 출처로만 확인했다. 나머지는 원문 해당 부분을 읽었다(조사 보조 에이전트).
