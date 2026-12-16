# YR-332-cq · 원고 수정 목록 10 — 보류했던 ES† 초기 정책 설명 196 (2026-12-17, 반영)

- 상위: [[YR-332-cq]] · [수정 목록 9](YR-332-cq-fix-list-9.md)(178~195, 반영 완료). 상태 표기와 반영 규칙은 [목록 1](YR-332-cq-fix-list.md)과 같다.
- 사용자 지시(12/17) "응 수정해줘" — 목록 9에서 원 기록 확인 전이라 보류한 'ES† 초기 정책이 모방 정책과 비용이 다른 이유' 한 문장을 확인 후 넣으라는 뜻으로 받았다.

## 원 기록 확인

- 공통 초기 정책은 `start-slot3-zero.pt`(로컬 `build/yr332_joint_turnaround/ship-margin-es/models/`, 저장소에는 sha256 `bcc9c39c…`만 기록)다.
  - 모방 정책(주 실행의 출발 망, sha256 `acf6f308…`)에서 본선 여유시간 입력(입력 칸 3)의 첫 층 가중치만 0으로 바꾼 것이다.
  - 근거: `scripts/v7/ship_margin_es.py` 머리말과 준비 단계, `setup.json`의 `cj_start_sha256`·`slot`.
- 개발 시나리오 비용(같은 SPT 기준값 33,248,046.73)
  - 모방 정책: 33,281,041.54, SPT 대비 +0.10%. 주 실행 기록 `yr332_es_training/summary.json`의 `start`와 ES† 관문 기록 `check.json`의 `cj_start_weighted`가 같은 값이다.
  - 공통 초기 정책: 33,021,323.44, SPT 대비 −0.68%(`check.json`의 `weighted`, 수치 파일 `shared_start_of_marked_runs`).
- 두 망의 차이는 이 가중치 하나뿐이고 평가 일정과 탐욕적 선택이 같으므로, 0.78점 차이는 이 가중치를 0으로 바꾼 데서 온다.
- 결과 기록의 해석(예전 값은 경합 순간의 87%에서 최대치에 붙어 있었다)은 원고에 넣지 않았다. 사실만 적어도 차이의 출처가 드러난다.

## 수정 내용

| 번호 | 위치 | 수정 전 | 수정 후 |
|---|---|---|---|
| 196 | 표 4 제목 (국) | †는 초기 정책·일정·예산을 공유하며, 공통 초기 정책은 SPT보다 비용이 0.68% 낮았다. | †는 초기 정책·일정·예산을 공유한다. 공통 초기 정책은 모방 정책에서 본선 여유시간 입력의 첫 층 가중치만 0으로 바꾼 것으로, SPT보다 비용이 0.68% 낮았다. |
| 196 | 표 4 제목 (영, 국문 원고의 영문 제목 포함) | Runs marked † share one initial policy, schedules and budget; the shared initial policy cost 0.68% less than SPT. | Runs marked † share one initial policy, schedules and budget. This initial policy is the imitation policy with the first-layer weights of the vessel-slack input set to zero; it cost 0.68% less than SPT. |

- 용어는 3.5절의 '본선 여유시간 입력'·'첫 층 가중치'(영문 vessel-slack input, first-layer weights)와 같게 썼다.

## 반영 결과

- **국문**: 12쪽. 스키마 검증 통과(문단 388→388). 표 4가 있는 7쪽 오른쪽 단만 국·영 제목이 몇 줄 늘었고(채움 78%→86%), 다른 쪽은 그대로다.
- **영문**: 11쪽, 경고 0, 넘침 0. 원본 묶음만 따로 풀어 빌드해도 같은 문서가 나온다.
- **숫자 변경**: 없음. 수치 파일도 그대로다.
- 목록 9의 '반영하지 않은 것' 중 나머지 네 건(집단 방법 이름, 표 3 칸 병기, '구내·외부 트럭', 'averaged 5.0 min')은 판단 기록대로 유지한다.
