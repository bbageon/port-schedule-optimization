"""학습 표본(anchor) 뽑기 — 연결일·월말 정리 기간을 뺄 수 있다 ([[YR-332-ca]] 5, 2026-11-30).

30일 무대의 첫날·마지막날은 야드를 데우고 꼬리를 흡수하는 **연결용**이다([[YR-239]]). 그런데 학습기의
`rollout`(30분·1시간)은 달 전체 결정에서 표본을 뽑아, 저장된 마지막 물결 6개에서 표본의 8.72~9.06% 가
첫날·마지막날·정리 기간(30일 이후)에서 나왔다.

`train_days_only=True` 면 `train_window_s(n_days)` 안의 결정에서만 같은 수를 뽑는다. `n_days` 는 학습 달의
실제 길이(입력 기록의 `days` 수)를 넘긴다 — 짧은 시험 무대에서 30을 쓰면 정리 기간이 구간 안에 들어온다.
기본(`False`)은 지금까지 등록된 학습기와 **같은 생성기·같은 호출**이라 같은 표본 번호를 돌려준다.
기존 학습기는 이 함수를 아직 부르지 않는다. 다음 학습 사전등록이 이 함수로 켠다.
"""
from __future__ import annotations

import torch

from ..stage.month import N_DAYS, train_window_s

#: 학습기 `rollout` 이 표본 생성기에 더하는 값 (`seed + 500000`).
ANCHOR_SEED_OFFSET = 500_000


def draw_anchors(samples, keep: int, seed: int, *, train_days_only: bool = False,
                 n_days: int = N_DAYS) -> list[int]:
    """`samples`(결정 기록 — `global_observation["decision_time"]` 을 가진다) 중 `keep` 개의 번호."""
    generator = torch.Generator().manual_seed(seed + ANCHOR_SEED_OFFSET)
    if not train_days_only:
        return torch.randperm(len(samples), generator=generator)[:keep].tolist()
    lo, hi = train_window_s(n_days)
    pool = [i for i, s in enumerate(samples) if lo <= s.global_observation["decision_time"] < hi]
    return [pool[j] for j in torch.randperm(len(pool), generator=generator)[:keep].tolist()]
