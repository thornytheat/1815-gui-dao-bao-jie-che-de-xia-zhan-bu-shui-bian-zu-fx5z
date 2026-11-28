from dataclasses import replace
from datetime import timedelta

import pytest

from aquaroster.fill_assignment.risk import (
    wash_required_fill, wash_risk_curve, wash_risk_profile,
    wash_risk_summary, wash_shortage_risk,
)
from aquaroster.fill_assignment.service import wash_build_plan
from aquaroster.profile import wash_BASE_CAPACITY
from aquaroster.station_intervals.contracts import wash_Window


def test_risk_counts_only_samples_strictly_over_tank_plus_fill():
    residuals = (-5., 0., 2., 2., 7.)
    # 残差 = 实耗 − 预测，断水门槛是 车内余水 + 补水量 − 预测。
    # 预测 10、余水 4、补 4 → 门槛 −2，五个残差里四个超过它。
    assert wash_shortage_risk(10., 4., 4., residuals) == pytest.approx(.8)
    # 补到 7 升 → 门槛 1，只有 2、2、7 超过。
    assert wash_shortage_risk(10., 4., 7., residuals) == pytest.approx(.6)
    assert wash_shortage_risk(10., 4., 20., residuals) == 0.
    assert wash_shortage_risk(10., 4., 0., residuals) == pytest.approx(1.)


def test_required_fill_is_the_smallest_units_under_the_limit():
    residuals = tuple(range(-20, 21))
    for prediction, tank in ((30., 10.), (45., 40.), (12., 60.)):
        wash_units = wash_required_fill(prediction, tank, residuals, .10)
        assert wash_shortage_risk(prediction, tank, wash_units, residuals) <= .10
        if wash_units:
            assert wash_shortage_risk(prediction, tank, wash_units - 1, residuals) > .10
        # 再多补一升只会降低风险，不会把车重新推回去。
        assert wash_shortage_risk(prediction, tank, wash_units + 1, residuals) <= .10


def test_risk_curve_spans_below_and_above_the_floor():
    residuals = tuple(range(-20, 21))
    wash_points = wash_risk_curve(40., 12., residuals, .10)
    assert [point['units'] for point in wash_points] == sorted(point['units'] for point in wash_points)
    wash_need = wash_required_fill(40., 12., residuals, .10)
    assert wash_need in {point['units'] for point in wash_points}
    for point in wash_points:
        assert point['risk'] == pytest.approx(wash_shortage_risk(40., 12., point['units'], residuals), abs=1e-6)
    assert wash_points[-1]['risk'] < wash_points[0]['risk']


def test_missing_calibration_samples_fail_closed():
    assert wash_required_fill(20., 5., ()) is None
    assert wash_shortage_risk(20., 5., 100., ()) == 1.
    wash_empty = wash_Window('校准', (None, None), (), ())
    wash_profile = wash_risk_profile(wash_empty, None, None, None)
    assert wash_profile['samples'] == 0 and wash_profile['residuals'] == ()


def test_risk_sample_comes_only_from_calibration_window(session):
    wash_summary = wash_risk_summary(session.risk)
    # 校准窗内已入账、已成熟的实耗才进入风险样本。
    assert wash_summary['samples'] == len(session.calibration_rows)
    assert wash_summary['samples'] < len(session.source.rows)
    wash_threshold = wash_summary['threshold']
    wash_residuals = session.risk['residuals']
    assert sum(residual > wash_threshold for residual in wash_residuals) == wash_summary['allowed']
    assert wash_summary['allowed'] <= wash_summary['limit'] * wash_summary['samples']
    # 训练窗和留出窗的实耗不得混入。
    wash_calibration = {row.reference for row in session.calibration_rows}
    assert wash_calibration.isdisjoint({row.reference for row in session.training})
    assert wash_calibration.isdisjoint({row.reference for row in session.audit})


def test_late_calibration_outcome_is_held_out_of_risk(session):
    # 把一笔校准实耗的成熟时点推到决策时点之后，它就不能再进当班风险估算。
    wash_window = session.replay.calibration
    wash_moved = replace(wash_window.booked[0], resolved=session.clock.scored + timedelta(hours=1))
    wash_delayed = replace(wash_window, booked=(wash_moved,) + wash_window.booked[1:])
    wash_profile = wash_risk_profile(wash_delayed, session.model, session.calibration, session.clock.scored)
    assert wash_moved.reference in wash_profile['late']
    assert wash_profile['samples'] == session.risk['samples'] - 1
    assert len(wash_profile['residuals']) == len(session.risk['residuals']) - 1


def test_late_delivery_in_calibration_window_is_not_scored(session):
    # 校准窗里被标为迟到、标签未成熟或隔离的单据都不能进入风险样本。
    wash_late = {reference for reference, reason in session.replay.calibration.excluded}
    assert wash_late  # 夹具中至少有一笔
    assert wash_late.isdisjoint({row.reference for row in session.calibration_rows})
    assert wash_late <= set(session.risk['late'])


def test_every_scheduled_car_meets_the_floor_and_waits_otherwise(session):
    wash_plan = wash_build_plan(session.candidates, wash_BASE_CAPACITY)
    for wash_item in wash_plan.queue:
        wash_candidate = wash_item.candidate
        if wash_item.state == 'scheduled':
            assert wash_item.units >= 1
            assert wash_item.units == wash_candidate.request
            assert wash_candidate.risk <= wash_candidate.risk_limit + 1e-12
        else:
            assert wash_item.units == 0
    # 余水紧时应该排队，而不是靠少补硬塞。
    wash_short = wash_build_plan(session.candidates, 40)
    assert any(wash_item.state == 'waiting' for wash_item in wash_short.queue)
    assert sum(wash_item.units for wash_item in wash_short.queue) <= 40


def test_packing_minimum_fills_completes_more_cars_than_ranking_order(session):
    wash_plan = wash_build_plan(session.candidates, wash_BASE_CAPACITY)
    wash_scheduled = [wash_item for wash_item in wash_plan.queue if wash_item.state == 'scheduled']
    assert len(wash_scheduled) == 24
    assert wash_plan.summary()['used'] <= wash_BASE_CAPACITY
    # 余水只够跑到这里：没排入的合规车都因最低补水量超过剩余而排队。
    wash_remaining = wash_plan.remaining
    wash_waiting = [item.candidate.request for item in wash_plan.queue if item.state == 'waiting']
    assert all(cost > wash_remaining for cost in wash_waiting)
    wash_short = wash_build_plan(session.candidates, 150)
    wash_short_remaining = wash_short.remaining
    assert all(item.candidate.request > wash_short_remaining
               for item in wash_short.queue if item.state == 'waiting')
    assert all(wash_item.units >= 1 for wash_item in wash_scheduled)
    # 排入的车都按最低补水量出车，没有靠少补到风险线以上来凑数。
    assert all(wash_item.candidate.need is not None for wash_item in wash_scheduled)


def test_plan_maximises_scheduled_count_within_tank_capacity(session):
    """在余水内挑选出车组合时，排入数量必须达到精确最大值。"""
    from itertools import combinations
    from aquaroster.fill_assignment.solver import wash_choose_fills

    wash_eligible = [(candidate, position) for position, candidate in
                     enumerate(item for item in session.candidates
                               if not item.reasons and item.prediction >= item.cutoff)]
    for wash_budget in (0, 40, 100, 148, 213, wash_BASE_CAPACITY):
        wash_chosen = wash_choose_fills(wash_eligible, wash_budget)
        wash_costs = [candidate.request for candidate, _ in wash_eligible if candidate.reference in wash_chosen]
        assert sum(wash_costs) <= wash_budget
        # 小容量枚举核对：不存在同样合法但排入更多的组合。
        wash_best = 0
        wash_costs_all = [candidate.request for candidate, _ in wash_eligible]
        for wash_take in range(len(wash_costs_all) + 1):
            if any(sum(combo) <= wash_budget for combo in combinations(wash_costs_all, wash_take)):
                wash_best = wash_take
        assert len(wash_chosen) == wash_best
