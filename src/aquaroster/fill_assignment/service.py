from collections import Counter
from .contracts import wash_Placement
from .rules import wash_judge, wash_demand_and_limits
from .solver import wash_ranking, wash_reconcile, wash_choose_fills
from ..profile import wash_AREA_NAMES


def wash_build_plan(candidates, budget, excluded=()):
    if not isinstance(budget, int) or isinstance(budget,bool) or not 0 <= budget <= 5000:
        raise ValueError('可用容量须为 0 至 5000 的整数')
    scope = set(excluded)
    if scope.difference(wash_AREA_NAMES):
        raise ValueError('不可用分区不存在')
    wash_remaining = budget
    quantities = Counter()
    placements = []
    wash_sequence = 0

    # 先按分区轮转确定展示与派工顺序，再在余水内挑出最多能出车的组合：
    # 单车补水量固定为达到断水风险上限所需的最小整数升数，
    # 用整数背包精确求解，避免贪心少排一趟。
    wash_queue = wash_ranking(candidates)
    wash_eligible = []
    for wash_position, wash_item in enumerate(wash_queue):
        if (not wash_item.reasons and wash_item.area not in scope
                and wash_item.prediction >= wash_item.cutoff and wash_item.request >= 1):
            wash_eligible.append((wash_item, wash_position))
    wash_selected = wash_choose_fills(wash_eligible, wash_remaining)
    for wash_item in wash_queue:
        if wash_item.reasons:
            wash_placement = wash_Placement(wash_item,'manual',0,None,wash_item.reasons)
        elif wash_item.area in scope:
            wash_placement = wash_Placement(wash_item,'held',0,None,('AREA_UNAVAILABLE',))
        elif wash_item.prediction < wash_item.cutoff:
            wash_placement = wash_Placement(wash_item,'monitor',0,None,('BELOW_ACTION_THRESHOLD',))
        elif wash_item.reference not in wash_selected:
            # 余水不足以覆盖该车达到风险上限所需的最低补水量，排队等下一轮。
            wash_placement = wash_Placement(wash_item,'waiting',0,None,('CAPACITY_SHORTFALL',))
        else:
            wash_sequence += 1
            wash_remaining -= wash_item.request
            quantities[wash_item.area] += wash_item.request
            wash_placement = wash_Placement(wash_item,'scheduled',wash_item.request,wash_sequence,('CAPACITY_RESERVED',))
        placements.append(wash_placement)
    return wash_reconcile(placements,budget,quantities)


def wash_affected(before, after):
    wash_previous = {wash_item.candidate.reference: wash_item for wash_item in before.queue}
    if set(wash_previous) != {wash_item.candidate.reference for wash_item in after.queue}:
        raise ValueError('待比较方案不属于同一批单据')
    return [{'reference': wash_item.candidate.reference,'from': wash_previous[wash_item.candidate.reference].state,
             'to': wash_item.state, 'units_delta': wash_item.units-wash_previous[wash_item.candidate.reference].units}
            for wash_item in after.queue if wash_item.state != wash_previous[wash_item.candidate.reference].state or wash_item.units != wash_previous[wash_item.candidate.reference].units]


def wash_reserve_sensitivity(candidates, budget, scope):
    wash_pool = tuple(candidates)
    wash_scenarios = sorted({0, max(0,budget//2), budget, min(5000,budget+max(1,budget//4))})
    wash_previous = None
    wash_output = []
    for wash_tests in wash_scenarios:
        wash_projected = wash_build_plan(wash_pool,wash_tests,scope)
        wash_totals = wash_projected.summary()
        wash_winner = {wash_job.candidate.reference for wash_job in wash_projected.queue if wash_job.state=='scheduled'}
        wash_output.append({'capacity':wash_tests,'used':wash_totals['used'],'remaining':wash_totals['remaining'],
                       'routed':sorted(wash_winner),'gained':sorted(wash_winner-wash_previous) if wash_previous is not None else [],
                       'lost':sorted(wash_previous-wash_winner) if wash_previous is not None else []})
        wash_previous = wash_winner
    return wash_output


def wash_availability_impact(candidates, budget):
    wash_frozen = tuple(candidates)
    wash_actual = wash_build_plan(wash_frozen,budget)
    wash_studies = []
    for area in wash_AREA_NAMES:
        wash_withheld = wash_build_plan(wash_frozen,budget,[area])
        wash_changes = wash_affected(wash_actual,wash_withheld)
        wash_studies.append({'area':area,'released':wash_actual.remaining-wash_withheld.remaining,
                        'affected':len(wash_changes),'released_from_area':dict(wash_actual.area_usage)[area],
                        'newly_scheduled':sum(row['to']=='scheduled' and row['from']!='scheduled' for row in wash_changes)})
    return wash_studies
