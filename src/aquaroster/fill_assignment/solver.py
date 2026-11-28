from collections import Counter, defaultdict, deque
from .contracts import wash_Placement, wash_Plan
from ..profile import wash_AREA_NAMES

def wash_ranking(items):
    """Rotate the service area before taking a second case from the same team."""
    wash_ledger = defaultdict(deque)
    for ticket in sorted(items,key=lambda wash_item:(bool(wash_item.reasons),-wash_item.priority,wash_item.deadline,wash_item.reference)):
        wash_ledger[ticket.area].append(ticket)
    wash_result = []
    wash_seeds = sorted(wash_ledger,key=lambda key:(bool(wash_ledger[key][0].reasons),-wash_ledger[key][0].priority,key))
    while wash_seeds:
        for area in wash_seeds:
            wash_result.append(wash_ledger[area].popleft())
        wash_seeds = [key for key in wash_seeds if wash_ledger[key]]
    return wash_result


def wash_choose_fills(eligible, budget):
    """在余水内挑出最多能出车的组合，同数量时优先省水、再按轮转顺序。

    每辆车只能整单排入，因此这是 0/1 背包；容量上限只有几千升，
    直接按容量做动态规划即可精确求解，不靠贪心。
    """
    if not eligible:
        return set()
    limit = int(budget)
    # 状态：容量 -> (排入数, 已用升数, 选中下标)。数量最多优先，其次用水最少。
    wash_states = {0: (0, 0, ())}
    for wash_index, (wash_item, _) in enumerate(eligible):
        wash_cost = int(wash_item.request)
        if wash_cost > limit:
            continue
        for wash_used in sorted(wash_states, reverse=True):
            wash_new = wash_used + wash_cost
            if wash_new > limit:
                continue
            wash_count, _, wash_picks = wash_states[wash_used]
            wash_candidate = (wash_count + 1, -(wash_new), wash_picks + (wash_index,))
            wash_current = wash_states.get(wash_new)
            if wash_current is None or wash_candidate[:2] > wash_current[:2]:
                wash_states[wash_new] = wash_candidate
    # 优先排入数量最多，其次总用水最少，最后按较早的轮转顺序稳定取解。
    wash_best = min(wash_states.values(), key=lambda state: (-state[0], -state[1], state[2]))
    return {eligible[index][0].reference for index in wash_best[2]}


def wash_reconcile(placements, budget, quantities):
    wash_booked = sum(wash_item.units for wash_item in placements)
    wash_identifiers = {wash_item.candidate.reference for wash_item in placements}
    if len(wash_identifiers) != len(placements):
        raise ValueError('方案中存在重复单号')
    if wash_booked != sum(quantities.values()) or not 0 <= wash_booked <= budget:
        raise ValueError('方案容量不守恒')
    for wash_item in placements:
        if (wash_item.state == 'scheduled') != (wash_item.units > 0):
            raise ValueError('单据状态与预留量冲突')
        if wash_item.units and wash_item.units != wash_item.candidate.request:
            raise ValueError('存在被拆分的业务单据')
    return wash_Plan(budget, budget-wash_booked, tuple(placements), tuple((area, quantities[area]) for area in wash_AREA_NAMES))
