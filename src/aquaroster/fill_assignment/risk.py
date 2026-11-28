"""按校准窗实耗估计补水不足的断水风险。

车内余水与本次分到的水合算，只有实际用水超过两者之和才算断水。
用校准窗实耗残差（实耗 − 校准后预测）作为经验样本：
补水量 u 时的断水风险 = 残差严格超过 (车内余水 + u − 预测) 的样本占比。
校准窗之外或决策时点后才到达、才成熟的实耗记录不进当班风险估计。
"""
from math import ceil, floor

wash_RISK_LIMIT = .10
wash_LATE_REASONS = ('LATE_DELIVERY', 'LABEL_NOT_MATURE', 'EMBARGO')


def wash_record_outcome(record):
    """兼容业务单据与派生信号的实耗字段。"""
    return getattr(record, 'outcome', getattr(record, 'target', None))


def wash_shortage_risk(prediction, tank, units, residuals):
    """给定补水量时的断水概率；无可用实耗则按最高风险处理。"""
    wash_sample = tuple(residuals)
    if not wash_sample:
        return 1.
    # 实际用水 = 预测 + 残差；断水当且仅当它超过车内余水加本次补水。
    wash_excess = tank + units - prediction
    return sum(wash_residual > wash_excess for wash_residual in wash_sample) / len(wash_sample)


def wash_risk_threshold(residuals, limit=wash_RISK_LIMIT):
    """允许不超过 limit 比例样本超出的残差分位点；无样本返回 None。"""
    if not 0. < limit < 1.:
        raise ValueError('断水风险上限须在 0 与 1 之间')
    wash_sample = tuple(sorted(residuals))
    if not wash_sample:
        return None
    # “超过一成”按严格大于处理，恰好等于上限的样本仍可存在。
    wash_allowed = floor(limit * len(wash_sample) + 1e-12)
    if wash_allowed >= len(wash_sample):
        return None
    return wash_sample[len(wash_sample) - 1 - wash_allowed]


def wash_required_fill(prediction, tank, residuals, limit=wash_RISK_LIMIT):
    """达到断水风险上限所需的最小整数补水量；无可用实耗返回 None。"""
    wash_threshold = wash_risk_threshold(residuals, limit)
    if wash_threshold is None:
        return None
    # 车内余水加补水量减去预测至少覆盖分位点，向上取整到整数升。
    return max(0, ceil(prediction - tank + wash_threshold - 1e-9))


def wash_risk_curve(prediction, tank, residuals, limit=wash_RISK_LIMIT, steps=7):
    """不同补水量下的断水风险，供工作台逐档试算。"""
    if steps < 2:
        raise ValueError('风险档位至少两档')
    wash_need = wash_required_fill(prediction, tank, residuals, limit)
    wash_base = wash_need if wash_need is not None else max(0, ceil(prediction - tank))
    # 覆盖“少补一点”和“多补一点”两侧，便于比较中途断水风险。
    wash_top = max(1, wash_base + max(1, round(wash_base * .35)))
    wash_points = {round(wash_top * wash_step / (steps - 1)) for wash_step in range(steps)}
    wash_points.update({max(0, wash_base - 1), wash_base})
    return [{'units': wash_units,
             'risk': round(wash_shortage_risk(prediction, tank, wash_units, residuals), 6)}
            for wash_units in sorted(wash_points)]


def wash_risk_profile(window, model, mapping, at, pending=(), limit=wash_RISK_LIMIT):
    """从校准窗已入账、已成熟的实耗构造残差样本。

    ``window`` 是回放得到的校准时间窗；窗内被标记为迟到、标签未成熟或
    隔离的记录，``pending`` 中决策时点后才收到修订的单据，以及晚于决策
    时点才成熟的实耗，都只登记为 ``late``，不进入当班风险估计。
    """
    from ..track_signals.derivations import wash_signal_row
    from ..track_signals.service import wash_as_matrix

    wash_late = {reference for reference, reason in window.excluded if reason in wash_LATE_REASONS}
    wash_late.update(pending)
    wash_known = []
    for wash_record in window.booked:
        if wash_record.reference in wash_late:
            continue
        # 校准窗内入账并不够，还要在决策时点前拿到成熟实耗。
        if wash_record.received > at or wash_record.resolved is None or wash_record.resolved > at:
            wash_late.add(wash_record.reference)
            continue
        if wash_record_outcome(wash_record) is None or wash_record.censored:
            wash_late.add(wash_record.reference)
            continue
        wash_known.append(wash_record)
    if not wash_known:
        return {'limit': limit, 'samples': 0, 'allowed': 0, 'threshold': None,
                'residuals': (), 'late': tuple(sorted(wash_late))}
    wash_signals = [wash_signal_row(row) for row in wash_known]
    wash_estimates = model.batch(wash_as_matrix(wash_signals))
    # 残差 = 实耗 − 校准后预测；正值表示比预计多用水。
    wash_residuals = tuple(sorted(wash_record_outcome(row) - mapping.apply(float(wash_estimate))
                                  for wash_estimate, row in zip(wash_estimates, wash_known, strict=True)))
    wash_allowed = floor(limit * len(wash_residuals) + 1e-12)
    return {'limit': limit, 'samples': len(wash_residuals), 'allowed': wash_allowed,
            'threshold': wash_risk_threshold(wash_residuals, limit),
            'residuals': wash_residuals, 'late': tuple(sorted(wash_late))}


def wash_risk_summary(profile):
    """不含逐笔残差的对外摘要。"""
    return {key: profile[key] for key in ('limit', 'samples', 'allowed', 'threshold', 'late')}
