from math import ceil, isfinite
from .contracts import wash_Candidate
from .risk import wash_RISK_LIMIT, wash_required_fill, wash_shortage_risk
from ..track_signals.service import wash_feature_facts, wash_scaled_inputs


def wash_demand_and_limits(readings, prediction, band):
    wash_platform_area, wash_clean_passes, wash_prior_liters, wash_footfall = wash_scaled_inputs(readings)
    wash_expected_aquaroster = prediction
    wash_requested_aquaroster = max(4,wash_expected_aquaroster*.55+8*wash_clean_passes)
    wash_deadline_aquaroster = ceil(20+27*wash_clean_passes+21*wash_footfall)
    wash_cutoff_aquaroster = 17.00 + .06 * wash_prior_liters
    wash_priority_aquaroster = wash_expected_aquaroster * (1 + .25*wash_clean_passes)

    wash_reasons = []
    if wash_clean_passes>.83 and wash_footfall>.71:
        wash_reasons.append('SANITATION_ACTIVE')
    if wash_prior_liters<.15 and wash_clean_passes>.72:
        wash_reasons.append('VERIFY_DRY_TANK')
    if wash_platform_area>.85 and wash_footfall>.78:
        wash_reasons.append('CROWD_WINDOW_CONFLICT')

    return (wash_requested_aquaroster, wash_deadline_aquaroster, wash_cutoff_aquaroster,
            wash_priority_aquaroster, tuple(wash_reasons))


def wash_judge(ticket, signal, mapping, support, model, risk=None):
    raw = model.predict(signal.number)
    prediction = mapping.apply(raw)
    band = mapping.band(raw)
    if not isfinite(prediction):
        raise ValueError('预测应为有限值')
    request, wash_deadline, threshold, wash_priority, wash_errors = wash_demand_and_limits(ticket.readings, prediction, band)
    wash_reasons = wash_errors + support.reasons
    if mapping.status in {'NO_LABELS', 'SINGLE_CLASS', 'LOW_SUPPORT'}:
        wash_reasons += ('CALIBRATION_REVIEW',)

    wash_limit = risk['limit'] if risk else wash_RISK_LIMIT
    wash_tank = ticket.readings[2]
    if risk is None:
        # 未提供校准实耗时沿用申报量，不额外阻断，便于单测或离线核对。
        wash_need = None
        wash_fill = max(1, ceil(request))
        wash_risk = 1.
    else:
        wash_need = wash_required_fill(prediction, wash_tank, risk['residuals'], wash_limit)
        if wash_need is None:
            # 没有可用实耗就无法证明安全，保留申报量并按风险最高处理。
            wash_fill = max(1, ceil(request))
            wash_risk = 1.
            wash_reasons += ('RISK_SAMPLE_MISSING',)
        else:
            # 每辆车至少补一点，避免把“无需补水”混同于“未排入”；
            # 补水量取达到断水风险上限的最小整数升数。
            wash_fill = max(1, wash_need)
            wash_risk = wash_shortage_risk(prediction, wash_tank, wash_fill, risk['residuals'])
    return wash_Candidate(ticket.reference, ticket.area, round(prediction,6), tuple(round(v,6) for v in band),
                     wash_fill, round(wash_priority,8), wash_reasons, threshold,
                     tuple(wash_feature_facts(ticket.readings)), wash_deadline, ticket.revision,
                     tank=round(wash_tank,6), need=wash_need, risk=round(wash_risk,6), risk_limit=wash_limit,
                     declared=max(1, ceil(request)))
