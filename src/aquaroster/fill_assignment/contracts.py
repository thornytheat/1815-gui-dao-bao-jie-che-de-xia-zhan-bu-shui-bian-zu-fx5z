from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class wash_Candidate:
    reference: str
    area: str
    prediction: float
    band: tuple[float,float]
    request: int
    priority: float
    reasons: tuple[str,...]
    cutoff: float
    signals: tuple[dict,...]
    deadline: int
    source_revision: int
    tank: float = 0.
    need: int | None = None
    risk: float = 1.
    risk_limit: float = .10
    declared: int = 0

    def public(self):
        # request 是排入时实际预留的升数（达到断水风险上限的最小整数升数），
        # declared 是计划单原先按用水量申报的升数，供复核对照。
        return {'reference': self.reference, 'area': self.area, 'prediction': self.prediction,
                'band': self.band, 'request': self.request, 'priority': self.priority, 'reasons': self.reasons,
                'cutoff': self.cutoff, 'signals': self.signals, 'deadline': self.deadline,
                'source_revision': self.source_revision, 'tank': self.tank, 'need': self.need,
                'risk': self.risk, 'risk_limit': self.risk_limit, 'declared': self.declared}

@dataclass(frozen=True, slots=True)
class wash_Placement:
    candidate: wash_Candidate
    state: str
    units: int
    position: int | None
    resolution: tuple[str,...]

    def public(self):
        return {**self.candidate.public(), 'state': self.state, 'units': self.units,
                'position': self.position, 'resolution': self.resolution}

@dataclass(frozen=True, slots=True)
class wash_Plan:
    budget: int
    remaining: int
    queue: tuple[wash_Placement,...]
    area_usage: tuple[tuple[str,int],...]

    def summary(self):
        wash_totals = {}
        for wash_item in self.queue:
            wash_totals[wash_item.state] = wash_totals.get(wash_item.state, 0) + 1
        return {'capacity': self.budget, 'used': self.budget-self.remaining, 'remaining': self.remaining,
                'states': wash_totals, 'by_area': dict(self.area_usage), 'total': len(self.queue)}
