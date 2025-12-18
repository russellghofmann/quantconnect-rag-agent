def expand_queries(q: str) -> list[str]:
    ql = q.lower()
    expansions = [q]

    if "schedule" in ql or "market open" in ql or "market close" in ql:
        expansions += [
            "QuantConnect QCAlgorithm schedule.on date_rules time_rules Python",
            "QuantConnect time_rules before_market_open after_market_open",
            "QuantConnect schedule.on date_rules.every_day time_rules.before_market_open",
        ]

    # de-dupe while preserving order
    seen = set()
    out = []
    for x in expansions:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
