"""Extension point for research candidates. Keep the forecast interface unchanged."""


def build_forecaster(lookback, horizon, width, design, base):
    return base(lookback, horizon, width, design)
