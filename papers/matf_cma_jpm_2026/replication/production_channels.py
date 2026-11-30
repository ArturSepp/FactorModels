"""Declared non-alpha pricing channels for current and historical paper cuts."""

def mean_adjustment(inputs):
    """Return all declared pricing adjustments beyond the USD risk loading span."""
    name = 'model_mean_adjustment' if 'model_mean_adjustment' in inputs.assets else 'equity_regional_addon'
    return inputs.assets[name]

def scenario_change(inputs, scenario):
    """Return the exact model scenario increment, preserving native-pricing conventions."""
    name = scenario + '_excess_change'
    if name in inputs.assets:
        return inputs.assets[name]
    return inputs.betas @ inputs.factor_premia_scenarios[scenario]
