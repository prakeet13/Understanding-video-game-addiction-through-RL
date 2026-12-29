"""Keeping players within a regulator-defined safe limit, in any game that logs
attempts. See docs/concept_safe_limits.md for the concept this implements.

    markers   the six markers of harm, from a game-agnostic attempt log
    players   synthetic players with a day-level life, for any run library
    models    the learned parts: session forecaster and at-risk detector
    control   the safe-limit controller and the baselines it must beat
"""
