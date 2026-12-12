"""Everything other modules may use about things, in one place."""
from .ageing import shelter, step
from .crafting import join, rub, strike, weapon, wear_tool
from .handling import carry_limit, drop, eat, give, pick_up, senses, strength
from .slots import PROPS, Made, add, blank, merge_made, no_made, underfoot

__all__ = ["PROPS", "Made", "add", "blank", "carry_limit", "drop", "eat", "give", "join", "merge_made", "no_made",
           "pick_up", "rub", "senses", "shelter", "step", "strength", "strike", "underfoot", "weapon",
           "wear_tool"]
