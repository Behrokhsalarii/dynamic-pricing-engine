"""Dynamic pricing engine on real ride-hailing trips (NYC TLC HVFHV, 2024).

Layers (kept separate on purpose):
1. Fare model: predicts the platform's observed base passenger fare from trip attributes.
2. Market-state signal: demand pressure computed only from past requests (no leakage).
3. Pricing policy: bounded multiplier on the fare model output.
4. Profit simulator: scenario-based demand responses (assumptions, not estimates).
"""

__version__ = "1.0.0"
