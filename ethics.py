import numpy as np

class EthicalEngine:
    def __init__(self):
        self.eta = 0.01

    def blame_effect(self, action, baseline_outcome, new_outcome):
        return np.mean(new_outcome) - np.mean(baseline_outcome)

    def apply_patch(self, loss_grad, blame_effect):
        return -self.eta * loss_grad * blame_effect

# Mock ethical scenario
baseline = np.random.normal(0.5, 0.1, 100)
action = np.random.normal(0.6, 0.1, 100)
ethics = EthicalEngine()
be = ethics.blame_effect(action=action, baseline_outcome=baseline, new_outcome=action * 0.9)
loss_grad = np.random.normal(0.1, 0.01, 100)
patch = ethics.apply_patch(loss_grad, be)

print(f"Blame Effect: {be:.4f}")
print(f"Patch Adjustment: {patch[:5]}...")