"""Blood: two atria, one ventricle, portal veins, and oxygen from lungs and skin.

Routes: Francis (1934). Salamanders differ from frogs: no large skin artery leaves the lung arch,
so the skin gets ordinary body blood (Burggren et al. 1997) and returns it to the RIGHT atrium.
"""
import numpy as np

CAPACITY = 0.098  # ml oxygen per ml blood, measured in Desmognathus fuscus
BLOOD_VOLUME = 2.8  # ml, 7 ml per 100 g as measured in newts (6 to 8.5)
STROKE_VOLUME = 0.06  # ml, 1.5 ml per kg; amphibians have 1 to 9. At rest 46 ml/(min kg), measured 30 to 106
JOULES_PER_ML_OXYGEN = 20.0

# Pool: (share of blood, share of the resting metabolism, resting share of the body flow).
# The shares are chosen here.
POOLS = {
    "right_atrium": (0.15, 0, 0),  # with sinus venosus and the great veins
    "left_atrium": (0.05, 0, 0),
    "aorta": (0.15, 0, 0),  # with the carotid and systemic arches
    "lung_arch": (0.04, 0, 0),
    "lungs": (0.06, 0, 0),
    "skin": (0.12, 0.05, 0.20),
    "brain": (0.03, 0.10, 0.08),
    "forelimbs": (0.05, 0.07, 0.07),
    "trunk": (0.12, 0.20, 0.20),
    "gut": (0.07, 0.10, 0.20),
    "liver": (0.06, 0.20, 0.00),  # shortcut: fed by portal blood only, its small artery is left out
    "kidneys": (0.03, 0.10, 0.10),
    "hindlimbs": (0.05, 0.08, 0.08),
    "tail": (0.02, 0.10, 0.07),
}
NAMES = list(POOLS)
INDEX = {name: i for i, name in enumerate(NAMES)}
TISSUES = [name for name, (_, _, flow) in POOLS.items() if flow]
# Where blood goes after a tissue: (from, to, share)
VEINS = [
    ("brain", "right_atrium", 1), ("forelimbs", "right_atrium", 1), ("trunk", "right_atrium", 1),
    ("skin", "right_atrium", 1),  # lateral vein, subclavian vein, duct of Cuvier
    ("gut", "liver", 1),  # hepatic portal vein
    ("tail", "kidneys", 1),  # caudal vein, then Jacobson's veins: the renal portal system
    ("hindlimbs", "kidneys", 0.5), ("hindlimbs", "liver", 0.5),  # iliac vein or abdominal vein
    ("liver", "right_atrium", 1), ("kidneys", "right_atrium", 1),  # postcaval vein
]
SPIRAL_VALVE = 0.8  # share of the lung flow that is taken from the right atrium (chosen)


class Circulation:
    def __init__(self, resting_power, saturation=0.8):
        shares = np.array([POOLS[n] for n in NAMES])
        self.volume = BLOOD_VOLUME * shares[:, 0] / shares[:, 0].sum()
        self.resting = resting_power * shares[:, 1]
        self.resting_flow = shares[:, 2]
        self.content = np.full(len(NAMES), saturation * CAPACITY)  # ml oxygen per ml blood
        self.supplied = np.ones(len(NAMES))  # share of the oxygen demand that is met
        self.flow = {}

    def saturation(self, name):
        return self.content[INDEX[name]] / CAPACITY

    def step(self, dt, muscle_heat, heart_rate, lung_oxygen_pressure):
        """muscle_heat: extra W per region. Returns the oxygen taken from the lungs in ml."""
        demand = self.resting.copy()
        for region, watts in muscle_heat.items():
            demand[INDEX[region]] += watts
        # Vessels open where the work is.
        opening = self.resting_flow * np.where(self.resting > 0, demand / np.maximum(self.resting, 1e-9), 1)
        opening[INDEX["brain"]] = self.resting_flow[INDEX["brain"]] * opening.sum()  # never robbed
        total = heart_rate * STROKE_VOLUME
        to_lungs = total * (0.25 + 0.3 * lung_oxygen_pressure)  # an empty lung gets less blood (chosen)
        to_body = total - to_lungs
        body_flow = to_body * opening / opening.sum()

        c, i = self.content, INDEX
        gain = np.zeros(len(c))  # ml oxygen per s

        def move(source, target, flow, content=None):
            amount = flow * (c[i[source]] if content is None else content)
            gain[i[source]] -= amount
            gain[i[target]] += amount

        # The undivided ventricle: the spiral valve sends the poorest blood to the lungs.
        from_right = min(SPIRAL_VALVE * to_lungs, to_body)
        move("right_atrium", "lung_arch", from_right)
        move("left_atrium", "lung_arch", to_lungs - from_right)
        move("right_atrium", "aorta", to_body - from_right)
        move("left_atrium", "aorta", from_right)
        move("lung_arch", "lungs", to_lungs)
        move("lungs", "left_atrium", to_lungs)
        through = body_flow.copy()
        for name in TISSUES:
            move("aorta", name, body_flow[i[name]])
        for source, target, share in VEINS:  # ordered so that portal inflow is complete before use
            flow = share * through[i[source]]
            if target != "right_atrium":
                through[i[target]] += flow
            move(source, target, flow)
        self.flow = {"heart": total, "lungs": to_lungs, **{n: through[i[n]] for n in NAMES if through[i[n]]}}

        self.supplied = c / (c + 0.003)
        gain -= demand / JOULES_PER_ML_OXYGEN * self.supplied
        # Gas moves until blood and surroundings are in balance.
        gain[i["skin"]] += 0.012 * (CAPACITY - c[i["skin"]])
        from_lungs = 0.15 * max(0.0, lung_oxygen_pressure * CAPACITY - c[i["lungs"]])
        gain[i["lungs"]] += from_lungs
        self.content = np.clip(c + dt * gain / self.volume, 0, CAPACITY)
        return from_lungs * dt

    @property
    def oxygen(self):
        return float(self.content @ self.volume)  # ml
