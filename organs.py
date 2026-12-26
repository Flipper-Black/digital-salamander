"""Breathing, heartbeat, digestion and floating. Blood is in circulation.py.

Values without a source in the comment are rough estimates chosen here for a 40 g amphibian.
"""
import numpy as np

from circulation import INDEX, Circulation

RESTING_POWER = 0.011  # W
MUSCLE_EFFICIENCY = 0.25  # usual textbook value for muscle
AIR_OXYGEN = 0.21
LUNG_MAX = 4.0  # ml
STOMACH_CAPACITY = 2000.0  # J
RESERVE_CAPACITY = 20000.0  # J, sugar in the liver and about half a gram of fat
DIGESTION = 0.05  # W
DIVING_WEIGHT = 0.15  # ml of air less than it needs to hover (chosen: with less it hardly leaves the surface)


class Organs:
    def __init__(self, saturation=0.8, stomach=1000.0, reserve=RESERVE_CAPACITY / 2):
        self.blood = Circulation(RESTING_POWER, saturation)
        self.stomach, self.reserve = stomach, reserve
        self.lung_volume = 1.5  # ml, enough to float
        self.lung_oxygen = saturation * AIR_OXYGEN * self.lung_volume  # ml
        self.heart_rate = 0.5  # Hz
        self.heart_phase = 0.0
        self.power = RESTING_POWER
        self.needs_air = False
        self.glottis_open = False

    def step(self, dt, muscle_heat, inhaled):
        """muscle_heat is what the muscles of each region burn in W, inhaled the air from the throat in ml."""
        demand = RESTING_POWER + sum(muscle_heat.values())
        self.power += dt / 5 * (demand - self.power)  # smooth over about 5 s
        self.heart_rate = min(0.5 * (self.power / RESTING_POWER) ** 0.5, 1.5)
        self.heart_phase += 2 * np.pi * self.heart_rate * dt

        full = AIR_OXYGEN * max(self.lung_volume, 0.1)
        # Most throat strokes only stir the air in the mouth. The lungs open when they need fresh air.
        self.glottis_open = self.lung_oxygen < (0.97 if self.glottis_open else 0.85) * full
        if self.glottis_open:
            self.lung_oxygen += min(inhaled / max(self.lung_volume, 0.1), 1) * (full - self.lung_oxygen)
        pressure = min(self.lung_oxygen / full, 1.0)
        taken = self.blood.step(dt, muscle_heat, self.heart_rate, pressure)
        self.lung_oxygen = max(self.lung_oxygen - taken, 0.0)
        # Sensed in the arteries. Go up when low, stay up until the blood is rich again.
        self.needs_air = self.blood.saturation("aorta") < (0.65 if self.needs_air else 0.5)

        digested = min(self.stomach, DIGESTION * dt)
        self.stomach -= digested
        self.reserve = np.clip(self.reserve + digested - demand * dt, 0, RESERVE_CAPACITY)

    def float_to(self, dt, height_error, vertical_speed, neutral_volume, inhaled):
        """Rise by swallowing air at the surface, sink by letting some out (ml, m). No refill under water.

        It never lets out so much that it could not swim up again.
        """
        lowest = neutral_volume - 0.3 - DIVING_WEIGHT  # 0.3: see below
        wanted = np.clip(neutral_volume + 15 * height_error - 15 * vertical_speed, lowest, LUNG_MAX)
        change = wanted - self.lung_volume
        if change > 0:
            change = min(change, inhaled)
            self.lung_oxygen += AIR_OXYGEN * change
        else:
            # Only when clearly too light, otherwise every wobble would cost air.
            change = min(change + 0.3, 0) * dt / 0.3
            self.lung_oxygen *= 1 + change / self.lung_volume  # the air takes its oxygen along
        self.lung_volume += change

    def strength(self, region):
        """Muscles without oxygen get weak; without energy they stop."""
        return 0.0 if self.reserve <= 0 else self.blood.supplied[INDEX[region]]

    @property
    def exhausted(self):
        return self.reserve <= 0 or self.blood.saturation("brain") < 0.05
