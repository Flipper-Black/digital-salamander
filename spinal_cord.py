"""Artificial spinal cord: coupled phase oscillators with controlled amplitude.

Equations and drive thresholds: Ijspeert et al., Science 315, 1416 (2007).
"""
import numpy as np

SEGMENTS = 8  # one left and one right oscillator each, 16 in total as in the paper
LIMBS = 4  # front left, front right, hind left, hind right
DRIVE_MIN, DRIVE_MAX = 1.0, 5.0  # outside this range the body oscillators are silent
LIMB_DRIVE_MAX = 3.0  # above this the limb oscillators fall silent and swimming takes over

# Not given in the main paper (they are in its supplement), so chosen here.
COUPLING = 10.0
LIMB_TO_BODY = 30.0  # the paper only says: stronger than the coupling inside the body
AMPLITUDE_RATE = 20.0
# Largest difference between the two sides in a turn, by trial. In water more would press the toes into the tail.
STEER_WALK, STEER_SWIM = 1.0, 0.5
DUTY_FACTOR = 0.77  # share of a step with the foot down: hind legs of P. waltl (Karakasiliotis 2013, in Pierce 2020)
# One step on land in degrees: front left, front right, hind left, hind right. Found by trial. The front
# legs were chosen so that their muscles fire as recorded in living salamanders.
SWING_LIFT = np.array([30, 30, 40, 40])
STANCE_PRESS = np.array([10, 10, 5, 5])  # a standing leg pushes down, which carries the body
ROLL_MIDDLE = np.array([0, 0, 10, 10])
STEP_ROLL = np.array([20, 20, 35, 35])  # twist of the upper leg to each side of its middle
TURN_REACH = 30  # degrees that the legs on the inner side of a swimming turn reach forward, away from the tail
# Legs while swimming: swing, lift, roll, bend, ankle in degrees. Found by trial:
# swept back, outside the body, and level. Front legs that hang down make the animal roll over.
FOLDED = np.array([(-30, 20, 0, -30, 10)] * 2 + [(-54, 5, 36, 28, -50)] * 2)


def body_response(drive):
    """Drive from the brain stem -> (frequency in Hz, target amplitude in rad)."""
    if not DRIVE_MIN <= drive <= DRIVE_MAX:
        return 0.0, 0.0
    frequency = 0.3 + 0.2 * drive  # the line through the paper's 0.9 Hz (d=3) and 1.3 Hz (d=5)
    # Chosen: left minus right swings the joint by 2 * amplitude, so 10 to 30 degrees.
    joint_swing = np.radians(10 + 20 * (drive - DRIVE_MIN) / (DRIVE_MAX - DRIVE_MIN))
    return frequency, joint_swing / 2


def limb_response(drive):
    """Slower than the body at the same drive: 0.2 Hz (d=1) to 0.6 Hz (d=3) as in the paper."""
    if not DRIVE_MIN <= drive <= LIMB_DRIVE_MAX:
        return 0.0, 0.0
    return 0.2 * drive, np.radians(20 + 7.5 * (drive - DRIVE_MIN))  # chosen: 20 to 35 degrees


class SpinalCord:
    """Oscillators 0..n-1: left side from head to tail. n..2n-1: right side. Last four: limbs."""

    def __init__(self, segments=SEGMENTS, waves=1.0, coupling=COUPLING, seed=0, limb_bias=np.pi):
        self.segments = n = segments
        total = 2 * n + LIMBS
        self.weight = np.zeros((total, total))
        self.bias = np.zeros((total, total))  # bias[i, j] = wanted phase of j minus phase of i

        def connect(i, j, bias):
            self.weight[i, j] = self.weight[j, i] = coupling
            self.bias[i, j], self.bias[j, i] = bias, -bias

        for i in range(n):
            connect(i, i + n, np.pi)  # left and right take turns
        for i in range(n - 1):
            for side in (0, n):  # each segment lags the one in front of it
                connect(i + side, i + 1 + side, -2 * np.pi * waves / n)

        front_left, front_right, hind_left, hind_right = range(2 * n, total)
        for i, j in ((front_left, front_right), (hind_left, hind_right),
                     (front_left, hind_left), (front_right, hind_right)):
            connect(i, j, np.pi)  # diagonal legs step together
        # One way only: front legs set the rhythm of the trunk, hind legs that of the tail.
        for i in range(n):
            for side, limb in ((0, front_left), (n, front_right)):
                limb += 0 if i < n // 2 else 2
                self.weight[i + side, limb] = LIMB_TO_BODY
                # A side is stretched while its front leg reaches forward: longer steps.
                self.bias[i + side, limb] = limb_bias

        self.phase = np.random.default_rng(seed).uniform(0, 2 * np.pi, total)
        self.amplitude = np.zeros(total)
        self.amplitude_velocity = np.zeros(total)
        self.turn = 0.0

    def step(self, dt, drive, turn=0.0):
        """turn from -1 (right) to 1 (left): one side of the body is driven more than the other."""
        self.turn += dt / 0.2 * (turn - self.turn)
        body, limb = body_response(drive), limb_response(drive)
        frequency, target = np.repeat(np.array([body, limb]), [2 * self.segments, LIMBS], axis=0).T
        steer = turn * (STEER_WALK if drive <= LIMB_DRIVE_MAX else STEER_SWIM)
        target[:self.segments] *= 1 + steer
        target[self.segments:2 * self.segments] *= 1 - steer
        difference = self.phase[None, :] - self.phase[:, None] - self.bias
        phase_velocity = 2 * np.pi * frequency + (
            self.weight * self.amplitude[None, :] * np.sin(difference)
        ).sum(axis=1)
        a = AMPLITUDE_RATE
        self.amplitude_velocity += dt * a * (
            a / 4 * (target - self.amplitude) - self.amplitude_velocity
        )
        self.amplitude += dt * self.amplitude_velocity
        self.phase += dt * phase_velocity

    @property
    def bursts(self):
        return self.amplitude * (1 + np.cos(self.phase))

    @property
    def joint_targets(self):
        """Muscles only pull, so each joint follows left minus right."""
        x = self.bursts
        n = self.segments
        return x[:n] - x[n : 2 * n]

    @property
    def step_phase(self):
        """Where each leg is in its step: 0 to pi on the ground, pi to 2 pi in the air.

        The oscillators run evenly. Feet stay on the ground longer than in the air, so time is
        stretched during stance and squeezed during swing.
        """
        half = (self.phase[2 * self.segments:] - np.pi / 2) / 2
        squeeze = np.tan(np.pi / 2 * (1 - DUTY_FACTOR))
        return (np.pi / 2 + 2 * np.arctan2(squeeze * np.sin(half), np.cos(half))) % (2 * np.pi)

    @property
    def leg_targets(self):
        """(swing, lift, roll, bend, ankle) in rad for each leg.

        swing is positive forward, roll turns the foot back, bend stretches elbow or knee.
        """
        n = 2 * self.segments
        phase, amplitude = self.step_phase, self.amplitude[n:]
        walking = np.clip(amplitude / np.radians(20), 0, 1)
        # Muscles of the body active but the legs silent means swimming: fold the legs back.
        folded = np.clip(self.amplitude[:n].mean() / np.radians(5), 0, 1) * (1 - walking)
        swing = amplitude * np.cos(phase)
        lift = walking * np.radians(np.where(phase > np.pi, SWING_LIFT, STANCE_PRESS) * -np.sin(phase))
        # The thigh turns while the foot is on the ground, which pushes the body forward.
        roll = walking * np.radians(ROLL_MIDDLE - STEP_ROLL * np.cos(phase))
        # The elbow stretches at both ends of a step, so the foot stays on a straight track.
        bend = np.radians(12) * walking * np.cos(phase) ** 2
        steps = np.stack([swing, lift, roll, bend, -lift - bend], axis=1)  # soles stay level
        swept = np.radians(FOLDED)
        swept[:, 0] += np.radians(TURN_REACH) * np.maximum(self.turn * np.array([1, -1, 1, -1]), 0)
        return steps + folded[:, None] * swept
