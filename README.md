# Digital Salamander

A simulated salamander, built nerve by nerve and muscle by muscle. The model animal is the Iberian ribbed newt (*Pleurodeles waltl*). An artificial spinal cord drives 102 muscles in the [MuJoCo](https://mujoco.org) physics simulator, and a simulated heart supplies them with oxygen. No walking or swimming motion is recorded: a single number from the brain stem decides which one emerges.

![The salamander walks into the water and swims, shown as skin, muscles, blood and skeleton](docs/salamander.gif)

![Close-up of the walking animal in six views](docs/anatomy.jpg)

**The question behind it: which spinal cord survives best in which pond?** The goal is an ecosystem in which you can change the nerves, the body or the land and see what happens.

![The swamp with the newt and eight other species](docs/swamp.jpg)

The newt lives in a marsh with small rivers, modelled on Doñana in the south of Spain. Water splits around islands and boulders, drops sand and silt where it slows down, and carries whoever swims. 738 animals of nine species live here: midge larvae, snails, tadpoles, damselflies, dragonfly larvae, frogs, viperine snakes, herons and the newt. They sleep, wait, search, hunt, graze and hide, by day or by night, each in the way of its kind: the heron stands still until something swims past, the midge larva feeds from its mud tube, the damselfly sleeps on a stem. They also react to each other: they bump into one another, look up, startle, chase rivals away, get bored and move on, and each one has its own character. Every trip has a reason. Snakes, frogs and damselflies warm up in the sun, the newt and the midge larva keep to the shade, and whoever has just escaped stays nervous and looks for cover. The weather changes too: sun, haze, clouds, morning fog, rain and thunderstorms. In a storm damselflies sit it out between the reeds, and newts walk on land only when it is wet. How they do it is written down by hand. When they do it is decided by a tiny brain that evolved for each species on its own. [How the swamp works](ECOSYSTEM.md)

## Run it

You need [uv](https://docs.astral.sh/uv/). The video option also needs `ffmpeg`, and pictures need a graphics card with OpenGL 4.1. The numbers work without one.

```sh
uv run salamander.py                    # walking and swimming speeds
uv run salamander.py --muscles          # when each leg muscle fires, compared with living animals
uv run salamander.py --video            # writes salamander.mp4 and the pictures in docs/
uv run salamander.py --live             # live window; drag to turn, scroll to come closer
uv run ecosystem.py                     # what did the animals do? One day in eight swamps, in words and numbers
uv run ecosystem.py --stormy            # the same in a storm; also --sunny, --hazy, --cloudy, --foggy, --rainy
uv run nature.py                        # do the animals live as real ones do? A comparison with known facts
uv run ecosystem.py --video             # writes ecosystem.mp4: the whole swamp
uv run ecosystem.py --live              # the swamp in a live window, arrow keys choose the animal
uv run --with pytest --with pytest-xdist pytest -n 4    # tests
```

In the live window, press V to change between skin, muscles, skeleton, nerves, blood and organs. The first start of the swamp takes one to two minutes, because land, plants and animals are calculated then. After that it takes a few seconds.

## How it works

| File | What it holds |
|---|---|
| [`spinal_cord.py`](spinal_cord.py) | 16 oscillators for the body and 4 for the legs |
| [`muscles.py`](muscles.py) | attachment points, strength and action of every muscle |
| [`circulation.py`](circulation.py) | heart, vessels and the oxygen in the blood |
| [`organs.py`](organs.py) | breathing, heartbeat, digestion and floating |
| [`body.py`](body.py), [`outline.py`](outline.py) | masses, joints, shore and body measurements |
| [`anatomy.py`](anatomy.py) | everything you see: skin, bones, muscles, vessels, nerves and organs |
| [`sculpt.py`](sculpt.py) | turns simple shapes into smooth surfaces |
| [`salamander.py`](salamander.py) | puts them together, plus a few reflexes |
| [`landscape.py`](landscape.py) | islands, rivers, pools, current and the sediment it leaves |
| [`weather.py`](weather.py) | sun, haze, clouds, fog, rain and thunderstorms |
| [`nature.py`](nature.py) | compares what the animals do with facts from studies |
| [`swamp.py`](swamp.py) | plants, trees, dead wood and how the land looks |
| [`scene.py`](scene.py) | chooses what the camera sees, and lets leaves and foam drift |
| [`renderer.py`](renderer.py), [`shaders.glsl`](shaders.glsl) | light, shadows, water, fog and what surfaces are like |
| [`window.py`](window.py) | the live window |
| [`wildlife.py`](wildlife.py) | the nine species: senses, hunger, who eats whom |
| [`instincts.py`](instincts.py) | the small brains and their evolution |
| [`creatures.py`](creatures.py) | how the other eight species look |
| [`puppets.py`](puppets.py) | how they move |
| [`ecosystem.py`](ecosystem.py) | the newt and all others in one swamp, film and live window |
| [`keep.py`](keep.py) | keeps slow results on disk |

[ANATOMY.md](ANATOMY.md) lists every muscle and vessel with its source. [RENDERING.md](RENDERING.md) explains how the pictures are made.

**Nerves.** At low drive the leg oscillators are active. They are slower than the body and force it into the S-shaped standing wave of a walking salamander, while diagonal legs step together. Above a drive of 3 the leg oscillators fall silent. The body is then free to form its own faster wave from head to tail, and the animal swims with its legs swept back.

![Oscillator bursts while walking and then swimming](docs/spinal_cord.png)

**Steering.** To turn, the brain stem drives the oscillators of one side more than those of the other. At full turn the animal walks a curve of about 12° per second and swims one of about 37° per second.

**Muscles.** There are no motors in the joints. The spinal cord asks for a posture, and every muscle that is longer than it would be in that posture pulls, like in a stretch reflex.

**Legs.** On land a foot is down for 77 % of a step, the share reported for the hind legs of this species. The upper leg swings, lifts and twists around its own axis. Such a twist is described for the thigh of living salamanders. Head, trunk and hips stay off the ground and only the tail drags. Legs and body are solid to each other, and the tests check that the legs never enter the trunk. While swimming, a balance reflex twists the front legs against a sideways tilt. Without it the animal rolls over at full speed.

**Breathing.** Salamanders have no diaphragm. Muscles lower and raise the floor of the mouth and pump the air into the lungs, and the model does the same. Without these muscles it gets no fresh air. The rhythm of two strokes per second and the depth of about 2 mm follow measurements in the fire salamander.

**Blood and organs.** Work uses oxygen, and the heart beats faster to deliver it. Muscles that run short get weak. When the blood runs low, the animal comes up, rests at the surface, breathes and dives again. To dive it lets out some air, but only so much that it can still swim up without it. From 0.4 m depth it needs about 30 seconds to reach the surface. Food in the stomach refills the energy reserves. When they are empty, the animal stops. Liver and kidneys are part of the blood circuit but do nothing else yet.

**Features of the species.** Broad flat head, granular skin, golden eyes, four toes in front and five behind, a tall paddle-shaped tail with an orange edge, and a row of orange warts that sit exactly over the tips of the ribs. A threatened ribbed newt pushes its ribs out through these warts. The model does not do that yet.

## Results

All numbers are **simulated**. The body is 20 cm long and weighs 39 g.

| Gait | Drive | Frequency (Hz) | Speed (body lengths/s) | Stride (body lengths/cycle) |
|---|---|---|---|---|
| walk | 1.5 | 0.3 | 0.07 | 0.25 |
| walk | 2.0 | 0.4 | 0.11 | 0.28 |
| walk | 2.5 | 0.5 | 0.15 | 0.31 |
| walk | 3.0 | 0.6 | 0.20 | 0.33 |
| swim | 3.5 | 1.0 | 0.14 | 0.15 |
| swim | 4.0 | 1.1 | 0.18 | 0.17 |
| swim | 4.5 | 1.2 | 0.22 | 0.18 |
| swim | 5.0 | 1.3 | 0.25 | 0.19 |

For comparison, the 2007 paper gives 0.1 to 0.4 body lengths/s for walking and 0.4 to 1.2 for swimming in the real animal. Walking falls in that range, except at the lowest drive, which is just below it. Swimming is clearly slower, partly because the legs stick out into the water and partly because the model uses the lower frequencies of the paper's robot (0.9 to 1.3 Hz instead of 1.6 to 2.9 Hz).

The timing of 8 leg muscles can be compared with recordings from living salamanders. In 7 of them the main activity falls into the same part of the step, swing or stance. This is partly a fit: the movement of the front legs was chosen with these recordings in view. [Details](ANATOMY.md#does-the-timing-match-living-animals)

## What is and is not from the papers

- **From the 2007 paper:** the oscillator equations, 16 body and 4 leg oscillators, the drive limits (1 to 3 for legs, 1 to 5 for the body), the frequencies, a swimming wave of one body length, and one-way connections from legs to body that are stronger than those within the body.
- **Chosen here:** the exact coupling strengths, joint amplitudes, the path of the legs, reflex strength, the balance reflex, muscle forces, friction, and how blood flow is shared. Several organ values are rough estimates. Do not read absolute survival times from this model; compare variants with each other.
- **Simplified:** the water is MuJoCo's ellipsoid approximation without a wake. In the swamp it flows, but at one speed for the whole body. Hands and feet turn at the ankle, but fingers and toes are stiff. The surfaces you see follow the moving parts and have no weight of their own. The energy cost of walking and swimming has not been checked against measurements.

## Roadmap

- [x] Oscillators that take turns, and a chain that swims
- [x] Four legs that walk
- [x] Switching between walking and swimming by changing only the drive
- [x] Breathing, energy and floating
- [x] 102 muscles instead of motors, and a blood circuit
- [x] Skeleton, vessels, nerves and organs in detail; breathing with the throat
- [x] Steering, simple senses and hunting
- [x] A swamp with rivers, plants, prey and enemies, each species with its own evolved instincts
- [x] Day and night; animals that sleep, wait in ambush, hunt and eat
- [x] Animals that notice, avoid, startle and chase each other, with a character of their own
- [x] Its own renderer: wet skin, soft shadows, caustics, reflections and fog
- [ ] Species that evolve against each other
- [ ] Experiments: many ponds, many spinal cords, who survives?

## References

- A. J. Ijspeert, A. Crespi, D. Ryczko, J.-M. Cabelguen, "From swimming to walking with a salamander robot driven by a spinal cord model", *Science* 315, 1416 (2007). [doi:10.1126/science.1138353](https://doi.org/10.1126/science.1138353)
- A. Crespi, K. Karakasiliotis, A. Guignard, A. J. Ijspeert, "Salamandra robotica II: an amphibious robot to study salamander-like swimming and walking gaits". [EPFL copy](https://infoscience.epfl.ch/server/api/core/bitstreams/adb9a2b4-f12a-41e1-b56c-873910f4a3a5/content)

The anatomy sources are listed in [ANATOMY.md](ANATOMY.md#sources).

## License

[MIT](LICENSE)
