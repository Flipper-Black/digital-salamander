# The swamp and its animals

The ribbed newt lives here with eight other species in a marsh with small rivers. Each species has its own instincts, and each set of instincts evolved on its own. Everything on this page is **simulated**. Where a number is called *chosen*, no source was found for it.

![The swamp and its inhabitants](docs/swamp.jpg)

## The land

The model is the Doñana marsh in the south of Spain, where *Pleurodeles waltl* and the water frog *Pelophylax perezi* both live [8]. People there have names for the parts of the marsh: *caños* are its channels, *lucios* its open pools, *vetas* the low islands that stay dry [9]. This swamp has all three. It is a small invented piece, not a map of a real place.

The animals live on 18 by 15 metres, and the marsh goes on to the horizon. About 71 % of their land is under water, most of it only ankle-deep. The deepest pool has 0.45 m, and the highest island rises 0.26 m above the ground next to the water. The newt breeds in small, still waters, permanent or temporary, with or without plants [1]. A Spanish university collection also names streams and slow-flowing brooks as its habitat [7].

The courses of five small rivers, eight pools and the shape of the islands are invented. [`landscape.py`](landscape.py) works out the rest from them:

1. **Water.** 24 litres per second flow in from the west, and the same amount must flow out in the east. The water follows the slope of its surface. It is fast where it is deep and slow between reeds, and it splits and joins again around the islands. The result is about 7 cm/s in the rivers (median, 33 in the fastest places), 0.4 cm/s in the pools and almost nothing in the flooded marsh.
2. **Sediment.** Floods carry sand and silt, with five times as much water that stands 5 cm higher. Grains stay in the water while it is fast and settle where it slows down, sand before silt.
3. **Again.** The new ground changes the flow, so both steps repeat 12 times. Sand banks up to 9 cm high grow where rivers enter pools or leave their banks. Up to 4 cm of silt lie where the water rests.

The look follows from these maps: gravel where the water is fast, pale sand on the banks, dark mud and dead leaves where it stands still, bare earth on steep edges. Light streaks, leaves and flakes of foam drift with the calculated current and show where the water runs.

Every one or two metres a river has a riffle, as real streams do: a gravel bar on one side reaches almost up to the surface, and the water runs through a deeper passage on the other. 272 boulders lie in the rivers, most of them in these riffles. The largest are half a metre long, and 99 rise above the water. Between them lie 300 patches of cobbles and 420 of gravel. The boulders are solid: the water flows around them, animals cannot walk through them, and the space beside them is a hiding place. Number and positions are chosen.

Plants stand where depth, current and ground suit them. Reed fills the shallow, slow water, with reedmace and bulrush at the pools. Water lilies and duckweed need still water, and pondweed trails in the current. Yellow iris, rushes and tussocks of sedge follow the edges, grass and rockrose the islands. Willows, ash trees and tamarisks stand on them, and dead trunks lie across the water. Plants and dead wood hide animals. Algae grow on the bottom, but hardly on the moving sand, and grow back after they are eaten. Tiny flies (gnats) hang over the shore.

**The current acts on the animals.** It carries everything that swims, less so near the bottom. Snails and midge larvae hold on, and the heron stands. Whoever drifts out at the lower end is gone, and a newcomer takes its place. The body of the newt feels the current as a push from the water in the physics simulator.

## Who eats whom

| Animal | Number | Eats | Source |
|---|---|---|---|
| Midge larva (*Chironomus*) | 310 | algae | |
| Ramshorn snail (*Planorbarius metidjensis*) | 90 | algae | |
| Tadpole (*Pelophylax perezi*) | 160 | algae | |
| Damselfly (*Ischnura graellsii*) | 80 | gnats | |
| Dragonfly larva (*Anax imperator*) | 45 | tadpoles, midge larvae | [2] for tadpoles |
| Iberian water frog (*Pelophylax perezi*) | 36 | damselflies, gnats | |
| Ribbed newt (*Pleurodeles waltl*) | 8 | midge larvae, tadpoles, snails | [3], for its larvae |
| Viperine snake (*Natrix maura*) | 6 | tadpoles, frogs, the newt | [4] for frogs and tadpoles |
| Grey heron (*Ardea cinerea*) | 3 | tadpoles, frogs, the newt, the snake | |

That makes 738 animals on 270 square metres. For the small ones this is still thin. In good places tadpoles of other frogs reach 600 to 800 per square metre [23]; here there is not even one. The snakes are within the range reported for the species, which goes from about one per hectare in rice fields to 4,800 along a river [24]; six here correspond to 220. Three herons on such a small area are more than in nature. The numbers are chosen so that the swamp is about as crowded as the worlds in which the animals evolved, and so that a day can be calculated within a minute.

Rows without a source follow general knowledge about these animals. The diet of the adult newt was not found, so it eats what its larvae are reported to eat.

## How they look

Every animal is built like the visible newt: a closed skin on a row of joints, sculpted from simple shapes. They have between 10,000 and 66,000 surface points each, the newt 145,000. [`creatures.py`](creatures.py) holds their shapes, [`puppets.py`](puppets.py) their movements.

| Animal | What to look for | Source |
|---|---|---|
| Midge larva | blood-red body in 12 segments, brown head with eye spots and jaws, stumpy legs with hooks, two pairs of tubules near the tail | [10] |
| Ramshorn snail | flat spiral shell with growth lines and algae, two long feelers with the eyes at their base | |
| Tadpole | coiled gut that shows through the belly, horny beak, breathing hole on the left side only, clear tail fins with spots, first hind legs | |
| Damselfly | blue eighth segment, two-coloured wing spots, four wings with a net of veins, spiny legs that catch like a basket | [11] |
| Dragonfly larva | wing cases, thorns on segments 7 to 9, a folding mask that shoots out at its prey | [12] |
| Water frog | light line along the back, two ridges, dark bars on the legs, webbed feet, a throat that pumps air | [13] |
| Viperine snake | 21 rows of keeled scales, zigzag on the back, eyespots on the sides, plates on the head, forked tongue | [14] |
| Grey heron | overlapping feathers, black band over the eye with two long plumes, black streaks on the neck, S-shaped neck that shoots forward | [15] |

Rows without a source are drawn from general knowledge, and so are all proportions. The movements are drawn to fit the path of each animal; they do not come from muscles. Only the first newt has muscles, organs and nerves inside. The other seven wear its skin, but walk and swim by simple rules. The damselfly beats its wings more slowly than a real one, so that you can see it.

## Behaviour

Every animal can do a few of seven things: sleep, wait, search, hunt, graze, hide and travel. An eighth, chasing a rival away, is a reflex. Two questions are kept apart, as in the study of animal behaviour:

- **How** an animal does something is inborn. It is written down by hand in [`wildlife.py`](wildlife.py): a hunting heron stalks slowly, a frightened midge larva pulls back into its tube, a damselfly sleeps on the tip of a stem.
- **When** it does what is decided by its brain, and that has evolved. The strongest of its urges wins, with a small lead for what it is doing already. Sleep is where the inborn rules help: whoever finds no good bed asks for less and less, and after about 15 seconds lies down where it is.

Nobody tells the heron to wait. The world only has rules that hold in nature too, and under them waiting pays:

- Prey notices what moves. A heron that stands still is seen much later than one that walks. Who grazes is seen more easily than who sleeps.
- Who moves sees less, and who strikes from standstill hits more often.
- Surprise counts. Prey that has noticed the hunter dodges and is hit only about a third as often. Frightened prey presses itself between plants, where it is hard to see and to get.
- A wading heron makes waves, larger ones the faster it goes. They frighten the prey around it and hide what is under the water. Wading also costs it more energy than standing.
- A strike of the heron or the snake frightens its prey within 40 cm, whether it hits or not. After that it is quiet for a while.
- Swallowing takes time. A heron needs two and a half seconds for a tadpole and nine for a snake.

**Together.** In the first version the animals only noticed prey and enemies. A frog could walk through a newt, and both ignored it. Now everybody notices everybody:

- **Bodies are solid.** Each one is a line with a thickness. If two touch, the lighter one gives way more. Being touched wakes a sleeper, and a long animal also feels it at its trunk and tail. Others can push the physical newt too, with 71 mN at most.
- **They look up.** An animal turns its head to whoever stands out most, because it moves, comes closer or is large.
- **They startle.** If something that is not much lighter would be there within about a second, the animal flees from it, even if it is no enemy. When nothing happens it gets used to it.
- **Rivals.** Herons, frogs, damselflies and dragonfly larvae keep a distance from their own kind. If one comes too close, the bolder and better fed one chases it away, and the loser looks for another place. Then there is peace for a while.
- **Swarms.** A hunter hits less often when its prey is surrounded by others of its kind.
- **They move on.** Whoever stays in one place gets bored, sooner when it is hungry, and sets out for another one. It picks one with a free way there, prefers places where it has eaten and avoids those where it was frightened or where rivals sit. This wanderlust is inborn: on its way an animal can still hunt, hide, sleep, and eat when it is hungry, but it cannot loaf about. In a first version wanderlust was only a weak urge, and evolution bred brains that ignored it and stayed at home. Whoever gets stuck gives up.
- **No two are alike.** Every animal is born with its own boldness and liveliness. They decide how easily it startles, who wins a quarrel and how soon it is bored.

These rules are inborn and chosen. The brain notices all of it and decides what to make of it. It also sets the pace and can steer to one side.

**Day and night.** A day lasts four minutes, so an hour takes ten seconds. In the dark, animals that hunt by sight see less, and the gnats are gone. Being awake makes tired, sleep rests. Two things decide whether an animal can fall asleep: how tired it is, and its inner clock. The clock is inborn: the newt and the midge larva are active at night, the tadpole, the damselfly, the frog, the snake and the heron by day, the dragonfly larva around sunrise and sunset, and the snail has no fixed time. That fits what was found about the newt [18], the midge larva [21], the dragonfly larva [20] and the snail [22]. One case is simplified: adult newts in the water can also be active by day [19].

**Warmth and light.** The sun rises in the east and sets in the west, and the shadows of trees and reeds move with it. They are calculated from the leaves you see. Every animal except the heron takes on the temperature of the place where it is, large ones more slowly. In the shade the air has between 14 and 26 °C, and full sun adds up to 9. Shallow water in the sun gets warm, while a deep pool stays at 18 to 20 °C all day.

Each species has a temperature it likes: the snake 26 °C and the damselfly 27, the newt and the midge larva only 18. Up to 1.5 °C away from it an animal feels fine. Further away it gets uneasy, runs and strikes worse and eats more slowly. Warmth also makes hungry, twice as fast for every 10 °C. The newt, the midge larva and, less so, the dragonfly larva avoid bright light as well.

These temperatures are chosen for a mild day in spring. Studies support the direction for some of the animals or their relatives. Viperine snakes bask, and are active with a body temperature of about 14 to 35 °C [25]. The marsh frog, a close relative of the water frog here, prefers more warmth than its pond offers [26], but water frogs differ: one species basks by day, another rarely does [27]. Tadpoles of an American frog choose warm water, which is shallow and has more predators [28]. A related ramshorn snail picks its temperature too [29], and related damselflies look for shade when it is hot [30]. For the newt, the midge larva and the dragonfly larva nothing was found.

**Weather.** Every few hours the weather can change, as in spring: sunny, hazy, cloudy, foggy, rainy or stormy. Over many days about 46 % of the time is sunny, 25 % cloudy, 13 % rainy, 9 % hazy, 6 % foggy and 2 % stormy. Fog comes only in the early morning, more often after a rainy night, and the sun breaks it up before noon. Thunderstorms need the heat of the day. [`weather.py`](weather.py) holds these rules; all of its numbers are chosen, because no records of fog and thunderstorms in Doñana were found.

What the weather does to the swamp:

- Clouds take away the sun, make the day cooler and the night warmer. Rain cools the land and the shallow water, wind the animals that sit in the sun.
- After heavy rain the rivers run up to 80 % faster for some hours, and the water is muddy. The level of the water stays the same.
- Rain and wind break the surface, so a heron sees less and strikes worse. Studies of egrets found that wind and clouds change how well they strike [34]; the direction and the size are chosen here.
- Fog hides what is 50 metres away. These animals look about one metre far, so it hardly blinds them. They notice that it is cool, dim and damp.

What the animals do about it:

- **Damselflies** cannot fly in a storm or below 15 °C. They leave for the reeds before it gets that bad, and sit there until it is over. A related species stops flying in strong wind, heavy rain and below 15 °C [33]. Gnats do not swarm in wind and rain either, so frogs and damselflies go hungry for a while.
- **Newts** turn back at once from dry land. In rain and fog they may walk about on it. Real ribbed newts are active on land mostly in rainy or very humid nights [19], and cross it on rainy days [1].
- **Frogs and newts** get restless when it rains.
- **Snakes and herons** look for shelter under trees and between reeds. For the snake this is described of a relative [35]; for the heron it is chosen.
- **Thunder** startles everyone who is not under water, until they get used to it. This is chosen too.

**Fear** lasts longer than a fright. The fright is over after about a second and a half, but the animal stays nervous, and that fades to a third within 25 seconds, two and a half hours of its day. A nervous animal notices enemies sooner, keeps closer to cover and rather sets out for a safer place. Hunters also leave a scent that fades over some nine hours. Animals in the water, and the newt, can smell it and avoid such places. Biologists call this a *landscape of fear* [31]. Tadpoles were seen to avoid food where they noticed signs of predators [32].

**Every trip has a reason.** Whoever sets out compares 16 places around it with its own: how warm and bright they are, how much food is there, how dangerous they smell and whether there is cover. What improves most becomes the reason, and the report counts it: warmth, shade, food, safety, a bed, shelter, or nothing but curiosity. In a warmer, darker or safer place the animal stays until it feels better, 25 seconds at most. Who is badly off sees to that first and lets prey pass: a stiff snake has to get warm before it can hunt.

**Reflexes** come before every urge. A frightened animal hides or, like the heron, walks away, an exhausted one falls asleep, one without air comes up, and one with its mouth full stays where it is.

The rules for the heron needed several attempts. In the first version a walking heron ate as much as a standing one, because it simply caught the prey that fled in front of its feet. So its brain evolved to wade half of the day. Only when warned prey could dodge and wading cost energy did standing pay best. With fixed strategies, tested in 48 worlds with the rules of that time, a standing heron kept its stomach at 0.47, a wading one at 0.45 and a walking one at 0.39.

What the evolved animals do, in percent of their time, by day / at night:

| Animal | Sleeps | Waits | Searches | Hunts | Grazes | Hides | Travels |
|---|---|---|---|---|---|---|---|
| Midge larva | 47 / 19 |  |  |  | 34 / 55 | 0 / 0 | 19 / 26 |
| Ramshorn snail | 35 / 34 |  |  |  | 50 / 47 | 0 / 0 | 15 / 18 |
| Tadpole | 17 / 51 |  |  |  | 60 / 35 | 2 / 1 | 21 / 13 |
| Damselfly | 20 / 57 | 10 / 14 |  |  | 38 / 16 | 1 / 4 | 30 / 9 |
| Dragonfly larva | 39 / 46 | 3 / 2 | 20 / 18 | 8 / 3 |  | 0 / 0 | 30 / 31 |
| Water frog | 12 / 49 | 75 / 32 | 2 / 2 | 1 / 0 |  | 3 / 2 | 9 / 14 |
| Ribbed newt | 64 / 27 | 5 / 28 | 0 / 0 | 8 / 14 |  | 6 / 11 | 16 / 19 |
| Viperine snake | 23 / 67 | 7 / 5 | 18 / 8 | 6 / 1 |  | 2 / 1 | 43 / 18 |
| Grey heron | 14 / 50 | 45 / 29 | 0 / 0 | 11 / 3 |  |  | 29 / 18 |

Compared with nature:

- **Heron.** In a Tunisian marsh herons hunted mostly by standing and waiting, 68.5 % of the time [16]. Here the heron stands for about 44 % of its waking day, more than it does anything else. This needed an inborn rule: it leaves prey alone that is more than two reaches away. Before that rule it walked after everything it saw and stood for only 29 %.
- **Newt.** It rests by day and is active at night, as described for the species [18].
- **Snake.** Viperine snakes hunt both from ambush and by searching [17]. Here they do both too, but search far more. In the morning they sit in sunnier places than chance would give them.
- **Snail.** It sleeps for about a third of the time, day and night alike. Sleep of a related snail depends little on the time of day too [22].

`uv run nature.py` checks 14 such patterns in twelve swamps within about a minute. Their limits were fixed before the first run and never moved, but the rules of the animals were corrected until the patterns came out, so this is a check and no proof. Eleven of the 14 follow at least partly from rules written with the same sources in mind. The table shows 36 simulated days, three times what the command runs:

| Pattern | Simulated |
|---|---|
| Herons mostly stand and wait | 44 % of the time awake by day (Tunisia: 68.5 %) |
| Newts are active at night | 78 % active at night, 44 % by day |
| Newts walk on land only when it is wet | 3.9 % of them on land in rain or fog, 0.7 % in dry air |
| Midge larvae leave the depth of their tube mostly at night | 93 % at night, 65 % by day |
| Pond snails sleep by day as much as at night | 33 % by day, 38 % at night |
| Larvae of Anax feed most at dusk and dawn | 46 % then, 29 % at noon |
| Viperine snakes hunt from ambush and by searching | 7 % waiting, 43 % searching or stalking |
| Snakes bask in the morning | 0.49 of full sun where they are, 0.37 elsewhere |
| Damselflies look for shade when it is hot | 0.38 of full sun where they are, 0.42 elsewhere |
| Damselflies do not fly in a storm | 9 % flying, 64 % in the sun |
| Tadpoles choose warm water | 22.0 °C where they are, 21.6 elsewhere |
| Tadpoles avoid places with signs of hunters | smell 0.10 where they are, 0.16 elsewhere |
| Water frogs choose more warmth than the pond offers | 23.7 °C where they are, 23.6 elsewhere |
| Snakes look for shelter in bad weather | trouble 0.11 where they are, 0.18 elsewhere |

All 14 come out in these 36 days. In a single run of twelve days one or two can miss their limit, mostly the newts on dry land and the damselflies in the shade, because the differences are small and there are only eight newts per swamp.

These shares depend on the chosen rules. They show which way of life pays in this swamp and are no measurement of real animals.

## Instincts

The brain is a tiny network: 51 senses, 6 nerve cells, 9 outputs (7 urges, the pace and a pull to one side). That makes 369 numbers, its genes. They do not change during its life, and it cannot plan. It reacts to what it notices at this moment:

- the most conspicuous prey and enemy: direction and closeness
- food on the spot, and where there is more of it
- plants to hide in, and whether it is hidden
- slope, height of the ground, height above the ground
- the current: from the front or back, from the left or right
- daylight, hunger, tiredness and lack of air
- how long it has been doing the same, and a slowly changing restlessness
- the most conspicuous other animal: direction, closeness and whether something large comes nearer
- its own kind: direction and how crowded it is, and whether somebody touches it
- its own character, how bored it is, and the way to the last good and the last bad place
- how warm it is, how bright it is here, and in which direction it gets more comfortable
- how nervous it is, and how much the place smells of its hunters
- rain, wind and fog

The newt has two features of its own. It finds prey by smell, so prey that keeps still or hides does not escape its notice. The use of chemical cues to detect prey has been studied in the eastern newt [5]; for the adult ribbed newt no direct study was found. And only every fifth strike that would hit another animal hits the newt, because it defends itself with poison and with ribs that it pushes out through its skin [6]. The number is chosen, and the movement of the ribs is not shown.

**Evolution.** A species starts with a network that has no preference. In each of 30 generations, 48 mutated offspring live in the same five worlds for one day, and the best quarter passes on its genes. The measure is how full the stomach was on average, less when the animal was tired, and nothing when it was dead. Nobody is rewarded for behaving naturally. Each species evolves alone. All others follow one rule written by hand: hide from enemies, else sleep when it is time, else hunt, else graze, else search, else wait.

```sh
uv run instincts.py            # evolve all species again, may take hours on 9 cores
uv run instincts.py frog       # evolve only one
uv run instincts.py --further  # go on from the saved instincts, for all species or those you name
uv run instincts.py --check    # compare evolved, random and hand-written behaviour
uv run instincts.py --habits   # what the animals do by day and by night
```

The table shows this measure (0 to 1) in 64 new worlds that were never used for evolution. A world is the whole land, but with only the animals that matter to the species, all of them near one of six places.

| Species | Random genes | Rule by hand | Evolved |
|---|---|---|---|
| Midge larva | 0.18 | 0.46 | 0.53 |
| Ramshorn snail | 0.23 | 0.53 | 0.59 |
| Tadpole | 0.21 | 0.61 | 0.64 |
| Damselfly | 0.09 | 0.23 | 0.27 |
| Dragonfly larva | 0.10 | 0.17 | 0.20 |
| Water frog | 0.16 | 0.17 | 0.31 |
| Ribbed newt | 0.11 | 0.20 | 0.22 |
| Viperine snake | 0.13 | 0.21 | 0.23 |
| Grey heron | 0.08 | 0.13 | 0.22 |

All evolved brains do better than the rule by hand, some of them only a little. The newt and the heron evolved three times from the start, and the best lineage stayed. The choice was made in worlds of its own. All other species evolved once.

After that all of them evolved for 30 more generations each time the rules had changed a lot: when wanderlust became inborn, and when warmth, fear and weather were added. A species keeps its old brain if the new one does worse. After the last changes, to the hunting of the heron and to the choice of trips, only the heron and the snake evolved again. The heron did not get better by it and kept its brain. The other species were only tested with these last changes.

## Together

`ecosystem.py` puts all evolved animals into the whole swamp. Only the first of the eight newts has a physical body there. Its instincts do not move it directly: effort and turn become the drive for its spinal cord, which works the 102 muscles, and its lungs and blood decide when it is out of breath. The other animals follow the rules in [`wildlife.py`](wildlife.py), and their visible bodies are drawn to fit the movement. The swamp you see is a second, finer model that only shows what happens in the first: about 10,000 plants, stones and trunks would slow the physics down.

```sh
uv run ecosystem.py                  # one day in eight swamps at once, without pictures: what did the animals do?
uv run ecosystem.py 3                # the same for three days
uv run ecosystem.py --body           # the same, but the first newt of every swamp uses its muscles
uv run ecosystem.py --stormy         # nothing but storm; the same with --sunny, --foggy, --rainy ...
uv run nature.py                     # do they live as real animals do? 14 patterns, about a minute
uv run ecosystem.py --video          # writes ecosystem.mp4 and docs/swamp.jpg
uv run ecosystem.py --live           # watch it; arrow keys choose the animal
```

What the hunters caught in eight different swamps within one day each and with changing weather, with the first newt of every swamp using its muscles:

| Hunter | Meals in all eight swamps | Caught |
|---|---|---|
| Dragonfly larvae (45 per swamp) | 273 | 247 midge larvae, 26 tadpoles |
| Ribbed newts (8) | 56 | 42 midge larvae, 8 snails, 6 tadpoles |
| Grey herons (3) | 40 | 28 tadpoles, 10 frogs, 2 snakes |
| Viperine snakes (6) | 29 | 22 tadpoles, 7 frogs |
| Water frogs (36) | 28 | 28 damselflies, otherwise they lived on gnats |

304 animals starved, among them 192 damselflies and 102 midge larvae. 13 were swept away by the current, and nobody drowned. The calculation took 67 seconds on an M4 Pro, and 35 seconds without the muscles.

They get around: within one day a frog or a snake covered 11 to 14 metres on average, a heron 5 and a newt 5.

**The newt holds on.** In an earlier version it drifted away with the current whenever it rested. Now its toes grip the ground, with 50 mN per foot at most (a chosen value). In the simulation it then moves by about 0.01 cm per second in currents of up to 7 cm per second, and it walks along the bottom at about 2.4 cm per second. If the current throws it on its back, it pushes itself over. In water that is too shallow to float it lifts its chest until the nose is out.

## Limits

- **Chosen, not measured:** speeds, viewing distances, chances of a hit, meal sizes and the number of animals.
- **Time is compressed.** A day lasts four minutes. The animals get hungry within minutes instead of days, and an eaten animal is replaced after 15 to 45 seconds. Nobody breeds, so numbers here say nothing about real populations.
- The newt evolved as a moving point with the measured speed of the physical model, not with the full body. The full body is far too slow to simulate for thousands of lives.
- The animals did not evolve against each other. An arms race between hunters and prey would be the next step.
- The newt dives and rises slowly, about 1 cm/s, because the model swims slower than the living animal. So it spends more time on the way to the surface than a real one would.
- **Chosen for the land:** discharge, strength of the floods, the amount of sediment and the speeds at which grains settle. The flow has no inertia, so there are no eddies behind boulders, and the water level is the same everywhere. The land is finished before the animals arrive: no flood comes while they live there.
- The physics simulator knows only one speed for all of the water. It gets the speed at the chest of the newt, so different parts of its body never feel different currents.
- **Too many damselflies starve**, about 24 per swamp and day. In cold and windy weather they cannot fly, and here their stomach is empty within minutes.
- Temperatures and weather are chosen. There are no seasons. Rain does not raise the water, reeds do not move in the wind, and cold does not slow the muscles of the physical newt. In the pictures the sun rises and sets, but the rules of life use shadows from a sun that always stands high.
- Herons cannot fly here, and frogs do not call. A heron that loses a quarrel has to walk away.
- Bodies are lines with one thickness. Legs, wings and necks can still pass through each other in the picture.
- Nobody lives in families, courts or lays eggs.

## Sources

1. AmphibiaWeb, [*Pleurodeles waltl*](https://amphibiaweb.org/species/4278)
2. [Direct and indirect effects of predatory dragonfly larvae, *Anax imperator*](https://cris.haifa.ac.il/en/publications/direct-and-indirect-effects-of-predatory-dragonfly-anax-imperator/)
3. [Diet of *Pleurodeles waltl* larvae, *Limnetica* 39](https://limnetica.net/es/node/1416)
4. [Foraging of the viperine snake *Natrix maura*](https://hal-univ-tlse3.archives-ouvertes.fr/hal-02964958)
5. A. Mathis, [Use of chemical cues in detection of conspecific predators and prey by newts, *Notophthalmus viridescens*](https://doi.org/10.1007/s00049-003-0248-y), *Chemoecology* 13, 193 (2003). Only the title was checked, the article is behind a login
6. E. Heiss et al., [Hurt yourself to hurt your enemy](https://pure.fh-ooe.at/en/publications/hurt-yourself-to-hurt-your-enemy-new-insights-on-the-function-of-/), *Journal of Zoology* 280, 156 (2010)
7. Universidad de Granada, Colecciones de Zoología, [*Pleurodeles waltl*](https://ccz.ugr.es/index.php/en/museovirtual/Chordata/192984)
8. Estación Biológica de Doñana, [Pond desiccation puts amphibians at risk in Doñana](https://www.ebd.csic.es/en/outreach/news/pond-desiccation-puts-amphibians-risk-donana)
9. Wikipedia, [Doñana National Park](https://en.wikipedia.org/wiki/Do%C3%B1ana_National_Park)
10. Naturalis, [Chironomidae larvae](https://chironomidae-larvae.linnaeus.naturalis.nl)
11. Aranzadi, [*Ischnura graellsii*](https://monteriza.aranzadi.eus/wp-content/uploads/insecta/155.ischnura-graellsii.pdf)
12. University of Hong Kong, biosch.hku.hk, page on the related *Anax parthenope*
13. AmphibiaWeb, [*Pelophylax perezi*](https://amphibiaweb.org/species/5124)
14. Wikipedia, [*Natrix maura*](https://en.wikipedia.org/wiki/Natrix_maura), and Monaco Nature Encyclopedia, [*Natrix maura*](https://monaconatureencyclopedia.com/natrix-maura/?lang=en)
15. Wikipedia, [Grey heron](https://en.wikipedia.org/wiki/Grey_heron)
16. [Environmental factors affecting the foraging behavior of herons in Ichkeul](https://complete.bioone.org/journals/waterbirds/volume-39/issue-1/063.039.0112/Environmental-Factors-Affecting-the-Foraging-Behavior-of-Herons-in-Ichkeul/10.1675/063.039.0112.full), *Waterbirds* 39
17. Hailey and Davies, [Diet and foraging behaviour of *Natrix maura*](https://www.thebhs.org/publications/the-herpetological-journal/volume-1-number-2-june-1986/1124-04-diet-and-foraging-behaviour-of-natrix-maura), *Herpetological Journal* 1 (1986)
18. LPN LIFE Charcos, [*Pleurodeles waltl*](https://lifecharcos.lpn.pt/en/vertebrados.php?id=41)
19. [Activity of aquatic adults of *Pleurodeles waltl*](https://www.mdpi.com/1424-2818/15/2/188/html), *Diversity* 15, 188
20. [Feeding of *Anax imperator* larvae](https://natuurtijdschriften.nl/pub/591332) (1975)
21. [Tube dwelling of *Chironomus tentans*](https://link.springer.com/doi/10.1007/BF00377513)
22. [Sleep-like state of the pond snail *Lymnaea*](https://cob.silverchair.com/jeb/article-pdf/214/5/747/1277920/747.pdf), *Journal of Experimental Biology* 214, 747
23. M. Hearnden, [thesis on Australian frog larvae](https://researchonline.jcu.edu.au/43718/1/43718-hearnden-1991-thesis.pdf), James Cook University (1991)
24. [Decline of *Natrix maura* in the Ebro Delta](https://oaj.fupress.net/index.php/ah/article/view/1570), *Acta Herpetologica* 4 (2009)

25. Hailey and Davies, [body temperature of *Natrix maura*](https://scilit.com/publications/75278fe7b67bdc5380751a82a681c443) (1987)
26. [Temperature choice of marsh frogs, *Pelophylax ridibundus*](https://orbi.uliege.be/bitstream/2268/304148/1/Oecologia-2023-author-version.pdf), *Oecologia* (2023)
27. U. Sinsch, [Thermal influences on the habitat preference and the diurnal activity in three European *Rana* species](https://doi.org/10.1007/BF00377554), *Oecologia* 64, 125 (1984)
28. Bancroft et al., [temperature choice of *Rana cascadae* tadpoles](https://www.bio.purdue.edu/lab/searle/docs/publications/Bancroft%20et%20al.%202008-%20Behavioral%20Ecology.pdf), *Behavioral Ecology* (2008)
29. [Temperature choice of the ramshorn snail *Planorbarius corneus*](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4336406/)
30. [Sun and shade in *Lestes* damselflies](https://natuurtijdschriften.nl/pub/592613) (2008)
31. Gaynor et al., [Landscapes of fear](https://nature.berkeley.edu/BrasharesGroup/wp-content/uploads/2019/02/Gaynor-et-al-2019-TREE.pdf), *Trends in Ecology & Evolution* (2019)
32. Koprivnikar and Penalva, [Lesser of two evils? Foraging choices in response to threats of predation and parasitism](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4312073/), *PLoS ONE* (2015)
33. Parr, [flight of *Ischnura elegans* in different weather](https://natuurtijdschriften.nl/pub/591275) (1973)
34. [Weather and striking success of egrets](https://core.ac.uk/download/41529969.pdf)
35. Wikipedia, [Barred grass snake](https://en.wikipedia.org/wiki/Barred_grass_snake)

Of sources 8 to 35 only search results and extracts were read, not the full texts. The titles of 19 to 26, 28 to 31, 33 and 34 are descriptions, not the original ones.
