# Anatomy

How the simulated animal is built, where each part comes from, and what is left out.

The main source is E. T. B. Francis, *The Anatomy of the Salamander* (Oxford, 1934), which describes the fire salamander (*Salamandra salamandra*). The body shape is that of the Iberian ribbed newt (*Pleurodeles waltl*). Both belong to the family Salamandridae, but they are not the same species, so small differences are likely.

## Muscles

There are 51 muscles on each side, 102 in total. "Pairs" counts how often a muscle repeats along the body.

| Muscle | What it does | Supplied by | Pairs | Peak force (N) |
|---|---|---|---|---|
| M. intertransversarius capitis superior | lifts the head and turns it to its side | trunk | 1 | 1.0 |
| M. intertransversarius capitis inferior | lowers the head and turns it to its side | trunk | 1 | 1.0 |
| M. dorsalis trunci | bends the spine to its side | trunk | 3 | 1.5 |
| M. obliquus externus | bends the trunk to its side, twists it, presses on the belly | trunk | 3 | 2.0 |
| M. obliquus internus | bends the trunk to its side, twists it the other way | trunk | 3 | 2.0 |
| M. rectus abdominis | curls the trunk downwards | trunk | 3 | 0.8 |
| dorsal caudal muscle | bends the spine to its side | tail | 4 | 0.6–1.3 |
| ventral caudal muscle | bends the tail to its side | tail | 4 | 0.6–1.3 |
| M. levator mandibulae | closes the mouth | trunk | 1 | 1.0 |
| M. depressor mandibulae | opens the mouth | trunk | 1 | 0.8 |
| M. intermandibularis | raises the floor of the mouth and pushes air into the lungs | trunk | 1 | 0.3 |
| M. genio-hyoideus | pulls the tongue skeleton forward | trunk | 1 | 0.4 |
| M. rectus cervicis | lowers the floor of the mouth and draws air in | trunk | 1 | 0.5 |
| M. procoraco-humeralis | swings the arm forward | forelimbs | 1 | 1.0 |
| M. dorsalis scapulae | raises the arm | forelimbs | 1 | 1.5 |
| M. dorso-humeralis (latissimus dorsi) | pulls the arm back and up, turns the hand forward | forelimbs | 1 | 1.0 |
| M. subcoracoscapularis | pulls the arm back | forelimbs | 1 | 1.0 |
| M. pectoralis, front part | pulls the arm down and back, pushing the body forward | forelimbs | 1 | 4.5 |
| M. pectoralis, rear part | pulls the arm back and turns the hand back | forelimbs | 1 | 1.5 |
| M. supracoracoideus | pulls the arm down | forelimbs | 1 | 4.0 |
| M. coraco-brachialis | pulls the arm back and in | forelimbs | 1 | 0.8 |
| M. coraco-radialis proprius | pulls the arm to the body and bends the elbow | forelimbs | 1 | 1.0 |
| M. anconaeus | stretches the elbow | forelimbs | 1 | 4.0 |
| M. humero-antibrachialis | bends the elbow | forelimbs | 1 | 3.0 |
| M. flexor primordialis communis | presses hand and fingers down | forelimbs | 1 | 1.5 |
| M. extensor digitorum communis (arm) | raises hand and fingers | forelimbs | 1 | 0.8 |
| M. pubo-ischio-femoralis internus | swings the thigh forward | hindlimbs | 1 | 1.2 |
| M. caudali-femoralis | pulls the thigh back, or bends the tail | hindlimbs | 1 | 1.2 |
| M. ilio-femoralis | pulls the thigh back and up | hindlimbs | 1 | 0.8 |
| M. ischio-femoralis | pulls the thigh down and back | hindlimbs | 1 | 0.8 |
| M. pubo-ischio-femoralis externus | pulls the thigh down | hindlimbs | 1 | 5.0 |
| M. extensor iliotibialis | stretches the knee and raises the leg | hindlimbs | 1 | 3.0 |
| M. ilio-fibularis | bends the knee | hindlimbs | 1 | 0.6 |
| M. pubo-ischio-tibialis | bends the knee and presses the foot down | hindlimbs | 1 | 4.0 |
| M. ischio-flexorius | bends the knee and pulls the leg back | hindlimbs | 1 | 1.2 |
| M. flexor primordialis communis (leg) | presses foot and toes down | hindlimbs | 1 | 1.5 |
| M. extensor digitorum communis | raises foot and toes | hindlimbs | 1 | 0.8 |

Each muscle is a MuJoCo muscle with activation delay and with force that depends on length and speed. It pulls along a line between its attachment points, and it can only pull. Several muscles pass an extra point next to the joint, because a straight line would slip to the wrong side of the joint when it bends far.

**How nerves use them.** The spinal cord asks for a posture. A muscle that is longer than it would be in that posture gets activated, like in a stretch reflex. Nobody tells a single muscle when to fire.

**Merged or left out.** The four heads of the anconaeus are one muscle, and so are the superficial and deep layers of the obliques and the rectus. The muscles that close the jaw are one muscle, and so are the layers of the rectus cervicis. Missing are the muscles inside the tongue, of the eyes, the shoulder blade and the single fingers and toes, and some smaller thigh muscles.

### Does the timing match living animals?

`uv run salamander.py --muscles` compares it with recordings (EMG) from walking salamanders:

| Muscle | Activity during swing (simulated) | Main phase (recorded) | Agrees | Recorded by |
|---|---|---|---|---|
| dorsalis scapulae | 53 % | swing | yes | Pierce 2020 |
| latissimus dorsi | 59 % | swing | yes | Pierce 2020 |
| anconaeus | 53 % | stance | **no** | Pierce 2020 |
| pifi | 59 % | swing | yes | Ashley-Ross 1995; Pierce 2020 |
| caudofemoralis | 18 % | stance | yes | Ashley-Ross 1995; Pierce 2020 |
| pife | 37 % | stance | yes | Ashley-Ross 1995 |
| iliotibialis | 63 % | swing | yes | Ashley-Ross 1995; Pierce 2020 |
| iliofibularis | 70 % | swing | yes | Ashley-Ross 1995 |

![When each limb muscle fires during a step](docs/muscle_timing.png)

The comparison is coarse: it only asks whether most of the activity falls into the swing or the stance phase. The recordings come from other species (*Dicamptodon tenebrosus* and *Salamandra salamandra*). The percentages compare mean activity: each phase counts the same, although the swing is much shorter. Two front leg muscles, the dorsalis scapulae and the anconaeus, are close to an even split.

This is not independent evidence for the front leg. Its lift and twist were chosen from 24 variants with these recordings in view. The hind leg was not chosen that way.

## Blood

```mermaid
flowchart LR
    RA[right atrium] --> V((ventricle and spiral valve))
    LA[left atrium] --> V
    V -->|poorest blood| P[lung arch] --> Lungs --> LA
    V --> A[aorta and carotids]
    A --> Brain --> RA
    A --> Skin -->|lateral vein, subclavian vein| RA
    A --> Arms[front legs] --> RA
    A --> Trunk --> RA
    A --> Gut -->|hepatic portal vein| Liver -->|postcaval vein| RA
    A --> Legs[hind legs] -->|abdominal vein| Liver
    Legs -->|renal portal vein| Kidneys -->|postcaval vein| RA
    A --> Kidneys
    A --> Tail -->|caudal vein, Jacobson's veins| Kidneys
```

What is special about a salamander:

- **One ventricle.** Rich and poor blood meet there. A spiral valve steers the poorest blood to the lungs.
- **Skin breathing.** The skin takes up oxygen and returns it to the *right* atrium, on the side of the used blood. Unlike frogs, salamanders have no large skin artery that branches off the lung arch.
- **Two portal systems.** Blood from the gut passes the liver before it returns to the heart. Blood from the tail and part of the hind legs passes the kidneys.

| Quantity | Value | Origin |
|---|---|---|
| Oxygen capacity of blood | 9.8 ml per 100 ml | measured in *Desmognathus fuscus* |
| Blood volume | 7 ml per 100 g | newts vary from 6 to 8.5 |
| Heart output at rest | 46 ml per minute and kg | *Amphiuma* and *Ambystoma*: 30 to 106 |
| Shares of blood flow and metabolism, vessel opening, lung and skin exchange | see `circulation.py` | chosen here |

Muscles without oxygen lose strength. The blood supply of the brain is protected. Blood pressure, the small ductus Botalli between lung and body arches, the third arch, lymph and carbon dioxide are not modelled. The drawn vessels show the main routes. Their colour is the simulated oxygen content, but the flow is calculated per organ and not along each drawn tube.

## Breathing

The floor of the mouth works as a pump. The rectus cervicis pulls the tongue skeleton down and back, which draws air in through the nostrils. The intermandibularis and genio-hyoideus raise it again and press the air into the lungs. Willem measured about 120 strokes per minute with a depth of nearly 2 mm in the fire salamander (quoted by Francis). The model uses this rhythm as its command. The depth it reaches is about 1.7 mm on land. Most strokes only stir the air in the mouth, and the lungs open when they need fresh air. At the water surface the animal also opens its mouth to gulp air.

Air that leaves the lungs takes its oxygen along, and lungs can only be refilled at the surface.

## Skeleton

**Moving parts.** Nine rigid links form the skull and spine. Eight joints between them bend sideways and up and down, and twist a little. Each leg has a shoulder or hip with three axes (swing, lift, and twist around the upper leg), an elbow or knee, a wrist or ankle, and a sole that tilts to lie flat. The muscles that twist the leg are weak in the model. On land the planted foot turns the thigh more than they do, and it misses the intended twist by up to 30 degrees. The jaw and the tongue skeleton move too. The real spine bends at every vertebra.

**What you see.** 40 vertebrae: 1 in the neck, 14 in the trunk, 1 at the hip and 24 in the tail. Francis gives about forty for the fire salamander. The number in the ribbed newt was not checked. Trunk vertebrae carry ribs that end under the orange warts, tail vertebrae have spines above and below and a canal for the tail artery and vein. The skull consists of separate bones: premaxilla, maxilla, nasal, prefrontal, frontal, parietal, squamosal with its arch, quadrate, ear capsule, parasphenoid, vomer, pterygoid and the lower jaw, with teeth on both jaws and on the palate. The bony arch between frontal and squamosal was drawn without a source. Cartilage is drawn in blue: shoulder girdle, breastbone, pubis, wrist, ankle and tongue skeleton.

The fingers have 1, 2, 3 and 2 phalanges, as in Francis. The toes have 1, 2, 3, 3 and 2. The first of these numbers is unreadable in the scan and was assumed.

## Nerves

The drawing shows the brain, the main cranial nerves (smell, sight, trigeminal, facial and vagus), the spinal cord with its two thick regions, 36 pairs of spinal nerves and the nerves of the legs. Spinal nerves 3 to 5 supply the front leg and 15 to 17 the hind leg. Red marks the oscillators of the artificial spinal cord that are firing. Brain and cranial nerves do nothing yet.

## Skin

The ribbed newt has rough skin with many small dark-tipped warts and a row of 7 to 10 orange warts on each side, over the tips of the ribs. The model has 10. The pattern of dark blotches is random.

## Organs

Heart with two atria, ventricle and outflow tract, lungs, windpipe, gullet, stomach, coiled intestine, rectum, liver, gall bladder, pancreas, spleen, kidneys, two-lobed testes, fat bodies and bladder. The heart beats and the lungs swell as calculated by the model. The other organs are only drawn. Liver, stomach, intestine, rectum and pancreas are placed as Francis describes them. The other positions and all exact shapes are drawn by eye. The drawn animal is male.

## Sources

- E. T. B. Francis, *The Anatomy of the Salamander*, Oxford 1934. [Scan](https://archive.org/details/anatomyofsalaman00fran)
- M. A. Ashley-Ross, "Patterns of hind limb motor output during walking in the salamander *Dicamptodon tenebrosus*", *J. Comp. Physiol. A* 177, 273 (1995). [doi:10.1007/BF00192417](https://link.springer.com/article/10.1007/BF00192417)
- S. E. Pierce, L. P. Lamas, L. Pelligand, N. Schilling, J. R. Hutchinson, "Patterns of limb and epaxial muscle activity during walking in the fire salamander", *Integrative Organismal Biology* 2, obaa015 (2020). [Open access](https://pmc.ncbi.nlm.nih.gov/articles/PMC7671131)
- N. Harischandra, J.-M. Cabelguen, Ö. Ekeberg, "A 3D musculo-mechanical model of the salamander", *Frontiers in Neurorobotics* 4, 112 (2010). [Open access](https://www.frontiersin.org/articles/10.3389/fnbot.2010.00112/full)
- E. Heiss and others, "Hurt yourself to hurt your enemy", *Journal of Zoology* (2010), on the ribs of *Pleurodeles waltl*. [Paper](https://zslpublications.onlinelibrary.wiley.com/doi/full/10.1111/j.1469-7998.2009.00631.x). Only the abstract was read.
- Skin and warts: [Moroccoherps, *Pleurodeles waltl*](https://www.moroccoherps.com/en/ficha/pleurodeles_waltl/), read as an excerpt.
- W. W. Burggren and others, vertebrate cardiovascular systems, in *Handbook of Physiology: Comparative Physiology* (1997).
- Blood of *Desmognathus fuscus*: [abstract](https://www.sciencedirect.com/science/article/abs/pii/0034568774900164). Blood volume of newts: [paper](https://www.tandfonline.com/doi/pdf/10.1080/11250009609356134). Both read as abstracts or excerpts only.
