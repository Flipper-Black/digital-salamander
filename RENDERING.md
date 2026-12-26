# How the pictures are made

MuJoCo calculates the movement. The pictures come from a small renderer of its own, because MuJoCo's renderer has no bump maps, no light that shines through skin and no water that bends light. [`renderer.py`](renderer.py) takes shapes and places from the MuJoCo model, and the shaders in [`shaders.glsl`](shaders.glsl) do the rest on the graphics card with OpenGL 4.1.

Nothing here changes how the animals behave. All colours and strengths are **chosen by eye**, except where the table names a law of optics.

| Effect | How it works |
|---|---|
| Procedural noise | Soil, stone, bark, moss, leaves and skin get their patterns from noise. Close to the ground single grains appear. Patterns finer than a pixel are faded out, or they would flicker. |
| Normal mapping | Eleven bump maps are calculated at the start. They lie on things from three sides, so nothing is stretched. On leaves they run along the blade, on animals they move with the skin. |
| Roughness map | Every bump map also says how rough a place is. Water makes ground smoother and darker, and slime lies on the skin of newts and frogs as a second, smooth layer. |
| Ambient occlusion | Two rings of samples, 2 cm and 14 cm wide, find out how much sky a place can see. |
| Soft directional shadows | Three shadow maps for near, middle and far. The farther away the thing that throws the shadow, the softer its edge. |
| Subsurface scattering | Light spreads under the skin by a distance in millimetres that is set for each animal, red farther than blue. Leaves and fins let light through from behind. |
| Planar reflection | Everything above the water is drawn a second time from below the surface. Waves shift this mirror picture. When the camera looks closely at an animal in the water, a filter takes most of it away, as in nature films. |
| Water caustics | A grid of light rays is bent by the waves with Snell's law. Where the rays meet on the bottom it gets bright. |
| Fresnel rim light | Surfaces mirror more at a flat angle. Skin and feathers also get a thin edge of light when the sun is behind them. |
| Volumetric fog | The way from the camera to every pixel is walked in steps. Each step asks whether the sun reaches it, so trees throw shafts of shadow into the mist. Under water the same is done with murky water. |
| Emissive bloom | Very bright spots, such as the sun on water or a nerve that fires, spread some light around them. |
| ACES filmic tone mapping | Turns the wide range of brightness into colours a screen can show, like film does. The exposure adapts within about a second. |

Every effect can be switched off to see what it does:

```python
renderer.off = {"caustics", "fog"}  # the names are in renderer.EFFECTS
```

## Limits

- Water mirrors only what stands above it. Seen from below, the surface does not show the land.
- Waves are the same everywhere except for the current and the calm between reeds. Animals leave no wake.
- Only the sun and the moon throw shadows, never both.
- Reeds and leaves do not move in the wind.
- Things that are see-through, such as wings and fins, are missing in the mirror picture.
