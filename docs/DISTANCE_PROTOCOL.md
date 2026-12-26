# Distance accuracy protocol

**Status: no real measurements collected yet.** This is the plan for the
experiment `docs/LOG.md` calls the single highest-value one for the paper.

**Question:** how accurate are the monocular distance estimates, and how often
do they put an obstacle in a band that is farther away than it really is?

## 1. Write down your prediction first

Commit your expected error to this file *before* collecting data. The current
analytical guess is ±20–30 %.

## 2. Measure the camera's vertical field of view

The default of 60° is an assumption. Stand the camera a measured distance `D`
from a wall, mark the top and bottom edges of the picture on the wall, and
measure the height `H` between the marks:

`FOV = 2 · atan(H / (2 · D))`

Use the same camera, orientation, zoom and resolution for every photo.

## 3. Take the photos

- At least 10 objects, for example 4 chairs, 3 TVs or monitors (label
  `tv`) and 3 potted plants. Bottles are not in the hazard list, and the model
  rarely finds backpacks (see `QUANTIZATION.md`), so avoid those. Use
  different real objects; more photos of one chair is not more evidence.
- 6 distances each: 0.8, 1.2, 1.8, 2.5, 3.5 and 5.0 m, measured with a tape
  from the lens to the object. That is 60 photos.
- Camera level at chest height. One object of each class in view.
- Keep every photo, including ones where the detector fails.
- Leave people out for now. Science fairs often require approval *before* a
  study involving people starts, so ask your teacher or fair first.

List them in `data/distance/manifest.csv`:

```csv
photo,object_id,label,true_m
chair1_080.jpg,chair1,chair,0.8
```

## 4. Run it

```bash
python src/distance_eval.py measure data/distance/manifest.csv --fov YOUR_FOV --out data/distance/measurements.csv
python src/distance_eval.py report data/distance/measurements.csv --json benchmarks/distance_v1.json
```

## 5. Report all of it

Quote the error with its interval, the miss count, the comparison with always
guessing the median distance, and the "too far" rate. If you change height
priors or the correction after seeing these results, collect new photos to test
the change: the old ones can no longer show that it works.
