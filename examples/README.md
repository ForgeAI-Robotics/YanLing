# Reproduce a skill

## Try the planner without a robot asset

From the project root, install the CPU lock in the [quick start](../README.md#quick-start).
Run `python -m examples.approaches`. The example uses the actual approach sampler
and planner with synthetic foot anchors. It checks that the stance foot stays
fixed during each swing and both feet reach their specified final positions.
It does not run contact dynamics or command hardware.

## Reconstruct a demonstration

Choose a task below and provide an authorized third-person video that shows
the whole body, hands and moving parts. Install the [video runtime](../doc/video-to-sim/models-and-api.md).
External scene analysis can send sampled frames to the configured provider.

| Task | Prompt | Inspect |
|---|---|---|
| Chair | Push the chair under the desk with both hands. | Hand contact relative to the backrest and chair displacement |
| Water jug | Lift the water jug from the floor and turn it sideways. | Finger closure, support during the rise and jug orientation |
| Pedal bin | Press the pedal, open the lid and drop the paper into the bin. | Foot contact, lid angle and release order |

```bash
source environment/pipeline.sh
python scripts/check_runtime.py video
python -m yanling --route search --input-video "$VIDEO" \
  --prompt "Push the chair under the desk with both hands." --augment-count 3
```

Follow the printed run path. Inspect the reference and the data-augmentation
reports before treating a variant as training data. An unsuccessful check can
leave diagnostic artifacts in the same run. For a user-supplied scene export:

```bash
python -m yanling review "$REFERENCE" --route search --per-band 1 --seed 42
```

For the [paired motor pilot](../doc/video2policy.md), the chair calibration
is tied to a specific scene. New clips require calibration. The refrigerator
clip in the gallery comes from a separate Isaac Sim controller experiment.
There is no refrigerator training profile in this release.
