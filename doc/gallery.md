# Gallery and hardware evidence

## Skill Gallery

| Clip | Source | What the clip establishes |
|---|---|---|
| [Chair](../assets/gallery/push.gif) | 325-frame scene-bound reference | Two-hand approach and translation toward a desk |
| [Water jug](../assets/gallery/lift.gif) | 266-frame scene-bound reference | Lowering the body, lifting and reorienting a jug |
| [Pedal bin](../assets/gallery/drop.gif) | 191-frame scene-bound reference | Foot motion relative to the pedal and release timing |
| [Refrigerator](../assets/gallery/fridge.gif) | Separate GR00T + SONIC rollout in Isaac Sim with PhysX | Right door reached 48.1 degrees with a one-second hold above 45 degrees |

For the first three clips, we read the archived joint and object coordinates,
evaluated rigid transforms from the original MJCF model offline, then authored
USD meshes and animated their transforms in Isaac Sim 4.5. The frames come
from the RTX renderer. The object colors aid visibility. Replaying these
transforms does not test dynamic balance or contact forces. The refrigerator
view is cropped from the external camera of a recorded closed-loop rollout.
It demonstrates opening only. Its policy is separate from the native trainer.

## G1 hardware

The [hardware excerpt](../assets/gallery/hardware.gif) pairs the external and
head-camera recordings from one pedal-bin trial. The face in the background
is obscured. Audio, absolute timestamps, raw logs and phone footage are omitted.
The overlays are approximate annotations aligned to the recorded preview clock.
The following times are relative to the controller session start.

| Time | Evidence |
|---|---|
| 1.73 s | First logged lid estimate above 1 rad |
| 4.09 s | First release command, with the lid estimate at 1.08 rad |
| 5.11 s | Release flag changes to true |
| 10.33 s | Task command 514 of 514 recorded |
| 10.35 s | Response timeout during return, followed by recovery control |

The controller reused previous measurements when detections were missing.
The release flag is internal state. It does not independently establish the
paper's final location. This is an earlier hardware controller with a visible
tether. The clip does not establish an unassisted return to standing, a
success rate, or deployment of the same checkpoint as a gallery reference.
