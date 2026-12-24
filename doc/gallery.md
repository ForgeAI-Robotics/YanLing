# Gallery and hardware evidence

## Skill Gallery

| Clip | Source | What the clip establishes |
|---|---|---|
| [Chair](../assets/gallery/push.gif) | 325-frame scene-bound reference | Two-hand approach and translation toward a desk |
| [Water jug](../assets/gallery/lift.gif) | 266-frame scene-bound reference | Lowering the body, lifting and reorienting a jug |
| [Pedal bin](../assets/gallery/drop.gif) | 191-frame reference with right-leg inverse kinematics | Pedal travel, linked lid motion and release timing |
| [Refrigerator](../assets/gallery/fridge.gif) | Standing refrigerator rollout, batch 0000, episode 41 | Right hand starts the pull and left hand continues until the right door reaches 90° |

All four clips use the same G1 + O6 visual model, floor and lighting in Isaac
Sim 4.5. We evaluated the archived MJCF transforms offline and animated USD
meshes with the RTX renderer. The first three clips replay retargeted
references. The fourth replays a separate simulation recording from 3.8 s
to the end at twice the recorded speed. We used the recorded body and door
transforms without rescaling the opening angle. These replays show motion
and timing. They do not independently test contact forces or balance.

## Hardware refrigerator clip

[Open-bridge MP4](../assets/gallery/open-bridge.mp4) is a 35-second portrait recording of a G1 opening a refrigerator in the real environment. The clip is a hardware demonstration and uses separate provenance from the Isaac Sim gallery.

In the pedal-bin replay, the right forefoot presses the tread until its
outer lower edge reaches the floor. The heel rests on the floor during
the hold (source frames 53–102, zero-based). We kept the hinge location
and tread dimensions, solved for the floor stop at 36.76 degrees and
adjusted the linkage ratio to preserve the recorded lid motion. We refit
the right leg with inverse kinematics and added a visible hinge bracket
and lever. This geometry check does not establish load-bearing stability.

## G1 hardware

The [hardware excerpt](../assets/gallery/hardware.gif) shows one trial from
three cameras. The large phone view captures the entire robot, including both
feet. The side and head cameras show the pedal and the release area. We
aligned the phone to the logged views using the onset of lid motion, with
an approximate 2.1 s offset. Background faces are obscured. The public clip
excludes audio, timestamps and raw logs.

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
