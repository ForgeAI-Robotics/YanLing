# Laboratory diagnostics

## Live animation checks

| Run | Result |
|---|---|
| `pedal-bin-cola-can/20261124T150356.170872Z` | Passed. The whole can finished inside the bin, the palm stayed inward, and the grip load was feasible at both friction settings. |
| `sliding-panel-palm-push/20261124T151105.429908Z` | Passed. Procedural slider, 100% palm coverage during the checked interval and 3.65 mm maximum body/asset penetration. |
| `cabinet-door-palm-push/20261124T150742.708400Z` | Passed. Locally registered synthetic URDF hinge fixture, 100% palm coverage and 2.78 mm peak body/asset penetration. |
| `sliding-panel-end-to-end/20261125T103945.939224Z` | Human animation passed. Checked elbow and wrist angles on all 121 frames. Palm coverage was 97.5% and peak body/asset penetration was 0 mm. |
| `cabinet-door-palm-push/20261125T104410.367691Z` | Human animation passed. Checked elbow and wrist angles on all 121 frames. Palm coverage was 100% and peak body/asset penetration was 0.33 mm. |
| `pedal-bin-paper-drop/20261124T150856.965647Z` | Passed after surface-based foot target repair. The whole paper ball finished inside the bin and 96.36% of held pedal frames were within 3 mm. |

Each path goes under `results/<task>/runs/<timestamp>/`. These runs
rendered at 30 FPS, passed the run-layout audit with MuJoCo scene loading,
and loaded as aligned native body and object timelines through the
Video2Sim input adapter. This exercised Text2Video and the handoff. It did
not run downstream G1 retargeting, augmentation or policy execution.

## O6 grasp replay comparison

The archived cola-can simulation provides a fixed-reference controller test.
The same scene, timestamps and reference states were used for both controller
variants, and the submitted reference was verified unchanged. Contact
coverage measures frame samples before the source starts opening.

| Variant | First contact loss, zero-based frame | Held contact coverage | Hold accepted |
|---|---:|---:|---|
| Archived reference, joint constraints | 80 | 63.7% | No |
| Same reference, bounded O6 motor probe | 85 | 67.7% | No |
| Refit with thumb opposition, joint constraints | 39 | 30.6% | No |
| Refit with palm support, joint constraints | 20 | 15.3% | No |

The two geometry refits are a separate experiment using the archived input
before contact refinement. Their static gravity screens both passed (peak
translation 2.75 mm and 2.65 mm respectively), yet both dropped the object in
motion. The motor probe used exploratory parameters. The newest human
animation's palm-wrap evidence was verified at the adapter handoff. Its
end-to-end robot run was outside this comparison.

### Contact wrench experiment

With the archived reference, a paired replay held the right O6 position
gain at 0.02, damping at 0.18 and effort limit at 0.6 N m. Adding wrench
feed-forward increased pre-opening contact coverage from 68.5% to 100%.
The first contact loss in the control was frame 86. The wrench replay
retained contact until the observed opening at frame 125 and passed the hold
check with a peak held object-position error of 25.5 mm. Pedal and lid checks
passed. Hand tracking and final containment failed.

This result is sensitive to initial pose and contact friction. An initial
1 mm shift along negative world Y still passed the hold check. The other
three 1 mm horizontal shifts and both lower-friction variants (0.85 and
0.70) failed. The lower-friction trials also set contact dimension to four.
A release torque ramp did not change the outcome because feasible support
was already lost. The wrench controller stays opt-in as a diagnostic.
