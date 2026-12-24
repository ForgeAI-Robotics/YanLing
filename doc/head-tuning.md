# BONES-SEED output head tuning

This simulation experiment uses the [residual capacity pilot](residual-capacity.md) as its paired control. The production policy and pinned bundle remain frozen. The experiment changes a copy of the final body decoder layer in memory and writes only its 29 by 256 weights and 29 biases. A head alone cannot run the robot.

From the source checkout, activate the same environment as the capacity pilot. Set CAPACITY to its intermediate directory with the original tapes, dynamics and three small residuals for each task.

```bash
python -m experiments.head_tuning extract "$CAPACITY"
# Set H to the printed intermediate directory.
python -m experiments.head_tuning fit "$H" --workers 12
python -m experiments.head_tuning evaluate "$H" --workers 12
python -m experiments.head_tuning report "$H"
```

The extractor rebuilds the controller's history and previous action from the 81 training tapes and checks the reconstructed motor targets against the logged nominal targets. Root linear velocity is unused by this controller. The extracted features are constant during optimization. Each task uses its own frozen robot and object dynamics model and fixed small residual at gain 0.1. The O6 targets still come from the reference and residual.

Only 7,453 of 8,891,197 controller parameters receive gradients. Each of two Adam rates (1e-6 and 5e-6) runs 640 updates of 64 four-step windows per task and seed. The loss includes robot and object tracking error and twice the mean square deviation of the body command from its original value. The simulator evaluates the updated native controller with fresh closed-loop features, including its own action history. No PPO or additional on-policy training is involved.

The report rescores the archived frozen controls and asserts metric parity. It uses the same thresholds and three held-out starts per task as the pilot. The seen and impulse columns are separate. Onset error compares the world-space effector-to-target vector against the reference at the expected contact frame, using the right ankle and pedal, right palm and jug neck, or midpoint of the two hand bases and chair back. The jug contact event includes incidental right O6 collisions. Inspect the colliding links and sustained lift before interpreting contact as a grasp.

The two rates both gave zero complete pedal and jug successes and two of nine chair successes at the 20 cm tolerance. The frozen chair control gave five of nine. At 15 cm the lower rate gave one success and the other groups gave none. All three jug contacts at the higher rate were palm-base contacts with the cap on the near start. These results apply to this offline trial with one video per task. They do not establish that fine-tuning on new successful contacts would have the same outcome.
