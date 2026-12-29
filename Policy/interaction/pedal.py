"""Bin geometry and actor components for the disposal task."""

import xml.etree.ElementTree as ET

import numpy as np
import torch
from supermimic.kinematics.rotations import heading_quat, quat_apply_inverse
from supermimic.policy.nets import Policy
from torch import nn

from . import comparison
from .bin_dynamics import (
    bin_features,
)

BIN_ACTOR_DIM = 12
COMPACT_BIN_FIELDS = (0, 1, 2, 3, 4, 5, 6, 9, 10, 11)
COMPACT_BIN_DIM = len(COMPACT_BIN_FIELDS)
OPEN_LID_RAD = 0.65
FIRST_LAYER = "decoder.mlp.net.0.weight"
NATIVE_ACTOR_WIDTH = 962


def pedal_geometry(xml):
    pedal = ET.parse(xml).find("./worldbody/body[@name='bin']/body[@name='pedal']")
    axis = np.fromstring(pedal.find("joint").attrib["axis"], sep=" ")
    if not np.array_equal(axis, (1, 0, 0)):
        raise ValueError("The pedal pose transform requires a positive-x hinge")
    top = pedal.find("geom[@name='pedal_geom']")
    offset = np.fromstring(top.attrib["pos"], sep=" ")
    offset[2] += np.fromstring(top.attrib["size"], sep=" ")[2]
    return list(np.fromstring(pedal.attrib["pos"], sep=" ")), list(offset)


class BinAwarePolicy(Policy):
    def __init__(self, cfg, geometry, observation_dim=BIN_ACTOR_DIM):
        super().__init__(cfg)
        if observation_dim not in (BIN_ACTOR_DIM, COMPACT_BIN_DIM):
            raise ValueError("Unknown bin actor observation schema")
        self.bin_observation_dim = observation_dim
        first = self.decoder.mlp.net[0]
        self.decoder.mlp.net[0] = nn.Linear(first.in_features + observation_dim, first.out_features)
        self.register_buffer(
            "pedal_hinge", torch.tensor(geometry[0], dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "pedal_top", torch.tensor(geometry[1], dtype=torch.float32), persistent=False
        )

    def object_observation(self, state):
        angle = state[..., 78]
        x, y, z = self.pedal_top.unbind()
        c, s = angle.cos(), angle.sin()
        top = self.pedal_hinge + torch.stack((x.expand_as(angle), y * c - z * s, y * s + z * c), -1)
        bin_orientation = state[..., 74:78]
        conjugate = torch.cat((bin_orientation[..., :1], -bin_orientation[..., 1:]), -1)
        world_top = state[..., 71:74] + quat_apply_inverse(conjugate, top)
        relative_top = quat_apply_inverse(heading_quat(state[..., 3:7]), world_top - state[..., :3])
        features = bin_features(state)
        if self.bin_observation_dim == COMPACT_BIN_DIM:
            features = features[..., :7]
        return comparison.actor_input(
            torch.cat((features, relative_top), -1), getattr(self, "mask_actor", False)
        )

    def forward(self, obs_hist, goal, object_observation):
        latent = self.encoders["motion"](goal)
        return self.decoder.mlp(
            torch.cat((latent, obs_hist * self.decoder.scale, object_observation), -1)
        )

    def act_from_state(self, obs_hist, goal, state):
        return self(obs_hist, goal, self.object_observation(state))


def opening_reward(lid, reference_lid):
    phase = (reference_lid / 0.15).clamp(0, 1)
    return phase * (lid / OPEN_LID_RAD).clamp(0, 1)
