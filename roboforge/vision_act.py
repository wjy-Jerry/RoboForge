"""RoboForge camera/servo adapter for the upstream LeRobot ACT policy."""

import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from .vision_lerobot import act_state
from .vision_scene import IMAGE_SIZE, TASKS


class ACTActor:
    """Load a checkpoint once and predict physical-unit chunks from a sensor snapshot."""

    mode = "act"
    requires_depth = False

    def __init__(self, checkpoint, device="cpu", execution_steps=1):
        self.policy = ACTPolicy.from_pretrained(checkpoint).to(device).eval()
        config = self.policy.config
        if (config.input_features["observation.state"].shape != (27,)
                or config.input_features["observation.images.learning"].shape != (3, *IMAGE_SIZE)
                or config.output_features["action"].shape != (8,)):
            raise ValueError("Checkpoint does not use the RoboForge ACT observation and action schemas")
        if not 1 <= execution_steps <= config.chunk_size:
            raise ValueError("Execution length must be within the checkpoint chunk size")
        self.execution_steps = execution_steps
        self.preprocess, self.postprocess = make_pre_post_processors(
            config, pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": device}},
        )

    def reset(self):
        self.policy.reset()

    @torch.inference_mode()
    def predict_action_chunk(self, rgb, proprio, previous_command, task):
        """Return [chunk, 8] joint targets in rad and gripper commands of 0 or 255."""
        if (rgb.shape != (*IMAGE_SIZE, 3) or rgb.dtype != np.uint8
                or np.shape(proprio) != (18,) or np.shape(previous_command) != (8,)
                or not np.isfinite(proprio).all() or not np.isfinite(previous_command).all()
                or task not in range(len(TASKS))):
            raise ValueError("Invalid RoboForge policy observation")
        image = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div_(255)
        batch = self.preprocess({
            "observation.images.learning": image,
            "observation.state": torch.from_numpy(act_state(proprio, previous_command, task)),
            "task": TASKS[task],
        })
        commands = self.postprocess(self.policy.predict_action_chunk(batch))[0].cpu().numpy().copy()
        if commands.shape != (self.policy.config.chunk_size, 8) or not np.isfinite(commands).all():
            raise RuntimeError("ACT returned an invalid physical action chunk")
        commands[:, 7] = np.where(commands[:, 7] >= 127.5, 255.0, 0.0)
        return commands

    def vision(self, rgb, _depth, proprio, previous, task):
        return self.predict_action_chunk(rgb, proprio, previous, task)
