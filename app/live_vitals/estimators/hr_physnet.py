"""Heart-rate estimators backed by the Phase-3 PhysNet checkpoints.

Both models are published. `hr_physnet_v2` is the app's default; `hr_physnet_v3` is the
candidate from NB_P3_31 (arm A, seed 42): the same architecture and input contract,
trained with VitalVideos added. It runs through exactly the same code as v2, so the
app-level battery compares the two models and nothing else.
"""
import numpy as np
import torch

from ..config import CLIP_LEN, WINDOW_STRIDE, PHYSNET_CKPT, PHYSNET_V3_CKPT
from ..preprocess.frames import clip_to_tensor
from ..models.architectures.physnet import PhysNet
from ..signal.hr import hr_from_bvp
from .base import Estimator, EstimatorResult, aggregate_windows


class HRPhysNet(Estimator):
    """Estimates HR by reconstructing BVP over overlapping clips.

    Windowing and quality gating are shared with every other estimator through
    `aggregate_windows`. What is specific to this model is only how each window's
    waveform is produced.
    """

    name = "hr_physnet_v2"
    vital = "heart_rate"
    unit = "bpm"
    # NB_P3_18: the training split of its three corpora.
    trained_on = frozenset({("MCD", "train"), ("DLCN", "train"), ("UBFC-rPPG", "train")})

    def __init__(self, checkpoint=PHYSNET_CKPT, device="cpu"):
        self.checkpoint = checkpoint
        self.device = device
        self._model = None

    def is_available(self):
        return self.checkpoint.exists()

    def _load(self):
        if self._model is None:
            state = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
            model = PhysNet(frames=CLIP_LEN)
            model.load_state_dict(state)
            model.eval().to(self.device)
            self._model = model
        return self._model

    def estimate(self, frames_u8, fps):
        frames_u8 = np.asarray(frames_u8)
        if len(frames_u8) < CLIP_LEN:
            return EstimatorResult(self.vital, float("nan"), self.unit, 0.0,
                                   "insufficient_frames",
                                   detail=dict(n_frames=len(frames_u8), need=CLIP_LEN))

        model = self._load()
        starts = list(range(0, len(frames_u8) - CLIP_LEN + 1, WINDOW_STRIDE))
        rates, confidences, waves, kept_starts = [], [], [], []
        for start in starts:
            tensor = clip_to_tensor(frames_u8[start:start + CLIP_LEN]).to(self.device)
            with torch.no_grad():
                bvp = model(tensor)[0].cpu().numpy()
            reading = hr_from_bvp(bvp, fps)
            if np.isfinite(reading["hr_bpm"]):
                rates.append(reading["hr_bpm"])
                confidences.append(reading["confidence"])
                waves.append(bvp)
                kept_starts.append(start)

        return aggregate_windows(self.vital, self.unit, rates, confidences,
                                 waves, fps, len(starts), window_starts=kept_starts)


class HRPhysNetV3(HRPhysNet):
    """The v3 candidate: v2's estimator with NB_P3_31's arm-A weights.

    Only the default checkpoint differs. Windowing, readout and gating are inherited, so
    a difference between the two in any comparison comes from the weights.
    """

    name = "hr_physnet_v3"
    # NB_P3_31 arm A: v2's training split with VitalVideos' 240 training subjects added.
    trained_on = HRPhysNet.trained_on | {("VitalVideos-WW", "train")}

    def __init__(self, checkpoint=PHYSNET_V3_CKPT, device="cpu"):
        super().__init__(checkpoint=checkpoint, device=device)