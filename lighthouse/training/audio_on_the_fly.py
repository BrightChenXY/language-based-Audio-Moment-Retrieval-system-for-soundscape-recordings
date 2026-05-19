import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.transforms as T

logger = logging.getLogger(__name__)


def cfg_get(cfg: Optional[Dict[str, Any]], key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def cfg_enabled(cfg: Optional[Dict[str, Any]], key: str, default: bool = False) -> bool:
    return bool(cfg_get(cfg_get(cfg, key, None), "enabled", default))


class SlidingWindows:
    def __init__(self, win_sec: float, hop_sec: float):
        self.win_sec = win_sec
        self.hop_sec = hop_sec

    def __call__(self, audio: torch.Tensor, sr: int) -> torch.Tensor:
        if audio.ndim != 1:
            raise ValueError("Input audio must be a 1D tensor.")

        win_length = int(self.win_sec * sr)
        hop_length = int(self.hop_sec * sr)
        half_win = win_length // 2
        padded_audio = F.pad(audio, (half_win, half_win), mode="constant", value=0)
        return padded_audio.unfold(0, win_length, hop_length).clone()


class TorchAudioAugmentationFactory:
    def __init__(self, cfg: Optional[Dict[str, Any]]):
        self.cfg = cfg

    def build(self, sample_rate: Optional[int] = None):
        if not bool(cfg_get(self.cfg, "enabled", False)):
            return None

        try:
            from torch_audiomentations import (
                AddBackgroundNoise,
                AddColoredNoise,
                BandPassFilter,
                BandStopFilter,
                Compose,
                Gain,
                HighPassFilter,
                LowPassFilter,
                PeakNormalization,
                PitchShift,
            )
        except ImportError as exc:
            raise ImportError(
                "audio_on_the_fly.augmentation.enabled=True requires "
                "torch-audiomentations. Install it before training."
            ) from exc

        transforms = []

        def add_transform(key, cls, **defaults):
            t_cfg = cfg_get(self.cfg, key, None)
            if not bool(cfg_get(t_cfg, "enabled", False)):
                return
            params = dict(defaults)
            for name in defaults:
                params[name] = cfg_get(t_cfg, name, defaults[name])
            params["p"] = float(cfg_get(t_cfg, "p", defaults.get("p", 0.5)))
            if cls is PitchShift:
                min_key = "min_transpose_semitones"
                max_key = "max_transpose_semitones"
                if float(params[min_key]) == float(params[max_key]):
                    jitter = float(cfg_get(t_cfg, "transpose_jitter_semitones", 0.1))
                    center = float(params[min_key])
                    params[min_key] = center - jitter
                    params[max_key] = center + jitter
            if sample_rate is not None:
                params["sample_rate"] = sample_rate
            params["output_type"] = "dict"
            transforms.append(cls(**params))

        add_transform(
            "snr",
            AddColoredNoise,
            min_snr_in_db=15.0,
            max_snr_in_db=15.0,
            min_f_decay=0.0,
            max_f_decay=0.0,
            p=0.5,
        )
        add_transform(
            "pitch_up",
            PitchShift,
            min_transpose_semitones=2.0,
            max_transpose_semitones=2.0,
            p=0.5,
        )
        add_transform(
            "pitch_down",
            PitchShift,
            min_transpose_semitones=-2.0,
            max_transpose_semitones=-2.0,
            p=0.5,
        )
        add_transform("gain", Gain, min_gain_in_db=-6.0, max_gain_in_db=6.0, p=0.5)
        add_transform("peak_normalization", PeakNormalization, p=0.5)
        add_transform(
            "add_colored_noise",
            AddColoredNoise,
            min_snr_in_db=3.0,
            max_snr_in_db=30.0,
            min_f_decay=-2.0,
            max_f_decay=2.0,
            p=0.5,
        )

        bg_cfg = cfg_get(self.cfg, "add_background_noise", None)
        if bool(cfg_get(bg_cfg, "enabled", False)):
            background_paths = cfg_get(bg_cfg, "background_paths", None)
            if not background_paths:
                raise ValueError(
                    "add_background_noise.enabled=True requires background_paths."
                )
            transforms.append(
                AddBackgroundNoise(
                    background_paths=background_paths,
                    min_snr_in_db=float(cfg_get(bg_cfg, "min_snr_in_db", 3.0)),
                    max_snr_in_db=float(cfg_get(bg_cfg, "max_snr_in_db", 30.0)),
                    p=float(cfg_get(bg_cfg, "p", 0.5)),
                    sample_rate=sample_rate,
                    output_type="dict",
                )
            )

        add_transform(
            "high_pass_filter",
            HighPassFilter,
            min_cutoff_freq=20.0,
            max_cutoff_freq=2400.0,
            p=0.5,
        )
        add_transform(
            "low_pass_filter",
            LowPassFilter,
            min_cutoff_freq=150.0,
            max_cutoff_freq=7500.0,
            p=0.5,
        )
        add_transform(
            "band_pass_filter",
            BandPassFilter,
            min_center_frequency=200.0,
            max_center_frequency=4000.0,
            min_bandwidth_fraction=0.5,
            max_bandwidth_fraction=1.99,
            p=0.5,
        )
        add_transform(
            "band_stop_filter",
            BandStopFilter,
            min_center_frequency=200.0,
            max_center_frequency=4000.0,
            min_bandwidth_fraction=0.5,
            max_bandwidth_fraction=1.99,
            p=0.5,
        )

        if len(transforms) == 0:
            logger.warning("audio_on_the_fly augmentation is enabled but no transform is enabled.")
            return None

        return Compose(
            transforms=transforms,
            shuffle=bool(cfg_get(self.cfg, "shuffle", False)),
            p=float(cfg_get(self.cfg, "p", 1.0)),
            output_type="dict",
        )


class OnTheFlyClapExtractor:
    def __init__(
        self,
        cfg: Dict[str, Any],
        max_audio_len: int,
        device: str,
        is_training: bool,
    ):
        self.cfg = cfg
        self.max_audio_len = max_audio_len
        requested_device = cfg_get(cfg, "device", None) or device
        if requested_device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA was requested for audio_on_the_fly but is not available. Falling back to CPU.")
            requested_device = "cpu"
        self.device = requested_device
        requested_augment_device = cfg_get(cfg, "augmentation_device", "cpu")
        if requested_augment_device == "cuda" and not torch.cuda.is_available():
            logger.warning(
                "CUDA was requested for audio_on_the_fly augmentation but is not available. Falling back to CPU."
            )
            requested_augment_device = "cpu"
        self.augmentation_device = requested_augment_device
        self.is_training = is_training
        self.audio_dir = cfg_get(cfg, "audio_dir", None)
        self.audio_dirs = self._normalize_audio_dirs(self.audio_dir)
        self.clip_from_source_audio = bool(cfg_get(cfg, "clip_from_source_audio", True))
        self.recursive_audio_lookup = bool(cfg_get(cfg, "recursive_audio_lookup", True))
        self.normalize_features = bool(cfg_get(cfg, "normalize_features", True))
        self.clap_cfg = cfg_get(cfg, "clap", {})
        self.sample_rate = int(cfg_get(self.clap_cfg, "sample_rate", 44100))
        self.win_sec = float(cfg_get(self.clap_cfg, "win_sec", 1.0))
        self.hop_sec = float(cfg_get(self.clap_cfg, "hop_sec", 1.0))
        self.batch_size = int(cfg_get(self.clap_cfg, "batch_size", 32))
        self.version = cfg_get(self.clap_cfg, "version", "2023")
        self._clap = None
        self._augment = None
        self._audio_path_cache: Dict[str, Path] = {}
        self._sliding_windows = SlidingWindows(self.win_sec, self.hop_sec)

    @staticmethod
    def _normalize_audio_dirs(audio_dir) -> list:
        if audio_dir is None:
            return []
        if isinstance(audio_dir, (str, Path)):
            return [Path(audio_dir)]
        return [Path(item) for item in audio_dir]

    def _load_clap(self):
        if self._clap is not None:
            return self._clap
        try:
            from msclap import CLAP
        except ImportError as exc:
            raise ImportError(
                "audio_on_the_fly.enabled=True with CLAP features requires msclap."
            ) from exc

        use_cuda = self.device == "cuda" and torch.cuda.is_available()
        self._clap = CLAP(use_cuda=use_cuda, version=self.version)
        return self._clap

    def _load_augment(self):
        if self._augment is not None:
            return self._augment
        aug_cfg = cfg_get(self.cfg, "augmentation", None)
        apply_on_eval = bool(cfg_get(aug_cfg, "apply_on_eval", False))
        if self.is_training or apply_on_eval:
            self._augment = TorchAudioAugmentationFactory(aug_cfg).build(
                sample_rate=self.sample_rate
            )
        return self._augment

    def _resolve_audio_path(self, meta: Dict[str, Any]) -> Path:
        meta_info = meta.get("meta", {})
        audio_name = meta_info.get("source_audio") if self.clip_from_source_audio else None
        if audio_name is None:
            audio_name = meta.get("audio_path") or meta.get("path") or meta["vid"]

        path = Path(audio_name)
        if path.exists():
            return path
        if not self.audio_dirs:
            raise FileNotFoundError(
                "audio_on_the_fly.audio_dir is not set and the jsonl audio path "
                f"does not exist: {audio_name}"
            )

        for base_dir in self.audio_dirs:
            candidates = [base_dir / audio_name]
            if path.suffix == "":
                candidates.extend(base_dir / f"{audio_name}{suffix}" for suffix in [".wav", ".flac", ".mp3"])
            for candidate in candidates:
                if candidate.exists():
                    return candidate

        cache_key = str(audio_name)
        if cache_key in self._audio_path_cache:
            return self._audio_path_cache[cache_key]
        if self.recursive_audio_lookup:
            for base_dir in self.audio_dirs:
                matches = list(base_dir.rglob(path.name))
                if not matches and path.suffix == "":
                    for suffix in [".wav", ".flac", ".mp3"]:
                        matches = list(base_dir.rglob(f"{path.name}{suffix}"))
                        if matches:
                            break
                if matches:
                    self._audio_path_cache[cache_key] = matches[0]
                    return matches[0]

        raise FileNotFoundError(f"Could not resolve source audio: {audio_name}")

    def _load_audio_chunk(self, meta: Dict[str, Any]):
        try:
            import librosa
        except ImportError as exc:
            raise ImportError("audio_on_the_fly.enabled=True requires librosa.") from exc

        path = self._resolve_audio_path(meta)
        meta_info = meta.get("meta", {})
        offset = float(meta_info.get("chunk_start_in_source", 0.0)) if self.clip_from_source_audio else 0.0
        duration = meta_info.get("chunk_end_in_source", None)
        if duration is not None and self.clip_from_source_audio:
            duration = max(0.0, float(duration) - offset)
        else:
            duration = meta.get("duration", None)

        audio, sr = librosa.load(
            str(path),
            sr=None,
            mono=True,
            offset=offset,
            duration=duration,
        )
        return audio.astype(np.float32), int(sr)

    def _augment_audio(self, audio: np.ndarray, sr: int) -> torch.Tensor:
        samples = torch.from_numpy(audio).float().view(1, 1, -1).to(
            self.augmentation_device
        )
        if sr != self.sample_rate:
            resampler = T.Resample(sr, self.sample_rate).to(self.augmentation_device)
            samples = resampler(samples)
        augment = self._load_augment()
        if augment is not None:
            augment = augment.to(self.augmentation_device)
            samples = augment(samples=samples, sample_rate=self.sample_rate).samples
        return samples[0, 0]

    @torch.no_grad()
    def extract(self, meta: Dict[str, Any]) -> np.ndarray:
        clap = self._load_clap()
        audio, sr = self._load_audio_chunk(meta)
        audio_tensor = self._augment_audio(audio, sr)
        frames = self._sliding_windows(audio_tensor, self.sample_rate)

        features = []
        for i in range(0, frames.size(0), self.batch_size):
            batch_frames = frames[i : i + self.batch_size].to(self.device)
            output = clap.clap.audio_encoder.base(batch_frames)["embedding"]
            features.append(output.detach().cpu())

        feat = torch.cat(features, dim=0).numpy().astype(np.float32)
        feat = feat[: self.max_audio_len]
        if self.normalize_features:
            norm = np.linalg.norm(feat, axis=1, keepdims=True)
            feat = feat / np.maximum(norm, 1e-5)
        return feat
