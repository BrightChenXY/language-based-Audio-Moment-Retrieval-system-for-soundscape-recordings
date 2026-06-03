import logging
import json
import hashlib
import math
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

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


class TorchaudioSpectrogramMasking:
    def __init__(self, cfg: Optional[Dict[str, Any]]):
        self.cfg = cfg
        self.enabled = bool(cfg_get(cfg, "enabled", False))
        self.p = float(cfg_get(cfg, "p", 1.0))
        self.layout = str(cfg_get(cfg, "layout", "time_freq")).lower()
        self.mask_value = float(cfg_get(cfg, "mask_value", 0.0))

        freq_cfg = cfg_get(cfg, "frequency_masking", None)
        time_cfg = cfg_get(cfg, "time_masking", None)
        self.frequency_enabled = bool(cfg_get(freq_cfg, "enabled", False))
        self.frequency_p = float(cfg_get(freq_cfg, "p", 0.5))
        self.frequency_num_masks = max(1, int(cfg_get(freq_cfg, "num_masks", 1)))
        self.freq_mask_param = int(cfg_get(freq_cfg, "freq_mask_param", 12))
        self.frequency_iid_masks = bool(cfg_get(freq_cfg, "iid_masks", True))

        self.time_enabled = bool(cfg_get(time_cfg, "enabled", False))
        self.time_p = float(cfg_get(time_cfg, "p", 0.5))
        self.time_num_masks = max(1, int(cfg_get(time_cfg, "num_masks", 1)))
        self.time_mask_param = int(cfg_get(time_cfg, "time_mask_param", 24))
        self.time_iid_masks = bool(cfg_get(time_cfg, "iid_masks", True))
        self.time_max_mask_proportion = float(cfg_get(time_cfg, "max_mask_proportion", 1.0))

        self.hook_module_name = cfg_get(cfg, "hook_module_name", None)
        self.hook_match_keywords = tuple(
            str(item).lower()
            for item in cfg_get(
                cfg,
                "hook_match_keywords",
                ["logmel", "mel", "spectrogram", "spec"],
            )
        )

        self._frequency_mask = None
        self._time_mask = None

    def _build_transforms(self):
        try:
            from torchaudio.transforms import FrequencyMasking, TimeMasking
        except ImportError as exc:
            raise ImportError(
                "audio_on_the_fly.augmentation.spectrogram requires torchaudio."
            ) from exc

        if self.frequency_enabled and self._frequency_mask is None:
            self._frequency_mask = FrequencyMasking(
                freq_mask_param=self.freq_mask_param,
                iid_masks=self.frequency_iid_masks,
            )
        if self.time_enabled and self._time_mask is None:
            self._time_mask = TimeMasking(
                time_mask_param=self.time_mask_param,
                iid_masks=self.time_iid_masks,
                p=self.time_max_mask_proportion,
            )

    def _target_module(self, model):
        named_modules = list(model.named_modules())
        if self.hook_module_name:
            for name, module in named_modules:
                if name == self.hook_module_name:
                    return name, module
            logger.warning(
                "CLAP spectrogram masking hook_module_name was not found: %s",
                self.hook_module_name,
            )
            return None, None

        for name, module in named_modules:
            haystack = f"{name} {module.__class__.__name__}".lower()
            if any(keyword in haystack for keyword in self.hook_match_keywords):
                return name, module
        return None, None

    def install(self, clap_base):
        if not self.enabled or (not self.frequency_enabled and not self.time_enabled):
            return None
        self._build_transforms()
        name, module = self._target_module(clap_base)
        if module is None:
            logger.warning(
                "CLAP spectrogram masking is enabled, but no spectrogram/logmel "
                "module was found. Set augmentation.spectrogram.hook_module_name "
                "for this CLAP implementation."
            )
            return None

        logger.info("Installing CLAP spectrogram masking hook on module: %s", name)
        return module.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        return self._mask_output(output)

    def _mask_output(self, output):
        if torch.is_tensor(output):
            return self._mask_tensor(output)
        if isinstance(output, tuple):
            return tuple(self._mask_output(item) for item in output)
        if isinstance(output, list):
            return [self._mask_output(item) for item in output]
        if isinstance(output, dict):
            return {key: self._mask_output(value) for key, value in output.items()}
        return output

    def _mask_tensor(self, tensor: torch.Tensor):
        if tensor.ndim < 3 or random.random() >= self.p:
            return tensor

        masked = tensor
        transposed = False
        if self.layout == "time_freq":
            masked = masked.transpose(-1, -2)
            transposed = True
        elif self.layout != "freq_time":
            raise ValueError(
                "audio_on_the_fly.augmentation.spectrogram.layout must be "
                "'time_freq' or 'freq_time'."
            )

        if self.frequency_enabled and random.random() < self.frequency_p:
            for _ in range(self.frequency_num_masks):
                masked = self._frequency_mask(masked, mask_value=self.mask_value)
        if self.time_enabled and random.random() < self.time_p:
            for _ in range(self.time_num_masks):
                masked = self._time_mask(masked, mask_value=self.mask_value)

        if transposed:
            masked = masked.transpose(-1, -2)
        return masked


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
        self.resample_backend = str(cfg_get(self.clap_cfg, "resample_backend", "soxr")).lower()
        self.resample_quality = cfg_get(self.clap_cfg, "resample_quality", "HQ")
        self.version = cfg_get(self.clap_cfg, "version", "2023")
        cache_cfg = cfg_get(cfg, "cache", None)
        self.cache_enabled = bool(cfg_get(cache_cfg, "enabled", False))
        cache_dir = cfg_get(cache_cfg, "dir", None)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache_id = str(cfg_get(cache_cfg, "id", "default"))
        self.cache_after_normalization = bool(
            cfg_get(cache_cfg, "after_normalization", True)
        )
        self.empty_cache_interval = int(cfg_get(self.clap_cfg, "empty_cache_interval", 0))
        self._clap = None
        self._augment = None
        self._spectrogram_masking = None
        self._spectrogram_masking_handle = None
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
        spectrogram_masking = self._load_spectrogram_masking()
        if spectrogram_masking is not None:
            self._spectrogram_masking_handle = spectrogram_masking.install(
                self._clap.clap.audio_encoder.base
            )
        return self._clap

    def _audio_chunk_info(self, meta: Dict[str, Any]):
        path = self._resolve_audio_path(meta)
        meta_info = meta.get("meta", {})
        offset = float(meta_info.get("chunk_start_in_source", 0.0)) if self.clip_from_source_audio else 0.0
        duration = meta_info.get("chunk_end_in_source", None)
        if duration is not None and self.clip_from_source_audio:
            duration = max(0.0, float(duration) - offset)
        else:
            duration = meta.get("duration", None)
            duration = None if duration is None else float(duration)
        return path, offset, duration

    @staticmethod
    def _jsonable_cfg(value):
        if isinstance(value, dict):
            return {str(k): OnTheFlyClapExtractor._jsonable_cfg(v) for k, v in sorted(value.items())}
        if isinstance(value, (list, tuple)):
            return [OnTheFlyClapExtractor._jsonable_cfg(v) for v in value]
        if isinstance(value, Path):
            return str(value)
        return value

    def _cache_path(self, meta: Dict[str, Any], path: Path, offset: float, duration: Optional[float]) -> Optional[Path]:
        if not self.cache_enabled or self.cache_dir is None:
            return None

        try:
            stat = path.stat()
            audio_identity = {
                "path": str(path.resolve()),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        except OSError:
            audio_identity = {"path": str(path)}

        key_payload = {
            "schema": 2,
            "cache_id": self.cache_id,
            "qid": meta.get("qid"),
            "vid": meta.get("vid"),
            "audio": audio_identity,
            "offset": round(float(offset), 6),
            "duration": None if duration is None else round(float(duration), 6),
            "clip_from_source_audio": self.clip_from_source_audio,
            "max_audio_len": self.max_audio_len,
            "normalize_features": self.normalize_features,
            "cache_after_normalization": self.cache_after_normalization,
            "clap": {
                "version": self.version,
                "sample_rate": self.sample_rate,
                "win_sec": self.win_sec,
                "hop_sec": self.hop_sec,
                "resample_backend": self.resample_backend,
                "resample_quality": self.resample_quality,
            },
            "augmentation": self._jsonable_cfg(cfg_get(self.cfg, "augmentation", None)),
        }
        raw_key = json.dumps(key_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        vid = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(meta.get("vid", "audio")))[:80]
        return self.cache_dir / digest[:2] / f"{vid}__{digest}.npz"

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

    def _load_spectrogram_masking(self):
        if self._spectrogram_masking is not None:
            return self._spectrogram_masking
        aug_cfg = cfg_get(self.cfg, "augmentation", None)
        apply_on_eval = bool(cfg_get(aug_cfg, "apply_on_eval", False))
        if not (self.is_training or apply_on_eval):
            return None
        spec_cfg = cfg_get(aug_cfg, "spectrogram", None)
        self._spectrogram_masking = TorchaudioSpectrogramMasking(spec_cfg)
        if not self._spectrogram_masking.enabled:
            return None
        return self._spectrogram_masking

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

    def _load_audio_chunk(self, meta: Dict[str, Any], chunk_info=None):
        try:
            import soundfile as sf
        except ImportError as exc:
            raise ImportError("audio_on_the_fly.enabled=True requires soundfile.") from exc

        path, offset, duration = chunk_info if chunk_info is not None else self._audio_chunk_info(meta)

        with sf.SoundFile(str(path)) as handle:
            sr = int(handle.samplerate)
            start_frame = max(0, int(round(offset * sr)))
            frame_count = -1 if duration is None else max(0, int(round(float(duration) * sr)))
            if start_frame:
                handle.seek(min(start_frame, len(handle)))
            audio = handle.read(frames=frame_count, dtype="float32", always_2d=False)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        audio = np.asarray(audio, dtype=np.float32)
        if sr != self.sample_rate:
            audio, sr = self._resample_audio(audio, sr)
        return np.ascontiguousarray(audio, dtype=np.float32), int(sr)

    def _resample_audio(self, audio: np.ndarray, sr: int):
        if self.resample_backend in ["soxr", "auto"]:
            try:
                import soxr

                return (
                    soxr.resample(audio, sr, self.sample_rate, quality=self.resample_quality).astype(np.float32),
                    self.sample_rate,
                )
            except ImportError:
                if self.resample_backend == "soxr":
                    raise

        if self.resample_backend in ["scipy", "auto"]:
            try:
                from scipy.signal import resample_poly

                gcd = math.gcd(int(sr), int(self.sample_rate))
                up = int(self.sample_rate) // gcd
                down = int(sr) // gcd
                return resample_poly(audio, up, down).astype(np.float32), self.sample_rate
            except ImportError:
                if self.resample_backend == "scipy":
                    raise

        if self.resample_backend in ["librosa", "auto"]:
            import librosa

            return (
                librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate).astype(np.float32),
                self.sample_rate,
            )

        raise ValueError(
            "audio_on_the_fly.clap.resample_backend must be one of "
            "['soxr', 'scipy', 'librosa', 'auto']."
        )

    def _augment_audio(self, audio: np.ndarray, sr: int) -> torch.Tensor:
        samples = torch.from_numpy(audio).float().view(1, 1, -1).to(
            self.augmentation_device
        )
        augment = self._load_augment()
        if augment is not None:
            augment = augment.to(self.augmentation_device)
            samples = augment(samples=samples, sample_rate=self.sample_rate).samples
        return samples[0, 0]

    @torch.no_grad()
    def extract(self, meta: Dict[str, Any]) -> np.ndarray:
        chunk_info = self._audio_chunk_info(meta)
        cache_path = self._cache_path(meta, *chunk_info)
        if cache_path is not None and cache_path.exists():
            try:
                with np.load(cache_path) as data:
                    if "features" in data.files and data["features"].size > 0:
                        return data["features"].astype(np.float32)
            except Exception:
                logger.warning("Ignoring invalid audio_on_the_fly cache file: %s", cache_path)

        clap = self._load_clap()
        audio, sr = self._load_audio_chunk(meta, chunk_info=chunk_info)
        audio_tensor = self._augment_audio(audio, sr)
        frames = self._sliding_windows(audio_tensor, self.sample_rate)

        features = []
        for i in range(0, frames.size(0), self.batch_size):
            batch_frames = frames[i : i + self.batch_size].to(self.device)
            output = clap.clap.audio_encoder.base(batch_frames)["embedding"]
            features.append(output.detach().cpu())
            if (
                self.empty_cache_interval > 0
                and self.device == "cuda"
                and len(features) % self.empty_cache_interval == 0
            ):
                torch.cuda.empty_cache()

        feat = torch.cat(features, dim=0).numpy().astype(np.float32)
        feat = feat[: self.max_audio_len]
        if self.normalize_features:
            norm = np.linalg.norm(feat, axis=1, keepdims=True)
            feat = feat / np.maximum(norm, 1e-5)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
            try:
                with tmp_path.open("wb") as handle:
                    np.savez(handle, features=feat)
                tmp_path.replace(cache_path)
            except Exception:
                logger.warning("Failed to write audio_on_the_fly cache file: %s", cache_path)
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        return feat
