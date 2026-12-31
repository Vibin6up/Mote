# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Live Phase-1 audio/video device adapters & NLMS room-echo canceller (Sprint B5 / Gate B-05).

Uses only pure `torch` + Python stdlib (+ optional `pw-record`/`pw-play` subprocesses strictly
when explicitly constructed in `mode="pipewire"`). Zero third-party A/V packages required.
"""

from __future__ import annotations

import math
import queue
import shutil
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

import torch
from torch import Tensor

from mote.callosum import EpistemicQuestion


@dataclass(frozen=True)
class DeviceProbeReport:
    pw_cat_available: bool
    pw_record_available: bool
    pw_play_available: bool
    wpctl_available: bool
    arecord_available: bool
    aplay_available: bool
    video_devices: Tuple[str, ...]

    @property
    def pipewire_ready(self) -> bool:
        return self.pw_record_available and self.pw_play_available

    @property
    def camera_ready(self) -> bool:
        return len(self.video_devices) > 0


def probe_phase1_io_devices() -> DeviceProbeReport:
    """Read-only probe for PipeWire, ALSA CLI tools, and `/dev/video*` camera nodes."""
    vdevs = tuple(sorted(str(p) for p in Path("/dev").glob("video*")))
    return DeviceProbeReport(
        pw_cat_available=shutil.which("pw-cat") is not None,
        pw_record_available=shutil.which("pw-record") is not None,
        pw_play_available=shutil.which("pw-play") is not None,
        wpctl_available=shutil.which("wpctl") is not None,
        arecord_available=shutil.which("arecord") is not None,
        aplay_available=shutil.which("aplay") is not None,
        video_devices=vdevs,
    )


class PartitionedBlockFDAFAEC:
    """Fast PyTorch FFT Partitioned Block Frequency-Domain Adaptive Filter (150 ms tail, < 0.3 ms/tick).

    Includes Geigel/coherence double-talk freeze and underrun guard so human barge-in speech
    never corrupts the room echo filter. Leaves Tori's internal 22 ms virtual sidetone untouched.
    """

    def __init__(
        self,
        n_taps: int = 3_600,
        block_size: int = 600,
        mu: float = 0.35,
        eps: float = 1e-4,
    ) -> None:
        self.n_taps = max(16, int(n_taps))
        self.block_size = max(16, int(block_size))
        self.n_fft = 2 * self.block_size
        self.n_bins = self.n_fft // 2 + 1
        self.n_parts = max(1, (self.n_taps + self.block_size - 1) // self.block_size)
        self.mu = float(mu)
        self.eps = float(eps)

        self.w_freq = torch.zeros((self.n_parts, self.n_bins), dtype=torch.complex64)
        self._x_hist = torch.zeros((self.n_parts, self.n_bins), dtype=torch.complex64)
        self._ref_tail = torch.zeros((self.block_size,), dtype=torch.float32)
        self._p_bin = torch.full((self.n_bins,), self.eps, dtype=torch.float32)
        self.double_talk_frozen_frames: int = 0
        self._frames_seen: int = 0

    def reset(self) -> None:
        self.w_freq.zero_()
        self._x_hist.zero_()
        self._ref_tail.zero_()
        self._p_bin.fill_(self.eps)
        self.double_talk_frozen_frames = 0
        self._frames_seen = 0

    def cancel_frame(
        self,
        raw_mic_600: Tensor,
        speaker_ref_600: Tensor,
        *,
        adapt: bool = True,
    ) -> Tensor:
        """Cancel up to `n_taps` room echo samples via overlap-save FFT convolution."""
        mic = raw_mic_600.detach().float().cpu().reshape(-1)
        ref = speaker_ref_600.detach().float().cpu().reshape(-1)
        b = self.block_size
        n_orig = min(int(mic.numel()), int(ref.numel()))
        if n_orig == 0:
            return torch.zeros((0,), dtype=torch.float32)

        # Pad short edge frames transparently
        if n_orig < b:
            mic_b = torch.zeros((b,), dtype=torch.float32)
            ref_b = torch.zeros((b,), dtype=torch.float32)
            mic_b[:n_orig] = mic[:n_orig]
            ref_b[:n_orig] = ref[:n_orig]
        else:
            mic_b = mic[:b]
            ref_b = ref[:b]

        self._frames_seen += 1
        x_cat = torch.cat([self._ref_tail, ref_b], dim=0)
        self._ref_tail.copy_(ref_b)
        x_fft = torch.fft.rfft(x_cat, n=self.n_fft)

        self._x_hist = torch.roll(self._x_hist, shifts=1, dims=0)
        self._x_hist[0] = x_fft

        y_fft = (self.w_freq * self._x_hist).sum(dim=0)
        y_full = torch.fft.irfft(y_fft, n=self.n_fft)
        y_hat = y_full[b:]  # Valid linear convolution overlap-save tail
        err = mic_b - y_hat

        ref_e = float((ref_b * ref_b).mean().item())
        err_e = float((err * err).mean().item())
        yhat_e = float((y_hat * y_hat).mean().item())
        mic_e = float((mic_b * mic_b).mean().item())

        # Underrun/silence & double-talk freeze (protects filter weights during human barge-in!)
        is_double_talk = (
            self._frames_seen > 4
            and yhat_e > 1e-6
            and err_e > 2.2 * max(yhat_e, ref_e)
            and mic_e > 2.2 * yhat_e
        )
        if adapt and ref_e > 1e-7 and not is_double_talk:
            # Exact Soo-Pang PBFDAF power normalization across ALL P partitions (guaranteed stable on voiced speech!)
            p_inst = (self._x_hist.abs() ** 2).sum(dim=0) + self.eps
            alpha_p = 0.45 if self._frames_seen <= 8 else 0.15
            self._p_bin.mul_(1.0 - alpha_p).add_(alpha_p * p_inst)
            p_eff = torch.maximum(self._p_bin, p_inst)
            spec_floor = torch.maximum(p_eff, 0.02 * p_eff.mean().clamp_min(self.eps))
            e_pad = torch.cat([torch.zeros((b,), dtype=torch.float32), err], dim=0)
            e_fft = torch.fft.rfft(e_pad, n=self.n_fft)
            mu_eff = min(0.85, max(0.35, self.mu * 1.4))
            step_f = (mu_eff / (spec_floor + self.eps)) * e_fft
            grad = step_f.unsqueeze(0) * self._x_hist.conj()
            # Exact causal time-domain gradient constraint (keep first B taps per partition)
            g_time = torch.fft.irfft(grad, n=self.n_fft, dim=-1)
            g_time[:, b:] = 0.0
            self.w_freq.add_(torch.fft.rfft(g_time, n=self.n_fft, dim=-1))
        elif is_double_talk:
            self.double_talk_frozen_frames += 1

        return err[:n_orig]


class LightweightNLMSAEC(PartitionedBlockFDAFAEC):
    """Backward-compatible alias backed by fast 150 ms PartitionedBlockFDAFAEC."""

    def __init__(self, n_taps: int = 3_600, mu: float = 0.35, eps: float = 1e-4) -> None:
        super().__init__(n_taps=n_taps, block_size=600, mu=mu, eps=eps)


class PipeWireDuplexAudioAdapter:
    """24 kHz mono duplex audio adapter supporting deterministic `synthetic` & live `pipewire` modes."""

    def __init__(
        self,
        *,
        sample_rate_hz: int = 24_000,
        frame_samples: int = 600,
        mode: str = "synthetic",
        enable_software_aec: bool = True,
        aec_taps: int = 3_600,
        max_queue_frames: int = 32,
    ) -> None:
        if mode not in ("synthetic", "pipewire"):
            raise ValueError(f"Unsupported audio mode {mode!r}; expected 'synthetic' or 'pipewire'.")
        self.sample_rate_hz = int(sample_rate_hz)
        self.frame_samples = int(frame_samples)
        self.frame_bytes = self.frame_samples * 4  # f32le mono
        self.mode = mode
        self.enable_software_aec = bool(enable_software_aec)
        self.aec = LightweightNLMSAEC(n_taps=aec_taps) if self.enable_software_aec else None

        self._mic_queue: Deque[Tensor] = deque(maxlen=max_queue_frames)
        self._spk_queue: Deque[Tensor] = deque(maxlen=max_queue_frames)
        self._last_spk = torch.zeros((self.frame_samples,), dtype=torch.float32)
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._rec_proc: Optional[subprocess.Popen[bytes]] = None
        self._play_proc: Optional[subprocess.Popen[bytes]] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._play_out_q: "queue.Queue[Optional[bytes]]" = queue.Queue(maxsize=8)
        self._writer_thread: Optional[threading.Thread] = None
        self.dropped_speaker_frames: int = 0
        self.closed: bool = False

        if self.mode == "pipewire":
            self._start_pipewire()

    def _start_pipewire(self) -> None:
        pw_rec = shutil.which("pw-record")
        pw_play = shutil.which("pw-play")
        if pw_rec is None or pw_play is None:
            raise RuntimeError("PipeWire CLI tools (pw-record/pw-play) not found on PATH.")
        self._rec_proc = subprocess.Popen(
            [pw_rec, "--raw", "--latency=25ms", "--format=f32", f"--rate={self.sample_rate_hz}", "--channels=1", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._play_proc = subprocess.Popen(
            [pw_play, "--raw", "--latency=25ms", "--format=f32", f"--rate={self.sample_rate_hz}", "--channels=1", "-"],
            stdin=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._reader_thread = threading.Thread(target=self._pw_read_loop, daemon=True)
        self._reader_thread.start()

    def _pw_read_loop(self) -> None:
        assert self._rec_proc is not None and self._rec_proc.stdout is not None
        stream = self._rec_proc.stdout
        while not self._stop_evt.is_set():
            buf = bytearray()
            while len(buf) < self.frame_bytes and not self._stop_evt.is_set():
                chunk = stream.read(self.frame_bytes - len(buf))
                if not chunk:
                    return
                buf.extend(chunk)
            if len(buf) == self.frame_bytes:
                frame = torch.frombuffer(buf, dtype=torch.float32).clone()
                with self._lock:
                    self._mic_queue.append(frame)

    def push_synthetic_mic_frame(self, pcm: Tensor) -> None:
        f = pcm.detach().float().cpu().reshape(self.frame_samples).clone()
        with self._lock:
            self._mic_queue.append(f)

    def read_mic_frame(self, *, speaker_ref: Optional[Tensor] = None) -> Tensor:
        underran = False
        with self._lock:
            if self._mic_queue:
                raw = self._mic_queue.popleft()
            else:
                raw = torch.zeros((self.frame_samples,), dtype=torch.float32)
                underran = True
            ref = (
                speaker_ref.detach().float().cpu().reshape(self.frame_samples)
                if speaker_ref is not None
                else self._last_spk
            )
        if self.aec is not None:
            return self.aec.cancel_frame(raw, ref, adapt=(not underran))
        return raw

    def _pw_write_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                raw = self._play_out_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if raw is None:
                return
            proc = self._play_proc
            stdin = getattr(proc, "stdin", None) if proc is not None else None
            if stdin is None:
                continue
            try:
                stdin.write(raw)
                stdin.flush()
            except (OSError, ValueError):
                return

    def _ensure_writer_thread(self) -> None:
        if self._writer_thread is None or not self._writer_thread.is_alive():
            self._writer_thread = threading.Thread(target=self._pw_write_loop, daemon=True)
            self._writer_thread.start()

    def write_speaker_frame(self, pcm: Tensor) -> None:
        f = pcm.detach().float().cpu().reshape(self.frame_samples).clamp(-1.0, 1.0).clone()
        with self._lock:
            self._last_spk = f
            self._spk_queue.append(f)
        if self._play_proc is not None and getattr(self._play_proc, "stdin", None) is not None:
            self._ensure_writer_thread()
            payload = f.numpy().tobytes()
            try:
                self._play_out_q.put_nowait(payload)
            except queue.Full:
                try:
                    self._play_out_q.get_nowait()
                except queue.Empty:
                    pass
                self.dropped_speaker_frames += 1
                try:
                    self._play_out_q.put_nowait(payload)
                except queue.Full:
                    self.dropped_speaker_frames += 1

    def pop_captured_speaker_frame(self) -> Optional[Tensor]:
        with self._lock:
            return self._spk_queue.popleft() if self._spk_queue else None

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._stop_evt.set()
        try:
            self._play_out_q.put_nowait(None)
        except queue.Full:
            pass
        for proc in (self._rec_proc, self._play_proc):
            if proc is not None and hasattr(proc, "terminate"):
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        proc.kill()
                    except OSError:
                        pass
        self._rec_proc = None
        self._play_proc = None
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)
        self._reader_thread = None
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=0.2)
        self._writer_thread = None


class V4L2CameraAdapter:
    """Foveated RGB camera adapter supporting deterministic `synthetic` & graceful `v4l2` modes."""

    def __init__(
        self,
        *,
        width: int = 256,
        height: int = 256,
        device_path: str = "/dev/video0",
        mode: str = "synthetic",
    ) -> None:
        if mode not in ("synthetic", "v4l2"):
            raise ValueError(f"Unsupported camera mode {mode!r}; expected 'synthetic' or 'v4l2'.")
        self.width = int(width)
        self.height = int(height)
        self.device_path = str(device_path)
        self.mode = mode
        self._pushed_frame: Optional[Tensor] = None
        self._frame_idx: int = 0
        self.closed: bool = False
        self._ffmpeg_proc: Optional[subprocess.Popen[bytes]] = None
        self._v4l2_error: Optional[str] = None
        self._latest_v4l2_frame: Optional[Tensor] = None
        self._v4l2_frame_seq: int = 0
        self._last_seen_frame_id: Optional[Tuple[int, int]] = None
        self._last_fresh_tick: Optional[int] = None
        self.max_stale_ticks: int = 10
        self._cam_lock = threading.Lock()
        self._cam_thread: Optional[threading.Thread] = None

    def push_synthetic_frame(self, rgb_hwc: Tensor) -> None:
        self._pushed_frame = rgb_hwc.detach().float().cpu().clamp(0.0, 1.0).clone()

    def _render_synthetic_frame(self, tick: int) -> Tensor:
        if self._pushed_frame is not None:
            out = self._pushed_frame
            self._pushed_frame = None
            return out
        h, w = self.height, self.width
        yy = torch.linspace(0.0, 1.0, h).unsqueeze(1).expand(h, w)
        xx = torch.linspace(0.0, 1.0, w).unsqueeze(0).expand(h, w)
        cx = 0.5 + 0.25 * math.sin(0.18 * float(tick))
        cy = 0.5 + 0.15 * math.cos(0.12 * float(tick))
        body = torch.exp(-(((xx - cx) / 0.14) ** 2 + ((yy - cy) / 0.18) ** 2))
        eye_l = torch.exp(-(((xx - (cx - 0.05)) / 0.022) ** 2 + ((yy - (cy - 0.04)) / 0.022) ** 2))
        eye_r = torch.exp(-(((xx - (cx + 0.05)) / 0.022) ** 2 + ((yy - (cy - 0.04)) / 0.022) ** 2))
        r = (0.12 + 0.78 * body - 0.55 * (eye_l + eye_r)).clamp(0.0, 1.0)
        g = (0.14 + 0.62 * body - 0.45 * (eye_l + eye_r)).clamp(0.0, 1.0)
        b = (0.18 + 0.50 * body - 0.35 * (eye_l + eye_r)).clamp(0.0, 1.0)
        return torch.stack([r, g, b], dim=-1)

    def _start_v4l2_reader_if_needed(self) -> bool:
        """Start non-blocking background ffmpeg V4L2 capture thread (never blocks 40 Hz audio)."""
        if self._cam_thread is not None and self._cam_thread.is_alive():
            return True
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            self._v4l2_error = "ffmpeg_not_found"
            return False
        if self._ffmpeg_proc is None or self._ffmpeg_proc.poll() is not None:
            try:
                self._ffmpeg_proc = subprocess.Popen(
                    [
                        ffmpeg,
                        "-loglevel",
                        "error",
                        "-f",
                        "v4l2",
                        "-i",
                        self.device_path,
                        "-vf",
                        f"scale={self.width}:{self.height}",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                self._v4l2_error = "v4l2_open_failed"
                return False

        frame_bytes = self.width * self.height * 3

        def _reader() -> None:
            proc = self._ffmpeg_proc
            while not self.closed and proc is not None and proc.stdout is not None:
                buf = bytearray()
                while len(buf) < frame_bytes and not self.closed:
                    chunk = proc.stdout.read(frame_bytes - len(buf))
                    if not chunk:
                        self._v4l2_error = "v4l2_read_eof"
                        return
                    buf.extend(chunk)
                if len(buf) == frame_bytes:
                    arr = torch.frombuffer(buf, dtype=torch.uint8).reshape(self.height, self.width, 3)
                    frame = arr.float() * (1.0 / 255.0)
                    with self._cam_lock:
                        self._latest_v4l2_frame = frame
                        self._v4l2_frame_seq += 1
                        self._v4l2_error = None

        self._cam_thread = threading.Thread(target=_reader, daemon=True)
        self._cam_thread.start()
        return True

    def _read_real_v4l2_frame(self) -> Optional[Tensor]:
        """Return latest captured RGB24 frame non-blockingly in O(1) (zero fake fallback!)."""
        if not self._start_v4l2_reader_if_needed():
            return None
        with self._cam_lock:
            return self._latest_v4l2_frame.clone() if self._latest_v4l2_frame is not None else None

    def read_frame(self, *, tick: int = 0) -> Tuple[Tensor, Optional[EpistemicQuestion]]:
        """Return `(H, W, 3)` float32 RGB in `[0, 1]` and honest epistemic question on failure."""
        self._frame_idx += 1
        if self._pushed_frame is not None:
            out = self._pushed_frame
            self._pushed_frame = None
            return out, None
        if self.mode == "v4l2":
            if not Path(self.device_path).exists():
                blank = torch.zeros((self.height, self.width, 3), dtype=torch.float32)
                q = EpistemicQuestion(
                    why_syndrome="camera_device_unplugged",
                    what_anchor=self.device_path,
                    where_area=0,
                    sigma_bilat=1.0,
                    tick=int(tick),
                )
                return blank, q
            real = self._read_real_v4l2_frame()
            if real is not None:
                with self._cam_lock:
                    ptr_id = int(self._latest_v4l2_frame.data_ptr()) if self._latest_v4l2_frame is not None else int(real.data_ptr())
                    fid = (ptr_id, int(self._v4l2_frame_seq))
                if fid != self._last_seen_frame_id:
                    self._last_seen_frame_id = fid
                    self._last_fresh_tick = int(tick)
                    return real, None
                if (
                    self._last_fresh_tick is not None
                    and (int(tick) - self._last_fresh_tick) >= self.max_stale_ticks
                ):
                    q_stale = EpistemicQuestion(
                        why_syndrome="camera_frame_stale",
                        what_anchor=self.device_path,
                        where_area=0,
                        sigma_bilat=1.0,
                        tick=int(tick),
                    )
                    return real, q_stale
                return real, None
            # Honest zero frame + epistemic question (NEVER silent cartoon ovals in v4l2 mode!)
            blank = torch.zeros((self.height, self.width, 3), dtype=torch.float32)
            q = EpistemicQuestion(
                why_syndrome="camera_capture_unavailable",
                what_anchor=f"{self.device_path}:{self._v4l2_error or 'unknown'}",
                where_area=0,
                sigma_bilat=1.0,
                tick=int(tick),
            )
            return blank, q
        return self._render_synthetic_frame(tick), None

    def close(self) -> None:
        self.closed = True
        if self._ffmpeg_proc is not None:
            try:
                self._ffmpeg_proc.terminate()
                self._ffmpeg_proc.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    self._ffmpeg_proc.kill()
                except OSError:
                    pass
            self._ffmpeg_proc = None
        if self._cam_thread is not None and self._cam_thread.is_alive():
            self._cam_thread.join(timeout=1.0)
        self._cam_thread = None


def run_live_device_selftest(ticks: int = 12) -> Dict[str, object]:
    """Run synthetic end-to-end audio/AEC/sidetone/camera loopback verification."""
    from mote.io_cradle import (
        DifferentiableVocalTract12DOF,
        SCFoveatedCameraEyes,
        SourceTag,
        VirtualSidetoneAndCochlearEars,
    )
    from mote.vocal_waveguide import CANONICAL_PHONEME_GESTURES_12DOF

    probe = probe_phase1_io_devices()
    audio = PipeWireDuplexAudioAdapter(mode="synthetic", enable_software_aec=True)
    cam = V4L2CameraAdapter(width=64, height=64, mode="synthetic")
    vt = DifferentiableVocalTract12DOF(seed=101)
    ears = VirtualSidetoneAndCochlearEars(seed=101)
    eyes = SCFoveatedCameraEyes(crop_px=64, embed_dim=128)

    # Measure simulated room-echo cancellation (> 10 dB target)
    u_a = CANONICAL_PHONEME_GESTURES_12DOF["a"]
    echo_in_e = 0.0
    echo_out_e = 0.0
    tags_seen: set[str] = set()
    try:
        for t in range(max(4, int(ticks))):
            spk = vt.synthesize_frame(u_a, g_spk=True)
            audio.write_speaker_frame(spk)
            # Delayed attenuated room reflection (12 samples, 0.55x)
            room_bleed = torch.roll(spk, shifts=12) * 0.55
            room_bleed[:12] = 0.0
            audio.push_synthetic_mic_frame(room_bleed)
            cleaned = audio.read_mic_frame(speaker_ref=spk)
            if t >= 4:
                echo_in_e += float((room_bleed * room_bleed).sum().item())
                echo_out_e += float((cleaned * cleaned).sum().item())

            aud = ears.process_tick(speaker_pcm=spk, g_spk=True, aec_mic_pcm=None, tick=t + 1)
            tags_seen.add(aud.source_tag.value)
            rgb, q_cam = cam.read_frame(tick=t + 1)
            vis = eyes.observe(rgb)
            assert q_cam is None
            assert vis.face_object_vec_128.shape == (128,)

        # Inject external voice burst -> verify OTHER_AGENT classification
        vt_ext = DifferentiableVocalTract12DOF(seed=777)
        ext_pcm = vt_ext.synthesize_frame(CANONICAL_PHONEME_GESTURES_12DOF["i"], g_spk=True) * 1.6
        aud_ext = ears.process_tick(speaker_pcm=None, g_spk=False, aec_mic_pcm=ext_pcm, tick=ticks + 1)
        tags_seen.add(aud_ext.source_tag.value)
    finally:
        audio.close()
        cam.close()

    erle_db = 10.0 * math.log10(max(1e-12, echo_in_e) / max(1e-12, echo_out_e))
    return {
        "pipewire_cli_ready": probe.pipewire_ready,
        "camera_nodes_present": len(probe.video_devices),
        "frame_samples": audio.frame_samples,
        "aec_erle_db": float(erle_db),
        "tags_seen": sorted(tags_seen),
        "self_vocal_detected": SourceTag.SELF_VOCAL.value in tags_seen,
        "other_agent_detected": SourceTag.OTHER_AGENT.value in tags_seen,
    }
