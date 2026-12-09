from __future__ import annotations

import asyncio
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
import soundfile as sf
from deepgram import DeepgramClient

from config import Settings
from schemas.models import SpeakerRole, SpeakerTurn

logger = logging.getLogger(__name__)

DEFAULT_FINANCIAL_KEYWORDS: list[str] = [
    "EBITDA",
    "Sharpe",
    "basis points",
    "bps",
    "FOMC",
    "dot plot",
    "quantitative tightening",
    "duration",
    "convexity",
    "drawdown",
    "guidance",
    "free cash flow",
    "gross margin",
    "yield curve",
    "SOFR",
    "NVDA",
    "SPY",
]


def record_live_audio(
    output_path: Path,
    *,
    duration_seconds: int = 30,
    sample_rate: int = 16000,
    channels: int = 1,
    device: int | str | None = None,
) -> Path:
    """Capture live microphone/system audio via sounddevice and persist as 16-bit WAV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(duration_seconds * sample_rate)
    logger.info(
        "Recording %ss of live audio at %s Hz (channels=%s)...",
        duration_seconds,
        sample_rate,
        channels,
    )
    recording: np.ndarray = sd.rec(
        frames,
        samplerate=sample_rate,
        channels=channels,
        dtype="float32",
        device=device,
    )
    sd.wait()
    sf.write(str(output_path), recording, sample_rate, subtype="PCM_16")
    return output_path


def _infer_speaker_roles(utterances: list[dict[str, Any]]) -> dict[int, SpeakerRole]:
    """Assign Executive vs Analyst roles using airtime dominance and question heuristics."""
    if not utterances:
        return {}

    duration_by_speaker: Counter[int] = Counter()
    question_count_by_speaker: Counter[int] = Counter()
    for utt in utterances:
        spk = int(utt.get("speaker", 0))
        dur = max(0.0, float(utt.get("end", 0.0)) - float(utt.get("start", 0.0)))
        text = str(utt.get("transcript", ""))
        duration_by_speaker[spk] += dur
        if "?" in text:
            question_count_by_speaker[spk] += 1

    dominant_speaker = duration_by_speaker.most_common(1)[0][0]
    roles: dict[int, SpeakerRole] = {}
    for spk in duration_by_speaker:
        if spk == dominant_speaker:
            roles[spk] = SpeakerRole.EXECUTIVE
        elif question_count_by_speaker[spk] > 0:
            roles[spk] = SpeakerRole.ANALYST
        else:
            roles[spk] = SpeakerRole.ANALYST
    return roles


class AudioCallClient:
    """Handles audio recording, Deepgram Nova-3 transcription, and diarization."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.audio_dir = settings.data_dir / "audio"
        self.audio_dir.mkdir(parents=True, exist_ok=True)

    async def capture_live_call(
        self,
        call_id: str,
        duration_seconds: int | None = None,
        device: int | str | None = None,
    ) -> Path:
        """Asynchronously capture live audio into local storage."""
        seconds = duration_seconds or self.settings.audio_default_record_seconds
        target = self.audio_dir / f"{call_id}.wav"
        return await asyncio.to_thread(
            record_live_audio,
            target,
            duration_seconds=seconds,
            sample_rate=self.settings.audio_sample_rate,
            channels=self.settings.audio_channels,
            device=device,
        )

    def _transcribe_sync(
        self, audio_path: Path, extra_keywords: list[str] | None = None
    ) -> tuple[list[SpeakerTurn], str]:
        if not self.settings.deepgram_api_key:
            raise RuntimeError(
                "DEEPGRAM_API_KEY must be set to transcribe audio files."
            )

        client = DeepgramClient(api_key=self.settings.deepgram_api_key)
        buffer_data = audio_path.read_bytes()

        keyterms = list(DEFAULT_FINANCIAL_KEYWORDS)
        if extra_keywords:
            keyterms.extend(kw.split(":")[0].strip() for kw in extra_keywords if kw.strip())

        response = client.listen.v1.media.transcribe_file(
            request=buffer_data,
            model="nova-3",
            smart_format=True,
            punctuate=True,
            diarize=True,
            utterances=True,
            keyterm=keyterms,
        )
        if hasattr(response, "model_dump"):
            resp_dict = response.model_dump()
        elif hasattr(response, "to_dict"):
            resp_dict = response.to_dict()
        else:
            resp_dict = dict(response)

        results = resp_dict.get("results", {})
        utterances = results.get("utterances") or []
        role_map = _infer_speaker_roles(utterances)

        turns: list[SpeakerTurn] = []
        for utt in utterances:
            spk = int(utt.get("speaker", 0))
            text = str(utt.get("transcript", "")).strip()
            if not text:
                continue
            turns.append(
                SpeakerTurn(
                    speaker_id=spk,
                    speaker_role=role_map.get(spk, SpeakerRole.UNKNOWN),
                    start_sec=float(utt.get("start", 0.0)),
                    end_sec=float(utt.get("end", 0.0)),
                    transcript=text,
                    confidence=float(utt.get("confidence", 1.0)),
                )
            )

        if turns:
            formatted_transcript = "\n".join(
                f"[{t.speaker_role.value.upper()} #{t.speaker_id} {t.start_sec:.1f}s-{t.end_sec:.1f}s]: {t.transcript}"
                for t in turns
            )
        else:
            channels = results.get("channels") or []
            alt = (
                channels[0].get("alternatives", [{}])[0] if channels else {}
            )
            formatted_transcript = str(alt.get("transcript", "")).strip()
            if formatted_transcript:
                turns.append(
                    SpeakerTurn(
                        speaker_id=0,
                        speaker_role=SpeakerRole.UNKNOWN,
                        start_sec=0.0,
                        end_sec=0.0,
                        transcript=formatted_transcript,
                        confidence=float(alt.get("confidence", 1.0)),
                    )
                )

        return turns, formatted_transcript

    async def transcribe_file(
        self, audio_path: Path, extra_keywords: list[str] | None = None
    ) -> tuple[list[SpeakerTurn], str]:
        """Transcribe an audio file via Deepgram Nova-3 with diarization & keyword boosting."""
        return await asyncio.to_thread(
            self._transcribe_sync, audio_path, extra_keywords
        )
