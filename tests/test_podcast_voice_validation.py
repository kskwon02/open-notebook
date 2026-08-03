"""Voice-id pre-flight for podcast speaker profiles (#1238).

Migration 7 seeds speaker profiles with OpenAI voice names (`nova`, `alloy`,
`echo`, `shimmer`, `ash`) while the live TTS model is whatever `voice_model`
points at. With a Gemini voice model every audio clip fails - after the whole
transcript has been generated and paid for - with `Google API error: Requested
entity was not found.`, which reads like a missing model rather than a bad
voice.

`SpeakerProfile.validate_voices()` runs before generation instead, but must not
be trigger-happy: esperanto's hard-coded catalogues go stale (its OpenAI list
predates `ash`, which the API accepts), so only a voice another provider's
catalogue claims is treated as an error.

No network and no credentials: the providers exercised here return literal
dicts from `available_voices`.
"""

from unittest.mock import AsyncMock, patch

import pytest

from open_notebook.podcasts.models import SpeakerProfile
from open_notebook.podcasts.voices import (
    find_voice_mismatch,
    format_voice_list,
    get_known_voice_ids,
)

GEMINI_TTS = ("google", "gemini-3.1-flash-tts-preview", {"api_key": "unused"})


def make_profile(speakers, name="business_panel"):
    return SpeakerProfile(
        name=name,
        voice_model="model:tts",
        speakers=[
            {"backstory": "b", "personality": "p", **speaker} for speaker in speakers
        ],
    )


class TestVoiceCatalogue:
    @pytest.mark.asyncio
    async def test_gemini_catalogue_is_available_offline_and_lowercased(self):
        voices = await get_known_voice_ids(*GEMINI_TTS)
        assert voices is not None
        # Gemini documents its voices capitalised (Kore); esperanto lists them
        # lower-cased. Both must match, since the API accepts either.
        assert "kore" in voices
        assert "echo" not in voices

    @pytest.mark.asyncio
    async def test_unknown_provider_skips_validation(self):
        assert await get_known_voice_ids("not-a-provider", "x", {}) is None

    @pytest.mark.asyncio
    async def test_openai_voice_is_attributed_to_openai(self):
        mismatch = await find_voice_mismatch(*GEMINI_TTS, "echo")
        assert mismatch is not None
        assert mismatch.confident
        assert mismatch.other_providers == {"openai"}

    @pytest.mark.asyncio
    async def test_unattributable_voice_is_not_confident(self):
        """`ash` is a real OpenAI voice missing from esperanto's list; nothing
        can be concluded from its absence, so the run must not be blocked."""
        mismatch = await find_voice_mismatch(*GEMINI_TTS, "ash")
        assert mismatch is not None
        assert not mismatch.confident

    @pytest.mark.asyncio
    async def test_valid_voice_reports_no_mismatch(self):
        assert await find_voice_mismatch(*GEMINI_TTS, "Kore") is None

    def test_voice_list_is_capped(self):
        formatted = format_voice_list({f"v{i:02d}" for i in range(30)}, limit=3)
        assert formatted == "v00, v01, v02, … (30 total)"


class TestValidateVoices:
    @pytest.mark.asyncio
    async def test_seeded_openai_voice_on_gemini_fails_immediately(self):
        profile = make_profile(
            [
                {"name": "Marcus Thompson", "voice_id": "echo"},
                {"name": "Elena Vasquez", "voice_id": "shimmer"},
            ]
        )
        with patch.object(
            SpeakerProfile, "resolve_tts_config", AsyncMock(return_value=GEMINI_TTS)
        ):
            with pytest.raises(ValueError) as exc_info:
                await profile.validate_voices()

        message = str(exc_info.value)
        # Names the speaker, the voice, the model and the valid alternatives -
        # everything "Requested entity was not found" left the operator to guess.
        assert "Marcus Thompson" in message
        assert "'echo'" in message
        assert "google/gemini-3.1-flash-tts-preview" in message
        assert "kore" in message
        assert "Speaker Profiles" in message

    @pytest.mark.asyncio
    async def test_gemini_voices_pass_case_insensitively(self):
        profile = make_profile([{"name": "Speaker", "voice_id": "Kore"}])
        with patch.object(
            SpeakerProfile, "resolve_tts_config", AsyncMock(return_value=GEMINI_TTS)
        ):
            await profile.validate_voices()

    @pytest.mark.asyncio
    async def test_unattributable_voice_only_warns(self):
        profile = make_profile([{"name": "Johny Bing", "voice_id": "ash"}])
        with patch.object(
            SpeakerProfile, "resolve_tts_config", AsyncMock(return_value=GEMINI_TTS)
        ):
            await profile.validate_voices()

    @pytest.mark.asyncio
    async def test_unavailable_catalogue_never_blocks_generation(self):
        profile = make_profile([{"name": "Speaker", "voice_id": "whatever"}])
        with patch.object(
            SpeakerProfile,
            "resolve_tts_config",
            AsyncMock(return_value=("elevenlabs", "eleven_turbo_v2", {})),
        ):
            with patch(
                "open_notebook.podcasts.voices.get_known_voice_ids",
                AsyncMock(return_value=None),
            ):
                await profile.validate_voices()

    @pytest.mark.asyncio
    async def test_per_speaker_voice_model_override_is_used(self):
        """A speaker may override the profile's voice model, so the voice has
        to be checked against the override, not the profile default."""
        profile = make_profile(
            [{"name": "Speaker", "voice_id": "echo", "voice_model": "model:openai_tts"}]
        )
        with patch.object(
            SpeakerProfile, "resolve_tts_config", AsyncMock(return_value=GEMINI_TTS)
        ) as profile_config:
            with patch(
                "open_notebook.podcasts.models._resolve_model_config",
                AsyncMock(return_value=("openai", "gpt-4o-mini-tts", {"api_key": "x"})),
            ) as override_config:
                await profile.validate_voices()

        override_config.assert_awaited_once_with("model:openai_tts")
        profile_config.assert_not_awaited()
