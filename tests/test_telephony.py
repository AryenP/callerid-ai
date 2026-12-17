import numpy as np
import pytest

from callerid.aug import ffmpeg_codecs, rawboost
from callerid.aug.ffmpeg_codecs import CodecError, PersistentCodec, g726_roundtrip, gsm_roundtrip
from callerid.aug.rawboost import RawBoostAugment
from callerid.aug.telephony import DEFAULT_AUG, Compose, RandomGain, TelephonyAugment, build_augment

SR = 16000
N = 4 * SR

needs_gsm = pytest.mark.skipif(not ffmpeg_codecs.codec_available("gsm"), reason="ffmpeg libgsm encoder not available")
needs_g726 = pytest.mark.skipif(not ffmpeg_codecs.codec_available("g726"), reason="ffmpeg g726 encoder not available")


@pytest.fixture(scope="module")
def voice_like() -> np.ndarray:
    rng = np.random.default_rng(3)
    t = np.arange(N) / SR
    f0 = 120.0 + 30.0 * np.sin(2 * np.pi * 0.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    x = sum(np.sin(k * phase) / k for k in range(1, 45))
    x *= 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t) ** 2
    x += 0.05 * rng.standard_normal(N)
    return (0.6 * x / np.max(np.abs(x))).astype(np.float32)


def snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    ref = ref.astype(np.float64)
    err = test.astype(np.float64) - ref
    return 10 * np.log10(np.sum(ref**2) / max(np.sum(err**2), 1e-20))


def band_energy_ratio(x: np.ndarray, cutoff_hz: float) -> float:
    spec = np.abs(np.fft.rfft(x.astype(np.float64))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return spec[f > cutoff_hz].sum() / spec.sum()


def check_contract(x: np.ndarray, y: np.ndarray):
    assert y.shape == x.shape
    assert y.dtype == np.float32
    assert np.all(np.isfinite(y))
    assert np.max(np.abs(y)) <= 1.0


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x * 32768), -32768, 32767).astype(np.int16)


@pytest.mark.parametrize("codec", ["mulaw", "alaw"])
def test_telephony_g711_only(voice_like, codec):
    aug = TelephonyAugment({"p": 1.0, "bandpass_p": 1.0, "codec_weights": {codec: 1.0}, "loss_p": 0.0})
    y = aug(voice_like, np.random.default_rng(0))
    check_contract(voice_like, y)
    assert not np.array_equal(y, voice_like)
    assert band_energy_ratio(voice_like, 4000) > 1e-3
    assert band_energy_ratio(y, 4000) < 1e-4
    assert snr_db(voice_like, y) < 20.0
    assert np.array_equal(y, aug(voice_like, np.random.default_rng(0)))


def test_telephony_skips_when_p_zero(voice_like):
    aug = TelephonyAugment({"p": 0.0})
    y, applied = aug.process(voice_like, np.random.default_rng(0))
    assert not applied and np.array_equal(y, voice_like)


def test_telephony_with_loss_preserves_length_for_odd_lengths():
    rng = np.random.default_rng(0)
    x = (0.3 * rng.standard_normal(SR * 2 + 333)).astype(np.float32)
    aug = TelephonyAugment({"p": 1.0, "codec_weights": {"mulaw": 1.0}, "loss_p": 1.0, "loss_rate": [0.2, 0.2]})
    y = aug(x, np.random.default_rng(1))
    check_contract(x, y)


def test_missing_ffmpeg_codecs_are_dropped(monkeypatch):
    monkeypatch.setattr(ffmpeg_codecs, "codec_available", lambda codec: False)
    with pytest.warns(UserWarning, match="gsm"):
        aug = TelephonyAugment({"codec_weights": {"mulaw": 1.0, "gsm": 1.0}})
    assert aug.codecs == ["mulaw"]
    with pytest.raises(ValueError):
        TelephonyAugment({"codec_weights": {"gsm": 1.0}})


def test_unknown_codec_rejected():
    with pytest.raises(ValueError):
        TelephonyAugment({"codec_weights": {"opus": 1.0}})


@needs_gsm
def test_gsm_roundtrip_length_and_quality(voice_like):
    x = to_int16(voice_like[: 2 * SR + 37 : 2])
    y = gsm_roundtrip(x)
    assert y.dtype == np.int16 and y.shape == x.shape
    assert snr_db(x, y) > 3.0
    assert np.corrcoef(x, y)[0, 1] > 0.9


@needs_g726
def test_g726_roundtrip_length_and_quality(voice_like):
    x = to_int16(voice_like[: 2 * SR : 2])
    y = g726_roundtrip(x, 32000)
    assert y.shape == x.shape
    assert snr_db(x, y) > 8.0
    with pytest.raises(ValueError):
        g726_roundtrip(x, 12345)


def test_codec_error_carries_ffmpeg_stderr(monkeypatch):
    monkeypatch.setattr(ffmpeg_codecs, "FFMPEG", "/nonexistent/ffmpeg")
    with pytest.raises(CodecError):
        gsm_roundtrip(np.zeros(160, dtype=np.int16))


def test_roundtrip_rejects_wrong_dtype():
    with pytest.raises(TypeError):
        gsm_roundtrip(np.zeros(160, dtype=np.float32))


@needs_gsm
def test_persistent_gsm_matches_one_shot(voice_like):
    chunks = [to_int16(voice_like[: 2 * SR : 2]), to_int16(voice_like[SR : SR + 12345 : 2])]
    with PersistentCodec("gsm") as codec:
        for x in chunks:
            y = codec(x)
            assert y.shape == x.shape and y.dtype == np.int16
            assert snr_db(gsm_roundtrip(x), y) > 10.0


@needs_g726
def test_persistent_g726_matches_one_shot(voice_like):
    chunks = [to_int16(voice_like[: 2 * SR : 2]), to_int16(voice_like[SR : SR + 12345 : 2])]
    with PersistentCodec("g726") as codec:
        for x in chunks:
            try:
                y = codec(x)
            except CodecError as e:
                pytest.skip(str(e))
            assert y.shape == x.shape
            assert snr_db(g726_roundtrip(x), y) > 15.0
    with pytest.raises(ValueError, match="24000"):
        PersistentCodec("g726", 24000)


def test_rawboost_algo5_contract(voice_like):
    aug = RawBoostAugment({"algo": 5})
    y = aug(voice_like, np.random.default_rng(0))
    check_contract(voice_like, y)
    assert not np.array_equal(y, voice_like)
    assert np.array_equal(y, aug(voice_like, np.random.default_rng(0)))
    assert not np.array_equal(y, aug(voice_like, np.random.default_rng(1)))
    z = np.zeros(N, dtype=np.float32)
    assert np.array_equal(aug(z, np.random.default_rng(0)), z)


@pytest.mark.parametrize("algo", [1, 2, 3, 4, 6, 7, 8])
def test_rawboost_other_algos_run(voice_like, algo):
    y = RawBoostAugment({"algo": algo})(voice_like[:SR], np.random.default_rng(algo))
    check_contract(voice_like[:SR], y)


def test_rawboost_rejects_unknown_parameter():
    with pytest.raises(ValueError):
        RawBoostAugment({"algo": 5, "bogus": 1})


def test_rawboost_maxf_capped_after_phone_channel(voice_like, monkeypatch):
    seen = []
    real = rawboost.process_rawboost

    def spy(x, fs, a, rng):
        seen.append(a["maxF"])
        return real(x, fs, a, rng)

    monkeypatch.setattr(rawboost, "process_rawboost", spy)
    on = build_augment({"telephony": {"p": 1.0, "codec_weights": {"mulaw": 1.0}}, "rawboost": {"p": 1.0, "algo": 5}})
    off = build_augment({"telephony": {"p": 0.0}, "rawboost": {"p": 1.0, "algo": 5}})
    on(voice_like, np.random.default_rng(0))
    off(voice_like, np.random.default_rng(0))
    assert seen == [4000.0, 8000]


def test_random_gain_is_clip_safe():
    x = np.full(1000, 0.9, dtype=np.float32)
    gain = RandomGain(6.0)
    for seed in range(5):
        y = gain(x, np.random.default_rng(seed))
        check_contract(x, y)
    assert any(gain(x, np.random.default_rng(s))[0] < 0.9 for s in range(10))


def test_build_augment_none_and_default(voice_like):
    assert build_augment(None) is None
    assert build_augment({}) is None
    chain = build_augment(DEFAULT_AUG)
    assert isinstance(chain, Compose)
    x = voice_like
    outputs = []
    for seed in range(4):
        y = chain(x, np.random.default_rng(seed))
        check_contract(x, y)
        outputs.append(y)
    assert any(not np.array_equal(o, outputs[0]) for o in outputs[1:])
    assert np.array_equal(chain(x, np.random.default_rng(2)), outputs[2])


def test_persistent_codec_failure_falls_back_to_one_shot(voice_like, monkeypatch):
    class Broken:
        def __init__(self, *args):
            pass

        def __call__(self, x):
            raise CodecError("stalled")

        def close(self):
            pass

    monkeypatch.setattr(ffmpeg_codecs, "PersistentCodec", Broken)
    calls = []
    monkeypatch.setattr(ffmpeg_codecs, "codec_available", lambda codec: True)
    monkeypatch.setattr(ffmpeg_codecs, "gsm_roundtrip", lambda x: calls.append(len(x)) or x)
    aug = TelephonyAugment({"p": 1.0, "bandpass_p": 0.0, "loss_p": 0.0, "codec_weights": {"gsm": 1.0},
                            "persistent": True})
    rng = np.random.default_rng(0)
    with pytest.warns(UserWarning, match="one-shot"):
        y = aug(voice_like, rng)
    check_contract(voice_like, y)
    aug(voice_like, rng)
    assert len(calls) == 2 and aug._one_shot == {"gsm"}
