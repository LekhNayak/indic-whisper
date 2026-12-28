import numpy as np

from audio import MAX_SECONDS, RATE, from_flac, split, to_16k_mono, to_flac


def test_split_loses_nothing_and_cuts_in_the_quiet_part():
    wav = np.random.default_rng(0).normal(0, 0.1, 20 * RATE).astype(np.float32)
    wav[9 * RATE:int(9.5 * RATE)] = 0
    pieces = split(wav, "gu")
    assert len(pieces) == 2 and np.array_equal(np.concatenate(pieces), wav)
    assert 9.0 <= len(pieces[0]) / RATE <= 9.5
    assert all(len(p) <= MAX_SECONDS["gu"] * RATE for p in split(np.tile(wav, 4), "gu"))
    assert len(split(wav, "hi")) == 1  # Hindi fits in one go


def test_flac_round_trip():
    wav = np.sin(np.arange(RATE) / 20).astype(np.float32) * 0.5
    assert np.abs(from_flac(to_flac(wav)) - wav).max() < 1e-3
    assert np.array_equal(to_16k_mono(to_flac(wav)), from_flac(to_flac(wav)))
