import numpy as np

from voxair.fx.quiet import QuietInput


def run(x):
    q = QuietInput()
    return np.concatenate([q.process(b) for b in np.split(x[:len(x) // 12000 * 12000].astype('f'), len(x) // 12000)])


def bursts(level, noise, seed=0, secs=8):
    r = np.random.default_rng(seed)
    t = np.arange(48000 * secs) / 48000
    on = (t % 2 > .5) & (t % 2 < 1.5)
    return on, on * np.sin(2 * np.pi * 220 * t) * level + r.standard_normal(len(t)) * noise


def test_words_untouched_and_gaps_reduced():
    for level, noise in ((.2, .001), (.02, .001), (.2, .005), (.05, .0002)):
        on, x = bursts(level, noise, secs=20)
        y = run(x)
        late = np.arange(len(x)) > 48000 * 13
        body = on & np.roll(on, 96)  # all of each word but its first 2 ms
        assert np.array_equal(y[body], x.astype('f')[body])
        # measured well after the 300 ms hold and the fade
        gap = late & (np.arange(len(x)) % 96000 < 20000) & ~on
        assert 20 * np.log10(y[gap][:9000].std() / x[gap][:9000].std()) < -15


def test_quiet_long_vowel_survives():
    x = np.sin(2 * np.pi * 220 * np.arange(48000 * 9) / 48000) * .006
    x[:48000] = 0
    y = run(x)
    assert np.array_equal(y[48096:], x.astype('f')[48096:])


def test_repair_restores_the_lead_in_of_a_word_that_starts_with_a_block():
    rng = np.random.default_rng(3)
    x = rng.normal(size=48000 * 2).astype("f") * 3e-4
    n = 4800
    at = 48000 + 2 * 480  # 20 ms into a block
    x[at:] += rng.normal(size=len(x) - at).astype("f") * .1
    q, plain, sent, base = QuietInput(repair=True), QuietInput(), [], []
    for i in range(0, len(x), n):
        y = q.process(x[i:i + n])
        base.append(plain.process(x[i:i + n]))
        if q.redo is not None:
            sent[-1][-len(q.redo):] = q.redo
        sent.append(y)
    y, base = np.concatenate(sent), np.concatenate(base)
    assert np.allclose(y[at - 48 * 38:], x[at - 48 * 38:], atol=1e-7)  # 40 ms before the word, at full level
    assert np.abs(base[at - 48 * 38:48000 - 480]).max() < .5 * np.abs(x[at - 48 * 38:48000 - 480]).max()
