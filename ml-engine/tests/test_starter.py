"""Synthetic unit tests only. Run as part of the isolated checkout."""

import json
import subprocess
import sys
import threading
from pathlib import Path

import calibrate
import ime_engine
import ime_prepared
import numpy as np
import pytest
import reader
import torch
from geometry import DEPTH_DIM, INNER_SPAN, MESH_DIM, Geometry
from joint import JointCandidate
from motion_profile import DIM, WIDTH, MotionProfile, observations

TOKENS = ("<b>", "?", "新", "年", "好", "<end>")


def sample():
    return Geometry(
        np.arange(8 * MESH_DIM, dtype=np.float32).reshape(8, -1),
        np.arange(8 * DEPTH_DIM, dtype=np.float32).reshape(8, -1),
        np.ones(8, np.float32),
        np.arange(8, dtype=np.float32) % 2,
        INNER_SPAN,
    )


def profile():
    return MotionProfile(
        torch.ones(DIM, WIDTH) / 100, torch.ones(DIM), torch.ones(WIDTH)
    )


def test_disabled_and_missing_channels_cannot_contribute():
    g = sample()
    x = torch.zeros(8, WIDTH)
    p = profile()
    assert torch.equal(x, p.apply(x, np.zeros((8, DIM), np.float32)))
    for mode, omit in (("mesh", slice(MESH_DIM, None)), ("depth", slice(0, MESH_DIM))):
        z = observations(g, mode)
        assert not z[:, omit].any()
    assert torch.equal(p.apply(x, observations(g, "depth"))[::2], x[::2])
    for mode in ("shuffle_mesh", "shuffle_depth", "shuffle_both"):
        wrong = observations(g, mode)
        assert not np.array_equal(wrong, observations(g))
        assert not wrong[::2, MESH_DIM:].any()
        np.testing.assert_array_equal(
            np.sort(wrong, axis=0), np.sort(observations(g), axis=0)
        )


def test_no_implicit_profile_and_no_overwrite(tmp_path):
    path = tmp_path / "test.safetensors"
    p = profile()
    p.write(path)
    assert torch.equal(p.weight, MotionProfile.read("cpu", path).weight)
    with pytest.raises(FileExistsError):
        p.write(path)
    p.weight[0, 0] = torch.nan
    with pytest.raises(ValueError):
        p.write(tmp_path / "broken")


@pytest.mark.parametrize(
    "invalid", ["../foreign.h5", "lost.part.h5", "/external.h5", "alias.h5"]
)
def test_no_implicit_data_or_traversal(tmp_path, monkeypatch, invalid):
    monkeypatch.setattr(calibrate, "ROOT", tmp_path)
    (tmp_path / "alias.h5").symlink_to(tmp_path / "fit.json")
    (tmp_path / "fit.json").write_text(
        json.dumps(
            {
                "purpose": "personal-training",
                "takes": [{"file": invalid, "text": "新年好"}],
            }
        )
    )
    with pytest.raises(ValueError):
        list(calibrate.load_training())


def test_only_complete_visual_candidates_can_win():
    class Language:
        calls = 0

        def likelihood(self, texts, **kwargs):
            self.calls += 1
            assert texts == ["新年好", "年好"]
            return [-20, -0.1]

    lm = Language()
    a = JointCandidate((2, 3, 4), -0.1, 0, 0)
    b = JointCandidate((3, 4), -0.2, 0, 0)
    top, pool, used = reader.select([a, a, b], TOKENS, lm)
    assert used and lm.calls == 1 and top[0] == "年好" and set(top) <= set(pool)
    assert not reader.select([JointCandidate((), 0, 0, 0), a, b], TOKENS, lm)[0]
    assert lm.calls == 1
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        reader.select([a, b], TOKENS, lm, cancel)
    assert not reader.select([a, b], TOKENS, None)[2]


def test_no_auto_listener_or_client_text():
    state = ime_prepared.Session(loopback=True)
    assert state.worker is None and state.phone is None
    with pytest.raises(ValueError):
        ime_engine.parse('{"op":"listen","text":"新年好"}')
    assert ime_engine.sentence({"choices": ["新年好"], "reason": "stop"}, direct=True)[
        "choices"
    ] == ["新年好。"]


def test_real_isolated_entrypoint_quit_without_connection(tmp_path):
    process = subprocess.run(
        [
            sys.executable,
            "-I",
            "-u",
            str(Path(ime_prepared.__file__).resolve()),
            "--punctuation",
        ],
        cwd=tmp_path,
        input=b'{"op":"quit"}\n',
        timeout=60,
        capture_output=True,
        check=True,
    )
    assert process.stdout == b""
    assert not list(tmp_path.iterdir())


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "research"))
    import compare

    return compare


def test_holdout_tripwires(experiment, tmp_path):
    from types import SimpleNamespace

    a = SimpleNamespace(mouth=np.zeros((2, 96, 96), dtype=np.uint8))
    b = SimpleNamespace(mouth=np.ones_like(a.mouth))
    experiment.distinct([(a, "甲")], [(b, "乙")])
    for sample in ([(a, "乙")], [(b, "甲")], [(b, "乙"), (b, "丙")], []):
        with pytest.raises(ValueError):
            experiment.distinct([(a, "甲")], sample)
    for name, role in [
        ("../file.h5", "evaluation-only"),
        ("x.part.h5", "evaluation-only"),
        ("x.h5", "personal-training"),
    ]:
        (tmp_path / "score.json").write_text(
            json.dumps({"purpose": role, "takes": [{"file": name, "text": "甲"}]})
        )
        with pytest.raises(ValueError):
            list(experiment.panel(tmp_path))


def test_holdout_reports_exact_pool_homophones_and_refusal(experiment):
    result = experiment.report(
        ["公园", "新"],
        [(["公元", "公园"], ["公元", "公园"], True, 10.0), ([], [], False, 30.0)],
    )
    assert result["error_percent"] == {
        "han": 66.67,
        "pinyin": 33.33,
        "initial": 33.33,
        "final": 33.33,
    }
    assert [result[k] for k in ("exact", "top3", "pool", "empty", "lm_calls")] == [
        0,
        1,
        1,
        1,
        1,
    ]
    assert result["inference_ms_p50_p95"] == [10, 30]
    assert "公" not in str(result)
    with pytest.raises(ValueError):
        experiment.report(["甲"], [(["乙"], ["甲"], False, 10)])
    with pytest.raises(ValueError):
        experiment.report(["甲"], [])


def test_holdout_labels_do_not_enter_reader(experiment, monkeypatch):
    from types import SimpleNamespace

    frame = SimpleNamespace(mouth=object(), geometry=object())
    saved = []

    def visual(model, images, *, geometry, profile, mode, seed):
        assert images is frame.mouth and geometry is frame.geometry
        saved.append((profile, mode))
        return []

    monkeypatch.setattr(experiment.reader, "visual", visual)
    rows = experiment.compare(
        SimpleNamespace(tokens=[]), None, object(), [frame, frame]
    )
    assert set(rows) == {"visual", "standard", *experiment.MODES}
    assert all(len(v) == 2 for v in rows.values())
    assert sum(k is None for k, _ in saved) == 2
    assert len(saved) == 14
