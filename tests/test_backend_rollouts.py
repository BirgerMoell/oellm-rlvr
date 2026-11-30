import json

import pytest

from oellm_rlvr.backend_rollouts import inspect_backend_rollouts


def _row(prompt: int, reward: float, *, done: bool = False, finish: str = "stop", error: str = "") -> dict:
    return {
        "step": 0,
        "prompt_idx": prompt,
        "reward": reward,
        "advantage": reward - 0.5,
        "finish_reason": finish,
        "request_info": {
            "tool_errors": error,
            "rollout_state": {"done": done, "timeout": False},
        },
    }


def _write(tmp_path, rows: list[dict]):
    path = tmp_path / "rollouts.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_inspect_rollouts_finds_grouped_signal(tmp_path) -> None:
    path = _write(
        tmp_path,
        [
            _row(0, 0),
            _row(0, 1, done=True),
            _row(1, 0, finish="length", error="Format error"),
            _row(1, 0),
        ],
    )

    report = inspect_backend_rollouts(path)

    assert report.samples == 4
    assert report.mixed_prompt_groups == 1
    assert report.zero_std_fraction == 0.5
    assert report.has_grouped_reward_signal
    assert report.submitted_count == 1
    assert report.non_submitting_count == 3
    assert report.truncation_count == 1
    assert report.tool_format_error_trajectories == 1


def test_inspect_rollouts_rejects_aggregate_accuracy_without_group_variance(tmp_path) -> None:
    path = _write(tmp_path, [_row(0, 1), _row(0, 1), _row(1, 0), _row(1, 0)])

    report = inspect_backend_rollouts(path)

    assert report.mean_reward == 0.5
    assert report.zero_std_fraction == 1
    assert not report.has_grouped_reward_signal


def test_inspect_rollouts_rejects_empty_file(tmp_path) -> None:
    with pytest.raises(ValueError, match="no rollout records"):
        inspect_backend_rollouts(_write(tmp_path, []))


def test_inspect_rollouts_counts_reward_model_samples_and_errors(tmp_path) -> None:
    def rm_row(prompt, reward, **info):
        row = _row(prompt, reward)
        row["request_info"]["rollout_state"]["info"] = {"env_name": "reward_model", "rm_scored": 0,
                                                        "rm_infra_error": 0, "rm_data_error": 0, **info}
        return row

    path = _write(tmp_path, [
        rm_row(0, 1.5, rm_scored=1, rm_raw=1.5), rm_row(0, -0.5, rm_scored=1, rm_raw=-0.5),
        rm_row(1, 0.0, rm_infra_error=1), rm_row(1, 0.0, rm_infra_error=1), _row(2, 1.0), _row(2, 0.0),
    ])
    report = inspect_backend_rollouts(path)
    assert (report.reward_model_samples, report.reward_model_scored, report.reward_model_errors) == (4, 2, 2)
    assert report.reward_model_mean_raw == 0.5
