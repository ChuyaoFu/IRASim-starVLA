from __future__ import annotations

import torch

from starVLA.dataloader import build_tokenworld_episode_split as split_builder

from examples.simBenchmarks.Robotwin.codec_fidelity.train_streaming_symmetric_qwen_svae import (
    _load_resume,
    _save_resume,
    balanced_assignments,
)


def test_all_remaining_split_handles_uneven_task_counts(monkeypatch, tmp_path):
    episodes = {
        "robotwin_success": {0: list(range(6)), 1: list(range(10, 16))},
        "robotwin_fail": {0: list(range(5)), 1: list(range(10, 16))},
    }
    names = {0: "task_a", 1: "task_b"}
    monkeypatch.setattr(split_builder, "_assert_complete_dataset", lambda _: None)
    monkeypatch.setattr(
        split_builder,
        "_scan_episode_tasks",
        lambda path: episodes[path.name],
    )
    monkeypatch.setattr(split_builder, "_load_task_names", lambda _: names)

    manifest = split_builder.build_split(
        data_root=tmp_path,
        success_dir="robotwin_success",
        failure_dir="robotwin_fail",
        train_per_outcome=45,
        val_per_outcome=2,
        seed=3047,
        use_all_remaining_for_train=True,
    )

    assert manifest["train_per_task_per_outcome"] == "all_remaining"
    assert manifest["uses_all_non_validation_episodes_for_train"] is True
    for dataset_name, source in episodes.items():
        for task_name, task in manifest["datasets"][dataset_name]["tasks"].items():
            source_ids = set(source[task["task_index"]])
            assert len(task["val"]) == 2
            assert set(task["train"]).isdisjoint(task["val"])
            assert set(task["train"]) | set(task["val"]) == source_ids
            assert task["unused"] == []


def test_episode_balancing_preserves_every_record_once():
    records = [
        {"episode_index": index, "frame_indices": list(range(length))}
        for index, length in enumerate([3, 7, 11, 5, 13, 2, 17, 19, 23])
    ]
    bins, loads = balanced_assignments(records, world_size=4, seed=3047)

    assigned = [record["episode_index"] for values in bins for record in values]
    assert sorted(assigned) == list(range(len(records)))
    assert sum(loads) == sum(len(record["frame_indices"]) * 3 for record in records)
    assert max(loads) - min(loads) <= max(
        len(record["frame_indices"]) * 3 for record in records
    )


def test_resume_checkpoint_round_trip(tmp_path):
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    loss = model(torch.ones(2, 3)).square().mean()
    loss.backward()
    optimizer.step()
    scheduler.step()
    expected = {key: value.detach().clone() for key, value in model.state_dict().items()}
    run = {"codec_config": {"method": "test"}, "total_steps": 10}
    path = tmp_path / "resume.pt"

    _save_resume(
        path,
        model,
        optimizer,
        scheduler,
        run,
        {"task_count": 50},
        next_epoch=1,
        next_step_in_epoch=3,
        global_step=3,
        best_nmse=0.25,
        best_epoch=1,
        history=[{"epoch": 1, "feature_nmse": 0.25}],
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

    restored = _load_resume(path, model, optimizer, scheduler, run)

    assert restored[:5] == (1, 3, 3, 0.25, 1)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, expected[key])
