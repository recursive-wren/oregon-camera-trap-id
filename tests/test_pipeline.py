"""Tests for the shared predict path: command building and run orchestration."""

import json
from pathlib import Path

from camera_trap_id.config import PipelineConfig
from camera_trap_id.pipeline import SpeciesNetPipeline, build_run_model_command


def test_command_includes_geofence_and_batch():
    cmd = build_run_model_command(PipelineConfig(), "out.json", folders="imgs", python="python3")
    assert cmd[0] == "python3"
    assert "speciesnet.scripts.run_model" in cmd
    assert cmd[cmd.index("--country") + 1] == "USA"
    assert cmd[cmd.index("--admin1_region") + 1] == "OR"
    assert cmd[cmd.index("--batch_size") + 1] == "8"
    assert cmd[cmd.index("--folders") + 1] == "imgs"
    assert cmd[cmd.index("--predictions_json") + 1] == "out.json"


def test_command_omits_model_when_default():
    cmd = build_run_model_command(PipelineConfig(), "out.json", folders="x")
    assert "--model" not in cmd


def test_command_includes_model_when_set():
    cfg = PipelineConfig(speciesnet_model="kaggle:google/speciesnet/keras/v4.0.1a")
    cmd = build_run_model_command(cfg, "out.json", folders="x")
    assert cmd[cmd.index("--model") + 1] == "kaggle:google/speciesnet/keras/v4.0.1a"


def _fake_run_writing_blank(cmd, check=True):
    # Stand in for the SpeciesNet subprocess: write a one-image blank prediction to
    # the output path named in the command. The real call passes check=True.
    assert check is True
    out = Path(cmd[cmd.index("--predictions_json") + 1])
    out.write_text(
        json.dumps(
            {
                "predictions": [
                    {
                        "filepath": "a.jpg",
                        "prediction": "u;;;;;;blank",
                        "prediction_score": 0.9,
                        "detections": [],
                    }
                ]
            }
        )
    )


def test_predict_folder_runs_and_loads(monkeypatch, tmp_path):
    seen = {}

    def fake(cmd, check=True):
        seen["cmd"] = cmd
        _fake_run_writing_blank(cmd, check)

    monkeypatch.setattr("camera_trap_id.pipeline.subprocess.run", fake)
    records = SpeciesNetPipeline().predict_folder("images", str(tmp_path / "preds.json"))
    assert seen["cmd"][seen["cmd"].index("--folders") + 1] == "images"
    assert len(records) == 1
    assert records[0].is_empty
