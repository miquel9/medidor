"""Tests for the command line interface."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from medidor.cli import EXIT_ERROR, EXIT_NOT_MEASURED, EXIT_OK, main
from tests.scenes import card_and_object_scene


@pytest.fixture()
def scene_path(tmp_path: Path) -> Path:
    path = tmp_path / "escena.png"
    cv2.imwrite(str(path), card_and_object_scene((60.0, 30.0)))
    return path


def test_medir_prints_measurement_and_writes_annotated(
    scene_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "anotada.jpg"
    code = main(["medir", str(scene_path), "--ref", "card_id1", "-o", str(out)])
    text = capsys.readouterr().out
    assert code == EXIT_OK
    assert "Objeto #1" in text and "±" in text
    assert out.is_file()


def test_medir_json_output(scene_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["medir", str(scene_path), "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["reference"]["reference_id"] == "card_id1"
    assert payload["objects"][0]["length"]["value"] == pytest.approx(60.0, abs=0.5)


def test_medir_without_reference_returns_not_measured(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "vacia.png"
    cv2.imwrite(str(path), np.full((300, 400, 3), 200, dtype=np.uint8))
    assert main(["medir", str(path)]) == EXIT_NOT_MEASURED
    assert "Aviso" in capsys.readouterr().out


def test_unknown_reference_is_an_error(
    scene_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["medir", str(scene_path), "--ref", "no_existe"]) == EXIT_ERROR
    assert "referencia desconocida" in capsys.readouterr().err


def test_missing_file_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["medir", str(tmp_path / "no.jpg")]) == EXIT_ERROR
    assert "Error" in capsys.readouterr().err


def test_bad_roi_is_rejected(scene_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["medir", str(scene_path), "--roi", "1,2,3"])


def test_referencias_lists_catalog(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["referencias", "--categoria", "card"]) == EXIT_OK
    assert "card_id1" in capsys.readouterr().out
