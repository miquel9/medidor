"""Tests for the Phase 6 evaluation tooling (manifest, runner, metrics, report, CLI)."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from medidor.catalog import load_catalog
from medidor.cli import main
from medidor.detection.classical import rectified_aspect_ratio
from medidor.detection.preprocess import stretch_contrast
from medidor.evaluation import (
    Manifest,
    ObjectRef,
    Sample,
    Split,
    check_manifest,
    evaluate_manifest,
    load_manifest,
    match_objects,
    summarize,
)
from medidor.evaluation.metrics import error_stats
from medidor.evaluation.report import (
    bar_chart_svg,
    compare_summaries,
    load_summary,
    write_report,
)
from medidor.evaluation.runner import DimensionError
from medidor.evaluation.synthetic import (
    SceneSpec,
    generate_synthetic_dataset,
    plane_to_image_homography,
    render_scene,
)
from medidor.evaluation.template import manifest_template, parse_conditions
from medidor.measure import ObjectMeasurement, Quantity

CARD_IDS = {r.id for r in load_catalog().references}


def _manifest_dict(**sample_extra: object) -> dict[str, object]:
    return {
        "name": "prueba",
        "objects": {"pila": {"length_mm": [50.3, 50.28, 50.32], "width_mm": 14.2}},
        "samples": [{"id": "s1", "file": "a.jpg", "objects": ["pila"], **sample_extra}],
    }


# --- manifest -------------------------------------------------------------------------


def test_manifest_accepts_plain_ids_and_single_readings() -> None:
    m = Manifest.model_validate(_manifest_dict())
    assert m.samples[0].objects == [ObjectRef(id="pila")]
    obj = m.objects["pila"]
    assert obj.width_mm == [14.2]
    assert obj.true_length == pytest.approx(50.3)
    assert obj.true_width == pytest.approx(14.2)


def test_manifest_rejects_unknown_object_and_duplicates() -> None:
    bad = _manifest_dict()
    bad["samples"] = [{"id": "s1", "file": "a.jpg", "objects": ["nope"]}]
    with pytest.raises(ValidationError, match="desconocido"):
        Manifest.model_validate(bad)
    dup = _manifest_dict()
    dup["samples"] = dup["samples"] * 2  # type: ignore[operator]
    with pytest.raises(ValidationError, match="repetido"):
        Manifest.model_validate(dup)


def test_clip_must_show_exactly_one_object() -> None:
    data = _manifest_dict(kind="clip", file="a.mp4")
    data["objects"]["otra"] = {"length_mm": 10, "width_mm": 5}  # type: ignore[index]
    data["samples"][0]["objects"] = ["pila", "otra"]  # type: ignore[index]
    with pytest.raises(ValidationError, match="exactamente un objeto"):
        Manifest.model_validate(data)


def test_split_is_stable_and_respects_explicit_value() -> None:
    sample = Sample(id="foto_123", file="x.jpg", objects=[ObjectRef(id="o")])
    assert sample.resolved_split(0.2) == sample.resolved_split(0.2)
    assert (
        Sample(
            id="foto_123", file="x.jpg", objects=[ObjectRef(id="o")], split=Split.TEST
        ).resolved_split(0.0)
        == Split.TEST
    )
    ids = [f"m{i}" for i in range(2000)]
    frac = np.mean(
        [
            Sample(id=i, file="x", objects=[ObjectRef(id="o")]).resolved_split(0.2) == Split.TEST
            for i in ids
        ]
    )
    assert frac == pytest.approx(0.2, abs=0.03)


def test_check_manifest_reports_problems(tmp_path: Path) -> None:
    data = _manifest_dict(reference_id="no_existe")
    data["objects"]["pila"]["width_mm"] = [14.0, 14.5]  # type: ignore[index]
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    problems = " | ".join(check_manifest(load_manifest(tmp_path / "m.yaml"), CARD_IDS))
    assert "no existe el fichero" in problems
    assert "referencia desconocida" in problems
    assert "varían" in problems  # caliper spread 0.5 mm
    assert "al menos 3 lecturas" in problems


# --- template -------------------------------------------------------------------------


def test_parse_conditions_from_file_name() -> None:
    got = parse_conditions("pila_coin_eur_2_d30_a15_poca_luz_textura", CARD_IDS)
    assert got == {
        "distance_cm": 30.0,
        "angle_deg": 15.0,
        "lighting": "poca_luz",
        "background": "textura",
        "reference_id": "coin_eur_2",
    }
    assert parse_conditions("IMG_0001", CARD_IDS) == {}


def test_manifest_template_lists_media(tmp_path: Path) -> None:
    (tmp_path / "fotos").mkdir()
    (tmp_path / "fotos" / "pila_d30_a0_natural.jpg").write_bytes(b"x")
    (tmp_path / "clip_d50.mp4").write_bytes(b"x")
    (tmp_path / "notas.txt").write_text("x")
    data = yaml.safe_load(manifest_template(tmp_path, CARD_IDS))
    files = {s["file"]: s for s in data["samples"]}
    assert set(files) == {"fotos/pila_d30_a0_natural.jpg", "clip_d50.mp4"}
    assert files["clip_d50.mp4"]["kind"] == "clip"
    assert files["fotos/pila_d30_a0_natural.jpg"]["conditions"]["distance_cm"] == 30.0


# --- matching and metrics -------------------------------------------------------------


def _meas(length: float, width: float, center: tuple[float, float] = (0, 0)) -> ObjectMeasurement:
    return ObjectMeasurement(
        length=Quantity(value=length, uncertainty=0.5),
        width=Quantity(value=width, uncertainty=0.5),
        angle_deg=0.0,
        box_px=((0, 0), (1, 0), (1, 1), (0, 1)),
        center_px=center,
        area_px=1.0,
    )


def test_match_objects_by_size_and_by_hint() -> None:
    a, b, noise = _meas(60.2, 29.9, (100, 100)), _meas(20.1, 10.0, (500, 500)), _meas(5, 4)
    expected = [(ObjectRef(id="big"), 60.0, 30.0), (ObjectRef(id="small"), 20.0, 10.0)]
    got = match_objects([noise, b, a], expected)
    assert got == {"big": a, "small": b}
    # No measured object resembles the truth -> unmatched (failure), not a huge error.
    assert match_objects([noise], expected) == {}
    # A position hint wins even if the size is off.
    hinted = [(ObjectRef(id="big", center_px=(510, 490)), 60.0, 30.0)]
    assert match_objects([a, b], hinted) == {"big": b}


def test_error_stats() -> None:
    errs = [
        (
            "s1",
            DimensionError(
                object_id="o", dimension="largo", true_mm=50, measured_mm=50.4, uncertainty_mm=0.5
            ),
        ),
        (
            "s2",
            DimensionError(
                object_id="o", dimension="largo", true_mm=50, measured_mm=49.0, uncertainty_mm=0.5
            ),
        ),
    ]
    st = error_stats(errs, samples=3, failures=1)
    assert st.mae_mm == pytest.approx(0.7)
    assert st.bias_mm == pytest.approx(-0.3)
    assert st.max_abs_mm == pytest.approx(1.0) and st.worst_sample == "s2"
    assert st.coverage_pct == pytest.approx(50.0)
    assert st.failure_rate_pct == pytest.approx(100 / 3)


# --- synthetic camera model -----------------------------------------------------------


def test_homography_matches_pinhole_geometry() -> None:
    size = (1600, 1200)
    h = plane_to_image_homography(300.0, 0.0, size, hfov_deg=60.0)
    f = 800.0 / math.tan(math.radians(30.0))
    pts = cv2.perspectiveTransform(np.array([[[0.0, 0.0], [10.0, 0.0]]]), h).reshape(-1, 2)
    assert pts[0] == pytest.approx([800.0, 600.0])
    assert pts[1][0] - pts[0][0] == pytest.approx(10.0 * f / 300.0)  # top-down: f / Z
    # Tilting about the x axis keeps the target centred and foreshortens y only.
    ht = plane_to_image_homography(300.0, 40.0, size, hfov_deg=60.0)
    c = cv2.perspectiveTransform(np.array([[[0.0, 0.0]]]), ht).reshape(2)
    assert c == pytest.approx([800.0, 600.0])


def test_rectified_aspect_ratio_undoes_perspective() -> None:
    """A card seen at 45° must still have the ID-1 ratio after rectification."""
    size = (1600, 1200)
    f = 0.75 * 1600
    hfov = 2 * math.degrees(math.atan(800 / f))
    for tilt in (0.0, 20.0, 45.0, 60.0):
        h = plane_to_image_homography(350.0, tilt, size, hfov_deg=hfov, yaw_deg=10.0)
        card = np.array([[-42.8, -27.0], [42.8, -27.0], [42.8, 27.0], [-42.8, 27.0]])
        q = np.asarray(cv2.perspectiveTransform(card.reshape(1, -1, 2), h), np.float64)
        q = q.reshape(-1, 2)
        assert rectified_aspect_ratio(q, size) == pytest.approx(85.6 / 54.0, rel=0.005)


def test_stretch_contrast_rescues_dark_frames_and_keeps_good_ones() -> None:
    dark = np.full((100, 100), 20, np.uint8)
    dark[30:70, 30:70] = 60
    out = stretch_contrast(dark)
    assert int(out[50, 50]) - int(out[0, 0]) > 120
    good = np.tile(np.arange(256, dtype=np.uint8), (10, 1))
    assert np.array_equal(stretch_contrast(good), good)


def test_render_scene_returns_none_when_out_of_frame() -> None:
    assert render_scene(SceneSpec("bloque_60x30", 8.0, 0.0)) is None
    img = render_scene(SceneSpec("bloque_60x30", 30.0, 15.0, image_size=(800, 600)))
    assert img is not None and img.shape == (600, 800, 3)


# --- end to end -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_set(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("sintetico")
    return generate_synthetic_dataset(out, full=False, clip_frames=12, seed=3)


def test_synthetic_benchmark_regression(synthetic_set: Path) -> None:
    """Regression gate: accuracy on the quick synthetic grid must not degrade.

    Thresholds sit just above v0.3.0 results; tighten them when the
    algorithm improves, never loosen them silently.
    """
    manifest = load_manifest(synthetic_set)
    assert check_manifest(manifest, CARD_IDS) == []
    outcomes = evaluate_manifest(manifest, manifest.samples, load_catalog().references)
    summary = summarize(manifest.name, ["dev", "test"], outcomes)
    photos = summary.photos
    assert photos.samples == 12  # nominal capture + one factor varied at a time
    assert photos.failures == 0
    assert photos.mae_mm is not None and photos.mae_mm < 0.3
    assert photos.max_abs_mm is not None and photos.max_abs_mm < 2.0
    assert photos.coverage_pct is not None and photos.coverage_pct >= 90.0
    clips = summary.clips
    assert clips is not None and clips.clips == 3
    assert clips.smoothed.failures == 0
    assert clips.smoothed.mae_mm is not None and clips.smoothed.mae_mm < 0.5
    assert clips.stable_clips == 3


def test_report_and_compare(synthetic_set: Path, tmp_path: Path) -> None:
    manifest = load_manifest(synthetic_set)
    photos = [s for s in manifest.samples if s.kind.value == "photo"][:6]
    summary = summarize(
        "x", ["dev"], evaluate_manifest(manifest, photos, load_catalog().references)
    )
    report = write_report(summary, tmp_path / "r")
    text = report.read_text(encoding="utf-8")
    assert "Resultado global" in text or "resultado global" in text
    assert (tmp_path / "r" / "medidas.csv").read_text(encoding="utf-8").count("\n") > 6
    loaded = load_summary(tmp_path / "r")
    assert loaded.photos == summary.photos
    assert "Fotos (todas)" in compare_summaries(loaded, summary)


def test_bar_chart_svg_is_well_formed() -> None:
    from xml.etree import ElementTree

    st = error_stats([], samples=2, failures=2)
    svg = bar_chart_svg("Error <por> ángulo", ["0", "45"], [st, st])
    ElementTree.fromstring(svg)  # parses: titles are escaped
    assert "sin datos" in svg


def test_cli_eval_flow(
    synthetic_set: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["eval", "validar", str(synthetic_set)]) == 0
    assert "Manifiesto correcto" in capsys.readouterr().out
    # The final test split is guarded.
    assert main(["eval", "ejecutar", str(synthetic_set), "--split", "test"]) == 2
    assert "--final" in capsys.readouterr().err
    out_dir = tmp_path / "informe"
    code = main(
        [
            "eval",
            "ejecutar",
            str(synthetic_set),
            "--informe",
            str(out_dir),
            "--silencioso",
            "--max-fotogramas",
            "6",
        ]
    )
    assert code == 0
    assert "MAE" in capsys.readouterr().out
    assert (out_dir / "informe.md").is_file() and (out_dir / "resumen.json").is_file()
    assert main(["eval", "comparar", str(out_dir), str(out_dir)]) == 0
    assert "(+0.00)" in capsys.readouterr().out
    assert main(["eval", "plantilla", str(synthetic_set.parent)]) == 0
    assert "samples:" in capsys.readouterr().out
