import importlib.util
import json

import plotly.graph_objects as go
import pytest

from pyguanaco.compose.layout import stack
from pyguanaco.compose.report import build_report, write_report
from pyguanaco.io.export import export_stats, save
from pyguanaco.stats.inline import run_test


def _scatter_figure(title: str, name: str = "Shared") -> go.Figure:
    figure = go.Figure(
        go.Scatter(
            x=[0, 1, 2],
            y=[2, 1, 3],
            mode="lines+markers",
            name=name,
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title=f"{title} X",
        yaxis_title=f"{title} Y",
        width=500,
        height=380,
    )
    return figure


def test_stack_preserves_traces_and_deduplicates_shared_legend():
    first = _scatter_figure("First")
    second = _scatter_figure("Second")
    first.add_annotation(
        x=0.5,
        y=0.5,
        xref="paper",
        yref="y",
        text="annotation",
        showarrow=False,
    )
    first.add_shape(
        type="line",
        x0=0.25,
        x1=0.75,
        y0=0.5,
        y1=0.5,
        xref="paper",
        yref="y",
    )

    combined = stack([first, second], ncols=2)

    assert len(combined.data) == 2
    assert combined.data[0].showlegend is True
    assert combined.data[1].showlegend is False
    assert combined.layout.xaxis.title.text == "First X"
    assert combined.layout.xaxis2.title.text == "Second X"
    assert any(annotation.text == "annotation" for annotation in combined.layout.annotations)
    assert combined.layout.yaxis2.domain == pytest.approx((0.0, 1.0))
    assert combined.layout.xaxis2.domain[0] > combined.layout.xaxis.domain[1]
    remapped = combined.layout.shapes[0]
    domain = combined.layout.xaxis.domain
    assert remapped.xref == "paper"
    assert remapped.x0 == pytest.approx(domain[0] + 0.25 * (domain[1] - domain[0]))
    assert remapped.x1 == pytest.approx(domain[0] + 0.75 * (domain[1] - domain[0]))


def test_stack_can_keep_repeated_legend_entries():
    combined = stack(
        [_scatter_figure("First"), _scatter_figure("Second")],
        ncols=2,
        shared_legend=False,
    )
    assert combined.data[1].showlegend is not False


def test_stack_validates_inputs_and_rejects_nested_subplots():
    with pytest.raises(ValueError, match="at least one"):
        stack([])
    with pytest.raises(ValueError, match="ncols"):
        stack([_scatter_figure("First")], ncols=0)

    nested = _scatter_figure("Nested")
    nested.update_layout(xaxis2={"domain": [0.0, 0.4]})
    with pytest.raises(ValueError, match="multiple subplots"):
        stack([nested])


def test_build_report_includes_figures_descriptions_and_stats_audit():
    figure = _scatter_figure("Figure")
    result = run_test(
        [1, 2, 3, 4, 9, 10, 11, 12],
        ["A"] * 4 + ["B"] * 4,
    )
    html = build_report(
        {"Dot": figure},
        title="Analysis Report",
        descriptions={"Dot": "Primary figure"},
        stat_results=[result],
    )

    assert "<h1>Analysis Report</h1>" in html
    assert "Primary figure" in html
    assert "Plotly.newPlot" in html
    assert "Mann-Whitney U" in html
    assert html.count("https://cdn.plot.ly/") <= 1


def test_report_descriptions_mapping_aligns_by_figure_name():
    html = build_report(
        {"A": _scatter_figure("A"), "B": _scatter_figure("B")},
        descriptions={"B": "Description B", "A": "Description A"},
    )
    assert html.index("<h2>A</h2>") < html.index("Description A") < html.index("<h2>B</h2>")
    assert html.index("<h2>B</h2>") < html.index("Description B")


def test_write_report_creates_parent_and_returns_path(tmp_path):
    output = tmp_path / "nested" / "report.html"
    result = write_report(
        output,
        [_scatter_figure("Figure")],
        title="Saved Report",
    )

    assert result == output
    assert output.exists()
    assert "Saved Report" in output.read_text(encoding="utf-8")


def test_export_stats_roundtrips_json(tmp_path):
    result = run_test(
        [1, 2, 3, 4, 9, 10, 11, 12],
        ["A"] * 4 + ["B"] * 4,
    )
    output = export_stats([result], tmp_path / "audit" / "stats.json")
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert payload[0]["test"] == "Mann-Whitney U"
    assert payload[0]["comparison"] == ["A", "B"]


def test_save_html_writes_interactive_document(tmp_path):
    output = tmp_path / "figure.html"
    result = save(_scatter_figure("HTML"), output, format="html")

    assert result is None
    text = output.read_text(encoding="utf-8")
    assert "<html>" in text
    assert "plotly" in text.lower()


@pytest.mark.parametrize("output_format", ["svg", "png"])
def test_save_static_ignores_html_only_include_plotlyjs(
    tmp_path,
    monkeypatch,
    output_format,
):
    class RecordingFigure(go.Figure):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._write_image_kwargs = None

        def write_image(self, *args, **kwargs):
            self._write_image_kwargs = kwargs

    figure = RecordingFigure(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines+markers")
    )
    monkeypatch.setattr(
        "pyguanaco.io.export.importlib.util.find_spec",
        lambda name: object(),
    )

    save(
        figure,
        tmp_path / f"figure.{output_format}",
        format=output_format,
        include_plotlyjs=True,
    )

    assert figure._write_image_kwargs["format"] == output_format
    assert "include_plotlyjs" not in figure._write_image_kwargs


def test_save_rejects_unknown_format(tmp_path):
    with pytest.raises(ValueError, match="format"):
        save(_scatter_figure("Figure"), tmp_path / "figure.txt", format="txt")


def test_save_static_requires_kaleido(tmp_path):
    if importlib.util.find_spec("kaleido") is not None:
        pytest.skip("Kaleido is installed")
    with pytest.raises(ImportError, match=r"pyguanaco\[export\]"):
        save(_scatter_figure("Vector"), tmp_path / "figure.svg", format="svg")
