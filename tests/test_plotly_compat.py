from types import SimpleNamespace

from pyguanaco._plotly_compat import (
    axis_ref_from_layout_key,
    layout_axis_key,
    subplot_axis_refs,
)


class _StringAxisFigure:
    def get_subplot(self, row, col):
        return SimpleNamespace(xaxis="x2", yaxis="y2")


def test_plotly_compat_accepts_legacy_string_subplot_axes():
    assert subplot_axis_refs(_StringAxisFigure(), 1, 2) == ("x2", "y2")
    assert layout_axis_key("x2") == "xaxis2"
    assert axis_ref_from_layout_key("yaxis3") == "y3"


def test_plotly_compat_accepts_axis_object_names():
    figure = SimpleNamespace(
        get_subplot=lambda row, col: SimpleNamespace(
            xaxis=SimpleNamespace(plotly_name="xaxis2"),
            yaxis=SimpleNamespace(plotly_name="yaxis"),
        )
    )
    assert subplot_axis_refs(figure, 1, 2) == ("x2", "y")
