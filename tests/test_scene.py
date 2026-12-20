import pytest

from atomscene import ConfigError, RenderConfig


@pytest.mark.parametrize(
    ("declarations", "field"),
    [
        ("[camera]\nzoom = @\n", ()),
        ("[camera]\nzoom = 0\n", ("camera", "zoom")),
        ('[materials.figure]\nbase = "absent"\n', ("materials", "figure", "base")),
    ],
)
def test_load_reports_nested_template_error_source(tmp_path, declarations, field):
    root = tmp_path / "scene.toml"
    root.write_text('use = ["style.toml"]\n')
    (tmp_path / "style.toml").write_text('use = ["detail.toml"]\n')
    (tmp_path / "detail.toml").write_text(declarations)

    with pytest.raises(ConfigError) as error:
        RenderConfig.load(root)

    assert error.value.source == (tmp_path / "detail.toml").resolve()
    assert error.value.field == field
    assert error.value.chain == (
        (root.resolve(), 0),
        ((tmp_path / "style.toml").resolve(), 0),
    )


def test_template_and_material_cycles_report_the_chain(tmp_path):
    first = tmp_path / "first.toml"
    first.write_text('use = ["second.toml"]\n')
    second = tmp_path / "second.toml"
    second.write_text('use = ["first.toml"]\n')
    root = tmp_path / "root.toml"
    root.write_text('use = ["first.toml", "second.toml"]\n')
    with pytest.raises(ConfigError) as error:
        RenderConfig.load(root)
    assert {source for source, _ in error.value.chain} == {
        root.resolve(),
        first.resolve(),
        second.resolve(),
    }

    config = RenderConfig(
        materials={"metal": {"base": "glass"}, "glass": {"base": "metal"}}
    )
    with pytest.raises(ConfigError) as error:
        config.use()
    assert error.value.field in {
        ("materials", "metal", "base"),
        ("materials", "glass", "base"),
    }
