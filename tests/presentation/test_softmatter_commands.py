"""ソフトマターのコマンドの入出力。"""

from pathlib import Path

import pytest

from physlab.presentation.cli import main


def test_run_janus_channel_writes_a_video(tmp_path: Path, capsys) -> None:
    code = main(
        ["run", "janus-channel", "--shape", "t", "--duration", "4", "--video-seconds", "1"]
        + ["--fps", "5", "--right-share", "0.8"]
    )
    assert code == 0
    written = list((tmp_path / "outputs" / "softmatter").iterdir())
    assert written and written[0].suffix in {".mp4", ".gif"}
    out = capsys.readouterr().out
    assert "流量の割合" in out and "80%" in out


@pytest.mark.parametrize(
    "extra",
    [
        ["--shape", "s", "--right-share", "0.8"],
        ["--shape", "t", "--right-share", "1.5"],
        ["--length-um", "1", "--diameter-um", "2"],
    ],
)
def test_janus_channel_rejects_bad_arguments(extra: list[str], capsys) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["run", "janus-channel", *extra, "--no-video"])
    assert exit_info.value.code == 2
    assert capsys.readouterr().err
