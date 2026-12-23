import gzip
import io
import struct

import numpy as np
import pytest
import soundfile as sf

from tools.research.v41_data import decode, fingerprint, parse, read_haasd_idx


def test_roles():
    path = "fan/train/section_00_source_train_normal_0000_strength_1_ambient.wav"
    row = parse("fan", path)
    assert row["section"] == "00" and row["domain"] == "source"
    assert row["physical_machine_id"] is None
    for wrong in (
        path.replace("normal", "anomaly"),
        path.replace("train/", "target_test/"),
        "../" + path,
    ):
        with pytest.raises(ValueError):
            parse("fan", wrong)


def test_pcm():
    pcm = np.arange(160000, dtype=np.int32) % 400
    pcm[:10000] *= 10
    f = io.BytesIO()
    sf.write(f, pcm.astype("int16"), 16000, format="WAV")
    np.testing.assert_array_equal(decode(f.getvalue()), pcm)
    np.testing.assert_allclose(fingerprint(pcm), fingerprint(pcm * 2), atol=1e-9)
    with pytest.raises(ValueError):
        g = io.BytesIO()
        sf.write(g, pcm.astype("int16"), 8000, format="WAV")
        decode(g.getvalue())


def test_idx(tmp_path):
    p = tmp_path / "label.gz"
    header = struct.pack(">II", 0x801, 12000)
    p.write_bytes(gzip.compress(header + bytes(12000)))
    assert read_haasd_idx(p).shape == (12000,)
    p.write_bytes(gzip.compress(header + bytes(11999)))
    with pytest.raises(ValueError):
        read_haasd_idx(p)


def test_pressure(tmp_path):
    from scipy.io import savemat

    from tools.research.v41_data import read_haasd_pressure

    p = tmp_path / "example.mat"
    values = {
        "File_Header": {"SampleFrequency": "65536.000000", "NumberOfSamplesPerChannel": "5"},
        "Channel_1_Header": {"Unit": "Pa"},
        "Channel_1_Data": np.arange(5),
    }
    savemat(p, values)
    x, sr = read_haasd_pressure(p)
    np.testing.assert_array_equal(x, np.arange(5))
    assert sr == 65536
    values["Channel_1_Header"] = {"Unit": "unknown"}
    savemat(p, values)
    with pytest.raises(ValueError):
        read_haasd_pressure(p)
