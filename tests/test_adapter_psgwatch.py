"""PSGWatch adapter and GENEActiv reader. Unit tests use tiny files written to tmp_path."""

import zipfile
from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

from mtmk import config, schema
from mtmk.adapters import _geneactiv as gx
from mtmk.adapters import psgwatch as P

from .conftest import need

GAIN = (25000.0, 25000.0, 25000.0)
OFFSET = (-200.0, 100.0, 0.0)
FS = 75.0
PAGE_SAMPLES = 300
PAGE_S = PAGE_SAMPLES / FS
TZ = 7200.0  # GMT +02:00


def counts_for_g(g, axis):
    """Raw counts that decode to g (inverse of the calibration), clipped to 12 bits."""
    raw = np.round((np.asarray(g) * GAIN[axis] + OFFSET[axis]) / 100.0).astype(int)
    return np.clip(raw, -2048, 2047)


def sample_hex(x, y, z, light=0, button=0):
    v = ((x & 0xFFF) << 36) | ((y & 0xFFF) << 24) | ((z & 0xFFF) << 12) | (light << 2) | (button << 1)
    return f"{v:012X}"


def page_hex(cx, cy, cz, light=5):
    """Vectorised encoding of one page, identical to joining sample_hex over its samples."""
    v = ((cx & 0xFFF) << 36) | ((cy & 0xFFF) << 24) | ((cz & 0xFFF) << 12) | (light << 2)
    return v.astype(">u8").view(np.uint8).reshape(-1, 8)[:, 2:].tobytes().hex().upper()


def local_text(epoch):
    dt = datetime.fromtimestamp(epoch, timezone(timedelta(seconds=TZ)))
    return dt.strftime("%Y-%m-%d %H:%M:%S") + f":{int(round((epoch % 1) * 1000)):03d}"


def write_bin(path, start_epoch, acc_g, serial="062584", location="left wrist", notes="(device clock drift 0,250s)"):
    """acc_g: [N, 3] g, N a multiple of PAGE_SAMPLES."""
    n_pages = len(acc_g) // PAGE_SAMPLES
    lines = [
        "Device Identity",
        f"Device Unique Serial Code:{serial}",
        "Device Type:GENEActiv           ",
        "Configuration Info",
        f"Measurement Frequency:{FS:.0f} Hz",
        f"Start Time:{local_text(start_epoch)}",
        f"Time Zone:GMT +{int(TZ // 3600):02d}:00",
        f"Extract Notes:{notes}",
        f"Device Location Code:{location}",
        "Calibration Data",
    ]
    for i, a in enumerate("xyz"):
        lines += [f"{a} gain:{int(GAIN[i])}", f"{a} offset:{int(OFFSET[i])}"]
    lines += ["Memory Status", f"Number of Pages:{n_pages}"]
    for p in range(n_pages):
        blk = acc_g[p * PAGE_SAMPLES : (p + 1) * PAGE_SAMPLES]
        cx, cy, cz = (counts_for_g(blk[:, k], k) for k in range(3))
        lines += [
            "Recorded Data",
            f"Device Unique Serial Code:{serial}",
            f"Sequence Number:{p}",
            f"Page Time:{local_text(start_epoch + p * PAGE_S)}",
            "Unassigned:",
            f"Temperature:{24.5 + p}",
            "Battery voltage:4.1",
            "Device Status:Recording",
            f"Measurement Frequency:{FS}",
            page_hex(cx.astype(np.int64), cy.astype(np.int64), cz.astype(np.int64)),
        ]
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")


def still(n, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros((n, 3))
    a[:, 2] = 1.0
    return a + rng.normal(0.0, jitter, a.shape) if jitter else a


# ---------------------------------------------------------------- GENEActiv reader


def test_decode_sign_extension_and_fields():
    hx = sample_hex(2047, -2048, -1, light=1023, button=1) + sample_hex(0, 1, -2)
    raw = gx.decode_samples(hx)
    assert raw.tolist() == [[2047, -2048, -1], [0, 1, -2]]
    one = np.array([2047, -2048, -1])
    assert page_hex(one[:1], one[1:2], one[2:3], light=1023)[:12] == sample_hex(2047, -2048, -1, light=1023)


def test_decode_rejects_partial_sample():
    with pytest.raises(ValueError, match="48-bit"):
        gx.decode_samples("0123")


def test_calibration_time_and_temperature(tmp_path):
    start = datetime(2024, 4, 3, 22, 40, 0, tzinfo=timezone(timedelta(seconds=TZ))).timestamp() + 0.5
    acc = np.tile([0.5, -0.25, 0.8], (2 * PAGE_SAMPLES, 1))
    p = tmp_path / "PsgWatch-1_left wrist_062584_2024-04-04 07-00-00.bin"
    write_bin(p, start, acc)
    f = gx.read(p)
    assert f.fs == FS
    assert f.tz_offset_s == TZ
    assert f.acc_g.shape == (600, 3)
    # 12-bit counts quantise to 100/gain g
    assert np.allclose(f.acc_g, acc, atol=100.0 / GAIN[0])
    assert f.start_epoch == pytest.approx(start)
    assert np.allclose(np.diff(f.epoch), 1.0 / FS, atol=1e-3)  # page times carry ms resolution
    assert f.page_temp_c.tolist() == [24.5, 25.5]
    assert f.drift_s == 0.25
    assert f.bad_pages == 0
    assert f.declared_pages == 2
    s, e, tz = gx.span(p)
    assert (s, e, tz) == (pytest.approx(start), pytest.approx(start + 2 * PAGE_S), TZ)


def test_malformed_page_is_skipped_not_filled(tmp_path):
    start = 1_700_000_000.0
    p = tmp_path / "PsgWatch-1_left wrist_062584_x.bin"
    write_bin(p, start, still(3 * PAGE_SAMPLES))
    lines = p.read_text(encoding="latin-1").split("\n")
    idx = [i for i, ln in enumerate(lines) if len(ln) == 3600][1]
    lines[idx] = lines[idx][:-5]  # truncated page
    p.write_text("\n".join(lines), encoding="latin-1")
    f = gx.read(p)
    assert f.bad_pages == 1
    assert len(f.epoch) == 2 * PAGE_SAMPLES
    gap = np.diff(f.page_epoch)
    assert gap.tolist() == pytest.approx([2 * PAGE_S])  # the middle page is a gap in time


def test_reader_rejects_other_devices(tmp_path):
    p = tmp_path / "a.bin"
    p.write_text("Device Type:Axivity AX3\nTime Zone:GMT +00:00\nRecorded Data\n", encoding="latin-1")
    with pytest.raises(ValueError, match="GENEActiv"):
        gx.read(p)


@pytest.mark.parametrize(
    ("text", "want"),
    [("GMT +01:00", 3600.0), ("GMT +02:00", 7200.0), ("GMT -05:30", -19800.0)],
)
def test_parse_tz(text, want):
    assert gx.parse_tz(text) == want


def test_parse_drift_formats():
    assert gx.parse_drift("(device clock drift -0,013s)") == -0.013
    assert gx.parse_drift("drift 6.692 s") == 6.692
    assert gx.parse_drift("") is None


# ---------------------------------------------------------------- synthetic dataset tree

STEP = 300.0
NBIN = 60  # 5 h of 20 s pages is 900 pages
PSG_START = datetime(2024, 4, 3, 20, 43, 0, tzinfo=UTC).timestamp()  # 22:43 local at +02:00
CODES = {"wake": 0, "s1": 1, "s2": 1, "s3": 2, "rem": 3}


def stage_names():
    """Bin-wise plan: 6 wake, 20 light (s2), 14 deep, 14 REM, 6 wake."""
    plan = ["wake"] * 6 + ["s2"] * 20 + ["s3"] * 14 + ["rem"] * 14 + ["wake"] * 6
    return [n for n in plan for _ in range(int(STEP / 20))]


def write_tags(path, names, start_page=0):
    items = "".join(
        f'<tag type="PAGE" name="{n}" channelNumber="-1" position="{(start_page + i) * 20.0}" length="20.0"/>'
        for i, n in enumerate(names)
    )
    path.write_text(
        f'<?xml version="1.0"?><tagFile formatVersion="1.0"><paging pageSize="20.0" blocksPerPage="5"/>'
        f"<tagData><tags>{items}</tags></tagData></tagFile>"
    )


def write_xml(path, start_epoch, n_bins=NBIN):
    path.write_text(
        '<?xml version="1.0"?><rs:rawSignal xmlns:rs="http://signalml.org/rawsignal">'
        "<rs:samplingFrequency>500.0</rs:samplingFrequency>"
        f"<rs:sampleCount>{int(n_bins * STEP * 500)}</rs:sampleCount>"
        f"<rs:firstSampleTimestamp>{start_epoch}</rs:firstSampleTimestamp></rs:rawSignal>"
    )


def write_ods(path, rows):
    cells = "".join(
        "<table:table-row>"
        + "".join(f"<table:table-cell><text:p>{c}</text:p></table:table-cell>" for c in r)
        + "</table:table-row>"
        for r in rows
    )
    content = (
        '<?xml version="1.0"?><office:document-content '
        'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:spreadsheet>'
        f'<table:table table:name="Sheet1">{cells}</table:table></office:spreadsheet></office:body>'
        "</office:document-content>"
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("content.xml", content)


LEAD_BINS = 1  # the watch starts one bin before the PSG and stops one bin after it


def moving_night(seed=0):
    """Still when asleep, shaking in the wake bins (PSG bins 0-5 and the last six): movement tracks the stages."""
    per_bin = int(STEP * FS)
    a = still((NBIN + 2 * LEAD_BINS) * per_bin)
    rng = np.random.default_rng(seed)
    for b in [*range(6), *range(NBIN - 6, NBIN)]:
        w = b + LEAD_BINS
        a[w * per_bin : (w + 1) * per_bin] += rng.normal(0.0, 0.3, (per_bin, 3))
    return a


@pytest.fixture
def tree(tmp_path, monkeypatch):
    root = tmp_path / "psgwatch"
    (root / "actigraphy").mkdir(parents=True)
    monkeypatch.setattr(P, "root", lambda: root)
    write_ods(
        root / "metadata.ods",
        [
            ["Recording", "Tags", "Age", "Sex", "Handedness"],
            ["PsgWatch-5", "1", "20", "F", "R"],
            ["PsgWatch-6", "1", "21", "M", "L"],
        ],
    )
    write_tags(root / "PsgWatch-5.obci.tag", stage_names())
    write_xml(root / "PsgWatch-5.obci.xml", PSG_START)
    acts = root / "actigraphy"
    night = moving_night()
    # watch started one bin before the PSG; the left device covers the whole night, left #2 starts late
    full_start = PSG_START - LEAD_BINS * STEP
    write_bin(acts / "PsgWatch-5_left wrist_062584_2024-04-04 07-00-00.bin", full_start, night, serial="062584")
    late = night[int((1800 + LEAD_BINS * STEP) * FS) // PAGE_SAMPLES * PAGE_SAMPLES :]
    write_bin(acts / "PsgWatch-5_left wrist_038143_2024-04-04 07-01-00.bin", PSG_START + 1800.0, late, serial="038143")
    write_bin(acts / "PsgWatch-5_right wrist_062586_2024-04-04 07-02-00.bin", full_start, still(len(night)))
    return root


def test_metadata_and_wrist_rule(tree):
    meta = P.read_metadata()
    assert meta["PsgWatch-5"]["Handedness"] == "R"
    assert meta["PsgWatch-6"]["Age"] == "21"
    assert P.wrist_for("PsgWatch-5") == "left"  # right-handed -> non-dominant is left
    assert P.wrist_for("PsgWatch-6") == "right"
    assert P.wrist_for("PsgWatch-99") == "left"  # unknown -> default


def test_subjects_requires_tag_xml_and_wrist_file(tree):
    write_tags(tree / "PsgWatch-6.obci.tag", stage_names())  # no xml, no wrist file
    assert P.subjects() == ["PsgWatch-5"]


def test_tags_and_psg_header(tree):
    pos, code, page = P.read_tags("PsgWatch-5")
    assert page == 20.0
    assert pos[0] == 0.0
    assert np.bincount(code).tolist() == [12 * 15, 20 * 15, 14 * 15, 14 * 15]
    psg = P.read_psg_header("PsgWatch-5")
    assert psg.start_epoch == PSG_START
    assert psg.duration_s == NBIN * STEP


def test_unscored_tag_names_become_minus_one(tree):
    names = stage_names()
    names[0] = "unin/art"
    write_tags(tree / "PsgWatch-5.obci.tag", names)
    assert P.read_tags("PsgWatch-5")[1][0] == -1


def test_device_choice_prefers_coverage_then_serial(tree):
    files = P.wrist_files("PsgWatch-5", "left")
    assert len(files) == 2
    pick = P.choose_device(files, PSG_START, PSG_START + NBIN * STEP, STEP)
    assert "062584" in pick.name  # covers the whole interval, the other starts 30 min late
    # identical coverage -> lowest serial
    full = next(f for f in files if "062584" in f.name)
    twin = full.with_name(full.name.replace("062584", "062000"))
    twin.write_bytes(full.read_bytes())
    same = [full, twin]
    pick = P.choose_device(same, PSG_START, PSG_START + NBIN * STEP, STEP)
    assert "062000" in pick.name
    assert P.clock_drift_s("PsgWatch-5") == 0.25


def test_samples_alignment_labels_and_missingness(tree):
    task = config.load("E1")
    out = P.samples(task, "PsgWatch-5")
    assert out
    sl = task.spec.slots
    for s in out:
        assert s.x.shape == (task.spec.steps, task.spec.n_channels)
        for slot in ("rhr", "rmssd", "sdnn", "skin_temp", "resp_proxy"):
            assert np.isnan(s.x[:, sl.index(slot)]).all(), slot
        assert np.isfinite(s.x[-1, sl.index("activity")])
    ctx = int(task.window["context_bins"])
    assert out[0].start == (ctx - 1) * STEP  # first labelled bin end, in seconds from PSG start
    y = np.array([int(s.y) for s in out])
    assert set(y) == {0, 1, 2, 3}
    # the shaking bins are wake: activity of wake windows' last bin exceeds that of sleep windows'
    act = np.array([s.x[-1, sl.index("activity")] for s in out])
    assert act[y == 0].mean() > 10 * act[y == 2].mean()
    # still 1 g: ENMO ~ 0 and variance ~ 0 while asleep
    mv = np.array([s.x[-1, sl.index("movement_var")] for s in out])
    assert mv[y == 2].max() < 1e-4


def test_time_base_uses_absolute_clocks(tree):
    """Delay the watch clock by 10 minutes: every event moves two bins later on the PSG clock."""
    task = config.load("E1")
    g = gx.read(next(p for p in P.wrist_files("PsgWatch-5", "left") if "062584" in p.name))
    sl = task.spec.slots.index("activity")
    base = P.build_series(task, g.epoch, g.acc_g, PSG_START, NBIN, g.tz_offset_s, g.fs)[:, sl]
    shifted = P.build_series(task, g.epoch + 600.0, g.acc_g, PSG_START, NBIN, g.tz_offset_s, g.fs)[:, sl]
    assert (base[:5] > 0.1).all()  # shaking in the first wake bins
    assert (base[7 : NBIN - 7] < 1e-3).all()  # still while asleep
    assert np.isfinite(base).all()
    assert np.isnan(shifted[0])  # the watch only starts one bin before the PSG
    assert np.allclose(shifted[2:], base[:-2], atol=1e-6)


def test_tod_sin_uses_local_clock(tree):
    task = config.load("E1")
    g = gx.read(next(p for p in P.wrist_files("PsgWatch-5", "left") if "062584" in p.name))
    tod = P.build_series(task, g.epoch, g.acc_g, PSG_START, NBIN, g.tz_offset_s, g.fs)[
        :, task.spec.slots.index("tod_sin")
    ]
    local_h = 22 + 43 / 60 + 2.5 / 60  # centre of bin 0, 22:43 local + 150 s
    assert tod[0] == pytest.approx(np.sin(2 * np.pi * local_h / 24), abs=1e-6)
    assert tod[-1] == pytest.approx(np.sin(2 * np.pi * (local_h + (NBIN - 1) * STEP / 3600) / 24), abs=1e-6)


def test_activity_nan_where_device_did_not_record(tree):
    """A device that starts 30 min after the PSG gives NaN bins before it, never zero."""
    task = config.load("E1")
    g = gx.read(next(p for p in P.wrist_files("PsgWatch-5", "left") if "038143" in p.name))
    s = P.build_series(task, g.epoch, g.acc_g, PSG_START, NBIN, g.tz_offset_s, g.fs)
    act = s[:, task.spec.slots.index("activity")]
    assert np.isnan(act[:6]).all()
    assert np.isfinite(act[6:]).all()


def test_short_scoring_and_poor_coverage_give_no_samples(tree):
    task = config.load("E1")
    names = ["unin/art"] * (len(stage_names()) - 60) + ["wake"] * 60  # 1 h scored
    write_tags(tree / "PsgWatch-5.obci.tag", names)
    assert P.samples(task, "PsgWatch-5") == []


def test_tag_page_must_divide_bin(tree):
    task = config.load("E1")
    (tree / "PsgWatch-5.obci.tag").write_text(
        '<tagFile><paging pageSize="40.0"/><tagData><tags>'
        '<tag type="PAGE" name="wake" channelNumber="-1" position="0.0" length="40.0"/></tags></tagData></tagFile>'
    )
    with pytest.raises(ValueError, match="divide"):
        P.samples(task, "PsgWatch-5")


def test_schema_ranges_hold(tree):
    task = config.load("E1")
    lo, hi = schema.valid_range("activity")
    for s in P.samples(task, "PsgWatch-5"):
        a = s.x[:, task.spec.slots.index("activity")]
        a = a[np.isfinite(a)]
        assert ((a >= lo) & (a <= hi)).all()


# ---------------------------------------------------------------- real data contract


@pytest.mark.data
@need("psgwatch", "metadata.ods")
def test_real_data_contract():
    task = config.load("E1")
    subs = P.subjects()
    assert subs
    meta = P.read_metadata()
    assert set(subs) <= set(meta)
    got = []
    for s in subs[:2]:
        got += P.samples(task, s)
    assert got
    sl = task.spec.slots
    for smp in got:
        assert smp.x.shape == (task.spec.steps, task.spec.n_channels)
        assert smp.x.dtype == np.float32
        for slot in ("rhr", "rmssd", "sdnn", "skin_temp", "resp_proxy"):
            assert np.isnan(smp.x[:, sl.index(slot)]).all()
        assert 0 <= int(smp.y) <= 3
    act = np.concatenate([s.x[:, sl.index("activity")] for s in got])
    assert np.isfinite(act).any()
    assert np.nanmax(act) <= schema.valid_range("activity")[1]
    assert np.isfinite(np.concatenate([s.x[:, sl.index("tod_sin")] for s in got])).any()
