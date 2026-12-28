from datetime import UTC, datetime, timedelta

import pytest

from robo43.polarimetry import SequenceFail, group_cam1, group_sparc4, pol_frame_from_header

T0 = datetime(2026, 6, 28, 23, 0, tzinfo=UTC)


def cam1(position, t, *, obj="HD 110984", filt="F1", image="HD110984_0001", exptime=10.0):
    header = {
        "OBJECT": obj, "FILTER": filt, "IMAGE": image, "EXPTIME": exptime,
        "LAMINA": f"L{position:X}", "LAM-POS": str(position), "PREAMP": "5.1x", "GAIN": 0.7,
        "OUTPTAMP": "Conventional", "NAXIS1": 1024, "NAXIS2": 1024, "HBIN": 1, "VBIN": 1,
        "DATE-OBS": (T0 + timedelta(seconds=t)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
    }
    path = f"/data/20260628/20260628_CAM1_{int(t):06d}.fits"
    return pol_frame_from_header(header, path, "cam1")


def run(positions, start=0, step=15, **kwargs):
    return [cam1(p, start + i * step, **kwargs) for i, p in enumerate(positions)]


def test_cam1_header():
    frame = cam1(10, 0)
    assert frame.position == 10 and frame.psi_deg == 225.0
    assert frame.night == "20260628" and frame.object_key == "hd110984"
    assert frame.retarder == "half" and frame.channel is None
    assert frame.config_key == ("Conventional/5.1x/0.7", 1024, 1024, "1x1")
    assert frame.mjd == pytest.approx(61219.958333, abs=1e-5)


def test_cam1_header_fallbacks():
    header = {"LAM-POS": "7", "DATE-OBS": "2026-06-29T03:00:00", "EXPTIME": 1.0}
    frame = pol_frame_from_header(header, "/x/y_proc.fits", "cam1", retarder="quarter")
    assert (frame.position, frame.night, frame.retarder) == (7, "20260628", "quarter")
    assert frame.raw_name == "y.fits"
    assert pol_frame_from_header({"DATE-OBS": "2026-06-29T03:00:00"}, "a.fits", "cam1") is None
    with pytest.raises(ValueError, match="instrument"):
        pol_frame_from_header(header, "a.fits", "t80s")


def sparc(wppos, seqindex, t=0, *, channel=1, cycind=1, wpsel="L2", wpang=None, nseq=16):
    header = {
        "OBJECT": "HD1", "FILTER": "CLEAR", "CHANNEL": channel, "WPSEL": wpsel, "WPPOS": wppos,
        "WPANG": 22.5 * (wppos - 1) if wpang is None else wpang, "NSEQ": nseq,
        "SEQINDEX": seqindex, "NCYCLES": 2, "CYCLIND": cycind, "CALW": "CLEAR", "EXPTIME": 1.0,
        "DATE-OBS": (T0 + timedelta(seconds=t)).strftime("%Y-%m-%dT%H:%M:%S.%f"),
    }
    path = f"/d/win_sparc4acs{channel}/20260628/20260628_s4c{channel}_{int(t):06d}.fits"
    return pol_frame_from_header(header, path, "sparc4")


def test_sparc4_header():
    frame = sparc(3, 3, wpang=45.3)
    assert (frame.position, frame.psi_deg, frame.retarder) == (2, 45.3, "half")
    assert frame.channel == 1 and frame.calw == "CLEAR" and frame.seqindex == 3
    assert sparc(1, 1, wpang=359.9).psi_deg == pytest.approx(359.9)
    assert sparc(3, 3, wpang=90.0).psi_deg == 45.0  # inconsistent WPANG: trust WPPOS
    assert sparc(3, 3, wpsel="L4").retarder == "quarter"
    assert sparc(3, 3, wpsel="None") is None
    assert sparc(0, 1) is None


def test_mid_cycle_start_and_truncated():
    sequences, rejected = group_cam1(run([2, 3, 0, 1]))
    assert [s.positions for s in sequences] == [(2, 3, 0, 1)] and not rejected
    assert sequences[0].complete_cycles == 1
    sequences, _ = group_cam1(run([15, *range(15)]))
    assert len(sequences) == 1 and sequences[0].complete_cycles == 4


def test_retry_and_skipped_position():
    sequences, _ = group_cam1(run([0, 1, 1, 1, 2, 4, 5]))
    (seq,) = sequences
    assert seq.positions == (0, 1, 2, 4, 5) and len(seq.notes) == 2
    assert seq.frames[1].date_obs == T0 + timedelta(seconds=45)  # the last retry


def test_recurrence_starts_a_new_sequence():
    sequences, _ = group_cam1(run([*range(8), *range(8), 0, 1, 2, 3, 8, 9, 10, 11]))
    assert [len(s.frames) for s in sequences] == [8, 8, 8]
    assert sequences[-1].complete_cycles == 2


def test_gap_splits():
    frames = run([0, 1, 2, 3]) + run([4, 5, 6, 7], start=45 + 611)
    assert [s.positions for s in group_cam1(frames)[0]] == [(0, 1, 2, 3), (4, 5, 6, 7)]
    frames = run([0, 1, 2, 3]) + run([4, 5, 6, 7], start=45 + 609)
    assert len(group_cam1(frames)[0]) == 1


def test_acquisition_dropped_and_incomplete_rejected():
    frames = [cam1(0, 0, image="acq_001"), cam1(1, 1, image="x_teste_2")]
    frames += run([0, 1, 2], start=100)
    sequences, rejected = group_cam1(frames)
    assert not sequences
    assert "acquisition" in rejected[0].reason and len(rejected[0].frames) == 2
    assert rejected[1].flags == SequenceFail.TOO_FEW_POSITIONS
    assert "3 distinct" in rejected[1].reason
    assert group_cam1(frames, min_positions=3)[0]


def test_interleaved_filters_and_exptime():
    frames = []
    for i in range(8):
        frames += [cam1(i, 30 * i, filt="F1"), cam1(i, 30 * i + 15, filt="F4")]
    sequences, _ = group_cam1(frames)
    assert sorted((s.frames[0].filter, len(s.frames)) for s in sequences) == [("F1", 8), ("F4", 8)]
    frames = run(range(4)) + run(range(4, 8), start=60, exptime=20.0)
    assert len(group_cam1(frames)[0]) == 2


def test_sparc4_grouping():
    frames = []
    t = 0
    for cycind in (1, 2):
        for i in range(1, 9):
            frames += [sparc(i, i, t + c, channel=c, cycind=cycind) for c in (1, 2)]
            t += 10
    # same CYCLIND again with SEQINDEX restarting: a new sequence
    frames += [sparc(i, i, t + 10 * i, channel=1, cycind=2) for i in range(1, 5)]
    frames += [sparc(i, i, t + 100 + i, channel=3) for i in range(1, 3)]
    sequences, rejected = group_sparc4(frames)
    assert sorted((s.frames[0].channel, len(s.frames)) for s in sequences) == [
        (1, 4), (1, 8), (1, 8), (2, 8), (2, 8)
    ]
    assert all(s.instrument == "sparc4" and s.retarder == "half" for s in sequences)
    assert len(rejected) == 1 and rejected[0].frames[0].channel == 3
