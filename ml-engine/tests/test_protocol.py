"""SI02 contract, incremental recording and loopback tests. No device or camera access."""

import asyncio
import shutil
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosedError, InvalidStatus

from protocol import DEPTH, HEADER, MESH, MOUTH, TRACKED, SessionOrder, decode_si02
from receiver import SessionStats, read_frames, serve
from recording import SessionRecorder


def packet(seq=1, *, tracked=True, depth=False, ids=()):
    flags = (TRACKED | MOUTH) if tracked else 0
    data = bytes([seq % 256]) * 16384 if tracked else b""
    timestamp = 100 + seq / 60
    if depth:
        flags |= DEPTH
        data += np.full((128, 128), 303, dtype="<f2").tobytes()
    if ids:
        flags |= MESH
        data += np.asarray(ids, dtype="<u2").tobytes() + bytes(len(ids) * 6)
    return HEADER.pack(b"SI02", seq, timestamp, timestamp if depth else 0.0, flags, len(ids)) + data


@pytest.mark.parametrize("raw", [
    b"", b"SI01" + packet()[4:], packet()[:-1], packet() + b"extra",
    HEADER.pack(b"SI02", 1, 3.0, 0, 32, 0),
    HEADER.pack(b"SI02", 1, 3.0, 0, MOUTH, 0) + bytes(16384),
    HEADER.pack(b"SI02", 1, 3.0, 1, TRACKED, 0),
    HEADER.pack(b"SI02", 1, 3.0, 0, TRACKED | DEPTH, 0) + bytes(32768),
    HEADER.pack(b"SI02", 1, 3.0, 2, TRACKED | DEPTH, 0) + bytes(32768),
    HEADER.pack(b"SI02", 1, float("nan"), 0, 0, 0),
    HEADER.pack(b"SI02", 1, 3.0, 0, TRACKED | MESH, 0),
    packet(ids=(1, 1)), packet(ids=(2, 1)),
])
def test_corrupt_or_inconsistent_frame(raw):
    with pytest.raises(ValueError):
        decode_si02(raw)


def test_reject_reordered_or_remapped_mesh():
    order = SessionOrder()
    order.observe(decode_si02(packet(1, ids=(1, 3))))
    with pytest.raises(ValueError, match="non-increasing"):
        order.observe(decode_si02(packet(1, ids=(1, 3))))
    with pytest.raises(ValueError, match="mesh identities"):
        order.observe(decode_si02(packet(2, ids=(1, 2))))
    with pytest.raises(ValueError, match="mesh identities"):
        order.observe(decode_si02(packet(2, ids=(1, 2, 3))))
    assert order.observe(decode_si02(packet(4, ids=(1, 3)))) == 2


def test_incremental_archive_retains_all_rows_and_late_mesh(tmp_path):
    record = SessionRecorder(tmp_path)
    for i in range(1, 36):
        raw = packet(i, tracked=i != 4, depth=i % 2 == 1, ids=(1, 4) if i > 23 else ())
        record.add(decode_si02(raw))
    with h5py.File(record.path) as f:
        assert f["seq_id"].shape == (32,)
        assert not f.attrs["complete"]
    path = record.close()
    assert (path.stat().st_mode & 0o077) == 0
    frames = list(read_frames(path))
    assert len(frames) == 35
    assert frames[3].mouth is None and not frames[3].tracked
    assert frames[21].depth_mm is None and frames[22].depth_mm[0, 0] == 303
    assert frames[22].mesh_ids is None and frames[23].mesh_ids.tolist() == [1, 4]
    assert frames[-1].mouth[0, 0] == 35


@pytest.mark.parametrize("key,value", [
    ("timestamp", float("nan")),
    ("flags", 32),
    ("depth_timestamp", 0),
    ("depth_mm", -1),
    ("mesh_ids", 2),
    ("mesh_vertices", np.inf),
])
def test_replay_validates_geometry_and_metadata(tmp_path, key, value):
    record = SessionRecorder(tmp_path)
    record.add(decode_si02(packet(depth=True, ids=(1, 2))))
    path = record.close()
    with h5py.File(path, "r+") as f:
        f[key][0] = value
    with pytest.raises(ValueError):
        list(read_frames(path))


def test_repeated_depth_timestamp_is_not_a_new_depth_frame():
    stats = SessionStats()
    first = decode_si02(packet(1, depth=True))
    second = replace(decode_si02(packet(2, depth=True)), depth_timestamp=first.depth_timestamp)
    for frame in first, second, decode_si02(packet(3, tracked=False)):
        stats.observe(frame)
    assert stats.fps == pytest.approx(60)
    assert stats.depth == 2 and stats.unique_depth == 1
    assert stats.tracked == 2 and stats.frames == 3
    assert "60.0/40.0/0.0/0.0/20.0" in stats.summary()


@pytest.mark.parametrize("raw", [b"", b"\x04\x00", bytes(4), b"\xff" * 4, struct.pack("<I", 128)])
def test_mobile_archive_refuses_partial_payload(tmp_path, raw):
    path = tmp_path / "invalid.si02"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        list(read_frames(path))


async def send_to_local_server(tmp_path, packets):
    events, received = [], []
    async with serve(
        "127.0.0.1", 0, code="012345", record_dir=tmp_path,
        on_frame=received.append, on_event=events.append,
    ) as server:
        url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
        async with connect(url) as ws:
            await ws.send("SI02 012345")
            assert await ws.recv() == "SI02 OK"
            for raw in packets:
                await ws.send(raw)
    assert events == ["paired", "start", "stop", "disconnected"]
    assert len(received) == len(packets)
    return next(tmp_path.glob("*.h5"))


def test_loopback(tmp_path):
    path = asyncio.run(send_to_local_server(tmp_path, [packet(1), packet(2, depth=True)]))
    assert [f.depth_mm is not None for f in read_frames(path)] == [False, True]


@pytest.mark.parametrize("host,code", [
    ("203.0.113.100", "111111"), ("localhost", "000000"),
    ("127.0.0.1", "12345"), ("127.0.0.1", "０１２３４５"),
])
def test_pairing_config(host, code):
    async def trial():
        async with serve(host, 0, code=code):
            pytest.fail("invalid receiver configuration accepted")

    with pytest.raises(ValueError):
        asyncio.run(trial())


def test_separate_takes_never_merge_and_interruption_is_not_stop(tmp_path):
    async def trial():
        events = []
        async with serve(
            "127.0.0.1", 0, code="000000", record_dir=tmp_path, on_event=events.append
        ) as server:
            url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
            for i, code in enumerate((1000, 1001, 1000), 1):
                async with connect(url) as ws:
                    await ws.send("SI02 000000")
                    assert await ws.recv() == "SI02 OK"
                    await ws.send(packet(i))
                    await ws.close(code)
        assert events.count("stop") == 2 and events.count("aborted") == 1
        paths = [f for f in tmp_path.glob("*.h5") if not f.name.endswith(".part.h5")]
        assert sorted([frame.seq_id for frame in read_frames(f)] for f in paths) == [[1], [3]]
        assert len(list(tmp_path.glob("*.part.h5"))) == 1

    asyncio.run(trial())


def test_only_paired_native_clients_can_send(tmp_path):
    async def trial():
        async with serve("127.0.0.1", 0, code="000000", record_dir=tmp_path) as server:
            url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
            with pytest.raises(InvalidStatus):
                await connect(url, origin="https://example.com")
            async with connect(url) as ws:
                await ws.send("SI02 000001")
                with pytest.raises(ConnectionClosedError) as exc:
                    await ws.recv()
                assert exc.value.rcvd.code == 1008
            async with connect(url) as ws:
                await ws.send("SI02 000000")
                assert await ws.recv() == "SI02 OK"
                async with connect(url) as contender:
                    await contender.send("SI02 000000")
                    with pytest.raises(ConnectionClosedError) as exc:
                        await contender.recv()
                    assert exc.value.rcvd.code == 1013
        assert list(tmp_path.iterdir()) == []

    asyncio.run(trial())


def test_protocol_failure_marks_partial_recording(tmp_path):
    async def trial():
        async with serve("127.0.0.1", 0, code="000000", record_dir=tmp_path) as server:
            url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
            async with connect(url) as ws:
                await ws.send("SI02 000000")
                assert await ws.recv() == "SI02 OK"
                await ws.send(packet(1, ids=(1, 2)))
                await ws.send(packet(2, ids=(1, 4)))
                with pytest.raises(ConnectionClosedError) as exc:
                    await ws.recv()
                assert exc.value.rcvd.code == 1007
        path = next(tmp_path.glob("*.part.h5"))
        with h5py.File(path) as f:
            assert f["seq_id"][:].tolist() == [1]
        with pytest.raises(ValueError, match="complete"):
            list(read_frames(path))

    asyncio.run(trial())


@pytest.mark.skipif(not shutil.which("swiftc"), reason="requires Swift compiler")
def test_real_swift_encoder_mobile_and_websocket_hdf5_roundtrip(tmp_path):
    here = Path(__file__).parent
    encoder = here.parents[1] / "ios-sensor/Sources/Models/PacketEncoder.swift"
    fixture = tmp_path / "swift-fixture"
    subprocess.run(["swiftc", encoder, here / "swift/main.swift", "-o", fixture], check=True)
    raw = subprocess.check_output([fixture], timeout=10)
    archive = tmp_path / "swift.si02"
    archive.write_bytes(raw)
    packets = []
    while raw:
        size, = struct.unpack_from("<I", raw)
        packets.append(raw[4:4+size])
        raw = raw[4+size:]
    recorded = asyncio.run(send_to_local_server(tmp_path, packets))
    paths = [archive, recorded]
    if sys.platform == "darwin":
        async def darwin_trial():
            out = tmp_path / "darwin"
            async with serve("127.0.0.1", 0, code="012345", record_dir=out) as server:
                client = await asyncio.create_subprocess_exec(
                    fixture, f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/",
                    stdout=asyncio.subprocess.DEVNULL,
                )
                assert await asyncio.wait_for(client.wait(), 15) == 0
            return next(out.glob("*.h5"))
        paths.append(asyncio.run(darwin_trial()))
    for path in paths:
        first, full, late = read_frames(path)
        assert not first.tracked and first.mouth is None
        assert full.mouth[0, 0] == 171 and full.rgb[0, 0].tolist() == [255, 128, 64]
        assert np.isnan(full.depth_mm[0, 0]) and full.depth_mm[0, 1] == 400.5
        assert full.mesh_ids.tolist() == [4, 800, 1201]
        assert full.mesh_vertices[0].tolist() == [0.125, 0.25, -0.5]
        assert late.depth_mm is None and late.mouth[0, 0] == 25
        stats = SessionStats()
        for frame in (first, full, late):
            stats.observe(frame)
        assert stats.skipped == 1 and stats.frames == 3
        assert stats.mouth == 2 and stats.depth == 1 and stats.unique_depth == 1
        assert "3.00/3.00/3.00" in stats.summary()
