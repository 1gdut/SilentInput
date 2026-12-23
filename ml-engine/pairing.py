"""Offer an ephemeral calibration link to one paired development phone or via QR."""

import asyncio
import json
import secrets
import tempfile
from pathlib import Path

import cv2
import numpy as np

BUNDLE = "com.silentinput.sensor"


def single_phone(info):
    # Never silently choose between two users' phones or use the Simulator.
    candidates = []
    for item in info["result"]["devices"]:
        hw = item.get("hardwareProperties", {})
        conn = item.get("connectionProperties", {})
        if (
            hw.get("reality") == "physical"
            and hw.get("deviceType") == "iPhone"
            and conn.get("pairingState") == "paired"
            and conn.get("transportType") in ("wired", "usb", "localNetwork", "local")
        ):
            candidates.append(item["identifier"])
    return candidates[0] if len(candidates) == 1 else None


async def _device(*args, timeout=7):
    command = await asyncio.create_subprocess_exec(
        "/usr/bin/xcrun",
        "devicectl",
        *args,
        "--timeout",
        str(timeout),
        "--json-output",
        "-",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        out, _ = await asyncio.wait_for(command.communicate(), timeout + 3)
    finally:
        if command.returncode is None:
            try:
                command.kill()
            except ProcessLookupError:
                pass
            await command.wait()
    if command.returncode != 0:
        raise OSError("device unavailable")
    return json.loads(out)


async def handoff(invite, workdir):
    """Only an invitation goes to the app's temporary container. Launch without restarting."""
    phone = single_phone(await _device("list", "devices"))
    if not phone:
        return False
    args = ("--device", phone)
    apps = await _device("device", "info", "apps", *args, "--bundle-id", BUNDLE)
    if not any(
        a.get("bundleIdentifier") == BUNDLE and int(a["bundleVersion"]) >= (4 if invite.startswith("SI02-INPUT ") else 2)
        for a in apps["result"]["apps"]
    ):
        return False
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        ticket = Path(tmp) / "SilentInput.invite"
        ticket.write_text(invite, encoding="ascii")
        await _device(
            "device",
            "copy",
            "to",
            *args,
            "--domain-type",
            "appDataContainer",
            "--domain-identifier",
            BUNDLE,
            "--source",
            str(ticket),
            "--destination",
            "tmp/SilentInput.invite",
        )
    await _device("device", "process", "launch", *args, BUNDLE)
    return True


def qr_image(invite):
    """Choose a locally readable encoding without changing the one-time ticket."""
    detector = cv2.QRCodeDetector()
    for level in ("L", "M", "Q", "H"):
        params = cv2.QRCodeEncoder_Params()
        params.correction_level = getattr(cv2, "QRCodeEncoder_CORRECT_LEVEL_" + level)
        try:
            pixels = cv2.QRCodeEncoder_create(params).encode(invite)
            pixels = np.pad(pixels, 3, mode="constant", constant_values=255)
            if all(detector.detectAndDecode(
                cv2.resize(pixels, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST),
            )[0] == invite for s in {4, 206 // len(pixels)}):
                return pixels
        except cv2.error:
            continue
    raise ValueError("本次二维码无法读回，请使用自动邀请或手动连接")


class Link:
    """Capture requests are issued by the Mac UI, never by a client packet."""

    def __init__(self, notify, *, dictation=False):
        self.dictation = dictation
        self.key = secrets.token_hex(16)
        self.notify = notify
        self.socket = None
        self.state = "offline"
        self.deadline = None

    def invite(self, address):
        kind = "SI02-INPUT" if self.dictation else "SI02-CAL"
        return f"{kind} {address} {self.key}"

    def update(self, state):
        if self.deadline:
            self.deadline.cancel()
            self.deadline = None
        if state in ("starting", "stopping") or (state == "recording" and not self.dictation):
            ws = self.socket
            self.deadline = asyncio.get_running_loop().call_later(
                10 if state == "recording" else 5,
                lambda: asyncio.create_task(ws.close(1011, "capture timeout")),
            )
        self.state = state
        self.notify(state)

    async def toggle(self, allowed, *, expected=None):
        ws = self.socket
        if not ws or not allowed or (expected is not None and expected != self.state):
            return
        if self.state == "ready":
            self.update("starting")
            await ws.send("START")
        elif self.state == "recording":
            self.update("stopping")
            await ws.send("STOP")
