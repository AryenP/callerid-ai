"""Twilio Media Streams wire format.

Reference: https://www.twilio.com/docs/voice/media-streams/websocket-messages. Twilio sends every
number except ``mediaFormat.sampleRate``/``channels`` as a JSON string (``sequenceNumber``, ``chunk``,
``timestamp``); the parser converts them. ``Media.payload`` is the decoded mu-law byte string; its length
is whatever Twilio sent (nominally 160 bytes = 20 ms, not guaranteed).
"""
from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass, field


class TwilioParseError(ValueError):
    pass


class UnsupportedMediaFormat(TwilioParseError):
    pass


@dataclass(frozen=True, slots=True)
class MediaFormat:
    encoding: str
    sample_rate: int
    channels: int


MULAW_8K = MediaFormat("audio/x-mulaw", 8000, 1)


@dataclass(frozen=True, slots=True)
class Connected:
    protocol: str
    version: str


@dataclass(frozen=True, slots=True)
class Start:
    sequence_number: int
    stream_sid: str
    call_sid: str
    account_sid: str
    tracks: tuple[str, ...]
    media_format: MediaFormat
    custom_parameters: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Media:
    sequence_number: int
    stream_sid: str
    track: str
    chunk: int
    timestamp_ms: int
    payload: bytes

    @property
    def scored(self) -> bool:
        return self.track == "inbound"


@dataclass(frozen=True, slots=True)
class Stop:
    sequence_number: int
    stream_sid: str
    call_sid: str
    account_sid: str


@dataclass(frozen=True, slots=True)
class Mark:
    sequence_number: int
    stream_sid: str
    name: str


@dataclass(frozen=True, slots=True)
class Unknown:
    event: str
    raw: dict


Event = Connected | Start | Media | Stop | Mark | Unknown


def parse_message(text: str | bytes) -> Event:
    try:
        msg = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise TwilioParseError(f"not JSON: {exc}") from None
    if not isinstance(msg, dict) or not isinstance(msg.get("event"), str):
        raise TwilioParseError("message has no 'event' field")
    event = msg["event"]
    try:
        match event:
            case "connected":
                return Connected(str(msg.get("protocol", "")), str(msg.get("version", "")))
            case "start":
                return _parse_start(msg)
            case "media":
                m = msg["media"]
                return Media(int(msg["sequenceNumber"]), str(msg["streamSid"]), str(m["track"]), int(m["chunk"]),
                             int(m["timestamp"]), base64.b64decode(m["payload"], validate=True))
            case "stop":
                s = msg.get("stop", {})
                return Stop(int(msg["sequenceNumber"]), str(msg["streamSid"]), str(s.get("callSid", "")),
                            str(s.get("accountSid", "")))
            case "mark":
                return Mark(int(msg["sequenceNumber"]), str(msg["streamSid"]), str(msg["mark"]["name"]))
            case _:
                return Unknown(event, msg)
    except TwilioParseError:
        raise
    except (KeyError, TypeError, ValueError, binascii.Error) as exc:
        raise TwilioParseError(f"malformed '{event}' message: {exc!r}") from None


def _parse_start(msg: dict) -> Start:
    s = msg["start"]
    fmt = s["mediaFormat"]
    media_format = MediaFormat(str(fmt["encoding"]), int(fmt["sampleRate"]), int(fmt["channels"]))
    if media_format != MULAW_8K:
        raise UnsupportedMediaFormat(f"expected {MULAW_8K}, got {media_format}")
    params = s.get("customParameters") or {}
    return Start(int(msg["sequenceNumber"]), str(s["streamSid"]), str(s.get("callSid", "")),
                 str(s.get("accountSid", "")), tuple(str(t) for t in s.get("tracks", ())), media_format,
                 {str(k): str(v) for k, v in params.items()})


def connected_message() -> dict:
    return {"event": "connected", "protocol": "Call", "version": "1.0.0"}


def start_message(stream_sid: str, call_sid: str, sequence_number: int, account_sid: str = "AC" + "0" * 32,
                  tracks: tuple[str, ...] = ("inbound",), custom_parameters: dict[str, str] | None = None) -> dict:
    return {"event": "start", "sequenceNumber": str(sequence_number), "streamSid": stream_sid,
            "start": {"accountSid": account_sid, "streamSid": stream_sid, "callSid": call_sid, "tracks": list(tracks),
                      "mediaFormat": {"encoding": MULAW_8K.encoding, "sampleRate": MULAW_8K.sample_rate,
                                      "channels": MULAW_8K.channels},
                      "customParameters": dict(custom_parameters or {})}}


def media_message(stream_sid: str, sequence_number: int, chunk: int, timestamp_ms: int, payload: bytes,
                  track: str = "inbound") -> dict:
    return {"event": "media", "sequenceNumber": str(sequence_number), "streamSid": stream_sid,
            "media": {"track": track, "chunk": str(chunk), "timestamp": str(timestamp_ms),
                      "payload": base64.b64encode(payload).decode("ascii")}}


def stop_message(stream_sid: str, call_sid: str, sequence_number: int, account_sid: str = "AC" + "0" * 32) -> dict:
    return {"event": "stop", "sequenceNumber": str(sequence_number), "streamSid": stream_sid,
            "stop": {"accountSid": account_sid, "callSid": call_sid}}
