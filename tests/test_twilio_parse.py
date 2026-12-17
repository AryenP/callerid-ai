import base64
import json

import pytest

from callerid.serve import twilio

SID = "MZ18ad3ab1d9a5a8f4e2c0b7d6e5f4a3b2"
CALL = "CA0123456789abcdef0123456789abcdef"
ACCOUNT = "ACtest" + "0" * 28

INBOUND_160 = bytes(range(256))[:160]
OUTBOUND_60 = bytes([0x7F, 0xFF] * 30)
INBOUND_57 = bytes(range(57))


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


SEQUENCE = [
    '{"event":"connected","protocol":"Call","version":"1.0.0"}',
    json.dumps({"event": "start", "sequenceNumber": "1", "streamSid": SID,
                "start": {"accountSid": ACCOUNT, "streamSid": SID, "callSid": CALL, "tracks": ["inbound", "outbound"],
                          "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1},
                          "customParameters": {"agent": "demo", "priority": "1"}}}),
    json.dumps({"event": "media", "sequenceNumber": "2", "streamSid": SID,
                "media": {"track": "inbound", "chunk": "1", "timestamp": "5", "payload": _b64(INBOUND_160)}}),
    json.dumps({"event": "media", "sequenceNumber": "3", "streamSid": SID,
                "media": {"track": "outbound", "chunk": "1", "timestamp": "5", "payload": _b64(OUTBOUND_60)}}),
    json.dumps({"event": "media", "sequenceNumber": "4", "streamSid": SID,
                "media": {"track": "inbound", "chunk": "2", "timestamp": "25", "payload": _b64(INBOUND_57)}}),
    json.dumps({"event": "mark", "sequenceNumber": "5", "streamSid": SID, "mark": {"name": "greeting-done"}}),
    json.dumps({"event": "dtmf", "sequenceNumber": "6", "streamSid": SID,
                "dtmf": {"track": "inbound_track", "digit": "1"}}),
    json.dumps({"event": "stop", "sequenceNumber": "7", "streamSid": SID,
                "stop": {"accountSid": ACCOUNT, "callSid": CALL}}),
]

MEDIA_PREFIX = '{"event": "media", "sequenceNumber": "2", "streamSid": "MZ1", "media": {"track": "inbound", '


def test_realistic_sequence():
    events = [twilio.parse_message(m) for m in SEQUENCE]
    connected, start, media_in, media_out, media_short, mark, dtmf, stop = events

    assert connected == twilio.Connected("Call", "1.0.0")

    assert isinstance(start, twilio.Start)
    assert (start.sequence_number, start.stream_sid, start.call_sid, start.account_sid) == (1, SID, CALL, ACCOUNT)
    assert start.tracks == ("inbound", "outbound")
    assert start.media_format == twilio.MULAW_8K
    assert start.custom_parameters == {"agent": "demo", "priority": "1"}

    assert isinstance(media_in, twilio.Media) and media_in.scored
    assert (media_in.sequence_number, media_in.chunk, media_in.timestamp_ms) == (2, 1, 5)
    assert media_in.payload == INBOUND_160

    assert isinstance(media_out, twilio.Media) and not media_out.scored
    assert media_out.payload == OUTBOUND_60

    assert media_short.scored and len(media_short.payload) == 57 and media_short.timestamp_ms == 25

    assert mark == twilio.Mark(5, SID, "greeting-done")
    assert isinstance(dtmf, twilio.Unknown) and dtmf.event == "dtmf" and dtmf.raw["dtmf"]["digit"] == "1"
    assert stop == twilio.Stop(7, SID, CALL, ACCOUNT)

    assert all(isinstance(e.sequence_number, int) for e in events[1:] if not isinstance(e, twilio.Unknown))


def test_bytes_input_and_sequence_numbers_are_strings_on_the_wire():
    event = twilio.parse_message(SEQUENCE[2].encode())
    assert isinstance(event, twilio.Media) and event.sequence_number == 2


def test_unsupported_media_format_is_rejected():
    msg = json.loads(SEQUENCE[1])
    msg["start"]["mediaFormat"]["sampleRate"] = 16000
    with pytest.raises(twilio.UnsupportedMediaFormat):
        twilio.parse_message(json.dumps(msg))
    msg["start"]["mediaFormat"] = {"encoding": "audio/l16", "sampleRate": 8000, "channels": 1}
    with pytest.raises(twilio.UnsupportedMediaFormat):
        twilio.parse_message(json.dumps(msg))


@pytest.mark.parametrize("bad", [
    "not json at all",
    "[1, 2, 3]",
    '{"sequenceNumber": "1"}',
    MEDIA_PREFIX + '"chunk": "1"}}',
    MEDIA_PREFIX.replace('"2"', '"x"') + '"chunk": "1", "timestamp": "0", "payload": "AAAA"}}',
    MEDIA_PREFIX + '"chunk": "1", "timestamp": "0", "payload": "!!notbase64!!"}}',
    '{"event": "start", "sequenceNumber": "1", "streamSid": "MZ1", "start": {"streamSid": "MZ1"}}',
])
def test_malformed_messages_raise_parse_error(bad):
    with pytest.raises(twilio.TwilioParseError):
        twilio.parse_message(bad)


def test_builders_round_trip_through_the_parser():
    start = twilio.parse_message(json.dumps(twilio.start_message(SID, CALL, 1, ACCOUNT, ("inbound",), {"k": "v"})))
    media = twilio.parse_message(json.dumps(twilio.media_message(SID, 2, 1, 0, INBOUND_57)))
    stop = twilio.parse_message(json.dumps(twilio.stop_message(SID, CALL, 3, ACCOUNT)))
    assert start == twilio.Start(1, SID, CALL, ACCOUNT, ("inbound",), twilio.MULAW_8K, {"k": "v"})
    assert media == twilio.Media(2, SID, "inbound", 1, 0, INBOUND_57)
    assert stop == twilio.Stop(3, SID, CALL, ACCOUNT)
    wire = twilio.media_message(SID, 2, 1, 0, INBOUND_57)
    assert all(isinstance(wire[k], str) for k in ("sequenceNumber",))
    assert all(isinstance(wire["media"][k], str) for k in ("chunk", "timestamp", "payload"))
