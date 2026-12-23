"""Access codes shared by the demo and Realtime endpoints."""
import base64
import binascii
import logging
import re


def access_token(request, body_token=None):
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer":
        return value.strip()
    for protocol in request.headers.get("sec-websocket-protocol", "").split(","):
        protocol = protocol.strip()
        if protocol.startswith("sage.auth."):
            encoded = protocol.removeprefix("sage.auth.")
            try:
                return base64.b64decode(encoded + "=" * (-len(encoded) % 4),
                                        altchars=b"-_", validate=True).decode()
            except (ValueError, binascii.Error):
                return None
    return body_token or request.query_params.get("token")


async def accept_socket(sock):
    # Only echo the public protocol name, never the credential.
    protocols = sock.headers.get("sec-websocket-protocol", "").split(",")
    if any(p.strip() == "sage.v1" for p in protocols):
        await sock.accept(subprotocol="sage.v1")
    else:
        await sock.accept()


class RedactTokens(logging.Filter):
    @staticmethod
    def redact(value):
        if isinstance(value, str):
            return re.sub(r"(?i)([?&]token=)[^&\s]*", r"\1[redacted]", value)
        return value

    def filter(self, record):
        # Uvicorn's access formatter unpacks the original five arguments.
        if isinstance(record.args, tuple):
            record.args = tuple(self.redact(arg) for arg in record.args)
        if not record.args:
            record.msg = self.redact(record.msg)
        return True
