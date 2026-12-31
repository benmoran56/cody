from cody.discovery import (
    DEFAULT_CANDIDATES,
    LOCAL_HOSTNAMES,
    MDNS_SERVICE_TYPES,
    DEFAULT_PORTS,
    discover_server,
    is_unreachable_error,
    ip_to_hostname,
)
from cody.llm import LLMError


def test_default_candidates_include_only_9931():
    assert DEFAULT_CANDIDATES == [
        "http://localhost:9931/v1",
        "http://127.0.0.1:9931/v1",
    ]


def test_local_hostnames_include_common_names():
    assert "llama.local" in LOCAL_HOSTNAMES
    assert "cody.local" in LOCAL_HOSTNAMES
    assert "ai.local" in LOCAL_HOSTNAMES
    assert "ollama.local" in LOCAL_HOSTNAMES


def test_mdns_service_types_include_llamacpp():
    assert "_llamacpp._tcp.local." in MDNS_SERVICE_TYPES
    assert "_openai._tcp.local." in MDNS_SERVICE_TYPES
    assert "_ollama._tcp.local." in MDNS_SERVICE_TYPES


def test_default_ports_include_only_9931():
    assert DEFAULT_PORTS == [9931]


def _install_fake_client(monkeypatch, mapping):
    class M:
        def __init__(self, base_url, timeout=2.0, connection_retries=3):
            self.base_url = base_url

        def list_models(self):
            value = mapping[self.base_url]
            if isinstance(value, Exception):
                raise value
            return value

    monkeypatch.setattr("cody.discovery.LLMClient", M)


def test_discover_server_prefers_9931(monkeypatch):
    mapping = {
        "http://localhost:9931/v1": LLMError("Failed to connect: refused"),
        "http://127.0.0.1:9931/v1": ["new-model"],
        "http://backup.local:9931/v1": ["unused"],
        "http://localhost:8080/v1": ["legacy-model"],
        "http://127.0.0.1:8080/v1": ["legacy-model"],
        "http://backup.local:8080/v1": ["legacy-model"],
    }
    _install_fake_client(monkeypatch, mapping)

    result = discover_server()
    assert result is not None
    assert result.base_url == "http://127.0.0.1:9931/v1"
    assert result.models == ["new-model"]


def test_discover_server_fails_on_8080_only(monkeypatch):
    """Discovery should fail (return None) when only port 8080 is available."""
    mapping = {
        url: LLMError("Failed to connect: refused")
        for url in DEFAULT_CANDIDATES
    }
    mapping["http://localhost:8080/v1"] = ["legacy-model"]
    mapping["http://127.0.0.1:8080/v1"] = ["legacy-model"]
    mapping["http://backup.local:8080/v1"] = ["unused"]
    _install_fake_client(monkeypatch, mapping)
    # Mock the live discovery paths to keep the test fast and deterministic.
    monkeypatch.setattr("cody.discovery.try_mdns_discovery", lambda timeout: None)
    monkeypatch.setattr("cody.discovery.try_resolve_local_hostnames", lambda timeout: None)
    monkeypatch.setattr("cody.discovery.try_subnet_scan", lambda timeout: None)

    result = discover_server()
    assert result is None  # Discovery fails because we only probe port 9931 now


def test_discover_server_none(monkeypatch):
    mapping = {url: LLMError("Failed to connect: refused") for url in DEFAULT_CANDIDATES}
    _install_fake_client(monkeypatch, mapping)
    # Mock mDNS, DNS resolution, and subnet scan to avoid real socket I/O
    from unittest.mock import patch
    with patch("cody.discovery.try_mdns_discovery", return_value=None):
        with patch("cody.discovery.try_resolve_local_hostnames", return_value=None):
            with patch("cody.discovery.try_subnet_scan", return_value=None):
                result = discover_server()
                assert result is None


def test_discover_server_disables_retries_per_candidate(monkeypatch):
    # Discovery scans alternative hosts; retrying every down candidate would
    # stack 1s/2s/4s backoff delays before the user reaches the TUI.
    seen: list[int] = []

    class M:
        def __init__(self, base_url, timeout=2.0, connection_retries=3):
            seen.append(connection_retries)

        def list_models(self):
            raise LLMError("Failed to connect: refused")

    monkeypatch.setattr("cody.discovery.LLMClient", M)
    monkeypatch.setattr("cody.discovery.try_mdns_discovery", lambda timeout: None)
    monkeypatch.setattr("cody.discovery.try_resolve_local_hostnames", lambda timeout: None)
    monkeypatch.setattr("cody.discovery.try_subnet_scan", lambda timeout: None)

    assert discover_server() is None
    assert seen and all(retries == 0 for retries in seen)


def test_is_unreachable_error():
    assert is_unreachable_error(LLMError("Failed to connect to x: [Errno 111] Connection refused"))
    assert is_unreachable_error(LLMError("Request timed out: x"))
    assert not is_unreachable_error(LLMError("Invalid JSON from x"))


def test_is_unreachable_error_http_responses_are_reachable():
    # An HTTP response proves the server is reachable, even on 4xx/5xx.
    assert not is_unreachable_error(LLMError("HTTP 404 from http://x/v1/models: not found"))
    assert not is_unreachable_error(LLMError("HTTP 500 from http://x/v1/chat/completions: boom"))
    assert not is_unreachable_error(LLMError("HTTP 502 from http://x/v1/models: bad gateway"))
    # Transport-level failures still count.
    assert is_unreachable_error(LLMError("Failed to connect to http://x/v1/models: Name or service not known"))
    assert is_unreachable_error(LLMError("Failed to connect to http://x/v1/models: No route to host"))
    assert is_unreachable_error(LLMError("Connection lost while reading response from http://x/v1/models"))


def test_ip_to_hostname_resolves_to_local(monkeypatch):
    """ip_to_hostname appends a single .local and never doubles it."""
    import socket as _socket

    monkeypatch.setattr(_socket, "gethostbyaddr", lambda ip: ("llama",))
    assert ip_to_hostname("192.168.1.132") == "llama.local"

    # An already-.local reverse name is not doubled.
    monkeypatch.setattr(_socket, "gethostbyaddr", lambda ip: ("llama.local",))
    assert ip_to_hostname("192.168.1.132") == "llama.local"

    def _raise(ip):
        raise _socket.herror("boom")

    monkeypatch.setattr(_socket, "gethostbyaddr", _raise)
    assert ip_to_hostname("192.168.1.132") == "192.168.1.132"


def test_discover_server_with_local_hostname(monkeypatch):
    """Test that discover_server can find servers via .local hostnames."""
    # Mock mDNS discovery to avoid real socket I/O
    from unittest.mock import patch
    monkeypatch.setattr("cody.discovery.try_mdns_discovery", lambda timeout: None)
    
    # Mock DNS resolution: llama.local -> 192.168.1.132
    with patch("socket.gethostbyname", side_effect=lambda name: "192.168.1.132" if name == "llama.local" else "127.0.0.1"):
        mapping = {
            "http://localhost:9931/v1": LLMError("Failed to connect: refused"),
            "http://127.0.0.1:9931/v1": LLMError("Failed to connect: refused"),
            "http://localhost:8080/v1": LLMError("Failed to connect: refused"),
            "http://127.0.0.1:8080/v1": LLMError("Failed to connect: refused"),
            "http://192.168.1.132:9931/v1": ["discovered-model"],
        }
        
        class M:
            def __init__(self, base_url, timeout=2.0, connection_retries=3):
                self.base_url = base_url

            def list_models(self):
                value = mapping.get(self.base_url)
                if isinstance(value, Exception):
                    raise value
                return value

        monkeypatch.setattr("cody.discovery.LLMClient", M)
        
        # Mock subnet scan to return None (no server found)
        monkeypatch.setattr("cody.discovery.try_subnet_scan", lambda timeout: None)
        
        # Reverse DNS of the discovered IP resolves to the .local hostname.
        monkeypatch.setattr("cody.discovery.ip_to_hostname", lambda ip: "llama.local")

        result = discover_server()
        assert result is not None
        assert result.base_url == "http://llama.local:9931/v1"
        assert result.models == ["discovered-model"]


def test_discover_server_with_mdns(monkeypatch):
    """Test that discover_server can find servers via mDNS."""
    from unittest.mock import patch
    from cody.discovery import DiscoveryResult
    
    # Mock mDNS discovery to return a discovered server
    with patch("cody.discovery.try_mdns_discovery", return_value=DiscoveryResult(
        base_url="http://192.168.1.133.local:8080/v1",
        models=["mdns-model"]
    )):
        mapping = {
            "http://localhost:9931/v1": LLMError("Failed to connect: refused"),
            "http://127.0.0.1:9931/v1": LLMError("Failed to connect: refused"),
            "http://localhost:8080/v1": LLMError("Failed to connect: refused"),
            "http://127.0.0.1:8080/v1": LLMError("Failed to connect: refused"),
        }
        
        class M:
            def __init__(self, base_url, timeout=2.0, connection_retries=3):
                self.base_url = base_url

            def list_models(self):
                value = mapping.get(self.base_url)
                if isinstance(value, Exception):
                    raise value
                return value

        monkeypatch.setattr("cody.discovery.LLMClient", M)
        
        # Mock subnet scan to return None (no server found)
        monkeypatch.setattr("cody.discovery.try_subnet_scan", lambda timeout: None)
        
        result = discover_server()
        assert result is not None
        assert result.base_url == "http://192.168.1.133.local:8080/v1"
        assert result.models == ["mdns-model"]


def test_hostname_base_url_keeps_loopback():
    from cody.discovery import _hostname_base_url

    assert _hostname_base_url("http://127.0.0.1:9931/v1") == "http://127.0.0.1:9931/v1"
    assert _hostname_base_url("http://localhost:9931/v1") == "http://localhost:9931/v1"


def test_hostname_base_url_keeps_existing_hostname():
    from cody.discovery import _hostname_base_url

    assert _hostname_base_url("http://backup.local:8080/v1") == "http://backup.local:8080/v1"


def test_hostname_base_url_rewrites_ip(monkeypatch):
    from cody.discovery import _hostname_base_url

    monkeypatch.setattr("cody.discovery.ip_to_hostname", lambda ip: "llama.local")
    assert _hostname_base_url("http://192.168.1.132:9931/v1") == "http://llama.local:9931/v1"


def test_hostname_base_url_falls_back_to_ip(monkeypatch):
    from cody.discovery import _hostname_base_url

    # Reverse DNS returning the same IP is treated as a failure -> keep the IP.
    monkeypatch.setattr("cody.discovery.ip_to_hostname", lambda ip: ip)
    assert _hostname_base_url("http://192.168.1.132:9931/v1") == "http://192.168.1.132:9931/v1"


def test_hostname_base_url_brackets_ipv6(monkeypatch):
    from cody.discovery import _hostname_base_url

    monkeypatch.setattr("cody.discovery.ip_to_hostname", lambda ip: "2001:db8::5")
    assert _hostname_base_url("http://[2001:db8::1]:9931/v1") == "http://[2001:db8::5]:9931/v1"


# --- mDNS encoding/parsing (real packet bytes, no network) ---

def _encode_dns_name(name: str) -> bytes:
    from cody.discovery import _encode_dns_name as encode

    return encode(name)


def _dns_response(answers: list[tuple[str, int, bytes]]) -> bytes:
    """Build an mDNS response packet with the given (name, rtype, rdata) answers."""
    import struct

    out = bytearray()
    out += struct.pack(">HHHHHH", 0, 0x8400, 0, len(answers), 0, 0)
    for name, rtype, rdata in answers:
        out += _encode_dns_name(name)
        out += struct.pack(">HHHI", rtype, 1, 120, len(rdata))
        out += rdata
    return bytes(out)


def test_encode_dns_name_uses_length_prefixed_labels():
    # "_llamacpp" is 9 chars -> \x09; "_tcp" -> \x04; "local" -> \x05; root -> \x00.
    assert _encode_dns_name("_llamacpp._tcp.local.") == (
        b"\x09_llamacpp\x04_tcp\x05local\x00"
    )
    assert _encode_dns_name("") == b"\x00"


def test_build_mdns_query_ptr_for_service_type():
    import struct

    from cody.discovery import _build_mdns_query

    query = _build_mdns_query("_llamacpp._tcp.local.", 12)
    # txid(2) + flags(2) + qcount(2) + qname + qtype(2) + qclass(2)
    assert query[:6] == struct.pack(">HHH", 0, 0, 1)
    qname = b"\x09_llamacpp\x04_tcp\x05local\x00"
    assert query[6:6 + len(qname)] == qname
    assert query[6 + len(qname):] == struct.pack(">HH", 12, 1)


def test_read_dns_name_follows_compression_pointers():
    import struct

    from cody.discovery import _read_dns_name

    full = _encode_dns_name("llama._llamacpp._tcp.local.")
    # Packet: [full name][compression pointer back to offset 0]
    data = full + struct.pack(">H", 0xC000)
    name, end = _read_dns_name(data, len(full))
    assert name == "llama._llamacpp._tcp.local."
    assert end == len(full) + 2


def test_parse_mdns_response_parses_records():
    import struct

    from cody.discovery import _parse_mdns_response, _parse_srv_rdata

    srv_rdata = struct.pack(">HHH", 0, 0, 9931) + _encode_dns_name("llama.local.")
    response = _dns_response([("llama._llamacpp._tcp.local.", 33, srv_rdata)])

    records = _parse_mdns_response(response)
    assert len(records) == 1
    assert records[0]["name"] == "llama._llamacpp._tcp.local."
    assert records[0]["rtype"] == 33
    assert records[0]["ttl"] == 120

    priority, weight, port, target = _parse_srv_rdata(response, records[0]["rdata_offset"])
    assert (priority, weight, port) == (0, 0, 9931)
    assert target == "llama.local."


def test_parse_ptr_and_a_rdata():
    import socket as _socket

    from cody.discovery import _parse_a_rdata, _parse_ptr_rdata

    ptr_data = _encode_dns_name("llama._llamacpp._tcp.local.")
    # The rdata starts at offset 0 of this standalone packet.
    assert _parse_ptr_rdata(ptr_data, 0) == "llama._llamacpp._tcp.local."

    assert _parse_a_rdata(_socket.inet_aton("192.168.1.50")) == "192.168.1.50"
    assert _parse_a_rdata(b"") == ""


class FakeMDNSSocket:
    """UDP socket stand-in that serves canned PTR/SRV/A responses per phase."""

    def __init__(self, ptr_responses, srv_responses, a_responses):
        self.sent: list[bytes] = []
        self.queues = [list(ptr_responses), list(srv_responses), list(a_responses)]
        self.phase = 0

    def settimeout(self, _timeout):
        pass

    def sendto(self, data, _addr):
        self.sent.append(data)
        import struct

        qtype = struct.unpack(">H", data[-4:-2])[0]
        if qtype == 12:  # PTR
            self.phase = 0
        elif qtype == 33:  # SRV
            self.phase = 1
        elif qtype == 1:  # A
            self.phase = 2

    def recvfrom(self, _size):
        import socket as _socket

        if self.queues[self.phase]:
            return self.queues[self.phase].pop(0), ("192.168.1.50", 5353)
        raise _socket.timeout("no more responses")

    def close(self):
        pass


def test_try_mdns_discovery_full_flow(monkeypatch):
    import socket as _socket
    import struct

    import cody.discovery as discovery

    ptr = _dns_response([("_llamacpp._tcp.local.", 12, _encode_dns_name("llama._llamacpp._tcp.local."))])
    srv_rdata = struct.pack(">HHH", 0, 0, 9931) + _encode_dns_name("llama.local.")
    srv = _dns_response([("llama._llamacpp._tcp.local.", 33, srv_rdata)])
    a = _dns_response([("llama.local.", 1, _socket.inet_aton("192.168.1.50"))])

    fake = FakeMDNSSocket([ptr], [srv], [a])
    monkeypatch.setattr(discovery.socket, "socket", lambda *args, **kwargs: fake)

    probed: list[str] = []

    def fake_probe(candidates, timeout):
        probed.extend(candidates)
        if "http://192.168.1.50:9931/v1" in candidates:
            return discovery.DiscoveryResult(base_url="http://192.168.1.50:9931/v1", models=["mdns-model"])
        return None

    monkeypatch.setattr(discovery, "try_probing_candidates", fake_probe)

    result = discovery.try_mdns_discovery(0.1)
    assert result is not None
    assert result.base_url == "http://192.168.1.50:9931/v1"
    assert result.models == ["mdns-model"]
    # The SRV target rides along so the saved config gets the name, not the IP.
    assert result.hostname == "llama.local."
    # PTR -> SRV -> A queries were all sent.
    assert len(fake.sent) == 6 + 1 + 1


def test_discover_server_mdns_hostname_no_reverse_dns(monkeypatch):
    """The mDNS SRV target is saved verbatim — no reverse DNS needed."""
    import cody.discovery as discovery

    # Only the mDNS path succeeds, probing by IP as it always has.
    mdns_result = discovery.DiscoveryResult(
        base_url="http://192.168.1.50:9931/v1", models=["m"]
    )
    mdns_result.hostname = "llama.local"
    monkeypatch.setattr(discovery, "try_mdns_discovery", lambda timeout: mdns_result)

    # Reverse DNS failing must not matter — the SRV target is authoritative.
    monkeypatch.setattr(
        "socket.gethostbyaddr", lambda ip: (_ for _ in ()).throw(OSError("no PTR"))
    )

    result = discovery.discover_server()
    assert result is not None
    assert result.base_url == "http://llama.local:9931/v1"
    assert result.hostname == "llama.local"


def test_discover_server_local_dns_hostname_no_reverse_dns(monkeypatch):
    """A .local DNS discovery saves the resolved name even when reverse DNS
    fails — the exact reported bug (IP saved instead of hostname)."""
    import socket

    import cody.discovery as discovery

    # The .local name resolves via DNS; reverse DNS has no PTR record.
    monkeypatch.setattr(socket, "gethostbyname", lambda name: "192.168.1.132")
    monkeypatch.setattr("socket.gethostbyaddr", lambda ip: (_ for _ in ()).throw(OSError("no PTR")))

    # Only the hostname URL is reachable (the real probe order).
    class FakeClient:
        def __init__(self, base_url, timeout=None, connection_retries=0):
            self.base_url = base_url

        def list_models(self):
            if self.base_url == "http://llama.local:9931/v1":
                return ["dns-model"]
            return None

    monkeypatch.setattr(discovery, "LLMClient", FakeClient)

    result = discovery.discover_server()
    assert result is not None
    assert result.base_url == "http://llama.local:9931/v1"
    assert result.hostname == "llama.local"


def test_set_host_preserves_port_and_path():
    from cody.discovery import _set_host

    assert _set_host("http://192.168.1.5:9931/v1", "llama.local") == "http://llama.local:9931/v1"
    assert _set_host("https://192.168.1.5:8080/api/v1", "llama.local") == "https://llama.local:8080/api/v1"
    assert _set_host("http://192.168.1.5/v1", "llama.local") == "http://llama.local/v1"
    # IPv6 targets are bracketed.
    assert _set_host("http://192.168.1.5:9931/v1", "2001:db8::5") == "http://[2001:db8::5]:9931/v1"


def test_try_subnet_scan_scans_local_24(monkeypatch):
    import cody.discovery as discovery

    monkeypatch.setattr(
        discovery.socket, "gethostbyname_ex", lambda name: ("host", [], ["192.168.1.132"])
    )

    probed: list[str] = []

    def fake_probe(candidates, timeout):
        probed.extend(candidates)
        if "http://192.168.1.254:9931/v1" in candidates:
            return discovery.DiscoveryResult(base_url="http://192.168.1.254:9931/v1", models=["scan-model"])
        return None

    monkeypatch.setattr(discovery, "try_probing_candidates", fake_probe)

    result = discovery.try_subnet_scan(2.0)
    assert result is not None
    assert result.base_url == "http://192.168.1.254:9931/v1"
    # The whole /24 was scanned on port 9931 (254 hosts, network/broadcast excluded).
    assert len(probed) == 254
    assert all(url.endswith(":9931/v1") for url in probed)
    assert not any(url.startswith("http://127.") for url in probed)


def test_try_subnet_scan_skips_invalid_local_ips(monkeypatch):
    import cody.discovery as discovery

    monkeypatch.setattr(
        discovery.socket, "gethostbyname_ex", lambda name: ("host", [], ["not-an-ip", "192.168.1.132"])
    )

    probed: list[str] = []

    def fake_probe(candidates, timeout):
        probed.extend(candidates)
        return None

    monkeypatch.setattr(discovery, "try_probing_candidates", fake_probe)

    # The invalid address is skipped; the valid one still scans its /24.
    assert discovery.try_subnet_scan(2.0) is None
    assert len(probed) == 254
