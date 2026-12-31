"""
Cody - Automatic llama.cpp server discovery.

Supports:
- mDNS (Multicast DNS) service browsing
- DNS resolution for .local hostnames
- Subnet broadcast scanning
- Wildcard pattern expansion
"""
from __future__ import annotations

import ipaddress
import socket
import struct
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

from .llm import LLMClient, LLMError
from .config import normalize_base_url


# Default localhost candidates
DEFAULT_CANDIDATES = [
    "http://localhost:9931/v1",
    "http://127.0.0.1:9931/v1",
]

# Common .local hostnames to probe
LOCAL_HOSTNAMES = [
    "llama.local",
    "cody.local",
    "ai.local",
    "model.local",
    "llm.local",
    "ollama.local",
    "lmstudio.local",
    "vllm.local",
    "localai.local",
    "inference.local",
]

# mDNS service types to browse
MDNS_SERVICE_TYPES = [
    "_llamacpp._tcp.local.",
    "_openai._tcp.local.",
    "_ollama._tcp.local.",
    "_textgen._tcp.local.",
    "_vllm._tcp.local.",
    "_localai._tcp.local.",
]

# Default ports to probe
DEFAULT_PORTS = [9931]


@dataclass
class DiscoveryResult:
    base_url: str
    models: list[str]
    hostname: str | None = None  # advertised name when known (mDNS SRV / DNS)


def discover_server(configured_base_url: str | None = None, timeout: float = 2.0) -> DiscoveryResult | None:
    """Discover a running llama.cpp server, returning a hostname (not an IP).

    Probe order lives in ``_discover_server_raw``. The result's base_url host is
    rewritten from a bare IP to a reverse-DNS hostname when possible so saved
    config stays readable and mDNS-friendly (e.g. http://llama.local:9931/v1).
    """
    result = _discover_server_raw(configured_base_url, timeout)
    if result is None:
        return None
    base_url = result.base_url
    if result.hostname:
        # The discovery path already knows the advertised hostname (mDNS SRV
        # target / DNS-resolved name) — use it directly, no reverse DNS.
        base_url = _set_host(base_url, result.hostname)
    else:
        base_url = _hostname_base_url(base_url)
    return DiscoveryResult(base_url=base_url, models=result.models, hostname=result.hostname)


def _discover_server_raw(configured_base_url: str | None = None, timeout: float = 2.0) -> DiscoveryResult | None:
    """
    Discover a running llama.cpp server on the local network.
    
    Tries in order:
    1. Default localhost candidates
    2. Configured base URL
    3. mDNS service browsing
    4. DNS resolution for .local hostnames
    5. Subnet broadcast scanning
    6. Wildcard pattern expansion
    
    Args:
        configured_base_url: Optional explicit base URL to try first
        timeout: Timeout for each probe attempt
    
    Returns:
        DiscoveryResult with base_url and models, or None if no server found
    """
    # Try default candidates first
    found = try_probing_candidates(DEFAULT_CANDIDATES, timeout)
    if found:
        return found
    
    # Try configured URL
    if configured_base_url:
        found = try_probing_candidates([configured_base_url], timeout)
        if found:
            return found
    
    # Try mDNS service browsing
    found = try_mdns_discovery(timeout)
    if found:
        return found
    
    # Try DNS resolution for .local hostnames
    found = try_resolve_local_hostnames(timeout)
    if found:
        return found
    
    # Try subnet broadcast scanning
    found = try_subnet_scan(timeout)
    if found:
        return found
    
    return None


def try_probing_candidates(candidates: list[str], timeout: float) -> DiscoveryResult | None:
    """Try probing a list of candidate URLs."""
    for base_url in candidates:
        try:
            client = LLMClient(base_url=base_url, timeout=timeout, connection_retries=0)
            models = client.list_models()
            if not models:
                # Reachable but no models listed: treat as a failed probe.
                continue
            return DiscoveryResult(base_url=base_url, models=models)
        except Exception:
            continue
    return None


# DNS record types used by mDNS service discovery.
_QTYPE_A = 1
_QTYPE_PTR = 12
_QTYPE_SRV = 33


def try_mdns_discovery(timeout: float) -> DiscoveryResult | None:
    """
    Discover LLM servers via mDNS service browsing.

    Sends PTR queries for the known service types, then SRV queries for the
    discovered instances, then A queries for the SRV targets. Pure stdlib
    implementation - no external dependencies.
    """
    try:
        # Multicast DNS address
        multicast_addr = socket.inet_aton("224.0.1.33")
        mdns_port = 5353

        # Create UDP socket for mDNS
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.settimeout(timeout)

            # Phase 1: PTR queries for each service type.
            for service_type in MDNS_SERVICE_TYPES:
                try:
                    sock.sendto(_build_mdns_query(service_type, _QTYPE_PTR), (multicast_addr, mdns_port))
                except OSError:
                    continue

            instances: list[str] = []
            for response in _collect_mdns_responses(sock):
                for record in _parse_mdns_response(response):
                    if record["rtype"] != _QTYPE_PTR:
                        continue
                    target = _parse_ptr_rdata(response, record["rdata_offset"])
                    if target and target not in instances:
                        instances.append(target)

            # Phase 2: SRV queries for each discovered instance.
            services: list[tuple[str, int]] = []  # (target, port)
            for instance in instances[:5]:
                try:
                    sock.sendto(_build_mdns_query(instance, _QTYPE_SRV), (multicast_addr, mdns_port))
                except OSError:
                    continue
            for response in _collect_mdns_responses(sock):
                for record in _parse_mdns_response(response):
                    if record["rtype"] != _QTYPE_SRV:
                        continue
                    _priority, _weight, port, target = _parse_srv_rdata(response, record["rdata_offset"])
                    if port and target and (target, port) not in services:
                        services.append((target, port))

            # Phase 3: resolve SRV targets to IPs (A queries for hostnames).
            hostnames = [t for t, _port in services if not _is_ip_literal(t)]
            for hostname in hostnames:
                try:
                    sock.sendto(_build_mdns_query(hostname, _QTYPE_A), (multicast_addr, mdns_port))
                except OSError:
                    continue
            ips_by_hostname: dict[str, list[str]] = {}
            for response in _collect_mdns_responses(sock):
                for record in _parse_mdns_response(response):
                    if record["rtype"] != _QTYPE_A:
                        continue
                    ip = _parse_a_rdata(record["rdata"])
                    if not ip:
                        continue
                    for hostname in hostnames:
                        if _same_dns_name(record["name"], hostname):
                            ips_by_hostname.setdefault(hostname, []).append(ip)

            # Probe every discovered service. Probing goes by IP (mDNS names
            # don't resolve system-wide), but the SRV target — the real
            # hostname — rides along on the result so the saved config gets
            # the name instead of a bare IP.
            for target, port in services:
                if _is_ip_literal(target):
                    found = try_probing_candidates([f"http://{target}:{port}/v1"], timeout)
                else:
                    found = None
                    for ip in ips_by_hostname.get(target, []):
                        found = try_probing_candidates([f"http://{ip}:{port}/v1"], timeout)
                        if found:
                            break
                if found:
                    found.hostname = target
                    return found
            return None
        finally:
            sock.close()

    except Exception:
        return None


def _collect_mdns_responses(sock: socket.socket, max_responses: int = 8) -> list[bytes]:
    """Receive mDNS responses until the socket times out or the cap is hit."""
    responses: list[bytes] = []
    while len(responses) < max_responses:
        try:
            data, _addr = sock.recvfrom(65535)
        except (socket.timeout, OSError):
            break
        responses.append(data)
    return responses


def _encode_dns_name(name: str) -> bytes:
    """Encode a DNS name as length-prefixed labels (e.g. ``_llamacpp._tcp.local.``)."""
    name = name.strip().rstrip(".")
    if not name:
        return b"\x00"
    out = bytearray()
    for label in name.split("."):
        raw = label.encode("utf-8")
        if not raw or len(raw) > 63:
            raise ValueError(f"invalid DNS label: {label!r}")
        out.append(len(raw))
        out.extend(raw)
    out.append(0)
    return bytes(out)


def _read_dns_name(data: bytes, offset: int) -> tuple[str, int]:
    """Read a DNS name at ``offset``, following compression pointers.

    Returns the decoded name and the offset just past the name as it appears
    in ``data`` (after the first pointer or the terminating zero label).
    """
    labels: list[str] = []
    end = offset
    jumped = False
    root = False
    hops = 0
    while True:
        if offset >= len(data):
            raise ValueError("truncated DNS name")
        length = data[offset]
        if length & 0xC0:
            # Compression pointer: the name continues elsewhere.
            if offset + 2 > len(data):
                raise ValueError("truncated DNS pointer")
            if not jumped:
                end = offset + 2
            pointer = ((length & 0x3F) << 8) | data[offset + 1]
            offset = pointer
            jumped = True
            hops += 1
            if hops > 16:
                raise ValueError("too many DNS compression pointers")
            continue
        offset += 1
        if length == 0:
            if not jumped:
                end = offset
            # A zero-length label is the DNS root: keep the trailing dot.
            root = True
            break
        if offset + length > len(data):
            raise ValueError("truncated DNS label")
        labels.append(data[offset:offset + length].decode("utf-8", "replace"))
        offset += length
    name = ".".join(labels)
    if root:
        name += "."
    return name, end


def _build_mdns_query(name: str, qtype: int) -> bytes:
    """Build an mDNS query packet for ``name`` with record type ``qtype``."""
    # mDNS query format:
    # - Transaction ID (2 bytes, ignored by mDNS)
    # - Flags (2 bytes) - standard query, no recursion
    # - Question count (2 bytes)
    # - Question name (length-prefixed labels, zero-terminated)
    # - Question type (2 bytes) and class (2 bytes, IN)
    txid = struct.pack(">H", 0)
    flags = struct.pack(">H", 0x0000)
    qcount = struct.pack(">H", 1)
    qname = _encode_dns_name(name)
    qtype_b = struct.pack(">H", qtype)
    qclass = struct.pack(">H", 1)  # IN
    return txid + flags + qcount + qname + qtype_b + qclass


def _parse_mdns_response(data: bytes) -> list[dict]:
    """Parse an mDNS response into resource records.

    Each record is a dict with ``name`` (decoded, decompressed), ``rtype``,
    ``rclass``, ``ttl`` and raw ``rdata`` bytes.
    """
    records: list[dict] = []
    try:
        if len(data) < 12:
            return records
        qdcount, ancount, _nscount, _arcount = struct.unpack(">HHHH", data[4:12])
        offset = 12
        for _ in range(qdcount):
            _name, offset = _read_dns_name(data, offset)
            offset += 4  # qtype + qclass
        for _ in range(ancount):
            name, offset = _read_dns_name(data, offset)
            if offset + 10 > len(data):
                break
            rtype, rclass, ttl, rdlength = struct.unpack(">HHHI", data[offset:offset + 10])
            offset += 10
            if offset + rdlength > len(data):
                break
            rdata_offset = offset
            rdata = data[offset:offset + rdlength]
            offset += rdlength
            records.append({
                "name": name,
                "rtype": rtype,
                "rclass": rclass,
                "ttl": ttl,
                "rdata": rdata,
                "rdata_offset": rdata_offset,
            })
    except Exception:
        return records
    return records


def _parse_ptr_rdata(data: bytes, rdata_offset: int) -> str:
    """Decode a PTR record's rdata into the target name."""
    try:
        target, _ = _read_dns_name(data, rdata_offset)
        return target
    except Exception:
        return ""


def _parse_srv_rdata(data: bytes, rdata_offset: int) -> tuple[int, int, int, str]:
    """Decode an SRV record's rdata into (priority, weight, port, target)."""
    try:
        if rdata_offset + 6 > len(data):
            return 0, 0, 0, ""
        priority, weight, port = struct.unpack(">HHH", data[rdata_offset:rdata_offset + 6])
        target, _ = _read_dns_name(data, rdata_offset + 6)
        return priority, weight, port, target
    except Exception:
        return 0, 0, 0, ""


def _parse_a_rdata(rdata: bytes) -> str:
    """Decode an A record's rdata into a dotted-quad IP."""
    try:
        if len(rdata) == 4:
            return socket.inet_ntoa(rdata)
    except Exception:
        pass
    return ""


def _is_ip_literal(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


def _same_dns_name(a: str, b: str) -> bool:
    return a.strip().lower().rstrip(".") == b.strip().lower().rstrip(".")


def try_resolve_local_hostnames(timeout: float) -> DiscoveryResult | None:
    """
    Resolve .local hostnames via DNS and probe them.

    Probes by hostname first (it just resolved via DNS, so the name is
    reachable on this system); falls back to the resolved IP if the name
    probe fails. Either way the resolved hostname rides along on the result.
    """
    for hostname in LOCAL_HOSTNAMES:
        try:
            # Resolve hostname via DNS
            ip = socket.gethostbyname(hostname)

            # Probe by hostname first: the name resolves on this system, and
            # it's what we want in the saved config.
            found = try_probing_candidates([f"http://{hostname}:9931/v1"], timeout)
            if not found:
                # Fall back to the resolved IP.
                found = try_probing_candidates([f"http://{ip}:9931/v1"], timeout)
            if found:
                found.hostname = hostname
                return found

        except socket.gaierror:
            # Hostname not found
            continue
        except Exception:
            continue

    return None


def ip_to_hostname(ip: str) -> str:
    """
    Resolve an IP address to a .local hostname.
    
    Uses socket to resolve the IP, then constructs a .local hostname.
    Falls back to the original IP if resolution fails.
    """
    # Bound the lookup so a slow/unreachable resolver can't stall discovery.
    old_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(1.0)
    try:
        # Reverse DNS lookup
        hostname = socket.gethostbyaddr(ip)[0]
    except (socket.herror, socket.gaierror, OSError):
        # Reverse DNS failed or timed out; keep the IP.
        return ip
    finally:
        socket.setdefaulttimeout(old_timeout)

    # Normalize so we never produce "foo.local.local".
    if hostname.endswith(".local"):
        hostname = hostname[: -len(".local")]
    return f"{hostname}.local"


def _hostname_base_url(base_url: str) -> str:
    """Rewrite a bare-IP host in base_url to a hostname via reverse DNS.

    Loopback addresses and hosts that already look like names are left
    unchanged. If reverse DNS fails or is too slow, the original IP is kept so
    discovery never stalls.
    """
    try:
        parts = urlsplit(base_url)
    except ValueError:
        return base_url

    host = parts.hostname
    if not host:
        return base_url

    # Only rewrite actual IP literals; leave hostnames (and loopback) as-is.
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return base_url
    if ip.is_loopback:
        return base_url

    hostname = ip_to_hostname(host)
    if hostname == host:
        return base_url  # reverse DNS failed; keep the IP

    return _set_host(base_url, hostname)


def _set_host(base_url: str, host: str) -> str:
    """Replace the host of base_url with ``host``, preserving port/path.

    IPv6 literals are bracketed; a malformed URL is returned unchanged.
    """
    try:
        parts = urlsplit(base_url)
    except ValueError:
        return base_url
    netloc = f"[{host}]" if ":" in host else host
    if parts.port is not None:
        netloc += f":{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def try_subnet_scan(timeout: float) -> DiscoveryResult | None:
    """
    Scan the local /24 subnet for open ports.

    Gets the local network interface addresses, computes the /24 network for
    each, and probes every host on the default ports.
    """
    try:
        # Get local IP addresses
        _hostname, _aliases, local_ips = socket.gethostbyname_ex(socket.gethostname())

        if not local_ips:
            return None

        # Connection-refused fails fast on a LAN; a short per-host timeout
        # keeps a full /24 scan from stalling for minutes on filtered hosts.
        scan_timeout = min(timeout, 0.5)

        for ip in local_ips:
            try:
                network = ipaddress.ip_network(f"{ip}/24", strict=False)
            except ValueError:
                continue

            # Scan the subnet (hosts() excludes network and broadcast).
            for host in network.hosts():
                scan_ip = str(host)
                if scan_ip.startswith("127."):
                    continue

                # Try to probe
                for port in DEFAULT_PORTS:
                    url = f"http://{scan_ip}:{port}/v1"
                    found = try_probing_candidates([url], timeout=scan_timeout)
                    if found:
                        return found

        return None

    except Exception:
        return None


def is_unreachable_error(err: Exception) -> bool:
    """Check if an error indicates the server is unreachable.

    Only transport-level failures count (connection refused, timeouts, DNS
    failures, no route). An HTTP response - even 4xx/5xx - proves the server
    is reachable, so those errors are not treated as unreachable.
    """
    if isinstance(err, LLMError):
        msg = str(err).lower()
        patterns = [
            "failed to connect",
            "timed out",
            "timeout",
            "connection refused",
            "connection reset",
            "connection lost",
            "name or service not known",
            "temporary failure in name resolution",
            "network is unreachable",
            "no route to host",
        ]
        return any(p in msg for p in patterns)
    return False
