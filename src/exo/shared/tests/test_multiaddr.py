"""Tests for exo.shared.types.multiaddr.Multiaddr.

Covers the fix for https://github.com/exo-explore/exo/issues/2644:
- dns/dns4/dns6 addresses must work end-to-end (address_type, ip_address, serialization).
- Out-of-range IPv4 octets (>255) must be rejected at validation.
- Out-of-range ports (>65535) must be rejected at validation.
- Existing ip4/ip6 behavior is preserved.
"""

import pytest
from pydantic import ValidationError

from exo.shared.types.multiaddr import Multiaddr


# ---------------------------------------------------------------------------
# Construction: valid addresses
# ---------------------------------------------------------------------------

class TestValidConstruction:
    def test_ip4_basic(self):
        m = Multiaddr(address="/ip4/127.0.0.1/tcp/4001")
        assert m.address_type == "ip4"
        assert m.ip_address == "127.0.0.1"
        assert m.ipv4_address == "127.0.0.1"
        assert m.port == 4001
        assert str(m) == "/ip4/127.0.0.1/tcp/4001"

    def test_ip4_no_port(self):
        m = Multiaddr(address="/ip4/10.0.0.1")
        assert m.address_type == "ip4"
        assert m.ip_address == "10.0.0.1"
        with pytest.raises(ValueError):
            _ = m.port

    def test_ip4_with_p2p(self):
        m = Multiaddr(address="/ip4/192.168.1.1/tcp/8080/p2p/abc123")
        assert m.address_type == "ip4"
        assert m.ip_address == "192.168.1.1"
        assert m.port == 8080

    def test_ip6_basic(self):
        m = Multiaddr(address="/ip6/::1/tcp/4001")
        assert m.address_type == "ip6"
        assert m.ip_address == "::1"
        assert m.ipv6_address == "::1"
        assert m.port == 4001

    def test_ip6_full(self):
        m = Multiaddr(address="/ip6/2001:db8::1/tcp/52415")
        assert m.address_type == "ip6"
        assert m.port == 52415

    def test_dns_basic(self):
        """Regression: /dns/example.com/tcp/443 must work end-to-end (issue #2644)."""
        m = Multiaddr(address="/dns/example.com/tcp/443")
        assert m.address_type == "dns"
        assert m.ip_address == "example.com"
        assert m.port == 443

    def test_dns4(self):
        m = Multiaddr(address="/dns4/node1.cluster.local/tcp/4001")
        assert m.address_type == "dns4"
        assert m.ip_address == "node1.cluster.local"
        assert m.port == 4001

    def test_dns6(self):
        m = Multiaddr(address="/dns6/node1.cluster.local/tcp/4001")
        assert m.address_type == "dns6"
        assert m.ip_address == "node1.cluster.local"

    def test_port_zero(self):
        m = Multiaddr(address="/ip4/127.0.0.1/tcp/0")
        assert m.port == 0

    def test_port_max(self):
        m = Multiaddr(address="/ip4/127.0.0.1/tcp/65535")
        assert m.port == 65535


# ---------------------------------------------------------------------------
# Construction: invalid addresses must be rejected
# ---------------------------------------------------------------------------

class TestInvalidConstruction:
    def test_ipv4_octet_above_255(self):
        """Regression: /ip4/999.999.999.999/tcp/99999 must be rejected (issue #2644)."""
        with pytest.raises(ValidationError):
            Multiaddr(address="/ip4/999.999.999.999/tcp/99999")

    def test_ipv4_single_octet_above_255(self):
        with pytest.raises(ValidationError):
            Multiaddr(address="/ip4/256.0.0.1/tcp/4001")

    def test_ipv4_octet_300(self):
        with pytest.raises(ValidationError):
            Multiaddr(address="/ip4/10.300.0.1/tcp/4001")

    def test_port_above_65535(self):
        """Regression: port 99999 must be rejected (issue #2644)."""
        with pytest.raises(ValidationError):
            Multiaddr(address="/ip4/127.0.0.1/tcp/99999")

    def test_port_65536(self):
        with pytest.raises(ValidationError):
            Multiaddr(address="/ip4/127.0.0.1/tcp/65536")

    def test_garbage_format(self):
        with pytest.raises(ValidationError):
            Multiaddr(address="not-a-multiaddr")

    def test_missing_leading_slash(self):
        with pytest.raises(ValidationError):
            Multiaddr(address="ip4/127.0.0.1/tcp/4001")

    def test_unknown_protocol(self):
        with pytest.raises(ValidationError):
            Multiaddr(address="/ip7/127.0.0.1/tcp/4001")

    def test_dns_empty_host(self):
        with pytest.raises(ValidationError):
            Multiaddr(address="/dns//tcp/443")

    def test_ipv6_garbage(self):
        with pytest.raises(ValidationError):
            Multiaddr(address="/ip6/not-an-ipv6/tcp/4001")


# ---------------------------------------------------------------------------
# Serialization: dns multiaddrs must serialize cleanly
# ---------------------------------------------------------------------------

class TestSerialization:
    def test_dns_model_dump_json(self):
        """Regression: model_dump_json on dns multiaddr must not raise (issue #2644)."""
        m = Multiaddr(address="/dns/example.com/tcp/443")
        blob = m.model_dump_json()
        assert "example.com" in blob
        assert "dns" in blob
        assert "443" in blob

    def test_dns_model_dump(self):
        m = Multiaddr(address="/dns/example.com/tcp/443")
        d = m.model_dump()
        assert d["address"] == "/dns/example.com/tcp/443"
        assert d["address_type"] == "dns"
        assert d["ip_address"] == "example.com"
        assert d["port"] == 443

    def test_ip4_model_dump(self):
        m = Multiaddr(address="/ip4/127.0.0.1/tcp/4001")
        d = m.model_dump()
        assert d["address_type"] == "ip4"
        assert d["ip_address"] == "127.0.0.1"
        assert d["port"] == 4001

    def test_roundtrip(self):
        m1 = Multiaddr(address="/ip4/10.0.0.1/tcp/52415")
        m2 = Multiaddr.model_validate_json(m1.model_dump_json())
        assert m1 == m2


# ---------------------------------------------------------------------------
# Backward compatibility: ipv4_address / ipv6_address raise on wrong type
# ---------------------------------------------------------------------------

class TestBackwardCompat:
    def test_ipv4_address_raises_for_ip6(self):
        m = Multiaddr(address="/ip6/::1/tcp/4001")
        with pytest.raises(ValueError):
            _ = m.ipv4_address

    def test_ipv6_address_raises_for_ip4(self):
        m = Multiaddr(address="/ip4/127.0.0.1/tcp/4001")
        with pytest.raises(ValueError):
            _ = m.ipv6_address

    def test_ipv4_address_raises_for_dns(self):
        m = Multiaddr(address="/dns/example.com/tcp/443")
        with pytest.raises(ValueError):
            _ = m.ipv4_address
