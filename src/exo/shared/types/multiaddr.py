import re
import ipaddress
from typing import ClassVar, Optional
from pydantic import BaseModel, ConfigDict, computed_field, field_validator, PrivateAttr


class Multiaddr(BaseModel):
    """Multiaddress representation (e.g. /ip4/127.0.0.1/tcp/4001).

    Supports ip4, ip6, dns, dns4, and dns6 protocols. Validates IP addresses
    via the ipaddress module and rejects out-of-range ports (>65535) and
    malformed IPs at construction time.
    """

    model_config = ConfigDict(frozen=True)
    address: str

    # Parsed components, populated in model_post_init after validation.
    _protocol: str = PrivateAttr()
    _host: str = PrivateAttr()
    _port_value: Optional[int] = PrivateAttr(default=None)
    _p2p_id: Optional[str] = PrivateAttr(default=None)

    # Single regex captures protocol, host, optional port, optional p2p id.
    # Host is captured as [^/]+; dns hostnames are further constrained below.
    PATTERN: ClassVar[re.Pattern] = re.compile(
        r"^/(ip4|ip6|dns4|dns6|dns)/([^/]+)"
        r"(?:/tcp/(\d{1,5}))?"
        r"(?:/p2p/([A-Za-z0-9]+))?$"
    )
    DNS_HOST: ClassVar[re.Pattern] = re.compile(r"^[a-zA-Z0-9]([a-zA-Z0-9.-]*[a-zA-Z0-9])?$")

    @field_validator("address")
    @classmethod
    def validate_format(cls, v: str) -> str:
        m = cls.PATTERN.match(v)
        if not m:
            raise ValueError(
                f"Invalid multiaddr format: {v}. "
                "Expected format like /ip4/127.0.0.1/tcp/4001 or /dns/example.com/tcp/443"
            )
        protocol, host, port_str, _p2p = m.groups()

        # Host validation by protocol.
        if protocol == "ip4":
            try:
                ipaddress.IPv4Address(host)
            except (ipaddress.AddressValueError, ValueError) as e:
                raise ValueError(
                    f"Invalid multiaddr format: {v}. "
                    f"IPv4 address out of range or malformed: {host}"
                ) from e
        elif protocol == "ip6":
            # Strip surrounding brackets if present (e.g. /ip6/[::1]/tcp/4001).
            bare = host.strip("[]")
            try:
                ipaddress.IPv6Address(bare)
            except (ipaddress.AddressValueError, ValueError) as e:
                raise ValueError(
                    f"Invalid multiaddr format: {v}. "
                    f"IPv6 address malformed: {host}"
                ) from e
        else:  # dns / dns4 / dns6
            if not cls.DNS_HOST.match(host):
                raise ValueError(
                    f"Invalid multiaddr format: {v}. "
                    f"DNS hostname malformed: {host}"
                )

        # Port range validation (regex allows up to 99999).
        if port_str is not None:
            port = int(port_str)
            if port > 65535:
                raise ValueError(
                    f"Invalid multiaddr format: {v}. "
                    f"Port out of range: {port} (must be 0-65535)"
                )

        return v

    def model_post_init(self, __context) -> None:
        m = self.PATTERN.match(self.address)
        assert m is not None  # validator already passed
        self._protocol = m.group(1)
        self._host = m.group(2)
        port_str = m.group(3)
        self._port_value = int(port_str) if port_str is not None else None
        self._p2p_id = m.group(4)

    @computed_field
    @property
    def address_type(self) -> str:
        """Protocol component: one of 'ip4', 'ip6', 'dns', 'dns4', 'dns6'."""
        return self._protocol

    @property
    def ipv4_address(self) -> str:
        if self._protocol != "ip4":
            raise ValueError(
                f"Invalid multiaddr format: {self.address}. "
                "Expected format like /ip4/127.0.0.1/tcp/4001"
            )
        return self._host

    @property
    def ipv6_address(self) -> str:
        if self._protocol != "ip6":
            raise ValueError(
                f"Invalid multiaddr format: {self.address}. "
                "Expected format like /ip6/::1/tcp/4001"
            )
        return self._host.strip("[]")

    @computed_field
    @property
    def ip_address(self) -> str:
        """Host component: IP string for ip4/ip6, hostname for dns/dns4/dns6."""
        return self._host

    @computed_field
    @property
    def port(self) -> int:
        if self._port_value is None:
            raise ValueError(
                f"Invalid multiaddr format: {self.address}. "
                "Expected format like /ip4/127.0.0.1/tcp/4001"
            )
        return self._port_value

    def __str__(self) -> str:
        return self.address
