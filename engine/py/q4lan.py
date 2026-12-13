"""q4lan.py: paddock on the local network, for a phone or a tablet on the same Wi-Fi.

The GUI is served over HTTPS on a second port (default 8443) that admits only known devices. A device is known
in one of two ways:

- a key pair made by its browser (nothing to install). A one-time link pairs it: the page generates an ECDSA
  P-256 key pair with WebCrypto, keeps the private key in the browser (IndexedDB, created non-extractable, so not
  even the page can read it out) and hands paddock only the public key. On each visit paddock sends a random
  challenge, the browser signs it, and a valid signature opens a session (an HttpOnly cookie for a day). The
  server certificate comes from paddock's own authority, so the browser warns once ("connection not private").
- a client certificate signed by paddock's authority, in a configuration profile (.mobileconfig) that also makes
  the device trust the PC: no warning, but something to install.

Revoking a device here shuts it out at once.

Everything lives in ~/.paddock/lan: ca.pem/ca.key (the authority), server.pem/server.key (renewed when the PC's
addresses change), lan.json (on/off, port, devices). Private keys of the devices are never kept: they exist only
inside the profile that was handed over.

    python q4lan.py pair "iPhone"                                 # a one-time pairing link (15 minutes)
    python q4lan.py device "iPhone di Simone" OUT.mobileconfig    # a new device's profile, with a certificate
    python q4lan.py list                                          # devices
    python q4lan.py revoke ID"""
import base64
import datetime
import hashlib
import ipaddress
import json
import os
import plistlib
import secrets
import socket
import ssl
import sys
import threading
import time
import uuid

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from cryptography.hazmat.primitives.serialization import pkcs12
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

DEFAULT_DIR = os.path.join(os.path.expanduser("~"), ".paddock", "lan")
DEFAULT_PORT = 8443
SERVER_DAYS = 390          # Apple accepts TLS server certificates of at most 398 days
DEVICE_DAYS = 825
PAIR_MINUTES = 15
SESSION_HOURS = 24


def _now():
    return datetime.datetime.now(datetime.timezone.utc)


def _key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _write(path, data, private=False):
    with open(path, "wb") as f:
        f.write(data)
    if private and os.name != "nt":
        os.chmod(path, 0o600)


def route_ip():
    """The address the PC uses to reach the network (the one of its default route), or None."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.0.2.1", 9))           # no packet is sent: this only picks the route
        ip = s.getsockname()[0]
        s.close()
        return ip if ipaddress.ip_address(ip).is_private else None
    except OSError:
        return None


def local_ips():
    """The PC's IPv4 addresses on its networks (not loopback, not link-local, not virtual adapters' NAT)."""
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:                                    # the address of the default route
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.0.2.1", 9))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    out = []
    for ip in ips:
        a = ipaddress.ip_address(ip)
        if a.is_loopback or a.is_link_local or not a.is_private:
            continue
        out.append(ip)
    return sorted(out, key=lambda ip: (not ip.startswith("192.168."), ip))


def extra_hosts():
    """Other names and addresses the LAN port is reached at, from PADDOCK_LAN_HOSTS (comma separated): for
    example those of a Tailscale network that forwards the port (tailscale serve --tcp). Returns (names, ips)."""
    names, ips = [], []
    for h in (os.environ.get("PADDOCK_LAN_HOSTS") or "").split(","):
        h = h.strip()
        if not h:
            continue
        try:
            ips.append(str(ipaddress.ip_address(h)))
        except ValueError:
            names.append(h.lower())
    return names, ips


class Lan:
    def __init__(self, folder=DEFAULT_DIR):
        self.dir = folder
        os.makedirs(folder, exist_ok=True)
        self.conf_path = os.path.join(folder, "lan.json")
        self.lock = threading.Lock()
        self.conf, self._mtime = {}, None
        self._load()
        self.httpd = None
        self.error = None
        self.seen = {}                  # device id -> last request time (written to disk now and then)
        self.challenges = {}            # nonce -> expiry: each one signs in once, within a minute
        self.sessions = {}              # cookie value -> (device id, expiry)

    # ---- settings ----
    def _load(self):
        try:
            st = os.stat(self.conf_path)     # a write by another process replaces the file: new id, new time
            m = (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            m = None
        if m is not None and m == self._mtime:
            return
        try:
            with open(self.conf_path, encoding="utf-8") as f:
                self.conf = json.load(f)
        except (OSError, ValueError):
            self.conf = {}
        self.conf.setdefault("enabled", False)
        self.conf.setdefault("port", DEFAULT_PORT)
        self.conf.setdefault("devices", [])
        self.conf.setdefault("pairings", [])
        self._mtime = m

    def _save(self):
        tmp = self.conf_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.conf, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.conf_path)
        st = os.stat(self.conf_path)
        self._mtime = (st.st_mtime_ns, st.st_size, st.st_ino)

    # ---- the certificate authority ----
    def ca(self):
        cp, kp = os.path.join(self.dir, "ca.pem"), os.path.join(self.dir, "ca.key")
        if os.path.exists(cp) and os.path.exists(kp):
            with open(cp, "rb") as f:
                cert = x509.load_pem_x509_certificate(f.read())
            with open(kp, "rb") as f:
                key = serialization.load_pem_private_key(f.read(), None)
            return cert, key
        key = _key()
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "paddock (%s)" % socket.gethostname()),
                          x509.NameAttribute(NameOID.ORGANIZATION_NAME, "paddock")])
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                .serial_number(x509.random_serial_number())
                .not_valid_before(_now() - datetime.timedelta(days=1))
                .not_valid_after(_now() + datetime.timedelta(days=3650))
                .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
                .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                             content_commitment=False, key_encipherment=False, data_encipherment=False,
                                             key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
                .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
                .sign(key, hashes.SHA256()))
        _write(kp, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                     serialization.NoEncryption()), private=True)
        _write(cp, cert.public_bytes(serialization.Encoding.PEM))
        return cert, key

    def _server_cert(self):
        """server.pem for the PC's current addresses and names; made again when they change or it nears its end."""
        cp, kp = os.path.join(self.dir, "server.pem"), os.path.join(self.dir, "server.key")
        host = socket.gethostname()
        xn, xi = extra_hosts()
        names = sorted({host, host.lower() + ".local", "localhost"} | set(xn))
        ips = sorted(set(local_ips()) | {"127.0.0.1"} | set(xi))
        if os.path.exists(cp) and os.path.exists(kp):
            with open(cp, "rb") as f:
                cert = x509.load_pem_x509_certificate(f.read())
            san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            have = sorted(str(i) for i in san.get_values_for_type(x509.IPAddress))
            hn = sorted(san.get_values_for_type(x509.DNSName))
            if have == ips and hn == names and cert.not_valid_after_utc - _now() > datetime.timedelta(days=30):
                return cp, kp
        ca_cert, ca_key = self.ca()
        key = _key()
        cert = (x509.CertificateBuilder()
                .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host)]))
                .issuer_name(ca_cert.subject).public_key(key.public_key())
                .serial_number(x509.random_serial_number())
                .not_valid_before(_now() - datetime.timedelta(days=1))
                .not_valid_after(_now() + datetime.timedelta(days=SERVER_DAYS))
                .add_extension(x509.SubjectAlternativeName([x509.DNSName(n) for n in names] +
                                                           [x509.IPAddress(ipaddress.ip_address(i)) for i in ips]), critical=False)
                .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
                .sign(ca_key, hashes.SHA256()))
        _write(kp, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                     serialization.NoEncryption()), private=True)
        _write(cp, cert.public_bytes(serialization.Encoding.PEM) +
               ca_cert.public_bytes(serialization.Encoding.PEM))
        return cp, kp

    def ssl_context(self):
        cp, kp = self._server_cert()
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(cp, kp)
        # a certificate, if presented, must come from paddock's authority; without one the connection is still made,
        # but the server answers only with a page that explains how to get in (Chrome and the other iOS browsers
        # cannot present the certificates of a profile: only Safari can)
        ctx.verify_mode = ssl.CERT_OPTIONAL
        ctx.load_verify_locations(os.path.join(self.dir, "ca.pem"))
        return ctx

    # ---- devices ----
    def add_device(self, name):
        """A new device: returns (its id, a .mobileconfig with paddock's authority and the device's identity)."""
        name = (name or "dispositivo").strip()[:60]
        ca_cert, ca_key = self.ca()
        key = _key()
        serial = x509.random_serial_number()
        cert = (x509.CertificateBuilder()
                .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name),
                                         x509.NameAttribute(NameOID.ORGANIZATION_NAME, "paddock")]))
                .issuer_name(ca_cert.subject).public_key(key.public_key()).serial_number(serial)
                .not_valid_before(_now() - datetime.timedelta(days=1))
                .not_valid_after(_now() + datetime.timedelta(days=DEVICE_DAYS))
                .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]), critical=False)
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
                .sign(ca_key, hashes.SHA256()))
        pw = secrets.token_urlsafe(18)
        # the legacy PKCS#12 encryption (3DES, SHA-1 MAC): the one every iOS version reads
        enc = (serialization.PrivateFormat.PKCS12.encryption_builder().kdf_rounds(50000)
               .key_cert_algorithm(pkcs12.PBES.PBESv1SHA1And3KeyTripleDESCBC).hmac_hash(hashes.SHA1())
               .build(pw.encode()))
        p12 = pkcs12.serialize_key_and_certificates(name.encode(), key, cert, [ca_cert], enc)
        did = uuid.uuid4().hex[:10]
        u = lambda: str(uuid.uuid4()).upper()       # noqa: E731
        profile = {
            "PayloadType": "Configuration", "PayloadVersion": 1, "PayloadUUID": u(),
            "PayloadIdentifier": "local.paddock." + did, "PayloadDisplayName": "paddock · " + name,
            "PayloadOrganization": "paddock",
            "PayloadDescription": "Apre paddock da questo dispositivo sulla rete di casa: fa riconoscere il PC "
                                  "(%s) e dà a questo dispositivo il suo certificato d'accesso." % socket.gethostname(),
            "PayloadContent": [
                {"PayloadType": "com.apple.security.root", "PayloadVersion": 1, "PayloadUUID": u(),
                 "PayloadIdentifier": "local.paddock.%s.ca" % did, "PayloadDisplayName": "paddock: autorità del PC",
                 "PayloadCertificateFileName": "paddock-ca.cer",
                 "PayloadContent": ca_cert.public_bytes(serialization.Encoding.DER)},
                {"PayloadType": "com.apple.security.pkcs12", "PayloadVersion": 1, "PayloadUUID": u(),
                 "PayloadIdentifier": "local.paddock.%s.id" % did, "PayloadDisplayName": "paddock: " + name,
                 "PayloadCertificateFileName": "paddock-device.p12", "Password": pw, "PayloadContent": p12},
            ],
        }
        with self.lock:
            self._load()
            self.conf["devices"].append({"id": did, "name": name, "serial": "%x" % serial,
                                         "created": time.time(), "last_seen": None,
                                         "expires": cert.not_valid_after_utc.timestamp()})
            self._save()
        return did, plistlib.dumps(profile)

    def revoke(self, did):
        with self.lock:
            self._load()
            self.conf["devices"] = [d for d in self.conf["devices"] if d["id"] != did]
            self._save()

    def _touch(self, d):
        now = time.time()
        if now - self.seen.get(d["id"], 0) > 300:      # last use, on disk at most every 5 minutes
            self.seen[d["id"]] = now
            d["last_seen"] = now
            self._save()

    def device_of(self, der):
        """The known device that presented this certificate (already verified against the authority), or None."""
        if not der:
            return None
        serial = "%x" % x509.load_der_x509_certificate(der).serial_number
        with self.lock:
            self._load()
            d = next((d for d in self.conf["devices"] if d.get("serial") == serial), None)
            if d is not None:
                self._touch(d)
            return d

    # ---- devices with a key pair made by their browser ----
    def new_pairing(self, name):
        """A one-time code that pairs one device within PAIR_MINUTES. Returns (code, links)."""
        code = secrets.token_urlsafe(18)
        with self.lock:
            self._load()
            now = time.time()
            self.conf["pairings"] = [x for x in self.conf["pairings"] if x["expires"] > now]
            self.conf["pairings"].append({"hash": hashlib.sha256(code.encode()).hexdigest(),
                                          "name": (name or "dispositivo").strip()[:60], "expires": now + PAIR_MINUTES * 60})
            self._save()
            port = self.conf["port"]
        ip = route_ip()
        xn, _ = extra_hosts()
        return code, ["https://%s:%d/pair#%s" % (a, port, code) for a in ([ip] if ip else local_ips()) + xn]

    def pair(self, code, spki_b64):
        """Uses a pairing code: stores the device's public key. Returns the new device, or None."""
        try:
            pub = serialization.load_der_public_key(base64.b64decode(spki_b64))
        except (ValueError, TypeError):
            return None
        if not isinstance(pub, ec.EllipticCurvePublicKey) or pub.curve.name != "secp256r1":
            return None
        h = hashlib.sha256((code or "").encode()).hexdigest()
        with self.lock:
            self._load()
            now = time.time()
            x = next((x for x in self.conf["pairings"] if secrets.compare_digest(x["hash"], h) and x["expires"] > now), None)
            if x is None:
                return None
            self.conf["pairings"].remove(x)          # one device per code
            d = {"id": uuid.uuid4().hex[:10], "name": x["name"], "type": "key", "created": now, "last_seen": None,
                 "pub": base64.b64encode(pub.public_bytes(serialization.Encoding.DER,
                                                          serialization.PublicFormat.SubjectPublicKeyInfo)).decode()}
            self.conf["devices"].append(d)
            self._save()
            return d

    def challenge(self):
        now = time.time()
        self.challenges = {n: t for n, t in self.challenges.items() if t > now}
        if len(self.challenges) > 1000:            # nobody needs that many: someone is knocking
            return None
        n = secrets.token_urlsafe(32)
        self.challenges[n] = now + 60
        return n

    def sign_in(self, did, nonce, sig_b64):
        """Checks the signature of a challenge with the device's public key. Returns a session cookie, or None."""
        if self.challenges.pop(nonce or "", 0) < time.time():
            return None
        with self.lock:
            self._load()
            d = next((d for d in self.conf["devices"] if d["id"] == did and d.get("pub")), None)
        if d is None:
            return None
        try:
            raw = base64.b64decode(sig_b64)
            if len(raw) != 64:                     # WebCrypto signs ECDSA as r || s
                return None
            sig = encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big"))
            serialization.load_der_public_key(base64.b64decode(d["pub"])).verify(sig, nonce.encode(),
                                                                                 ec.ECDSA(hashes.SHA256()))
        except (InvalidSignature, ValueError, TypeError):
            return None
        tok = secrets.token_urlsafe(32)
        now = time.time()
        self.sessions = {k: v for k, v in self.sessions.items() if v[1] > now}
        self.sessions[tok] = (did, now + SESSION_HOURS * 3600)
        return tok

    def device_of_session(self, tok):
        did, exp = self.sessions.get(tok or "", (None, 0))
        if exp < time.time():
            return None
        with self.lock:
            self._load()
            d = next((d for d in self.conf["devices"] if d["id"] == did), None)   # revoked: gone at once
            if d is not None:
                self._touch(d)
            return d

    # ---- the listener ----
    def info(self):
        with self.lock:
            self._load()
            port = self.conf["port"]
            ip = route_ip()               # the Wi-Fi or cable address, not those of WSL or virtual machines
            ips = ([ip] if ip else local_ips()) + extra_hosts()[0]
            return {"enabled": bool(self.conf["enabled"]), "running": self.httpd is not None, "port": port,
                    "error": self.error, "addresses": ["https://%s:%d/" % (a, port) for a in ips],
                    "devices": [{k: d.get(k) for k in ("id", "name", "created", "last_seen", "expires", "type")}
                                for d in self.conf["devices"]]}

    def start(self, handler):
        from http.server import ThreadingHTTPServer

        class TLSServer(ThreadingHTTPServer):
            daemon_threads = True
            lan = True

            def get_request(s):
                sock, addr = s.socket.accept()
                # the handshake happens in the request's own thread, so a slow client blocks nobody
                return ctx.wrap_socket(sock, server_side=True, do_handshake_on_connect=False), addr

            def handle_error(s, request, client_address):
                pass                    # devices without a certificate, port scans: nothing to log

        self.stop()
        try:
            ctx = self.ssl_context()
            self.httpd = TLSServer(("0.0.0.0", int(self.conf["port"])), handler)
        except OSError as ex:
            self.httpd, self.error = None, "porta %s: %s" % (self.conf["port"], ex.strerror or ex)
            return False
        self.error = None
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return True

    def stop(self):
        if self.httpd is not None:
            h, self.httpd = self.httpd, None
            threading.Thread(target=lambda: (h.shutdown(), h.server_close()), daemon=True).start()

    def set_enabled(self, on, handler):
        with self.lock:
            self._load()
            self.conf["enabled"] = bool(on)
            self._save()
        return self.start(handler) if on else (self.stop() or True)


if __name__ == "__main__":
    lan = Lan()
    if len(sys.argv) >= 3 and sys.argv[1] == "device":
        did, prof = lan.add_device(sys.argv[2])
        out = sys.argv[3] if len(sys.argv) > 3 else "paddock.mobileconfig"
        _write(out, prof)
        print(did, out)
    elif len(sys.argv) == 3 and sys.argv[1] == "pair":
        print("\n".join(lan.new_pairing(sys.argv[2])[1]))
    elif len(sys.argv) == 2 and sys.argv[1] == "list":
        print(json.dumps(lan.info(), indent=1, ensure_ascii=False))
    elif len(sys.argv) == 3 and sys.argv[1] == "revoke":
        lan.revoke(sys.argv[2])
    else:
        print(__doc__)
