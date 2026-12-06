package vm

import (
	"fmt"
	"net"
	"regexp"
	"strconv"
	"strings"
)

// QEMU migration URIs reach QMP `migrate`, `migrate-incoming` and
// `drive-mirror` verbatim. QEMU also accepts exec:<shell command>, unix:,
// fd: and file: there, which would make the node run a command or read and
// write arbitrary host paths. Every migration URI, whether a caller supplied
// it or the fabric computed it, is therefore checked against the only
// transports NovaCron uses: TCP for the RAM stream and NBD over TCP for the
// block mirror. RDMA migration is not implemented, so rdma: is refused too.

// dnsHostname matches an RFC 1123 host name (labels of letters, digits and
// inner hyphens, dot separated).
var dnsHostname = regexp.MustCompile(`^(?i:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)(?:\.(?i:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?))*$`)

// nbdExportName matches the export names StartIncomingBlock publishes.
var nbdExportName = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

// validMigrationHost accepts an IPv4 literal, a bracketed IPv6 literal or a
// DNS host name.
func validMigrationHost(host string) error {
	if host == "" {
		return fmt.Errorf("empty host")
	}
	if strings.HasPrefix(host, "[") {
		if !strings.HasSuffix(host, "]") {
			return fmt.Errorf("unterminated IPv6 literal %q", host)
		}
		ip := net.ParseIP(host[1 : len(host)-1])
		if ip == nil || ip.To4() != nil {
			return fmt.Errorf("invalid IPv6 literal %q", host)
		}
		return nil
	}
	if ip := net.ParseIP(host); ip != nil {
		if ip.To4() == nil {
			return fmt.Errorf("IPv6 literal %q must be bracketed", host)
		}
		return nil
	}
	if len(host) > 253 || !dnsHostname.MatchString(host) {
		return fmt.Errorf("invalid host %q", host)
	}
	return nil
}

// splitMigrationHostPort splits "<host>:<port>" where host may be a bracketed
// IPv6 literal, and parses the port as a decimal number in [minPort, 65535].
func splitMigrationHostPort(hostport string, minPort int) (string, int, error) {
	i := strings.LastIndexByte(hostport, ':')
	if i < 0 {
		return "", 0, fmt.Errorf("missing port")
	}
	host, portStr := hostport[:i], hostport[i+1:]
	if err := validMigrationHost(host); err != nil {
		return "", 0, err
	}
	if portStr == "" || len(portStr) > 5 || strings.TrimLeft(portStr, "0123456789") != "" {
		return "", 0, fmt.Errorf("port %q is not a decimal number", portStr)
	}
	port, err := strconv.Atoi(portStr)
	if err != nil || port < minPort || port > 65535 {
		return "", 0, fmt.Errorf("port %q out of range %d-65535", portStr, minPort)
	}
	return host, port, nil
}

func validateTCPMigrationURI(uri string, minPort int) error {
	rest, ok := strings.CutPrefix(uri, "tcp:")
	if !ok {
		scheme := uri
		if i := strings.IndexByte(uri, ':'); i >= 0 {
			scheme = uri[:i]
		}
		return fmt.Errorf("migration URI %q rejected: scheme %q is not allowed (only tcp:<host>:<port>)", uri, scheme)
	}
	// QEMU accepts ",option=value" suffixes on socket addresses; none is used.
	if strings.ContainsAny(rest, ",/?#@ \t\r\n") {
		return fmt.Errorf("migration URI %q rejected: only tcp:<host>:<port> is allowed", uri)
	}
	if _, _, err := splitMigrationHostPort(rest, minPort); err != nil {
		return fmt.Errorf("migration URI %q rejected: %v", uri, err)
	}
	return nil
}

// ValidateMigrationURI checks a URI handed to QMP `migrate` (the source side
// of a RAM stream): it must be tcp:<host>:<port> with a port in 1-65535.
func ValidateMigrationURI(uri string) error {
	return validateTCPMigrationURI(uri, 1)
}

// ValidateIncomingMigrationURI checks a URI handed to QMP `migrate-incoming`:
// tcp:<host>:<port>, where port 0 asks QEMU for an ephemeral listener.
func ValidateIncomingMigrationURI(uri string) error {
	return validateTCPMigrationURI(uri, 0)
}

// ValidateNBDMirrorTarget checks the drive-mirror target of a block
// migration: nbd://<host>:<port>/<export>, as StartIncomingBlock returns it.
func ValidateNBDMirrorTarget(uri string) error {
	rest, ok := strings.CutPrefix(uri, "nbd://")
	if !ok {
		return fmt.Errorf("block mirror target %q rejected: only nbd://<host>:<port>/<export> is allowed", uri)
	}
	slash := strings.IndexByte(rest, '/')
	if slash < 0 {
		return fmt.Errorf("block mirror target %q rejected: missing export name", uri)
	}
	hostport, export := rest[:slash], rest[slash+1:]
	if _, _, err := splitMigrationHostPort(hostport, 1); err != nil {
		return fmt.Errorf("block mirror target %q rejected: %v", uri, err)
	}
	if !nbdExportName.MatchString(export) {
		return fmt.Errorf("block mirror target %q rejected: invalid export name %q", uri, export)
	}
	return nil
}

// migrationHostLiteral brackets an IPv6 literal (as net.SplitHostPort returns
// it unbracketed) so it can be embedded in tcp:<host>:<port> and nbd:// URIs.
func migrationHostLiteral(host string) string {
	if ip := net.ParseIP(host); ip != nil && ip.To4() == nil {
		return "[" + host + "]"
	}
	return host
}

// checkSplitMigrationHost validates a host as returned by net.SplitHostPort.
func checkSplitMigrationHost(host string) error {
	return validMigrationHost(migrationHostLiteral(host))
}
