package main

import (
	"context"
	"errors"
	"fmt"
	"net"
	"sync"
	"time"

	"github.com/google/uuid"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// consolePathProvider is implemented by VM drivers that expose a guest serial
// console (currently the KVM driver): ConsoleSocketPath names the unix socket
// qemu listens on for a running guest.
type consolePathProvider interface {
	ConsoleSocketPath(vmID string) (string, error)
}

// vmConsoleService implements the websocket handler's consoleService: it
// bridges an operator's WebSocket to the running guest's serial console unix
// socket. One live session per VM — qemu's socket chardev serves one client at
// a time, so a second concurrent session is refused instead of fighting for
// the socket. The websocket read/write pumps drive the lifecycle: when the
// client disconnects, StreamOutput's context ends and the socket is released
// so the next client can connect (qemu re-listens after a disconnect).
type vmConsoleService struct {
	socketPathFor func(vmID string) (string, error)

	mu       sync.Mutex
	sessions map[string]*vmConsoleSession // sessionID -> session
	byVM     map[string]string            // vmID -> sessionID
}

type vmConsoleSession struct {
	vmID      string
	conn      net.Conn
	done      chan struct{}
	closeOnce sync.Once
}

func (s *vmConsoleSession) close() {
	s.closeOnce.Do(func() {
		close(s.done)
		_ = s.conn.Close()
	})
}

// newVMConsoleService wires the console service to the VM manager: the socket
// path comes from the driver that runs the guest (KVM only).
func newVMConsoleService(vmManager *core_vm.VMManager) *vmConsoleService {
	return newVMConsoleServiceWithPath(func(vmID string) (string, error) {
		if vmManager == nil {
			return "", errors.New("vm manager unavailable")
		}
		guest, err := vmManager.GetVM(vmID)
		if err != nil {
			return "", err
		}
		driver, err := vmManager.GetDriverForConfig(guest.Config())
		if err != nil {
			return "", err
		}
		provider, ok := driver.(consolePathProvider)
		if !ok {
			return "", errors.New("console is supported for KVM guests only")
		}
		return provider.ConsoleSocketPath(vmID)
	})
}

func newVMConsoleServiceWithPath(socketPathFor func(vmID string) (string, error)) *vmConsoleService {
	return &vmConsoleService{
		socketPathFor: socketPathFor,
		sessions:      make(map[string]*vmConsoleSession),
		byVM:          make(map[string]string),
	}
}

// CreateConsoleSession dials the guest's console socket and registers a
// session. A VM with an active session refuses a second one.
func (s *vmConsoleService) CreateConsoleSession(ctx context.Context, vmID string) (string, error) {
	path, err := s.socketPathFor(vmID)
	if err != nil {
		return "", err
	}

	s.mu.Lock()
	if existing := s.byVM[vmID]; existing != "" {
		if sess := s.sessions[existing]; sess != nil {
			select {
			case <-sess.done:
			default:
				s.mu.Unlock()
				return "", errors.New("a console session is already active for this VM")
			}
		}
		delete(s.sessions, existing)
		delete(s.byVM, vmID)
	}
	s.mu.Unlock()

	dialer := net.Dialer{Timeout: 5 * time.Second}
	conn, err := dialer.DialContext(ctx, "unix", path)
	if err != nil {
		return "", fmt.Errorf("connect to VM console: %w", err)
	}

	sess := &vmConsoleSession{vmID: vmID, conn: conn, done: make(chan struct{})}
	sessionID := uuid.NewString()

	s.mu.Lock()
	if existing := s.byVM[vmID]; existing != "" {
		if cur := s.sessions[existing]; cur != nil {
			select {
			case <-cur.done:
			default:
				s.mu.Unlock()
				_ = conn.Close()
				return "", errors.New("a console session is already active for this VM")
			}
		}
	}
	s.sessions[sessionID] = sess
	s.byVM[vmID] = sessionID
	s.mu.Unlock()
	return sessionID, nil
}

// SendInput writes operator keystrokes to the console socket.
func (s *vmConsoleService) SendInput(ctx context.Context, sessionID, input string) error {
	s.mu.Lock()
	sess := s.sessions[sessionID]
	s.mu.Unlock()
	if sess == nil {
		return errors.New("console session not found")
	}
	_ = sess.conn.SetWriteDeadline(time.Now().Add(5 * time.Second))
	_, err := sess.conn.Write([]byte(input))
	return err
}

// StreamOutput reads guest console output until the context ends or the socket
// closes, then releases the session so a later client can connect.
func (s *vmConsoleService) StreamOutput(ctx context.Context, sessionID string, output chan<- string) {
	s.mu.Lock()
	sess := s.sessions[sessionID]
	s.mu.Unlock()
	if sess == nil {
		return
	}
	defer s.endSession(sessionID, sess)

	buf := make([]byte, 4096)
	for {
		select {
		case <-ctx.Done():
			return
		case <-sess.done:
			return
		default:
		}
		_ = sess.conn.SetReadDeadline(time.Now().Add(time.Second))
		n, err := sess.conn.Read(buf)
		if n > 0 {
			select {
			case output <- string(buf[:n]):
			case <-ctx.Done():
				return
			}
		}
		if err != nil {
			if ne, ok := err.(net.Error); ok && ne.Timeout() {
				continue
			}
			return
		}
	}
}

func (s *vmConsoleService) endSession(sessionID string, sess *vmConsoleSession) {
	s.mu.Lock()
	if cur := s.sessions[sessionID]; cur == sess {
		delete(s.sessions, sessionID)
		if s.byVM[sess.vmID] == sessionID {
			delete(s.byVM, sess.vmID)
		}
	}
	s.mu.Unlock()
	sess.close()
}
