package main

import (
	"context"
	"errors"
	"net"
	"path/filepath"
	"testing"
	"time"
)

var errTestConsolePath = errors.New("no console socket")

// fakeConsoleSocket starts a unix-socket server standing in for qemu's serial
// chardev: it greets the client and records everything the service writes.
func fakeConsoleSocket(t *testing.T, dir string) (string, chan string) {
	t.Helper()
	path := filepath.Join(dir, "console.sock")
	ln, err := net.Listen("unix", path)
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	received := make(chan string, 4)
	go func() {
		conn, err := ln.Accept()
		if err != nil {
			return
		}
		defer conn.Close()
		_, _ = conn.Write([]byte("boot> "))
		buf := make([]byte, 1024)
		for {
			n, err := conn.Read(buf)
			if n > 0 {
				select {
				case received <- string(buf[:n]):
				default:
				}
			}
			if err != nil {
				return
			}
		}
	}()
	return path, received
}

func TestVMConsoleSessionBridgesSocket(t *testing.T) {
	dir := t.TempDir()
	path, received := fakeConsoleSocket(t, dir)

	svc := newVMConsoleServiceWithPath(func(vmID string) (string, error) {
		if vmID != "vm-1" {
			t.Fatalf("unexpected vm id %q", vmID)
		}
		return path, nil
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	sessionID, err := svc.CreateConsoleSession(ctx, "vm-1")
	if err != nil {
		t.Fatalf("CreateConsoleSession: %v", err)
	}

	output := make(chan string, 4)
	go svc.StreamOutput(ctx, sessionID, output)

	select {
	case got := <-output:
		if got != "boot> " {
			t.Fatalf("output = %q", got)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("no console output")
	}

	if err := svc.SendInput(ctx, sessionID, "help\r"); err != nil {
		t.Fatalf("SendInput: %v", err)
	}
	select {
	case got := <-received:
		if got != "help\r" {
			t.Fatalf("server received %q", got)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("input never reached the socket")
	}

	// A second concurrent session for the same VM is refused.
	if _, err := svc.CreateConsoleSession(ctx, "vm-1"); err == nil {
		t.Fatal("second session: want error")
	}

	// Cancelling the client context releases the session.
	cancel()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		svc.mu.Lock()
		_, busy := svc.byVM["vm-1"]
		svc.mu.Unlock()
		if !busy {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatal("session not released after context cancel")
}

func TestVMConsoleUnknownSession(t *testing.T) {
	svc := newVMConsoleServiceWithPath(func(string) (string, error) {
		return "/nonexistent", nil
	})
	if err := svc.SendInput(context.Background(), "nope", "x"); err == nil {
		t.Fatal("SendInput on unknown session: want error")
	}
	done := make(chan struct{})
	go func() {
		svc.StreamOutput(context.Background(), "nope", make(chan string))
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("StreamOutput on unknown session did not return")
	}
}

func TestVMConsoleSocketPathError(t *testing.T) {
	svc := newVMConsoleServiceWithPath(func(string) (string, error) {
		return "", errTestConsolePath
	})
	if _, err := svc.CreateConsoleSession(context.Background(), "vm-1"); err == nil {
		t.Fatal("CreateConsoleSession with path error: want error")
	}
}
