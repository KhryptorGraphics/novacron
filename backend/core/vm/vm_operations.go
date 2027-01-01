package vm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/google/uuid"

	"github.com/khryptorgraphics/novacron/backend/core/netutil"
	// "github.com/khryptorgraphics/novacron/backend/core/scheduler" // Temporarily commented out for testing
)

// VM operation constants
const (
	VMOperationStart    = "start"
	VMOperationStop     = "stop"
	VMOperationRestart  = "restart"
	VMOperationDelete   = "delete"
	VMOperationMigrate  = "migrate"
	VMOperationPause    = "pause"
	VMOperationResume   = "resume"
	VMOperationSnapshot = "snapshot"
	VMOperationRestore  = "restore"
	VMOperationClone    = "clone"
)

// Assuming CreateVMRequest has fields like Name string, Spec VMConfig, Tags map[string]string, Owner string
// Assuming VMConfig has fields VCPU, MemoryMB, DiskMB (adjust if different)

// CreateVM creates a new VM
func (m *VMManager) CreateVM(ctx context.Context, req CreateVMRequest) (*VM, error) {
	req = req.Normalized()
	if err := req.Validate(); err != nil {
		return nil, &VMError{Code: "INVALID_ARGUMENT", Message: err.Error(), Cause: err}
	}

	// Generate a unique ID for the VM if not provided in Spec
	if req.Spec.ID == "" {
		req.Spec.ID = uuid.New().String()
	}
	vmID := req.Spec.ID

	vm, err := NewVM(req.Spec)
	if err != nil {
		return nil, &VMError{Code: "INVALID_ARGUMENT", Message: fmt.Sprintf("failed to initialize VM object: %v", err), Cause: err}
	}

	if err := m.reserveTenantResources(vm); err != nil {
		return nil, err
	}
	tenantReserved := true

	if err := m.CanAdmitVM(vm); err != nil {
		if tenantReserved {
			m.releaseTenantResources(vm)
		}
		return nil, err
	}

	// Get the VM driver - Use consistent getDriver method
	driver, err := m.getDriver(req.Spec)
	if err != nil {
		if tenantReserved {
			m.releaseTenantResources(vm)
		}
		return nil, fmt.Errorf("failed to get VM driver: %w", err)
	}

	// Create resource constraints using fields from VMConfig
	// Note: Scheduler integration temporarily disabled for testing
	// constraints := []scheduler.ResourceConstraint{
	//	{
	//		Type:      scheduler.ResourceCPU,
	//		MinAmount: float64(req.Spec.CPUShares), // Use CPUShares
	//	},
	//	{
	//		Type:      scheduler.ResourceMemory,
	//		MinAmount: float64(req.Spec.MemoryMB), // Use MemoryMB
	//	},
	// }

	// Request resources from the scheduler
	// Note: Scheduler integration temporarily disabled for testing
	// resourceID, err := m.scheduler.RequestResources(constraints, 1, 1*time.Hour)
	// if err != nil {
	//	return nil, fmt.Errorf("failed to request resources: %w", err)
	// }

	// Create a task to distribute the VM
	// taskID, err := m.scheduler.DistributeTask(resourceID, 1)
	// if err != nil {
	//	m.scheduler.CancelRequest(resourceID)
	//	return nil, fmt.Errorf("failed to distribute task: %w", err)
	// }

	// Wait for the task to be allocated
	// for {
	//	status, err := m.scheduler.GetTaskStatus(taskID)
	//	if err != nil {
	//		// TODO: Re-enable when scheduler is available
	// m.scheduler.CancelRequest(resourceID)
	//		return nil, fmt.Errorf("failed to get task status: %w", err)
	//	}

	//	if status == scheduler.TaskAllocated {
	//		break
	//	}

	//	if status == scheduler.TaskFailed {
	//		// TODO: Re-enable when scheduler is available
	// m.scheduler.CancelRequest(resourceID)
	//		return nil, errors.New("task allocation failed")
	// }

	//	// Check for context cancellation
	//	select {
	//	case <-ctx.Done():
	//		// TODO: Re-enable when scheduler is available
	//		// m.scheduler.CancelRequest(resourceID)
	//		return nil, ctx.Err()
	//	case <-time.After(100 * time.Millisecond):
	//		// Continue waiting
	//	}
	// }

	// Get the allocations
	// Note: Scheduler integration temporarily disabled for testing
	// allocations := m.scheduler.GetActiveAllocations()
	// var allocation scheduler.ResourceAllocation
	// found := false
	// for _, a := range allocations {
	//	if a.RequestID == resourceID {
	//		allocation = a
	//		found = true
	//		break
	//	}
	// }

	reservationActive := false
	if m.scheduler != nil && len(m.scheduler.ListNodes()) > 0 {
		selectedNodeID, err := m.scheduler.ScheduleVM(ctx, vm)
		if err != nil {
			if tenantReserved {
				m.releaseTenantResources(vm)
			}
			return nil, &VMError{
				Code:    "PLACEMENT_UNAVAILABLE",
				Message: fmt.Sprintf("failed to schedule VM %s: %v", vmID, err),
				Cause:   err,
			}
		}

		vm.SetNodeID(selectedNodeID)
		vm.SetResourceID(vmID)

		if err := m.scheduler.ReserveResources(selectedNodeID, vm); err != nil {
			if tenantReserved {
				m.releaseTenantResources(vm)
			}
			return nil, &VMError{
				Code:    "INSUFFICIENT_CAPACITY",
				Message: fmt.Sprintf("failed to reserve resources for VM %s on node %s: %v", vmID, selectedNodeID, err),
				Cause:   err,
			}
		}
		reservationActive = true
	} else if explicitNodeID := strings.TrimSpace(req.Spec.Tags["node_id"]); explicitNodeID != "" {
		vm.SetNodeID(explicitNodeID)
	}

	// Set initial state via method if available, otherwise internal (carefully)
	vm.mutex.Lock()
	vm.state = StateCreating // Directly setting internal state
	vm.mutex.Unlock()

	// Create the VM on the node using the config from the VM object
	// Assuming driver.Create takes VMConfig
	_, err = driver.Create(ctx, vm.config) // driverID declared and not used error fixed
	if err != nil {
		vm.mutex.Lock()
		vm.state = StateFailed // Use correct state constant
		// vm.errorMessage = fmt.Sprintf("Failed to create VM: %v", err) // Assuming internal field
		vm.mutex.Unlock()

		if reservationActive {
			if releaseErr := m.scheduler.ReleaseResources(vm.NodeID(), vm); releaseErr != nil {
				log.Printf("Failed to release reserved resources for VM %s after create error: %v", vm.ID(), releaseErr)
			}
			vm.SetResourceID("")
		}
		if tenantReserved {
			m.releaseTenantResources(vm)
		}

		// Emit error event
		m.emitEvent(VMEvent{
			Type:      VMEventError,
			VM:        vm, // Pass the VM object
			Timestamp: time.Now(),
			NodeID:    vm.NodeID(), // Use actual VM NodeID
			Message:   fmt.Sprintf("Failed to create VM: %v", err),
		})

		// Cancel the resource request
		// Note: Scheduler integration temporarily disabled for testing
		// m.scheduler.CancelRequest(resourceID)

		return vm, &VMError{Code: "CREATE_FAILED", Message: fmt.Sprintf("failed to create VM: %v", err), Cause: err}
	}

	// Store the VM only after successful creation
	m.vmsMutex.Lock()
	m.vms[vmID] = vm
	m.vmsMutex.Unlock()

	// Update the VM state
	vm.mutex.Lock()
	vm.state = StateStopped // Use correct state constant
	// vm.updatedAt = time.Now() // Assuming internal field
	vm.mutex.Unlock()

	// Track resource allocation after successful VM creation
	m.resourceMutex.Lock()
	m.allocatedCPU += cpuAllocationForVM(vm)
	m.allocatedMemoryMB += int64(req.Spec.MemoryMB)
	// Clamp negative values at mutation time
	if m.allocatedCPU < 0 {
		m.allocatedCPU = 0
	}
	if m.allocatedMemoryMB < 0 {
		m.allocatedMemoryMB = 0
	}
	m.resourceMutex.Unlock()

	log.Printf("Allocated resources - CPU units: %d, Memory: %dMB for VM %s", cpuAllocationForVM(vm), req.Spec.MemoryMB, vmID)

	// Emit created event
	m.emitEvent(VMEvent{
		Type:      VMEventCreated,
		VM:        vm, // Pass the VM object
		Timestamp: time.Now(),
		NodeID:    vm.NodeID(), // Use actual VM NodeID
	})

	log.Printf("Created VM %s of type %s on node %s", vm.ID(), vm.config.Command, vm.NodeID())

	return vm, nil // Return the created VM object
}

// PerformVMOperation performs an operation on a VM
func (m *VMManager) PerformVMOperation(ctx context.Context, req VMOperationRequest) (*VMOperationResponse, error) {
	// Get the VM
	m.vmsMutex.RLock()
	vm, exists := m.vms[req.VMID]
	m.vmsMutex.RUnlock()

	if !exists {
		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: fmt.Sprintf("VM %s not found", req.VMID),
		}, nil
	}

	// Get the VM driver - Use consistent getDriver method
	driver, err := m.getDriver(vm.config)
	if err != nil {
		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: fmt.Sprintf("Failed to get VM driver: %v", err),
		}, err
	}

	// Perform the operation
	switch req.Operation {
	case VMOperationStart:
		return m.startVM(ctx, vm, driver)
	case VMOperationStop:
		return m.stopVM(ctx, vm, driver)
	case VMOperationRestart:
		return m.restartVM(ctx, vm, driver)
	case VMOperationDelete:
		return m.deleteVM(ctx, vm, driver)
	case VMOperationMigrate:
		// Convert params from map[string]interface{} to map[string]string
		stringParams := make(map[string]string)
		for k, v := range req.Params {
			if str, ok := v.(string); ok {
				stringParams[k] = str
			} else {
				stringParams[k] = fmt.Sprintf("%v", v)
			}
		}
		return m.migrateVM(ctx, vm, driver, stringParams)
	case VMOperationPause:
		return m.pauseVM(ctx, vm, driver)
	case VMOperationResume:
		return m.resumeVM(ctx, vm, driver)
	case VMOperationSnapshot:
		// Convert params from map[string]interface{} to map[string]string
		stringParams := make(map[string]string)
		for k, v := range req.Params {
			if str, ok := v.(string); ok {
				stringParams[k] = str
			} else {
				stringParams[k] = fmt.Sprintf("%v", v)
			}
		}
		return m.snapshotVM(ctx, vm, driver, stringParams)
	default:
		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: fmt.Sprintf("Unsupported operation: %s", req.Operation),
		}, nil
	}
}

// startVM starts a VM
func (m *VMManager) startVM(ctx context.Context, vm *VM, driver VMDriver) (*VMOperationResponse, error) {
	if vm.State() == StateRunning {
		// The manager's maintenance loop is inert, so the cached state is only
		// as fresh as the last create/start. A VM whose process or guest has
		// since exited still reads StateRunning here; returning success on that
		// cache would report a start that never happened. Confirm with the
		// driver, and treat an unconfirmable or non-running VM as stale: drop
		// the cached state and fall through to a real start.
		if status, err := driver.GetStatus(ctx, vm.ID()); err == nil && status == StateRunning {
			return &VMOperationResponse{Success: true, VM: vm}, nil
		}
		vm.SetState(StateStopped)
	}
	if vm.State() != StateStopped && vm.State() != StateCreated && vm.State() != StateFailed {
		return &VMOperationResponse{Success: false, ErrorMessage: fmt.Sprintf("VM %s is in state %s, cannot start", vm.ID(), vm.State())}, nil
	}

	// Use driver to start in core mode; update state
	if err := driver.Start(ctx, vm.ID()); err != nil {
		errorMessage := fmt.Sprintf("Failed to start VM: %v", err)
		m.emitEvent(VMEvent{Type: VMEventError, VM: vm, Timestamp: time.Now(), NodeID: vm.NodeID(), Message: errorMessage})
		return &VMOperationResponse{Success: false, ErrorMessage: errorMessage, VM: vm}, err
	}
	vm.SetState(StateRunning)
	m.emitEvent(VMEvent{Type: VMEventStarted, VM: vm, Timestamp: time.Now(), NodeID: vm.NodeID()})
	log.Printf("Started VM %s on node %s", vm.ID(), vm.NodeID())
	return &VMOperationResponse{Success: true, VM: vm}, nil
}

// stopVM stops a VM
func (m *VMManager) stopVM(ctx context.Context, vm *VM, driver VMDriver) (*VMOperationResponse, error) {
	if vm.State() == StateStopped {
		return &VMOperationResponse{Success: true, VM: vm}, nil
	}
	if vm.State() != StateRunning {
		return &VMOperationResponse{Success: false, ErrorMessage: fmt.Sprintf("VM %s is in state %s, cannot stop", vm.ID(), vm.State())}, nil
	}

	// Use driver to stop in core mode; update state
	if err := driver.Stop(ctx, vm.ID()); err != nil {
		errorMessage := fmt.Sprintf("Failed to stop VM: %v", err)
		m.emitEvent(VMEvent{Type: VMEventError, VM: vm, Timestamp: time.Now(), NodeID: vm.NodeID(), Message: errorMessage})
		return &VMOperationResponse{Success: false, ErrorMessage: errorMessage, VM: vm}, err
	}
	vm.SetState(StateStopped)
	m.emitEvent(VMEvent{Type: VMEventStopped, VM: vm, Timestamp: time.Now(), NodeID: vm.NodeID()})
	log.Printf("Stopped VM %s on node %s", vm.ID(), vm.NodeID())
	return &VMOperationResponse{Success: true, VM: vm}, nil
}

// restartVM restarts a VM
func (m *VMManager) restartVM(ctx context.Context, vm *VM, driver VMDriver) (*VMOperationResponse, error) {
	// Update the VM state internally (optional intermediate state like Restarting)
	vm.mutex.Lock()
	// vm.state = StateRestarting // If such state exists
	// vm.updatedAt = time.Now()
	vm.mutex.Unlock()

	// Stop the VM
	stopResp, err := m.stopVM(ctx, vm, driver)
	if err != nil || !stopResp.Success {
		// Error already handled and emitted by stopVM
		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: fmt.Sprintf("Failed to stop VM during restart: %s", stopResp.ErrorMessage),
			VM:           vm,
		}, err
	}

	// Start the VM
	startResp, err := m.startVM(ctx, vm, driver)
	if err != nil || !startResp.Success {
		// Error already handled and emitted by startVM
		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: fmt.Sprintf("Failed to start VM during restart: %s", startResp.ErrorMessage),
			VM:           vm,
		}, err
	}

	// Emit restarted event
	// TODO: Define VMEventRestarted if needed, or rely on Stop/Start events
	// m.emitEvent(VMEvent{
	// 	Type:      VMEventRestarted,
	// 	VM:        vm,
	// 	Timestamp: time.Now(),
	// 	NodeID:    vm.NodeID(),
	// 	Message:   "VM restarted successfully",
	// })

	log.Printf("Restarted VM %s on node %s", vm.ID(), vm.NodeID())

	return &VMOperationResponse{Success: true, VM: vm}, nil
}

// pauseVM pauses a VM
func (m *VMManager) pauseVM(ctx context.Context, vm *VM, driver VMDriver) (*VMOperationResponse, error) {
	log.Printf("Pause operation requested for VM %s", vm.ID())

	// Check if VM is in a pausable state
	if vm.State() != StateRunning {
		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: fmt.Sprintf("VM %s is in state %s, cannot pause", vm.ID(), vm.State()),
			VM:           vm,
		}, nil
	}

	// Check if driver supports pause
	if !driver.SupportsPause() {
		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: fmt.Sprintf("VM driver does not support pause operation"),
			VM:           vm,
		}, nil
	}

	// Update VM state to pausing
	vm.mutex.Lock()
	vm.state = StatePausing
	vm.mutex.Unlock()

	// Call driver to pause the VM
	err := driver.Pause(ctx, vm.ID())
	if err != nil {
		// Update state back to running on failure
		vm.mutex.Lock()
		vm.state = StateRunning
		vm.mutex.Unlock()

		errorMessage := fmt.Sprintf("Failed to pause VM: %v", err)
		m.emitEvent(VMEvent{
			Type:      VMEventError,
			VM:        vm,
			Timestamp: time.Now(),
			NodeID:    vm.NodeID(),
			Message:   errorMessage,
		})

		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: errorMessage,
			VM:           vm,
		}, err
	}

	// Update VM state to paused
	vm.mutex.Lock()
	vm.state = StatePaused
	vm.mutex.Unlock()

	// Emit paused event
	m.emitEvent(VMEvent{
		Type:      VMEventPaused,
		VM:        vm,
		Timestamp: time.Now(),
		NodeID:    vm.NodeID(),
	})

	log.Printf("Paused VM %s on node %s", vm.ID(), vm.NodeID())

	return &VMOperationResponse{Success: true, VM: vm}, nil
}

// resumeVM resumes a paused VM
func (m *VMManager) resumeVM(ctx context.Context, vm *VM, driver VMDriver) (*VMOperationResponse, error) {
	log.Printf("Resume operation requested for VM %s", vm.ID())

	// Check if VM is in a resumable state
	if vm.State() != StatePaused {
		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: fmt.Sprintf("VM %s is in state %s, cannot resume", vm.ID(), vm.State()),
			VM:           vm,
		}, nil
	}

	// Check if driver supports resume
	if !driver.SupportsResume() {
		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: fmt.Sprintf("VM driver does not support resume operation"),
			VM:           vm,
		}, nil
	}

	// Update VM state to resuming
	vm.mutex.Lock()
	vm.state = StateResuming
	vm.mutex.Unlock()

	// Call driver to resume the VM
	err := driver.Resume(ctx, vm.ID())
	if err != nil {
		// Update state back to paused on failure
		vm.mutex.Lock()
		vm.state = StatePaused
		vm.mutex.Unlock()

		errorMessage := fmt.Sprintf("Failed to resume VM: %v", err)
		m.emitEvent(VMEvent{
			Type:      VMEventError,
			VM:        vm,
			Timestamp: time.Now(),
			NodeID:    vm.NodeID(),
			Message:   errorMessage,
		})

		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: errorMessage,
			VM:           vm,
		}, err
	}

	// Update VM state to running
	vm.mutex.Lock()
	vm.state = StateRunning
	vm.mutex.Unlock()

	// Emit resumed event
	m.emitEvent(VMEvent{
		Type:      VMEventResumed,
		VM:        vm,
		Timestamp: time.Now(),
		NodeID:    vm.NodeID(),
	})

	log.Printf("Resumed VM %s on node %s", vm.ID(), vm.NodeID())

	return &VMOperationResponse{Success: true, VM: vm}, nil
}

// snapshotVM creates a snapshot of a VM
func (m *VMManager) snapshotVM(ctx context.Context, vm *VM, driver VMDriver, params map[string]string) (*VMOperationResponse, error) {
	log.Printf("Snapshot operation requested for VM %s", vm.ID())

	// Check if driver supports snapshot
	if !driver.SupportsSnapshot() {
		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: fmt.Sprintf("VM driver does not support snapshot operation"),
			VM:           vm,
		}, nil
	}

	// Get snapshot name from params or generate one
	snapshotName := params["name"]
	if snapshotName == "" {
		// Generate a name based on timestamp
		snapshotName = fmt.Sprintf("%s-snapshot-%s", vm.ID(), time.Now().Format("20060102-150405"))
	}

	// Call driver to create snapshot
	snapshotID, err := driver.Snapshot(ctx, vm.ID(), snapshotName, params)
	if err != nil {
		errorMessage := fmt.Sprintf("Failed to create snapshot: %v", err)
		m.emitEvent(VMEvent{
			Type:      VMEventError,
			VM:        vm,
			Timestamp: time.Now(),
			NodeID:    vm.NodeID(),
			Message:   errorMessage,
		})

		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: errorMessage,
			VM:           vm,
		}, err
	}

	// Emit snapshot event
	m.emitEvent(VMEvent{
		Type:      VMEventSnapshot,
		VM:        vm,
		Timestamp: time.Now(),
		NodeID:    vm.NodeID(),
		Message:   fmt.Sprintf("Created snapshot %s", snapshotName),
	})

	log.Printf("Created snapshot %s for VM %s", snapshotName, vm.ID())

	// Return success with snapshot details
	return &VMOperationResponse{
		Success: true,
		VM:      vm,
		Data: map[string]string{
			"snapshot_id":   snapshotID,
			"snapshot_name": snapshotName,
			"created_at":    time.Now().Format(time.RFC3339),
		},
	}, nil
}

// deleteVM deletes a VM
// retrackVM re-inserts a VM into the manager map, undoing deleteVM's early
// idempotency claim when a delete step fails so the VM is not lost from the
// manager (it can be listed/retried instead of leaking).
func (m *VMManager) retrackVM(vm *VM) {
	m.vmsMutex.Lock()
	m.vms[vm.ID()] = vm
	m.vmsMutex.Unlock()
}

func (m *VMManager) deleteVM(ctx context.Context, vm *VM, driver VMDriver) (*VMOperationResponse, error) {
	log.Printf("Delete operation requested for VM %s", vm.ID())

	// Idempotency claim: the first concurrent delete to remove this VM from the
	// manager map owns the deletion. Any other concurrent delete on the same VM
	// returns success immediately, so it never races driver.Stop/Delete (which
	// would spuriously error "not running"/"not found") nor double-subtracts the
	// CPU/memory accounting. The VM is re-tracked below if a step fails, so a
	// genuine failure still leaves it known to the manager for retry.
	m.vmsMutex.Lock()
	_, tracked := m.vms[vm.ID()]
	if tracked {
		delete(m.vms, vm.ID())
	}
	m.vmsMutex.Unlock()
	if !tracked {
		return &VMOperationResponse{Success: true, VM: vm}, nil
	}

	// If VM is running, stop it first
	if vm.State() == StateRunning || vm.State() == StatePaused {
		log.Printf("Stopping VM %s before deletion", vm.ID())
		stopResp, err := m.stopVM(ctx, vm, driver)
		if err != nil || !stopResp.Success {
			m.retrackVM(vm) // undo the claim: stop failed, VM stays managed
			errorMessage := fmt.Sprintf("Failed to stop VM before deletion: %v", err)
			if err == nil && !stopResp.Success {
				errorMessage = fmt.Sprintf("Failed to stop VM before deletion: %s", stopResp.ErrorMessage)
			}

			m.emitEvent(VMEvent{
				Type:      VMEventError,
				VM:        vm,
				Timestamp: time.Now(),
				NodeID:    vm.NodeID(),
				Message:   errorMessage,
			})

			return &VMOperationResponse{
				Success:      false,
				ErrorMessage: errorMessage,
				VM:           vm,
			}, err
		}
	}

	// Update VM state to deleting
	vm.mutex.Lock()
	vm.state = StateDeleting
	vm.mutex.Unlock()

	// Call driver to delete the VM
	err := driver.Delete(ctx, vm.ID())
	if err != nil {
		m.retrackVM(vm) // undo the claim: delete failed, VM stays managed
		// Update state to failed on error
		vm.mutex.Lock()
		vm.state = StateFailed
		vm.mutex.Unlock()

		errorMessage := fmt.Sprintf("Failed to delete VM: %v", err)
		m.emitEvent(VMEvent{
			Type:      VMEventError,
			VM:        vm,
			Timestamp: time.Now(),
			NodeID:    vm.NodeID(),
			Message:   errorMessage,
		})

		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: errorMessage,
			VM:           vm,
		}, err
	}

	// This delete owns the VM (claimed + removed from the manager map at the top),
	// so the accounting/scheduler release below runs exactly once.

	// Clean up scheduler accounting before removing the VM from the manager.
	if m.scheduler != nil && vm.ResourceID() != "" && vm.NodeID() != "" {
		if err := m.scheduler.ReleaseResources(vm.NodeID(), vm); err != nil {
			log.Printf("Failed to release scheduler resources for VM %s: %v", vm.ID(), err)
		}
	}

	// Emit deleted event
	m.emitEvent(VMEvent{
		Type:      VMEventDeleted,
		VM:        vm,
		Timestamp: time.Now(),
		NodeID:    vm.NodeID(),
	})

	// Deallocate resources before removing VM
	config := vm.Config()
	m.resourceMutex.Lock()
	m.allocatedCPU -= cpuAllocationForConfig(config)
	m.allocatedMemoryMB -= int64(config.MemoryMB)
	// Clamp negative values at mutation time
	if m.allocatedCPU < 0 {
		m.allocatedCPU = 0
	}
	if m.allocatedMemoryMB < 0 {
		m.allocatedMemoryMB = 0
	}
	m.resourceMutex.Unlock()
	m.releaseTenantResources(vm)

	log.Printf("Deallocated resources - CPU units: %d, Memory: %dMB for VM %s", cpuAllocationForConfig(config), config.MemoryMB, vm.ID())

	log.Printf("Deleted VM %s", vm.ID())

	return &VMOperationResponse{
		Success: true,
		Data: map[string]string{
			"vm_id":  vm.ID(),
			"status": "deleted",
		},
	}, nil
}

// forgetVM retires a VM from THIS node after it has migrated away: it removes the
// manager entry and releases this node's resource accounting (scheduler, global
// CPU/mem, tenant) so the freed capacity is reflected. The driver's runtime entry
// and the disk are intentionally left untouched -- the source qemu is already gone,
// and a shared-storage disk still backs the running destination. The source DB row
// is removed by the migrate route; the destination registers the VM on its side.
// ponytail: a block-migration source disk is left orphaned under STORAGE_PATH --
// recoverable; cleaned up when disk lifecycle is owned end-to-end.
func (m *VMManager) forgetVM(vmID string) {
	m.vmsMutex.Lock()
	vm, tracked := m.vms[vmID]
	if tracked {
		delete(m.vms, vmID)
	}
	m.vmsMutex.Unlock()
	if !tracked {
		return
	}
	if m.scheduler != nil && vm.ResourceID() != "" && vm.NodeID() != "" {
		if err := m.scheduler.ReleaseResources(vm.NodeID(), vm); err != nil {
			log.Printf("forgetVM: release scheduler resources for %s: %v", vmID, err)
		}
	}
	config := vm.Config()
	m.resourceMutex.Lock()
	m.allocatedCPU -= cpuAllocationForConfig(config)
	m.allocatedMemoryMB -= int64(config.MemoryMB)
	if m.allocatedCPU < 0 {
		m.allocatedCPU = 0
	}
	if m.allocatedMemoryMB < 0 {
		m.allocatedMemoryMB = 0
	}
	m.resourceMutex.Unlock()
	m.releaseTenantResources(vm)
	log.Printf("Retired migrated-away VM %s from source node", vmID)
}

// ValidMigrationType reports whether migrateVM performs the requested kind of
// migration: "" and "live" move the running guest over shared storage, "block"
// also copies its disk. There is no cold migration, so "offline" (and anything
// else) is refused instead of being run live.
func ValidMigrationType(migrationType string) bool {
	switch migrationType {
	case "", "live", "block":
		return true
	}
	return false
}

// migrateVM migrates a VM to another node
func (m *VMManager) migrateVM(ctx context.Context, vm *VM, driver VMDriver, params map[string]string) (*VMOperationResponse, error) {
	log.Printf("Migrate operation requested for VM %s", vm.ID())

	// Check if driver supports migration
	if !driver.SupportsMigrate() {
		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: fmt.Sprintf("VM driver does not support migration"),
			VM:           vm,
		}, nil
	}

	// A passthrough guest cannot move: QEMU blocks migration of vfio-pci
	// devices, and the destination would take its own hardware at the same BDFs
	// away from its host.
	if len(vm.config.PCIPassthroughDevices) > 0 {
		err := fmt.Errorf("%w: VM %s holds host devices and cannot be migrated", ErrPCIPassthrough, vm.ID())
		return &VMOperationResponse{Success: false, ErrorMessage: err.Error(), VM: vm}, err
	}

	// Get target node from params
	targetNode := params["target_node"]
	if targetNode == "" {
		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: "Target node not specified for migration",
			VM:           vm,
		}, nil
	}

	// Get migration type from params (default to "live" if supported)
	migrationType := params["migration_type"]
	if !ValidMigrationType(migrationType) {
		err := fmt.Errorf("unsupported migration_type %q", migrationType)
		return &VMOperationResponse{Success: false, ErrorMessage: err.Error(), VM: vm}, err
	}
	if migrationType == "" {
		migrationType = "live"
	}

	// Same-VM concurrency guard: claim the VM for migration under its own lock so
	// a second concurrent migrateVM on the same VM is cleanly rejected rather than
	// opening a competing QMP migration session. prevState is restored (deferred)
	// on any non-success so a rejected/aborted attempt never strands the VM in
	// StateMigrating (which would make it permanently un-migratable).
	vm.mutex.Lock()
	if vm.state == StateMigrating {
		vm.mutex.Unlock()
		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: fmt.Sprintf("VM %s migration already in progress", vm.ID()),
			VM:           vm,
		}, nil
	}
	prevState := vm.state
	vm.state = StateMigrating
	vm.mutex.Unlock()

	migrated := false
	defer func() {
		if !migrated {
			vm.mutex.Lock()
			if vm.state == StateMigrating {
				vm.state = prevState
			}
			vm.mutex.Unlock()
		}
	}()

	// Block (non-shared storage) migration has its own flow: the target stands up
	// a dest with its OWN disk + NBD export and the source drive-mirrors into it.
	if migrationType == "block" {
		resp, berr := m.migrateBlockCrossNode(ctx, vm, driver, targetNode, params)
		if resp != nil && resp.Success {
			migrated = true // VM handed off to targetNode; do not restore state
		}
		return resp, berr
	}

	// Resolve the QEMU migration URI before touching VM state. An explicit uri
	// (params["uri"]) is honored as-is (same-host tests / manual cross-box);
	// otherwise the target node's advertised migration_addr is resolved and the
	// target is asked to stand up an incoming endpoint. This replaces the old
	// bug of passing a bare node id to the driver as if it were a QEMU URI.
	uri := params["uri"]
	if uri == "" {
		resolved, rerr := m.resolveMigrationURI(ctx, vm, driver, targetNode)
		if rerr != nil {
			return &VMOperationResponse{
				Success:      false,
				ErrorMessage: fmt.Sprintf("resolve migration target %q: %v", targetNode, rerr),
				VM:           vm,
			}, rerr
		}
		uri = resolved
		params["uri"] = uri
	}
	// The URI reaches QMP `migrate` verbatim: refuse anything but
	// tcp:<host>:<port> (exec:, unix:, fd:, file: would run commands or touch
	// host paths on this node).
	if err := ValidateMigrationURI(uri); err != nil {
		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: err.Error(),
			VM:           vm,
		}, err
	}

	// (VM was already claimed as StateMigrating by the concurrency guard above.)

	// Emit migration started event
	m.emitEvent(VMEvent{
		Type:      VMEventMigrating,
		VM:        vm,
		Timestamp: time.Now(),
		NodeID:    vm.NodeID(),
		Message:   fmt.Sprintf("Starting %s migration to node %s", migrationType, targetNode),
	})

	// Call driver to migrate the VM. Pass the resolved QEMU URI (params["uri"]
	// carries it too); never the bare node id.
	err := driver.Migrate(ctx, vm.ID(), uri, params)
	if err != nil {
		// State is restored to prevState by the deferred guard cleanup.
		errorMessage := fmt.Sprintf("Failed to migrate VM: %v", err)
		m.emitEvent(VMEvent{
			Type:      VMEventError,
			VM:        vm,
			Timestamp: time.Now(),
			NodeID:    vm.NodeID(),
			Message:   errorMessage,
		})

		return &VMOperationResponse{
			Success:      false,
			ErrorMessage: errorMessage,
			VM:           vm,
		}, err
	}

	// The VM now runs on targetNode; this (source) node retires it from its manager
	// map so it no longer lists/routes a guest that has moved away. The destination
	// registers it on its side (registerMigratedDest); the source DB row is removed
	// by the migrate route. Disks are left untouched -- for shared storage the disk
	// is the running dest's disk.
	oldNodeID := vm.NodeID()
	migrated = true // success: VM handed off to targetNode; skip deferred state restore
	m.forgetVM(vm.ID())

	// Emit migrated event
	m.emitEvent(VMEvent{
		Type:      VMEventMigrated,
		VM:        vm,
		Timestamp: time.Now(),
		NodeID:    targetNode,
		Message:   fmt.Sprintf("VM migrated from node %s to %s", oldNodeID, targetNode),
	})

	log.Printf("Migrated VM %s from node %s to %s", vm.ID(), oldNodeID, targetNode)

	return &VMOperationResponse{
		Success: true,
		VM:      vm,
		Data: map[string]string{
			"source_node":     oldNodeID,
			"target_node":     targetNode,
			"migration_type":  migrationType,
			"completion_time": time.Now().Format(time.RFC3339),
		},
	}, nil
}

// IncomingMigrationRequest is the body a migration source POSTs to a target's
// /internal/migrate/incoming endpoint to have it stand up a destination qemu.
// DiskPath is the source's absolute disk path, opened directly by the target
// over shared storage (same filesystem); Config mirrors the source so the
// destination's qemu args match exactly (required for memory-only migration).
type IncomingMigrationRequest struct {
	VMID     string   `json:"vm_id"`
	DiskPath string   `json:"disk_path"`
	Config   VMConfig `json:"config"`
	// Block requests non-shared-storage (block) migration: the target creates its
	// OWN disk of DiskSizeBytes and returns an nbd:// URI (built with AdvertiseHost,
	// the address the source reaches it on) for the source to drive-mirror into.
	// DiskPath is unused in block mode. AdvertiseHost is also the only address
	// the target should bind its incoming migration listener (and NBD export)
	// to, in both modes: never all interfaces.
	Block         bool   `json:"block,omitempty"`
	DiskSizeBytes int64  `json:"disk_size_bytes,omitempty"`
	AdvertiseHost string `json:"advertise_host,omitempty"`
	// TargetNodeID is the node id the source is moving the VM TO (its own label for
	// this destination). The dest records it as the migrated VM's node_id so its
	// manager/DB list the guest under the right node after cutover.
	TargetNodeID string `json:"target_node_id,omitempty"`

	// OrganizationID carries the VM's owning organization to the destination
	// so the migrated row keeps its tenant attribution across the fabric hop;
	// without it, the dest row lands NULL-org'd and disappears from its own
	// tenant under org scoping.
	OrganizationID string `json:"organization_id,omitempty"`
}

// IncomingMigrationResponse returns the port the destination qemu is listening
// on for the incoming migration stream. The source builds the QEMU URI as
// tcp:<migration_addr host>:<port>.
type IncomingMigrationResponse struct {
	Port int `json:"port"`
	// NBDURI is set for block migration: the source drive-mirrors the VM disk here
	// (the dest's own disk, exposed writable over NBD).
	NBDURI string `json:"nbd_uri,omitempty"`
}

// resolveMigrationURI turns a target node id into a QEMU migration URI: it reads
// the node's migration_addr label from the scheduler inventory, then asks that
// node's /internal/migrate/incoming endpoint to launch a destination and report
// its listening port.
func (m *VMManager) resolveMigrationURI(ctx context.Context, vm *VM, driver VMDriver, targetNode string) (string, error) {
	addr := m.migrationPeerAddr(targetNode) // NOVACRON_PEERS resolution
	if addr == "" && m.scheduler != nil {
		if node, err := m.scheduler.GetNode(targetNode); err == nil && node.Labels != nil {
			addr = node.Labels["migration_addr"]
		}
	}
	if addr == "" {
		return "", fmt.Errorf("no migration address for node %q (register it via NOVACRON_PEERS or pass an explicit uri)", targetNode)
	}
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return "", fmt.Errorf("bad migration_addr %q: %w", addr, err)
	}
	if err := checkSplitMigrationHost(host); err != nil {
		return "", fmt.Errorf("bad migration_addr %q: %w", addr, err)
	}

	info, err := driver.GetInfo(ctx, vm.ID())
	if err != nil {
		return "", fmt.Errorf("source vm info: %w", err)
	}
	destCfg := vm.config
	if kd, ok := driver.(*KVMDriverEnhanced); ok {
		destCfg = migrationDestConfig(vm.config, kd, vm.ID(), nil)
	}
	// Wire org: the VM row's org (validated non-NULL for any session this
	// came through) trumps the config-side TenantID on the destination's
	// register INSERT, so org follows the VM across the fabric hop.
	orgID := vm.config.OrganizationID
	port, err := requestIncomingMigration(ctx, addr, IncomingMigrationRequest{
		VMID:           vm.ID(),
		DiskPath:       info.RootFS,
		Config:         destCfg,
		TargetNodeID:   targetNode,
		OrganizationID: orgID,
		AdvertiseHost:  migrationHostLiteral(host),
	})
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("tcp:%s:%d", migrationHostLiteral(host), port), nil
}

// migrationCredentialForTarget is the credential for a node-to-node request
// to targetNodeID, in the api-server's nodeCredential order: the target's own
// NOVACRON_NODE_SECRETS entry (last entry wins on duplicates), else the
// fabric-wide NOVACRON_MIGRATION_SECRET. ok=false means none is configured.
func migrationCredentialForTarget(targetNodeID string) (string, bool) {
	targetNodeID = strings.TrimSpace(targetNodeID)
	var nodeSecret string
	for _, entry := range strings.Split(os.Getenv("NOVACRON_NODE_SECRETS"), ",") {
		id, secret, ok := strings.Cut(strings.TrimSpace(entry), "=")
		if !ok || strings.TrimSpace(id) != targetNodeID {
			continue
		}
		if secret = strings.TrimSpace(secret); secret != "" {
			nodeSecret = secret
		}
	}
	if nodeSecret != "" {
		return nodeSecret, true
	}
	if secret := os.Getenv("NOVACRON_MIGRATION_SECRET"); secret != "" {
		return secret, true
	}
	return "", false
}

// setMigrationCredential sets X-Migration-Secret on every node-to-node request
// backend/core sends; all such requests must go through it.
func setMigrationCredential(req *http.Request, targetNodeID string) {
	if secret, ok := migrationCredentialForTarget(targetNodeID); ok {
		req.Header.Set("X-Migration-Secret", secret)
	}
}

// requestIncomingMigration POSTs req to the target node's incoming-migration
// endpoint and returns the destination's listening port.
func requestIncomingMigration(ctx context.Context, addr string, req IncomingMigrationRequest) (int, error) {
	body, _ := json.Marshal(req)
	url := netutil.PeerURL(addr, "/internal/migrate/incoming")
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return 0, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	setMigrationCredential(httpReq, req.TargetNodeID)
	resp, err := netutil.PeerHTTPClient().Do(httpReq)
	if err != nil {
		return 0, fmt.Errorf("incoming RPC to %s: %w", addr, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return 0, fmt.Errorf("incoming RPC %s: %s: %s", addr, resp.Status, strings.TrimSpace(string(b)))
	}
	var out IncomingMigrationResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return 0, fmt.Errorf("decode incoming RPC response: %w", err)
	}
	if out.Port <= 0 {
		return 0, fmt.Errorf("incoming RPC returned no port")
	}
	return out.Port, nil
}

// migrateBlockCrossNode performs non-shared-storage (block) migration to
// targetNode: it asks the target to stand up a destination with its OWN disk +
// an NBD export, then drive-mirrors the disk there and cuts over RAM. Requires a
// KVMDriverEnhanced source. The target address comes from params["target_addr"]
// (host:port of the dest's HTTP API), falling back to the node's scheduler
// migration_addr label; target_addr is the escape hatch on the canonical server,
// which does not register peer nodes yet.
func (m *VMManager) migrateBlockCrossNode(ctx context.Context, vm *VM, driver VMDriver, targetNode string, params map[string]string) (*VMOperationResponse, error) {
	kd, ok := driver.(*KVMDriverEnhanced)
	if !ok {
		return &VMOperationResponse{Success: false, ErrorMessage: "block migration requires the KVM driver", VM: vm}, nil
	}

	addr := params["target_addr"]
	if addr == "" {
		addr = m.migrationPeerAddr(targetNode) // NOVACRON_PEERS resolution
	}
	if addr == "" && m.scheduler != nil {
		if node, err := m.scheduler.GetNode(targetNode); err == nil && node.Labels != nil {
			addr = node.Labels["migration_addr"]
		}
	}
	if addr == "" {
		return &VMOperationResponse{Success: false, ErrorMessage: "no target address for block migration (pass target_addr or register the node via NOVACRON_PEERS)", VM: vm}, nil
	}
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return &VMOperationResponse{Success: false, ErrorMessage: fmt.Sprintf("bad target addr %q: %v", addr, err), VM: vm}, err
	}
	if err := checkSplitMigrationHost(host); err != nil {
		return &VMOperationResponse{Success: false, ErrorMessage: fmt.Sprintf("bad target addr %q: %v", addr, err), VM: vm}, err
	}

	info, err := driver.GetInfo(ctx, vm.ID())
	if err != nil {
		return &VMOperationResponse{Success: false, ErrorMessage: fmt.Sprintf("source vm info: %v", err), VM: vm}, err
	}
	sizeBytes, err := sourceDiskVirtualSize(ctx, info.RootFS)
	if err != nil {
		return &VMOperationResponse{Success: false, ErrorMessage: fmt.Sprintf("source disk size: %v", err), VM: vm}, err
	}

	port, nbdURI, err := requestIncomingBlockMigration(ctx, addr, IncomingMigrationRequest{
		VMID: vm.ID(), Config: migrationDestConfig(vm.config, kd, vm.ID(), params), Block: true, DiskSizeBytes: sizeBytes, AdvertiseHost: migrationHostLiteral(host),
		TargetNodeID: targetNode,
	})
	if err != nil {
		return &VMOperationResponse{Success: false, ErrorMessage: fmt.Sprintf("target incoming (block): %v", err), VM: vm}, err
	}
	ramURI := fmt.Sprintf("tcp:%s:%d", migrationHostLiteral(host), port)

	vm.mutex.Lock()
	vm.state = StateMigrating
	vm.mutex.Unlock()
	m.emitEvent(VMEvent{Type: VMEventMigrating, VM: vm, Timestamp: time.Now(), NodeID: vm.NodeID(),
		Message: fmt.Sprintf("Starting block migration to node %s", targetNode)})

	if _, _, err := kd.migrateBlockWithStats(ctx, vm.ID(), ramURI, nbdURI, params); err != nil {
		vm.mutex.Lock()
		vm.state = StateRunning
		vm.mutex.Unlock()
		// The dest already stood up its own disk + qemu; a source-side failure
		// (bad compression parameters, mirror error) must release it NOW rather
		// than leaving a locked, unreferenced dest until the 10-minute watchdog.
		abortIncomingDest(addr, targetNode, vm.ID())
		msg := fmt.Sprintf("Failed to block-migrate VM: %v", err)
		m.emitEvent(VMEvent{Type: VMEventError, VM: vm, Timestamp: time.Now(), NodeID: vm.NodeID(), Message: msg})
		return &VMOperationResponse{Success: false, ErrorMessage: msg, VM: vm}, err
	}

	oldNodeID := vm.NodeID()
	m.forgetVM(vm.ID()) // VM now runs on targetNode; source retires it (see shared path)
	m.emitEvent(VMEvent{Type: VMEventMigrated, VM: vm, Timestamp: time.Now(), NodeID: targetNode,
		Message: fmt.Sprintf("VM block-migrated from node %s to %s", oldNodeID, targetNode)})
	log.Printf("Block-migrated VM %s from node %s to %s", vm.ID(), oldNodeID, targetNode)
	return &VMOperationResponse{Success: true, VM: vm, Data: map[string]string{
		"source_node": oldNodeID, "target_node": targetNode, "migration_type": "block"}}, nil
}

// migrationDestConfig copies the source VM's config for an incoming-migration
// request, adding the accel/CPU the source actually launched with so the
// destination can match it. A dest that picks its own accel (e.g. KVM host
// against a TCG cortex-a72 source) fails the CPU-state load outright
// ("cpreg_vmstate_array_len" mismatch, observed live).
func migrationDestConfig(cfg VMConfig, kd *KVMDriverEnhanced, vmID string, params map[string]string) VMConfig {
	hints := kd.MigrationCPUHints(vmID)
	comp := strings.TrimSpace(params["compression"])
	if len(hints) == 0 {
		// Both the launch.json fast path and the live-process /proc/<pid>/cmdline
		// fallback (novacron-z59) came up empty -- the source's own process is
		// gone or unreadable. The destination will pick its own host default,
		// which silently risks the exact cross-accel CPU-state load failure
		// this function exists to prevent; at minimum, say so.
		log.Printf("migration CPU hints for %s: accel/CPU pair could not be determined (no launch.json, source process unreadable); destination will pick its own default and may mismatch the source", vmID)
		if comp == "" || comp == "none" {
			return cfg
		}
	}
	tags := make(map[string]string, len(cfg.Tags)+6)
	for k, v := range cfg.Tags {
		tags[k] = v
	}
	if v := hints["accel"]; v != "" {
		tags["migrate.accel"] = v
	}
	if v := hints["cpu_model"]; v != "" {
		tags["migrate.cpu_model"] = v
	}
	// The destination must enable the SAME compression before accepting the
	// stream (see completeDeferredIncoming); advertise the mode and its knobs.
	if comp != "" && comp != "none" {
		tags["migrate.compression"] = comp
		if v := strings.TrimSpace(params["multifd_channels"]); v != "" {
			tags["migrate.multifd_channels"] = v
		}
		if v := strings.TrimSpace(params["multifd_compression_level"]); v != "" {
			tags["migrate.multifd_compression_level"] = v
		}
		if v := strings.TrimSpace(params["xbzrle_cache_size"]); v != "" {
			tags["migrate.xbzrle_cache_size"] = v
		}
	}
	cfg.Tags = tags
	return cfg
}

// abortIncomingDest tells a migration destination to release a half-started
// incoming VM (see the dest's /internal/migrate/abort handler). Retries a
// few times with backoff -- a single lost/timed-out attempt used to degrade
// straight to the 10-minute no-resume watchdog with no second chance
// (novacron-nxy; evictStaleIncomingDestLocked is the other half of that fix,
// a dest-side pre-flight that no longer needs the abort to have landed
// before a retry). Still best-effort: the watchdog remains the backstop if
// every attempt is lost.
func abortIncomingDest(addr, targetNodeID, vmID string) {
	body, _ := json.Marshal(map[string]string{"vm_id": vmID})
	const attempts = 3
	backoff := time.Second
	var lastErr error
	for attempt := 1; attempt <= attempts; attempt++ {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, netutil.PeerURL(addr, "/internal/migrate/abort"), bytes.NewReader(body))
		if err != nil {
			cancel()
			log.Printf("abort incoming dest %s for %s: build request: %v", addr, vmID, err)
			return
		}
		req.Header.Set("Content-Type", "application/json")
		setMigrationCredential(req, targetNodeID)
		resp, err := netutil.PeerHTTPClient().Do(req)
		cancel()
		if err != nil {
			lastErr = err
		} else {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				if attempt > 1 {
					log.Printf("abort incoming dest %s for %s: succeeded on attempt %d/%d", addr, vmID, attempt, attempts)
				}
				return
			}
			lastErr = fmt.Errorf("%s", resp.Status)
		}
		if attempt < attempts {
			time.Sleep(backoff)
			backoff *= 2
		}
	}
	log.Printf("abort incoming dest %s for %s: failed after %d attempts (dest's no-resume watchdog is the backstop): %v", addr, vmID, attempts, lastErr)
}

// requestIncomingBlockMigration POSTs a block IncomingMigrationRequest and returns
// the destination's RAM port and the nbd:// URI to drive-mirror the disk into.
func requestIncomingBlockMigration(ctx context.Context, addr string, req IncomingMigrationRequest) (int, string, error) {
	body, _ := json.Marshal(req)
	url := netutil.PeerURL(addr, "/internal/migrate/incoming")
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return 0, "", err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	setMigrationCredential(httpReq, req.TargetNodeID)
	resp, err := netutil.PeerHTTPClient().Do(httpReq)
	if err != nil {
		return 0, "", fmt.Errorf("incoming block RPC to %s: %w", addr, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return 0, "", fmt.Errorf("incoming block RPC %s: %s: %s", addr, resp.Status, strings.TrimSpace(string(b)))
	}
	var out IncomingMigrationResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return 0, "", fmt.Errorf("decode incoming block RPC response: %w", err)
	}
	if out.Port <= 0 || out.NBDURI == "" {
		return 0, "", fmt.Errorf("incoming block RPC returned no port/nbd uri")
	}
	return out.Port, out.NBDURI, nil
}

// Public API methods for external calls

// StartVM starts a VM by ID
func (m *VMManager) StartVM(ctx context.Context, vmID string) error {
	vm, err := m.GetVM(vmID)
	if err != nil {
		return err
	}

	driver, err := m.getDriverForVM(vm)
	if err != nil {
		return err
	}

	response, err := m.startVM(ctx, vm, driver)
	if err != nil {
		return err
	}

	if !response.Success {
		return fmt.Errorf("failed to start VM: %s", response.ErrorMessage)
	}

	return nil
}

// StopVM stops a VM by ID
func (m *VMManager) StopVM(ctx context.Context, vmID string) error {
	vm, err := m.GetVM(vmID)
	if err != nil {
		return err
	}

	driver, err := m.getDriverForVM(vm)
	if err != nil {
		return err
	}

	response, err := m.stopVM(ctx, vm, driver)
	if err != nil {
		return err
	}

	if !response.Success {
		return fmt.Errorf("failed to stop VM: %s", response.ErrorMessage)
	}

	return nil
}

// RestartVM restarts a VM by ID
func (m *VMManager) RestartVM(ctx context.Context, vmID string) error {
	vm, err := m.GetVM(vmID)
	if err != nil {
		return err
	}

	driver, err := m.getDriverForVM(vm)
	if err != nil {
		return err
	}

	response, err := m.restartVM(ctx, vm, driver)
	if err != nil {
		return err
	}

	if !response.Success {
		return fmt.Errorf("failed to restart VM: %s", response.ErrorMessage)
	}

	return nil
}

// PauseVM pauses a VM by ID
func (m *VMManager) PauseVM(ctx context.Context, vmID string) error {
	vm, err := m.GetVM(vmID)
	if err != nil {
		return err
	}

	driver, err := m.getDriverForVM(vm)
	if err != nil {
		return err
	}

	response, err := m.pauseVM(ctx, vm, driver)
	if err != nil {
		return err
	}

	if !response.Success {
		return fmt.Errorf("failed to pause VM: %s", response.ErrorMessage)
	}

	return nil
}

// ResumeVM resumes a VM by ID
func (m *VMManager) ResumeVM(ctx context.Context, vmID string) error {
	vm, err := m.GetVM(vmID)
	if err != nil {
		return err
	}

	driver, err := m.getDriverForVM(vm)
	if err != nil {
		return err
	}

	response, err := m.resumeVM(ctx, vm, driver)
	if err != nil {
		return err
	}

	if !response.Success {
		return fmt.Errorf("failed to resume VM: %s", response.ErrorMessage)
	}

	return nil
}

// DeleteVM deletes a VM by ID
func (m *VMManager) DeleteVM(ctx context.Context, vmID string) error {
	vm, err := m.GetVM(vmID)
	if err != nil {
		return err
	}

	driver, err := m.getDriverForVM(vm)
	if err != nil {
		return err
	}

	response, err := m.deleteVM(ctx, vm, driver)
	if err != nil {
		return err
	}

	if !response.Success {
		return fmt.Errorf("failed to delete VM: %s", response.ErrorMessage)
	}

	return nil
}

// Removed duplicate getDriverForVM - using the one from vm_manager.go
