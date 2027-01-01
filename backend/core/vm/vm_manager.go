package vm

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"strings"
	"sync"
	"time"
)

// VMManager manages virtual machines across different drivers
type VMManager struct {
	drivers        map[VMType]VMDriver
	vms            map[string]*VM
	vmsMutex       sync.RWMutex
	driverFactory  VMDriverFactory
	scheduler      *VMScheduler
	eventListeners []VMManagerEventListener
	eventMutex     sync.RWMutex
	vmCache        map[string]VMInfo
	mutex          sync.RWMutex
	ctx            context.Context
	cancel         context.CancelFunc
	config         *VMManagerConfig

	// Resource accounting fields
	allocatedCPU      int
	allocatedMemoryMB int64
	resourceMutex     sync.RWMutex
	tenantQuotas      TenantQuotaConfig
	tenantUsage       map[string]*tenantResourceUsage
	tenantMutex       sync.RWMutex

	// migrationPeers maps a peer node id -> its migration RPC address (host:port),
	// so a migrate request can resolve a bare target_node without an explicit
	// target_addr. Kept OUT of the scheduler on purpose: registering scheduler
	// nodes activates CanAdmitVM and would gate local VM creation on placement.
	migrationPeers   map[string]string
	migrationPeersMu sync.RWMutex
}

// VMManagerConfig contains configuration for the VM manager
type VMManagerConfig struct {
	DefaultDriver   VMType                           `yaml:"default_driver"`
	Drivers         map[VMType]VMDriverConfigManager `yaml:"drivers"`
	Scheduler       VMSchedulerConfig                `yaml:"scheduler"`
	TenantQuota     TenantQuotaConfig                `yaml:"tenant_quota"`
	UpdateInterval  time.Duration                    `yaml:"update_interval"`
	CleanupInterval time.Duration                    `yaml:"cleanup_interval"`
	DefaultVMType   VMType                           `yaml:"default_vm_type"`
	RetentionPeriod time.Duration                    `yaml:"retention_period"`
}

// TenantQuotaLimits defines per-tenant resource limits for VM admission.
type TenantQuotaLimits struct {
	MaxVMs      int   `yaml:"max_vms" json:"max_vms"`
	MaxCPUUnits int   `yaml:"max_cpu_units" json:"max_cpu_units"`
	MaxMemoryMB int64 `yaml:"max_memory_mb" json:"max_memory_mb"`
}

// TenantQuotaConfig defines default and per-tenant quota overrides.
type TenantQuotaConfig struct {
	Default   TenantQuotaLimits            `yaml:"default" json:"default"`
	Overrides map[string]TenantQuotaLimits `yaml:"overrides,omitempty" json:"overrides,omitempty"`
}

type tenantResourceUsage struct {
	VMCount  int
	CPUUnits int
	MemoryMB int64
	VMIDs    map[string]struct{}
}

// VMDriverConfigLegacy contains legacy driver-specific configuration (use driver_factory.go VMDriverConfig instead)
type VMDriverConfigLegacy struct {
	Enabled bool
	Config  map[string]interface{}
}

// VMDriverConfigManager contains driver-specific configuration for VM manager
type VMDriverConfigManager struct {
	Enabled bool
	Config  map[string]interface{}
}

// VMSchedulerConfig contains scheduler configuration
type VMSchedulerConfig struct {
	Type   string
	Config map[string]interface{}
}

// VMManagerEventListener defines the interface for VM event listeners
type VMManagerEventListener interface {
	OnVMEvent(event VMEvent)
}

// VMEvent represents an event that occurred on a VM (defined here to avoid import cycles)
// Note: This may conflict with vm_events.go - use conditional compilation or merge definitions

// NewVMManager creates a new VM manager instance
func NewVMManager(config VMManagerConfig) (*VMManager, error) {
	ctx, cancel := context.WithCancel(context.Background())

	manager := &VMManager{
		drivers:        make(map[VMType]VMDriver),
		vms:            make(map[string]*VM),
		driverFactory:  nil, // Will be set later
		eventListeners: make([]VMManagerEventListener, 0),
		vmCache:        make(map[string]VMInfo),
		ctx:            ctx,
		cancel:         cancel,
		tenantQuotas:   normalizeTenantQuotaConfig(config.TenantQuota),
		tenantUsage:    make(map[string]*tenantResourceUsage),
		config:         &config,
	}

	// Initialize driver factory with default config
	// The factory hands its node id to every driver it builds; use this node's
	// cluster id (NOVACRON_NODE_ID, as the api-server's selfNodeID does) unless
	// a driver config names one explicitly.
	driverConfig := DefaultVMDriverConfig(factoryNodeID())
	applyVMDriverFactoryOverrides(&driverConfig, config.Drivers)
	manager.driverFactory = NewVMDriverFactory(driverConfig)

	// Initialize drivers based on config
	for driverType, driverConfig := range config.Drivers {
		if !driverConfig.Enabled {
			continue
		}

		driver, err := manager.createDriverForType(driverType, driverConfig.Config)
		if err != nil {
			log.Printf("Failed to create driver %s: %v", driverType, err)
			continue
		}

		manager.drivers[driverType] = driver
		log.Printf("Initialized driver: %s", driverType)
	}

	// Initialize scheduler if configured
	if config.Scheduler.Type != "" {
		schedulerConfig := SchedulerConfig{
			Policy:                 SchedulerPolicyRoundRobin,
			EnableResourceChecking: true,
			EnableAntiAffinity:     false,
			EnableNodeLabels:       false,
			MaxVMsPerNode:          10,
		}
		scheduler := NewVMScheduler(schedulerConfig)
		manager.scheduler = scheduler
	}

	return manager, nil
}

func applyVMDriverFactoryOverrides(
	driverConfig *VMDriverConfig,
	drivers map[VMType]VMDriverConfigManager,
) {
	if driverConfig == nil {
		return
	}

	if driver, ok := drivers[VMTypeKVM]; ok {
		if nodeID, ok := driver.Config["node_id"].(string); ok && nodeID != "" {
			driverConfig.NodeID = nodeID
		}
		if qemuPath, ok := driver.Config["qemu_path"].(string); ok && qemuPath != "" {
			driverConfig.QEMUBinaryPath = qemuPath
		}
		if vmPath, ok := driver.Config["vm_path"].(string); ok && vmPath != "" {
			driverConfig.VMBasePath = vmPath
		}
		if vmPath, ok := driver.Config["base_path"].(string); ok && vmPath != "" {
			driverConfig.VMBasePath = vmPath
		}
	}

	if driver, ok := drivers[VMTypeProcess]; ok {
		if processBasePath, ok := driver.Config["base_path"].(string); ok && processBasePath != "" {
			driverConfig.ProcessBasePath = processBasePath
		}
	}
}

// createDriver creates a driver instance based on type and config
// Delegates to createDriverForType to avoid duplication

// createScheduler creates a scheduler instance based on config
func createScheduler(config VMSchedulerConfig) (*VMScheduler, error) {
	// For now, return a basic scheduler
	// This can be expanded to support different scheduler types
	scheduler := NewVMScheduler(SchedulerConfig{
		Policy: SchedulerPolicyRoundRobin,
	})
	return scheduler, nil
}

// emitEvent emits a VM event to all registered listeners
func (m *VMManager) emitEvent(event VMEvent) {
	m.eventMutex.RLock()
	listeners := make([]VMManagerEventListener, len(m.eventListeners))
	copy(listeners, m.eventListeners)
	m.eventMutex.RUnlock()

	for _, listener := range listeners {
		go func(l VMManagerEventListener) {
			defer func() {
				if r := recover(); r != nil {
					log.Printf("VMManager: Event listener panicked: %v", r)
				}
			}()
			l.OnVMEvent(event)
		}(listener)
	}
}

// Start starts the VM manager
func (m *VMManager) Start() error { // Assuming m is *VMManager defined elsewhere
	log.Println("Starting VM manager")

	// Start the update loop
	go m.updateLoop()

	// Start the cleanup loop
	go m.cleanupLoop()

	return nil
}

// Stop stops the VM manager
func (m *VMManager) Stop() error {
	log.Println("Stopping VM manager")

	m.cancel() // Assuming cancel is part of the VMManager struct defined elsewhere

	return nil
}

// AddEventListener adds an event listener
func (m *VMManager) AddEventListener(listener VMManagerEventListener) { // Assuming VMManagerEventListener is defined elsewhere
	m.eventMutex.Lock() // Assuming eventMutex is part of VMManager struct
	defer m.eventMutex.Unlock()

	m.eventListeners = append(m.eventListeners, listener) // Assuming eventListeners is part of VMManager struct
}

// RemoveEventListener removes an event listener
func (m *VMManager) RemoveEventListener(listener VMManagerEventListener) {
	m.eventMutex.Lock()
	defer m.eventMutex.Unlock()

	for i, l := range m.eventListeners {
		if fmt.Sprintf("%p", l) == fmt.Sprintf("%p", listener) {
			m.eventListeners = append(m.eventListeners[:i], m.eventListeners[i+1:]...)
			break
		}
	}
}

// GetVM returns a VM by ID
func (m *VMManager) GetVM(vmID string) (*VM, error) { // Assuming VM is defined elsewhere
	m.vmsMutex.RLock() // Assuming vmsMutex is part of VMManager struct
	defer m.vmsMutex.RUnlock()

	vm, exists := m.vms[vmID] // Assuming vms map is part of VMManager struct
	if !exists {
		return nil, fmt.Errorf("VM %s not found: %w", vmID, ErrVMNotFound)
	}

	return vm, nil
}

// ListVMs returns all VMs
func (m *VMManager) ListVMs() map[string]*VM {
	m.vmsMutex.RLock()
	defer m.vmsMutex.RUnlock()

	result := make(map[string]*VM, len(m.vms))
	for id, vm := range m.vms {
		result[id] = vm
	}

	return result
}

// ListVMsByState returns all VMs with a specific state
func (m *VMManager) ListVMsByState(state VMState) []*VM { // Assuming VMState is defined elsewhere
	m.vmsMutex.RLock()
	defer m.vmsMutex.RUnlock()

	result := make([]*VM, 0)
	for _, vm := range m.vms {
		// Corrected comparison: Use vm.State() method
		if vm.State() == state { // Use method call
			result = append(result, vm)
		}
	}

	return result
}

// ListVMsByNode returns all VMs on a specific node
func (m *VMManager) ListVMsByNode(nodeID string) []*VM {
	m.vmsMutex.RLock()
	defer m.vmsMutex.RUnlock()

	result := make([]*VM, 0)
	for _, vm := range m.vms {
		// Corrected comparison: Use vm.NodeID() method (assuming it exists)
		if vm.NodeID() == nodeID { // Use method call
			result = append(result, vm)
		}
	}

	return result
}

// CountVMsByState counts VMs by state
func (m *VMManager) CountVMsByState() map[VMState]int {
	m.vmsMutex.RLock()
	defer m.vmsMutex.RUnlock()

	result := make(map[VMState]int)
	for _, vm := range m.vms {
		result[vm.State()]++ // Use method call
	}

	return result
}

// getDriver gets a driver for a VM type
func (m *VMManager) getDriver(config VMConfig) (VMDriver, error) { // Takes VMConfig now
	if m.driverFactory == nil { // Assuming driverFactory is part of VMManager struct
		return nil, errors.New("no driver factory configured")
	}

	normalized := config
	normalizeVMType(&normalized)

	return m.driverFactory(normalized) // Pass config
}

// GetDriverForConfig is an exported helper to obtain a driver for a VM config
func (m *VMManager) GetDriverForConfig(config VMConfig) (VMDriver, error) {
	return m.getDriver(config)
}

// checkDriverAvailability checks if a driver is available for a VM type
func (m *VMManager) checkDriverAvailability(config VMConfig) error { // Takes VMConfig now
	_, err := m.getDriver(config)
	return err
}

// listAvailableVMTypes lists all available VM types
func (m *VMManager) listAvailableVMTypes() []VMType { // Assuming VMType is defined elsewhere
	// Define the standard VM types to check
	standardTypes := []VMType{
		VMTypeContainer,
		VMTypeContainerd,
		VMTypeKVM,
		VMTypeProcess,
	}

	// Check which ones have working drivers
	availableTypes := make([]VMType, 0)
	for _, vmType := range standardTypes {
		// Create config with correct Type field for driver check
		config := VMConfig{Type: vmType}
		// Check if driver is available for this specific type
		if m.checkDriverAvailability(config) == nil {
			availableTypes = append(availableTypes, vmType)
		}
	}

	return availableTypes
}

// createDriverForType creates a driver for the specified type
func (m *VMManager) createDriverForType(vmType VMType, config map[string]interface{}) (VMDriver, error) {
	switch vmType {
	case VMTypeKVM:
		return NewKVMDriver(config)
	case VMTypeContainer:
		return NewContainerDriver(config)
	case VMTypeContainerd:
		return NewContainerdDriver(config)
	case VMTypeProcess:
		return NewProcessDriver(config)
	default:
		return nil, fmt.Errorf("unsupported driver type: %s", vmType)
	}
}

// NewKVMDriverStub creates a stub KVM driver
func NewKVMDriverStub(config map[string]interface{}) (VMDriver, error) {
	return nil, fmt.Errorf("KVM driver not yet implemented")
}

// updateLoop runs the VM update loop - polls driver state and syncs local cache
func (m *VMManager) updateLoop() {
	updateInterval := time.Duration(30 * time.Second)
	if m.config != nil && m.config.UpdateInterval > 0 {
		updateInterval = m.config.UpdateInterval
	}
	ticker := time.NewTicker(updateInterval)
	defer ticker.Stop()

	log.Println("VM Manager update loop started")

	for {
		select {
		case <-m.ctx.Done():
			log.Println("VM Manager update loop stopped")
			return
		case <-ticker.C:
			m.syncVMStates()
		}
	}
}

// cleanupLoop runs the VM cleanup loop - removes stale entries and reclaims resources
func (m *VMManager) cleanupLoop() {
	cleanupInterval := time.Duration(5 * time.Minute)
	if m.config != nil && m.config.CleanupInterval > 0 {
		cleanupInterval = m.config.CleanupInterval
	}
	ticker := time.NewTicker(cleanupInterval)
	defer ticker.Stop()

	log.Println("VM Manager cleanup loop started")

	for {
		select {
		case <-m.ctx.Done():
			log.Println("VM Manager cleanup loop stopped")
			return
		case <-ticker.C:
			m.cleanupStaleResources()
		}
	}
}

// syncVMStates iterates all managed VMs and reconciles their state with the driver
func (m *VMManager) syncVMStates() {
	m.vmsMutex.RLock()
	vms := make([]*VM, 0, len(m.vms))
	for _, vm := range m.vms {
		vms = append(vms, vm)
	}
	m.vmsMutex.RUnlock()

	for _, vm := range vms {
		driver, err := m.getDriverForVM(vm)
		if err != nil {
			log.Printf("VM %s: no driver available for state sync: %v", vm.config.ID, err)
			continue
		}

		ctx, cancel := context.WithTimeout(m.ctx, 10*time.Second)
		driverState, err := driver.GetStatus(ctx, vm.config.ID)
		cancel()
		if err != nil {
			log.Printf("VM %s: failed to get driver status: %v", vm.config.ID, err)
			continue
		}

		localState := vm.State()
		if driverState != localState {
			log.Printf("VM %s: state drift detected (local=%s, driver=%s), reconciling",
				vm.config.ID, localState, driverState)
			// Update local VM state to match driver
			vm.SetState(driverState)
			// Update cache
			m.mutex.Lock()
			if info, ok := m.vmCache[vm.config.ID]; ok {
				info.State = driverState
				m.vmCache[vm.config.ID] = info
			}
			m.mutex.Unlock()
			m.emitEvent(VMEvent{
				Type:      VMEventUpdated,
				VM:        vm,
				Timestamp: time.Now(),
				NodeID:    "",
				Message:   "State reconciled with driver",
				Data:      map[string]interface{}{"old_state": localState, "new_state": driverState},
			})
		}
	}
}

// cleanupStaleResources removes VMs that are in terminal states and cleans up cache
func (m *VMManager) cleanupStaleResources() {
	m.mutex.Lock()
	for vmID, info := range m.vmCache {
		if info.State == StateDeleting {
			delete(m.vmCache, vmID)
			log.Printf("Cleaned up stale cache entry for VM %s (state: %s)", vmID, info.State)
		}
	}
	m.mutex.Unlock()

	// NOTE: Failed VMs (StateFailed) are retained in cache for operator inspection.
	// Only VMs in StateDeleting (deliberate removal) are reaped.
}

// AddVM adds a VM to the manager
func (m *VMManager) AddVM(vm *VM) {
	m.vmsMutex.Lock()
	defer m.vmsMutex.Unlock()
	config := vm.Config()
	m.vms[config.ID] = vm
}

// stoppedLoader is a driver that can resume managing a VM stopped before this
// process started (KVMDriverEnhanced.LoadStopped).
type stoppedLoader interface {
	LoadStopped(config VMConfig) error
}

// Restore resumes managing a VM this node already owns after a process restart.
// running says its guest process is still alive (the driver adopts it);
// otherwise the driver reloads it from disk so it can be started and deleted.
// Its resources are accounted as at create time, without quota checks: the VM
// already exists. A VM the manager already knows is left alone.
func (m *VMManager) Restore(config VMConfig, running bool) error {
	if _, err := m.GetVM(config.ID); err == nil {
		return nil
	}
	vm, err := NewVM(config)
	if err != nil {
		return err
	}
	if running {
		vm.SetState(StateRunning)
	} else {
		driver, err := m.getDriverForVM(vm)
		if err != nil {
			return err
		}
		loader, ok := driver.(stoppedLoader)
		if !ok {
			return fmt.Errorf("VM %s: driver %T cannot reload a stopped VM", config.ID, driver)
		}
		if err := loader.LoadStopped(config); err != nil {
			return err
		}
		vm.SetState(StateStopped)
	}

	m.vmsMutex.Lock()
	m.vms[vm.ID()] = vm
	m.vmsMutex.Unlock()

	cpuUnits := cpuAllocationForVM(vm)
	memoryMB := int64(vm.config.MemoryMB)
	m.resourceMutex.Lock()
	m.allocatedCPU += cpuUnits
	m.allocatedMemoryMB += memoryMB
	m.resourceMutex.Unlock()

	if tenantID := strings.TrimSpace(vm.config.TenantID); tenantID != "" {
		m.tenantMutex.Lock()
		usage := m.ensureTenantUsageLocked(tenantID)
		usage.VMCount++
		usage.CPUUnits += cpuUnits
		usage.MemoryMB += memoryMB
		usage.VMIDs[vm.ID()] = struct{}{}
		m.tenantMutex.Unlock()
	}
	return nil
}

// RemoveVM removes a VM from the manager
func (m *VMManager) RemoveVM(vmID string) {
	m.vmsMutex.Lock()
	defer m.vmsMutex.Unlock()
	delete(m.vms, vmID)
}

// GetVMFromCache gets a VM by ID from cache
func (m *VMManager) GetVMFromCache(vmID string) (*VM, bool) {
	m.vmsMutex.RLock()
	defer m.vmsMutex.RUnlock()
	vm, exists := m.vms[vmID]
	return vm, exists
}

// Shutdown gracefully shuts down the VM manager
func (m *VMManager) Shutdown() {
	log.Println("Shutting down VM Manager...")

	// Cancel context to stop all operations
	m.cancel()
	log.Println("VM Manager shutdown complete")
}

// Missing methods expected by API packages

// ListMigrations returns list of VM migrations
func (m *VMManager) ListMigrations(ctx context.Context) ([]*Migration, error) {
	// Stub implementation - return empty list for now
	return []*Migration{}, nil
}

// GetVMStatus returns status of a VM
func (m *VMManager) GetVMStatus(ctx context.Context, vmID string) (*VMStatus, error) {
	// Stub implementation
	return &VMStatus{
		VMID:   vmID,
		Status: "unknown",
	}, nil
}

// GetVMMetrics returns metrics for a VM
func (m *VMManager) GetVMMetrics(ctx context.Context, vmID string) (*VMMetrics, error) {
	// Get the VM first to ensure it exists
	vm, err := m.GetVM(vmID)
	if err != nil {
		return nil, fmt.Errorf("VM not found: %w", err)
	}

	// Get the driver for this VM
	driver, err := m.getDriver(vm.Config())
	if err != nil {
		return nil, fmt.Errorf("failed to get driver for metrics: %w", err)
	}

	// Call driver's GetMetrics which returns *VMInfo
	vmInfo, err := driver.GetMetrics(ctx, vmID)
	if err != nil {
		return nil, fmt.Errorf("failed to get metrics: %w", err)
	}

	// Convert VMInfo to VMMetrics - populate available fields
	metrics := &VMMetrics{
		VMID:      vmID,
		NodeID:    vm.NodeID(),
		Timestamp: time.Now(),
		CPU: CPUMetrics{
			Cores:        vm.config.CPUShares,
			UsagePercent: 0.0, // Placeholder - containerd doesn't provide this yet
		},
		Memory: MemoryMetrics{
			UsedBytes:    int64(vm.config.MemoryMB) * 1024 * 1024, // Convert MB to bytes
			TotalBytes:   int64(vm.config.MemoryMB) * 1024 * 1024,
			UsagePercent: 0.0, // Placeholder
		},
		Disk:    make(map[string]DiskMetrics),
		Network: make(map[string]NetMetrics),
	}

	// Add VMInfo state if available
	if vmInfo != nil {
		metrics.Labels = map[string]string{
			"state": string(vmInfo.State),
			"image": vmInfo.Image,
		}
	}

	return metrics, nil
}

// DefaultVMManagerConfig returns a default VM manager configuration
func DefaultVMManagerConfig() VMManagerConfig {
	return VMManagerConfig{
		DefaultDriver:   VMTypeKVM,
		Drivers:         make(map[VMType]VMDriverConfigManager),
		UpdateInterval:  30 * time.Second,
		CleanupInterval: 5 * time.Minute,
		DefaultVMType:   VMTypeKVM,
		RetentionPeriod: 24 * time.Hour,
		Scheduler: VMSchedulerConfig{
			Type:   "round-robin",
			Config: make(map[string]interface{}),
		},
		TenantQuota: TenantQuotaConfig{
			Overrides: make(map[string]TenantQuotaLimits),
		},
	}
}

func normalizeTenantQuotaConfig(config TenantQuotaConfig) TenantQuotaConfig {
	if config.Overrides == nil {
		config.Overrides = make(map[string]TenantQuotaLimits)
	}
	return config
}

func (m *VMManager) tenantQuotaLimits(tenantID string) TenantQuotaLimits {
	if m == nil {
		return TenantQuotaLimits{}
	}

	tenantID = strings.TrimSpace(tenantID)
	if tenantID != "" {
		if limits, ok := m.tenantQuotas.Overrides[tenantID]; ok {
			return limits
		}
	}

	return m.tenantQuotas.Default
}

func (m *VMManager) reserveTenantResources(vm *VM) error {
	if vm == nil {
		return &VMError{Code: "INVALID_ARGUMENT", Message: "vm is required for tenant accounting", Cause: fmt.Errorf("invalid argument")}
	}

	tenantID := strings.TrimSpace(vm.config.TenantID)
	if tenantID == "" {
		return &VMError{Code: "INVALID_ARGUMENT", Message: "tenant_id is required", Cause: fmt.Errorf("invalid argument")}
	}

	cpuUnits := cpuAllocationForVM(vm)
	memoryMB := int64(vm.config.MemoryMB)
	limits := m.tenantQuotaLimits(tenantID)

	m.tenantMutex.Lock()
	defer m.tenantMutex.Unlock()

	usage := m.ensureTenantUsageLocked(tenantID)
	if err := validateTenantUsageDelta(usage, limits, 1, cpuUnits, memoryMB); err != nil {
		return err
	}

	usage.VMCount++
	usage.CPUUnits += cpuUnits
	usage.MemoryMB += memoryMB
	usage.VMIDs[vm.ID()] = struct{}{}
	return nil
}

func (m *VMManager) releaseTenantResources(vm *VM) {
	if vm == nil {
		return
	}

	tenantID := strings.TrimSpace(vm.config.TenantID)
	if tenantID == "" {
		return
	}

	cpuUnits := cpuAllocationForVM(vm)
	memoryMB := int64(vm.config.MemoryMB)

	m.tenantMutex.Lock()
	defer m.tenantMutex.Unlock()

	usage, ok := m.tenantUsage[tenantID]
	if !ok {
		return
	}

	if _, tracked := usage.VMIDs[vm.ID()]; tracked {
		delete(usage.VMIDs, vm.ID())
		if usage.VMCount > 0 {
			usage.VMCount--
		}
		usage.CPUUnits -= cpuUnits
		if usage.CPUUnits < 0 {
			usage.CPUUnits = 0
		}
		usage.MemoryMB -= memoryMB
		if usage.MemoryMB < 0 {
			usage.MemoryMB = 0
		}
	}

	if usage.VMCount == 0 && usage.CPUUnits == 0 && usage.MemoryMB == 0 {
		delete(m.tenantUsage, tenantID)
	}
}

func (m *VMManager) reserveTenantDelta(tenantID, vmID string, deltaCPU int, deltaMemoryMB int64) error {
	tenantID = strings.TrimSpace(tenantID)
	if tenantID == "" {
		return &VMError{Code: "INVALID_ARGUMENT", Message: "tenant_id is required", Cause: fmt.Errorf("invalid argument")}
	}

	limits := m.tenantQuotaLimits(tenantID)

	m.tenantMutex.Lock()
	defer m.tenantMutex.Unlock()

	usage := m.ensureTenantUsageLocked(tenantID)
	if err := validateTenantUsageDelta(usage, limits, 0, deltaCPU, deltaMemoryMB); err != nil {
		return err
	}

	usage.CPUUnits += deltaCPU
	if usage.CPUUnits < 0 {
		usage.CPUUnits = 0
	}
	usage.MemoryMB += deltaMemoryMB
	if usage.MemoryMB < 0 {
		usage.MemoryMB = 0
	}
	if vmID != "" {
		usage.VMIDs[vmID] = struct{}{}
	}
	return nil
}

func (m *VMManager) releaseTenantDelta(tenantID string, deltaCPU int, deltaMemoryMB int64) {
	tenantID = strings.TrimSpace(tenantID)
	if tenantID == "" {
		return
	}

	m.tenantMutex.Lock()
	defer m.tenantMutex.Unlock()

	usage, ok := m.tenantUsage[tenantID]
	if !ok {
		return
	}

	usage.CPUUnits -= deltaCPU
	if usage.CPUUnits < 0 {
		usage.CPUUnits = 0
	}
	usage.MemoryMB -= deltaMemoryMB
	if usage.MemoryMB < 0 {
		usage.MemoryMB = 0
	}
	if usage.VMCount == 0 && usage.CPUUnits == 0 && usage.MemoryMB == 0 {
		delete(m.tenantUsage, tenantID)
	}
}

func (m *VMManager) ensureTenantUsageLocked(tenantID string) *tenantResourceUsage {
	if usage, ok := m.tenantUsage[tenantID]; ok {
		if usage.VMIDs == nil {
			usage.VMIDs = make(map[string]struct{})
		}
		return usage
	}

	usage := &tenantResourceUsage{VMIDs: make(map[string]struct{})}
	m.tenantUsage[tenantID] = usage
	return usage
}

func validateTenantUsageDelta(usage *tenantResourceUsage, limits TenantQuotaLimits, deltaVMs, deltaCPU int, deltaMemoryMB int64) error {
	if usage == nil {
		usage = &tenantResourceUsage{}
	}

	nextVMs := usage.VMCount + deltaVMs
	nextCPU := usage.CPUUnits + deltaCPU
	nextMemory := usage.MemoryMB + deltaMemoryMB

	if limits.MaxVMs > 0 && nextVMs > limits.MaxVMs {
		return &VMError{
			Code:    "QUOTA_EXCEEDED",
			Message: fmt.Sprintf("tenant VM quota exceeded: limit %d, requested total %d", limits.MaxVMs, nextVMs),
			Cause:   fmt.Errorf("tenant vm quota exceeded"),
		}
	}
	if limits.MaxCPUUnits > 0 && nextCPU > limits.MaxCPUUnits {
		return &VMError{
			Code:    "QUOTA_EXCEEDED",
			Message: fmt.Sprintf("tenant CPU quota exceeded: limit %d, requested total %d", limits.MaxCPUUnits, nextCPU),
			Cause:   fmt.Errorf("tenant cpu quota exceeded"),
		}
	}
	if limits.MaxMemoryMB > 0 && nextMemory > limits.MaxMemoryMB {
		return &VMError{
			Code:    "QUOTA_EXCEEDED",
			Message: fmt.Sprintf("tenant memory quota exceeded: limit %dMB, requested total %dMB", limits.MaxMemoryMB, nextMemory),
			Cause:   fmt.Errorf("tenant memory quota exceeded"),
		}
	}

	return nil
}

// Migration represents a VM migration
type Migration struct {
	ID         string `json:"id"`
	VMID       string `json:"vm_id"`
	SourceNode string `json:"source_node"`
	TargetNode string `json:"target_node"`
	Status     string `json:"status"`
	Progress   int    `json:"progress"`
}

// VMStatus represents VM status information
type VMStatus struct {
	VMID   string `json:"vm_id"`
	Status string `json:"status"`
	CPU    int    `json:"cpu"`
	Memory int64  `json:"memory"`
}

// Note: VMMetrics is defined in vm_metrics.go to avoid duplication

// UpdateVM updates VM configuration for stopped VMs
func (m *VMManager) UpdateVM(ctx context.Context, vmID string, updateSpec VMUpdateSpec) error {
	// Get VM
	vm, err := m.GetVM(vmID)
	if err != nil {
		return &VMError{Code: "VM_NOT_FOUND", Message: fmt.Sprintf("VM %s not found", vmID), Cause: ErrVMNotFound}
	}

	// Check VM state - only allow updates on stopped VMs
	if vm.State() != StateStopped {
		return &VMError{
			Code:    "INVALID_STATE",
			Message: fmt.Sprintf("VM %s is in state %s, can only update stopped VMs", vmID, vm.State()),
			Cause:   ErrInvalidVMState,
		}
	}

	// Get current config for resource accounting
	oldConfig := vm.Config()
	oldCPUUnits := cpuAllocationForConfig(oldConfig)
	oldMemory := int64(oldConfig.MemoryMB)

	// Input validation before applying updates
	if updateSpec.CPU != nil && *updateSpec.CPU <= 0 {
		return &VMError{Code: "INVALID_ARGUMENT", Message: "CPU must be > 0", Cause: fmt.Errorf("invalid argument")}
	}
	if updateSpec.Memory != nil && *updateSpec.Memory <= 0 {
		return &VMError{Code: "INVALID_ARGUMENT", Message: "Memory must be > 0", Cause: fmt.Errorf("invalid argument")}
	}
	if updateSpec.Disk != nil {
		newDiskSize := int(*updateSpec.Disk)
		if newDiskSize < oldConfig.DiskSizeGB {
			return &VMError{Code: "INVALID_ARGUMENT", Message: "Disk shrinking not allowed", Cause: fmt.Errorf("invalid argument")}
		}
		if newDiskSize <= 0 {
			return &VMError{Code: "INVALID_ARGUMENT", Message: "Disk size must be positive", Cause: fmt.Errorf("invalid argument")}
		}
		if newDiskSize > 10240 { // 10TB maximum disk size limit
			return &VMError{Code: "INVALID_ARGUMENT", Message: "Disk size exceeds maximum limit (10TB)", Cause: fmt.Errorf("invalid argument")}
		}
		// Ensure disk expansion is reasonable (no more than 100x increase at once)
		if newDiskSize > oldConfig.DiskSizeGB*100 {
			return &VMError{Code: "INVALID_ARGUMENT", Message: "Disk size increase too large (max 100x current size)", Cause: fmt.Errorf("invalid argument")}
		}
	}

	// Name validation - check for duplicate names if name is being updated
	if updateSpec.Name != nil {
		newName := *updateSpec.Name
		if newName == "" {
			return &VMError{Code: "INVALID_ARGUMENT", Message: "VM name cannot be empty", Cause: fmt.Errorf("invalid argument")}
		}

		// Check if another VM already has this name
		m.vmsMutex.RLock()
		for id, existingVM := range m.vms {
			if id != vmID && existingVM.Name() == newName {
				m.vmsMutex.RUnlock()
				return &VMError{
					Code:    "NAME_CONFLICT",
					Message: fmt.Sprintf("VM name '%s' is already in use by VM %s", newName, id),
					Cause:   fmt.Errorf("duplicate name"),
				}
			}
		}
		m.vmsMutex.RUnlock()
	}

	newConfig := oldConfig
	if updateSpec.Name != nil {
		newConfig.Name = strings.TrimSpace(*updateSpec.Name)
	}
	if updateSpec.CPU != nil {
		newConfig.CPUShares = *updateSpec.CPU
	}
	if updateSpec.Memory != nil {
		newConfig.MemoryMB = int(*updateSpec.Memory)
	}
	if updateSpec.Disk != nil {
		newConfig.DiskSizeGB = int(*updateSpec.Disk)
	}
	if updateSpec.Tags != nil {
		newConfig.Tags = updateSpec.Tags
	}

	newCPUUnits := cpuAllocationForConfig(newConfig)
	newMemory := int64(newConfig.MemoryMB)
	deltaCPUUnits := newCPUUnits - oldCPUUnits
	deltaMemory := newMemory - oldMemory

	tenantReserved := false
	if deltaCPUUnits != 0 || deltaMemory != 0 {
		if err := m.reserveTenantDelta(oldConfig.TenantID, vmID, deltaCPUUnits, deltaMemory); err != nil {
			return err
		}
		tenantReserved = true
	}

	schedulerUpdated := false
	if m.scheduler != nil && vm.NodeID() != "" && vm.ResourceID() != "" {
		if _, ok := m.scheduler.GetActiveAllocations()[vmID]; ok {
			if err := m.scheduler.UpdateReservation(vmID, newConfig); err != nil {
				if tenantReserved {
					m.releaseTenantDelta(oldConfig.TenantID, deltaCPUUnits, deltaMemory)
				}
				return &VMError{
					Code:    "INSUFFICIENT_CAPACITY",
					Message: fmt.Sprintf("updated VM resources exceed node capacity: %v", err),
					Cause:   err,
				}
			}
			schedulerUpdated = true
		}
	}

	// Apply updates using encapsulated method after quota and scheduler checks pass.
	err = vm.ApplyUpdateSpec(updateSpec)
	if err != nil {
		if schedulerUpdated {
			if rollbackErr := m.scheduler.UpdateReservation(vmID, oldConfig); rollbackErr != nil {
				log.Printf("Failed to roll back scheduler reservation for VM %s after update error: %v", vmID, rollbackErr)
			}
		}
		if tenantReserved {
			m.releaseTenantDelta(oldConfig.TenantID, deltaCPUUnits, deltaMemory)
		}
		return &VMError{Code: "UPDATE_FAILED", Message: fmt.Sprintf("Failed to apply update: %v", err), Cause: err}
	}

	// Update resource counters with clamping.
	m.resourceMutex.Lock()
	m.allocatedCPU += deltaCPUUnits
	if m.allocatedCPU < 0 {
		m.allocatedCPU = 0
	}
	m.allocatedMemoryMB += deltaMemory
	if m.allocatedMemoryMB < 0 {
		m.allocatedMemoryMB = 0
	}
	m.resourceMutex.Unlock()

	// Emit update event
	m.emitEvent(VMEvent{
		Type:      VMEventUpdated,
		VM:        vm,
		Timestamp: time.Now(),
		NodeID:    vm.NodeID(),
		Message:   "VM configuration updated",
	})

	log.Printf("Updated VM %s configuration", vmID)
	return nil
}

// MigrateVM migrates a VM to another node
func (m *VMManager) MigrateVM(ctx context.Context, vmID string, targetNode string, options map[string]string) error {
	// Get VM
	vm, err := m.GetVM(vmID)
	if err != nil {
		return &VMError{Code: "VM_NOT_FOUND", Message: fmt.Sprintf("VM %s not found", vmID), Cause: ErrVMNotFound}
	}

	// Get driver for VM
	driver, err := m.getDriverForVM(vm)
	if err != nil {
		return &VMError{Code: "DRIVER_ERROR", Message: "Failed to get VM driver", Cause: err}
	}

	// Check if driver supports migration
	if !driver.SupportsMigrate() {
		return &VMError{
			Code:    "OPERATION_NOT_SUPPORTED",
			Message: "VM driver does not support migration",
			Cause:   ErrOperationNotSupported,
		}
	}

	// Convert options to driver format
	params := make(map[string]string)
	params["target_node"] = targetNode
	for k, v := range options {
		params[k] = v
	}

	// Call internal migration method
	response, err := m.migrateVM(ctx, vm, driver, params)
	if err != nil {
		return err
	}

	if !response.Success {
		return &VMError{
			Code:    "MIGRATION_FAILED",
			Message: response.ErrorMessage,
		}
	}

	return nil
}

// CreateSnapshot creates a VM snapshot
func (m *VMManager) CreateSnapshot(ctx context.Context, vmID string, snapshotName string, options map[string]string) (string, error) {
	// Get VM
	vm, err := m.GetVM(vmID)
	if err != nil {
		return "", &VMError{Code: "VM_NOT_FOUND", Message: fmt.Sprintf("VM %s not found", vmID), Cause: ErrVMNotFound}
	}

	// Get driver for VM
	driver, err := m.getDriverForVM(vm)
	if err != nil {
		return "", &VMError{Code: "DRIVER_ERROR", Message: "Failed to get VM driver", Cause: err}
	}

	// Check if driver supports snapshots
	if !driver.SupportsSnapshot() {
		return "", &VMError{
			Code:    "OPERATION_NOT_SUPPORTED",
			Message: "VM driver does not support snapshots",
			Cause:   ErrOperationNotSupported,
		}
	}

	// Prepare parameters
	params := make(map[string]string)
	params["name"] = snapshotName
	for k, v := range options {
		params[k] = v
	}

	// Call internal snapshot method
	response, err := m.snapshotVM(ctx, vm, driver, params)
	if err != nil {
		return "", err
	}

	if !response.Success {
		return "", &VMError{
			Code:    "SNAPSHOT_FAILED",
			Message: response.ErrorMessage,
		}
	}

	// Extract snapshot ID from response data
	if snapshotID, ok := response.Data["snapshot_id"]; ok {
		return snapshotID, nil
	}

	return snapshotName, nil
}

// Helper method to get driver for VM (already exists but ensuring it's available)
func (m *VMManager) getDriverForVM(vm *VM) (VMDriver, error) {
	return m.getDriver(vm.config)
}

// GetCurrentAllocations returns the current resource allocations
func (m *VMManager) GetCurrentAllocations() (cpu int, memoryMB int64) {
	m.resourceMutex.RLock()
	allocatedCPU := m.allocatedCPU
	allocatedMemoryMB := m.allocatedMemoryMB
	m.resourceMutex.RUnlock()

	// Add safety checks to prevent negative totals - clamp locally
	if allocatedCPU < 0 {
		log.Printf("Warning: Negative CPU allocation detected: %d, clamping to 0", allocatedCPU)
		allocatedCPU = 0
	}
	if allocatedMemoryMB < 0 {
		log.Printf("Warning: Negative memory allocation detected: %d, clamping to 0", allocatedMemoryMB)
		allocatedMemoryMB = 0
	}

	return allocatedCPU, allocatedMemoryMB
}

// RegisterMigrationPeer records a peer node's migration RPC address (host:port)
// so migrateVM can resolve a bare target_node without an explicit target_addr.
// Stored separately from the scheduler so it does not affect admission control.
func (m *VMManager) RegisterMigrationPeer(nodeID, addr string) {
	m.migrationPeersMu.Lock()
	defer m.migrationPeersMu.Unlock()
	if m.migrationPeers == nil {
		m.migrationPeers = make(map[string]string)
	}
	m.migrationPeers[nodeID] = addr
}

// UnregisterMigrationPeer removes a peer node's registered address (cluster
// leave). A peer with no entry resolves to "" again, which migrateVM and the
// cluster inventory already treat as "not registered".
func (m *VMManager) UnregisterMigrationPeer(nodeID string) {
	m.migrationPeersMu.Lock()
	defer m.migrationPeersMu.Unlock()
	delete(m.migrationPeers, nodeID)
}

// migrationPeerAddr returns the registered migration address for a node id, or ""
// if none is registered (reading a nil map is safe and yields "").
func (m *VMManager) migrationPeerAddr(nodeID string) string {
	m.migrationPeersMu.RLock()
	defer m.migrationPeersMu.RUnlock()
	return m.migrationPeers[nodeID]
}

// MigrationPeers returns a copy of the configured peer node -> address map, so a
// cluster coordinator can fan out to every node for capacity/placement.
func (m *VMManager) MigrationPeers() map[string]string {
	m.migrationPeersMu.RLock()
	defer m.migrationPeersMu.RUnlock()
	out := make(map[string]string, len(m.migrationPeers))
	for k, v := range m.migrationPeers {
		out[k] = v
	}
	return out
}

// ClusterUsage reports this node's live VM resource reservation and count, for
// cluster capacity aggregation and best-fit placement.
func (m *VMManager) ClusterUsage() (allocatedCPU int, allocatedMemoryMB int64, vmCount int) {
	m.resourceMutex.RLock()
	allocatedCPU = m.allocatedCPU
	allocatedMemoryMB = m.allocatedMemoryMB
	m.resourceMutex.RUnlock()
	m.vmsMutex.RLock()
	vmCount = len(m.vms)
	m.vmsMutex.RUnlock()
	return
}

// RegisterSchedulerNode registers or updates a scheduler node for local admission control.
func (m *VMManager) RegisterSchedulerNode(nodeInfo *NodeResourceInfo) error {
	if nodeInfo == nil {
		return fmt.Errorf("node resource info is required")
	}
	if m.scheduler == nil {
		return fmt.Errorf("vm manager scheduler is not configured")
	}

	if _, err := m.scheduler.GetNode(nodeInfo.NodeID); err == nil {
		return m.scheduler.UpdateNode(nodeInfo)
	}

	return m.scheduler.RegisterNode(nodeInfo)
}

// ListSchedulerNodes returns the scheduler's registered node inventory.
func (m *VMManager) ListSchedulerNodes() []*NodeResourceInfo {
	if m.scheduler == nil {
		return nil
	}
	return m.scheduler.ListNodes()
}

// CanAdmitVM checks aggregate scheduler inventory before VM creation proceeds.
func (m *VMManager) CanAdmitVM(vm *VM) error {
	if vm == nil {
		return &VMError{Code: "INVALID_ARGUMENT", Message: "vm is required for admission control", Cause: fmt.Errorf("invalid argument")}
	}
	if m.scheduler == nil {
		return nil
	}

	nodes := m.scheduler.ListNodes()
	if len(nodes) == 0 {
		return nil
	}

	availableNodes := make([]*NodeResourceInfo, 0, len(nodes))
	for _, node := range nodes {
		if node.Status != "available" {
			continue
		}
		availableNodes = append(availableNodes, node)
	}
	if len(availableNodes) == 0 {
		return &VMError{
			Code:    "PLACEMENT_UNAVAILABLE",
			Message: "no available scheduler nodes registered for admission control",
			Cause:   fmt.Errorf("no available scheduler nodes"),
		}
	}

	eligibleNodes, err := applyPlacementConstraints(vm, availableNodes)
	if err != nil {
		return &VMError{
			Code:    "PLACEMENT_UNAVAILABLE",
			Message: err.Error(),
			Cause:   err,
		}
	}

	requiredCPU := cpuAllocationForVM(vm)
	requiredMemoryMB := vm.config.MemoryMB
	requiredDiskGB := diskAllocationForVM(vm)

	totalAvailableCPU := 0
	totalAvailableMemoryMB := 0
	totalAvailableDiskGB := 0
	totalAvailableSlots := 0

	for _, node := range eligibleNodes {
		totalAvailableCPU += availableCPUCapacity(node, m.scheduler.config.MaxCPUOvercommit)
		totalAvailableMemoryMB += availableMemoryCapacity(node, m.scheduler.config.MaxMemoryOvercommit)
		totalAvailableDiskGB += availableDiskCapacity(node)

		if m.scheduler.config.MaxVMsPerNode > 0 {
			totalAvailableSlots += maxInt(0, m.scheduler.config.MaxVMsPerNode-node.VMCount)
		}
	}

	if m.scheduler.config.MaxVMsPerNode > 0 && totalAvailableSlots < 1 {
		return &VMError{
			Code:    "INSUFFICIENT_CAPACITY",
			Message: "insufficient VM slot capacity on eligible nodes",
			Cause:   fmt.Errorf("insufficient vm slot capacity"),
		}
	}
	if requiredCPU > totalAvailableCPU {
		return &VMError{
			Code:    "INSUFFICIENT_CAPACITY",
			Message: fmt.Sprintf("insufficient aggregate CPU capacity: need %d, have %d", requiredCPU, totalAvailableCPU),
			Cause:   fmt.Errorf("insufficient aggregate cpu capacity"),
		}
	}
	if requiredMemoryMB > totalAvailableMemoryMB {
		return &VMError{
			Code:    "INSUFFICIENT_CAPACITY",
			Message: fmt.Sprintf("insufficient aggregate memory capacity: need %dMB, have %dMB", requiredMemoryMB, totalAvailableMemoryMB),
			Cause:   fmt.Errorf("insufficient aggregate memory capacity"),
		}
	}
	if requiredDiskGB > totalAvailableDiskGB {
		return &VMError{
			Code:    "INSUFFICIENT_CAPACITY",
			Message: fmt.Sprintf("insufficient aggregate disk capacity: need %dGB, have %dGB", requiredDiskGB, totalAvailableDiskGB),
			Cause:   fmt.Errorf("insufficient aggregate disk capacity"),
		}
	}

	return nil
}

func availableCPUCapacity(node *NodeResourceInfo, overcommit float64) int {
	if node == nil {
		return 0
	}

	totalCPU := node.TotalCPU
	if overcommit > 1.0 {
		totalCPU = int(float64(node.TotalCPU) * overcommit)
	}

	return maxInt(0, totalCPU-node.UsedCPU)
}

func availableMemoryCapacity(node *NodeResourceInfo, overcommit float64) int {
	if node == nil {
		return 0
	}

	totalMemory := node.TotalMemoryMB
	if overcommit > 1.0 {
		totalMemory = int(float64(node.TotalMemoryMB) * overcommit)
	}

	return maxInt(0, totalMemory-node.UsedMemoryMB)
}

func availableDiskCapacity(node *NodeResourceInfo) int {
	if node == nil {
		return 0
	}
	return maxInt(0, node.TotalDiskGB-node.UsedDiskGB)
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// factoryNodeID is the node id the driver factory starts from: this node's
// cluster id (NOVACRON_NODE_ID), else "default-node".
func factoryNodeID() string {
	if id := strings.TrimSpace(os.Getenv("NOVACRON_NODE_ID")); id != "" {
		return id
	}
	return "default-node"
}
