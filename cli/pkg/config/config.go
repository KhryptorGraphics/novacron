// Package config manages the CLI's cluster list in ~/.novacron/config.yaml.
package config

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/mitchellh/go-homedir"
	"gopkg.in/yaml.v3"
)

// Config represents the CLI configuration
type Config struct {
	CurrentCluster string             `json:"currentCluster" yaml:"currentCluster"`
	Clusters       map[string]Cluster `json:"clusters" yaml:"clusters"`
}

// Cluster is one NovaCron api-server the CLI can talk to.
type Cluster struct {
	Name     string `json:"name" yaml:"name"`
	Server   string `json:"server" yaml:"server"`
	Insecure bool   `json:"insecure" yaml:"insecure"`
}

// ErrNoCurrentCluster is returned when no cluster is selected.
var ErrNoCurrentCluster = errors.New("no current cluster set")

// Manager manages CLI configuration
type Manager struct {
	path   string
	config *Config
}

// DefaultPath returns ~/.novacron/config.yaml.
func DefaultPath() (string, error) {
	home, err := homedir.Dir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".novacron", "config.yaml"), nil
}

// NewManager loads the configuration at path (DefaultPath when empty). A
// missing file yields an empty configuration; it is written on the first Save.
func NewManager(path string) (*Manager, error) {
	if path == "" {
		var err error
		if path, err = DefaultPath(); err != nil {
			return nil, err
		}
	}

	m := &Manager{path: path}
	if err := m.Load(); err != nil {
		if !os.IsNotExist(err) {
			return nil, err
		}
		m.config = &Config{Clusters: make(map[string]Cluster)}
	}
	return m, nil
}

// Path returns the file the configuration is stored in.
func (m *Manager) Path() string {
	return m.path
}

// Load loads the configuration from disk
func (m *Manager) Load() error {
	data, err := os.ReadFile(m.path)
	if err != nil {
		return err
	}

	var cfg Config
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return fmt.Errorf("%s: %w", m.path, err)
	}
	if cfg.Clusters == nil {
		cfg.Clusters = make(map[string]Cluster)
	}
	m.config = &cfg
	return nil
}

// Save writes the configuration to disk
func (m *Manager) Save() error {
	if err := os.MkdirAll(filepath.Dir(m.path), 0700); err != nil {
		return err
	}
	data, err := yaml.Marshal(m.config)
	if err != nil {
		return err
	}
	return os.WriteFile(m.path, data, 0600)
}

// Get returns the current configuration
func (m *Manager) Get() *Config {
	return m.config
}

// Cluster returns the named cluster.
func (m *Manager) Cluster(name string) (*Cluster, error) {
	cluster, ok := m.config.Clusters[name]
	if !ok {
		return nil, fmt.Errorf("cluster %q not found in %s", name, m.path)
	}
	return &cluster, nil
}

// GetCurrentCluster returns the current cluster configuration
func (m *Manager) GetCurrentCluster() (*Cluster, error) {
	if m.config.CurrentCluster == "" {
		return nil, ErrNoCurrentCluster
	}
	return m.Cluster(m.config.CurrentCluster)
}

// SetCurrentCluster selects the current cluster and saves.
func (m *Manager) SetCurrentCluster(name string) error {
	if _, ok := m.config.Clusters[name]; !ok {
		return fmt.Errorf("cluster %q not found in %s", name, m.path)
	}
	m.config.CurrentCluster = name
	return m.Save()
}

// SetCluster adds or replaces a cluster and saves. The first cluster added
// becomes the current one.
func (m *Manager) SetCluster(cluster Cluster) error {
	m.config.Clusters[cluster.Name] = cluster
	if m.config.CurrentCluster == "" {
		m.config.CurrentCluster = cluster.Name
	}
	return m.Save()
}

// RemoveCluster removes a cluster and saves. Removing the current cluster
// clears the selection.
func (m *Manager) RemoveCluster(name string) error {
	if _, ok := m.config.Clusters[name]; !ok {
		return fmt.Errorf("cluster %q not found in %s", name, m.path)
	}
	delete(m.config.Clusters, name)
	if m.config.CurrentCluster == name {
		m.config.CurrentCluster = ""
	}
	return m.Save()
}

// ClusterNames returns the configured cluster names in sorted order.
func (m *Manager) ClusterNames() []string {
	names := make([]string, 0, len(m.config.Clusters))
	for name := range m.config.Clusters {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}
