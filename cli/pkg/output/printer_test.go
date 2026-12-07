package output

import (
	"bytes"
	"testing"
)

type tableImage struct {
	ID    string `json:"id"`
	Ready bool   `json:"ready"`
	Image string `json:"image"`
}

type tableVM struct {
	ID          string   `json:"id"`
	Name        string   `json:"name"`
	NodeID      string   `json:"node_id"`
	VCPUs       int      `json:"vcpus"`
	Ready       bool     `json:"ready"`
	Description string   `json:"description"`
	Tags        []string `json:"tags"`
}

// TestTableOutputFormat pins the table layout the CLI prints: header
// formatting, column padding, wrapping of long cells and the <none> marker.
func TestTableOutputFormat(t *testing.T) {
	vms := []tableVM{
		{ID: "vm-1", Name: "web", NodeID: "fab-a", VCPUs: 2, Ready: true, Description: "short", Tags: []string{"x"}},
		{ID: "vm-22", Name: "database-primary", VCPUs: 16, Description: "a much longer description that wraps past thirty columns"},
	}
	cases := []struct {
		name string
		data interface{}
		want string
	}{
		{"slice", vms, tableGoldenSlice},
		{"struct", vms[1], tableGoldenStruct},
		{"map", map[string]string{"region": "eu-west"}, tableGoldenMap},
		{"long words stay whole", []tableImage{
			{ID: "3f2b8c1e-9d4a-4c6e-8b7a-1f0e2d3c4b5a", Ready: true, Image: "registry.example.com/novacron/images/cirros-0.6.2-x86_64-disk.img"},
			{ID: "vm-2", Image: "x"},
		}, tableGoldenLongWords},
		{"empty", []tableVM{}, "No items found\n"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var buf bytes.Buffer
			p := &Printer{format: FormatTable, writer: &buf, noColor: true}
			if err := p.Print(tc.data); err != nil {
				t.Fatalf("Print: %v", err)
			}
			if got := buf.String(); got != tc.want {
				t.Errorf("output mismatch\n got:\n%s\nwant:\n%s\n got %q\nwant %q", got, tc.want, got, tc.want)
			}
		})
	}
}

// Golden output: the table layout the CLI printed with tablewriter v0.0.5,
// which scripts reading `novacron ... -o table` may depend on.
const (
	tableGoldenSlice = "" +
		"  ID     NAME              NODE ID  VCPUS  READY  DESCRIPTION                     \n" +
		"  vm-1   web               fab-a    2      true   short                           \n" +
		"  vm-22  database-primary  <none>   16     false  a much longer description that  \n" +
		"                                                  wraps past thirty columns       \n"
	tableGoldenStruct = "" +
		"     FIELD                 VALUE               \n" +
		"  id           vm-22                           \n" +
		"  name         database-primary                \n" +
		"  node_id      <none>                          \n" +
		"  vcpus        16                              \n" +
		"  ready        false                           \n" +
		"  description  a much longer description that  \n" +
		"               wraps past thirty columns       \n" +
		"  tags         <none>                          \n"
	tableGoldenMap = "" +
		"   KEY     VALUE   \n" +
		"  region  eu-west  \n"
	tableGoldenLongWords = "" +
		"  ID                                    READY  IMAGE                                                              \n" +
		"  3f2b8c1e-9d4a-4c6e-8b7a-1f0e2d3c4b5a  true   registry.example.com/novacron/images/cirros-0.6.2-x86_64-disk.img  \n" +
		"  vm-2                                  false  x                                                                  \n"
)
