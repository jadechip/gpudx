package smi

import (
	"bytes"
	"encoding/xml"
	"strings"
)

// xnode is a generic XML element. nvidia-smi's XML schema changes between driver
// releases (clocks_throttle_reasons became clocks_event_reasons, power_readings became
// gpu_power_readings, ECC counters were reorganised...), so instead of one rigid struct
// we parse a tree and look fields up by path with fallbacks. Every method is nil-safe:
// a missing section just yields "" or NA.
type xnode struct {
	XMLName xml.Name
	Attrs   []xml.Attr `xml:",any,attr"`
	Text    string     `xml:",chardata"`
	Kids    []*xnode   `xml:",any"`
}

func parseTree(b []byte) (*xnode, error) {
	d := xml.NewDecoder(bytes.NewReader(b))
	d.Strict = false
	var root xnode
	if err := d.Decode(&root); err != nil {
		return nil, err
	}
	return &root, nil
}

func (n *xnode) name() string {
	if n == nil {
		return ""
	}
	return n.XMLName.Local
}

func (n *xnode) attr(name string) string {
	if n == nil {
		return ""
	}
	for _, a := range n.Attrs {
		if a.Name.Local == name {
			return a.Value
		}
	}
	return ""
}

// child returns the first direct child called name.
func (n *xnode) child(name string) *xnode {
	if n == nil {
		return nil
	}
	for _, k := range n.Kids {
		if k.XMLName.Local == name {
			return k
		}
	}
	return nil
}

// all returns every direct child called name.
func (n *xnode) all(name string) []*xnode {
	if n == nil {
		return nil
	}
	var out []*xnode
	for _, k := range n.Kids {
		if k.XMLName.Local == name {
			out = append(out, k)
		}
	}
	return out
}

// at walks a slash-separated path: "temperature/gpu_temp".
func (n *xnode) at(path string) *xnode {
	cur := n
	for _, p := range strings.Split(path, "/") {
		cur = cur.child(p)
		if cur == nil {
			return nil
		}
	}
	return cur
}

// text is the trimmed character data of the element.
func (n *xnode) text() string {
	if n == nil {
		return ""
	}
	return strings.TrimSpace(n.Text)
}

// str returns the first path that has a real value ("N/A" and friends count as empty).
func (n *xnode) str(paths ...string) string {
	for _, p := range paths {
		if s := clean(n.at(p).text()); s != "" {
			return s
		}
	}
	return ""
}

// raw returns the first path that exists, even if its value is "N/A".
func (n *xnode) raw(paths ...string) string {
	for _, p := range paths {
		if c := n.at(p); c != nil {
			return c.text()
		}
	}
	return ""
}

// num returns the first path that holds a number.
func (n *xnode) num(paths ...string) Value {
	for _, p := range paths {
		if v := ParseValue(n.at(p).text()); v.OK() {
			return v
		}
	}
	return NA
}
