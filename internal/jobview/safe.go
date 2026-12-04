package jobview

import (
	"strings"
	"unicode/utf8"
)

// Text read from the node (log lines, command lines, environment values, process names,
// error.json messages, file names) can hold anything, including terminal escapes: an OSC
// 52 that writes the clipboard, a charset switch that turns the screen into line
// drawing, a newline that pushes the header off the top. Two filters, one rule:
//
//   - cleanText, where such text enters a View or an Event (events also go to files and
//     pipes with --watch): every escape sequence and control character goes; tabs and
//     newlines become spaces.
//   - safeLine, at the draw boundary (every line of a frame or a snapshot): the same,
//     except our own colours (SGR: ESC [ … m) stay.

// cleanText strips escape sequences and control characters from text read from the node.
func cleanText(s string) string { return sanitize(s, false) }

// safeLine is cleanText that keeps SGR colour sequences: the last filter before a line
// reaches the terminal.
func safeLine(s string) string { return sanitize(s, true) }

func sanitize(s string, keepSGR bool) string {
	if plain(s) {
		return s
	}
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); {
		c := s[i]
		if c == 0x1b {
			i = escape(s, i, keepSGR, &b)
			continue
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		switch {
		case r == 0x9b: // C1 CSI: its parameters and final byte go too
			i = skipCSI(s, i+size)
			continue
		case r == 0x90 || r == 0x9d || r == 0x98 || r == 0x9e || r == 0x9f: // C1 DCS, OSC, SOS, PM, APC
			i = skipString(s, i+size)
			continue
		case r == utf8.RuneError && size <= 1:
			b.WriteRune('�')
		case r == '\t' || r == '\n' || r == '\r':
			b.WriteByte(' ')
		case r < 0x20 || r == 0x7f || (r >= 0x80 && r <= 0x9f): // C0, DEL, C1 (0x9b is a CSI)
		default:
			b.WriteString(s[i : i+size])
		}
		i += size
	}
	return b.String()
}

// plain reports whether s needs no filtering: valid UTF-8 without control characters.
func plain(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c < 0x20 || c == 0x7f || c >= 0x80 {
			if c >= 0x80 && c != 0xc2 { // multi-byte: only U+0080–U+009F (0xC2 0x80–0x9F) are controls
				continue
			}
			if c == 0xc2 && i+1 < len(s) && (s[i+1] < 0x80 || s[i+1] > 0x9f) {
				continue
			}
			return false
		}
	}
	return utf8.ValidString(s)
}

// skipCSI returns the index after a CSI sequence's parameters, intermediates and final
// byte, which start at s[j] (a malformed one ends where it stops making sense).
func skipCSI(s string, j int) int {
	for j < len(s) && s[j] >= 0x30 && s[j] <= 0x3f {
		j++
	}
	for j < len(s) && s[j] >= 0x20 && s[j] <= 0x2f {
		j++
	}
	if j < len(s) && s[j] >= 0x40 && s[j] <= 0x7e {
		return j + 1
	}
	return j
}

// skipString returns the index after a control string (OSC, DCS, …) starting at s[j]:
// up to BEL, ESC \ or the C1 ST.
func skipString(s string, j int) int {
	for ; j < len(s); j++ {
		switch {
		case s[j] == 0x07:
			return j + 1
		case s[j] == 0x1b && j+1 < len(s) && s[j+1] == '\\':
			return j + 2
		case s[j] == 0xc2 && j+1 < len(s) && s[j+1] == 0x9c:
			return j + 2
		}
	}
	return len(s)
}

// escape skips the escape sequence at s[i] (copying it when it is an SGR to keep) and
// returns the index after it.
func escape(s string, i int, keepSGR bool, b *strings.Builder) int {
	if i+1 >= len(s) {
		return len(s)
	}
	switch s[i+1] {
	case '[': // CSI: parameters, intermediates, a final byte
		j := skipCSI(s, i+2)
		if keepSGR && j > i+2 && s[j-1] == 'm' && strings.Trim(s[i+2:j-1], "0123456789;:") == "" {
			b.WriteString(s[i:j])
		}
		return j
	case ']', 'P', 'X', '^', '_': // OSC, DCS, SOS, PM, APC: up to BEL or ST
		return skipString(s, i+2)
	}
	// Others (charset designation ESC ( 0, keypad modes, …): intermediates, a final byte.
	j := i + 1
	for j < len(s) && s[j] >= 0x20 && s[j] <= 0x2f {
		j++
	}
	if j < len(s) {
		j++
	}
	return j
}
