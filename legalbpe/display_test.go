package legalbpe

import (
	"encoding/base64"
	"testing"
)

func TestDisplayBytes(t *testing.T) {
	cases := []struct {
		in   []byte
		want string
	}{
		{[]byte("abc"), "abc"},
		{[]byte("合同"), "合同"},
		{[]byte{0xff, 0xfe}, `\xff\xfe`},
		{[]byte{0x00, 0x09, 0x0a, 0x0d, 0x7f}, `\x00\t\n\r\x7f`},
		{[]byte("a\xffb"), `a\xffb`},
		{[]byte("𰻞"), "𰻞"},
		{[]byte{0xe4, 0xb8, 0xad}, "中"}, // 合法三字节
		{[]byte{0xe4, 0xb8, 0xff}, `\xe4\xb8\xff`},
	}
	for _, c := range cases {
		got := DisplayBytes(c.in)
		if got != c.want {
			t.Errorf("DisplayBytes(%v) = %q, want %q", c.in, got, c.want)
		}
		// 展示结果必须是合法 UTF-8（能安全放进 JSON）。
		if !isValidUTF8String(got) {
			t.Errorf("展示结果不是合法 UTF-8: %q", got)
		}
	}
}

func TestBase64RoundTrip(t *testing.T) {
	in := append([]byte{0x00, 0xff, 0xfe, 'a'}, []byte("中")...)
	out, err := base64.StdEncoding.DecodeString(Base64(in))
	if err != nil {
		t.Fatal(err)
	}
	if string(out) != string(in) {
		t.Fatal("base64 往返失败")
	}
}

func isValidUTF8String(s string) bool {
	for i := 0; i < len(s); {
		r, size := decodeRuneInString(s[i:])
		if r == 0xFFFD && size == 1 {
			return false
		}
		i += size
	}
	return true
}

func decodeRuneInString(s string) (rune, int) {
	if len(s) == 0 {
		return 0xFFFD, 0
	}
	return decodeRune([]byte(s))
}
