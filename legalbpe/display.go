package legalbpe

import (
	"encoding/base64"
	"strings"
	"unicode/utf8"
)

// DisplayBytes 把任意字节片段转成“合法 UTF-8 且肉眼可读”的展示文本：
//   - 合法 UTF-8 码点原样保留（含生僻字、表情、全角符号）；
//   - 控制字符转义：\t \n \r，其余输出 \xNN；
//   - 非法 UTF-8 字节（包括孤立续字节、0xFF 等）输出 \xNN。
//
// 它只用于展示，绝不参与编解码，原始字节始终通过 Symbols/base64 精确保留。
func DisplayBytes(b []byte) string {
	var sb strings.Builder
	sb.Grow(len(b))
	for i := 0; i < len(b); {
		r, size := utf8.DecodeRune(b[i:])
		if r == utf8.RuneError && size == 1 {
			writeHexEscape(&sb, b[i])
			i++
			continue
		}
		if r < 0x20 || r == 0x7f {
			switch r {
			case '\t':
				sb.WriteString(`\t`)
			case '\n':
				sb.WriteString(`\n`)
			case '\r':
				sb.WriteString(`\r`)
			default:
				writeHexEscape(&sb, b[i])
			}
			i += size
			continue
		}
		sb.Write(b[i : i+size])
		i += size
	}
	return sb.String()
}

func writeHexEscape(sb *strings.Builder, b byte) {
	const hex = "0123456789abcdef"
	sb.WriteString(`\x`)
	sb.WriteByte(hex[b>>4])
	sb.WriteByte(hex[b&0x0f])
}

// Base64 返回字节片段的标准 base64，供前端/外部工具无损还原。
func Base64(b []byte) string {
	return base64.StdEncoding.EncodeToString(b)
}
