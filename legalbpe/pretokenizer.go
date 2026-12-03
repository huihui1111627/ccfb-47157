package legalbpe

import (
	"unicode/utf8"
)

// 预切分（pre-tokenization）规则。
//
// 规则按顺序匹配，文本从左到右扫描：在每个位置依次尝试 Rules 中的规则，
// 第一条匹配成功的规则决定该位置一个“词（word）”的类别与长度。
// 若没有任何规则匹配，当前的单个字节（即使它不是合法 UTF-8）自成一个
// 类别为 "other" 的词。因此任意输入——包括非法 UTF-8 字节序列——都能被
// 完整、确定性地切分，不会丢字节。
//
// 规则类别用字符类（class）表达，字符类只认 Unicode 码点；非法字节
// (utf8.RuneError) 不匹配任何字符类，直接落入 "other"。

// RuneClass 是一个命名的字符类，由若干 Unicode 码点区间组成，闭区间。
type RuneClass struct {
	Name  string    `json:"name"`
	Range [][2]rune `json:"ranges"`
}

// Contains 判断码点 r 是否属于该字符类。
func (c RuneClass) Contains(r rune) bool {
	for _, rg := range c.Range {
		if r >= rg[0] && r <= rg[1] {
			return true
		}
	}
	return false
}

// Rule 是一条预切分规则：连续出现 MinRepeat..MaxRepeat 个属于 ClassName
// 的码点构成一个词。MaxRepeat<=0 表示不设上限（贪婪匹配）。
type Rule struct {
	Name      string `json:"name"`
	ClassName string `json:"class"`
	MinRepeat int    `json:"min_repeat"`
	MaxRepeat int    `json:"max_repeat"` // 0 或负数 = 无限
}

// PreTokenizer 是一套可配置的预切分规则。
// 它会被原样写入词表文件，训练和编码共用同一份，规则改了重新训练即同时生效。
type PreTokenizer struct {
	Classes []RuneClass `json:"classes"`
	Rules   []Rule      `json:"rules"`
}

// Word 是预切分产出的一个片段：原始字节 + 类别名。
type Word struct {
	Bytes []byte
	Class string
}

// class 按名字查表，找不到返回 nil。
func (p *PreTokenizer) class(name string) *RuneClass {
	for i := range p.Classes {
		if p.Classes[i].Name == name {
			return &p.Classes[i]
		}
	}
	return nil
}

// 内置字符类。CJK 统一表意文字区覆盖常用汉字与扩展 A 区；
// 扩展 B~F 的生僻字落在 0x20000 以上，单独列出区间保证生僻字仍归入汉字类。
func defaultClasses() []RuneClass {
	return []RuneClass{
		{Name: "digit", Range: [][2]rune{{'0', '9'}, {'０', '９'}, {'²', '³'}, {'¹', '¹'}, {'¼', '½'}, {'¾', '¾'}}},
		{Name: "latin", Range: [][2]rune{{'a', 'z'}, {'A', 'Z'}, {'À', 'ɏ'}, {'Ḁ', 'ỿ'}}},
		{Name: "han", Range: [][2]rune{
			{0x3400, 0x4DBF},   // CJK 扩展 A
			{0x4E00, 0x9FFF},   // CJK 基本
			{0x20000, 0x2A6DF}, // 扩展 B
			{0x2A700, 0x2EBEF}, // 扩展 C~F
			{0x30000, 0x3134F}, // 扩展 G
			{0xF900, 0xFAFF},   // 兼容表意文字
		}},
		{Name: "punct", Range: [][2]rune{
			{0x21, 0x2F}, {0x3A, 0x40}, {0x5B, 0x60}, {0x7B, 0x7E},
			{0x3000, 0x303F}, // CJK 标点（含全角符号）
			{0xFF00, 0xFF0F}, {0xFF1A, 0xFF20}, {0xFF3B, 0xFF40},
			{0xFF5B, 0xFF65}, // 全角标点
			{0x2010, 0x2027}, // 通用标点
		}},
		{Name: "space", Range: [][2]rune{{' ', ' '}, {'\t', '\t'}, {0x3000, 0x3000}, {0xA0, 0xA0}}},
	}
}

// DefaultPreTokenizer 是默认规则集：数字、汉字、拉丁字母各自成词，
// 标点与空白单独成词，其余字节（含非法 UTF-8）落入 other。
// 顺序很关键：具体类放在前面，全部使用贪婪重复。
func DefaultPreTokenizer() *PreTokenizer {
	return &PreTokenizer{
		Classes: defaultClasses(),
		Rules: []Rule{
			{Name: "数字串", ClassName: "digit", MinRepeat: 1, MaxRepeat: 0},
			{Name: "汉字串", ClassName: "han", MinRepeat: 1, MaxRepeat: 0},
			{Name: "拉丁字母串", ClassName: "latin", MinRepeat: 1, MaxRepeat: 0},
			{Name: "标点", ClassName: "punct", MinRepeat: 1, MaxRepeat: 0},
			{Name: "空白", ClassName: "space", MinRepeat: 1, MaxRepeat: 0},
		},
	}
}

// Split 把文本切成预切分词。对任意字节输入都安全、确定。
func (p *PreTokenizer) Split(text []byte) []Word {
	var words []Word
	i := 0
	for i < len(text) {
		r, size := utf8.DecodeRune(text[i:])
		matched := false
		if r != utf8.RuneError || size > 1 {
			for _, rule := range p.Rules {
				cls := p.class(rule.ClassName)
				if cls == nil || !cls.Contains(r) {
					continue
				}
				// 贪婪地连续吃同类别码点，遵守 MaxRepeat。
				min := rule.MinRepeat
				if min < 1 {
					min = 1
				}
				j := i
				count := 0
				for j < len(text) {
					r2, s2 := utf8.DecodeRune(text[j:])
					if r2 == utf8.RuneError && s2 == 1 {
						break
					}
					if !cls.Contains(r2) {
						break
					}
					if rule.MaxRepeat > 0 && count+1 > rule.MaxRepeat {
						break
					}
					j += s2
					count++
				}
				if count >= min {
					words = append(words, Word{Bytes: append([]byte(nil), text[i:j]...), Class: rule.Name})
					i = j
					matched = true
					break
				}
			}
		}
		if !matched {
			// 非法字节或没有规则认领：单字节成词，保证不丢任何字节。
			words = append(words, Word{Bytes: append([]byte(nil), text[i:i+size]...), Class: "other"})
			i += size
		}
	}
	return words
}
