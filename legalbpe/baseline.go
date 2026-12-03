package legalbpe

import (
	"unicode"
)

// GenericSegmenter 模拟“网上下载的通用切词工具”的典型行为，作为对比基线：
//
//   - 预切分按 Unicode 空白/标点把文本切成“词”，不区分法律领域里的
//     法条编号、案号等结构（编号会被标点切断）；
//   - 词表在通用英文语料上训练，汉字几乎全部退回字节或单码点；
//   - 对词表外内容退回按“码点”而不是按字节切，码点再拆成 UTF-8 字节，
//     生僻字因此占 3~4 个编号；非法字节每个单独一个编号。
//
// 它同样保证可逆，但编号用量明显偏大——这正是需求里要对比的指标。
type GenericSegmenter struct {
	vocab *Vocab
}

// TrainGeneric 在通用语料上训练基线切词器：使用通用预切分规则（仅按
// 字母/数字连续性成词，汉字不聚成词），词表大小与法律切词器对齐。
func TrainGeneric(genericCorpus, evalCorpus *Corpus, vocabSize int) (*GenericSegmenter, error) {
	pre := genericPreTokenizer()
	cfg := TrainConfig{VocabSize: vocabSize, Pre: pre}
	v, _, err := Train(genericCorpus.Texts, cfg)
	if err != nil {
		return nil, err
	}
	return &GenericSegmenter{vocab: v}, nil
}

// genericPreTokenizer 模拟通用工具：拉丁字母串、数字串各自成词，
// 其余每个 Unicode 码点独立成词（汉字不聚合），非法字节独立成词。
func genericPreTokenizer() *PreTokenizer {
	classes := []RuneClass{
		{Name: "latin", Range: [][2]rune{{'a', 'z'}, {'A', 'Z'}}},
		{Name: "digit", Range: [][2]rune{{'0', '9'}}},
	}
	rules := []Rule{
		{Name: "latin", ClassName: "latin", MinRepeat: 1},
		{Name: "digit", ClassName: "digit", MinRepeat: 1},
	}
	return &PreTokenizer{Classes: classes, Rules: rules}
}

// CountIDs 返回编码该文本所用的编号数量。
func (g *GenericSegmenter) CountIDs(text []byte) int {
	ids := g.encode(text)
	return len(ids)
}

// encode 是基线编码：通用预切分 + BPE；词表覆盖不到的码点拆成 UTF-8 字节。
func (g *GenericSegmenter) encode(text []byte) []int {
	var ids []int
	for _, w := range g.vocab.Pre.Split(text) {
		// 单码点词（汉字/生僻字/表情）在通用词表里没有合并，直接按字节回退。
		if w.Class == "other" || !g.vocab.hasMergeOpportunity(w.Bytes) {
			ids = append(ids, byteIDs(w.Bytes)...)
			continue
		}
		pieces := g.vocab.encodeWord(w.Bytes)
		for _, p := range pieces {
			ids = append(ids, p.ID)
		}
	}
	return ids
}

func (v *Vocab) hasMergeOpportunity(word []byte) bool {
	// 词内只要存在任意一个已学相邻对，才走 BPE；否则纯字节回退。
	ids := make([]int, len(word))
	for i, b := range word {
		ids[i] = int(b)
	}
	for i := 0; i+1 < len(ids); i++ {
		if _, ok := v.MergeRank[pairKey(ids[i], ids[i+1])]; ok {
			return true
		}
	}
	return false
}

func byteIDs(b []byte) []int {
	out := make([]int, len(b))
	for i, c := range b {
		out[i] = int(c)
	}
	return out
}

// NaiveRuneCount 是另一个参照：连 BPE 都不做的朴素“码点切分”，
// 每个合法码点按其 UTF-8 字节数计编号，非法字节各计一个。
// 用来给出“不训练、纯按字符切”的下限参照。
func NaiveRuneCount(text []byte) int {
	n := 0
	for i := 0; i < len(text); {
		r, size := decodeRune(text[i:])
		if r == unicode.ReplacementChar && size == 1 {
			n++ // 非法字节
		} else {
			n += size // 码点按字节计
		}
		i += size
	}
	return n
}

func decodeRune(b []byte) (rune, int) {
	if len(b) == 0 {
		return unicode.ReplacementChar, 0
	}
	switch {
	case b[0] < 0x80:
		return rune(b[0]), 1
	case b[0]&0xE0 == 0xC0:
		if len(b) < 2 || b[1]&0xC0 != 0x80 {
			return unicode.ReplacementChar, 1
		}
		return rune(b[0]&0x1F)<<6 | rune(b[1]&0x3F), 2
	case b[0]&0xF0 == 0xE0:
		if len(b) < 3 || b[1]&0xC0 != 0x80 || b[2]&0xC0 != 0x80 {
			return unicode.ReplacementChar, 1
		}
		return rune(b[0]&0x0F)<<12 | rune(b[1]&0x3F)<<6 | rune(b[2]&0x3F), 3
	case b[0]&0xF8 == 0xF0:
		if len(b) < 4 || b[1]&0xC0 != 0x80 || b[2]&0xC0 != 0x80 || b[3]&0xC0 != 0x80 {
			return unicode.ReplacementChar, 1
		}
		return rune(b[0]&0x07)<<18 | rune(b[1]&0x3F)<<12 | rune(b[2]&0x3F)<<6 | rune(b[3]&0x3F), 4
	default:
		return unicode.ReplacementChar, 1
	}
}
