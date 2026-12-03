package legalbpe

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
)

// ID 布局（追加友好，已有编号永不改变）：
//
//	[0, 255]                 256 个单字节基础标记
//	[256, NSymbol)           普通标记：训练合并与 AddToken 追加都在末尾增长
//	[SpecialIDBase, ...)     特殊标记独立高位区间，按声明顺序排列
//
// 普通标记区与特殊标记区之间留有巨大空隙（SpecialIDBase=2^24，约 1670 万），
// 因此无论后续追加多少普通片段，都不可能撞到特殊标记编号；特殊标记的编号
// 在声明那一刻就永久固定，AddToken/ContinueTrain 也不会改变它。

// SpecialIDBase 是特殊标记编号区间的起点。
const SpecialIDBase = 1 << 24

// Merge 记录一次 BPE 合并：相邻两个标记 ID 合并为新标记 NewID。
type Merge struct {
	Left  int   `json:"left"`
	Right int   `json:"right"`
	NewID int   `json:"new_id"`
	Count int64 `json:"count"` // 合并发生时该相邻对在语料中的出现次数
}

// Vocab 是一份训练好的切词表。
type Vocab struct {
	// Symbols[id] 是编号 id 对应的原始字节片段；基础字节、合并标记、
	// AddToken 标记都在这里。特殊标记不在 Symbols 中（它们不对应原文字节）。
	Symbols [][]byte

	// Merges 按训练顺序保存全部合并，rank 即下标。
	Merges []Merge

	// MergeRank 键为 "left,right"，值为合并序号（越小越早、优先级越高）。
	MergeRank map[uint64]int

	// FrozenPairs 是 ContinueTrain 用于保证“旧文本编码不变”的冻结相邻对集合，
	// 键同 MergeRank。详见 train.go 中 ContinueTrain 的说明。
	FrozenPairs map[uint64]bool

	// Specials 是声明的特殊标记，按声明顺序排列。
	Specials  []string
	specialID map[string]int

	// Pre 是训练时使用的预切分规则，编码时必须用同一份。
	Pre *PreTokenizer
}

const (
	// BaseByteCount 是单字节基础标记数量。
	BaseByteCount = 256
	// FirstMergeID 是第一个合并标记的编号。
	FirstMergeID = BaseByteCount
)

func pairKey(left, right int) uint64 {
	return uint64(uint32(left))<<32 | uint64(uint32(right))
}

// NewVocab 创建一个只含 256 个单字节标记的空词表。
func NewVocab(pre *PreTokenizer) *Vocab {
	if pre == nil {
		pre = DefaultPreTokenizer()
	}
	v := &Vocab{
		Symbols:     make([][]byte, BaseByteCount),
		MergeRank:   map[uint64]int{},
		FrozenPairs: map[uint64]bool{},
		specialID:   map[string]int{},
		Pre:         pre,
	}
	for b := 0; b < BaseByteCount; b++ {
		v.Symbols[b] = []byte{byte(b)}
	}
	return v
}

// Size 返回词表总大小（普通标记数 + 特殊标记数；两个区间之间的保留空隙不计）。
func (v *Vocab) Size() int {
	return len(v.Symbols) + len(v.Specials)
}

// MergeCount 返回已训练的合并步数。
func (v *Vocab) MergeCount() int { return len(v.Merges) }

// SpecialID 返回特殊标记的编号；不存在时第二个返回值为 false。
func (v *Vocab) SpecialID(token string) (int, bool) {
	id, ok := v.specialID[token]
	return id, ok
}

// vocabFile 是磁盘上的 JSON 表示。
type vocabFile struct {
	Version     int           `json:"version"`
	Symbols     [][]byte      `json:"symbols"`
	Merges      []Merge       `json:"merges"`
	FrozenPairs []uint64      `json:"frozen_pairs"`
	Specials    []string      `json:"specials"`
	Pre         *PreTokenizer `json:"pre_tokenizer"`
}

// Save 把词表确定性地序列化为 JSON 文件。
func (v *Vocab) Save(path string) error {
	frozen := make([]uint64, 0, len(v.FrozenPairs))
	for k := range v.FrozenPairs {
		frozen = append(frozen, k)
	}
	sort.Slice(frozen, func(i, j int) bool { return frozen[i] < frozen[j] })

	f := vocabFile{
		Version:     1,
		Symbols:     v.Symbols,
		Merges:      v.Merges,
		FrozenPairs: frozen,
		Specials:    append([]string(nil), v.Specials...),
		Pre:         v.Pre,
	}
	data, err := json.MarshalIndent(&f, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

// Load 从 JSON 文件读取词表并重建所有派生索引。
func Load(path string) (*Vocab, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var f vocabFile
	if err := json.Unmarshal(data, &f); err != nil {
		return nil, fmt.Errorf("解析词表失败: %w", err)
	}
	if f.Version != 1 {
		return nil, fmt.Errorf("不支持的词表版本: %d", f.Version)
	}
	if len(f.Symbols) < BaseByteCount {
		return nil, fmt.Errorf("词表损坏：基础标记不足 256 个")
	}
	v := &Vocab{
		Symbols:     f.Symbols,
		Merges:      f.Merges,
		MergeRank:   map[uint64]int{},
		FrozenPairs: map[uint64]bool{},
		Specials:    f.Specials,
		specialID:   map[string]int{},
		Pre:         f.Pre,
	}
	if v.Pre == nil {
		v.Pre = DefaultPreTokenizer()
	}
	for i, m := range v.Merges {
		if m.NewID != FirstMergeID+i {
			return nil, fmt.Errorf("词表损坏：第 %d 步合并编号不连续", i)
		}
		v.MergeRank[pairKey(m.Left, m.Right)] = i
	}
	for _, k := range f.FrozenPairs {
		v.FrozenPairs[k] = true
	}
	base := SpecialIDBase
	for i, s := range v.Specials {
		v.specialID[s] = base + i
	}
	return v, nil
}
