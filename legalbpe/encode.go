package legalbpe

import (
	"container/heap"
	"fmt"
	"math"
)

// Piece 是一个切分结果片段。
type Piece struct {
	ID   int    `json:"id"`
	Text string `json:"text"` // 原始字面文本（JSON 中非法字节会被替换，展示请用 DisplayText）
	// DisplayText 是对任意字节都安全的可见文本（非法/控制字节转义为 \xNN）。
	DisplayText string `json:"display_text"`
	// TextB64 是片段原始字节的 base64，供无损还原。
	TextB64 string `json:"text_b64"`
	Special bool   `json:"special"` // 特殊标记为 true，普通片段为 false
}

// newPiece 构造普通片段，自动填充无损展示字段。
func newPiece(id int, symbol []byte) Piece {
	return Piece{
		ID:          id,
		Text:        string(symbol),
		DisplayText: DisplayBytes(symbol),
		TextB64:     Base64(symbol),
		Special:     false,
	}
}

// newSpecialPiece 构造特殊标记片段。
func newSpecialPiece(id int, token string) Piece {
	return Piece{
		ID:          id,
		Text:        token,
		DisplayText: DisplayBytes([]byte(token)),
		TextB64:     Base64([]byte(token)),
		Special:     true,
	}
}

// EncodeConfig 控制编码行为。
type EncodeConfig struct {
	// AllowedSpecials 列出本次编码允许识别的特殊标记。
	// nil/空 = 一个都不识别：文本里即使出现完全相同的字样，也按普通文字编码。
	AllowedSpecials []string
	// AllowAllSpecials=true 时忽略 AllowedSpecials，识别全部已声明特殊标记。
	AllowAllSpecials bool
}

// Encode 把任意文本编码为片段序列。
//
// 复杂度：预切分 O(n)；每个预切分词长度为 w，堆式合并 O(w log w)。
// 预切分词长度受规则限制（汉字串/数字串等按类别连续成词，与文书总长无关），
// 因此整体耗时随文书长度线性增长，长文书不会越来越慢（见基准测试）。
// 任何字节输入都可编码：词表没有的字符始终退回单字节标记 [0,255]，
// 永远不会产生未知标记。
func (v *Vocab) Encode(text []byte, cfg EncodeConfig) ([]Piece, error) {
	allowed, err := v.resolveSpecials(cfg)
	if err != nil {
		return nil, err
	}
	var pieces []Piece
	i := 0
	for i < len(text) {
		// 1) 优先尝试在当前位置匹配允许的特殊标记（最长匹配，平局按声明顺序）。
		if tok, l, ok := v.matchSpecial(text[i:], allowed); ok {
			id := v.specialID[tok]
			pieces = append(pieces, newSpecialPiece(id, tok))
			i += l
			continue
		}
		// 2) 找到下一个特殊标记出现位置，中间的普通文本整段预切分 + BPE。
		next, tok, tokLen := v.nextSpecial(text, i, allowed)
		var plain []byte
		if next < 0 {
			plain = text[i:]
		} else {
			plain = text[i:next]
		}
		for _, w := range v.Pre.Split(plain) {
			pieces = append(pieces, v.encodeWord(w.Bytes)...)
		}
		if next < 0 {
			break
		}
		pieces = append(pieces, newSpecialPiece(v.specialID[tok], tok))
		i = next + tokLen
	}
	return pieces, nil
}

// resolveSpecials 把配置解析成“允许识别”的标记集合。
func (v *Vocab) resolveSpecials(cfg EncodeConfig) (map[string]struct{}, error) {
	allowed := map[string]struct{}{}
	if cfg.AllowAllSpecials {
		for _, s := range v.Specials {
			allowed[s] = struct{}{}
		}
		return allowed, nil
	}
	for _, s := range cfg.AllowedSpecials {
		if _, ok := v.specialID[s]; !ok {
			return nil, errSpecial("未声明的特殊标记: " + s)
		}
		allowed[s] = struct{}{}
	}
	return allowed, nil
}

// matchSpecial 在文本开头找允许的特殊标记，最长匹配；同样长取声明顺序靠前者。
func (v *Vocab) matchSpecial(text []byte, allowed map[string]struct{}) (string, int, bool) {
	best := ""
	bestLen := 0
	for _, s := range v.Specials { // 遍历用声明顺序，保证平局确定
		if _, ok := allowed[s]; !ok {
			continue
		}
		if len(s) > bestLen && len(s) <= len(text) && string(text[:len(s)]) == s {
			best, bestLen = s, len(s)
		}
	}
	if bestLen == 0 {
		return "", 0, false
	}
	return best, bestLen, true
}

// nextSpecial 返回 from 之后第一个允许的特殊标记的位置与内容；没有返回 -1。
func (v *Vocab) nextSpecial(text []byte, from int, allowed map[string]struct{}) (int, string, int) {
	bestPos := -1
	bestTok := ""
	bestLen := 0
	for _, s := range v.Specials {
		if _, ok := allowed[s]; !ok {
			continue
		}
		// 从 from 起找该标记的最早出现。
		pos := indexFrom(text, []byte(s), from)
		if pos < 0 {
			continue
		}
		if bestPos == -1 || pos < bestPos || (pos == bestPos && len(s) > bestLen) {
			bestPos, bestTok, bestLen = pos, s, len(s)
		}
	}
	return bestPos, bestTok, bestLen
}

func indexFrom(haystack, needle []byte, from int) int {
	if from > len(haystack) {
		return -1
	}
	for i := from; i+len(needle) <= len(haystack); i++ {
		match := true
		for j := range needle {
			if haystack[i+j] != needle[j] {
				match = false
				break
			}
		}
		if match {
			return i
		}
	}
	return -1
}

// encodeWord 对一个预切分词做 BPE 编码（堆式，O(w log w)）。
func (v *Vocab) encodeWord(word []byte) []Piece {
	n := len(word)
	if n == 0 {
		return nil
	}
	if n == 1 {
		return []Piece{newPiece(int(word[0]), word)}
	}
	// 链表节点：node i 的标记 id、前驱/后继。
	ids := make([]int, n)
	prev := make([]int, n)
	next := make([]int, n)
	alive := make([]bool, n)
	for i := range word {
		ids[i] = int(word[i])
		prev[i] = i - 1
		if i+1 < n {
			next[i] = i + 1
		} else {
			next[i] = -1
		}
		alive[i] = true
	}

	h := &pairHeap{}
	heap.Init(h)
	for i := 0; i+1 < n; i++ {
		if r, ok := v.rankOf(ids[i], ids[i+1]); ok {
			heap.Push(h, pairItem{left: i, right: i + 1, rank: r})
		}
	}

	for h.Len() > 0 {
		item := heap.Pop(h).(pairItem)
		l, r := item.left, item.right
		// 惰性失效校验：两个节点都还在，且确实相邻。
		if !alive[l] || !alive[r] || next[l] != r {
			continue
		}
		// 再次核对 rank，避免过期条目以旧 rank 被错误采用。
		curRank, ok := v.rankOf(ids[l], ids[r])
		if !ok || curRank != item.rank {
			continue
		}
		// 合并：左节点吸收右节点，右节点删除。
		mid := v.Merges[curRank].NewID
		ids[l] = mid
		alive[r] = false
		rr := next[r]
		next[l] = rr
		if rr >= 0 {
			prev[rr] = l
		}
		// 新产生的两个相邻对入堆（若它们是已学合并）。
		if p := prev[l]; p >= 0 {
			if rank, ok := v.rankOf(ids[p], ids[l]); ok {
				heap.Push(h, pairItem{left: p, right: l, rank: rank})
			}
		}
		if rr >= 0 {
			if rank, ok := v.rankOf(ids[l], ids[rr]); ok {
				heap.Push(h, pairItem{left: l, right: rr, rank: rank})
			}
		}
	}

	// 沿链表收集存活节点。
	var pieces []Piece
	for i := 0; i >= 0; {
		if alive[i] {
			pieces = append(pieces, newPiece(ids[i], v.Symbols[ids[i]]))
		}
		i = next[i]
	}
	return pieces
}

func (v *Vocab) rankOf(left, right int) (int, bool) {
	r, ok := v.MergeRank[pairKey(left, right)]
	return r, ok
}

// pairItem 是堆元素：相邻节点对与其合并 rank（越小越优先）。
type pairItem struct {
	left, right int
	rank        int
}

type pairHeap []pairItem

func (h pairHeap) Len() int { return len(h) }
func (h pairHeap) Less(i, j int) bool {
	if h[i].rank != h[j].rank {
		return h[i].rank < h[j].rank
	}
	if h[i].left != h[j].left {
		return h[i].left < h[j].left
	}
	return h[i].right < h[j].right
}
func (h pairHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *pairHeap) Push(x any)   { *h = append(*h, x.(pairItem)) }
func (h *pairHeap) Pop() any {
	old := *h
	n := len(old)
	it := old[n-1]
	*h = old[:n-1]
	return it
}

// EncodeIDs 是只取编号的便捷封装（不识别特殊标记，保证纯字节可逆）。
func (v *Vocab) EncodeIDs(text []byte) ([]int, error) {
	pieces, err := v.Encode(text, EncodeConfig{})
	if err != nil {
		return nil, err
	}
	ids := make([]int, len(pieces))
	for i, p := range pieces {
		ids[i] = p.ID
	}
	return ids, nil
}

// Decode 把编号序列还原为文本。普通片段拼接其原始字节，特殊片段输出其字面文本。
// 对 Encode 的输出调用 Decode，保证与原文逐字节相同。
func (v *Vocab) Decode(ids []int) ([]byte, error) {
	var out []byte
	for _, id := range ids {
		switch {
		case id >= 0 && id < len(v.Symbols):
			out = append(out, v.Symbols[id]...)
		case id >= SpecialIDBase && id < SpecialIDBase+len(v.Specials):
			out = append(out, v.Specials[id-SpecialIDBase]...)
		default:
			return nil, errSpecial(fmt.Sprintf("编号 %d 超出词表范围", id))
		}
	}
	return out, nil
}

// ---- 慢速参照实现：严格照着训练记录一步步合并，用于测试对照 ----

// EncodeSlow 是朴素 BPE 参照：每一轮在词内找 rank 最小的相邻对，
// 把该词内所有相同相邻对同时合并，直到没有可合并对为止。
// 不做特殊标记识别，只处理普通文本。
func (v *Vocab) EncodeSlow(text []byte) []int {
	var out []int
	for _, w := range v.Pre.Split(text) {
		out = append(out, v.encodeWordSlow(w.Bytes)...)
	}
	return out
}

func (v *Vocab) encodeWordSlow(word []byte) []int {
	ids := make([]int, len(word))
	for i, b := range word {
		ids[i] = int(b)
	}
	for {
		bestRank := math.MaxInt
		bestL, bestR := -1, -1
		for i := 0; i+1 < len(ids); i++ {
			if r, ok := v.rankOf(ids[i], ids[i+1]); ok && r < bestRank {
				bestRank, bestL, bestR = r, ids[i], ids[i+1]
			}
		}
		if bestL < 0 {
			break
		}
		merged := make([]int, 0, len(ids))
		for i := 0; i < len(ids); i++ {
			if i+1 < len(ids) && ids[i] == bestL && ids[i+1] == bestR {
				merged = append(merged, v.Merges[bestRank].NewID)
				i++
			} else {
				merged = append(merged, ids[i])
			}
		}
		ids = merged
	}
	return ids
}
