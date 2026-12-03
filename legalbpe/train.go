package legalbpe

import (
	"bytes"
	"sort"
)

// TrainConfig 是训练配置。同样的语料 + 同样的配置，训练结果逐字节一致：
// 训练过程不使用任何 map 迭代顺序、随机数或时间信息。
type TrainConfig struct {
	// VocabSize 目标词表总大小（含 256 个基础字节与特殊标记）。
	VocabSize int
	// Specials 声明的特殊标记（顺序决定编号）。
	Specials []string
	// Pre 预切分规则；nil 时使用 DefaultPreTokenizer。
	Pre *PreTokenizer
	// MinPairFrequency 候选相邻对的最小出现次数，低于该值不合并（默认 1）。
	MinPairFrequency int64
}

// MergeStep 是训练日志中的一步，供网页逐步展示。
// 带 Display/B64 后缀的字段对任意字节安全（非法字节不被 JSON 替换）。
type MergeStep struct {
	Step          int    `json:"step"`
	LeftText      string `json:"left_text"`
	RightText     string `json:"right_text"`
	MergedText    string `json:"merged_text"`
	LeftDisplay   string `json:"left_display"`
	RightDisplay  string `json:"right_display"`
	MergedDisplay string `json:"merged_display"`
	LeftB64       string `json:"left_b64"`
	RightB64      string `json:"right_b64"`
	MergedB64     string `json:"merged_b64"`
	LeftID        int    `json:"left_id"`
	RightID       int    `json:"right_id"`
	NewID         int    `json:"new_id"`
	Count         int64  `json:"count"`
}

// trainWord 是训练期间一个词频条目：去重后的标记序列 + 出现频次。
type trainWord struct {
	tokens []int
	freq   int64
}

// pairStat 是一个相邻对的累计统计。
type pairStat struct {
	left, right int
	count       int64
}

// Trainer 在语料上做字节级 BPE 训练。
type Trainer struct {
	vocab *Vocab
	words []*trainWord
	// pairStats 键为 pairKey，值为当前全语料的相邻对计数。
	pairStats map[uint64]*pairStat
	// pairInWord 键为 pairKey，值为出现该相邻对的词下标集合（词去重）。
	// 合并时只需要扫这些词，而不是整个语料。
	pairInWord map[uint64]map[int]struct{}
	// frozen 非空时，其中的相邻对（旧词表已有合并）禁止再次合并。
	frozen map[uint64]bool
	steps  []MergeStep
}

// Train 从语料学出切词表。corpus 可以一次传入多份文书。
func Train(corpus [][]byte, cfg TrainConfig) (*Vocab, []MergeStep, error) {
	pre := cfg.Pre
	if pre == nil {
		pre = DefaultPreTokenizer()
	}
	v := NewVocab(pre)
	for _, s := range cfg.Specials {
		if err := v.declareSpecial(s); err != nil {
			return nil, nil, err
		}
	}
	t := &Trainer{
		vocab:      v,
		pairStats:  map[uint64]*pairStat{},
		pairInWord: map[uint64]map[int]struct{}{},
	}
	t.ingest(corpus)
	minFreq := cfg.MinPairFrequency
	if minFreq <= 0 {
		minFreq = 1
	}
	steps, err := t.runToSize(cfg.VocabSize, minFreq, nil)
	if err != nil {
		return nil, nil, err
	}
	return v, steps, nil
}

// declareSpecial 登记一个特殊标记。特殊标记编号固定在高位独立区间，
// 声明后永久不变，与普通标记的后续追加互不影响。
func (v *Vocab) declareSpecial(token string) error {
	if token == "" {
		return errSpecial("特殊标记不能为空字符串")
	}
	if _, ok := v.specialID[token]; ok {
		return errSpecial("特殊标记重复声明: " + token)
	}
	id := SpecialIDBase + len(v.Specials)
	v.specialID[token] = id
	v.Specials = append(v.Specials, token)
	return nil
}

type errSpecial string

func (e errSpecial) Error() string { return string(e) }

// ingest 做预切分、按字节序列聚合成词频表，并建立初始相邻对统计。
func (t *Trainer) ingest(corpus [][]byte) {
	wordIndex := map[string]int{}
	for _, text := range corpus {
		for _, w := range t.vocab.Pre.Split(text) {
			if len(w.Bytes) == 0 {
				continue
			}
			key := string(w.Bytes)
			if idx, ok := wordIndex[key]; ok {
				t.words[idx].freq++
				continue
			}
			tokens := make([]int, len(w.Bytes))
			for i, b := range w.Bytes {
				tokens[i] = int(b) // 单字节标记编号就是字节值
			}
			idx := len(t.words)
			wordIndex[key] = idx
			t.words = append(t.words, &trainWord{tokens: tokens, freq: 1})
		}
	}
	for wi, w := range t.words {
		t.addWordPairs(wi, w, 1)
	}
}

// addWordPairs 按 delta(+1/-1) 调整一个词贡献的相邻对统计。
func (t *Trainer) addWordPairs(wi int, w *trainWord, delta int64) {
	for k := 0; k+1 < len(w.tokens); k++ {
		key := pairKey(w.tokens[k], w.tokens[k+1])
		st := t.pairStats[key]
		if st == nil {
			st = &pairStat{left: w.tokens[k], right: w.tokens[k+1]}
			t.pairStats[key] = st
		}
		st.count += delta * w.freq
		if st.count <= 0 {
			// 该对在全语料消失：统计与倒排都整体移除。
			delete(t.pairStats, key)
			delete(t.pairInWord, key)
			continue
		}
		set := t.pairInWord[key]
		if set == nil {
			set = map[int]struct{}{}
			t.pairInWord[key] = set
		}
		if delta > 0 {
			set[wi] = struct{}{}
		} else {
			// 词被改写后不再包含此对（若改写后仍含，会在 +1 阶段重新登记）。
			delete(set, wi)
		}
	}
}

// 确定性平局规则（需求 1 的关键）：
//
//  1. 出现次数多的优先；
//  2. 次数相同时，按相邻对拼出的字节序列字典序（左片段字节序在前，
//     再比右片段字节序）排序，字典序靠前者先合并；
//  3. 字节序列仍相同只可能是同一对，无需第三级规则。
//
// 因此结果只取决于语料和配置，与 Go map 的随机迭代顺序无关。
func (t *Trainer) pickBestPair() *pairStat {
	var best *pairStat
	for _, st := range t.pairStats {
		if t.frozen != nil && t.frozen[pairKey(st.left, st.right)] {
			continue
		}
		if best == nil || t.less(st, best) {
			best = st
		}
	}
	return best
}

func (t *Trainer) less(a, b *pairStat) bool {
	if a.count != b.count {
		return a.count > b.count
	}
	cmp := bytes.Compare(t.pairBytes(a), t.pairBytes(b))
	if cmp != 0 {
		return cmp < 0
	}
	// 同一字节序列理论上对应同一 ID 对；保险起见再比 ID。
	if a.left != b.left {
		return a.left < b.left
	}
	return a.right < b.right
}

func (t *Trainer) pairBytes(st *pairStat) []byte {
	out := make([]byte, 0, len(t.vocab.Symbols[st.left])+len(t.vocab.Symbols[st.right]))
	out = append(out, t.vocab.Symbols[st.left]...)
	out = append(out, t.vocab.Symbols[st.right]...)
	return out
}

// runToSize 反复挑选最佳相邻对合并，直到普通符号数达到目标或没有可合并的对。
// 注意停止条件只看 len(Symbols)：特殊标记位于独立高位区间，不参与合并预算。
func (t *Trainer) runToSize(targetSize int, minFreq int64, frozen map[uint64]bool) ([]MergeStep, error) {
	t.frozen = frozen
	for {
		if targetSize > 0 && len(t.vocab.Symbols) >= targetSize {
			break
		}
		best := t.pickBestPair()
		if best == nil || best.count < minFreq {
			break
		}
		key := pairKey(best.left, best.right)
		if err := t.applyMerge(best, key); err != nil {
			return nil, err
		}
	}
	return t.steps, nil
}

// applyMerge 执行一次合并：新增标记、改写所有包含该相邻对的词、增量更新统计。
func (t *Trainer) applyMerge(st *pairStat, key uint64) error {
	left, right, freq := st.left, st.right, st.count
	newID := len(t.vocab.Symbols)
	merged := make([]byte, 0, len(t.vocab.Symbols[left])+len(t.vocab.Symbols[right]))
	merged = append(merged, t.vocab.Symbols[left]...)
	merged = append(merged, t.vocab.Symbols[right]...)

	wordSet := t.pairInWord[key]
	wordIDs := make([]int, 0, len(wordSet))
	for wi := range wordSet {
		wordIDs = append(wordIDs, wi)
	}
	sort.Ints(wordIDs) // 词的处理顺序也固定，保证过程可复现

	for _, wi := range wordIDs {
		w := t.words[wi]
		t.addWordPairs(wi, w, -1) // 摘掉旧相邻对
		tokens := w.tokens
		out := tokens[:0]
		for k := 0; k < len(tokens); k++ {
			if k+1 < len(tokens) && tokens[k] == left && tokens[k+1] == right {
				out = append(out, newID)
				k++ // 跳过被吞掉的右半
			} else {
				out = append(out, tokens[k])
			}
		}
		w.tokens = out
		t.addWordPairs(wi, w, +1) // 加入新相邻对
	}
	// 该对本身已被消化，保险删除。
	delete(t.pairStats, key)
	delete(t.pairInWord, key)

	t.vocab.Symbols = append(t.vocab.Symbols, merged)
	stepNo := len(t.vocab.Merges)
	t.vocab.Merges = append(t.vocab.Merges, Merge{
		Left: left, Right: right, NewID: newID, Count: freq,
	})
	t.vocab.MergeRank[key] = stepNo
	leftBytes := t.vocab.Symbols[left]
	rightBytes := t.vocab.Symbols[right]
	step := MergeStep{
		Step:          stepNo + 1,
		LeftText:      string(leftBytes),
		RightText:     string(rightBytes),
		MergedText:    string(merged),
		LeftDisplay:   DisplayBytes(leftBytes),
		RightDisplay:  DisplayBytes(rightBytes),
		MergedDisplay: DisplayBytes(merged),
		LeftB64:       Base64(leftBytes),
		RightB64:      Base64(rightBytes),
		MergedB64:     Base64(merged),
		LeftID:        left,
		RightID:       right,
		NewID:         newID,
		Count:         freq,
	}
	t.steps = append(t.steps, step)
	return nil
}

// ContinueTrain 在不改动任何已有编号的前提下，用新语料继续训练并追加合并，
// 返回追加后的新词表（调用方传入的旧词表不被修改）与新增的训练步骤。
//
// 保证方式：旧词表中的每一条合并对应的相邻对都记入 FrozenPairs。继续训练
// 重新从字节序列统计相邻对，但任何冻结对都不会被再次合并——旧词在旧词表
// 下的切分路径因此保持不变，只含旧片段的文本编码结果与追加前完全一致
// （由 TestAppendPreserves 守护这一性质）。
func ContinueTrain(old *Vocab, newCorpus [][]byte, targetSize int, minFreq int64) (*Vocab, []MergeStep, error) {
	// 复制一份词表，调用方原对象不受影响。
	v := old.clone()
	t := &Trainer{
		vocab:      v,
		pairStats:  map[uint64]*pairStat{},
		pairInWord: map[uint64]map[int]struct{}{},
		steps:      nil,
	}
	// 新语料与旧语料（若调用方一并传入）统一走预切分。
	t.ingest(newCorpus)
	if minFreq <= 0 {
		minFreq = 1
	}
	// 旧合并全部冻结。
	frozen := map[uint64]bool{}
	for _, m := range v.Merges {
		k := pairKey(m.Left, m.Right)
		frozen[k] = true
		v.FrozenPairs[k] = true
	}
	steps, err := t.runToSize(targetSize, minFreq, frozen)
	if err != nil {
		return nil, nil, err
	}
	return v, steps, nil
}

// AddToken 追加一个独立片段（不产生新合并）。
// 新编号加在末尾；不新增任何合并规则，所以任何已有文本的编码结果不变。
// 若该字节片段已存在于词表，直接返回其编号，不重复追加。
func (v *Vocab) AddToken(symbol []byte) (int, error) {
	if len(symbol) == 0 {
		return 0, errSpecial("追加片段不能为空")
	}
	for id, s := range v.Symbols {
		if bytes.Equal(s, symbol) {
			return id, nil
		}
	}
	newID := len(v.Symbols)
	v.Symbols = append(v.Symbols, append([]byte(nil), symbol...))
	return newID, nil
}

// AddSpecial 追加一个特殊标记，编号排在所有现有标记之后。
func (v *Vocab) AddSpecial(token string) (int, error) {
	if id, ok := v.specialID[token]; ok {
		return id, nil
	}
	if err := v.declareSpecial(token); err != nil {
		return 0, err
	}
	return v.specialID[token], nil
}

// clone 深拷贝词表，供 ContinueTrain 使用。
func (v *Vocab) clone() *Vocab {
	cp := &Vocab{
		Symbols:     make([][]byte, len(v.Symbols)),
		Merges:      append([]Merge(nil), v.Merges...),
		MergeRank:   map[uint64]int{},
		FrozenPairs: map[uint64]bool{},
		Specials:    append([]string(nil), v.Specials...),
		specialID:   map[string]int{},
		Pre:         v.Pre,
	}
	for i, s := range v.Symbols {
		cp.Symbols[i] = append([]byte(nil), s...)
	}
	for k, rank := range v.MergeRank {
		cp.MergeRank[k] = rank
	}
	for k := range v.FrozenPairs {
		cp.FrozenPairs[k] = true
	}
	for k, id := range v.specialID {
		cp.specialID[k] = id
	}
	return cp
}
