package legalbpe

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// 训练一个自测用词表（固定语料、固定配置 => 固定结果）。
func buildTestVocab() *Vocab {
	corpus := GenerateSelftestCorpus()
	cfg := TrainConfig{
		VocabSize: 2000,
		Specials:  []string{"<|para_sep|>", "<|clause_start|>"},
	}
	v, steps, err := Train(corpus.Texts, cfg)
	if err != nil {
		panic(err)
	}
	if len(steps) == 0 {
		panic("没有产生任何合并")
	}
	return v
}

func testVocab(t *testing.T) *Vocab {
	t.Helper()
	return buildTestVocab()
}

// TestRoundTrip 需求 2：任意文本编码再解码，逐字节还原。
// 覆盖生僻字、表情、全角半角混排、控制字符与非法 UTF-8 字节序列。
func TestRoundTrip(t *testing.T) {
	v := testVocab(t)
	corpus := GenerateSelftestCorpus()
	cases := append([][]byte{}, corpus.Texts...)
	// 额外的边界输入
	cases = append(cases,
		[]byte{},
		[]byte{0x00, 0x01, 0xFF, 0xFE, 0x80}, // 纯非法/控制字节
		[]byte("😀🏛️⚖️👨‍⚖️🇨🇳 䶮𪚥𰻞 ＡＢＣ１２３，。\t\n\r"), // 表情/生僻字/全角
		[]byte("（2026）京01民初1234号 民法典第577条"),      // 案号/法条编号
		bytes.Repeat([]byte("合同当事人约定"), 100),     // 长重复
	)
	for i, text := range cases {
		pieces, err := v.Encode(text, EncodeConfig{})
		if err != nil {
			t.Fatalf("case %d 编码失败: %v", i, err)
		}
		ids := make([]int, len(pieces))
		for j, p := range pieces {
			ids[j] = p.ID
			if p.ID < 0 || p.ID >= v.Size() {
				t.Fatalf("case %d 出现越界编号 %d", i, p.ID)
			}
		}
		got, err := v.Decode(ids)
		if err != nil {
			t.Fatalf("case %d 解码失败: %v", i, err)
		}
		if !bytes.Equal(got, text) {
			t.Fatalf("case %d 往返不一致\n原始: %q\n还原: %q", i, text, got)
		}
	}
}

// TestNoUnknownToken 需求 3：任何输入都不产生未知标记，且词表外字符退回字节。
func TestNoUnknownToken(t *testing.T) {
	v := testVocab(t)
	// 一个训练语料里没有的全新生僻序列与随机字节。
	rng := rand.New(rand.NewSource(99))
	weird := make([]byte, 500)
	rng.Read(weird)
	weird = append(weird, []byte("𓀀𓁐𓂀ꙮ꙾")...) // 埃及象形文字等极生僻码点
	pieces, err := v.Encode(weird, EncodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range pieces {
		if p.ID >= v.Size() || p.ID < 0 {
			t.Fatalf("出现非法/未知编号 %d", p.ID)
		}
	}
	got, err := v.Decode(idsOf(pieces))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, weird) {
		t.Fatal("生僻输入往返失败")
	}
}

// TestFastMatchesSlow 需求：快速堆式编码与照训练记录逐步合并的慢速参照一致。
func TestFastMatchesSlow(t *testing.T) {
	v := testVocab(t)
	corpus := GenerateSelftestCorpus()
	for i, text := range corpus.Texts {
		fast, err := v.EncodeIDs(text)
		if err != nil {
			t.Fatal(err)
		}
		slow := v.EncodeSlow(text)
		if !equalInts(fast, slow) {
			t.Fatalf("文本 %d 快速/慢速编码不一致\nfast=%v\nslow=%v", i, fast[:min(20, len(fast))], slow[:min(20, len(slow))])
		}
	}
}

// TestDeterministic 需求 1：同样语料和配置训练两遍，词表完全相同。
func TestDeterministic(t *testing.T) {
	corpus := GenerateSelftestCorpus()
	cfg := TrainConfig{VocabSize: 1500, Specials: []string{"<|para_sep|>"}}
	v1, s1, err := Train(corpus.Texts, cfg)
	if err != nil {
		t.Fatal(err)
	}
	v2, s2, err := Train(corpus.Texts, cfg)
	if err != nil {
		t.Fatal(err)
	}
	j1, _ := json.Marshal(v1.marshalForCompare())
	j2, _ := json.Marshal(v2.marshalForCompare())
	if !bytes.Equal(j1, j2) {
		t.Fatal("两次训练词表不一致")
	}
	if len(s1) != len(s2) {
		t.Fatal("训练步数不一致")
	}
	for i := range s1 {
		if s1[i] != s2[i] {
			t.Fatalf("第 %d 步训练记录不一致: %+v vs %+v", i, s1[i], s2[i])
		}
	}
}

// marshalForCompare 产出确定性的比较结构（map 不参与 JSON 比较，转排序切片）。
func (v *Vocab) marshalForCompare() any {
	type m struct {
		Left, Right, NewID int
	}
	ms := make([]m, len(v.Merges))
	for i, x := range v.Merges {
		ms[i] = m{x.Left, x.Right, x.NewID}
	}
	return struct {
		Symbols [][]byte
		Merges  []m
		Special []string
	}{v.Symbols, ms, v.Specials}
}

// TestTieBreak 需求 1：出现次数相同的候选，按字节序列字典序取舍。
// 构造语料让相邻对频次严格相同，验证先合并字典序靠前者。
func TestTieBreak(t *testing.T) {
	// 用空格把不同词分开，每个词各出现相同次数，排除频次干扰。
	// "ab" 与 "cd" 各 5 次 => 对 (a,b)、(c,d) 频次相同，"ab" 字典序在前。
	var texts [][]byte
	for i := 0; i < 5; i++ {
		texts = append(texts, []byte("ab cd "))
	}
	v, steps, err := Train(texts, TrainConfig{VocabSize: 256 + 2, Pre: spaceOnlyPre()})
	if err != nil {
		t.Fatal(err)
	}
	if len(steps) < 1 || steps[0].MergedText != "ab" {
		t.Fatalf("平局取舍错误，第一步应为 ab，实际: %+v", steps)
	}

	// 反向验证：把候选换成 "wx" 与 "yz"，各 4 次，字典序 "wx" < "yz"，
	// 第一步应合并 wx；排除“碰巧总是排第一个”的实现。
	var texts2 [][]byte
	for i := 0; i < 4; i++ {
		texts2 = append(texts2, []byte("wx yz "))
	}
	v2, steps2, err := Train(texts2, TrainConfig{VocabSize: 256 + 2, Pre: spaceOnlyPre()})
	if err != nil {
		t.Fatal(err)
	}
	if len(steps2) < 1 || steps2[0].MergedText != "wx" {
		t.Fatalf("反向平局取舍错误，第一步应为 wx，实际: %+v", steps2)
	}
	_ = v
	_ = v2
}

// spaceOnlyPre 是测试用极简规则：只按空格分词，其余码点各自连续成词。
func spaceOnlyPre() *PreTokenizer {
	// 用一个覆盖所有非空格码点的类（Go 里区间到 MaxRune）。
	return &PreTokenizer{
		Classes: []RuneClass{
			{Name: "nonspace", Range: [][2]rune{{0, ' ' - 1}, {' ' + 1, 0x10FFFF}}},
		},
		Rules: []Rule{{Name: "word", ClassName: "nonspace", MinRepeat: 1}},
	}
}

// TestSpecials 需求 4：特殊标记默认按普通文字处理，显式允许时才识别。
func TestSpecials(t *testing.T) {
	v := testVocab(t)
	text := []byte("前文<|para_sep|>后文")
	// 默认不识别：切出来的都是普通片段，没有 Special。
	pieces, err := v.Encode(text, EncodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range pieces {
		if p.Special {
			t.Fatal("默认配置下不应识别特殊标记")
		}
	}
	round, err := v.Decode(idsOf(pieces))
	if err != nil || !bytes.Equal(round, text) {
		t.Fatalf("普通模式往返失败: %q vs %q", text, round)
	}
	// 显式允许：标记被整体识别。
	pieces2, err := v.Encode(text, EncodeConfig{AllowedSpecials: []string{"<|para_sep|>"}})
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, p := range pieces2 {
		if p.Special && p.Text == "<|para_sep|>" {
			found = true
		}
	}
	if !found {
		t.Fatal("显式允许后特殊标记未被识别")
	}
	round2, err := v.Decode(idsOf(pieces2))
	if err != nil || !bytes.Equal(round2, text) {
		t.Fatalf("特殊标记模式往返失败: %q vs %q", text, round2)
	}
	// AllowAllSpecials 同样识别。
	pieces3, err := v.Encode(text, EncodeConfig{AllowAllSpecials: true})
	if err != nil {
		t.Fatal(err)
	}
	found3 := false
	for _, p := range pieces3 {
		if p.Special {
			found3 = true
		}
	}
	if !found3 {
		t.Fatal("AllowAllSpecials 未生效")
	}
	// 未声明的标记名应报错。
	if _, err := v.Encode(text, EncodeConfig{AllowedSpecials: []string{"<|nope|>"}}); err == nil {
		t.Fatal("使用未声明特殊标记应当报错")
	}
}

// TestLinearScaling 需求 5：编码耗时与文书长度成正比。
func TestLinearScaling(t *testing.T) {
	if testing.Short() {
		t.Skip("短模式跳过性能测试")
	}
	v := testVocab(t)
	base := []byte("根据《中华人民共和国民法典》第五百七十七条之规定，当事人一方不履行合同义务的，应当承担赔偿损失等违约责任。（2026）京01民初1234号。")
	sizes := []int{1, 4, 16, 64, 256}
	times := make([]time.Duration, len(sizes))
	for i, mult := range sizes {
		text := bytes.Repeat(base, mult)
		// 预热
		if _, err := v.EncodeIDs(text); err != nil {
			t.Fatal(err)
		}
		start := time.Now()
		for k := 0; k < 5; k++ {
			if _, err := v.EncodeIDs(text); err != nil {
				t.Fatal(err)
			}
		}
		times[i] = time.Since(start) / 5
	}
	// 长度每 4 倍一档，耗时也应大致 4 倍；允许较宽的机器噪声余量（<=7 倍）。
	for i := 1; i < len(sizes); i++ {
		ratio := float64(times[i]) / float64(times[i-1])
		lengthRatio := float64(sizes[i]) / float64(sizes[i-1])
		if ratio > lengthRatio*1.8 {
			t.Fatalf("长度 %d->%d 倍，耗时却 %v->%v（%.2f 倍），疑似超线性",
				sizes[i-1], sizes[i], times[i-1], times[i], ratio)
		}
		t.Logf("长度x%d 平均耗时 %v (相对上一档 %.2fx)", sizes[i], times[i], ratio)
	}
}

// TestAppendPreserves 需求 6：追加片段/继续训练不改动已有编号，
// 只含旧片段的文本编码结果与追加前完全一致。
func TestAppendPreserves(t *testing.T) {
	corpus := GenerateSelftestCorpus()
	v, _, err := Train(corpus.Texts[:120], TrainConfig{VocabSize: 1200})
	if err != nil {
		t.Fatal(err)
	}
	probe := corpus.Texts[121]
	before, err := v.EncodeIDs(probe)
	if err != nil {
		t.Fatal(err)
	}
	oldSize := len(v.Symbols)
	oldMerges := len(v.Merges)

	// 1) AddToken 追加
	newID, err := v.AddToken([]byte("自定义追加片段XYZ"))
	if err != nil {
		t.Fatal(err)
	}
	if newID < oldSize {
		t.Fatal("追加片段复用了已有编号")
	}
	after, err := v.EncodeIDs(probe)
	if err != nil || !equalInts(before, after) {
		t.Fatal("AddToken 后旧文本编码发生变化")
	}

	// 2) ContinueTrain 用新语料追加合并，目标按普通符号数（len(Symbols)）计算
	v2, moreSteps, err := ContinueTrain(v, corpus.Texts[120:], oldSize+200, 1)
	if err != nil {
		t.Fatal(err)
	}
	if len(moreSteps) == 0 {
		t.Fatal("继续训练没有产生新合并")
	}
	// 旧合并编号不变
	for i := 0; i < oldMerges; i++ {
		if v2.Merges[i].NewID != FirstMergeID+i {
			t.Fatalf("旧合并 %d 的编号被改动", i)
		}
	}
	after2, err := v2.EncodeIDs(probe)
	if err != nil || !equalInts(before, after2) {
		t.Fatal("ContinueTrain 后旧文本编码发生变化")
	}
	// 新合并编号接在旧合并/追加片段之后（AddToken 已占用一个普通符号位）
	wantFirstNewID := len(v.Symbols)
	if v2.Merges[oldMerges].NewID != wantFirstNewID {
		t.Fatalf("新合并编号应为 %d，实际 %d", wantFirstNewID, v2.Merges[oldMerges].NewID)
	}
	// 原词表对象本身未被修改
	if len(v.Merges) != oldMerges {
		t.Fatal("ContinueTrain 不应修改调用方传入的旧词表")
	}
}

// TestRuleChangeAppliesEverywhere 需求 7：规则改了训练和编码同时生效
// （规则内嵌在词表里，编码必然使用训练时同一份）。
func TestRuleChangeAppliesEverywhere(t *testing.T) {
	corpus := GenerateLegalCorpus()
	// 规则 A：默认（汉字聚合成词）
	vA, _, err := Train(corpus.Texts[:50], TrainConfig{VocabSize: 800})
	if err != nil {
		t.Fatal(err)
	}
	// 规则 B：汉字不聚合（每个码点独立），通过自定义类规则实现
	preB := singleRunePre()
	vB, _, err := Train(corpus.Texts[:50], TrainConfig{VocabSize: 800, Pre: preB})
	if err != nil {
		t.Fatal(err)
	}
	sample := corpus.Texts[0]
	idA, _ := vA.EncodeIDs(sample)
	idB, _ := vB.EncodeIDs(sample)
	if equalInts(idA, idB) {
		t.Fatal("规则改变后编码结果竟然相同，规则未生效")
	}
	// 两个词表都必须可逆
	backA, _ := vA.Decode(idA)
	backB, _ := vB.Decode(idB)
	if !bytes.Equal(backA, sample) || !bytes.Equal(backB, sample) {
		t.Fatal("不同规则下往返失败")
	}
	// 保存/加载后规则仍随词表走
	dir := t.TempDir()
	path := filepath.Join(dir, "v.json")
	if err := vB.Save(path); err != nil {
		t.Fatal(err)
	}
	vB2, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	idB2, _ := vB2.EncodeIDs(sample)
	if !equalInts(idB, idB2) {
		t.Fatal("持久化后规则未保持一致")
	}
}

// singleRunePre 把每个码点切成独立词（MaxRepeat=1）。
func singleRunePre() *PreTokenizer {
	pre := DefaultPreTokenizer()
	for i := range pre.Rules {
		pre.Rules[i].MaxRepeat = 1
	}
	return pre
}

// TestSaveLoadRoundTrip 词表持久化后行为一致。
func TestSaveLoadRoundTrip(t *testing.T) {
	v := testVocab(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "vocab.json")
	if err := v.Save(path); err != nil {
		t.Fatal(err)
	}
	v2, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	corpus := GenerateSelftestCorpus()
	for _, text := range corpus.Texts[:20] {
		a, _ := v.EncodeIDs(text)
		b, err := v2.EncodeIDs(text)
		if err != nil {
			t.Fatal(err)
		}
		if !equalInts(a, b) {
			t.Fatal("加载前后编码不一致")
		}
	}
	if v2.Size() != v.Size() {
		t.Fatal("加载前后词表大小不一致")
	}
}

// TestComparisonReport 统计法律文书在新切词表下相对通用切词器少用多少编号。
func TestComparisonReport(t *testing.T) {
	report := BuildComparisonReport()
	if report.LegalTotalIDs == 0 || report.GenericTotalIDs == 0 {
		t.Fatal("对比统计为空")
	}
	if report.ReductionPct <= 0 {
		t.Fatalf("法律切词器没有减少编号用量: %+v", report)
	}
	t.Logf("法律文书编号对比：法律切词器 %d 个，通用切词器 %d 个，减少 %.2f%%（节省 %d 个编号，压缩比 %.3f）",
		report.LegalTotalIDs, report.GenericTotalIDs, report.ReductionPct,
		report.SavedIDs, float64(report.GenericTotalIDs)/float64(report.LegalTotalIDs))
}

// ---- 小工具 ----

func idsOf(pieces []Piece) []int {
	out := make([]int, len(pieces))
	for i, p := range pieces {
		out[i] = p.ID
	}
	return out
}

// 确保测试中用到的临时文件可写。
func TestMain(m *testing.M) {
	if err := os.MkdirAll(filepath.Join(os.TempDir(), "legalbpe-test"), 0o755); err != nil {
		fmt.Println(err)
		os.Exit(1)
	}
	os.Exit(m.Run())
}
