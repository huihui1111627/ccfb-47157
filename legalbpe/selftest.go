package legalbpe

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"time"
)

// SelfTestReport 是 selftest 命令产出的完整自测结论。
type SelfTestReport struct {
	Seed             int              `json:"seed"`
	DocCount         int              `json:"doc_count"`
	TotalBytes       int              `json:"total_bytes"`
	VocabSize        int              `json:"vocab_size"`
	MergeSteps       int              `json:"merge_steps"`
	RoundTripChecked int              `json:"roundtrip_checked"`
	RoundTripAllOK   bool             `json:"roundtrip_all_ok"`
	FastSlowChecked  int              `json:"fast_slow_checked"`
	FastSlowAllMatch bool             `json:"fast_slow_all_match"`
	TwoRunsIdentical bool             `json:"two_runs_identical"`
	LinearScaling    []ScalePoint     `json:"linear_scaling"`
	Comparison       ComparisonReport `json:"comparison"`
	GeneratedAt      string           `json:"note"`
}

// ScalePoint 是线性度测量的一个采样点。
type ScalePoint struct {
	Repeat      int     `json:"repeat"`
	Bytes       int     `json:"bytes"`
	AvgMicros   int64   `json:"avg_micros"`
	MicrosPerKB float64 `json:"micros_per_kb"`
}

// RunSelfTest 跑完整自测并把产物（语料、词表、合并记录、报告）写入 outDir。
func RunSelfTest(outDir string) error {
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}
	corpus := GenerateSelftestCorpus()
	specials := []string{"<|para_sep|>", "<|clause_start|>"}
	cfg := TrainConfig{VocabSize: 2000, Specials: specials}

	// 训练两遍，要求完全一致。
	v1, steps1, err := Train(corpus.Texts, cfg)
	if err != nil {
		return err
	}
	v2, steps2, err := Train(corpus.Texts, cfg)
	if err != nil {
		return err
	}
	identical := vocabsIdentical(v1, v2) && mergeStepsIdentical(steps1, steps2)

	// 逐份文书：往返 + 快速/慢速对照。
	rtOK, fsOK := true, true
	checked := 0
	for _, text := range corpus.Texts {
		checked++
		pieces, err := v1.Encode(text, EncodeConfig{})
		if err != nil {
			return err
		}
		ids := make([]int, len(pieces))
		for i, p := range pieces {
			ids[i] = p.ID
		}
		back, err := v1.Decode(ids)
		if err != nil || !bytes.Equal(back, text) {
			rtOK = false
		}
		slow := v1.EncodeSlow(text)
		if !equalInts(ids, slow) {
			fsOK = false
		}
	}

	// 线性度测量。
	scaling := measureScaling(v1)

	// 对比统计。
	report := BuildComparisonReport()

	self := SelfTestReport{
		Seed: selftestSeed, DocCount: len(corpus.Texts),
		VocabSize: v1.Size(), MergeSteps: len(steps1),
		RoundTripChecked: checked, RoundTripAllOK: rtOK,
		FastSlowChecked: checked, FastSlowAllMatch: fsOK,
		TwoRunsIdentical: identical,
		LinearScaling:    scaling,
		Comparison:       report,
		GeneratedAt:      "固定种子，可随时复现",
	}
	for _, t := range corpus.Texts {
		self.TotalBytes += len(t)
	}

	// 落盘产物。
	if err := v1.Save(filepath.Join(outDir, "vocab.json")); err != nil {
		return err
	}
	if err := writeJSONFile(filepath.Join(outDir, "merges.json"), steps1); err != nil {
		return err
	}
	if err := writeJSONFile(filepath.Join(outDir, "report.json"), self); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(outDir, "sample.txt"), corpus.Texts[0], 0o644); err != nil {
		return err
	}

	printSelfTestSummary(self)
	if !rtOK || !fsOK || !identical {
		return fmt.Errorf("自测未全部通过：往返=%v 快慢一致=%v 两次训练一致=%v", rtOK, fsOK, identical)
	}
	return nil
}

func measureScaling(v *Vocab) []ScalePoint {
	base := []byte("根据《中华人民共和国民法典》第五百七十七条之规定，当事人一方不履行合同义务的，应当承担赔偿损失等违约责任。（2026）京01民初1234号。")
	repeats := []int{1, 4, 16, 64, 256}
	out := make([]ScalePoint, 0, len(repeats))
	for _, rep := range repeats {
		text := bytes.Repeat(base, rep)
		_, _ = v.EncodeIDs(text) // 预热
		const iters = 7
		start := time.Now()
		for k := 0; k < iters; k++ {
			_, _ = v.EncodeIDs(text)
		}
		avg := time.Since(start) / iters
		out = append(out, ScalePoint{
			Repeat: rep, Bytes: len(text),
			AvgMicros:   avg.Microseconds(),
			MicrosPerKB: float64(avg.Microseconds()) / (float64(len(text)) / 1024),
		})
	}
	return out
}

func vocabsIdentical(a, b *Vocab) bool {
	if len(a.Symbols) != len(b.Symbols) || len(a.Merges) != len(b.Merges) || len(a.Specials) != len(b.Specials) {
		return false
	}
	for i := range a.Symbols {
		if !bytes.Equal(a.Symbols[i], b.Symbols[i]) {
			return false
		}
	}
	for i := range a.Merges {
		if a.Merges[i] != b.Merges[i] {
			return false
		}
	}
	for i := range a.Specials {
		if a.Specials[i] != b.Specials[i] {
			return false
		}
	}
	return true
}

func mergeStepsIdentical(a, b []MergeStep) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func writeJSONFile(path string, v any) error {
	data, err := jsonMarshalIndent(v)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

func printSelfTestSummary(r SelfTestReport) {
	fmt.Println("==================== 自测报告 ====================")
	fmt.Printf("固定种子: %d，文书 %d 份，共 %d 字节\n", r.Seed, r.DocCount, r.TotalBytes)
	fmt.Printf("词表大小: %d（含 %d 步合并）\n", r.VocabSize, r.MergeSteps)
	fmt.Printf("[需求1] 同语料训练两遍词表完全相同: %v\n", r.TwoRunsIdentical)
	fmt.Printf("[需求2] 编码->解码逐字节还原: %v（检查 %d 份）\n", r.RoundTripAllOK, r.RoundTripChecked)
	fmt.Printf("[需求3/5] 快速编码与慢速参照逐步合并一致: %v（检查 %d 份）\n", r.FastSlowAllMatch, r.FastSlowChecked)
	fmt.Println("[需求5] 线性度（微秒/KB，应基本稳定）:")
	for _, p := range r.LinearScaling {
		fmt.Printf("    重复 %3d 倍 %6d 字节  平均 %8d μs  %8.2f μs/KB\n",
			p.Repeat, p.Bytes, p.AvgMicros, p.MicrosPerKB)
	}
	c := r.Comparison
	fmt.Println("[对比] 法律文书编号用量:")
	fmt.Printf("    法律切词器: %d 个编号（每份 %.1f）\n", c.LegalTotalIDs, c.LegalPerDoc)
	fmt.Printf("    通用切词器: %d 个编号（每份 %.1f）\n", c.GenericTotalIDs, c.GenericPerDoc)
	fmt.Printf("    朴素码点切分: %d 个编号\n", c.NaiveTotalIDs)
	fmt.Printf("    => 减少 %.2f%%，节省 %d 个编号，通用/法律 = %.3f 倍\n",
		c.ReductionPct, c.SavedIDs, float64(c.GenericTotalIDs)/float64(c.LegalTotalIDs))
	fmt.Println("==================================================")
}
