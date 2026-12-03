package legalbpe

// ComparisonReport 是法律切词器与通用切词器在同一批法律文书上的编号用量对比。
type ComparisonReport struct {
	DocCount          int     `json:"doc_count"`
	TotalBytes        int     `json:"total_bytes"`
	LegalTotalIDs     int     `json:"legal_total_ids"`
	GenericTotalIDs   int     `json:"generic_total_ids"`
	NaiveTotalIDs     int     `json:"naive_total_ids"`
	SavedIDs          int     `json:"saved_ids"`
	ReductionPct      float64 `json:"reduction_pct"` // 相对通用切词器减少的百分比
	GenericPerDoc     float64 `json:"generic_per_doc"`
	LegalPerDoc       float64 `json:"legal_per_doc"`
	LegalIDsPerByte   float64 `json:"legal_ids_per_byte"`
	GenericIDsPerByte float64 `json:"generic_ids_per_byte"`
}

// BuildComparisonReport 在同一模拟法律语料上训练两个切词器并统计编号用量。
// 两个切词器使用相同的目标词表大小，对比才公平。
func BuildComparisonReport() ComparisonReport {
	const vocabSize = 3000
	legal := GenerateLegalCorpus()
	generic := GenerateGenericCorpus()

	// 法律切词器：在法律语料上训练，使用法律领域预切分规则。
	legalVocab, _, err := Train(legal.Texts, TrainConfig{VocabSize: vocabSize})
	if err != nil {
		panic(err)
	}
	// 通用切词器：在通用语料上训练，使用通用规则。
	genericSeg, err := TrainGeneric(generic, legal, vocabSize)
	if err != nil {
		panic(err)
	}

	report := ComparisonReport{DocCount: len(legal.Texts)}
	for _, text := range legal.Texts {
		report.TotalBytes += len(text)
		legalIDs, err := legalVocab.EncodeIDs(text)
		if err != nil {
			panic(err)
		}
		report.LegalTotalIDs += len(legalIDs)
		report.GenericTotalIDs += genericSeg.CountIDs(text)
		report.NaiveTotalIDs += NaiveRuneCount(text)
	}
	report.SavedIDs = report.GenericTotalIDs - report.LegalTotalIDs
	if report.GenericTotalIDs > 0 {
		report.ReductionPct = float64(report.SavedIDs) / float64(report.GenericTotalIDs) * 100
	}
	report.GenericPerDoc = float64(report.GenericTotalIDs) / float64(report.DocCount)
	report.LegalPerDoc = float64(report.LegalTotalIDs) / float64(report.DocCount)
	report.LegalIDsPerByte = float64(report.LegalTotalIDs) / float64(report.TotalBytes)
	report.GenericIDsPerByte = float64(report.GenericTotalIDs) / float64(report.TotalBytes)
	return report
}
