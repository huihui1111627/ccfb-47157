package legalbpe

import "testing"

func BenchmarkEncode(b *testing.B) {
	v := buildTestVocab()
	base := []byte("根据《中华人民共和国民法典》第五百七十七条之规定，当事人一方不履行合同义务的，应当承担赔偿损失等违约责任。（2026）京01民初1234号。HT-2026-0088。")
	for _, rep := range []int{1, 16, 256} {
		text := make([]byte, 0, len(base)*rep)
		for i := 0; i < rep; i++ {
			text = append(text, base...)
		}
		b.Run("rep"+itoa(rep), func(b *testing.B) {
			b.SetBytes(int64(len(text)))
			for i := 0; i < b.N; i++ {
				ids, err := v.EncodeIDs(text)
				if err != nil {
					b.Fatal(err)
				}
				if len(ids) == 0 {
					b.Fatal("空编码")
				}
			}
		})
	}
}

func BenchmarkTrain(b *testing.B) {
	corpus := GenerateLegalCorpus()
	b.Run("vocab3000", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			v, _, err := Train(corpus.Texts, TrainConfig{VocabSize: 3000})
			if err != nil {
				b.Fatal(err)
			}
			if len(v.Merges) == 0 {
				b.Fatal("无合并")
			}
		}
	})
}
