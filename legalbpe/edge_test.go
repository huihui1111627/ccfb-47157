package legalbpe

import (
	"bytes"
	"testing"
)

// 空文本编码为空、解码为空。
func TestEmptyInput(t *testing.T) {
	v := buildTestVocab()
	pieces, err := v.Encode(nil, EncodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	if len(pieces) != 0 {
		t.Fatal("空文本应编码为 0 个片段")
	}
	back, err := v.Decode(nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(back) != 0 {
		t.Fatal("空编号应解码为空")
	}
}

// 全字节域 0..255 都能编码且逐字节还原，且不产生任何未知/越界编号。
// 注意相邻字节可能被 BPE 合并成多字节标记（这是压缩来源），不要求停在单字节区；
// 真正的“字节回退”保证体现在：任何单独无法合并的字节都有 [0,255] 编号可用。
func TestAllBytesFallback(t *testing.T) {
	v := buildTestVocab()
	all := make([]byte, 256)
	for i := range all {
		all[i] = byte(i)
	}
	pieces, err := v.Encode(all, EncodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range pieces {
		if p.ID < 0 || p.ID >= v.Size() {
			t.Fatalf("出现越界/未知编号 %d", p.ID)
		}
	}
	back, _ := v.Decode(idsOf(pieces))
	if !bytes.Equal(back, all) {
		t.Fatal("全字节域往返失败")
	}

	// 单独喂一个语料里极罕见、无法参与任何合并的字节，应停在基础标记。
	for _, b := range []byte{0x01, 0x02} {
		one, err := v.Encode([]byte{b}, EncodeConfig{})
		if err != nil {
			t.Fatal(err)
		}
		if len(one) != 1 || one[0].ID != int(b) {
			t.Fatalf("孤立字节 %d 应回退到基础标记 %d，实际 %+v", b, b, one)
		}
	}
}

// AddToken 多次追加：编号严格递增，已存在片段不重复追加。
func TestAddTokenStable(t *testing.T) {
	v := NewVocab(DefaultPreTokenizer())
	id1, err := v.AddToken([]byte("片段甲"))
	if err != nil {
		t.Fatal(err)
	}
	id2, _ := v.AddToken([]byte("片段乙"))
	id1Again, _ := v.AddToken([]byte("片段甲"))
	if id2 != id1+1 {
		t.Fatalf("追加编号未递增: %d -> %d", id1, id2)
	}
	if id1Again != id1 {
		t.Fatal("相同片段被重复追加")
	}
	if _, err := v.AddToken(nil); err == nil {
		t.Fatal("空片段应报错")
	}
}

// 特殊标记编号固定在 2^24 起，且训练合并不会撞到该区间。
func TestSpecialIDRange(t *testing.T) {
	corpus := GenerateSelftestCorpus()
	v, _, err := Train(corpus.Texts, TrainConfig{
		VocabSize: 3000,
		Specials:  []string{"<|a|>", "<|b|>"},
	})
	if err != nil {
		t.Fatal(err)
	}
	id0, ok := v.SpecialID("<|a|>")
	if !ok || id0 != SpecialIDBase {
		t.Fatalf("首个特殊标记编号应为 %d，实际 %d", SpecialIDBase, id0)
	}
	id1, _ := v.SpecialID("<|b|>")
	if id1 != SpecialIDBase+1 {
		t.Fatal("特殊标记编号未顺序排列")
	}
	// 普通标记不得越界进入特殊区间。
	if len(v.Symbols) >= SpecialIDBase {
		t.Fatal("普通标记侵入特殊标记区间")
	}
}

// 慢速参照与快速编码在大量随机字节上也一致（含非法字节）。
func TestFastSlowRandomBytes(t *testing.T) {
	v := buildTestVocab()
	rng := newDeterministicRNG()
	for trial := 0; trial < 50; trial++ {
		n := 1 + rng.Intn(300)
		buf := make([]byte, n)
		rng.Read(buf)
		fast, err := v.EncodeIDs(buf)
		if err != nil {
			t.Fatal(err)
		}
		slow := v.EncodeSlow(buf)
		if !equalInts(fast, slow) {
			t.Fatalf("随机字节 trial %d 快慢编码不一致", trial)
		}
		back, _ := v.Decode(fast)
		if !bytes.Equal(back, buf) {
			t.Fatalf("随机字节 trial %d 往返失败", trial)
		}
	}
}

// 预切分对非法字节不丢字节：切分后拼回与原文相同。
func TestPreSplitLossless(t *testing.T) {
	pre := DefaultPreTokenizer()
	rng := newDeterministicRNG()
	for trial := 0; trial < 30; trial++ {
		buf := make([]byte, 1+rng.Intn(200))
		rng.Read(buf)
		words := pre.Split(buf)
		var rejoined []byte
		for _, w := range words {
			rejoined = append(rejoined, w.Bytes...)
		}
		if !bytes.Equal(rejoined, buf) {
			t.Fatalf("预切分 trial %d 丢失/改变字节", trial)
		}
	}
}
